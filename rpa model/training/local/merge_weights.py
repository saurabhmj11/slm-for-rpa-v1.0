"""Weight averaging of own checkpoints that share one architecture (round 4 fix plan 4a: merge first, evaluation only).

    python training/local/merge_weights.py --model DIR_OR_FILE[=WEIGHT] --model ... --out DIR [--step 90001]
                                           [--name LABEL] [--rpa RPA]

--model: a checkpoint folder (its newest model_<N>.pt with meta_<N>.json) or one model_<N>.pt file; =WEIGHT gives its
weight (default 1). Weights are normalised to sum 1: all equal is the uniform average, others a weighted one.

Rules:
  - every model must have the same tensor names (a "_orig_mod." prefix is ignored) and shapes, the same model config
    in its meta (arch, model_config, v7_config) and, where present, the same action token registry
    (action_tokens.json): otherwise nothing is written (exit 2);
  - float tensors are averaged (in float32, written back in the first model's dtype); every other tensor is the
    first model's;
  - the meta is the first model's, with step / install_step set to --step and a "merge" record (sources, weights);
  - the output is a new folder: model_<step>.pt, meta_<step>.json, action_tokens.json (the first model's) and
    merge.json. It is never an input folder, never the installed model (nanochat_base/chatsft_checkpoints/d8) and an
    existing different model there is never replaced (exit 2). The same merge asked again: nothing to do (exit 0).
Nothing is installed: score the result with round3_suite.py pack / score, or training/local/laptop_round4.py merge.
No other model's weights or outputs are used: only checkpoints this project trained."""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA_DEFAULT = HERE.parent.parent
PREFIX = "_orig_mod."
REGISTRY = "action_tokens.json"
ARCH_KEYS = ("arch", "model_config", "v7_config")
MANIFEST = "merge.json"


class MergeRefused(Exception):
    """The models cannot be merged, or the output would replace something: nothing was written."""


def _key(k):
    return k[len(PREFIX):] if k.startswith(PREFIX) else k


def resolve(src):
    """(model file, meta file, folder) of a --model value: a model_<N>.pt file or a folder (its newest step)."""
    p = Path(src)
    if p.is_file():
        m = re.match(r"model_(\d+)\.pt$", p.name)
        if not m:
            raise MergeRefused(f"{p}: not a model_<N>.pt file")
        meta = p.parent / f"meta_{m.group(1)}.json"
        if not meta.exists():
            raise MergeRefused(f"{p}: no {meta.name} beside it")
        return p, meta, p.parent
    best = None
    for f in p.glob("model_*.pt") if p.is_dir() else []:
        m = re.match(r"model_(\d+)\.pt$", f.name)
        if m and (p / f"meta_{m.group(1)}.json").exists():
            best = max(best or 0, int(m.group(1)))
    if best is None:
        raise MergeRefused(f"{p}: no model_<N>.pt with its meta_<N>.json")
    return p / f"model_{best:06d}.pt", p / f"meta_{best:06d}.json", p


def file_sha(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def _registry_sha(folder):
    p = Path(folder) / REGISTRY
    return file_sha(p) if p.exists() else None


def check_same(sds, names=None):
    """None when the state dicts share tensor names (prefix aside) and shapes, else the first difference as text."""
    names = names or [f"model {i + 1}" for i in range(len(sds))]
    ref = {_key(k): tuple(v.shape) for k, v in sds[0].items()}
    for sd, name in zip(sds[1:], names[1:]):
        got = {_key(k): tuple(v.shape) for k, v in sd.items()}
        if set(got) != set(ref):
            extra, miss = sorted(set(got) - set(ref)), sorted(set(ref) - set(got))
            return f"{name}: tensor names differ from {names[0]} (extra {extra[:3]}, missing {miss[:3]})"
        for k, s in ref.items():
            if got[k] != s:
                return f"{name}: {k} has shape {got[k]}, {names[0]} has {s}"
    return None


def average_state_dicts(sds, weights=None):
    """The weighted average of state dicts (weights normalised to sum 1; None: uniform). Float tensors are averaged in
    float32 and cast back to the first dict's dtype; any other tensor is the first dict's. Key names are the first
    dict's. Raises MergeRefused on a name or shape mismatch."""
    import torch
    if not sds:
        raise MergeRefused("nothing to merge")
    weights = [1.0] * len(sds) if weights is None else [float(w) for w in weights]
    if len(weights) != len(sds) or any(w < 0 for w in weights) or sum(weights) <= 0:
        raise MergeRefused(f"weights {weights}: one non-negative weight per model, not all zero")
    bad = check_same(sds)
    if bad:
        raise MergeRefused(bad)
    total = sum(weights)
    ws = [w / total for w in weights]
    by = [{_key(k): v for k, v in sd.items()} for sd in sds]
    out = {}
    for k, v in sds[0].items():
        kk = _key(k)
        if torch.is_tensor(v) and v.is_floating_point():
            acc = torch.zeros(v.shape, dtype=torch.float32)
            for w, d in zip(ws, by):
                acc += d[kk].detach().to("cpu", torch.float32) * w
            out[k] = acc.to(v.dtype)
        else:
            out[k] = v
    return out


def _arch(meta):
    return {k: meta.get(k) for k in ARCH_KEYS if k in meta}


def merge(models, out, step, name="", rpa=None, log=print):
    """models: [(path, weight)]. Writes the merged checkpoint into out (see the module doc). -> the manifest dict.
    Raises MergeRefused (nothing written) when the models differ or out is not a safe new folder."""
    import torch
    if len(models) < 2:
        raise MergeRefused("a merge needs two models or more")
    out = Path(out).resolve()
    srcs = [resolve(p) for p, _w in models]
    weights = [float(w) for _p, w in models]
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise MergeRefused(f"weights {weights}: non-negative, not all zero")
    installed = (Path(rpa or RPA_DEFAULT) / "nanochat_base" / "chatsft_checkpoints" / "d8").resolve()
    for mf, _meta, folder in srcs:
        if out == Path(folder).resolve():
            raise MergeRefused(f"the output {out} is an input folder: never written over")
    if out == installed:
        raise MergeRefused(f"the output {out} is the installed model's folder: a merge is never installed here")
    manifest = {"name": name, "step": int(step),
                "sources": [{"file": str(mf), "sha": file_sha(mf), "weight": round(w / sum(weights), 6)}
                            for (mf, _m, _f), w in zip(srcs, weights)]}
    model_f, meta_f = out / f"model_{int(step):06d}.pt", out / f"meta_{int(step):06d}.json"
    old = None
    if (out / MANIFEST).exists():
        try:
            old = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
        except ValueError:
            old = None
    if model_f.exists() or meta_f.exists():
        if old and old.get("sources") == manifest["sources"] and old.get("step") == manifest["step"] \
                and model_f.exists() and meta_f.exists():
            log(f"  {name or out.name}: already merged in {out}")
            return old
        raise MergeRefused(f"{model_f} exists and is not this merge: never overwritten (choose another --out/--step)")
    others = [f for f in out.glob("model_*.pt")] if out.is_dir() else []
    if others:
        raise MergeRefused(f"{out} already holds {others[0].name}: use a new folder")
    metas = [json.loads(Path(m).read_text(encoding="utf-8")) for _f, m, _d in srcs]
    for (mf, _m, _d), meta in zip(srcs[1:], metas[1:]):
        if _arch(meta) != _arch(metas[0]):
            raise MergeRefused(f"{mf}: model config in its meta differs from {srcs[0][0]}")
    regs = {_registry_sha(d) for _f, _m, d in srcs} - {None}
    if len(regs) > 1:
        raise MergeRefused("the models' action token registries (action_tokens.json) differ")
    # one model at a time in memory besides the running sum
    first = torch.load(str(srcs[0][0]), map_location="cpu", weights_only=True)
    total = sum(weights)
    acc = {}
    for k, v in first.items():
        if torch.is_tensor(v) and v.is_floating_point():
            acc[k] = v.detach().to(torch.float32) * (weights[0] / total)
    for (mf, _m, _d), w in zip(srcs[1:], weights[1:]):
        sd = torch.load(str(mf), map_location="cpu", weights_only=True)
        bad = check_same([first, sd], [str(srcs[0][0]), str(mf)])
        if bad:
            raise MergeRefused(bad)
        by = {_key(k): v for k, v in sd.items()}
        for k in acc:
            acc[k] += by[_key(k)].detach().to(torch.float32) * (w / total)
        del sd, by
    merged = {k: (acc[k].to(v.dtype) if k in acc else v) for k, v in first.items()}
    bad = [k for k, v in merged.items() if torch.is_tensor(v) and v.is_floating_point()
           and not bool(torch.isfinite(v).all())]
    if bad:
        raise MergeRefused(f"the average has nan / inf in {bad[:3]}")
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(metas[0], step=int(step), install_step=int(step), merge=manifest)
    tmp = model_f.with_name(model_f.name + ".tmp")
    torch.save(merged, str(tmp))
    os.replace(tmp, model_f)
    meta_f.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    reg = Path(srcs[0][2]) / REGISTRY
    if reg.exists():
        (out / REGISTRY).write_bytes(reg.read_bytes())
    manifest["floats_averaged"] = len(acc)
    manifest["kept_from_first"] = len(merged) - len(acc)
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"  {name or out.name}: {len(models)} models averaged ({len(acc)} float tensors) -> {model_f}")
    return manifest


def parse_model(v):
    if "=" in v:
        p, w = v.rsplit("=", 1)
        try:
            return p, float(w)
        except ValueError:
            pass
    return v, 1.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="checkpoint folder or model_<N>.pt [=WEIGHT]")
    ap.add_argument("--out", required=True, help="a new folder for the merged checkpoint")
    ap.add_argument("--step", type=int, default=90001, help="the merged model's step number (default 90001)")
    ap.add_argument("--name", default="")
    ap.add_argument("--rpa", default=str(RPA_DEFAULT))
    a = ap.parse_args(argv)
    try:
        merge([parse_model(m) for m in a.model], a.out, a.step, a.name, a.rpa)
    except MergeRefused as e:
        print(f"REFUSED: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
