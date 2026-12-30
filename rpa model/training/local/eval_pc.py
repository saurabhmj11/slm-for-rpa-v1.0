"""Score a newly trained model against the one the assistant uses now, the way Colab cell 8 scores the full
assistant, and install the new one only if it is better.

    python eval_pc.py --rpa DIR --new FOLDER --data DIR [--per-set 6] [--minutes 60] [--install]

--new: the folder with the new model_<N>.pt + meta_<N>.json (train_pc.py's last chunk, or Drive's newest model).
--data: the rendered data it was trained on (sft_render): its catalog.jsonl and examples.jsonl are the new model's
context (the same files the server uses). The installed model is scored with what the assistant gives it now
(rpa/sft/catalog.jsonl, and examples.jsonl beside it when there is one, else plain prompts).

Test sets (rpa/eval): set 1-3 (plain_requests*.jsonl: right = verified flow with the must actions in order) and the
beginner set (beginner_requests.jsonl, eval/beginner_score.py: a flow when one can be built, a question about the
missing detail when only the user knows it). Each request goes through the full assistant (serving/ooa_server.Router
with the catalog lock, repair, verify and up to --retries self-corrections, as in cell 8). On a CPU a request takes
from seconds to a few minutes, so a sample is scored: --per-set requests of each set (the same ones for both models,
spread evenly over the set, taken in turn from each set) and at most --minutes per model; the comparison uses the
requests both models finished. Scores of the installed model are cached (local_run/eval_cache.json).

Better = more requests right in total, ties broken by more verified flows. The reference is the installed model, or,
when the run (--run-state) started from a model that is not the installed one (a refine / top-up / RL of Drive's
newer model, e.g. the Colab v5, while the PC has an older one or none), that start model: the new model must beat it
(and the installed one). When it does not, the start model is installed instead if it beats the installed one. Install: the old model and its catalog /
examples move to nanochat_base/old_model_<date>; the new model goes to nanochat_base/chatsft_checkpoints/d8 and its
catalog.jsonl + examples.jsonl to rpa/sft/ (where assistant/app.py and start_assistant.bat read them, so the app
uses the context + plan format). History: nanochat_base/topup_history.jsonl.

The pack's render_report.json (the render settings the server reads beside examples.jsonl: context version, context
budget, ...) goes to rpa/sft/ with the catalog and examples, so the app gives the installed model the context it was
scored with. Split task: a model trained with a recipe that teaches it (train_pc.py marks its meta ooa_local.split_task)
is scored and installed with settings.split = true in that report (Router.supports_split: the server may ask the
model itself to split a long request); for every other model the report is copied as it is.

Two GPUs (Kaggle T4 x2): --gpus N or OOA_GPUS=N scores each model with N processes at once, one per GPU, merged
into the same answer files and numbers as one process (training/local/gpu_shards.py; every run_scoring user gets it
from OOA_GPUS). Unset or 1, or fewer than 2 GPUs found: one process, exactly as before.

A model whose weights are not all finite (nan / inf: a run that went unstable) is never scored or installed: the new
model is checked first (refused with the reason, exit code 2), a broken start model is left out of the comparison
and never installed instead, and a broken installed model is not a reference (any finite better model replaces it).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent.parent / "assistant"))
from model_backend import tokenizer_problem                    # noqa: E402  (a model and the tokenizer it needs)
SETS = [("plain_requests.jsonl", "set 1"), ("plain_requests_2.jsonl", "set 2"),
        ("plain_requests_3.jsonl", "set 3"), ("beginner_requests.jsonl", "beginner"),
        ("compose_requests.jsonl", "composed"),
        ("gold_requests.jsonl", "gold")]          # real requests with flows people checked (training/gold_set.py)     # long processes from family pairs never composed in training


def recall_in_order(need, got):
    """Share of the needed actions the flow has in order (longest common subsequence / needed; a list entry accepts
    any one of its ids): partial credit next to the all-or-nothing "right"."""
    need = [n for n in need if isinstance(n, (str, list))]
    if not need:
        return 1.0
    prev = [0] * (len(got) + 1)
    for a in need:
        cur = [0]
        for j, g in enumerate(got):
            hit = (g in a) if isinstance(a, list) else (a == g)
            cur.append(prev[j] + 1 if hit else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1] / len(need)


def weights_problem(d8, step):
    """None when model_<step>.pt in d8 is fine (or cannot be checked here), else the names of its tensors with
    nan / inf, as text."""
    from train_pc import model_health
    status, names = model_health(d8, step)
    return None if status != "broken" else names


def newest(d):
    best = None
    for f in Path(d).glob("model_*.pt") if Path(d).exists() else []:
        m = re.match(r"model_(\d+)\.pt$", f.name)
        if m and (Path(d) / f"meta_{m.group(1)}.json").exists():
            best = max(best or 0, int(m.group(1)))
    return best


def sample_rows(eval_dir, per_set):
    """[(id, set label, row)] taken in turn from each set, per_set from each (0 = all), spread evenly."""
    per = []
    for name, label in SETS:
        p = Path(eval_dir) / name
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        n = len(rows) if per_set <= 0 else min(per_set, len(rows))
        idx = sorted({int(i * len(rows) / n) for i in range(n)})
        per.append([(f"{label}:{i}", label, rows[i]) for i in idx])
    out = []
    for k in range(max((len(x) for x in per), default=0)):
        out += [x[k] for x in per if k < len(x)]
    return out


def file_id(p):
    p = Path(p)
    if not p.exists():
        return "-"
    st = p.stat()
    return f"{p.name}:{st.st_size}:{int(st.st_mtime)}"


def content_id(p):
    """A file's content hash (line endings ignored), or "-"."""
    p = Path(p)
    if not p.exists():
        return "-"
    return hashlib.sha1(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


# ---------------------------------------------------------------------------------- scoring (one model per process)
def save_answers(path, out):
    """The answer file (json, indent 1; the same text as before), replaced in one step: a scorer killed while writing
    (a time-budget stop, a notebook's hard limit) leaves its last whole file, never a cut one (gpu_shards.fold would
    read a cut worker file as empty). Where the rename is refused (Windows: the file held open by another program),
    written in place as before."""
    path = Path(path)
    text = json.dumps(out, indent=1)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        path.write_text(text, encoding="utf-8")


def score_main(a):
    """Load one model, run the rows through the full assistant, write {id: result} to --out as it goes."""
    rpa = Path(a.rpa)
    for p in (rpa / "training", rpa / "serving", rpa / "assistant", rpa / "eval"):
        sys.path.insert(0, str(p))
    try:
        import rustbpe  # noqa: F401  (nanochat imports it at the top; only tokenizer training uses it)
    except ImportError:                                  # a venv without the Rust build (training/soup)
        sys.modules["rustbpe"] = types.ModuleType("rustbpe")
    import torch
    import ooa_server as S
    import ooa_reward as RW
    import beginner_score as B
    from model_backend import NanochatLocal
    torch.set_num_threads(a.threads or os.cpu_count() or 4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nano = os.environ.get("OOA_EVAL_NANOCHAT") or str(rpa / "nanochat")       # --nanochat
    local = NanochatLocal(a.model_root, nano, source="sft", device=dev, catalog=a.catalog)
    router = S.Router(a.catalog, a.platform, S.Policy(allow_escalation=False, local_retries=a.retries), local, None,
                      a.examples or None, a.format)
    rows = json.loads(Path(a.rows).read_text(encoding="utf-8"))
    out = json.loads(Path(a.out).read_text(encoding="utf-8")) if Path(a.out).exists() else {}
    end = time.time() + a.minutes * 60
    print(f"  {a.name}: step {local.info.get('step')} | mode {MODE or 'none'} | prompts {router.format()} | trained window "
          f"{local.info.get('trained_window')} | {len(rows)} requests, at most {a.minutes:g} min", flush=True)

    def actions(t):
        return RW.actions_of(json.loads(t))
    for rid, label, row in rows:
        if rid in out:
            continue
        if time.time() > end:
            print(f"  {a.name}: time limit reached", flush=True)
            break
        t0 = time.time()
        try:
            res = router.run(row["prompt"], mode=MODE)
        except Exception as ex:                                  # a crash counts as a wrong answer, never stops
            res = {"verified": False, "error": str(ex)[:200]}
        if "kind" in row:
            sc = B.score_router(row, res, actions)
            right, outcome = bool(sc["right"]), sc["outcome"]
        else:
            got = actions(res["flow"]) if res.get("verified") else []
            right, outcome = bool(res.get("verified")) and B.in_order(row["must"], got), ""
        got = actions(res["flow"]) if res.get("verified") else []
        rec = round(recall_in_order(row.get("must") or [], got), 3) if row.get("must") else None
        out[rid] = {"set": label, "right": right, "verified": bool(res.get("verified")), "outcome": outcome,
                    "seconds": round(time.time() - t0, 1), "actions": got,
                    "calls": len(res.get("attempts") or []), "mode": res.get("mode"), "recall": rec,
                    # why each generation stopped: "end", "max_tokens" (cut by the window's answer budget), "loop: ..."
                    "stops": [str(t.get("stop")) for t in res.get("attempts") or [] if isinstance(t, dict) and t.get("stop")],
                    "question": (res.get("question") or "")[:120],
                    "split": len(res.get("split") or [])}        # jobs the request was answered as (0: whole)
        save_answers(a.out, out)
        print(f"  {a.name}: {'OK   ' if right else ('VALID' if res.get('verified') else 'FAIL ')} {out[rid]['seconds']:>6}s "
              f"{label:8s} {row['prompt'][:60]}", flush=True)
    return 0


def beats(newsum, oldsum, margin=0):
    """(right, verified) newsum better than oldsum: more right (at least margin more when margin > 0), ties broken by
    more verified. No reference (right -1): better."""
    if oldsum[0] < 0:
        return True
    if margin > 0:
        return newsum[0] >= oldsum[0] + margin
    return tuple(newsum) > tuple(oldsum)


def decide(rounds, ref, margin=0):
    """rounds: [(sums {label: (right, verified)}, new (right, verified), both ids)] one per scoring run. Better only
    when the new model beats the reference, and the installed model too, in EVERY run (and every run finished
    requests)."""
    return bool(rounds) and all(
        bool(b) and beats(n, sm.get(ref, (-1, -1)), margin) and
        ("installed model" not in sm or ref == "installed model" or beats(n, sm["installed model"], margin))
        for sm, n, b in rounds)


SEED_STEP = 100000          # --repeat: run k adds k x this to every sampling seed (OOA_SEED_OFFSET)


# the mode requests are scored in: the app's own (auto: ultra for a long process, which runs the step builder).
# OOA_EVAL_MODE=none scores the settings before modes (how every score before this change was made).
MODE = None if os.environ.get("OOA_EVAL_MODE", "auto") == "none" else os.environ.get("OOA_EVAL_MODE", "auto")


def score_cmd(head, rpa, name, model_root, catalog, examples, fmt, rows_f, minutes, retries, platform, out, threads):
    """The scoring process's argv: head is the script and its command ([eval_pc.py, "score"], or score_split's
    oracle scorer with its --jobs file), followed by eval_pc score's arguments."""
    return [sys.executable, "-u"] + [str(h) for h in head] + [
        "--rpa", str(rpa), "--name", name,
        "--model-root", str(model_root), "--catalog", str(catalog), "--examples", str(examples or ""), "--format", fmt,
        "--rows", str(rows_f), "--minutes", str(minutes), "--retries", str(retries), "--platform", str(platform),
        "--out", str(out), "--threads", str(threads)]


def run_scoring(rpa, name, model_root, catalog, examples, fmt, rows, minutes, retries, platform, out, threads=0,
                head=None):
    """Score rows in a scoring process (resumable: out keeps the answers). OOA_GPUS=N (2+, with 2+ GPUs visible):
    N processes, one per GPU, merged into the same out (gpu_shards.py); unset or 1: one process, as always."""
    import gpu_shards as G
    head = list(head) if head else [str(HERE / "eval_pc.py"), "score"]
    rows_f = Path(out).with_suffix(".rows.json")
    rows_f.write_text(json.dumps(rows), encoding="utf-8")
    d8 = Path(model_root) / "chatsft_checkpoints" / "d8"
    step = newest(d8)
    sig = G.signature(head[1] if len(head) > 1 else "score", name, fmt, retries,
                      d8 / f"model_{step:06d}.pt" if step is not None else None)
    G.fold(out, rows, sig)           # answers of GPU workers cut off with a session (no shard folder: nothing done)
    devices = G.plan()
    if devices:
        res, failed = G.run_sharded(
            lambda rf, af, th, nm: score_cmd(head, rpa, nm, model_root, catalog, examples, fmt, rf, minutes, retries,
                                             platform, af, th),
            rows, out, devices, threads, sig, name)
        if failed:                   # a worker crashed: what was answered is kept, never a result to decide on
            raise ScoringStopped(name, failed[0][1], len(res))
        return res
    cmd = score_cmd(head, rpa, name, model_root, catalog, examples, fmt, rows_f, minutes, retries, platform, out,
                    threads)
    r = subprocess.run(cmd, env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"))
    res = _read_scores(out)
    if r.returncode != 0:            # crashed or stopped: never a result to decide on (the time limit exits 0)
        raise ScoringStopped(name, r.returncode, len(res))
    return res


class ScoringStopped(SystemExit):
    def __init__(self, name, code, done):
        super().__init__(f"scoring {name} stopped (exit {code}) after {done} request(s): the scores so far are kept; "
                         "run again to continue")


def _read_scores(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else {}
    except ValueError:                # a file cut off by a crash
        return {}


def stop_counts(res, ids):
    """(answers with a generation cut at the token budget, answers with a generation stopped as a loop) among ids;
    rows scored before stops were recorded count as neither."""
    cut = sum(1 for i in ids if any(s == "max_tokens" for s in res[i].get("stops") or []))
    loop = sum(1 for i in ids if any(s.startswith("loop") for s in res[i].get("stops") or []))
    return cut, loop


def summarize(res, ids):
    by, rc = {}, {}
    for i in ids:
        r = res[i]
        s = by.setdefault(r["set"], [0, 0, 0])
        s[0] += r["right"]
        s[1] += r["verified"]
        s[2] += 1
        if r.get("recall") is not None:
            rc.setdefault(r["set"], []).append(r["recall"])
    right = sum(v[0] for v in by.values())
    ver = sum(v[1] for v in by.values())
    text = " | ".join(f"{k}: {v[0]}/{v[2]} right ({v[1]} verified"
                      + (f", {100 * sum(rc[k]) / len(rc[k]):.0f}% of needed actions" if rc.get(k) else "") + ")"
                      for k, v in by.items())
    return right, ver, text


# ---------------------------------------------------------------------------------- install
REPORT = "render_report.json"


def model_splits(meta):
    """True when a model's meta says it was trained on the split task (train_pc.mark_split_task)."""
    loc = meta.get("ooa_local") if isinstance(meta, dict) else None
    return bool(isinstance(loc, dict) and loc.get("split_task") is True)


def pack_splits(examples):
    """What the server reads (Router.supports_split, without a backend that says): the render_report.json beside the
    examples file has settings.split true or totals.split above 0."""
    if not examples:
        return False
    try:
        r = json.loads((Path(examples).resolve().parent / REPORT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    st, tot = (r.get("settings"), r.get("totals")) if isinstance(r, dict) else (None, None)
    n = tot.get("split", 0) if isinstance(tot, dict) else 0
    return bool(isinstance(st, dict) and st.get("split") is True) or (isinstance(n, int) and n > 0)


def write_report(data, dst_dir, split):
    """The training data's render_report.json into dst_dir (the pack beside its examples.jsonl). split: settings.split
    = true is written in the copy (a model that learned the split task; the data folder's own report is never changed,
    so a model trained on it without that recipe gets no flag). Without a report in data: none for an ordinary model
    (as before), a minimal one that says split for a split model."""
    src = Path(data) / REPORT
    dst = Path(dst_dir) / REPORT
    if not split:
        if src.exists():
            shutil.copy2(src, dst)
        else:
            dst.unlink(missing_ok=True)       # never another model's report beside this model's examples
        return dst if src.exists() else None
    try:
        rep = json.loads(src.read_text(encoding="utf-8")) if src.exists() else {}
    except ValueError:
        rep = {}
    rep = rep if isinstance(rep, dict) else {}
    rep.setdefault("settings", {})["split"] = True
    dst.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return dst


def split_pack(data, dst_dir):
    """The new model's pack for scoring when it learned the split task: data's catalog and examples (hard links when
    the drive allows, else copies: the same name, size and time, so the score cache key stays what it would be) and a
    render_report.json that says split. -> (catalog, examples)."""
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("catalog.jsonl", "examples.jsonl"):
        (dst / f).unlink(missing_ok=True)
        try:
            os.link(Path(data) / f, dst / f)
        except OSError:
            shutil.copy2(Path(data) / f, dst / f)
    write_report(data, dst, True)
    return dst / "catalog.jsonl", dst / "examples.jsonl"


def current_pack(rpa):
    """What the assistant uses now: (model root, catalog, examples or None, prompt format)."""
    rpa = Path(rpa)
    cat = rpa / "sft" / "catalog.jsonl"
    cat = cat if cat.exists() else rpa / "data" / "catalog" / "catalog.jsonl"
    ex = cat.parent / "examples.jsonl"
    return rpa / "nanochat_base", cat, (ex if ex.exists() else None), ("context" if ex.exists() else "plain")


def install(rpa, new_dir, new_step, data, info, stamp, log=print):
    rpa, data = Path(rpa), Path(data)
    base = rpa / "nanochat_base"
    d8 = base / "chatsft_checkpoints" / "d8"
    keep = base / f"old_model_{stamp}"
    old = newest(d8)
    final_step = info.get("install_step") or new_step
    if d8.exists() and any(d8.iterdir()):
        keep.mkdir(parents=True, exist_ok=True)
        for f in d8.iterdir():
            if re.match(r"(model|meta|optim)_\d+", f.name) or f.name == "action_tokens.json":   # v7: its registry
                shutil.move(str(f), keep / f.name)
        for f in ("catalog.jsonl", "examples.jsonl", REPORT):
            if (rpa / "sft" / f).exists():
                shutil.copy2(rpa / "sft" / f, keep / f)
        log(f"  the previous model (step {old}) and its catalog / examples are kept in {keep}")
    d8.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(new_dir) / f"model_{new_step:06d}.pt", d8 / f"model_{final_step:06d}.pt")
    if (Path(new_dir) / "action_tokens.json").exists():          # v7: the registry the weights were saved with
        shutil.copy2(Path(new_dir) / "action_tokens.json", d8 / "action_tokens.json")
    m = json.loads((Path(new_dir) / f"meta_{new_step:06d}.json").read_text(encoding="utf-8"))
    m["step"] = final_step
    m.setdefault("ooa_local", {}).update(info, installed=stamp)
    (d8 / f"meta_{final_step:06d}.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    (rpa / "sft").mkdir(exist_ok=True)
    for f in ("catalog.jsonl", "examples.jsonl"):           # the model pack: the context the model was trained with
        shutil.copy2(data / f, rpa / "sft" / f)
    # its render settings beside them (the server reads context version, context budget and the split flag there)
    write_report(data, rpa / "sft", model_splits(m))
    tok = info.get("tokenizer")
    if tok and Path(tok).exists():                 # the model's own tokenizer (v6: another one than the old model's)
        for f in ("tokenizer.pkl", "token_bytes.pt", "tokenizer_card.json", "action_tokens.json"):   # v7: + registry
            dst = base / "tokenizer" / f
            if not (Path(tok) / f).exists():
                if dst.exists():                   # a card of the tokenizer being replaced
                    keep.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dst), keep / f)
                continue
            if not dst.exists() or dst.read_bytes() != (Path(tok) / f).read_bytes():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    keep.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst, keep / f)
                shutil.copy2(Path(tok) / f, dst)
    log(f"  INSTALLED model_{final_step:06d}.pt + {rpa / 'sft'}/catalog.jsonl, examples.jsonl, {REPORT}"
        + (" (split task: on)" if model_splits(m) else "") + ". Restart the assistant to use it.")
    return d8 / f"model_{final_step:06d}.pt"


def here_path(rpa, p):
    """A path a run's state.json holds, on this machine (train_pc.here_path): as it is when it exists, else the same
    place in this machine's "rpa model" when it exists there (the state was written on another machine)."""
    q = Path(p)
    if q.exists():
        return q
    parts = [x for x in re.split(r"[\\/]+", str(p)) if x]
    if "rpa model" in parts:
        i = len(parts) - 1 - parts[::-1].index("rpa model")
        m = Path(rpa).joinpath(*parts[i + 1:])
        if m.exists():
            return m
    return q


def start_pack(rpa, st, data, tok):
    """The model a training run started from, as a pack to score (root, catalog, examples, format, step), when it is
    not the installed model: a refine / top-up / RL of Drive's newest model (train_data/drive_model) while the PC has
    nothing installed or an older model. It is scored with the run's own catalog and examples (the context it was
    trained with). None when the run started from the installed model (then the installed one is the reference)."""
    rpa = Path(rpa)
    if not st.get("start") or st.get("mode") in ("full", "colab"):
        return None
    sroot = Path(st["start"])
    if sroot.resolve() == (rpa / "nanochat_base").resolve():
        return None
    sstep = newest(sroot / "chatsft_checkpoints" / "d8")
    if sstep is None or not (Path(data) / "catalog.jsonl").exists():
        return None
    if not (sroot / "tokenizer" / "tokenizer.pkl").exists():
        shutil.copytree(tok, sroot / "tokenizer", dirs_exist_ok=True)
    ex = Path(data) / "examples.jsonl"
    return sroot, Path(data) / "catalog.jsonl", (ex if ex.exists() else None), "context", sstep


def score_cached(rpa, label, root, cat, ex, fmt, step, rows, ids, a, platform, work):
    """Scores of a model that is not new (installed / start), cached in local_run/eval_cache.json by model file,
    catalog, examples, prompt format, retries and the repair code (flow refiner on / off): a code change rescores."""
    cache_f = Path(rpa) / "local_run" / "eval_cache.json"
    parts = [file_id(Path(root) / "chatsft_checkpoints" / "d8" / f"model_{step:06d}.pt"),
             file_id(cat), file_id(ex) if ex else "-", fmt, a.retries]
    refine = Path(rpa) / "training" / "flow_refine.py"
    if refine.exists():          # older caches (no refiner) keep their key; with it, its code and switch count too
        parts += [content_id(refine), content_id(Path(rpa) / "training" / "repair.py"), os.environ.get("OOA_REFINE", "1")]
    layers = [Path(rpa) / "training" / "companion_hints.py", Path(rpa) / "training" / "action_graph.py"]
    if any(p.exists() for p in layers):      # the prompt layers (hints, action graph): their code, data and switches
        parts += [content_id(p) for p in layers] + [content_id(Path(rpa) / "data" / "action_graph.json"),
                  content_id(Path(rpa) / "serving" / "ooa_server.py"),
                  os.environ.get("OOA_HINTS", "1"), os.environ.get("OOA_GRAPH", "1")]
    if os.environ.get("OOA_STEADY", "0") == "1" or os.environ.get("OOA_SEED_OFFSET", "0") not in ("", "0"):
        parts += ["steady", os.environ.get("OOA_STEADY", "0"), "seed", os.environ.get("OOA_SEED_OFFSET", "0")]
    split = os.environ.get("OOA_SPLIT", "")
    if split not in ("0", "1"):           # unset: the server's own default (Policy.split_request, on since 11 Dec)
        split = "default"
    if split != "0":                      # job by job: the splitter's code changes answers (ooa_server.py is keyed above)
        parts += ["split", split, content_id(Path(rpa) / "serving" / "request_split.py")]
    else:
        parts += ["split", "0"]
    if pack_splits(ex):              # the model splits requests itself: never mixed with its scores without that
        parts += ["split_task", "1"]
    if os.environ.get("OOA_SELFCHECK", "") == "1":   # the serving self-check on: its code and frozen pair table count
        parts += ["selfcheck", content_id(Path(rpa) / "serving" / "self_check.py"),
                  content_id(Path(rpa) / "data" / "self_check_pairs.json"),
                  content_id(Path(ex).parent / "self_check_pairs.json") if ex else "-"]
        if os.environ.get("OOA_SELFCHECK_PAIRS", ""):  # a table given by path (round 3's selfcheck stage)
            parts += ["pairs_env", content_id(os.environ["OOA_SELFCHECK_PAIRS"])]
    if os.environ.get("OOA_INT8", "0") == "1":     # int8 weights (assistant/quantize.py): never mixed with float scores
        parts += ["int8", os.environ.get("OOA_INT8_HEAD", "1"), content_id(Path(rpa) / "assistant" / "quantize.py")]
    # round 4 fix plan switches (serving/ooa_server.py): their default answers are keyed by the server's code above;
    # a run with one turned the other way never reuses those scores
    if os.environ.get("OOA_SPLIT_JOB_MODE", "fast") not in ("", "fast"):
        parts += ["split_job_mode", os.environ["OOA_SPLIT_JOB_MODE"]]
    if os.environ.get("OOA_REPAIR_CLOSE", "1") == "0":
        parts += ["repair_close", "0"]
    if os.environ.get("OOA_SPLIT_VARS", "selective") not in ("", "selective"):
        parts += ["split_vars", os.environ["OOA_SPLIT_VARS"]]
    if os.environ.get("OOA_STEP_PARTIAL", "1") == "0":
        parts += ["step_partial", "0"]
    if os.environ.get("OOA_LOOKUP", "") not in ("", "0"):     # copy decoding (assistant/constrained.py): kept apart
        parts += ["lookup", os.environ.get("OOA_LOOKUP"), os.environ.get("OOA_LOOKUP_K", "")]
    if MODE:                                 # scores in a mode (the app's) never mix with the old no-mode scores
        parts += ["mode", MODE, content_id(Path(rpa) / "serving" / "step_builder.py")]
    # the decoding code (catalog / name lock, guards): a changed lock changes every answer
    dec = [Path(rpa) / "assistant" / "constrained.py", Path(rpa) / "assistant" / "model_backend.py"]
    if all(p.exists() for p in dec):
        parts += ["decode"] + [content_id(p) for p in dec]
    # the server's own code and its imports (the flow format, reward, flow graph, step builder) and the step-path
    # switches, always: before they were keyed only beside the prompt layers / a mode, so a code change or an
    # OOA_STEP / OOA_STEP_ONLY run could reuse stale scores of the installed or start model (this rescores old caches
    # once)
    parts += ["server"] + [content_id(Path(rpa) / f) for f in
                           ("training/ooa_format.py", "training/ooa_reward.py", "serving/ooa_server.py",
                            "serving/flow_graph.py", "serving/step_builder.py")]
    parts += ["step", os.environ.get("OOA_STEP", ""), os.environ.get("OOA_STEP_ONLY", "0")]
    # the test requests themselves: ids are positions in their files, so a changed file never reuses old scores
    parts += ["sets"] + [content_id(Path(rpa) / "eval" / f) for f, _ in SETS]
    key = hashlib.sha1(json.dumps(parts).encode()).hexdigest()[:16]
    cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
    out_f = Path(work) / (label.replace(" ", "_") + ".json")
    out_f.write_text(json.dumps({k: v for k, v in cache.get(key, {}).items() if k in ids}), encoding="utf-8")
    try:
        res = run_scoring(rpa, label, root, cat, ex, fmt, rows, a.minutes, a.retries, platform, out_f, a.threads)
    finally:          # what was scored before a crash / stop is kept: a rerun scores only the rest
        cache = _read_scores(cache_f)
        cache[key] = dict(cache.get(key, {}), **_read_scores(out_f))
        cache_f.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        os.replace(tmp, cache_f)
    return res


def compare_main(a):
    rpa = Path(a.rpa).resolve()
    platform = Path(a.platform) if a.platform else rpa / "platform"
    st = json.loads(Path(a.run_state).read_text(encoding="utf-8")) if a.run_state and Path(a.run_state).exists() else {}
    for k in ("result", "data", "tokenizer", "start"):       # a run moved between the PC and a notebook: paths here
        if st.get(k):
            st[k] = str(here_path(rpa, st[k]))
    a.new = a.new or st.get("result")
    a.data = a.data or st.get("data")
    if not a.new or not a.data:
        raise SystemExit("give --new and --data, or --run-state of a finished training run")
    if st.get("finished"):
        print(f"note: this training run was already tested on {st['finished']}; testing it again")
    data = Path(a.data).resolve()
    new_dir = Path(a.new).resolve()
    nstep = newest(new_dir)
    if nstep is None:
        raise SystemExit(f"no model_<N>.pt + meta_<N>.json in {new_dir}")
    bad = weights_problem(new_dir, nstep)
    if bad:
        from train_pc import broken_message
        import sft_setup as T
        rpa_ = Path(a.rpa).resolve()
        drive_d8 = (rpa_ / "train_data" / "drive_model" / "chatsft_checkpoints" / "d8").resolve()
        why = (broken_message(rpa_, rpa_ / "train_data" / "drive_model", nstep, bad, "refine")
               if new_dir == drive_d8 else
               f"the new model ({new_dir}, step {nstep}) has broken weights (nan/inf) in: {T.short_list(bad)}")
        print(f"NOT TESTED, NOT INSTALLED: {why}")
        hist = rpa_ / "nanochat_base" / "topup_history.jsonl"
        hist.parent.mkdir(parents=True, exist_ok=True)
        with open(hist, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y%m%d_%H%M%S"), "new": str(new_dir), "new_step": nstep,
                                "broken": bad[:20], "installed": False}) + "\n")
        return 2
    work = rpa / "local_run" / "eval"
    shutil.rmtree(work, ignore_errors=True)
    (work / "new" / "chatsft_checkpoints" / "d8").mkdir(parents=True)
    for f in (f"model_{nstep:06d}.pt", f"meta_{nstep:06d}.json"):     # a model folder as NanochatLocal wants it
        shutil.copy2(new_dir / f, work / "new" / "chatsft_checkpoints" / "d8" / f)
    if (new_dir / "action_tokens.json").exists():                    # v7: the registry it was saved with (load_any)
        shutil.copy2(new_dir / "action_tokens.json", work / "new" / "chatsft_checkpoints" / "d8" / "action_tokens.json")
    if st.get("tokenizer") and not a.tokenizer:
        a.tokenizer = st["tokenizer"]
    nmeta = json.loads((new_dir / f"meta_{nstep:06d}.json").read_text(encoding="utf-8"))
    tok = Path(a.tokenizer) if a.tokenizer else next(
        (p for p in (new_dir.parent.parent / "tokenizer", rpa / "train_data" / "drive_model" / "tokenizer",
                     rpa / "nanochat_base" / "tokenizer")
         if (p / "tokenizer.pkl").exists() and tokenizer_problem(nmeta, p) is None), None)
    if tok is None:
        raise SystemExit("no tokenizer found for the new model (its pack must carry the tokenizer it was trained with)")
    if tokenizer_problem(nmeta, tok):
        raise SystemExit("NOT TESTED, NOT INSTALLED: " + tokenizer_problem(nmeta, tok))
    import sft_setup as _T
    if _T.v7_problem(nmeta, tok, new_dir):         # a v7 model: its tokenizer folder must hold its registry
        raise SystemExit("NOT TESTED, NOT INSTALLED: " + _T.v7_problem(nmeta, tok, new_dir))
    shutil.copytree(tok, work / "new" / "tokenizer")
    ncat, nex = data / "catalog.jsonl", data / "examples.jsonl"
    if model_splits(nmeta):                      # its pack says split (write_report), as it will once installed
        ncat, nex = split_pack(data, work / "new_pack")
        print("  the new model learned the split task: it is scored with settings.split in its render_report.json")
    rows = sample_rows(rpa / "eval", a.per_set)
    ids = [r[0] for r in rows]
    print(f"== scoring on {len(rows)} test requests ({a.per_set or 'all'} per set: sets 1-3 and the beginner set), "
          f"full assistant, at most {a.minutes:g} min per model")

    croot, ccat, cex, cfmt = current_pack(rpa)
    if a.current:                                 # another model folder than the installed one is the reference
        croot = Path(a.current).resolve()
        if newest(croot / "chatsft_checkpoints" / "d8") is None:
            raise SystemExit(f"--current: no model_<N>.pt + meta_<N>.json in {croot / 'chatsft_checkpoints' / 'd8'}")
    cstep = newest(croot / "chatsft_checkpoints" / "d8")
    packs = {}                                    # label -> (root, catalog, examples, format, step)
    if cstep is not None:
        cbad = weights_problem(croot / "chatsft_checkpoints" / "d8", cstep)
        if cbad:
            print(f"  note: the installed model (step {cstep}) has broken weights (nan/inf in {len(cbad)} tensors): it is "
                  "not a reference; a new model that works replaces it")
        else:
            packs["installed model"] = (croot, ccat, cex, cfmt, cstep)
    sp = start_pack(rpa, st, data, tok)
    if sp is not None and weights_problem(sp[0] / "chatsft_checkpoints" / "d8", sp[4]):
        print(f"  note: the model this run started from ({sp[0]}, step {sp[4]}) has broken weights (nan/inf): it is "
              "left out of the comparison and never installed")
        sp = None
    if sp is not None:
        # the run started from a model that is not the installed one (Drive's newest, e.g. the Colab v5, while the
        # PC still has an older model): the new model must beat THAT model, not only the older installed one
        packs["start model"] = sp
    ref = "start model" if "start model" in packs else ("installed model" if "installed model" in packs else None)
    def one_round(k):
        """Score every model once (round k: its own seed offset; cached apart) -> (sums, new sum, both, text)."""
        os.environ["OOA_SEED_OFFSET"] = str(k * SEED_STEP)
        tag = "" if k == 0 else f" #{k + 1}"
        scores = {}
        for label, (root, cat, ex, fmt, step) in packs.items():
            scores[label] = score_cached(rpa, label + tag, root, cat, ex, fmt, step, rows, ids, a, platform, work)
        # the new model is cached like the others (its copy keeps the file's size and time): a crash loses nothing
        new = score_cached(rpa, "new model" + tag, work / "new", ncat, nex, "context", nstep, rows, ids, a, platform,
                           work)
        return scores, new

    def report(k, scores, new, both):
        print(f"\n== results{' of run ' + str(k + 1) if a.repeat > 1 else ''} on the {len(both)} requests "
              f"{'all models' if packs else 'the new model'} finished" + (" in every run" if a.repeat > 1 else ""))
        sums = {}
        for label, (root, cat, ex, fmt, step) in packs.items():
            r_, v_, t_ = summarize(scores[label], both)
            sums[label] = (r_, v_)
            print(f"  {label} (step {step}, {fmt} prompts): {r_}/{len(both)} right, {v_} verified | {t_}")
        if not packs:
            print("  installed model: none")
        n_right, n_ver, n_text = summarize(new, both)
        print(f"  new model (step {nstep}): {n_right}/{len(both)} right, {n_ver} verified | {n_text}")
        for label, sc in list(scores.items()) + [("new model", new)]:
            cut, loop = stop_counts(sc, both)
            if cut or loop:
                print(f"    {label}: {cut} answer(s) cut at the token budget, {loop} stopped as a loop")
        return sums, (n_right, n_ver), both

    if a.steady:
        os.environ["OOA_STEADY"] = "1"
    raw = [one_round(k) for k in range(max(1, a.repeat))]
    os.environ.pop("OOA_SEED_OFFSET", None)
    # every run is judged on the SAME requests: those every model finished in every run (a run cut by --minutes
    # would otherwise be compared on fewer requests, where an absolute --margin means something else)
    both_all = [i for i in ids if all(i in new_ and all(i in sc for sc in sc_.values()) for sc_, new_ in raw)]
    full = [i for i in ids if raw[0][1].get(i) is not None]
    if a.repeat > 1 and len(both_all) < len(full):
        print(f"  note: only {len(both_all)} requests were finished by every model in every run: the runs are compared "
              "on those (raise --minutes for all)")
    rounds = [report(k, sc_, new_, both_all) for k, (sc_, new_) in enumerate(raw)]
    sums, (n_right, n_ver), both = rounds[0]
    o_right, o_ver = sums.get(ref, (-1, -1))
    better = decide(rounds, ref, a.margin)
    if a.repeat > 1:
        print(f"  over {len(rounds)} runs: new " + " / ".join(str(n[0]) for _, n, _ in rounds) + " right vs "
              + (ref or "-") + " " + " / ".join(str(sm.get(ref, (-1,))[0]) for sm, _, _ in rounds)
              + (f" (needed: +{a.margin} in every run)" if a.margin else " (needed: better in every run)"))
    if ref and packs:
        print(f"  compared with: the {ref}" + (" (where this run started: Drive's newer model)" if ref == "start model"
                                              else ""))
    if not both:
        print("  no request finished for every model: not installing (raise --minutes)")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rec = {"time": stamp, "new": str(new_dir), "new_step": nstep, "old_step": cstep, "requests": len(both),
           "compared_with": ref, "scores": {k: list(v) for k, v in sums.items()},
           "old_score": [o_right, o_ver], "new_score": [n_right, n_ver], "better": better, "installed": False,
           "steady": bool(a.steady), "margin": a.margin,
           "runs": [{"new": list(n), "ref": list(sm.get(ref, (-1, -1)))} for sm, n, _ in rounds]}
    if better and a.install:
        info = json.loads(a.info) if a.info else {}
        if st:
            info.update(mode=st.get("mode"), from_step=st.get("start_step"), steps=st.get("steps"),
                        install_step=st.get("install_step"), drive_origin=st.get("drive_origin"))
        info["tokenizer"] = str(tok)
        rec["installed"] = str(install(rpa, new_dir, nstep, data, info, stamp))
    elif better:
        print("  the new model is BETTER (not installed: --install not given)")
    else:
        print("  the new model is NOT better: it is not installed. It is kept in", new_dir)
        s_ = sums.get("start model")
        start_better = bool(s_) and decide([(sm, sm["start model"], b) for sm, _, b in rounds], "installed model",
                                           a.margin)          # the same rule: every run, the margin
        if a.install and s_ and both and start_better:
            # the start model (Drive's newer one) beats the older installed model: install it instead, so the PC
            # uses the Colab model and the next refine / RL starts from it
            sroot, _, _, _, sstep = packs["start model"]
            print("  the start model (Drive's newer one) " + ("is better than the installed one"
                  if "installed model" in sums else "is installed (this PC had no model yet)") + ": installing it instead")
            info = {"mode": "install", "drive_origin": st.get("drive_origin"), "tokenizer": str(tok)}
            rec["installed"] = str(install(rpa, sroot / "chatsft_checkpoints" / "d8", sstep, data, info, stamp))
            rec["installed_start_model"] = True
        elif packs:
            print("  the model in use stays")
    hist = rpa / "nanochat_base" / "topup_history.jsonl"
    hist.parent.mkdir(parents=True, exist_ok=True)
    with open(hist, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    if a.run_state and Path(a.run_state).exists():               # the training run is done: the next one starts fresh
        st = json.loads(Path(a.run_state).read_text(encoding="utf-8"))
        st["finished"], st["installed"] = stamp, rec["installed"]
        Path(a.run_state).write_text(json.dumps(st, indent=1), encoding="utf-8")
    shutil.rmtree(work / "new", ignore_errors=True)
    shutil.rmtree(work / "new_pack", ignore_errors=True)
    print(json.dumps({k: rec[k] for k in ("old_score", "new_score", "requests", "better", "installed")}))
    return 0


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace", line_buffering=True)
    except Exception:
        pass
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(HERE.parent.parent))
    ap.add_argument("--platform", default="")
    ap.add_argument("--retries", type=int, default=2, help="self-corrections per request (cell 8: 2)")
    ap.add_argument("--minutes", type=float, default=60, help="at most this long per model")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--gpus", default=None,
                    help="score on this many GPUs at once (one process per GPU, merged; default OOA_GPUS, else 1; "
                         "auto: every visible GPU). Fewer GPUs found: one process")
    if argv and argv[0] == "score":
        ap.add_argument("cmd")
        for k in ("--name", "--model-root", "--catalog", "--examples", "--format", "--rows", "--out"):
            ap.add_argument(k, default="")
        return score_main(ap.parse_args(argv))
    ap.add_argument("--new", default="", help="folder with the new model_<N>.pt + meta_<N>.json (default: the result "
                                              "in --run-state)")
    ap.add_argument("--data", default="", help="the rendered data the new model trained on (sft_render; default: "
                                               "the one in --run-state)")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--current", default="", help="model folder to compare with (default: the installed one, "
                                                  "<rpa>/nanochat_base); not with --install")
    ap.add_argument("--nanochat", default="", help="nanochat folder (default: <rpa>/nanochat)")
    ap.add_argument("--per-set", type=int, default=10, help="requests per test set (0 = all 139)")
    ap.add_argument("--install", action="store_true", help="install the new model when it is better")
    ap.add_argument("--steady", action="store_true",
                    help="no wall-clock limits while scoring (OOA_STEADY): the same model gives the same answers")
    ap.add_argument("--repeat", type=int, default=1,
                    help="score every model this many times with other seeds; better only when better in every run")
    ap.add_argument("--margin", type=int, default=0,
                    help="better only with at least this many more right answers (in every run)")
    ap.add_argument("--info", default="", help="JSON added to the installed meta (ooa_local)")
    ap.add_argument("--run-state", default="", help="train_pc.py's state.json, marked finished afterwards")
    a = ap.parse_args(argv)
    if a.gpus is not None:            # run_scoring reads OOA_GPUS (every scorer of this process)
        os.environ["OOA_GPUS"] = str(a.gpus)
    if a.current and a.install:
        ap.error("--install replaces <rpa>/nanochat_base: it cannot be combined with --current")
    if a.nanochat:                    # read by the scoring processes
        os.environ["OOA_EVAL_NANOCHAT"] = str(Path(a.nanochat).resolve())
    return compare_main(a)


if __name__ == "__main__":
    sys.exit(main())
