"""GPU confirm kit for the v7 recipe (DESIGN_V7 section 12): shape C trained twice at the same token budget on the
owner's own data, (a) baseline = V7Config defaults, (b) RECIPE (SwiGLU, NoPE every 4th layer, training-only MTP),
then one comparison table and an ADOPT / DROP line. Everything is trained from scratch here; no outside weights.

    python training/v7/gpu_confirm.py --rpa DIR check                  what it found, the plan, the hour estimate
    python training/v7/gpu_confirm.py --rpa DIR measure                10 steps of each arm on this GPU: tok/s, memory,
                                                                       the real hours for --tokens (keeps nothing)
    python training/v7/gpu_confirm.py --rpa DIR run [--tokens N | --hours H] [--arms baseline,recipe]
    python training/v7/gpu_confirm.py --rpa DIR compare                the table and the verdict of finished arms

Data (defaults under --rpa; each can be given explicitly):
  --rows       the rendered OOA rows: train_data/sft_render/*_train.jsonl, train_flows.jsonl, synth_pattern.jsonl
  --text       plain-text shards (parquet, column "text"): the first two of
               local_run/pretrain/base/base_data_climbmix/shard_*.parquet (the v6 pretraining shards)
  --tokenizer  the 16,384-token v6 tokenizer folder: local_run/pretrain/base/tokenizer, train_data/base_v6/tokenizer
               or nanochat_base/tokenizer
  --registry   data/catalog/action_tokens.json
The rows are prepared once (ablate.py prep: 2,048-token rows, one conversation each, filled with plain-text
documents; half the conversations without their plan) into local_run/v7_confirm/data.pt; the last --n-eval
conversations with a flow are held out (E1 with the plan, E2 without it).

Each arm (ablate.py train on the GPU: nanochat's MuonAdamW, warmup, linear warmdown, clipping 1.0, bf16 on RTX 30xx /
40xx, float16 + GradScaler on a T4) writes local_run/v7_confirm/runs/<arm>_s<seed>.json; an arm whose json exists for
the same budget is not trained again, so `run` resumes arm by arm (a Colab session can do one arm per session:
--arms baseline, then --arms recipe). `compare` writes report.txt and report.json there: send those two files back.

Metrics (held-out rows, teacher-forced unless "gen"): flow action accuracy E1 / E2 (next-action-token accuracy inside
the flow JSON: the deciding metric), answer loss E1 (cross-entropy over the assistant tokens), JSON accuracy E1
(structure and punctuation tokens of the flow), and greedy generation (E2): JSON parses, action sequence exact.

Verdict (section 12): the recipe is ADOPTED when its flow action accuracy (mean of E1 and E2) beats the baseline by at
least --margin points (default 1.0) and its JSON accuracy is not lower by more than 0.5 points; otherwise it is
DROPPED as a whole and the next run drops one option at a time in the order SwiGLU, NoPE, MTP (arms no_swiglu,
no_nope, no_mtp; the finished baseline and recipe runs are reused). With drop-one arms present each option gets its
own KEEP / DROP line.

Hours (estimates from the RTX 4060 anchor in config.estimate, FLOPs-scaled, x1.0-1.33): 100M tokens per arm is about
1.5-2.0 h for the baseline and 1.7-2.3 h for the recipe, plus about 15 min of preparation and 10 min of eval per arm:
3.7-4.8 h for one night. `measure` (2 minutes) gives this GPU's real numbers; `--hours H` sizes the budget to fit.

Round 2 (not implemented; future work): Canon layers, Peri-LN, attention sink, value residual / LAuReL, looped core,
Muon tuning, ReLU^2 sparsity. Each goes into V7Config as an option that is off by default (the model with it off is
the same bit for bit, meta round trip, decode_step == forward in test_v7.py); then it is one more arm here:
--arms baseline,recipe,canon --arm canon='{"mlp": "swiglu", "nope_every": 4, "mtp_depth": 1, "canon": true}'.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
REPO = TRAINING.parent
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))

from v7.config import RECIPE, make_config, estimate, param_counts  # noqa: E402  (standard library only)

SHAPE = "C"
SEQ = 2048
ORDER = ("mlp", "nope_every", "mtp_depth")          # section 12: drop SwiGLU, then NoPE, then MTP
OPTION_NAME = {"mlp": "SwiGLU", "nope_every": "NoPE every 4th layer", "mtp_depth": "MTP (training only)"}


def arm_opts(extra=None):
    """name -> V7Config options on top of shape C."""
    arms = {"baseline": {}, "recipe": dict(RECIPE)}
    for k in ORDER:
        arms["no_" + {"mlp": "swiglu", "nope_every": "nope", "mtp_depth": "mtp"}[k]] = \
            {kk: v for kk, v in RECIPE.items() if kk != k}
    arms.update(extra or {})
    return arms


def defaults(rpa):
    rpa = Path(rpa)
    rend = rpa / "train_data" / "sft_render"
    rows = sorted(str(p) for p in rend.glob("*_train.jsonl"))
    rows += [str(rend / n) for n in ("train_flows.jsonl", "synth_pattern.jsonl") if (rend / n).exists()]
    shards = sorted(glob.glob(str(rpa / "local_run" / "pretrain" / "base" / "base_data_climbmix" / "shard_*.parquet")))
    text = shards[:-1][:2] if len(shards) > 1 else shards           # 20,000 documents come from the first two
    tok = next((str(p) for p in (rpa / "local_run" / "pretrain" / "base" / "tokenizer",
                                 rpa / "train_data" / "base_v6" / "tokenizer", rpa / "nanochat_base" / "tokenizer")
                if (p / "tokenizer.pkl").exists() and (p / "token_bytes.pt").exists()), None)
    return {"rows": rows, "text": text, "tokenizer": tok,
            "registry": str(REPO / "data" / "catalog" / "action_tokens.json")}


def resolve(a):
    d = defaults(a.rpa)
    for k in ("rows", "text", "tokenizer", "registry"):
        if getattr(a, k) in (None, []):
            setattr(a, k, d[k])
    a.work = Path(a.work or Path(a.rpa) / "local_run" / "v7_confirm")
    a.data = str(a.work / "data.pt")
    a.runs = a.work / "runs"
    extra = {}
    for spec in a.arm or []:
        name, _, js = spec.partition("=")
        extra[name.strip()] = json.loads(js)
    a.all_arms = arm_opts(extra)
    a.arm_list = [x.strip() for x in a.arms.split(",") if x.strip()]
    bad = [x for x in a.arm_list if x not in a.all_arms]
    if bad:
        raise SystemExit(f"unknown arm(s) {bad}; known: {sorted(a.all_arms)} (or define one with --arm NAME=JSON)")
    return a


def problems(a):
    out = []
    if not a.rows and not os.path.exists(a.data):
        out.append("no rendered rows: train_data/sft_render/*_train.jsonl (run the render step) or --rows")
    if not a.text and not os.path.exists(a.data):
        out.append("no plain-text shards: local_run/pretrain/base/base_data_climbmix (pretrain_pc.py stage 1 or "
                   "data_pc.py) or --text")
    if not a.tokenizer:
        out.append("no v6 tokenizer folder (tokenizer.pkl + token_bytes.pt) or --tokenizer")
    if not os.path.exists(a.registry):
        out.append(f"no registry {a.registry}")
    if a.tokenizer and os.path.exists(a.registry):
        import pickle
        with open(os.path.join(a.tokenizer, "tokenizer.pkl"), "rb") as f:
            n = pickle.load(f).n_vocab
        want = json.load(open(a.registry))["base_vocab"]
        if n != want:
            out.append(f"the tokenizer in {a.tokenizer} has {n:,} tokens; the registry is for {want:,} (the v6 one)")
    return out


def setup_runtime(a):
    """Device and dtype BEFORE nanochat is imported (nanochat reads NANOCHAT_DTYPE at import)."""
    import torch
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.device.startswith("cuda"):
        cap = torch.cuda.get_device_capability()
        dt = "bfloat16" if cap >= (8, 0) else "float16"
        a.gpu = f"{torch.cuda.get_device_name()} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)"
    else:
        dt, a.gpu = "float32", "CPU"
    os.environ["NANOCHAT_DTYPE"] = os.environ.get("NANOCHAT_DTYPE") or dt
    if os.name == "nt" or a.no_compile_optimizer:
        # nanochat's optimizer step is @torch.compile; Windows has no compiler for it (as base_setup does)
        torch.compile = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
    nano = a.nanochat or os.environ.get("NANOCHAT_DIR") or str(Path(a.rpa) / "nanochat")
    if nano not in sys.path:
        sys.path.insert(0, nano)
    try:
        import nanochat.gpt  # noqa: F401
    except ImportError:
        raise SystemExit(f"nanochat is not importable from {nano}: give --nanochat <pinned nanochat folder>")
    return os.environ["NANOCHAT_DTYPE"]


def plan(a):
    rows = []
    for name in a.arm_list:
        opts = {k: v for k, v in a.all_arms[name].items() if k != "shape"}
        c = make_config(a.shape, None, sequence_len=a.seq, **opts)
        e = estimate(c, a.tokens, a.seq)
        rows.append((name, param_counts(c)["serving_total"], e))
    return rows


def train_args(a, name):
    steps = a.tokens // (a.batch * a.seq)
    return argparse.Namespace(
        data=a.data, tokenizer=a.tokenizer, name=name, opts=json.dumps({"shape": a.shape, **a.all_arms[name]}),
        seed=a.seed, out=str(a.runs), tokens=a.tokens, batch=a.batch, micro=a.micro, matrix_lr=a.matrix_lr,
        embedding_lr=a.embedding_lr, wd=0.0, warmup=max(8, steps // 100), warmdown=0.4, n_gen=a.n_gen,
        max_new=a.max_new, threads=a.threads, save=a.save, device=a.device, gen_batch=a.gen_batch,
        compile=a.compile)


def do_prep(a):
    if os.path.exists(a.data):
        print(f"data: {a.data} in place", flush=True)
        return
    from v7 import ablate
    a.work.mkdir(parents=True, exist_ok=True)
    print(f"data: preparing {len(a.rows)} row files + {len(a.text)} text shards -> {a.data}", flush=True)
    ablate.prep(argparse.Namespace(rows=a.rows, text=a.text, tokenizer=a.tokenizer, registry=a.registry,
                                   out=a.data, seq=a.seq, n_eval=a.n_eval, n_text=a.n_text))


def measure(a, steps=10):
    import torch
    from v7 import ablate
    do_prep(a)
    data = torch.load(a.data, weights_only=False)
    rows = data["train"]
    out = {}
    for name in a.arm_list:
        model, cfg = ablate.build_model(data, {"shape": a.shape, **a.all_arms[name]}, a.seed, a.seq, a.device)
        model.train()
        opt = model.setup_optimizer(matrix_lr=a.matrix_lr, embedding_lr=a.embedding_lr, weight_decay=0.0)
        scaler = torch.amp.GradScaler() if model.cos.dtype == torch.float16 else None
        fwd = torch.compile(model, dynamic=False) if a.compile else model
        cuda = a.device.startswith("cuda")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        times = []
        for s in range(steps):
            t0 = time.time()
            for k in range(a.batch // a.micro):
                b = rows[torch.arange(k * a.micro, (k + 1) * a.micro) % rows.size(0)].long().to(a.device)
                loss = fwd(b[:, :-1].contiguous(), b[:, 1:].contiguous()) / (a.batch // a.micro)
                (scaler.scale(loss) if scaler else loss).backward()
            if scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            (scaler.step(opt), scaler.update()) if scaler else opt.step()
            model.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.synchronize()
            times.append(time.time() - t0)
        tps = a.batch * a.seq / (sum(times[3:]) / len(times[3:]))
        mem = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
        out[name] = {"tok_s": round(tps), "peak_gb": round(mem, 2), "hours": round(a.tokens / tps / 3600, 2)}
        print(f"  {name:10s} {tps:8.0f} tok/s  peak {mem:.2f} GB  {a.tokens / 1e6:.0f}M tokens: "
              f"{a.tokens / tps / 3600:.2f} h", flush=True)
        del model, opt, fwd
        if cuda:
            torch.cuda.empty_cache()
    return out


def size_for_hours(a, meas):
    """The per-arm token budget that fits `hours` (90%, minus 15 min prep and 10 min eval per arm)."""
    sec = a.hours * 3600 * 0.9 - 900 - 600 * len(a.arm_list)
    per_token = sum(1 / meas[n]["tok_s"] for n in a.arm_list)
    step = a.batch * a.seq
    return max(step * 50, int(sec / per_token) // step * step)


def run_json(a, name):
    p = a.runs / f"{name}_s{a.seed}.json"
    if not p.exists():
        return None
    r = json.load(open(p))
    return r if r.get("tokens") == (a.tokens // (a.batch * a.seq)) * a.batch * a.seq else None


def do_run(a):
    from v7 import ablate
    do_prep(a)
    a.runs.mkdir(parents=True, exist_ok=True)
    for name in a.arm_list:
        if run_json(a, name):
            print(f"== {name}: done before (same budget), kept", flush=True)
            continue
        print(f"== {name}: {json.dumps(a.all_arms[name])} on {a.gpu}, {a.tokens / 1e6:.0f}M tokens", flush=True)
        ablate.train(train_args(a, name))
    compare(a)


def _m(r, k):
    return r["metrics"].get(k, float("nan"))


def flow_acc(r):
    return 100 * (_m(r, "E1_act_acc_flow") + _m(r, "E2_act_acc_flow")) / 2


def verdict(res, margin=1.0, json_tol=0.5):
    """Lines of the decision (section 12) from {arm: run json}."""
    lines = []
    b, r = res.get("baseline"), res.get("recipe")
    if not (b and r):
        return ["VERDICT: not yet (needs both the baseline and the recipe arm)"], None
    d = flow_acc(r) - flow_acc(b)
    dj = 100 * (_m(r, "E1_json_acc") - _m(b, "E1_json_acc"))
    if d >= margin and dj >= -json_tol:
        lines.append(f"ADOPT RECIPE {json.dumps(RECIPE)}: flow action accuracy {d:+.1f} points over the baseline "
                     f"(JSON accuracy {dj:+.1f}). Pretrain v7 with it (pretrain_pc.py --arch v7, the default).")
        final = dict(RECIPE)
    else:
        why = f"flow action accuracy {d:+.1f} points (needs >= +{margin:.1f})" if d < margin else \
            f"JSON accuracy {dj:+.1f} points (below -{json_tol})"
        lines.append(f"DROP RECIPE as a whole: {why}. Next: drop one option at a time (SwiGLU first).")
        final = None
    drops = [(k, "no_" + {"mlp": "swiglu", "nope_every": "nope", "mtp_depth": "mtp"}[k]) for k in ORDER]
    have = [(k, n) for k, n in drops if n in res]
    if have:
        keep = dict(RECIPE)
        for k, n in have:
            g = flow_acc(r) - flow_acc(res[n])          # what the option adds on top of the others
            if g > 0:
                lines.append(f"KEEP {OPTION_NAME[k]}: without it flow action accuracy is {g:.1f} points lower")
            else:
                lines.append(f"DROP {OPTION_NAME[k]}: without it flow action accuracy is {-g:.1f} points higher "
                             f"or equal")
                keep.pop(k)
        final = keep
        lines.append(f"RECIPE TO USE: {json.dumps(final)} (pass it with pretrain_pc.py --arch v7 --v7-opts; "
                     f"options left out stay at the V7Config default)")
    elif final is None:
        nxt = next(n for k, n in drops if n not in res)
        lines.append(f"NEXT RUN: gpu_confirm.py --rpa <RPA> run --tokens <same> --arms baseline,recipe,{nxt}")
    if abs(d) < 2.5:
        lines.append("note: the gap is inside the round-1 seed noise (about +-2.5 points at 13M params); a second "
                     "seed (--seed 1, both arms) settles it if the night allows")
    return lines, final


def run_json_seed(a, name, seed):
    p = a.runs / f"{name}_s{seed}.json"
    if not p.exists():
        return None
    r = json.load(open(p))
    return r if r.get("tokens") == (a.tokens // (a.batch * a.seq)) * a.batch * a.seq else None


def two_seed_verdict(pairs, loss_rel=0.03, exact_tol=2.0, json_tol=3.0):
    """The rule fixed on 2 Dec 2026, before seed 1 ran (DESIGN_V7 section 12): over seeds 0 and 1 averaged, the
    recipe is ADOPTED when its answer loss is at least 3% lower on E1 AND E2, its flow action accuracy is not lower,
    its exact whole flows are not lower by more than 2 points and its valid-JSON whole flows not lower by more than
    3 points; otherwise the full v7 pretrains as the plain baseline. pairs = [(baseline run, recipe run), ...]."""
    n = len(pairs)
    avg = lambda f: sum(f(b, r) for b, r in pairs) / n
    l1 = avg(lambda b, r: (_m(b, "E1_asst_loss") - _m(r, "E1_asst_loss")) / _m(b, "E1_asst_loss"))
    l2 = avg(lambda b, r: (_m(b, "E2_asst_loss") - _m(r, "E2_asst_loss")) / _m(b, "E2_asst_loss"))
    fa = avg(lambda b, r: flow_acc(r) - flow_acc(b))
    ex = avg(lambda b, r: 100 * (_m(r, "E1_gen_exact") - _m(b, "E1_gen_exact")))
    js = avg(lambda b, r: 100 * (_m(r, "E1_gen_json") - _m(b, "E1_gen_json")))
    facts = (f"over {n} seeds: answer loss {100 * l1:.1f}% / {100 * l2:.1f}% lower (E1/E2; negative = higher), flow action accuracy "
             f"{fa:+.2f}, exact whole flows {ex:+.1f}, valid-JSON whole flows {js:+.1f} points")
    ok = l1 >= loss_rel and l2 >= loss_rel and fa >= 0 and ex >= -exact_tol and js >= -json_tol
    if ok:
        return [f"TWO-SEED VERDICT: ADOPT RECIPE {json.dumps(RECIPE)}: {facts}",
                "RECIPE TO USE: the default (pretrain_pc.py --arch v7)"], dict(RECIPE)
    return [f"TWO-SEED VERDICT: DROP RECIPE: {facts}",
            "RECIPE TO USE: {} (pretrain_pc.py --arch v7 --v7-opts '{\"mlp\": \"relu2\", \"nope_every\": 0, "
            "\"mtp_depth\": 0}')"], {}


def compare(a):
    res = {}
    for name in a.all_arms:
        r = run_json(a, name)
        if r:
            res[name] = r
    if not res:
        raise SystemExit(f"no finished arm in {a.runs} for {a.tokens:,} tokens (pass the --tokens of the run)")
    cols = [("flow acc E1", lambda r: f"{100 * _m(r, 'E1_act_acc_flow'):.1f}%"),
            ("flow acc E2", lambda r: f"{100 * _m(r, 'E2_act_acc_flow'):.1f}%"),
            ("answer loss E1", lambda r: f"{_m(r, 'E1_asst_loss'):.4f}"),
            ("JSON acc E1", lambda r: f"{100 * _m(r, 'E1_json_acc'):.1f}%"),
            ("gen JSON E2", lambda r: f"{100 * _m(r, 'E2_gen_json'):.0f}%"),
            ("gen actions E2", lambda r: f"{100 * _m(r, 'E2_gen_actions'):.0f}%"),
            ("train tok/s", lambda r: f"{r.get('train_tok_s', 0):.0f}"),
            ("train h", lambda r: f"{r.get('train_s', 0) / 3600:.2f}")]
    head = f"{'arm':12s}" + "".join(f"{c:>16s}" for c, _ in cols)
    lines = [f"v7 GPU confirm: shape {a.shape}, {a.tokens / 1e6:.0f}M tokens per arm, seed {a.seed}", head]
    for name, r in res.items():
        lines.append(f"{name:12s}" + "".join(f"{f(r):>16s}" for _, f in cols))
    v, final = verdict(res, a.margin)
    pairs = [(run_json_seed(a, "baseline", s), run_json_seed(a, "recipe", s)) for s in (0, 1)]
    if all(b and r for b, r in pairs):
        v2, final = two_seed_verdict(pairs)
        v = v + [""] + v2
    lines += [""] + v
    text = "\n".join(lines)
    print(text, flush=True)
    a.work.mkdir(parents=True, exist_ok=True)
    (a.work / "report.txt").write_text(text + "\n", encoding="utf-8")
    json.dump({"tokens": a.tokens, "seed": a.seed, "shape": a.shape, "verdict": v, "recipe_to_use": final,
               "arms": {n: {"opts": r["opts"], "metrics": r["metrics"], "train_tok_s": r.get("train_tok_s"),
                            "train_s": r.get("train_s"), "params": r.get("params"), "device": r.get("device"),
                            "dtype": r.get("dtype"), "gen_samples": r.get("gen_samples")}
                        for n, r in res.items()}},
              open(a.work / "report.json", "w"), indent=1)
    return v, final


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("check", "measure", "run", "compare"))
    ap.add_argument("--rpa", default=str(REPO), help="the 'rpa model' folder (train_data/, local_run/ inside)")
    ap.add_argument("--rows", nargs="*")
    ap.add_argument("--text", nargs="*")
    ap.add_argument("--tokenizer")
    ap.add_argument("--registry")
    ap.add_argument("--nanochat", help="the pinned nanochat folder (default RPA/nanochat or NANOCHAT_DIR)")
    ap.add_argument("--work", help="default RPA/local_run/v7_confirm")
    ap.add_argument("--arms", default="baseline,recipe")
    ap.add_argument("--arm", action="append", help="NAME=JSON: one more arm (V7Config options on shape C)")
    ap.add_argument("--tokens", type=float, default=100e6, help="tokens per arm (default 100M)")
    ap.add_argument("--hours", type=float,
                    help="size --tokens so every arm in --arms fits these hours (measures first)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16, help="rows of 2,048 tokens per optimizer step (32,768 tokens)")
    ap.add_argument("--micro", type=int, default=2, help="rows per GPU pass (1 if 8 GB runs out of memory)")
    ap.add_argument("--matrix-lr", type=float, default=0.02)
    ap.add_argument("--embedding-lr", type=float, default=0.3)
    ap.add_argument("--n-eval", type=int, default=400)
    ap.add_argument("--n-text", type=int, default=20000, help="plain-text documents to fill the rows with")
    ap.add_argument("--n-gen", type=int, default=96)
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=420)
    ap.add_argument("--margin", type=float, default=1.0, help="points of flow action accuracy the recipe must gain")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--shape", default=SHAPE, help=argparse.SUPPRESS)        # tests only (tiny on a CPU)
    ap.add_argument("--seq", type=int, default=SEQ, help=argparse.SUPPRESS)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (Linux / Colab; measure first)")
    ap.add_argument("--no-compile-optimizer", action="store_true", help="(automatic on Windows)")
    ap.add_argument("--save", action="store_true", help="also keep each arm's weights (about 290 MB each)")
    a = resolve(ap.parse_args(argv))
    a.tokens = int(a.tokens)

    if a.what == "compare":
        return compare(a)
    pr = problems(a)
    print(f"rows: {len(a.rows)} files; text: {len(a.text)} shards; tokenizer: {a.tokenizer}; work: {a.work}")
    for name, n, e in plan(a):
        print(f"  {name:10s} {json.dumps(a.all_arms[name]):56s} serving params {n:,}; RTX 4060 estimate "
              f"{e['hours_range'][0]}-{e['hours_range'][1]} h for {a.tokens / 1e6:.0f}M tokens")
    if pr:
        raise SystemExit("cannot start:\n  - " + "\n  - ".join(pr))
    if a.what == "check":
        return None
    dt = setup_runtime(a)
    print(f"device: {a.gpu}, {dt}", flush=True)
    if a.what == "measure" or a.hours:
        meas = measure(a)
        if a.hours:
            a.tokens = size_for_hours(a, meas)
            print(f"budget for {a.hours} h: {a.tokens / 1e6:.0f}M tokens per arm "
                  f"(pass --tokens {a.tokens} to `compare` and to a later `run` of more arms)", flush=True)
        if a.what == "measure":
            return meas
    return do_run(a)


if __name__ == "__main__":
    main()
