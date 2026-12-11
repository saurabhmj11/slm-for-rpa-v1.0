"""RL on this PC's NVIDIA GPU: Colab cell 9 (training/rl_setup.py) run locally (notebook MODE "rl").

    python rl_pc.py --rpa DIR --data DIR [--steps 300] [--check] [--restart]
    python rl_pc.py --rpa DIR --data DIR --r1                       (round 3 R1: 60 steps + kill check)
    python rl_pc.py --rpa DIR --data DIR --profile rented [--steps 500 --tier2-from 250]   (round 3 R2 on a rented GPU)

Continues the newest trained model (train_pc.topup_start: Drive's newest, or this PC's own when it already grew from
it, e.g. a refine of Drive's v5 that cell 6 installed) with reinforcement learning: nanochat's scripts/chat_rl.py from the pinned commit, patched by
rl_setup.patch_chat_rl (written as scripts/chat_rl_ooa.py; the original stays untouched), on fresh requests built by
rl_setup.prepare (never in the training data, never close to a test prompt; prompts made by the server's Router.prompt
with --data's catalog and example index). The reward is the platform checker on the expanded flow (rl_setup.REWARD_DOC).
The run saves every --every steps and continues after any stop (run it again); a new start model starts a new run.
State: RPA/local_run/rl/ (state.json, pool/, base/ with chatsft_checkpoints + chatrl_checkpoints, train.log). The result
(state.json "result") is base/chatrl_checkpoints/d8: notebook cell 6 (eval_pc.py) scores it against the installed
model and installs it only if it is better.

Round 3 (notes/ROUND_3_PLAN.md step 2; --profile laptop is the default, --profile legacy runs exactly as before):
  pool      rl_setup.prepare(mix="tiers"): depth-2 joins 45%, depth-3 / long processes 25% (sampled from
            --tier2-from on), short anchors 30%, 15% reworded, about 60% of joins without sequence words, plus freshly
            composed processes (compose_flows on --compose-from with a new seed; held-out family pairs never; the
            leak check drops anything in the training data or close to a test prompt).
  reward    rl_setup.REWARD_DOC (join term, duplicate-segment penalty, loop precision).
  --val     held-out rows (default eval/composed_heldout.jsonl: 128 depth-2/3 + 64 short, make_heldout.py), evaluated
            every --every steps; the best model by held-out join (never by bpb), with the short set at most
            --best-floor solved below the start model, is kept in base/chatrl_best/d8 and becomes the result.
  watch     actions per answer and the second-half miss share, in train.log and rl_log.jsonl every --every steps.
  profiles  laptop: 8 x 8 per step, max new 1,536, device batch from GPU memory; rented: 16 x 8, max new 1,792,
            device batch 8-16 (as many answers as fit; at most --samples). Explicit options override a profile.
  --r1      the R1 mini run (own folder local_run/rl_r1): 60 steps of 8 x 8, evaluated at steps 0, 30 and 59; then
            the kill check (held-out depth-2 join recall up by at least 3 points, short set solved down by at most 2)
            written to local_run/rl_r1/r1_verdict.json with seconds per step and the reward-hacking watch.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA_DEFAULT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import rl_setup as RL                                          # noqa: E402  (one source of truth with Colab cell 9)
from train_pc import (pick_tokenizer, NANOCHAT_COMMIT, newest, start_root, START_FROM, device_info, drive_id, data_sig,  # noqa: E402
                      windows_kill_with_parent, local_origin, start_label, model_health, broken_message,
                      read_state, write_state)

PROFILES = {                     # round 3 (explicit options win); "legacy": the run before round 3
    "legacy": {"steps": 200, "examples_per_step": 8, "samples": 8, "max_new": 1536, "every": 25, "mix": "legacy",
               "reward": "v1", "val": False, "tier2_from": 0},
    "laptop": {"steps": 200, "examples_per_step": 8, "samples": 8, "max_new": 1536, "every": 25, "mix": "tiers",
               "reward": None, "val": True, "tier2_from": 100},
    "rented": {"steps": 500, "examples_per_step": 16, "samples": 8, "max_new": 1792, "every": 25, "mix": "tiers",
               "reward": None, "val": True, "tier2_from": 250},
}
R1 = {"steps": 60, "examples_per_step": 8, "samples": 8, "every": 30, "tier2_from": 60}   # R1: depth 2 + anchors only
R1_MIN_GAIN = 0.03               # held-out depth-2 join recall must rise by this much (3 points)
R1_MAX_SHORT_DROP = 2            # short set solved may drop by at most this many (of 64)
COMPOSE_N = 3000                 # fresh composed processes for the pool (round 3)
STEPS = 200                      # Colab cell 1 RL_STEPS
PROMPTS = 2400                   # Colab RL_PROMPTS
SAMPLES = 8
EXAMPLES_PER_STEP = 8
MAX_NEW = 1536
EVERY = 25
LR_FRAC = 0.02
REFUSED = 3                      # exit code: nothing started (a broken / missing start model, missing files)


def pinned_chat_rl(nano):
    """scripts/chat_rl.py of the pinned commit: from git when nanochat is a clone, else the file as it is (the zip
    ships the pinned, unpatched version)."""
    nano = Path(nano)
    if (nano / ".git").exists():
        try:
            r = subprocess.run(["git", "-C", str(nano), "show", f"{NANOCHAT_COMMIT}:scripts/chat_rl.py"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode == 0 and r.stdout:
                return r.stdout.replace("\r\n", "\n")
        except OSError:
            pass
    return (nano / "scripts" / "chat_rl.py").read_text(encoding="utf-8").replace("\r\n", "\n")


def write_script(nano):
    s = pinned_chat_rl(nano)
    miss = RL.missing_anchors(s)
    if miss:
        raise SystemExit(f"chat_rl.py does not match the pinned nanochat ({NANOCHAT_COMMIT[:7]}); missing: {miss}")
    out = Path(nano) / "scripts" / "chat_rl_ooa.py"
    out.write_text(RL.patch_chat_rl(s), encoding="utf-8")
    shutil.copy2(HERE.parent / "ooa_rl_task.py", Path(nano) / "tasks" / "ooa_rl.py")
    return out


def kill_leftover(run_dir):
    """An RL process left running by an earlier stop (a stopped notebook cell or a killed parent on Linux / Windows)."""
    pid_f = Path(run_dir) / "child.pid"
    if not pid_f.exists():
        return
    try:
        import psutil
        pr = psutil.Process(int(pid_f.read_text(encoding="utf-8")))
        if "chat_rl_ooa" in " ".join(pr.cmdline()):
            print("stopping an RL process left running by an earlier stop, pid", pr.pid)
            pr.kill()
    except Exception:
        pass
    pid_f.unlink(missing_ok=True)


def device_batch(mem_gb):
    """Answers per training pass at the 4096 window: the T4 (15 GB) runs 2, as SFT."""
    return 8 if mem_gb >= 60 else 4 if mem_gb >= 30 else 2 if mem_gb >= 14 else 1


def rented_device_batch(mem_gb, samples):
    """Round 3 rented profile: 16 answers per pass on an 80 GB card, 8 on 40 GB, never more than --samples and always
    a divisor of it (chat_rl trains a request's answers in passes of the device batch)."""
    want = 16 if mem_gb >= 60 else 8 if mem_gb >= 30 else device_batch(mem_gb)
    want = min(want, samples)
    while samples % want:
        want -= 1
    return max(1, want)


def settings(a, mem_gb, gpu):
    """The run's settings: the profile's (R1's for --r1), then every option given explicitly."""
    prof = dict(PROFILES[a.profile])
    if a.r1:
        prof.update(R1)
    out = {k: (getattr(a, k) if getattr(a, k, None) is not None else prof[k])
           for k in ("steps", "examples_per_step", "samples", "max_new", "every")}
    out["tier2_from"] = a.tier2_from if a.tier2_from is not None and a.tier2_from >= 0 else prof["tier2_from"]
    out.update(mix=prof["mix"], reward=prof["reward"], use_val=prof["val"])
    if a.device_batch:
        out["device_batch"] = a.device_batch
    elif not gpu:
        out["device_batch"] = 1
    elif a.profile == "rented":
        out["device_batch"] = rented_device_batch(mem_gb, out["samples"])
    else:
        out["device_batch"] = device_batch(mem_gb)
    return out


def read_log(path):
    """rl_log.jsonl rows (the patched chat_rl's evaluations, watch windows and saves); a cut last line is skipped."""
    out = []
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def _tier(ev, t, k):
    return ((ev or {}).get("tiers") or {}).get(t, {}).get(k)


def r1_verdict(rows, min_gain=R1_MIN_GAIN, max_short_drop=R1_MAX_SHORT_DROP):
    """The R1 kill check from rl_log.jsonl rows: the first evaluation (the start model, step 0) against the last one.
    "go" when the held-out depth-2 join recall rose by at least min_gain and the short set lost at most max_short_drop
    solved requests; "kill" otherwise; "unknown" without both evaluations or without depth-2 / short rows. Also: the
    best evaluation, seconds per step, and the reward-hacking watch (actions per answer down with no gain in join)."""
    evals = [r for r in rows if isinstance(r.get("eval"), dict)]
    watch = [r["watch"] for r in rows if isinstance(r.get("watch"), dict)]
    out = {"rule": f"held-out depth-2 join +{min_gain * 100:.0f} points or more, short set solved down by at most "
                   f"{max_short_drop}", "evaluations": [r["step"] for r in evals]}
    if watch:
        steps = sum(w.get("steps", 0) for w in watch)
        out["seconds_per_step"] = round(sum(w.get("seconds_per_step", 0) * w.get("steps", 0) for w in watch)
                                        / max(1, steps), 1)
        out["watch"] = watch
    if len(evals) < 2:
        out.update(verdict="unknown", why="fewer than two evaluations in rl_log.jsonl")
        return out
    first, last = evals[0], evals[-1]
    j0, j1 = _tier(first["eval"], "depth2", "join"), _tier(last["eval"], "depth2", "join")
    s0, s1 = _tier(first["eval"], "short", "solved_n"), _tier(last["eval"], "short", "solved_n")
    out.update(start_step=first["step"], end_step=last["step"], depth2_join_start=j0, depth2_join_end=j1,
               short_solved_start=s0, short_solved_end=s1, short_n=_tier(last["eval"], "short", "n"),
               depth2_n=_tier(last["eval"], "depth2", "n"))
    a0, a1 = first["eval"].get("actions_per_answer"), last["eval"].get("actions_per_answer")
    out.update(actions_per_answer_start=a0, actions_per_answer_end=a1,
               needed_per_answer=last["eval"].get("needed_per_answer"),
               second_half_miss_share_start=first["eval"].get("second_half_miss_share"),
               second_half_miss_share_end=last["eval"].get("second_half_miss_share"))
    best = max(evals[1:], key=lambda r: (r["eval"].get("heldout_join") or 0.0))
    out["best_step"], out["best_heldout_join"] = best["step"], best["eval"].get("heldout_join")
    if j0 is None or j1 is None or s0 is None or s1 is None:
        out.update(verdict="unknown", why="no depth-2 or no short rows in the evaluation (give --val)")
        return out
    gain, drop = j1 - j0, s0 - s1
    out.update(depth2_join_gain_points=round(100 * gain, 2), short_solved_drop=drop)
    out["reward_hacking_warning"] = bool(a0 and a1 and a1 < 0.9 * a0 and gain < min_gain)
    why = []
    if gain < min_gain - 1e-9:
        why.append(f"depth-2 join rose {100 * gain:.1f} points (needs {100 * min_gain:.0f})")
    if drop > max_short_drop:
        why.append(f"short set lost {drop} solved (at most {max_short_drop})")
    out.update(verdict="kill" if why else "go", why="; ".join(why) or "both conditions hold")
    return out


def best_result(base):
    """(model folder, its step) of the run's result: chatrl_best/d8 when the keep-best saved a model there, else the
    newest RL checkpoint."""
    bd = Path(base) / "chatrl_best" / "d8"
    st = newest(bd)
    if st is not None:
        return bd, st
    rd = Path(base) / "chatrl_checkpoints" / "d8"
    return rd, newest(rd)


def compose_fresh(rpa, src, out, n, seed, catalog, schema):
    """n processes composed now from training family pairs (compose_flows, a new seed: requests the model never saw;
    test / validation pairs are never composed in the train split). Written once; returns the file or None."""
    out = Path(out)
    if out.exists():
        return out
    if not src or not Path(src).exists():
        return None
    tmp = out.with_suffix(".tmp.jsonl")
    r = subprocess.run([sys.executable, str(HERE.parent / "compose_flows.py"), str(src), str(tmp), "--n", str(n),
                        "--seed", str(seed), "--catalog", str(catalog), "--schema", str(schema), "--three-share",
                        "0.35"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not tmp.exists():
        print("  ! composing fresh processes failed:", (r.stderr or r.stdout)[-400:])
        return None
    os.replace(tmp, out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA_DEFAULT), help='the "rpa model" folder')
    ap.add_argument("--data", required=True, help="the rendered data the start model trained on (sft_render)")
    ap.add_argument("--start", default=None, help="a model folder with chatsft_checkpoints/d8 (+ tokenizer); default: "
                                                  "the newest trained model (as a top-up)")
    ap.add_argument("--start-from", choices=START_FROM, default="auto",
                    help="auto = the newest trained model; drive = Drive's newest; pc = this PC's installed model "
                         "(notebook cell 1 REFINE_FROM)")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="laptop",
                    help="laptop (default) / rented: round 3 settings; legacy: the RL run before round 3")
    ap.add_argument("--r1", action="store_true", help="round 3 R1: 60 steps of 8 x 8 and the kill check "
                                                      "(r1_verdict.json), in its own folder local_run/rl_r1")
    ap.add_argument("--steps", type=int, default=None, help=f"default: the profile's ({STEPS} laptop)")
    ap.add_argument("--prompts", type=int, default=PROMPTS)
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--examples-per-step", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--every", type=int, default=None, help="evaluate, keep-best, watch and save every N steps")
    ap.add_argument("--val", default=None, help="held-out rows for keep-best (default eval/composed_heldout.jsonl when "
                                                "it is there; 'none': the pool's own held-out rows)")
    ap.add_argument("--tier2-from", type=int, default=None, help="depth-3 / long requests from this step on")
    ap.add_argument("--best-floor", type=int, default=R1_MAX_SHORT_DROP,
                    help="keep-best: the short set may lose at most this many solved (-1: keep-best off)")
    ap.add_argument("--compose-from", default=None, help="records to compose fresh processes from (default "
                                                         "train_data/dataflow_big/train_records.jsonl)")
    ap.add_argument("--composed", nargs="*", default=None, help="ready composed records for the pool instead")
    ap.add_argument("--lr-frac", type=float, default=LR_FRAC)
    ap.add_argument("--device-batch", type=int, default=0, help="answers per training pass (0: from GPU memory)")
    ap.add_argument("--seed", type=int, default=RL.SEED)
    ap.add_argument("--allow-cpu", action="store_true", help="run on a CPU (only for testing: very slow)")
    ap.add_argument("--restart", action="store_true", help="throw away the RL run in progress and start a new one")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)

    rpa = Path(a.rpa).resolve()
    data = Path(a.data).resolve()
    nano, platform = rpa / "nanochat", rpa / "platform"
    schema = platform / "contracts" / "flow-schema" / "flow.v1.json"
    run_dir = rpa / "local_run" / ("rl_r1" if a.r1 else "rl")
    state_f = run_dir / "state.json"
    if a.restart and run_dir.exists() and not a.check:
        shutil.rmtree(run_dir, ignore_errors=True)
    state = read_state(state_f)
    if state.get("finished"):                 # tested by cell 6 already: the next run starts fresh
        state = {}
    # always the newest model now (never the start of an older RL run in progress: after a refine was installed that
    # would be Drive's v5); the same start model and data continue the run in progress, a new one starts a new run
    src_root = Path(a.start).resolve() if a.start else start_root(rpa, a.start_from)
    src_step = newest(src_root / "chatsft_checkpoints" / "d8")
    if state.get("start") and (state.get("start"), state.get("start_step")) != (str(src_root), src_step):
        print(f"note: a newer model than the RL run in progress started from ({state['start']} step "
              f"{state.get('start_step')}): a new RL run starts from it; the earlier result is kept")
    try:
        _meta = json.loads((src_root / "chatsft_checkpoints" / "d8" / f"meta_{src_step:06d}.json").read_text(
            encoding="utf-8")) if src_step is not None else {}
    except (OSError, ValueError):
        _meta = {}
    tok, tok_why = pick_tokenizer(rpa, src_root, _meta)       # never a tokenizer the model was not trained with
    dev, name, mem, cap = device_info()
    gpu = dev == "cuda"
    cfg = settings(a, mem, gpu)
    val_src = None
    if cfg["use_val"] and (a.val or "").lower() != "none":
        val_src = Path(a.val).resolve() if a.val else rpa / "eval" / "composed_heldout.jsonl"
        if not val_src.exists():
            if a.val or a.r1:
                print(f"  ! held-out rows {val_src} are missing (training/local/make_heldout.py writes them)")
            val_src = None
    problems = []
    if a.r1 and val_src is None:
        problems.append("R1 needs the held-out rows (eval/composed_heldout.jsonl: run training/local/make_heldout.py)")
    if src_step is None:
        problems.append(f"no trained model (model_<N>.pt + meta_<N>.json) in {src_root / 'chatsft_checkpoints' / 'd8'}")
    else:                                             # never RL on a model whose weights are nan / inf
        _st, _bad = model_health(src_root / "chatsft_checkpoints" / "d8", src_step)
        if _st == "broken":
            problems.append(broken_message(rpa, src_root, src_step, _bad, "run RL on"))
    if tok is None:
        problems.append(tok_why)
    for f in (data / "examples.jsonl", data / "catalog.jsonl", data / "render_report.json"):
        if not f.exists():
            problems.append(f"missing {f}: the rendered data the model trained on (notebook cell 3)")
    if not schema.exists():
        problems.append(f"missing {schema}: the platform files (notebook cell 2)")
    if not (nano / "scripts" / "chat_rl.py").exists():
        problems.append(f"nanochat is missing in {nano}: run notebook cell 2 again")
    if not gpu and not a.allow_cpu:
        problems.append("RL needs an NVIDIA GPU (each step writes 64 answers; on a CPU about an hour per step)")
    print(f"RL on {name}{f' ({mem:.0f} GB)' if gpu else ''} | start model {src_root} step {src_step} | data {data}")
    print("  start model:", start_label(rpa, src_root))
    print(f"  profile {a.profile}{' (R1)' if a.r1 else ''}: {cfg['steps']} steps x {cfg['examples_per_step']} requests"
          f" x {cfg['samples']} answers, at most {cfg['max_new']} new tokens, device batch {cfg['device_batch']}, "
          f"evaluated and saved every {cfg['every']} steps | pool {cfg['mix']}"
          + (f", depth 3 from step {cfg['tier2_from']}" if cfg["mix"] == "tiers" else "")
          + f" | keep-best on {val_src or 'the pool held-out rows'}")
    for p in problems:
        print("  !", p)
    if a.check:
        return 1 if problems else 0
    if problems:            # nothing started: running it again will not change that (the notebook says so)
        return REFUSED

    run_dir.mkdir(parents=True, exist_ok=True)
    kill_leftover(run_dir)
    base = run_dir / "base"
    key = {"start": str(src_root), "start_step": src_step, "data": data_sig(data), "seed": a.seed}
    if a.profile != "legacy":            # a run of the round 3 pool / held-out set (legacy keeps its old key)
        key.update(mix=cfg["mix"], val=hashlib.sha1(val_src.read_bytes()).hexdigest()[:12] if val_src else None)
    if {k: state.get(k) for k in key} != key:          # a new start model or new data: a new run
        if newest(base / "chatrl_checkpoints" / "d8") is not None:     # an earlier RL result is kept, never deleted
            shutil.move(str(base), str(run_dir / ("base_before_" + time.strftime("%Y%m%d_%H%M%S"))))
        shutil.rmtree(base, ignore_errors=True)
        shutil.rmtree(run_dir / "pool", ignore_errors=True)
        # the Drive model it grew from: an RL result installed later must keep it, or the next top-up / refine / RL
        # would start from Drive's model again instead of from it (train_pc.topup_start)
        state = dict(key, mode="rl", steps=cfg["steps"], created=time.strftime("%Y-%m-%d %H:%M:%S"),
                     drive_origin=drive_id(src_root) or (local_origin(rpa) if src_root == rpa / "nanochat_base" else None))
    d8 = base / "chatsft_checkpoints" / "d8"
    if newest(d8) != src_step:
        d8.mkdir(parents=True, exist_ok=True)
        for f in (f"model_{src_step:06d}.pt", f"meta_{src_step:06d}.json"):
            shutil.copy2(src_root / "chatsft_checkpoints" / "d8" / f, d8 / f)
    shutil.copytree(tok, base / "tokenizer", dirs_exist_ok=True)
    pool = run_dir / "pool"
    if not (pool / "rl_train.jsonl").exists():
        train_files = [str(p) for p in data.glob("*.jsonl") if p.name not in ("catalog.jsonl", "examples.jsonl")]
        composed = []
        if cfg["mix"] == "tiers":
            if a.composed is not None:
                composed = [str(Path(x).resolve()) for x in a.composed]
            else:
                pool.mkdir(parents=True, exist_ok=True)
                src_rec = Path(a.compose_from) if a.compose_from else \
                    rpa / "train_data" / "dataflow_big" / "train_records.jsonl"
                f = compose_fresh(rpa, src_rec, pool / "composed_records.jsonl", COMPOSE_N, a.seed + 5,
                                  data / "catalog.jsonl", schema)
                composed = [str(f)] if f else []
                if not f:
                    print(f"  note: no records to compose from ({src_rec}): depth 2 from joined requests only")
        rep = RL.prepare(str(pool), str(data / "catalog.jsonl"), str(schema), str(platform), str(data / "examples.jsonl"),
                         a.prompts, train_files=train_files, seed=a.seed, eval_dir=str(rpa / "eval"),
                         mix=cfg["mix"], composed_files=composed, reward_version=cfg["reward"])
        print("RL requests:", rep["train"], "train /", rep["val"], "held out | by source:", str(rep["sources"])
              + (f" | tiers {rep.get('tiers')}, reworded {rep.get('reworded')}, joins without sequence words "
                 f"{rep.get('joins_without_sequence_words')} of {rep.get('joins')}" if cfg["mix"] == "tiers" else ""))
    val_path = pool / "rl_val.jsonl"
    if val_src is not None:
        val_path = pool / "rl_val_heldout.jsonl"
        if not val_path.exists():
            RL.configure(str(data / "catalog.jsonl"), str(schema))
            prompt_fn = RL.router_prompter(str(data / "catalog.jsonl"), str(platform), str(data / "examples.jsonl"))
            rows, vrep = RL.heldout_rows(RL._read_records(str(val_src)), prompt_fn, RL._CAT)
            RL.write_rows(str(val_path), rows)
            print(f"held-out rows for keep-best: {vrep['kept']} of {vrep['rows']} ({vrep['tiers']}) from {val_src}")
    n_val = sum(1 for _ in open(val_path, encoding="utf-8"))
    script = write_script(nano)
    dtype = ("bfloat16" if cap and cap >= (8, 0) else "float16") if gpu else "float32"
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(base), OOA_DIR=str(HERE.parent), OOA_CATALOG=str(data / "catalog.jsonl"),
               OOA_SCHEMA=str(schema), NANOCHAT_DTYPE=dtype, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    legacy = a.profile == "legacy"
    args = RL.rl_args((pool / "rl_train.jsonl").as_posix(), val_path.as_posix(), cfg["steps"],
                      samples=cfg["samples"], examples_per_step=cfg["examples_per_step"],
                      device_batch=cfg["device_batch"], max_new=cfg["max_new"],
                      every=cfg["every"], eval_examples=n_val, init_lr_frac=a.lr_frac, device_type="" if gpu else "cpu",
                      tier2_from=0 if legacy else cfg["tier2_from"], best_floor=-1 if legacy else a.best_floor,
                      watch_every=0 if legacy else cfg["every"])
    if cfg["samples"] % int([x for x in args if x.startswith("--device-batch-size=")][0].split("=")[1]):
        raise SystemExit("--samples must be a multiple of the device batch")
    cmd = [sys.executable, "-u", "-m", f"scripts.{script.stem}"] + args
    state.update(result=str(base / "chatrl_checkpoints" / "d8"), tokenizer=str(base / "tokenizer"), data=str(data),
                 profile=a.profile, r1=bool(a.r1), settings=cfg)
    write_state(state_f, state)
    log = run_dir / "train.log"
    with open(log, "a", encoding="utf-8") as lf:
        lf.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=nano, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        job = windows_kill_with_parent(p)
        pid_f = run_dir / "child.pid"
        pid_f.write_text(str(p.pid), encoding="utf-8")
        try:
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                if " INFO " not in line and "Scaling the LR" not in line:
                    print(line, end="", flush=True)
            rc = p.wait()
        finally:
            if p.poll() is None:            # a stopped cell must not leave RL running
                p.terminate()
                try:
                    p.wait(timeout=30)
                except Exception:
                    p.kill()
            pid_f.unlink(missing_ok=True)
            if job:
                try:
                    import ctypes
                    ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(job))
                except Exception:
                    pass
    rl_step = newest(base / "chatrl_checkpoints" / "d8")
    state.update(rl_step=rl_step, done=rc == 0 and rl_step == cfg["steps"] - 1,
                 install_step=(src_step or 0) + (rl_step or 0) + 1)
    res_dir, res_step = best_result(base)
    if not legacy and res_dir.parent.name == "chatrl_best":   # keep-best: the best held-out model is the result
        state.update(result=str(res_dir), best_step=res_step, install_step=(src_step or 0) + (res_step or 0))
        bf = base / "chatrl_checkpoints" / "d8" / "rl_best.json"
        if bf.exists():
            state["best"] = json.loads(bf.read_text(encoding="utf-8")).get("best")
    elif not legacy:
        state["best_step"] = None             # no evaluation beat the start model: the last checkpoint is the result
    write_state(state_f, state)
    print(f"\nRL {'finished' if state['done'] else 'stopped'} at step {rl_step} | result {state['result']}"
          + (f" (best by held-out join: step {state.get('best_step')})" if state.get("best_step") is not None else ""))
    if a.r1 and state["done"]:
        v = r1_verdict(read_log(base / "chatrl_checkpoints" / "d8" / "rl_log.jsonl"))
        v.update(start_model=str(src_root), start_model_step=src_step, result=state["result"])
        (run_dir / "r1_verdict.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
        print(f"R1 verdict: {v['verdict'].upper()} ({v.get('why')}) | depth-2 join {v.get('depth2_join_start')} -> "
              f"{v.get('depth2_join_end')} | short solved {v.get('short_solved_start')} -> {v.get('short_solved_end')}"
              f" | {v.get('seconds_per_step')} s per step -> {run_dir / 'r1_verdict.json'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
