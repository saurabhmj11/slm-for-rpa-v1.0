"""How fast does the installed model answer on this PC's CPU, and which speed switches keep the same answers? Nothing
is trained, installed or changed. The MVP gate (notes/PLAN_DEC_2026.md step 6) is a median of 3 s or less per request.

    python training/local/bench_speed.py [--per-set 6] [--composed 4] [--minutes 90] [--device cpu]
                                         [--configs baseline,threads,int8,lookup,all] [--threads 0] [--lookup-k 8]
                                         [--score] [--score-per-set 0] [--score-minutes 150] [--score-configs baseline,all]

1. speed (always): the same requests (--per-set from each test set, plus --composed more long two-job requests) are
   answered by the full assistant (auto mode, split into jobs, step builder, repair: as the app does) once per
   configuration, each in a fresh process:
       baseline   today: float weights, no lookup decoding, the thread count PyTorch picks (OOA_THREADS unset)
       threads    OOA_THREADS = --threads (0: this PC's physical cores)
       int8       OOA_INT8=1 (assistant/quantize.py)
       lookup     OOA_LOOKUP=1, OOA_LOOKUP_K = --lookup-k (draft tokens copied from the prompt, checked by the model)
       all        int8 + lookup + threads
   Every configuration sets every switch (OOA_LOOKUP=0 where it is off ...) and the other answer-changing OOA_*
   settings are removed (CLEARED), so nothing in this PC's environment leaks into a configuration.
   Per configuration: median / p90 / mean seconds per request (and for the two-job requests alone), tokens per second,
   how many answers are exactly the same as baseline's, verified answers, speed-up over baseline. The time limit
   (--minutes) is shared by the configurations; a configuration that runs out stops early and only the requests every
   configuration answered are compared. Answers are made without the app's clock limits (OOA_STEADY=1, as scoring
   does), so a slower configuration is not cut short into other answers; --app-limits keeps the app's limits.
2. --score: the configurations in --score-configs also run the scorer of bench_int8 / eval_pc (eval_pc.run_scoring;
   --score-per-set per set, 0 = all 289) and the right / verified counts are compared. A switch is kept only when it
   is not lower than baseline. Scoring is steady too (OOA_STEADY=1, as eval_pc compare --steady makes the reference
   289 score) unless --app-limits.
Results: local_run/speed/speed_results.json and speed_results.txt (the table). Exit 0 unless the arguments are wrong."""
import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

GATE_SECONDS = 3.0              # the MVP gate: median seconds per request on the CPU
# the switches every configuration sets (a value from the parent's environment never leaks into baseline)
SWITCHES = ("OOA_INT8", "OOA_LOOKUP", "OOA_LOOKUP_K", "OOA_THREADS")
# answer-changing settings a configuration never takes from the parent's environment (removed for every child)
CLEARED = ("OOA_INT8_HEAD", "OOA_SELFCHECK", "OOA_SELFCHECK_PAIRS", "OOA_SEED_OFFSET", "OOA_EVAL_MODE", "OOA_SPLIT",
           "OOA_STEP", "OOA_GPUS", "OOA_CACHE_FILE")
ORDER = ("baseline", "threads", "int8", "lookup", "all")
LABELS = {"baseline": "baseline (today)", "threads": "threads", "int8": "int8", "lookup": "lookup",
          "all": "int8+lookup+threads"}
WARMUP = "Read a CSV file into a table, then write the table to an Excel sheet"
RESULTS, TABLE = "speed_results.json", "speed_results.txt"


def physical_cores():
    """This PC's physical cores (PyTorch is often fastest with one thread per core): assistant/quantize.py's count
    (psutil, Linux /sys, else the logical CPUs, never halved)."""
    sys.path.insert(0, str(HERE.parent.parent / "assistant"))
    import quantize as Q
    return Q.physical_cores()[0]


def config_env(name, threads, lookup_k):
    """The OOA_* switches of one configuration: {name: value or None (removed)}."""
    t, k = str(threads), str(lookup_k)
    # OOA_LOOKUP is the on/off switch (constrained.lookup_k), OOA_LOOKUP_K only the drafts per check
    # with int8, copy decoding is opt-in (OOA_LOOKUP_INT8, constrained.lookup_k): "all" opts in as its label says
    # (as bench_decode's int8+lookup); without it "all" silently ran int8+threads only
    off = {"OOA_LOOKUP": "0", "OOA_LOOKUP_K": None, "OOA_LOOKUP_INT8": None}
    on = {"OOA_LOOKUP": "1", "OOA_LOOKUP_K": k, "OOA_LOOKUP_INT8": None}
    table = {"baseline": {"OOA_INT8": "0", **off, "OOA_THREADS": None},
             "threads": {"OOA_INT8": "0", **off, "OOA_THREADS": t},
             "int8": {"OOA_INT8": "1", **off, "OOA_THREADS": None},
             "lookup": {"OOA_INT8": "0", **on, "OOA_THREADS": None},
             "all": {"OOA_INT8": "1", **on, "OOA_LOOKUP_INT8": "1", "OOA_THREADS": t}}
    if name not in table:
        raise ValueError(f"unknown configuration {name!r}: one of {', '.join(ORDER)}")
    return table[name]


def apply_env(base, switches, device="cpu", steady=True):
    """base environment + one configuration's switches (None removes) + the benchmark's own settings."""
    env = {k: v for k, v in base.items() if k not in CLEARED}
    for k, v in switches.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OOA_CACHE_SIZE="0")    # never an answer from the cache
    if steady:
        env["OOA_STEADY"] = "1"
    else:
        env.pop("OOA_STEADY", None)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def answer_id(res):
    """What the request got, as a short hash: the flow text, the question, or nothing."""
    if res.get("verified") and res.get("flow"):
        text = "flow:" + str(res["flow"])
    elif res.get("question"):
        text = "question:" + str(res["question"])
    else:
        text = "none:" + str(res.get("reason") or res.get("error") or "")
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def tokens_of(res):
    return sum(int(a.get("tokens") or 0) for a in (res.get("attempts") or []) if isinstance(a, dict))


# ---------------------------------------------------------------------------------- one configuration (child)
def child(a):
    """Load the installed model once with this process's OOA_* switches, answer the rows, one JSON line per answer to
    --out as it goes (a stopped run keeps what it answered), then "SPEED {...}" with the run's facts on stdout."""
    rpa = Path(a.rpa)
    for p in (rpa / "training", rpa / "serving", rpa / "assistant", rpa / "eval"):
        sys.path.insert(0, str(p))
    t_load = time.time()
    import torch
    import eval_pc as E
    import ooa_server as S
    from model_backend import NanochatLocal
    device = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    root, cat, ex, fmt = E.current_pack(rpa)
    local = NanochatLocal(root, str(rpa / "nanochat"), source="sft", device=device, catalog=cat)
    router = S.Router(str(cat), str(rpa / "platform"), S.Policy(allow_escalation=False, local_retries=2), local, None,
                      str(ex) if ex else None, fmt)
    load = time.time() - t_load
    t0 = time.time()
    router.run(WARMUP, mode=E.MODE)                # the first answer pays one-time costs: not counted
    warm = time.time() - t0
    rows = json.loads(Path(a.rows).read_text(encoding="utf-8"))
    end = time.time() + a.minutes * 60
    out = Path(a.out)
    done = 0
    with open(out, "w", encoding="utf-8") as f:
        for rid, label, row in rows:
            if time.time() > end:
                print(f"  time limit reached after {done} requests", flush=True)
                break
            t0 = time.time()
            try:
                res = router.run(row["prompt"], mode=E.MODE)
            except Exception as ex_:               # a crash is a failed answer, never stops the benchmark
                res = {"verified": False, "error": str(ex_)[:200]}
            secs = time.time() - t0
            rec = {"id": rid, "set": label, "seconds": round(secs, 3), "tokens": tokens_of(res),
                   "verified": bool(res.get("verified")), "answer": answer_id(res),
                   "jobs": len(res.get("split") or []), "calls": len(res.get("attempts") or [])}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done += 1
            print(f"  {secs:6.1f}s {rec['tokens']:5d} tok {'OK ' if rec['verified'] else '-- '} {label:8s} "
                  f"{row['prompt'][:56]}", flush=True)
    facts = {"device": device, "threads": torch.get_num_threads(), "int8": local.info.get("int8"),
             "threads_from": local.info.get("threads_from"), "interop_threads": local.info.get("interop_threads"),
             "lookup_k": getattr(local, "lookup_k", local.info.get("lookup_k")),         # what decoding really used
             "lookup_totals": getattr(local, "lookup_totals", None), "load_seconds": round(load, 1),
             "warmup_seconds": round(warm, 1), "step": local.info.get("step"), "version": local.info.get("version"),
             "answered": done, "mode": E.MODE}
    print("SPEED " + json.dumps(facts, default=str), flush=True)
    return 0


GRACE_MINUTES = 20              # a child may run this long past its share (loading, the last request); then stopped


def child_cmd(a, rows_file, minutes, out):
    return [sys.executable, "-u", str(Path(__file__).resolve()), "child", "--rpa", str(a.rpa), "--rows", str(rows_file),
            "--minutes", f"{minutes:.2f}", "--device", a.device, "--out", str(out)]


def run_child(a, name, rows_file, minutes, env):
    """One configuration in a fresh process -> (facts or None, rows, error or None)."""
    import threading
    out = Path(a.out) / f"rows_{name}.jsonl"
    out.unlink(missing_ok=True)
    facts, err, tail, killed = None, None, [], []
    try:
        p = subprocess.Popen(child_cmd(a, rows_file, minutes, out), env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        timer = threading.Timer((minutes + GRACE_MINUTES) * 60, lambda: (killed.append(1), p.kill()))
        timer.daemon = True
        timer.start()
        try:
            for line in p.stdout:
                line = line.rstrip()
                if line.startswith("SPEED "):
                    try:
                        facts = json.loads(line[len("SPEED "):])
                    except ValueError:
                        pass
                else:
                    print(f"  [{name}] {line}", flush=True)
                    tail = (tail + [line])[-30:]
            code = p.wait()
        finally:
            timer.cancel()
        if killed:
            err = f"stopped: ran {GRACE_MINUTES} min past its time"
        elif code != 0:
            err = f"exit {code}: " + " | ".join(tail[-6:])
    except OSError as ex:
        err = f"could not start: {ex}"
    rows = []
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return facts, rows, err


# ---------------------------------------------------------------------------------- numbers
def percentile(xs, q):
    """Nearest-rank percentile (q in 0..100) of a non-empty list."""
    s = sorted(xs)
    k = max(0, min(len(s) - 1, math.ceil(q / 100 * len(s)) - 1))
    return s[k]


def summarize(rows, ids, base=None):
    """One configuration's numbers over ids (the requests every configuration answered). base: baseline's rows."""
    by = {r["id"]: r for r in rows}
    got = [by[i] for i in ids if i in by]
    if not got:
        return {"answered": len(rows), "compared": 0}
    secs = [r["seconds"] for r in got]
    toks = sum(r.get("tokens") or 0 for r in got)
    two = [r["seconds"] for r in got if r.get("set") == "composed" or (r.get("jobs") or 0) >= 2]
    out = {"answered": len(rows), "compared": len(got), "median_s": round(statistics.median(secs), 2),
           "p90_s": round(percentile(secs, 90), 2), "mean_s": round(statistics.mean(secs), 2),
           "max_s": round(max(secs), 2), "tokens_per_s": round(toks / sum(secs), 1) if sum(secs) and toks else None,
           "verified": sum(1 for r in got if r.get("verified")),
           "under_gate": sum(1 for s in secs if s <= GATE_SECONDS),
           "two_job_median_s": round(statistics.median(two), 2) if two else None, "two_job_n": len(two)}
    if base is not None:
        b = {r["id"]: r for r in base}
        same = [i for i in ids if i in by and i in b]
        out["same_answers"] = sum(1 for i in same if by[i]["answer"] == b[i]["answer"])
        out["same_of"] = len(same)
        bs = [b[i]["seconds"] for i in same]
        if bs and out["median_s"]:
            out["speedup"] = round(statistics.median(bs) / out["median_s"], 2)
    return out


def table(rep):
    """The short text table of a report."""
    head = (f"{'configuration':22s} {'n':>4s} {'median':>7s} {'p90':>7s} {'mean':>7s} {'tok/s':>7s} {'same':>9s} "
            f"{'verified':>8s} {'2-job':>7s} {'x base':>7s}")
    lines = [f"Speed on this PC ({rep.get('device', 'cpu')}), {rep.get('compared', 0)} requests every configuration "
             f"answered; seconds per request. MVP gate: median <= {GATE_SECONDS:g} s.", head, "-" * len(head)]
    for name in rep.get("order", []):
        c = rep["configs"].get(name, {})
        s = c.get("summary") or {}
        if not s.get("compared"):
            lines.append(f"{LABELS.get(name, name):22s} no answers" + (f" ({c['error']})" if c.get("error") else ""))
            continue

        def f(v, w=7, fmt="{:.2f}"):
            return f"{(fmt.format(v) if v is not None else '-'):>{w}s}"
        same = f"{s['same_answers']}/{s['same_of']}" if "same_answers" in s else "-"
        lines.append(f"{LABELS.get(name, name):22s} {s['compared']:>4d} {f(s['median_s'])} {f(s['p90_s'])} "
                     f"{f(s['mean_s'])} {f(s['tokens_per_s'], fmt='{:.1f}')} {same:>9s} "
                     f"{str(s['verified']) + '/' + str(s['compared']):>8s} {f(s['two_job_median_s'])} "
                     f"{f(s.get('speedup'), fmt='x{:.2f}')}" + ("  (stopped early: " + c["error"] + ")"
                                                                  if c.get("error") else ""))
    for name in rep.get("order", []):
        c = rep["configs"].get(name, {})
        facts = c.get("facts") or {}
        if (c.get("env") or {}).get("OOA_LOOKUP") == "1" and facts and not facts.get("lookup_k"):
            lines.append(f"WARNING: {LABELS.get(name, name)} ran WITHOUT copy decoding (the model reports lookup_k 0)")
    best = rep.get("best")
    if best:
        lines.append(f"\nFastest with the same answers as baseline on at least 95%: {LABELS.get(best, best)} "
                     f"(median {rep['configs'][best]['summary']['median_s']} s): "
                     + ("MEETS the 3 s gate." if rep["configs"][best]["summary"]["median_s"] <= GATE_SECONDS
                        else "not yet under the 3 s gate."))
    for name, sc in (rep.get("score") or {}).items():
        lines.append(f"score {LABELS.get(name, name)}: " + (f"{sc['right']}/{sc['of']} right, {sc['verified']} verified"
                                                            if "right" in sc else sc.get("error", "no score")))
    return "\n".join(lines)


def pick_best(configs, min_same=0.95):
    """The configuration with the lowest median whose answers match baseline on at least min_same of the requests."""
    ok = []
    for name, c in configs.items():
        s = c.get("summary") or {}
        if not s.get("compared") or s.get("median_s") is None:
            continue
        if name != "baseline" and (not s.get("same_of") or s["same_answers"] / s["same_of"] < min_same):
            continue
        ok.append((s["median_s"], name))
    return min(ok)[1] if ok else None


def sample(rpa, per_set, composed):
    """[(id, set, row)]: --per-set from each test set (eval_pc.sample_rows) plus `composed` more composed (two-job)
    requests spread over the rest of eval/compose_requests.jsonl."""
    import eval_pc as E
    rows = E.sample_rows(Path(rpa) / "eval", per_set)
    have = {r[0] for r in rows}
    p = Path(rpa) / "eval" / "compose_requests.jsonl"
    if composed > 0 and p.exists():
        allc = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        free = [i for i in range(len(allc)) if f"composed:{i}" not in have]
        n = min(composed, len(free))
        for k in sorted({free[int((j + 0.5) * len(free) / n)] for j in range(n)}) if n else []:
            rows.append((f"composed:{k}", "composed", allc[k]))
    return rows


# ---------------------------------------------------------------------------------- the 289 score (bench_int8's way)
def score(a, names, rpa, work, threads, lookup_k):
    import eval_pc as E
    root, cat, ex, fmt = E.current_pack(rpa)
    rows = E.sample_rows(rpa / "eval", a.score_per_set)
    # answers of a stopped run are resumed, but only for the same model, catalog, examples and code (as bench_int8)
    stamp = json.dumps([E.file_id(p) for p in sorted((Path(root) / "chatsft_checkpoints" / "d8").glob("model_*.pt"))]
                       + [E.file_id(cat), E.file_id(ex) if ex else "-", E.content_id(rpa / "assistant" / "quantize.py"),
                          E.content_id(rpa / "assistant" / "constrained.py"),
                          E.content_id(rpa / "assistant" / "model_backend.py"), a.score_per_set, lookup_k, threads,
                          "steady" if not a.app_limits else "app limits"])
    sf = work / "score_stamp.json"
    if not sf.exists() or sf.read_text(encoding="utf-8") != stamp:
        for f in work.glob("score_*.json"):
            f.unlink()
        sf.write_text(stamp, encoding="utf-8")
    saved = {k: os.environ.get(k) for k in SWITCHES + CLEARED + ("CUDA_VISIBLE_DEVICES", "OOA_CACHE_SIZE",
                                                                 "OOA_STEADY")}
    out = {}
    try:
        for name in names:
            for k, v in config_env(name, threads, lookup_k).items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            for k in CLEARED:
                os.environ.pop(k, None)
            os.environ["OOA_CACHE_SIZE"] = "0"
            if a.app_limits:                         # the app's clock limits, as the speed part with --app-limits
                os.environ.pop("OOA_STEADY", None)
            else:                                    # as the reference 289 score (eval_pc compare --steady)
                os.environ["OOA_STEADY"] = "1"
            if a.device == "cpu":
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
            th = threads if "OOA_THREADS" in os.environ else 0
            print(f"\nscore: {LABELS[name]}, {len(rows)} test requests, full assistant (at most {a.score_minutes:g} min)",
                  flush=True)
            try:
                E.run_scoring(rpa, f"speed ({name})", root, cat, ex, fmt, rows, a.score_minutes, 2, rpa / "platform",
                              work / f"score_{name}.json", th)
            except (Exception, SystemExit) as ex_:      # a stopped scorer keeps its answers: report what there is
                out[name] = {"error": str(ex_)[:300]}
        done = {n: E._read_scores(work / f"score_{n}.json") for n in names if (work / f"score_{n}.json").exists()}
        common = sorted(set.intersection(*(set(v) for v in done.values()))) if done else []
        for n, res in done.items():
            r_, v_, text = E.summarize(res, common)
            out[n] = {**out.get(n, {}), "right": r_, "verified": v_, "of": len(common), "detail": text}
            print(f"  {LABELS[n]}: {r_}/{len(common)} right, {v_} verified | {text}", flush=True)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="bench", choices=["bench", "child"])
    ap.add_argument("--rpa", default=str(HERE.parent.parent))
    ap.add_argument("--per-set", type=int, default=6, help="requests from each test set (0: all 289)")
    ap.add_argument("--composed", type=int, default=4, help="more long two-job requests on top")
    ap.add_argument("--configs", default=",".join(ORDER))
    ap.add_argument("--threads", type=int, default=0, help="threads of 'threads' and 'all' (0: physical cores)")
    ap.add_argument("--lookup-k", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=90, help="speed part, all configurations together")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--app-limits", action="store_true", help="keep the app's clock limits (default: OOA_STEADY=1)")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--score-per-set", type=int, default=0)
    ap.add_argument("--score-minutes", type=float, default=150, help="per scored configuration")
    ap.add_argument("--score-configs", default="baseline,all")
    ap.add_argument("--out", default=None, help="results folder (default: local_run/speed)")
    ap.add_argument("--rows", default=None, help=argparse.SUPPRESS)          # child only
    a = ap.parse_args(argv)
    if a.cmd == "child":
        return child(a)
    rpa = Path(a.rpa).resolve()
    a.out = str(Path(a.out).resolve() if a.out else rpa / "local_run" / "speed")
    work = Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    names = [n.strip() for n in a.configs.split(",") if n.strip()]
    bad = [n for n in names if n not in ORDER]
    if bad:
        ap.error(f"unknown configuration(s) {', '.join(bad)}: use {', '.join(ORDER)}")
    if "baseline" not in names:
        names.insert(0, "baseline")                  # everything is compared with it
    names = [n for n in ORDER if n in names]
    threads = a.threads or physical_cores()
    rows = sample(rpa, a.per_set, a.composed)
    rows_file = work / "requests.json"
    rows_file.write_text(json.dumps(rows), encoding="utf-8")
    share = max(1.0, a.minutes / len(names))
    print(f"speed: {len(rows)} requests x {len(names)} configurations ({', '.join(LABELS[n] for n in names)}), "
          f"{share:.0f} min each at most, device {a.device}, threads {threads}, lookup {a.lookup_k}", flush=True)
    rep = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "device": a.device, "threads": threads, "lookup_k": a.lookup_k,
           "steady": not a.app_limits, "requests": len(rows), "per_set": a.per_set, "composed_extra": a.composed,
           "cpu_count": os.cpu_count(), "order": names, "configs": {}, "gate_seconds": GATE_SECONDS}
    got = {}
    for name in names:
        print(f"\n=== {LABELS[name]} ===", flush=True)
        env = apply_env(os.environ, config_env(name, threads, a.lookup_k), a.device, not a.app_limits)
        t0 = time.time()
        facts, rrows, err = run_child(a, name, rows_file, share, env)
        got[name] = rrows
        rep["configs"][name] = {"env": {k: v for k, v in config_env(name, threads, a.lookup_k).items()},
                                "facts": facts, "error": err, "wall_minutes": round((time.time() - t0) / 60, 1)}
    answered = [set(r["id"] for r in got[n]) for n in names if got[n]]
    ids = [r[0] for r in rows if answered and all(r[0] in s for s in answered)]
    rep["compared"] = len(ids)
    for name in names:
        rep["configs"][name]["summary"] = summarize(got[name], ids, None if name == "baseline" else got["baseline"])
    rep["best"] = pick_best(rep["configs"])
    if a.score:
        wanted = [n.strip() for n in a.score_configs.split(",") if n.strip() in ORDER]
        rep["score"] = score(a, wanted, rpa, work, threads, a.lookup_k)
    text = table(rep)
    (work / RESULTS).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    (work / TABLE).write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    print("\nreport:", work / RESULTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
