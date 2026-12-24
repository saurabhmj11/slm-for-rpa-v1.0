"""Faster decoding without retraining, measured on this PC: copy decoding (OOA_LOOKUP, constrained.PromptLookup) and
int8 weights (OOA_INT8, quantize.py), each against plain float decoding. Nothing is installed or changed.

    python assistant/bench_decode.py [--n 40] [--int8] [--k 8] [--quick] [--score --per-set 25] [--threads 0]

Each variant runs in its own process (threads and int8 are per process) over the same test requests (eval sets, the
same seeds):
  float          plain decoding (today's app)                       the reference
  float+lookup   copy decoding, OOA_LOOKUP=1, OOA_LOOKUP_K=--k
  int8, int8+lookup   with --int8
Default: the full assistant per request (Router.run in auto mode: split into jobs, step builder, repair), timed end to
end: that is the MVP gate (notes/PLAN_DEC_2026.md step 6: median <= 3 s per request on a CPU). --quick: one answer per
request (NanochatLocal.generate on the app prompt), the decoder alone.
Reported per variant: median / p90 / mean seconds per request, tokens per second (--quick), the share of requests whose
answer (the final flow, or the text with --quick) is EXACTLY the float answer, and for lookup the draft acceptance.
The full assistant has time budgets (split / step-builder deadlines): a faster variant can fit work a slower one cut,
so an answer can differ for that reason alone; --quick compares the decoder without any budget.
Copy decoding is exact up to float rounding (see constrained.py); keep it on only when the same-answer share is 100%
or the differing answers score the same: --score runs the full scoring (eval_pc.run_scoring) for float and
float+lookup on --per-set requests per set (0 = all 289) and compares right / verified.
To switch copy decoding on for the app once measured: constrained.LOOKUP_DEFAULT = True (CPU, float only), or set
OOA_LOOKUP=1 in the environment. CPU threads: every variant runs with OOA_THREADS=--threads (0: auto, the physical
cores); the app itself only sets threads when OOA_THREADS is set (quantize.set_cpu_threads).
Results: local_run/decode/bench.json."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA_DEFAULT = HERE.parent

VARIANTS = {"float": {"OOA_INT8": "0", "OOA_LOOKUP": "0"},
            "float+lookup": {"OOA_INT8": "0", "OOA_LOOKUP": "1"},
            "int8": {"OOA_INT8": "1", "OOA_LOOKUP": "0"},
            # copy decoding under int8 is opt-in (OOA_LOOKUP_INT8, constrained.lookup_k): this variant measures it
            "int8+lookup": {"OOA_INT8": "1", "OOA_LOOKUP": "1", "OOA_LOOKUP_INT8": "1"}}


def _paths(rpa):
    for p in (rpa / "training" / "local", rpa / "training", rpa / "serving", rpa / "assistant", rpa / "eval"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def child(a):
    """One variant (from the environment) -> 'BENCH {json}' on stdout."""
    rpa = Path(a.rpa)
    _paths(rpa)
    import eval_pc as E
    import ooa_server as S
    from model_backend import NanochatLocal
    root, cat, ex, fmt = E.current_pack(rpa)
    local = NanochatLocal(root, str(rpa / "nanochat"), source="sft", device="cpu", catalog=cat)
    router = S.Router(str(cat), str(rpa / "platform"), S.Policy(allow_escalation=False), local, None,
                      str(ex) if ex else None, fmt)
    rows = E.sample_rows(rpa / "eval", a.per_set)[:a.n] if a.n > 0 else E.sample_rows(rpa / "eval", a.per_set)
    out = []
    for rid, _label, row in rows:
        t0 = time.time()
        if a.quick:
            text = local.generate(router.prompt(row["prompt"]))
            st = getattr(local, "last_stats", {}) or {}
            out.append({"id": rid, "answer": text, "seconds": round(time.time() - t0, 3), "tokens": st.get("tokens")})
            continue
        try:
            res = router.run(row["prompt"], mode="auto")
            ans = json.dumps(res.get("flow"), sort_keys=True) if res.get("verified") else \
                "UNVERIFIED " + json.dumps(res.get("flow") or res.get("question") or res.get("error"), sort_keys=True,
                                           default=str)
        except Exception as ex_:                          # a crash is an answer too (and must match)
            ans = "ERROR " + str(ex_)[:200]
        out.append({"id": rid, "answer": ans, "seconds": round(time.time() - t0, 3), "tokens": None})
    info = {k: local.info.get(k) for k in ("threads", "threads_from", "interop_threads", "lookup_k", "int8",
                                           "lookup_note")}
    print("BENCH " + json.dumps({"info": info, "lookup": local.lookup_totals, "rows": out}))


def run_variant(a, name, k):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OOA_LOOKUP_K=str(k), **VARIANTS[name])
    env["OOA_THREADS"] = str(a.threads) if a.threads else "auto"
    cmd = [sys.executable, "-u", __file__, "child", "--rpa", a.rpa, "--n", str(a.n), "--per-set", str(a.per_set)]
    if a.quick:
        cmd.append("--quick")
    print(f"  {name} ...", flush=True)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    line = next((l for l in r.stdout.splitlines() if l.startswith("BENCH ")), None)
    if r.returncode != 0 or line is None:
        raise SystemExit(f"{name} run failed (exit {r.returncode}):\n{(r.stderr or r.stdout)[-2000:]}")
    return json.loads(line[len("BENCH "):])


def summary(res, ref):
    secs = [r["seconds"] for r in res["rows"]]
    toks = sum(r["tokens"] or 0 for r in res["rows"])
    q = sorted(secs)
    same = sum(x["answer"] == y["answer"] for x, y in zip(res["rows"], ref["rows"]))
    lk = res.get("lookup") or {}
    s = {"requests": len(secs), "median_s": round(statistics.median(secs), 2) if secs else None,
         "p90_s": round(q[min(len(q) - 1, int(0.9 * len(q)))], 2) if q else None,
         "mean_s": round(sum(secs) / max(1, len(secs)), 2),
         "tokens_per_second": round(toks / sum(secs), 1) if toks and sum(secs) else None,
         "same_answer": same, "compared": min(len(res["rows"]), len(ref["rows"])),
         "differs": [x["id"] for x, y in zip(res["rows"], ref["rows"]) if x["answer"] != y["answer"]],
         "info": res.get("info")}
    if lk.get("drafted"):
        s["drafts_accepted"] = round(lk["accepted"] / lk["drafted"], 3)
        s["tokens_per_check"] = round((lk["accepted"] + lk["checks"]) / lk["checks"], 2)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="bench", choices=["bench", "child"])
    ap.add_argument("--rpa", default=str(RPA_DEFAULT))
    ap.add_argument("--n", type=int, default=40, help="test requests (0 = every request of --per-set)")
    ap.add_argument("--per-set", type=int, default=0, help="requests taken per eval set before --n (0 = all)")
    ap.add_argument("--k", type=int, default=8, help="copy-decoding drafts per check (OOA_LOOKUP_K)")
    ap.add_argument("--int8", action="store_true", help="also int8 and int8 + copy decoding")
    ap.add_argument("--quick", action="store_true", help="one answer per request instead of the full assistant")
    ap.add_argument("--threads", type=int, default=0, help="OOA_THREADS for every variant (0 = auto: physical cores)")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--minutes", type=float, default=180)
    a = ap.parse_args(argv)
    if a.cmd == "child":
        return child(a)
    rpa = Path(a.rpa)
    work = rpa / "local_run" / "decode"
    work.mkdir(parents=True, exist_ok=True)
    names = ["float", "float+lookup"] + (["int8", "int8+lookup"] if a.int8 else [])
    print(f"{'one answer' if a.quick else 'full assistant (auto)'} per request, {a.n or 'all'} requests, variants: "
          + ", ".join(names), flush=True)
    res = {n: run_variant(a, n, a.k) for n in names}
    rep = {"mode": "quick" if a.quick else "auto", "k": a.k, "variants": {}}
    ref = res["float"]
    for n in names:
        s = summary(res[n], ref)
        rep["variants"][n] = s
        extra = (f" | drafts kept {s['drafts_accepted']:.0%}, {s['tokens_per_check']} tokens per check"
                 if "drafts_accepted" in s else "")
        print(f"  {n:13s} median {s['median_s']} s  p90 {s['p90_s']} s  mean {s['mean_s']} s"
              + (f"  {s['tokens_per_second']} tok/s" if s["tokens_per_second"] else "")
              + f" | same answer as float {s['same_answer']}/{s['compared']}{extra}")
    base = rep["variants"]["float"]["median_s"]
    for n in names[1:]:
        m = rep["variants"][n]["median_s"]
        if base and m:
            rep["variants"][n]["speedup_median"] = round(base / m, 2)
            print(f"  {n}: x{base / m:.2f} on the median")
    best = min(rep["variants"].values(), key=lambda s: s["median_s"] or 1e9)
    print(f"  MVP gate (median <= 3 s per request): {'met' if (best['median_s'] or 1e9) <= 3 else 'not met'} "
          f"(best median {best['median_s']} s)")
    if a.score:
        _paths(rpa)
        import eval_pc as E
        root, cat, ex, fmt = E.current_pack(rpa)
        rows = E.sample_rows(rpa / "eval", a.per_set)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""        # both on the CPU: copy decoding is meant for the CPU app
        os.environ["OOA_LOOKUP_K"] = str(a.k)
        os.environ["OOA_THREADS"] = str(a.threads) if a.threads else "auto"
        rep["score"] = {}
        for name in ("float", "float+lookup"):
            os.environ.update(VARIANTS[name])
            out = work / f"score_{name.replace('+', '_')}.json"
            out.unlink(missing_ok=True)                 # never resumed: the decoding code may have changed
            print(f"\nscore: {name}, {len(rows)} test requests, full assistant (at most {a.minutes:g} min)", flush=True)
            E.run_scoring(rpa, f"installed ({name})", root, cat, ex, fmt, rows, a.minutes, 2, rpa / "platform", out,
                          a.threads)
        for k in ("OOA_LOOKUP", "OOA_INT8"):
            os.environ.pop(k, None)
        f0, f1 = (E._read_scores(work / f"score_{n}.json") for n in ("float", "float_lookup"))
        common = sorted(set(f0) & set(f1))
        for name, sc in (("float", f0), ("float+lookup", f1)):
            r_, v_, t_ = E.summarize(sc, common)
            print(f"  {name}: {r_}/{len(common)} right, {v_} verified | {t_}")
            rep["score"][name] = {"right": r_, "verified": v_, "of": len(common)}
    (work / "bench.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("report:", work / "bench.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
