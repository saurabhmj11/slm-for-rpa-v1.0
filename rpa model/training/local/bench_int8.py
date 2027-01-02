"""Is int8 (assistant/quantize.py, OOA_INT8=1) worth switching on? Speed, same answers, and the score, installed model
float vs int8 on this CPU. Nothing is installed or changed.

    python training/local/bench_int8.py [--n 30] [--score] [--per-set 25] [--minutes 120] [--threads 0]

1. speed (always): the installed model writes answers to --n test requests (their app prompts, the same seed), once in
   float32 and once with int8 weights, each in its own process: tokens per second, seconds per answer, model memory,
   and the share of answers that come out exactly the same.
2. --score: both run the full assistant on the test sets (eval_pc.run_scoring; --per-set per set, 0 = all 289) and the
   right / verified counts are compared. Keep int8 only when it is not lower.
Results: local_run/int8/bench.json (and int8_float.json / int8_int8.json with the per-request scores)."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def speed_child(a):
    """One variant (OOA_INT8 from the environment): answers to the first n sampled requests -> JSON on stdout."""
    rpa = Path(a.rpa)
    for p in (rpa / "training", rpa / "serving", rpa / "assistant"):
        sys.path.insert(0, str(p))
    import torch
    import eval_pc as E
    import ooa_server as S
    from model_backend import NanochatLocal
    torch.set_num_threads(a.threads or os.cpu_count() or 4)
    root, cat, ex, fmt = E.current_pack(rpa)
    local = NanochatLocal(root, str(rpa / "nanochat"), source="sft", device="cpu", catalog=cat)
    router = S.Router(str(cat), str(rpa / "platform"), S.Policy(allow_escalation=False), local, None,
                      str(ex) if ex else None, fmt)
    rows = E.sample_rows(rpa / "eval", 0)[:a.n]
    out = []
    for rid, _label, row in rows:
        prompt = router.prompt(row["prompt"])
        t0 = time.time()
        text = local.generate(prompt)
        st = getattr(local, "last_stats", {}) or {}
        out.append({"id": rid, "text": text, "seconds": round(time.time() - t0, 3), "tokens": st.get("tokens")})
    print("BENCH " + json.dumps({"info": local.info.get("int8"), "rows": out}))


def run_variant(a, int8):
    env = dict(os.environ, OOA_INT8="1" if int8 else "0", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "-u", __file__, "child", "--rpa", a.rpa, "--n", str(a.n), "--threads", str(a.threads)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    line = next((l for l in r.stdout.splitlines() if l.startswith("BENCH ")), None)
    if r.returncode != 0 or line is None:
        raise SystemExit(f"{'int8' if int8 else 'float'} run failed (exit {r.returncode}):\n{(r.stderr or r.stdout)[-2000:]}")
    return json.loads(line[len("BENCH "):])


def summary(res):
    secs = sum(r["seconds"] for r in res["rows"])
    toks = sum(r["tokens"] or 0 for r in res["rows"])
    return {"answers": len(res["rows"]), "seconds_per_answer": round(secs / max(1, len(res["rows"])), 2),
            "tokens_per_second": round(toks / secs, 1) if secs and toks else None, "int8": res.get("info")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="bench", choices=["bench", "child"])
    ap.add_argument("--rpa", default=str(HERE.parent.parent))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--per-set", type=int, default=25)
    ap.add_argument("--minutes", type=float, default=120)
    a = ap.parse_args(argv)
    if a.cmd == "child":
        return speed_child(a)
    rpa = Path(a.rpa)
    work = rpa / "local_run" / "int8"
    work.mkdir(parents=True, exist_ok=True)
    print(f"speed: {a.n} answers, float32 then int8 (each in its own process)", flush=True)
    fl, q8 = run_variant(a, False), run_variant(a, True)
    same = sum(x["text"] == y["text"] for x, y in zip(fl["rows"], q8["rows"]))
    rep = {"float": summary(fl), "int8": summary(q8), "same_answers": same, "compared": len(fl["rows"])}
    f, q = rep["float"], rep["int8"]
    print(f"  float32: {f['seconds_per_answer']} s per answer, {f['tokens_per_second']} tokens/s")
    print(f"  int8   : {q['seconds_per_answer']} s per answer, {q['tokens_per_second']} tokens/s | {q['int8']}")
    print(f"  same answer {same}/{len(fl['rows'])}"
          + (f" | speed-up x{f['seconds_per_answer'] / q['seconds_per_answer']:.2f}" if q["seconds_per_answer"] else ""))
    if a.score:
        import eval_pc as E
        root, cat, ex, fmt = E.current_pack(rpa)
        rows = E.sample_rows(rpa / "eval", a.per_set)
        rep["score"] = {}
        # scores of a stopped run are resumed, but only for the same model, catalog, examples and code
        stamp = json.dumps([E.file_id(p) for p in sorted((Path(root) / "chatsft_checkpoints" / "d8").glob("model_*.pt"))]
                           + [E.file_id(cat), E.file_id(ex) if ex else "-", E.content_id(rpa / "assistant" / "quantize.py"),
                              a.per_set])
        sf = work / "score_stamp.json"
        if not sf.exists() or sf.read_text(encoding="utf-8") != stamp:
            for name in ("float", "int8"):
                (work / f"int8_{name}.json").unlink(missing_ok=True)
            sf.write_text(stamp, encoding="utf-8")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""        # int8 is CPU only: both scores on the CPU, or "int8" is float
        for name, flag in (("float", "0"), ("int8", "1")):
            os.environ["OOA_INT8"] = flag
            print(f"\nscore: {name}, {len(rows)} test requests, full assistant (at most {a.minutes:g} min)", flush=True)
            E.run_scoring(rpa, f"installed ({name})", root, cat, ex, fmt, rows, a.minutes, 2, rpa / "platform",
                          work / f"int8_{name}.json", a.threads)
        os.environ.pop("OOA_INT8", None)
        common = set(E._read_scores(work / "int8_float.json")) & set(E._read_scores(work / "int8_int8.json"))
        for name in ("float", "int8"):
            res = E._read_scores(work / f"int8_{name}.json")
            r_, v_, t_ = E.summarize(res, sorted(common))
            print(f"  {name}: {r_}/{len(common)} right, {v_} verified | {t_}")
            rep["score"][name] = {"right": r_, "verified": v_, "of": len(common)}
    (work / "bench.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("report:", work / "bench.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
