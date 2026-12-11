"""Score the INSTALLED model on the long requests answered whole and answered job by job (serving/request_split.py):

    whole   as the app answers now
    split   a request that names its jobs one after another ("... . Then ...") answered job by job, the answers joined

Only requests the splitter cuts into 2+ jobs are scored (the others are answered the same way in both runs). Only the
OOA_SPLIT switch changes between the runs, with steady scoring (no time limits), so the difference is what splitting
adds. Nothing is installed: when split wins, the app is switched on in serving/policy (split_request).

    python training/local/score_split.py [--limit 0] [--minutes 120]

Writes whole.json, split.json and summary.json in --out (default local_run/eval_split); a stop continues there."""
import argparse, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "serving"))
import eval_pc as E               # noqa: E402
import request_split as RS        # noqa: E402

CONFIGS = {"whole": "0", "split": "1"}


def long_rows(eval_dir, limit=0):
    """The test requests the splitter cuts into 2+ jobs ([(id, set, row)]), at most limit (0: all), sets mixed."""
    rows = [r for r in E.sample_rows(eval_dir, 0) if len(RS.split_request(r[2]["prompt"])) >= 2]
    if limit and len(rows) > limit:
        rows = [rows[int(i * len(rows) / limit)] for i in range(limit)]
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(HERE.parent.parent))
    ap.add_argument("--platform", default="")
    ap.add_argument("--limit", type=int, default=0, help="at most this many requests (0: all that split)")
    ap.add_argument("--minutes", type=float, default=120, help="at most this long per run")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa).resolve()
    platform = Path(a.platform) if a.platform else rpa / "platform"
    out = Path(a.out) if a.out else rpa / "local_run" / "eval_split"
    out.mkdir(parents=True, exist_ok=True)
    root, cat, ex, fmt = E.current_pack(rpa)
    step = E.newest(root / "chatsft_checkpoints" / "d8")
    if step is None:
        raise SystemExit(f"no installed model in {root / 'chatsft_checkpoints' / 'd8'}")
    rows = long_rows(rpa / "eval", a.limit)
    ids = [r[0] for r in rows]
    print(f"== installed model step {step}: {len(rows)} long requests that split into jobs", flush=True)
    os.environ["OOA_STEADY"] = "1"                 # no wall-clock limits: the same model gives the same answers
    res = {}
    for name, switch in CONFIGS.items():
        print(f"\n== {name.upper()} ({len(rows)} requests)", flush=True)
        os.environ["OOA_SPLIT"] = switch
        res[name] = E.run_scoring(rpa, f"split {name}", root, cat, ex, fmt, rows, a.minutes, a.retries, platform,
                                  out / f"{name}.json", a.threads)
    both = [i for i in ids if all(i in res[n] for n in CONFIGS)]
    summary = {"step": step, "requests": len(both), "configs": {}}
    print(f"\n== results on the {len(both)} requests both runs finished")
    for name in CONFIGS:
        r, v, text = E.summarize(res[name], both)
        used = sum(1 for i in both if res[name][i].get("split"))
        cut, loop = E.stop_counts(res[name], both)
        summary["configs"][name] = {"right": r, "verified": v, "by_set": text, "answered_in_jobs": used,
                                    "cut": cut, "loop": loop}
        print(f"  {name:5s}: {r}/{len(both)} right, {v} verified | {text}"
              + (f"\n         {used} answered job by job (the rest fell back to whole)" if name == "split" else ""))
    gained = [i for i in both if res["split"][i]["right"] and not res["whole"][i]["right"]]
    lost = [i for i in both if res["whole"][i]["right"] and not res["split"][i]["right"]]
    summary.update(gained=gained, lost=lost)
    print(f"  right only when split: {len(gained)}   right only when whole: {len(lost)}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
