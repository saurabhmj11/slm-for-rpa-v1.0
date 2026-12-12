"""Score the INSTALLED model twice on the same test requests: without the flow refiner (OOA_REFINE=0) and with it.
Only the code changes between the two runs, so the difference is what the refiner adds. Nothing is installed.

    python training/local/score_refiner.py [--per-set 25] [--minutes 240] [--out local_run/eval_refiner]

Writes off.json / on.json (per-request results) and summary.json in --out; a stop in the middle continues there."""
import argparse, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_pc as E


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rpa", default=str(HERE.parent.parent))
    ap.add_argument("--platform", default="")
    ap.add_argument("--per-set", type=int, default=25)
    ap.add_argument("--minutes", type=float, default=240, help="at most this long per run")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa).resolve()
    platform = Path(a.platform) if a.platform else rpa / "platform"
    out = Path(a.out) if a.out else rpa / "local_run" / "eval_refiner"
    out.mkdir(parents=True, exist_ok=True)
    root, cat, ex, fmt = E.current_pack(rpa)
    step = E.newest(root / "chatsft_checkpoints" / "d8")
    if step is None:
        raise SystemExit(f"no installed model in {root / 'chatsft_checkpoints' / 'd8'}")
    rows = E.sample_rows(rpa / "eval", a.per_set)
    ids = [r[0] for r in rows]
    print(f"== installed model step {step}, {len(rows)} requests, examples: {ex}", flush=True)
    res = {}
    for name, flag in (("off", "0"), ("on", "1")):
        print(f"\n== refiner {name.upper()}", flush=True)
        os.environ["OOA_REFINE"] = flag
        res[name] = E.run_scoring(rpa, f"refiner {name}", root, cat, ex, fmt, rows, a.minutes, a.retries, platform,
                                  out / f"{name}.json", a.threads)
    both = [i for i in ids if i in res["off"] and i in res["on"]]
    summary = {"step": step, "requests": len(both)}
    print(f"\n== results on the {len(both)} requests both runs finished")
    for name in ("off", "on"):
        r, v, text = E.summarize(res[name], both)
        summary[name] = {"right": r, "verified": v, "by_set": text}
        print(f"  refiner {name:3s}: {r}/{len(both)} right, {v} verified | {text}")
    gained = [i for i in both if res["on"][i]["right"] and not res["off"][i]["right"]]
    lost = [i for i in both if res["off"][i]["right"] and not res["on"][i]["right"]]
    summary.update(gained=gained, lost=lost)
    print(f"  right only with the refiner: {len(gained)} {gained}\n  right only without it: {len(lost)} {lost}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
