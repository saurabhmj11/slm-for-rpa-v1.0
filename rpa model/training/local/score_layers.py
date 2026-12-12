"""Score the INSTALLED model with the assistant's helper layers switched off and on, on the same test requests:

    off     no flow refiner, no action hints, no action graph (the assistant as v7 was first scored)
    refine  + flow refiner (training/flow_refine.py: missing connect / to_records steps, useless loops)
    hints   + action hints (training/companion_hints.py: actions the request implies, e.g. now / parse / connect)
    on      + action graph (training/action_graph.py + data/action_graph.json: actions that usually go together)

Only code switches change between runs (OOA_REFINE / OOA_HINTS / OOA_GRAPH), so each difference is what that layer adds.
Runs in the order on, off, refine, hints: stopped early, the first two already give the full gain. Nothing is installed.

    python training/local/score_layers.py [--configs on,off,refine,hints] [--per-set 25] [--minutes 240]

Writes <config>.json (per-request results, with seconds and model calls) and summary.json in --out
(default local_run/eval_layers); a stop in the middle continues there."""
import argparse, json, os, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_pc as E

CONFIGS = {"off": ("0", "0", "0"), "refine": ("1", "0", "0"), "hints": ("1", "1", "0"), "on": ("1", "1", "1")}


def timing(res, ids):
    s = sorted(res[i].get("seconds", 0) for i in ids)
    if not s:
        return {}
    return {"median_s": round(statistics.median(s), 1), "p90_s": round(s[int(0.9 * (len(s) - 1))], 1),
            "max_s": s[-1], "total_min": round(sum(s) / 60, 1),
            "calls_avg": round(sum(res[i].get("calls", 0) for i in ids) / len(ids), 2)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(HERE.parent.parent))
    ap.add_argument("--platform", default="")
    ap.add_argument("--configs", default="on,off,refine,hints")
    ap.add_argument("--per-set", type=int, default=25)
    ap.add_argument("--minutes", type=float, default=240, help="at most this long per run")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    names = [c.strip() for c in a.configs.split(",") if c.strip()]
    bad = [c for c in names if c not in CONFIGS]
    if bad:
        raise SystemExit(f"unknown config {bad}; choose from {sorted(CONFIGS)}")
    rpa = Path(a.rpa).resolve()
    platform = Path(a.platform) if a.platform else rpa / "platform"
    out = Path(a.out) if a.out else rpa / "local_run" / "eval_layers"
    out.mkdir(parents=True, exist_ok=True)
    root, cat, ex, fmt = E.current_pack(rpa)
    step = E.newest(root / "chatsft_checkpoints" / "d8")
    if step is None:
        raise SystemExit(f"no installed model in {root / 'chatsft_checkpoints' / 'd8'}")
    graph = rpa / "data" / "action_graph.json"
    print(f"== installed model step {step}, examples: {ex}, action graph: {'yes' if graph.exists() else 'MISSING'}", flush=True)
    if "on" in names and not graph.exists():
        print("   (without data/action_graph.json the 'on' run equals 'hints')", flush=True)
    rows = E.sample_rows(rpa / "eval", a.per_set)
    ids = [r[0] for r in rows]
    res = {}
    for name in names:
        refine, hints, graph_on = CONFIGS[name]
        print(f"\n== {name.upper()}: refiner {refine}, hints {hints}, graph {graph_on} ({len(rows)} requests)", flush=True)
        os.environ.update(OOA_REFINE=refine, OOA_HINTS=hints, OOA_GRAPH=graph_on)
        res[name] = E.run_scoring(rpa, f"layers {name}", root, cat, ex, fmt, rows, a.minutes, a.retries, platform,
                                  out / f"{name}.json", a.threads)
    both = [i for i in ids if all(i in res[n] for n in names)]
    summary = {"step": step, "requests": len(both), "configs": {}}
    print(f"\n== results on the {len(both)} requests every run finished")
    for name in names:
        r, v, text = E.summarize(res[name], both)
        summary["configs"][name] = {"right": r, "verified": v, "by_set": text, **timing(res[name], both)}
        t = summary["configs"][name]
        print(f"  {name:6s}: {r}/{len(both)} right, {v} verified | {text}\n          "
              f"median {t.get('median_s')} s, p90 {t.get('p90_s')} s, max {t.get('max_s')} s, "
              f"{t.get('calls_avg')} model calls per request")
    if "on" in names and "off" in names:
        gained = [i for i in both if res["on"][i]["right"] and not res["off"][i]["right"]]
        lost = [i for i in both if res["off"][i]["right"] and not res["on"][i]["right"]]
        summary.update(gained=gained, lost=lost)
        print(f"  right only with the layers: {len(gained)} {gained}\n  right only without them: {len(lost)} {lost}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
