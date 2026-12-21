"""The whole golden pipeline in one go: fetch -> filter -> extract -> map -> verify -> split -> attribution.

    python training/golden/run_all.py --offline                    # from the vetted samples, no network
    python training/golden/run_all.py --work W --limit 40          # online (falls back to the samples on failure)
    python training/golden/run_all.py --offline --from map         # re-run from a step (the earlier outputs stay)

Everything goes under --work (default $OOA_GOLDEN_DIR, else ~/.cache/ooa_golden; never inside the repository):
raw/, clean/, requests.jsonl, pool/, auto_gold.jsonl, review_queue/, gold_inbox/ (a person's checked flows),
verified.jsonl, rejected.jsonl and golden_out/ (eval candidates, train / train_sa, paraphrase bank, leak report,
ATTRIBUTION.md, attribution.jsonl). Each step's report is printed; run_report.json collects them.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden_common as C  # noqa: E402
import gold_lib as L  # noqa: E402

STEPS = ("fetch", "filter", "extract", "map", "verify", "split", "attribution")


def run(work, offline=True, limit=None, pool_n=None, seed=26, start="fetch", catalog=None, schema=None,
        eval_dir=None, spot=None, allow_in_repo=False, log=print):
    import fetch_sources, filter_human, extract_requests, map_to_flows, verify_gold, split, build_attribution
    work = Path(work)
    if C.inside_git_repo(work) and not allow_in_repo:
        raise SystemExit(f"{work} is inside a git repository: pick --work outside it (raw downloads are never "
                         "committed), or pass --allow-in-repo")
    cat, sch = L.default_paths()
    catalog, schema = catalog or cat, schema or sch
    cfg = C.load_sources()
    todo = STEPS[STEPS.index(start):]
    rep = {}
    if "fetch" in todo:
        lines = fetch_sources.run(work / "raw", offline=offline, limit=limit, cfg=cfg, allow_in_repo=allow_in_repo,
                                  log=log)
        rep["fetch"] = {"sources": len(lines), "failed": [l["src"] for l in lines if l["status"] != "ok"],
                        "modes": sorted({l.get("mode") for l in lines})}
    if "filter" in todo:
        r = filter_human.run(work / "raw", work / "clean", cfg=cfg, log=log)
        rep["filter"] = {k: v["kept"] for k, v in r.items()}
    if "extract" in todo:
        _, r = extract_requests.run(work / "clean", work / "requests.jsonl", catalog=catalog, cfg=cfg, log=log)
        rep["extract"] = {"kept": r["kept"], "read": r["read"]}
    if "map" in todo:
        _, _, r = map_to_flows.run(work / "requests.jsonl", work, catalog, schema,
                                   pool_n=pool_n or map_to_flows.POOL_N, seed=seed, clean=work / "clean", log=log)
        rep["map"] = r
    if "verify" in todo:
        _, _, r = verify_gold.run(work / "auto_gold.jsonl", work, catalog, schema, inbox=work / "gold_inbox",
                                  requests=work / "requests.jsonl", spot=spot, queue=work / "review_queue", log=log)
        rep["verify"] = r
    if "split" in todo:
        rep["split"] = split.run(work / "verified.jsonl", work / "requests.jsonl", work / "golden_out",
                                 eval_dir if eval_dir is not None else C.REPO / "eval", catalog, cfg=cfg,
                                 allow_in_repo=allow_in_repo, log=log)
    if "attribution" in todo:
        rows = build_attribution.run(work / "golden_out", work / "requests.jsonl", cfg=cfg, log=log)
        rep["attribution"] = {"rows": len(rows)}
    (work / "run_report.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    log(f"[run_all] done -> {work} (run_report.json)")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(C.work_dir()))
    ap.add_argument("--offline", action="store_true", help="use the vetted local samples, no network")
    ap.add_argument("--limit", type=int, default=None, help="online: max rows / files per source")
    ap.add_argument("--pool-n", type=int, default=None, help="generator flows in the matching pool")
    ap.add_argument("--seed", type=int, default=26)
    ap.add_argument("--from", dest="start", choices=STEPS, default="fetch")
    ap.add_argument("--catalog", default=None)
    ap.add_argument("--schema", default=None)
    ap.add_argument("--eval-dir", default=None, help="test sets the leak filter guards (default: the repo's eval/)")
    ap.add_argument("--spot-results", default=None, help="CSV id,ok of a person's spot check")
    ap.add_argument("--allow-in-repo", action="store_true")
    a = ap.parse_args(argv)
    run(a.work, a.offline, a.limit, a.pool_n, a.seed, a.start, a.catalog, a.schema, a.eval_dir, a.spot_results,
        a.allow_in_repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
