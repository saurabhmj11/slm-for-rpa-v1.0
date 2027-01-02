"""More database questions for training: WikiSQL train -> data/golden/prompts/train_more.jsonl.gz.

    python training/golden/export_more.py WORK_DIR            # WORK_DIR outside the repository
    python training/golden/export_more.py WORK_DIR --no-fetch # reuse WORK_DIR/raw

The golden pipeline's own steps on one source (fetch, filter, extract, map, verify), then only rows of the auto tier
that are not in the existing prompts, not close to an eval prompt and not changed by scrubbing. At most PER_TABLE
rows of one table, TARGET rows in all, picked in a stable order, so a rerun on the pinned release gives the same file.
Columns are those of train_full.jsonl.gz.
"""
import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import golden_common as C  # noqa: E402
import gold_lib as L  # noqa: E402

SID = "wikisql"
TARGET = 5000
PER_TABLE = 3
OUT = C.REPO / "data" / "golden"
NAME = "train_more.jsonl.gz"


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def pick(reqs, per_table=PER_TABLE, limit=None):
    """reqs in stable order, at most per_table of one table."""
    n, out = collections.Counter(), []
    for r in sorted(reqs, key=lambda r: (L.stable_frac(r["id"], "more"), r["id"])):
        if n[r["group"]] < per_table and (limit is None or len(out) < limit):
            n[r["group"]] += 1
            out.append(r)
    return out


def main(argv=None):
    import extract_requests as X
    import fetch_sources
    import filter_human
    import map_to_flows
    import split
    import verify_gold

    cat, schema = L.default_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args(argv)
    work = Path(a.work)
    if C.inside_git_repo(work):
        raise SystemExit(f"{work} is inside a git repository: pick a folder outside it")
    cfg = C.load_sources()
    if not a.no_fetch:
        fetch_sources.run(work / "raw", only=[SID], fallback=False, timeout=300, cfg=cfg)
    filter_human.run(work / "raw", work / "clean", only=[SID], cfg=cfg)
    reqs, _ = X.run(work / "clean", work / "all_requests.jsonl", catalog=cat, cfg=cfg, only=[SID])

    # nothing that is already a prompt, is close to an eval prompt, or lost words to the scrubber
    old = read_gz(OUT / "prompts" / "human_prompts.jsonl.gz")
    evals = [r for p in sorted((OUT / "eval_candidates").glob("*.jsonl")) for r in C.read_jsonl(p)]
    eval_texts = split.eval_prompts(C.REPO / "eval") + [r.get("request") or r.get("prompt") or "" for r in evals] \
        + [r["text"] for r in old if r["eval_only"] or r["flow"] == "eval_candidate"]
    have = {X.norm_key(t) for t in [r["text"] for r in old] + eval_texts}
    leak = split.Leak(eval_texts)
    fresh = [r for r in reqs if not r["scrubbed"] and X.norm_key(r["text"]) not in have]
    fresh = [r for r in pick(fresh, limit=TARGET * 6 // 5) if not leak.why(r["text"])]
    C.write_jsonl(work / "requests.jsonl", fresh)

    map_to_flows.run(work / "requests.jsonl", work, cat, schema, clean=work / "clean")
    kept, _, _ = verify_gold.run(work / "auto_gold.jsonl", work, cat, schema, requests=work / "requests.jsonl")
    rows = pick([r for r in kept if r["tier"] == "auto"], limit=TARGET)
    out = [split.train_row(r) for r in rows]
    for r in out:
        r["mode"] = "db_question"
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode("utf-8")
    (OUT / "prompts" / NAME).write_bytes(gzip.compress(data, 9, mtime=0))
    print(f"[more] {len(out)} rows from {len({r['group'] for r in out})} tables -> {OUT / 'prompts' / NAME}")


if __name__ == "__main__":
    main()
