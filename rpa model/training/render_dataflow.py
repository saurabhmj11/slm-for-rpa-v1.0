"""Render gen_dataflow.py's neutral records into training chat rows, exactly as render_dataset.py renders the rest of
train_data/sft_render (same settings as its render_report.json), but with the FULL existing example index for the
"Similar:" lines (render_dataset --extra would index only the new rows).

Writes:
  OUT_DIR/dataflow_train.jsonl        the chat rows (picked up by sft_setup as a *_train.jsonl file)
  OUT_DIR/examples_dataflow.jsonl     the new requests' example-index rows, to append to sft_render/examples.jsonl

Usage: python render_dataflow.py NEUTRAL.jsonl SFT_RENDER_DIR OUT_DIR [--extra-index R/sft/examples.jsonl]
       [--base-examples FILE] [--index-records RECORDS.jsonl]
  --base-examples: the example index to start from (default SFT_RENDER_DIR/examples.jsonl)
  --index-records: the requests that join the index are these records' (default: every record rendered); with it,
                   examples_dataflow.jsonl holds these records' index rows. Round 2c renders shards of 150,000 records
                   in parallel, each with the same index (the served examples file), so the "Similar:" lines a row is
                   trained with are the ones the assistant will show.
Split-task records ({"kind": "split", "request", "jobs"}, make_jobs_data.py) are rendered as they are (no context, so
nothing to cut): never split into parts, never in the example index (they have no flow), counted as "split".
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ooa_format as F    # noqa: E402
import repair as RP       # noqa: E402
import retrieval          # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("sft_render")
    ap.add_argument("out_dir")
    ap.add_argument("--extra-index", nargs="*", default=[])
    ap.add_argument("--name", default="dataflow_train.jsonl")
    ap.add_argument("--base-examples", default="")
    ap.add_argument("--index-records", default="")
    a = ap.parse_args(argv)
    t0 = time.time()
    src = Path(a.sft_render)
    rep = json.load(open(src / "render_report.json", encoding="utf-8"))["settings"]
    entries = [json.loads(l) for l in open(src / "catalog.jsonl", encoding="utf-8") if l.strip()]
    cat = {e["id"]: e for e in entries}
    index = retrieval.ActionIndex(entries)
    recs = [json.loads(l) for l in open(a.records, encoding="utf-8") if l.strip()]
    fixes = sum(1 for r in recs if r.get("flow") is not None and RP.session_fix(r["flow"], cat))   # clarify: no flow
    base = [json.loads(l) for l in open(a.base_examples or src / "examples.jsonl", encoding="utf-8") if l.strip()]
    for p in a.extra_index:
        base += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    idx_recs = ([json.loads(l) for l in open(a.index_records, encoding="utf-8") if l.strip()] if a.index_records
                else recs)
    new_index = F.ExampleIndex.from_flows([(r["request"], r["flow"]) for r in idx_recs if r.get("flow") is not None])
    ex_index = F.ExampleIndex(base + new_index.rows)
    print(f"{len(recs)} records ({fixes} given a missing open/save), example index {len(ex_index)} rows "
          f"({len(new_index)} new) in {time.time() - t0:.0f}s, context {rep.get('context_version') or F.CONTEXT_V1}")
    # the same context layout as the base render (and as the server, which reads it from render_report): a render that
    # does not say it is ctx-v1. Before 11 Dec this was not passed, so these rows were always ctx-v1.
    opts = dict(answer_format=rep["answer_format"], gold_dropout=rep["gold_dropout"], dropout_frac=tuple(rep["dropout_frac"]),
                context_version=rep.get("context_version") or F.CONTEXT_V1)
    k, vr, mc, mt = rep["k"], rep["variables_rate"], rep["max_chars"], rep["max_tokens"]
    rng = random.Random(f"{rep['seed']}:{a.name}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = {"written": 0, "part": 0, "split": 0, "split_long": 0, "too_long": 0, "unusable": 0, "chars": 0,
         "max_chars": 0}
    with open(out / a.name, "w", encoding="utf-8") as fo:
        for rec in recs:
            row = F.render_chat(rec, cat, index, ex_index, rng, k, vr, mc, mt, **opts)
            if row is None:
                c["unusable"] += 1
                continue
            rows = [(row, "split" if rec.get("kind") == "split" else "flow")]
            if rec.get("kind") != "split" and not F.row_fits(row, mc, mt) and rec.get("flow") is not None \
                    and rec.get("kind", "flow") in ("flow", "rewrite"):   # as render_dataset: a fix row is never split
                rows = []
                for req, part, carried in F.split_flow(rec["flow"], cat):
                    prow = F.render_chat({"kind": "flow", "request": req, "flow": part, "variables": carried},
                                         cat, index, ex_index, rng, k, vr, mc, mt, **opts)
                    if prow is not None:
                        rows.append((prow, "part"))
                c["split_long"] += 1 if rows else 0
            for r, kind in rows:
                if not F.row_fits(r, mc, mt):
                    c["too_long"] += 1
                    continue
                n = F.row_chars(r)
                c["written"] += 1
                c["part"] += kind == "part"
                c["split"] += kind == "split"
                c["chars"] += n
                c["max_chars"] = max(c["max_chars"], n)
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    new_index.save(out / "examples_dataflow.jsonl")
    c["avg_chars"] = round(c.pop("chars") / max(1, c["written"]))
    print(json.dumps(c), f"{time.time() - t0:.0f}s ->", out / a.name)


if __name__ == "__main__":
    main()
