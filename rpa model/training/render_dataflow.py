"""Render gen_dataflow.py's neutral records into training chat rows, exactly as render_dataset.py renders the rest of
train_data/sft_render (same settings as its render_report.json), but with the FULL existing example index for the
"Similar:" lines (render_dataset --extra would index only the new rows).

Writes:
  OUT_DIR/dataflow_train.jsonl        the chat rows (picked up by sft_setup as a *_train.jsonl file)
  OUT_DIR/examples_dataflow.jsonl     the new requests' example-index rows, to append to sft_render/examples.jsonl

Usage: python render_dataflow.py NEUTRAL.jsonl SFT_RENDER_DIR OUT_DIR [--extra-index R/sft/examples.jsonl]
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
    a = ap.parse_args(argv)
    t0 = time.time()
    src = Path(a.sft_render)
    rep = json.load(open(src / "render_report.json", encoding="utf-8"))["settings"]
    entries = [json.loads(l) for l in open(src / "catalog.jsonl", encoding="utf-8") if l.strip()]
    cat = {e["id"]: e for e in entries}
    index = retrieval.ActionIndex(entries)
    recs = [json.loads(l) for l in open(a.records, encoding="utf-8") if l.strip()]
    fixes = sum(1 for r in recs if RP.session_fix(r["flow"], cat))
    base = [json.loads(l) for l in open(src / "examples.jsonl", encoding="utf-8") if l.strip()]
    for p in a.extra_index:
        base += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    new_index = F.ExampleIndex.from_flows([(r["request"], r["flow"]) for r in recs])
    ex_index = F.ExampleIndex(base + new_index.rows)
    print(f"{len(recs)} records ({fixes} given a missing open/save), example index {len(ex_index)} rows "
          f"({len(new_index)} new) in {time.time() - t0:.0f}s")
    opts = dict(answer_format=rep["answer_format"], gold_dropout=rep["gold_dropout"], dropout_frac=tuple(rep["dropout_frac"]))
    k, vr, mc, mt = rep["k"], rep["variables_rate"], rep["max_chars"], rep["max_tokens"]
    rng = random.Random(f"{rep['seed']}:{a.name}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = {"written": 0, "part": 0, "split_long": 0, "too_long": 0, "unusable": 0, "chars": 0, "max_chars": 0}
    with open(out / a.name, "w", encoding="utf-8") as fo:
        for rec in recs:
            row = F.render_chat(rec, cat, index, ex_index, rng, k, vr, mc, mt, **opts)
            if row is None:
                c["unusable"] += 1
                continue
            rows = [(row, "flow")]
            if not F.row_fits(row, mc, mt):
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
                c["chars"] += n
                c["max_chars"] = max(c["max_chars"], n)
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    new_index.save(out / "examples_dataflow.jsonl")
    c["avg_chars"] = round(c.pop("chars") / max(1, c["written"]))
    print(json.dumps(c), f"{time.time() - t0:.0f}s ->", out / a.name)


if __name__ == "__main__":
    main()
