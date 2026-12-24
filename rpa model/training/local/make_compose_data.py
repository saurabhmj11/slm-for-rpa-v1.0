"""Round 2d data on the laptop: composed long processes (training/compose_flows.py) made from the 2c2 records
(train_data/dataflow_big/train_records.jsonl: their held-out validation records are not used), rendered exactly like
the rest of train_data/sft_render. No AI model; every composed flow passes the platform checker.

    python training/local/make_compose_data.py [--n 60000] [--val 300] [--index 20000] [--workers 0]

Writes into train_data/sft_render:
    compose_train.jsonl     the training rows (round 2d gives them about 45% of its steps)
    val_compose.jsonl       held-out validation rows from VALIDATION family pairs (picks the best chunk; never the
                            test pairs of eval/compose_requests.jsonl)
    examples.compose.jsonl  the examples file the 2d model is served and trained with: 2c2's examples.big.jsonl +
                            --index composed requests
Resumable: each part is skipped when its file is there (folder train_data/compose)."""
import argparse, json, math, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
import make_big_dataflow as MB    # noqa: E402  (log, read/write, run_parallel, pick_index)

PART = 4000


def compose_cmd(records, out, n, seed, split, cat, schema):
    return [sys.executable, str(TRAINING / "compose_flows.py"), str(records), str(out), "--n", str(n), "--seed",
            str(seed), "--split", split, "--catalog", str(cat), "--schema", str(schema)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(MB.RPA_DEFAULT))
    ap.add_argument("--n", type=int, default=60000, help="composed training processes")
    ap.add_argument("--val", type=int, default=300, help="composed validation processes")
    ap.add_argument("--index", type=int, default=20000, help="composed requests added to the examples file")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    t0 = time.time()
    rpa = Path(a.rpa)
    sft = rpa / "train_data" / "sft_render"
    work = rpa / "train_data" / "compose"
    work.mkdir(parents=True, exist_ok=True)
    cat = sft / "catalog.jsonl"
    schema = rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json"
    src = rpa / "train_data" / "dataflow_big" / "train_records.jsonl"
    base_ex = sft / "examples.big.jsonl"                   # 2c2's examples file (examples.jsonl may already be the 2d one)
    if not base_ex.exists():
        base_ex = sft / "examples.jsonl"
    for what, p in (("the 2c2 records (run the 2c2 data step first)", src), ("the catalog", cat),
                    ("the flow schema", schema), ("the examples file", base_ex), ("the render settings", sft / "render_report.json")):
        if not p.exists():
            raise SystemExit(f"not found: {what} ({p})")
    workers = a.workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    os.environ["OOA_SCHEMA"] = str(schema)
    MB.log(f"round 2d data: {a.n:,} composed processes + {a.val} validation, from {src.name}; {workers} process(es)")

    # 1. compose, in parallel parts with their own seeds (merged with one cap per action sequence)
    rec_f = work / "records.jsonl"
    if not rec_f.exists():
        parts = max(workers, math.ceil(a.n / PART))
        per = math.ceil(a.n * 1.15 / parts)              # a little extra: the merge drops repeats across parts
        cmds = []
        for i in range(parts):
            out = work / f"part{i:03d}.jsonl"
            if not out.exists():
                cmds.append((compose_cmd(src, out, per, 7000 + i, "train", cat, schema), work / f"part{i:03d}.log"))
        if cmds:
            MB.log(f"\n[1/4] composing {len(cmds)} part(s)")
            MB.run_parallel(cmds, workers, "compose")
        seen, shapes, recs = set(), {}, []
        for i in range(parts):
            for r in MB.read_jsonl(work / f"part{i:03d}.jsonl"):
                key = MB.seq_key(r)
                if r["request"] in seen or shapes.get(key, 0) >= 40:
                    continue
                seen.add(r["request"])
                shapes[key] = shapes.get(key, 0) + 1
                recs.append(r)
        recs = recs[:a.n]
        MB.write_jsonl(rec_f, recs)
        MB.log(f"   {len(recs):,} composed processes, {len(shapes):,} different action sequences")
    val_f = work / "val_records.jsonl"
    if not val_f.exists():
        MB.log("\n[2/4] composing the validation processes (validation family pairs only)")
        MB.run_parallel([(compose_cmd(src, val_f, a.val, 99, "val", cat, schema), work / "val.log")], 1, "compose val")
    ix_f = work / "index_records.jsonl"
    if not ix_f.exists():
        MB.write_jsonl(ix_f, MB.pick_index(MB.read_jsonl(rec_f), a.index))

    # 3. render (shards in parallel; every shard sees the same examples file: base + the index records)
    out_train, out_val, shards = work / "rendered" / "train", work / "rendered" / "val", work / "shards"
    shards.mkdir(exist_ok=True)
    n_shards = max(workers, 4, math.ceil(MB.count_lines(rec_f) / PART))
    recs, cmds = None, []
    for i in range(n_shards):
        od = out_train / f"s{i:03d}"
        if (od / "done").exists():
            continue
        sf = shards / f"s{i:03d}.jsonl"
        if not sf.exists():
            recs = recs if recs is not None else MB.read_jsonl(rec_f)
            MB.write_jsonl(sf, recs[i::n_shards])
        cmds.append((od, [str(TRAINING / "render_dataflow.py"), str(sf), str(sft), str(od), "--name", "part.jsonl",
                          "--base-examples", str(base_ex), "--index-records", str(ix_f)], shards / f"render_s{i:03d}.log"))
    if not (out_val / "done").exists():
        cmds.append((out_val, [str(TRAINING / "render_dataflow.py"), str(val_f), str(sft), str(out_val), "--name",
                               "part.jsonl", "--base-examples", str(base_ex), "--index-records", str(ix_f)],
                     shards / "render_val.log"))
    if cmds:
        MB.log(f"\n[3/4] rendering {len(cmds)} shard(s) with {workers} process(es)")
        wrapped = [([sys.executable, "-c", "import runpy,sys,pathlib;sys.argv=sys.argv[1:];"
                     "runpy.run_path(sys.argv[0],run_name='__main__');"
                     f"pathlib.Path({str(od / 'done')!r}).write_text('ok')"] + cmd, lf) for od, cmd, lf in cmds]
        MB.run_parallel(wrapped, workers, "render")

    # 4. into sft_render
    MB.log("\n[4/4] putting the files in place")
    rows = 0
    dst = sft / "compose_train.jsonl"
    with open(dst.with_suffix(".tmp"), "w", encoding="utf-8") as fo:
        for i in range(n_shards):
            for line in open(out_train / f"s{i:03d}" / "part.jsonl", encoding="utf-8"):
                if line.strip():
                    fo.write(line if line.endswith("\n") else line + "\n")
                    rows += 1
    dst.with_suffix(".tmp").replace(dst)
    (sft / "val_compose.jsonl").write_bytes((out_val / "part.jsonl").read_bytes())
    ex = sft / "examples.compose.jsonl"
    with open(ex.with_suffix(".tmp"), "w", encoding="utf-8") as fo:
        for p in (base_ex, out_val / "examples_dataflow.jsonl"):
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    fo.write(line if line.endswith("\n") else line + "\n")
    ex.with_suffix(".tmp").replace(ex)
    man = {"n": a.n, "val": a.val, "index": a.index, "train_rows": rows, "val_rows": MB.count_lines(sft / "val_compose.jsonl"),
           "examples_rows": MB.count_lines(ex), "minutes": round((time.time() - t0) / 60, 1)}
    (work / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    MB.log(f"done: {rows:,} training rows, {man['val_rows']} validation rows, examples file {man['examples_rows']:,} rows "
           f"({man['minutes']} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
