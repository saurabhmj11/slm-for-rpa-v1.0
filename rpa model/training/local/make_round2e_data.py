"""Round 2e data on the laptop: aim the next training data at what the installed model gets wrong. No AI model writes
any of it; every flow passes the platform checker, as in rounds 2c and 2d.

    python training/local/make_round2e_data.py [--probe 400] [--minutes 120] [--n 40000] [--fix 8000] [--workers 0]

Steps (each is skipped when its file is there, so a stopped run continues where it stopped; folder train_data/round2e):
  1. probe     new composed processes from TRAINING family pairs only (compose_flows --as-eval), none of them in the
               2d training data; the benchmark (eval/*.jsonl, its test family pairs) is never used to pick data
  2. score     the installed model answers the probe, as the app does (eval_pc run_scoring; resumes)
  3. targets   data_engine.py: missed actions, broken action pairs, failing families
  4. compose   --n composed processes drawn toward those targets and toward plausible new joins of the action graph
               (compose_flows --targets --graph; half of them three-part)
  5. fix       --fix "missing step" drills from them (gen_fix.py: the server's own problems for a broken answer, the
               model writes the corrected flow)
  6. render    both, exactly like the rest of sft_render, with the served examples file + --index of the new requests
Writes into train_data/sft_render: compose2e_train.jsonl, fix2e_train.jsonl, examples.2e.jsonl. Then (READ_ME / the
answer in chat): copy examples.2e.jsonl to examples.jsonl and train with train_pc.py --mode refine --recipe 2e."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
import make_big_dataflow as MB    # noqa: E402  (log, read/write, run_parallel, pick_index, seq_key)

PART = 4000


def compose_cmd(records, out, n, seed, cat, schema, extra=()):
    return [sys.executable, str(TRAINING / "compose_flows.py"), str(records), str(out), "--n", str(n), "--seed",
            str(seed), "--catalog", str(cat), "--schema", str(schema)] + list(extra)


def MB_hash(path):
    import hashlib
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]


def probe_rows(path):
    """eval_pc rows ([id, set, row]) of the probe file."""
    return [[f"p{i:04d}", "probe", r] for i, r in enumerate(MB.read_jsonl(path))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(MB.RPA_DEFAULT))
    ap.add_argument("--probe", type=int, default=400, help="probe processes the installed model answers")
    ap.add_argument("--minutes", type=float, default=120, help="at most this long for the probe answers")
    ap.add_argument("--n", type=int, default=40000, help="targeted composed processes")
    ap.add_argument("--fix", type=int, default=8000, help="missing-step drills")
    ap.add_argument("--index", type=int, default=10000, help="new requests added to the examples file")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for the probe answers (0: all)")
    a = ap.parse_args(argv)
    t0 = time.time()
    rpa = Path(a.rpa)
    sft = rpa / "train_data" / "sft_render"
    work = rpa / "train_data" / "round2e"
    work.mkdir(parents=True, exist_ok=True)
    cat = sft / "catalog.jsonl"
    schema = rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json"
    src = rpa / "train_data" / "dataflow_big" / "train_records.jsonl"
    trained = rpa / "train_data" / "compose" / "records.jsonl"          # 2d's composed processes
    graph = next((g for g in (sft / "action_graph.json", rpa / "data" / "action_graph.json") if g.exists()), None)
    base_ex = next((p for p in (sft / "examples.compose.jsonl", sft / "examples.big.jsonl", sft / "examples.jsonl")
                    if p.exists()), None)
    for what, p in (("the 2c2 records (round 2c data step)", src), ("the catalog", cat), ("the flow schema", schema),
                    ("the examples file", base_ex), ("the render settings", sft / "render_report.json")):
        if p is None or not p.exists():
            raise SystemExit(f"not found: {what} ({p})")
    workers = a.workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    os.environ["OOA_SCHEMA"] = str(schema)
    MB.log(f"round 2e data: probe {a.probe}, {a.n:,} targeted processes, {a.fix:,} drills; {workers} process(es); "
           f"graph {graph.name if graph else 'none'}")

    # 1. probe: training pairs only, nothing the 2d model was trained on
    probe = work / "probe.jsonl"
    if not probe.exists():
        MB.log("\n[1/6] making the probe (new composed processes from training family pairs)")
        extra = ["--split", "train", "--as-eval", "--per-seq", "1"]
        if trained.exists():
            extra += ["--skip-requests", str(trained)]
        MB.run_parallel([(compose_cmd(src, probe, a.probe, 4242, cat, schema, extra), work / "probe.log")], 1, "probe")

    # 2. the installed model answers the probe (resumes; the time limit keeps what was answered). Scores belong to
    #    one probe file: a remade probe throws the old answers (and everything made from them) away
    scores = work / "probe_scores.json"
    done = work / "probe_scored"
    stamp_f = work / "probe_stamp.txt"
    stamp = MB_hash(probe)
    if not stamp_f.exists() or stamp_f.read_text(encoding="utf-8") != stamp:
        import shutil
        stale = [scores, scores.with_suffix(".rows.json"), done, work / "targets.json", work / "records.jsonl",
                 work / "fix_records.jsonl", work / "index_records.jsonl"] + list(work.glob("part*.jsonl"))
        for f in stale:
            f.unlink(missing_ok=True)
        for d in (work / "shards", work / "rendered"):
            shutil.rmtree(d, ignore_errors=True)
        stamp_f.write_text(stamp, encoding="utf-8")
    if not done.exists():
        import eval_pc as E
        root, pcat, pex, fmt = E.current_pack(rpa)
        rows = probe_rows(probe)
        MB.log(f"\n[2/6] the installed model answers {len(rows)} probe requests (at most {a.minutes:g} min)")
        res = E.run_scoring(rpa, "installed model (probe)", root, pcat, pex, fmt, rows, a.minutes, 2, rpa / "platform",
                            scores, a.threads)
        right = sum(1 for r in res.values() if r.get("right"))
        MB.log(f"   {len(res)} answered, {right} right ({right / max(1, len(res)):.0%})")
        done.write_text(json.dumps({"answered": len(res), "right": right}), encoding="utf-8")

    # 3. targets
    targets = work / "targets.json"
    if not targets.exists():
        import data_engine as DE
        t = DE.build([scores], json.loads(graph.read_text(encoding="utf-8")) if graph else None)
        targets.write_text(json.dumps(t, indent=1), encoding="utf-8")
        MB.log(f"\n[3/6] targets: {t['wrong']} of {t['requests']} probe answers wrong | top actions "
               + ", ".join(list(t["actions"])[:5]) + " | top pairs " + ", ".join(list(t["pairs"])[:3]))

    # 4. targeted composition, in parallel parts (merged with one cap per action sequence)
    rec_f = work / "records.jsonl"
    if not rec_f.exists():
        parts = max(workers, math.ceil(a.n / PART))
        per = math.ceil(a.n * 1.15 / parts)
        extra = ["--split", "train", "--targets", str(targets), "--three-share", "0.5", "--skip-requests", str(probe)]
        if graph:
            extra += ["--graph", str(graph)]
        cmds = [(compose_cmd(src, work / f"part{i:03d}.jsonl", per, 9100 + i, cat, schema, extra),
                 work / f"part{i:03d}.log") for i in range(parts) if not (work / f"part{i:03d}.jsonl").exists()]
        if cmds:
            MB.log(f"\n[4/6] composing {len(cmds)} part(s) toward the targets")
            MB.run_parallel(cmds, workers, "compose")
        seen, shapes, recs = set(), {}, []
        if trained.exists():
            seen = {r.get("request") for r in MB.read_jsonl(trained)}
        for i in range(parts):
            for r in MB.read_jsonl(work / f"part{i:03d}.jsonl"):
                key = MB.seq_key(r)
                if r["request"] in seen or shapes.get(key, 0) >= 30:
                    continue
                seen.add(r["request"])
                shapes[key] = shapes.get(key, 0) + 1
                recs.append(r)
        MB.write_jsonl(rec_f, recs[:a.n])
        MB.log(f"   {min(len(recs), a.n):,} targeted processes, {len(shapes):,} different action sequences")

    # 5. missing-step drills from the targeted processes
    fix_f = work / "fix_records.jsonl"
    if not fix_f.exists() and a.fix > 0 and MB.count_lines(rec_f) > 0:
        MB.log(f"\n[5/6] making {a.fix:,} missing-step drills")
        tmp = work / "fix_records.tmp.jsonl"            # a stopped run never leaves a half file under the real name
        MB.run_parallel([([sys.executable, str(TRAINING / "gen_fix.py"), str(cat), str(schema), str(tmp), str(rec_f), "--n",
                           str(a.fix), "--seed", "77"], work / "fix.log")], 1, "drills")
        tmp.replace(fix_f)

    # 6. render (shards in parallel, the same examples file for every shard)
    ix_f = work / "index_records.jsonl"
    if not ix_f.exists():
        MB.write_jsonl(ix_f, MB.pick_index(MB.read_jsonl(rec_f), a.index))
    shards = work / "shards"
    shards.mkdir(exist_ok=True)
    jobs = []
    for name, f in (("compose", rec_f), ("fix", fix_f)):
        if not f.exists():
            continue
        n_sh = max(1, math.ceil(MB.count_lines(f) / PART))     # from the data only: a rerun with other --workers
        (work / f"shards_{name}.txt").write_text(str(n_sh), encoding="utf-8")   # cuts the same shards
        recs = None
        for i in range(n_sh):
            od = work / "rendered" / name / f"s{i:03d}"
            if (od / "done").exists():
                continue
            sf = shards / f"{name}_{i:03d}.jsonl"
            if not sf.exists():
                recs = recs if recs is not None else MB.read_jsonl(f)
                MB.write_jsonl(sf, recs[i::n_sh])
            jobs.append((od, [str(TRAINING / "render_dataflow.py"), str(sf), str(sft), str(od), "--name", "part.jsonl",
                              "--base-examples", str(base_ex), "--index-records", str(ix_f)],
                         shards / f"render_{name}_{i:03d}.log"))
    if jobs:
        MB.log(f"\n[6/6] rendering {len(jobs)} shard(s)")
        wrapped = [([sys.executable, "-c", "import runpy,sys,pathlib;sys.argv=sys.argv[1:];"
                     "runpy.run_path(sys.argv[0],run_name='__main__');"
                     f"pathlib.Path({str(od / 'done')!r}).write_text('ok')"] + cmd, lf) for od, cmd, lf in jobs]
        MB.run_parallel(wrapped, workers, "render")

    MB.log("\nputting the files in place")
    counts = {}
    for name, dst in (("compose", "compose2e_train.jsonl"), ("fix", "fix2e_train.jsonl")):
        d = work / "rendered" / name
        nf = work / f"shards_{name}.txt"
        if not d.exists() or not nf.exists():
            continue
        rows = 0
        tmp = (sft / dst).with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fo:
            for i in range(int(nf.read_text(encoding="utf-8"))):
                for line in open(d / f"s{i:03d}" / "part.jsonl", encoding="utf-8"):
                    if line.strip():
                        fo.write(line if line.endswith("\n") else line + "\n")
                        rows += 1
        tmp.replace(sft / dst)
        counts[dst] = rows
    ex = sft / "examples.2e.jsonl"
    first = work / "rendered" / "compose" / "s000"
    with open(ex.with_suffix(".tmp"), "w", encoding="utf-8") as fo:
        for p in (base_ex, first / "examples_dataflow.jsonl"):
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    fo.write(line if line.endswith("\n") else line + "\n")
    ex.with_suffix(".tmp").replace(ex)
    man = {"probe": a.probe, "n": a.n, "fix": a.fix, "index": a.index, **counts,
           "examples_rows": MB.count_lines(ex), "base_examples": base_ex.name,
           "probe_result": json.loads(done.read_text(encoding="utf-8")) if done.exists() else None,
           "minutes": round((time.time() - t0) / 60, 1)}
    (work / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    MB.log(f"done: {json.dumps(counts)} | examples file {man['examples_rows']:,} rows ({man['minutes']} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
