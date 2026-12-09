"""Round 2e data on the laptop: aim the next training data at what the installed model gets wrong. No AI model writes
any of it; every flow passes the platform checker, as in rounds 2c and 2d.

    python training/local/make_round2e_data.py [--probe 400] [--minutes 120] [--n 40000] [--fix 8000] [--workers 0]
    python training/local/make_round2e_data.py --round 2e2 [--glue 10000] [--nearmiss 6000] [--reword 8000]
                                               [--long-last 0.15] (+ the options above)

Steps (each is skipped when its file is there, so a stopped run continues where it stopped; folder train_data/round2e,
with --round 2e2 train_data/round2e2):
  1. probe     new composed processes from TRAINING family pairs only (compose_flows --as-eval), none of them in the
               2d training data (2e2: nor in 2e's); the benchmark (eval/*.jsonl, its test family pairs) is never used
               to pick data
  2. score     the installed model answers the probe, as the app does (eval_pc run_scoring; resumes)
  3. targets   data_engine.py: missed actions, broken action pairs, failing families
  4. compose   --n composed processes drawn toward those targets and toward plausible new joins of the action graph
               (compose_flows --targets --graph; half of them three-part; --long-last: the part with the most actions
               moved last in that share of them)
  5. fix       --fix "missing step" drills from them (gen_fix.py: the server's own problems for a broken answer, the
               model writes the corrected flow)
  6. drills    (2e2) --glue glue drills and --nearmiss look-alike contrast drills (gen_dataflow --only glue_drills /
               nearmiss_drills, in parallel parts, one cap per action sequence), --reword Hinglish / casual rewordings
               of the 2c2 training records (reword.py: the same checked flows, new wording)
  7. render    all of them, exactly like the rest of sft_render, with the served examples file + --index of the new
               requests
Writes into train_data/sft_render: compose2e_train.jsonl, fix2e_train.jsonl, examples.2e.jsonl (2e2:
compose2e2_train.jsonl, fix2e2_train.jsonl, glue2e_train.jsonl, nearmiss2e_train.jsonl, reword2e_train.jsonl,
examples.2e2.jsonl). Then (READ_ME / the answer in chat): copy examples.<round>.jsonl to examples.jsonl and train with
train_pc.py --mode refine --recipe <round>.

--round 2e (the default) makes exactly the 2e data (the new steps are off: --glue/--nearmiss/--reword 0, --long-last 0).
--round 2e2 works in its own folder: its probe is answered by the model installed then (2e, if it won), and its
processes are composed with --long-last, so 2e's records (composed without it) are never reused. Inside a folder the
compose options are stamped (compose_opts.json): records made with another --long-last are composed again; so are the
--glue / --nearmiss / --reword sizes (drill_opts.json: another size makes that step again, 0 leaves its file out), and
rendered rows are tied to the records they came from (a remade records file is rendered again)."""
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
DRILL_PART = 2500                 # rows per gen_dataflow part for the drills (one big run wastes tries on its quotas)
DRILL_PER_SEQ = 40                # at most this many drill rows with one action sequence (after merging the parts)
REWORD_PER_SEQ = 40               # the same for the reworded records
# per round: work folder, output tag, seeds, and the defaults of the 2e2 steps (0: off, so --round 2e is the 2e data)
ROUNDS = {"2e": {"work": "round2e", "tag": "2e", "probe_seed": 4242, "compose_seed": 9100, "fix_seed": 77,
                 "glue": 0, "nearmiss": 0, "reword": 0, "long_last": 0.0,
                 "examples": ("examples.compose.jsonl", "examples.big.jsonl", "examples.jsonl")},
          "2e2": {"work": "round2e2", "tag": "2e2", "probe_seed": 4343, "compose_seed": 9300, "fix_seed": 78,
                  "glue": 10000, "nearmiss": 6000, "reword": 8000, "long_last": 0.15,
                  "examples": ("examples.2e.jsonl", "examples.compose.jsonl", "examples.big.jsonl", "examples.jsonl")}}
# the drill / reword files in sft_render (the same names whatever the round: only 2e2 makes them by default)
DRILLS = (("glue", "glue_drills", "glue2e_train.jsonl", 2600), ("nearmiss", "nearmiss_drills", "nearmiss2e_train.jsonl",
                                                                 2700))


def compose_cmd(records, out, n, seed, cat, schema, extra=()):
    return [sys.executable, str(TRAINING / "compose_flows.py"), str(records), str(out), "--n", str(n), "--seed",
            str(seed), "--catalog", str(cat), "--schema", str(schema)] + list(extra)


def atomic_cmd(script, args, tmp, final):
    """Run a script that writes tmp, then rename tmp to final: a stopped run never leaves a half file under the real
    name (gen_dataflow and reword.py write their output in place)."""
    code = ("import runpy,sys,os\nsys.argv=sys.argv[1:]\ntry:\n runpy.run_path(sys.argv[0],run_name='__main__')\n"
            "except SystemExit as e:\n if e.code not in (0,None): raise\n"
            f"os.replace({str(tmp)!r},{str(final)!r})")
    # one line for the Windows command line: the code goes in as exec('...') with its newlines escaped
    return [sys.executable, "-c", f"exec({code!r})", str(script)] + [str(x) for x in args]


def MB_hash(path):
    import hashlib
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]


def probe_rows(path):
    """eval_pc rows ([id, set, row]) of the probe file."""
    return [[f"p{i:04d}", "probe", r] for i, r in enumerate(MB.read_jsonl(path))]


def capped(files, n, per_seq, seen=None):
    """Records of the files in order: one per request (case-insensitive), at most per_seq per action sequence, n."""
    seen = set() if seen is None else seen
    shapes, out = {}, []
    for f in files:
        for r in MB.read_jsonl(f):
            k, key = r["request"].strip().lower(), MB.seq_key(r)
            if k in seen or shapes.get(key, 0) >= per_seq:
                continue
            seen.add(k)
            shapes[key] = shapes.get(key, 0) + 1
            out.append(r)
            if len(out) >= n:
                return out, len(shapes)
    return out, len(shapes)


def skip_file(work, files):
    """One --skip-requests file (compose_flows.skip_key rows: source + actions) from several record files."""
    import compose_flows as CF
    out = work / "skip_requests.jsonl"
    if not out.exists():
        rows = [{"source": r.get("source"), "must": CF.must_of(r.get("flow") or {})}
                for f in files for r in MB.read_jsonl(f)]
        MB.write_jsonl(out, rows)
    return out


def compose_stamp(work, opts, rec_f):
    """Compose options of the records in this folder: other options (records of a run made with another --long-last)
    throw the composed records and everything made from them away. A folder from before the stamp holds records made
    with --long-last 0."""
    import shutil
    f = work / "compose_opts.json"
    if f.exists():
        old = json.loads(f.read_text(encoding="utf-8"))
    elif rec_f.exists() or any(work.glob("part*.jsonl")):
        old = {"long_last": 0.0}
    else:
        old = None
    if old is not None and old != opts:
        MB.log(f"   the composed records were made with {old}, now {opts}: composing them again")
        for x in [rec_f, work / "fix_records.jsonl", work / "fix_records.tmp.jsonl", work / "index_records.jsonl"] \
                + list(work.glob("part*.jsonl")):
            x.unlink(missing_ok=True)
        for d in (work / "shards", work / "rendered"):
            shutil.rmtree(d, ignore_errors=True)
    f.write_text(json.dumps(opts), encoding="utf-8")


def drill_stamp(work, sft, sizes, dsts):
    """Sizes of the drill / reword records in this folder (drill_opts.json): a size that changed (or a folder from
    before the stamp that holds the records) throws that step's records, parts, rendered rows and its sft_render file
    away, so they are made again with the new size, or (size 0) left out."""
    import shutil
    f = work / "drill_opts.json"
    old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for name, n in sizes.items():
        made = [work / f"{name}_records.jsonl"] + list(work.glob(f"{name}_p*.*"))
        if name == "reword":
            made += [work / "reword_raw.jsonl", work / "reword_raw.tmp", work / "reword_input.jsonl"]
        prev = old.get(name, "unknown" if any(x.exists() for x in made) else n)
        if prev == n:
            continue
        MB.log(f"   {name}: the records were made with size {prev}, now {n}: "
               + ("making them again" if n > 0 else "leaving them out"))
        for x in made:
            x.unlink(missing_ok=True)
        shutil.rmtree(work / "rendered" / name, ignore_errors=True)
        for x in list((work / "shards").glob(f"{name}_*.jsonl")) + [work / f"shards_{name}.txt"]:
            x.unlink(missing_ok=True)
        (sft / dsts[name]).unlink(missing_ok=True)       # this folder's earlier rows: never trained on again
    f.write_text(json.dumps(sizes), encoding="utf-8")


def render_stamp(work, ix_f, files):
    """Rendered rows belong to the records they were rendered from: a remade records file (a deleted step file, a new
    size) throws its rendered shards away, and a changed index source (the composed or drill records) remakes the
    examples index and every rendered shard (each one is rendered with that index)."""
    import shutil
    hashes = {name: MB_hash(f) for name, f in files.items() if f.exists()}
    ix_src = {k: v for k, v in hashes.items() if k in ("compose", "glue", "nearmiss", "reword")}
    sf = work / "index_stamp.json"
    if ix_f.exists() and (not sf.exists() or json.loads(sf.read_text(encoding="utf-8")) != ix_src):
        MB.log("   the records behind the examples index changed: rendering everything again")
        ix_f.unlink()
        for d in (work / "shards", work / "rendered"):
            shutil.rmtree(d, ignore_errors=True)
    sf.write_text(json.dumps(ix_src), encoding="utf-8")
    for name, h in hashes.items():
        d = work / "rendered" / name
        hf = d / "records.sha"
        if d.exists() and (not hf.exists() or hf.read_text(encoding="utf-8") != h):
            MB.log(f"   {name}: the records changed since they were rendered: rendering them again")
            shutil.rmtree(d, ignore_errors=True)
            for x in (work / "shards").glob(f"{name}_*.jsonl"):
                x.unlink()
        d.mkdir(parents=True, exist_ok=True)
        hf.write_text(h, encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(MB.RPA_DEFAULT))
    ap.add_argument("--round", choices=sorted(ROUNDS), default="2e",
                    help="2e: the 2e data (folder round2e); 2e2: + glue, near-miss and reworded rows, long part last "
                         "(folder round2e2)")
    ap.add_argument("--probe", type=int, default=400, help="probe processes the installed model answers")
    ap.add_argument("--minutes", type=float, default=120, help="at most this long for the probe answers")
    ap.add_argument("--n", type=int, default=40000, help="targeted composed processes")
    ap.add_argument("--fix", type=int, default=8000, help="missing-step drills")
    ap.add_argument("--glue", type=int, default=None, help="glue drills (default: 10000 with --round 2e2, else 0)")
    ap.add_argument("--nearmiss", type=int, default=None,
                    help="near-miss contrast drills (default: 6000 with --round 2e2, else 0)")
    ap.add_argument("--reword", type=int, default=None,
                    help="Hinglish / casual rewordings of the 2c2 records (default: 8000 with --round 2e2, else 0)")
    ap.add_argument("--long-last", type=float, default=None,
                    help="share of composed processes whose longest part is moved last (default: 0.15 with --round 2e2, about half of the rows then; "
                         "else 0)")
    ap.add_argument("--index", type=int, default=10000, help="new requests added to the examples file")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for the probe answers (0: all)")
    a = ap.parse_args(argv)
    R2 = ROUNDS[a.round]
    for k in ("glue", "nearmiss", "reword", "long_last"):
        if getattr(a, k) is None:
            setattr(a, k, R2[k])
    if not 0.0 <= a.long_last <= 1.0:
        raise SystemExit("--long-last must be between 0 and 1")
    tag = R2["tag"]
    t0 = time.time()
    rpa = Path(a.rpa)
    sft = rpa / "train_data" / "sft_render"
    work = rpa / "train_data" / R2["work"]
    work.mkdir(parents=True, exist_ok=True)
    cat = sft / "catalog.jsonl"
    schema = rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json"
    src = rpa / "train_data" / "dataflow_big" / "train_records.jsonl"
    trained = rpa / "train_data" / "compose" / "records.jsonl"          # 2d's composed processes
    trained_all = [f for f in (trained, rpa / "train_data" / "round2e" / "records.jsonl")
                   if f.exists() and (a.round != "2e" or f == trained)]  # 2e2: 2e's too (when the 2e kit ran)
    graph = next((g for g in (sft / "action_graph.json", rpa / "data" / "action_graph.json") if g.exists()), None)
    base_ex = next((sft / p for p in R2["examples"] if (sft / p).exists()), None)
    for what, p in (("the 2c2 records (round 2c data step)", src), ("the catalog", cat), ("the flow schema", schema),
                    ("the examples file", base_ex), ("the render settings", sft / "render_report.json")):
        if p is None or not p.exists():
            raise SystemExit(f"not found: {what} ({p})")
    workers = a.workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    os.environ["OOA_SCHEMA"] = str(schema)
    drills_on = bool(a.glue or a.nearmiss or a.reword)
    total = 7 if drills_on else 6
    MB.log(f"round {a.round} data: probe {a.probe}, {a.n:,} targeted processes, {a.fix:,} drills"
           + (f", {a.glue:,} glue, {a.nearmiss:,} near-miss, {a.reword:,} reworded, long part last {a.long_last:g}"
              if drills_on or a.long_last else "")
           + f"; {workers} process(es); graph {graph.name if graph else 'none'}; folder {work.name}")

    # 1. probe: training pairs only, nothing the installed model was trained on
    probe = work / "probe.jsonl"
    skip = None
    if len(trained_all) > 1:
        skip = skip_file(work, trained_all)
    elif trained_all:
        skip = trained_all[0]
    if not probe.exists():
        MB.log(f"\n[1/{total}] making the probe (new composed processes from training family pairs)")
        extra = ["--split", "train", "--as-eval", "--per-seq", "1"]
        if skip:
            extra += ["--skip-requests", str(skip)]
        MB.run_parallel([(compose_cmd(src, probe, a.probe, R2["probe_seed"], cat, schema, extra), work / "probe.log")],
                        1, "probe")

    # 2. the installed model answers the probe (resumes; the time limit keeps what was answered). Scores belong to
    #    one probe file: a remade probe throws the old answers (and everything made from them) away. The glue,
    #    near-miss and reworded records do not depend on the probe and stay; their rendered rows go (the examples
    #    index changes with the composed records)
    scores = work / "probe_scores.json"
    done = work / "probe_scored"
    stamp_f = work / "probe_stamp.txt"
    stamp = MB_hash(probe)
    if not stamp_f.exists() or stamp_f.read_text(encoding="utf-8") != stamp:
        import shutil
        stale = [scores, scores.with_suffix(".rows.json"), done, work / "targets.json", work / "records.jsonl",
                 work / "fix_records.jsonl", work / "fix_records.tmp.jsonl", work / "index_records.jsonl",
                 work / "compose_opts.json"] + list(work.glob("part*.jsonl"))
        for f in stale:
            f.unlink(missing_ok=True)
        for d in (work / "shards", work / "rendered"):
            shutil.rmtree(d, ignore_errors=True)
        stamp_f.write_text(stamp, encoding="utf-8")
    if not done.exists():
        import eval_pc as E
        root, pcat, pex, fmt = E.current_pack(rpa)
        rows = probe_rows(probe)
        MB.log(f"\n[2/{total}] the installed model answers {len(rows)} probe requests (at most {a.minutes:g} min)")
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
        MB.log(f"\n[3/{total}] targets: {t['wrong']} of {t['requests']} probe answers wrong | top actions "
               + ", ".join(list(t["actions"])[:5]) + " | top pairs " + ", ".join(list(t["pairs"])[:3]))

    # 4. targeted composition, in parallel parts (merged with one cap per action sequence)
    rec_f = work / "records.jsonl"
    compose_stamp(work, {"long_last": float(a.long_last)}, rec_f)
    if not rec_f.exists():
        parts = max(workers, math.ceil(a.n / PART))
        per = math.ceil(a.n * 1.15 / parts)
        extra = ["--split", "train", "--targets", str(targets), "--three-share", "0.5", "--skip-requests", str(probe)]
        if graph:
            extra += ["--graph", str(graph)]
        if a.long_last:
            extra += ["--long-last", f"{a.long_last:g}"]
        cmds = [(compose_cmd(src, work / f"part{i:03d}.jsonl", per, R2["compose_seed"] + i, cat, schema, extra),
                 work / f"part{i:03d}.log") for i in range(parts) if not (work / f"part{i:03d}.jsonl").exists()]
        if cmds:
            MB.log(f"\n[4/{total}] composing {len(cmds)} part(s) toward the targets"
                   + (f" (longest part last in {a.long_last:g} of them)" if a.long_last else ""))
            MB.run_parallel(cmds, workers, "compose")
        seen, shapes, recs = set(), {}, []
        for f in trained_all:
            seen |= {r.get("request") for r in MB.read_jsonl(f)}
        for i in range(parts):
            for r in MB.read_jsonl(work / f"part{i:03d}.jsonl"):
                key = MB.seq_key(r)
                if r["request"] in seen or shapes.get(key, 0) >= 30:
                    continue
                seen.add(r["request"])
                shapes[key] = shapes.get(key, 0) + 1
                recs.append(r)
        recs = recs[:a.n]
        MB.write_jsonl(rec_f, recs)
        MB.log(f"   {len(recs):,} targeted processes, {len({MB.seq_key(r) for r in recs}):,} different action sequences")

    # 5. missing-step drills from the targeted processes
    fix_f = work / "fix_records.jsonl"
    if not fix_f.exists() and a.fix > 0 and MB.count_lines(rec_f) > 0:
        MB.log(f"\n[5/{total}] making {a.fix:,} missing-step drills")
        tmp = work / "fix_records.tmp.jsonl"            # a stopped run never leaves a half file under the real name
        MB.run_parallel([([sys.executable, str(TRAINING / "gen_fix.py"), str(cat), str(schema), str(tmp), str(rec_f), "--n",
                           str(a.fix), "--seed", str(R2["fix_seed"])], work / "fix.log")], 1, "drills")
        tmp.replace(fix_f)

    # 6. (2e2) glue and near-miss drills (gen_dataflow --only, parallel parts) and reworded 2c2 records, one batch
    files = {"compose": rec_f, "fix": fix_f}
    sizes = {"glue": a.glue, "nearmiss": a.nearmiss}
    dsts = {"compose": f"compose{tag}_train.jsonl", "fix": f"fix{tag}_train.jsonl", "reword": "reword2e_train.jsonl",
            **{name: dst for name, _m, dst, _s in DRILLS}}
    drill_stamp(work, sft, {**sizes, "reword": a.reword}, dsts)
    cmds, merges = [], []
    for name, module, _dst, seed0 in DRILLS:
        n = sizes[name]
        if n <= 0:                                  # off: not rendered, not put in place
            continue
        out = work / f"{name}_records.jsonl"
        files[name] = out
        if out.exists():
            continue
        k = max(1, math.ceil(n * 1.3 / DRILL_PART))
        each = math.ceil(n * 1.3 / k)
        pf = [work / f"{name}_p{i:03d}.jsonl" for i in range(k)]
        for i, f in enumerate(pf):
            if not f.exists():
                cmds.append((atomic_cmd(TRAINING / "gen_dataflow.py",
                                        [cat, schema, f.with_suffix(".tmp"), each, seed0 + i, "--only", module],
                                        f.with_suffix(".tmp"), f), work / f"{name}_p{i:03d}.log"))
        merges.append((name, n, pf, out))
    rw_f = work / "reword_records.jsonl"
    if a.reword > 0:
        files["reword"] = rw_f
    rw_raw = work / "reword_raw.jsonl"
    if a.reword > 0 and not rw_f.exists() and not rw_raw.exists():
        # the 2c2 TRAINING records only (single processes: no composed family pair, no validation record); a sample
        # 4x the size wanted, so reword.py does not read all 1.5 lakh of them
        import random
        inp = work / "reword_input.jsonl"
        if not inp.exists():
            pool = [r for r in MB.read_jsonl(src) if str(r.get("source", "")).startswith("dataflow:")
                    and r.get("flow") is not None]
            random.Random(2602).shuffle(pool)
            MB.write_jsonl(inp, pool[:max(4 * a.reword, 20000)])
        cmds.append((atomic_cmd(TRAINING / "reword.py", [inp, rw_raw.with_suffix(".tmp"), "--n", int(a.reword * 1.15),
                                                         "--seed", 11, "--catalog", cat, "--schema", schema],
                                rw_raw.with_suffix(".tmp"), rw_raw), work / "reword.log"))
    if cmds:
        MB.log(f"\n[6/{total}] glue / near-miss drills and reworded records: {len(cmds)} job(s)")
        MB.run_parallel(cmds, workers, "drills")
    for name, n, pf, out in merges:
        recs, nseq = capped(pf, n, DRILL_PER_SEQ)
        MB.write_jsonl(out, recs)
        MB.log(f"   {name}: {len(recs):,} records, {nseq:,} different action sequences")
    if a.reword > 0 and not rw_f.exists() and rw_raw.exists():
        recs, nseq = capped([rw_raw], a.reword, REWORD_PER_SEQ)
        MB.write_jsonl(rw_f, recs)
        MB.log(f"   reword: {len(recs):,} records, {nseq:,} different action sequences")

    # 7. render (shards in parallel, the same examples file for every shard)
    ix_f = work / "index_records.jsonl"
    render_stamp(work, ix_f, files)
    if not ix_f.exists():
        ix = MB.pick_index(MB.read_jsonl(rec_f), a.index)
        for name, share in (("glue", 0.1), ("nearmiss", 0.1), ("reword", 0.05)):   # 2e2: some of the new requests
            if name in files and files[name].exists() and int(a.index * share) > 0:  # serve as examples too
                ix += MB.pick_index(MB.read_jsonl(files[name]), int(a.index * share))
        MB.write_jsonl(ix_f, ix)
    shards = work / "shards"
    shards.mkdir(exist_ok=True)
    jobs = []
    for name, f in files.items():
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
        MB.log(f"\n[{total}/{total}] rendering {len(jobs)} shard(s)")
        wrapped = [([sys.executable, "-c", "import runpy,sys,pathlib;sys.argv=sys.argv[1:];"
                     "runpy.run_path(sys.argv[0],run_name='__main__');"
                     f"pathlib.Path({str(od / 'done')!r}).write_text('ok')"] + cmd, lf) for od, cmd, lf in jobs]
        MB.run_parallel(wrapped, workers, "render")

    MB.log("\nputting the files in place")
    counts = {}
    for name, dst in dsts.items():
        if name not in files:
            continue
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
    ex = sft / f"examples.{tag}.jsonl"
    first = work / "rendered" / "compose" / "s000"
    with open(ex.with_suffix(".tmp"), "w", encoding="utf-8") as fo:
        for p in (base_ex, first / "examples_dataflow.jsonl"):
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    fo.write(line if line.endswith("\n") else line + "\n")
    ex.with_suffix(".tmp").replace(ex)
    records = {name: MB.count_lines(f) for name, f in files.items() if f.exists()}
    seqs = {name: len({MB.seq_key(r) for r in MB.read_jsonl(f)}) for name, f in files.items()
            if f.exists() and name != "fix"}
    man = {"round": a.round, "probe": a.probe, "n": a.n, "fix": a.fix, "glue": a.glue, "nearmiss": a.nearmiss,
           "reword": a.reword, "long_last": a.long_last, "index": a.index, **counts, "records": records,
           "sequences": seqs, "examples_rows": MB.count_lines(ex), "base_examples": base_ex.name,
           "probe_result": json.loads(done.read_text(encoding="utf-8")) if done.exists() else None,
           "minutes": round((time.time() - t0) / 60, 1)}
    (work / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    MB.log(f"done: {json.dumps(counts)} | examples file {ex.name} {man['examples_rows']:,} rows ({man['minutes']} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
