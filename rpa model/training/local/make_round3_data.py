"""Round 3 data on the laptop: teach the model to answer a long request job by job. No AI model writes any of it: the
records come from training/make_jobs_data.py, which cuts the checked 2c2 processes (and their composed joins) into
jobs by code, and every row is rendered exactly like the rest of sft_render.

    python training/local/make_round3_data.py [--n-jobs 12000] [--n-split 12000] [--seed 3] [--workers 0]

Why: the server now cuts a long request into jobs (serving/request_split.py), answers each job alone with ALL the
earlier jobs' variables passed in, and joins the answers (Router._split_run). A model trained only on whole requests
has never seen a job row with that "Variables:" line, nor the split task the server asks it for long requests the rule
splitter cannot cut ("<request>\\n### Jobs" -> "Jobs:\\n1. ..\\n2. .." or "Jobs: one").

Steps (folder train_data/round3; each is skipped when its output is there, so a stopped run continues where it
stopped):
  1. records   make_jobs_data.py RECORDS OUT --catalog CAT --n-jobs N --n-split N --seed S [--val-records the 2c2
               held-out records, when there], into records/ (written in
               a temporary folder first, so a stop never leaves half of them). The options and the source file are
               stamped (records_opts.json): other options or a changed source make the records and their rows again.
  2. render    render_dataflow.py in parallel shards of RENDER_PART records, every shard with the SERVED examples
               file (sft_render/examples.jsonl) and no new requests in it (an empty --index-records), so the
               "Similar:" lines a row is trained with are the ones the installed pack will show. Rendered rows are
               tied to their records, the render settings and that examples file (render_stamp.json): a change
               renders again.
  3. in place  sft_render/jobs_train.jsonl, split_train.jsonl (train_pc --recipe 3jobs reads them) and val_jobs.jsonl,
               val_split.jsonl (held out, at most VAL_MAX rows each: the 3jobs run's validation, OOA_VAL_JOBS; a row
               whose request is also a training row is dropped, so keep-best never rewards memorising).
  4. refresh  when sft_render is not ctx-v1: the earlier rounds' files (REFRESH: dataflow_big, compose, 2e, 2e2 drills,
               reword and their validation files) rendered again from their records in that layout, at most
               REFRESH_MAX records each, with the served examples file; the old file is kept in
               sft_render/ctxv1_backup/. render_dataflow.py rendered them ctx-v1 before 11 Dec. --no-refresh skips it.
Writes train_data/round3/manifest.json and prints the context version the rows were rendered with (render_report.json
settings.context_version: it must be the one the server builds for the model)."""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
import make_big_dataflow as MB    # noqa: E402  (log, read/write, count_lines, run_parallel)

JOBS_SCRIPT = TRAINING / "make_jobs_data.py"    # the records generator (its own module and tests)
RENDER_PART = 3000               # records per render shard
SHARD_NO = "[0-9][0-9][0-9]"     # a shard's number in its file names (glob)
VAL_MAX = 300                    # held-out rows per validation file (validation reads a few hundred rows in all)
# name -> (records file make_jobs_data.py writes, the sft_render file its rows go to, held out)
FILES = {"jobs": ("jobs_records.jsonl", "jobs_train.jsonl", False),
         "split": ("split_records.jsonl", "split_train.jsonl", False),
         "jobs_val": ("jobs_val_records.jsonl", "val_jobs.jsonl", True),
         "split_val": ("split_val_records.jsonl", "val_split.jsonl", True)}
TRAIN_OF = {"jobs_val": "jobs", "split_val": "split"}   # a held-out file -> the training file it must not repeat
# 4. refresh: the earlier rounds' files, rendered again in the base render's context layout. render_dataflow.py did not
# pass context_version before 11 Dec, so every file below was rendered ctx-v1 even when sft_render (and the server) is
# ctx-v2: the model trained on one action list and was served another. sft_render file -> its records under train_data
REFRESH = (("dataflow_big_train.jsonl", "dataflow_big/train_records.jsonl"),
           ("val_dataflow.jsonl", "dataflow_big/val_records.jsonl"),
           ("compose_train.jsonl", "compose/records.jsonl"),
           ("val_compose.jsonl", "compose/val_records.jsonl"),
           ("compose2e_train.jsonl", "round2e/records.jsonl"),
           ("fix2e_train.jsonl", "round2e/fix_records.jsonl"),
           ("compose2e2_train.jsonl", "round2e2/records.jsonl"),
           ("fix2e2_train.jsonl", "round2e2/fix_records.jsonl"),
           ("glue2e_train.jsonl", "round2e2/glue_records.jsonl"),
           ("nearmiss2e_train.jsonl", "round2e2/nearmiss_records.jsonl"),
           ("reword2e_train.jsonl", "round2e2/reword_records.jsonl"))
REFRESH_MAX = 40000              # records rendered again per file at most (taken evenly; the recipe reads a few % of each)
BACKUP = "ctxv1_backup"          # sft_render/<this>/: the old files, moved once (not *_train.jsonl there: never trained)


def file_hash(path):
    """A short content hash (the stamps compare it), or "-" for a missing file."""
    p = Path(path)
    if not p.exists():
        return "-"
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def file_sig(path):
    """Name, size and time of a big file (cheaper than its hash; a copy over it changes the time)."""
    p = Path(path)
    if not p.exists():
        return "-"
    st = p.stat()
    return f"{p.name}:{st.st_size}:{int(st.st_mtime)}"


def records_stamp(work, opts):
    """The records belong to the options and source they were made with: anything else throws them, and every row
    rendered from them, away (records_opts.json). -> True when the records can be kept."""
    f = work / "records_opts.json"
    old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    if old == opts:
        return True
    if old is not None or (work / "records").exists():
        MB.log(f"   the records were made with {old}, now {opts}: making them again")
    for d in (work / "records", work / "records.tmp", work / "shards", work / "rendered"):
        shutil.rmtree(d, ignore_errors=True)
    (work / "render_stamp.json").unlink(missing_ok=True)
    f.write_text(json.dumps(opts), encoding="utf-8")
    return False


def render_stamp(work, sigs):
    """Rendered rows belong to their records, the render settings, the catalog and the served examples file
    (render_stamp.json): a change in any of them renders that file's shards again."""
    f = work / "render_stamp.json"
    old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for name, sig in sigs.items():
        if old.get(name) != sig:
            if old.get(name) is not None:
                MB.log(f"   {name}: its records or the render settings changed: rendering it again")
            shutil.rmtree(work / "rendered" / name, ignore_errors=True)
            for x in (work / "shards").glob(f"{name}_{SHARD_NO}.jsonl"):     # "jobs" never takes "jobs_val"'s
                x.unlink()
    f.write_text(json.dumps(sigs, indent=1), encoding="utf-8")


def jobs_data_cmd(records, out, cat, n_jobs, n_split, seed, val_records=None):
    """make_jobs_data.py's command line; val_records (the 2c2 held-out records) give the validation files their own
    single requests, never one the training rows were made from."""
    cmd = [sys.executable, str(JOBS_SCRIPT), str(records), str(out), "--catalog", str(cat), "--n-jobs", str(n_jobs),
           "--n-split", str(n_split), "--seed", str(seed)]
    return cmd + (["--val-records", str(val_records)] if val_records else [])


def render_jobs(work, sft, base_ex, empty_ix, names):
    """(done marker folder, command, log) for every shard of these record files not rendered yet. The shard count
    comes from the data only, so a rerun with other --workers cuts the same shards."""
    shards = work / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in names:
        rec_f = work / "records" / FILES[name][0]
        n_sh = max(1, math.ceil(MB.count_lines(rec_f) / RENDER_PART))
        (work / f"shards_{name}.txt").write_text(str(n_sh), encoding="utf-8")
        recs = None
        for i in range(n_sh):
            od = work / "rendered" / name / f"s{i:03d}"
            if (od / "done").exists():
                continue
            sf = shards / f"{name}_{i:03d}.jsonl"
            if not sf.exists():
                recs = recs if recs is not None else MB.read_jsonl(rec_f)
                MB.write_jsonl(sf, recs[i::n_sh])
            jobs.append((od, [str(TRAINING / "render_dataflow.py"), str(sf), str(sft), str(od), "--name", "part.jsonl",
                              "--base-examples", str(base_ex), "--index-records", str(empty_ix)],
                         shards / f"render_{name}_{i:03d}.log"))
    return jobs


def done_wrapped(jobs):
    """Each render command writes its folder's "done" file only when it ends well (a stop renders that shard again)."""
    return [([sys.executable, "-c", "import runpy,sys,pathlib;sys.argv=sys.argv[1:];"
              "runpy.run_path(sys.argv[0],run_name='__main__');"
              f"pathlib.Path({str(od / 'done')!r}).write_text('ok')"] + cmd, lf) for od, cmd, lf in jobs]


def rendered_lines(work, name):
    """The rendered rows of one file, its shards joined in order (each line ends with a newline)."""
    d = work / "rendered" / name
    n_sh = int((work / f"shards_{name}.txt").read_text(encoding="utf-8"))
    lines = []
    for i in range(n_sh):
        with open(d / f"s{i:03d}" / "part.jsonl", encoding="utf-8") as f:
            lines += [l if l.endswith("\n") else l + "\n" for l in f if l.strip()]
    return lines


def row_keys(line):
    """What makes a rendered row "seen in training": its request (the user turn's first line) and its whole messages.
    A row that cannot be read gives only its raw text."""
    try:
        msgs = json.loads(line)["messages"]
        return {"request:" + str(msgs[0]["content"]).split("\n", 1)[0].strip(),
                "row:" + json.dumps(msgs, sort_keys=True, ensure_ascii=False)}
    except (ValueError, KeyError, IndexError, TypeError):
        return {"raw:" + line.strip()}


def drop_seen(lines, train_lines):
    """Held-out rows whose request or whole row is also a training row are dropped: make_jobs_data keeps validation
    apart by family pair and exact record only, and the same job request (one family part) turns up in both. Keep-best
    picks the chunk on these rows, so a seen one would reward memorising the training rows. -> (kept, dropped)."""
    seen = set()
    for l in train_lines:
        seen |= row_keys(l)
    kept = [l for l in lines if not (row_keys(l) & seen)]
    return kept, len(lines) - len(kept)


def put_in_place(work, sft, name):
    """The shards of one file joined into its sft_render file (a temporary name first); held-out files lose every row
    seen in their training file (drop_seen) and keep at most VAL_MAX rows, taken evenly. -> rows written."""
    lines = rendered_lines(work, name)
    train = TRAIN_OF.get(name)
    if FILES[name][2] and train and (work / f"shards_{train}.txt").exists():
        lines, dropped = drop_seen(lines, rendered_lines(work, train))
        MB.log(f"   {FILES[name][1]}: {dropped:,} held-out row(s) dropped (their request is also in "
               f"{FILES[train][1]}), {len(lines):,} left")
    if FILES[name][2] and len(lines) > VAL_MAX:
        lines = [lines[int(k * len(lines) / VAL_MAX)] for k in range(VAL_MAX)]
    dst = sft / FILES[name][1]
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fo:
        fo.writelines(lines)
    tmp.replace(dst)
    return len(lines)


def render_counts(work, name):
    """The render_dataflow counts of a file's shards (its last line: the counts as flat JSON, then the time), summed.
    A shard rendered in an earlier run whose log is gone just adds nothing."""
    tot = {}
    for lf in sorted((work / "shards").glob(f"render_{name}_{SHARD_NO}.log")):
        for line in reversed(lf.read_text(encoding="utf-8", errors="replace").splitlines()):
            if line.startswith("{") and "}" in line:
                try:
                    c = json.loads(line[:line.index("}") + 1])
                except ValueError:
                    break
                for k, v in c.items():
                    if k == "max_chars":
                        tot[k] = max(tot.get(k, 0), v if isinstance(v, int) else 0)
                    elif k == "avg_chars":                 # a mean: weighted by the shard's rows, not added up
                        w = c.get("written", 0) if isinstance(c.get("written"), int) else 0
                        tot["_chars"] = tot.get("_chars", 0) + (v if isinstance(v, (int, float)) else 0) * w
                    elif isinstance(v, int):
                        tot[k] = tot.get(k, 0) + v
                break
    chars = tot.pop("_chars", None)
    if chars is not None:
        tot["avg_chars"] = round(chars / tot["written"]) if tot.get("written") else 0
    return tot


def refresh_plan(rpa, sft, ctx):
    """[(sft_render file, its records)] of the earlier rounds to render again: only when the base render is not ctx-v1
    (a ctx-v1 render already matches them), and only files that are there and whose records are there."""
    if ctx in (None, "", "ctx-v1"):
        return []
    out = []
    for name, rel in REFRESH:
        rec = rpa / "train_data" / rel
        if (sft / name).exists() and rec.exists():
            out.append((name, rec))
    return out


def sample_evenly(rows, most):
    """At most `most` rows, taken evenly through the file (the same rows every run)."""
    if most <= 0 or len(rows) <= most:
        return rows
    return [rows[int(k * len(rows) / most)] for k in range(most)]


def refresh(rpa, sft, work, ctx, common, base_ex, empty_ix, workers, most=REFRESH_MAX):
    """The earlier rounds' files rendered again in context `ctx` (refresh_plan), with the served examples file, as the
    job rows are. Each file is stamped (refresh_stamp.json: its records, the settings, catalog, examples and the cap),
    so a stopped run renders only what is left and a finished one is skipped. The old file is moved to
    sft_render/ctxv1_backup/ the first time. -> {file: rows written}."""
    plan = refresh_plan(rpa, sft, ctx)
    if not plan:
        return {}
    st_f = work / "refresh_stamp.json"
    stamps = json.loads(st_f.read_text(encoding="utf-8")) if st_f.exists() else {}
    out, jobs, todo = {}, [], []
    base = work / "refresh"
    for name, rec in plan:
        sig = dict(common, records=file_sig(rec), most=most, context=ctx)
        key = name
        d = base / name.replace(".jsonl", "")
        if stamps.get(key, {}).get("sig") == sig and stamps[key].get("done"):
            if stamps[key].get("out") == file_hash(sft / name):
                out[name] = stamps[key].get("rows", 0)
                continue
            # the file was put back by an earlier kit's data step (its own old ctx-v1 shards): written again from the
            # rows rendered here, no new render needed
            MB.log(f"   {name}: changed since it was rendered in {ctx} (an earlier kit put its old rows back): "
                   "writing it again")
            stamps[key]["done"] = False
        if stamps.get(key, {}).get("sig") != sig:
            shutil.rmtree(d, ignore_errors=True)
            stamps[key] = {"sig": sig, "done": False}
        rows = None
        n_sh = None
        nf = d / "shards.txt"
        if nf.exists():
            n_sh = int(nf.read_text(encoding="utf-8"))
        else:
            rows = sample_evenly(MB.read_jsonl(rec), most)
            n_sh = max(1, math.ceil(len(rows) / RENDER_PART))
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n_sh):
                MB.write_jsonl(d / f"in_{i:03d}.jsonl", rows[i::n_sh])
            nf.write_text(str(n_sh), encoding="utf-8")
        for i in range(n_sh):
            od = d / f"s{i:03d}"
            if not (od / "done").exists():
                jobs.append((od, [str(TRAINING / "render_dataflow.py"), str(d / f"in_{i:03d}.jsonl"), str(sft), str(od),
                                  "--name", "part.jsonl", "--base-examples", str(base_ex), "--index-records",
                                  str(empty_ix)], d / f"render_{i:03d}.log"))
        todo.append((name, d, n_sh))
    st_f.write_text(json.dumps(stamps, indent=1), encoding="utf-8")
    if jobs:
        MB.log(f"\n[4/4] rendering the earlier rounds' files again in {ctx}: {len(todo)} file(s), {len(jobs)} shard(s)")
        MB.run_parallel(done_wrapped(jobs), workers, "refresh")
    (sft / BACKUP).mkdir(exist_ok=True)
    for name, d, n_sh in todo:
        lines = []
        for i in range(n_sh):
            with open(d / f"s{i:03d}" / "part.jsonl", encoding="utf-8") as f:
                lines += [l if l.endswith("\n") else l + "\n" for l in f if l.strip()]
        if not lines:
            MB.log(f"   {name}: nothing rendered, the old file is kept")
            continue
        old = sft / BACKUP / name
        if not old.exists():
            shutil.copy2(sft / name, old)
        tmp = (sft / name).with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fo:
            fo.writelines(lines)
        tmp.replace(sft / name)
        stamps[name].update(done=True, rows=len(lines), out=file_hash(sft / name))
        st_f.write_text(json.dumps(stamps, indent=1), encoding="utf-8")
        out[name] = len(lines)
        MB.log(f"   {name}: {len(lines):,} rows in {ctx} (the old file: {BACKUP}/{name})")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(MB.RPA_DEFAULT))
    ap.add_argument("--n-jobs", type=int, default=12000, help="job rows (one job of a longer request, with the earlier "
                                                              "jobs' variables)")
    ap.add_argument("--n-split", type=int, default=12000, help="split-task rows (a request -> its jobs, or one)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--no-refresh", action="store_true", help="do not render the earlier rounds' files again in the "
                                                              "base render's context layout")
    ap.add_argument("--refresh-max", type=int, default=REFRESH_MAX, help="records rendered again per file at most")
    a = ap.parse_args(argv)
    t0 = time.time()
    rpa = Path(a.rpa)
    sft = rpa / "train_data" / "sft_render"
    work = rpa / "train_data" / "round3"
    work.mkdir(parents=True, exist_ok=True)
    src = rpa / "train_data" / "dataflow_big" / "train_records.jsonl"
    cat = sft / "catalog.jsonl"
    base_ex = sft / "examples.jsonl"
    report = sft / "render_report.json"
    schema = rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json"
    for what, p in (("the 2c2 records (round 2c data step)", src), ("the catalog", cat), ("the examples file", base_ex),
                    ("the render settings", report), ("the flow schema", schema),
                    ("the jobs generator", JOBS_SCRIPT)):
        if not p.exists():
            raise SystemExit(f"not found: {what} ({p})")
    settings = json.loads(report.read_text(encoding="utf-8"))["settings"]
    ctx = settings.get("context_version") or "ctx-v1 (not said)"
    workers = a.workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    os.environ.setdefault("OOA_SCHEMA", str(schema))
    MB.log(f"round 3 data: {a.n_jobs:,} job rows, {a.n_split:,} split rows, seed {a.seed}; {workers} process(es); "
           f"rendered with context {ctx} (sft_render/render_report.json); folder {work.name}")

    # 1. records (make_jobs_data.py), into a temporary folder renamed when it ended well
    val_src = src.parent / "val_records.jsonl"
    val_src = val_src if val_src.exists() else None
    opts = {"n_jobs": a.n_jobs, "n_split": a.n_split, "seed": a.seed, "source": file_sig(src),
            "val_source": file_sig(val_src) if val_src else "-"}
    rec_d = work / "records"
    if not records_stamp(work, opts) or not all((rec_d / f).exists() for f, _d, _v in FILES.values()):
        tmp = work / "records.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(rec_d, ignore_errors=True)
        tmp.mkdir(parents=True)
        MB.log("\n[1/4] making the job and split records (make_jobs_data.py)")
        MB.run_parallel([(jobs_data_cmd(src, tmp, cat, a.n_jobs, a.n_split, a.seed, val_src), work / "jobs_data.log")],
                        1, "records")
        gone = [f for f, _d, _v in FILES.values() if not (tmp / f).exists()]
        if gone:
            raise SystemExit(f"make_jobs_data.py wrote no {', '.join(gone)} (see {work / 'jobs_data.log'})")
        tmp.replace(rec_d)
    records = {name: MB.count_lines(rec_d / f) for name, (f, _d, _v) in FILES.items()}
    MB.log("   records: " + ", ".join(f"{k} {v:,}" for k, v in records.items()))
    if not records["jobs"] or not records["split"]:
        raise SystemExit("make_jobs_data.py made no job or no split records: nothing to train on")

    # 2. render (shards in parallel, the served examples file for every shard, no new requests in it)
    names = [n for n in FILES if records[n] > 0]
    common = {"settings": file_hash(report), "catalog": file_hash(cat), "examples": file_sig(base_ex)}
    render_stamp(work, {n: dict(common, records=file_hash(rec_d / FILES[n][0])) for n in names})
    empty_ix = work / "no_new_examples.jsonl"
    empty_ix.write_text("", encoding="utf-8")
    jobs = render_jobs(work, sft, base_ex, empty_ix, names)
    if jobs:
        MB.log(f"\n[2/4] rendering {len(jobs)} shard(s) (context {ctx})")
        MB.run_parallel(done_wrapped(jobs), workers, "render")

    # 3. the files in place
    MB.log("\n[3/4] putting the files in place")
    rows = {FILES[n][1]: put_in_place(work, sft, n) for n in names}
    counts = {n: render_counts(work, n) for n in names}
    refreshed = {} if a.no_refresh else refresh(rpa, sft, work, settings.get("context_version"), common, base_ex,
                                                     empty_ix, workers, a.refresh_max)
    if not refreshed and not a.no_refresh:
        MB.log(f"   earlier rounds' files: nothing to render again (context {ctx})")
    man = {"n_jobs": a.n_jobs, "n_split": a.n_split, "seed": a.seed, "records": records, "rows": rows,
           "refreshed": refreshed,
           "render": counts, "context_version": settings.get("context_version"), "examples": file_sig(base_ex),
           "minutes": round((time.time() - t0) / 60, 1)}
    (work / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    MB.log(f"done: {json.dumps(rows)} | context {ctx} | ({man['minutes']} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
