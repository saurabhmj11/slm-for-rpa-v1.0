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
settings.context_version: it must be the one the server builds for the model).

--stage 4jobs (round 3 stage 3b, recipe 4jobs; notes/ROUND_4_PLAN.md A) runs the steps above, then, in
train_data/round3/4jobs (stamped and resumed the same way):
  1. records   G1 wired job rows and G2 grammar split rows (make_jobs_data.py --n-wired / --n-grammar-split, which
               call wire_flows.py / request_grammar.py), G3 state rows (make_state_rows.py, --state-samples: the
               model's own long answers), G4 fix rows (make_own_fix.py: --samples, the model's own sampled failures,
               first; code corruptions of the wired and 3jobs job rows make up the rest), each part its row share of
               --rows4 (sft_setup.refine4_shares; G1 24% / G2 18% when score_split.py --oracle advises it). The held-out
               sets go to records/eval/: 300 wired job rows of unseen family pairs, 150 wired-composed requests at depth
               2/3/4, 200 split rows with no sequence word (the rest of the held-out rows: val_wired_jobs.jsonl,
               val_split_noseq.jsonl, a 4jobs run's validation).
  2. render    as step 2 (state rows with make_state_rows.py --render), the served examples file, context of the base.
               The second-job pair drills (pair2_drills.py: the same-app pairs the model confuses, decided in job 2
               of a joined request; notes/RECURSIVE_PLAN.md step 0) get their row share (sft_setup.REFINE4_PAIRDRILL).
  3. in place  wired_jobs_train, grammar_split_train, state_train, own_fix_train, pairdrill_train (+ the two val files)
               in sft_render;
               --plan-lite writes their answers plan-lite and all but sft_setup.PLAN_LITE_KEEP of the base rows too
               (the base files as rendered wait in sft_render/planfull_backup/ and come back on a run without it);
               sft_render/mix_4jobs.json tells train_pc the G1 / G2 shares.

    python training/local/make_round3_data.py --stage 4jobs [--plan-lite] [--samples FILE] [--state-samples FILE]
                                              [--rows4 75000] [--oracle-summary FILE]"""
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
import sft_setup as T             # noqa: E402  (the 4jobs shares, plan-lite)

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


def render_cmd(kind, shard, sft, od, base_ex, empty_ix):
    """The render command of one shard: render_dataflow.py (flow, fix and split records) or, for state records,
    make_state_rows.py --render (the state block after the request, as Router._step_run builds it)."""
    if kind == "state":
        return [str(TRAINING / "make_state_rows.py"), str(shard), str(sft), str(od), "--render", "--name", "part.jsonl",
                "--base-examples", str(base_ex)]
    return [str(TRAINING / "render_dataflow.py"), str(shard), str(sft), str(od), "--name", "part.jsonl",
            "--base-examples", str(base_ex), "--index-records", str(empty_ix)]


def render_jobs(work, sft, base_ex, empty_ix, names, files=None):
    """(done marker folder, command, log) for every shard of these record files not rendered yet. The shard count
    comes from the data only, so a rerun with other --workers cuts the same shards. files: FILES, or FILES4 (a 4th
    item "state" renders with make_state_rows)."""
    files = files or FILES
    shards = work / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in names:
        rec_f = work / "records" / files[name][0]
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
            kind = files[name][3] if len(files[name]) > 3 else "flow"
            jobs.append((od, render_cmd(kind, sf, sft, od, base_ex, empty_ix), shards / f"render_{name}_{i:03d}.log"))
    return jobs


def done_wrapped(jobs):
    """Each render command writes its folder's "done" file only when it ends well (a stop renders that shard again).
    A script that ends with sys.exit(0) (make_state_rows.py) ends well too."""
    return [([sys.executable, "-c", "import runpy,sys,pathlib\nsys.argv=sys.argv[1:]\ntry:\n"
              " runpy.run_path(sys.argv[0],run_name='__main__')\nexcept SystemExit as e:\n"
              " if e.code not in (None, 0):\n  raise\n"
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


def put_in_place(work, sft, name, files=None, train_of=None, transform=None):
    """The shards of one file joined into its sft_render file (a temporary name first); held-out files lose every row
    seen in their training file (drop_seen) and keep at most VAL_MAX rows, taken evenly. transform: a function of
    one row line (plan-lite). -> rows written."""
    files, train_of = files or FILES, train_of if train_of is not None else TRAIN_OF
    lines = rendered_lines(work, name)
    train = train_of.get(name)
    if files[name][2] and train and (work / f"shards_{train}.txt").exists():
        lines, dropped = drop_seen(lines, rendered_lines(work, train))
        MB.log(f"   {files[name][1]}: {dropped:,} held-out row(s) dropped (their request is also in "
               f"{files[train][1]}), {len(lines):,} left")
    if files[name][2] and len(lines) > VAL_MAX:
        lines = [lines[int(k * len(lines) / VAL_MAX)] for k in range(VAL_MAX)]
    if transform is not None:
        lines = [transform(l) for l in lines]
    dst = sft / files[name][1]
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


# ------------------------------------------------------------------------------- stage 4jobs (round 3 stage 3b)
# notes/ROUND_4_PLAN.md A: G1 wired job rows (wire_flows through make_jobs_data --n-wired), G2 split rows of the new
# request grammar (request_grammar through make_jobs_data --n-grammar-split), G3 state rows (make_state_rows.py), G4
# fix rows (make_own_fix.py: the model's own sampled failures when --samples is given, else code corruptions of the
# gold job rows). The held-out eval sets are written beside the records (records/eval/). Folder train_data/round3/4jobs.
STAGE4 = "4jobs"
ROWS4 = 75000                    # the round's rows; each part gets its row share of them (sft_setup.refine4_shares)
STATE_SHARE4, FIX_SHARE4 = T.REFINE4_FIXED["state_train.jsonl"], T.REFINE4_FIXED["own_fix_train.jsonl"]
PAIRDRILL_SHARE4 = T.REFINE4_PAIRDRILL["pairdrill_train.jsonl"]   # second-job pair drills (pair2_drills.py)
PAIRDRILL_SCRIPT = TRAINING / "pair2_drills.py"
EVAL_WIRED = 300                 # held-out wired job rows (unseen family pairs) in the eval set
EVAL_COMPOSED = 150              # held-out wired-composed requests at depth 2/3/4
EVAL_SPLIT = 200                 # split rows with no sequence word
HELDOUT_WIRED = EVAL_WIRED + VAL_MAX     # made once, cut by process into the eval set and the validation file
SPLIT_POOL = 2000                # grammar rows the no-sequence-word eval / validation rows are taken from
# name -> (records file, sft_render file, held out, renderer)
FILES4 = {"wired": ("wired_jobs_records.jsonl", "wired_jobs_train.jsonl", False, "flow"),
          "grammar": ("grammar_split_records.jsonl", "grammar_split_train.jsonl", False, "flow"),
          "state": ("state_records.jsonl", "state_train.jsonl", False, "state"),
          "fix": ("own_fix_records.jsonl", "own_fix_train.jsonl", False, "flow"),
          "pairdrill": ("pairdrill_records.jsonl", "pairdrill_train.jsonl", False, "flow"),
          "wired_val": ("wired_val_records.jsonl", T.VAL_4JOBS_FILES[0], True, "flow"),
          "split_val": ("split_noseq_val_records.jsonl", T.VAL_4JOBS_FILES[1], True, "flow")}
TRAIN_OF4 = {"wired_val": "wired", "split_val": "grammar"}
EVAL4 = ("wired_heldout_jobs.jsonl", "wired_composed_eval.jsonl", "split_noseq_eval.jsonl")
ORACLE_SUMMARY = Path("local_run") / "eval_split_oracle" / "summary.json"    # score_split.py --oracle writes it
PLAN_BACKUP = "planfull_backup"  # sft_render/<this>/: base files as rendered, while plan-lite copies are in place
PLAN_LITE_BASE = tuple(T.REFINE4_BASE) + ("jobs_train.jsonl",)   # base rows: all but PLAN_LITE_KEEP made plan-lite
# --round4 (recipe 5one, notes/ROUND4_FIX_PLAN.md 4b): the generator switches 5one's shares assume (sft_setup
# REFINE5_WIRED / REFINE5_STATE). Round 3's wired rows were head links with no twin (job B learned to drop its own
# read), never job 1 and never depth 4, and only 15% of its state rows were stop rows; these switches make the rows the
# plan's table names. Off (the default) the commands and the records stamp are round 3's, unchanged.
ROUND4_WIRED = ("--wired-twin-share", "1", "--wired-first-share", "0.3", "--wired-depths", "2:0.5,3:0.35,4:0.15")
ROUND4_STATE = ("--stop-share", "0.35")


def oracle_mix(path):
    """{"G1", "G2"} the oracle-split run recommends (score_split.recommended_mix: splitter errors dominate), else {}."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    mix = d.get("recommend_mix") if d.get("splitter_error_dominates") else None
    if not isinstance(mix, dict):
        return {}
    return {k: float(mix[k]) for k in ("G1", "G2") if isinstance(mix.get(k), (int, float)) and 0 < mix[k] < 1}


def counts4(rows, mix):
    """Rows each part is made with: its row share of `rows` (G2: all of its share as new grammar rows)."""
    g1 = mix.get("G1", T.REFINE4_G["G1"])
    g2 = mix.get("G2", T.REFINE4_G["G2"])
    return {"wired": int(round(rows * g1)), "grammar": int(round(rows * g2)),
            "state": int(round(rows * STATE_SHARE4)), "fix": int(round(rows * FIX_SHARE4)),
            "pairdrill": int(round(rows * PAIRDRILL_SHARE4))}


def by_process(rows, key, first, seed=0):
    """Rows cut in two by a group key (rows of one process stay together): (up to `first` rows, the rest). Groups go
    to the first part in a fixed hashed order, so the same rows go the same way every run."""
    groups = {}
    for r in rows:
        groups.setdefault(str(r.get(key) or r.get("request")), []).append(r)
    order = sorted(groups, key=lambda g: hashlib.sha1(f"{seed}:{g}".encode("utf-8")).hexdigest())
    a, b = [], []
    for g in order:
        (a if len(a) + len(groups[g]) <= first else b).extend(groups[g])
    return a, b


def noseq_split_rows(pool, train_requests):
    """Grammar split rows with no sequence word whose request is not a training row's (the eval / validation pool)."""
    import request_grammar as G2
    seen, out = set(train_requests), []
    for r in pool:
        q = r.get("request")
        if q in seen or G2.has_seq_word(q) or any(G2.has_seq_word(j) for j in r.get("jobs") or []):
            continue
        seen.add(q)
        out.append(r)
    return out


def records4_cmds(src, tmp, cat, schema, seed, n, samples=None, state_samples=None, round4=False):
    """The generator commands of stage 4jobs (run side by side): G1 + G2 + the held-out wired sets, G3, the split
    pool for the no-sequence-word sets, the second-job pair drills (pair2_drills.py; --n 0 writes an empty file).
    round4: G1 with ROUND4_WIRED (twins, job 1 rows, depth 4) and G3 with ROUND4_STATE (35% stop rows)."""
    py = sys.executable
    a = [py, str(JOBS_SCRIPT), str(src), str(tmp), "--catalog", str(cat), "--seed", str(seed), "--n-jobs", "0",
         "--n-split", "0", "--n-val-jobs", "0", "--n-val-split", "0", "--n-wired", str(n["wired"]),
         "--n-grammar-split", str(n["grammar"]), "--n-heldout-wired", str(HELDOUT_WIRED),
         "--n-heldout-processes", str(EVAL_COMPOSED)] + (list(ROUND4_WIRED) if round4 else [])
    b = [py, str(TRAINING / "make_state_rows.py"), str(src), str(tmp / "state"), "--n", str(n["state"]),
         "--seed", str(seed), "--catalog", str(cat), "--schema", str(schema)] + (list(ROUND4_STATE) if round4 else [])
    if state_samples:
        b += ["--from-samples", str(state_samples)]
    c = [py, str(TRAINING / "request_grammar.py"), str(tmp / "split_pool.jsonl"), "--n", str(SPLIT_POOL),
         "--seed", str(seed * 7 + 1)]
    d = [py, str(PAIRDRILL_SCRIPT), str(tmp / FILES4["pairdrill"][0]), "--n", str(n.get("pairdrill", 0)),
         "--seed", str(seed * 11 + 5), "--catalog", str(cat), "--schema", str(schema),
         "--report", str(tmp / "pairdrill_report.json")]
    return [a, b, c, d]


def fix4_cmds(tmp, golds, cat, schema, seed, n, samples=None):
    """G4: fix rows from the model's own samples (when given) and from code corruptions of the gold job rows."""
    py = sys.executable
    out = [[py, str(TRAINING / "make_own_fix.py"), "--golds"] + [str(g) for g in golds] +
           ["--out", str(tmp / "own_fix_gold.jsonl"), "--n", str(n), "--seed", str(seed), "--catalog", str(cat),
            "--schema", str(schema)]]
    if samples:
        out.append([py, str(TRAINING / "make_own_fix.py"), "--samples", str(samples), "--out",
                    str(tmp / "own_fix_samples.jsonl"), "--catalog", str(cat), "--schema", str(schema)])
    return out


def finish_records4(tmp, n_fix, golds=()):
    """The records of stage 4jobs put together in tmp: G4 (the model's own failures first, corruptions up to n_fix),
    the state records, the held-out sets cut into eval (tmp/eval) and validation records; a held-out job row whose
    request is also a training job row's (tmp's wired rows, golds: 3jobs' job records) is dropped. -> counts."""
    own = MB.read_jsonl(tmp / "own_fix_samples.jsonl") if (tmp / "own_fix_samples.jsonl").exists() else []
    gold = MB.read_jsonl(tmp / "own_fix_gold.jsonl") if (tmp / "own_fix_gold.jsonl").exists() else []
    fix = own[:n_fix] + gold[:max(0, n_fix - len(own))]
    MB.write_jsonl(tmp / FILES4["fix"][0], fix)
    shutil.copy2(tmp / "state" / "state_records.jsonl", tmp / FILES4["state"][0])
    ev = tmp / "eval"
    ev.mkdir(exist_ok=True)
    held = MB.read_jsonl(tmp / "wired_heldout_jobs.jsonl") if (tmp / "wired_heldout_jobs.jsonl").exists() else []
    # a job text of an unseen pair can still be a training job's text (one family part): never in the eval set
    seen = {r.get("request") for f in [tmp / FILES4["wired"][0]] + list(golds) if Path(f).exists()
            for r in MB.read_jsonl(f)}
    held = [r for r in held if r.get("request") not in seen]
    e_rows, v_rows = by_process(held, "process_request", EVAL_WIRED)
    MB.write_jsonl(ev / EVAL4[0], e_rows)
    MB.write_jsonl(tmp / FILES4["wired_val"][0], v_rows)
    comp = tmp / "wired_heldout_eval.jsonl"
    MB.write_jsonl(ev / EVAL4[1], MB.read_jsonl(comp)[:EVAL_COMPOSED] if comp.exists() else [])
    train_q = [r.get("request") for r in MB.read_jsonl(tmp / FILES4["grammar"][0])]
    pool = noseq_split_rows(MB.read_jsonl(tmp / "split_pool.jsonl"), train_q)
    s_eval, s_val = by_process(pool, "request", EVAL_SPLIT)
    MB.write_jsonl(ev / EVAL4[2], s_eval)
    MB.write_jsonl(tmp / FILES4["split_val"][0], s_val[:VAL_MAX])
    return {"fix_own": min(len(own), n_fix), "fix_corrupted": len(fix) - min(len(own), n_fix),
            "eval": {EVAL4[0]: len(e_rows), EVAL4[1]: min(EVAL_COMPOSED, MB.count_lines(ev / EVAL4[1])),
                     EVAL4[2]: len(s_eval)}}


def base_plan_lite(sft, on, names=PLAN_LITE_BASE, keep=T.PLAN_LITE_KEEP):
    """Plan-lite for the base rows in place: on, every base file (names) is copied to sft_render/planfull_backup/ and
    written again with all but `keep` of its rows plan-lite (sft_setup.plan_lite_row); off, the backups go back. A
    file rendered again since (its hash is not the one written here) is a new original. Stamped in
    planfull_backup/stamp.json, so a finished file is not done twice. -> {file: rows made plan-lite}."""
    bk = sft / PLAN_BACKUP
    st_f = bk / "stamp.json"         # beside the backups (a new round3 folder must not lose which file is which)
    stamps = json.loads(st_f.read_text(encoding="utf-8")) if st_f.exists() else {}
    out = {}
    if not on:
        for name in list(stamps):
            if (bk / name).exists() and file_hash(sft / name) == stamps[name].get("out"):
                tmp = (sft / name).with_suffix(".tmp")
                shutil.copy2(bk / name, tmp)
                tmp.replace(sft / name)
                MB.log(f"   {name}: plan-lite off, the file as rendered is back")
            (bk / name).unlink(missing_ok=True)
            stamps.pop(name)
        if st_f.exists():
            st_f.write_text(json.dumps(stamps, indent=1), encoding="utf-8")
        return out
    bk.mkdir(exist_ok=True)
    for name in names:
        f = sft / name
        if not f.exists():
            continue
        cur = file_hash(f)
        if stamps.get(name, {}).get("out") == cur and stamps[name].get("keep") == keep:
            out[name] = stamps[name].get("lite", 0)
            continue
        if stamps.get(name, {}).get("out") != cur:       # an original (first time, or rendered again since)
            shutil.copy2(f, bk / name)
        lite = 0
        tmp = f.with_suffix(".tmp")
        with open(bk / name, encoding="utf-8") as fi, open(tmp, "w", encoding="utf-8") as fo:
            for line in fi:
                if not line.strip():
                    continue
                new = T.plan_lite_row(line if line.endswith("\n") else line + "\n", keep)
                lite += new.strip() != line.strip()
                fo.write(new)
        tmp.replace(f)
        stamps[name] = {"src": file_hash(bk / name), "out": file_hash(f), "keep": keep, "lite": lite}
        st_f.write_text(json.dumps(stamps, indent=1), encoding="utf-8")
        out[name] = lite
        MB.log(f"   {name}: {lite:,} rows plan-lite (the file as rendered: {PLAN_BACKUP}/{name})")
    return out


def stage4(a, rpa, sft, work, src, cat, schema, base_ex, empty_ix, common, workers, ctx):
    """Stage 4jobs: records (stamped), render (stamped shards), files in place (plan-lite when asked), the base
    rows' plan-lite in place or back, the mix file for train_pc (sft_setup.MIX4_FILE). -> manifest dict."""
    t0 = time.time()
    work4 = work / STAGE4
    work4.mkdir(parents=True, exist_ok=True)
    oracle = Path(a.oracle_summary) if a.oracle_summary else rpa / ORACLE_SUMMARY
    mix = oracle_mix(oracle)
    n = counts4(a.rows4, mix)
    for k in n:
        n[k] = getattr(a, f"n_{k}4", 0) or n[k]
    MB.log(f"\n[4jobs] {a.rows4:,}-row round: " + ", ".join(f"{k} {v:,}" for k, v in n.items())
           + (f"; oracle split advice {mix} ({oracle})" if mix else "; the plan's shares (no oracle-split advice)")
           + f"; plan-lite {'on' if a.plan_lite else 'off'}"
           + ("; round-4 switches: " + " ".join(ROUND4_WIRED + ROUND4_STATE) if getattr(a, "round4", False) else ""))
    golds = work / "records" / FILES["jobs"][0]
    opts = {"n": n, "seed": a.seed, "source": file_sig(src), "jobs": file_sig(golds), "mix": mix,
            "samples": file_sig(a.samples) if a.samples else "-",
            "state_samples": file_sig(a.state_samples) if a.state_samples else "-"}
    round4 = bool(getattr(a, "round4", False))
    if round4:                       # only when on: a round-3 run's stamp stays as it was (its records are kept)
        opts["round4"] = {"wired": list(ROUND4_WIRED), "state": list(ROUND4_STATE)}
    rec_d = work4 / "records"
    if not records_stamp(work4, opts) or not all((rec_d / v[0]).exists() for v in FILES4.values()):
        tmp = work4 / "records.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(rec_d, ignore_errors=True)
        (tmp / "state").mkdir(parents=True)
        MB.log("\n[4jobs 1/3] making the G1-G4 records and the held-out sets")
        logs = ("wired_data.log", "state_data.log", "split_pool.log", "pairdrill_data.log")
        MB.run_parallel([(c, work4 / lf) for c, lf in zip(records4_cmds(src, tmp, cat, schema, a.seed, n,
                                                                             a.samples, a.state_samples, round4),
                                                               logs)],
                        min(4, workers), "records 4jobs")
        fixes = fix4_cmds(tmp, [tmp / FILES4["wired"][0], golds], cat, schema, a.seed, n["fix"], a.samples)
        MB.run_parallel([(c, work4 / f"fix_data_{i}.log") for i, c in enumerate(fixes)], min(2, workers), "fix rows")
        got = finish_records4(tmp, n["fix"], [golds])
        (tmp / "finish.json").write_text(json.dumps(got, indent=1), encoding="utf-8")
        gone = [v[0] for v in FILES4.values() if not (tmp / v[0]).exists()]
        if gone:
            raise SystemExit(f"stage 4jobs wrote no {', '.join(gone)} (see the logs in {work4})")
        tmp.replace(rec_d)
    records = {name: MB.count_lines(rec_d / v[0]) for name, v in FILES4.items()}
    MB.log("   records: " + ", ".join(f"{k} {v:,}" for k, v in records.items()))
    empty = [k for k in ("wired", "grammar", "state", "fix") if not records[k]]
    if empty:
        raise SystemExit(f"stage 4jobs made no {', '.join(empty)} records: nothing to train on")
    names = [k for k in FILES4 if records[k] > 0]
    render_stamp(work4, {k: dict(common, records=file_hash(rec_d / FILES4[k][0])) for k in names})
    jobs = render_jobs(work4, sft, base_ex, empty_ix, names, FILES4)
    if jobs:
        MB.log(f"\n[4jobs 2/3] rendering {len(jobs)} shard(s) (context {ctx})")
        MB.run_parallel(done_wrapped(jobs), workers, "render 4jobs")
    MB.log("\n[4jobs 3/3] putting the files in place" + (" (plan-lite)" if a.plan_lite else ""))
    lite = T.plan_lite_row if a.plan_lite else None
    rows = {FILES4[k][1]: put_in_place(work4, sft, k, FILES4, TRAIN_OF4, lite) for k in names}
    base = base_plan_lite(sft, a.plan_lite)
    g = {"G1": mix.get("G1", T.REFINE4_G["G1"]), "G2": mix.get("G2", T.REFINE4_G["G2"])}
    no_g1 = bool(getattr(a, "no_g1", False))
    if no_g1:                        # the probe killed G1: its rows stay made (held-out sets, fix golds), not trained
        g["G1"] = 0.0
        MB.log("   G1 killed by the probe: the wired job rows are not trained (share 0); G2-G4 as planned")
    (sft / T.MIX4_FILE).write_text(json.dumps(dict(g, oracle=str(oracle) if mix else None, plan_lite=a.plan_lite,
                                                   no_g1=no_g1), indent=1), encoding="utf-8")
    fin = rec_d / "finish.json"
    man = {"stage": STAGE4, "rows4": a.rows4, "counts": n, "mix": g, "oracle_advice": bool(mix), "no_g1": no_g1,
           "plan_lite": a.plan_lite, "plan_lite_base": base, "records": records, "rows": rows,
           "round4": opts.get("round4") or False, "samples": opts["samples"],
           "render": {k: render_counts(work4, k) for k in names},
           "fix_sources": json.loads(fin.read_text(encoding="utf-8")) if fin.exists() else {},
           "eval_dir": str(rec_d / "eval"), "context_version": ctx, "minutes": round((time.time() - t0) / 60, 1)}
    (work4 / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    MB.log(f"4jobs done: {json.dumps(rows)} | eval sets in {rec_d / 'eval'} | ({man['minutes']} min)")
    return man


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
    ap.add_argument("--stage", choices=("3jobs", STAGE4), default="3jobs",
                    help="3jobs: the job and split rows (as before); 4jobs: those, then the G1-G4 rows of recipe 4jobs "
                         "and the held-out eval sets")
    ap.add_argument("--rows4", type=int, default=ROWS4, help="4jobs: rows of the round (each part gets its row share)")
    for k in ("wired", "grammar", "state", "fix", "pairdrill"):
        ap.add_argument(f"--n-{k}4", type=int, default=0, help=f"4jobs: {k} rows (0: its share of --rows4)")
    ap.add_argument("--samples", default=None, help="4jobs G4: the model's own sampled answers (make_own_fix.py "
                                                    "--samples format); without it the fix rows are code corruptions")
    ap.add_argument("--state-samples", default=None, help="4jobs G3: the model's long answers for state_processes.jsonl "
                                                          "rows (make_state_rows.py --from-samples)")
    ap.add_argument("--plan-lite", action="store_true", help="4jobs: plan lines as ids only (all 4jobs rows, and all but "
                                                             f"{T.PLAN_LITE_KEEP:.0%}".replace("%", "%%") + " of the base rows)")
    ap.add_argument("--oracle-summary", default=None, help="4jobs: score_split.py --oracle's summary.json (default "
                                                           f"{ORACLE_SUMMARY}); its advice moves G1 / G2")
    ap.add_argument("--no-g1", action="store_true", help="4jobs: the probe killed G1 (plan D): the wired job rows "
                                                         "are not trained (G1 share 0 in the mix file); G2-G4 stay")
    ap.add_argument("--round4", action="store_true", help="4jobs: the rows recipe 5one's shares assume (round 4): "
                    "wired rows with 1:1 twins, job 1 rows 0.3, depth 4 at 15%% (make_jobs_data "
                    "--wired-*), 35%% stop rows (make_state_rows --stop-share)")
    a = ap.parse_args(argv)
    if a.round4 and a.stage != STAGE4:
        ap.error("--round4 goes with --stage 4jobs")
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
    if a.stage == STAGE4:
        stage4(a, rpa, sft, work, src, cat, schema, base_ex, empty_ix, common, workers, ctx)
    elif (sft / PLAN_BACKUP / "stamp.json").exists():           # a 3jobs run reads the base files as rendered
        base_plan_lite(sft, False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
