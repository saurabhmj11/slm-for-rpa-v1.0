"""Scoring on more than one GPU (a Kaggle T4 x2): eval_pc.run_scoring's request list split over N worker processes,
one per GPU, merged back into exactly the answer file one process writes.

    OOA_GPUS=N        (or --gpus N on eval_pc.py / round3_suite.py score, selfcheck, run): N processes at most;
                      unset or 1: one process, as before (nothing here runs, no GPU is looked for);
                      auto / 0: every visible GPU.
    The GPUs used: CUDA_VISIBLE_DEVICES when it is set (its entries, in order), else nvidia-smi -L. Fewer than 2
    found (a PC with one GPU, a CPU machine, nvidia-smi missing): one process, as before (a note is printed).

How a sharded scoring runs (run_sharded):
  - the requests not answered yet (in the answer file) are dealt round-robin over the workers in the rows' order
    (deterministic: the same answered set gives the same shards), at most one worker per request;
  - worker k runs the same scorer command with CUDA_VISIBLE_DEVICES=<k-th GPU>, its share of the CPU threads
    (the larger of --threads and the CPU count, / N) and the same --minutes; it writes its answers to
    <out>.shards/answers_<k>.json as it goes, each time replacing the file in one step (eval_pc.save_answers), so a
    worker killed mid-write leaves its last whole file (its requests in <out>.shards/rows_<k>.json);
  - at the end (or when the parent stops: exception, Ctrl+C) every worker's answers are folded into <out> in the
    rows' order after the answers it already held: the file a single process writes when it answers the same
    requests (same keys, same order, json indent 1). The shard folder is then removed.
  - a worker that exits non-zero: the others run to their end, the answers are folded, and the caller raises
    eval_pc.ScoringStopped (never a finished score). Run again to continue.
Answers do not depend on N: every sampling seed is per request (the server's seeds, OOA_SEED_OFFSET), never per
process. Resume across N: a session cut mid-score leaves <out>.shards; the next scoring of <out> (any N, 1
included) folds those answers in first (fold), when the shard folder's signature (scorer mode, name, prompt format,
retries, model file name and size, the OOA_* switches that are not paths) is the same, else they are dropped."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

SHARD_SUFFIX = ".shards"
SIG_FILE = "sig.json"
_noted = set()


def _note(msg, log=print):
    if msg not in _noted:
        _noted.add(msg)
        log(msg)


def requested(gpus=None, environ=None):
    """The number of GPUs asked for: gpus (an int or text) else OOA_GPUS; 1 when unset or unreadable, 0 for all
    ("auto", "all", 0)."""
    env = os.environ if environ is None else environ
    v = gpus if gpus is not None else env.get("OOA_GPUS", "")
    v = str(v).strip().lower()
    if v in ("", "1"):
        return 1
    if v in ("auto", "all"):
        return 0
    try:
        n = int(v)
    except ValueError:
        _note(f"  note: OOA_GPUS={v!r} is not a number: one scoring process")
        return 1
    return max(0, n)


def nvidia_smi():
    """nvidia-smi -L's lines, or [] (no driver, no tool)."""
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    return r.stdout.splitlines() if r.returncode == 0 else []


def visible(environ=None, smi=nvidia_smi):
    """The GPUs a worker may be given, as CUDA_VISIBLE_DEVICES values: the entries of CUDA_VISIBLE_DEVICES when it
    is set (an empty value or one starting with -1 hides every GPU), else nvidia-smi -L's GPU indices."""
    env = os.environ if environ is None else environ
    cvd = env.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        out = []
        for x in cvd.split(","):
            x = x.strip()
            if not x or x.startswith("-"):           # CUDA stops at the first invalid entry
                break
            out.append(x)
        return out
    ids = []
    for line in smi() or []:
        m = re.match(r"\s*GPU\s+(\d+)\s*:", line)
        if m:
            ids.append(m.group(1))
    return ids


def plan(gpus=None, environ=None, smi=nvidia_smi, log=print):
    """The GPUs to shard over (a list of 2+ CUDA_VISIBLE_DEVICES values), or None: one process, as before. Nothing
    is looked for when one GPU is asked for (the PC's path stays exactly as it was)."""
    want = requested(gpus, environ)
    if want == 1:
        return None
    vis = visible(environ, smi)
    n = len(vis) if want <= 0 else min(want, len(vis))
    if n < 2:
        _note(f"  note: {want or 'all'} GPUs asked for, {len(vis)} found: one scoring process", log)
        return None
    return vis[:n]


def split_threads(threads, n, cpus=None):
    """Each worker's --threads: the larger of the total asked for (threads; 0: none) and the CPU count, shared over
    n workers, at least 1. The runners pass a small --threads (round3_run: max(2, --workers)) meant for ONE process;
    sharing only that would leave cores idle (Kaggle: 4 cores, --threads 2 -> 1 thread per worker)."""
    c = int(cpus if cpus is not None else (os.cpu_count() or 4))
    total = max(int(threads) if threads and int(threads) > 0 else 0, c)
    return max(1, total // max(1, n))


def todo_ids(rows, done):
    """Ids of rows without an answer, in the rows' order, each once."""
    seen, out = set(done), []
    for r in rows:
        rid = r[0]
        if rid not in seen:
            seen.add(rid)
            out.append(rid)
    return out


def shard(ids, n):
    """ids dealt round-robin over n shards (disjoint, together all ids, each in the rows' order)."""
    return [ids[k::n] for k in range(n)]


def shard_dir(out):
    out = Path(out)
    return out.with_name(out.name + SHARD_SUFFIX) if out.suffix != ".json" else out.with_suffix(SHARD_SUFFIX)


def signature(mode, name, fmt, retries, model_file=None, environ=None):
    """What a shard folder's answers belong to, the same on every machine (paths left out): the scorer mode
    (score / oracle-score), the scoring's name, prompt format, retries, the model file's name and size and the
    OOA_* switches whose values are not paths (OOA_GPUS aside)."""
    env = os.environ if environ is None else environ
    sw = {k: v for k, v in env.items()
          if k.startswith("OOA_") and k != "OOA_GPUS" and "/" not in v and "\\" not in v}
    mf = Path(model_file) if model_file else None
    model = [mf.name, mf.stat().st_size] if mf is not None and mf.exists() else None
    return {"mode": mode, "name": name, "format": fmt, "retries": int(retries), "model": model,
            "switches": dict(sorted(sw.items()))}


def _read(p, default):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_answers(out, done):
    """The answer file as eval_pc's scorer writes it (json, indent 1), replaced in one step."""
    out = Path(out)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(done, indent=1), encoding="utf-8")
    os.replace(tmp, out)


def merge(done, rows, shard_answers):
    """done (the answers the file held, in its order) + the shards' answers to the other rows, in the rows' order:
    what one process writes when it answers those rows. -> (merged dict, number added)."""
    got = {}
    for a in shard_answers:
        for k, v in (a or {}).items():
            got.setdefault(k, v)
    out, added = dict(done), 0
    for rid in todo_ids(rows, done):
        if rid in got:
            out[rid] = got[rid]
            added += 1
    return out, added


def fold(out, rows, sig, log=print):
    """Fold a shard folder left beside out (a sharded scoring, finished or cut) into out, then remove the folder.
    No shard folder: nothing is read or written (None). -> the answers in out after the fold."""
    sd = shard_dir(out)
    if not sd.is_dir():
        return None
    done = _read(out, {}) if Path(out).exists() else {}
    done = done if isinstance(done, dict) else {}
    if _read(sd / SIG_FILE, None) != sig:
        log(f"  {sd.name}: answers of another scoring (model, switches): not used")
        shutil.rmtree(sd, ignore_errors=True)
        return done
    answers, bad = [], []
    for f in sorted(sd.glob("answers_*.json")):
        a = _read(f, None)
        if not isinstance(a, dict):
            bad.append(f.name)
            a = {}
        answers.append(a)
    merged, added = merge(done, rows, answers)
    if added:
        write_answers(out, merged)
        log(f"  {Path(out).name}: {added} answer(s) of the GPU workers kept")
    if bad:                          # cut off mid-write (worker files are written atomically: should not happen)
        log(f"  {sd.name}: {', '.join(bad)} could not be read (a worker cut off while writing?): their requests are "
            "scored again")
    shutil.rmtree(sd, ignore_errors=True)
    return merged


def run_sharded(cmd_for, rows, out, devices, threads, sig, name, environ=None, popen=subprocess.Popen, log=print):
    """Score rows with one worker per device (see the module doc). cmd_for(rows_file, answers_file, threads, name)
    -> the worker's argv (the one-process command with those four changed). -> (answers in out, [(device, exit
    code)] of the workers that failed)."""
    env0 = dict(os.environ if environ is None else environ)
    done = _read(out, {}) if Path(out).exists() else {}
    done = done if isinstance(done, dict) else {}
    left = todo_ids(rows, done)
    n = min(len(devices), len(left))
    if n == 0:
        return done, []
    by_id = {}
    for r in rows:
        by_id.setdefault(r[0], r)
    sd = shard_dir(out)
    shutil.rmtree(sd, ignore_errors=True)
    sd.mkdir(parents=True)
    (sd / SIG_FILE).write_text(json.dumps(sig), encoding="utf-8")
    th = split_threads(threads, n)
    log(f"  {name}: {len(left)} request(s) over {n} GPUs ({', '.join(devices[:n])}), {th} CPU thread(s) each")
    procs = []
    try:
        for k, ids in enumerate(shard(left, n)):
            rf, af = sd / f"rows_{k}.json", sd / f"answers_{k}.json"
            rf.write_text(json.dumps([by_id[i] for i in ids]), encoding="utf-8")
            env = dict(env0, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES=str(devices[k]),
                       OOA_GPUS="1")
            procs.append((devices[k], popen(cmd_for(rf, af, th, f"{name} [gpu {devices[k]}]"), env=env)))
        codes = [(dev, p.wait()) for dev, p in procs]
    except BaseException:
        for _dev, p in procs:
            try:
                p.terminate()
            except Exception:                        # noqa: BLE001  (already gone)
                pass
        for _dev, p in procs:
            try:
                p.wait(timeout=60)
            except Exception:                        # noqa: BLE001
                pass
        fold(out, rows, sig, log)
        raise
    res = fold(out, rows, sig, log)
    failed = [(dev, c) for dev, c in codes if c != 0]
    for dev, c in failed:
        log(f"  {name}: the worker on GPU {dev} stopped (exit {c})")
    return (res if res is not None else done), failed
