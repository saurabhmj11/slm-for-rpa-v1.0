"""Round 4 on the laptop (kit "round4lap", launch/RUN_LAPTOP4.ps1): measure the serving fixes and the weight merges on
the laptop's own GPU, and the CPU speed, before any new training (notes/ROUND4_FIX_PLAN.md 4a, 5, 6, 7). Nothing is
trained or installed.

    python training/local/laptop_round4.py [--hours 10] [--stages check,ab,merge,cpu,pack] [--seeds 2]
                                           [--gpu | --cpu-only] [--limit N] [--redo STAGE] [--kaggle-work DIR]
                                           [--search DIR] [--threads 0] [--cpu-short 30] [--cpu-composed 30]
                                           [--work DIR] [--zip FILE]

Stages (each writes a stamp in WORK/stamps when it finished; running the same line again continues where it stopped,
answers already made are kept):
  check  GPU name and memory, free disk, the installed model and which of the round-3 models are on this PC: 2e2
         (step 18000), 3jobs (step 20000, installed), 3b (step 22300). Says exactly what is missing and how to get it
         (3b: kaggle_round3.py unpack of the Kaggle output round3_work into a side folder; --kaggle-work DIR does it)
         and carries on with what is there. Runs every time (it is quick).
  ab     the installed model on the 289 set (its 150 composed requests included), on the GPU, twice per seed: arm OLD
         (OOA_SPLIT_JOB_MODE=same, OOA_SPLIT_VARS=all, OOA_REPAIR_CLOSE=0: the serving before the fixes) and arm NEW
         (the defaults: fast, selective, 1). Steady (greedy, fixed seed), --seeds seeds (second seed offset 100000).
         Then round3_gate.py stage null --paired: paired_delta of per-request in-order recall and McNemar on right,
         NEW vs OLD, composed and all 289.
  merge  uniform and weighted weight averages (merge_weights.py) of the models found: 2e2+3jobs, 2e2+3jobs+3b,
         3jobs+3b, and 2e2/3jobs/3b at 0.25/0.5/0.25, each written as a new step (90001..) under WORK/merge (never
         the installed folder); each scored on the 289 set with the NEW arm and the same seeds, paired against the
         installed model's NEW arm. "keep" (plan 4a): 289 mean at least 108 and paired composed recall not below the
         installed model's. Never installs.
  cpu    the CPU speed gate: --cpu-short short + --cpu-composed composed requests (a warm-up request first, not
         counted), physical-core threads, the app's real time limits, configurations base / lookup / int8 /
         lookup+int8; reference: base, steady. Median / p90 seconds (short and composed) and quality; then
         round3_gate.py stage cpu per configuration (short median <= 3 s, p90 <= 8 s, paired recall not worse).
  pack   laptop4_results.zip: numbers, gate reports, small answer files, the log (no model weights; this PC's folder
         names replaced by <v7>), and a short plain summary (also printed).

Budget: --hours (all stages of this run together; default 10). A scoring that does not fit stops at the limit and
keeps its answers: exit 3, "run again to continue". --stages picks stages; --gpu stops when there is no GPU,
--cpu-only skips the GPU stages (ab, merge); --limit N scores N short + N composed requests only (a quick smoke run;
its stamps and answers are in local_run/round4lap_smoke). Exit 0 done, 3 stopped for the time budget, 1 a stage
failed, 2 wrong arguments.

Scoring is round3_suite.py's (score_set: eval_pc's scoring process, numbers_of, the suite stamp) and the gates are
round3_gate.py's; only own models and code-made eval sets are used."""
import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA_DEFAULT = TRAINING.parent
for _p in (str(TRAINING), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import round3_gate as G          # noqa: E402
import round3_suite as R         # noqa: E402

STAGES = ["check", "ab", "merge", "cpu", "pack"]
GPU_STAGES = ("ab", "merge")
WANT = {"2e2": 18000, "3jobs": 20000, "3b": 22300}
# the serving switches of the two arms (serving/ooa_server.py; round 4 fix plan 5.1, 5.2, 5.4)
ARMS = {"old": {"OOA_SPLIT_JOB_MODE": "same", "OOA_SPLIT_VARS": "all", "OOA_REPAIR_CLOSE": "0"},
        "new": {"OOA_SPLIT_JOB_MODE": "fast", "OOA_SPLIT_VARS": "selective", "OOA_REPAIR_CLOSE": "1"}}
SEED_OFFSETS = (0, 100000, 200000)           # seed k's OOA_SEED_OFFSET (round3_run's SEED2_OFFSET for the second)
# answer-changing switches a stage never takes from the shell (each stage sets what it needs)
CLEARED = ("OOA_INT8", "OOA_INT8_HEAD", "OOA_LOOKUP", "OOA_LOOKUP_K", "OOA_LOOKUP_INT8", "OOA_THREADS",
           "OOA_EVAL_MODE", "OOA_SELFCHECK", "OOA_SELFCHECK_PAIRS", "OOA_STEP_ONLY", "OOA_STEP_LOG", "OOA_GPUS",
           "OOA_CACHE_FILE", "OOA_SEED_OFFSET", "OOA_STEADY", "OOA_SUITE_REAL_LIMITS", "OOA_SPLIT_JOB_MODE",
           "OOA_SPLIT_VARS", "OOA_REPAIR_CLOSE")
# merges: (name, {model: weight}, step)
# 3jobs (the installed model) is listed first: the merged checkpoint takes its meta and action token registry
MERGES = [("m_2e2_3jobs", {"3jobs": 1, "2e2": 1}, 90001),
          ("m_2e2_3jobs_3b", {"3jobs": 1, "2e2": 1, "3b": 1}, 90002),
          ("m_3jobs_3b", {"3jobs": 1, "3b": 1}, 90003),
          ("w_3jobs_half", {"3jobs": 0.5, "2e2": 0.25, "3b": 0.25}, 90004)]
KEEP_289 = 108                               # plan 4a: a merge is kept only with 289 at least this (mean of the seeds)
# CPU configurations -> bench_speed's configuration (its switches), every one with physical-core threads
CPU_CONFIGS = {"base": "baseline", "lookup": "lookup", "int8": "int8", "lookup+int8": "all"}
WARMUP_ID = "warmup:0"
WARMUP_ROW = (WARMUP_ID, "warmup", {"prompt": "Read a CSV file into a table, then write the table to an Excel sheet",
                                    "must": []})
# seconds per request before this PC measured its own (round 3: about 25 s per composed request in ultra on a GPU;
# fast split jobs make far fewer calls)
EST = {"gpu/old/short": 2.5, "gpu/old/composed": 25.0, "gpu/new/short": 2.5, "gpu/new/composed": 8.0,
       "cpu/real/short": 6.0, "cpu/real/composed": 30.0, "cpu/steady/short": 8.0, "cpu/steady/composed": 60.0}
LOAD_MINUTES = 1.0                           # one scoring process: loading the model
SIDE = ("round3_from_kaggle", "v7")          # beside the v7 folder: where --kaggle-work unpacks the Kaggle state
BACKUP = "d8_backup_before_round3"
ZIP_NAME = "laptop4_results.zip"
SMALL = 5_000_000                            # files larger than this never go into the results zip


class BudgetStop(Exception):
    """The time budget ended: what was answered is kept; running again continues."""


class StageError(Exception):
    """A stage cannot go on (a scorer crashed, a file is missing)."""


# ------------------------------------------------------------------------------------------------------ helpers
def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p, d):
    R.write_json(p, d)


@contextlib.contextmanager
def env_set(changes):
    """os.environ with changes applied (None removes a key), restored afterwards."""
    old = {k: os.environ.get(k) for k in changes}
    try:
        for k, v in changes.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        R.restore_env(old)


def spread(items, n):
    """n items spread evenly over the list (all when n <= 0 or n >= len)."""
    items = list(items)
    if n <= 0 or n >= len(items):
        return items
    return [items[int((i + 0.5) * len(items) / n)] for i in range(n)]


def limit_rows(rows, n_short, n_comp):
    """n_short short rows (spread over the short sets in their order) + n_comp composed rows; <= 0: all of a kind."""
    short = [r for r in rows if r[1] != R.COMPOSED]
    comp = [r for r in rows if r[1] == R.COMPOSED]
    keep = {r[0] for r in spread(short, n_short)} | {r[0] for r in spread(comp, n_comp)}
    return [r for r in rows if r[0] in keep]


def rows_id(rows):
    return hashlib.sha1(json.dumps([r[0] for r in rows]).encode("utf-8")).hexdigest()[:12]


def arm_env(arm, seed_k):
    """The environment of one ab / merge scoring: the arm's serving switches, steady, the seed, split on."""
    env = {k: None for k in CLEARED}
    env.update(ARMS[arm], OOA_STEADY="1", OOA_SEED_OFFSET=str(SEED_OFFSETS[seed_k]), OOA_SPLIT="1", OOA_STEP="0")
    return env


def cpu_env(cfg, threads, lookup_k, steady):
    """The environment of one CPU scoring: bench_speed's switches of the configuration, physical-core threads, the
    NEW serving, no GPU, no answer cache, real limits (steady=False) or steady."""
    import bench_speed as B
    env = {k: None for k in CLEARED}
    env.update(B.config_env(CPU_CONFIGS[cfg], threads, lookup_k))
    env.update(ARMS["new"], OOA_THREADS=str(threads), OOA_STEADY="1" if steady else "0", OOA_SEED_OFFSET="0",
               OOA_SPLIT="1", OOA_STEP="0", OOA_CACHE_SIZE="0", CUDA_VISIBLE_DEVICES="-1")
    return env


def gpu_info():
    """{"cuda", "name", "memory_gb"} of GPU 0 (cuda False without one or without a CUDA PyTorch)."""
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return {"cuda": True, "name": p.name, "memory_gb": round(p.total_memory / 2 ** 30, 1),
                    "count": torch.cuda.device_count(), "torch": torch.__version__}
        return {"cuda": False, "torch": torch.__version__}
    except Exception as e:                     # no torch at all: the check says so
        return {"cuda": False, "error": str(e)[:200]}


def disk_free_gb(p):
    try:
        return round(shutil.disk_usage(str(p)).free / 2 ** 30, 1)
    except OSError:
        return None


def _model_steps(d):
    """[(file step, model file, meta dict)] of a folder (model_<N>.pt with meta_<N>.json)."""
    out = []
    d = Path(d)
    for f in sorted(d.glob("model_*.pt")) if d.is_dir() else []:
        m = re.match(r"model_(\d+)\.pt$", f.name)
        if m and (d / f"meta_{m.group(1)}.json").exists():
            out.append((int(m.group(1)), f, read_json(d / f"meta_{m.group(1)}.json", {}) or {}))
    return out


def _packs_under(top, depth=4):
    """Folders with a pack.json under top, at most depth levels down."""
    top = Path(top)
    if not top.is_dir():
        return []
    out, base = [], len(top.parts)
    for d, dirs, files in os.walk(top):
        if len(Path(d).parts) - base >= depth:
            dirs[:] = []
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", "chunks", "nanochat_base"))
        if "pack.json" in files:
            out.append(Path(d))
            dirs[:] = []
    return out


def model_places(rpa, extra=()):
    """Where models may be, in order: (source, model folder, sft folder or None, pack folder or None)."""
    rpa = Path(rpa)
    kit = rpa.parent
    places = [("installed", rpa / "nanochat_base" / "chatsft_checkpoints" / "d8", rpa / "sft", None)]
    b = kit.parent / BACKUP
    places.append(("backup", b, b / "sft", None))
    for d in sorted((rpa / "nanochat_base").glob("old_model_*"), key=lambda p: p.name, reverse=True):
        places.append(("old_model", d, d, None))
    roots = [rpa] + [Path(x) / "rpa model" if (Path(x) / "rpa model").is_dir() else Path(x) for x in extra]
    for root in roots:
        for p in _packs_under(root / "local_run" / "round3"):
            places.append(("pack", p / "nanochat_base" / "chatsft_checkpoints" / "d8", p / "sft", p))
    for x in extra:                  # kaggle_round3.py unpack puts the backup beside the side folder
        places.append(("backup", Path(x).parent / BACKUP, Path(x).parent / BACKUP / "sft", None))
        x = Path(x) / "rpa model" if (Path(x) / "rpa model").is_dir() else Path(x)
        places.append(("side", x / "nanochat_base" / "chatsft_checkpoints" / "d8", x / "sft", None))
    return places


def find_models(rpa, extra=()):
    """{real step: {"model" (file), "folder", "sft", "pack", "source"}}: the first place holding each step."""
    found = {}
    for source, folder, sft, pack in model_places(rpa, extra):
        for s, f, meta in _model_steps(folder):
            real = R.real_step(folder, s, meta)
            if real not in found:
                found[real] = {"model": str(f), "folder": str(folder), "file_step": s, "source": source,
                               "sft": str(sft) if sft and (Path(sft) / "catalog.jsonl").exists() else None,
                               "pack": str(pack) if pack else None}
    return found


def sft_of_installed(rpa):
    """The installed model's catalog folder: sft/ (catalog, examples, render report), else data/catalog."""
    rpa = Path(rpa)
    for d in (rpa / "sft", rpa / "data" / "catalog"):
        if (d / "catalog.jsonl").exists():
            return d
    return None


def scrub(text, roots):
    """This PC's folder names out of a text: each root (and its parents up to the user folder) as <v7> etc."""
    for name, root in roots:
        if not root:
            continue
        r = str(root)
        for v in {r, r.replace("\\", "/"), r.replace("\\", "\\\\"), r.replace("/", "\\"),
                  r.replace("/", "\\\\")}:
            if len(v) > 3:
                text = text.replace(v, name)
    return text


# ---------------------------------------------------------------------------------------------------- the run
class Run:
    def __init__(self, a):
        self.a = a
        self.rpa = Path(a.rpa).resolve()
        self.kit = self.rpa.parent
        # a smoke run (--limit) has its own folder: it never replaces a full run's stamps or answers
        self.work = Path(a.work).resolve() if a.work else \
            self.rpa / "local_run" / ("round4lap_smoke" if a.limit else "round4lap")
        self.work.mkdir(parents=True, exist_ok=True)
        self.stamps = self.work / "stamps"
        self.t0 = time.time()
        self.deadline = self.t0 + float(a.hours) * 3600
        self.logf = self.work / "laptop4_log.txt"
        self.models = {}
        self.gpu = {}
        self.extra = [Path(x) for x in (a.search or [])] + [self.kit.parent.joinpath(*SIDE)]
        self.timings = read_json(self.work / "timings.json", {}) or {}

    # ------------------------------------------------------------------ log, budget, stamps
    def log(self, msg=""):
        print(msg, flush=True)
        try:
            with open(self.logf, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
        except OSError:
            pass

    def minutes_left(self):
        return (self.deadline - time.time()) / 60

    def cfg(self, stage):
        """What a stage's stamp belongs to: a stamp for other settings does not count as done."""
        a = self.a
        d8 = self.rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
        inst = _model_steps(d8)
        model = R.file_id(inst[-1][1]) if inst else None            # another installed model: not done any more
        if stage == "ab":
            return {"seeds": a.seeds, "limit": a.limit, "installed": model}
        if stage == "merge":                                        # a model that turned up later: merge again
            return {"seeds": a.seeds, "limit": a.limit, "installed": model,
                    "models": [k for k, s in WANT.items() if s in self.models]}
        if stage == "cpu":
            return {"short": a.cpu_short, "composed": a.cpu_composed, "threads": a.threads, "lookup_k": a.lookup_k,
                    "configs": a.cpu_configs, "limit": a.limit, "installed": model}
        return {}

    def done(self, stage):
        st = read_json(self.stamps / f"{stage}.json")
        return st if isinstance(st, dict) and st.get("cfg") == self.cfg(stage) else None

    def mark(self, stage, summary):
        write_json(self.stamps / f"{stage}.json", {"stage": stage, "cfg": self.cfg(stage),
                                                   "time": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": summary})

    def redo(self, stage):
        (self.stamps / f"{stage}.json").unlink(missing_ok=True)
        d = self.work / stage
        if stage in ("ab", "merge", "cpu") and d.exists():
            shutil.rmtree(d, ignore_errors=True)
        self.log(f"redo {stage}: its stamp{' and answers' if stage != 'check' else ''} removed")

    # ------------------------------------------------------------------ rows and estimates
    def rows289(self):
        rows = R.suite_rows(self.rpa, None)[0]
        if not rows:
            raise StageError(f"no eval sets in {self.rpa / 'eval'}")
        return limit_rows(rows, self.a.limit, self.a.limit) if self.a.limit else rows

    def cpu_rows(self):
        rows = R.suite_rows(self.rpa, None)[0]
        ns, nc = self.a.cpu_short, self.a.cpu_composed
        if self.a.limit:
            ns, nc = min(ns, self.a.limit), min(nc, self.a.limit)
        return [WARMUP_ROW] + limit_rows(rows, ns, nc)

    def est_minutes(self, kind, rows):
        """Estimated minutes of one scoring of rows (kind: "gpu/old", "gpu/new", "cpu/real", "cpu/steady")."""
        secs = 0.0
        for _rid, label, _row in rows:
            k = f"{kind}/{'composed' if label == R.COMPOSED else 'short'}"
            got = self.timings.get(k)
            secs += float(got) if isinstance(got, (int, float)) else EST[k]
        return LOAD_MINUTES + secs / 60

    def note_timing(self, kind, res, ids):
        for part in ("short", "composed"):
            s = [float(res[i]["seconds"]) for i in ids if i in res and R._isnum(res[i].get("seconds"))
                 and (res[i].get("set") == R.COMPOSED) == (part == "composed")]
            if s:
                self.timings[f"{kind}/{part}"] = round(sum(s) / len(s), 2)
        write_json(self.work / "timings.json", self.timings)

    # ------------------------------------------------------------------ packs and scoring
    def pack_of(self, name, model_dir, sft=None):
        """A scoring pack of a model folder (round3_suite.make_pack; the same model again: nothing copied)."""
        out = self.work / "packs" / name
        sft = sft or sft_of_installed(self.rpa)
        if sft is None:
            raise StageError("no catalog: neither sft/catalog.jsonl nor data/catalog/catalog.jsonl in the v7 folder")
        R.make_pack(self.rpa, model_dir, out, sft_from=str(sft))
        return out

    def installed_pack(self):
        d8 = self.rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
        if not _model_steps(d8):
            raise StageError(f"no installed model (model_*.pt with meta_*.json) in {d8}")
        return self.pack_of("installed", d8)

    def score(self, label, pack, rows, out, env, kind, threads=0, real=False, minutes=None):
        """Score rows with a pack in out (resumable; answers of other code, switches or rows are never mixed in:
        round3_suite's suite stamp plus the rows). -> (answers, numbers). Raises BudgetStop when the time ran out
        before every row was answered, StageError when the scorer crashed."""
        out = Path(out)
        ids = [r[0] for r in rows if r[0] != WARMUP_ID]
        with env_set(env):
            key = R.suite_key(self.rpa, pack) + ["rows " + rows_id(rows), "laptop4 " + kind]
        if real:                         # the machine's speed changes real-limit answers
            key += ["real limits", f"threads {threads}", "device cpu"]
        if read_json(out / "stamp.json") != key:
            if out.exists():
                self.log(f"   {label}: answers of other code / switches / requests there: scoring again")
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            write_json(out / "stamp.json", key)
        nums = read_json(out / "numbers.json")
        if isinstance(nums, dict):
            return read_json(out / "answers.json", {}), nums
        left = self.minutes_left() if minutes is None else minutes
        need = self.est_minutes(kind, rows)
        if left < 3:
            raise BudgetStop(f"no time left for {label} (about {need:.0f} min)")
        self.log(f"-- {label}: {len(ids)} requests (estimate {need:.0f} min, {left:.0f} min left)")
        R._paths(self.rpa)
        import eval_pc as E
        try:
            with env_set(env):
                res, ok = R.score_set(E, self.rpa, label, pack, rows, out / "answers.json", left, 2, threads, {})
        except SystemExit as e:          # eval_pc.ScoringStopped: the scorer crashed (its answers are kept)
            raise StageError(f"{label}: {e}")
        if not ok:
            raise BudgetStop(f"{label}: the time limit came first ({len(res)} of {len(rows)} answered, kept)")
        self.note_timing(kind, res, ids)
        nums = R.numbers_of(R.with_needed(res, rows), ids)
        comp = sorted(float(res[i]["seconds"]) for i in ids if res[i].get("set") == R.COMPOSED
                      and R._isnum(res[i].get("seconds")))
        if comp:
            nums["composed_median_seconds"] = round(comp[(len(comp) - 1) // 2], 1)
            nums["composed_p90_seconds"] = round(comp[min(len(comp) - 1, int(0.9 * len(comp)))], 1)
        nums.update(R.short_latency(res, ids))
        nums["composed_recall_mean"] = _mean([res[i].get("recall") for i in ids if res[i].get("set") == R.COMPOSED])
        nums["label"], nums["requests"] = label, len(ids)
        if real:
            nums["real_limits"], nums["threads"] = True, threads
        write_json(out / "answers_counted.json", {i: res[i] for i in ids if i in res})
        write_json(out / "numbers.json", nums)
        self.log(f"   {label}: {nums.get('s289')}/{nums.get('n')} right, composed {nums.get('composed_split')}/"
                 f"{nums.get('composed_n')}, median {nums.get('median_seconds')} s")
        return res, nums

    # ------------------------------------------------------------------ stages
    def stage_check(self):
        a = self.a
        self.log("\n=== check ===")
        self.gpu = gpu_info()
        self.models = find_models(self.rpa, self.extra)
        if WANT["3b"] not in self.models and a.kaggle_work:
            self.unpack(a.kaggle_work)
            self.models = find_models(self.rpa, self.extra)
        d8 = self.rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
        inst = _model_steps(d8)
        inst_step = R.real_step(d8, inst[-1][0], inst[-1][2]) if inst else None
        rep = {"gpu": self.gpu, "disk_free_gb": disk_free_gb(self.rpa), "installed_step": inst_step,
               "models": {name: ({"step": s, "source": self.models[s]["source"]} if s in self.models else None)
                          for name, s in WANT.items()},
               "catalog": bool(sft_of_installed(self.rpa)), "missing": [], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        g = self.gpu
        self.log("GPU: " + (f"{g['name']}, {g['memory_gb']} GB" if g.get("cuda") else
                            "none found (CUDA PyTorch and an NVIDIA GPU are needed for ab and merge)"))
        if g.get("cuda") and g.get("memory_gb", 0) < 5.5:
            self.log("note: under 6 GB of GPU memory; if scoring runs out of memory, use --cpu-only")
        self.log(f"free disk: {rep['disk_free_gb']} GB; installed model: step {inst_step}")
        size = os.path.getsize(inst[-1][1]) / 2 ** 30 if inst else 0.3
        need = round(size * (2 + 2 * len(MERGES)) + 1, 1)
        if rep["disk_free_gb"] is not None and rep["disk_free_gb"] < need:
            rep["missing"].append(f"free disk: about {need} GB is needed for the packs and merges")
        for name, s in WANT.items():
            m = self.models.get(s)
            self.log(f"  {name:6s} step {s}: " + (f"found ({m['source']})" if m else "NOT on this PC"))
        if inst_step is None:
            rep["missing"].append("no installed model in nanochat_base/chatsft_checkpoints/d8: nothing can be scored")
        if WANT["2e2"] not in self.models:
            rep["missing"].append(f"2e2 (step {WANT['2e2']}): not in {BACKUP}, nanochat_base/old_model_* or "
                                  "local_run/round3/probe/pack_before. Merges with 2e2 are skipped.")
        if WANT["3b"] not in self.models:
            side = self.kit.parent.joinpath(*SIDE)
            rep["missing"].append(
                f"3b (step {WANT['3b']}): it is only in the Kaggle notebook's output round3_work. Download that folder, "
                f"then run this kit again with -KaggleWork \"<the downloaded round3_work folder>\" (it unpacks into "
                f"{'/'.join(SIDE)} beside the v7 folder, never over it), or by hand: .venv\\Scripts\\python.exe "
                f"training\\local\\kaggle_round3.py unpack --work <round3_work> --kit \"{side}\" (make the folder "
                f"\"{side / 'rpa model'}\" first). Merges with 3b are skipped until then.")
        if not rep["catalog"]:
            rep["missing"].append("no catalog (sft/catalog.jsonl or data/catalog/catalog.jsonl)")
        if not g.get("cuda"):
            rep["missing"].append("no CUDA GPU: ab and merge need one (setup: SETUP_PC.ps1 -Gpu installs the GPU "
                                  "PyTorch); the cpu stage still runs")
        for m in rep["missing"]:
            self.log("MISSING: " + m)
        rep["plan_minutes"] = self.plan()
        write_json(self.work / "check.json", rep)
        self.mark("check", {"installed_step": inst_step, "missing": len(rep["missing"])})
        return rep

    def plan(self):
        """Estimated minutes per stage (printed; the budget is checked again before every scoring)."""
        rows = self.rows289() if (self.rpa / "eval").is_dir() else []
        n = self.a.seeds
        ab = n * (self.est_minutes("gpu/old", rows) + self.est_minutes("gpu/new", rows))
        cands = [m for m in MERGES if all(WANT[k] in self.models for k in m[1])]
        merge = n * len(cands) * self.est_minutes("gpu/new", rows)
        crows = self.cpu_rows() if rows else []
        cpu = self.est_minutes("cpu/steady", crows) + len(self.a.cpu_configs) * self.est_minutes("cpu/real", crows)
        out = {"ab": round(ab), "merge": round(merge), "cpu": round(cpu)}
        self.log(f"estimate: ab about {out['ab']} min ({n} seed(s) x OLD + NEW), merge about {out['merge']} min "
                 f"({len(cands)} merge(s) x {n} seed(s)), cpu about {out['cpu']} min; budget {self.a.hours:g} h")
        return out

    def unpack(self, work):
        """The Kaggle state (round3_work) into a side folder beside the v7 folder (never over it)."""
        side = self.kit.parent.joinpath(*SIDE)
        (side / "rpa model").mkdir(parents=True, exist_ok=True)
        self.log(f"unpacking the Kaggle output into {side} (the v7 folder is not touched)")
        import kaggle_round3 as K
        try:
            rc = K.main(["unpack", "--work", str(work), "--kit", str(side)])
        except (Exception, SystemExit) as e:       # a broken download never stops the other stages
            self.log(f"unpack failed: {e}")
            rc = 1
        if rc:
            self.log(f"unpack stopped (exit {rc}): is {work} the downloaded round3_work (with work_state.json)?")

    def gpu_ok(self, stage):
        if self.a.cpu_only:
            self.log(f"{stage}: skipped (--cpu-only)")
            return False
        if not (self.gpu or {}).get("cuda"):
            self.gpu = gpu_info()
        if not self.gpu.get("cuda"):
            if self.a.gpu:
                raise StageError(f"{stage} needs an NVIDIA GPU with the CUDA PyTorch (--gpu given)")
            self.log(f"{stage}: skipped (no CUDA GPU)")
            return False
        return True

    def stage_ab(self):
        self.log("\n=== ab: the installed model, serving OLD vs NEW, on the GPU ===")
        if not self.gpu_ok("ab"):
            return {"skipped": "no GPU"}
        pack, rows = self.installed_pack(), self.rows289()
        for k in range(self.a.seeds):
            if k > 0:
                need = self.est_minutes("gpu/old", rows) + self.est_minutes("gpu/new", rows)
                if self.minutes_left() < need:
                    self.ab_report(k)
                    raise BudgetStop(f"seed {k + 1} (about {need:.0f} min) does not fit the budget; run again to add "
                                     f"it, or --seeds {k} to finish with {k}")
            for arm in ("old", "new"):
                self.score(f"ab {arm} seed {k + 1}", pack, rows, self.work / "ab" / f"{arm}_s{k + 1}",
                           arm_env(arm, k), f"gpu/{arm}")
            rep = self.ab_report(k + 1)
        return {"lever": rep.get("lever"), "seeds": self.a.seeds}

    def gate_paired(self, name, new_dirs, ref_dirs, out):
        """round3_gate.py stage null --paired --runs on the numbers and answers of the folders. -> its report."""
        argv = ["null", "--rpa", str(self.rpa), "--runs", "--paired", "--new"] + \
            [str(d / "numbers.json") for d in new_dirs] + ["--ref"] + [str(d / "numbers.json") for d in ref_dirs] + \
            ["--new-answers"] + [str(d / "answers_counted.json") for d in new_dirs] + \
            ["--ref-answers"] + [str(d / "answers_counted.json") for d in ref_dirs] + ["--out", str(out)]
        G.stage_main(argv)
        return read_json(out, {}) or {}

    def ab_report(self, seeds):
        d = self.work / "ab"
        new = [d / f"new_s{k + 1}" for k in range(seeds)]
        old = [d / f"old_s{k + 1}" for k in range(seeds)]
        g = self.gate_paired("ab", new, old, d / "gate_ab.json")
        rep = {"seeds": seeds, "lever": g.get("lever"), "why": g.get("why"),
               "meaning": {"go": "NEW serving is better: keep the new defaults",
                           "kill": "NEW serving does not help composed requests (upper bound below +0.01)",
                           "null": "no clear difference between NEW and OLD"}.get(g.get("lever"), "read the numbers"),
               "numbers": {f"{arm}_s{k + 1}": read_json(d / f"{arm}_s{k + 1}" / "numbers.json")
                           for arm in ("old", "new") for k in range(seeds)},
               "paired": g.get("paired")}
        write_json(d / "ab_report.json", rep)
        self.log(f"ab ({seeds} seed(s)): {rep['lever']}: {rep['meaning']}")
        return rep

    def stage_merge(self):
        self.log("\n=== merge: weight averages of own checkpoints, scored with the NEW serving ===")
        if not self.gpu_ok("merge"):
            return {"skipped": "no GPU"}
        import merge_weights as M
        if not self.models:
            self.models = find_models(self.rpa, self.extra)
        pack, rows = self.installed_pack(), self.rows289()
        cands = []
        for name, ws, step in MERGES:
            miss = [k for k in ws if WANT[k] not in self.models]
            if miss:
                self.log(f"  {name}: skipped ({', '.join(miss)} not on this PC)")
                continue
            out = self.work / "merge" / name
            models = [(self.models[WANT[k]]["model"], w) for k, w in ws.items()]
            try:
                try:
                    M.merge(models, out / "d8", step, name, self.rpa, log=self.log)
                except M.MergeRefused:
                    if not (out / "d8").is_dir():
                        raise
                    # this run's own earlier output (another installed model, or cut off mid-write): made again
                    self.log(f"  {name}: the earlier merge in the work folder is out of date: merging again")
                    shutil.rmtree(out / "d8")
                    M.merge(models, out / "d8", step, name, self.rpa, log=self.log)
            except M.MergeRefused as e:
                self.log(f"  {name}: REFUSED: {e}")
                write_json(out / "refused.json", {"why": str(e)})
                continue
            cands.append((name, self.pack_of(f"merge_{name}", out / "d8"), ws, step))
        if not cands:
            self.log("merge: no candidate (the models it needs are missing, see check)")
            write_json(self.work / "merge" / "merge_report.json", {"candidates": {}, "why": "no candidate"})
            return {"candidates": 0}
        for k in range(self.a.seeds):
            self.score(f"installed new seed {k + 1}", self.installed_pack(), rows,
                       self.work / "ab" / f"new_s{k + 1}", arm_env("new", k), "gpu/new")
            for name, cpack, _ws, _step in cands:
                self.score(f"merge {name} seed {k + 1}", cpack, rows, self.work / "merge" / name / f"new_s{k + 1}",
                           arm_env("new", k), "gpu/new")
            rep = self.merge_report(cands, k + 1)
        return {"candidates": len(cands), "best": rep.get("best")}

    def merge_report(self, cands, seeds):
        ref = [self.work / "ab" / f"new_s{k + 1}" for k in range(seeds)]
        out = {"seeds": seeds, "keep_rule": f"289 mean >= {KEEP_289} and paired composed recall mean >= 0 vs the "
                                             "installed model (NEW serving both)", "candidates": {}}
        best = None
        for name, _p, ws, step in cands:
            d = self.work / "merge" / name
            new = [d / f"new_s{k + 1}" for k in range(seeds)]
            g = self.gate_paired(name, new, ref, d / "gate_vs_installed.json")
            n = [read_json(x / "numbers.json", {}) or {} for x in new]
            s289 = _mean([x.get("s289") for x in n])
            comp = _mean([x.get("composed_split") for x in n])
            pc = ((g.get("paired") or {}).get("composed") or {}).get("recall") or {}
            keep = bool(s289 is not None and s289 >= KEEP_289 and pc.get("mean") is not None and pc["mean"] >= 0)
            if self.a.limit:
                keep = None              # a smoke run is never judged
            out["candidates"][name] = {"weights": ws, "step": step, "s289_mean": s289, "composed_right_mean": comp,
                                       "paired_composed_recall": pc,
                                       "paired_289_recall": ((g.get("paired") or {}).get("all") or {}).get("recall"),
                                       "lever_vs_installed": g.get("lever"), "keep": keep}
            if keep and (best is None or pc["mean"] > out["candidates"][best]["paired_composed_recall"]["mean"]):
                best = name
            self.log(f"  {name}: 289 {s289}, composed {comp}, paired composed recall "
                     f"{pc.get('mean')} [{pc.get('lo')}, {pc.get('hi')}] -> {'keep' if keep else 'no'}")
        out["best"] = best
        out["installed"] = {"s289_mean": _mean([(read_json(x / "numbers.json", {}) or {}).get("s289") for x in ref])}
        out["note"] = "Nothing installed. The best kept merge seeds the 4one SFT (plan 4b)."
        write_json(self.work / "merge" / "merge_report.json", out)
        return out

    def stage_cpu(self):
        a = self.a
        self.log("\n=== cpu: speed with real time limits (no GPU) ===")
        import bench_speed as B
        threads = a.threads or B.physical_cores()
        pack, rows = self.installed_pack(), self.cpu_rows()
        d = self.work / "cpu"
        ref = d / "steady_base"
        self.score("cpu steady base (reference)", pack, rows, ref, cpu_env("base", threads, a.lookup_k, True),
                   "cpu/steady", threads)
        out = {"threads": threads, "configs": {}}
        for cfg in a.cpu_configs:
            run = d / f"real_{cfg.replace('+', '_')}"
            _res, nums = self.score(f"cpu {cfg} (real limits)", pack, rows, run,
                                    cpu_env(cfg, threads, a.lookup_k, False), "cpu/real", threads, real=True)
            G.stage_main(["cpu", "--rpa", str(self.rpa), "--new", str(run / "numbers.json"), "--ref",
                          str(ref / "numbers.json"), "--new-answers", str(run / "answers_counted.json"),
                          "--ref-answers", str(ref / "answers_counted.json"), "--out", str(run / "gate_cpu.json")])
            g = read_json(run / "gate_cpu.json", {}) or {}
            out["configs"][cfg] = {k: nums.get(k) for k in ("short_median_seconds", "short_p90_seconds",
                                                            "composed_median_seconds", "composed_p90_seconds",
                                                            "s289", "n", "composed_split", "composed_n")}
            out["configs"][cfg]["gate"] = g.get("lever")
            out["configs"][cfg]["paired_recall_vs_steady"] = (((g.get("paired") or {}).get("all") or {})
                                                              .get("recall"))
            write_json(d / "cpu_report.json", out)
        passing = [c for c, v in out["configs"].items() if v.get("gate") == "pass"]
        out["best"] = min(passing, key=lambda c: out["configs"][c]["short_median_seconds"] or 1e9) if passing else None
        write_json(d / "cpu_report.json", out)
        return {"best": out["best"], "threads": threads}

    def stage_pack(self):
        self.log("\n=== pack ===")
        text = self.summary()
        (self.work / "summary.txt").write_text(text + "\n", encoding="utf-8")
        z = Path(self.a.zip).resolve() if self.a.zip else self.work / ZIP_NAME
        roots = [("<v7>", self.kit), ("<v7-parent>", self.kit.parent)]
        roots += [("<other>", Path(x).resolve()) for x in (self.a.search or []) + [self.a.kaggle_work] if x]
        roots += [("<home>", Path.home())]
        n = 0
        z.parent.mkdir(parents=True, exist_ok=True)
        tmp = z.with_name(z.name + ".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(self.work.rglob("*")):
                rel = p.relative_to(self.work)
                if not p.is_file() or not pack_wanted(rel, p):
                    continue
                try:
                    body = scrub(p.read_text(encoding="utf-8"), roots)
                except (UnicodeDecodeError, OSError):
                    continue
                zf.writestr("laptop4_results/" + rel.as_posix(), body)
                n += 1
        os.replace(tmp, z)
        self.log(f"{z.name}: {n} files, {z.stat().st_size / 1e6:.2f} MB")
        print("\n" + text, flush=True)
        return {"zip": z.name, "files": n}

    def summary(self):
        """The short plain summary of what the stages found."""
        L = ["Round 4 laptop results", "======================"]
        ck = read_json(self.work / "check.json", {}) or {}
        g = ck.get("gpu") or {}
        L.append(f"GPU: {g.get('name') or 'none'}{' (' + str(g.get('memory_gb')) + ' GB)' if g.get('cuda') else ''}; "
                 f"installed model step {ck.get('installed_step')}; models found: "
                 + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in (ck.get("models") or {}).items()))
        for m in ck.get("missing") or []:
            L.append("  missing: " + m)
        ab = read_json(self.work / "ab" / "ab_report.json")
        if ab:
            nn = ab.get("numbers") or {}

            def pair(arm):
                v = [nn.get(f"{arm}_s{k + 1}") or {} for k in range(ab.get("seeds") or 0)]
                return (_mean([x.get("s289") for x in v]), _mean([x.get("composed_split") for x in v]),
                        _mean([x.get("composed_median_seconds") for x in v]))
            o, w = pair("old"), pair("new")
            pc = (((ab.get("paired") or {}).get("composed") or {}).get("recall") or {})
            L.append(f"\nServing OLD vs NEW ({ab.get('seeds')} seed(s), installed model, GPU):")
            L.append(f"  289 right: OLD {o[0]}  NEW {w[0]};  composed right: OLD {o[1]}  NEW {w[1]};  composed median "
                     f"seconds: OLD {o[2]}  NEW {w[2]}")
            L.append(f"  paired composed in-order recall NEW-OLD: {_fmt_ci(pc)}")
            L.append(f"  verdict: {ab.get('lever')} ({ab.get('meaning')})")
        mr = read_json(self.work / "merge" / "merge_report.json")
        if mr and mr.get("candidates"):
            L.append(f"\nMerges (NEW serving, vs installed 289 {((mr.get('installed') or {}).get('s289_mean'))}):")
            for name, c in mr["candidates"].items():
                L.append(f"  {name}: 289 {c.get('s289_mean')}, composed {c.get('composed_right_mean')}, paired "
                         f"composed recall {_fmt_ci(c.get('paired_composed_recall') or {})} -> "
                         f"{'KEEP' if c.get('keep') else ('not judged (smoke run)' if c.get('keep') is None else 'no')}")
            L.append(f"  best merge: {mr.get('best') or 'none kept'} (nothing installed)")
        elif mr:
            L.append("\nMerges: none could be made (see missing models above)")
        cr = read_json(self.work / "cpu" / "cpu_report.json")
        if cr:
            L.append(f"\nCPU speed ({cr.get('threads')} threads, real limits; gate: short median <= 3 s, p90 <= 8 s):")
            for cfg, c in (cr.get("configs") or {}).items():
                L.append(f"  {cfg:12s} short median {c.get('short_median_seconds')} s, p90 {c.get('short_p90_seconds')}"
                         f" s; composed median {c.get('composed_median_seconds')} s; right {c.get('s289')}/{c.get('n')}"
                         f"; gate {c.get('gate')}")
            L.append(f"  fastest passing: {cr.get('best') or 'none'}")
        return "\n".join(L)

    # ------------------------------------------------------------------ main loop
    def run(self, stages):
        rc = 0
        self.log(f"laptop round 4: stages {', '.join(stages)}; budget {self.a.hours:g} h; seeds {self.a.seeds}"
                 + (f"; SMOKE --limit {self.a.limit}" if self.a.limit else ""))
        for s in stages:
            if s != "check" and s != "pack" and self.done(s):
                self.log(f"\n=== {s}: done already (stamp) ===")
                continue
            try:
                summ = getattr(self, f"stage_{s}")()
                if s not in ("check", "pack") and not (isinstance(summ, dict) and summ.get("skipped")):
                    self.mark(s, summ)
            except BudgetStop as e:
                self.log(f"\nSTOPPED for the time budget: {e}. Run the same command again to continue.")
                rc = 3
                break
            except StageError as e:
                self.log(f"\nSTAGE {s} FAILED: {e}")
                rc = 1
                break
            except (Exception, SystemExit) as e:    # anything else is logged too, and the results still packed
                self.log(f"\nSTAGE {s} FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
                rc = 1
                break
        if "pack" in stages and rc != 0:     # a stopped run still packs what it has
            try:
                self.stage_pack()
            except Exception as e:           # never hide the stop's exit code behind a packing error
                self.log(f"packing failed: {e}")
        return rc


def pack_wanted(rel, p):
    """Whether a work file goes into the results zip: small text results, never weights, packs or catalogs."""
    parts = rel.parts
    if parts and parts[0] == "packs":
        return False
    if "pack" in parts or "d8" in parts and not p.name.endswith(".json"):
        return False
    if p.suffix not in (".json", ".jsonl", ".txt") or p.name.endswith(".tmp"):
        return False
    if p.name in ("catalog.jsonl", "examples.jsonl") or p.name.endswith(".rows.json"):
        return False
    try:
        return p.stat().st_size <= SMALL
    except OSError:
        return False


def _mean(vals):
    v = [float(x) for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return round(sum(v) / len(v), 3) if v else None


def _fmt_ci(d):
    if not d or d.get("mean") is None:
        return "n/a"
    return f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] over {d.get('n')} requests"


def build_parser():
    ap = argparse.ArgumentParser(prog="laptop_round4.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA_DEFAULT), help="the 'rpa model' folder")
    ap.add_argument("--work", default="", help="results and stamps (default: rpa model/local_run/round4lap)")
    ap.add_argument("--zip", default="", help=f"the results zip (default: WORK/{ZIP_NAME})")
    ap.add_argument("--hours", type=float, default=10.0, help="time budget of this run, all stages")
    ap.add_argument("--stages", default=",".join(STAGES), help="comma list of " + ", ".join(STAGES))
    ap.add_argument("--redo", action="append", default=[], help="a stage to do again (its stamp and answers removed)")
    ap.add_argument("--seeds", type=int, default=2, help="steady seeds per arm / merge (1-3)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--gpu", action="store_true", help="stop when there is no CUDA GPU (default: GPU stages skipped)")
    g.add_argument("--cpu-only", action="store_true", help="skip the GPU stages (ab, merge)")
    ap.add_argument("--limit", type=int, default=0, help="smoke run: N short + N composed requests only")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0: physical cores)")
    ap.add_argument("--lookup-k", type=int, default=8)
    ap.add_argument("--cpu-short", type=int, default=30)
    ap.add_argument("--cpu-composed", type=int, default=30)
    ap.add_argument("--cpu-configs", default=",".join(CPU_CONFIGS), help="comma list of " + ", ".join(CPU_CONFIGS))
    ap.add_argument("--kaggle-work", default="", help="a downloaded round3_work folder: unpacked beside the v7 folder "
                                                      "when the 3b model is missing")
    ap.add_argument("--search", action="append", default=[], help="another folder with models (a v7 copy)")
    return ap


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace", line_buffering=True)
    except Exception:
        pass
    ap = build_parser()
    a = ap.parse_args(sys.argv[1:] if argv is None else list(argv))
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = [s for s in stages + a.redo if s not in STAGES]
    if bad:
        ap.error(f"unknown stage(s) {', '.join(bad)}: use {', '.join(STAGES)}")
    a.cpu_configs = [c.strip() for c in a.cpu_configs.split(",") if c.strip()]
    if [c for c in a.cpu_configs if c not in CPU_CONFIGS] or not a.cpu_configs:
        ap.error(f"--cpu-configs: from {', '.join(CPU_CONFIGS)}")
    if not 1 <= a.seeds <= len(SEED_OFFSETS):
        ap.error(f"--seeds 1 to {len(SEED_OFFSETS)}")
    if a.hours <= 0 or a.limit < 0:
        ap.error("--hours above 0, --limit 0 or more")
    stages = [s for s in STAGES if s in stages]
    if "check" not in stages:             # the other stages read what check found
        stages.insert(0, "check")
    # the app's own switches, as the other laptop kits set them (RUN_SPEED.ps1, RUN_ROUND3.ps1)
    for k in ("OOA_REFINE", "OOA_HINTS", "OOA_GRAPH"):
        os.environ.setdefault(k, "1")
    os.environ.setdefault("PYTHONUTF8", "1")
    run = Run(a)
    for s in a.redo:
        run.redo(s)
    return run.run(stages)


if __name__ == "__main__":
    sys.exit(main())
