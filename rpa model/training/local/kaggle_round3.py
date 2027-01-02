"""Round 3 on Kaggle (free GPU notebooks): the helper behind launch/round3_kaggle.ipynb. The notebook's four cells call
cell_check, cell_restore, cell_run and cell_save; the real work is round3_run.py (the Python twin of RUN_ROUND3.ps1),
with the same stamps and folder layout as the PC, so a run can move between the PC and Kaggle.

What is where on Kaggle
  /kaggle/input/<dataset>/            the kit the PC made (launch/PACK_FOR_KAGGLE.ps1 -> pack_for_kaggle.py): a folder
                                      with kaggle_kit.json (or one zip holding it), read-only
  /kaggle/input/<notebook>/round3_work   an earlier session's saved state (this notebook's output added as input)
  /kaggle/working/v7                  the v7 folder (holds "rpa model"), copied from the kit: the run's --root
  /kaggle/working/round3_results      the run's results folder (beside v7, as on the PC)
  /kaggle/working/round3_work         what the next session needs, written by cell_save (the notebook's Output)

Saving: every file under v7, round3_results, d8_backup_before_round3 and my_requests.jsonl that is not the kit's own
file as uploaded (new, or changed: other size or time) goes into a few tar files round3_work/part_*.r3tar (each file
deleted once its tar is complete: the Output keeps few files, and the disk never holds much twice), kit files that
are gone are listed as deleted, then those folders are removed, so the Output holds only the state (and the zips) and
stays under the budget. The next session copies the kit again and lays round3_work over it. Kaggle keeps no file
times, so both the kit and round3_work carry every file's size and time, set again on restore: the stamps of the
data steps and the score caches compare sizes and times (file_sig), and a lost time would redo hours of work.

Time: a session ends at 12 h, or earlier when the week's GPU quota runs out (cell 1's GPU_HOURS_LEFT); the run gets
that time minus the save's half hour, and the run cell stops it at the end of it even if a step overruns.

Two GPUs (GPU T4 x2): cell 1 tries a small computation on each GPU and records how many work (at most 2); the run
cell passes that as round3_run.py --gpus (training and scoring then use both; round3_run checks again, and its steps
fall back to one GPU by themselves). The hard stop ends the run's process group and then every process still
running in the v7 folder (stray_processes: the GPUs' training processes and the scoring workers included).

    python kaggle_round3.py check [--quota Q] | restore | run [--hours H] [--quota Q] [--extra "..."] | save | status
    python kaggle_round3.py unpack --work round3_work --kit V7     (on the PC: a Kaggle state over the v7 folder)
Test overrides: KAGGLE_INPUT_DIR, KAGGLE_WORKING_DIR (the /kaggle paths), OOA_KAGGLE_SESSION_HOURS."""
import argparse
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

MARKER = "kaggle_kit.json"           # the kit's manifest (at the top of the uploaded folder)
CODE_MARKER = "ooa_code.json"       # a code-only update's manifest (a small second dataset: pack_for_kaggle --code-only)
CODE_APPLIED = ".round3_code.json"  # in /kaggle/working: the code update laid over the kit in this session
WORK = "round3_work"                 # the saved state (the notebook's Output)
WORK_STATE = "work_state.json"
KIT = "v7"                           # the v7 folder (holds "rpa model"): round3_run.py --root
RPA = "rpa model"
RESULTS = "round3_results"           # the run's results folder, beside v7 (as RUN_ROUND3.ps1's $Out)
BACKUP = "d8_backup_before_round3"   # beside v7 (as RUN_ROUND3.ps1's $Backup)
MINE = "my_requests.jsonl"           # beside v7: the owner's own requests (scored only)
ROOTS = (KIT, RESULTS, BACKUP, MINE)
RESTORED = ".round3_restored.json"   # in /kaggle/working: this session restored (kit + state)
KIT_COPY = ".round3_kit_files.json"  # in /kaggle/working: the kit's file list (what save compares with)
SESSION = ".round3_session.json"     # in /kaggle/working: when this session began (for the time budget)
CHECK = ".round3_check.json"         # in /kaggle/working: cell 1's findings (GPU, dtype)
RUN_RC = "round3_run_rc.json"        # in /kaggle/working: how the last run ended
RUN_LOG = "kaggle_run_log.txt"       # in round3_results: every session's run output
RESULTS_ZIP = "round3_results.zip"
MODEL_ZIP = "round3_model.zip"
STAGES = ("3a", "audit", "probes", "probe", "3b", "3c", "3c2", "3d", "selfcheck", "final")
STAMP_AFTER = {"probe": "audit"}     # probes is a side branch: probe's stamp still names audit's (as round3_run)
# round3_run --round4 (Run.round4) is not a STAGES entry: its own stamp, in its own folder. A session that ran it is
# finished on that stamp, never on round 3's "final" (which a finished round 3 left behind)
ROUND4_FLAG = "--round4"
ROUND4_STAMP = "local_run/round3/round4/stage_done.json"
# round3_run --round4-rft (Run.round4_rft, after round 4): its own stamp too; a session that ran it (alone or after
# --round4 in the same line) is finished on that stamp
ROUND4RFT_FLAG = "--round4-rft"
ROUND4RFT_STAMP = "local_run/round3/round4rft/stage_done.json"
# round3_run --planlite-test (Run.planlite_test): an A/B test with its own stamp; a session that ran it is finished on
# that stamp, never on round 3's or round 4's (both left behind)
PLANLITE_FLAG = "--planlite-test"
PLANLITE_STAMP = "local_run/round3/planlite/stage_done.json"
SKIP_NAMES = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}
SKIP_SUFFIXES = (".pyc",)
SESSION_HOURS = 12.0                 # Kaggle stops a session after 12 hours
SAVE_RESERVE = 0.5                   # hours kept for the save cell
QUOTA_MARGIN = 0.25                  # hours kept back from the weekly GPU quota left (Kaggle counts the whole session)
MIN_START_HOURS = 0.5                # the run cell starts round3_run only with this much time left
WATCH_EVERY = 5                      # seconds between the run cell's looks at its hard deadline
PART_BYTES = 2 * 10 ** 9             # the saved state goes into tar files of about this size (few Output files)
LOG_TAIL = "kaggle_run_log_tail.txt"  # in round3_work: the end of the run log, readable without the tars
BUDGET_GB = 18.5                     # the Output (round3_work + zips) stays under this (Kaggle keeps about 19.5 GB)
# modules the run imports that a Kaggle image may lack (the kit's wheels/ holds Linux wheels for them when the PC could
# download them); nanochat's own imports are tried too (missing_modules)
NEED_MODULES = ("tiktoken", "rustbpe", "jsonschema", "psutil", "regex", "filelock")


def log(msg=""):
    print(msg, flush=True)


def input_dir():
    return Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))


def working_dir():
    return Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._/\-]")


def stored_name(rel):
    """The name a file has inside the upload and round3_work: letters, digits and . _ / - only (the kit's real name
    is in the manifest, which restore uses). Kaggle refuses other characters in a dataset's file names, e.g. the '#'
    of eval_pc's second run ('installed_model_#2.json'); a space stays '_sp_' as before, any other one '_xHH_'."""
    return _SAFE_NAME.sub(lambda m: "_sp_" if m.group() == " " else
                          "".join(f"_x{b:02x}_" for b in m.group().encode("utf-8")), rel)


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def gb(n):
    return f"{n / 1e9:.2f} GB"


def skipped(rel):
    parts = rel.split("/")
    return any(p in SKIP_NAMES for p in parts) or rel.endswith(SKIP_SUFFIXES)


def set_time(p, mtime_ns):
    os.utime(p, ns=(int(mtime_ns), int(mtime_ns)))


def same(stat_entry, kit_entry):
    """A file is the kit's own when its size is the kit's and its time the same second (as file_sig sees it)."""
    return stat_entry[0] == kit_entry[0] and int(stat_entry[1]) // 10 ** 9 == int(kit_entry[1]) // 10 ** 9


def scan(working, roots=ROOTS):
    """{rel: [size, mtime_ns]} of every file under the roots in working (caches skipped)."""
    working = Path(working)
    out = {}
    for r in roots:
        top = working / r
        if top.is_file():
            st = top.stat()
            out[r] = [st.st_size, st.st_mtime_ns]
            continue
        for dp, dns, fns in os.walk(top):
            dns[:] = [d for d in dns if d not in SKIP_NAMES]
            for f in fns:
                p = Path(dp) / f
                rel = p.relative_to(working).as_posix()
                if skipped(rel) or p.is_symlink():
                    continue
                st = p.stat()
                out[rel] = [st.st_size, st.st_mtime_ns]
    return out


def walk_find(top, name, depth=5):
    """Folders under top (at most depth levels down) that hold a file or folder called name."""
    top = Path(top)
    found = []
    if not top.is_dir():
        return found
    base = len(top.parts)
    for dp, dns, fns in os.walk(top):
        if len(Path(dp).parts) - base >= depth:
            dns[:] = []
        if name in fns or name in dns:
            found.append(Path(dp))
        dns[:] = [d for d in dns if d not in SKIP_NAMES and d != WORK + ".old"]
    return found


# ---------------------------------------------------------------------------------------------- the kit
class Kit:
    """The uploaded kit: a folder with kaggle_kit.json (Kaggle extracts an uploaded zip) or the zip itself."""

    def __init__(self, path, zip_prefix=None, marker=MARKER):
        self.path = Path(path)
        self.zip_prefix = zip_prefix
        if zip_prefix is None:
            self.manifest = read_json(self.path / marker, {})
        else:
            with zipfile.ZipFile(self.path) as z:
                self.manifest = json.loads(z.read(zip_prefix + marker).decode("utf-8"))
        self.files = self.manifest.get("files") or {}
        self.id = self.manifest.get("kit_id") or "-"

    @property
    def is_zip(self):
        return self.zip_prefix is not None

    def size(self):
        return sum(v[0] for v in self.files.values())

    def wheels(self, tmp=None):
        """The folder of the kit's Linux wheels (taken out of the zip first), or None."""
        if self.is_zip:
            w = Path(tmp or "/tmp/round3_wheels")
            with zipfile.ZipFile(self.path) as z:
                names = [n for n in z.namelist() if n.startswith(self.zip_prefix + "wheels/") and n.endswith(".whl")]
                for n in names:
                    w.mkdir(parents=True, exist_ok=True)
                    (w / Path(n).name).write_bytes(z.read(n))
            return w if names else None
        w = self.path / "wheels"
        return w if w.is_dir() and any(w.glob("*.whl")) else None

    def copy_to(self, working):
        """Every kit file into working at its real name with its PC time. -> files copied."""
        working = Path(working)
        n = 0
        if self.is_zip:
            with zipfile.ZipFile(self.path) as z:
                for rel, (size, mt, stored) in self.files.items():
                    dst = working / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(self.zip_prefix + stored) as fi, open(dst, "wb") as fo:
                        shutil.copyfileobj(fi, fo, 1 << 22)
                    set_time(dst, mt)
                    n += 1
        else:
            for rel, (size, mt, stored) in self.files.items():
                src = self.path / stored
                dst = working / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                set_time(dst, mt)
                n += 1
        return n


def find_kit(inp=None, marker=MARKER):
    """The uploaded kit under /kaggle/input (the newest when there are several), or None. marker=CODE_MARKER: the
    newest code-only update instead (find_code)."""
    inp = Path(inp or input_dir())
    kits = [Kit(d, None, marker) for d in walk_find(inp, marker, depth=6) if (d / marker).is_file()]
    if not kits:
        for dp, dns, fns in os.walk(inp):
            if len(Path(dp).parts) - len(inp.parts) >= 4:
                dns[:] = []
            for f in fns:
                if f.lower().endswith(".zip"):
                    try:
                        with zipfile.ZipFile(Path(dp) / f) as z:
                            m = [n for n in z.namelist() if n == marker or n.endswith("/" + marker)]
                    except (OSError, zipfile.BadZipFile):
                        continue
                    if m:
                        kits.append(Kit(Path(dp) / f, m[0][:-len(marker)], marker))
    kits = [k for k in kits if k.files]
    return max(kits, key=lambda k: k.manifest.get("made", "")) if kits else None


def find_code(inp=None):
    """The newest code-only update under /kaggle/input (a small dataset made by pack_for_kaggle.py --code-only), or
    None. Its files are code under v7/rpa model: laid over the kit and the saved state, so new code needs no new
    upload of the big kit."""
    return find_kit(inp, CODE_MARKER)


def apply_code(code, working=None):
    """The code update's files over working (after the kit and the saved state). Safe to run again. -> files laid."""
    working = Path(working or working_dir())
    n = code.copy_to(working)
    write_json(working / CODE_APPLIED, {"code_id": code.id, "made": code.manifest.get("made"), "files": n,
                                        "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    return n


def find_previous(inp=None, working=None):
    """The newest whole saved state: round3_work (with a complete work_state.json) under /kaggle/input (an earlier
    session's Output added as input) or in /kaggle/working (this session saved before). -> its folder or None."""
    cands = []
    for top in (Path(inp or input_dir()), Path(working or working_dir())):
        for d in walk_find(top, WORK, depth=4):
            w = d / WORK
            st = read_json(w / WORK_STATE, {})
            if st.get("complete"):
                cands.append((st.get("saved", ""), st.get("session", 0), w))
    return max(cands, key=lambda c: (c[0], c[1]))[2] if cands else None


# ---------------------------------------------------------------------------------------------- stages
def stages_status(rpa):
    """{stage: its stamp or None}, read as RUN_ROUND3.ps1's Stage-Done: a stamp counts only when its "after" is the
    id of the stage before it ("start" for 3a; audit's for probe, STAMP_AFTER)."""
    out, ids, prev = {}, {}, "start"
    for s in STAGES:
        st = read_json(Path(rpa) / "local_run" / "round3" / s / "stage_done.json")
        want = ids.get(STAMP_AFTER[s], "") if s in STAMP_AFTER else prev
        ok = isinstance(st, dict) and want and str(st.get("after")) == want
        out[s] = st if ok else None
        prev = ids[s] = str(st.get("id")) if isinstance(st, dict) and st.get("id") else ""
    return out


def installed_step(rpa):
    d8 = Path(rpa) / "nanochat_base" / "chatsft_checkpoints" / "d8"
    steps = [int(m.group(1)) for f in (d8.glob("model_*.pt") if d8.is_dir() else [])
             for m in [re.match(r"model_(\d+)\.pt$", f.name)] if m]
    return max(steps) if steps else None


def round4_run(rc_info):
    """True when this session's run was round3_run --round4: cell_run keeps the options it passed (EXTRA) in RUN_RC."""
    try:
        return ROUND4_FLAG in shlex.split(str((rc_info or {}).get("extra") or ""))
    except ValueError:
        return False


def round4_status(rpa):
    """Round 4's stamp (Run.round4 writes it when the round ended: installed, passed or kept), or None."""
    st = read_json(Path(rpa) / ROUND4_STAMP)
    return st if isinstance(st, dict) and st.get("stage") == "round4" else None


def round4rft_run(rc_info):
    """True when this session's run was round3_run --round4-rft (EXTRA kept in RUN_RC)."""
    try:
        return ROUND4RFT_FLAG in shlex.split(str((rc_info or {}).get("extra") or ""))
    except ValueError:
        return False


def round4rft_status(rpa):
    """The round-4 RFT stamp (Run.round4_rft writes it when the RFT and RPO steps ended), or None."""
    st = read_json(Path(rpa) / ROUND4RFT_STAMP)
    return st if isinstance(st, dict) and st.get("stage") == "round4rft" else None


def planlite_run(rc_info):
    """True when this session's run was round3_run --planlite-test (EXTRA kept in RUN_RC)."""
    try:
        return PLANLITE_FLAG in shlex.split(str((rc_info or {}).get("extra") or ""))
    except ValueError:
        return False


def planlite_status(rpa):
    """The plan-lite test's stamp (Run.planlite_test writes it with its verdict), or None."""
    st = read_json(Path(rpa) / PLANLITE_STAMP)
    return st if isinstance(st, dict) and st.get("stage") == "planlite" else None


def describe(stages):
    return ", ".join(f"{s} {'done (' + str(st.get('lever') or 'ok') + ')' if st else 'not done'}"
                     for s, st in stages.items())


# ---------------------------------------------------------------------------------------------- packages
def missing_modules(names=NEED_MODULES, nanochat=None):
    """Modules that cannot be imported: the named ones (found by spec) and, with nanochat (the folder holding the
    nanochat package), whatever importing nanochat.tokenizer / nanochat.gpt reports missing (torch excluded)."""
    gone = [m for m in names if importlib.util.find_spec(m) is None]
    if nanochat and Path(nanochat).is_dir():
        code = ("import sys; sys.path.insert(0, sys.argv[1])\n"
                "for m in ('nanochat.tokenizer', 'nanochat.gpt'):\n"
                "    try:\n        __import__(m)\n"
                "    except ModuleNotFoundError as e:\n        print('MISSING', e.name)\n"
                "    except Exception as e:\n        print('OTHER', m, type(e).__name__, e)\n")
        r = subprocess.run([sys.executable, "-c", code, str(nanochat)], capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if line.startswith("MISSING "):
                name = line.split()[1].split(".")[0]
                if name not in gone and name != "torch" and name != "nanochat":
                    gone.append(name)
    return gone



# rustbpe is imported by nanochat/tokenizer.py but used only to TRAIN a new tokenizer, which round 3 never does (the
# tokenizer is in the kit; inference uses tiktoken). When no wheel can be installed (no internet, or the kit's wheels
# are for another Python), a stand-in module lets the import work and fails clearly if anything ever trains one.
RUSTBPE_STUB = ("\"\"\"Stand-in for rustbpe (round 3 never trains a tokenizer; inference uses tiktoken).\"\"\"\n\n\n"
                "class Tokenizer:\n"
                "    def __init__(self, *a, **k):\n"
                "        raise RuntimeError('rustbpe stand-in: training a tokenizer needs the real rustbpe package')\n")


def stub_rustbpe():
    """Write the rustbpe stand-in into this Python's site-packages. -> True when written."""
    import sysconfig
    for key in ("purelib", "platlib"):
        d = sysconfig.get_paths().get(key)
        try:
            if d and os.path.isdir(d) and not os.path.exists(os.path.join(d, "rustbpe")):
                with open(os.path.join(d, "rustbpe.py"), "w", encoding="utf-8") as f:
                    f.write(RUSTBPE_STUB)
                importlib.invalidate_caches()
                return True
        except OSError:
            continue
    return False


def ensure_packages(wheels=None, nanochat=None, rounds=3):
    """Install what is missing: first from the kit's wheels (no internet needed), then from the internet when the
    account has it. -> modules still missing."""
    gone = missing_modules(nanochat=nanochat)
    for _ in range(rounds):
        if not gone:
            return []
        log(f"missing Python modules: {', '.join(gone)}")
        if wheels:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(wheels)]
                           + gone, check=False)
        still = missing_modules(nanochat=nanochat)
        if still:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                            "--timeout", "15", "--retries", "0"] + still, check=False)
            still = missing_modules(nanochat=nanochat)
        if still == gone:
            break
        gone = still
    if "rustbpe" in gone and stub_rustbpe():
        log("rustbpe could not be installed: using a stand-in (it is only needed to train a tokenizer, which round 3 "
            "never does)")
        gone = missing_modules(nanochat=nanochat)
    return gone


# ---------------------------------------------------------------------------------------------- cell 1: check
def session_hours_left(working=None):
    """Hours of this session left for the run (the save keeps SAVE_RESERVE): Kaggle's 12 h, or less when the weekly
    GPU quota left (cell 1's GPU_HOURS_LEFT) ends the session earlier (Kaggle then stops it before the save cell)."""
    st = read_json(Path(working or working_dir()) / SESSION, {})
    began = st.get("began") or time.time()
    total = float(os.environ.get("OOA_KAGGLE_SESSION_HOURS", SESSION_HOURS))
    if st.get("quota") is not None:
        total = min(total, float(st["quota"]) - QUOTA_MARGIN)
    return total - SAVE_RESERVE - (time.time() - began) / 3600


def gpu_info():
    """(name, capability, count) of the GPU, or None (torch imported only here)."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name(0), tuple(torch.cuda.get_device_capability(0)), torch.cuda.device_count()


def gpu_works(device="cuda"):
    """None when a small computation runs on the GPU (device: "cuda" or "cuda:<k>"), else the error: a PyTorch build
    without kernels for this GPU (newer builds dropped the P100's capability 6.0) fails here, not hours later."""
    # in a child process: a CUDA context made here would stay in the notebook for the whole session and hold about
    # 0.14 GB on that GPU, which training (within ~0.3 GB of a T4's limit) needs
    code = ("import torch\nx = torch.arange(64, dtype=torch.float32, device=%r)\nfloat((x @ x).item())\n" % device)
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        return f"{type(e).__name__}: {e}"[:200]
    if r.returncode == 0:
        return None
    err = [l for l in (r.stderr or "").strip().splitlines() if l.strip()]
    return (err[-1] if err else f"exit code {r.returncode}")[:200]


MAX_GPUS = 2                         # the run uses at most this many (Kaggle's T4 x2)


def gpus_to_use(count, works):
    """(GPUs the run uses, what to say): every GPU that works, at most MAX_GPUS, counted from the first (the steps
    use the first GPUs). works(k) -> None when GPU k runs a small computation, else the error."""
    if count < 2:
        return 1, "the run uses one" + ("; GPU T4 x2 gives it a second GPU, about 1.7x faster" if count == 1 else "")
    n = 0
    while n < min(count, MAX_GPUS):
        bad = works(n)
        if bad:
            return max(1, n), f"the run uses one: GPU {n} does not run ({bad})"
        n += 1
    return n, "the run uses both: training and scoring" if n == 2 else f"the run uses {n}"


def pick_dtype(cap):
    """bfloat16 needs capability 8.0; v7 overflows in float16, so a P100 / T4 trains and scores in float32."""
    return "bfloat16" if cap and tuple(cap) >= (8, 0) else "float32"


def cell_check(hours=11, need_gpu=True, quota_hours=None):
    """Cell 1: the kit, an earlier session's state, the GPU, the disk, the time. Raises RuntimeError (stops Run All)
    when the kit or the GPU is missing: nothing would be saved anyway. quota_hours: the weekly GPU hours left (as
    Kaggle shows them), so the run stops and saves before Kaggle ends the session at the quota."""
    working = working_dir()
    working.mkdir(parents=True, exist_ok=True)
    sess = read_json(working / SESSION, {}) or {}
    sess.setdefault("began", time.time())
    if quota_hours is not None:
        sess["quota"] = float(quota_hours)
    write_json(working / SESSION, sess)
    kit = find_kit()
    if kit is None:
        raise RuntimeError("NO KIT FOUND under /kaggle/input. Right panel: Add Input (+) > Your Datasets > the dataset "
                         "you uploaded (kaggle_upload), then run this cell again.")
    log(f"kit: {kit.path} ({len(kit.files)} files, {gb(kit.size())}, made {kit.manifest.get('made', '?')}"
        f"{', one zip' if kit.is_zip else ''})")
    code = find_code()
    if code is not None:
        log(f"code update: {code.path} ({len(code.files)} files, made {code.manifest.get('made', '?')}): its code "
            "runs over the kit's")
    prev = find_previous()
    if prev:
        st = read_json(prev / WORK_STATE, {})
        log(f"saved state of an earlier session: {prev} (session {st.get('session')}, saved {st.get('saved')}): "
            + describe(st.get("stages") or {}))
        if st.get("kit_id") != kit.id:
            log("  note: it was saved on another kit upload; it is laid over this one all the same")
    else:
        log("no saved state of an earlier session: the run starts from the kit (the PC's state)")
    g = gpu_info()
    if g is None:
        msg = ("NO GPU. Right panel: Session options > Accelerator > GPU P100 (or GPU T4 x2), then run all cells "
               "again.")
        if need_gpu:
            raise RuntimeError(msg)
        log(msg)
    bad = gpu_works() if g else None
    if bad:
        msg = (f"THE GPU {g[0]} DOES NOT RUN with this Kaggle image's PyTorch ({bad}). Right panel: Session options > "
               "Accelerator > GPU T4 x2, then run all cells again.")
        if need_gpu:
            raise RuntimeError(msg)
        log(msg)
    dtype = pick_dtype(g[1] if g else None)
    gpus, use = gpus_to_use(g[2], lambda k: bad if k == 0 else gpu_works(f"cuda:{k}")) if g else (1, "")
    if g:
        log(f"GPU: {g[0]} (capability {g[1][0]}.{g[1][1]}, {g[2]} GPU(s); {use}) -> {dtype}"
            + (" (no bfloat16, and v7 overflows in float16)" if dtype == "float32" else ""))
    free = shutil.disk_usage(working).free
    log(f"free disk in {working}: {gb(free)}; the kit needs {gb(kit.size())} plus about 5-8 GB as the run goes")
    if free < kit.size() + 4e9:
        log("WARNING: little free disk for this kit (see READ_ME_KAGGLE.txt)")
    left = session_hours_left()
    log(f"time: this session can run about {max(0.0, min(hours, left)):.1f} h (Kaggle stops a session at 12 h"
        + (f" or when the {sess['quota']:g} GPU hours left this week run out" if sess.get("quota") is not None else "")
        + f"; {SAVE_RESERVE} h kept for saving)")
    if sess.get("quota") is None:
        log("  note: GPU_HOURS_LEFT is not set: if this week's GPU quota has less than 12 hours left, Kaggle stops "
            "the session before it saves. Set GPU_HOURS_LEFT in cell 1 to the hours Kaggle shows as left.")
    elif left < MIN_START_HOURS:
        log("WARNING: too few GPU hours left this week to start: wait for the weekly reset (see READ_ME_KAGGLE.txt)")
    info = {"kit": str(kit.path), "kit_zip": kit.is_zip, "kit_id": kit.id, "previous": str(prev) if prev else None,
            "gpu": g[0] if g else None, "gpus": gpus, "dtype": dtype, "free": free}
    write_json(working / CHECK, info)
    return info


# ---------------------------------------------------------------------------------------------- cell 2: restore
def place(rel, places):
    """Where a saved file goes: its first path part (v7, round3_results, ...) mapped by places."""
    top, _, rest = rel.partition("/")
    base = Path(places[top])
    return base / rest if rest else base


def stored_exists(w, v):
    """A saved file's copy is in round3_work: in its (complete) tar part, or (older saves) in files/."""
    return (Path(w) / v[3]).is_file() if len(v) > 3 and v[3] else (Path(w) / "files" / v[2]).is_file()


def apply_work(work, places):
    """round3_work laid over the folders in places ({root name: folder}): files deleted by the run removed, the
    saved files written from their tar parts (or files/, older saves) with their times. -> (files, bytes, removed)."""
    work = Path(work)
    st = read_json(work / WORK_STATE, {}) or {}
    gone = 0
    for rel in st.get("deleted") or []:
        p = place(rel, places)
        if p.is_file():
            p.unlink()
            gone += 1
    n = size = 0
    parts = {}
    for rel, v in (st.get("files") or {}).items():
        if len(v) > 3 and v[3]:
            parts.setdefault(v[3], {})[v[2]] = (rel, v)
            continue
        dst = place(rel, places)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "files" / v[2], dst)
        set_time(dst, v[1])
        n += 1
        size += v[0]
    for part, want in sorted(parts.items()):
        with tarfile.open(work / part, "r:") as tf:
            for m in tf:
                hit = want.pop(m.name, None) if m.isfile() else None
                if hit is None:
                    continue                          # only names this state lists, written where it says
                rel, v = hit
                dst = place(rel, places)
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as fi, open(dst, "wb") as fo:
                    shutil.copyfileobj(fi, fo, 1 << 22)
                set_time(dst, v[1])
                n += 1
                size += v[0]
        if want:
            raise RuntimeError(f"{part} in {work} lacks {len(want)} saved file(s), e.g. {sorted(want)[:2]}")
    return n, size, gone


def write_part(w, part, items, working):
    """One tar part: the files (rel, stored name) from working, written as a temp file and renamed when complete;
    only then are the files deleted (a save stopped inside a part loses nothing)."""
    tmp = Path(w) / (part + ".tmp")
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tf:
        for rel, stored in items:
            tf.add(str(Path(working) / rel), arcname=stored, recursive=False)
    os.replace(tmp, Path(w) / part)
    for rel, _stored in items:
        (Path(working) / rel).unlink()


def plan_parts(kept, attempt, part_bytes=None):
    """{rel: part name}: the kept files in order, a new part when one would pass part_bytes."""
    part_bytes = PART_BYTES if part_bytes is None else part_bytes
    out, k, size = {}, 0, 0
    for rel in sorted(kept):
        if size and size + kept[rel][0] > part_bytes:
            k, size = k + 1, 0
        out[rel] = f"part_{attempt:02d}_{k:03d}.r3tar"     # tar, under a name nothing unpacks on its own
        size += kept[rel][0]
    return out


def restore(kit, prev=None, working=None):
    """The kit copied into working with its PC times, then the saved state laid over it. Safe to run again: a session
    that already restored keeps its folders (and the run's progress in them). -> True when it copied now."""
    working = Path(working or working_dir())
    if (working / RESTORED).exists() and (working / KIT).is_dir():
        r = read_json(working / RESTORED, {})
        log(f"already restored in this session ({r.get('time')}): the folders are kept as they are now")
        return False
    for r in ROOTS:                                   # anything half-copied by an earlier try
        p = working / r
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    t = time.time()
    n = kit.copy_to(working)
    log(f"copied the kit: {n} files ({gb(kit.size())}) in {time.time() - t:.0f} s")
    write_json(working / KIT_COPY, {"kit_id": kit.id, "files": {k: v[:2] for k, v in kit.files.items()}})
    session = 1
    if prev:
        st = read_json(Path(prev) / WORK_STATE, {})
        n, size, gone = apply_work(prev, {r: working / r for r in ROOTS})
        session = int(st.get("session") or 0) + 1
        log(f"laid the saved state over it: {n} files ({gb(size)}), {gone} kit file(s) removed (moved or deleted "
            "by the run)")
    saved = (read_json(Path(prev) / WORK_STATE, {}) or {}).get("files") or {} if prev else {}
    bad = [rel for rel, v in scan(working).items() if rel in kit.files and v[0] != kit.files[rel][0]
           and rel not in saved]
    if bad:
        raise RuntimeError(f"{len(bad)} file(s) copied with another size, e.g. {bad[:3]}: the disk may be full")
    write_json(working / RESTORED, {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kit_id": kit.id,
                                    "previous": str(prev) if prev else None, "session": session})
    return True


def cell_restore():
    """Cell 2: restore (see restore), then the Python modules the run needs."""
    working = working_dir()
    kit = find_kit()
    if kit is None:
        raise RuntimeError("no kit: run cell 1 first")
    restore(kit, find_previous(), working)
    code = find_code()
    if code is not None:
        n = apply_code(code, working)
        log(f"code update {code.path} (made {code.manifest.get('made', '?')}): {n} code files laid over the kit")
    else:
        log("no code update (ooa_code) among the inputs: the kit's own code runs")
    rpa = working / KIT / RPA
    st = stages_status(rpa)
    log(f"stages now: {describe(st)}; installed model step {installed_step(rpa)}")
    wheels = kit.wheels()
    info = read_json(working / CHECK, {}) or {}
    info["wheels"] = str(wheels) if wheels else None
    write_json(working / CHECK, info)
    gone = ensure_packages(wheels, rpa / "nanochat")
    if gone:
        raise RuntimeError(f"these Python modules are missing and could not be installed: {', '.join(gone)}. Either "
                         "run PACK_FOR_KAGGLE.ps1 again on a PC with internet (it puts their Linux wheels in the kit) "
                         "and upload the kit again, or turn Internet on (Settings > Internet; needs a phone-verified "
                         "account), then run the cells again.")
    log(f"free disk now: {gb(shutil.disk_usage(working).free)}")
    log("READY")


# ---------------------------------------------------------------------------------------------- cell 3: run
def run_command(working, hours, dtype, extra="", wheels=None, gpus=None):
    """round3_run.py's command. gpus: --gpus (cell 1's count of working GPUs; None: round3_run's own auto)."""
    rpa = Path(working) / KIT / RPA
    return [sys.executable, str(rpa / "training" / "local" / "round3_run.py"), "--root", str(Path(working) / KIT),
            "--hours", f"{hours:.2f}", "--dtype", dtype] + (["--wheels", str(wheels)] if wheels else []) \
        + (["--gpus", str(gpus)] if gpus is not None else []) + shlex.split(extra or "")


def takes_gpus(script):
    """True when this round3_run.py has --gpus (a kit made before two-GPU support has not)."""
    try:
        return '"--gpus"' in Path(script).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def end_group(pr, wait=90):
    """SIGTERM to the run's process group (round3_run stops its step and packs the report), SIGKILL after wait s."""
    try:
        os.killpg(pr.pid, signal.SIGTERM)
        pr.wait(wait)
    except Exception:                                 # noqa: BLE001
        try:
            os.killpg(pr.pid, signal.SIGKILL)
            pr.wait(30)
        except Exception:                             # noqa: BLE001
            pass


def stray_processes(top):
    """Processes (not this one) whose working folder is inside top: the run's steps run in "rpa model", each in its
    own process group, so they are found by where they run. With two GPUs this also finds each GPU's training process
    (torch.distributed.run starts them in sessions of their own, in "rpa model/nanochat") and the scoring workers
    (one per GPU, in "rpa model")."""
    out = []
    proc, top = Path("/proc"), os.path.realpath(top)
    if not proc.is_dir():
        return out
    for d in proc.iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            cwd = os.readlink(d / "cwd")
        except OSError:
            continue
        if cwd == top or cwd.startswith(top + os.sep):
            out.append(int(d.name))
    return out


def kill_strays(top):
    pids = stray_processes(top)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        if sig == signal.SIGTERM and pids:
            time.sleep(10)
        pids = stray_processes(top)
    return pids


def cell_run(hours=11, extra="", dtype=None, quota_hours=None):
    """Cell 3: round3_run.py on the restored folder for the time this session has left. A hard deadline backs up the
    run's own estimates: at the end of that time the run is stopped (its running step ends; what it saved stays), so
    the save cell always gets its time. Never raises: the save cell must run whatever happens here. -> the run's
    exit code (0 done, 3 stopped for time: run again)."""
    working = working_dir()
    rpa = working / KIT / RPA
    if not ((working / RESTORED).exists() and rpa.is_dir()):
        log("not restored in this session (or already saved): run cell 2 first")
        return None
    script = rpa / "training" / "local" / "round3_run.py"
    if not script.exists():
        log(f"the kit has no {script.name}: make the kit again with the newest round3_kit.zip (PACK_FOR_KAGGLE.ps1)")
        return None
    if quota_hours is not None:
        sess = read_json(working / SESSION, {}) or {}
        sess.setdefault("began", time.time())
        sess["quota"] = float(quota_hours)
        write_json(working / SESSION, sess)
    info = read_json(working / CHECK, {}) or {}
    dtype = dtype or info.get("dtype") or pick_dtype(None)
    wheels = info.get("wheels") if info.get("wheels") and Path(info["wheels"]).is_dir() else None
    left = session_hours_left(working)
    h = min(float(hours), left)
    if h < MIN_START_HOURS:
        log(f"only {max(left, 0):.1f} h of this session left: not starting; the save cell runs next")
        return None
    gpus = info.get("gpus") if isinstance(info.get("gpus"), int) and takes_gpus(script) else None
    cmd = run_command(working, h, dtype, extra, wheels, gpus)
    out = working / RESULTS
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", OOA_DTYPE=dtype)
    log("$ " + " ".join(shlex.quote(c) for c in cmd))
    t = time.time()
    deadline = t + h * 3600                           # round3_run keeps 10 min of it; this is the hard end
    rc, killed = None, False
    try:
        with open(out / RUN_LOG, "a", encoding="utf-8") as fo:
            fo.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} Kaggle session: {' '.join(cmd)}\n")
            pr = subprocess.Popen(cmd, cwd=str(rpa), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", start_new_session=True)

            def follow():
                for line in pr.stdout:
                    print(line, end="", flush=True)
                    fo.write(line)
                    fo.flush()
            th = threading.Thread(target=follow, daemon=True)
            th.start()
            while pr.poll() is None:
                if time.time() >= deadline:
                    log(f"\nHARD TIME LIMIT ({h:.2f} h): the run is stopped now so the save cell gets its time "
                        "(what the running step saved is kept; the next session continues)")
                    killed = True
                    end_group(pr)
                    break
                time.sleep(WATCH_EVERY)
            rc = pr.wait()
            th.join(10)
            if killed:
                left_over = kill_strays(rpa)          # steps in their own process groups
                if left_over:
                    log(f"processes still running in the folder: {left_over}")
                rc = 3
    except Exception as e:                            # noqa: BLE001  (the save cell must still run)
        log(f"the run could not be started or followed: {type(e).__name__}: {e}")
    write_json(working / RUN_RC, {"rc": rc, "hours": round(h, 2), "minutes": round((time.time() - t) / 60, 1),
                                  "killed": killed, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "extra": extra or ""})
    log(f"\nround3_run.py ended with exit code {rc} after {(time.time() - t) / 3600:.1f} h"
        + (" (stopped for the time budget: another session continues)" if rc == 3 else ""))
    return rc


# ---------------------------------------------------------------------------------------------- cell 4: save
def finished_runs(working):
    """Run folders (local_run/refine*, never 3a's refine3jobs) whose training is done with: marked finished (eval_pc
    took it), or their result was made into a stage's pack (round3_run's <stage>/<name>/trained.json names the
    result, and the pack beside it is complete). Their chunks are no longer needed."""
    out = set()
    rpa = Path(working) / KIT / RPA
    lr = rpa / "local_run"
    for st_f in lr.glob("refine*/state.json") if lr.is_dir() else []:
        st = read_json(st_f, {})
        if isinstance(st, dict) and st.get("finished") and not st_f.parent.name == "refine3jobs":
            out.add(st_f.parent.relative_to(working).as_posix() + "/")
    def tail(p):                                     # a path from local_run on, as parts (any machine's path)
        parts = [x for x in re.split(r"[\\/]+", str(p or "")) if x]
        return parts[len(parts) - 1 - parts[::-1].index("local_run"):] if "local_run" in parts else []

    for tj in (lr / "round3").glob("*/*/trained.json") if (lr / "round3").is_dir() else []:
        t = read_json(tj, {}) or {}
        model, pack = tail(t.get("model")), tail(t.get("pack"))
        if t.get("no_result") or len(model) < 2 or not pack or not model[1].startswith("refine") or \
                model[1] == "refine3jobs" or not (rpa.joinpath(*pack) / "pack.json").exists():
            continue
        st = read_json(lr / model[1] / "state.json", {}) or {}
        if tail(st.get("result")) == model:          # still that run (a later run in the folder has no result yet)
            out.add(f"{KIT}/{RPA}/local_run/{model[1]}/")
    return out


def drop_rules(working):
    """What can go when the Output would be over the budget, in order: [(why, predicate(rel))]."""
    fin = finished_runs(working)
    lr = f"{KIT}/{RPA}/local_run/"

    def answers_done(rel):
        if not rel.startswith(lr + "round3/") or not (rel.endswith("answers.jsonl") or rel.endswith(".rows.json")):
            return False
        return (Path(working) / rel).parent.joinpath("numbers.json").exists()

    return [("the scoring cache of eval_pc (local_run/eval)", lambda rel: rel.startswith(lr + "eval/")),
            ("the chunks of finished training runs (made into their stage's pack)",
             lambda rel: any(rel.startswith(f + "chunks/") for f in fin)),
            ("per-request answers of finished eval suites", answers_done)]


def plan_save(changed, budget, rules):
    """(kept {rel: entry}, dropped [(rel, why)]): files dropped by the rules in order until the kept size is within
    the budget (bytes)."""
    kept = dict(changed)
    dropped = []
    total = sum(v[0] for v in kept.values())
    for why, pred in rules:
        if total <= budget:
            break
        for rel in sorted(kept):
            if pred(rel):
                total -= kept[rel][0]
                dropped.append((rel, why))
                del kept[rel]
    return kept, dropped


def zip_folder(src, dst, arc_root=""):
    tmp = Path(str(dst) + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(Path(src).rglob("*")):
            if f.is_file() and not skipped(f.as_posix()):
                zf.write(f, (Path(arc_root) / f.relative_to(src)).as_posix())
    os.replace(tmp, dst)


def model_zip(working, dst):
    """The installed model to take back to the PC: "rpa model/nanochat_base/chatsft_checkpoints/d8" (the newest step),
    "rpa model/sft" (catalog, examples, render settings) and the install history."""
    rpa = Path(working) / KIT / RPA
    step = installed_step(rpa)
    d8 = rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
    tmp = Path(str(dst) + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
        for f in sorted(d8.iterdir()):
            m = re.match(r"(model|meta)_(\d+)\.(pt|json)$", f.name)
            if f.is_file() and (not m or int(m.group(2)) == step) and not f.name.startswith("optim_"):
                zf.write(f, f"{RPA}/nanochat_base/chatsft_checkpoints/d8/{f.name}")
        for f in sorted((rpa / "sft").glob("*")) if (rpa / "sft").is_dir() else []:
            if f.is_file():
                zf.write(f, f"{RPA}/sft/{f.name}")
        h = rpa / "nanochat_base" / "topup_history.jsonl"
        if h.exists():
            zf.write(h, f"{RPA}/nanochat_base/topup_history.jsonl")
    os.replace(tmp, dst)


def save(working=None, budget_gb=BUDGET_GB):
    """Everything the next session needs into round3_work (see the module doc), the zips when round 3 is finished,
    the rest of the working folders removed. Safe to run again (a stopped save carries on). -> work_state dict."""
    working = Path(working or working_dir())
    w = working / WORK
    if not (working / KIT).is_dir():
        st = read_json(w / WORK_STATE, {})
        if st.get("complete"):
            log(f"already saved ({st.get('saved')}): nothing left to save")
            return st
        log("nothing to save: the v7 folder is not here (run cells 2 and 3 first)")
        return {}
    kit_files = (read_json(working / KIT_COPY, {}) or {}).get("files")
    if kit_files is None:
        log("the kit's file list is missing (cell 2 did not finish): nothing is saved")
        return {}
    rpa = working / KIT / RPA
    stages = stages_status(rpa)
    rc = read_json(working / RUN_RC, {}) or {}
    r4 = round4_run(rc)
    r4_done = round4_status(rpa) if r4 else None
    rft = round4rft_run(rc)
    rft_done = round4rft_status(rpa) if rft else None
    pl = planlite_run(rc)
    pl_done = planlite_status(rpa) if pl else None
    if rft_done:                                     # the RFT stamp of the round 4 there now, never an older one's
        r4_now = round4_status(rpa)
        if not r4_now or str(rft_done.get("after")) != str(r4_now.get("id")):
            rft_done = None
    # a --round4 session is finished on round 4's own stamp and an exit that was not a budget stop (rc 3: run again);
    # round 3's "final" (left by a finished round 3) says nothing about it. A --round4-rft session (with or without
    # --round4 before it) is finished on the RFT stamp only (one that names the current round 4's stamp: a redone
    # round 4 leaves the old RFT stamp behind until the RFT runs again) and a clean exit (an error is run again too)
    if pl:
        finished = bool(pl_done and rc.get("rc") == 0)
    elif rft:
        finished = bool(rft_done and rc.get("rc") == 0)
    else:
        finished = bool(r4_done and rc.get("rc") != 3) if r4 else bool(stages.get("final"))
    old = read_json(w / WORK_STATE, {}) if w.exists() else {}
    if old.get("complete"):                          # an older save, already restored into v7: rebuilt from v7
        shutil.rmtree(working / (WORK + ".old"), ignore_errors=True)
        os.replace(w, working / (WORK + ".old"))
        old = {}
    moved = {rel: v for rel, v in (old.get("files") or {}).items()
             if not (working / rel).exists() and stored_exists(w, v)}                # a stopped save's moves
    for f in w.glob("*.tmp") if w.is_dir() else []:   # a part a stopped save did not finish (its files are still here)
        f.unlink()
    attempt = int(old.get("attempt") or 0) + 1
    now = scan(working)
    changed = {rel: v for rel, v in now.items() if rel not in kit_files or not same(v, kit_files[rel])}
    # the zips first (they are made from the folders before the files move)
    zips = 0
    if finished:
        if (working / RESULTS).is_dir():
            zip_folder(working / RESULTS, working / RESULTS_ZIP)
        # the model zip: a newly installed model, or the self-check turned on for the model installed already (final
        # installed nothing, the selfcheck gate passed on it): its setting (sft/render_report.json settings.selfcheck)
        # and frozen pair table (sft/self_check_pairs.json) must reach the PC, where the server reads them
        sc_on = not (r4 or rft) and str((stages.get("final") or {}).get("selfcheck")) == "on"
        if not pl and installed_step(rpa) is not None and (sc_on or any(
                r.startswith(f"{KIT}/{RPA}/nanochat_base/chatsft_checkpoints/d8/") for r in changed)):
            model_zip(working, working / MODEL_ZIP)
    for z in (RESULTS_ZIP, MODEL_ZIP):
        if (working / z).exists():
            zips += (working / z).stat().st_size
    budget = budget_gb * 1e9 - zips - sum(v[0] for v in moved.values())
    kept, dropped = plan_save(changed, budget, drop_rules(working))
    for rel, why in dropped:
        log(f"  over the budget, not saved: {rel} ({why})")
    parts = plan_parts(kept, attempt)
    files = dict(moved)
    files.update({rel: [v[0], v[1], stored_name(rel), parts[rel]] for rel, v in kept.items()})
    deleted = sorted(rel for rel in kit_files if rel not in now and rel not in files)
    deleted += sorted(rel for rel, _w in dropped if rel in kit_files)
    restored = read_json(working / RESTORED, {}) or {}
    state = {"complete": False, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "session": restored.get("session", 1),
             "attempt": attempt,
             "kit_id": (read_json(working / KIT_COPY, {}) or {}).get("kit_id"), "files": files, "deleted": deleted,
             "dropped": [r for r, _w in dropped], "rc": rc.get("rc"), "finished": finished,
             "stages": {s: ({"lever": v.get("lever"), "time": v.get("time")} if v else None)
                        for s, v in stages.items()},
             "installed_step": installed_step(rpa)}
    if r4:
        state["round4"] = ({"decision": r4_done.get("decision"), "why": r4_done.get("why"), "time": r4_done.get("time")}
                           if r4_done else None)
    if rft:
        state["round4rft"] = ({"decision": rft_done.get("decision"), "why": rft_done.get("why"),
                               "pick": rft_done.get("pick"), "time": rft_done.get("time")} if rft_done else None)
    if pl:
        state["planlite"] = {"verdict": pl_done.get("verdict"), "time": pl_done.get("time")} if pl_done else None
    log_f = working / RESULTS / RUN_LOG              # the end of the run log, readable in the Output as it is
    if log_f.exists():
        w.mkdir(parents=True, exist_ok=True)
        lines = log_f.read_text(encoding="utf-8", errors="replace").splitlines()[-3000:]
        (w / LOG_TAIL).write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(w / WORK_STATE, state)                 # first: a stopped save knows what it moved
    by_part = {}
    for rel in sorted(kept):
        by_part.setdefault(parts[rel], []).append((rel, stored_name(rel)))
    for part, items in sorted(by_part.items()):
        write_part(w, part, items, working)
    used = {v[3] for v in files.values() if len(v) > 3}
    for f in w.glob("part_*.r3tar"):                  # a stopped save's part whose files were saved again
        if f.name not in used:
            f.unlink()
    state["complete"] = True
    write_json(w / WORK_STATE, state)
    for r in ROOTS:
        p = working / r
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink()
    for f in (RESTORED, KIT_COPY):
        if (working / f).exists():
            (working / f).unlink()
    shutil.rmtree(working / (WORK + ".old"), ignore_errors=True)
    size = sum(v[0] for v in files.values())
    n_out = len(list(w.iterdir()))
    log(f"saved {len(files)} files ({gb(size)}) in {w} as {n_out} Output file(s); {len(deleted)} kit file(s) listed "
        "as deleted"
        + (f"; zips {gb(zips)}" if zips else ""))
    return state


def verdict(state, rc=None):
    """The closing message: finished, or what to click for the next session."""
    stages = state.get("stages") or {}
    r4 = "round4" in state or "round4rft" in state
    rft = "round4rft" in state
    pl = "planlite" in state
    if pl:                                           # a --planlite-test run: its own stamp only
        d = state.get("planlite")
        lines = ["", "=" * 100, "plan-lite test: " + (f"done ({d.get('verdict')})" if d else "not done")]
    elif r4:                                         # a --round4 / --round4-rft run: its own steps, not round 3's
        lines = ["", "=" * 100]
        if "round4" in state:
            d = state.get("round4")
            lines.append("round 4: " + (f"done ({d.get('decision')}: {d.get('why')})" if d else "not done"))
        if rft:
            d = state.get("round4rft")
            lines.append("round 4 RFT: " + (f"done ({d.get('decision')}: {d.get('why')})" if d else "not done"))
    else:
        lines = ["", "=" * 100, "stages: " + ", ".join(
            f"{s} {('done (' + str(v.get('lever') or 'ok') + ')') if v else 'not done'}" for s, v in stages.items())]
    if state.get("finished"):
        lines += [("THE PLAN-LITE TEST IS FINISHED." if pl else "ROUND 4 RFT IS FINISHED." if rft else
                   f"ROUND {4 if r4 else 3} IS FINISHED."),
                  f"Output tab of this notebook version: download {RESULTS_ZIP} and send it back."
                  + (f" {MODEL_ZIP} holds the installed model for the PC (see READ_ME_KAGGLE.txt)."
                     if (working_dir() / MODEL_ZIP).exists() else "")]
    elif rc not in (0, 3, None):
        lines += [f"THE RUN STOPPED WITH AN ERROR (exit code {rc}); its progress is saved.",
                  "Read the lines above the error. Often running again continues (same steps as 'run again' below);",
                  f"if it stops at the same place again, download {RESULTS_ZIP} if there is one (or {WORK}/{LOG_TAIL},"
                  " the end of the run log) and send it."]
    if not state.get("finished"):
        lines += ["NOT FINISHED: RUN AGAIN (a new session continues where this one stopped).",
                  "  1. Wait until this version shows 'Successful' (the Output is kept only then).",
                  "  2. Open the notebook (Edit). Right panel: Add Input (+) > Your Work > Notebooks > this notebook >",
                  "     Add (or, when it is already an input, pick its newest version). Keep the kit dataset as input.",
                  "  3. Cell 1: set GPU_HOURS_LEFT to the GPU hours Kaggle shows as left this week (about 30 a week",
                  "     are free; below about 1.5 h wait for the weekly reset).",
                  "  4. Save Version > Save & Run All (Commit)."]
    lines.append("=" * 100)
    log("\n".join(lines))


def cell_save(budget_gb=BUDGET_GB):
    """Cell 4: save (never raises: a failure is printed)."""
    working = working_dir()
    rc = (read_json(working / RUN_RC, {}) or {}).get("rc")
    try:
        state = save(working, budget_gb)
    except Exception as e:                            # noqa: BLE001
        import traceback
        traceback.print_exc()
        log(f"SAVING FAILED: {type(e).__name__}: {e}. The folders are left as they are.")
        return None
    if state:
        verdict(state, rc)
    return state


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("check", "restore", "run", "save", "status", "unpack"))
    ap.add_argument("--work", default="", help="unpack: a downloaded round3_work folder")
    ap.add_argument("--kit", default="", help="unpack: the PC's v7 folder (holds 'rpa model')")
    ap.add_argument("--hours", type=float, default=11)
    ap.add_argument("--quota", type=float, default=None, help="GPU hours left this week (as Kaggle shows them)")
    ap.add_argument("--extra", default="")
    ap.add_argument("--budget-gb", type=float, default=BUDGET_GB)
    ap.add_argument("--no-gpu", action="store_true", help="check: do not stop without a GPU")
    a = ap.parse_args(argv)
    if a.step == "check":
        cell_check(a.hours, need_gpu=not a.no_gpu, quota_hours=a.quota)
    elif a.step == "restore":
        cell_restore()
    elif a.step == "run":
        rc = cell_run(a.hours, a.extra, quota_hours=a.quota)
        return 0 if rc in (0, 3) else 1
    elif a.step == "save":
        return 0 if cell_save(a.budget_gb) is not None else 1
    elif a.step == "unpack":                          # back to the PC: the Kaggle state over the v7 folder
        kit = Path(a.kit)
        if not (kit / RPA).is_dir() or not (Path(a.work) / WORK_STATE).exists():
            log("unpack needs --work (a round3_work folder with work_state.json) and --kit (the folder holding "
                "'rpa model')")
            return 1
        places = {KIT: kit, RESULTS: kit.parent / RESULTS, BACKUP: kit.parent / BACKUP, MINE: kit.parent / MINE}
        n, size, gone = apply_work(a.work, places)
        log(f"{n} files ({gb(size)}) copied over {kit}, {gone} removed: "
            + describe(stages_status(kit / RPA)) + ". Run RUN_ROUND3.ps1 to continue on the PC.")
    else:
        rpa = working_dir() / KIT / RPA
        log(describe(stages_status(rpa)) if rpa.is_dir() else "not restored")
    return 0


if __name__ == "__main__":
    sys.exit(main())
