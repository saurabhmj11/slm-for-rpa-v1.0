"""Pack what round 3 needs from the PC's v7 folder for Kaggle (launch/PACK_FOR_KAGGLE.ps1 calls this; run on the PC).

    python pack_for_kaggle.py --kit KIT [--code CODE] [--out OUT] [--zip] [--no-wheels] [--full-sft] [--dry-run]

KIT   the v7 folder (holds "rpa model"), e.g. C:\\Users\\owner\\Documents\\v7_kit\\v7_laptop_kit
CODE  the round-3 kit's "rpa model" (default: the one this file is in): its code goes over the v7 folder's code
OUT   default: kaggle_upload beside KIT (a folder; --zip: kaggle_upload.zip, one file to upload)

What goes in (upload layout = /kaggle/working layout; kaggle_kit.json lists every file with its PC size and time):
  v7/rpa model    code: assistant, serving, training, eval, data, tokenizer (+ the kit's code over it); nanochat (no
                  .git / .venv / build folders); platform/contracts and platform/docs/llms.txt (the flow rules)
                  nanochat_base: tokenizer, the installed model (chatsft_checkpoints/d8, newest step only, no
                  optimizer), the model before round 3 (2e2) ONLY, found as round3_gate.py "before" finds it
                  (nanochat_base/old_model_<time>, or d8_backup_before_round3 beside KIT), topup_history.jsonl
                  sft (the installed pack's catalog / examples / render settings)
                  train_data: sft_render (the files in it, planfull_backup when there; of ctxv1_backup only
                  val_compose.jsonl (the probes' held-out rows, as on the PC); not
                  synth_train.jsonl, which no stage after 3a reads; --full-sft keeps it), the records the round-3 data
                  steps read (dataflow_big train/val, and the earlier rounds' records make_round3_data's refresh
                  renders again), train_data/round3 and train_data/rft as they are, the base model's newest step
                  (train_pc reads its learning rates)
                  local_run: round3 (stamps, packs, scores), refine3jobs's state and log (not its chunks), the split
                  test and oracle-split folders, and the 4jobsprobe / 4jobs / 4rft run folders when a run is in
                  progress
  round3_results  the PC's results folder (not system_info.txt or the GPU temperature logs)
  d8_backup_before_round3   only when it is the model before round 3
  my_requests.jsonl         when there (scored only)
  wheels/         Linux wheels of the modules a Kaggle image may lack (pip download; needs internet on the PC)
Left out: .venv, caches, every other old_model_*, other run folders and their checkpoints, the scoring cache,
optimizer files, other models. Paths in the copied state files (logs, stamps) have the Windows user folder's name
replaced by "owner"; nothing else is changed."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kaggle_round3 as K  # noqa: E402

CODE_DIRS = ("assistant", "serving", "training", "eval", "data", "tokenizer")
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".git", ".venv", "venv", "node_modules", "target",
             "wandb", ".mypy_cache"}
NANOCHAT_SKIP = SKIP_DIRS | {"dev"}
CODE_MAX = 200e6                 # a code folder's file bigger than this is not code (left out, listed)
NANOCHAT_MAX = 50e6
SFT_RENDER_KEEP_DIRS = ("planfull_backup",)       # base files while plan-lite copies are in place (make_round3_data)
# the held-out family rows as the checkpoint was trained on them (the refresh's original): loop_probe G0 and
# action_tf_probe read it when it is there, so the PC and Kaggle probes measure the same rows (small)
SFT_RENDER_KEEP_FILES = ("ctxv1_backup/val_compose.jsonl",)
SFT_RENDER_DROP = ("synth_train.jsonl",)          # sft_setup.REFINE4_DROP: no round-3 stage after 3a reads it
# records make_round3_data.py reads (its source, held-out records and the REFRESH list)
RECORDS = ("dataflow_big/train_records.jsonl", "dataflow_big/val_records.jsonl", "compose/records.jsonl",
           "compose/val_records.jsonl", "round2e/records.jsonl", "round2e/fix_records.jsonl", "round2e2/records.jsonl",
           "round2e2/fix_records.jsonl", "round2e2/glue_records.jsonl", "round2e2/nearmiss_records.jsonl",
           "round2e2/reword_records.jsonl")
LOCAL_RUN_WHOLE = ("round3", "eval_split_round3", "eval_split_oracle", "refine4jobsprobe", "refine4jobs", "refine4rft")
RESULTS_DROP = ("system_info.txt", "gpu_temps_*.csv")
SCRUB_SUFFIXES = (".json", ".jsonl", ".txt", ".log", ".csv")
SCRUB_MAX = 20e6
GENERIC_USERS = {"owner", "user", "public", "default", "admin", "administrator", "root"}
# modules nanochat / the run import that a Kaggle image may not have (others it has: torch, numpy, regex, requests,
# psutil, filelock, jsonschema, tokenizers, pyarrow ...)
WHEELS = ("rustbpe", "tiktoken")
KAGGLE_HAS = {"torch", "numpy", "regex", "requests", "psutil", "filelock", "jsonschema", "tokenizers", "datasets",
              "fastapi", "uvicorn", "wandb", "pyarrow", "setuptools", "tqdm", "pandas", "matplotlib", "openpyxl",
              "ipykernel", "pytest", "huggingface-hub", "transformers", "pydantic"}
PYTHONS = ("310", "311", "312")


def log(msg=""):
    print(msg, flush=True)


def newest_step(d):
    steps = [int(m.group(1)) for f in (Path(d).glob("model_*.pt") if Path(d).is_dir() else [])
             for m in [re.match(r"model_(\d+)\.pt$", f.name)] if m and (Path(d) / f"meta_{m.group(1)}.json").exists()]
    return max(steps) if steps else None


def walk(top, skip=SKIP_DIRS):
    """Files under top (skipped folder names and .pyc left out), sorted."""
    top = Path(top)
    if not top.is_dir():
        return []
    out = []
    for dp, dns, fns in os.walk(top):
        dns[:] = sorted(d for d in dns if d not in skip)
        for f in sorted(fns):
            if not f.endswith(".pyc"):
                out.append(Path(dp) / f)
    return out


def model_folder(d, dest, put):
    """A model folder: the newest step's model + meta and its other small files (action tokens, catalog ...), never
    an optimizer or an older step."""
    d = Path(d)
    step = newest_step(d)
    for f in sorted(d.iterdir()) if d.is_dir() else []:
        if not f.is_file():
            continue
        m = re.match(r"(model|meta|optim)_(\d+)", f.name)
        if f.name.startswith("optim_") or (m and int(m.group(2)) != step):
            continue
        put(f"{dest}/{f.name}", f)
    return step


def select(kit, code=None, results=None, backup=None, mine=None, full_sft=False):
    """-> (files {upload rel: source Path}, notes [str], before dict or None). Raises SystemExit when something the
    run cannot do without is missing."""
    kit = Path(kit)
    rpa = kit / K.RPA
    files, notes = {}, []
    big = []

    def put(rel, src):
        files[rel] = Path(src)

    R = f"{K.KIT}/{K.RPA}"
    need = {"the v7 folder": rpa, "the installed model": rpa / "nanochat_base/chatsft_checkpoints/d8",
            "the tokenizer": rpa / "nanochat_base/tokenizer/tokenizer.pkl",
            "nanochat": rpa / "nanochat/nanochat/gpt.py",
            "the flow rules": rpa / "platform/contracts/flow-schema/flow.v1.json",
            "the catalog": rpa / "train_data/sft_render/catalog.jsonl",
            "the examples file": rpa / "train_data/sft_render/examples.jsonl",
            "the render settings": rpa / "train_data/sft_render/render_report.json",
            "the 2c2 data": rpa / "train_data/dataflow_big/train_records.jsonl"}
    gone = [f"  {k}: {v}" for k, v in need.items() if not v.exists()]
    if gone:
        raise SystemExit("not found in the v7 folder:\n" + "\n".join(gone))
    if newest_step(rpa / "nanochat_base/chatsft_checkpoints/d8") is None:
        raise SystemExit("no model_<N>.pt with its meta_<N>.json in nanochat_base/chatsft_checkpoints/d8")
    # code
    for d in CODE_DIRS:
        for f in walk(rpa / d):
            if f.stat().st_size > CODE_MAX:
                big.append(f)
                continue
            put(f"{R}/{f.relative_to(rpa).as_posix()}", f)
    for f in sorted(rpa.glob("*")):
        if f.is_file() and f.suffix in (".py", ".txt", ".md", ".json", ".toml"):
            put(f"{R}/{f.name}", f)
    for f in walk(rpa / "nanochat", NANOCHAT_SKIP):
        if f.stat().st_size > NANOCHAT_MAX:
            big.append(f)
            continue
        put(f"{R}/{f.relative_to(rpa).as_posix()}", f)
    for f in walk(rpa / "platform" / "contracts"):
        put(f"{R}/{f.relative_to(rpa).as_posix()}", f)
    if (rpa / "platform/docs/llms.txt").exists():
        put(f"{R}/platform/docs/llms.txt", rpa / "platform/docs/llms.txt")
    # models
    nb = rpa / "nanochat_base"
    for f in walk(nb / "tokenizer"):
        put(f"{R}/{f.relative_to(rpa).as_posix()}", f)
    step = model_folder(nb / "chatsft_checkpoints/d8", f"{R}/nanochat_base/chatsft_checkpoints/d8", put)
    for f in sorted(nb.glob("*")):
        if f.is_file() and f.stat().st_size < 50e6 and not f.name.startswith("."):    # not a .drive_id
            put(f"{R}/nanochat_base/{f.name}", f)
    before = find_before(rpa, backup, code)
    if before is None:
        raise SystemExit("the model before round 3 (2e2) was found neither in d8_backup_before_round3 nor in "
                         "nanochat_base/old_model_*: the probe's start gate needs it (round3_gate.py before)")
    src = Path(before["model"])
    if before["source"] == "old_model":
        model_folder(src, f"{R}/nanochat_base/{src.name}", put)
    elif before["source"] == "backup":
        for f in walk(src):
            rel = f.relative_to(src).as_posix()
            m = re.match(r"(model|meta|optim)_(\d+)", f.name)
            if f.name.startswith("optim_") or (m and int(m.group(2)) != before["step"] and "/" not in rel):
                continue
            put(f"{K.BACKUP}/{rel}", f)
    notes.append(f"installed model: step {step}; the model before round 3: step {before['step']} "
                 f"({before['source']}: {src.name})")
    for f in walk(rpa / "sft"):
        put(f"{R}/{f.relative_to(rpa).as_posix()}", f)
    # training data
    td = rpa / "train_data"
    sr = td / "sft_render"
    for f in sorted(sr.glob("*")):
        if f.is_file() and (full_sft or f.name not in SFT_RENDER_DROP):
            put(f"{R}/train_data/sft_render/{f.name}", f)
    for d in SFT_RENDER_KEEP_DIRS:
        for f in walk(sr / d):
            put(f"{R}/{f.relative_to(rpa).as_posix()}", f)
    for rel in SFT_RENDER_KEEP_FILES:
        if (sr / rel).is_file():
            put(f"{R}/train_data/sft_render/{rel}", sr / rel)
    for rel in RECORDS:
        if (td / rel).exists():
            put(f"{R}/train_data/{rel}", td / rel)
    for d in ("round3", "rft"):
        for f in walk(td / d, SKIP_DIRS | {"records.tmp"}):
            if not any(p.endswith(".tmp") for p in f.relative_to(td).parts[:-1]):
                put(f"{R}/{f.relative_to(rpa).as_posix()}", f)
    bstep = model_folder(td / "base/base_checkpoints/d8", f"{R}/train_data/base/base_checkpoints/d8", put)
    if bstep is None:
        notes.append("note: no base model in train_data/base (train_pc then uses its default learning rates)")
    # run state
    lr = rpa / "local_run"
    for d in LOCAL_RUN_WHOLE:
        for f in walk(lr / d):
            put(f"{R}/{f.relative_to(rpa).as_posix()}", f)
    for f in sorted((lr / "refine3jobs").glob("*")):
        if f.is_file():
            put(f"{R}/local_run/refine3jobs/{f.name}", f)
    if not (lr / "refine3jobs/state.json").exists():
        notes.append("note: no local_run/refine3jobs/state.json: 3a has not run on this PC (the run starts with it)")
    # the results folder, the backup, the owner's requests
    if results and Path(results).is_dir():
        for f in walk(results):
            if any(Path(f.name).match(p) for p in RESULTS_DROP):
                continue
            put(f"{K.RESULTS}/{f.relative_to(results).as_posix()}", f)
        if not (Path(results) / "eval_round3" / "done.txt").exists():
            notes.append("note: round3_results/eval_round3/done.txt is not there: 3a's scoring is not recognised as done")
    else:
        notes.append(f"note: no results folder ({results}): 3a is not recognised as run by the earlier kit")
    if mine and Path(mine).is_file():
        put(K.MINE, mine)
        notes.append("my_requests.jsonl: included (scored only, never trained on)")
    # the kit's code over the v7 folder's (as RUN_ROUND3.ps1 copies it)
    if code and Path(code).resolve() != rpa.resolve():
        n = 0
        for f in walk(code):
            rel = Path(f).relative_to(code).as_posix()
            if rel.split("/")[0] in ("nanochat_base", "train_data", "local_run", "sft"):
                continue
            put(f"{R}/{rel}", f)
            n += 1
        notes.append(f"the kit's code: {n} files over the v7 folder's")
    for f in big:
        notes.append(f"left out (too big for code): {f.relative_to(kit)} ({f.stat().st_size / 1e6:.0f} MB)")
    return files, notes, before


def find_before(rpa, backup, code=None):
    """round3_gate.find_before, from the kit's code (else the v7 folder's)."""
    for d in ([Path(code) / "training" / "local"] if code else []) + [HERE, Path(rpa) / "training" / "local"]:
        if (d / "round3_gate.py").exists():
            sys.path.insert(0, str(d))
            try:
                import round3_gate as G
            finally:
                sys.path.pop(0)
            return G.find_before(rpa, str(backup) if backup else None,
                                 str(Path(rpa) / "local_run" / "refine3jobs" / "state.json"))
    raise SystemExit("round3_gate.py not found")


# ---------------------------------------------------------------------------------------------- personal paths
def user_names(kit, extra=()):
    """The Windows / home user folder names to replace in copied paths."""
    names = set(extra)
    for v in (os.environ.get("USERPROFILE"), os.environ.get("HOME"), str(Path(kit).resolve())):
        if not v:
            continue
        parts = re.split(r"[\\/]+", v)
        for i, p in enumerate(parts[:-1]):
            if p.lower() in ("users", "home") and parts[i + 1]:
                names.add(parts[i + 1])
    return {n for n in names if n and n.lower() not in GENERIC_USERS}


def scrubber(names):
    if not names:
        return None
    pat = re.compile(r"((?:Users|home)(?:\\\\|\\|/))(" + "|".join(re.escape(n) for n in sorted(names, key=len,
                                                                                              reverse=True))
                     + r")(?=\\|/|\"|$)", re.IGNORECASE)
    return lambda text: pat.sub(lambda m: m.group(1) + "owner", text)


def scrub_wanted(rel, size):
    parts = rel.split("/")
    if not rel.endswith(SCRUB_SUFFIXES) or size > SCRUB_MAX:
        return False
    if rel.startswith(K.RESULTS + "/"):
        return True
    if rel == f"{K.KIT}/{K.RPA}/nanochat_base/topup_history.jsonl":
        return True
    return rel.startswith(f"{K.KIT}/{K.RPA}/local_run/") and "sft" not in parts and "nanochat_base" not in parts


def content(rel, src, scrub):
    """The bytes to write for a file (scrubbed state files), or None to copy it as it is."""
    if scrub is None or not scrub_wanted(rel, src.stat().st_size):
        return None
    raw = src.read_bytes()
    text = raw.decode("utf-8", errors="surrogateescape")
    new = scrub(text)
    return None if new == text else new.encode("utf-8", errors="surrogateescape")


# ---------------------------------------------------------------------------------------------- writing
def write(files, out, as_zip=False, scrub=None, marker=K.MARKER):
    """The upload (folder or zip) with kaggle_kit.json (marker=K.CODE_MARKER: a code-only update). -> manifest."""
    out = Path(out)
    entries = {}
    zf = None
    if as_zip:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        zf = zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1)
        prefix = out.stem + "/"
    else:
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
    t = time.time()
    for k, (rel, src) in enumerate(sorted(files.items())):
        st = src.stat()
        stored = K.stored_name(rel)
        data = content(rel, src, scrub)
        size = len(data) if data is not None else st.st_size
        entries[rel] = [size, st.st_mtime_ns, stored]
        if zf is not None:
            info = zipfile.ZipInfo(prefix + stored, time.localtime(st.st_mtime)[:6])
            info.compress_type = zipfile.ZIP_STORED if src.suffix in (".pt", ".pkl", ".zip", ".bin") \
                else zipfile.ZIP_DEFLATED
            with zf.open(info, "w", force_zip64=True) as fo:
                if data is not None:
                    fo.write(data)
                else:
                    with open(src, "rb") as fi:
                        shutil.copyfileobj(fi, fo, 1 << 22)
        else:
            dst = out / stored
            dst.parent.mkdir(parents=True, exist_ok=True)
            if data is not None:
                dst.write_bytes(data)
            else:
                shutil.copyfile(src, dst)
            os.utime(dst, ns=(st.st_mtime_ns, st.st_mtime_ns))
        if k and k % 2000 == 0:
            log(f"  {k:,} of {len(files):,} files ({time.time() - t:.0f} s)")
    ident = hashlib.sha1(json.dumps(sorted(entries.items())).encode()).hexdigest()[:16]
    man = {"kit_id": ident, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "roots": list(K.ROOTS),
           "helper": K.stored_name(f"{K.KIT}/{K.RPA}/training/local/kaggle_round3.py"), "files": entries}
    text = json.dumps(man, indent=0)
    if zf is not None:
        zf.writestr(prefix + marker, text)
        zf.close()
        os.replace(tmp, out)
    else:
        (out / marker).write_text(text, encoding="utf-8")
    return man


def code_files(code=None):
    """A code-only update: the round-3 kit's code files (launch/build_kit.py's list) as {"v7/rpa model/...": path}."""
    sys.path.insert(0, str(HERE / "launch"))
    import build_kit
    root = Path(code).resolve() if code else build_kit.RPA
    out = {}
    for p in build_kit.files():
        rel = p.relative_to(build_kit.RPA).as_posix()
        src = root / rel
        if src.is_file():
            out[f"{K.KIT}/{K.RPA}/{rel}"] = src
    return out


def code_only(out, as_zip=True, code=None):
    """Write the code-only update (ooa_code.zip): about 2 MB, uploaded as a second small Kaggle dataset; the notebook
    lays it over the big kit, so new code needs no new upload of the kit. -> manifest."""
    files = code_files(code)
    need = [f"{K.KIT}/{K.RPA}/training/local/{n}" for n in ("kaggle_round3.py", "round3_run.py", "train_pc.py")]
    missing = [n for n in need if n not in files]
    if missing:
        raise SystemExit(f"the code update needs: {', '.join(missing)}")
    return write(files, out, as_zip, None, K.CODE_MARKER)


def nanochat_deps(rpa):
    """nanochat's own dependencies (pyproject.toml), names only."""
    pp = Path(rpa) / "nanochat" / "pyproject.toml"
    if not pp.exists():
        return []
    m = re.search(r"dependencies\s*=\s*\[(.*?)\]", pp.read_text(encoding="utf-8"), re.S)
    names = re.findall(r"[\"']\s*([A-Za-z0-9_.\-]+)", m.group(1)) if m else []
    return [n for n in names]


def wheel_list(rpa):
    out = list(WHEELS)
    for n in nanochat_deps(rpa):
        if n.lower() not in KAGGLE_HAS and n.lower() not in out and not n.lower().startswith("torch"):
            out.append(n.lower())
    return out


def download_wheels(dest, pkgs):
    """Linux wheels (Kaggle: x86-64, CPython 3.10-3.12) of pkgs into dest. -> packages without any wheel."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    failed = []
    for pkg in pkgs:
        got = False
        for py in PYTHONS:
            cmd = [sys.executable, "-m", "pip", "download", "-q", "--disable-pip-version-check", "--no-deps",
                   "--only-binary=:all:", "--implementation", "cp", "--python-version", py,
                   "--platform", "manylinux2014_x86_64", "--platform", "manylinux_2_17_x86_64",
                   "--platform", "manylinux_2_28_x86_64", "--platform", "any", "-d", str(dest), pkg]
            r = subprocess.run(cmd, capture_output=True, text=True)
            got = got or r.returncode == 0
        if not got:
            failed.append(pkg)
    return failed


def sizes(files):
    groups = {}
    for rel, src in files.items():
        parts = rel.split("/")
        key = "/".join(parts[:4] if parts[0] == K.KIT else parts[:1])
        groups[key] = groups.get(key, 0) + src.stat().st_size
    return groups


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit", default=None, help="the v7 folder (holds 'rpa model'); not needed with --code-only")
    ap.add_argument("--code-only", action="store_true", help="only the code (ooa_code.zip, about 2 MB): a second "
                    "small dataset the notebook lays over the kit already uploaded")
    ap.add_argument("--code", default=str(HERE.parent.parent), help="the round-3 kit's 'rpa model' (its code)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--results", default=None, help="default: round3_results beside the v7 folder")
    ap.add_argument("--zip", action="store_true", help="one zip file (kaggle_upload.zip) instead of a folder")
    ap.add_argument("--no-wheels", action="store_true")
    ap.add_argument("--full-sft", action="store_true", help="keep synth_train.jsonl (only a redo of 3a reads it)")
    ap.add_argument("--dry-run", action="store_true", help="list the sizes only")
    a = ap.parse_args(argv)
    if a.code_only:
        out = Path(a.out).resolve() if a.out else Path.cwd() / "ooa_code.zip"
        if out.suffix != ".zip":
            out = out.with_suffix(".zip")
        man = code_only(out, True, a.code)
        log(f"DONE: {out} ({out.stat().st_size / 1e6:.1f} MB, {len(man['files'])} code files, id {man['kit_id']})")
        log("Kaggle: Create > New Dataset, drag this zip in, name it ooa-code, Private, Create. Then Add Input: it, "
            "beside the big kit dataset (to update it later: the dataset's New Version).")
        return 0
    if not a.kit:
        ap.error("--kit is needed (or --code-only)")
    kit = Path(a.kit).resolve()
    code = Path(a.code).resolve() if a.code else None
    results = Path(a.results) if a.results else kit.parent / K.RESULTS
    backup = kit.parent / K.BACKUP
    mine = next((p for p in ((code.parent / K.MINE) if code else None, kit.parent / K.MINE) if p and p.is_file()), None)
    out = Path(a.out).resolve() if a.out else kit.parent / ("kaggle_upload.zip" if a.zip else "kaggle_upload")
    if a.zip and out.suffix != ".zip":
        out = out.with_suffix(".zip")
    if kit in out.parents or out == kit:
        raise SystemExit(f"the output {out} must not be inside the v7 folder")
    if out.is_dir() and any(out.iterdir()) and not (out / K.MARKER).exists():
        raise SystemExit(f"{out} exists and is not an earlier upload folder: choose another --out")
    log(f"v7 folder: {kit}")
    files, notes, before = select(kit, code, results, backup, mine, a.full_sft)
    for n in notes:
        log("  " + n)
    total = sum(f.stat().st_size for f in files.values())
    log(f"\n{len(files):,} files, {total / 1e9:.2f} GB:")
    for k, v in sorted(sizes(files).items(), key=lambda kv: -kv[1])[:14]:
        log(f"  {v / 1e9:7.2f} GB  {k}")
    free = shutil.disk_usage(out.parent if out.parent.exists() else kit.parent).free
    if total * 1.05 > free:
        raise SystemExit(f"only {free / 1e9:.1f} GB free beside the v7 folder: choose another --out")
    if a.dry_run:
        return 0
    names = user_names(kit)
    log(f"\nwriting {out} ...")
    man = write(files, out, a.zip, scrubber(names))
    failed = []
    if not a.no_wheels:
        pkgs = wheel_list(kit / K.RPA)
        wdir = (out.parent / (out.stem + "_wheels")) if a.zip else out / "wheels"
        log(f"Linux wheels for Kaggle ({', '.join(pkgs)}) ...")
        failed = download_wheels(wdir, pkgs)
        if a.zip and any(wdir.glob("*.whl")):
            with zipfile.ZipFile(out, "a") as zf:
                for w in sorted(wdir.glob("*.whl")):
                    zf.write(w, f"{out.stem}/wheels/{w.name}")
            shutil.rmtree(wdir, ignore_errors=True)
        if failed:
            log(f"  NOT downloaded: {', '.join(failed)} (no internet on this PC?). On Kaggle the notebook then needs "
                "them installed: see READ_ME_KAGGLE.txt, 'If the notebook says a module is missing'.")
    size = out.stat().st_size if a.zip else sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    log(f"\nDONE: {out} ({size / 1e9:.2f} GB, {len(man['files']):,} files, kit id {man['kit_id']})")
    log("Next steps (READ_ME_KAGGLE.txt):")
    log("  1. kaggle.com > Create > New Dataset: drag " + ("this zip file" if a.zip else "this folder")
        + " in, name it (e.g. round3-kit), keep it Private, Create.")
    log("  2. File > Import Notebook: round3_kaggle.ipynb from the kit folder; Accelerator: GPU P100.")
    log("  3. Add Input: the dataset. Then Save Version > Save & Run All.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
