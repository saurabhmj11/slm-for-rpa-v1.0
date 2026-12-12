"""Round 3 on Google Colab (when the laptop is not there): the same steps as launch/RUN_ROUND3.ps1, run from the
notebook launch/round3_colab.ipynb, one cell per step. The v7 folder lives on Google Drive; Colab works on a copy on its
own fast disk, and everything a later session needs goes back to Drive after each step, so a free Colab session that
ends (idle, time limit, GPU quota) loses at most the step it was in, and running the cells again carries on.

    python colab_round3.py check   --drive-kit KIT          what is on Drive, the GPU
    python colab_round3.py prepare --drive-kit KIT --code CODE_RPA   copy Drive -> Colab, add the new code
    python colab_round3.py data    --drive-kit KIT          job + split rows (make_round3_data.py), then back to Drive
    python colab_round3.py train   --drive-kit KIT          recipe 3jobs (train_pc.py), its run folder on Drive
    python colab_round3.py score   --drive-kit KIT [--margin 5] [--no-install]   steady x2, job by job, install
    python colab_round3.py split   --drive-kit KIT [--minutes 120]               the split test (optional)
    python colab_round3.py pack    --drive-kit KIT          round3_results.zip next to the v7 folder on Drive

KIT: the v7 folder on Drive (the one that holds "rpa model"), e.g. /content/drive/MyDrive/v7_kit/v7_laptop_kit.
What persists where:
  Drive  rpa model/local_run      linked into the Colab copy: training run (chunks, state), scores, split test
  Drive  train_data/round3, train_data/sft_render   copied back after the data step
  Drive  nanochat_base, sft       copied back after scoring (an installed model)
  Drive  round3_results/          every log and report, packed into round3_results.zip
A T4 (free Colab) has no bfloat16 and v7 overflows in float16, so training runs in float32 there (OOA_DTYPE)."""
import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WORK = Path("/content/v7_laptop_kit")         # Colab's own disk (fast, lost when the session ends)
# not copied to Colab: the laptop's Windows Python, caches, the run folder (linked instead) and the old models every
# install keeps (nanochat_base/old_model_<date>: never trained from, and many GB)
SKIP_DIRS = {".venv", "__pycache__", "local_run", ".pytest_cache", "old_model_*"}
PERSIST_AFTER_DATA = ("train_data/round3", "train_data/sft_render")
PERSIST_AFTER_SCORE = ("nanochat_base", "sft")
# an install moves the old model's files out of d8 (into nanochat_base/old_model_<date>): on Drive, d8 must then hold
# exactly what Colab's d8 holds, or the old model file would stay beside the new one
EXACT_AFTER_SCORE = ("nanochat_base/chatsft_checkpoints/d8",)
RUN_STATE = "local_run/refine3jobs/state.json"
NEEDED = {"the installed model": "nanochat_base/chatsft_checkpoints/d8",
          "the 2c2 records": "train_data/dataflow_big/train_records.jsonl",
          "the rendered training data": "train_data/sft_render/render_report.json",
          "the catalog": "train_data/sft_render/catalog.jsonl",
          "the flow schema": "platform/contracts/flow-schema/flow.v1.json",
          "nanochat": "nanochat"}


def log(msg):
    print(msg, flush=True)


def mirror(src, dst, skip=SKIP_DIRS):
    """Copy every file of src into dst whose size or time differs (times kept), skipping folders named in skip.
    Nothing in dst is deleted. -> (files copied, bytes copied)."""
    src, dst = Path(src), Path(dst)
    n = size = 0
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if not any(fnmatch.fnmatch(d, pat) for pat in skip)]
        rel = Path(root).relative_to(src)
        for f in files:
            s = Path(root) / f
            d = dst / rel / f
            st = s.stat()
            if d.exists():
                dt = d.stat()
                if dt.st_size == st.st_size and int(dt.st_mtime) == int(st.st_mtime):
                    continue
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
            n += 1
            size += st.st_size
    return n, size


def exact(src, dst):
    """dst made to hold exactly src's files (mirror, then files only in dst removed). -> files removed."""
    src, dst = Path(src), Path(dst)
    mirror(src, dst, skip=set())
    gone = 0
    for f in sorted(dst.rglob("*"), reverse=True):
        if f.is_file() and not (src / f.relative_to(dst)).exists():
            f.unlink()
            gone += 1
    return gone


def paths(drive_kit, work=WORK):
    drive_kit = Path(drive_kit)
    return {"drive": drive_kit / "rpa model", "work": Path(work) / "rpa model",
            "out": drive_kit.parent / "round3_results"}


def missing(drive_rpa):
    return [f"{what} ({rel})" for what, rel in NEEDED.items() if not (Path(drive_rpa) / rel).exists()]


def link_local_run(p):
    """The Colab copy's local_run is the Drive folder itself: a training chunk or a score is kept the moment it is
    written, whatever happens to the session."""
    target = p["drive"] / "local_run"
    target.mkdir(parents=True, exist_ok=True)
    lr = p["work"] / "local_run"
    if lr.is_symlink():
        if Path(os.readlink(lr)) == target:
            return
        lr.unlink()
    elif lr.exists():
        mirror(lr, target, skip={"__pycache__"})       # anything made before the link: kept on Drive
        shutil.rmtree(lr)
    lr.parent.mkdir(parents=True, exist_ok=True)
    lr.symlink_to(target, target_is_directory=True)


def run(cmd, out_log, cwd, env=None):
    """A command with its output shown and appended to out_log. -> exit code."""
    out_log.parent.mkdir(parents=True, exist_ok=True)
    full = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", **(env or {}))
    log("$ " + " ".join(str(c) for c in cmd))
    with open(out_log, "a", encoding="utf-8") as fo:
        fo.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(str(c) for c in cmd)}\n")
        pr = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=full, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in pr.stdout:
            print(line, end="", flush=True)
            fo.write(line)
        return pr.wait()


def base_env():
    """As RUN_ROUND3.ps1: the app's layers on, auto mode, steady scoring; float32 on a GPU without bfloat16."""
    env = {"OOA_REFINE": "1", "OOA_HINTS": "1", "OOA_GRAPH": "1", "OOA_EVAL_MODE": "auto", "OOA_STEADY": "1"}
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0) \
                and not os.environ.get("OOA_DTYPE"):
            env["OOA_DTYPE"] = "float32"
    except ImportError:
        pass
    return env


def clean_env():
    for k in ("OOA_INT8", "OOA_SEED_OFFSET", "OOA_SPLIT"):
        os.environ.pop(k, None)


# ---------------------------------------------------------------------------------------------- steps
def step_check(a, p):
    log(f"Drive v7 folder: {p['drive']}")
    gone = missing(p["drive"])
    for g in gone:
        log(f"  MISSING: {g}")
    try:
        import torch
        if torch.cuda.is_available():
            log(f"GPU: {torch.cuda.get_device_name(0)} (capability {torch.cuda.get_device_capability()}; "
                f"{'bfloat16' if torch.cuda.get_device_capability() >= (8, 0) else 'float32 (no bfloat16)'})")
        else:
            log("NO GPU: Runtime > Change runtime type > T4 GPU, then run the cells again")
            gone.append("a GPU")
    except ImportError:
        gone.append("torch")
    st = p["drive"] / RUN_STATE
    if st.exists():
        s = json.loads(st.read_text(encoding="utf-8"))
        log(f"round-3 training run on Drive: {s.get('done', 0)} of {s.get('chunks', '?')} chunks done"
            + (f", finished {s['finished']}" if s.get("finished") else ""))
    log("READY" if not gone else "NOT READY: fix the lines above")
    return 0 if not gone else 1


def step_prepare(a, p):
    if not a.code or not (Path(a.code) / "training/local/launch/build_kit.py").exists():
        log(f"the code clone is not there ({a.code!r}): run the cell that downloads the code")
        return 1
    if missing(p["drive"]):
        log("NOT READY: run the check cell")
        return 1
    t = time.time()
    n, size = mirror(p["drive"], p["work"])
    log(f"copied {n} files ({size / 1e9:.1f} GB) from Drive in {time.time() - t:.0f} s")
    link_local_run(p)
    code = Path(a.code)
    kit = Path("/content/kit") if Path("/content").exists() else p["work"].parent.parent / "kit"
    shutil.rmtree(kit, ignore_errors=True)
    rc = run([sys.executable, code / "training/local/launch/build_kit.py", kit, "--round", "round3"],
             p["out"] / "colab_prepare.txt", cwd=code)
    if rc != 0:
        return rc
    with zipfile.ZipFile(kit / "round3_kit.zip") as z:
        prefix = "round3_kit/rpa model/"
        k = 0
        for name in z.namelist():
            if name.startswith(prefix) and not name.endswith("/"):
                dst = p["work"] / name[len(prefix):]
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(name))
                k += 1
    log(f"added the round-3 code ({k} files) from {code}")
    return 0


def step_data(a, p):
    st = p["work"] / RUN_STATE
    if st.exists() and not a.restart:
        log("data: the training run already started: its data is kept as it is")
        return 0
    rc = run([sys.executable, "training/local/make_round3_data.py", "--workers", str(a.workers)],
             p["out"] / "data_round3.txt", cwd=p["work"], env=base_env())
    if rc != 0:
        log("the data step stopped: run this cell again to continue it")
        return rc
    for rel in PERSIST_AFTER_DATA:
        n, size = mirror(p["work"] / rel, p["drive"] / rel)
        log(f"saved {rel} to Drive: {n} files ({size / 1e6:.0f} MB)")
    m = p["work"] / "train_data/round3/manifest.json"
    if m.exists():
        shutil.copy2(m, p["out"] / "round3_manifest.json")
    return 0


def step_train(a, p):
    clean_env()
    env = base_env()
    args = [sys.executable, "training/local/train_pc.py", "--mode", "refine", "--recipe", "3jobs",
            "--start-from", "pc", "--data", "train_data/sft_render"] + (["--restart"] if a.restart else [])
    log(f"precision: {env.get('OOA_DTYPE', 'automatic')}")
    if run(args + ["--check"], p["out"] / "train_round3.txt", cwd=p["work"], env=env) != 0:
        log("the check did not end with READY (see the lines marked ! above)")
        return 1
    rc = run(args, p["out"] / "train_round3.txt", cwd=p["work"], env=env)
    for f in ("state.json", "train.log"):
        s = p["work"] / "local_run/refine3jobs" / f
        if s.exists():
            shutil.copy2(s, p["out"] / f"round3_{f}")
    if rc == 3:
        log("No chunk beat the start model on validation: nothing to score.")
        return 0
    if rc != 0:
        log("training stopped: run this cell again to continue from the last saved chunk")
    return rc


def step_score(a, p):
    st = p["work"] / RUN_STATE
    if not st.exists():
        log("no round-3 training run: run the training cell first")
        return 1
    s = json.loads(st.read_text(encoding="utf-8"))
    if s.get("no_result"):
        log("the run kept no chunk (none beat the start model): nothing to score")
        return 0
    mark = p["out"] / "eval_round3" / ("done_noinstall.txt" if a.no_install else "done.txt")
    if mark.exists():
        log(f"scores already done ({mark})")
        return 0
    clean_env()
    env = dict(base_env(), OOA_SPLIT="1")        # both models answer long requests job by job
    args = [sys.executable, "training/local/eval_pc.py", "--run-state", RUN_STATE, "--per-set", "0",
            "--minutes", "600", "--threads", str(max(2, a.workers)), "--steady", "--repeat", "2",
            "--margin", str(a.margin)] + ([] if a.no_install else ["--install"])
    rc = run(args, p["out"] / "eval_round3.txt", cwd=p["work"], env=env)
    ev = p["work"] / "local_run/eval"
    if ev.exists():
        mirror(ev, p["out"] / "eval_round3")
    if rc == 0:
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.write_text("ok", encoding="utf-8")
    for rel in PERSIST_AFTER_SCORE:               # an installed model (and the old one it keeps) back to Drive
        if (p["work"] / rel).exists():
            n, size = mirror(p["work"] / rel, p["drive"] / rel)
            if n:
                log(f"saved {rel} to Drive: {n} files ({size / 1e6:.0f} MB)")
    for rel in EXACT_AFTER_SCORE:
        if (p["work"] / rel).exists() and any((p["work"] / rel).iterdir()):
            gone = exact(p["work"] / rel, p["drive"] / rel)
            if gone:
                log(f"{rel} on Drive: {gone} old file(s) removed (kept in nanochat_base/old_model_<date>)")
    if rc != 0:
        log("scoring stopped: run this cell again (answers already made are kept)")
    return rc


def step_split(a, p):
    clean_env()
    env = base_env()
    env.pop("OOA_EVAL_MODE", None)
    d = p["work"] / "local_run/eval_split_round3"
    d.mkdir(parents=True, exist_ok=True)
    rc = run([sys.executable, "training/local/score_split.py", "--minutes", str(a.minutes), "--threads",
              str(max(2, a.workers)), "--out", d], p["out"] / "split_test.txt", cwd=p["work"], env=env)
    mirror(d, p["out"] / "split_test")
    return rc


def step_pack(a, p):
    for rel, name in (("train_data/round3/manifest.json", "round3_manifest.json"),
                      ("sft/render_report.json", "installed_render_report.json"),
                      ("nanochat_base/topup_history.jsonl", "install_history.jsonl")):
        s = p["drive"] / rel
        if s.exists():
            shutil.copy2(s, p["out"] / name)
    z = p["out"].parent / "round3_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(p["out"].rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(p["out"]))
    log(f"DONE. Download {z} from Drive and upload it to Claude.")
    return 0


STEPS = {"check": step_check, "prepare": step_prepare, "data": step_data, "train": step_train, "score": step_score,
         "split": step_split, "pack": step_pack}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(STEPS))
    ap.add_argument("--drive-kit", required=True, help="the v7 folder on Drive (it holds 'rpa model')")
    ap.add_argument("--work", default=str(WORK), help="the copy on Colab's own disk")
    ap.add_argument("--code", default="", help="'rpa model' of the repository clone (prepare)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--margin", type=int, default=5)
    ap.add_argument("--minutes", type=int, default=120)
    ap.add_argument("--no-install", action="store_true")
    ap.add_argument("--restart", action="store_true")
    a = ap.parse_args(argv)
    p = paths(a.drive_kit, a.work)
    p["out"].mkdir(parents=True, exist_ok=True)
    if a.step != "check" and a.step != "prepare" and not (p["work"] / "training").exists():
        log("the Colab copy is not there (a new session): run the prepare cell first")
        return 1
    return STEPS[a.step](a, p)


if __name__ == "__main__":
    sys.exit(main())
