"""Write launch/round3_kaggle.ipynb: round 3 on Kaggle in four cells (check, restore, run, save), run by
training/local/kaggle_round3.py from the uploaded kit (no internet, no clone, no Drive). See READ_ME_KAGGLE.txt.
    python training/local/launch/make_round3_kaggle.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "round3_kaggle.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {"trusted": True}, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


INTRO = """
# Round 3 on Kaggle

The PC's round-3 kit (`RUN_ROUND3.ps1`) on a free Kaggle GPU: `round3_run.py` runs the stages
(3a, audit, probes, probe, 3b, 3c, 3c2, 3d, selfcheck, final) with the same stamps and folders as the PC, and
carries on where the PC (or the last Kaggle session) stopped.

**Before you start** (details in `READ_ME_KAGGLE.txt`)
1. Right panel: **Session options > Accelerator > GPU T4 x2** (or GPU P100). GPUs need a phone-verified account.
   With T4 x2 the run uses **both GPUs** for training and scoring (it falls back to one by itself if needed).
2. **Add Input**: the dataset you uploaded from the PC (`PACK_FOR_KAGGLE.ps1` made it), and the small code
   update `ooa-code` when there is one (`ooa_code.zip`): its code runs over the kit's, no new kit upload needed.
3. Not the first session? **Add Input > Your Work**: this notebook (its newest version), so the saved state comes in.
4. In cell 1 set **GPU_HOURS_LEFT** to the GPU hours Kaggle shows as left this week (every session).
5. **Save Version > Save & Run All (Commit)**. Only a committed run keeps its Output.

Each session runs up to about 11 hours (less when the week's GPU hours run out first) and then saves. The last cell
says **FINISHED** (download `round3_results.zip` from the Output tab and send it back) or **RUN AGAIN** (what to
click). T4 / P100 have no bfloat16 and v7 overflows in float16, so everything runs in float32 here: slower than the
PC's RTX 4060. The whole round takes several sessions over 4-6 weeks of the free GPU hours.
"""

CELL1 = '''
# 1. Find the kit and an earlier session's saved state; check the GPU and the disk
import importlib, json, os, sys, zipfile
HOURS = 11      # the run stops itself after this long (a Kaggle session ends at 12 h; the save needs a few minutes)
GPU_HOURS_LEFT = None   # SET THIS every session: the GPU hours Kaggle shows as left this week, e.g. 18.5
                        # (Kaggle stops a session when they run out, before the save cell; None: 12 h assumed)
EXTRA = ""      # more options for round3_run.py, normally empty (e.g. "--until 3b"; "--skip-ultra" saves about 8 h)
                # "--code-check": score only the new serving code (a code update), no training: about 2-3 h
                # "--round4": round 4's "4one" step instead of the round-3 stages (round-4 data, recipe 5one
                # from the installed model, the suite twice, the plan's install rule): about 25 GPU h on T4 x2
                # over 3 sessions; the result is round3_results/round4/report.json. A pass is installed on the PC;
                # "--round4 --round4-install" installs it here (the model zip then holds it)
                # "--round4-rft": after a finished round 4, the job RFT on the 4one model (plan 4c: its own answers
                # job by job, recipe 5rft) and RPO only if it passes (4d): about 12 GPU h on T4 x2 (about 19 h with
                # RPO) over 2 sessions; the result is round3_results/round4/rft_report.json. Nothing is installed
INPUT = os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input")


def _helper_dir(mark):
    """The folder of kaggle_round3.py inside an input with this manifest (a folder, or one zip holding it)."""
    top = len(os.path.abspath(INPUT).split(os.sep))
    found = []
    for dp, dns, fns in os.walk(INPUT):
        if len(os.path.abspath(dp).split(os.sep)) - top >= 6:
            dns[:] = []
        if mark in fns:
            with open(os.path.join(dp, mark), encoding="utf-8") as f:
                m = json.load(f)
            found.append((m.get("made", ""), os.path.dirname(os.path.join(dp, m["helper"]))))
    if found:
        return max(found)[1]
    for dp, dns, fns in os.walk(INPUT):
        if len(os.path.abspath(dp).split(os.sep)) - top >= 5:
            dns[:] = []
        for name in fns:
            if not name.lower().endswith(".zip"):
                continue
            try:
                z = zipfile.ZipFile(os.path.join(dp, name))
            except (OSError, zipfile.BadZipFile):
                continue
            with z:
                marks = [n for n in z.namelist() if n.split("/")[-1] == mark]
                if marks:
                    pre = marks[0][:-len(mark)]
                    helper = json.loads(z.read(marks[0]))["helper"]
                    d = "/tmp/round3_boot_" + mark.split(".")[0]
                    os.makedirs(d, exist_ok=True)
                    with open(os.path.join(d, "kaggle_round3.py"), "wb") as f:
                        f.write(z.read(pre + helper))
                    return d
    return None


# the newest code: the small code update (ooa_code) when it is an input, else the kit's own
_d = _helper_dir("ooa_code.json") or _helper_dir("kaggle_kit.json")
if _d is None:
    raise RuntimeError("NO KIT FOUND under /kaggle/input. Right panel: Add Input > Your Datasets > the dataset you "
                     "uploaded from the PC, then run this cell again.")
if _d not in sys.path:
    sys.path.insert(0, _d)
import kaggle_round3 as K
K = importlib.reload(K)
INFO = K.cell_check(HOURS, quota_hours=GPU_HOURS_LEFT)
'''

CELL2 = '''
# 2. Restore: the kit to /kaggle/working/v7 (fast disk), the saved state over it, the Python modules
K.cell_restore()
'''

CELL3 = '''
# 3. Run round 3 (round3_run.py --root /kaggle/working/v7 --hours ... --dtype float32 --gpus <cell 1's count>): it
#    stops by itself in time, and is stopped at the end of its hours if a step overruns, so cell 4 always gets to save
RC = K.cell_run(HOURS, EXTRA, quota_hours=GPU_HOURS_LEFT)
'''

CELL4 = '''
# 4. Save what the next session needs (round3_work in the Output) and say whether round 3 is finished
STATE = K.cell_save()
'''

CELLS = [md(INTRO), code(CELL1), code(CELL2), code(CELL3), code(CELL4)]


def notebook():
    return {"cells": CELLS, "nbformat": 4, "nbformat_minor": 4,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True,
                                    "isInternetEnabled": False, "language": "python", "sourceType": "notebook"}}}


def main():
    OUT.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
