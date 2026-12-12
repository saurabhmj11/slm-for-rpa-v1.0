"""Write launch/round3_colab.ipynb: round 3 on Google Colab (the laptop's RUN_ROUND3.ps1 as notebook cells, one
step each, run by training/local/colab_round3.py). No Drive id or other private value goes in: the v7 folder is named
by its path under My Drive, typed in cell 1.
    python training/local/launch/make_round3_colab.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/saurabhmj11/slm-for-rpa-v1.0"
BRANCH = "claude/lucid-edison-n97gc4"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text, title=None):
    meta = {"cellView": "form"} if title else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


STEP = '!python "{CODE}/training/local/colab_round3.py" {step} --drive-kit "{DRIVE_KIT}"{extra}'


def step(name, extra=""):
    return STEP.format(CODE="{CODE}", DRIVE_KIT="{DRIVE_KIT}", step=name, extra=extra)


cells = [
    md("""
# Round 3 on Google Colab

The laptop's round-3 kit (`RUN_ROUND3.ps1`) as notebook cells: make the job and split data, train recipe **3jobs**,
score it against the installed model (job by job, steady, twice), install it when it wins by the margin in both runs.

**Before you start**
1. Runtime > Change runtime type > **T4 GPU** > Save.
2. The whole v7 folder (the one that holds `rpa model`) must be on your Google Drive. Type its path in cell 1.
3. Run the cells **in order**, one at a time. Keep this tab open (free Colab stops a session that looks idle).

**When the session ends** (idle, time limit, no GPU left today): open the notebook again and run every cell from the
top. Each step carries on where it stopped: the training run, the scores and the data are kept on Drive.

Time on a free T4 (float32): data about 1-2 h, training about 5-8 h over several sessions (each chunk is saved),
scoring about 4-6 h (saved as it goes). The split test (cell 9) is optional.

At the end: download `round3_results.zip` (next to the v7 folder on Drive) and upload it to Claude.
"""),
    code('''
#@title 1. Settings
DRIVE_KIT = "/content/drive/MyDrive/v7_kit/v7_laptop_kit"  #@param {type:"string"}
MARGIN = 5  #@param {type:"integer"}
NO_INSTALL = False  #@param {type:"boolean"}
RUN_SPLIT_TEST = False  #@param {type:"boolean"}
WORKERS = 2  #@param {type:"integer"}
CODE = "/content/code/rpa model"
print("v7 folder on Drive:", DRIVE_KIT)
''', title=True),
    code(f'''
#@title 2. Connect Drive and download the latest code
from google.colab import drive
drive.mount("/content/drive")
import os, subprocess
if os.path.isdir("/content/code/.git"):
    subprocess.run(["git", "-C", "/content/code", "pull", "-q"], check=False)
else:
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "{BRANCH}", "{REPO}", "/content/code"], check=True)
print(subprocess.run(["git", "-C", "/content/code", "log", "--oneline", "-1"], capture_output=True, text=True).stdout)
''', title=True),
    code('''
#@title 3. Install what the code needs
import subprocess, sys, tomllib
pkgs = ["tiktoken", "regex", "jsonschema", "psutil", "openpyxl"]
pp = f"{DRIVE_KIT}/rpa model/nanochat/pyproject.toml"
if os.path.exists(pp):      # nanochat's own packages, except torch (Colab's own torch is kept)
    deps = tomllib.load(open(pp, "rb")).get("project", {}).get("dependencies", [])
    pkgs += [d for d in deps if not d.lower().replace(" ", "").startswith("torch")]
failed = [p for p in pkgs if subprocess.run([sys.executable, "-m", "pip", "install", "-q", p]).returncode != 0]
print("installed" + (f"; NOT installed: {failed}" if failed else ""))
''', title=True),
    code('#@title 4. Check what is on Drive and the GPU\n' + step("check"), title=True),
    code('#@title 5. Copy the v7 folder to Colab and add the round-3 code (every new session)\n'
         + step("prepare", ' --code "{CODE}"'), title=True),
    code('#@title 6. Round-3 data (job rows, split rows, earlier rounds rendered again)\n'
         + step("data", " --workers {WORKERS}"), title=True),
    code('#@title 7. Train recipe 3jobs (resumes from the last saved chunk)\n' + step("train"), title=True),
    code('#@title 8. Score against the installed model and install when better\n'
         'NOI = " --no-install" if NO_INSTALL else ""\n'
         + step("score", ' --margin {MARGIN} --workers {WORKERS}{NOI}'), title=True),
    code('#@title 9. Split test (optional: tick RUN_SPLIT_TEST in cell 1)\n'
         'if RUN_SPLIT_TEST:\n    ' + step("split", " --workers {WORKERS}") + '\nelse:\n    print("skipped")', title=True),
    code('#@title 10. Pack the report (round3_results.zip on Drive)\n' + step("pack"), title=True),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = HERE / "round3_colab.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(out)
