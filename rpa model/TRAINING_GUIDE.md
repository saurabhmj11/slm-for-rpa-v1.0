# Training guide (Colab + your laptop)

Plain steps to train the OOA model again. Everything stays private: this repository, your Google Drive folder
and the models are yours. The notebooks in the repository have the Drive folder **empty** on purpose: paste your
folder id into cell 1 (`SHARED_FOLDER_ID` on Colab, `DRIVE_FOLDER_ID` on the laptop), or use the personal copies
you were sent, which already have it.

| Where | Notebook |
|---|---|
| Colab | `rpa model/training/ooa_nanochat_colab.ipynb` |
| Laptop (Windows, NVIDIA GPU) | `rpa model/ooa_local_pc.ipynb` |

Every new model is tested on the same 139 requests and **installed only if it beats the current one** (the old
model is always kept). Training stops by itself on `nan` and never saves a broken model.

---

## What changed (30 Nov 2026)

- **A Colab SFT run already in progress:** keep it going exactly as before (**1 → 2 → 6 → 6d → 7**). Cells 6/6d keep
  that run's data and cell 7 keeps its settings (also a run started with `SFT_DEVICE_BATCH = 1`). Do not upload new
  data files while it runs. Everything below applies to the **next new run** only.
- **Next new run:** use the new Colab notebook and upload the three data files again (section 1;
  `session_train.jsonl` now has 715 records). Cell 6d then renders with:
  - `GOLD_DROPOUT = 0.2` (was 0.5): fewer rows hide needed actions, close to what retrieval really misses.
  - `VAL_PER_KIND = 40`: a held-out check set per task kind (flow, fix, clarify, rewrite, part, step-builder…).
    **Cell 8** now also prints a per-kind table (right kind / exact actions / format); keep it with the scores.
  - The richer retrieval context (ctx-v2) is the default for new renders. Compare the new model's beginner and set 3
    scores with the current model in cell 8; it is installed only if it is better.
- **Laptop:** unzip the new `ooa_rpa_model_pc.zip` as in section 3. Data on Drive rendered by the old notebook is
  still accepted (no forced re-render).

## 1. Upload the new training data to Drive (once)

Upload these three files from `rpa model/data/extra_sft/` (or from `new_sft_data.zip`) to Drive
**`ooa-nanochat/sft/`**, replacing older copies:

- `decomposition_train.jsonl`: long multi-app business processes broken into steps, plus single-step parts
- `wording_train.jsonl`: Indian English, story-style, voice, Hinglish, typos, short requests, questions for missing details
- `session_train.jsonl`: sign in / connect once, later steps use the session

Keep only one copy of each (delete any `name (1).jsonl`).

## 2. Colab: SFT with the new data (about 4-5 h on a T4, saved every ~20 min)

1. Upload/open the Colab notebook. *Runtime → Change runtime type → GPU* (T4 is fine; L4/A100 are faster).
2. Cell 1: leave the defaults (`PROFILE = "t4"`, `SFT_CHUNKS = 12`, `RESTART_SFT = False`).
3. Run **1 → 2 → 6 → 6d → 7** (skip 3-5: the base model is already on Drive).
   - 6d renders the new files once (10-20 min); it must not print `MISSING … .jsonl`.
   - Cell 7 prints `NEW SFT RUN` and the mixture table lists the three files above.
4. **Session ended?** Run **1 → 2 → 6 → 6d → 7** again (also from your second Google account, if it has Editor
   access to the folder and a shortcut to it in My Drive). Cell 7 prints `CONTINUING … Next: chunk N`.
   Only one session at a time.
5. At the end: `SFT FINISHED` and `all weights are finite (checked)`. Run **cell 8** and keep its result lines
   (set 1/2/3, beginner, modes table). Then *Runtime → Disconnect and delete runtime* to save your hours.

What to watch in cell 7: `loss` is a number (roughly 0.01-0.4, it jumps between files: normal),
`Validation bpb` is a small number, never `nan`. An `OOA SKIP` line means one bad step was skipped: fine.
`OOA NAN STOP`: the chunk stopped without saving; it is retried once automatically.

Leave `RL_V5 = False` (cell 9 prints "Skipped": that is expected).

## 3. Laptop: install / test a Colab model (about 20 min)

1. Unzip the PC package (`ooa_rpa_model_pc.zip`) over your "rpa model" folder (or rename the old folder to
   `rpa model OLD` first; cell 2 copies your models and the `platform` folder over).
2. Cell 1: `MODE = "install"`. Run **1 → 2 → 3 → 6**. Cell 6 prints the scores and which model it installed.
3. Cell 7 starts the assistant with the installed model.

## 4. Laptop: clean base model v6 (about 12-14 h, overnight, GPU only)

Licence-clean pretraining (FineWeb-Edu ODC-By + your own platform material; no ClimbMix), new tokenizer.

1. Measure first (about 15 min). Cell 1: `MODE = "pretrain"`, `PRETRAIN_MEASURE = 30`. Run **1 → 5**.
   Check the `MEASURED: … about H h` line (11-19 h is normal; out of memory → send the output).
2. Real run: `PRETRAIN_MEASURE = 0`, run **1 → 5**. Saved every 200 steps; after any stop run 1 → 5 again.
   Loss starts near 9.7, falls below 5 within a few hundred steps, then slowly.
3. Done when it prints `PRETRAINED: …train_data/base_v6 (step 5760 …)`.

Laptop checklist: plugged in, *Best performance* power mode, airflow, Windows Update restarts paused.

## 5. Laptop: SFT on the clean base (about 4 h)

Cell 1: `MODE = "full"`, `BASE = "v6"`. Run **1 → 6**. SmolTalk is off (licence). Cell 6 tests and installs if better.

## 6. Optional after a good model

| Step | Cell 1 | Time on an RTX 4060 |
|---|---|---|
| Refine on the weak spots | `MODE = "refine"` | about 30 min |
| RL (the platform checker scores answers) | `MODE = "rl"` | about 6 h |
| Finish a Colab SFT run on the laptop | `MODE = "colab"` | about 20 min per 1000 steps |

## 7. v7 (new architecture): laptop first, Colab optional

**What it is.** A new, bigger model shape (C: 16 layers, 71.6M parameters, trained from zero on the same clean data
as v6) where every catalog action is **one token**, so the model cannot misspell an action id and the assistant
locks action choices with a token mask. Round-1 tests on this CPU picked a recipe: SwiGLU, no rotary on every 4th
layer, and a training-only next-next-token head (dropped for serving). Details: `training/v7/DESIGN_V7.md`.
The assistant picks v7 **only** when a model's meta says `"arch": "ooa-v7"`; v6 models keep working exactly as
before. The notebooks stay on v6: v7 runs from commands (in the notebook folder: a new cell with
`!{sys.executable} training/...`, or a terminal opened in the "rpa model" folder).

What is proven on the CPU: every part loads, trains, saves, serves and locks (tiny 4.5M-parameter smoke model; it
is far too small to write valid flows). **Not proven yet:** that v7 beats v6 on quality. That needs the GPU nights
below; stop at the first gate that fails and send its output.

Needs: the v6 pretraining data and tokenizer on the laptop (`local_run/pretrain/base/`, made by section 4 or
downloaded by MODE `"pretrain"`), `train_data/sft_render` (cell 3), and the new package unzipped (section 3).

| Night | Command (from the "rpa model" folder) | Hours (RTX 4060 Laptop) | Gate to pass |
|---|---|---|---|
| 1 | `python training/v7/gpu_confirm.py check` then `... measure` | 5 min | |
| 1 | `python training/v7/gpu_confirm.py run` (baseline vs recipe, 100M tokens each) | 3.7-4.8 h | **recipe**: an `ADOPT` or `DROP` line |
| 2 | `python training/local/pretrain_pc.py --arch v7 --check`, then `--measure 20` | 10 min | **G2**: no out-of-memory, at least about 11,000 tokens/s |
| 2-3 | `python training/local/pretrain_pc.py --arch v7` (resumes after any stop) | 24.7-32.8 h | **G3** at step 500 |
| 4 | `python training/local/train_pc.py --mode full --base v7 --data train_data/sft_render` | 8-10.5 h | |
| 4 | `python training/local/eval_pc.py --run-state local_run/full_v7/state.json` (then again with `--install`) | 1-2 h | **G4** |

- **Recipe (night 1).** `gpu_confirm.py` trains the same shape twice from zero on your own rows and text, at the same
  budget: the old defaults and the recipe, then prints a table (flow action accuracy E1/E2, answer loss, JSON
  accuracy, generated flows) and one line: `ADOPT RECIPE` → go on with the default commands below; `DROP RECIPE` →
  it prints the next run (one option dropped at a time; the finished arms are reused), and the final
  `RECIPE TO USE` goes into `--v7-opts`. Out of memory: add `--micro 1`. Less time: `--hours 4` sizes the budget to
  fit (it measures first). Saved per arm in `local_run/v7_confirm/`: a stop loses at most the arm in progress.
- **G2** (fit and speed): `--measure 20` prints the real tokens/s and hours. Below about 11,000 tokens/s (70% of
  the predicted 16,100 for the recipe) or out of memory: add `--device-batch 1`; still failing: send the output
  (plan B is the smaller shape B, `--v7-shape B`, about 18-23 h).
- **G3** (the shared table works): at step 500, `Validation bpb` in `local_run/pretrain_v7/pretrain.log` must be at
  most the v6 value at step 500 in `local_run/pretrain/pretrain.log` (both runs use 262,144 tokens per step). If it is
  higher, stop and send both lines.
- **G4** (quality): `eval_pc.py` scores the v7 model and the installed one on the same requests: v7 must be at least
  as good on flows right, verified flows and the beginner set, at most about 3 s per flow on your PC. It installs
  only with `--install` and only if better; the old model is kept.
- **G5** (new actions): not automated yet; it is measured after G4 (actions held out of training must still be
  chosen at least 60% of the time).

**Colab instead of the laptop (recipe night only; also the way to run it on a PC with no NVIDIA GPU).** Prefer an L4
or A100 runtime (bfloat16). A T4 works in float16 but is slower: run one arm per session, as below. Upload
`ooa_rpa_model_pc.zip` to Drive's `ooa-nanochat/`. Plain text comes from one public nanochat text shard (the v6
notebook builds its shards inside the Colab machine, not on Drive); the tokenizer is the one the current model
uses (Drive `nanochat_base/tokenizer`, 16,384 tokens). Cell 1 (every session):

```
from google.colab import drive; drive.mount("/content/drive")
D = "/content/drive/MyDrive/ooa-nanochat"
!pip -q install rustbpe tiktoken filelock pyarrow
!unzip -q -o {D}/ooa_rpa_model_pc.zip -d /content/pc
!git clone -q https://github.com/karpathy/nanochat /content/nanochat && cd /content/nanochat && git checkout -q 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd
!mkdir -p /content/text && wget -q -nc -P /content/text https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main/shard_00000.parquet
G = f'"/content/pc/rpa model/training/v7/gpu_confirm.py" --rpa "/content/pc/rpa model" --nanochat /content/nanochat --rows {D}/sft_render/*_train.jsonl {D}/sft_render/train_flows.jsonl --text /content/text/shard_00000.parquet --tokenizer {D}/nanochat_base/tokenizer --work {D}/v7_confirm'
!python {G} check
```

Cell 2, L4 / A100 (both arms in one session): `!python {G} run --hours 6`

Cell 2, T4: first session `!python {G} run --arms baseline --hours 4`. It prints `budget ... NNN M tokens per arm
(pass --tokens N ...)`: write N down. Second session (cell 1 again, then) `!python {G} run --arms recipe --tokens N`,
then `!python {G} compare --tokens N`.

**What to send back:** `local_run/v7_confirm/report.txt` and `report.json` (on Colab: Drive `ooa-nanochat/v7_confirm/`),
the `--measure 20` output (G2), the two `Validation bpb` lines at step 500 (G3), and the `eval_pc.py` result lines (G4).

## Troubleshooting

| You see | Do |
|---|---|
| `MISSING in Drive sft/ … .jsonl` (6d) | upload that file to `ooa-nanochat/sft/`, run 6d again |
| `NEW SFT RUN` when you expected `CONTINUING` | stop: the session sees a different Drive folder (check cell 2's folder line) |
| Drive full | empty Drive's trash (deleted chunks still count), run cell 7 again |
| `STOPPED … rerunning will not help` | send the last 30 lines of the cell |
| `NOT TESTED, NOT INSTALLED: … nan` | the model is broken; it was not installed; your old model stays |
| Colab "runtime may last N hours" < 1 h | let the current chunk finish, then disconnect; continue later |

## Licences (keep with the product)

- FineWeb-Edu (clean base): ODC-By 1.0, also subject to the Common Crawl Terms of Use: keep the attribution line
  from `training/pretrain/DATA_CARD.md`.
- The current (old) base was pretrained on ClimbMix (CC BY-NC 4.0, non-commercial): the clean base replaces it.
- SmolTalk rows (old SFT mix) carry Llama 3.1 licence conditions: off for the clean base (`SMOLTALK_ROWS = 0`).
- Some training examples were written with an AI assistant; have counsel confirm its terms for your use.
