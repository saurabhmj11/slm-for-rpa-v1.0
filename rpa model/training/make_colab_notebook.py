"""Generate ooa_nanochat_colab.ipynb: one Colab notebook, nanochat pretrain -> OOA SFT -> eval.
Run:  python make_colab_notebook.py   (writes next to this file)
"""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
files = {
    "build_catalog.py": (H.parent / "data/catalog/build_catalog.py").read_text(encoding="utf-8"),
    "build_sft_data.py": (H / "build_sft_data.py").read_text(encoding="utf-8"),
    "ooa_task.py": (H / "ooa_task.py").read_text(encoding="utf-8"),
    "gen_flows.py": (H / "gen_flows.py").read_text(encoding="utf-8"),
    "ooa_reward.py": (H / "ooa_reward.py").read_text(encoding="utf-8"),
    "ooa_rl_task.py": (H / "ooa_rl_task.py").read_text(encoding="utf-8"),
    "rl_setup.py": (H / "rl_setup.py").read_text(encoding="utf-8"),
    "gen_targeted.py": (H / "gen_targeted.py").read_text(encoding="utf-8"),
    "gen_long.py": (H / "gen_long.py").read_text(encoding="utf-8"),
    "gen_clarify.py": (H / "gen_clarify.py").read_text(encoding="utf-8"),
    "gen_beginner.py": (H / "gen_beginner.py").read_text(encoding="utf-8"),
    "eval/beginner_requests.jsonl": (H.parent / "eval/beginner_requests.jsonl").read_text(encoding="utf-8"),
    "eval/plain_requests.jsonl": (H.parent / "eval/plain_requests.jsonl").read_text(encoding="utf-8"),
    "eval/plain_requests_2.jsonl": (H.parent / "eval/plain_requests_2.jsonl").read_text(encoding="utf-8"),
    "eval/plain_requests_3.jsonl": (H.parent / "eval/plain_requests_3.jsonl").read_text(encoding="utf-8"),
    "ooa_self_improve.py": (H / "ooa_self_improve.py").read_text(encoding="utf-8"),
    "ingest_feedback.py": (H / "ingest_feedback.py").read_text(encoding="utf-8"),
    "autoresearch/constants.py": (H / "autoresearch/constants.py").read_text(encoding="utf-8"),
    "autoresearch/recipe.py": (H / "autoresearch/recipe.py").read_text(encoding="utf-8"),
    "autoresearch/loop.py": (H / "autoresearch/loop.py").read_text(encoding="utf-8"),
    "autoresearch/run_experiment.py": (H / "autoresearch/run_experiment.py").read_text(encoding="utf-8"),
    "autoresearch/ooa_eval_frozen.py": (H / "autoresearch/ooa_eval_frozen.py").read_text(encoding="utf-8"),
    "retrieval.py": (H / "retrieval.py").read_text(encoding="utf-8"),
    "repair.py": (H / "repair.py").read_text(encoding="utf-8"),
    "data_filter.py": (H / "data_filter.py").read_text(encoding="utf-8"),
    "ooa_format.py": (H / "ooa_format.py").read_text(encoding="utf-8"),
    "render_dataset.py": (H / "render_dataset.py").read_text(encoding="utf-8"),
    "kind_eval.py": (H / "kind_eval.py").read_text(encoding="utf-8"),
    "sft_setup.py": (H / "sft_setup.py").read_text(encoding="utf-8"),
    "sft_chunks.py": (H / "sft_chunks.py").read_text(encoding="utf-8"),
    "safety.py": (H / "safety.py").read_text(encoding="utf-8"),
    "model_backend.py": (H.parent / "assistant/model_backend.py").read_text(encoding="utf-8"),
    "constrained.py": (H.parent / "assistant/constrained.py").read_text(encoding="utf-8"),
    "serving/ooa_server.py": (H.parent / "serving/ooa_server.py").read_text(encoding="utf-8"),
    "serving/backends.py": (H.parent / "serving/backends.py").read_text(encoding="utf-8"),
    "serving/step_builder.py": (H.parent / "serving/step_builder.py").read_text(encoding="utf-8"),
    "flow_check.py": (H.parent / "eval/flow_check.py").read_text(encoding="utf-8"),
    "plain_requests.jsonl": (H.parent / "eval/plain_requests.jsonl").read_text(encoding="utf-8"),
    "plain_requests_2.jsonl": (H.parent / "eval/plain_requests_2.jsonl").read_text(encoding="utf-8"),
    "plain_requests_3.jsonl": (H.parent / "eval/plain_requests_3.jsonl").read_text(encoding="utf-8"),
    "beginner_requests.jsonl": (H.parent / "eval/beginner_requests.jsonl").read_text(encoding="utf-8"),
    "beginner_score.py": (H.parent / "eval/beginner_score.py").read_text(encoding="utf-8"),
    "base_setup.py": (H / "pretrain/base_setup.py").read_text(encoding="utf-8"),
}
# cell 3 with PROFILE "v6" (the clean base model): the data builder, its helpers and the eval sets it keeps out
files_v6 = {n: files[n] for n in ("ooa_format.py", "retrieval.py", "sft_setup.py", "base_setup.py")}
files_v6["pretrain_data.py"] = (H / "pretrain/pretrain_data.py").read_text(encoding="utf-8")
for _f in sorted((H.parent / "eval").glob("*.jsonl")) + [H.parent / "eval/beginner_score.py"]:
    files_v6["eval/" + _f.name] = _f.read_text(encoding="utf-8")

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md("""
# OOA model with nanochat: pretrain, then train on our use case

Runs on a free Colab GPU (T4). Order: **Cell 1 config -> Cell 2 setup -> Cells 3-5 pretrain -> Cells 6-8 OOA training and test**.
Everything is saved to your Google Drive, so if Colab disconnects, reconnect and **run all cells again**: finished steps are
skipped and pretraining resumes from the last checkpoint.

**Every new session during the OOA training (cell 7): run 1 -> 2 -> 6 -> 6d -> 7. It continues.** A free session ends
after 2-5 hours, and the OOA training takes about 4-5 hours on a T4, so it is trained in pieces (`SFT_CHUNKS`, cell 1:
12 pieces of about 20 minutes), each saved to Drive. Cells 6 and 6d see that Drive already has the data and only write
the code files (a few seconds); cell 7 continues with the next piece. A disconnect loses at most the piece in progress.

Set Runtime -> Change runtime type -> GPU first. Start with `PROFILE = "smoke"` (about 15 minutes) to check the whole pipeline,
then switch to `"t4"` for the real run.

**Clean base model (v6)**: `PROFILE = "v6"` pretrains a new base on commercially usable text only (FineWeb-Edu,
ODC-By 1.0, + the platform's own docs, code, catalog and rendered rows; no ClimbMix, which is non-commercial) with its
own tokenizer, into a separate Drive folder `nanochat_base_v6` (the current `nanochat_base` is never touched). Same
model and recipe as the PC notebook's MODE "pretrain" (`training/pretrain/base_setup.py`): d8, window 2048, 1.5B
tokens, about 12-16 h on a T4 = several sessions (it resumes; saved every 100 steps, about 12 min). The PC (RTX 4060)
is the better place for it. Cells 7-8 then train and test on it (`BASE`, cell 1).

Honest expectations: a free T4 pretrains a small model (tens of millions of parameters, a few hundred million tokens).
It will learn English structure and JSON well enough to be fine-tuned, but it is not a strong general model.
This notebook was written without a GPU to test on, so if a cell errors, send me the error text.
""")

code('''
#@title 1. Config
PROFILE = "t4"             # "t4" = real free-Colab run, "smoke" = quick pipeline check (tiny model), "a100" = Colab Pro (A100/L4),
                           # "v6" = the clean base model (cells 3-4: FineWeb-Edu + domain text, own tokenizer, Drive nanochat_base_v6)
BASE = "auto"              # the base model cells 5-13 use: "current" (Drive nanochat_base) or "v6" (nanochat_base_v6);
                           # "auto": "v6" when PROFILE is "v6", else "current"
DRIVE_DIR = "/content/drive/MyDrive/ooa-nanochat"   # checkpoints, data and tokenizer live here
SHARED_FOLDER_ID = ""      # optional: Drive ID of the ooa-nanochat folder shared from another Google account (from its link)
NANOCHAT_COMMIT = "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd"   # version this notebook was written against
PLATFORM_REPO = "https://github.com/OneOfficeautomation-Private-Limited/OneOfficeAutomation-Platform"
VOCAB_SIZE = 16384         # tokenizer size (nanochat default is 32768; smaller suits a small model)

PROFILES = {
  #           depth, seq, device_batch, total_batch_tokens, target_tokens, data_shards, tok_chars
  "smoke": dict(depth=4,  seq=512,  dbs=16, total_batch=16384,  tokens=5_000_000,    shards=2, tok_chars=100_000_000),
  "t4":    dict(depth=8,  seq=1024, dbs=8,  total_batch=65536,  tokens=300_000_000,  shards=8, tok_chars=500_000_000),
  "a100":  dict(depth=12, seq=2048, dbs=16, total_batch=262144, tokens=1_000_000_000,shards=16,tok_chars=1_000_000_000),
  # the clean base: cells 3-4 take every setting from base_setup.PROFILES["t4"] (the same model as the PC's "pc")
  "v6":    dict(depth=8,  seq=2048, dbs=4,  total_batch=262144, tokens=1_509_949_440,shards=0, tok_chars=2_000_000_000),
}
P = PROFILES[PROFILE]
NUM_ITERS = P["tokens"] // P["total_batch"]

# SFT (training on our use case)
SFT_SEQ = 4096             # context window in tokens for SFT (was 2048): long flows fit whole instead of in parts
SFT_DEVICE_BATCH = 2       # rows per GPU pass; 2 x 4096 = the same tokens as 4 x 2048. If the T4 runs out of memory, use 1:
                           # an optimizer step still reads SFT_TOKENS_PER_STEP (8 passes of 1 row instead of 4 of 2), so
                           # the plan, the data and the schedule stay the same, only slower. Set it before a run starts:
                           # a run in progress keeps the value it started with (cell 7 says so; RESTART_SFT starts over)
SFT_TOKENS_PER_STEP = SFT_SEQ * 2 * 4    # tokens per optimizer step (4096 x 2 rows x 4 micro-batches), whatever SFT_DEVICE_BATCH
ROW_CHARS = 6500 * SFT_SEQ // 2048    # longest training row in characters (filter and render)
ROW_TOKENS = SFT_SEQ - 28             # longest training row in estimated tokens (render)
SFT_EPOCHS = 2 if PROFILE == "smoke" else 6      # only for the old cells 10 and 12 (cell 7 now plans the mixture by budget)
NATURAL_REPEAT = 5         # passes over sft/natural_train.jsonl per epoch, if that file is in Drive (everyday wording)
CORE_REPEAT = 5            # passes over sft/core_train.jsonl per epoch, if in Drive (everyday requests for the 65 most used actions)
REBUILD_DATA = False       # cell 6 reuses the generated flows already in Drive (saves time); True = generate them again
FLOW_REPEAT = 5            # real flows repeated per pass; was 15, which made the model recite whole training flows (memorising)
SYNTH_TRAIN = 1500 if PROFILE == "smoke" else 30000   # generated flows (no LLM), see gen_flows.py
SYNTH_EVAL = 20            # unseen generated flows scored by exact action sequence
SYNTH_PATTERN = 2000 if PROFILE == "smoke" else 12000   # long, multi-toolkit flows following real-flow patterns (gen_flows.real_patterns)
# Reinforcement layer (cell 9: RL with the platform checker as the reward, in the current plan + compact-flow format)
RL_V5 = False              # False until the v5 SFT model (cell 7) has finished and cell 8 has scored it. Then set True and
                           # run cells 9, 9b and 8: RL continues that SFT model (chatrl_checkpoints) and cell 8 tests the RL
                           # model; keep it only if cell 8 scores it better than the SFT model
RL_STEPS = 20 if PROFILE == "smoke" else 200       # optimizer steps: estimated about 3 h per 100 steps on a T4 (range
                           # 2-6.5 h; cell 9 prints it), saved every RL_EVERY steps and resumed after a disconnect
RL_PROMPTS = 60 if PROFILE == "smoke" else 2400    # fresh requests with a gold answer (never in SFT data or tests)
RL_SAMPLES = 8             # answers per request, scored by the checker; the group's mean is the baseline
RL_EXAMPLES_PER_STEP = 2 if PROFILE == "smoke" else 8   # requests per optimizer step
RL_DEVICE_BATCH = 2        # answers per training pass (2 x 4096 tokens, as SFT); 1 if the T4 runs out of memory
RL_MAX_NEW = 1536          # new tokens per answer at most (the window's rest when less): the longest gold answers ~1,100
RL_EVERY = 10 if PROFILE == "smoke" else 25        # evaluate on the held-out RL requests and save every N steps
RL_LR_FRAC = 0.02          # learning rate as a share of nanochat's base rates (its RL default 0.05 moves a 75M model fast)
RL_SEED = 1123             # generator seed of the RL requests (the SFT data used 1-41)
REBUILD_RL_DATA = False    # True: make the RL requests again (they are rebuilt anyway when sft_render changes)
SELF_IMPROVE_ROUNDS = 2
SI_PROMPTS = 20 if PROFILE == "smoke" else 100     # fresh requests per self-improvement round
SI_SAMPLES = 8
EVAL_SOURCE = "sft"        # which model the test cell loads: "sft" or "rl"
SFT_ITERS = 400 if PROFILE == "smoke" else 48000           # counted in MICRO-batches (4 per optimizer step): 48000 = 12000 steps, about 3.5-4.5 h on a T4 (v4: 8000 steps in about 2.5-3 h)
SFT_STEPS = SFT_ITERS // 4                                   # optimizer steps (--total-batch-size = 4 micro-batches)
SFT_CHUNKS = 2 if PROFILE == "smoke" else 12   # cell 7 trains in this many pieces, each saved to Drive (model + optimizer state,
                           # about 1 GB; the last two are kept): 12000 steps / 12 = 1000 steps per piece, about 20 min on a T4
                           # (+1-2 min loading each). A session that ends loses at most the piece in progress; in a new session
                           # run 1 -> 2 -> 6 -> 6d -> 7 and cell 7 continues with the next piece, same settings, same schedule.
                           # Fewer pieces = less loading; more = less lost per disconnect. Fixed for a run once it started.
                           # Drive space: about 3 GB free while a piece is saved. Deleted pieces go to Drive's TRASH and
                           # still count (about 10 GB over a run): empty the trash if Drive gets full (cell 7 says so)
RESTART_SFT = False        # True: cell 7 throws the SFT run in progress away and starts a new one (needed when settings or the
                           # data changed in the middle of a run; cell 7 says so). Used once: a run it started is never
                           # restarted by it again, so leaving it on cannot throw away the next session's progress.
                           # With it on, cells 6 / 6d make the data again when its inputs changed (run 1 -> 2 -> 6 -> 6d -> 7)
FORCE_DATA = False         # cells 6 / 6d skip their work when Drive already has the data for the same inputs (and while an
                           # SFT run is in progress on it). True: build and render it again (from the newest platform)
ANSWER_FORMAT = "compact"  # cell 6d: answers carry only what the model decides (no variables list, step ids or descriptions);
                           # the server and cell 8 rebuild the full flow (ooa_format.expand_flow). "full" = the old answers
THINK_FILES = ()           # cell 6d: files whose answers think first (Understand / Facts / Missing / Steps / Check, then the
                           # flow or the question; render_dataset.py --think), e.g. ("v5_train.jsonl", "session_train.jsonl")
                           # or ("all",); () = plan-first answers only. Train a mix only on a fresh SFT (the server reads
                           # it from render_report.json and gives such a model's parts a thinking start)
GOLD_DROPOUT = 0.2         # cell 6d: share of flow rows whose context misses 20-45% of the needed actions (retrieval misses
                           # them at serving too: 11-15% of requests with the ctx-v2 context, 51% of whole business
                           # processes; ooa_format.GOLD_DROPOUT). Was 0.5 (half the rows guessed actions from memory):
                           # data rendered with 0.5 is still used by a run in progress on it; a NEW render uses this.
                           # 0 = the needed actions are always listed (the old data)
VAL_PER_KIND = 40          # cell 6d: rows of each task kind (flow, fix, clarify, rewrite, part, step-builder part, think,
                           # reply) held out of training into sft_render/val_kinds.jsonl (never trained on): cell 7's
                           # validation loss reads them, cell 8 scores them per kind. 0 = no such set
VAL_KIND_EVAL = 10         # cell 8: how many of each kind it generates and scores (about 2-5 s each on a T4)
OLD_FORMAT_CELLS = False   # cells 10-13 (self-improvement, autoresearch, whole-assistant demo) still use plain prompts and
                           # plain-JSON answers capped at 1024 tokens: they must not run against a model trained on the new
                           # format, so they are off. True runs them anyway (only for a model trained on the old format)
CLEAN_DATA = True          # cell 6 runs the strict data filter (sft/ -> sft_clean/) and cell 7 trains on the cleaned data
SCEN_REPEAT = 15           # whole business processes are long and few: weight them 3x the other files (CORE_REPEAT)
RENDER = True              # cell 6d writes the data in the plan-first format with retrieval context (sft_render/); cell 7 trains on it
NEW_FILES = {"long_train.jsonl": 15, "business2_train.jsonl": 15, "targeted_train.jsonl": 8,   # new files in Drive sft/
             "fix_train.jsonl": 5, "clarify_train.jsonl": 5,                                     # -> times per epoch
             "beginner_train.jsonl": 4,   # beginner wording: answers start "Clear request: ..." (gen_beginner.py)
             "v5_train.jsonl": 5,         # v5: business words -> steps, which app / action, natural Hinglish & voice, asking
             "session_train.jsonl": 5,    # connect / sign in once, later steps use the session (platform sessions, new actions)
             "decomposition_train.jsonl": 4,   # long multi-app processes with glue steps + step-builder parts
             "wording_train.jsonl": 3,    # Indian English, story, voice, Hinglish, typos, short; asking for a missing detail
             "dataflow_train.jsonl": 4}   # wired multi-step flows, real conditions, retries, DocFlow / enterprise processes
ASSISTANT_EVAL = True      # cell 8 also scores the full assistant (real action names only, repair, loop guard), as users get it
MODE_EVAL = True           # cell 8 also scores the assistant's modes (fast / smart / ultra / auto: serving/ooa_server.MODES)
SMOLTALK_ROWS = 3000       # a little general chat data mixed in so the model still talks; 0 = OOA data only
BASE_NOW = ("v6" if PROFILE == "v6" else "current") if BASE == "auto" else BASE
if BASE_NOW == "v6":
    SMOLTALK_ROWS = 0      # the clean base stays clean: SmolTalk is largely another model's output (that licence's naming and
                           # notice terms), see training/pretrain/DATA_CARD.md; set a number here only after a review
MAX_FLOW_CHARS = 9000 * SFT_SEQ // 2048   # skip training flows longer than this (about SFT_SEQ tokens)
print(PROFILE, P, "iterations:", NUM_ITERS)
print("SFT settings -> SYNTH_TRAIN:", SYNTH_TRAIN, "| SFT steps:", SFT_STEPS, f"({SFT_ITERS} micro-batches)", "| window:", SFT_SEQ,
      "| answers:", ANSWER_FORMAT, "| gold dropout:", GOLD_DROPOUT, "| CLEAN_DATA:", CLEAN_DATA)
''')

code('''
#@title 2. Setup: GPU, Drive, nanochat, dependencies
import os, subprocess, sys, torch, glob
assert torch.cuda.is_available(), "No GPU. Runtime -> Change runtime type -> GPU"
cap = torch.cuda.get_device_capability()
print(torch.cuda.get_device_name(0), "compute capability", cap)
from google.colab import drive
drive.mount("/content/drive")
# a folder shared from another Google account is reached by its ID (needs "Add shortcut to My Drive" once in this account)
if SHARED_FOLDER_ID:
    hits = glob.glob(f"/content/drive/.shortcut-targets-by-id/{SHARED_FOLDER_ID}/**/nanochat_base/base_checkpoints", recursive=True)
    if hits:
        DRIVE_DIR = os.path.dirname(os.path.dirname(hits[0]))
    print("shared folder:", DRIVE_DIR if hits else "NOT FOUND, using " + DRIVE_DIR)
os.makedirs(DRIVE_DIR, exist_ok=True)
os.environ["NANOCHAT_BASE_DIR"] = DRIVE_DIR + ("/nanochat_base_v6" if BASE_NOW == "v6" else "/nanochat_base")  # checkpoints, tokenizer, data, all persistent
print("base model folder:", os.environ["NANOCHAT_BASE_DIR"], f"(BASE {BASE_NOW})")
# T4 has no bf16: use fp16 with loss scaling (supported by nanochat). If you see NaN losses, set "float32" (slower).
os.environ["NANOCHAT_DTYPE"] = "bfloat16" if cap >= (8, 0) else "float16"
os.environ["OMP_NUM_THREADS"] = "1"
print("compute dtype:", os.environ["NANOCHAT_DTYPE"])

# nanochat at the pinned commit; a folder left half-downloaded by an earlier failed clone is removed and cloned again
import shutil
if not (os.path.exists("/content/nanochat/.git") and os.path.exists("/content/nanochat/scripts/chat_sft.py")):
    if os.path.exists("/content/nanochat"):
        print("nanochat folder is incomplete - downloading it again")
        shutil.rmtree("/content/nanochat", ignore_errors=True)
    !git clone -q https://github.com/karpathy/nanochat /content/nanochat
!cd /content/nanochat && (git cat-file -e {NANOCHAT_COMMIT} 2>/dev/null || git fetch -q origin) && git checkout -q -f {NANOCHAT_COMMIT} && git log -1 --oneline
assert os.path.exists("/content/nanochat/tasks") and os.path.exists("/content/nanochat/scripts/chat_sft.py"), \
    "nanochat did not download (GitHub not reachable?). Run this cell again; if it repeats, send the output."
# Keep Colab's own torch; install only nanochat's other dependencies
!pip -q install rustbpe tiktoken kernels filelock pyarrow psutil requests wandb jsonschema
%cd /content/nanochat
''')

md("## Pretraining (general language, on nanochat's web-text dataset)")

code('''
#@title 3. Download pretraining data and train the tokenizer (skipped if already done)
tok_pkl = os.path.join(os.environ["NANOCHAT_BASE_DIR"], "tokenizer", "tokenizer.pkl")
if PROFILE != "v6":
    !python -m nanochat.dataset -n {P["shards"]}
    if not os.path.exists(tok_pkl):
        !python -m scripts.tok_train --max-chars={P["tok_chars"]} --vocab-size={VOCAB_SIZE}
        !python -m scripts.tok_eval
    else:
        print("tokenizer already trained:", tok_pkl)
else:
    # The clean base (v6). The shards live on this machine's disk (/content/v6base, about 3 GB), not on Drive: they are
    # rebuilt in about 10-15 min each session, identical every time (pinned FineWeb-Edu revision, the platform commit
    # and the rendered rows of the first session, kept on Drive), and checked against the first session's manifest so
    # a resumed run reads exactly the data it started on. Tokenizer and checkpoints are on Drive (nanochat_base_v6).
    import json, shutil, subprocess, sys
    FILES_V6 = %s
    for name, text in FILES_V6.items():
        os.makedirs(os.path.dirname(f"/content/ooa/{name}"), exist_ok=True)
        open(f"/content/ooa/{name}", "w", encoding="utf-8").write(text)
    sys.path.insert(0, "/content/ooa")
    import importlib, base_setup as B
    importlib.reload(B)
    V6 = os.environ["NANOCHAT_BASE_DIR"]
    V6_LOCAL = "/content/v6base"
    for d in ("tokenizer", "base_checkpoints"):
        os.makedirs(f"{V6}/{d}", exist_ok=True)
    os.makedirs(V6_LOCAL, exist_ok=True)
    for d in ("tokenizer", "base_checkpoints"):          # nanochat reads one base folder: link Drive's parts into it
        if not os.path.islink(f"{V6_LOCAL}/{d}"):
            os.symlink(f"{V6}/{d}", f"{V6_LOCAL}/{d}")
    # the platform at the commit of the first session (its docs and code are part of the data)
    _pc_f = f"{V6}/platform_commit.txt"
    if not os.path.exists("/content/platform_v6/.git"):
        !git clone -q {PLATFORM_REPO} /content/platform_v6
    if os.path.exists(_pc_f):
        _pc = open(_pc_f).read().strip()
        !cd /content/platform_v6 && git checkout -q {_pc}
    else:
        _pc = subprocess.run(["git", "-C", "/content/platform_v6", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        open(_pc_f, "w").write(_pc)
    print("platform for the domain text:", _pc)
    # the rendered rows of the first session (Drive sft_render may be rendered again later)
    if not os.path.exists(f"{V6}/domain_render/val.jsonl"):
        assert os.path.exists(f"{DRIVE_DIR}/sft_render/val.jsonl"), "no Drive sft_render: run cells 6 and 6d once first"
        shutil.copytree(f"{DRIVE_DIR}/sft_render", f"{V6}/domain_render", dirs_exist_ok=True)
    P6 = dict(B.PROFILES["t4"], dbs=B.device_batch(torch.cuda.get_device_properties(0).total_memory / 2**30, 2048))
    _need = B.train_chars_for(P6)
    _cat = f"{V6}/domain_render/catalog.jsonl"
    print(f"building {_need / 1e9:.2f}B characters of shards in {V6_LOCAL}/base_data_climbmix ...")
    !python /content/ooa/pretrain_data.py --out {V6_LOCAL}/base_data_climbmix --train-chars {_need} --platform /content/platform_v6 --render {V6}/domain_render --catalog {_cat} --eval-dir /content/ooa/eval --repeat-scale {P6["repeat_scale"]} --shard-chars {P6.get("shard_chars", 250000000)}
    _man = json.load(open(f"{V6_LOCAL}/base_data_climbmix/manifest.json"))
    _sig = [x["sha256"] for x in _man["shards"]] + [_man["val"]["sha256"]]
    if os.path.exists(f"{V6}/data_manifest.json"):
        _old = json.load(open(f"{V6}/data_manifest.json"))
        _osig = [x["sha256"] for x in _old["shards"]] + [_old["val"]["sha256"]]
        _n = min(len(_osig), len(_sig)) - 1                  # the train shards both have, and the val shard
        if _osig[:_n] != _sig[:_n] or _osig[-1] != _sig[-1]:
            raise SystemExit("the shards built now differ from the ones this pretraining started on (data_manifest.json "
                             "on Drive): a resumed run would read other data. Send this output; to start the v6 "
                             "pretraining over, delete Drive nanochat_base_v6.")
    shutil.copy(f"{V6_LOCAL}/base_data_climbmix/manifest.json", f"{V6}/data_manifest.json")
    for _f in ("DATA_CARD.md", "data_card.json"):
        shutil.copy(f"{V6_LOCAL}/base_data_climbmix/{_f}", f"{V6}/{_f}")
    if not os.path.exists(tok_pkl):
        !cd /content/nanochat && NANOCHAT_BASE_DIR={V6_LOCAL} python -m scripts.tok_train --max-chars={B.TOK_MAX_CHARS} --vocab-size={B.VOCAB} 2>&1 | grep -v Progress
        B.tokenizer_card(f"{V6}/tokenizer", [f"{V6}/domain_render"], name="v6", extra={"trained_chars": B.TOK_MAX_CHARS, "from": "colab"})
    else:
        print("tokenizer already trained:", tok_pkl, B.read_card(f"{V6}/tokenizer"))
''' % json.dumps(files_v6))

code('''
#@title 4. Pretrain (resumes automatically after a disconnect)
import glob, re
ckpt_dir = os.path.join(os.environ["NANOCHAT_BASE_DIR"], "base_checkpoints", f"d{P['depth']}")
steps = sorted(int(re.search(r"model_(\\d+)\\.pt", f).group(1)) for f in glob.glob(ckpt_dir + "/model_*.pt"))
resume = f"--resume-from-step={steps[-1]}" if steps else ""
if PROFILE == "v6":
    # base_train from the pinned commit, patched by base_setup.py: NaN guard (a loss / validation that is not a number
    # stops the run before anything broken is saved), the newest 2 checkpoints kept, the tokenizer's sha1 recorded
    sys.path.insert(0, "/content/ooa")
    import base_setup as B, sft_setup as _T4
    !cd /content/nanochat && git show {NANOCHAT_COMMIT}:scripts/base_train.py > /tmp/base_train_pinned.py
    open("/content/nanochat/scripts/base_train_ooa.py", "w").write(B.patch_base_train(open("/tmp/base_train_pinned.py").read()))
    _it = B.horizon(P6)[1]
    _good = None
    for _s in reversed(B.checkpoint_steps(ckpt_dir)):     # the newest complete checkpoint with finite weights
        if B.complete_checkpoint(ckpt_dir, _s) and not _T4.nonfinite_tensors(f"{ckpt_dir}/model_{_s:06d}.pt"):
            _good = _s
            break
        print("removing checkpoint", _s, "(incomplete or nan)")
        B.drop_checkpoint(ckpt_dir, _s)
    if _good is not None and _good >= _it:
        print("v6 pretraining already finished at step", _good)
    else:
        print(f"v6 pretraining: {_it} steps of {P6['total_batch']:,} tokens;", f"resuming from step {_good}" if _good else "from scratch")
        _args = " ".join(B.base_train_args(P6, resume_step=_good))
        !cd /content/nanochat && NANOCHAT_BASE_DIR={V6_LOCAL} OOA_KEEP_CHECKPOINTS=2 python -m scripts.base_train_ooa {_args}
        _last = max(B.checkpoint_steps(ckpt_dir) or [0])
        if _last < _it:
            print("!" * 100)
            print(f"stopped at checkpoint {_last} of {_it}. An 'OOA NAN STOP' line above means the training went "
                  "unstable (nothing broken was saved): send the first 'step ... | loss' lines with nan. Otherwise "
                  "(a disconnect or the session limit) run cells 1-4 again: it resumes.")
            print("!" * 100)
    if max(B.checkpoint_steps(ckpt_dir) or [0]) >= _it:
        open(os.path.join(os.environ["NANOCHAT_BASE_DIR"], "VERSION"), "w").write(
            f"{B.VERSION_PREFIX}-colab-step{_it}" + chr(10) + "clean base model: FineWeb-Edu (ODC-By 1.0) + the owner's domain text; see DATA_CARD.md" + chr(10))
        print("the clean base model is in", os.environ["NANOCHAT_BASE_DIR"], "| next: cells 6-8 with BASE v6 (cell 1)")
elif steps and steps[-1] >= NUM_ITERS:
    print("Pretraining already finished at step", steps[-1])
else:
    print("resuming from", steps[-1] if steps else "scratch")
    !python -m scripts.base_train --depth={P["depth"]} --head-dim=64 --window-pattern=L \\
        --max-seq-len={P["seq"]} --device-batch-size={P["dbs"]} --total-batch-size={P["total_batch"]} \\
        --num-iterations={NUM_ITERS} --eval-every=500 --eval-tokens={P["dbs"]*P["seq"]*20} \\
        --core-metric-every=-1 --sample-every=1000 --save-every=250 --run=dummy {resume}
''')

code('''
#@title 5. Quick look at the pretrained model (it continues text; it does not follow instructions yet)
_bd = "/content/v6base" if BASE_NOW == "v6" else os.environ["NANOCHAT_BASE_DIR"]   # v6: the shards are on this disk (cell 3)
!NANOCHAT_BASE_DIR={_bd} python -m scripts.base_eval --eval=bpb,sample --device-batch-size=1 --split-tokens=65536 2>&1 | tail -25
''')

md("""
## Training on our use case (OOA flows)

**New session (after a disconnect or the session limit): run 1 -> 2 -> 6 -> 6d -> 7. Cell 7 continues where it
stopped.** Cells 6 and 6d skip their work when Drive already has the data for the same inputs (`FORCE_DATA = True`
makes it again); cell 7 reads `sft_run/state.json` on Drive and trains the next piece with the run's own settings. If
the settings or the data changed in the middle of a run it stops and says what changed (`RESTART_SFT = True` starts over;
then run 6 -> 6d -> 7 so the data is made for the new settings).

**Drive space:** a piece is about 1 GB (model + optimizer state); the last two are kept, so keep about 3-4 GB free.
Deleted pieces go to Drive's **trash** and still count against your space (about 10 GB over one run): if Drive gets
full, empty the trash and run cell 7 again (it says so and retrains only the piece in progress).

Builds training data from the platform repo with no LLM: requests to Flow JSON from the gold flows (3 wordings each),
plus catalog questions ("which action does X", "what inputs does Y take"). Some workflow families are **held out** and
never trained on; they are used in the final test. This seed set is small (about 60 flow examples): replace
`train.jsonl` with the full dialogue set when you have it.
""")

code('''
#@title 6. Build OOA training data (skipped when Drive already has it for the same inputs)
import json, os, sys, subprocess, importlib
os.makedirs("/content/ooa", exist_ok=True)
FILES = %s
for name, text in FILES.items():          # the code files: written every session (cells 6d-13 need them)
    os.makedirs(os.path.dirname(f"/content/ooa/{name}"), exist_ok=True)
    open(f"/content/ooa/{name}", "w", encoding="utf-8").write(text)
sys.path.insert(0, "/content/ooa")
import sft_chunks as _SC
importlib.reload(_SC)
FORCE_DATA = globals().get("FORCE_DATA", False)
# the inputs the data is made from; when Drive's sft/ was made from the same ones (or an SFT run is in progress on it),
# the build is skipped and the platform is checked out at the commit the data was made from (cell 8 checks against it)
_want6 = {"code": _SC.code_sig("/content/ooa", _SC.CELL6_CODE), "max_flow_chars": MAX_FLOW_CHARS,
          "synth_train": SYNTH_TRAIN, "synth_eval": SYNTH_EVAL, "synth_pattern": SYNTH_PATTERN, "rebuild": REBUILD_DATA,
          "clean": CLEAN_DATA, "row_chars": ROW_CHARS, "filter_cap": 60}
_out6 = list(_SC.CELL6_OUT) + (["sft_clean/filter_report.json"] if CLEAN_DATA else [])
SKIP6, _why6 = _SC.data_skip(DRIVE_DIR, _SC.STAMP6, _want6, _out6, FORCE_DATA, os.environ["NANOCHAT_BASE_DIR"],
                             restart=globals().get("RESTART_SFT", False))
_pin = _SC.read_state(f"{DRIVE_DIR}/{_SC.STAMP6}").get("platform") if SKIP6 else None
if not os.path.exists("/content/platform/.git"):
    !git clone -q --depth 1 {PLATFORM_REPO} /content/platform
if _pin:
    !cd /content/platform && (git cat-file -e {_pin} 2>/dev/null || git fetch -q --depth 1 origin {_pin}) && git checkout -q {_pin}
_want6["platform"] = subprocess.run(["git", "-C", "/content/platform", "rev-parse", "HEAD"], capture_output=True,
                                    text=True).stdout.strip()
if _pin and _want6["platform"] != _pin:
    print("note: could not check out the platform commit the data was made from:", _pin, "(using", _want6["platform"], ")")
!cp /content/ooa/ooa_task.py /content/nanochat/tasks/ooa.py
if SKIP6:
    print("cell 6: data build SKIPPED:", _why6)
    print("   using Drive's", ", ".join(_out6[:3]), "... | platform", _want6["platform"][:12], "| FORCE_DATA = True builds it again")
else:
    print("cell 6: building the data:", _why6)
    _SC.clear_stamp(DRIVE_DIR, _SC.STAMP6)
    !python /content/ooa/build_sft_data.py /content/platform {DRIVE_DIR}/sft {MAX_FLOW_CHARS}
    def _have(name, rows):        # reuse a generated file from an earlier run unless REBUILD_DATA
        f = f"{DRIVE_DIR}/sft/{name}"
        ok = (not REBUILD_DATA) and os.path.exists(f) and sum(1 for _ in open(f)) >= rows * 0.9
        print(("reusing " if ok else "generating ") + name)
        return ok
    if not _have("synth_train.jsonl", SYNTH_TRAIN):
        !python /content/ooa/gen_flows.py {DRIVE_DIR}/sft/catalog.jsonl /content/platform {DRIVE_DIR}/sft/synth_train.jsonl {SYNTH_TRAIN} 1
    !python /content/ooa/gen_flows.py {DRIVE_DIR}/sft/catalog.jsonl /content/platform /content/synth_eval_raw.jsonl 400 2
    train_set = {json.loads(l)["messages"][1]["content"] for l in open(f"{DRIVE_DIR}/sft/synth_train.jsonl")}
    def _all_actions(nodes):   # every step, including those inside if / try / loop (the test compares all of them)
        out = []
        for n in nodes or []:
            out.append(n.get("action"))
            for k in ("children", "else", "finally"):
                if isinstance(n.get(k), list): out += _all_actions(n[k])
            for ei in n.get("elseIf") or []: out += _all_actions(ei.get("children"))
            for c in n.get("catch") or []: out += _all_actions(c.get("children"))
        return out
    ev = []
    for l in open("/content/synth_eval_raw.jsonl"):
        m = json.loads(l)["messages"]
        if m[1]["content"] not in train_set and len(ev) < SYNTH_EVAL:
            ev.append({"prompt": m[0]["content"], "gold_actions": _all_actions(json.loads(m[1]["content"])["steps"])})
    open(f"{DRIVE_DIR}/sft/eval_synth.jsonl", "w").write("\\n".join(json.dumps(x) for x in ev))
    # validation set the model never trains on (the old one overlapped training, so its loss looked great for nothing)
    val_rows = [json.loads(l) for l in open(f"{DRIVE_DIR}/sft/val.jsonl")]
    val_rows = [r for r in val_rows if r["messages"][1]["content"].startswith("Use ") or r["messages"][1]["content"].startswith("`")]
    raw = [json.loads(l) for l in open("/content/synth_eval_raw.jsonl")]
    extra = [r for r in raw[SYNTH_EVAL:] if r["messages"][1]["content"] not in train_set][:150]
    with open(f"{DRIVE_DIR}/sft/val.jsonl", "w") as f:
        for r in val_rows + extra:
            f.write(json.dumps(r) + "\\n")
    print("validation rows (unseen):", len(val_rows) + len(extra))
    print("synthetic eval prompts (not in train):", len(ev))
    if not _have("synth_pattern.jsonl", SYNTH_PATTERN):
        !python /content/ooa/gen_flows.py {DRIVE_DIR}/sft/catalog.jsonl /content/platform {DRIVE_DIR}/sft/synth_pattern.jsonl {SYNTH_PATTERN} 1 patterns
    !python /content/ooa/gen_flows.py {DRIVE_DIR}/sft/catalog.jsonl /content/platform /content/pattern_eval_raw.jsonl 200 2 patterns
    _ptrain = {json.loads(l)["messages"][1]["content"] for l in open(f"{DRIVE_DIR}/sft/synth_pattern.jsonl")}
    _pev = []
    for l in open("/content/pattern_eval_raw.jsonl"):
        m = json.loads(l)["messages"]
        if m[1]["content"] not in _ptrain and len(_pev) < SYNTH_EVAL:
            _f = json.loads(m[1]["content"])
            _pev.append({"prompt": m[0]["content"], "gold_flow": m[1]["content"]})
    open(f"{DRIVE_DIR}/sft/eval_pattern.jsonl", "w").write("\\n".join(json.dumps(x) for x in _pev))
    print("real-pattern eval prompts (not in train):", len(_pev))
    # the catalog was just rebuilt from the platform downloaded in cell 2, so data and checks match the current platform
    print("actions in the catalog:", sum(1 for _ in open(f"{DRIVE_DIR}/sft/catalog.jsonl")))
    if CLEAN_DATA:
        # strict filter: structure, length, leaked variable names, repeated clauses, platform rules (after adding missing
        # open/save steps), stale actions, wrong app, closeness to a test request, duplicates, conflicts, over-represented
        # action sequences. Report: sft_clean/filter_report.json
        if os.path.exists(f"{DRIVE_DIR}/sft_clean/filter_report.json"):
            os.remove(f"{DRIVE_DIR}/sft_clean/filter_report.json")      # never taken for this run's if the filter fails
        !python /content/ooa/data_filter.py {DRIVE_DIR}/sft {DRIVE_DIR}/sft_clean /content/platform /content/ooa --cap 60 --max-chars {ROW_CHARS}
    _miss6 = _SC.missing_outputs(DRIVE_DIR, _out6)
    if _miss6:
        raise SystemExit("cell 6 did not finish (missing on Drive: " + ", ".join(_miss6) + "): see the errors above")
    _SC.write_stamp(DRIVE_DIR, _SC.STAMP6, _want6)
    print("cell 6: done; its inputs are recorded in", f"{DRIVE_DIR}/{_SC.STAMP6}", "(the next session skips this work)")
''' % json.dumps(files))

code('''
#@title 6d. Write the data in the plan-first format: sft_clean + the new files -> sft_render (skipped when Drive has it)
import os, json
# Every request gets a "### Context" block (the likely actions, 0-2 similar examples, sometimes the agent's variables)
# and every answer becomes "Plan: 1. ... 2. ..." then "Flow: {...}". Flows too long for the window are written as their
# parts (window = SFT_SEQ tokens). Variables are written $name$ as the platform now saves them. About 10-20 minutes
# (per-clause retrieval votes for long requests are the slow part).
# ANSWER_FORMAT "compact": the flow after "Flow:" has no variables list, step ids or descriptions (about 45% fewer answer
# tokens on long flows); code rebuilds them. GOLD_DROPOUT: that share of the flow rows (0.2) miss 20-45% of the needed
# actions in the context, as at serving, so the model learns to write an action it knows when it is not listed.
# VAL_PER_KIND: a stratified validation set of every task kind, held out of training (sft_render/val_kinds.jsonl).
import glob, shutil
_src = f"{DRIVE_DIR}/sft_clean" if CLEAN_DATA and os.path.exists(f"{DRIVE_DIR}/sft_clean/filter_report.json") else f"{DRIVE_DIR}/sft"
_extra = [f"{DRIVE_DIR}/sft/{f}" for f in NEW_FILES if os.path.exists(f"{DRIVE_DIR}/sft/{f}")]
for f in NEW_FILES:
    if not os.path.exists(f"{DRIVE_DIR}/sft/{f}"):
        print("MISSING in Drive sft/ (upload it):", f)
for f in glob.glob(f"{DRIVE_DIR}/sft/* (*).jsonl"):
    print("WARNING: Drive copy with (n) in the name, delete it and keep one file:", f)
import sys, hashlib, importlib
sys.path.insert(0, "/content/ooa")
import sft_chunks as _SC
importlib.reload(_SC)
if RENDER:
    _st6 = f"{DRIVE_DIR}/{_SC.STAMP6}"
    _want6d = {"cell6": hashlib.sha1(open(_st6, "rb").read()).hexdigest()[:12] if os.path.exists(_st6) else None,
               "src": _src, "extra": sorted([os.path.basename(f), os.path.getsize(f)] for f in _extra),
               "code": _SC.code_sig("/content/ooa", _SC.CELL6D_CODE), "max_chars": ROW_CHARS, "max_tokens": ROW_TOKENS,
               "answer_format": ANSWER_FORMAT, "gold_dropout": GOLD_DROPOUT,
               "val_per_kind": globals().get("VAL_PER_KIND", 0)}
    if THINK_FILES:
        _want6d["think"] = sorted(THINK_FILES)
    # rows are measured with the base model's own tokenizer (exact; the estimate undercounted, and chat_sft skipped
    # rows longer than the window); without it render_dataset uses the estimate x ooa_format.TOKEN_FACTOR
    _tk6d = os.path.join(os.environ["NANOCHAT_BASE_DIR"], "tokenizer")
    if os.path.exists(os.path.join(_tk6d, "tokenizer.pkl")):
        _want6d["tokenizer"] = hashlib.sha1(open(os.path.join(_tk6d, "tokenizer.pkl"), "rb").read()).hexdigest()[:12]
    SKIP6D, _why6d = _SC.data_skip(DRIVE_DIR, _SC.STAMP6D, _want6d, _SC.CELL6D_OUT, globals().get("FORCE_DATA", False),
                                   os.environ["NANOCHAT_BASE_DIR"], restart=globals().get("RESTART_SFT", False))
    if SKIP6D:
        _r = json.load(open(f"{DRIVE_DIR}/sft_render/render_report.json"))
        print("cell 6d: rendering SKIPPED:", _why6d)
        print("   using", f"{DRIVE_DIR}/sft_render", "| rows written:", _r.get("totals", {}).get("written"),
              "| FORCE_DATA = True renders it again")
    else:
        print("cell 6d: rendering:", _why6d)
        if os.path.exists(f"{DRIVE_DIR}/sft_render"):
            shutil.rmtree(f"{DRIVE_DIR}/sft_render")
        _x = " ".join(_extra)
        _th = ("--think " + " ".join(THINK_FILES)) if THINK_FILES else ""
        _tk = f"--tokenizer {_tk6d}" if "tokenizer" in _want6d else ""
        _vpk = _want6d["val_per_kind"]
        !cd /content/ooa && python render_dataset.py {_src} {DRIVE_DIR}/sft_render --catalog {DRIVE_DIR}/sft/catalog.jsonl --max-chars {ROW_CHARS} --max-tokens {ROW_TOKENS} --answer-format {ANSWER_FORMAT} --gold-dropout {GOLD_DROPOUT} --val-per-kind {_vpk} {_th} {_tk} --extra {_x}
        # catalog question rows stay as they are
        shutil.copy(f"{_src}/train_catalog.jsonl", f"{DRIVE_DIR}/sft_render/train_catalog.jsonl")
        _r = json.load(open(f"{DRIVE_DIR}/sft_render/render_report.json"))
        print("rendered from", _src, "+", len(_extra), "new files ->", f"{DRIVE_DIR}/sft_render")
        print(json.dumps({k: v for k, v in _r.items() if not isinstance(v, (dict, list))}, indent=1))
        _miss6d = _SC.missing_outputs(DRIVE_DIR, _SC.CELL6D_OUT)
        if _miss6d:
            raise SystemExit("cell 6d did not finish (missing on Drive: " + ", ".join(_miss6d) + "): see the errors above")
        _SC.write_stamp(DRIVE_DIR, _SC.STAMP6D, _want6d)
        print("cell 6d: done; its inputs are recorded (the next session skips this work)")
''')


code('''
#@title 7. Train on our use case in saved pieces (a new session continues where the last one stopped)
import os, sys, shutil, time, importlib
if not os.path.exists("/content/ooa/sft_chunks.py"):
    raise SystemExit("run cells 6 and 6d first in this session: they write the code files cell 7 needs (and skip the "
                     "data work when Drive already has the data)")
sys.path.insert(0, "/content/ooa")
import sft_setup as _T, sft_chunks as _SC, base_setup as _B7
for _m in (_T, _SC, _B7):
    importlib.reload(_m)
SFT_DIR = f"{DRIVE_DIR}/sft_clean" if CLEAN_DATA and os.path.exists(f"{DRIVE_DIR}/sft_clean/filter_report.json") else f"{DRIVE_DIR}/sft"
if RENDER and os.path.exists(f"{DRIVE_DIR}/sft_render/render_report.json"):
    SFT_DIR = f"{DRIVE_DIR}/sft_render"
print("training data:", SFT_DIR)
# the pinned nanochat scripts, straight from the commit (an earlier patch can never hide the current setup); the pieces
# run a patched copy (scripts/chat_sft_ooa.py) written fresh for every piece; chat_cli.py is for cell 8
!cd /content/nanochat && git fetch -q origin 2>/dev/null; git cat-file -e {NANOCHAT_COMMIT} && git show {NANOCHAT_COMMIT}:scripts/chat_sft.py > scripts/chat_sft.py && git show {NANOCHAT_COMMIT}:scripts/chat_cli.py > scripts/chat_cli.py && echo "chat_sft.py and chat_cli.py written from the pinned nanochat {NANOCHAT_COMMIT}"
# The data mix is planned for the real budget of the WHOLE run (SFT_STEPS optimizer steps x tokens per step), not
# "epochs x repeats": every file gets a number of views per row; long / business rows at most 3, catalog questions at
# least 3. The base model's own tokenizer sizes it (characters per token; v6 has its own tokenizer).
_tps = SFT_TOKENS_PER_STEP    # constant: SFT_DEVICE_BATCH 1 means more micro-batches, not fewer tokens
_tps = _SC.keep_run_tokens_per_step(os.environ["NANOCHAT_BASE_DIR"], _tps, SFT_SEQ, SFT_DEVICE_BATCH, RESTART_SFT)
_cpt = _B7.plan_chars_per_token(os.path.join(os.environ["NANOCHAT_BASE_DIR"], "tokenizer"))
print("base model:", os.environ["NANOCHAT_BASE_DIR"], "| characters per token:", _cpt or _T.CHARS_PER_TOKEN)
# Every piece runs nanochat's chat_sft patched by sft_setup.patch_chat_sft (it stops if nanochat changed upstream):
#  - the attention window: SFT trains with --max-seq-len (printed as "SFT attention window: ..."; the base config says
#    1024 on the t4 profile) and the checkpoint saves "trained_window" and the tokenizer's sha1;
#  - the mix above, each piece reading its share with its own shuffle; conversations longer than the window are skipped,
#    never cut ("Training data actually read" at the end of each piece);
#  - step guard: a step where a micro-batch loss or the (unscaled) gradients are not finite is skipped, the model
#    unchanged ("OOA SKIP" lines); float16's GradScaler scale is never let below 1 (a collapsed scale turned every
#    weight nan without being noticed). The loss line shows gnorm / scale / skipped.
#  - a NEW run (not one already in progress: it keeps the patch it started with) also gets sft_setup.FIXES: exactly
#    the planned steps per piece with no step at lr 0, and in float16 a lower embedding lr, gradient clipping at 1.0,
#    the GradScaler continued across pieces, max |wte| at each validation ("OOA wte"), all-masked micro-batches not run.
#  - NaN guard: 5 such steps in a row, 50 skipped steps in a row, or a validation that is not a number stop the piece
#    before it saves anything ("OOA NAN STOP", saying whether the weights themselves are finite); it is tried once
#    more with a fresh optimizer state, and never saved. If it stops again, the PC notebook's MODE "colab" can finish
#    the run on a PC GPU (bfloat16).
# Piece k starts from the model + optimizer state piece k-1 saved on Drive (sft_run/chunks), with the learning rate of
# its part of ONE run's schedule (constant, then down to 0 over the second half) and the base model's learning rates.
# A new run moves the previous trained model aside (chatsft_checkpoints_before_<date>, never deleted); the new model
# is written to chatsft_checkpoints only when every piece is done and its weights are checked finite.
_r7 = _SC.colab_sft(os.environ["NANOCHAT_BASE_DIR"], SFT_DIR, SFT_STEPS, SFT_CHUNKS, SFT_SEQ, SFT_DEVICE_BATCH, _tps,
                    smoltalk=SMOLTALK_ROWS, chars_per_token=_cpt, restart=RESTART_SFT, nano="/content/nanochat",
                    training_dir="/content/ooa", work="/content/sft_work")
# Is the trained model usable? (checked again here, the way cell 8 and the PC notebook check it)
_ck = os.path.join(os.environ["NANOCHAT_BASE_DIR"], "chatsft_checkpoints")
_step, _bad = _T.check_model_dir(os.path.join(_ck, _r7["state"]["base"]["tag"]))
if _step is None:
    raise SystemExit("cell 7: no trained model in " + _ck + " (see the lines above)")
if _bad:
    _broken = _ck + "_broken_" + time.strftime("%Y%m%d_%H%M%S")
    shutil.move(_ck, _broken)
    print("!" * 110)
    print(f"THE TRAINED MODEL IS BROKEN: step {_step} has nan/inf weights in {_T.short_list(_bad)}.")
    print("It was moved to", _broken, "so nothing uses it. Send the 'step ... | loss' and 'Validation bpb' lines of this cell.")
    print("!" * 110)
    raise SystemExit("cell 7: the trained model has broken weights (see the lines above)")
print(f"trained model step {_step}: all weights are finite (checked) | next: cell 8 tests it")
''')

code('''
#@title 8. Test on held-out workflow families (never trained on)
import os, subprocess, json, sys
EVAL_SOURCE = globals().get("EVAL_SOURCE", "sft")
print("evaluating model source:", EVAL_SOURCE)
sys.path.insert(0, "/content/ooa")
import sft_setup as _T8
if EVAL_SOURCE == "sft":           # never test (or hand on) a model whose weights are nan: the run went unstable
    _s8, _b8 = _T8.check_model_dir(os.path.join(os.environ["NANOCHAT_BASE_DIR"], "chatsft_checkpoints", "d8"))
    if _s8 is None:
        raise SystemExit("no trained model in chatsft_checkpoints/d8: cell 7 did not save one (see its output)")
    if _b8:
        raise SystemExit(f"THE TRAINED MODEL (step {_s8}) HAS BROKEN WEIGHTS (nan/inf in {_T8.short_list(_b8)}): the "
                         "training went unstable; it cannot be tested or used. Send cell 7's loss lines.")
    print(f"model step {_s8}: all weights are finite (checked)")
# chat_cli stops after 256 new tokens; flows are longer, so raise the limit
cli = "/content/nanochat/scripts/chat_cli.py"
t = open(cli).read()
t = t.replace('"max_tokens": 256', '"max_tokens": 3000')
open(cli, "w").write(t)
sys.path.insert(0, "/content/ooa")
# load the model ONCE (it used to be reloaded for every test request through chat_cli, which was slow)
sys.path.insert(0, "/content/nanochat")
import torch
from nanochat.checkpoint_manager import load_model as _load_model
from nanochat.engine import Engine as _Engine
_model, _tok, _meta = _load_model(EVAL_SOURCE, torch.device("cuda"), phase="eval")
_engine = _Engine(_model, _tok)
_stop = {_tok.encode_special("<|assistant_end|>"), _tok.get_bos_token_id()}
from model_backend import window_check as _window_check, base_window as _base_window
_tw, _ww = _window_check(_meta, _base_window(os.environ["NANOCHAT_BASE_DIR"]))
print("attention window: served", _model.config.sequence_len, "| trained", _tw, "|", _ww or "OK (trained = served)")
_last = {"ended": False, "tokens": 0, "json_stopped": False}
def run_cli(prompt, max_tokens=3000):
    """Same output shape as chat_cli ("Assistant: <answer>"), temperature 0.2, without reloading the model. This is the
    BARE model (no loop guard, no catalog lock): _last says whether it ended on its own and how many tokens it wrote."""
    ids = [_tok.get_bos_token_id(), _tok.encode_special("<|user_start|>")] + _tok.encode(prompt) + \
          [_tok.encode_special("<|user_end|>"), _tok.encode_special("<|assistant_start|>")]
    out, ended = [], False
    _cap = max(64, min(max_tokens, _model.config.sequence_len - len(ids)))     # never past the window
    for col, _ in _engine.generate(ids, num_samples=1, max_tokens=_cap, temperature=0.2, top_k=50):
        if col[0] in _stop:
            ended = True
            break
        out.append(col[0])
    _last.update(ended=ended, tokens=len(out))
    return "Assistant: " + _tok.decode(out)
# the new model (trained on sft_render) reads each request with a "### Context" block and answers "Plan: ... Flow: {...}";
# the prompt is built exactly as the server and Studio build it (serving/ooa_server.Router.prompt)
sys.path[:0] = ["/content/ooa", "/content/ooa/serving"]
import ooa_format as _F, ooa_server as _S
NEW_FORMAT = globals().get("RENDER", False) and os.path.exists(f"{DRIVE_DIR}/sft_render/examples.jsonl")
_EV_DIR = f"{DRIVE_DIR}/sft_render" if NEW_FORMAT else f"{DRIVE_DIR}/sft"
_EV_EXAMPLES = f"{_EV_DIR}/examples.jsonl" if NEW_FORMAT else None
_prompter = _S.Router(f"{_EV_DIR}/catalog.jsonl", "/content/platform", _S.Policy(allow_escalation=False), None, None,
                      _EV_EXAMPLES, "context" if NEW_FORMAT else "plain")
print("prompt format:", "context + plan (new)" if NEW_FORMAT else "plain request (old model)")
_kinds = {}
_cat_entries = {json.loads(l)["id"]: json.loads(l) for l in open(f"{_EV_DIR}/catalog.jsonl")}
def ask(request):
    """The model's flow JSON text for a plain request (plan stripped); questions / replies give their text. A compact
    answer (a model trained with ANSWER_FORMAT "compact") is expanded into the full flow the way the server does it
    (ooa_format.expand_flow); a full answer (older models) is used as written. _last["json_stopped"]: the answer ended
    on its own and its flow is one valid JSON object."""
    text = run_cli(_prompter.prompt(request) if NEW_FORMAT else request)
    text = text.split("Assistant:", 1)[-1].split("<|assistant_end|>")[0].strip()
    if not NEW_FORMAT:
        _last["json_stopped"] = _last["ended"] and _F.flow_object(text) is not None
        return text
    ans = _F.parse_answer(text, expand=True, catalog=_cat_entries, request=request)
    _kinds[ans["kind"]] = _kinds.get(ans["kind"], 0) + 1
    if ans.get("expanded"):
        _kinds["expanded (compact answers)"] = _kinds.get("expanded (compact answers)", 0) + 1
    _last["json_stopped"] = (_last["ended"] and ans["kind"] == "flow"
                             and _F.flow_object(ans.get("compact_text") or ans.get("flow_text")) is not None)
    return ans.get("flow_text") or ans.get("text") or ""
import jsonschema
schema = json.load(open("/content/platform/contracts/flow-schema/flow.v1.json"))
catalog = {json.loads(l)["id"]: json.loads(l) for l in open(f"{DRIVE_DIR}/sft/catalog.jsonl")}

def steps(nodes):
    for s in nodes:
        yield s
        for k in ("children", "else"):
            if isinstance(s.get(k), list): yield from steps(s[k])
        for ei in s.get("elseIf") or []: yield from steps(ei.get("children", []))
        for c in s.get("catch") or []: yield from steps(c.get("children", []))
        if isinstance(s.get("finally"), list): yield from steps(s["finally"])

results = []
for row in map(json.loads, open(f"{DRIVE_DIR}/sft/eval.jsonl")):
    text = ask(row["prompt"])
    print("---", row["family"], "| first 250 chars:", text[:250])
    r = {"family": row["family"], "json": False, "schema": False, "actions_known": False}
    try:
        flow = json.loads(text); r["json"] = True
        jsonschema.validate(flow, schema); r["schema"] = True
        acts = [s.get("action") for s in steps(flow.get("steps", [])) if isinstance(s.get("action"), str) and "/" in s["action"]]
        r["actions_known"] = all(a in catalog for a in acts)
    except Exception as e:
        r["error"] = str(e)[:80]
    results.append(r); print(r)
n = len(results)
print(f"\\nheld-out flows: {n} | valid JSON {sum(r['json'] for r in results)} | schema OK {sum(r['schema'] for r in results)} | all actions exist {sum(r['actions_known'] for r in results)}")
print("\\n=== Synthetic eval: unseen generated flows, exact action sequence ===")
sr = []
for row in map(json.loads, open(f"{DRIVE_DIR}/sft/eval_synth.jsonl")):
    text = ask(row["prompt"])
    r = {"json": False, "schema": False, "actions_known": False, "actions_match": False}
    try:
        flow = json.loads(text); r["json"] = True
        jsonschema.validate(flow, schema); r["schema"] = True
        acts = [x.get("action") for x in steps(flow.get("steps", []))]
        r["actions_known"] = all(a in catalog for a in acts)
        r["actions_match"] = acts == row["gold_actions"]
    except Exception:
        pass
    sr.append(r)
print(f"synthetic eval: {len(sr)} | valid JSON {sum(r['json'] for r in sr)} | schema OK {sum(r['schema'] for r in sr)} | actions exist {sum(r['actions_known'] for r in sr)} | exact action sequence {sum(r['actions_match'] for r in sr)}")
print("\\n=== Real-pattern eval: unseen long, multi-toolkit flows (closest thing to real flows) ===")
sys.path.insert(0, "/content/ooa")
import ooa_reward as RW
os.environ["OOA_CATALOG"] = f"{_EV_DIR}/catalog.jsonl"; os.environ["OOA_SCHEMA"] = "/content/platform/contracts/flow-schema/flow.v1.json"
RW.configure()
pr = []
for row in map(json.loads, open(f"{DRIVE_DIR}/sft/eval_pattern.jsonl")):
    sc = RW.score(ask(row["prompt"]), RW.gold_actions(row["gold_flow"]))
    pr.append(sc)
print(f"real-pattern eval: {len(pr)} | valid (passes every rule) {sum(x['valid'] for x in pr)} | exact action sequence {sum(x['solved'] for x in pr)} | mean score {sum(x['total'] for x in pr)/max(1,len(pr)):.3f}")
def _in_order(need, got):
    it = iter(got)
    return all(any(a == g for g in it) for a in need)
_sets = [("plain_requests.jsonl", "set 1: 20 everyday requests (hand-written)"),
         ("plain_requests_2.jsonl", "set 2: 15 more, never tuned on"),
         ("plain_requests_3.jsonl", "set 3: whole business processes, held out from training")]
_summary = []
for _f, _label in _sets:
    if not os.path.exists(f"/content/ooa/{_f}"):
        continue
    print(f"\\n=== Plain-wording eval, {_label} ===")
    pl = []
    for row in map(json.loads, open(f"/content/ooa/{_f}")):
        _txt = ask(row["prompt"])
        sc = RW.score(_txt)
        try: got = RW.actions_of(json.loads(RW.clean(_txt)))
        except Exception: got = []
        pl.append((sc["valid"], sc["valid"] and _in_order(row["must"], got), _last["json_stopped"], _last["ended"], _last["tokens"]))
        print(("OK  " if pl[-1][1] else ("VALID" if pl[-1][0] else "FAIL ")), f"{_last['tokens']:>5} tok",
              "ended" if _last["ended"] else "CUT  ", row["prompt"][:56], "->", got[:6])
    _summary.append(f"{_label.split(':')[0]}: {sum(x[1] for x in pl)}/{len(pl)} right ({sum(x[0] for x in pl)} pass every rule, "
                    f"{sum(x[2] for x in pl)} valid JSON and stopped, {sum(not x[3] for x in pl)} cut at the token cap, "
                    f"median {sorted(x[4] for x in pl)[len(pl) // 2]} answer tokens)")
print("\\nplain-wording eval (BARE model: raw generation, no loop guard, no catalog lock, no repair) | " + " | ".join(_summary))
if NEW_FORMAT:
    print("answer kinds (flow / question / reply):", _kinds)
# Beginner set: 80 requests the way people with no IT background write them (vague goals, business words, casual,
# typos, Hinglish, Indian English, voice, story). 61 must be built (right = passes every rule + has the must actions
# in order; a must entry may list ids that do the same job), 19 point at something only the user knows and must be
# ASKED about (right = a Question naming that detail; a flow built on a guess counts as "assumed", not right). Scored
# per kind and per style (eval/beginner_score.py).
_BEG = "/content/ooa/beginner_requests.jsonl"
if NEW_FORMAT and os.path.exists(_BEG):
    import beginner_score as _B
    _brows = _B.load(_BEG)
    print("\\n=== Beginner requests, BARE model ===")
    _bres, _bclear = [], 0
    for row in _brows:
        _txt = run_cli(_prompter.prompt(row["prompt"])).split("Assistant:", 1)[-1].split("<|assistant_end|>")[0].strip()
        _a = _F.parse_answer(_txt, expand=True, catalog=_cat_entries, request=row["prompt"])
        _bclear += bool(_a.get("clear"))
        _valid, _acts = False, []
        if _a["kind"] == "flow" and _a["flow_text"]:
            _valid = bool(RW.score(_a["flow_text"])["valid"])
            try: _acts = RW.actions_of(json.loads(RW.clean(_a["flow_text"])))
            except Exception: _acts = []
        _r = _B.score(row, _a["kind"], _valid, _acts, _a.get("question"))
        _bres.append(_r)
        print(("OK   " if _r["right"] else _r["outcome"][:12].ljust(12)), row["kind"][:4], ",".join(row["style"])[:22].ljust(22),
              row["prompt"][:48], "->", (_a.get("question") or _a.get("clear") or str(_acts[:4]))[:70])
    print(f"beginner set (BARE model) | {_B.summary_text(_B.summarize(_brows, _bres))} | answers restating the request: {_bclear}")
# Per-kind validation: rows of every task kind held out of training by cell 6d (val_kinds.jsonl, kind_eval.py), the
# prompt exactly as rendered (context included): right answer kind, exact actions (flow kinds), the kind's form
_VK = f"{DRIVE_DIR}/sft_render/val_kinds.jsonl"
_VKN = globals().get("VAL_KIND_EVAL", 10)
if NEW_FORMAT and os.path.exists(_VK) and _VKN:
    import kind_eval as _KE
    print(f"\\n=== Per-kind validation ({_VKN} per kind, never trained on), BARE model ===")
    _KE.run(_KE.load(_VK, _VKN),
            lambda p: run_cli(p).split("Assistant:", 1)[-1].split("<|assistant_end|>")[0].strip())
elif NEW_FORMAT:
    print("\\nper-kind validation: no sft_render/val_kinds.jsonl (data rendered before it; cell 6d makes it for a new run)")
if ASSISTANT_EVAL:
    # the same pipeline as the PC app and Studio: the model can only write real action / input names (catalog lock),
    # a loop guard stops repetition, typo-level repair is applied, the platform rules verify, up to 2 retries
    print("\\n=== Full assistant: catalog lock + repair + verify (what users get) ===")
    sys.path[:0] = ["/content/ooa/serving"]
    import ooa_server as _S
    from model_backend import NanochatLocal as _Local
    _local = _Local(os.environ["NANOCHAT_BASE_DIR"], "/content/nanochat", source=EVAL_SOURCE, device="cuda",
                    catalog=f"{_EV_DIR}/catalog.jsonl")
    # the same Router as Studio: context + plan, plan coverage, self-correction with the problems, parts for long flows
    _router = _S.Router(f"{_EV_DIR}/catalog.jsonl", "/content/platform",
                        _S.Policy(allow_escalation=False, local_retries=2), _local, None,
                        _EV_EXAMPLES, "context" if NEW_FORMAT else "plain")
    _asum = []
    for _f, _label in _sets:
        if not os.path.exists(f"/content/ooa/{_f}"):
            continue
        print(f"--- {_label}")
        ok = ver = 0; n = 0
        for row in map(json.loads, open(f"/content/ooa/{_f}")):
            n += 1
            res = _router.run(row["prompt"])
            got = RW.actions_of(json.loads(res["flow"])) if res.get("verified") else []
            right = bool(res.get("verified")) and _in_order(row["must"], got)
            ver += bool(res.get("verified")); ok += right
            print(("OK   " if right else ("VALID" if res.get("verified") else "FAIL ")), f"{res.get('seconds', 0):>5}s", row["prompt"][:60], "->", got[:6])
        _asum.append(f"{_label.split(':')[0]}: {ok}/{n} right ({ver} verified)")
    print("\\nplain-wording eval (full assistant) | " + " | ".join(_asum))
    if NEW_FORMAT and os.path.exists(_BEG):
        print("\\n=== Beginner requests, full assistant ===")
        _bres2 = []
        for row in _brows:
            res = _router.run(row["prompt"])
            _r = _B.score_router(row, res, lambda t: RW.actions_of(json.loads(t)))
            _bres2.append(_r)
            got = RW.actions_of(json.loads(res["flow"])) if res.get("verified") else []
            print(("OK   " if _r["right"] else _r["outcome"][:12].ljust(12)), f"{res.get('seconds', 0):>5}s", row["kind"][:4],
                  row["prompt"][:48], "->", (res.get("question") or res.get("understood") or str(got[:4]))[:70])
        print("beginner set (full assistant) | " + _B.summary_text(_B.summarize(_brows, _bres2)))
    if MODE_EVAL and NEW_FORMAT:
        # the modes Studio's Mode menu offers (the agent team: planner, parallel builders in one batch, fixer, critic)
        print("\\n=== Modes: right / verified / mean seconds per request ===")
        _mrows = [(_f, _label, [json.loads(l) for l in open(f"/content/ooa/{_f}")]) for _f, _label in _sets
                  if os.path.exists(f"/content/ooa/{_f}")]
        if os.path.exists(_BEG):
            _mrows.append(("beginner_requests.jsonl", "beginner", _brows))
        for _mode in ("fast", "smart", "ultra", "auto"):
            _line = []
            for _f, _label, _rows in _mrows:
                ok = ver = 0; _secs = []
                for row in _rows:
                    res = _router.run(row["prompt"], mode=_mode)
                    _secs.append(res.get("seconds", 0))
                    if "kind" in row:
                        right = _B.score_router(row, res, lambda t: RW.actions_of(json.loads(t)))["right"]
                    else:
                        got = RW.actions_of(json.loads(res["flow"])) if res.get("verified") else []
                        right = bool(res.get("verified")) and _in_order(row["must"], got)
                    ok += right; ver += bool(res.get("verified"))
                _line.append(f"{_label.split(':')[0]}: {ok}/{len(_rows)} right, {ver} verified, "
                             f"{sum(_secs) / max(1, len(_secs)):.1f} s")
            print(f"{_mode:6} | " + " | ".join(_line))
    del _local, _router
del _engine, _model                    # free the GPU for later cells (RL, self-improvement)
torch.cuda.empty_cache()
print("\\nTry it yourself:")
!cd /content/nanochat && python -m scripts.chat_cli -i sft -p "Which OOA action would I use to read a CSV file into a table?" -t 0.2
''')

def gated(t):
    """A cell that runs only when OLD_FORMAT_CELLS is True (cell 1): cells 10-13 still send plain prompts and read plain
    JSON answers capped at 1024 tokens, so against a model trained on the context + plan (+ compact) format they would
    score and train on the wrong thing. Off by default, with a clear note."""
    lines = t.strip("\n").splitlines()
    head = [lines[0]] if lines and lines[0].startswith("#@title") else []
    body = lines[len(head):]
    note = ('print("Skipped (OLD_FORMAT_CELLS = False in cell 1): this cell still uses plain prompts and plain-JSON answers '
            'capped at 1024 tokens, but the model from cells 6d-7 is trained on the context + plan format with compact '
            'answers. It must not run against that model. Set OLD_FORMAT_CELLS = True only for a model trained on the '
            'old format.")')
    code("\n".join(head + ["if not globals().get(\"OLD_FORMAT_CELLS\", False):", "    " + note, "else:"]
                   + [("    " + l) if l.strip() else l for l in body]))


import colab_rl_cells
colab_rl_cells.build(md, code, gated)

import base64, zlib
_frozen = {n: (H / "autoresearch/frozen" / n).read_text(encoding="utf-8") for n in ("frozen_eval.jsonl", "frozen_catalog.jsonl", "frozen_eval.sha256")}
FROZEN_BLOB = base64.b64encode(zlib.compress(json.dumps(_frozen).encode(), 9)).decode()
import colab_assistant_cell
colab_assistant_cell.build(md, gated)
import colab_ar_cells
colab_ar_cells.build(md, gated, FROZEN_BLOB)

md("""
## After this run
- Checkpoints: `DRIVE_DIR/nanochat_base/base_checkpoints` (pretrained) and `chatsft_checkpoints` (OOA-trained; the
  pieces of the run in progress and its `state.json` are in `sft_run`, the last two pieces kept);
  with `BASE` "v6" all of it is in `DRIVE_DIR/nanochat_base_v6` (with its own tokenizer).
- Weak results on the held-out test are expected with the seed data. The next lever is more and better dialogues
  (edits, error fixing, missing-input questions), validated with the scorer in `eval/flow_check.py`.
- Reinforcement layer: cell 9 (RL with the platform checker as the reward, in the current format; `RL_V5` in cell 1,
  off until the v5 SFT model is trained and scored). Self-improvement (10), autoresearch (12) and the whole-assistant
  demo (13) still use plain prompts and plain-JSON answers, so they are off (`OLD_FORMAT_CELLS = False`)
  for models trained on the context + plan format. The full assistant is tested in cell 8. Feed real usage back with `ingest_feedback.py`.
- For a stronger base, use `PROFILE = "t4"` and let it run (resume after disconnects), or an A100 on Colab Pro.
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 0}
out = H / "ooa_nanochat_colab.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
