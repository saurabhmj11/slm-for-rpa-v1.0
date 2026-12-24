"""Train the OOA model on this PC with the Colab v4 recipe (cell 7), in saved chunks that resume after any stop.

    python train_pc.py --mode full  --data DIR   the Colab run: 12000 steps at 4096 from the pretrained BASE model
                                                 (NVIDIA GPU: a few hours; on a CPU it would take weeks)
    ... --base v6                                the same from the clean base model (train_data/base_v6, notebook
                                                 MODE "pretrain"); its own state (local_run/full_v6) and tokenizer
    python train_pc.py --mode topup --data DIR   continue the newest SFT model for a few hundred steps (CPU: a night)
    python train_pc.py --mode refine --data DIR  NVIDIA GPU: continue the finished Colab model (v5) for 1500 steps on
                                                 the newest data (v5, session) and the weak areas, with replay of the
                                                 rest (sft_setup.REFINE_SHARES); saved every 250 steps
    python train_pc.py --mode colab --data DIR   NVIDIA GPU: FINISH the Colab SFT run in progress here (cell 7's
                                                 chunked run, when Colab misbehaves or runs out of hours): data_pc.py
                                                 --mode colab downloads Drive sft_run/state.json, its last saved chunk
                                                 and Drive's sft_render; the remaining chunks train with the run's own
                                                 plan (steps, chunks, learning rates, data mixture, seed, data cursor)
    ... --check                                  only show what would be used
    ... --measure 3                              train 3 steps, print seconds per step, change nothing
    ... --restart                                throw away a run in progress and start over

Same code as Colab: nanochat's scripts/chat_sft.py written fresh from the pinned commit, patched by
training/sft_setup.patch_chat_sft (the 4096 attention-window fix, the data mixture planned for the step budget, rows
longer than the window skipped, "Training data actually read" at the end). --data is the rendered data (sft_render:
the plan-first format, compact answers, gold dropout, beginner rows), prepared by data_pc.py.

Chunks: nanochat saves only at the end of a run, so the run is split into --chunks pieces. Chunk k starts from the
model and optimizer chunk k-1 saved and covers the part [k/K, (k+1)/K] of the run's learning-rate schedule (constant,
then the linear warmdown over the second half, exactly the shape of one long run); the Muon momentum ramp (0.85 to
0.95 over the first 300 steps) also counts the run's steps, not the chunk's (OOA_STEP_OFFSET). Every chunk plans the same data
mixture for the whole run with the run's one seed (a full run seed 1 like Colab, every top-up round a new seed) and
continues reading that list where the chunk before stopped (OOA_DATA_START), so the chunks read what one run reads and
every file is seen the planned number of times. (A run started before this continues as it began: seed + k per chunk.)
With --chunks 1 (default on a GPU) the run is Colab cell 7.
The chunk logic is training/sft_chunks.py, shared with Colab cell 7 (which runs the full mode in SFT_CHUNKS pieces
saved to Drive, so a Colab session that ends loses at most one piece).
The state is kept in RPA/local_run/<mode>/ (state.json, the last two chunks, train.log): full, topup and refine runs
never share a state. The result is the newest chunk; eval_pc.py scores it and installs it only if it is better.

Broken weights (nan / inf) never go further: the start model is checked before anything runs (also --check), and a
broken one is refused with what to use instead (--start-from pc / drive; notebook cell 1 REFINE_FROM), never swapped
silently. The optimizer state saved with the start model is loaded only when it is finite (optimizer_choice). While a
chunk trains, a step whose loss or gradients are not finite is skipped (sft_setup's step guard; float16 keeps its
GradScaler scale at 1 or above) and its output is watched (follow): such steps for NAN_STEPS steps in a row
(chat_sft's guard, sft_setup) or a validation bpb that is not a number stops the chunk; nothing of it is saved, the state notes it, and the
next try of that chunk starts with a fresh optimizer state when the loaded one may be the cause.

Several GPUs (--gpus N, or OOA_GPUS=N with the default --gpus auto; Kaggle's two T4s): each chunk runs as
"python -m torch.distributed.run --standalone --nproc_per_node=N -m scripts.chat_sft_ooa ..." with the same tokens per
step (device batch per GPU, micro-batches per GPU = tokens per step / (window x device batch x N)); the script gets
sft_setup.ddp_patch (gradients averaged before the step guard, losses / views / data cursor over every rank, meta
"ooa_world", NCCL timeout, v7 slot rows shared). nanochat keeps the optimizer state split per GPU, so a chunk loads it
only when it was saved on the same number of GPUs with every rank file there (sft_chunks.optimizer_choice; the state
records each chunk's GPUs in "chunk_world"), else it starts with a fresh one and says so: a run moves between a
one-GPU PC and a two-GPU notebook either way. A chunk that fails on several GPUs before its first step is trained
again on ONE GPU and the run stays on one (state "gpus_fallback"; dropped again if one GPU fails the same way). One GPU
(the default everywhere) runs exactly the command, script and environment it ran before.
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA_DEFAULT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
import sft_setup as T                                          # noqa: E402  (one source of truth with Colab cell 7)
sys.path.insert(1, str(HERE.parent / "pretrain"))
sys.path.append(str(HERE.parent.parent / "assistant"))
import base_setup as BS                                        # noqa: E402  (the clean base model, v6)
from model_backend import tokenizer_problem                    # noqa: E402  (a model and the tokenizer it needs)
import sft_chunks as SC                                        # noqa: E402  (the chunk logic, shared with Colab cell 7)
from sft_chunks import (NANOCHAT_COMMIT, NAN_STEPS, BASE_LRS, MOMENTUM_OLD, MOMENTUM_NEW, STEP_RE, VAL_RE,  # noqa: E402,F401
                        newest, copy_model, lr_for_chunk, lr_for_span, base_lrs_of, lr_flags, model_health,
                        optimizer_choice, nan_value, pinned_chat_sft, no_compile, data_sig, windows_kill_with_parent,
                        run_chunk, follow, chunk_bounds, chunk_command, prepare_work, chunk_data, data_after_chunk,
                        read_state, write_state,
                        DATA_ORDER)

TOKENS_PER_STEP = 32768          # Colab: SFT_SEQ 4096 x device batch 2 x 4 micro-batches; every mode keeps it
COLAB_RUN = ("train_data", "colab_run")   # MODE "colab": Drive's SFT run in progress, as data_pc.py downloads it
FULL_STEPS = 12000               # Colab SFT_ITERS 48000 micro-batches = 12000 optimizer steps
FULL_LR = 0.8                    # Colab: nanochat's default --init-lr-frac
TOPUP_LR = 0.3                   # a top-up only adjusts an already trained model
TOPUP_STEPS = 300                # measured on a 4-core CPU at the 4096 window, no torch.compile: 67 s per step at low
                                 # priority with 3 threads (55 s with all 4) -> about 5.6 h; slower PCs up to about 9 h
SMOLTALK_ROWS = 3000             # Colab cell 1 SMOLTALK_ROWS (downloads SmolTalk once); top-ups use none
REFINE_STEPS = 1500              # GPU refine of the finished Colab model: 1/8 of its 12000 steps. The Colab T4 trains
                                 # 12000 steps in about 3.5-4.5 h (1.1-1.35 s per step with torch.compile), so 1500 steps
                                 # take about 30-35 min there; on Windows without torch.compile, or an 8 GB GPU (1 row per
                                 # pass), about 1.5-2.5 s per step -> 40-65 min, plus 1-2 min of loading per chunk
REFINE_CHUNK = 250               # saved every 250 steps (a PC can stop: run again and it continues)
REFINE_LR = 0.35                 # the Colab run peaked at 0.8 and ended at 0 (warmdown); restarting a trained model at
                                 # 0.8 would shake what it learned. A top-up of 300 steps uses 0.3; a refine is 5x longer
                                 # with its own warmdown over the second half, so a little more (0.35, 44% of the peak)
                                 # lets the new rows (v5, session) settle while the replay holds the rest


START_FROM = ("auto", "drive", "pc")     # notebook cell 1 REFINE_FROM (topup / refine)

# --recipe 2b (refine only): the round-2 refine (2500 steps at lr 0.35 in 250-step chunks, the last chunk kept) made
# v7 worse; its validation bpb rose from the first chunk on. 2b: 800 steps at lr 0.08 (1/10 of the SFT peak), the first
# two chunks warmed up (1/3, 2/3 of it), 100-step chunks, validation on 128 rows (old held-out rows + held-out data-flow
# rows) at the end of every chunk, and the chunk with the lowest validation is kept as the result. A run whose best
# chunk is not better than the model it started from gives no result (nothing to test). Its own run folder
# (local_run/refine2b), so the round-2 run is never touched.
RECIPES = {"2b": {"steps": 800, "chunks": 8, "lr": 0.08, "warmup_chunks": 2, "keep_best": True, "eval_rows": 128},
           # 2c: the same, longer, on the 1.5 lakh data-flow rows (make_big_dataflow.py): 18 chunks of 500 steps, the
           # first at half the lr
           "2c": {"steps": 9000, "chunks": 18, "lr": 0.08, "warmup_chunks": 1, "keep_best": True, "eval_rows": 128},
           # 2c2: the 2c data made again with app swaps (Outlook / Gmail / Teams / Slack / Google Sheets), 12 chunks of
           # 500 steps: 2b's validation kept falling while its score stayed flat, so a shorter run costs little
           "2c2": {"steps": 6000, "chunks": 12, "lr": 0.08, "warmup_chunks": 1, "keep_best": True, "eval_rows": 128},
           # 2d: composed long processes (make_compose_data.py) from the installed model; validation adds held-out
           # composed processes, so the best chunk is the one that composes best
           "2d": {"steps": 4000, "chunks": 8, "lr": 0.08, "warmup_chunks": 1, "keep_best": True, "eval_rows": 192},
           # 2e: data aimed at the installed model's probe failures (make_round2e_data.py) and missing-step drills,
           # from the installed model (2d if it won), the same gentle lr; validation as 2d (composed pairs included)
           "2e": {"steps": 3000, "chunks": 6, "lr": 0.08, "warmup_chunks": 1, "keep_best": True, "eval_rows": 192},
           # rft: the model's own checker-proven answers (make_rft_data.py), short and gentle (2e's chunk 4 spiked
           # at lr 0.08: lower here), best chunk kept
           "rft": {"steps": 1500, "chunks": 6, "lr": 0.04, "warmup_chunks": 1, "keep_best": True, "eval_rows": 192},
           # 2e2: 2e's data made again with the longest part last, plus glue, near-miss and Hinglish / casual drills
           # (make_round2e_data.py --round 2e2); the same run shape as 2e, from the model installed then
           "2e2": {"steps": 3000, "chunks": 6, "lr": 0.08, "warmup_chunks": 1, "keep_best": True, "eval_rows": 192},
           # 2e2rft: the all-in-one kit, 2e2's data plus the self-training answers, one run (2e's chunk 4 spiked at
           # lr 0.08: 0.06 here)
           "2e2rft": {"steps": 3000, "chunks": 6, "lr": 0.06, "warmup_chunks": 1, "keep_best": True, "eval_rows": 192},
           # 3jobs: job-by-job answers and the split task (make_round3_data.py, sft_setup.REFINE3_SHARES) with a real
           # replay of the base SFT mix; rft's gentle lr (earlier rounds lost short-request points), 4 chunks of 500
           # steps, validation adds held-out job and split rows (OOA_VAL_JOBS), best chunk kept. Its model is marked
           # as one that can split a request (sft_setup.SPLIT_RECIPES; meta ooa_local.split_task)
           "3jobs": {"steps": 2000, "chunks": 4, "lr": 0.04, "warmup_chunks": 1, "keep_best": True, "eval_rows": 192},
           # 4jobs (round 3 stage 3b, notes/ROUND_4_PLAN.md C3): wired job rows, state rows, the new split grammar and
           # the model's own fix rows (make_round3_data.py --stage 4jobs, sft_setup.refine4_shares): about 2 epochs of
           # the ~75k-row mix (about 140M tokens) at the round-2 lr, from the start model the kit passes (--start: the
           # 3jobs model when it held up, else 2e2), 6 chunks, validation adds the held-out wired job and no-sequence-
           # word split rows (OOA_VAL_4JOBS, reported only). The LAST chunk is the result: plan D "keep-best uses the
           # held-out mean v4 R ... never bpb" (bpb does not predict the score, 2d), so no chunk is picked by bpb and
           # no "no result" is declared by it; the kit's eval suite and gates judge the model
           "4jobs": {"steps": 4300, "chunks": 6, "lr": 0.08, "warmup_chunks": 1, "keep_best": False, "eval_rows": 192},
           # 4jobsprobe (plan C2): the same mix, about 20% of it once (one run with plan-lite data, one without)
           "4jobsprobe": {"steps": 430, "chunks": 2, "lr": 0.08, "warmup_chunks": 1, "keep_best": False,
                          "eval_rows": 192},
           # 4rft (round 3 stage 3c retrain, plan C step 4): the kept answers 40%, own-fix rows 20%, 4jobs replay 40%
           # (sft_setup.plan_refine4rft), ONE epoch: the step count is what reads each kept row once
           # (sft_setup.epoch_steps, from the data; "steps" is only the fallback when the kept rows are not there yet),
           # rft's gentle lr, 3 chunks, the last chunk kept (never picked by bpb, as 4jobs); its model keeps the split
           # and step marks (it reads the 4jobs split / job / state rows again), validation as 4jobs (reported only)
           "4rft": {"steps": 300, "epoch": True, "chunks": 3, "lr": 0.04, "warmup_chunks": 1, "keep_best": False,
                    "eval_rows": 192},
           # 5one (round 4, notes/ROUND4_FIX_PLAN.md 4b; the mix is sft_setup's REFINE5 table, recipe name "5one"):
           # 2500 steps (about 1.1 passes of the ~82M-token mix) at lr 0.05 (3jobs at 0.04 had the best 289 score),
           # 5 chunks of 500, the first warmed up, the LAST chunk kept (never picked by bpb, as 4jobs); validation
           # adds the held-out wired job / split rows like 4jobs when sft_setup lists 5one with the 4jobs recipes
           "5one": {"steps": 2500, "chunks": 5, "lr": 0.05, "warmup_chunks": 1, "keep_best": False, "eval_rows": 192},
           # 5rft (round 4 job RFT, notes/ROUND4_FIX_PLAN.md 4c; sft_setup.plan_refine5rft): the 4one model's own
           # checker-passed, in-order exact job answers 40% (the plan's 25% plus the 15% of ultra rows there is no cheap
           # path to), 5one replay 60%; 1,200 steps at lr 0.03 from the 4one model, 4 chunks of 300, the first warmed
           # up, the LAST chunk kept (never picked by bpb, as 5one); validation as 5one
           "5rft": {"steps": 1200, "chunks": 4, "lr": 0.03, "warmup_chunks": 1, "keep_best": False, "eval_rows": 192}}
# the data step that makes a recipe's own files (train_pc --check names it when they are missing)
RECIPE_DATA = {"3jobs": "make_round3_data.py", "4jobs": "make_round3_data.py --stage 4jobs",
               "4jobsprobe": "make_round3_data.py --stage 4jobs",
               "4rft": "make_rft_data.py --rule strict, then make_round3_data.py --stage 4jobs --samples "
                       "train_data/rft/failures.jsonl",
               "5one": "make_round3_data.py --stage 4jobs and the round-4 data step (sft_setup.RECIPE_NEEDS['5one'])",
               "5rft": "round3_run.py --round4, then make_rft_data.py --chains (round3_run.py --round4-rft)"}


def mark_split_task(meta, recipe):
    """A model trained with a recipe that teaches the split task (sft_setup.SPLIT_RECIPES) says so in its meta
    (ooa_local.recipe, ooa_local.split_task): eval_pc then gives the pack it scores and installs a render_report.json
    with settings.split, which is how the server knows it may ask this model to split a long request. Other models get
    no flag, so their packs stay exactly as before."""
    loc = meta.setdefault("ooa_local", {})
    if recipe:
        loc["recipe"] = recipe
    if recipe in T.SPLIT_RECIPES:
        loc["split_task"] = True
    if recipe in T.STEP_RECIPES:              # 4jobs: the state rows taught the step path (Router._step_run)
        loc["step_task"] = True
    return meta


BASES = ("current", "v6", "v7")   # MODE "full": the base model the SFT starts from (notebook cell 1 BASE; v7:
                                 # pretrain_pc.py --arch v7's pack, PC only)


def here_path(rpa, p):
    """A folder a run's state.json names, on this machine: as it is when it exists; else (the state was written on
    another machine: the PC's Windows path on a Linux notebook, or a notebook's path on the PC) the same place in
    this machine's "rpa model" when it exists there. The path as given when neither exists."""
    if p in (None, ""):
        return p
    q = Path(p)
    if q.exists():
        return q
    parts = [x for x in re.split(r"[\\/]+", str(p)) if x]
    if "rpa model" in parts:
        i = len(parts) - 1 - parts[::-1].index("rpa model")
        m = Path(rpa).joinpath(*parts[i + 1:])
        if m.exists():
            return m
    return q


def base_root(rpa, base="current"):
    """The base model pack: "current" the Colab base (train_data/base, from Drive nanochat_base), "v6" the clean
    base (train_data/base_v6: pretrain_pc.py's pack, or Drive nanochat_base_v6 downloaded by data_pc.py), "v7" the
    v7 base (train_data/base_v7: pretrain_pc.py --arch v7)."""
    return Path(rpa) / "train_data" / {"v6": "base_v6", "v7": "base_v7"}.get(base, "base")


def run_name(mode, base="current"):
    """The run's state folder under local_run: a full run on the v6 base has its own (local_run/full_v6), so
    switching BASE never throws a run in progress away."""
    return f"full_{base}" if mode == "full" and base in ("v6", "v7") else mode


def warmup_scale(k, warmup_chunks):
    """The lr factor of chunk k (0-based) with a warm-up over the first warmup_chunks chunks: 1/(W+1), 2/(W+1), ...,
    then 1. A refine starts a fresh optimizer on an already trained model; a full-size first step shakes it."""
    return (k + 1) / (warmup_chunks + 1) if 0 <= k < warmup_chunks else 1.0


def chunk_val(vals):
    """(validation bpb before the chunk's first step, after its last step) from the chunk's (step, bpb) lines."""
    start = next((v for s_, v in vals if s_ == 0), None)
    after = [v for s_, v in vals if s_ > 0]
    return start, (after[-1] if after else None)


def pick_tokenizer(rpa, src_root, meta):
    """(tokenizer folder, problem) for a start model: its own pack's tokenizer; the installed model's only for an
    older model whose pack has none, and never one the model was not trained with (tokenizer_problem)."""
    tried = []
    for p in (Path(src_root) / "tokenizer", Path(rpa) / "nanochat_base" / "tokenizer"):
        if (p / "tokenizer.pkl").exists() and (p / "token_bytes.pt").exists():
            why = tokenizer_problem(meta or {}, p)
            if why is None:
                return p, None
            tried.append(why)
        if (meta or {}).get("tokenizer_sha1") and p == Path(src_root) / "tokenizer":
            break                                  # a recorded tokenizer must come with the model
    return None, ("; ".join(tried) if tried else f"no tokenizer (tokenizer.pkl + token_bytes.pt) in "
                  f"{Path(src_root) / 'tokenizer'}")


def base_lrs(rpa, root=None):
    """The learning rates Colab's SFT run used: chat_sft inherits them from the base model's meta (user_config).
    Passed explicitly to every chunk, because a saved SFT checkpoint stores them as None (chat_sft saves its
    user_config before it fills them in) and chat_sft then falls back to its own defaults, which halve the output
    layer's rate (unembedding 0.004 instead of base_train's 0.008). root: the base pack (default train_data/base)."""
    return base_lrs_of(Path(root or Path(rpa) / "train_data" / "base") / "base_checkpoints" / "d8")


def drive_id(root):
    f = Path(root) / ".drive_id"
    return f.read_text(encoding="utf-8").strip() if f.exists() else None


def same_drive_model(a, b):
    """Two Drive model identities ("<path>:<file id>") name the same model: Drive keeps a file's id when it is moved
    (Colab cell 7 moves chatsft_checkpoints to chatsft_checkpoints_before_<date> when a new run starts), so only the
    id counts, not the folder."""
    return bool(a and b) and a.rsplit(":", 1)[-1] == b.rsplit(":", 1)[-1]


def local_origin(rpa):
    """The Drive model the PC's installed model grew from (written into its meta when it was installed), or None."""
    d8 = Path(rpa) / "nanochat_base" / "chatsft_checkpoints" / "d8"
    s = newest(d8)
    if s is None:
        return None
    m = json.loads((d8 / f"meta_{s:06d}.json").read_text(encoding="utf-8"))
    return (m.get("ooa_local") or {}).get("drive_origin")


def topup_start(rpa):
    """The newest SFT model: Drive's newest (train_data/drive_model) unless the PC's installed model already grew
    from that same Drive model by an earlier top-up (then the PC's one is newer); no Drive model: the PC's one."""
    rpa = Path(rpa)
    drive, here = rpa / "train_data" / "drive_model", rpa / "nanochat_base"
    if newest(drive / "chatsft_checkpoints" / "d8") is None:
        return here
    if newest(here / "chatsft_checkpoints" / "d8") is not None and same_drive_model(local_origin(rpa), drive_id(drive)):
        return here
    return drive


def start_label(rpa, root):
    """Where a top-up / refine / RL run starts, in words."""
    rpa, root = Path(rpa), Path(root)
    if root == rpa / "train_data" / "drive_model":
        return "Drive's newest trained model (e.g. the Colab v5 run)"
    if root == rpa / "nanochat_base":
        return "this PC's installed model (it is Drive's newest or already grew from it)"
    return str(root)


def start_root(rpa, start_from="auto"):
    """The model a top-up / refine continues: "auto" the newest (topup_start), "drive" Drive's newest model as
    downloaded (train_data/drive_model), "pc" this PC's installed model (nanochat_base)."""
    rpa = Path(rpa)
    if start_from == "drive":
        return rpa / "train_data" / "drive_model"
    if start_from == "pc":
        return rpa / "nanochat_base"
    return topup_start(rpa)


def model_name(rpa, root):
    rpa, root = Path(rpa), Path(root)
    if root == rpa / "train_data" / "drive_model":
        return "Drive's newest model (the Colab run)"
    if root == rpa / "nanochat_base":
        return "this PC's installed model"
    return f"the model in {root}"


def broken_message(rpa, root, step, bad, mode="refine"):
    """The plain refusal for a start model with nan / inf weights, with the setting to use instead (never a silent
    switch to another model)."""
    rpa, root = Path(rpa), Path(root)
    kinds = sorted({b.rsplit("(", 1)[-1].rstrip(")") for b in bad}) or ["nan"]
    msg = (f"{model_name(rpa, root)} (step {step}) has broken weights ({'/'.join(kinds)}) in: {T.short_list(bad)}; "
           "it cannot be trained or installed.")
    if root == rpa / "train_data" / "drive_model":
        msg += (" The Colab run went unstable: send its cell 7 loss lines (the 'step ... | loss:' and 'Validation "
                "bpb' lines, mainly the first ones that are nan).")
    others = {"pc": rpa / "nanochat_base", "drive": rpa / "train_data" / "drive_model"}
    for key, other in others.items():
        if other == root:
            continue
        d8 = other / "chatsft_checkpoints" / "d8"
        ostep = newest(d8)
        if ostep is None:
            continue
        status, _ = model_health(d8, ostep)
        if status == "ok":
            msg += (f" {model_name(rpa, other)[0].upper() + model_name(rpa, other)[1:]} (step {ostep}) is fine: to "
                    f"{mode} it instead, set REFINE_FROM = \"{key}\" in notebook cell 1 (--start-from {key})"
                    " and run cells 1-5 again.")
            return msg
    msg += (" No other trained model on this PC is usable: train again on Colab (cell 7) from a good model, or MODE "
            "\"full\" on this GPU.")
    return msg


def colab_base(st):
    """The base a Colab run trains on: "v6" when its base folder is nanochat_base_v6, else "current"."""
    return "v6" if str((st.get("base") or {}).get("dir", "")).replace("\\", "/").rstrip("/").endswith("_v6") \
        else "current"


def colab_source(rpa, start=None):
    """The Colab SFT run (cell 7) data_pc.py --mode colab downloaded to train_data/colab_run (or start): -> (folder, its
    state.json, the d8 folder of the model the next chunk starts from, its step). The model is the last chunk Colab
    saved (colab_run/chunks/chunk_<done-1>); a run with no chunk saved yet starts from its base model (train_data/base,
    train_data/base_v6 for a v6 run). ({} , None, None) parts when nothing was downloaded."""
    root = Path(start).expanduser().resolve() if start else Path(rpa).joinpath(*COLAB_RUN)
    try:
        st = json.loads((root / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return root, {}, None, None
    done = int(st.get("done", 0) or 0)
    if done:
        d8 = root / "chunks" / f"chunk_{done - 1:03d}"
    else:
        d8 = base_root(rpa, colab_base(st)) / "base_checkpoints" / ((st.get("base") or {}).get("tag") or "d8")
    return root, st, d8, newest(d8)


def colab_problems(st, data, tok, tps, seq, dbs):
    """Why the downloaded Colab run cannot be continued here (empty: it can)."""
    out = []
    if not st:
        return ["no Colab SFT run here (train_data/colab_run/state.json): run the data cell with MODE \"colab\" "
                "(data_pc.py --mode colab) first"]
    if st.get("finished"):
        out.append("the Colab SFT run is finished (all its chunks are done): nothing to continue; MODE \"install\" "
                   "tests and installs its model")
    if st.get("data_sig") != data_sig(data):
        out.append(f"the training data here ({data}: render {data_sig(data)}) is not the data the Colab run trains on "
                   f"(render {st.get('data_sig')}): run the data cell again with REFRESH_DATA = True so it downloads "
                   "Drive's sft_render, or let Colab finish the run")
    want = (st.get("base") or {}).get("tokenizer_sha1")
    if want and tok and (Path(tok) / "tokenizer.pkl").exists() and SC.file_sha1(Path(tok) / "tokenizer.pkl") != want:
        out.append(f"the tokenizer in {tok} is not the one the Colab run trains with: run the data cell again")
    if tps % (seq * dbs):
        out.append(f"device batch {dbs} x window {seq} does not divide the run's {tps} tokens per step")
    gone = sorted(n for n in (st.get("views") or {}) if not (Path(data) / n).exists())
    if gone:
        out.append(f"files the Colab run trains on are missing in {data}: {T.short_list(gone)} (run the data cell "
                   "again with REFRESH_DATA = True)")
    return out


def write_script(nano, data, views, smoltalk, seed, compile_ok, fixes=(), arch=None, world=1):
    """nanochat/scripts/chat_sft_ooa.py for one chunk (sft_chunks.write_script, the same as Colab cell 7). arch: the
    start checkpoint's (sft_setup.base_arch); a v7 checkpoint gets the v7 patch on top (training/v7/patch_nanochat).
    world > 1: the script for that many GPUs (sft_setup.ddp_patch)."""
    return SC.write_script(nano, data, views, smoltalk, seed, compile_ok, HERE.parent, fixes, arch=arch,
                           **({"world": world} if world > 1 else {}))


def device_info():
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return "cuda", torch.cuda.get_device_name(0), p.total_memory / 2**30, torch.cuda.get_device_capability()
    return "cpu", f"{os.cpu_count()} CPU threads", 0.0, None


def cuda_count():
    """CUDA GPUs this process can use (0 without torch / CUDA)."""
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:                                          # noqa: BLE001
        return 0


# --gpus: several GPUs of this machine train each chunk together (one process per GPU: torch.distributed.run, see
# sft_chunks.chunk_command / sft_setup.ddp_patch). "auto" (the default) is the environment's OOA_GPUS, else 1: a PC
# with one GPU (or a PC that has two) trains as it always did unless asked. "all": every CUDA GPU here.
GPUS_ENV = "OOA_GPUS"


def requested_gpus(value=None):
    """--gpus (or OOA_GPUS for "auto") -> the number of GPUs asked for; 0 = all of them."""
    v = str(value if value is not None else "auto").strip().lower()
    if v == "auto":
        v = (os.environ.get(GPUS_ENV) or "1").strip().lower()
        if v == "auto":
            v = "1"
    if v == "all":
        return 0
    try:
        n = int(v)
    except ValueError:
        raise SystemExit(f"--gpus / {GPUS_ENV}: a number of GPUs, all or auto, not {v!r}")
    if n < 1:
        raise SystemExit(f"--gpus / {GPUS_ENV}: at least 1 (all = every GPU), not {n}")
    return n


def plan_world(want, gpu, count, tps, seq, dbs, fallback=None, windows=(os.name == "nt")):
    """How many GPUs the chunks of this run train on -> (world, notes). want: requested_gpus (0 = all). One GPU
    when one is asked for, on a CPU, on Windows (no NCCL), when the run already fell back to one GPU (state
    "gpus_fallback"), or when no larger number divides the tokens per step into whole passes."""
    if want == 1:
        return 1, []
    n = count if want == 0 else want
    if not gpu or count < 1:
        return 1, [f"{n or 'all'} GPUs asked for, but there is no CUDA GPU here: one process"] if want else []
    if windows:
        return 1, ["several GPUs need NCCL, which Windows does not have: one GPU"]
    if fallback:
        return 1, [f"this run went back to one GPU at chunk {int(fallback.get('chunk', 0)) + 1} "
                   f"({fallback.get('why')}): it stays on one GPU"]
    notes = []
    if n > count:
        notes.append(f"{n} GPUs asked for, {count} here: {count}")
        n = count
    m = n
    while m > 1 and tps % (seq * dbs * m):
        m -= 1
    if m != n:
        notes.append(f"{tps:,} tokens per step are no whole number of passes of {dbs} x {seq} on {n} GPUs: {m}")
    return max(1, m), notes


LOW_RAM_GB = 10                  # notebook cell 2: a CPU PC below this trains at 2048


def default_seq(gpu):
    """The window when --seq is not given (the nightly task): the notebook's rule, 4096 unless a CPU PC has less
    than LOW_RAM_GB of RAM (one 4096-token row per pass needs about 5-6 GB on a CPU)."""
    if gpu:
        return 4096
    try:
        import psutil
        ram = psutil.virtual_memory().total / 2**30
    except Exception:
        return 4096
    return 4096 if ram >= LOW_RAM_GB else 2048


def gpu_batch(mem_gb, seq, dtype="bfloat16"):
    """Rows per GPU pass: a 15 GB GPU runs 2 x 4096 in 16-bit. Same tokens per step either way (more micro-batches).
    float32 (a T4 / P100: no bfloat16, and v7 overflows in float16) needs about twice the memory: a 15 GB T4 then
    runs 1 x 4096 (2 x 4096 ran out of memory on Kaggle's T4)."""
    if dtype == "float32":
        mem_gb = mem_gb / 2
    b = 8 if mem_gb >= 60 else 4 if mem_gb >= 30 else 2 if mem_gb >= 14 else 1
    return max(1, min(b, TOKENS_PER_STEP // seq))


def kill_leftover(run_dir, nano=None):
    """A training process left running by an earlier stop (Windows does not end child processes with their parent),
    with every process it started (several GPUs: torch.distributed.run and its ranks); on Linux / macOS also orphaned
    ranks (chat_sft_ooa running in nano whose launcher is gone: a launcher killed hard leaves its ranks running)."""
    pid_f = Path(run_dir) / "child.pid"
    if pid_f.exists():
        try:
            import psutil
            pr = psutil.Process(int(pid_f.read_text(encoding="utf-8")))
            if "chat_sft_ooa" in " ".join(pr.cmdline()):
                print("stopping a training process left running by an earlier stop, pid", pr.pid)
                tree = SC.process_tree(pr.pid)
                pr.kill()
                SC.kill_pids([q for q in tree if q != pr.pid])
        except Exception:
            pass
        pid_f.unlink(missing_ok=True)
    if nano and os.name != "nt":
        strays = stray_ranks(nano)
        if strays:
            print("stopping training processes left running by an earlier stop (their launcher is gone):", strays)
            SC.kill_pids(strays)


def stray_ranks(nano):
    """pids of chat_sft_ooa processes running in nano whose parent is gone (or is not a launcher / train_pc)."""
    out = []
    try:
        import psutil
    except ImportError:
        return out
    nano = os.path.realpath(str(nano))
    for pr in psutil.process_iter():
        try:
            if pr.pid == os.getpid() or "chat_sft_ooa" not in " ".join(pr.cmdline()) or \
                    os.path.realpath(pr.cwd()) != nano:
                continue
            par = pr.parent()
            pcmd = " ".join(par.cmdline()) if par is not None and par.pid != 1 else ""
            if not any(k in pcmd for k in ("chat_sft_ooa", "torch.distributed.run", "train_pc")):
                out.append(pr.pid)
        except Exception:                                      # noqa: BLE001  (gone, or not ours)
            continue
    return out


def nan_stop(state, state_f, k, why, loaded, log):
    """A chunk stopped because the training went nan: note it in the state and stop with what to do and send."""
    state.setdefault("nan_stops", []).append({"chunk": k, "why": why, "optimizer": "loaded" if loaded else "fresh",
                                              "time": time.strftime("%Y-%m-%d %H:%M")})
    write_state(state_f, state)
    fresh_too = any(e["chunk"] == k and e["optimizer"] == "fresh" for e in state["nan_stops"])
    if loaded:
        nxt = ("Run cell 5 again (train_pc.py again): this chunk is retried with a fresh optimizer state, the likely "
               "cause. If it goes nan again, send")
    elif fresh_too and len([e for e in state["nan_stops"] if e["chunk"] == k]) > 1:
        nxt = "It went nan with a fresh optimizer state too, so running it again will not help. Send"
    else:
        nxt = "Send"
    raise SystemExit(
        f"\nSTOPPED: chunk {k + 1} went unstable: {why.rstrip(' .')}. Nothing of this chunk was saved (the chunks "
        f"before it are kept, and the installed model is not touched). {nxt} the lines above (the 'step ... | loss' "
        f"lines and the 'Validation bpb' lines) and the end of {log}.")


def main(argv=None):
    try:
        sys.stdout.reconfigure(errors="replace", line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA_DEFAULT), help='the "rpa model" folder')
    ap.add_argument("--mode", choices=["full", "topup", "refine", "colab"], required=True)
    ap.add_argument("--data", required=True, help="the rendered training data (sft_render)")
    ap.add_argument("--base", choices=BASES, default="current",
                    help="full: the base model: current (train_data/base, the Colab base) or v6 (train_data/base_v6, "
                         "the clean base; notebook cell 1 BASE)")
    ap.add_argument("--start", default=None, help="topup: a model folder with chatsft_checkpoints/d8 (+ tokenizer) to "
                                                  "continue; full: a folder with base_checkpoints/d8")
    ap.add_argument("--start-from", choices=START_FROM, default="auto",
                    help="topup / refine: auto = the newest trained model; drive = Drive's newest (the Colab run); "
                         "pc = this PC's installed model (notebook cell 1 REFINE_FROM)")
    ap.add_argument("--optimizer", choices=["auto", "load", "fresh"], default="auto",
                    help="the optimizer state saved with the model a chunk starts from: auto = load it when it is "
                         "finite (fresh after a nan try), load, fresh")
    ap.add_argument("--steps", type=int, default=None, help=f"optimizer steps of {TOKENS_PER_STEP:,} tokens (full "
                                                            f"{FULL_STEPS}, topup {TOPUP_STEPS}, refine {REFINE_STEPS})")
    ap.add_argument("--chunks", type=int, default=0, help=f"saved pieces (0: refine steps/{REFINE_CHUNK}; else 1 on a "
                                                          "GPU, steps/50 on a CPU)")
    ap.add_argument("--seq", type=int, default=0, choices=[0, 512, 1024, 2048, 4096],
                    help="window (0: 4096 as Colab; 2048 on a CPU PC with less than 10 GB RAM, as notebook cell 2; "
                         "512 / 1024 only for CPU smoke tests)")
    ap.add_argument("--tokens-per-step", type=int, default=TOKENS_PER_STEP,
                    help=f"tokens per optimizer step (default {TOKENS_PER_STEP:,}, every mode; smaller only for CPU "
                         "smoke tests)")
    ap.add_argument("--device-batch", type=int, default=0, help="rows per pass (0: from GPU memory; 1 on a CPU)")
    ap.add_argument("--lr", type=float, default=None, help=f"--init-lr-frac (full {FULL_LR}, topup {TOPUP_LR}, "
                                                           f"refine {REFINE_LR})")
    ap.add_argument("--smoltalk", type=int, default=None, help=f"general chat rows (full {SMOLTALK_ROWS}, full on the "
                                                               "v6 base 0, topup 0)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0: all but one at low priority)")
    ap.add_argument("--full-speed", action="store_true", help="CPU: all threads, normal priority")
    ap.add_argument("--no-compile", action="store_true", default=(os.name == "nt"),
                    help="run without torch.compile (automatic on Windows)")
    ap.add_argument("--compile", dest="no_compile", action="store_false")
    ap.add_argument("--allow-cpu-full", "--allow-cpu", dest="allow_cpu", action="store_true",
                    help="full or refine on a CPU (days to weeks; only for testing)")
    ap.add_argument("--measure", type=int, default=0, help="train this many steps, print seconds per step, keep nothing")
    ap.add_argument("--recipe", choices=sorted(RECIPES), default=None,
                    help="refine only: 2b = 800 steps at lr 0.08 with a warm-up, at most 2 views per row, the best-validation "
                         "chunk kept; 2c = the same for 9,000 steps on the 1.5 lakh data-flow rows (make_big_dataflow.py). "
                         "Run folder local_run/refine<recipe>")
    ap.add_argument("--keep-best", action="store_true", help="keep the chunk with the lowest validation bpb as the result")
    ap.add_argument("--warmup-chunks", type=int, default=None, help="chunks with a rising lr at the start (default 0)")
    ap.add_argument("--gpus", default="auto",
                    help=f"GPUs that train each chunk together (one process each, torch.distributed.run; the same "
                         f"tokens per step): a number, all, or auto = ${GPUS_ENV}, else 1. A chunk that fails on "
                         "several GPUs before its first step is trained again on one, and the run stays on one")
    ap.add_argument("--seed", type=int, default=None, help="a new run's data seed (default: from the clock; full: 1)")
    ap.add_argument("--run-tag", default="", help="run folder <name>-TAG: two runs of one recipe kept apart")
    ap.add_argument("--restart", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    want_gpus = requested_gpus(a.gpus)

    os.environ.setdefault("PYTHONUTF8", "1")
    rpa = Path(a.rpa).expanduser().resolve()
    data = Path(a.data).expanduser().resolve()
    nano = rpa / "nanochat"
    full, refine, colab = a.mode == "full", a.mode == "refine", a.mode == "colab"
    if a.recipe and not refine:
        raise SystemExit(f"--recipe {a.recipe} is for --mode refine")
    dev, dev_name, mem, cap = device_info()
    gpu = dev == "cuda"
    seq_given = bool(a.seq)
    a.seq = a.seq or default_seq(gpu)
    rcp = RECIPES.get(a.recipe, {})
    if rcp.get("epoch") and not a.steps and data.is_dir():      # 4rft: one epoch of the kept rows (from the data)
        a.steps = T.epoch_steps(T.file_stats(str(data)), a.tokens_per_step, T.read_mix4(str(data)))
    a.steps = a.steps or rcp.get("steps")
    a.chunks = a.chunks or rcp.get("chunks", 0)
    a.lr = a.lr if a.lr is not None else rcp.get("lr")
    a.warmup_chunks = a.warmup_chunks if a.warmup_chunks is not None else rcp.get("warmup_chunks", 0)
    a.keep_best = a.keep_best or rcp.get("keep_best", False)
    eval_rows = rcp.get("eval_rows", 128)
    a.steps = a.steps or (FULL_STEPS if full else REFINE_STEPS if refine else TOPUP_STEPS)
    tps = a.tokens_per_step
    if colab:                                   # the Colab run's own plan; nothing of it is chosen here
        c_root, c_st, c_d8, c_step = colab_source(rpa, a.start)
        if c_st:
            a.steps, a.chunks, a.seq = int(c_st["steps"]), int(c_st["chunks"]), int(c_st["seq"])
            tps, a.lr, a.smoltalk = int(c_st["tokens_per_step"]), float(c_st["lr"]), int(c_st.get("smoltalk", 0))
            if a.measure:
                a.steps, a.chunks = a.measure, 1
    if a.measure:
        a.steps, a.chunks = a.measure, 1
    a.chunks = a.chunks or (max(1, round(a.steps / REFINE_CHUNK)) if refine else 1 if gpu else max(1, round(a.steps / 50)))
    a.chunks = max(1, min(a.chunks, a.steps))
    a.lr = a.lr if a.lr is not None else (FULL_LR if full else REFINE_LR if refine else TOPUP_LR)
    # SmolTalk (general chat rows) only on the current base: the clean base (v6) stays clean (SmolTalk is largely
    # another model's output, under that model licence's naming / notice terms; training/pretrain/DATA_CARD.md)
    a.smoltalk = a.smoltalk if a.smoltalk is not None else (
        SMOLTALK_ROWS if full and not a.measure and a.base not in ("v6", "v7") else 0)
    # OOA_DTYPE=float32 overrides: v7 was trained in bfloat16 and overflows to nan in float16 (a T4 then needs float32)
    dtype = os.environ.get("OOA_DTYPE") or (("bfloat16" if cap and cap >= (8, 0) else "float16") if gpu else "float32")
    dbs = a.device_batch or (gpu_batch(mem, a.seq, dtype) if gpu else 1)
    if tps % (a.seq * dbs):
        raise SystemExit(f"--device-batch {dbs} does not divide {tps} tokens per step at window {a.seq}")
    accum = tps // (a.seq * dbs)

    run_dir = rpa / "local_run" / ("measure" if a.measure else
                                   (run_name(a.mode, a.base) + (a.recipe or "")
                                    + (f"-{a.run_tag}" if a.run_tag else "")))
    state_f = run_dir / "state.json"
    if (a.restart or a.measure) and run_dir.exists() and not a.check:
        shutil.rmtree(run_dir, ignore_errors=True)
    state = read_state(state_f)
    if colab and state and not a.measure:
        if a.restart:
            state = {}
        elif not c_st or state.get("colab_started") != c_st.get("started"):
            if c_st:
                print(f"note: the Colab run downloaded now (started {c_st.get('started')}) is not the one this PC "
                      f"continued (started {state.get('colab_started')}): it is continued instead")
            state = {}
        elif state.get("finished"):
            raise SystemExit(f"this Colab run (started {c_st.get('started')}) was already finished on this PC and "
                             f"tested ({state.get('finished')}): nothing to do. --restart (RESTART_TRAINING = True) "
                             "trains its remaining chunks here again.")
        elif int(c_st.get("done", 0) or 0) > int(state.get("done", 0) or 0):
            print(f"note: Colab went further ({c_st.get('done')} chunks) than this PC ({state.get('done')}): this PC "
                  "continues from Colab's newest chunk")
            state = {}
        if not state and not a.check:
            shutil.rmtree(run_dir, ignore_errors=True)
    if state.get("finished"):
        state = {}                                    # the last run is complete (eval_pc.py took it): a new one
    if state and a.mode in ("topup", "refine") and not a.start and a.start_from != "auto" and \
            here_path(rpa, state["start"]) != start_root(rpa, a.start_from):
        print(f"note: the run in progress started from {model_name(rpa, state['start'])}; --start-from "
              f"{a.start_from} (REFINE_FROM) asks for {model_name(rpa, start_root(rpa, a.start_from))}: a new run "
              "starts from it")
        state = {}
        if not a.check:
            shutil.rmtree(run_dir, ignore_errors=True)
    if state and a.mode in ("topup", "refine") and not a.start and state.get("start_step") is not None:
        _d8 = here_path(rpa, state["start"]) / "chatsft_checkpoints" / "d8"
        if newest(_d8) != state["start_step"]:       # the start folder now holds another model (an install since)
            print(f"note: the run in progress started from step {state['start_step']}, but {_d8} now holds step "
                  f"{newest(_d8)} (a model was installed since): a new run starts from it")
            state = {}
            if not a.check:
                shutil.rmtree(run_dir, ignore_errors=True)
    if state and state.get("done"):                 # a chunk saved by an older version could be broken (nan)
        _last = run_dir / "chunks" / f"chunk_{state['done'] - 1:03d}"
        _st, _bad = model_health(_last, newest(_last))
        if _st == "broken":
            print(f"note: the run in progress is broken: its saved chunk {state['done']} has nan/inf in "
                  f"{T.short_list(_bad, 3)} (saved before the NaN check existed). It is thrown away and the run "
                  "starts over.")
            state = {}
            if not a.check:
                shutil.rmtree(run_dir, ignore_errors=True)

    # where the run starts: the base model (full), the newest SFT model (topup / refine), the Colab run's last chunk
    if colab:
        src_root = c_root
        src_d8, src_step = (Path(state["start_d8"]), state["start_step"]) if state else (c_d8, c_step)
        src_d8 = src_d8 or c_root / "chunks"
    elif state:
        # the run's own start folder (a run moved between the PC and a notebook: the same folder here)
        src_root, src_step = here_path(rpa, state["start"]), state["start_step"]
    else:
        src_root = Path(a.start).expanduser().resolve() if a.start else (
            base_root(rpa, a.base) if full else start_root(rpa, a.start_from))
        src_step = newest(src_root / ("base_checkpoints" if full else "chatsft_checkpoints") / "d8")
    if not colab:
        src_d8 = src_root / ("base_checkpoints" if full else "chatsft_checkpoints") / "d8"
    try:
        src_meta = json.loads((src_d8 / f"meta_{src_step:06d}.json").read_text(encoding="utf-8")) if src_step is not None else {}
    except (OSError, ValueError):
        src_meta = {}
    tok, tok_why = pick_tokenizer(rpa, src_root, src_meta)
    arch = T.base_arch(src_meta)               # v7 only through the start checkpoint's meta (DESIGN_V7 section 8)

    problems = []
    if arch == T.ARCH_V7 and tok is not None:
        why = T.v7_problem(src_meta, tok, src_d8)      # the tokenizer folder must hold the checkpoint's registry
        if why:
            problems.append("v7 start model: " + why)
    if colab:
        problems += colab_problems(c_st, data, tok, tps, a.seq, dbs)
    if src_step is None and not (colab and not c_st):
        problems.append(f"no model_<N>.pt + meta_<N>.json in {src_d8}"
                        + ((" (the clean base: notebook MODE \"pretrain\" on this PC, or Drive nanochat_base_v6 from "
                            "Colab PROFILE \"v6\")" if a.base == "v6" else
                            " (the pretrained base model from Drive nanochat_base/base_checkpoints/d8)") if full else ""))
    if tok is None:
        problems.append(tok_why)
    for f in (data / "val.jsonl", data / "catalog.jsonl"):
        if not f.exists():
            problems.append(f"missing {f}")
    if not (nano / "scripts" / "chat_sft.py").exists() or not (nano / "nanochat" / "gpt.py").exists():
        problems.append(f"nanochat is missing in {nano}: run notebook cell 2 again (it downloads it; Git is not "
                        f"needed), or: python \"{HERE / 'setup_pc.py'}\" --rpa \"{rpa}\"")
    if not (data / "examples.jsonl").exists():
        problems.append(f"{data} is not rendered data (no examples.jsonl): run the data cell (data_pc.py) first")
    if full and not gpu and not (a.allow_cpu or a.measure):
        problems.append("full training needs an NVIDIA GPU (12000 steps; a CPU would take weeks): use --mode topup")
    if colab and not gpu and not (a.allow_cpu or a.measure):
        problems.append("continuing the Colab run needs an NVIDIA GPU (thousands of steps; a CPU would take weeks)")
    if refine and not gpu and not (a.allow_cpu or a.measure):
        problems.append(f"refine is sized for an NVIDIA GPU ({a.steps} steps; about a day per 1500 steps on a CPU): "
                        "use --mode topup on this PC")
    health = model_health(src_d8, src_step) if src_step is not None else ("unchecked", [])
    if health[0] == "broken":
        problems.append(f"the Colab run's model {src_d8} (step {src_step}) has broken weights (nan/inf) in: "
                        f"{T.short_list(health[1])}: Colab saved no good chunk to continue from" if colab else
                        broken_message(rpa, src_root, src_step, health[1], a.mode) if not full else
                        f"the base model in {src_d8} (step {src_step}) has broken weights (nan/inf) in: "
                        f"{T.short_list(health[1])}; download it again (notebook cell 3 with REFRESH_DATA = True)")
    if gpu and cap and cap < (7, 5) and not a.no_compile:
        problems.append(f"GPU {dev_name} is too old for torch.compile: add --no-compile")
    if state and not seq_given:
        a.seq = state["seq"]                                  # no --seq (the nightly task): the run's own window
    if state and (state.get("steps"), state.get("chunks"), state.get("seq")) != (a.steps, a.chunks, a.seq) \
            and not (a.restart or a.check):
        print(f"note: continuing the run in progress ({state['steps']} steps in {state['chunks']} chunks at "
              f"{state['seq']}); --restart starts a new one with the new settings")
        a.steps, a.chunks, a.seq = state["steps"], state["chunks"], state["seq"]
    if state:                                                 # a run in progress keeps its own settings
        a.lr, dbs = state["lr"], state["device_batch"]
        a.smoltalk = state.get("smoltalk", a.smoltalk)
        tps = state.get("tokens_per_step", tps)
        # ... except a device batch that does not fit this GPU (a run moved to a smaller GPU, or one that ran out of
        # memory in float32): fewer rows per pass, more micro-batches, the same tokens per step and the same training
        fit = a.device_batch or (gpu_batch(mem, a.seq, dtype) if gpu else 1)
        if fit < dbs and tps % (a.seq * fit) == 0:
            print(f"note: device batch {dbs} -> {fit} on this GPU ({dtype}); same {tps:,} tokens per step")
            dbs = state["device_batch"] = fit
        accum = tps // (a.seq * dbs)
    world, world_notes = plan_world(want_gpus, gpu, cuda_count() if gpu and want_gpus != 1 else 0, tps, a.seq, dbs,
                                    (state or {}).get("gpus_fallback"))
    if state and state.get("data_sig") != data_sig(data) and not colab:
        print("note: the training data changed since this run started; the run continues on the new data")
    try:
        _mt = json.loads((data / "render_report.json").read_text(encoding="utf-8"))["settings"]["max_tokens"]
    except Exception:
        _mt = None
    if _mt and _mt > a.seq - 28:
        print(f"note: the data was rendered for a {_mt + 28}-token window but this run trains at {a.seq}: longer rows "
              "are skipped (the notebook's cell 3 renders it for this window)")

    cpt = BS.plan_chars_per_token(tok) if tok else None          # the tokenizer's own characters per token (v6 card)
    if colab:                                                   # the Colab run's own mixture, never planned again
        views = dict(c_st.get("views") or {})
        stats = T.file_stats(str(data), chars_per_token=cpt or T.CHARS_PER_TOKEN) if data.is_dir() else {}
        bud = T.budget(a.steps, tps) - int(a.smoltalk * 500)
        table = T.mixture_table({n: stats[n] for n in views if n in stats},
                                {n: v for n, v in views.items() if n in stats}, bud) if stats else []
    else:
        views, stats, bud, table = T.plan_for_local(str(data), a.mode, a.steps, tps, smoltalk_rows=a.smoltalk,
                                                    chars_per_token=cpt, recipe=a.recipe) \
            if data.exists() and (data / "val.jsonl").exists() else ({}, {}, 0, [])
        _gone = T.recipe_missing(stats, a.recipe) if refine and stats else []
        if _gone:                              # the plan would spread their share over the other files
            how = RECIPE_DATA.get(a.recipe) or f"make_round2e_data.py --round {a.recipe[:3]}"
            problems.append(f"recipe {a.recipe} trains on {T.short_list(_gone)}, missing in {data}: make that data "
                            f"({how}, every step on) and put it in place first")
    done =state.get("done", 0) if state or not colab else int(c_st.get("done", 0) or 0)
    if a.measure:
        done = 0
    bounds = chunk_bounds(a.steps, a.chunks)                    # chunk k trains steps bounds[k]..bounds[k+1]
    chunk = max(bounds[k + 1] - bounds[k] for k in range(a.chunks))
    print("assistant folder :", rpa)
    print("device           :", dev_name, f"({mem:.0f} GB)" if gpu else "", "| torch.compile", "off" if a.no_compile else "on")
    print("mode             :", a.mode, "| from", src_d8, f"step {src_step}")
    if arch == T.ARCH_V7:
        _c = src_meta.get("v7_config") or {}
        print("architecture     :", f"v7 (shape {_c.get('shape')}, d{_c.get('n_layer')} x {_c.get('n_embd')}, "
              f"{_c.get('n_head')}/{_c.get('n_kv_head')} heads; mlp {_c.get('mlp')}, nope_every {_c.get('nope_every')}, "
              f"mtp {_c.get('mtp_depth')}; registry v{(src_meta.get('registry') or {}).get('version')}); slot dropout "
              "3% of the rows")
    if colab and c_st:
        print("Colab run        :", f"started {c_st.get('started')} on Colab, {c_st.get('done', 0)} of "
              f"{c_st.get('chunks')} chunks done there ({c_st.get('base', {}).get('tag')} base "
              f"{colab_base(c_st)}); this PC trains chunks {int(state.get('done', c_st.get('done', 0)) or 0) + 1}-"
              f"{c_st.get('chunks')} with the run's own plan (seed {c_st.get('seed')}, data cursor "
              f"{state.get('data_cursor', c_st.get('data_cursor'))})")
    if not full and not colab:
        print("start model      :", start_label(rpa, src_root) if a.start_from == "auto" or a.start else
              f"{model_name(rpa, src_root)} (--start-from {a.start_from}: notebook cell 1 REFINE_FROM)")
    print("weights          :", {"ok": "all finite (checked)", "broken": "BROKEN (nan/inf), see below"}.get(
        health[0], "not checked: " + "; ".join(health[1])))
    _k = state.get("done", 0)                              # the next chunk: from the start model or the last chunk
    _fd = src_d8 if _k == 0 or (colab and not state) else run_dir / "chunks" / f"chunk_{_k - 1:03d}"
    _fs = src_step if _k == 0 or (colab and not state) else newest(_fd)
    if colab and not state:
        _k = int(c_st.get("done", 0) or 0)
    if _fs is not None and health[0] != "broken":
        print("optimizer        :", optimizer_choice(_fd, _fs, a.optimizer, any(
            e["chunk"] == _k and e["optimizer"] == "loaded" for e in state.get("nan_stops", [])),
            **({"world": world, "recorded": (state.get("chunk_world") or {}).get(str(_k - 1))}
               if world > 1 or state.get("chunk_world") else {}))[1])
    print("training data    :", data, f"(render {data_sig(data)})")
    print(f"plan             : {a.steps} steps x {tps:,} tokens at window {a.seq} (device batch {dbs}, "
          f"{accum} micro-batches per step) in {a.chunks} chunk(s) of up to {chunk}; {done} done | lr {a.lr} | "
          f"SmolTalk rows {a.smoltalk}")
    if want_gpus != 1 or world > 1:
        print("GPUs             :", f"{world}" + (f" (torch.distributed.run; device batch {dbs} per GPU, "
                                                   f"{tps // (a.seq * dbs * world)} micro-batches per step on each)"
                                                   if world > 1 else "") + "".join(f"; {n_}" for n_ in world_notes))
    if a.recipe or a.keep_best or a.warmup_chunks:
        print(f"recipe           : {a.recipe or '-'} | warm-up chunks {a.warmup_chunks} | keep the best-validation "
              f"chunk: {'yes' if a.keep_best else 'no'} | validation rows {eval_rows} | run folder {run_dir}")
    if full:
        print("base model       :", f"{a.base} ({src_root})", "| tokenizer", tok,
              f"({cpt} characters per token)" if cpt else "")
    print("base rates       :", " ".join(lr_flags(state.get("base_lrs") or (c_st.get("base_lrs") if colab else None)
                                              or base_lrs(rpa, src_root if full else None))),
          "(Colab's, times the lr above)")
    if table:
        print(f"data mixture     : about {bud / 1e6:.1f}M tokens of conversations; views per row:")
        print("\n".join("   " + l for l in table))
    for p_ in problems:
        print("  !", p_)
    if problems:
        raise SystemExit("\nNot ready: fix the lines marked ! above.")
    if a.check:
        print("\nREADY.")
        return 0

    if os.name == "nt":                                     # keep the PC awake while this runs
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass
    run_dir.mkdir(parents=True, exist_ok=True)
    kill_leftover(run_dir, nano)
    if os.name != "nt":                                        # a SIGTERM (stopped cell) ends the chunk cleanly too
        import signal
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    if colab and not state:                  # the Colab run, continued here: its plan, its last chunk as chunk done-1
        cd = int(c_st.get("done", 0) or 0)
        state = {k_: c_st.get(k_) for k_ in ("steps", "chunks", "seq", "tokens_per_step", "lr", "smoltalk", "seed",
                                              "views", "base_lrs", "data_order", "data_cursor", "data_sig",
                                              "fixes")}
        state.update(mode="colab", base=colab_base(c_st), device_batch=dbs, start=str(c_root), start_d8=str(src_d8),
                     start_step=src_step, data=str(data), done=cd, started=time.strftime("%Y-%m-%d %H:%M"),
                     tokenizer=str(tok), install_step=a.steps, drive_origin=None, colab_started=c_st.get("started"),
                     colab_done=cd, colab_nan_stops=c_st.get("nan_stops", []))
        if cd and not a.measure:
            copy_model(src_d8, src_step, run_dir / "chunks" / f"chunk_{cd - 1:03d}")
        views = state["views"]
        done = cd
        if a.measure:
            state["done"] = done = 0
    if not state:
        state = {"mode": a.mode, "base": a.base if full else None, "steps": a.steps, "chunks": a.chunks, "seq": a.seq, "device_batch": dbs,
                 "start": str(src_root), "start_step": src_step, "lr": a.lr, "smoltalk": a.smoltalk, "data": str(data),
                 "data_sig": data_sig(data), "views": views, "done": 0, "started": time.strftime("%Y-%m-%d %H:%M"),
                 "tokenizer": str(tok),
                 "seed": a.seed if a.seed is not None else 1 if full else int(time.time()) % 100000 * 100 + 1,
                 "data_order": DATA_ORDER, "data_cursor": 0, "fixes": list(T.FIXES),
                 "install_step": a.steps if full else src_step + a.steps,
                 "drive_origin": drive_id(src_root) or (local_origin(rpa) if src_root == rpa / "nanochat_base" else None),
                 "recipe": a.recipe, "warmup_chunks": a.warmup_chunks, "keep_best": a.keep_best}
        if tps != TOKENS_PER_STEP:                    # --tokens-per-step (smoke tests): the run keeps its own
            state["tokens_per_step"] = tps
    elif not colab:
        state["views"] = views                               # same plan unless the data changed
    state.setdefault("base_lrs", base_lrs(rpa, src_root if full else None))   # one set of rates for every chunk
    if stats and state.get("views"):          # each file's share of the planned tokens (round3_run reports the kept
        state["token_shares"] = T.token_shares(stats, state["views"])        # rows' share a 5rft run reached)
    write_state(state_f, state)
    log = run_dir / "train.log"
    threads = a.threads or (os.cpu_count() or 4) if (a.full_speed or gpu) else (a.threads or max(1, (os.cpu_count() or 2) - 1))
    prio = {}
    if not (gpu or a.full_speed):
        prio = {"creationflags": 0x00004000} if os.name == "nt" else {"preexec_fn": lambda: os.nice(10)}
    speeds = []
    retried_on_one = False                  # this invocation already trained a chunk again on one GPU
    k = done
    while k < a.chunks:
        world_k = 1 if state.get("gpus_fallback") else world
        steps_k = bounds[k + 1] - bounds[k]
        lr0, wd, final = lr_for_span(bounds[k] / a.steps, bounds[k + 1] / a.steps, a.lr)
        lr0 *= warmup_scale(k, int(state.get("warmup_chunks") or 0))
        pause = float(os.environ.get("OOA_CHUNK_PAUSE") or 0)       # the laptop kit's safe mode: cool down between chunks
        if k > done and pause > 0:
            print(f"   cooling down {pause:.0f} s before the next chunk", flush=True)
            time.sleep(pause)
        if k == 0:
            from_dir, from_step = src_d8, src_step
        else:
            from_dir = run_dir / "chunks" / f"chunk_{k - 1:03d}"
            from_step = newest(from_dir)
        print(f"\n== chunk {k + 1}/{a.chunks}: {steps_k} steps, lr {lr0:.3f} -> {lr0 * final:.3f} "
              f"({time.strftime('%H:%M')})" + (f" on {world_k} GPUs" if world_k > 1 else ""), flush=True)
        work = run_dir / "work"
        shutil.rmtree(work, ignore_errors=True)
        wb = prepare_work(work / "nanochat_base", from_dir, from_step, tok)
        if colab:
            views = state["views"]
        if (run_dir / "task_data").exists():
            shutil.copytree(run_dir / "task_data", wb / "task_data", dirs_exist_ok=True)
        f_status, f_bad = model_health(from_dir, from_step)
        if f_status == "broken":                     # never train on (or save over) a broken model
            raise SystemExit(broken_message(rpa, src_root, from_step, f_bad, a.mode) if k == 0 else
                             f"chunk {k} of this run (in {from_dir}) has nan/inf in {T.short_list(f_bad, 3)}: run "
                             "again with --restart (notebook: RESTART_TRAINING = True)")
        nan_before = any(e["chunk"] == k and e["optimizer"] == "loaded" for e in state.get("nan_stops", []))
        load_opt, why_opt = optimizer_choice(from_dir, from_step, a.optimizer, nan_before, **(
            {"world": world_k, "recorded": (state.get("chunk_world") or {}).get(str(k - 1)) if k > 0 else None}
            if world_k > 1 or state.get("chunk_world") else {}))
        print("   optimizer:", why_opt, flush=True)
        seed_k, data_start = chunk_data(state, k)
        fixes = state.get("fixes") or ()          # a run started before the fixes keeps the patch it started with
        if arch == T.ARCH_V7:
            fixes = tuple(sorted(set(fixes) | set(T.FIXES)))     # v7 runs are new: clipping and every fix
        write_script(nano, data, views, a.smoltalk, seed_k, compile_ok=not a.no_compile, fixes=fixes,
                     **({"arch": arch} if arch == T.ARCH_V7 else {}),      # v6: the call as before
                     **({"world": world_k} if world_k > 1 else {}))
        data_out = work / "data_cursor.json"
        env = dict(os.environ, NANOCHAT_BASE_DIR=str(wb), OOA_TRAINING_DIR=str(HERE.parent), PYTHONUTF8="1",
                   PYTHONIOENCODING="utf-8", NANOCHAT_DTYPE=dtype, OMP_NUM_THREADS=str(1 if gpu else threads),
                   OOA_STEP_OFFSET=str(bounds[k]), OOA_DATA_START=str(data_start), OOA_DATA_OUT=str(data_out))
        if gpu and os.name != "nt":                    # less fragmentation near the memory limit (not on Windows)
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        keep_best = bool(state.get("keep_best"))
        if state.get("recipe"):
            env["OOA_VAL_EXTRA"] = "1"                 # + the held-out data-flow rows (sft_setup tasks_block)
        if state.get("recipe") in T.SPLIT_RECIPES:
            env["OOA_VAL_JOBS"] = "1"                  # + the held-out job and split rows (sft_setup.VAL_JOBS_FILES)
        if state.get("recipe") in T.REFINE4_RECIPES + T.REFINE4RFT_RECIPES + tuple(getattr(T, "REFINE5_RECIPES", ())) \
                + tuple(getattr(T, "REFINE5RFT_RECIPES", ())):
            env["OOA_VAL_4JOBS"] = "1"                 # + the held-out wired job / split rows (sft_setup.VAL_4JOBS_FILES)
        SC.ddp_env(env, world_k)                       # several GPUs: NCCL error handling + timeout (one GPU: nothing)
        # keep-best: validation before the first and after the last step of every chunk (also on a CPU)
        cmd = chunk_command(sys.executable, a.seq, dbs, tps, steps_k, (lr0, wd, final), from_step,
                            load_opt, state["base_lrs"], steps_k if keep_best else (100 if gpu else -1),
                            None if gpu else "cpu", exact="steps_exact" in fixes,
                            eval_rows=eval_rows if keep_best else None, **({"world": world_k} if world_k > 1 else {}))
        t0 = time.time()
        watch = {}
        rc, sps = run_chunk(cmd, nano, env, log, a.steps, bounds[k], prio, watch)
        if world_k > 1 and rc != 0 and not watch.get("nan") and (not watch.get("steps") or watch.get("oom")) \
                and not retried_on_one:
            # several GPUs failed before the first step, or ran out of memory (each GPU holds a whole model, its
            # activations and the collectives' buffers): this chunk again on one GPU, and the run stays there
            why = ("out of memory on several GPUs: " + watch["oom"]) if watch.get("oom") else (
                watch.get("ddp_fail") or f"exit code {rc} before the first step")
            state["gpus_fallback"] = {"chunk": k, "gpus": world_k, "why": why, "confirmed": False,
                                      "time": time.strftime("%Y-%m-%d %H:%M")}
            write_state(state_f, state)
            print(f"   chunk {k + 1} on {world_k} GPUs failed {'(out of memory)' if watch.get('oom') else 'before its first step'} ({why}; the end of {log}): it is "
                  "trained again on ONE GPU, and this run stays on one GPU", flush=True)
            retried_on_one = True
            continue
        fb = state.get("gpus_fallback")
        if fb and not fb.get("confirmed") and fb.get("chunk") == k and world_k == 1:
            if watch.get("steps") or rc == 0:
                fb["confirmed"] = True                 # one GPU got past the start where several did not
                write_state(state_f, state)
            elif not watch.get("nan"):
                state.pop("gpus_fallback", None)       # one GPU failed the same way: not a multi-GPU problem
                write_state(state_f, state)
                print("   it failed on one GPU too, before its first step: the cause is not the GPUs (the next try "
                      "uses the GPUs asked for again)", flush=True)
        if watch.get("nan") or rc == T.NAN_EXIT:
            nan_stop(state, state_f, k, watch.get("nan") or "chat_sft stopped on a loss that is not a number",
                     load_opt, log)
        if rc != 0:
            raise SystemExit(f"chunk {k + 1} stopped with an error (see the end of {log}). Run again to retry it; the "
                             "chunks before it are kept.")
        out_d8 = wb / "chatsft_checkpoints" / "d8"
        cstep = newest(out_d8)
        if cstep is None:
            raise SystemExit(f"chunk {k + 1} produced no model (see {log}); run again to retry it")
        o_status, o_bad = model_health(out_d8, cstep)
        if o_status == "broken":                     # the watchdog missed it: still never saved or advanced
            nan_stop(state, state_f, k, f"the model it saved has nan/inf in {T.short_list(o_bad, 3)}", load_opt, log)
        if sps:
            speeds.append(sps)
        if a.measure:
            print(f"\nMEASURED: {sps:.1f} s per step (window {a.seq}, device batch {dbs}, {threads} threads, "
                  f"compile {'off' if a.no_compile else 'on'}); first step + loading {time.time() - t0:.0f} s in total")
            shutil.rmtree(run_dir, ignore_errors=True)
            return 0
        if not (run_dir / "task_data").exists() and (wb / "task_data").exists():
            shutil.copytree(wb / "task_data", run_dir / "task_data", dirs_exist_ok=True)
        dst = run_dir / "chunks" / f"chunk_{k:03d}"
        shutil.rmtree(dst, ignore_errors=True)
        copy_model(out_d8, cstep, dst)
        old = run_dir / "chunks" / f"chunk_{k - 2:03d}"           # keep the last two chunks (disk space)
        if old.exists():
            shutil.rmtree(old, ignore_errors=True)
        data_after_chunk(state, data_out, data_start)
        if world > 1 or world_k > 1 or state.get("chunk_world") or state.get("gpus_fallback"):
            # the GPUs whose optimizer files this chunk saved (a run that only ever used one GPU records nothing)
            state.setdefault("chunk_world", {})[str(k)] = world_k
        if keep_best:
            v_start, v_end = chunk_val(watch.get("val", []))
            if k == 0 and v_start is not None:
                state["start_val"] = v_start                 # the model the run started from
            state.setdefault("chunk_val", {})[str(k)] = v_end
            best = state.get("best") or {}
            if v_end is not None and (best.get("val") is None or v_end < best["val"]):
                bdir = run_dir / "best"
                shutil.rmtree(bdir, ignore_errors=True)
                copy_model(dst, newest(dst), bdir)
                state["best"] = {"chunk": k, "val": v_end, "dir": str(bdir)}
            sv = state.get("start_val")
            print(f"   validation bpb after chunk {k + 1}: {v_end if v_end is not None else 'not measured'}"
                  f" (start {sv if sv is not None else '?'}; best so far chunk "
                  f"{state['best']['chunk'] + 1 if state.get('best') else '-'}: "
                  f"{state['best']['val'] if state.get('best') else '-'})", flush=True)
        state["done"] = k + 1
        state.setdefault("seconds_per_step", [])
        if sps:
            state["seconds_per_step"].append(round(sps, 2))
        write_state(state_f, state)
        shutil.rmtree(work, ignore_errors=True)
        h = (time.time() - t0) / 3600
        print(f"   chunk {k + 1} saved ({h * 60:.0f} min); about {h * (a.chunks - k - 1):.1f} h to go", flush=True)
        k += 1

    last = run_dir / "chunks" / f"chunk_{a.chunks - 1:03d}"
    if state.get("keep_best"):
        best, sv = state.get("best") or {}, state.get("start_val")
        if not best:
            raise SystemExit("no chunk had a validation bpb (see the 'Validation bpb' lines in " + str(log) + ")")
        if sv is not None and best["val"] >= sv:
            state["result"] = None
            state["no_result"] = True
            state["finished"] = time.strftime("%Y%m%d_%H%M%S")      # the next run starts fresh
            write_state(state_f, state)
            shutil.rmtree(run_dir / "best", ignore_errors=True)      # worse than the start: never offered
            print(f"\nNO RESULT: no chunk beat the model it started from (best chunk {best['chunk'] + 1}: validation "
                  f"bpb {best['val']} vs {sv} at the start). The installed model stays; nothing to test.")
            return 3
        last = here_path(rpa, best["dir"])
        if state.get("start_step") is not None:         # installed as the step it really is (start + its chunks)
            state["install_step"] = int(state["start_step"]) + bounds[best["chunk"] + 1]
        print(f"\nbest chunk: {best['chunk'] + 1} of {a.chunks} (validation bpb {best['val']}; start {sv})")
    fstep = newest(last)
    if fstep is None:
        raise SystemExit("no finished model in " + str(last))
    meta_f = last / f"meta_{fstep:06d}.json"
    m = json.loads(meta_f.read_text(encoding="utf-8"))
    m["ooa_local"] = {"mode": a.mode, "base": state.get("base"), "steps": a.steps, "chunks": a.chunks, "from": str(src_d8), "from_step": src_step,
                      "seq": a.seq, "data_sig": state.get("data_sig"), "time": time.strftime("%Y%m%d_%H%M%S")}
    mark_split_task(m, state.get("recipe"))
    meta_f.write_text(json.dumps(m, indent=2), encoding="utf-8")
    state["result"] = str(last)
    write_state(state_f, state)
    print(f"\nTRAINED: {last / f'model_{fstep:06d}.pt'} (trained window {m.get('trained_window')}). "
          "Next: eval_pc.py scores it against the installed model and installs it only if it is better.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nstopped: run again to continue from the last saved chunk", flush=True)
        sys.exit(130)
