"""How the Colab notebook (cell 7) sets up nanochat's SFT for our data: the per-file data mixture for the real step
budget, and the patch of scripts/chat_sft.py (pinned nanochat commit 92d63d4). Standard library only, so it is tested
locally (test_sft_setup.py) and copied into the notebook like the other training modules.

1. plan_mixture: how many times each training file is seen (views per row), worked out from the SFT budget
   (optimizer steps x tokens per step x packing efficiency) instead of "epochs x repeats". With the old list the
   4000-step run used 5% of a 1.4M-conversation list: long rows were seen 4.6 times, generated flows 0.3 times (73%
   never) and catalog questions about as rarely. Here every file gets a wanted number of views (WANT), long and
   business rows at most LONG_CAP views, catalog questions at least CATALOG_MIN, and the rest is scaled to fill the
   budget.
2. patch_chat_sft: (a) the SFT window. chat_sft builds the model from the BASE checkpoint's config, so the attention
   window ("L" = sequence_len, gpt.py _compute_window_sizes) stays the pretraining length (1024 on the t4 profile)
   while the saved SFT config says --max-seq-len (4096): the served model then looks 4096 tokens back, which it never
   trained for (loss past 2048 was 100-400x higher, JSON broke near token 2060). The patch sets the config's
   sequence_len to --max-seq-len right after loading and recomputes the window sizes (and the rotary table when it is
   too short), prints the windows, and saves "trained_window" in the checkpoint meta for the serving check
   (assistant/model_backend.window_check). (b) our data mixture, (c) rows longer than the window are skipped, not cut,
   (d) per-file consumption is counted and printed at the end, (e) a step guard: a step whose micro-batch loss or
   unscaled gradients are not finite is skipped (the model unchanged, an "OOA SKIP" line), and float16's GradScaler
   scale is floored at SCALE_FLOOR (a collapsed scale made the unscale write nan into every weight unnoticed), (f) a
   NaN guard: the run stops (exit code NAN_EXIT, before anything is saved) after NAN_STEPS such steps in a row,
   SKIP_STOP skipped steps in a row, or a validation bpb that is not a number, saying whether the weights themselves
   are finite, so a run that went unstable never saves a broken model over a good one. (g) ddp_patch, only for a
   script that runs on several GPUs: the patches above made rank-safe (see DDP_TIMEOUT below).
3. nonfinite_tensors / check_model_dir: which tensors of a saved model or optimizer state hold nan / inf (torch is
   imported only there: Colab cells 7-8 and the PC scripts check a model before they train, test or install it).
"""
import json
import math
import os

# wanted views per row (before scaling to the budget). Long / business rows are long and few: at most LONG_CAP.
WANT = {
    "train_flows.jsonl": 5,          # the platform's own flows: few and real
    "train_catalog.jsonl": 3,        # catalog questions: short; each action gets 3+ views (CATALOG_MIN)
    "synth_train.jsonl": 1,          # 30k generated flows
    "synth_pattern.jsonl": 1.5,      # long generated flows following real-flow patterns
    "natural_train.jsonl": 3, "core_train.jsonl": 3, "chains_train.jsonl": 3, "combos_train.jsonl": 3,
    "notask_train.jsonl": 3, "tools_train.jsonl": 3,
    "scenarios_train.jsonl": 3, "long_train.jsonl": 5.5, "business2_train.jsonl": 5.5,
    "targeted_train.jsonl": 3, "fix_train.jsonl": 2, "clarify_train.jsonl": 3,
    "self_improved.jsonl": 2, "hard_fixed.jsonl": 2, "feedback_train.jsonl": 3,
    "beginner_train.jsonl": 4,       # beginner wording (gen_beginner.py): restate, then plan; friendly questions
    "v5_train.jsonl": 6,             # v5 hand-written: business words, app / action choice, Hinglish & voice, asking
    "session_train.jsonl": 5,        # sign in / open once, later steps use the session, sign out / close at the end
    # 8-16-step processes across 2-3 apps with the glue steps (to_records, now/parse/difference, json/to_table, OCR ->
    # extract) and parts as the step builder asks them: the combinations the model misses most. 4, not v5's 6: its
    # ~960 long rows come from 36 processes in ~27 variants each, so a process is already seen ~100 times at 4
    "decomposition_train.jsonl": 4,
    # messy wording (Indian English, story, voice, Hinglish, typos, very short; asking when a detail is missing) for
    # ~180 flows: each flow already has 6-9 phrasings, so 3 views give each flow about as many sights as a v5 row
    "wording_train.jsonl": 3,
    # wired multi-step flows (gen_dataflow.py): each step's output feeds the next, loops over what an earlier step
    # made, real conditions, the reader that fits the file type, retries with waits, exception paths, Document
    # Automation (DocFlow) and enterprise processes; every row passes the strict data-flow check and the grounding check
    "dataflow_train.jsonl": 4,
}
LONG_FILES = ("long_train.jsonl", "business2_train.jsonl", "scenarios_train.jsonl", "synth_pattern.jsonl")
LONG_CAP = 3.0
# the business processes the model fails on get more practice than the other long files (compact answers made
# them about 45% shorter, so this costs fewer tokens than before); the 4000-step run had seen them ~4.6 times
PROCESS_FILES = ("long_train.jsonl", "business2_train.jsonl")
PROCESS_CAP = 5.5
CATALOG_MIN = 3.0
MAX_VIEWS = 8.0
DEFAULT_WANT = 2.0
PACKING = 0.9                        # share of each 4096-token row that holds conversation (best-fit packing)
MARGIN = 1.1                         # the list is a little longer than the budget: chat_sft stops early when its
                                     # list runs out, so the step count, not the list, must end training
CHARS_PER_TOKEN = 2.8                # rendered rows (measured 2.7-3.0 with the 16k tokenizer)
SKIP = ("catalog.jsonl", "examples.jsonl", "val.jsonl", "val_kinds.jsonl", "render_report.json", "rl_train.jsonl", "rl_val.jsonl")


def file_stats(folder, names=None, chars_per_token=CHARS_PER_TOKEN):
    """{file name: (rows, mean tokens per row)} for the training files in folder: the files named in WANT and any other
    *_train.jsonl (a new data file gets DEFAULT_WANT views). Tokens are estimated from characters."""
    out = {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".jsonl") or name in SKIP or name.startswith(("val", "eval")):
            continue
        if name not in WANT and not name.endswith("_train.jsonl"):
            continue                       # train.jsonl (the union of the split files), logs, queues
        if names is not None and name not in names:
            continue
        rows = chars = 0
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows += 1
                    chars += len(line)
        if rows:
            out[name] = (rows, chars / rows / chars_per_token)
    return out


# files with their own view cap, whatever the recipe's max_views: the self-training answers are few (hundreds) and
# checker-proven, so they may be read up to 4 times (with the usual cap of 2 they reach only about 2% of a round)
FILE_MAX_VIEWS = {"rft_train.jsonl": 4.0,
                  # the split task's rows are short (a request and its numbered jobs, no context) and it is a format
                  # the model has never seen: 3 views are cheap and give it 8% of a round from ~20,000 rows
                  "split_train.jsonl": 3.0,
                  # round 4's job RFT rows (recipe 5rft): checker-proven own answers too, and its 40% share of a
                  # 1,200-step round is about 15.7M tokens; at 2 reads the kept rows of a capped sampling run (hundreds
                  # to a few thousand jobs) give only a few percent of it, so they are read up to 4 times as well
                  "jobrft_train.jsonl": 4.0}


def token_shares(stats, views):
    """{file: share of the planned training tokens} for a plan (views per row) over stats (rows, tokens per row):
    what mixture_table prints as %tokens, as fractions (rounded to 4 places)."""
    tok = {n: views[n] * stats[n][0] * stats[n][1] for n in views if n in stats}
    total = sum(tok.values()) or 1.0
    return {n: round(t / total, 4) for n, t in tok.items()}


def plan_mixture(stats, budget_tokens, want=None, long_cap=LONG_CAP, catalog_min=CATALOG_MIN, max_views=MAX_VIEWS,
                 process_cap=PROCESS_CAP, min_views=0.01):
    """Views per row for each file so the whole list fills budget_tokens (the tokens the SFT steps will read).
    stats: {name: (rows, mean tokens)}. Files get want[name] views (DEFAULT_WANT when not listed), times one common
    scale; long files never more than long_cap, the catalog never fewer than catalog_min, no file more than
    max_views. Returns {name: views} (floats)."""
    want = dict(WANT, **(want or {}))

    def cap(n, maxv):
        if n in FILE_MAX_VIEWS:
            return FILE_MAX_VIEWS[n]
        if n in PROCESS_FILES:
            return max(long_cap, process_cap)
        return long_cap if n in LONG_FILES else maxv

    def floor(n):
        return catalog_min if n == "train_catalog.jsonl" else 0.0

    def tokens(vs):
        return sum(vs[n] * stats[n][0] * stats[n][1] for n in vs)

    def fill(maxv):
        fixed, views = {}, {n: float(want.get(n, DEFAULT_WANT)) for n in stats}
        for _ in range(20):                              # scale the free files; pin the ones that hit a bound
            free = [n for n in views if n not in fixed]
            if not free:
                break
            rest = budget_tokens - sum(fixed[n] * stats[n][0] * stats[n][1] for n in fixed)
            base = sum(float(want.get(n, DEFAULT_WANT)) * stats[n][0] * stats[n][1] for n in free)
            s = rest / base if base > 0 else 1.0
            changed = False
            for n in free:
                v = float(want.get(n, DEFAULT_WANT)) * s
                if v > cap(n, maxv):
                    fixed[n], changed = cap(n, maxv), True
                elif v < floor(n):
                    fixed[n], changed = floor(n), True
                else:
                    views[n] = v
            if not changed:
                break
        views.update(fixed)
        return views

    views = fill(max_views)
    # every file at its cap and still short of the budget: the list must not run out before the last step (chat_sft
    # stops when it does), so max_views cannot hold. The files that are not long ones keep the views they have and
    # get more in their WANT proportions: max(views now, want x scale), the scale found by bisection to fill the
    # budget. (Before, they were all scaled from the same cap and every file ended with the same views: the platform's
    # own flows no more than the 30k generated ones.)
    short = budget_tokens - tokens(views)
    rest = [n for n in views if n not in LONG_FILES]
    if short > 0.01 * budget_tokens and rest:
        now = dict(views)

        def grown(sc):
            return {n: (max(now[n], float(want.get(n, DEFAULT_WANT)) * sc) if n in rest else now[n]) for n in now}
        lo, hi = 0.0, 1.0
        while tokens(grown(hi)) < budget_tokens and hi < 1e9:
            lo, hi = hi, hi * 2
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if tokens(grown(mid)) < budget_tokens else (lo, mid)
        views = grown(hi)
    # min_views: the smallest views a file gets (0.01; a short round passes less: 0.01 of a 50k-row file is 500 rows)
    return {n: round(max(v, min_views), 3 if min_views >= 0.01 else 5) for n, v in views.items()}


def mixture_table(stats, views, budget_tokens):
    """Lines of text: per file rows, tokens per row, views per row, share of the training tokens."""
    total = sum(views[n] * stats[n][0] * stats[n][1] for n in views) or 1
    lines = [f"{'file':26s} {'rows':>7s} {'tok/row':>7s} {'views':>6s} {'%tokens':>7s}"]
    for n in sorted(views, key=lambda x: -views[x] * stats[x][0] * stats[x][1]):
        lines.append(f"{n:26s} {stats[n][0]:7d} {stats[n][1]:7.0f} {views[n]:6.2f} "
                     f"{100 * views[n] * stats[n][0] * stats[n][1] / total:7.1f}")
    lines.append(f"list tokens {total / 1e6:.1f}M for a budget of {budget_tokens / 1e6:.1f}M "
                 f"({100 * min(1.0, budget_tokens / total):.0f}% of the list fits)")
    return lines


def budget(steps, tokens_per_step, packing=PACKING, margin=MARGIN):
    """Tokens of conversation the SFT steps read (steps x tokens per step x packing), times margin."""
    return int(steps * tokens_per_step * packing * margin)


# ---------------------------------------------------------------------------------------------- chat_sft.py patch
WINDOW_ANCHOR = "orig_model = model\nmodel = torch.compile(model, dynamic=False)\n"
WINDOW_FIX = '''# OOA: train with the attention window the checkpoint is served with. The model is built from the BASE config, whose
# sequence_len (and so the "L" window, gpt.py _compute_window_sizes) is the pretraining length; the SFT checkpoint
# saves --max-seq-len, so without this the served window would be one the model never trained with.
_base_seq = model.config.sequence_len
if _base_seq != args.max_seq_len:
    model.config.sequence_len = args.max_seq_len
    model.window_sizes = model._compute_window_sizes(model.config)
    if model.rotary_seq_len < args.max_seq_len * 10:
        _hd = model.config.n_embd // model.config.n_head
        model.rotary_seq_len = args.max_seq_len * 10
        model.cos, model.sin = model._precompute_rotary_embeddings(model.rotary_seq_len, _hd, device=model.cos.device)
assert model.window_sizes[-1][0] == args.max_seq_len, (model.window_sizes, args.max_seq_len)
print0(f"SFT attention window: base config sequence_len {_base_seq} -> {model.config.sequence_len}; "
       f"window per layer {[w for w, _ in model.window_sizes]}; rotary table {model.rotary_seq_len}")
'''
META_ANCHOR = '                "user_config": user_config, # inputs to the training script\n'
META_FIX = ('                "user_config": user_config, # inputs to the training script\n'
            '                "trained_window": orig_model.window_sizes[-1][0], # OOA: the window SFT trained with\n'
            '                "compute_dtype": str(COMPUTE_DTYPE).replace("torch.", ""), # OOA: bfloat16 / float16\n'
            '                "tokenizer_sha1": _ooa_tok_sha1(), # OOA: the model pack must carry this tokenizer\n')
TOK_SHA = '''
def _ooa_tok_sha1():   # OOA: the tokenizer this model trains with (model_backend.tokenizer_problem checks it)
    import hashlib as _h
    from nanochat.common import get_base_dir as _gbd
    with open(_os_ooa.path.join(_gbd(), "tokenizer", "tokenizer.pkl"), "rb") as _f:
        return _h.sha1(_f.read()).hexdigest()'''
TASKS_START = "train_tasks = ["
TASKS_END = "# total: 24K"
IMPORT_ANCHOR = "from tasks.smoltalk import SmolTalk"
LOADER_OLD = "            ids, mask = tokenizer.render_conversation(conversation)\n            conv_buffer.append((ids, mask))"
LOADER_NEW = ("            ids, mask = tokenizer.render_conversation(conversation, max_tokens=10**9)\n"
              "            if split == \"train\":\n"
              "                _seen[train_dataset.index_map[cursor][0]] += 1\n"
              "            if len(ids) <= row_capacity:\n"
              "                conv_buffer.append((ids, mask))\n"
              "            else:\n"
              "                skipped_long[0] += 1")
STEP_ANCHOR = "last_step = False # we will toggle this"
END_ANCHOR = 'print0(f"Total training time:'
END_REPORT = '''print0(f"Conversations skipped as longer than the window (not cut): {skipped_long[0]}")
print0("Training data actually read (rows fetched / rows in the file = views per row):")
for _i, (_name, _rows) in enumerate(_task_files):
    print0(f"  {_name:28s} {_seen[_i]:8d} / {_rows:6d} = {_seen[_i] / max(1, _rows):5.2f} views")
'''


NAN_STEPS = 5                        # steps in a row whose loss / gradients are not a number -> stop
SKIP_STOP = 50                       # steps in a row skipped for any reason (float16 overflow too) -> stop
SCALE_FLOOR = 1.0                    # float16: the GradScaler's scale is never let below this (see the step guard)
NAN_EXIT = 86                        # chat_sft's exit code then (train_pc.py and Colab cell 7 recognise it)
NAN_MARK = "OOA NAN STOP"            # the line it prints first
SKIP_MARK = "OOA SKIP"               # a training step that was skipped (nothing in the model changed)
LOSS_LOG_ANCHOR = '    print0(f"step {step:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f}'
VAL_ANCHOR = '        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")\n'

# --- the step guard (float16 with GradScaler, and bfloat16 / float32) -----------------------------------------------
# Why (the Colab T4 float16 incident: chunk 4 nan from step ~3447; the v5 run that ended with ALL weights nan):
#  - GradScaler checks the SCALED gradients for inf/nan, then multiplies them by 1/scale; the result is never checked.
#    Every skipped step halves the scale (it doubles only after 2000 clean steps), so frequent float16 overflows push
#    it down. At scale <= 2^-128, 1/scale is inf in float32 and the unscale turns zero gradients into nan WITHOUT
#    flagging the step: the optimizer then writes nan into every weight. Already at scale <= 2^-88 the few gradient
#    elements that did not underflow come back huge (6e-8 / 2^-110 ~ 1e26): AdamW's grad^2 overflows to inf, and its
#    state and weights go nan on the next step. -> the scale is floored at SCALE_FLOOR, and the gradients are checked
#    AFTER the unscale (their total norm): a step whose gradients are not finite is skipped whatever the scaler said.
#  - chat_sft looked at the LAST micro-batch's loss only: an overflow in micro-batches 1-3 skipped a step silently and
#    never counted for the NaN guard, and the printed loss (a running average) stayed nan for good after one nan step.
#    -> every micro-batch's loss is checked; a step with one that is not a number is skipped and printed (SKIP_MARK:
#    which micro-batch, the gradient norm, the scale), and the running average leaves it out.
#  - no gradient clipping in runs that started before FIXES (clipping would change their training against the chunks
#    already trained); NEW runs clip at CLIP_NORM ("fp16_safety", below).
# A skipped step changes nothing in the model or the optimizer state (no optimizer step, the gradients are dropped);
# with float16 the scale still drops (scaler.update with the step marked as overflowed), never below the floor.
MICRO_ANCHOR = ("    for micro_step in range(grad_accum_steps):\n        loss = model(x, y)\n"
                "        train_loss = loss.detach() # for logging\n")
MICRO_NEW = ("    _ooa_losses = []   # OOA: every micro-batch's loss (chat_sft looked at the last one only)\n"
             "    for micro_step in range(grad_accum_steps):\n        loss = model(x, y)\n"
             "        if (step + 1, micro_step + 1) in _ooa_inject:   # OOA test hook (env OOA_TEST_NAN): a nan loss\n"
             "            loss = loss * float(\"nan\")\n"
             "        _ooa_losses.append(loss.detach().float())\n"
             "        train_loss = loss.detach() # for logging\n")
OPT_ANCHOR = """    if scaler is not None:
        scaler.unscale_(optimizer)
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)
"""
OPT_NEW = """    _ooa_found = 0.0
    if scaler is not None:
        scaler.unscale_(optimizer)
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        if scaler.is_enabled():
            _ooa_found = float(sum(v.item() for v in scaler._found_inf_per_device(optimizer).values()))
    # OOA step guard (sft_setup): the micro-batch losses and the UNSCALED gradients must be finite, else no step
    _ooa_g = [p.grad.detach() for p in orig_model.parameters() if p.grad is not None]
    _ooa_gn = (torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in _ooa_g]))
               if _ooa_g else torch.zeros((), device=device))
    _ooa_v = torch.cat([torch.stack(_ooa_losses), _ooa_gn.reshape(1).float()])
    _ooa_flags = torch.stack([(~torch.isfinite(_ooa_v[:-1])).any(), ~torch.isfinite(_ooa_v[-1])]).float()
    if is_ddp_initialized():
        dist.all_reduce(_ooa_flags, op=dist.ReduceOp.MAX)   # every rank skips the same steps
    _ooa_vals = _ooa_v.tolist()
    _ooa_loss_bad, _ooa_grad_bad = bool(_ooa_flags[0].item()), bool(_ooa_flags[1].item())
    _ooa_gnorm = _ooa_vals[-1]
    # counts for the NaN stop: a loss that is not a number, or gradients that are not finite although the scaler saw
    # no overflow; a float16 overflow the scaler caught (finite losses) is its normal working: only skipped
    _ooa_bad_step = _ooa_loss_bad or (_ooa_grad_bad and _ooa_found == 0)
    if not _ooa_loss_bad:
        _ooa_step_loss[0] = sum(_ooa_vals[:-1]) / len(_ooa_vals[:-1])   # the step's loss: mean of its micro-batches
    if _ooa_loss_bad or _ooa_grad_bad or _ooa_found > 0:
        _ooa_skipped[0] += 1
        _ooa_skip_run[0] += 1
        _ooa_scale_was = scaler.get_scale() if scaler is not None and scaler.is_enabled() else None
        if _ooa_scale_was is not None:
            for v in scaler._found_inf_per_device(optimizer).values():
                v.fill_(1.0)                                 # marked as overflowed: update() lowers the scale
            scaler.update()
            if scaler.get_scale() < SCALE_FLOOR:
                scaler.update(new_scale=SCALE_FLOOR)         # never below the floor: 1/scale stays sane
        _ooa_mb = [i + 1 for i, v in enumerate(_ooa_vals[:-1]) if not _ooa_math.isfinite(v)]
        print0("SKIP_MARK step " + f"{step + 1:05d}: "
               + (f"loss not a number in micro-batch {_ooa_mb} of {grad_accum_steps}; " if _ooa_mb else "")
               + f"gradient norm {_ooa_gnorm:.4g}"
               + (f"; float16 overflow caught by GradScaler" if _ooa_found > 0 and not _ooa_mb else "")
               + (f"; scale {_ooa_scale_was:g} -> {scaler.get_scale():g}" if _ooa_scale_was is not None else "")
               + f": step skipped, the model is unchanged ({_ooa_skipped[0]} skipped in this run, "
               f"{_ooa_skip_run[0]} in a row)")
    else:
        _ooa_skip_run[0] = 0
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
    if scaler is not None and scaler.is_enabled() and scaler.get_scale() < SCALE_FLOOR:
        scaler.update(new_scale=SCALE_FLOOR)   # never below the floor: 1/scale stays sane
    model.zero_grad(set_to_none=True)
""".replace("SKIP_MARK", SKIP_MARK).replace("SCALE_FLOOR", repr(SCALE_FLOOR))
EMA_OLD = ("    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss.item() "
           "# EMA the training loss\n")
EMA_NEW = ("    if not _ooa_loss_bad:   # OOA: a skipped step's nan never enters the running average (mean of the "
           "micro-batches)\n"
           "        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * _ooa_step_loss[0]\n")
LOSS_TAIL_OLD = '| epoch: {current_epoch} | total time: {total_training_time/60:.2f}m")'
LOSS_TAIL_NEW = ('| epoch: {current_epoch} | total time: {total_training_time/60:.2f}m | gnorm: {_ooa_gnorm:.3g}'
                 ' | scale: {scaler.get_scale() if scaler is not None and scaler.is_enabled() else 1:g}'
                 ' | skipped: {_ooa_skipped[0]}")')
STEP_SETUP = ('skipped_long = [0]\n_ooa_bad_loss = [0]\n_ooa_skipped = [0]\n_ooa_skip_run = [0]\n'
              '_ooa_step_loss = [0.0]\n_ooa_loss_bad = False\n_ooa_gnorm = 0.0\n'
              '_ooa_inject = {tuple(int(v) for v in _p.split(":")) for _p in os.environ.get("OOA_TEST_NAN", "")'
              '.split(",") if _p}\n')
WEIGHT_NOTE = '''
def _ooa_weight_note(m):   # OOA: are the weights themselves broken, or only this computation?
    import torch as _t
    _bad = [n for n, p in m.named_parameters() if not bool(_t.isfinite(p.detach()).all())]
    if _bad:
        return f"{len(_bad)} weight tensor(s) hold nan/inf: " + ", ".join(_bad[:6])
    _big = max(((float(p.detach().abs().max()), n) for n, p in m.named_parameters()), default=(0.0, "-"))
    return (f"the weights are all finite (largest |w| {_big[0]:.4g} in {_big[1]}): the {COMPUTE_DTYPE} computation "
            "overflowed, the model itself is not nan")'''
LOSS_GUARD = f'''    # OOA: a step whose loss or gradients are not a number was skipped above (the model is unchanged); {NAN_STEPS} such
    # steps in a row (or {SKIP_STOP} skipped steps in a row for any reason) mean the run went unstable: stop before
    # anything is saved (a checkpoint is written only at the last step), so a broken model never replaces a good one.
    _ooa_bad_loss[0] = _ooa_bad_loss[0] + 1 if _ooa_bad_step else 0
    if _ooa_bad_loss[0] >= {NAN_STEPS} or _ooa_skip_run[0] >= {SKIP_STOP}:
        print0(f"{NAN_MARK}: " + (f"the training loss / gradients were not a number (nan/inf) for {NAN_STEPS} steps in "
               f"a row (step {{step}})" if _ooa_bad_loss[0] >= {NAN_STEPS} else f"{SKIP_STOP} steps in a row were "
               f"skipped (step {{step}}: float16 overflow the GradScaler could not get under)")
               + ": the training went unstable; " + _ooa_weight_note(orig_model) + ". Stopped; nothing was saved.")
        raise SystemExit({NAN_EXIT})
'''
VAL_GUARD = f'''        if not _ooa_math.isfinite(val_bpb):   # OOA: the model gives nan / inf: stop before anything is saved
            print0(f"{NAN_MARK}: Validation bpb is not a number ({{val_bpb}}) at step {{step}}"
                   + (": the start model is broken before any training step" if step == 0 else
                      ": the training went unstable") + "; " + _ooa_weight_note(orig_model)
                   + ". Stopped; nothing was saved.")
            raise SystemExit({NAN_EXIT})
'''


# --- fixes for NEW runs (sft_chunks stores the list in a new run's state["fixes"]; a run that started without them
# keeps exactly the patch it started with, so its remaining chunks train as its first ones did) -----------------------
# "steps_exact": chunk_command asks for steps x accum + 1 micro-batches and a step's learning rate is the schedule at
#   the START of the step (progress = step / steps). Before, nanochat's progress came from the prefetched micro-batch:
#   with one micro-batch per step (accum 1, a big GPU) the chunk stopped one step short, and with any accum the last
#   step of the run was taken at progress 1.0, i.e. learning rate 0 (a wasted step).
# "fp16_safety" (an external review of the T4 float16 runs, checked against nanochat 92d63d4):
#   - nanochat scales the AdamW learning rates by (d_model / 768) ** -0.5: 1.22 for our d_model 512, so the inherited
#     embedding lr 0.3 is 0.37 in effect (x init_lr_frac). A large embedding step grows wte, and float16 activations
#     (max 65504) overflow from the embeddings on: in float16 the effective embedding lr is lowered to
#     FP16_EMBEDDING_LR (value embeddings follow, nanochat gives them half of it).
#   - gradient clipping at CLIP_NORM after the unscale (float16 and bfloat16): the total norm of the UNSCALED
#     gradients is computed anyway (step guard); over CLIP_NORM every gradient tensor is scaled by CLIP_NORM / norm
#     in place before optimizer.step. Muon orthogonalises its update (its size does not follow the gradient's) and
#     AdamW divides by its running RMS, so clipping changes only how much one spike weighs in the momentum.
#   - the GradScaler starts each chunk where the chunk before ended (its state is saved in the checkpoint meta as
#     "ooa_scaler"), the first chunk at FP16_INIT_SCALE instead of 65536 (fewer overflow skips at the start); on a CPU
#     the scaler runs too (GradScaler(device_type)).
#   - max |wte| (and value embeddings) printed with every validation ("OOA wte"), to see an embedding blow-up coming.
#   - a micro-batch whose targets are all masked (no assistant token: its mean loss is 0/0 = nan) is not run: zero
#     gradients, not counted in the step's loss; a step with no micro-batch left is skipped.
FIXES = ("steps_exact", "fp16_safety")
FP16_EMBEDDING_LR = 0.08             # effective embedding lr in float16 (after the d_model scale, before init_lr_frac)
CLIP_NORM = 1.0
FP16_INIT_SCALE = 4096.0
WTE_MARK = "OOA wte"
PROGRESS_OLD = "        progress = max(progress, approx_progress) # only increase progress monotonically\n"
PROGRESS_NEW = ("        progress = step / _ooa_k  # OOA steps_exact: the schedule at the start of this step (never 1.0, "
                "never lr 0)\n")
OPT_SETUP_ANCHOR = ("optimizer = model.setup_optimizer(unembedding_lr=args.unembedding_lr, "
                    "embedding_lr=args.embedding_lr, matrix_lr=args.matrix_lr, weight_decay=0.0)\n")
FP16_LR = f'''if COMPUTE_DTYPE == torch.float16:   # OOA fp16_safety: nanochat scales AdamW lrs by (d_model/768)^-0.5
    _ooa_dscale = (orig_model.config.n_embd / 768) ** -0.5
    _ooa_emb = min(args.embedding_lr, {FP16_EMBEDDING_LR!r} / _ooa_dscale)
    if _ooa_emb < args.embedding_lr:
        _ooa_e0, _ooa_e1 = args.embedding_lr * _ooa_dscale, _ooa_emb * _ooa_dscale
        print0(f"OOA fp16: embedding lr {{args.embedding_lr:g}} -> {{_ooa_emb:.4g}} (effective {{_ooa_e0:.3g}} -> "
               f"{{_ooa_e1:.3g}}, d_model scale {{_ooa_dscale:.3f}})")
        args.embedding_lr = _ooa_emb
'''
SCALER_OLD = "scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None\n"
SCALER_NEW = f'''scaler = torch.amp.GradScaler(device_type, init_scale={FP16_INIT_SCALE!r}) if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None and isinstance(meta.get("ooa_scaler"), dict) and meta["ooa_scaler"].get("scale"):
    _ooa_sc = dict(meta["ooa_scaler"], scale=max(float(meta["ooa_scaler"]["scale"]), {SCALE_FLOOR!r}))
    scaler.load_state_dict(_ooa_sc)   # OOA fp16_safety: the scale the chunk before ended with
    print0(f"OOA fp16: GradScaler continues at scale {{scaler.get_scale():g}} (saved by the chunk before)")
elif scaler is not None:
    print0(f"OOA fp16: GradScaler starts at scale {{scaler.get_scale():g}}")
'''
META_SCALER = ('                "ooa_scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,'
               ' # OOA: the GradScaler state the next chunk continues\n')
WTE_PRINT = f'''        _ooa_wte = float(orig_model.transformer.wte.weight.detach().abs().max())   # OOA fp16_safety monitor
        _ooa_ve = max((float(p.detach().abs().max()) for p in orig_model.value_embeds.parameters()), default=0.0)
        print0(f"{WTE_MARK}: step {{step}} | max |wte| {{_ooa_wte:.4g}} | max |value embeds| {{_ooa_ve:.4g}}")
'''
MICRO_FIX = ("    _ooa_losses = []   # OOA: every micro-batch's loss (chat_sft looked at the last one only)\n"
             "    for micro_step in range(grad_accum_steps):\n"
             "        if (step + 1, micro_step + 1) in _ooa_inject_empty:   # OOA test hook (env OOA_TEST_EMPTY)\n"
             "            y = torch.full_like(y, -1)\n"
             "        if not bool((y >= 0).any()):   # OOA fp16_safety: no target (all masked): its loss would be nan\n"
             "            _ooa_empty[0] += 1\n"
             "            print0(f\"OOA EMPTY step {step + 1:05d}: micro-batch {micro_step + 1} has no target token: "
             "not run ({_ooa_empty[0]} in this run)\")\n"
             "            loss = orig_model.lm_head.weight.sum() * 0.0   # zero gradients, no nan\n"
             "        else:\n"
             "            loss = model(x, y)\n"
             "            if (step + 1, micro_step + 1) in _ooa_inject:   # OOA test hook (env OOA_TEST_NAN): a nan loss\n"
             "                loss = loss * float(\"nan\")\n"
             "            if (step + 1, micro_step + 1) in _ooa_inject_spike:   # OOA test hook (env OOA_TEST_SPIKE)\n"
             "                loss = loss * 1000.0\n"
             "            _ooa_losses.append(loss.detach().float())\n"
             "        train_loss = loss.detach() # for logging\n")
CLIP_OLD = ("    else:\n        _ooa_skip_run[0] = 0\n        if scaler is not None:\n            scaler.step(optimizer)\n")
CLIP_NEW = (f"    else:\n        _ooa_skip_run[0] = 0\n"
            f"        if _ooa_gnorm > {CLIP_NORM!r}:   # OOA fp16_safety: clip the (unscaled) gradients before the step\n"
            f"            for _g in _ooa_g:\n                _g.mul_({CLIP_NORM!r} / (_ooa_gnorm + 1e-6))\n"
            f"            _ooa_clipped[0] += 1\n"
            f"        if scaler is not None:\n            scaler.step(optimizer)\n")
STEP_SETUP_FIX = ('_ooa_k = max(1, (args.num_iterations - 1) // grad_accum_steps)   # OOA steps_exact: steps of '
                  'this chunk\n_ooa_empty = [0]\n_ooa_clipped = [0]\n'
                  '_ooa_inject_empty = {tuple(int(v) for v in _p.split(":")) for _p in os.environ.get("OOA_TEST_EMPTY", '
                  '"").split(",") if _p}\n'
                  '_ooa_inject_spike = {tuple(int(v) for v in _p.split(":")) for _p in os.environ.get("OOA_TEST_SPIKE", '
                  '"").split(",") if _p}\n')
END_FIX = ('print0(f"OOA: micro-batches without a target not run: {_ooa_empty[0]}; steps with clipped gradients: '
           '{_ooa_clipped[0]}")\n')


VAL_JOBS_FILES = ("val_jobs.jsonl", "val_split.jsonl")     # make_round3_data.py: read only by recipe 3jobs runs
# make_round3_data.py --stage 4jobs: held-out wired job rows and split rows with no sequence word (4jobs runs)
VAL_4JOBS_FILES = ("val_wired_jobs.jsonl", "val_split_noseq.jsonl")


def tasks_block(sft_dir, views, smoltalk_rows=0, seed=1):
    """The code that replaces chat_sft's train / val task lists: one OOADialogues per file with its views."""
    lines = ["import os as _os",
             "_task_files, train_tasks = [], []"]
    for n, v in sorted(views.items()):
        p = f"{sft_dir}/{n}"
        lines.append(f"if _os.path.exists({p!r}):")
        lines.append(f"    _t = OOADialogues({p!r}, views={v!r}, seed={seed})")
        lines.append(f"    train_tasks.append(_t); _task_files.append(({n!r}, _t.num_rows))")
    if smoltalk_rows > 0:
        lines.append(f"train_tasks.append(SmolTalk(split=\"train\", stop={int(smoltalk_rows)})); "
                     f"_task_files.append((\"smoltalk\", {int(smoltalk_rows)}))")
    lines += ["_seen = [0] * len(train_tasks)",
              "train_dataset = TaskMixture(train_tasks)",
              'print0(f"OOA training mixture: {len(train_dataset):,} rows from {len(train_tasks)} files")',
              # the validation loss reads the held-out families (val.jsonl) and, in a render that has it, the
              # stratified per-kind set (val_kinds.jsonl, render_dataset.py / kind_eval.py: never trained on); data
              # rendered before it (a run in progress) has no such file and validates exactly as it did
              f"val_dataset = TaskMixture([OOADialogues({sft_dir + '/val.jsonl'!r})]"
              f" + ([OOADialogues({sft_dir + '/val_kinds.jsonl'!r})] if _os.path.exists({sft_dir + '/val_kinds.jsonl'!r})"
              " else [])"
              # round 2b (train_pc --recipe 2b, OOA_VAL_EXTRA=1): + the held-out data-flow rows (val_dataflow.jsonl,
              # prep_round2b.py), so the best chunk is the one that learned the new rows without forgetting the old
              f" + ([OOADialogues({sft_dir + '/val_dataflow.jsonl'!r})] if _os.environ.get('OOA_VAL_EXTRA') == '1'"
              f" and _os.path.exists({sft_dir + '/val_dataflow.jsonl'!r}) else [])"
              # round 2d: + held-out composed processes (validation family pairs, make_compose_data.py)
              f" + ([OOADialogues({sft_dir + '/val_compose.jsonl'!r})] if _os.environ.get('OOA_VAL_EXTRA') == '1'"
              f" and _os.path.exists({sft_dir + '/val_compose.jsonl'!r}) else [])"
              # round 3 (train_pc --recipe 3jobs sets OOA_VAL_JOBS=1): + held-out job rows and split-task rows
              # (make_round3_data.py), so the best chunk is one that learned them; other recipes validate as before
              + "".join(f" + ([OOADialogues({sft_dir + '/' + v!r})] if _os.environ.get('OOA_VAL_JOBS') == '1'"
                        f" and _os.path.exists({sft_dir + '/' + v!r}) else [])" for v in VAL_JOBS_FILES)
              # 4jobs (OOA_VAL_4JOBS=1): + held-out wired job rows (unseen family pairs) and split rows with no
              # sequence word
              + "".join(f" + ([OOADialogues({sft_dir + '/' + v!r})] if _os.environ.get('OOA_VAL_4JOBS') == '1'"
                        f" and _os.path.exists({sft_dir + '/' + v!r}) else [])" for v in VAL_4JOBS_FILES)
              + ")"]
    return "\n".join(lines)


def opt_fix(opt):
    """OPT_NEW with the fp16_safety changes: no stack of an empty loss list, a step with no micro-batch left is
    skipped, the gradients are clipped at CLIP_NORM before the optimizer step."""
    for a, b in (("    _ooa_v = torch.cat([torch.stack(_ooa_losses), _ooa_gn.reshape(1).float()])\n",
                  "    _ooa_v = torch.cat([torch.stack(_ooa_losses) if _ooa_losses else _ooa_gn.new_zeros(0).float(),\n"
                  "                        _ooa_gn.reshape(1).float()])\n"),
                 ("    if not _ooa_loss_bad:\n        _ooa_step_loss[0] =",
                  "    if not _ooa_loss_bad and len(_ooa_vals) > 1:\n        _ooa_step_loss[0] ="),
                 ("    if _ooa_loss_bad or _ooa_grad_bad or _ooa_found > 0:\n",
                  "    if _ooa_loss_bad or _ooa_grad_bad or _ooa_found > 0 or not _ooa_losses:\n"),
                 ("               + f\"gradient norm {_ooa_gnorm:.4g}\"\n",
                  "               + (\"no micro-batch had a target token; \" if not _ooa_losses else \"\")\n"
                  "               + f\"gradient norm {_ooa_gnorm:.4g}\"\n"),
                 (CLIP_OLD, CLIP_NEW)):
        assert opt.count(a) == 1, "OPT_NEW changed: " + a.strip()[:60]
        opt = opt.replace(a, b, 1)
    return opt


# --- several GPUs (torch.distributed.run, one process per GPU; sft_chunks.chunk_command world > 1) ------------------
# nanochat 92d63d4 already runs chat_sft under torchrun: compute_init reads RANK / WORLD_SIZE, every rank reads its
# own conversations (the loader's cursor starts at the rank and steps by the world size), grad accumulation is
# total batch / (device batch x window x world size), the validation loss and the stop flag are all-reduced, and
# MuonAdamW averages the gradients inside its step and keeps its state split per rank (optim_<step>_rank<r>.pt). Our
# patches assumed one process; ddp_patch makes them rank-safe. It is applied ONLY to a script written for world > 1,
# so a one-GPU script stays byte for byte what it was:
#  - the step guard first averages the gradients over the ranks (one all_reduce, in place; the optimizer's own
#    average of equal tensors leaves them as they are): the finite check, the gradient norm, the "gnorm" printed and
#    the clipping at CLIP_NORM then see the whole batch's gradient, as on one GPU (with per-rank norms every rank
#    would clip differently). A parameter without a gradient gets zeros, so every rank reduces the same tensors.
#  - the step's loss (the "loss:" line, its running average) is the mean over every rank's micro-batches; "no
#    micro-batch had a target" is decided over all ranks (one rank skipping a step alone would hang the others)
#  - the end report (rows read per file = views, rows skipped as too long, empty micro-batches) sums the ranks
#  - meta "ooa_world": the number of GPUs whose optimizer files (one per rank) the checkpoint has; sft_chunks.
#    optimizer_choice never loads them on another number of GPUs
#  - the process group times out after OOA_NCCL_TIMEOUT seconds (default DDP_TIMEOUT): a rank that stops answering
#    fails the chunk instead of hanging it (with TORCH_NCCL_ASYNC_ERROR_HANDLING=1, set by train_pc)
#  - v7 slot dropout: every rank fills slots for its own rows (from its own share of the free slots), and before
#    each optimizer step the rows filled since the last step go to every rank (the rank that owns a slot's shard of
#    the optimizer then updates the filled row, not the old one), which also keeps each other rank's saved rows so
#    restore() puts every used slot back before the save
DDP_TIMEOUT = 600
DDP_MARK = "OOA ddp"
DDP_INIT_ANCHOR = "ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)\n"
DDP_INIT = f'''import datetime as _ooa_dt   # {DDP_MARK} (sft_setup.ddp_patch): a rank that stops answering fails the chunk
_ooa_init_pg = dist.init_process_group
def _ooa_init_pg_timeout(*_a, **_k):
    _k.setdefault("timeout", _ooa_dt.timedelta(seconds=int(os.environ.get("OOA_NCCL_TIMEOUT") or {DDP_TIMEOUT})))
    return _ooa_init_pg(*_a, **_k)
dist.init_process_group = _ooa_init_pg_timeout
'''
DDP_GUARD_ANCHOR = ("    # OOA step guard (sft_setup): the micro-batch losses and the UNSCALED gradients must be finite, "
                    "else no step\n")
DDP_GRADS = f'''    if is_ddp_initialized():   # {DDP_MARK}: the whole batch's gradient on every rank before the guard / norm / clip
        for _p in orig_model.parameters():
            if _p.requires_grad and _p.grad is None:
                _p.grad = torch.zeros_like(_p)   # every rank reduces the same tensors
        _ooa_red = [dist.all_reduce(_p.grad, op=dist.ReduceOp.AVG, async_op=True)
                    for _p in orig_model.parameters() if _p.grad is not None]
        for _w in _ooa_red:
            _w.wait()
'''
DDP_VALS_ANCHOR = "    _ooa_vals = _ooa_v.tolist()\n"
DDP_LOSS = f'''    # {DDP_MARK}: the step's loss and "any micro-batch with a target" over every rank's micro-batches
    _ooa_lt = torch.stack([_ooa_v[:-1].sum(), _ooa_v.new_tensor(float(_ooa_v.numel() - 1))])
    if is_ddp_initialized():
        dist.all_reduce(_ooa_lt)
    _ooa_lsum, _ooa_lcount = _ooa_lt.tolist()
    _ooa_any = _ooa_lcount > 0
'''
DDP_REPLACE = (("sum(_ooa_vals[:-1]) / len(_ooa_vals[:-1])", "_ooa_lsum / _ooa_lcount"),
               ("    if not _ooa_loss_bad and len(_ooa_vals) > 1:\n", "    if not _ooa_loss_bad and _ooa_any:\n"),
               ("    if _ooa_loss_bad or _ooa_grad_bad or _ooa_found > 0 or not _ooa_losses:\n",
                "    if _ooa_loss_bad or _ooa_grad_bad or _ooa_found > 0 or not _ooa_any:\n"))
DDP_META = f'                "ooa_world": ddp_world_size, # {DDP_MARK}: GPUs (one optimizer file each)\n'
DDP_END_ANCHOR = 'print0(f"Conversations skipped as longer than the window (not cut)'
DDP_SLOT_ANCHOR = "_v7_slots = _v7.SlotDropout("
DDP_SLOTS = f'''_ooa_slot_new = []   # {DDP_MARK}: v7 slot dropout on several GPUs (sft_setup.ddp_patch)
if ddp:
    _v7_slots.free = _v7_slots.free[ddp_rank::ddp_world_size]   # every rank fills its own share of the free slots
    _ooa_fill_one = _v7_slots._fill
    def _ooa_fill_ddp(s, action):
        _ooa_fill_one(s, action)
        _ooa_slot_new.append(s)
    _v7_slots._fill = _ooa_fill_ddp
def _ooa_slot_sync():
    """The slot rows each rank filled since the last call, to every rank (their saved rows kept for restore())."""
    if not ddp:
        return
    _m = orig_model
    _tabs = [_m.transformer.wte.weight] + [t.weight for t in _m.ve_tables()] + ([] if _m.config.tie else [_m.lm_head.weight])
    _n = torch.tensor([len(_ooa_slot_new)], dtype=torch.long, device=device)
    _ns = [torch.zeros_like(_n) for _ in range(ddp_world_size)]
    dist.all_gather(_ns, _n)
    with torch.no_grad():
        for _r, _nr in enumerate([int(x.item()) for x in _ns]):
            if _nr == 0:
                continue
            _ids = torch.tensor(_ooa_slot_new if _r == ddp_rank else [0] * _nr, dtype=torch.long, device=device)
            dist.broadcast(_ids, src=_r)
            _rows = [w[_ids].contiguous() if _r == ddp_rank else
                     torch.empty((_nr,) + tuple(w.shape[1:]), dtype=w.dtype, device=w.device) for w in _tabs]
            for _x in _rows:
                dist.broadcast(_x, src=_r)
            if _r == ddp_rank:
                continue
            for _s in _ids.tolist():
                if _s not in _v7_slots.saved:
                    _v7_slots.saved[_s] = (_m.transformer.wte.weight[_s].detach().clone(),
                                           [t.weight[_s].detach().clone() for t in _m.ve_tables()],
                                           None if _m.config.tie else _m.lm_head.weight[_s].detach().clone())
            for _w, _x in zip(_tabs, _rows):
                _w[_ids] = _x
            _m.slot_mask[_ids] = True
    _ooa_slot_new.clear()
'''
DDP_SLOT_STEP_ANCHOR = "    _ooa_found = 0.0\n"
DDP_SLOT_RESTORE_ANCHOR = "        _v7_slots.restore()"


def ddp_end(fixes):
    """The end-report sums over the ranks (before the report lines)."""
    extra = ["_ooa_empty"] if fixes else []
    return (f"if ddp:   # {DDP_MARK}: every rank read its own rows: the report counts all of them\n"
            f"    _ooa_cnt = torch.tensor(list(_seen) + [skipped_long[0]]"
            + "".join(f" + [{e}[0]]" for e in extra) + ", dtype=torch.long, device=device)\n"
            "    dist.all_reduce(_ooa_cnt)\n"
            "    _ooa_cnt = _ooa_cnt.tolist()\n"
            "    _seen[:] = _ooa_cnt[:len(_seen)]\n"
            "    skipped_long[0] = _ooa_cnt[len(_seen)]\n"
            + "".join(f"    {e}[0] = _ooa_cnt[len(_seen) + {i + 1}]\n" for i, e in enumerate(extra)))


def ddp_patch(s, fixes=(), v7=False):
    """The patched chat_sft text (patch_chat_sft, v7 included) -> the same for world > 1 (see DDP_TIMEOUT above)."""
    def once(a):
        assert s.count(a) == 1, "cannot patch for several GPUs: " + a.strip()[:60]
    for a in (DDP_INIT_ANCHOR, DDP_GUARD_ANCHOR, DDP_VALS_ANCHOR, META_ANCHOR, DDP_END_ANCHOR):
        once(a)
    s = s.replace(DDP_INIT_ANCHOR, DDP_INIT + DDP_INIT_ANCHOR, 1)
    s = s.replace(DDP_GUARD_ANCHOR, DDP_GRADS + DDP_GUARD_ANCHOR, 1)
    s = s.replace(DDP_VALS_ANCHOR, DDP_LOSS + DDP_VALS_ANCHOR, 1)
    for a, b in DDP_REPLACE:
        if a in s:
            once(a)
            s = s.replace(a, b, 1)
    s = s.replace(META_ANCHOR, META_ANCHOR + DDP_META, 1)
    s = s.replace(DDP_END_ANCHOR, ddp_end(fixes) + DDP_END_ANCHOR, 1)
    if v7:
        for a in (DDP_SLOT_ANCHOR, DDP_SLOT_STEP_ANCHOR, DDP_SLOT_RESTORE_ANCHOR):
            once(a)
        i = s.index("\n", s.index(DDP_SLOT_ANCHOR)) + 1                 # after the whole SlotDropout line
        s = s[:i] + DDP_SLOTS + s[i:]
        s = s.replace(DDP_SLOT_STEP_ANCHOR, f"    _ooa_slot_sync()   # {DDP_MARK}: slots the other ranks filled\n"
                      + DDP_SLOT_STEP_ANCHOR, 1)
        s = s.replace(DDP_SLOT_RESTORE_ANCHOR, f"        _ooa_slot_sync()   # {DDP_MARK}\n" + DDP_SLOT_RESTORE_ANCHOR, 1)
    return s


def patch_chat_sft(s, sft_dir, views, smoltalk_rows=0, seed=1, window_fix=True, fixes=(), arch=None, ddp=False):
    """chat_sft.py text (pinned nanochat) -> the patched text. Raises AssertionError when an anchor is missing
    (nanochat changed upstream): the notebook must stop rather than train without the window fix.
    window_fix=False leaves the window as nanochat has it (only for the comparison test).
    fixes: the FIXES a NEW run trains with (its state["fixes"]); () gives exactly the patch of the runs before them.
    arch: the start checkpoint's arch (base_arch(meta)); ARCH_V7 adds training/v7/patch_nanochat.patch_chat_sft_v7
    (GPTv7 + V7Tokenizer, slot dropout, v7 meta). Anything else (v6) gets exactly the patch it got before.
    ddp: the script runs on several GPUs (torch.distributed.run): ddp_patch on top; False gives exactly the
    one-GPU script."""
    fixes = set(fixes or ())
    unknown = fixes - set(FIXES)
    assert not unknown, f"unknown fixes {sorted(unknown)}"
    if arch == ARCH_V7:
        assert window_fix and set(FIXES) <= fixes, "a v7 SFT run is a new run: window fix and all FIXES (clipping)"
    for a in (WINDOW_ANCHOR, META_ANCHOR, TASKS_START, TASKS_END, IMPORT_ANCHOR, LOADER_OLD, STEP_ANCHOR, END_ANCHOR,
              LOSS_LOG_ANCHOR, VAL_ANCHOR):
        assert s.count(a) >= 1, "chat_sft.py changed upstream, cannot patch: " + a[:60]
    for a in (MICRO_ANCHOR, OPT_ANCHOR, EMA_OLD, LOSS_TAIL_OLD):          # the step guard: each exactly once
        assert s.count(a) == 1, "chat_sft.py changed upstream, cannot patch: " + a.strip()[:60]
    s = s.replace(IMPORT_ANCHOR, IMPORT_ANCHOR + "\nfrom tasks.ooa import OOADialogues\nimport math as _ooa_math"
                  + ("\nimport os as _os_ooa" + TOK_SHA if window_fix else "") + WEIGHT_NOTE, 1)
    a = s.index(TASKS_START)
    b = s.index("\n", s.index(TASKS_END))
    s = s[:a] + tasks_block(sft_dir, views, smoltalk_rows, seed) + s[b:]
    if window_fix:
        s = s.replace(WINDOW_ANCHOR, WINDOW_FIX + WINDOW_ANCHOR, 1)
        s = s.replace(META_ANCHOR, META_FIX, 1)
    s = s.replace(LOADER_OLD, LOADER_NEW, 1)
    fp16 = "fp16_safety" in fixes
    if fixes:
        for a in ((PROGRESS_OLD,) if "steps_exact" in fixes else ()) + ((OPT_SETUP_ANCHOR, SCALER_OLD) if fp16 else ()):
            assert s.count(a) == 1, "chat_sft.py changed upstream, cannot patch: " + a.strip()[:60]
    s = s.replace(STEP_ANCHOR, STEP_SETUP + (STEP_SETUP_FIX if fixes else "") + STEP_ANCHOR, 1)
    for a, b in ((MICRO_ANCHOR, MICRO_FIX if fp16 else MICRO_NEW), (OPT_ANCHOR, opt_fix(OPT_NEW) if fp16 else OPT_NEW),
                 (EMA_OLD, EMA_NEW), (LOSS_TAIL_OLD, LOSS_TAIL_NEW)):
        s = s.replace(a, b, 1)
    s = s.replace(END_ANCHOR, END_REPORT + (END_FIX if fixes else "") + END_ANCHOR, 1)
    i = s.index("\n", s.index(LOSS_LOG_ANCHOR)) + 1                  # after the whole "step ... | loss:" line
    s = s[:i] + LOSS_GUARD + s[i:]
    s = s.replace(VAL_ANCHOR, VAL_ANCHOR + VAL_GUARD + (WTE_PRINT if fp16 else ""), 1)
    if "steps_exact" in fixes:
        s = s.replace(PROGRESS_OLD, PROGRESS_NEW, 1)
    if fp16:
        s = s.replace(OPT_SETUP_ANCHOR, FP16_LR + OPT_SETUP_ANCHOR, 1)
        s = s.replace(SCALER_OLD, SCALER_NEW, 1)
        if window_fix:
            s = s.replace(META_FIX, META_FIX + META_SCALER, 1)
    if arch == ARCH_V7:
        s = _v7_patch().patch_chat_sft_v7(s, catalog=f"{sft_dir}/catalog.jsonl", seed=seed)
    if ddp:
        s = ddp_patch(s, fixes, v7=arch == ARCH_V7)
    return s


# ---------------------------------------------------------------------------------------------- v7 base checkpoints
# DESIGN_V7 section 8: an SFT run follows its start checkpoint's arch (meta "arch"); v7 is chosen only there. The v7
# code (training/v7) is imported only for a v7 checkpoint, so Colab / v6 runs never need it.
ARCH_V7 = "ooa-v7"


def _v7_patch():
    import sys
    d = os.path.dirname(os.path.abspath(__file__))
    if d not in sys.path:
        sys.path.insert(0, d)
    from v7 import patch_nanochat
    return patch_nanochat


def base_arch(meta):
    """"ooa-v7" for a v7 checkpoint's meta, else "ooa-v6" (every checkpoint before v7 has no "arch")."""
    return ARCH_V7 if isinstance(meta, dict) and meta.get("arch") == ARCH_V7 else "ooa-v6"


def v7_problem(meta, tokenizer_dir, checkpoint_dir=None):
    """Why a v7 start checkpoint must not train with this tokenizer folder (its registry sha differs, or the folder is
    a v6 one), or None; always None for a v6 checkpoint."""
    if base_arch(meta) != ARCH_V7:
        return None
    if not tokenizer_dir:
        return "no tokenizer folder for the v7 checkpoint"
    return _v7_patch().registry_problem(meta, tokenizer_dir, checkpoint_dir)


# ---------------------------------------------------------------------------------------------- broken weights
def nonfinite_tensors(path):
    """Names of the floating-point tensors with nan / inf in a saved model_<N>.pt or optim_<N>_rank0.pt (nested
    optimizer state is walked: "state.3.exp_avg"), each with "(nan)" or "(inf)". [] = all finite. Loaded on the CPU
    with weights_only=True. Raises what torch.load raises for a file that is not a saved state."""
    import torch
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    bad = []

    def walk(name, v):
        if torch.is_tensor(v):
            if v.is_floating_point() and not bool(torch.isfinite(v).all()):
                bad.append(f"{name} ({'nan' if bool(torch.isnan(v).any()) else 'inf'})")
        elif isinstance(v, dict):
            for k, x in v.items():
                walk(f"{name}.{k}" if name else str(k).removeprefix("_orig_mod."), x)
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(f"{name}[{i}]", x)
    walk("", sd)
    return bad


def newest_step(d8):
    """Highest N with model_N.pt and meta_N.json in d8, or None."""
    import re
    best = None
    if os.path.isdir(d8):
        for f in os.listdir(d8):
            m = re.match(r"model_(\d+)\.pt$", f)
            if m and os.path.exists(os.path.join(d8, f"meta_{m.group(1)}.json")):
                best = max(best or 0, int(m.group(1)))
    return best


def check_model_dir(d8):
    """(step, names of broken tensors) of the newest model in a chatsft_checkpoints/d8 folder; (None, None) when
    there is no model there."""
    step = newest_step(str(d8))
    if step is None:
        return None, None
    return step, nonfinite_tensors(os.path.join(str(d8), f"model_{step:06d}.pt"))


def short_list(names, n=6):
    """At most n names, then "and K more"."""
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def plan_for_notebook(sft_dir, steps, tokens_per_step, smoltalk_rows=0, smoltalk_tokens=500, want=None,
                      chars_per_token=None):
    """(views, stats, budget, table lines) for cell 7. chars_per_token: characters of a JSONL line per token of the
    base model's tokenizer (its tokenizer_card.json, base_setup.plan_chars_per_token); None = CHARS_PER_TOKEN, the
    old web-only tokenizer's."""
    stats = file_stats(sft_dir, chars_per_token=chars_per_token or CHARS_PER_TOKEN)
    b = budget(steps, tokens_per_step)
    if smoltalk_rows:
        b -= int(smoltalk_rows * smoltalk_tokens)
    views = plan_mixture(stats, b, want)
    return views, stats, b, mixture_table(stats, views, b)



# ------------------------------------------------------------------ the local PC notebook (training/local/train_pc.py)
# The neutral-record files of Drive sft/ that Colab cell 6d renders into sft_render (cell 1 NEW_FILES; the local
# notebook renders the same files when Drive has no sft_render). test_train_pc.py checks they match cell 1.
RENDER_EXTRA = ("long_train.jsonl", "business2_train.jsonl", "targeted_train.jsonl", "fix_train.jsonl",
                "clarify_train.jsonl", "beginner_train.jsonl", "v5_train.jsonl", "session_train.jsonl",
                "decomposition_train.jsonl", "wording_train.jsonl", "dataflow_train.jsonl")
# A top-up continues the newest SFT model for a few hundred steps on a CPU (about 1/25 of the Colab budget). Spread
# like the full mix, every file would get about 0.1-0.3 views and the round would teach little; so a top-up spends
# most of its tokens where the model is weakest and the data is newest: beginner wording (restate, then plan; ask
# when a detail only the user knows is missing) and the long business processes, then the clarify / targeted / fix
# files. TOPUP_REPLAY of the tokens replay all the other files in the full mix's proportions, so nothing learned is
# forgotten. Shares of files that are missing go to the others in proportion.
# decomposition_train / wording_train (the long multi-app processes and the messy wording, both newer than most
# models) have their own shares: in the replay alone they got 0.02-0.03 views (97% of their rows unseen).
# dataflow_train (wired multi-step flows, DocFlow and enterprise processes: what the complex-request test fails on)
# takes 0.25; the other shares shrink in proportion so shares + replay stay 1.
TOPUP_SHARES = {"beginner_train.jsonl": 0.20, "long_train.jsonl": 0.12, "business2_train.jsonl": 0.10,
                "decomposition_train.jsonl": 0.07, "wording_train.jsonl": 0.05,
                "clarify_train.jsonl": 0.04, "targeted_train.jsonl": 0.02, "fix_train.jsonl": 0.03,
                "feedback_train.jsonl": 0.02, "dataflow_train.jsonl": 0.25}
TOPUP_REPLAY = 0.10
# A refine (notebook MODE "refine", NVIDIA GPU) continues the finished Colab model (v5: 12000 steps) for REFINE_STEPS
# (train_pc.py: 1500, about 1/8 of the Colab budget). Its tokens go first to what is newest and was seen least: the v5
# hand-written rows and the session rows (made after the v5 run, so the v5 model never saw them), then the weak areas
# (beginner wording, the long business processes, clarify / targeted / fix, the user's own feedback). REFINE_REPLAY of
# the tokens replay every other file in the full mix's proportions so nothing learned is forgotten (the shares of
# missing files go to the others in proportion, so with no feedback the replay is about 18.6%).
# decomposition_train / wording_train get their own shares too: in the replay alone a 1500-step refine showed them
# 0.25-0.33 views (67-75% of their rows never seen); with 0.09 / 0.07 they get about 2 views each.
# dataflow_train: the wired multi-step / DocFlow rows no finished model has seen; the complex-request test
# (eval/complex_requests.jsonl, 0 of 48 correct for v7 step 12000) fails on exactly these habits. Its rows are long
# (~2,060 tokens), so it takes 0.29 and a round-2 refine runs --steps 2500 (about 1.7 views per row); the other
# shares shrink in proportion so shares + replay stay 1.
REFINE_SHARES = {"v5_train.jsonl": 0.11, "session_train.jsonl": 0.06, "decomposition_train.jsonl": 0.07,
                 "wording_train.jsonl": 0.05, "beginner_train.jsonl": 0.07, "long_train.jsonl": 0.06,
                 "business2_train.jsonl": 0.03, "clarify_train.jsonl": 0.02, "targeted_train.jsonl": 0.02,
                 "fix_train.jsonl": 0.02, "feedback_train.jsonl": 0.02, "dataflow_train.jsonl": 0.29}
REFINE_REPLAY = 0.18
# Round 2b (train_pc.py --recipe 2b): the round-2 refine (2500 steps, lr 0.35, REFINE_SHARES) made v7 worse (48 -> 41
# of 84): validation rose from its first chunk and the small files were read 5-6 times each. 2b is short and gentle:
# 800 steps at lr 0.08 with a 2-chunk warm-up, no file read more than REFINE2B_MAX_VIEWS times, 30% replay of
# everything else, and the long processes (set 3, the weakest set) and beginner wording ahead of the new data-flow rows.
REFINE2B_SHARES = {"dataflow_train.jsonl": 0.20, "decomposition_train.jsonl": 0.08, "long_train.jsonl": 0.08,
                   "beginner_train.jsonl": 0.08, "v5_train.jsonl": 0.06, "business2_train.jsonl": 0.04,
                   "session_train.jsonl": 0.04, "wording_train.jsonl": 0.04, "clarify_train.jsonl": 0.02,
                   "targeted_train.jsonl": 0.02, "fix_train.jsonl": 0.02, "feedback_train.jsonl": 0.02}
REFINE2B_REPLAY = 0.30
REFINE2B_MAX_VIEWS = 2.0
# Round 2c (train_pc.py --recipe 2c): 1.5 lakh new data-flow rows (make_big_dataflow.py -> dataflow_big_train.jsonl)
# and a 150,000-row examples file. Same gentle lr as 2b, longer (9,000 steps): the big file takes 55%, the weak areas
# (long processes, beginner wording) a little, 21% replays everything else so v7's skills stay. Round 2's
# dataflow_train.jsonl is moved aside by make_big_dataflow.py (the big file comes from the same generator).
REFINE2C_SHARES = {"dataflow_big_train.jsonl": 0.55, "decomposition_train.jsonl": 0.04, "long_train.jsonl": 0.04,
                   "beginner_train.jsonl": 0.04, "v5_train.jsonl": 0.02, "business2_train.jsonl": 0.02,
                   "session_train.jsonl": 0.02, "wording_train.jsonl": 0.02, "clarify_train.jsonl": 0.01,
                   "targeted_train.jsonl": 0.01, "fix_train.jsonl": 0.01, "feedback_train.jsonl": 0.01}
REFINE2C_REPLAY = 0.21
# 2d (train_pc --recipe 2d): composed long processes (compose_flows.py, make_compose_data.py) get the largest share; the
# single processes of 2c stay in the mix so short requests are not forgotten
REFINE2D_SHARES = {"compose_train.jsonl": 0.45, "dataflow_big_train.jsonl": 0.15, "decomposition_train.jsonl": 0.04,
                   "long_train.jsonl": 0.04, "beginner_train.jsonl": 0.04, "v5_train.jsonl": 0.02,
                   "business2_train.jsonl": 0.02, "session_train.jsonl": 0.02, "wording_train.jsonl": 0.02,
                   "clarify_train.jsonl": 0.01, "targeted_train.jsonl": 0.01, "fix_train.jsonl": 0.01,
                   "feedback_train.jsonl": 0.01}
REFINE2D_REPLAY = 0.16
# 2e (train_pc --recipe 2e, make_round2e_data.py): processes composed toward what the installed model got wrong on a
# probe of training family pairs (data_engine.py), missing-step drills made from them, 2d's composed rows kept so
# composing in general is not traded for the targets, and the single processes so short requests stay
REFINE2E_SHARES = {"compose2e_train.jsonl": 0.30, "fix2e_train.jsonl": 0.10, "compose_train.jsonl": 0.15,
                   "dataflow_big_train.jsonl": 0.12, "decomposition_train.jsonl": 0.04, "long_train.jsonl": 0.04,
                   "beginner_train.jsonl": 0.04, "v5_train.jsonl": 0.02, "business2_train.jsonl": 0.02,
                   "session_train.jsonl": 0.02, "wording_train.jsonl": 0.02, "clarify_train.jsonl": 0.01,
                   "targeted_train.jsonl": 0.01, "fix_train.jsonl": 0.01, "feedback_train.jsonl": 0.01}
REFINE2E_REPLAY = 0.09
# rft (train_pc --recipe rft, make_rft_data.py): the installed model's own answers that the checker proved correct
# (best of 8 per request, hard requests first), asked for 35%; the 4-view cap (FILE_MAX_VIEWS) gives about 8-15% of
# the round for 400-800 kept answers; the rest replays everything so the model keeps what it knows
REFINE_RFT_SHARES = {"rft_train.jsonl": 0.35}
REFINE_RFT_REPLAY = 0.65
# 2e2 (train_pc --recipe 2e2, make_round2e_data.py --round 2e2; notes/ROUND_2E_PLAN.md step 4): the 2e data made
# again (probe of the model installed then, the longest part moved last in half the draws) plus the three new kinds of
# drill: glue steps between two parts, look-alike actions told apart by one word, Hinglish / casual wording of known
# flows. Targeted composed 25%, glue 10%, near-miss 8%, fix drills 8%, Hinglish 6%, 2d composed 10%, data-flow 10%;
# the rest (23%): 2e's own files when the 2e kit ran (3%), the weak areas of earlier rounds and a replay of the others
REFINE2E2_SHARES = {"compose2e2_train.jsonl": 0.25, "glue2e_train.jsonl": 0.10, "nearmiss2e_train.jsonl": 0.08,
                    "fix2e2_train.jsonl": 0.08, "reword2e_train.jsonl": 0.06, "compose_train.jsonl": 0.10,
                    "dataflow_big_train.jsonl": 0.10, "compose2e_train.jsonl": 0.02, "fix2e_train.jsonl": 0.01,
                    "decomposition_train.jsonl": 0.03, "long_train.jsonl": 0.03, "beginner_train.jsonl": 0.03,
                    "wording_train.jsonl": 0.02, "v5_train.jsonl": 0.01, "business2_train.jsonl": 0.01,
                    "session_train.jsonl": 0.01, "clarify_train.jsonl": 0.01}
REFINE2E2_REPLAY = 0.05
# 2e2rft (the all-in-one kit): 2e2's mix at 90% and the self-training answers (make_rft_data.py, train_data/rft ->
# rft_train.jsonl) asked for 10%. They are few, so the 4-view cap (FILE_MAX_VIEWS) decides: 400-800 kept answers give
# about 3-6% of the round's tokens. rft_train.jsonl is optional: when the self-training step kept nothing, its share
# goes to the others (plan_topup)
REFINE2E2RFT_SHARES = dict({k: round(v * 0.9, 6) for k, v in REFINE2E2_SHARES.items()}, **{"rft_train.jsonl": 0.10})
REFINE2E2RFT_REPLAY = round(REFINE2E2_REPLAY * 0.9, 6)
# files a recipe exists to train on: plan_topup moves a missing file's share to the others, which is right for the
# optional ones (2e's files when the 2e kit did not run) but not for these (recipe_missing, train_pc --check)
RECIPE_NEEDS = {"2e2": ("compose2e2_train.jsonl", "fix2e2_train.jsonl", "glue2e_train.jsonl", "nearmiss2e_train.jsonl",
                        "reword2e_train.jsonl")}
RECIPE_NEEDS["2e2rft"] = RECIPE_NEEDS["2e2"]
# 3jobs (train_pc --recipe 3jobs, make_round3_data.py): a long request is answered job by job (serving
# request_split.py + Router._split_run). Two new files: jobs_train.jsonl (one job of a longer request, with ALL the
# earlier jobs' variables in "Variables:", as the server passes them) and split_train.jsonl (the split task: the request
# -> "Jobs: 1. .. 2. .." or "Jobs: one"). Earlier rounds lost set-1 points (short requests): their replay was 5-9% of
# the tokens, spread by WANT x tokens, so the 1.5 lakh data-flow rows took most of it and the base SFT files (the short
# single requests, catalog wording, chat) got almost nothing. Here the base SFT mixture has its own explicit shares
# (REFINE3_BASE, 44%): every file of the original SFT, in about its proportions in that mix; the rounds' files keep a
# little (17.5%) so composing is not traded away, and REFINE3_REPLAY (5.5%) covers whatever else is in the folder.
REFINE3_BASE = {"synth_train.jsonl": 0.05, "natural_train.jsonl": 0.04, "core_train.jsonl": 0.03,
                "chains_train.jsonl": 0.03, "combos_train.jsonl": 0.03, "tools_train.jsonl": 0.02,
                "notask_train.jsonl": 0.02, "scenarios_train.jsonl": 0.02, "targeted_train.jsonl": 0.02,
                "v5_train.jsonl": 0.04, "beginner_train.jsonl": 0.04, "session_train.jsonl": 0.02,
                "wording_train.jsonl": 0.02, "clarify_train.jsonl": 0.01, "fix_train.jsonl": 0.01,
                # the platform's real flows, catalog questions and pattern flows (the 11 Dec recheck: left to the
                # replay they got 0.1-0.5% of the tokens)
                "train_flows.jsonl": 0.02, "train_catalog.jsonl": 0.01, "synth_pattern.jsonl": 0.01}
REFINE3_ROUNDS = {"dataflow_big_train.jsonl": 0.04, "compose2e2_train.jsonl": 0.02, "compose_train.jsonl": 0.02,
                  "glue2e_train.jsonl": 0.01, "nearmiss2e_train.jsonl": 0.01, "reword2e_train.jsonl": 0.01,
                  "fix2e2_train.jsonl": 0.01, "decomposition_train.jsonl": 0.02, "long_train.jsonl": 0.01,
                  "business2_train.jsonl": 0.01, "compose2e_train.jsonl": 0.01, "fix2e_train.jsonl": 0.005}
REFINE3_SHARES = dict({"jobs_train.jsonl": 0.25, "split_train.jsonl": 0.08}, **REFINE3_BASE, **REFINE3_ROUNDS)
# what is left for files no share names (rft_train, older round files ...), spread by WANT x tokens: small on purpose,
# so it cannot pull the mix back to the big old round files
REFINE3_REPLAY = 0.055
RECIPE_NEEDS["3jobs"] = ("jobs_train.jsonl", "split_train.jsonl")
# 4jobs (round 3 stage 3b, train_pc --recipe 4jobs, make_round3_data.py --stage 4jobs; notes/ROUND_4_PLAN.md A): the
# job-by-job and step-by-step paths with wired gold. The plan's shares are ROW shares of a ~75k-row round (2 epochs):
# G1 wired job rows 28%, G3 state rows 15%, G2 split rows 10% (the new grammar's rows 70% of it, 3jobs' split rows 30%),
# G4 fix rows from the model's own failures 8%, the base SFT's short singles 32% (REFINE3_BASE without synth_train,
# which is left out of the round altogether), 3jobs' job rows 4%, and a 3% token replay of every other file.
# plan_for_local turns the row shares into token shares with the files' own tokens per row (row_token_shares).
REFINE4_G = {"G1": 0.28, "G2": 0.10}            # the two shares the oracle-split run may move (MIX4_FILE)
REFINE4_FIXED = {"state_train.jsonl": 0.15, "own_fix_train.jsonl": 0.08, "jobs_train.jsonl": 0.04}
REFINE4_G2_GRAMMAR = 0.7                        # share of G2 that is the new grammar's rows (the rest: split_train)
REFINE4_DROP = ("synth_train.jsonl",)           # never read by a 4jobs round (not even in the replay)
_BASE4 = {n: s for n, s in REFINE3_BASE.items() if n not in REFINE4_DROP}
REFINE4_BASE = {n: round(s * 0.32 / sum(_BASE4.values()), 6) for n, s in _BASE4.items()}
# second-job near-miss drills (pair2_drills.py through make_round3_data --stage 4jobs; notes/RECURSIVE_PLAN.md step 0):
# the same-app pairs the model confuses most, decided in job 2 of a joined request. Taken from the replay: with the
# drill file the other-file replay is REFINE4_REPLAY, without it REFINE4_REPLAY + this share (3%, as before).
REFINE4_PAIRDRILL = {"pairdrill_train.jsonl": 0.02}
REFINE4_REPLAY = 0.01
MIX4_FILE = "mix_4jobs.json"     # sft_render/<this>: {"G1", "G2"} from make_round3_data (the oracle-split advice)
RECIPE_NEEDS["4jobs"] = ("wired_jobs_train.jsonl", "state_train.jsonl", "grammar_split_train.jsonl",
                         "own_fix_train.jsonl", "jobs_train.jsonl", "split_train.jsonl")
RECIPE_NEEDS["4jobsprobe"] = RECIPE_NEEDS["4jobs"]
REFINE4_RECIPES = ("4jobs", "4jobsprobe")       # the probe: the same mix, a short run (train_pc.RECIPES)
# recipes whose model learned the split task: train_pc marks such a model (meta ooa_local.split_task), and eval_pc
# writes settings.split into the render_report.json of the pack it scores / installs (Router.supports_split)
SPLIT_RECIPES = ("3jobs",) + REFINE4_RECIPES
# recipes whose model learned the step path (state rows, Router._step_run): meta ooa_local.step_task
STEP_RECIPES = REFINE4_RECIPES


# 4rft (round 3 stage 3c retrain, notes/ROUND_4_PLAN.md C step 4): kept answers 40% (make_rft_data.py strict keep ->
# rft_train.jsonl), own-fix rows 20% (make_own_fix.py on the 3c failures -> own_fix_train.jsonl), 4jobs replay 40%
# (the 4jobs row shares of its named files, own_fix left out, with their oracle mix), ROW shares turned into token
# shares as 4jobs does. Only those files are read: synth_train and every REFINE4_DROP file stay out, and so does every
# other file (a one-epoch run is a few million tokens: plan_mixture's smallest view, 0.01, of the 1.5-lakh-row
# data-flow file alone would be a fifth of it, so 4jobs' 3% other-file replay cannot be kept at its size here).
# One epoch: the step count is what reads each kept row once (epoch_steps); train_pc marks the model with the split
# and step tasks (it is trained on the 4jobs job, split and state rows again).
REFINE4RFT_KEPT = {"rft_train.jsonl": 0.40}
REFINE4RFT_FIX = {"own_fix_train.jsonl": 0.20}
REFINE4RFT_REPLAY4 = 0.40                       # the 4jobs mix's named files as replay
REFINE4RFT_RECIPES = ("4rft",)
REFINE4RFT_EPOCHS = 1
EPOCH_MIN_STEPS = 150                           # a run shorter than this is noise (3 chunks of 50 steps)
EPOCH_MAX_STEPS = 600                           # RECURSIVE_PLAN idea 1: one epoch capped at 600 steps (the carried
                                                # kept rows grow round by round; past the cap the rows are read < once)
REFINE4RFT_MIN_VIEWS = 0.0005                   # a one-epoch run is short: a big base file's 1% would swamp its share
RECIPE_NEEDS["4rft"] = ("rft_train.jsonl", "own_fix_train.jsonl") + RECIPE_NEEDS["4jobs"]
SPLIT_RECIPES = SPLIT_RECIPES + REFINE4RFT_RECIPES  # 4rft replays the 4jobs split / job / state rows:
STEP_RECIPES = STEP_RECIPES + REFINE4RFT_RECIPES    # its model keeps both marks (train_pc.mark_split_task)


def refine4rft_shares(g1=None, g2=None):
    """The 4rft row shares (they sum to 1): kept 40%, own fix 20%, the 4jobs files' shares (own_fix_train left out)
    scaled to the 40% replay."""
    four = {n: s for n, s in refine4_shares(g1, g2).items() if n not in REFINE4RFT_FIX and n not in REFINE4RFT_KEPT}
    room = REFINE4RFT_REPLAY4
    have = sum(four.values()) or 1.0
    out = {n: round(s * room / have, 6) for n, s in four.items()}
    out.update(REFINE4RFT_KEPT)
    out.update(REFINE4RFT_FIX)
    return out


def refine4rft_replay():
    """The 4rft token share of the files no share names: none (see the recipe's note)."""
    return 0.0


def plan_refine4rft(stats, budget_tokens, mix=None):
    """(views, stats used) for a 4rft run: the 4rft shares as token shares over the files they name, nothing else
    (REFINE4_DROP never)."""
    mix = mix or {}
    named = refine4rft_shares(mix.get("G1"), mix.get("G2"))
    stats = {n: s for n, s in stats.items() if named.get(n, 0) > 0 and n not in REFINE4_DROP}
    shares = row_token_shares(stats, named, 1.0)
    return plan_topup(stats, budget_tokens, shares, 0.0, max_views=REFINE2B_MAX_VIEWS, min_views=REFINE4RFT_MIN_VIEWS), stats


def epoch_steps(stats, tokens_per_step, mix=None, epochs=REFINE4RFT_EPOCHS, packing=PACKING,
                lo=EPOCH_MIN_STEPS, hi=EPOCH_MAX_STEPS):
    """Steps of a 4rft run: the kept rows (rft_train.jsonl) read `epochs` times at their token share of the mix
    (chat_sft reads steps x tokens_per_step x packing tokens), between lo and hi. None without kept rows."""
    mix = mix or {}
    named = refine4rft_shares(mix.get("G1"), mix.get("G2"))
    st = {n: s for n, s in stats.items() if n in named and n not in REFINE4_DROP}
    kept = next(iter(REFINE4RFT_KEPT))
    if kept not in st:
        return None
    share = row_token_shares(st, named, 1.0).get(kept)
    if not share:
        return None
    tokens = epochs * st[kept][0] * st[kept][1] / share
    return int(max(lo, min(hi, math.ceil(tokens / (tokens_per_step * packing)))))


def refine4_shares(g1=None, g2=None):
    """The 4jobs row shares (shares + REFINE4_REPLAY = 1). g1 / g2: the oracle-split advice (24% / 18%); the base and
    the other parts then give up the difference in proportion, so the sum stays 1."""
    g1 = REFINE4_G["G1"] if g1 is None else float(g1)
    g2 = REFINE4_G["G2"] if g2 is None else float(g2)
    rest = dict(REFINE4_FIXED, **REFINE4_PAIRDRILL, **REFINE4_BASE)
    room = 1.0 - REFINE4_REPLAY - g1 - g2
    have = sum(rest.values())
    scale = 1.0 if abs(room - have) < 1e-4 else (room / have if have else 0.0)   # the plan's shares: as written
    out = {"wired_jobs_train.jsonl": g1, "grammar_split_train.jsonl": round(g2 * REFINE4_G2_GRAMMAR, 6),
           "split_train.jsonl": round(g2 * (1 - REFINE4_G2_GRAMMAR), 6)}
    out.update({n: round(s * scale, 6) for n, s in rest.items()})
    return out


def read_mix4(sft_dir):
    """{"G1", "G2"} written by make_round3_data --stage 4jobs (MIX4_FILE), or {} (the plan's shares). G1 may be 0:
    the probe killed G1 (--no-g1), so the wired job rows are not trained."""
    try:
        with open(os.path.join(sft_dir, MIX4_FILE), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict):
        return {}
    return {k: float(d[k]) for k in ("G1", "G2") if isinstance(d.get(k), (int, float)) and not isinstance(d[k], bool)
            and (0 <= d[k] < 1 if k == "G1" else 0 < d[k] < 1)}


def row_token_shares(stats, row_shares, total=1.0):
    """Row shares -> token shares (summing to total) for the files that are in stats: share x tokens per row."""
    w = {n: s * stats[n][1] for n, s in row_shares.items() if n in stats and s > 0}
    sw = sum(w.values())
    return {n: round(total * v / sw, 6) for n, v in w.items()} if sw else {}


def plan_refine4(stats, budget_tokens, mix=None):
    """(views, stats used) for a 4jobs round: REFINE4_DROP files left out, the row shares (refine4_shares with the
    oracle mix) as token shares, REFINE4_REPLAY for the rest, at most REFINE2B_MAX_VIEWS views per row."""
    mix = mix or {}
    named = refine4_shares(mix.get("G1"), mix.get("G2"))
    # a part whose share is 0 (G1 killed by the probe) is left out, not read in the replay
    stats = {n: s for n, s in stats.items() if n not in REFINE4_DROP and named.get(n, 1) > 0}
    replay = refine4_replay(stats)
    shares = row_token_shares(stats, named, 1.0 - replay)
    return plan_topup(stats, budget_tokens, shares, replay, max_views=REFINE2B_MAX_VIEWS), stats


def refine4_replay(stats):
    """The 4jobs other-file replay: REFINE4_REPLAY, plus the drill share when the drill file is not there (a 4jobs
    round made before the drills replays 3% as it did)."""
    return round(REFINE4_REPLAY + sum(v for n, v in REFINE4_PAIRDRILL.items() if n not in stats), 6)


# 5one (round 4 SFT "4one", notes/ROUND4_FIX_PLAN.md 4b; train_pc --recipe 5one): the whole-flow skill. Round 3's
# 4jobs mix gave the whole composed-flow files only the 1% replay (REFINE4_REPLAY, with plan_mixture's 0.01-view
# floor): about 3% of the tokens, while wired job rows took 34% and state rows 22%, and composed fell from 20.5 to 19
# of 150. Here every file the plan's table names has an explicit TOKEN share (the plan's table is in tokens, so no
# row -> token step), and only REFINE5_REPLAY (2%) is spread over the files no share names. The 4jobs recipe and its
# shares are untouched. Files the round-4 data step makes new (split-job rows, bookkeeping drills) are optional:
# plan_topup gives a missing file's share to the others (the table says so), the others are RECIPE_NEEDS.
REFINE5_COMPOSED = {"compose2e2_train.jsonl": 0.07, "compose_train.jsonl": 0.05, "dataflow_big_train.jsonl": 0.05,
                    "glue2e_train.jsonl": 0.03}                                   # whole composed flows 20%
REFINE5_SPLITJOBS = {"splitjobs_train.jsonl": 0.18}    # one clause from the serving splitter, composed wording (new)
REFINE5_BASE = {n: round(s * 0.18 / sum(_BASE4.values()), 6) for n, s in _BASE4.items()}   # base singles 18%
REFINE5_WIRED = {"wired_jobs_train.jsonl": 0.15}       # with 1:1 twins, job 1 rows 0.3, depth 4 at 15% (make_jobs_data
                                                       # --wired-twin-share 1 --wired-first-share 0.3 --wired-depths ..)
REFINE5_JOBS = {"jobs_train.jsonl": 0.05, "split_train.jsonl": 0.02, "grammar_split_train.jsonl": 0.01}  # 3jobs 8%
REFINE5_DRILLS = {"pairdrill_train.jsonl": 0.025, "nearmiss2e_train.jsonl": 0.025}       # format / pair drills 5%
REFINE5_LONG = {"decomposition_train.jsonl": 0.02, "long_train.jsonl": 0.02}              # 4%
REFINE5_FIX = {"own_fix_train.jsonl": 0.04}            # from the model's real failures
REFINE5_BOOKKEEP = {"bookkeep_train.jsonl": 0.03}      # connect/disconnect, open/save/close, list add/size (new)
REFINE5_STATE = {"state_train.jsonl": 0.03}            # 35% stop rows (make_state_rows --stop-share 0.35)
REFINE5_SHARES = dict(**REFINE5_COMPOSED, **REFINE5_SPLITJOBS, **REFINE5_BASE, **REFINE5_WIRED, **REFINE5_JOBS,
                      **REFINE5_DRILLS, **REFINE5_LONG, **REFINE5_FIX, **REFINE5_BOOKKEEP, **REFINE5_STATE)
REFINE5_REPLAY = 0.02                                  # every other file (REFINE4_DROP never)
REFINE5_OPTIONAL = tuple(REFINE5_SPLITJOBS) + tuple(REFINE5_BOOKKEEP)
REFINE5_RECIPES = ("5one",)
# the files 5one exists to train on (recipe_missing / train_pc --check): the composed files, the wired / job / split /
# state rows and own_fix; the drills, decomposition / long and the base files keep their shares when present
RECIPE_NEEDS["5one"] = tuple(REFINE5_COMPOSED) + tuple(REFINE5_WIRED) + tuple(REFINE5_JOBS) + tuple(REFINE5_FIX) \
    + tuple(REFINE5_STATE)
SPLIT_RECIPES = SPLIT_RECIPES + REFINE5_RECIPES        # trained on job, split and state rows: both marks
STEP_RECIPES = STEP_RECIPES + REFINE5_RECIPES


def plan_refine5(stats, budget_tokens):
    """(views, stats used) for a 5one round: REFINE5_SHARES as token shares, REFINE5_REPLAY over the other files,
    REFINE4_DROP left out, at most REFINE2B_MAX_VIEWS views per row and a small view floor (REFINE4RFT_MIN_VIEWS) so
    no unnamed file is lifted to 1% of its rows."""
    stats = {n: s for n, s in stats.items() if n not in REFINE4_DROP}
    return plan_topup(stats, budget_tokens, REFINE5_SHARES, REFINE5_REPLAY, max_views=REFINE2B_MAX_VIEWS,
                      min_views=REFINE4RFT_MIN_VIEWS), stats


# 5rft (round 4 job RFT, notes/ROUND4_FIX_PLAN.md 4c; train_pc --recipe 5rft, from the 4one model): the model's own
# job answers that the checker passes and that are in-order exact against the job's must list (make_rft_data.py
# --chains -> jobrft_train.jsonl), then the 5one mix as replay. The plan's table: kept rows 25%, verified ultra
# outputs rewritten as single fast-call rows 15%, 5one replay 60%. There is no cheap way to the ultra rows (ultra
# answers a composed request in about 13 calls, 24.5 s on a T4: 3,000 train requests would be about 20 GPU h, and
# the composed sets ultra was run on are held out), so REFINE5RFT_ULTRA goes to the kept rows: 40% kept, 60% replay.
# Token shares, as 5one; the replay is REFINE5_SHARES and REFINE5_REPLAY scaled to REFINE5RFT_REPLAY5, so the 5one
# mix keeps its own proportions (rft_train.jsonl of round 3 is an unnamed file there: part of the small replay).
# At most REFINE2B_MAX_VIEWS views per row, except the kept rows: FILE_MAX_VIEWS lets them be read up to 4 times; with
# fewer kept rows than the share needs even then, plan_topup gives the rest of their share to the replay (the mixture
# table says so, train_pc keeps the shares in its state.json and round3_run reports the kept share reached).
REFINE5RFT_KEPT = {"jobrft_train.jsonl": 0.25}
REFINE5RFT_ULTRA = 0.15                         # no cheap path to verified ultra rows: given to the kept rows
REFINE5RFT_REPLAY5 = 0.60                       # the 5one mix as replay
REFINE5RFT_RECIPES = ("5rft",)
RECIPE_NEEDS["5rft"] = tuple(REFINE5RFT_KEPT) + RECIPE_NEEDS["5one"]
SPLIT_RECIPES = SPLIT_RECIPES + REFINE5RFT_RECIPES     # it replays the job, split and state rows of 5one: both marks
STEP_RECIPES = STEP_RECIPES + REFINE5RFT_RECIPES


def refine5rft_shares():
    """(token shares of the named files, replay share of the other files) of a 5rft run; they sum to 1."""
    out = {n: round(s * REFINE5RFT_REPLAY5, 6) for n, s in REFINE5_SHARES.items()}
    kept = next(iter(REFINE5RFT_KEPT))
    out[kept] = round(REFINE5RFT_KEPT[kept] + REFINE5RFT_ULTRA, 6)
    return out, round(REFINE5_REPLAY * REFINE5RFT_REPLAY5, 6)


def plan_refine5rft(stats, budget_tokens):
    """(views, stats used) for a 5rft run: refine5rft_shares as token shares, its replay over the other files,
    REFINE4_DROP left out, at most REFINE2B_MAX_VIEWS views per row (the kept rows FILE_MAX_VIEWS), 5one's view
    floor."""
    stats = {n: s for n, s in stats.items() if n not in REFINE4_DROP}
    shares, replay = refine5rft_shares()
    return plan_topup(stats, budget_tokens, shares, replay, max_views=REFINE2B_MAX_VIEWS,
                      min_views=REFINE4RFT_MIN_VIEWS), stats


# plan-lite answers (plan A "Format A/B"): the plan lines become action ids only, on one line,
# "1. excel/open > 2. loop files: file/copy"; the Flow is unchanged (parse_answer reads a plan line without "(id)"
# as text, so nothing downstream changes). make_round3_data --plan-lite writes the 4jobs files this way and all but
# PLAN_LITE_KEEP of the base rows (the rest keep the old plan, so the old format is not forgotten).
PLAN_LITE_KEEP = 0.35
_LITE_WORDS = {"elseIf": "else if", "else": "else", "catch": "on error", "finally": "finally", "cases": "case",
               "default": "default"}


def _lite_bodies(step):
    for k in ("children", "elseIf", "else", "catch", "finally", "cases", "default"):
        v = step.get(k)
        if k in ("elseIf", "catch", "cases"):
            for b in v if isinstance(v, list) else []:
                if isinstance(b, dict) and isinstance(b.get("children"), list):
                    yield k, b["children"]
        elif isinstance(v, list):
            yield k, v


def _lite_var(v):
    if not isinstance(v, str):
        return ""
    t = v.strip().strip("$").strip("{}").strip("$")
    return t if t.replace("_", "a").isalnum() else ""


def plan_lite_step(step):
    """One step in ids only: 'file/copy', 'loop files: file/copy', 'if: email/send; else: file/move'."""
    a = str(step.get("action") or "?")
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    if a == "core/loop":
        over = _lite_var(args.get("over"))
        head = "loop" + (" " + over if over else "")
    elif a.startswith("core/"):
        head = a.split("/", 1)[1]
    else:
        head = a[4:] if a.startswith("ooa.") else a
    parts = []
    for name, body in _lite_bodies(step):
        inner = []
        for s in body:
            if isinstance(s, dict):
                t = plan_lite_step(s)
                inner.append("(" + t + ")" if any(True for _ in _lite_bodies(s)) else t)
        parts.append(("" if name == "children" else _LITE_WORDS[name] + ": ") + ", ".join(inner))
    return head + (": " + "; ".join(parts) if parts else "")


def plan_lite_line(steps):
    """The plan-lite line of a flow's top-level steps: '1. excel/open > 2. loop files: file/copy'."""
    steps = [s for s in steps if isinstance(s, dict)] if isinstance(steps, list) else []
    return " > ".join(f"{i}. {plan_lite_step(s)}" for i, s in enumerate(steps, 1))


def plan_lite_answer(text):
    """An answer 'Plan:\\n<lines>\\nFlow:\\n<json>' (a 'Clear request:' line may come first) with its plan lines
    replaced by the plan-lite line; any other answer (a question, the split task, the stop) as it is."""
    if not isinstance(text, str):
        return text
    if text.startswith("Plan:\n"):
        p = 0
    else:
        p = text.find("\nPlan:\n") + 1
        if p <= 0:
            return text
    f = text.find("\nFlow:\n", p)
    if f < 0:
        return text
    try:
        flow = json.loads(text[f + 7:])
    except ValueError:
        return text
    steps = flow.get("steps") if isinstance(flow, dict) else None
    if not isinstance(steps, list) or not steps:
        return text
    return text[:p] + "Plan:\n" + plan_lite_line(steps) + text[f:]


def plan_lite_kept(line, keep=PLAN_LITE_KEEP):
    """True for the rows that keep the old plan: a fixed keep share, by a hash of the row (the same rows every run)."""
    import hashlib
    h = int(hashlib.sha1(line.strip().encode("utf-8")).hexdigest()[:8], 16)
    return h % 10000 < keep * 10000


def plan_lite_row(line, keep=0.0):
    """A rendered row (a jsonl line) with every assistant answer in plan-lite, unless plan_lite_kept(line, keep). A
    line that cannot be read, or has nothing to change, comes back as it was."""
    if keep > 0 and plan_lite_kept(line, keep):
        return line
    try:
        row = json.loads(line)
        msgs = row["messages"]
    except (ValueError, KeyError, TypeError):
        return line
    changed = False
    for m in msgs if isinstance(msgs, list) else []:
        if isinstance(m, dict) and m.get("role") == "assistant":
            new = plan_lite_answer(m.get("content"))
            if new != m.get("content"):
                m["content"], changed = new, True
    if not changed:
        return line
    return json.dumps(row, ensure_ascii=False) + ("\n" if line.endswith("\n") else "")


def recipe_missing(stats, recipe):
    """The files recipe needs (RECIPE_NEEDS) that are not in stats (missing or empty)."""
    return [n for n in RECIPE_NEEDS.get(recipe, ()) if n not in stats]


def plan_topup(stats, budget_tokens, shares=None, replay=TOPUP_REPLAY, max_views=MAX_VIEWS, min_views=0.01):
    """Views per row for a top-up round: the files in shares get that share of budget_tokens, every other file shares
    replay in proportion to WANT x its tokens (the full mix's proportions). Then plan_mixture applies the usual caps
    (long files, max_views) and scales to the budget; no catalog floor (a top-up is too short for it)."""
    shares = dict(TOPUP_SHARES if shares is None else shares)
    focus = {n: s for n, s in shares.items() if n in stats}
    others = [n for n in stats if n not in focus]
    total = sum(focus.values()) + (replay if others else 0.0)
    if total <= 0:
        return plan_mixture(stats, budget_tokens, catalog_min=0.0, max_views=max_views, min_views=min_views)
    want = {}
    for n, s in focus.items():
        want[n] = s / total * budget_tokens / max(1.0, stats[n][0] * stats[n][1])
    if others:
        weight = {n: float(WANT.get(n, DEFAULT_WANT)) * stats[n][0] * stats[n][1] for n in others}
        wsum = sum(weight.values()) or 1.0
        for n in others:
            share = replay / total * weight[n] / wsum
            want[n] = share * budget_tokens / max(1.0, stats[n][0] * stats[n][1])
    if max_views < MAX_VIEWS:            # a hard cap: the long / process files too (their own caps are higher)
        return plan_mixture(stats, budget_tokens, want, long_cap=min(LONG_CAP, max_views), catalog_min=0.0,
                            max_views=max_views, process_cap=max_views, min_views=min_views)
    return plan_mixture(stats, budget_tokens, want, catalog_min=0.0, max_views=max_views, min_views=min_views)


def plan_for_local(sft_dir, mode, steps, tokens_per_step, smoltalk_rows=0, smoltalk_tokens=500, chars_per_token=None,
                   recipe=None):
    """(views, stats, budget, table lines) for the local notebook: "full" plans exactly like Colab cell 7
    (plan_for_notebook); "topup" plans a top-up round (plan_topup with TOPUP_SHARES); "refine" a GPU refine of the
    finished Colab model (plan_topup with REFINE_SHARES and REFINE_REPLAY)."""
    if mode == "full":
        return plan_for_notebook(sft_dir, steps, tokens_per_step, smoltalk_rows, smoltalk_tokens,
                                 chars_per_token=chars_per_token)
    stats = file_stats(sft_dir, chars_per_token=chars_per_token or CHARS_PER_TOKEN)
    b = budget(steps, tokens_per_step)
    if smoltalk_rows:
        b -= int(smoltalk_rows * smoltalk_tokens)
    if mode == "refine" and recipe == "2b":
        views = plan_topup(stats, b, REFINE2B_SHARES, REFINE2B_REPLAY, max_views=REFINE2B_MAX_VIEWS)
    elif mode == "refine" and recipe in ("2c", "2c2"):
        views = plan_topup(stats, b, REFINE2C_SHARES, REFINE2C_REPLAY, max_views=REFINE2B_MAX_VIEWS)
    elif mode == "refine" and recipe == "2d":
        views = plan_topup(stats, b, REFINE2D_SHARES, REFINE2D_REPLAY, max_views=REFINE2B_MAX_VIEWS)
    elif mode == "refine" and recipe == "rft":
        views = plan_topup(stats, b, REFINE_RFT_SHARES, REFINE_RFT_REPLAY, max_views=REFINE2B_MAX_VIEWS)
    elif mode == "refine" and recipe == "2e":
        views = plan_topup(stats, b, REFINE2E_SHARES, REFINE2E_REPLAY, max_views=REFINE2B_MAX_VIEWS)
    elif mode == "refine" and recipe == "2e2":
        views = plan_topup(stats, b, REFINE2E2_SHARES, REFINE2E2_REPLAY, max_views=REFINE2B_MAX_VIEWS)
    elif mode == "refine" and recipe == "2e2rft":
        views = plan_topup(stats, b, REFINE2E2RFT_SHARES, REFINE2E2RFT_REPLAY, max_views=REFINE2B_MAX_VIEWS)
    elif mode == "refine" and recipe == "3jobs":
        views = plan_topup(stats, b, REFINE3_SHARES, REFINE3_REPLAY, max_views=REFINE2B_MAX_VIEWS)
    elif mode == "refine" and recipe in REFINE4_RECIPES:
        views, stats = plan_refine4(stats, b, read_mix4(sft_dir))
    elif mode == "refine" and recipe in REFINE4RFT_RECIPES:
        views, stats = plan_refine4rft(stats, b, read_mix4(sft_dir))
    elif mode == "refine" and recipe in REFINE5_RECIPES:
        views, stats = plan_refine5(stats, b)
    elif mode == "refine" and recipe in REFINE5RFT_RECIPES:
        views, stats = plan_refine5rft(stats, b)
    elif mode == "refine":
        views = plan_topup(stats, b, REFINE_SHARES, REFINE_REPLAY)
    else:
        views = plan_topup(stats, b)
    table = mixture_table(stats, views, b)
    gone = recipe_missing(stats, recipe) if mode == "refine" else []
    if gone:
        table.append(f"! recipe {recipe} needs files that are missing in {sft_dir}: {', '.join(gone)} (their share "
                     "went to the other files)")
    return views, stats, b, table


if __name__ == "__main__":
    import sys
    d, steps, tps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    v, st, b, lines = plan_for_notebook(d, steps, tps)
    print("\n".join(lines))
    print(json.dumps(v))
