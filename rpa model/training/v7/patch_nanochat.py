"""Runtime patches that make nanochat's own training scripts train the v7 model (DESIGN_V7.md sections 4, 7, 8, 12).

nanochat (pinned 92d63d4) is never edited. Like the v6 patches (training/pretrain/base_setup.patch_base_train,
training/sft_setup.patch_chat_sft), these rewrite the TEXT of scripts/base_train.py and scripts/chat_sft.py into the
generated scripts the training tools run (scripts/base_train_ooa_v7.py, scripts/chat_sft_ooa.py); every anchor must
match exactly once, else the patch stops (nanochat changed upstream). They are applied only when the run is v7:
pretrain_pc.py --arch v7, or an SFT whose start checkpoint's meta says "arch": "ooa-v7". A v6 run gets byte for byte
the script it got before.

patch_base_train_v7 (on top of base_setup.patch_base_train):
  - the model is GPTv7 built from the run's V7Config (shape + options; RECIPE on by default), not nanochat's GPT;
    GQA (n_kv_head), the tied table, the shared VE table, z-loss and the MTP loss are GPTv7's (its forward adds
    z_loss x mean(lse^2) and mtp_lambda x the next-next-token CE in training mode)
  - the tokenizer is the V7Tokenizer of the run's tokenizer folder (v6 BPE + action_tokens.json), token_bytes extended
    (an action token counts the bytes of its id, so bpb stays comparable with v6)
  - gradient clipping at CLIP_NORM (after the float16 unscale)
  - meta: "arch", "v7_config", "registry" {version, sha256, catalog_sha256}, "mtp"; action_tokens.json next to every
    checkpoint; model_config keeps nanochat's fields only
  - a resume refuses a checkpoint whose v7 config differs from the run's
patch_chat_sft_v7 (on top of sft_setup.patch_chat_sft + sft_chunks.write_script):
  - the base checkpoint loads through v7.load.load_model_any (GPTv7 + V7Tokenizer, registry sha checked against the
    tokenizer folder; anything that is not v7 is refused), token_bytes extended, the fp16 monitor reads the VE tables
  - slot dropout (DESIGN_V7 4, "Unseen-action fallback"): in SLOT_DROPOUT of the training rows one action token is
    re-mapped, everywhere in the row, to a free slot whose row is mean-initialised from that action's id + description
    (the real row is untouched); the free slots go back to their saved rows and are masked again before the save
  - the same meta fields as above; gradient clipping is sft_setup's fp16_safety fix (CLIP_NORM 1.0), which every new
    run has

MTP: the training-only module is saved with the weights (SFT chunks and resumed pretraining continue it); meta "mtp"
says so and v7.load.load_v7 drops it when a checkpoint is loaded for serving / eval (phase "eval").

The text patches are standard library only (pretrain_pc / train_pc / the tests use them without torch); the runtime
helpers the patched scripts call (run_tokenizer, build_meta, check_resume, clip, meta_fields, require_v7,
SlotDropout) import torch when they run.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))
from v7 import registry as R                                         # noqa: E402
from v7.config import ARCH, RECIPE, V7Config, make_config            # noqa: E402

CLIP_NORM = 1.0
SLOT_DROPOUT = 0.03
MTP_NOTE = "training-only module saved with the weights; v7.load drops it for serving (phase eval)"
# the V7Config fields --v7-opts may set (the architecture options of DESIGN_V7 section 11, plus z-loss / VE / tie)
OPTION_KEYS = ("mlp", "mlp_hidden", "attn_gate", "rope_base", "rope_frac", "nope_every", "short_window", "doc_mask",
               "mtp_depth", "mtp_lambda", "z_loss", "ve_mode", "tie")


# ----------------------------------------------------------------------------------------------- run configuration
def parse_opts(text):
    """--v7-opts JSON -> dict of option overrides (on top of RECIPE). '{}' keeps the recipe; e.g. '{"mtp_depth": 0}'
    switches MTP off, '{"mlp": "relu2", "nope_every": 0, "mtp_depth": 0}' is the plain C of section 3."""
    if not text:
        return {}
    try:
        d = json.loads(text)
    except ValueError as ex:
        raise SystemExit(f"--v7-opts is not JSON: {ex}")
    if not isinstance(d, dict):
        raise SystemExit("--v7-opts must be a JSON object, e.g. '{\"mtp_depth\": 0}'")
    bad = sorted(set(d) - set(OPTION_KEYS))
    if bad:
        raise SystemExit(f"--v7-opts: unknown option(s) {bad}; known: {', '.join(OPTION_KEYS)}")
    return d


def run_config(shape, registry, seq, opts=None):
    """The V7Config of a new v7 run: the shape, sized from the registry, RECIPE options on unless opts switch them."""
    return make_config(shape, registry, sequence_len=seq, **{**RECIPE, **(opts or {})})


def options_of(cfg):
    """The architecture options of a config (dict or V7Config), for plans, /health and reports."""
    d = cfg if isinstance(cfg, dict) else cfg.to_meta()
    return {k: d.get(k) for k in OPTION_KEYS}


# ----------------------------------------------------------------------------------------------- base_train.py
BT_IMPORT = "from nanochat.gpt import GPT, GPTConfig, Linear\n"
BT_TOKENIZER = "tokenizer = get_tokenizer()\ntoken_bytes = get_token_bytes(device=device)\n"
BT_BUILD = "model = build_model_meta(args.depth) # 1) Build on meta device (only shapes/dtypes, no data)\n"
BT_KWARGS = "model_config_kwargs = asdict(model_config)\n"
BT_RESUME = "    model.load_state_dict(model_data, strict=True, assign=True)\n"
BT_UNSCALE = "        scaler.unscale_(optimizer)\n"
BT_STEP = "    else:\n        optimizer.step()\n    model.zero_grad(set_to_none=True)\n"
META_ANCHOR = '                "user_config": user_config, # inputs to the training script\n'
META_V7 = "                **_v7.meta_fields(orig_model, tokenizer, checkpoint_dir, master_process), # OOA v7\n"
CLIP_LINE = "_v7.clip(orig_model)   # OOA v7: gradient clipping at 1.0 (after the float16 unscale)\n"

BT_PRELUDE = '''import sys as _v7_sys   # OOA v7 (training/v7/patch_nanochat.py): this run trains GPTv7 with the V7Tokenizer
if {training!r} not in _v7_sys.path:
    _v7_sys.path.insert(0, {training!r})
from v7 import patch_nanochat as _v7
_V7_CONFIG = {config!r}
'''


def _sub(s, old, new, what):
    if s.count(old) != 1:
        raise SystemExit(f"{what} does not match the pinned nanochat (v7 patch anchor: {old.strip()[:60]!r})")
    return s.replace(old, new, 1)


def patch_base_train_v7(s, config, training_dir=TRAINING_DIR):
    """base_train.py text, already patched by base_setup.patch_base_train -> the v7 run's script. config: the run's
    V7Config (or its meta dict)."""
    cfg = config.to_meta() if isinstance(config, V7Config) else dict(config)
    V7Config.from_meta(cfg).check()
    w = "base_train.py"
    s = _sub(s, BT_IMPORT, BT_IMPORT + BT_PRELUDE.format(training=str(training_dir), config=cfg), w)
    s = _sub(s, BT_TOKENIZER,
             "tokenizer = _v7.run_tokenizer(get_base_dir())   # OOA v7: v6 BPE + the tokens of action_tokens.json\n"
             "token_bytes = tokenizer.token_bytes(get_token_bytes(device=device))   # OOA v7: an action token counts "
             "its id's bytes\n", w)
    s = _sub(s, BT_BUILD, "model = _v7.build_meta(_V7_CONFIG, tokenizer, args.max_seq_len)   # OOA v7: GPTv7 on the "
                          "meta device (shape and options from the run's V7Config)\n", w)
    s = _sub(s, BT_KWARGS, "model_config_kwargs = model_config.gpt_kwargs()   # OOA v7: nanochat's fields; the whole "
                           "config is meta[\"v7_config\"]\n", w)
    s = _sub(s, BT_RESUME, BT_RESUME + "    _v7.check_resume(meta_data, model)   # OOA v7: the run's own config\n", w)
    s = _sub(s, BT_UNSCALE, BT_UNSCALE + "        " + CLIP_LINE, w)
    s = _sub(s, BT_STEP, "    else:\n        " + CLIP_LINE + "        optimizer.step()\n"
                         "    model.zero_grad(set_to_none=True)\n", w)
    s = _sub(s, META_ANCHOR, META_ANCHOR + META_V7, w)
    return s


# ----------------------------------------------------------------------------------------------- chat_sft.py
SFT_IMPORT = "from nanochat.checkpoint_manager import save_checkpoint, load_model, load_optimizer_state\n"
SFT_PRELUDE = '''import sys as _v7_sys   # OOA v7 (training/v7/patch_nanochat.py): the base checkpoint is v7 (meta arch "ooa-v7")
_v7_sys.path.insert(0, os.environ.get("OOA_TRAINING_DIR") or {training!r})
from v7 import patch_nanochat as _v7
from v7.load import load_model_any as load_model   # GPTv7 + V7Tokenizer, registry checked against the tokenizer folder
'''
SFT_LOAD = 'model, tokenizer, meta = load_model("base", device, phase="train", model_tag=args.model_tag, step=args.model_step)\n'
SFT_TOKEN_BYTES = "token_bytes = get_token_bytes(device=device)\n"
SFT_RENDER = "            ids, mask = tokenizer.render_conversation(conversation, max_tokens=10**9)\n"
SFT_LOADER = 'train_loader = sft_data_generator_bos_bestfit("train")\n'
SFT_SAVE = '        output_dirname = args.model_tag if args.model_tag else f"d{depth}" # e.g. d12\n'
SFT_VE_OLD = "orig_model.value_embeds.parameters()"
SFT_VE_NEW = "(t.weight for t in orig_model.ve_tables())"


def patch_chat_sft_v7(s, catalog=None, seed=1, rate=SLOT_DROPOUT, training_dir=TRAINING_DIR):
    """chat_sft.py text, already patched by sft_setup.patch_chat_sft -> the v7 SFT script. catalog: catalog.jsonl
    (descriptions for the slot-dropout rows); seed: the run's seed (which rows / slots)."""
    w = "chat_sft.py"
    s = _sub(s, SFT_IMPORT, SFT_IMPORT + SFT_PRELUDE.format(training=str(training_dir)), w)
    s = _sub(s, SFT_LOAD, SFT_LOAD + "_v7.require_v7(meta, tokenizer)   # OOA v7: never a v6 checkpoint in a v7 script\n",
             w)
    s = _sub(s, SFT_TOKEN_BYTES, "token_bytes = tokenizer.token_bytes(get_token_bytes(device=device))   # OOA v7\n", w)
    s = _sub(s, SFT_RENDER, SFT_RENDER + "            if split == \"train\":\n"
                                         "                ids = _v7_slots.remap(ids)   # OOA v7 slot dropout\n", w)
    s = _sub(s, SFT_LOADER, f"_v7_slots = _v7.SlotDropout(orig_model, tokenizer, {str(catalog) if catalog else None!r}, "
                            f"rate={float(rate)!r}, seed={int(seed)!r})   # OOA v7\n" + SFT_LOADER, w)
    s = _sub(s, SFT_SAVE, "        _v7_slots.restore()   # OOA v7: the free slots back to their saved rows, masked\n"
             + SFT_SAVE, w)
    s = _sub(s, META_ANCHOR, META_ANCHOR + META_V7, w)
    if SFT_VE_OLD in s:                                  # sft_setup's fp16 monitor (fp16_safety): GPTv7's VE tables
        s = s.replace(SFT_VE_OLD, SFT_VE_NEW)
    return s


# ----------------------------------------------------------------------------------------------- SFT: follow the base
def checkpoint_arch(meta):
    return ARCH if isinstance(meta, dict) and meta.get("arch") == ARCH else "ooa-v6"


def registry_problem(meta, tokenizer_dir, checkpoint_dir=None):
    """Why a v7 checkpoint (its meta) must not train / run with this tokenizer folder, or None. The folder must hold
    the registry the checkpoint was saved with (same sha256): a v6 folder, or one with another registry, is refused
    (a mixed-up pair loads without an error and writes nonsense). A registry saved next to the weights must match too."""
    if checkpoint_arch(meta) != ARCH:
        return None
    want = (meta.get("registry") or {}).get("sha256")
    if not want:
        return "the v7 checkpoint's meta records no registry sha256"
    for where, f in (("next to the weights", Path(checkpoint_dir or "") / R.FILE_NAME),
                     ("in the tokenizer folder", Path(tokenizer_dir) / R.FILE_NAME)):
        if checkpoint_dir is None and where == "next to the weights":
            continue
        if not f.is_file():
            if where == "in the tokenizer folder":
                return (f"{tokenizer_dir} has no {R.FILE_NAME}: a v6 tokenizer folder cannot run a v7 model (its pack "
                        "must carry the v7 tokenizer folder)")
            continue
        try:
            reg = R.load(f)
        except (OSError, ValueError) as ex:
            return f"{f} cannot be read ({ex})"
        if reg.get("sha256") != R.content_sha256(reg):
            return f"{f} does not match its own sha256 (edited by hand?)"
        if reg["sha256"] != want:
            return (f"the action-token registry {where} ({reg['sha256'][:12]}, version {reg.get('version')}) is not "
                    f"the one the checkpoint was trained with ({want[:12]}): refused")
    return None


# ----------------------------------------------------------------------------------------------- runtime helpers
def run_tokenizer(base_dir):
    """The V7Tokenizer of <base_dir>/tokenizer (tokenizer.pkl + action_tokens.json), registry verified."""
    from v7.tokenizer import V7Tokenizer
    tdir = os.path.join(base_dir, "tokenizer")
    if not V7Tokenizer.is_v7_dir(tdir):
        raise SystemExit(f"OOA v7: {tdir} has no {R.FILE_NAME}: not a v7 tokenizer folder (pretrain_pc.py --arch v7 "
                         "installs it)")
    tok = V7Tokenizer.from_directory(tdir)
    bad = R.verify(tok.registry)
    if bad:
        raise SystemExit(f"OOA v7: {tdir}/{R.FILE_NAME}: " + "; ".join(bad))
    print(f"OOA v7 tokenizer: vocab {tok.get_vocab_size():,}, registry version {tok.registry['version']} "
          f"({len(tok.registry['actions'])} actions, sha256 {tok.registry['sha256'][:12]})", flush=True)
    return tok


def build_meta(config, tokenizer, seq):
    """GPTv7 on the meta device from the run's config dict; the window follows --max-seq-len; refuses a tokenizer
    whose registry / vocabulary is not the config's."""
    import torch
    from v7.model import GPTv7
    c = V7Config.from_meta(config)
    c.sequence_len = int(seq)
    c.check()
    if c.registry_sha256 != tokenizer.registry["sha256"]:
        raise SystemExit(f"OOA v7: the run's config was sized for registry {c.registry_sha256[:12]} but the tokenizer "
                         f"folder holds {tokenizer.registry['sha256'][:12]}")
    if c.vocab_size != tokenizer.get_vocab_size():
        raise SystemExit(f"OOA v7: config vocab {c.vocab_size} != tokenizer vocab {tokenizer.get_vocab_size()}")
    with torch.device("meta"):
        model = GPTv7(c)
    print(f"OOA v7 model: shape {c.shape} (d{c.n_layer}, n_embd {c.n_embd}, {c.n_head} heads / {c.n_kv_head} kv "
          f"heads), options {options_of(c)}", flush=True)
    return model


def check_resume(meta, model):
    if not isinstance(meta, dict) or meta.get("arch") != ARCH:
        raise SystemExit("OOA v7: the checkpoint to resume is not a v7 checkpoint")
    have = V7Config.from_meta(meta.get("v7_config") or {}).to_meta()
    want = model.config.to_meta()
    diff = sorted(k for k in want if have.get(k) != want[k])
    if diff:
        raise SystemExit(f"OOA v7: the checkpoint to resume was trained with another config ({diff}): --restart")


_last_norm = [0.0]


def clip(model, max_norm=CLIP_NORM):
    import torch
    _last_norm[0] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm))
    return _last_norm[0]


def meta_fields(model, tokenizer, checkpoint_dir, master=True):
    """The v7 fields of a checkpoint's meta; writes action_tokens.json next to the checkpoint (master process)."""
    c = model.config
    reg = tokenizer.registry
    if c.registry_sha256 != reg["sha256"]:
        raise SystemExit("OOA v7: the model and the tokenizer have different registries; nothing saved")
    if master:
        os.makedirs(checkpoint_dir, exist_ok=True)
        R.save(reg, os.path.join(checkpoint_dir, R.FILE_NAME))
    return {"arch": ARCH, "v7_config": c.to_meta(),
            "registry": {"version": reg["version"], "sha256": reg["sha256"], "catalog_sha256": reg["catalog_sha256"]},
            "mtp": MTP_NOTE if c.mtp_depth else None}


def require_v7(meta, tokenizer):
    if checkpoint_arch(meta) != ARCH or not hasattr(tokenizer, "registry"):
        raise SystemExit("OOA v7: this SFT script was written for a v7 base checkpoint but the one loaded is not v7")


class SlotDropout:
    """DESIGN_V7 4 (unseen-action fallback): in `rate` of the training rows one action token is re-mapped, everywhere
    in the row, to a free (unassigned) slot. The slot's row (wte, VE; an untied head too) is mean-initialised from the
    action's id and description like a catalog addition (extend_model.mean_init_row, rescaled to the median norm of the
    trained action rows) and unmasked; the action's own row is untouched. Free slots are used round robin (1,470 at
    today's catalog), so a slot set for a buffered row is not reused before that row has trained. restore() puts every
    used slot back to the row it had before the run and masks it again (before the checkpoint is saved)."""

    def __init__(self, model, tokenizer, catalog=None, rate=SLOT_DROPOUT, seed=1):
        import random
        from v7.extend_model import catalog_texts
        c = model.config
        self.model, self.tok, self.rate = model, tokenizer, float(rate)
        self.rng = random.Random(f"ooa-v7-slots:{seed}")
        self.free = list(range(c.action_start + c.n_actions, c.vocab_size))
        self.rng.shuffle(self.free)
        self.next = 0
        self.action_tokens = set(tokenizer.action_token_ids())
        self.texts = catalog_texts(catalog) if catalog and os.path.isfile(catalog) else {}
        self.saved = {}
        self.count = 0
        print(f"OOA v7 slot dropout: {100 * self.rate:g}% of the training rows, {len(self.free):,} free slots, "
              f"{len(self.texts):,} catalog descriptions", flush=True)

    def remap(self, ids):
        if not self.free or self.rate <= 0 or self.rng.random() >= self.rate:
            return ids
        present = sorted({t for t in ids if t in self.action_tokens})
        if not present:
            return ids
        t = self.rng.choice(present)
        s = self.free[self.next % len(self.free)]
        self.next += 1
        self._fill(s, self.tok.action_of_token[t])
        self.count += 1
        return [s if x == t else x for x in ids]

    def _fill(self, s, action):
        import torch
        from v7.extend_model import mean_init_row, trained_action_norm
        m = self.model
        wte = m.transformer.wte.weight
        text = self.texts.get(action, action)
        with torch.no_grad():
            if s not in self.saved:
                self.saved[s] = (wte[s].detach().clone(), [t.weight[s].detach().clone() for t in m.ve_tables()],
                                 None if m.config.tie else m.lm_head.weight[s].detach().clone())
            row = mean_init_row(wte, self.tok.base_enc, action, text)
            target = trained_action_norm(wte, self.tok.registry)
            if target and row.norm() > 0:
                row = row * (target / row.norm())
            wte[s] = row.to(wte.dtype)
            for tbl in m.ve_tables():
                tbl.weight[s] = mean_init_row(tbl.weight, self.tok.base_enc, action, text).to(tbl.weight.dtype)
            if not m.config.tie:
                m.lm_head.weight[s] = wte[s].to(m.lm_head.weight.dtype)
            m.slot_mask[s] = True

    def restore(self):
        import torch
        m = self.model
        wte = m.transformer.wte.weight
        with torch.no_grad():
            for s, (w, ves, head) in self.saved.items():
                wte[s] = w
                for tbl, v in zip(m.ve_tables(), ves):
                    tbl.weight[s] = v
                if head is not None:
                    m.lm_head.weight[s] = head
                m.slot_mask[s] = False
        print(f"OOA v7 slot dropout: {self.count} rows re-mapped to {len(self.saved)} free slots; the slots are back "
              "to their saved rows and masked", flush=True)
        self.saved = {}
