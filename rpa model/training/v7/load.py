"""Load any checkpoint, v6 or v7, by its meta. The ONLY switch is meta["arch"] == "ooa-v7": every other checkpoint
goes through nanochat's own checkpoint_manager functions, called exactly as before (the v6 path is unchanged).

A v7 checkpoint folder (nanochat layout, e.g. <base>/chatsft_checkpoints/d16):
    model_<step>.pt, meta_<step>.json   meta: arch, v7_config, model_config (nanochat fields), registry {version,
                                        sha256, catalog_sha256}, plus whatever the training script adds
    action_tokens.json                  the registry the weights were trained with (copied at every save)
and its tokenizer folder (<base>/tokenizer): the unchanged v6 tokenizer.pkl (+ token_bytes.pt, + action_tokens.json
when installed with registry.py install). A registry next to the weights that differs from meta, or a tokenizer folder
whose registry / base tokenizer differs from the checkpoint's, is refused (a mixed-up pair loads without an error and
writes nonsense).
"""
import json
import os
import shutil

import torch

from v7 import registry as R
from v7.config import V7Config, ARCH
from v7.model import build
from v7.tokenizer import V7Tokenizer


def is_v7(meta):
    return isinstance(meta, dict) and meta.get("arch") == ARCH


def read_meta(checkpoint_dir, step):
    with open(os.path.join(checkpoint_dir, f"meta_{step:06d}.json"), encoding="utf-8") as f:
        return json.load(f)


def make_meta(model, registry, step, **extra):
    c = model.config
    meta = {"step": step, "arch": ARCH, "v7_config": c.to_meta(), "model_config": c.gpt_kwargs(),
            "registry": {"version": registry["version"], "sha256": registry["sha256"],
                         "catalog_sha256": registry["catalog_sha256"]}}
    meta.update(extra)
    return meta


def save_checkpoint(checkpoint_dir, step, model, registry, optimizer_data=None, **extra_meta):
    """model_<step>.pt + meta_<step>.json (make_meta + extra_meta) + action_tokens.json next to them."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    if registry["sha256"] != model.config.registry_sha256:
        raise ValueError("the model's config was built for another registry (registry_sha256 differs)")
    torch.save(model.state_dict(), os.path.join(checkpoint_dir, f"model_{step:06d}.pt"))
    meta = make_meta(model, registry, step, **extra_meta)
    with open(os.path.join(checkpoint_dir, f"meta_{step:06d}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    R.save(registry, os.path.join(checkpoint_dir, R.FILE_NAME))
    if optimizer_data is not None:
        torch.save(optimizer_data, os.path.join(checkpoint_dir, f"optim_{step:06d}_rank0.pt"))
    return meta


def registry_problem(meta, registry, tokenizer_dir=None):
    """Why this registry / tokenizer folder does not fit the checkpoint (None = fits)."""
    want = (meta.get("registry") or {}).get("sha256")
    if registry.get("sha256") != R.content_sha256(registry):
        return "the checkpoint's action_tokens.json does not match its own sha256 (edited by hand?)"
    if want != registry["sha256"]:
        return "the action_tokens.json next to the weights is not the registry the checkpoint was saved with"
    if tokenizer_dir:
        tr = os.path.join(tokenizer_dir, R.FILE_NAME)
        if os.path.isfile(tr) and R.load(tr)["sha256"] != want:
            return f"tokenizer folder {tokenizer_dir} holds another action-token registry (v6 / v7 folders mixed up?)"
        base_sha = registry.get("base_tokenizer_sha256") or (R.load(tr).get("base_tokenizer_sha256")
                                                             if os.path.isfile(tr) else "")
        pkl = os.path.join(tokenizer_dir, "tokenizer.pkl")
        if base_sha and os.path.isfile(pkl) and R.file_sha256(pkl) != base_sha:
            return f"tokenizer folder {tokenizer_dir} holds another base tokenizer than the registry was built for"
    return None


def load_v7(checkpoint_dir, step, device, phase="eval", tokenizer_dir=None, meta=None):
    """(GPTv7, V7Tokenizer, meta) of a v7 checkpoint. phase "eval" drops the training-only MTP module."""
    device = torch.device(device)
    meta = meta or read_meta(checkpoint_dir, step)
    assert is_v7(meta), "not a v7 checkpoint"
    if tokenizer_dir is None:
        tokenizer_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(checkpoint_dir))), "tokenizer")
    reg_path = os.path.join(checkpoint_dir, R.FILE_NAME)
    if not os.path.isfile(reg_path):
        reg_path = os.path.join(tokenizer_dir, R.FILE_NAME)
    registry = R.load(reg_path)
    bad = registry_problem(meta, registry, tokenizer_dir)
    if bad:
        raise RuntimeError(f"v7 checkpoint {checkpoint_dir}: {bad}")
    config = V7Config.from_meta(meta["v7_config"])
    data = torch.load(os.path.join(checkpoint_dir, f"model_{step:06d}.pt"), map_location=device)
    if device.type in {"cpu", "mps"}:
        data = {k: v.float() if v.dtype == torch.bfloat16 else v for k, v in data.items()}
    data = {k.removeprefix("_orig_mod."): v for k, v in data.items()}
    model = build(config, device, init=False)
    model.load_state_dict(data, strict=True, assign=True)
    if phase == "eval":
        # serving / eval: the training-only MTP module (meta "mtp") is dropped; its weights stay in the file, so a
        # training load (phase "train": SFT chunks, resumed pretraining) continues it
        model.drop_mtp()
        model.eval()
    else:
        model.train()
    tok = V7Tokenizer.from_directory(tokenizer_dir, registry)
    if tok.get_vocab_size() != config.vocab_size:
        raise RuntimeError("tokenizer and model vocabulary sizes differ")
    return model, tok, meta


def load_any(checkpoint_dir, device, phase="eval", step=None, tokenizer_dir=None):
    """(model, tokenizer, meta) of the checkpoint folder: v7 by meta, else nanochat's build_model unchanged (whose
    tokenizer comes from NANOCHAT_BASE_DIR, as always)."""
    from nanochat.checkpoint_manager import build_model, find_last_step
    if step is None:
        step = find_last_step(checkpoint_dir)
    meta = read_meta(checkpoint_dir, step)
    if is_v7(meta):
        return load_v7(checkpoint_dir, step, device, phase, tokenizer_dir, meta)
    return build_model(checkpoint_dir, step, torch.device(device) if isinstance(device, str) else device, phase)


def load_model_any(source, device, phase, model_tag=None, step=None):
    """Drop-in for nanochat.checkpoint_manager.load_model(source, device, phase, model_tag, step): the same folder
    lookup; a v6 checkpoint is handed to nanochat's load_model itself, so nothing about it changes."""
    from nanochat.checkpoint_manager import load_model, find_largest_model, find_last_step
    from nanochat.common import get_base_dir
    model_dir = {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}[source]
    root = os.path.join(get_base_dir(), model_dir)
    tag = model_tag if model_tag is not None else find_largest_model(root)
    ckpt = os.path.join(root, tag)
    st = step if step is not None else find_last_step(ckpt)
    meta = read_meta(ckpt, st)
    if not is_v7(meta):
        return load_model(source, device, phase, model_tag=model_tag, step=step)
    return load_v7(ckpt, st, device, phase, os.path.join(get_base_dir(), "tokenizer"), meta)


def copy_registry(registry_path, checkpoint_dir):
    shutil.copyfile(registry_path, os.path.join(checkpoint_dir, R.FILE_NAME))
