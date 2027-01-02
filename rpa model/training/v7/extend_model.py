"""Give new catalog actions their token rows without retraining (DESIGN_V7.md section 4, "Initialising action
embeddings" and "Versioning"): after `registry.py update` assigned them slots, each new row is

    0.5 x mean(wte[BPE(id)]) + 0.5 x mean(wte[BPE(name + ". " + description)])

rescaled to the median norm of the trained (assigned, not retired) action rows: the table is tied, so the same row is
also the output vector, and a too-small row is never chosen, a too-large one always. The VE row gets the same two-part
mean of VE rows (not rescaled). When the registry grew the vocabulary (free slots exhausted), wte and the VE table(s)
grow first (new rows zero, then filled). The slot mask follows the new registry, so the rows become predictable.

    python training/v7/extend_model.py --checkpoint <base>/chatsft_checkpoints/d16 --registry data/catalog/action_tokens.json \
        --catalog data/catalog/catalog.jsonl [--tokenizer <base>/tokenizer] [--step N]

saves step N+1 next to N with the new registry (minutes on CPU, no training).
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # training/ (the v7 package)
from v7 import registry as R                                                       # noqa: E402
from v7.config import V7Config                                                     # noqa: E402
from v7.model import build                                                         # noqa: E402


def catalog_texts(path):
    """id -> 'name. description' from catalog.jsonl."""
    out = {}
    if path:
        for line in open(path, encoding="utf-8"):
            if line.strip():
                e = json.loads(line)
                out[e["id"]] = f"{e.get('name', '')}. {e.get('description', '')}".strip(". ") or e["id"]
    return out


def check_extension(old, new):
    """Problems that make `new` not an append-only extension of `old` ([] = fine)."""
    out = []
    if new["structure"] != old["structure"] or new["base_vocab"] != old["base_vocab"] \
            or new["action_start"] != old["action_start"]:
        out.append("structure slots / base vocabulary changed")
    moved = [a for a, t in old["actions"].items() if new["actions"].get(a) != t]
    if moved:
        out.append(f"{len(moved)} actions changed slot: {moved[:5]}")
    if new["vocab_size"] < old["vocab_size"]:
        out.append("the vocabulary shrank")
    return out


def _bpe_mean(table, ids):
    return table[torch.tensor(ids, dtype=torch.long, device=table.device)].float().mean(0)


def mean_init_row(table, base_enc, action_id, text):
    """0.5 x mean(table[BPE(id)]) + 0.5 x mean(table[BPE(text)]) (BPE = the base v6 encoding, never a registry
    token)."""
    a = base_enc.encode_ordinary(action_id)
    b = base_enc.encode_ordinary(text) or a
    return 0.5 * _bpe_mean(table, a) + 0.5 * _bpe_mean(table, b)


def trained_action_norm(wte, registry, exclude=()):
    rows = [t for a, t in registry["actions"].items() if a not in registry["retired"] and a not in exclude]
    rows = [t for t in rows if t < wte.size(0)]
    if not rows:
        return None
    return wte[torch.tensor(rows, device=wte.device)].float().norm(dim=-1).median().item()


def grow(model, vocab_size):
    """A new GPTv7 with `vocab_size` rows (>= the old), old weights copied, new table rows zero."""
    c = model.config
    if vocab_size == c.vocab_size:
        return model
    assert vocab_size > c.vocab_size and vocab_size % 64 == 0
    sd = model.state_dict()
    V0 = c.vocab_size
    new_sd = {}
    for k, v in sd.items():
        if v.dim() == 2 and v.size(0) == V0 and (k.startswith(("transformer.wte", "lm_head", "ve_shared",
                                                                "value_embeds"))):
            nv = torch.zeros(vocab_size, v.size(1), dtype=v.dtype, device=v.device)
            nv[:V0] = v
            v = nv
        new_sd[k] = v
    c2 = V7Config.from_meta({**c.to_meta(), "vocab_size": vocab_size})
    m2 = build(c2, model.transformer.wte.weight.device, init=False)
    m2.load_state_dict(new_sd, strict=True, assign=True)
    m2.train(model.training)
    return m2


@torch.no_grad()
def extend(model, base_enc, old_reg, new_reg, texts=None, rescale=True):
    """Fit `model` (trained with old_reg) to new_reg: grow the tables if needed, mean-initialise every newly
    assigned action row, update the config (slots, registry hashes) and the slot mask. Returns (model, report)."""
    bad = check_extension(old_reg, new_reg)
    if bad:
        raise ValueError("; ".join(bad))
    if model.config.registry_sha256 and model.config.registry_sha256 != old_reg["sha256"]:
        raise ValueError("the model was not trained with old_reg")
    texts = texts or {}
    model = grow(model, new_reg["vocab_size"])
    added = sorted((a for a in new_reg["actions"] if a not in old_reg["actions"]), key=new_reg["actions"].get)
    wte = model.transformer.wte.weight
    target = trained_action_norm(wte, old_reg) if rescale else None
    if rescale and target is None:      # no trained action rows (a fresh table): the median norm of the BPE rows
        target = wte[:old_reg["base_vocab"]].float().norm(dim=-1).median().item()
    for a in added:
        t = new_reg["actions"][a]
        row = mean_init_row(wte, base_enc, a, texts.get(a, a))
        if target is not None and row.norm() > 0:
            row = row * (target / row.norm())
        wte[t] = row.to(wte.dtype)
        for tbl in model.ve_tables():
            tbl.weight[t] = mean_init_row(tbl.weight, base_enc, a, texts.get(a, a)).to(tbl.weight.dtype)
    if not model.config.tie:          # an untied head gets the same row as its output vector
        for a in added:
            model.lm_head.weight[new_reg["actions"][a]] = wte[new_reg["actions"][a]].to(model.lm_head.weight.dtype)
    c = model.config
    c.n_struct = len(new_reg["structure"])
    c.n_actions = len(new_reg["actions"])
    c.registry_version = new_reg["version"]
    c.registry_sha256 = new_reg["sha256"]
    c.catalog_sha256 = new_reg["catalog_sha256"]
    assert new_reg["action_start"] + c.n_actions <= c.vocab_size
    model.refresh_slot_mask()
    return model, {"added": added, "vocab_size": c.vocab_size, "target_norm": target}


@torch.no_grad()
def blend_rare(model, base_enc, registry, counts, texts=None, min_count=50):
    """DESIGN_V7 4.2: an action token seen fewer than `min_count` times in pretraining gets its row blended 50 / 50
    with its mean-init (same norm rescale) before SFT. counts: action id -> occurrences. Returns the ids blended."""
    texts = texts or {}
    wte = model.transformer.wte.weight
    live = [a for a in registry["actions"] if a not in registry["retired"]]
    rare = [a for a in live if counts.get(a, 0) < min_count]
    target = trained_action_norm(wte, registry, exclude=set(rare)) or trained_action_norm(wte, registry)
    for a in rare:
        t = registry["actions"][a]
        init = mean_init_row(wte, base_enc, a, texts.get(a, a))
        if target and init.norm() > 0:
            init = init * (target / init.norm())
        wte[t] = (0.5 * wte[t].float() + 0.5 * init).to(wte.dtype)
    return rare


def main(argv=None):
    from v7.load import load_v7, save_checkpoint
    from nanochat.checkpoint_manager import find_last_step
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--registry", required=True, help="the updated registry (registry.py update)")
    ap.add_argument("--catalog", default=None)
    ap.add_argument("--tokenizer", default=None)
    a = ap.parse_args(argv)
    step = a.step if a.step is not None else find_last_step(a.checkpoint)
    old_reg = R.load(os.path.join(a.checkpoint, R.FILE_NAME))
    new_reg = R.load(a.registry)
    model, tok, meta = load_v7(a.checkpoint, step, "cpu", "train", a.tokenizer)
    model, rep = extend(model, tok.base_enc, old_reg, new_reg, catalog_texts(a.catalog))
    extra = {k: v for k, v in meta.items() if k not in ("step", "arch", "v7_config", "model_config", "registry")}
    extra["extended_from"] = {"step": step, "registry_version": old_reg["version"]}
    save_checkpoint(a.checkpoint, step + 1, model, new_reg, **extra)
    print(f"step {step + 1}: {len(rep['added'])} actions added, vocab {rep['vocab_size']:,}, registry version "
          f"{new_reg['version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
