"""The v7 parts of pretrain_pc.py --arch v7 (DESIGN_V7.md sections 3, 4, 8, 12). Standard library (+ pyarrow for the
shards, imported when they are written).

- install_tokenizer: the v7 tokenizer folder of the run = the v6 tokenizer files unchanged (byte for byte) + the
  action-token registry (data/catalog/action_tokens.json), stamped with that tokenizer.pkl's sha256
- catalog_card / catalog_cards: one "catalog card" document per live registry action (id, name, toolkit, description,
  inputs, outputs, notes and a one-step JSON with its action token and the structure tokens), CARD_REPEATS times
  across the run (DESIGN_V7 4: every action row gets gradient in pretraining, 0.05% of the C horizon)
- build_card_data: the v7 run's shards = the v6 run's shards (the same deterministic text) with the cards spread
  evenly through the train shards (each repeat in its own shuffled order); the val shard is copied unchanged. The v6
  shards are never touched.
- horizon: 20 tokens per serving parameter of the v7 model (DESIGN_V7 3), as optimizer steps of the profile's batch
"""
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from v7 import registry as R                                          # noqa: E402
from v7.config import param_counts, flops_per_token, estimate, pretrain_tokens  # noqa: E402

CARD_REPEATS = 4
TOKENS_PER_PARAM = 20.0
CARDS_MARK = "v7_cards.json"


def install_tokenizer(src_tok, dst_tok, registry_path, log=print):
    """dst_tok = src_tok's tokenizer.pkl / token_bytes.pt / tokenizer_card.json + action_tokens.json (stamped).
    Returns the installed registry. A dst whose files already match is left as it is."""
    src_tok, dst_tok = Path(src_tok), Path(dst_tok)
    reg = R.load(registry_path)
    bad = R.verify(reg)
    if bad:
        raise SystemExit(f"{registry_path}: " + "; ".join(bad))
    if R.base_vocab_of(src_tok) != reg["base_vocab"]:
        raise SystemExit(f"the tokenizer in {src_tok} has {R.base_vocab_of(src_tok):,} ids but the registry "
                         f"{registry_path} expects the v6 tokenizer's {reg['base_vocab']:,}: v7 uses the v6 tokenizer")
    sha = R.file_sha256(src_tok / "tokenizer.pkl")
    if reg.get("base_tokenizer_sha256") not in ("", sha):
        raise SystemExit(f"the registry {registry_path} is stamped for another base tokenizer than {src_tok}")
    reg["base_tokenizer_sha256"] = sha
    dst_tok.mkdir(parents=True, exist_ok=True)
    for f in ("tokenizer.pkl", "token_bytes.pt", "tokenizer_card.json"):
        if (src_tok / f).exists() and (not (dst_tok / f).exists()
                                       or (dst_tok / f).read_bytes() != (src_tok / f).read_bytes()):
            shutil.copy2(src_tok / f, dst_tok / f)
    have = dst_tok / R.FILE_NAME
    if not have.exists() or R.load(have) != reg:
        R.save(reg, have)
    log(f"v7 tokenizer: {dst_tok} (v6 tokenizer {sha[:12]} + registry version {reg['version']}, "
        f"{len(reg['actions'])} actions, {len(reg['structure'])} structure tokens, vocab {reg['vocab_size']:,})")
    return reg


def _field(io):
    t = io.get("type") or ""
    req = ", required" if io.get("required") else ""
    head = f"{io.get('name', '')} ({t}{req})" if (t or req) else io.get("name", "")
    return head + (f": {io['description']}" if io.get("description") else "")


def catalog_card(e):
    """One catalog card document (plain text; the action id and the step JSON become their tokens when encoded)."""
    lines = [f"Action {e['id']}: {e.get('name', '')}" + (f" ({e['toolkit']})" if e.get("toolkit") else "")]
    if e.get("description"):
        lines.append(e["description"])
    ins, outs = e.get("inputs") or [], e.get("outputs") or []
    if ins:
        lines.append("Inputs: " + "; ".join(_field(i) for i in ins))
    if outs:
        lines.append("Outputs: " + "; ".join(_field(o) for o in outs))
    if e.get("notes"):
        lines.append("Notes: " + e["notes"])
    step = {"action": e["id"], "args": {i["name"]: "" for i in ins if i.get("name")}}
    if outs:
        step["out"] = {o["name"]: o["name"] for o in outs if o.get("name")}
    lines.append("Step: " + json.dumps(step, separators=(",", ":"), ensure_ascii=False))
    return "\n".join(lines)


def catalog_cards(catalog, registry, repeats=CARD_REPEATS, seed=1):
    """repeats x one card per live registry action found in the catalog, each repeat in its own shuffled order."""
    live = set(registry["actions"]) - set(registry.get("retired", []))
    entries = {}
    for line in open(catalog, encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            if e.get("id") in live and e["id"] not in entries:
                entries[e["id"]] = e
    cards = [catalog_card(entries[i]) for i in sorted(entries)]
    out = []
    for r in range(repeats):
        c = list(cards)
        random.Random(f"ooa-v7-cards:{seed}:{r}").shuffle(c)
        out += c
    return out, len(cards)


def _spread(texts, cards):
    """texts with cards inserted at evenly spaced positions."""
    if not cards:
        return list(texts)
    n, k = len(texts), len(cards)
    at = {min(n, round((j + 1) * n / (k + 1))): [] for j in range(k)}
    for j, c in enumerate(cards):
        at[min(n, round((j + 1) * n / (k + 1)))].append(c)
    out = []
    for i, t in enumerate(texts):
        out += at.get(i, [])
        out.append(t)
    return out + at.get(n, [])


def build_card_data(src, dst, catalog, registry, repeats=CARD_REPEATS, log=print):
    """The v7 run's shards in dst: src's train shards with the catalog cards spread through them, src's val shard
    copied. Skipped when dst already holds this exact build (src manifest + cards). Returns the card record."""
    import pyarrow.parquet as pq
    import pretrain_data as D
    src, dst = Path(src), Path(dst)
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    cards, n_actions = catalog_cards(catalog, registry, repeats)
    sig = hashlib.sha256((json.dumps(man, sort_keys=True) + "\n".join(cards)).encode("utf-8")).hexdigest()
    mark = dst / CARDS_MARK
    if mark.exists():
        try:
            rec = json.loads(mark.read_text(encoding="utf-8"))
            if rec.get("sig") == sig and all((dst / s["file"]).exists() for s in man["shards"]):
                log(f"v7 data: in place ({dst}: {rec['cards']:,} catalog cards in {len(man['shards'])} shards)")
                return rec
        except ValueError:
            pass
    dst.mkdir(parents=True, exist_ok=True)
    shards = man["shards"]
    per = [cards[i * len(cards) // len(shards):(i + 1) * len(cards) // len(shards)] for i in range(len(shards))]
    for s, cs in zip(shards, per):
        texts = pq.read_table(str(src / s["file"]), columns=["text"]).column("text").to_pylist()
        D.write_shard(dst / s["file"], _spread(texts, cs))
    val = (man.get("val") or {}).get("file")
    if val:
        shutil.copy2(src / val, dst / val)
    for f in ("manifest.json", "DATA_CARD.md", "data_card.json"):
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    rec = {"sig": sig, "cards": len(cards), "actions": n_actions, "repeats": repeats,
           "card_chars": sum(map(len, cards)), "source": str(src)}
    mark.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log(f"v7 data: {len(cards):,} catalog cards ({n_actions:,} actions x {repeats}, "
        f"{rec['card_chars'] / 1e6:.1f}M characters) spread through {len(shards)} train shards in {dst}")
    return rec


def horizon(config, total_batch, tokens_per_param=TOKENS_PER_PARAM):
    """(optimizer steps, tokens) for tokens_per_param x the v7 serving parameters."""
    it = max(1, int(pretrain_tokens(config, tokens_per_param)) // int(total_batch))
    return it, it * int(total_batch)


def tokens_text(n):
    return f"{n / 1e9:.3f}B" if n >= 1e8 else f"{n:,}"


def plan_lines(config, profile, tokens, gpu="rtx4060"):
    pc = param_counts(config)
    est = estimate(config, tokens, profile["seq"])
    return [f"model            : v7 shape {config.shape} (d{config.n_layer}, n_embd {config.n_embd}, {config.n_head} / "
            f"{config.n_kv_head} kv heads), {pc['serving_total'] / 1e6:.1f}M serving parameters (+{pc['mtp'] / 1e6:.1f}M "
            f"training-only MTP), vocab {config.vocab_size:,}, window {profile['seq']}",
            f"options          : mlp {config.mlp}, nope_every {config.nope_every}, mtp_depth {config.mtp_depth}, "
            f"attn_gate {config.attn_gate}, rope_frac {config.rope_frac}, z_loss {config.z_loss}",
            f"horizon          : {tokens_text(tokens)} tokens = {profile['iterations']} steps x "
            f"{profile['total_batch']:,} tokens ({tokens / pc['serving_total']:.1f} tokens per serving parameter); "
            f"{profile['dbs']} rows x {profile['seq']} per pass",
            f"estimate         : about {est['hours_range'][0]}-{est['hours_range'][1]} h on an RTX 4060-class GPU "
            f"(~{est['tokens_per_s']:,} tokens/s, {flops_per_token(config, profile['seq']) / 1e6:.0f}M FLOPs per token)"]
