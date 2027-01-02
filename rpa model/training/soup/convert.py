"""nanochat model pack  <->  local Hugging Face folder (for Soup / transformers).

    python convert.py to-hf       --model PACK --nanochat DIR --out HF_DIR
    python convert.py to-nanochat --model PACK --hf SOUP_OUTPUT --out NEW_PACK [--steps N]

PACK is the folder nanochat loads ($NANOCHAT_BASE_DIR): chatsft_checkpoints/<tag>/model_N.pt + meta_N.json
(+ action_tokens.json for v7) and tokenizer/. The input pack is only read."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
sys.path.append(str(TRAINING))
from sft_chunks import newest                       # noqa: E402

CODE = ("configuration_ooa.py", "modeling_ooa.py", "tokenization_ooa.py")
LAYERS = ("n_layer", "n_head", "n_embd")


def checkpoint(pack, tag="d8", step=None):
    """(folder, step, meta) of the newest chat checkpoint of a pack."""
    d = Path(pack) / "chatsft_checkpoints" / tag
    step = step if step is not None else newest(d)
    if step is None:
        raise SystemExit(f"no model_<N>.pt + meta_<N>.json in {d}")
    return d, step, json.loads((d / f"meta_{step:06d}.json").read_text(encoding="utf-8"))


def state_dict(d, step):
    import torch
    sd = torch.load(d / f"model_{step:06d}.pt", map_location="cpu", weights_only=True)
    return {k.removeprefix("_orig_mod."): v for k, v in sd.items()}


def window_of(meta):
    return int(meta.get("trained_window") or meta["model_config"]["sequence_len"])


def to_hf(pack, out, nano, tag="d8", step=None, seq=None):
    import hashlib
    from safetensors.torch import save_file
    d, step, meta = checkpoint(pack, tag, step)
    tok = Path(pack) / "tokenizer"
    if not (tok / "tokenizer.pkl").is_file():
        raise SystemExit(f"no tokenizer.pkl in {tok}")
    want = meta.get("tokenizer_sha1")
    if want and hashlib.sha1((tok / "tokenizer.pkl").read_bytes()).hexdigest() != want:
        raise SystemExit(f"{tok} is not the tokenizer this model was trained with (meta tokenizer_sha1)")
    v7 = meta.get("arch") == "ooa-v7"
    config = dict(meta["v7_config"] if v7 else meta["model_config"])
    config.setdefault("window_pattern", "L")
    config["sequence_len"] = int(seq or window_of(meta))       # the window SFT trains and serves with
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    tied = v7 and config.get("tie", True)
    sd = state_dict(d, step)
    if tied:
        sd.pop("lm_head.weight")                               # the same tensor as transformer.wte.weight
    save_file({"gpt." + k: v.float().contiguous().clone() for k, v in sd.items()}, str(out / "model.safetensors"),
              metadata={"format": "pt"})
    for f in CODE:
        shutil.copy2(HERE / "hf_code" / f, out / f)
    shutil.copy2(tok / "tokenizer.pkl", out / "tokenizer.pkl")
    code_dirs = [str(Path(nano).resolve()), str(TRAINING)]
    if v7:
        reg = d / "action_tokens.json"
        shutil.copy2(reg if reg.is_file() else tok / "action_tokens.json", out / "action_tokens.json")
    (out / "ooa_paths.json").write_text(json.dumps(code_dirs), encoding="utf-8")
    hf = {"model_type": "ooa_nanochat", "architectures": ["OOAForCausalLM"], "arch": meta.get("arch", "ooa-v6"),
          "nano_config": config, "code_dirs": code_dirs, "tie_word_embeddings": bool(tied),
          "vocab_size": config["vocab_size"], "max_position_embeddings": config["sequence_len"] + 1,
          "hidden_size": config["n_embd"], "num_hidden_layers": config["n_layer"],
          "num_attention_heads": config["n_head"], "bos_token_id": None, "dtype": "float32",
          "auto_map": {"AutoConfig": "configuration_ooa.OOAConfig",
                       "AutoModelForCausalLM": "modeling_ooa.OOAForCausalLM"}}
    (out / "config.json").write_text(json.dumps(hf, indent=2), encoding="utf-8")
    (out / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "OOATokenizer", "model_max_length": config["sequence_len"] + 1,
         "auto_map": {"AutoTokenizer": ["tokenization_ooa.OOATokenizer", None]}}, indent=2), encoding="utf-8")
    return out, step, meta


def to_nanochat(pack, hf_dir, out, tag="d8", step=None, added_steps=0, info=None):
    """The trained weights of hf_dir as a new pack in out (never the input): same keys, dtypes and meta fields as the
    input checkpoint, step = input step + added_steps."""
    import torch
    from safetensors.torch import load_file
    d, step, meta = checkpoint(pack, tag, step)
    pack, out = Path(pack).resolve(), Path(out).resolve()
    if out == pack or pack in out.parents or out in pack.parents:
        raise SystemExit("the output must not be, hold or lie inside the input model folder")
    d8 = out / "chatsft_checkpoints" / "d8"
    if d8.exists() and any(d8.iterdir()):
        raise SystemExit(f"{d8} is not empty: nothing is overwritten")
    old = state_dict(d, step)
    new = {}
    for f in sorted(Path(hf_dir).glob("model*.safetensors")):
        new.update({k.removeprefix("gpt."): v for k, v in load_file(str(f)).items()})
    if meta.get("arch") == "ooa-v7" and meta["v7_config"].get("tie", True):
        new["lm_head.weight"] = new["transformer.wte.weight"]
    if set(new) != set(old):
        raise SystemExit(f"weights do not match the input checkpoint: missing {sorted(set(old) - set(new))[:5]}, "
                         f"extra {sorted(set(new) - set(old))[:5]}")
    sd = {}
    for k, v in old.items():
        if new[k].shape != v.shape or not torch.isfinite(new[k]).all():
            raise SystemExit(f"trained tensor {k} has another shape or is not finite: nothing saved")
        sd[k] = new[k].to(v.dtype).contiguous()
    if "lm_head.weight" in new and new["lm_head.weight"] is new["transformer.wte.weight"]:
        sd["lm_head.weight"] = sd["transformer.wte.weight"]
    d8.mkdir(parents=True, exist_ok=True)
    n = step + int(added_steps)
    seq = json.loads((Path(hf_dir) / "config.json").read_text(encoding="utf-8"))["nano_config"]["sequence_len"]
    meta = dict(meta, step=n, trained_window=seq, model_config=dict(meta["model_config"], sequence_len=seq),
                ooa_soup=dict(info or {}, from_step=step, steps=int(added_steps)))
    if meta.get("arch") == "ooa-v7":
        meta["v7_config"] = dict(meta["v7_config"], sequence_len=seq)
    meta.pop("val_bpb", None)                                  # the input model's number, not this one's
    torch.save(sd, d8 / f"model_{n:06d}.pt")
    (d8 / f"meta_{n:06d}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if (d / "action_tokens.json").is_file():
        shutil.copy2(d / "action_tokens.json", d8 / "action_tokens.json")
    shutil.copytree(pack / "tokenizer", out / "tokenizer", dirs_exist_ok=True)
    return d8, n


def load_nanochat(pack, nano, tag="d8", step=None, seq=None):
    """(model, tokenizer) as the server loads a pack (training/v7/load.py for v7, nanochat for v6), on the CPU."""
    os.environ["NANOCHAT_BASE_DIR"] = str(Path(pack).resolve())
    for p in (str(Path(nano).resolve()), str(TRAINING), str(HERE / "hf_code")):
        if p not in sys.path:
            sys.path.append(p)
    import torch
    from tokenization_ooa import load_ours
    d, step, meta = checkpoint(pack, tag, step)
    if meta.get("arch") == "ooa-v7":
        load_ours(str(Path(pack) / "tokenizer"))               # stubs rustbpe when it is not installed
        from v7.load import load_v7
        model, tok, _ = load_v7(str(d), step, "cpu", "eval", str(Path(pack) / "tokenizer"))
    else:
        tok = load_ours(str(Path(pack) / "tokenizer"))
        from nanochat.checkpoint_manager import build_model
        model, _, _ = build_model(str(d), step, torch.device("cpu"), "eval")
    if seq and seq != model.config.sequence_len:
        model.config.sequence_len = seq
        model.window_sizes = model._compute_window_sizes(model.config)
    return model, tok


def parity(pack, hf_dir, nano, tag="d8", step=None, length=96, device_seed=0):
    """Largest |logit difference| between nanochat's loader and transformers on hf_dir (the same random ids), and
    whether both tokenizers give the same ids. Raises when the difference is not float noise. The transformers weights
    are first rounded to the pack's dtypes (nanochat stores its embedding tables in bfloat16 where it trains in it)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf = AutoModelForCausalLM.from_pretrained(str(hf_dir), trust_remote_code=True, dtype=torch.float32).eval()
    hf_tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=True)
    seq = hf.config.nano_config["sequence_len"]
    d, step, _ = checkpoint(pack, tag, step)
    weights = hf.gpt.state_dict()                             # the module's own tensors
    with torch.no_grad():
        for k, v in state_dict(d, step).items():
            if v.dtype != torch.float32 and k in weights:
                weights[k].copy_(weights[k].to(v.dtype))
    model, tok = load_nanochat(pack, nano, tag, step, seq)
    ids = torch.randint(0, model.config.vocab_size, (1, min(length, seq)),
                        generator=torch.Generator().manual_seed(device_seed))
    with torch.no_grad():
        a = model(ids)
        b = hf(ids).logits
    finite = torch.isfinite(a)
    if not torch.equal(finite, torch.isfinite(b)):
        raise SystemExit("converted model masks other vocabulary slots")
    diff = float((a[finite] - b[finite]).abs().max())
    text = 'Open C:\\Sales\\orders.xlsx and email "it" to bob. {"action":"ooa.excel/open","args":{}} 1234\n'
    if diff > 1e-4 or hf_tok.encode(text) != tok.encode(text) or len(hf_tok) != tok.get_vocab_size():
        raise SystemExit(f"conversion does not match nanochat (max logit difference {diff:g})")
    return diff


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["to-hf", "to-nanochat"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="d8")
    ap.add_argument("--nanochat", default=str(TRAINING.parent / "nanochat"))
    ap.add_argument("--hf", default="")
    ap.add_argument("--steps", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "to-hf":
        to_hf(a.model, a.out, a.nanochat, a.tag)
        print("max logit difference:", parity(a.model, a.out, a.nanochat, a.tag))
    else:
        d8, n = to_nanochat(a.model, a.hf, a.out, a.tag, added_steps=a.steps)
        print(f"wrote {d8 / f'model_{n:06d}.pt'}")


if __name__ == "__main__":
    main()
