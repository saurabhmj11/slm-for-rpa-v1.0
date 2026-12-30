"""Tests with stand-in checkpoints (random weights, the real architecture code; no real model needed).

    OOA_NANOCHAT_DIR=... python -m pytest test_soup.py        # nanochat at the pinned commit
    python test_soup.py standin DIR [--full]                  # write DIR/pack and DIR/sft_render for a run_soup try

--full: the served shape (v7 shape C, 71.6M parameters, 16,384 base vocabulary) instead of the tiny one."""
import gzip
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA = TRAINING.parent
NANO = Path(os.environ.get("OOA_NANOCHAT_DIR") or RPA / "nanochat")
for p in (str(HERE), str(TRAINING), str(HERE / "hf_code"), str(NANO)):
    if p not in sys.path:
        sys.path.append(p)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytestmark = pytest.mark.skipif(not (NANO / "scripts" / "chat_sft.py").is_file(), reason="no nanochat (OOA_NANOCHAT_DIR)")

import build_data as B       # noqa: E402
import convert as C          # noqa: E402


def make_tokenizer(folder, vocab):
    """tokenizer.pkl of `vocab` ids: the repo's own 4,096 BPE merges, unused filler ranks, nanochat's 9 specials."""
    import tiktoken
    from tokenization_ooa import SPECIALS
    d = json.loads((RPA / "tokenizer" / "out" / "ooa_bpe_4096.json").read_text(encoding="utf-8"))
    parts = [bytes([i]) for i in range(256)]
    for a, b, i in sorted(d["merges"], key=lambda m: m[2]):
        assert i == len(parts)
        parts.append(parts[a] + parts[b])
    ranks = {p: i for i, p in enumerate(parts)}
    while len(ranks) < vocab - len(SPECIALS):
        ranks[b"\xff\xfe" + str(len(ranks)).encode()] = len(ranks)
    enc = tiktoken.Encoding(name="standin", pat_str=d["pattern"], mergeable_ranks=ranks,
                            special_tokens={s: len(ranks) + i for i, s in enumerate(SPECIALS)})
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "tokenizer.pkl", "wb") as f:
        pickle.dump(enc, f)


def make_pack(pack, arch="v7", full=False, window=0, step=100):
    """A stand-in model pack: chatsft_checkpoints/d8 + tokenizer."""
    from tokenization_ooa import load_ours
    pack, window = Path(pack), window or (4096 if full else 2048)
    make_tokenizer(pack / "tokenizer", 16384 if full else 4160)
    load_ours(str(pack / "tokenizer"))                 # stubs rustbpe when missing
    d8 = pack / "chatsft_checkpoints" / "d8"
    torch.manual_seed(0)
    sha = __import__("hashlib").sha1((pack / "tokenizer" / "tokenizer.pkl").read_bytes()).hexdigest()
    if arch == "v7":
        from v7 import registry as R
        from v7.config import V7Config
        from v7.load import save_checkpoint
        from v7.model import build
        reg = R.build(R.catalog_ids(RPA / "data" / "catalog" / "catalog.jsonl"), 16384 if full else 4160,
                      R.file_sha256(pack / "tokenizer" / "tokenizer.pkl"))
        R.save(reg, pack / "tokenizer" / R.FILE_NAME)
        shape = {} if full else dict(n_layer=4, n_embd=128, n_head=2, n_kv_head=1, shape="tiny4")
        cfg = V7Config(sequence_len=window, base_vocab=reg["base_vocab"], vocab_size=reg["vocab_size"],
                       action_start=reg["action_start"], n_struct=len(reg["structure"]),
                       n_actions=len(reg["actions"]), registry_version=reg["version"], registry_sha256=reg["sha256"],
                       catalog_sha256=reg["catalog_sha256"], mlp="swiglu", nope_every=4, mtp_depth=1, **shape)
        model = build(cfg, "cpu")
        # nanochat starts the projections at zero; a trained model has none that are, so neither does the stand-in
        for n, p in model.named_parameters():
            if "c_proj" in n:
                torch.nn.init.normal_(p, std=0.01)
        print(f"v7 stand-in: {sum(p.numel() for n, p in model.named_parameters() if not n.startswith('mtp')) / 1e6:.1f}M "
              f"parameters, vocabulary {cfg.vocab_size}")
        save_checkpoint(str(d8), step, model, reg, tokenizer_sha1=sha, trained_window=window)
    else:
        from nanochat.checkpoint_manager import save_checkpoint
        from nanochat.gpt import GPT, GPTConfig
        cfg = GPTConfig(sequence_len=window, vocab_size=4160, n_layer=4, n_head=2, n_kv_head=2, n_embd=128,
                        window_pattern="SL")
        with torch.device("meta"):
            model = GPT(cfg)
        model.to_empty(device="cpu")
        model.init_weights()
        for n, p in model.named_parameters():
            if "c_proj" in n:
                torch.nn.init.normal_(p, std=0.01)
        save_checkpoint(str(d8), step, model.state_dict(), None,
                        {"step": step, "model_config": dict(cfg.__dict__), "tokenizer_sha1": sha})
    return pack


def make_data(out, files=("decomposition_train", "session_train", "wording_train"), lines=0):
    """An sft_render folder from the repo's data/extra_sft (lines: only the first N records of each file)."""
    import render_dataset as R
    out = Path(out)
    src = out.parent / "raw"
    (src / "empty").mkdir(parents=True, exist_ok=True)
    extra = []
    for n in files:
        rows = (RPA / "data" / "extra_sft" / f"{n}.jsonl").read_text(encoding="utf-8").splitlines()
        (src / f"{n}.jsonl").write_text("\n".join(rows[:lines or None]) + "\n", encoding="utf-8")
        extra.append(src / f"{n}.jsonl")
    R.render(src / "empty", out, RPA / "data" / "catalog" / "catalog.jsonl", extra=extra, max_chars=4000,
             val_per_kind=40, log=lambda *a: None)
    (out / "val_kinds.jsonl").replace(out / "val.jsonl")
    return out


@pytest.fixture(scope="module", params=["v7", "v6"])
def pack(request, tmp_path_factory):
    return make_pack(tmp_path_factory.mktemp(request.param) / "pack", request.param)


def test_logits_and_ids_match(pack, tmp_path):
    C.to_hf(pack, tmp_path / "hf", NANO)
    assert C.parity(pack, tmp_path / "hf", NANO) <= 1e-4
    from transformers import AutoTokenizer
    _, tok = C.load_nanochat(pack, NANO)
    hf = AutoTokenizer.from_pretrained(str(tmp_path / "hf"), trust_remote_code=True)
    conv = {"messages": [{"role": "user", "content": "open excel <|bos|> 12345"},
                         {"role": "assistant", "content": '{"action":"ooa.database/connect","args":{}}'}]}
    ids, mask = tok.render_conversation(conv)
    assert hf.ours.render_conversation(conv) == (ids, mask)
    assert hf.pad_token_id == tok.get_bos_token_id()
    assert hf.encode(conv["messages"][1]["content"]) == tok.encode(conv["messages"][1]["content"])


def test_loss_is_the_trainers(pack, tmp_path):
    from transformers import AutoModelForCausalLM
    C.to_hf(pack, tmp_path / "hf", NANO)
    hf = AutoModelForCausalLM.from_pretrained(str(tmp_path / "hf"), trust_remote_code=True).train()
    model, _ = C.load_nanochat(pack, NANO)
    if getattr(model.config, "mtp_depth", None) == 0:      # the server's load drops MTP; the trainer keeps it
        from v7.load import load_v7
        d, step, _ = C.checkpoint(pack)
        model = load_v7(str(d), step, "cpu", "train", str(Path(pack) / "tokenizer"))[0]
    model.train()
    ids = torch.randint(0, 4000, (2, 65))
    labels = ids.clone()
    labels[:, :20] = -100
    targets = labels[:, 1:].clone()
    targets[targets == -100] = -1
    with torch.no_grad():
        want = model(ids[:, :-1], targets=targets)
        got = hf(ids, labels=labels)
    assert abs(float(want - got.loss)) < 1e-6
    assert torch.isfinite(got.logits).all() and got.logits.shape[:2] == ids.shape


def test_round_trip_and_no_overwrite(pack, tmp_path):
    C.to_hf(pack, tmp_path / "hf", NANO)
    d8, n = C.to_nanochat(pack, tmp_path / "hf", tmp_path / "new", added_steps=5)
    _, step, _ = C.checkpoint(pack)
    a, b = C.state_dict(pack / "chatsft_checkpoints" / "d8", step), C.state_dict(d8, n)
    assert n == step + 5 and set(a) == set(b)
    assert all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)
    assert C.parity(tmp_path / "new", tmp_path / "hf", NANO) <= 1e-4
    for bad in (pack, pack / "out", tmp_path / "new"):
        with pytest.raises(SystemExit):
            C.to_nanochat(pack, tmp_path / "hf", bad)


def test_parity_after_training_with_bf16_tables(pack, tmp_path):
    """nanochat keeps embedding tables in bfloat16: the new pack holds them rounded, and the final check must pass."""
    import shutil
    from safetensors.torch import load_file, save_file
    pack = Path(shutil.copytree(pack, tmp_path / "pack"))
    d, step, _ = C.checkpoint(pack)
    f = d / f"model_{step:06d}.pt"
    sd = torch.load(f, weights_only=True)
    tables = [k for k in sd if "value_embeds" in k or k.startswith("ve") or ".ve" in k or k == "transformer.wte.weight"]
    if "lm_head.weight" in sd and torch.equal(sd["lm_head.weight"], sd["transformer.wte.weight"]):
        tables.remove("transformer.wte.weight")                    # v7: the tied table stays float32
    assert tables
    for k in tables:
        sd[k] = sd[k].to(torch.bfloat16)
    torch.save(sd, f)
    C.to_hf(pack, tmp_path / "hf", NANO)
    w = load_file(str(tmp_path / "hf" / "model.safetensors"))
    g = torch.Generator().manual_seed(1)
    save_file({k: v + 3e-3 * torch.randn(v.shape, generator=g) for k, v in w.items()},
              str(tmp_path / "hf" / "model.safetensors"), metadata={"format": "pt"})
    d8, n = C.to_nanochat(pack, tmp_path / "hf", tmp_path / "new", added_steps=1)
    assert any(v.dtype == torch.bfloat16 for v in C.state_dict(d8, n).values())
    assert C.parity(tmp_path / "new", tmp_path / "hf", NANO, step=n) <= 1e-4


def test_rows_are_the_trainers_tokens(tmp_path):
    from datasets import load_from_disk
    from tokenization_ooa import load_ours
    pack = make_pack(tmp_path / "pack")
    data = make_data(tmp_path / "sft_render", lines=40)
    info = B.build(data, pack / "tokenizer", NANO, tmp_path / "data", steps=4, tokens_per_step=2048, seq=2048,
                   golden_share=0.2, log=lambda *a: None)
    tok = load_ours(str(pack / "tokenizer"))
    from ooa_task import OOADialogues
    files = [data / n for n in info["files"] if n != "golden_train.jsonl"] + [tmp_path / "golden" / "out" /
                                                                             "golden_train.jsonl"]
    known = set()
    for f in files:
        t = OOADialogues(str(f))
        for i in range(t.num_rows):
            ids, mask = tok.render_conversation(t.get_example(i), max_tokens=10**9)
            known.add((tuple(ids), tuple(mask)))
    rows = load_from_disk(str(tmp_path / "data"))["train"]
    bos = tok.get_bos_token_id()
    checked = 0
    for row in rows:
        ids, labels = row["input_ids"], row["labels"]
        assert len(ids) == len(labels) == 2049
        starts = [i for i, t in enumerate(ids) if t == bos] + [len(ids)]
        for s, e in zip(starts, starts[1:]):
            if e - s < 2:
                continue                                  # padding (BOS, never a target)
            mask = tuple(int(x != -100) for x in labels[s:e])
            assert (tuple(ids[s:e]), mask) in known
            assert all(x in (-100, i) for x, i in zip(labels[s:e], ids[s:e]))
            checked += 1
    assert 1 <= info["rows"] <= 4 and checked >= info["rows"]      # like chat_sft, it stops when the plan is read


def test_golden_never_takes_eval_requests(tmp_path):
    g = RPA / "data" / "golden"
    records = B.golden_records(g)
    held = set()
    for p in (g / "eval_candidates").glob("*.jsonl"):
        held |= {B._norm(json.loads(l)["prompt"]) for l in p.read_text(encoding="utf-8").splitlines() if l}
    assert records and held and not held & {B._norm(r["request"]) for r in records}


def test_no_share_alike_and_missing_golden(tmp_path):
    g = RPA / "data" / "golden"
    lic = {}
    for p in sorted(g.glob("train*.jsonl")) + sorted((g / "prompts").glob("train_*.jsonl.gz")):
        with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    lic.setdefault(B._norm(r["request"]), set()).add(r["license_sa"])
    kept = B.golden_records(g, share_alike=False)
    assert kept and all(False in lic[B._norm(r["request"])] for r in kept)
    assert len(kept) < len(B.golden_records(g))
    data = make_data(tmp_path / "sft_render", lines=40)
    pack = make_pack(tmp_path / "pack")
    with pytest.raises(SystemExit, match="golden"):
        B.build(data, pack / "tokenizer", NANO, tmp_path / "data", steps=4, tokens_per_step=2048, seq=2048,
                golden=tmp_path / "none", log=lambda *a: None)


def test_score_compares_with_the_given_model(tmp_path, monkeypatch):
    sys.path.append(str(TRAINING / "local"))
    import eval_pc as E
    import run_soup
    seen = []
    monkeypatch.setattr(E, "compare_main", lambda a: seen.append(a) or 0)
    cmd = run_soup.score_command(tmp_path / "m", tmp_path / "nano", tmp_path / "d8", tmp_path / "data", tmp_path / "tok",
                                  tmp_path / "platform")
    E.main(cmd[2:])
    assert Path(seen[0].current) == tmp_path / "m" and Path(seen[0].nanochat) == tmp_path / "nano"
    assert Path(seen[0].platform) == tmp_path / "platform"


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "standin":
        raise SystemExit(__doc__)
    root = Path(sys.argv[2])
    full = "--full" in sys.argv
    make_pack(root / "pack", full=full)
    make_data(root / "sft_render")
    print("stand-in (random weights):", root / "pack", "| data:", root / "sft_render")
