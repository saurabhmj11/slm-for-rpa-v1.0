"""CPU tests of the v7 core (gate G1 of DESIGN_V7.md, plus the tokenizer part of G0).

    NANOCHAT_DIR=<pinned nanochat> python training/v7/test_v7.py
    (or python -m pytest -q training/v7/test_v7.py)

Optional, from the environment:
    V7_TOKENIZER  folder with the v6 tokenizer.pkl. Without it a small BPE with the same API is trained on catalog text
                  (the logic is the same; G0 numbers must come from the real v6 tokenizer: gate_g0.py).
    V7_ROWS       rendered SFT rows for the round trip: a .jsonl, a folder of them, or a text file listing .jsonl paths
    V7_THINK      think-format samples.json
    V7_V6_MODEL   a v6 model pack (nanochat_base/ with chatsft_checkpoints + tokenizer): load_any must load it through
                  nanochat's own loader and answer with the same tokens.
"""
import glob
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
REPO = os.path.dirname(TRAINING)
sys.path.insert(0, TRAINING)
os.environ.setdefault("NANOCHAT_DTYPE", "float32")
_nd = next((a for a in sys.argv[1:] if os.path.isdir(os.path.join(a, "nanochat"))), None) or os.environ.get("NANOCHAT_DIR")
if _nd and _nd not in sys.path:
    sys.path.insert(0, _nd)

import torch                                                    # noqa: E402

from v7 import registry as R                                    # noqa: E402
from v7.config import make_config, param_counts, flops_per_token, SHAPES, V7Config   # noqa: E402
from v7.model import GPTv7, build                               # noqa: E402
from v7.tokenizer import V7Tokenizer                            # noqa: E402

CATALOG = os.path.join(REPO, "data", "catalog", "catalog.jsonl")
REGISTRY = os.path.join(REPO, "data", "catalog", R.FILE_NAME)

# DESIGN_V7 section 2, millions with two decimals: wte (= lm_head), VE (shared), attention, MLP, total
DESIGN = {"A": (9.96, 2.49, 7.86, 25.17, 45.48), "B": (12.45, 2.49, 11.80, 39.32, 66.06),
          "C": (11.21, 3.74, 14.16, 42.47, 71.57), "D": (12.45, 2.49, 15.73, 52.43, 83.10)}
# the exact counts behind them (num_scaling_params of GPTv7 at vocab 19,456)
EXACT_TOTAL = {"A": 45_482_178, "B": 66_060_482, "C": 71_565_658, "D": 83_099_898}
MATMUL = {"A": 42.99, "B": 63.57, "C": 67.83, "D": 80.61}            # matmul params (M)
FLOPS_2048 = {"A": 409, "B": 570, "C": 633, "D": 735}                # train FLOPs / token @2048 (M)

_CACHE = {}


# ------------------------------------------------------------------------------------------------- fixtures
def catalog_entries():
    out, seen = [], set()
    for line in open(CATALOG, encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            if e["id"] not in seen:
                seen.add(e["id"])
                out.append(e)
    return out


def sample_flow(entries, i):
    a, b = entries[i % len(entries)], entries[(i * 7 + 3) % len(entries)]
    flow = {"steps": [{"action": a["id"], "args": {"x": "$v$", "y": "a/b"}, "out": {"r": "res"}},
                      {"action": "core/if", "args": {"condition": "1 > 0"},
                       "children": [{"action": b["id"], "args": {}}]}]}
    return json.dumps(flow, separators=(",", ":"))


def texts_for_bpe(entries):
    for i, e in enumerate(entries):
        yield f"{e['id']} {e.get('name', '')}. {e.get('description', '')}\n" + sample_flow(entries, i)
    for _ in range(3):
        yield "The quick brown fox jumps over the lazy dog. Plain English text, numbers 12345 and words. " * 50


def base_tokenizer_dir():
    """The v6 tokenizer folder (V7_TOKENIZER) or a small BPE trained here with nanochat's own trainer."""
    if "tokdir" in _CACHE:
        return _CACHE["tokdir"]
    d = os.environ.get("V7_TOKENIZER")
    if not d:
        import atexit
        import logging
        import shutil
        from nanochat.tokenizer import RustBPETokenizer
        logging.getLogger("rustbpe").setLevel(logging.WARNING)
        d = tempfile.mkdtemp(prefix="v7tok_")
        atexit.register(shutil.rmtree, d, True)
        tok = RustBPETokenizer.train_from_iterator(texts_for_bpe(catalog_entries()), 2048)
        tok.save(d)
        tb = torch.tensor([len(tok.decode_single_token_bytes(i)) if i < tok.get_vocab_size() - 9 else 0
                           for i in range(tok.get_vocab_size())], dtype=torch.int32)
        torch.save(tb, os.path.join(d, "token_bytes.pt"))
    _CACHE["tokdir"] = d
    return d


def registry():
    """Version-1 registry for the test tokenizer (the committed one when the tokenizer has 16,384 ids)."""
    if "reg" not in _CACHE:
        import pickle
        enc = pickle.load(open(os.path.join(base_tokenizer_dir(), "tokenizer.pkl"), "rb"))
        if enc.n_vocab == 16384:
            _CACHE["reg"] = R.load(REGISTRY)
        else:
            _CACHE["reg"] = R.build(R.catalog_ids(CATALOG), enc.n_vocab)
    return _CACHE["reg"]


def tokenizer():
    if "tok" not in _CACHE:
        _CACHE["tok"] = V7Tokenizer.from_directory(base_tokenizer_dir(), registry())
    return _CACHE["tok"]


def tiny(shape="tiny", seed=0, noise=0.05, **over):
    torch.manual_seed(seed)
    c = make_config(shape, registry(), sequence_len=128, **over)
    m = build(c, "cpu")
    with torch.no_grad():                   # c_proj / mlp.c_proj start at zero: make every path matter
        for n, p in m.named_parameters():
            if p.dim() == 2 and "wte" not in n and "ve_" not in n:
                p.add_(noise * torch.randn_like(p))
        m.smear_lambda.fill_(0.3)
    return m


def valid_ids(m, n, gen=None):
    vm = m.slot_mask.nonzero().flatten()
    return vm[torch.randint(len(vm), (n,), generator=gen)]


# ------------------------------------------------------------------------------------------------- G1: shapes
def test_param_counts_equal_design_table():
    for s in "ABCD":
        c = make_config(s)
        with torch.device("meta"):
            m = GPTv7(c)
        n = m.num_scaling_params()
        assert n["total"] == EXACT_TOTAL[s] == param_counts(c)["total"], (s, n)
        L, d, h, kv = SHAPES[s]
        kvd = kv * 64
        attn = L * (2 * d * d + 2 * d * kvd)
        mlp = L * 8 * d * d
        got = (n["wte"], n["value_embeds"], attn, mlp, n["total"])
        assert tuple(round(x / 1e6, 2) for x in got) == DESIGN[s], (s, got)
        assert n["transformer_matrices"] == attn + mlp + len([i for i in range(L) if i % 2 == (L - 1) % 2]) * 12 * kv
        assert round(m.num_matmul_params() / 1e6, 2) == MATMUL[s]
        assert round(m.estimate_flops() / 1e6) == FLOPS_2048[s] and m.estimate_flops() == flops_per_token(c)
        assert m.lm_head.weight is m.transformer.wte.weight
        assert m.config.vocab_size == 19456 and len(m.ve_tables()) == 1


def test_variants_of_the_design():
    # per-layer VE tables (nanochat default) 78.51M and no VE 63.57M for B; C with no VE 67.83M (section 2)
    def total(shape, **kw):
        with torch.device("meta"):
            return GPTv7(make_config(shape, **kw)).num_scaling_params()["total"]
    assert round(total("B", ve_mode="per_layer") / 1e6, 2) == 78.51
    assert round(total("B", ve_mode="none") / 1e6, 2) == 63.57
    assert round(total("C", ve_mode="none") / 1e6, 2) == 67.83
    with torch.device("meta"):
        m = GPTv7(make_config("C", tie=False))
    assert m.lm_head.weight is not m.transformer.wte.weight
    assert m.num_scaling_params()["total"] == EXACT_TOTAL["C"] + 19456 * 576


def test_config_meta_round_trip():
    c = make_config("C", registry())
    d = json.loads(json.dumps(c.to_meta()))
    assert V7Config.from_meta(d) == c and d["arch"] == "ooa-v7"
    assert c.gpt_kwargs()["n_kv_head"] == 3 and c.n_actions == len(registry()["actions"])


# ------------------------------------------------------------------------------------------------- G1: model
def test_forward_backward_masked_slots_get_no_gradient():
    m = tiny()
    m.train()
    c = m.config
    g = torch.Generator().manual_seed(1)
    x = valid_ids(m, 2 * 32, g).view(2, 32)
    y = valid_ids(m, 2 * 32, g).view(2, 32)
    y[0, :5] = -1
    loss = m(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    grad = m.transformer.wte.weight.grad
    masked = (~m.slot_mask).nonzero().flatten()
    assert len(masked) == c.vocab_size - c.base_vocab - c.n_struct - c.n_actions > 0
    assert grad[masked].abs().sum() == 0, "an unassigned slot got gradient"
    assert grad[m.slot_mask].abs().sum() > 0
    for t in m.ve_tables():
        assert t.weight.grad[masked].abs().sum() == 0
    for n, p in m.named_parameters():
        assert p.grad is not None, n


def test_z_loss_in_training_only():
    m = tiny()
    g = torch.Generator().manual_seed(2)
    x = valid_ids(m, 64, g).view(2, 32)
    y = valid_ids(m, 64, g).view(2, 32)
    m.eval()
    with torch.no_grad():
        ce = m(x, y)
        lse = torch.logsumexp(m(x), -1)
        per_tok = m(x, y, loss_reduction="none")
    m.train()
    with torch.no_grad():
        tl = m(x, y)
        per_tok_train = m(x, y, loss_reduction="none")
    assert torch.allclose(tl, ce + m.config.z_loss * (lse * lse).mean(), atol=1e-5)
    assert torch.equal(per_tok, per_tok_train), "loss_reduction 'none' (bpb eval, RL log-probs) stays pure CE"


def test_masked_slots_are_minus_inf_and_never_sampled():
    m = tiny()
    m.eval()
    g = torch.Generator().manual_seed(3)
    x = valid_ids(m, 40, g).view(1, 40)
    with torch.no_grad():
        lg = m(x)
    assert torch.isinf(lg[..., ~m.slot_mask]).all() and torch.isfinite(lg[..., m.slot_mask]).all()
    # push the masked rows to win every argmax if they were allowed: they still never come out
    with torch.no_grad():
        m.transformer.wte.weight[~m.slot_mask] = 50 * torch.randn_like(m.transformer.wte.weight[~m.slot_mask])
    allowed = set(m.slot_mask.nonzero().flatten().tolist())
    out = list(m.generate(x[0].tolist(), 40, temperature=2.0, seed=5))
    assert set(out) <= allowed
    with torch.no_grad():
        probs = torch.softmax(m(x)[0, -1] / 2.0, -1)
    assert probs[~m.slot_mask].sum() == 0


def _prefill(m, prompt):
    from nanochat.engine import KVCache
    c = m.config
    kv = KVCache(batch_size=1, seq_len=len(prompt) + 1, device="cpu", dtype=m.cos.dtype, num_heads=c.n_kv_head,
                 head_dim=c.n_embd // c.n_head, num_layers=c.n_layer)
    lg = m(torch.tensor([prompt]), kv_cache=kv)[:, -1, :]
    return kv, lg


def test_decode_step_equals_full_forward():
    for shape, over in (("tiny4", {}), ("tiny4", {"ve_mode": "per_layer"}), ("tiny", {"window_pattern": "SL"})):
        m = tiny(shape, seed=4, **over)
        m.eval()
        c = m.config
        g = torch.Generator().manual_seed(6)
        prompts = [valid_ids(m, n, g).tolist() for n in (9, 23, 15)]
        steps = 6
        B, hd = len(prompts), c.n_embd // c.n_head
        T = max(map(len, prompts)) + steps + 2
        K = torch.zeros(c.n_layer, B, T, c.n_kv_head, hd)
        V = torch.zeros_like(K)
        prev = torch.zeros(B, 1, c.n_embd)
        seqs, last = [list(p) for p in prompts], []
        with torch.no_grad():
            for b, p in enumerate(prompts):
                kv, lg = _prefill(m, p)
                K[:, b, :len(p)] = kv.k_cache[:, 0, :len(p)]
                V[:, b, :len(p)] = kv.v_cache[:, 0, :len(p)]
                prev[b] = kv.prev_embedding[0]
                last.append(lg)
                full = m(torch.tensor([p]))[:, -1, :]
                assert torch.allclose(lg, full, atol=1e-4), "KV-cache prefill != full forward"
            for _ in range(steps):
                nxt = valid_ids(m, B, g)
                for b in range(B):
                    seqs[b].append(int(nxt[b]))
                pos = torch.tensor([len(s) - 1 for s in seqs])
                lg, prev = m.decode_step(nxt.view(B, 1), K, V, pos, prev)
                for b in range(B):
                    full = m(torch.tensor([seqs[b]]))[0, -1, :]
                    ok = m.slot_mask
                    assert torch.allclose(lg[b, ok], full[ok], atol=1e-4), (shape, over, b)
                    assert torch.isinf(lg[b, ~ok]).all()


def test_prefill_from_equals_full_forward():
    m = tiny("tiny4", seed=7)
    m.eval()
    c = m.config
    g = torch.Generator().manual_seed(8)
    ids = valid_ids(m, 30, g).tolist()
    start = 12
    hd = c.n_embd // c.n_head
    with torch.no_grad():
        kv, _ = _prefill(m, ids[:start])
        K1 = torch.zeros(c.n_layer, 1, len(ids) + 1, c.n_kv_head, hd)
        V1 = torch.zeros_like(K1)
        K1[:, :, :start] = kv.k_cache[:, :, :start]
        V1[:, :, :start] = kv.v_cache[:, :, :start]
        from nanochat.gpt import norm
        pe = norm(m.transformer.wte(torch.tensor([[ids[start - 1]]])))
        lg, _ = m.prefill_from(ids, start, K1, V1, pe)
        full = m(torch.tensor([ids]))[:, -1, :]
    ok = m.slot_mask
    assert torch.allclose(lg[:, ok], full[:, ok], atol=1e-4)


def test_optimizer_groups():
    m = tiny()
    opt = m.setup_optimizer(embedding_lr=0.3, matrix_lr=0.02)
    seen = [id(p) for g in opt.param_groups for p in g["params"]]
    assert sorted(seen) == sorted(id(p) for p in m.parameters()) and len(seen) == len(set(seen))
    tg = next(g for g in opt.param_groups if any(p is m.transformer.wte.weight for p in g["params"]))
    want = 0.02 * (m.config.n_embd / 768) ** -0.5
    assert abs(tg["lr"] - want) < 1e-12 and tg["betas"] == (0.8, 0.95) and tg["weight_decay"] == 0.0
    vg = next(g for g in opt.param_groups if any(p is m.ve_shared.weight for p in g["params"]))
    assert abs(vg["lr"] - want / 2) < 1e-12
    # the C shape: 0.02 x (576 / 768)^-0.5 = 0.0231 (DESIGN_V7 section 7)
    assert round(0.02 * (576 / 768) ** -0.5, 3) == 0.023
    assert m.transformer.wte.weight.dtype == torch.float32


def test_optimizer_step_keeps_the_tie_and_the_mask():
    if os.environ.get("V7_SKIP_OPT_STEP"):
        return
    m = tiny()
    m.train()
    opt = m.setup_optimizer()
    g = torch.Generator().manual_seed(9)
    x = valid_ids(m, 64, g).view(2, 32)
    masked = ~m.slot_mask
    before = m.transformer.wte.weight[masked].clone()
    for _ in range(2):
        loss = m(x, x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        m.zero_grad(set_to_none=True)
    assert m.lm_head.weight is m.transformer.wte.weight
    assert torch.equal(m.transformer.wte.weight[masked], before), "weight decay 0: masked rows stay as they were"


# ------------------------------------------------------------------------------------------------- tokenizer (G0)
def test_tokenizer_round_trip_and_single_tokens():
    tok = tokenizer()
    reg = registry()
    entries = catalog_entries()
    for i, e in enumerate(entries):
        text = "Use " + e["id"] + " then:\n" + sample_flow(entries, i)
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        assert reg["actions"][e["id"]] in ids
        assert tok.encode(e["id"]) == [reg["actions"][e["id"]]]
    for t, s in reg["structure"].items():
        assert tok.encode(s) == [int(t)] and tok.decode([int(t)]) == s
    flow = '{"steps":[{"action":"core/set","args":{"name":"x"},"out":{"v":"y"},"children":[]}]}'
    ids = tok.encode(flow)
    assert ids[:3] == [tok.struct['{"steps":['], tok.struct['{"action":"'], reg["actions"]["core/set"]]
    assert tok.struct['","args":{'] in ids and tok.struct['"out":{'] in ids and tok.struct['"children":['] in ids


def test_ids_only_where_they_stand_alone():
    tok = tokenizer()
    base = tok.base_enc
    for text in ("xcore/set", "core/set/more", "core/setx", "path/to/core/set", "ooa.email/send_mail",
                 "ooa.email/send_email", "and/or", "a.core/set", "-core/set"):
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        if text != "ooa.email/send_email" or "ooa.email/send_email" not in registry()["actions"]:
            assert ids == base.encode_ordinary(text), text      # not a registry id where it stands: plain v6 BPE
    assert tok.encode("(core/set)") [1] == registry()["actions"]["core/set"]
    assert tok.encode("-> core/set.") == base.encode_ordinary("-> ") + [registry()["actions"]["core/set"]] \
        + base.encode_ordinary(".")


def test_v6_text_encodes_identically():
    tok = tokenizer()
    base = tok.base_enc
    texts = ["Hello world, this is plain text.", "def f(x):\n    return {'a': 1}\n", "Ünïcödé 文字 🙂",
             '{"name": "x", "value": [1, 2, 3]}', "<|bos|> looks special but is text", "  spaces\t\ttabs\n\n"]
    for t in texts:
        assert tok.encode(t) == base.encode_ordinary(t)
    batch = tok.encode(texts + ["core/set " + texts[0]], prepend="<|bos|>")
    for t, ids in zip(texts, batch):
        assert ids == [tok.get_bos_token_id()] + base.encode_ordinary(t)
    assert batch[-1] == tok.encode("core/set " + texts[0], prepend="<|bos|>")
    assert tok.get_special_tokens() == base.special_tokens_set
    assert tok.get_bos_token_id() == base.encode_single_token("<|bos|>")


def test_token_bytes_and_unassigned_slots():
    tok = tokenizer()
    reg = registry()
    base_tb = torch.load(os.path.join(base_tokenizer_dir(), "token_bytes.pt"))
    tb = tok.token_bytes(base_tb)
    assert tb.numel() == reg["vocab_size"] and torch.equal(tb[:base_tb.numel()], base_tb)
    t = reg["actions"]["core/set"]
    assert tb[t] == len("core/set")
    free = reg["action_start"] + len(reg["actions"])
    assert tb[free] == 0 and tok.decode_single_token_bytes(free) == b"" and tok.id_to_token(free) == ""
    assert tok.id_to_token(t) == "core/set"


def test_render_conversation_masks_follow_the_text():
    tok = tokenizer()
    entries = catalog_entries()
    conv = {"messages": [{"role": "user", "content": "Actions: core/set, " + entries[5]["id"] + "\nDo it."},
                         {"role": "assistant", "content": "Flow:\n" + sample_flow(entries, 5)}]}
    ids, mask = tok.render_conversation(conv, max_tokens=4096)
    a0 = ids.index(tok.encode_special("<|assistant_start|>"))
    a1 = ids.index(tok.encode_special("<|assistant_end|>"))
    assert tok.decode(ids[a0 + 1:a1]) == conv["messages"][1]["content"]
    assert all(mask[i] == 1 for i in range(a0 + 1, a1 + 1)) and not any(mask[:a0 + 1])
    assert registry()["actions"][entries[5]["id"]] in ids[:a0] and registry()["actions"][entries[5]["id"]] in ids[a0:]


def _row_files():
    spec = os.environ.get("V7_ROWS")
    if not spec:
        return []
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, "*.jsonl")))
    if spec.endswith(".jsonl"):
        return [spec]
    return [l.strip() for l in open(spec, encoding="utf-8") if l.strip()]


def test_round_trip_on_rendered_rows_and_think_samples():
    """G0 on the rows named by V7_ROWS / V7_THINK (gate_g0.py runs it on every row with all CPUs)."""
    tok = tokenizer()
    n = 0
    for p in _row_files():
        for line in open(p, encoding="utf-8"):
            r = json.loads(line) if line.strip().startswith("{") else None
            for msg in (r or {}).get("messages", []) or []:
                c = msg.get("content")
                if isinstance(c, str):
                    assert tok.decode(tok.encode(c)) == c, (p, c[:200])
                    n += 1
    think = os.environ.get("V7_THINK")
    if think:
        for src, user, ans in json.load(open(think, encoding="utf-8")):
            for t in (user, ans):
                assert tok.decode(tok.encode(t)) == t
                n += 1
    print(f"    round trip: {n} texts")


# ------------------------------------------------------------------------------------------------- registry
def test_registry_assign_retire_verify():
    ids = R.catalog_ids(CATALOG)
    reg = R.build(ids, 16384)
    assert reg == R.load(REGISTRY) or reg["sha256"] == R.load(REGISTRY)["sha256"]
    assert reg["vocab_size"] == 19456 and reg["action_start"] == 16448 and len(reg["structure"]) == 5
    assert list(reg["structure"]) == [str(16384 + i) for i in range(5)]
    assert R.verify(reg, ids) == []
    reg2, added = R.assign(reg, ["ooa.new/thing", "core/set"])
    assert added == ["ooa.new/thing"] and reg2["actions"]["ooa.new/thing"] == 16448 + len(ids)
    assert reg2["version"] == 2 and reg2["sha256"] != reg["sha256"]
    reg3, gone = R.retire(reg2, ["core/set"])
    assert gone == ["core/set"] and reg3["actions"]["core/set"] == reg["actions"]["core/set"]
    reg4, _ = R.assign(reg3, ["core/set"])            # comes back: same slot, un-retired
    assert reg4["actions"]["core/set"] == reg["actions"]["core/set"] and "core/set" not in reg4["retired"]
    r5, add5, gone5 = R.update(reg, ids[1:] + ["ooa.zz/new_one"])
    assert add5 == ["ooa.zz/new_one"] and gone5 == [ids[0]] and r5["version"] == 2
    assert R.verify(r5, ids[1:] + ["ooa.zz/new_one"]) == []
    bad = json.loads(json.dumps(r5))
    bad["actions"]["core/set"] += 1
    assert any("sha256" in p for p in R.verify(bad))
    # free slots run out: the table grows by 1,024 rows
    many = [f"ooa.grow/a{i:04d}" for i in range(3008 - len(ids) + 1)]
    r6, add6 = R.assign(reg, many)
    assert r6["vocab_size"] == 19456 + 1024 and max(r6["actions"].values()) == 19456
    try:
        R.assign(reg, ["Not An Id"])
        raise AssertionError("a string the id pattern does not match must be refused")
    except ValueError:
        pass


def test_committed_registry_matches_catalog():
    reg = R.load(REGISTRY)
    ids = R.catalog_ids(CATALOG)
    assert R.verify(reg, ids) == [] and reg["catalog_sha256"] == R.ids_sha256(ids)
    assert reg["version"] == 1 and len(reg["actions"]) == len(ids)


# ------------------------------------------------------------------------------------------------- save / load
def _pack(root, m):
    """A nanochat-layout pack: <root>/tokenizer + <root>/chatsft_checkpoints/d2."""
    import shutil
    from v7.load import save_checkpoint
    td = os.path.join(root, "tokenizer")
    shutil.copytree(base_tokenizer_dir(), td)
    ck = os.path.join(root, "chatsft_checkpoints", "d2")
    save_checkpoint(ck, 5, m, registry(), val_bpb=0.5)
    return td, ck


def test_save_load_meta_round_trip():
    from v7.load import load_any, load_model_any, read_meta
    m = tiny()
    m.eval()
    with tempfile.TemporaryDirectory() as root:
        td, ck = _pack(root, m)
        meta = read_meta(ck, 5)
        assert meta["arch"] == "ooa-v7" and meta["registry"]["sha256"] == registry()["sha256"]
        assert meta["model_config"]["n_kv_head"] == 1 and meta["val_bpb"] == 0.5
        m2, tok, meta2 = load_any(ck, "cpu")
        assert isinstance(m2, GPTv7) and isinstance(tok, V7Tokenizer) and meta2 == meta
        assert m2.config == m.config and m2.lm_head.weight is m2.transformer.wte.weight
        x = valid_ids(m, 20, torch.Generator().manual_seed(1)).view(1, 20)
        with torch.no_grad():
            assert torch.equal(m(x), m2(x))
        os.environ["NANOCHAT_BASE_DIR"] = root
        m3, tok3, _ = load_model_any("sft", "cpu", "eval")
        with torch.no_grad():
            assert torch.equal(m(x), m3(x))
        # a tokenizer folder holding another registry is refused
        other, _ = R.assign(registry(), ["ooa.other/x"])
        R.save(other, os.path.join(td, R.FILE_NAME))
        try:
            load_any(ck, "cpu")
            raise AssertionError("mixed registry must be refused")
        except RuntimeError as e:
            assert "registry" in str(e)


# ------------------------------------------------------------------------------------------------- extend_model
def test_extend_model_assigns_mean_init_rows():
    from v7.extend_model import extend, catalog_texts, trained_action_norm
    m = tiny()
    m.eval()
    old = registry()
    texts = catalog_texts(CATALOG)
    new, added = R.assign(old, ["ooa.mail/send_digest", "ooa.mail/archive_all"])
    texts["ooa.mail/send_digest"] = "Send digest. Send one email that sums up the day's messages."
    g = torch.Generator().manual_seed(2)
    x = valid_ids(m, 24, g).view(1, 24)
    with torch.no_grad():
        before = m(x)
        wte0 = m.transformer.wte.weight.clone()
    target = trained_action_norm(m.transformer.wte.weight, old)
    m2, rep = extend(m, tokenizer().base_enc, old, new, texts)
    assert rep["added"] == added
    w = m2.transformer.wte.weight
    for a in added:
        t = new["actions"][a]
        assert m2.slot_mask[t] and abs(w[t].norm().item() - target) < 1e-3
    assert torch.equal(w[:old["action_start"] + len(old["actions"])], wte0[:old["action_start"] + len(old["actions"])])
    with torch.no_grad():
        after = m2(x)
    ok = m.slot_mask.clone()
    for a in added:
        ok[new["actions"][a]] = False
    assert torch.allclose(before[..., ok], after[..., ok]) and torch.isfinite(after[..., new["actions"][added[0]]]).all()
    assert m2.config.registry_sha256 == new["sha256"] and m2.config.n_actions == len(new["actions"])
    # the new token is encoded as one token by a tokenizer on the new registry
    tok2 = V7Tokenizer.from_directory(base_tokenizer_dir(), new)
    assert tok2.encode("ooa.mail/send_digest") == [new["actions"]["ooa.mail/send_digest"]]


def test_extend_model_grows_the_table_and_saves_a_step():
    from v7.extend_model import main as extend_main
    from v7.load import load_any
    m = tiny()
    old = registry()
    free = old["vocab_size"] - old["action_start"] - len(old["actions"])
    new, added = R.assign(old, [f"ooa.grow/a{i:04d}" for i in range(free + 3)])
    assert new["vocab_size"] == old["vocab_size"] + 1024
    with tempfile.TemporaryDirectory() as root:
        td, ck = _pack(root, m)
        rp = os.path.join(root, "new.json")
        R.save(new, rp)
        assert extend_main(["--checkpoint", ck, "--registry", rp, "--catalog", CATALOG, "--tokenizer", td]) == 0
        R.save(new, os.path.join(td, R.FILE_NAME))
        m2, tok2, meta = load_any(ck, "cpu", tokenizer_dir=td)
        assert meta["step"] == 6 and meta["registry"]["version"] == new["version"]
        assert m2.config.vocab_size == new["vocab_size"] and m2.transformer.wte.weight.size(0) == new["vocab_size"]
        assert m2.ve_shared.weight.size(0) == new["vocab_size"]
        last = new["actions"][added[-1]]
        assert m2.slot_mask[last] and not m2.slot_mask[last + 1]
        assert tok2.encode(added[-1]) == [last]
        x = torch.tensor([[1, 2, 3, last]])
        with torch.no_grad():
            assert torch.isfinite(m2(x)[..., m2.slot_mask]).all()


# ------------------------------------------------------------------------------------------------- v6 unchanged
def test_v6_checkpoint_goes_through_nanochat_unchanged():
    pack = os.environ.get("V7_V6_MODEL")
    if not pack:
        return
    os.environ["NANOCHAT_BASE_DIR"] = pack
    from nanochat.checkpoint_manager import load_model
    from nanochat.engine import Engine
    from v7.load import load_any, load_model_any
    m1, t1, _ = load_model("sft", torch.device("cpu"), phase="eval")
    m2, t2, meta = load_model_any("sft", torch.device("cpu"), "eval")
    ck = os.path.join(pack, "chatsft_checkpoints", "d8")
    m3, t3, _ = load_any(ck, torch.device("cpu"))
    assert type(m2).__name__ == "GPT" and type(t2).__name__ == "RustBPETokenizer" and "arch" not in meta
    s1 = m1.state_dict()
    for m in (m2, m3):
        s = m.state_dict()
        assert s.keys() == s1.keys() and all(torch.equal(s[k], s1[k]) for k in s1)
    prompts = ["Send an email to the team when a new file arrives in the shared folder.",
               "Read the invoice PDF and put the total into the Excel sheet."]
    for p in prompts:
        ids = [t1.get_bos_token_id(), t1.encode_special("<|user_start|>")] + t1.encode(p) + \
              [t1.encode_special("<|user_end|>"), t1.encode_special("<|assistant_start|>")]
        outs = []
        for m, t in ((m1, t1), (m2, t2), (m3, t3)):
            r, _ = Engine(m, t).generate_batch(ids, num_samples=1, max_tokens=48, temperature=0.0)
            outs.append(r[0])
        assert outs[0] == outs[1] == outs[2]


# ------------------------------------------------------------------------------------------------- architecture options
# each entry: a name and V7Config overrides; every one must keep decode_step / prefill_from == the full forward
OPTIONS = [
    ("swiglu", {"mlp": "swiglu"}),
    ("gate_head", {"attn_gate": "headwise"}),
    ("gate_elem", {"attn_gate": "elementwise"}),
    ("rope_frac", {"rope_frac": 0.5, "rope_base": 10000.0}),
    ("nope", {"nope_every": 2}),
    ("local_global", {"window_pattern": "SL", "short_window": 8}),
    ("doc_mask", {"doc_mask": True}),
    ("mtp", {"mtp_depth": 1}),
    ("all", {"mlp": "swiglu", "attn_gate": "headwise", "rope_frac": 0.75, "nope_every": 4, "window_pattern": "SSL",
             "short_window": 6, "doc_mask": True, "mtp_depth": 1}),
]


def test_options_default_to_the_committed_model():
    c = V7Config()
    assert (c.mlp, c.mlp_hidden, c.attn_gate, c.rope_base, c.rope_frac, c.nope_every, c.short_window, c.doc_mask,
            c.mtp_depth) == ("relu2", 0, "none", 100000.0, 1.0, 0, 0, False, 0)
    assert c.hidden == 4 * c.n_embd and all(c.rope_layer(i) for i in range(c.n_layer))
    from v7.model import plain_config
    assert plain_config(make_config("C"))
    # a meta written before the options existed loads with the defaults
    old = {k: v for k, v in make_config("C", registry()).to_meta().items() if k in
           ("sequence_len", "vocab_size", "n_layer", "n_head", "n_kv_head", "n_embd", "window_pattern", "arch",
            "shape", "tie", "ve_mode", "z_loss", "tied_lr", "init_std", "base_vocab", "n_struct", "action_start",
            "n_actions", "registry_version", "registry_sha256", "catalog_sha256")}
    assert V7Config.from_meta(old) == make_config("C", registry())
    for name, over in OPTIONS:
        c = make_config("C", registry(), **over)
        assert V7Config.from_meta(json.loads(json.dumps(c.to_meta()))) == c, name
    for bad in ({"mlp": "gelu"}, {"attn_gate": "x"}, {"rope_frac": 1.5}, {"mtp_depth": 2}):
        try:
            make_config("tiny", **bad)
            raise AssertionError(bad)
        except AssertionError as e:
            assert e.args != (bad,), bad


def test_option_param_and_flop_counts():
    from v7.config import decode_matmul_params, attn_flops
    base = param_counts(make_config("C"))
    for name, over in OPTIONS + [("relu2_3072", {"mlp_hidden": 3072}), ("swiglu_2048", {"mlp": "swiglu", "mlp_hidden": 2048})]:
        for s in ("C", "tiny4"):
            c = make_config(s, **over)
            with torch.device("meta"):
                m = GPTv7(c)
            n, pc = m.num_scaling_params(), param_counts(c)
            assert n["total"] == pc["total"] and n["mtp"] == pc["mtp"] and n["serving_total"] == pc["serving_total"], \
                (name, s, n, pc)
            assert n["transformer_matrices"] == pc["transformer_matrices"], (name, s)
            assert m.num_matmul_params() == decode_matmul_params(c), (name, s)
            assert m.estimate_flops() == flops_per_token(c), (name, s, m.estimate_flops(), flops_per_token(c))
    C = lambda **o: param_counts(make_config("C", **o))                                     # noqa: E731
    assert C(mlp="swiglu")["total"] == base["total"], "swiglu at d576 is param-matched (hidden 1536)"
    assert C(attn_gate="headwise")["total"] - base["total"] == 16 * 576 * 9
    assert C(attn_gate="elementwise")["total"] - base["total"] == 16 * 576 * 576
    m1 = C(mtp_depth=1)
    assert m1["serving_total"] == base["total"] and m1["mtp"] == 2 * 576 * 576 + 2 * 576 * 576 + 2 * 576 * 192 + 8 * 576 * 576
    for o in ({"rope_frac": 0.5}, {"nope_every": 4}, {"doc_mask": True}, {"rope_base": 1e6}):
        assert C(**o) == base
    # local / global: S layers count their window only
    c = make_config("C", sequence_len=4096, window_pattern="SSSL", short_window=1024)
    assert attn_flops(c, 4096) == 12 * 9 * 64 * (4 * 4096 + 12 * 1024)
    assert flops_per_token(make_config("C"), 4096) == 6 * (base["transformer_matrices"] + base["lm_head"] + 24) + \
        12 * 9 * 64 * 4096 * 16, "a full-attention config counts seq at any length"


def test_options_forward_backward_and_slot_mask():
    for name, over in OPTIONS:
        m = tiny("tiny4", seed=11, **over)
        m.train()
        g = torch.Generator().manual_seed(12)
        x = valid_ids(m, 2 * 40, g).view(2, 40)
        y = valid_ids(m, 2 * 40, g).view(2, 40)
        x[1, 17] = m.config.bos                      # a second document in row 1
        y[0, :3] = -1
        loss = m(x, y)
        assert torch.isfinite(loss), name
        loss.backward()
        for n, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (name, n)
        masked = ~m.slot_mask
        assert m.transformer.wte.weight.grad[masked].abs().sum() == 0, name
        opt = m.setup_optimizer()          # asserts every parameter (gates, MTP) is in exactly one group
        if name == "all" and not os.environ.get("V7_SKIP_OPT_STEP"):
            torch._dynamo.reset()          # the fused Muon step compiles once per matrix shape (limit 8)
            opt.step()
        m.eval()
        with torch.no_grad():
            lg = m(x)
        assert torch.isinf(lg[..., masked]).all() and torch.isfinite(lg[..., m.slot_mask]).all(), name


def _check_decode(m, tag):
    m.eval()
    c = m.config
    g = torch.Generator().manual_seed(6)
    prompts = [valid_ids(m, n, g).tolist() for n in (9, 23, 15)]
    steps = 6
    B, hd = len(prompts), c.n_embd // c.n_head
    T = max(map(len, prompts)) + steps + 2
    K = torch.zeros(c.n_layer, B, T, c.n_kv_head, hd)
    V = torch.zeros_like(K)
    prev = torch.zeros(B, 1, c.n_embd)
    seqs = [list(p) for p in prompts]
    with torch.no_grad():
        for b, p in enumerate(prompts):
            kv, lg = _prefill(m, p)
            K[:, b, :len(p)] = kv.k_cache[:, 0, :len(p)]
            V[:, b, :len(p)] = kv.v_cache[:, 0, :len(p)]
            prev[b] = kv.prev_embedding[0]
            full = m(torch.tensor([p]))[:, -1, :]
            assert torch.allclose(lg, full, atol=1e-4), (tag, "KV-cache prefill != full forward")
        for _ in range(steps):
            nxt = valid_ids(m, B, g)
            for b in range(B):
                seqs[b].append(int(nxt[b]))
            pos = torch.tensor([len(s) - 1 for s in seqs])
            lg, prev = m.decode_step(nxt.view(B, 1), K, V, pos, prev)
            for b in range(B):
                full = m(torch.tensor([seqs[b]]))[0, -1, :]
                ok = m.slot_mask
                assert torch.allclose(lg[b, ok], full[ok], atol=1e-4), (tag, b)
                assert torch.isinf(lg[b, ~ok]).all()
        ids = seqs[1]
        start = 12
        kv, _ = _prefill(m, ids[:start])
        K1 = torch.zeros(c.n_layer, 1, len(ids) + 1, c.n_kv_head, hd)
        V1 = torch.zeros_like(K1)
        K1[:, :, :start] = kv.k_cache[:, :, :start]
        V1[:, :, :start] = kv.v_cache[:, :, :start]
        lg, _ = m.prefill_from(ids, start, K1, V1, kv.prev_embedding)
        full = m(torch.tensor([ids]))[:, -1, :]
        assert torch.allclose(lg[:, m.slot_mask], full[:, m.slot_mask], atol=1e-4), (tag, "prefill_from")


def test_options_decode_step_and_prefill_from_equal_full_forward():
    for name, over in OPTIONS:
        _check_decode(tiny("tiny4", seed=4, **over), name)


def test_local_window_really_limits_attention():
    # all layers short (the last is always full): a token beyond every S window changes only through the last layer
    m = tiny("tiny4", seed=13, window_pattern="S", short_window=4)
    assert [w for w, _ in m.window_sizes] == [4, 4, 4, 128]
    m.eval()
    g = torch.Generator().manual_seed(14)
    x = valid_ids(m, 30, g).view(1, 30)
    x2 = x.clone()
    x2[0, 2] = int(valid_ids(m, 1, g))
    with torch.no_grad():
        h = []
        for ids in (x, x2):         # hidden after layer 3 (the S layers only) at the last position
            m.transformer.h[3].register_forward_hook(lambda mod, i, o: h.append(i[0][0, -1].clone()))
            m(ids)
            m.transformer.h[3]._forward_hooks.clear()
    assert torch.allclose(h[0], h[1]), "a token 27 back leaked through 3 layers of window 4"


def test_doc_mask_gives_each_document_its_own_logits():
    m = tiny("tiny4", seed=15, doc_mask=True, attn_gate="headwise", nope_every=2)
    m.eval()
    bos = m.config.bos
    assert bos == tokenizer().get_bos_token_id()
    g = torch.Generator().manual_seed(16)
    d1 = [bos] + valid_ids(m, 20, g).tolist()
    d2 = [bos] + valid_ids(m, 14, g).tolist()
    d1 = [t if t != bos or i == 0 else 0 for i, t in enumerate(d1)]
    d2 = [t if t != bos or i == 0 else 0 for i, t in enumerate(d2)]
    with torch.no_grad():
        packed = m(torch.tensor([d1 + d2]))[0, len(d1):]
        alone = m(torch.tensor([d2]))[0]
        first = m(torch.tensor([d1]))[0]
        packed1 = m(torch.tensor([d1 + d2]))[0, :len(d1)]
    ok = m.slot_mask
    assert torch.allclose(packed[:, ok], alone[:, ok], atol=1e-4), "document 2 saw document 1"
    assert torch.allclose(packed1[:, ok], first[:, ok], atol=1e-5)
    m.config.doc_mask = False
    with torch.no_grad():
        leaky = m(torch.tensor([d1 + d2]))[0, len(d1):]
    assert not torch.allclose(leaky[:, ok], alone[:, ok], atol=1e-4), "without doc_mask the documents mix"


def test_attention_gate_starts_as_the_ungated_model():
    torch.manual_seed(0)
    base = build(make_config("tiny4", registry(), sequence_len=128), "cpu")
    for mode in ("headwise", "elementwise"):
        torch.manual_seed(0)
        m = build(make_config("tiny4", registry(), sequence_len=128, attn_gate=mode), "cpu")
        missing, unexpected = m.load_state_dict(base.state_dict(), strict=False)
        assert all(".attn.c_gate." in k for k in missing) and not unexpected and len(missing) == 4
        with torch.no_grad():
            base.smear_lambda.fill_(0.3), m.smear_lambda.fill_(0.3)
            for (n, p), (_, q) in zip(base.named_parameters(), [(n, q) for n, q in m.named_parameters()
                                                                  if ".c_gate." not in n]):
                if p.dim() == 2 and "wte" not in n and "ve_" not in n:
                    q.copy_(p.add_(0.05 * torch.randn_like(p)))
        x = valid_ids(m, 24, torch.Generator().manual_seed(1)).view(1, 24)
        with torch.no_grad():
            assert torch.allclose(base(x), m(x), atol=1e-5), mode


def test_mtp_is_training_only_and_saves_and_loads():
    from v7.load import load_any
    m = tiny("tiny4", seed=17, mtp_depth=1, mlp="swiglu")
    g = torch.Generator().manual_seed(18)
    x = valid_ids(m, 64, g).view(2, 32)
    y = valid_ids(m, 64, g).view(2, 32)
    m.train()
    with torch.no_grad():
        total = m(x, y)
        mtp = m.last_mtp_loss
        m.eval()
        ce = m(x, y)
        lse = torch.logsumexp(m(x), -1)
        lg = m(x)
    assert torch.isfinite(mtp) and mtp > 0
    assert torch.allclose(total, ce + m.config.z_loss * (lse * lse).mean() + m.config.mtp_lambda * mtp, atol=1e-5)
    with tempfile.TemporaryDirectory() as root:
        _, ck = _pack(root, m)
        m2, _, meta = load_any(ck, "cpu")                  # serving: the MTP module is dropped at load
        assert meta["v7_config"]["mtp_depth"] == 1 and meta["v7_config"]["mlp"] == "swiglu"
        assert not hasattr(m2, "mtp") and m2.config.mtp_depth == 0 and not m2.training
        with torch.no_grad():
            assert torch.equal(m2(x), lg)
        m3, _, _ = load_any(ck, "cpu", phase="train")     # training (SFT, resume): kept
        assert hasattr(m3, "mtp") and m3.config == m.config and m3.training
    n0 = m.num_scaling_params()
    m.drop_mtp()
    assert not hasattr(m, "mtp") and m.config.mtp_depth == 0
    assert m.num_scaling_params()["total"] == n0["serving_total"]
    with torch.no_grad():
        assert torch.equal(m(x), lg), "dropping MTP does not change serving logits"


def test_rope_frac_tables():
    m = tiny("tiny", rope_frac=0.25)
    hd = m.config.head_dim
    n = int(round(0.25 * hd / 2))
    assert torch.all(m.cos[..., n:] == 1) and torch.all(m.sin[..., n:] == 0)
    assert not torch.all(m.cos[..., :n] == 1)
    m0 = tiny("tiny")
    assert torch.equal(m0.cos[..., :n], m.cos[..., :n])
    m1 = tiny("tiny", rope_base=1e6)
    assert not torch.equal(m1.cos, m0.cos)


# ------------------------------------------------------------------------------------------------- runner
def test_recipe_round_trip_and_serving_params():
    """The chosen recipe builds, keeps C's serving size (SwiGLU is param-matched, MTP is training only)."""
    from v7.config import RECIPE
    base = param_counts(make_config("C"))
    rec = make_config("C", **RECIPE)
    pc = param_counts(rec)
    assert rec.mlp == "swiglu" and rec.nope_every == 4 and rec.mtp_depth == 1
    assert pc["mtp"] > 0 and abs(pc["serving_total"] - base["serving_total"]) / base["serving_total"] < 0.01
    assert sum(not rec.rope_layer(i) for i in range(rec.n_layer)) == rec.n_layer // 4


if __name__ == "__main__":
    import time
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f"ok   {name} ({time.time() - t0:.1f}s)")
            except Exception as e:                       # noqa: BLE001
                import traceback
                traceback.print_exc()
                print(f"FAIL {name}: {e!r}")
                fails += 1
    print(f"{'FAILED' if fails else 'OK'}: {fails} failed")
    sys.exit(1 if fails else 0)
