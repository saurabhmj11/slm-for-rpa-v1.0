"""CPU tests of the v7 integration (DESIGN_V7.md section 8): the nanochat script patches, SFT following the base
checkpoint's arch, the registry refusal, slot dropout, the token-mask catalog lock, the batched-decode dispatch, the
catalog cards and /health. The v6 path is checked to stay exactly as it was.

    NANOCHAT_DIR=<pinned nanochat> python training/v7/test_v7_integration.py
    (or python -m pytest -q training/v7/test_v7_integration.py)

Uses the fixtures of test_v7.py (V7_TOKENIZER: the real v6 tokenizer folder; else a small BPE trained here).
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
REPO = os.path.dirname(TRAINING)
for p in (HERE, TRAINING, os.path.join(TRAINING, "pretrain"), os.path.join(REPO, "assistant"),
          os.path.join(REPO, "serving")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch                                                    # noqa: E402

import test_v7 as T7                                            # noqa: E402  (fixtures; NANOCHAT_DIR on sys.path)
from v7 import patch_nanochat as PN                             # noqa: E402
from v7 import pretrain_v7 as PV                                # noqa: E402
from v7 import registry as R                                    # noqa: E402
from v7.config import RECIPE                                    # noqa: E402
from v7.load import save_checkpoint                             # noqa: E402

NANO = next((p for p in sys.path if os.path.isfile(os.path.join(p, "scripts", "base_train.py"))), None)


def pinned(rel):
    """A nanochat script of the pinned commit (git show when the checkout is a clone, else the file)."""
    r = subprocess.run(["git", "-C", NANO, "show", f"92d63d4:{rel}"], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout:
        return r.stdout
    return open(os.path.join(NANO, rel), encoding="utf-8").read()


# ------------------------------------------------------------------------------------------------- script patches
def test_base_train_patch_applies_and_v6_is_untouched():
    import base_setup as B
    src = pinned("scripts/base_train.py")
    v6 = B.patch_base_train(src)
    cfg = PN.run_config("C", R.load(T7.REGISTRY), 2048)
    v7 = PN.patch_base_train_v7(v6, cfg)
    compile(v7, "base_train_ooa_v7.py", "exec")
    assert "_v7" not in v6 and "GPTv7" not in v6, "the v6 script must not change"
    for want in ("_v7.run_tokenizer(get_base_dir())", "_v7.build_meta(_V7_CONFIG", "_v7.clip(orig_model)",
                 "**_v7.meta_fields(orig_model", "_v7.check_resume(meta_data, model)", "model_config.gpt_kwargs()"):
        assert want in v7, want
    assert v7.count("_v7.clip(orig_model)") == 2                   # the float16 branch and the plain one
    assert "'mlp': 'swiglu'" in v7 and "'nope_every': 4" in v7 and "'mtp_depth': 1" in v7
    try:
        PN.patch_base_train_v7(src.replace(PN.BT_BUILD, ""), cfg)
        raise AssertionError("a missing anchor must stop the patch")
    except SystemExit:
        pass


def test_chat_sft_patch_follows_the_arch():
    import sft_setup as T
    src = pinned("scripts/chat_sft.py")
    v6 = T.patch_chat_sft(src, "/d", {"a_train.jsonl": 1.0}, fixes=T.FIXES)
    v6b = T.patch_chat_sft(src, "/d", {"a_train.jsonl": 1.0}, fixes=T.FIXES, arch="ooa-v6")
    assert v6 == v6b and "_v7" not in v6, "a v6 start checkpoint gets exactly the patch it got before"
    v7 = T.patch_chat_sft(src, "/d", {"a_train.jsonl": 1.0}, fixes=T.FIXES, arch=T.ARCH_V7, seed=5)
    compile(v7, "chat_sft_ooa.py", "exec")
    for want in ("from v7.load import load_model_any as load_model", "_v7.require_v7(meta, tokenizer)",
                 "tokenizer.token_bytes(get_token_bytes(device=device))", "_v7_slots.remap(ids)",
                 "_v7.SlotDropout(orig_model, tokenizer, '/d/catalog.jsonl', rate=0.03, seed=5)",
                 "_v7_slots.restore()", "**_v7.meta_fields(orig_model", "(t.weight for t in orig_model.ve_tables())"):
        assert want in v7, want
    assert "orig_model.value_embeds" not in v7
    assert v7.index("_v7_slots.restore()") < v7.index("save_checkpoint(\n", v7.index("_v7_slots.restore()"))
    try:
        T.patch_chat_sft(src, "/d", {"a_train.jsonl": 1.0}, fixes=(), arch=T.ARCH_V7)
        raise AssertionError("a v7 run without the clipping fix must be refused")
    except AssertionError as ex:
        assert "FIXES" in str(ex)
    import sft_chunks as SC                                          # the chunk script the PC / Colab write
    with tempfile.TemporaryDirectory() as t:
        nano = os.path.join(t, "nanochat")
        os.makedirs(os.path.join(nano, "scripts"))
        os.makedirs(os.path.join(nano, "tasks"))
        with open(os.path.join(nano, "scripts", "chat_sft.py"), "w", encoding="utf-8") as f:
            f.write(src)
        out = SC.write_script(nano, t, {"a_train.jsonl": 1.0}, 0, 1, True, TRAINING, T.FIXES, arch=T.ARCH_V7)
        s = open(out, encoding="utf-8").read()
        compile(s, "chat_sft_ooa.py", "exec")
        assert "_v7_slots.remap" in s and "OOA_DATA_START" in s and "_ooa_fetched" in s


def test_v7_opts_and_recipe():
    reg = R.load(T7.REGISTRY)
    assert PN.parse_opts("") == {} and PN.parse_opts("{}") == {}
    c = PN.run_config("C", reg, 2048)
    assert {k: getattr(c, k) for k in RECIPE} == RECIPE and c.registry_sha256 == reg["sha256"]
    c0 = PN.run_config("C", reg, 2048, PN.parse_opts('{"mtp_depth": 0, "nope_every": 0}'))
    assert c0.mtp_depth == 0 and c0.nope_every == 0 and c0.mlp == "swiglu"
    for bad in ('{"depth": 3}', "[1]", "not json"):
        try:
            PN.parse_opts(bad)
            raise AssertionError(bad)
        except SystemExit:
            pass
    it, tokens = PV.horizon(c, 262144)
    assert it == 5460 and abs(tokens / 71_565_658 - 20) < 0.01, (it, tokens)   # 20 tokens per serving parameter


# ------------------------------------------------------------------------------------------------- registry refusal
def test_sft_refuses_a_registry_mismatch():
    import sft_setup as T
    reg = T7.registry()
    meta = {"arch": "ooa-v7", "registry": {"version": reg["version"], "sha256": reg["sha256"]}}
    assert T.v7_problem({"model_config": {}}, "/nowhere") is None, "v6 checkpoints are never checked"
    assert T.base_arch(meta) == "ooa-v7" and T.base_arch({}) == "ooa-v6"
    with tempfile.TemporaryDirectory() as t:
        tok, ck = os.path.join(t, "tokenizer"), os.path.join(t, "ck")
        os.makedirs(tok)
        os.makedirs(ck)
        why = T.v7_problem(meta, tok, ck)
        assert why and "v6 tokenizer folder" in why, why
        R.save(reg, os.path.join(tok, R.FILE_NAME))
        assert T.v7_problem(meta, tok, ck) is None
        other, _ = R.assign(reg, ["zz.extra/new_action"])
        R.save(other, os.path.join(ck, R.FILE_NAME))
        why = T.v7_problem(meta, tok, ck)
        assert why and "next to the weights" in why and "refused" in why, why
        R.save(reg, os.path.join(ck, R.FILE_NAME))
        R.save(other, os.path.join(tok, R.FILE_NAME))
        why = T.v7_problem(meta, tok, ck)
        assert why and "tokenizer folder" in why, why
        edited = dict(reg, retired=["core/set"])               # content changed, sha not recomputed
        R.save(edited, os.path.join(tok, R.FILE_NAME))
        assert "own sha256" in T.v7_problem(meta, tok, ck)


# ------------------------------------------------------------------------------------------------- runtime helpers
def test_meta_fields_and_mtp_dropped_for_serving():
    from v7.load import load_any
    m = T7.tiny("tiny4", seed=3, **RECIPE)
    tok = T7.tokenizer()
    with tempfile.TemporaryDirectory() as t:
        ck = os.path.join(t, "ck")
        f = PN.meta_fields(m, tok, ck)
        assert f["arch"] == "ooa-v7" and f["registry"]["sha256"] == tok.registry["sha256"] and f["mtp"]
        assert os.path.isfile(os.path.join(ck, R.FILE_NAME))
        assert f["v7_config"]["mtp_depth"] == 1 and f["v7_config"]["mlp"] == "swiglu"
        tdir = os.path.join(t, "tokenizer")
        os.makedirs(tdir)
        for n in ("tokenizer.pkl", "token_bytes.pt"):
            with open(os.path.join(T7.base_tokenizer_dir(), n), "rb") as a, open(os.path.join(tdir, n), "wb") as b:
                b.write(a.read())
        R.save(tok.registry, os.path.join(tdir, R.FILE_NAME))
        save_checkpoint(ck, 7, m, tok.registry)
        m2, tok2, meta = load_any(ck, "cpu", tokenizer_dir=tdir)
        assert not hasattr(m2, "mtp") and meta["v7_config"]["mtp_depth"] == 1
        PN.check_resume(meta, m)                               # same config: fine
        m3 = T7.tiny("tiny4", seed=3, **dict(RECIPE, nope_every=0))
        try:
            PN.check_resume(meta, m3)
            raise AssertionError("a resume with another config must stop")
        except SystemExit:
            pass
        try:
            PN.require_v7({"model_config": {}}, tok2)
            raise AssertionError("a v6 checkpoint in the v7 SFT script must stop")
        except SystemExit:
            pass


def test_slot_dropout_remaps_one_action_and_restores():
    m = T7.tiny("tiny4", seed=4, **RECIPE)
    tok = T7.tokenizer()
    a, b = sorted(tok.actions)[:2]
    ta, tb = tok.actions[a], tok.actions[b]
    ids = [1, 2, ta, 3, tb, ta, 4]
    sd = PN.SlotDropout(m, tok, T7.CATALOG, rate=1.0, seed=2)
    wte = m.transformer.wte.weight
    before = wte.detach().clone()
    out = sd.remap(ids)
    s = next(x for x in out if x not in ids)
    assert s >= m.config.action_start + m.config.n_actions and s < m.config.vocab_size, "a free slot"
    picked = ta if out[2] == s else tb
    assert [x for x in out if x == s] == [s] * ids.count(picked), "every occurrence of that one action"
    assert all((x == s) == (y == picked) for x, y in zip(out, ids))
    assert bool(m.slot_mask[s]) and not torch.equal(wte[s], before[s])
    assert torch.equal(wte[picked], before[picked]), "the action's own row is untouched"
    from v7.extend_model import trained_action_norm
    assert abs(float(wte[s].detach().norm()) - trained_action_norm(wte, tok.registry)) < 1e-3
    with torch.no_grad():                                     # the remapped row trains like any target
        x = torch.tensor([out[:-1]])
        y = torch.tensor([out[1:]])
        m.train()
        assert torch.isfinite(m(x, y))
    sd.restore()
    assert not bool(m.slot_mask[s]) and torch.equal(wte[s], before[s]) and torch.equal(wte, before)
    none = PN.SlotDropout(m, tok, None, rate=0.0)
    assert none.remap(ids) == ids


# ------------------------------------------------------------------------------------------------- serving
def test_token_lock_only_offers_allowed_action_tokens():
    import constrained as C
    tok = T7.tokenizer()
    entries = T7.catalog_entries()[:40]
    strings = C.token_strings(tok, tok.get_vocab_size())
    lock = C.name_lock(entries, strings, tok, lock_keys=True)
    assert isinstance(lock, C.TokenLock)
    want = sorted(tok.actions[e["id"]] for e in entries if e["id"] in tok.actions)
    assert lock.action_ids == want
    slot = ("action", None, (), "")
    assert lock.allowed(slot, range(tok.get_vocab_size())) == want
    assert lock.allowed(slot, [5, 6, want[0]]) == [want[0]]
    done = lock.allowed(("action", None, (), entries[0]["id"]), range(tok.get_vocab_size()))
    assert done and all(strings[t].startswith('"') for t in done), "after the action token only closers"
    retired = dict(tok.registry)
    retired, _ = R.retire(retired, [entries[0]["id"]])
    from v7.tokenizer import V7Tokenizer
    tok_r = V7Tokenizer(tok.base_enc, retired)
    lock_r = C.name_lock(entries, strings, tok_r)
    assert tok.actions[entries[0]["id"]] not in lock_r.action_ids, "retired actions are masked"
    v6 = C.name_lock(entries, strings, _V6Tok())
    assert type(v6) is C.NameConstraint
    # the tracker sees the '{"action":"' structure token as the action slot
    tr = C.JsonTracker()
    tr.feed('{"steps":[' + tok.decode([tok.struct['{"action":"']]))
    assert tr.name_slot() == ("action", None, (), "")
    tr.feed(entries[0]["id"])
    assert tr.name_slot() == ("action", None, (), entries[0]["id"])
    assert tok.struct['","args":{'] in lock.allowed(tr.name_slot(), range(tok.get_vocab_size()))


def test_token_lock_closes_the_action_string_after_the_action_token():
    """Regression: once the action token is written, the lock must not let a BPE piece lengthen the id into one
    that is not in the catalog ('ooa.csv/read' + '_x'); only the '","args":{' structure token or a closing quote
    followed by JSON punctuation may come next, as under the v6 character lock."""
    import constrained as C
    tok = T7.tokenizer()
    entries = T7.catalog_entries()[:40]
    strings = C.token_strings(tok, tok.get_vocab_size())
    lock = C.name_lock(entries, strings, tok)
    aid = next(e["id"] for e in entries if e["id"] in tok.actions)
    tr = C.JsonTracker()
    tr.feed('{"steps":[' + tok.decode([tok.struct['{"action":"']]) + tok.decode([tok.actions[aid]]))
    slot = tr.name_slot()
    assert slot == ("action", None, (), aid)
    allowed = lock.allowed(slot, range(tok.get_vocab_size()))
    assert allowed, "the slot stays constrained"
    assert tok.struct['","args":{'] in allowed
    assert tok.encode('"')[0] in allowed
    for t in allowed:
        s = strings[t]
        assert s.startswith('"'), (t, s)
    # no piece that continues the id is allowed, and none is even if it is the model's top choice
    pieces = [t for t in range(tok.get_vocab_size()) if strings[t] and strings[t][0] not in '"\\' and
              '"' not in strings[t]]
    assert pieces and not set(pieces) & set(allowed)
    x = tok.encode("_x")
    assert lock.allowed(slot, x) == [], "'_x' after the action token is refused"
    # every allowed next token closes the string with the id complete: the step's action value is the catalog id
    for t in allowed:
        written = '{"action":"' + aid + strings[t]
        assert written.split('"action":"', 1)[1].split('"', 1)[0] == aid, (t, strings[t])
    # other text in the slot (not a complete allowed id) falls back to the character lock over the allowed ids
    head = aid[:3]
    part = lock.allowed(("action", None, (), head), range(tok.get_vocab_size()))
    assert part is not None
    for t in part:
        s = strings[t]
        q = s.find('"')
        cand = head + (s if q < 0 else s[:q])
        assert any(n.startswith(cand) for n in lock._allowed_names), (t, s)
    nothing = lock.allowed(("action", None, (), "The"), range(tok.get_vocab_size()))
    assert nothing == [], "no allowed id starts with free text"
    # the v6 character lock is unchanged: it refuses the same continuation
    v6 = C.NameConstraint(entries, strings)
    assert v6.allowed(("action", None, (), aid), x) == []


class _V6Tok:
    """A tokenizer without a registry (v6)."""


def test_batched_decode_dispatches_to_gptv7():
    import constrained as C
    m = T7.tiny("tiny4", seed=6, **RECIPE)
    m.drop_mtp()
    m.eval()
    tok = T7.tokenizer()
    prompts = [[tok.get_bos_token_id()] + tok.encode("read a csv file core/set"), [tok.get_bos_token_id()] + tok.encode("hello")]
    rows = [C.BatchRow(p, 6, temperature=0.0, seed=1) for p in prompts]
    with torch.no_grad():
        C.generate_batch(m, rows, set(), lambda t: tok.decode([t]))
        for r, p in zip(rows, prompts):                       # greedy: each row equals its own full-forward decode
            ids = list(p)
            for t in r.out:
                lg = m(torch.tensor([ids]))[0, -1]
                assert int(lg.argmax()) == t
                ids.append(t)
            assert all(bool(m.slot_mask[t]) for t in r.out), "never an unassigned slot"


def test_health_shows_the_architecture():
    from model_backend import arch_info
    import ooa_server as S
    assert arch_info({"model_config": {}}) == {"arch": "ooa-v6"}
    m = T7.tiny("tiny4", **RECIPE)
    meta = {"arch": "ooa-v7", "v7_config": m.config.to_meta(),
            "registry": {"version": 3, "sha256": "ab" * 32, "catalog_sha256": "cd" * 32}}
    info = arch_info(meta)
    assert info["arch"] == "ooa-v7" and info["shape"] == "tiny4" and info["registry_version"] == 3
    assert info["catalog_sha256"] == "cd" * 32 and info["options"]["mlp"] == "swiglu"
    assert info["options"]["nope_every"] == 4 and info["options"]["mtp_depth"] == 1

    class L:
        pass
    loc = L()
    loc.info = dict(info, device="cpu", params_M=1.0, version="x")
    h = S.model_health(loc)
    assert h["arch"] == "ooa-v7" and h["registry_version"] == 3 and "device" not in h
    assert S.model_health(None) == {}


# ------------------------------------------------------------------------------------------------- catalog cards
def test_catalog_cards_use_the_action_and_structure_tokens():
    tok = T7.tokenizer()
    e = next(x for x in T7.catalog_entries() if x.get("inputs") and x.get("outputs"))
    card = PV.catalog_card(e)
    ids = tok.encode(card)
    assert ids.count(tok.actions[e["id"]]) == 2, "the id in the title and in the step, one token each"
    for s in ('{"action":"', '","args":{', '"out":{'):
        assert tok.struct[s] in ids, s
    assert tok.decode(ids) == card
    reg = tok.registry
    cards, n = PV.catalog_cards(T7.CATALOG, reg, repeats=2)
    assert n == len(set(reg["actions"]) & {x["id"] for x in T7.catalog_entries()}) and len(cards) == 2 * n
    assert cards[:n] != cards[n:] and sorted(cards[:n]) == sorted(cards[n:]), "each repeat in its own order"
    out = PV._spread(["t%d" % i for i in range(10)], ["c0", "c1", "c2"])
    assert len(out) == 13 and [x for x in out if x.startswith("t")] == ["t%d" % i for i in range(10)]
    assert out[0].startswith("t") and out[-1].startswith("t"), "cards spread inside, not lumped at an end"


def test_card_data_and_tokenizer_install():
    import pyarrow as pa
    import pyarrow.parquet as pq
    tok = T7.tokenizer()
    with tempfile.TemporaryDirectory() as t:
        src, dst = os.path.join(t, "v6"), os.path.join(t, "v7")
        os.makedirs(src)
        shards = []
        for i in range(2):
            f = f"shard_{i:05d}.parquet"
            pq.write_table(pa.table({"text": [f"doc {i}-{j}" for j in range(50)]}), os.path.join(src, f))
            shards.append({"file": f})
        pq.write_table(pa.table({"text": ["val doc"]}), os.path.join(src, "shard_99999.parquet"))
        with open(os.path.join(src, "manifest.json"), "w") as f:
            json.dump({"shards": shards, "val": {"file": "shard_99999.parquet"}}, f)
        rec = PV.build_card_data(src, dst, T7.CATALOG, tok.registry, repeats=1, log=lambda *_: None)
        got = [pq.read_table(os.path.join(dst, s["file"])).column("text").to_pylist() for s in shards]
        assert sum(len(g) for g in got) == 100 + rec["cards"]
        assert [x for g in got for x in g if x.startswith("doc ")] == [f"doc {i}-{j}" for i in range(2) for j in range(50)]
        assert pq.read_table(os.path.join(dst, "shard_99999.parquet")).column("text").to_pylist() == ["val doc"]
        assert pq.read_table(os.path.join(src, "shard_00000.parquet")).num_rows == 50, "the v6 shards are untouched"
        again = PV.build_card_data(src, dst, T7.CATALOG, tok.registry, repeats=1, log=lambda *_: None)
        assert again["sig"] == rec["sig"]
        tdir = os.path.join(t, "tok7")
        reg_path = os.path.join(t, "reg.json")
        R.save(tok.registry, reg_path)
        reg = PV.install_tokenizer(T7.base_tokenizer_dir(), tdir, reg_path, log=lambda *_: None)
        assert reg["base_tokenizer_sha256"] == R.file_sha256(os.path.join(T7.base_tokenizer_dir(), "tokenizer.pkl"))
        assert reg["sha256"] == tok.registry["sha256"], "the stamp is not part of the registry's identity"
        assert open(os.path.join(tdir, "tokenizer.pkl"), "rb").read() == \
            open(os.path.join(T7.base_tokenizer_dir(), "tokenizer.pkl"), "rb").read()


def test_model_backend_without_training_folder_uses_nanochat_loader():
    """The Colab cells write model_backend.py on its own (no training/v7 next to it): it must still load v6 models with
    nanochat's own load_model; in the repository it uses load_model_any."""
    import importlib.util
    import shutil
    from nanochat.checkpoint_manager import load_model
    from v7.load import load_model_any
    src = os.path.join(REPO, "assistant", "model_backend.py")
    with tempfile.TemporaryDirectory() as t:
        os.makedirs(os.path.join(t, "ooa"))
        shutil.copy(src, os.path.join(t, "ooa", "model_backend.py"))
        saved = {k: sys.modules.pop(k) for k in [k for k in sys.modules if k == "v7" or k.startswith("v7.")]}
        old_path = list(sys.path)
        sys.path[:] = [p for p in sys.path if os.path.abspath(p) != TRAINING]
        try:
            spec = importlib.util.spec_from_file_location("mb_alone", os.path.join(t, "ooa", "model_backend.py"))
            mb = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mb)
            assert mb._model_loader() is load_model
        finally:
            sys.path[:] = old_path
            sys.modules.update(saved)
    import model_backend
    assert model_backend._model_loader() is load_model_any

# ------------------------------------------------------------------------------------------------- GPU confirm kit
def _run(name, e1, e2, js=0.98):
    return {"name": name, "metrics": {"E1_act_acc_flow": e1, "E2_act_acc_flow": e2, "E1_json_acc": js}}


def test_gpu_confirm_verdict_follows_section_12():
    from v7 import gpu_confirm as G
    lines, final = G.verdict({"baseline": _run("b", .60, .58), "recipe": _run("r", .63, .61)})
    assert lines[0].startswith("ADOPT RECIPE") and final == RECIPE, lines
    lines, final = G.verdict({"baseline": _run("b", .60, .58), "recipe": _run("r", .605, .585)})
    assert lines[0].startswith("DROP RECIPE") and final is None, lines
    assert any("--arms baseline,recipe,no_swiglu" in x for x in lines), lines
    # a JSON regression blocks adoption even with a flow gain
    lines, _ = G.verdict({"baseline": _run("b", .60, .58), "recipe": _run("r", .63, .61, js=.97)})
    assert lines[0].startswith("DROP RECIPE") and "JSON" in lines[0], lines
    # drop-one arms: an option whose removal does not hurt is dropped
    res = {"baseline": _run("b", .60, .58), "recipe": _run("r", .62, .60), "no_swiglu": _run("x", .63, .61),
           "no_nope": _run("y", .60, .58), "no_mtp": _run("z", .61, .59)}
    lines, final = G.verdict(res)
    assert any(x.startswith("DROP SwiGLU") for x in lines) and any(x.startswith("KEEP NoPE") for x in lines), lines
    assert final == {"nope_every": 4, "mtp_depth": 1}, final
    assert G.verdict({"baseline": _run("b", .6, .6)})[1] is None
    arms = G.arm_opts()
    assert arms["baseline"] == {} and arms["recipe"] == RECIPE and "mlp" not in arms["no_swiglu"]


def test_gpu_confirm_runs_both_arms_end_to_end_on_cpu():
    """The whole kit at a tiny shape on the CPU: prep, both arms, the report, and a rerun that keeps the arms."""
    import contextlib
    import io
    import pyarrow as pa
    import pyarrow.parquet as pq
    from v7 import gpu_confirm as G
    ents = T7.catalog_entries()
    with tempfile.TemporaryDirectory() as t:
        rows = os.path.join(t, "rows_train.jsonl")
        with open(rows, "w", encoding="utf-8") as f:
            for i in range(24):
                a = f"Plan:\n1. use {ents[i]['id']}\nFlow:\n" + T7.sample_flow(ents, i)
                f.write(json.dumps({"messages": [{"role": "user", "content": f"do task {i}"},
                                                 {"role": "assistant", "content": a}]}) + "\n")
            f.write(json.dumps({"messages": [{"role": "user", "content": "hi"},
                                             {"role": "assistant", "content": "Which file?"}]}) + "\n")
        text = os.path.join(t, "shard_00000.parquet")
        pq.write_table(pa.table({"text": ["Plain words and numbers 123. " * 20] * 30}), text)
        reg = os.path.join(t, "action_tokens.json")
        R.save(T7.registry(), reg)
        args = ["run", "--shape", "tiny", "--seq", "128", "--tokens", "512", "--batch", "2", "--micro", "1",
                "--n-eval", "4", "--n-gen", "2", "--gen-batch", "1", "--max-new", "8", "--n-text", "20",
                "--device", "cpu", "--threads", "2", "--work", os.path.join(t, "w"), "--rows", rows, "--text", text,
                "--tokenizer", T7.base_tokenizer_dir(), "--registry", reg, "--nanochat", NANO]
        with contextlib.redirect_stdout(io.StringIO()):
            G.main(args)
        rep = json.load(open(os.path.join(t, "w", "report.json")))
        assert set(rep["arms"]) == {"baseline", "recipe"}, rep["arms"].keys()
        assert rep["arms"]["recipe"]["opts"] == {"shape": "tiny", **RECIPE}
        assert rep["verdict"][0].split()[0] in ("ADOPT", "DROP"), rep["verdict"]
        for k in ("E1_act_acc_flow", "E2_act_acc_flow", "E1_asst_loss", "E1_json_acc", "E2_gen_json"):
            assert k in rep["arms"]["baseline"]["metrics"], k
        d = torch.load(os.path.join(t, "w", "data.pt"), weights_only=False)
        assert d["stats"]["eval_convs"] == 4 and all("Flow:" not in it["flow"] for it in d["eval"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            G.main(args)
        assert out.getvalue().count("done before (same budget), kept") == 2, out.getvalue()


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
