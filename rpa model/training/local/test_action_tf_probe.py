"""action_tf_probe (T1): targets sit on the action ids and $var$ references of the flow part only, halves by step,
positions map to the right tokens of a chat_sft-style render, accuracy and misses are counted right, the batching
fits its token budget, run folders / DIR@STEP expand, and --history pairs scores and bpb with T1. The model itself
(torch) is a stand-in here: a stub tokenizer and stub predictors.
Run: python -m pytest training/local/test_action_tf_probe.py   or   python training/local/test_action_tf_probe.py"""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent
sys.path.insert(0, str(HERE))
import action_tf_probe as A  # noqa: E402

SPECIALS = ["<|bos|>", "<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>"]
PIECE = re.compile(r'(?:ooa\.[\w.]+|core)/\w+|\$[A-Za-z_]+|":"|\w+|\s+|[^\w\s]')

ROW = {"messages": [
    {"role": "user", "content": "Read the CSV — then mail it\n### Context\nActions:\n- ooa.csv/read: Read"},
    {"role": "assistant", "content": 'Plan:\n1. Read it (ooa.csv/read)\n2. Mail (ooa.email/send)\nFlow:\n'
     '{"steps":[{"action":"ooa.csv/read","args":{"path":"$in_csv$"},"out":{"table":"t"}},'
     '{"action":"core/loop","args":{"over":"$t$","as":"r"},"children":[{"action":"core/log","args":'
     '{"message":"row $r.id$ — ok"}}]},{"action":"ooa.email/send","args":{"to":"$boss$","body":"$t$"}}]}'}]}


class StubTok:
    """chat_sft's render_conversation over a word-piece vocabulary (action ids and $name pieces are one token)."""
    def __init__(self):
        self.vocab = {s: i for i, s in enumerate(SPECIALS)}
        self.text = dict(enumerate(SPECIALS))

    def _id(self, s):
        if s not in self.vocab:
            self.vocab[s] = len(self.vocab)
            self.text[self.vocab[s]] = s
        return self.vocab[s]

    def encode(self, text):
        return [self._id(m.group(0)) for m in PIECE.finditer(text)]

    def encode_special(self, s):
        return self.vocab[s]

    def get_bos_token_id(self):
        return 0

    def decode_single_token_bytes(self, t):
        return self.text[t].encode("utf-8")

    def render_conversation(self, conv, max_tokens=2048):
        ids = [0]
        for m in conv["messages"]:
            st, en = ("<|user_start|>", "<|user_end|>") if m["role"] == "user" else \
                ("<|assistant_start|>", "<|assistant_end|>")
            ids += [self.vocab[st]] + self.encode(m["content"]) + [self.vocab[en]]
        return ids[:max_tokens], [0] * len(ids[:max_tokens])


def perfect(seqs, wants):
    return [[s[p] for p in w] for s, w in zip(seqs, wants)]


def test_targets_flow_part_only_and_halves():
    c = ROW["messages"][1]["content"]
    t = A.flow_targets(c)
    acts = [x for x in t if x[1] == "action"]
    assert [c[o:o + 8] for o, *_ in acts] == ["ooa.csv/", "core/loo", "core/log", "ooa.emai"]
    assert all(o > c.index("Flow:") for o, *_ in t)                   # the plan's "(ooa.csv/read)" is not a target
    assert [x[2] for x in acts] == ["first", "first", "second", "second"]
    vars_ = [(c[o:o + 3], h, s) for o, k, h, s in t if k == "var"]
    assert vars_ == [("in_", "first", 0), ("t$\"", "first", 1), ("r.i", "second", 2), ("bos", "second", 3),
                     ("t$\"", "second", 3)]
    assert A.flow_targets("Which folder should I watch?") == []
    assert len(A.flow_targets('{"steps":[{"action":"core/log","args":{}}]}')) == 1      # a bare JSON answer


def test_positions_hit_the_right_tokens():
    tok = StubTok()
    ids, c0, content = A.render(tok, ROW)
    pos = A.row_positions(tok, ids, c0, content)
    got = [(tok.text[ids[p]], k) for p, k, *_ in pos]
    assert got == [("ooa.csv/read", "action"), ("$in_csv", "var"), ("core/loop", "action"), ("$t", "var"),
                   ("core/log", "action"), ("$r", "var"), ("ooa.email/send", "action"), ("$boss", "var"), ("$t", "var")]
    prep, skipped = A.prepare(tok, [("a", ROW), ("q", {"messages": [ROW["messages"][0],
                                                                      {"role": "assistant", "content": "Which?"}]})])
    assert len(prep) == 1 and skipped == {"no flow": 1}
    prep, skipped = A.prepare(tok, [("a", ROW)], window=10)
    assert not prep and skipped == {"longer than the window": 1}


def test_score_counts_halves_and_misses():
    tok = StubTok()
    prep, _ = A.prepare(tok, [("r1", ROW), ("r2", ROW)])
    res, misses = A.score(prep, perfect, tok)
    assert res["action"]["all"] == {"hit": 8, "n": 8, "acc": 1.0} and res["var"]["second"]["n"] == 6 and not misses
    second = {(i, p) for i, r in enumerate(prep) for p, k, h, _ in r["pos"] if k == "action" and h == "second"}
    wrong = tok.vocab["core/log"]

    def flawed(seqs, wants):
        return [[wrong if (i, p) in second and s[p] != wrong else (tok.vocab["ooa.csv/read"] if (i, p) in second
                 else s[p]) for p in w] for i, (s, w) in enumerate(zip(seqs, wants))]
    res, misses = A.score(prep, flawed, tok, show=3)
    assert res["action"]["first"]["acc"] == 1.0 and res["action"]["second"]["acc"] == 0.0
    assert res["var"]["all"]["acc"] == 1.0 and len(misses) == 3
    assert misses[0]["gold"] == "core/log" and misses[0]["pred"] == "ooa.csv/read" and misses[0]["half"] == "second"


def test_top2_counts_near_ties_and_keeps_top1():
    """A predictor that gives the top-2 (torch_predictor's dicts): top-1 accuracy as before, and "top2" counts the
    wrong action tokens whose gold is rank 2 within MARGIN_NAT (plan G0 / the retry probe read it)."""
    tok = StubTok()
    prep, _ = A.prepare(tok, [("r1", ROW), ("r2", ROW)])
    second = {(i, p) for i, r in enumerate(prep) for p, k, h, _ in r["pos"] if k == "action" and h == "second"}
    wrong = tok.vocab["core/log"]
    flip = []

    def pred(seqs, wants):
        out = []
        for i, (s, w) in enumerate(zip(seqs, wants)):
            row = []
            for p in w:
                if (i, p) in second and s[p] != wrong:
                    flip.append(1)
                    gap = 0.4 if len(flip) % 2 else 2.5            # half of them near ties
                    row.append({"top": [wrong, s[p]], "margin": gap, "gold_rank": 2, "gap": gap})
                else:
                    row.append({"top": [s[p], wrong], "margin": 3.0, "gold_rank": 1, "gap": 0.0})
            out.append(row)
        return out
    res, misses = A.score(prep, pred, tok, show=2)
    assert res["action"]["second"]["acc"] < 1.0 and res["action"]["first"]["acc"] == 1.0
    t2 = res["top2"]
    assert t2["wrong"] == res["action"]["all"]["n"] - res["action"]["all"]["hit"] == len(flip)
    assert t2["wrong_rank2"] == t2["wrong"] and t2["wrong_rank2_close"] == (len(flip) + 1) // 2
    assert t2["gold_rank"]["2"] == t2["wrong"] and t2["right_margin_median"] == 3.0 and t2["right_low_margin"] == 0
    assert misses[0]["second"] == misses[0]["gold"] and misses[0]["gold_rank"] == 2
    res1, _ = A.score(prep, perfect, tok)                             # top-1 only: no top2 block
    assert "top2" not in res1
    assert A.top2_summary([]) is None


def test_batches_fit_the_budget():
    lens = [5, 300, 40, 41, 900, 2000, 7]
    groups = A.batches(lens, 1000)
    assert sorted(i for g in groups for i in g) == list(range(len(lens)))
    for g in groups:
        assert len(g) == 1 or len(g) * max(lens[i] for i in g) <= 1000
    assert [5] in groups                                              # 2000 alone over the budget, still run


def test_real_rows_load_and_render():
    d = Path(tempfile.mkdtemp())
    try:
        (d / "catalog.jsonl").write_text((RPA / "data" / "catalog" / "catalog.jsonl").read_text(encoding="utf-8"),
                                         encoding="utf-8")
        (d / "rows.jsonl").write_text(json.dumps(ROW) + "\n" + json.dumps(ROW) + "\n", encoding="utf-8")
        rows = A.load_rows(d / "rows.jsonl")
        assert len(rows) == 2 and A.answer_of(rows[0]).startswith("Plan:")
        assert A.even_pick(list(range(10)), 3) == [0, 3, 6] and A.even_pick([1, 2], 0) == [1, 2]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _ckpt(d, step):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"model_{step:06d}.pt").write_bytes(b"x")
    (d / f"meta_{step:06d}.json").write_text("{}", encoding="utf-8")


def _fake_rpa():
    rpa = Path(tempfile.mkdtemp())
    (rpa / "data" / "catalog").mkdir(parents=True)
    shutil.copy2(RPA / "data" / "catalog" / "catalog.jsonl", rpa / "data" / "catalog" / "catalog.jsonl")
    _ckpt(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8", 18000)
    run = rpa / "local_run" / "r2d"
    _ckpt(run / "best", 22000)
    _ckpt(run / "chunks" / "chunk_007", 22000)
    _ckpt(run / "chunks" / "chunk_006", 21000)
    (run / "state.json").write_text(json.dumps({"best": {"chunk": 7, "val": 0.0147},
                                                "chunk_val": {"6": 0.0152, "7": 0.0147}}), encoding="utf-8")
    _ckpt(rpa / "local_run" / "r2e" / "best", 21000)
    (rpa / "local_run" / "r2e" / "state.json").write_text(json.dumps({"best": {"chunk": 2, "val": 0.0265}}))
    sft = rpa / "train_data" / "sft_render"
    sft.mkdir(parents=True)
    shutil.copy2(RPA / "data" / "catalog" / "catalog.jsonl", sft / "catalog.jsonl")
    for f in ("compose_train.jsonl", "val_compose.jsonl"):
        (sft / f).write_text("\n".join(json.dumps(ROW) for _ in range(5)) + "\n", encoding="utf-8")
    return rpa, run


def test_models_expand():
    rpa, run = _fake_rpa()
    try:
        assert A.expand_model(rpa, "installed")[0][1:] == (rpa / "nanochat_base" / "chatsft_checkpoints" / "d8", 18000)
        assert [x[2] for x in A.expand_model(rpa, str(run))] == [21000, 22000, 22000]     # chunks + best
        assert A.expand_model(rpa, str(run / "chunks" / "chunk_006") + "@21000")[0][2] == 21000
        assert A.expand_model(rpa, str(rpa / "nanochat_base"))[0][2] == 18000
        assert A.run_bpb(run / "best") == 0.0147 and A.run_bpb(run / "chunks" / "chunk_006") == 0.0152
        assert A.run_bpb(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8") is None
        try:
            A.expand_model(rpa, str(run / "best") + "@5")
            assert False, "a missing step must stop"
        except SystemExit:
            pass
    finally:
        shutil.rmtree(rpa, ignore_errors=True)


def test_history_pairs_score_bpb_and_t1():
    rpa, run = _fake_rpa()
    try:
        hist = rpa / "nanochat_base" / "topup_history.jsonl"
        recs = [{"new": str(run / "best"), "new_step": 22000, "old_step": 18000, "requests": 289,
                 "compared_with": "installed model", "scores": {"installed model": [83, 260]},
                 "runs": [{"new": [83, 261], "ref": [83, 265]}, {"new": [84, 262], "ref": [84, 266]}]},
                {"new": str(rpa / "local_run" / "r2e" / "best"), "new_step": 21000, "old_step": 18000,
                 "requests": 289, "compared_with": "installed model", "scores": {"installed model": [84, 265]},
                 "runs": [{"new": [81, 250], "ref": [84, 265]}]},
                {"new": str(rpa / "gone"), "new_step": 5, "requests": 84, "runs": [{"new": [40, 70]}]}]
        hist.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        acc = {18000: 0.995, 22000: 0.99, 21000: 0.97}                 # T1 in the order of the scores
        calls = []

        def stub(rpa_, d8, step, sets, a):
            calls.append(step)
            cell = {"hit": 1, "n": 1, "acc": acc[step]}
            one = {k: {h: cell for h in ("first", "second", "all")} for k in A.KINDS}
            return {"device": "stub", "sets": {n: dict(one, rows=len(v), skipped={}, misses=[]) for n, v in sets.items()}}
        out = rpa / "o.json"
        assert A.main(["--rpa", str(rpa), "--history", str(hist), "--model", "installed", "--rows", "3",
                       "--point", f"label=2d chunk 6,model={run / 'chunks' / 'chunk_006'},score=80", "--out", str(out)],
                      probe=stub) == 0
        r = json.loads(out.read_text(encoding="utf-8"))
        assert sorted(calls) == [18000, 21000, 21000, 22000]           # installed once; chunk_006 and r2e both 21000
        pts = {p["label"]: p for p in r["history"]["points"]}
        assert pts["r2d/best@22000"]["scores"] == [83, 84] and pts["r2d/best@22000"]["bpb"] == 0.0147
        assert pts["installed@18000"]["scores"] == [83, 84, 84] and pts["installed@18000"]["bpb"] is None
        assert pts["2d chunk 6"]["bpb"] == 0.0152 and pts["2d chunk 6"]["scores"] == [80]
        assert "gone" not in json.dumps(r["history"]["points"])        # scored on 84 requests: not a 289 record
        assert r["history"]["rank_corr"]["T1 action (held-out)"] is not None
        assert len(r["rows"]["trained"]) == 3 and len(r["models"]) == 4
    finally:
        shutil.rmtree(rpa, ignore_errors=True)


if __name__ == "__main__":
    bad = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as ex:                 # noqa: BLE001
                bad += 1
                print("FAIL", name, repr(ex))
    sys.exit(1 if bad else 0)
