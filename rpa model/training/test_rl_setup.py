"""Tests for rl_setup.py: the RL reward on good / bad / question answers, the prompt pool (leak check, shares, joined
requests), the chat_rl.py patch and the Colab / PC notebook wiring.

    python test_rl_setup.py PLATFORM_REPO [NANOCHAT_DIR]
NANOCHAT_DIR (or env NANOCHAT_DIR): the pinned nanochat; the patch is checked against its scripts/chat_rl.py.
Env OOA_RL_MODEL=<folder with nanochat_base/{chatsft_checkpoints,tokenizer} and sft_render/>: also a tiny RL run on
the CPU (2 steps, 2 answers, 48 new tokens; about a minute) that must write a checkpoint, then resume for 1 more step.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = next((a for a in sys.argv[1:] if os.path.isfile(os.path.join(a, "contracts/flow-schema/flow.v1.json"))),
            os.environ.get("OOA_PLATFORM"))
NANOCHAT = next((a for a in sys.argv[1:] if os.path.isfile(os.path.join(a, "scripts/chat_rl.py"))), None) \
    or os.environ.get("NANOCHAT_DIR")
CATALOG = os.path.join(HERE, "../data/catalog/catalog.jsonl")
SCHEMA = os.path.join(REPO, "contracts/flow-schema/flow.v1.json")
import rl_setup as T          # noqa: E402
import ooa_format as F        # noqa: E402
import ooa_reward as R        # noqa: E402
import gen_flows as G         # noqa: E402

CAT = T.configure(CATALOG, SCHEMA)
FLOWS = G.generate(list(CAT.values()), REPO, 120, 5)
_two = [x for x in FLOWS if len([s for s in x[1]["steps"] if not s["action"].startswith("core/")]) >= 2]
REQ, FLOW, _ = _two[0]
REQ2, FLOW2, _ = next(x for x in _two[1:] if R.actions_of(x[1]) != R.actions_of(FLOW))


def gold_for(req, flow):
    g, ans = T.gold_of({"kind": "flow", "request": req, "flow": flow}, CAT)
    return g, ans


def test_good_answer_scores_one():
    g, ans = gold_for(REQ, FLOW)
    r = T.reward(g, ans, ended=True, tokens=g["tokens"])
    assert r["total"] >= 0.99 and r["solved"] and r["valid"], r
    assert r["kind"] == "flow"
    # the answer is compact (no variables list); the score is on the flow expanded like serving does it
    assert '"variables"' not in ans.split("Flow:", 1)[1]
    # a restatement first ("Clear request: ...", beginner rows) changes nothing
    r2 = T.reward(g, "Clear request: " + REQ + "\n" + ans, ended=True, tokens=g["tokens"])
    assert r2["total"] >= 0.99, r2
    # the end marker is ignored
    assert T.reward(g, ans + "<|assistant_end|>", True, g["tokens"])["total"] >= 0.99


def test_bad_answers_score_lower():
    g, ans = gold_for(REQ, FLOW)
    good = T.reward(g, ans, True, g["tokens"])["total"]
    cut = T.reward(g, ans[: len(ans) // 2], ended=False, tokens=900)
    assert cut["total"] < 0.35 and not cut["valid"], cut                  # cut at the cap: JSON broken
    assert T.reward(g, "Sure, I can help with that.", True, 10)["total"] == 0.0     # a chat reply
    assert T.reward(g, "Question: Which folder do you mean?", True, 10)["total"] == 0.0   # asks on a clear request
    # another job's flow: valid, but the gold actions are not there
    _, other = gold_for(REQ2, FLOW2)
    wrong = T.reward(g, other, True, g["tokens"])
    assert wrong["valid"] and not wrong["solved"] and wrong["total"] < good - 0.25, wrong
    # half of the job (the first step only) loses recall, plan and exactness
    half_flow = dict(FLOW, steps=FLOW["steps"][:1])
    half = T.reward(g, F.render_flow_answer(half_flow, CAT, F.ANSWER_COMPACT), True, g["tokens"])
    assert half["total"] < good and not half["solved"], half
    # an old-format answer (flow JSON only, no plan) misses the plan parts
    plain = T.reward(g, json.dumps(FLOW), True, g["tokens"])
    assert plain["solved"] and abs(plain["total"] - (good - 0.15)) < 0.02, plain      # plan 0.05 + coverage 0.10
    # not ended on its own: loses the ended part (0.05 since round 3)
    noend = T.reward(g, ans, ended=False, tokens=g["tokens"])
    assert abs(noend["total"] - (good - 0.05)) < 1e-6, noend
    # the reward before round 3 is kept for old pools (gold "reward": "v1")
    g1 = dict(g, reward="v1")
    assert abs(T.reward(g1, json.dumps(FLOW), True, g["tokens"])["total"] - (good - 0.20)) < 0.02
    assert abs(T.reward(g1, ans, ended=False, tokens=g["tokens"])["total"] - (good - 0.10)) < 1e-6
    assert abs(sum(T.W_FLOW.values()) - 1.0) < 1e-9 and abs(sum(T.W_FLOW_V1.values()) - 1.0) < 1e-9
    assert T.W_FLOW["join"] == 0.15 and T.W_FLOW["plan"] == 0.05 and T.W_FLOW["ended"] == 0.05


def test_repetition_and_length_cost():
    g, ans = gold_for(REQ, FLOW)
    good = T.reward(g, ans, True, g["tokens"])["total"]
    plan, flow = ans.split("\nFlow:\n")
    obj = json.loads(flow)
    obj["steps"] = obj["steps"] * 6                                   # the same steps again and again
    lines = plan.split("\n")
    rep = "\n".join([lines[0]] + lines[1:] * 6) + "\nFlow:\n" + json.dumps(obj)
    r = T.reward(g, rep, True, g["tokens"] * 6)
    assert r["repetition"] > 0.5 and r["penalty"] > 0.15 and r["total"] < good - 0.3, r
    long_ = T.reward(g, ans, True, 4 * g["tokens"] + 600)              # rambling past 2 x gold + 128 tokens
    assert long_["total"] < good and long_["penalty"] > 0, long_
    assert T.repetition(["a", "b", "c"]) == 0.0 and T.repetition(["a"] * 4) == 0.75
    assert T.lcs([1, 2, 3, 4], [2, 4, 5]) == 2 and T.lcs([], [1]) == 0


def _two_part():
    """A joined request (two jobs, gold parts) whose parts have 2+ real actions each, and its gold."""
    recs = [{"kind": "flow", "request": q, "flow": f, "source": "targeted:x"} for q, f, _ in _two[:40]]
    for r in T.joined_records(recs, 20, seed=5):
        p = r["gold"]["parts"]
        if len(p) == 2 and min(len(x) for x in p) >= 2 and not set(p[0]) & set(p[1]):
            g, ans = T.gold_of(r, CAT)
            return r, g, ans
    raise AssertionError("no two-part join")


def test_join_term_and_watch_fields():
    r, g, ans = _two_part()
    assert g["parts"] == r["gold"]["parts"] and g["depth"] == 2 and g["tier"] == "depth2"
    full = T.reward(g, ans, True, g["tokens"])
    assert full["total"] >= 0.99 and full["join"] == 1.0 and full["depth"] == 2, full
    assert full["actions"] == full["gold_actions"] == len(r["gold"]["parts"][0]) + len(r["gold"]["parts"][1])
    assert full["miss_first"] == full["miss_second"] == 0 and full["duplicates"] == 0
    # only the first job written: recall about half, but join 0 (the second job was dropped)
    first = dict(r["flow"])
    k_a = next(i for i in range(len(r["flow"]["steps"]) + 1)
               if T.real_actions(R.actions_of({"steps": r["flow"]["steps"][:i]})) == r["gold"]["parts"][0])
    first["steps"] = r["flow"]["steps"][:k_a]
    half = T.reward(g, F.render_flow_answer(first, CAT, F.ANSWER_COMPACT), True, g["tokens"])
    assert half["join"] == 0.0 and half["recall"] > 0.3 and half["miss_second"] > half["miss_first"], half
    assert half["miss_first"] + half["miss_second"] == half["gold_actions"] - half["actions"]
    assert full["total"] - half["total"] > 0.15 + 0.15 * half["recall"], (full, half)
    assert T.join_recall(["a", "b", "x", "y"], [["a", "b"], ["x", "y"]]) == 1.0
    assert T.join_recall(["a", "b"], [["a", "b"], ["x", "y"]]) == 0.0
    assert T.join_recall(["a", "x"], [["a", "b"], ["x", "y"]]) == 0.5
    assert T.join_recall(["a"], []) is None


def test_duplicate_segments_cost():
    assert T.duplicate_actions(list("abcabc"), list("abc")) == 3
    assert T.duplicate_actions(list("abcabc"), list("abcabc")) == 0            # the gold repeats it too
    assert T.duplicate_actions(list("abcabcabc"), list("abc")) == 6
    assert T.duplicate_actions(list("abxab"), list("ab")) == 0                 # a repeated pair is not a segment
    assert T.duplicate_actions(list("abcdeabcde"), list("abcde")) == 5
    assert T.duplicate_actions(list("abcdxyzabcd"), list("abcdxyz")) == 4
    req, fl = next((q, f) for q, f, _ in FLOWS if len(T.counted_actions(R.actions_of(f))) >= 3
                   and len(set(R.actions_of(f))) == len(R.actions_of(f)))
    g, ans = gold_for(req, fl)
    good = T.reward(g, ans, True, g["tokens"])
    flow = json.loads(json.dumps(fl))
    dup_steps = json.loads(json.dumps(flow["steps"]))
    for i, st in enumerate(dup_steps):
        st["id"] = f"dup{i}"
    flow["steps"] = flow["steps"] + dup_steps                       # the whole job written a second time
    rr = T.reward(g, F.render_flow_answer(flow, CAT, F.ANSWER_COMPACT), True, g["tokens"])
    assert rr["duplicates"] >= 3 and rr["total"] < good["total"] - 0.15, (good, rr)
    assert rr["actions"] == 2 * rr["gold_actions"] and rr["recall"] == 1.0     # recall alone cannot see it
    # the same answer under the reward before round 3 loses less
    old = T.reward(dict(g, reward="v1"), F.render_flow_answer(flow, CAT, F.ANSWER_COMPACT), True, g["tokens"])
    assert old["total"] > rr["total"]


def test_loop_precision_and_halves():
    assert T.loop_precision(["core/loop", "a"], ["core/loop", "a"]) == 1.0
    assert T.loop_precision(["a"], ["core/loop", "a"]) == 1.0                  # fewer loops: recall's business
    assert T.loop_precision(["core/loop", "core/loop", "a"], ["a"]) == 1 / 3
    assert T.loop_precision(["core/loop"] * 9, ["core/loop"]) == 0.2             # capped: never below 0, never above 1
    assert T.missed_halves(["a", "b"], ["a", "b", "c", "d"]) == (0, 2)
    assert T.missed_halves(["c", "d"], ["a", "b", "c", "d"]) == (2, 0)
    assert T.missed_halves(["core/log", "a", "d"], ["a", "b", "c", "d"]) == (1, 1)
    assert T.lcs_matched(list("axbc"), list("abc")) == {0, 1, 2}


def test_question_reward():
    rec = {"kind": "clarify", "request": "do the monthly report thing", "question": "Which report is it?"}
    g, ans = T.gold_of(rec, CAT)
    assert g["kind"] == "question" and ans == "Question: Which report is it?" and g["tier"] == "short"
    assert T.reward(g, "Question: Which report do you mean, and where does its data come from?", True, 20)["total"] == 1.0
    assert abs(T.reward(g, "Question: Which report?", ended=False, tokens=900)["total"] - 0.8) < 1e-9
    assert abs(T.reward(g, "Question: " + "which one " * 40, True, 120)["total"] - 0.7) < 1e-9   # over 300 chars
    _, flow_ans = gold_for(REQ, FLOW)
    assert T.reward(g, flow_ans, True, 300)["total"] == 0.0           # a flow built on a guess earns nothing
    assert T.reward(g, "Sure!", True, 3)["total"] == 0.0


def test_leak_check_and_pool():
    tests = ["Copy every PDF from the Invoices folder to the Archive folder and email me when done"]
    leak = T.LeakCheck({T.norm("read the sales csv and total the amount column")}, tests)
    assert not leak.ok("Read the sales CSV, and total the Amount column!")             # in the training data
    assert not leak.ok("copy every pdf from the invoices folder to the archive folder and email me when it is done")
    assert leak.ok("Rename the logs in C:\\Temp to .bak")
    assert leak.dropped == {"in_training": 1, "close_to_test": 1}
    # the real test prompts are found (eval/*.jsonl)
    assert len(T.eval_prompts()) >= 100
    recs = [{"kind": "flow", "request": q, "flow": f, "source": "targeted:x"} for q, f, _ in FLOWS[:30]]
    recs += [{"kind": "clarify", "request": f"automate thing number {i}", "question": "Which thing?",
              "source": "clarify:x"} for i in range(10)]
    seen = []
    train, val, rep = T.build_pool(recs, lambda r: (seen.append(r), r + "\n### Context\nActions:")[1], CAT,
                                   T.LeakCheck(set(), []), 20, n_val=5)
    assert len(train) == 20 and len(val) == 5 and rep["questions"] >= 1, rep
    assert all(x["messages"][0]["content"].endswith("Actions:") for x in train)      # the prompt function's turn
    assert all(x["messages"][1]["role"] == "assistant" and x["gold"]["kind"] in ("flow", "question") for x in train)
    assert {x["gold"]["request"] for x in train}.isdisjoint({x["gold"]["request"] for x in val})
    # a prompt that leaves no room in the window is dropped
    tr2, va2, rep2 = T.build_pool(recs[:5], lambda r: r + " word" * 5000, CAT, T.LeakCheck(set(), []), 5, n_val=0)
    assert not tr2 and rep2["too_long"] == 5


def test_joined_requests_pass_the_checker():
    recs = [{"kind": "flow", "request": q, "flow": f, "source": "targeted:x"} for q, f, _ in FLOWS[:40]]
    out = T.joined_records(recs, 10, seed=3)
    assert len(out) >= 5
    for r in out:
        assert not R.problems(json.dumps(r["flow"])), R.problems(json.dumps(r["flow"]))
        assert r["source"].startswith("joined:") and any(w.strip() in r["request"] for w in T.JOIN_WORDS)
        g, ans = T.gold_of(r, CAT)
        assert T.reward(g, ans, True, g["tokens"])["total"] >= 0.99
        assert [a for p in r["gold"]["parts"] for a in p] == T.real_actions(R.actions_of(r["flow"]))
    # plain_share 0 (the default) draws exactly what it drew before round 3
    again = T.joined_records(recs, 10, seed=3, plain_share=0.0)
    assert [x["request"] for x in again] == [x["request"] for x in out]
    recs = [r for r in recs if not T.has_sequence_word(r["request"])]     # some generator requests have their own
    plain = T.joined_records(recs, 20, seed=3, plain_share=1.0)
    assert len(plain) >= 10
    for r in plain:
        assert not T.has_sequence_word(r["request"]), r["request"]
        assert not any(r["request"].count(w.strip()) for w in ("After that,", "Once that is done,", "Next,"))
        g, ans = T.gold_of(r, CAT)
        x = T.reward(g, ans, True, g["tokens"])         # (some generator golds repeat a plan line: repetition cost)
        assert x["solved"] and x["join"] == 1.0 and x["duplicates"] == 0 and g["tier"] in ("depth2", "depth3"), x
    assert T.has_sequence_word("Copy the files to Archive. Then email the report to Sam.")
    mixed = T.joined_records(recs, 40, seed=4, plain_share=T.PLAIN_JOIN_SHARE)
    share = sum(not T.has_sequence_word(r["request"]) for r in mixed) / len(mixed)
    assert 0.35 < share < 0.85, share


def _held_pair(want):
    import compose_flows as C
    names = [f"fam{i}" for i in range(400)]
    return next((a, b) for a in names for b in names if a < b and C.tier(a, b) == want)


def test_composed_records_and_leaks():
    import compose_flows as C
    tr = _held_pair(None)
    te, va = _held_pair("test"), _held_pair("val")
    recs = [{"kind": "flow", "request": q, "flow": f, "source": "targeted:x"} for q, f, _ in _two[:40]]
    joined = T.joined_records(recs, 12, seed=7)
    rows = []
    for i, r in enumerate(joined):
        pair = (tr, te, va)[i % 3]
        req = r["request"].split(". ", 1)[0] + ". Then " + "copy the logs of batch %d to the Archive folder" % i
        x = {"kind": "flow", "request": req, "flow": r["flow"], "source": f"compose:{pair[0]}+{pair[1]}",
             "gold": {"parts": r["gold"]["parts"]}}
        if i % 3 == 0 and i % 2:          # an older composed record: no gold parts
            del x["gold"]
        rows.append(x)
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "comp.jsonl")
    T.write_rows(p, rows)
    out = T.composed_records([p], plain_share=1.0, log=lambda *a: None)
    assert out and all(C.tier(*r["source"][len("compose:"):].split("+")) is None for r in out)   # test / val dropped
    assert len(out) == len([x for i, x in enumerate(rows) if i % 3 == 0])
    for r in out:
        assert ". Then " not in r["request"] and not T.has_sequence_word(r["request"])
        g, ans = T.gold_of(r, CAT)
        assert g["depth"] == 2 and g["tier"] == "depth2"           # without gold parts: depth from the families
        assert ("parts" in g) == ("parts" in r["gold"])
    assert T.plain_join("Read a.csv. Then email it. Finally, log done.") == "Read a.csv. Email it. Log done."
    # parts from compose_flows' "parts" lengths when there is no gold
    f = {"steps": [{"id": "a", "action": "ooa.file/list"}, {"id": "b", "action": "core/log"},
                   {"id": "c", "action": "ooa.csv/read"}, {"id": "d", "action": "ooa.csv/write"}]}
    assert T.parts_of_record({"flow": f, "parts": [1, 2]}) == [["ooa.file/list"], ["ooa.csv/read", "ooa.csv/write"]]
    assert T.parts_of_record({"flow": f, "parts": [1, 1]}) is None                  # does not add up
    assert T.parts_of_record({"flow": f, "gold": {"parts": [["ooa.csv/read"], ["ooa.file/list"]]}}) is None
    assert T.held_out_pair(list(te)) and T.held_out_pair(list(va)) and not T.held_out_pair(list(tr))
    assert T.held_out_pair([tr[0], te[0], te[1]]) and not T.held_out_pair([te[0]])


def test_tiers_pool():
    rows = []
    for t, n in (("depth2", 300), ("depth3", 300), ("short", 300)):
        for i in range(n):
            src = ("x:" if i % 5 else "beginner:casual:x:") if t != "short" else ("targeted:x:reword" if i % 4 == 0 else "targeted:x")
            rows.append({"gold": {"kind": "flow", "source": src, "tier": t}})
    keep = T.pick_tiers(rows, 200)
    by = {}
    for x in keep:
        by[x["gold"]["tier"]] = by.get(x["gold"]["tier"], 0) + 1
    assert len(keep) == 200 and abs(by["depth2"] - 90) <= 3 and abs(by["depth3"] - 50) <= 3 and abs(by["short"] - 60) <= 3
    rw = sum(T.is_reworded(x["gold"]) for x in keep)
    assert 0.12 <= rw / 200 <= 0.18, rw
    assert T.tier_of({"kind": "question"}) == "short"
    assert T.tier_of({"kind": "flow", "depth": 3}) == "depth3"
    assert T.tier_of({"kind": "flow", "depth": 1, "source": "long:proc"}) == "depth3"
    assert T.tier_of({"kind": "flow", "depth": 1, "source": "beginner:story:long:proc"}) == "depth3"
    assert T.tier_of({"kind": "flow", "parts": [["a"], ["b"]]}) == "depth2"
    assert T.tier_of({"kind": "flow", "source": "targeted:x"}) == "short"
    # build_pool in the tiers mix: the report counts tiers, rewordings and joins without sequence words
    recs = [{"kind": "flow", "request": q, "flow": f, "source": "targeted:x"} for q, f, _ in _two[:40]]
    recs += T.joined_records(recs, 30, seed=2, plain_share=0.6)
    train, val, rep = T.build_pool(recs, lambda r: r, CAT, T.LeakCheck(set(), []), 30, n_val=4, mix="tiers",
                                   reward_version=None)
    assert rep["mix"] == "tiers" and rep["tiers"].get("depth2") and rep["tiers"].get("short"), rep
    assert rep["joins"] and 0 <= rep["joins_without_sequence_words"] <= rep["joins"]
    assert all(x["gold"]["tier"] in ("depth2", "depth3", "short") for x in train + val)
    tr1, _, _ = T.build_pool(recs, lambda r: r, CAT, T.LeakCheck(set(), []), 5, n_val=0, reward_version="v1")
    assert all(x["gold"]["reward"] == "v1" for x in tr1)
    # never a test prompt: the leak check of the old pool is kept in the tiers mix
    test_req = recs[-1]["request"]
    _, _, rep2 = T.build_pool(recs, lambda r: r, CAT, T.LeakCheck(set(), [test_req]), 30, n_val=0, mix="tiers")
    assert rep2["leak"] >= 1


def test_reworded_records_keep_gold():
    recs = [{"kind": "flow", "request": q, "flow": f, "source": "targeted:x"} for q, f, _ in _two[:40]]
    recs = T.joined_records(recs, 15, seed=6)
    out = T.reworded_records(recs, 6, CATALOG, SCHEMA, log=lambda *a: None)
    assert out, "reword.py made nothing"
    byflow = {id(r["flow"]): r for r in recs}
    for r in out:
        assert r["source"].endswith(":reword") and r["gold"] == byflow[id(r["flow"])]["gold"]
        assert r["request"] != byflow[id(r["flow"])]["request"]
        g, _ = T.gold_of(r, CAT)
        assert T.is_reworded(g) and g["tier"] == "depth2"


def test_heldout_rows():
    r, g, ans = _two_part()
    rows = [{"prompt": r["request"], "must": T.real_actions(R.actions_of(r["flow"])), "area": "composed_heldout",
             "depth": 2, "gold": {"flow": r["flow"], "parts": r["gold"]["parts"]}},
            {"prompt": REQ, "must": T.real_actions(R.actions_of(FLOW)), "area": "short_heldout", "depth": 1,
             "gold": {"flow": FLOW, "parts": [T.real_actions(R.actions_of(FLOW))]}},
            {"prompt": "only must here", "must": ["ooa.file/list", "ooa.csv/read", "ooa.csv/write"], "depth": 3,
             "gold": {"parts": [["ooa.file/list"], ["ooa.csv/read"], ["ooa.csv/write"]]}},
            {"prompt": "", "must": []}]
    out, rep = T.heldout_rows(rows, lambda q: "U: " + q, CAT)
    assert rep["kept"] == 3 and rep["no_gold"] == 1 and rep["tiers"] == {"depth2": 1, "short": 1, "depth3": 1}, rep
    assert [x["gold"]["tier"] for x in out] == ["depth2", "short", "depth3"]
    assert out[0]["gold"]["parts"] == r["gold"]["parts"] and out[0]["messages"][0]["content"] == "U: " + r["request"]
    assert T.reward(out[0]["gold"], ans, True, g["tokens"])["total"] >= 0.99
    assert out[2]["gold"]["parts"] and out[2]["gold"]["actions"] == rows[2]["must"]


def test_shares():
    rows = [{"gold": {"kind": "flow", "source": s}} for s in ["targeted:a"] * 50 + ["joined:a"] * 50 + ["long:a"] * 50]
    rows += [{"gold": {"kind": "question", "source": "clarify:a"}} for _ in range(50)]
    keep = T.pick_shares(rows, 100)
    by = {}
    for x in keep:
        by[T.source_group(x["gold"])] = by.get(T.source_group(x["gold"]), 0) + 1
    assert len(keep) == 100 and by["joined"] > by["targeted"] and by["question"] >= 10, by


def test_patch_and_command():
    args = T.rl_args("/a b/rl_train.jsonl", "/a b/rl_val.jsonl", 5, samples=4, device_batch=2, device_type="cpu")
    assert "--train-path=/a b/rl_train.jsonl" in args and "--num-steps=5" in args and "--device-type=cpu" in args
    assert "--model-tag=d8" in args          # chatsft_checkpoints/d8 in, chatrl_checkpoints/d8 out, at any depth
    assert not any(a.startswith(("--tier2-from", "--best-floor", "--watch-every")) for a in args)   # as before
    a3 = T.rl_args("t", "v", 60, tier2_from=30, best_floor=2, watch_every=25)
    assert "--tier2-from=30" in a3 and "--best-floor=2" in a3 and "--watch-every=25" in a3
    assert "--best-floor=-1" in T.rl_args("t", "v", 5, best_floor=-1)
    assert T.rl_command("x", "y", 3).startswith("python -m scripts.chat_rl --train-path=x")
    assert T.t4_minutes_per_100_steps(8, 8) > T.t4_minutes_per_100_steps(4, 8) > 0
    # an RL result of a 3jobs model keeps its split mark (eval_pc.model_splits), in the periodic and the keep-best save
    assert "_OOA_CARRY = " in T.LOAD_NEW and '"ooa_local": _OOA_CARRY' in T.SAVE_NEW
    saves = [v for k, v in vars(T).items() if isinstance(v, str) and '"kept_by": "heldout_join"' in v]
    assert saves and all('"ooa_local": _OOA_CARRY' in v for v in saves)
    if not NANOCHAT:
        print("  (patch against chat_rl.py skipped: no NANOCHAT_DIR)")
        return
    s = open(os.path.join(NANOCHAT, "scripts/chat_rl.py"), encoding="utf-8").read()
    assert T.missing_anchors(s) == []
    p = T.patch_chat_rl(s)
    assert '"tokenizer_sha1": _sft_meta.get("tokenizer_sha1")' in p   # an RL'd v6 model keeps its tokenizer pairing
    compile(p, "chat_rl.py", "exec")
    for need in ("from tasks.ooa_rl import OOARL", "WINDOW = int(meta.get(\"trained_window\")", "def ooa_prompt_tokens",
                 "train_task.score(conversation", "optimizer.state_dict(), # OOA", "\"trained_window\": WINDOW",
                 "for step in range(start_step, num_steps):", "scaler.scale(loss).backward()", "masks[i] + [1]",
                 "max_new = min(args.max_new_tokens, WINDOW - prefix_length)",
                 # round 3: tier 2 later, per-tier evaluation, keep-best by held-out join, the reward-hacking watch
                 '"--tier2-from"', '"--best-floor"', '"--watch-every"', "def ooa_keep_best(step, ev):",
                 '"chatrl_best"', "_best = ooa_keep_best(step, _last_eval)", 'res["heldout_join"]',
                 "second_half_miss_share", "watch over", '.get("tier") == "depth3"', '_keep + "_best"'):
        assert need in p, need
    # the patched script's new code only uses names it defines or chat_rl has (a broken name fails at run time)
    import ast
    tree = ast.parse(p)
    defined = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    defined |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    defined |= {(a.asname or a.name).split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in n.names}
    defined |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in n.args + n.kwonlyargs}
    defined |= set(dir(__builtins__)) if isinstance(__builtins__, dict) is False else set(__builtins__)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert not (used - defined - {"__file__"}), used - defined
    assert "GSM8K(" not in p and "render_for_completion(conversation)" not in \
        p.split("def ooa_eval")[0].split("def get_batch")[1]
    try:
        T.patch_chat_rl(s.replace("from tasks.gsm8k import GSM8K", "from tasks.gsm8k import Gsm8k"))
        stopped = None
    except AssertionError as e:
        stopped = str(e)
    assert stopped and "import" in stopped, "a changed chat_rl.py must stop the patch"


def test_notebooks():
    nb = json.load(open(os.path.join(HERE, "ooa_nanochat_colab.ipynb"), encoding="utf-8"))
    src = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell1 = next(c for c in src if c.startswith("#@title 1. Config"))
    assert "RL_V5 = False" in cell1 and "RL_MAX_NEW = 1536" in cell1
    cell9 = next(c for c in src if c.startswith("#@title 9. RL"))
    assert 'if not globals().get("RL_V5", False):' in cell9 and "_RL.patch_chat_rl" in cell9 and "_RL.prepare" in cell9
    assert "git show {NANOCHAT_COMMIT}:scripts/chat_rl.py" in cell9
    allsrc = "\n".join(src)
    assert "OOAFlowRL" not in allsrc and "max_completion_tokens=1024" not in allsrc     # the old plain RL cell is gone
    files = next(c for c in src if c.startswith("#@title 6. Build"))
    for f in ("rl_setup.py", "ooa_rl_task.py", "gen_beginner.py", "eval/beginner_requests.jsonl"):
        assert f in files, f
    cell8 = next(c for c in src if c.startswith("#@title 8."))
    assert "_load_model(EVAL_SOURCE" in cell8 and "source=EVAL_SOURCE" in cell8
    gen = open(os.path.join(HERE, "make_local_notebook.py"), encoding="utf-8").read()
    assert '"rl_pc.py"' in gen and '"install" if MODE_NOW == "rl"' in gen


def cpu_smoke(model_dir):
    """A tiny RL run on the CPU from a real model: 2 steps, then resume for 1 more."""
    work = tempfile.mkdtemp(prefix="rl_smoke_")
    try:
        base = os.path.join(work, "base")
        os.makedirs(base)
        for d in ("chatsft_checkpoints", "tokenizer"):
            os.symlink(os.path.join(model_dir, "nanochat_base", d), os.path.join(base, d))
        nano = os.path.join(work, "nano")
        shutil.copytree(NANOCHAT, nano, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        p = os.path.join(nano, "scripts/chat_rl.py")
        s = subprocess.run(["git", "-C", NANOCHAT, "show", "HEAD:scripts/chat_rl.py"], capture_output=True,
                           text=True).stdout or open(p, encoding="utf-8").read()
        open(p, "w", encoding="utf-8").write(T.patch_chat_rl(s))
        shutil.copy2(os.path.join(HERE, "ooa_rl_task.py"), os.path.join(nano, "tasks/ooa_rl.py"))
        rd = os.path.join(model_dir, "sft_render")
        recs = [{"kind": "flow", "request": q, "flow": f, "source": "targeted:x"} for q, f, _ in FLOWS[:6]]
        recs.append({"kind": "clarify", "request": "automate my invoices", "question": "Where do they come from?",
                     "source": "clarify:x"})
        prompt = T.router_prompter(os.path.join(rd, "catalog.jsonl"), REPO, os.path.join(rd, "examples.jsonl"))
        T.configure(os.path.join(rd, "catalog.jsonl"), SCHEMA)
        train, val, _ = T.build_pool(recs, prompt, T._CAT, T.LeakCheck(set(), []), 5, n_val=2)
        T.write_rows(os.path.join(work, "rl_train.jsonl"), train)
        T.write_rows(os.path.join(work, "rl_val.jsonl"), val)
        env = dict(os.environ, NANOCHAT_BASE_DIR=base, NANOCHAT_DTYPE="float32", OOA_DIR=HERE,
                   OOA_CATALOG=os.path.join(rd, "catalog.jsonl"), OOA_SCHEMA=SCHEMA)

        def run(steps):
            args = T.rl_args(os.path.join(work, "rl_train.jsonl"), os.path.join(work, "rl_val.jsonl"), steps,
                             samples=2, examples_per_step=1, device_batch=2, max_new=48, every=2, eval_examples=2,
                             device_type="cpu")
            r = subprocess.run([sys.executable, "-m", "scripts.chat_rl"] + args + ["--min-new-tokens=16"], cwd=nano,
                               env=env, capture_output=True, text=True, timeout=1800)
            out = r.stdout + r.stderr
            assert r.returncode == 0, out[-3000:]
            return out
        out = run(2)
        print("\n".join(l for l in out.splitlines() if l.startswith(("RL ", "Step "))))
        d8 = os.path.join(base, "chatrl_checkpoints", "d8")
        assert os.path.exists(os.path.join(d8, "model_000001.pt")) and os.path.exists(os.path.join(d8, "optim_000001_rank0.pt"))
        meta = json.load(open(os.path.join(d8, "meta_000001.json")))
        sft_dir = os.path.join(base, "chatsft_checkpoints", "d8")
        sft_meta = json.load(open(os.path.join(sft_dir, sorted(f for f in os.listdir(sft_dir) if f.startswith("meta_"))[-1])))
        window = sft_meta.get("trained_window") or 4096                 # the SFT model's window (4096 for the real one)
        assert meta["trained_window"] == window and meta["sft"]["step"] and meta["step"] == 1, meta
        assert meta.get("tokenizer_sha1") == sft_meta.get("tokenizer_sha1"), meta
        assert f"RL attention window: {window}" in out and "| reward " in out
        out2 = run(3)
        assert "RL resumes after step 1" in out2 and "optimizer state resumed" in out2, out2[-2000:]
        assert os.path.exists(os.path.join(d8, "model_000002.pt"))
        print("  cpu smoke: 2 RL steps, checkpoint written, resumed for step 3")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print("ok  ", n)
        except Exception as e:                     # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print("FAIL", n, e)
    if os.environ.get("OOA_RL_MODEL") and NANOCHAT:
        try:
            cpu_smoke(os.environ["OOA_RL_MODEL"])
            print("ok   cpu_smoke")
        except Exception as e:                     # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print("FAIL cpu_smoke", e)
    print(f"{len(tests) - failed}/{len(tests)} passed" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
