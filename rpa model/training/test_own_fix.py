"""G4 fix rows (round 3 stage 3b / 3c): gen_fix.py's code corruptions dup_block, drop_job and unwire, labelled by the
code diff against the gold (reward_v4's plain words), and make_own_fix.py's rows from the model's own failed samples
and from code corruptions of golds. The rows are gen_fix's neutral fix records and render as fix rows. Needs only the
catalog (no torch, no schema).
Run: python test_own_fix.py   (or python -m pytest -q test_own_fix.py)"""
import copy
import json
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ooa_format as F          # noqa: E402
import retrieval                # noqa: E402
import gen_fix as GF            # noqa: E402
import make_own_fix as MO       # noqa: E402
import reward_v4 as V           # noqa: E402
from test_reward_v4 import GOLD, GOLD_FLOW, JOB, JOB_FLOW, REQUEST, answer   # noqa: E402

CAT = V._cat()


def g4(rec, flow, kind, seeds=range(30)):
    """The first (corrupted flow, problems, label) a G4 kind gives on this record, or None."""
    for s in seeds:
        prev, probs, label = GF.corrupt_g4(rec, flow, kind, CAT, random.Random(s), server=False)
        if prev is not None:
            return prev, probs, label
    return None


def acts(flow):
    return [s["action"] for s in flow["steps"]]


# ---------------------------------------------------------------------------------------------- gen_fix G4 kinds
def test_existing_corruptions_unchanged_and_g4_off_by_default():
    assert list(GF.CORRUPT) == ["drop_required", "wrong_input", "wrong_output", "undeclared_var", "invented_action",
                                "swap_action", "drop_last", "drop_loop", "drop_session"]
    assert [w for _, w in GF.CORRUPT.values()] == [14, 14, 8, 0, 10, 10, 16, 16, 12]
    assert set(GF.G4) == {"dup_block", "drop_job", "unwire"} and not set(GF.G4) & set(GF.CORRUPT)


def test_dup_block_repeats_a_run_with_new_ids():
    prev, probs, label = g4(GOLD, GOLD_FLOW, "dup_block")
    assert label == "dup_block" and any("repeat steps" in p for p in probs), probs
    ids = [s.get("id") for s in V.R.walk(prev["steps"])]
    assert len(ids) == len(set(ids))                         # copied steps get ids of their own
    assert len(list(V.R.walk(prev["steps"]))) > len(list(V.R.walk(GOLD_FLOW["steps"])))
    assert GOLD_FLOW == json.loads(json.dumps(GOLD_FLOW))   # the gold itself is never touched


def test_drop_job_needs_parts_and_names_the_job():
    prev, probs, label = g4(GOLD, GOLD_FLOW, "drop_job")
    assert label == "drop_job" and acts(prev) == ["ooa.file/list", "core/loop"]
    assert any(p.startswith("job 2 (") and p.endswith(" is missing") for p in probs), probs
    nogold = {k: v for k, v in GOLD.items() if k != "parts"}
    assert g4(nogold, GOLD_FLOW, "drop_job") is None         # no parts: no job to drop
    assert g4(JOB, JOB_FLOW, "drop_job") is None             # one part
    # a wired process record keeps its parts under "gold"
    proc = {"request": REQUEST, "flow": GOLD_FLOW, "gold": {"parts": GOLD["parts"], "glue_edges": []}}
    assert g4(proc, GOLD_FLOW, "drop_job") is not None
    assert GF.top_owners(GOLD_FLOW["steps"], [["ooa.file/zip"], ["ooa.file/list"]]) is None


def test_unwire_breaks_the_join():
    prev, probs, label = g4(GOLD, GOLD_FLOW, "unwire")
    assert label == "unwired" and any("never reads $files" in p for p in probs), probs
    new = [v for v in prev["variables"] if v["name"] not in {x["name"] for x in GOLD_FLOW["variables"]}]
    assert len(new) == 1 and new[0]["direction"] == "input"  # the flow asks for it instead of reading it
    # a job row: the earlier job's variable is not read any more
    prev, probs, label = g4(JOB, JOB_FLOW, "unwire")
    assert any("never reads $files" in p for p in probs), probs
    assert "$files" not in json.dumps(prev["steps"])


def test_kinds_option_draws_only_those():
    table = dict(GF.CORRUPT, **GF.G4)
    names = ["dup_block", "unwire"]
    assert [table[k][1] for k in names] == [12, 12]


# ---------------------------------------------------------------------------------------------- make_own_fix
def nested_out(flow):
    """The loop's own step written after the loop instead of inside it."""
    f = copy.deepcopy(flow)
    loop = f["steps"][1]
    kid = loop["children"].pop()
    loop["children"] = [{"id": "s9", "action": "core/log", "args": {"message": "item"}}]
    f["steps"].insert(2, kid)
    return f


def samples():
    dup = g4(GOLD, GOLD_FLOW, "dup_block")[0]
    drop = g4(GOLD, GOLD_FLOW, "drop_job")[0]
    unw = g4(JOB, JOB_FLOW, "unwire")[0]
    prompt = REQUEST + "\n" + F.CONTEXT_HEADER + "\nActions:\n- ooa.file/list: list files"
    job_prompt = (JOB["request"] + "\n" + F.CONTEXT_HEADER + "\nVariables: files (List)\nActions:\n"
                  "- ooa.file/move: move a file")
    gold = {k: GOLD[k] for k in ("flow", "parts", "glue_edges")}
    return [{"prompt": prompt, "gold": gold, "source": "wired:test",
             "answers": [answer(GOLD_FLOW), "Question: Which folder?", answer(dup), answer(drop), answer(dup)]},
            {"prompt": REQUEST, "gold": GOLD_FLOW, "answer": answer(nested_out(GOLD_FLOW))},
            {"prompt": job_prompt, "gold": {"flow": JOB_FLOW}, "answer": answer(unw)},
            {"prompt": prompt, "gold": {"actions": ["ooa.file/list"]}, "answer": answer(dup)}]


def test_prompt_parts_reads_the_request_and_variables():
    req, vs = MO.prompt_parts(samples()[2]["prompt"])
    assert req == JOB["request"] and vs == [{"name": "files", "type": "List"}]
    assert MO.prompt_parts("Existing variables: [{\"name\": \"x\", \"type\": \"String\"}]\nRequest: do it") == \
        ("do it", [{"name": "x", "type": "String"}])


def test_rows_from_own_samples():
    from collections import Counter
    why = Counter()
    rows = MO.from_samples(samples(), CAT, why=why)
    labels = [r["label"] for r in rows]
    assert labels == ["dup_block", "drop_job", "unwired", "unwired"], (labels, why)   # (the main failure first)
    assert why["whole-right"] == 1 and why["no flow in the answer"] == 1 and why["no gold flow"] == 1
    assert why["prompt has enough rows"] >= 1                 # at most PER_PROMPT rows per prompt
    for r in rows:
        assert r["kind"] == "fix" and r["request"] and isinstance(r["previous"], dict) and r["previous"]["steps"]
        assert r["problems"] and all(isinstance(p, str) for p in r["problems"])
        assert r["source"].startswith("own_fix:" + r["label"])
    dup, drop, nest, unw = rows
    assert dup["flow"] == GOLD_FLOW and dup["request"] == REQUEST
    assert any("repeat steps" in p for p in dup["problems"])
    assert any(p.startswith("job 2 (") for p in drop["problems"])
    assert any("sits outside the loop" in p for p in nest["problems"]), nest["problems"]
    assert any("never reads $files" in p for p in unw["problems"])
    assert unw["variables"] == [{"name": "files", "type": "List"}] and unw["flow"] == JOB_FLOW


def test_rows_render_as_fix_rows():
    index = retrieval.ActionIndex(list(CAT.values()))
    for r in MO.from_samples(samples(), CAT):
        row = F.render_chat(r, CAT, index, None, random.Random(0))
        user, ans = row["messages"][0]["content"], row["messages"][1]["content"]
        assert F.PREVIOUS_HEADER in user and F.PROBLEMS_HEADER in user and r["problems"][0] in user
        assert ans == F.render_flow_answer(F.to_dollar_name_dollar(r["flow"]), CAT, F.ANSWER_FULL)
    unw = MO.from_samples(samples(), CAT)[-1]
    assert "Variables: files (List)" in F.render_chat(unw, CAT, index, None, random.Random(0))["messages"][0]["content"]


def test_rows_from_gold_corruptions_when_no_samples_exist():
    from collections import Counter
    recs = [dict(GOLD, source="wired:a+b"), dict(JOB, source="wired:c+d"), {"kind": "split", "request": "x"}]
    why = Counter()
    rows = MO.from_golds(recs, CAT, 6, seed=3, why=why)
    assert 3 <= len(rows) <= 6 and why["records without a flow"] == 1
    assert {r["source"].split(":")[1] for r in rows} <= set(GF.G4)
    assert len({json.dumps(r["previous"], sort_keys=True) for r in rows}) == len(rows)
    for r in rows:
        kind = r["source"].split(":")[1]
        assert any(GF.G4_WORDS[kind] in p for p in r["problems"]), r
        assert r["flow"] in (GOLD_FLOW, JOB_FLOW)


def test_cli_writes_rows():
    d = tempfile.mkdtemp()
    sp, gp, out = os.path.join(d, "s.jsonl"), os.path.join(d, "g.jsonl"), os.path.join(d, "out", "fix.jsonl")
    with open(sp, "w", encoding="utf-8") as fo:
        for r in samples():
            fo.write(json.dumps(r) + "\n")
        fo.write('{"prompt": "cut off by a cra')
    with open(gp, "w", encoding="utf-8") as fo:
        fo.write(json.dumps(dict(GOLD, source="wired:a+b")) + "\n")
    assert MO.main(["--samples", sp, "--golds", gp, "--out", out, "--n", "2"]) == 0
    rows = [json.loads(l) for l in open(out, encoding="utf-8")]
    assert len(rows) == 6 and sum(r["source"].startswith("own_fix_code:") for r in rows) == 2


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed")
