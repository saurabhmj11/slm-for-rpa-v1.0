"""make_rft_data's strict keep rule (notes/ROUND_4_PLAN.md C step 4, E12): a padded answer that contains the gold is
rejected (the superset rule kept it); only V == 1, exact == 1, |a| <= |g|, same loops, no duplicate run and ended
answers are kept, the shortest of them; easy prompts are capped at 25%; too few kept falls back to an EQUAL real
sequence, never a superset; failures go out in make_own_fix's --samples format; DPO pairs (chosen kept or gold,
rejected R lower by >= 0.25 with a label, 30% short anchors). Needs only the catalog (no torch, no schema).
Run: python test_keep_strict.py   (or python -m pytest -q test_keep_strict.py)"""
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "serving"))
import make_rft_data as M   # noqa: E402
import ooa_format as F      # noqa: E402
import reward_v4 as V       # noqa: E402

CAT = V._cat()


def st(i, action, args=None, out=None, **kw):
    s = {"id": f"s{i}", "action": action, "args": args or {}}
    if out:
        s["out"] = out
    s.update(kw)
    return s


FLOW = {"kind": "TaskBot", "id": "backup", "name": "Backup", "description": "Backup",
        "variables": [{"name": "in_folder", "type": "String", "direction": "input", "required": True},
                      {"name": "files", "type": "List", "direction": "local"},
                      {"name": "f", "type": "Any", "direction": "local"},
                      {"name": "zip_path", "type": "String", "direction": "local"}],
        "steps": [st(1, "ooa.file/list", {"folder": "$in_folder", "pattern": "*.pdf"}, {"files": "files"}),
                  st(2, "core/loop", {"iterator": "list", "over": "$files", "as": "f"},
                     children=[st(3, "ooa.file/copy", {"source": "$f", "target": "D:\\backup"})]),
                  st(4, "ooa.file/write_text", {"path": "D:\\out\\list.txt", "text": "$files"}),
                  st(5, "ooa.file/zip", {"source": "D:\\backup", "target": "D:\\out\\backup.zip"}, {"path": "zip_path"}),
                  st(6, "ooa.email/send", {"to": "boss@example.com", "subject": "Backup ready", "body": "$zip_path"})]}
REQUEST = ("Copy the PDF files of my in folder to D:\\backup and write their list to D:\\out\\list.txt, "
           "then zip D:\\backup to D:\\out\\backup.zip and mail it to boss@example.com")
REC = {"kind": "flow", "request": REQUEST, "flow": FLOW, "source": "wired:x",
       "parts": [["ooa.file/list", "ooa.file/copy"], ["ooa.file/write_text", "ooa.file/zip", "ooa.email/send"]],
       "glue_edges": [{"from": "s1", "to": "s4"}]}
SHORT = {"kind": "TaskBot", "id": "short", "name": "Short", "description": "Short",
         "variables": [{"name": "files", "type": "List", "direction": "local"},
                       {"name": "f", "type": "Any", "direction": "local"}],
         "steps": [st(1, "ooa.file/list", {"folder": "D:\\in", "pattern": "*.csv"}, {"files": "files"}),
                   st(2, "core/loop", {"iterator": "list", "over": "$files", "as": "f"},
                      children=[st(3, "ooa.file/move", {"source": "$f", "target": "D:\\done"})])]}
SHORT_REC = {"kind": "flow", "request": "move every csv of D:\\in to D:\\done", "flow": SHORT, "source": "single:x"}


def text(flow):
    return F.render_flow_answer(flow, CAT, F.ANSWER_COMPACT)


def variants():
    """{name: flow}: the gold and the ways an answer goes wrong."""
    out = {"gold": copy.deepcopy(FLOW)}
    pad = copy.deepcopy(FLOW)                                     # the gold plus a step nobody asked for
    pad["steps"].append(st(9, "ooa.file/copy", {"source": "D:\\out\\list.txt", "target": "D:\\z"}))
    out["padded"] = pad
    dup = copy.deepcopy(FLOW)                                     # zip + send written twice (a run of 2)
    dup["steps"] += [dict(copy.deepcopy(FLOW["steps"][3]), id="d1"), dict(copy.deepcopy(FLOW["steps"][4]), id="d2")]
    out["dup"] = dup
    loop2 = copy.deepcopy(FLOW)                                   # an extra loop around the zip
    loop2["steps"][3] = st(7, "core/loop", {"iterator": "list", "over": "$files", "as": "f"},
                           children=[loop2["steps"][3]])
    out["extra_loop"] = loop2
    unwired = copy.deepcopy(FLOW)                                 # the list is never written: same steps, edge lost
    unwired["steps"][2]["args"]["text"] = "the list"
    out["unwired"] = unwired
    swap = copy.deepcopy(FLOW)                                    # independent steps in another valid order
    swap["steps"][2], swap["steps"][3] = swap["steps"][3], swap["steps"][2]
    out["swapped"] = swap
    half = copy.deepcopy(FLOW)
    half["steps"] = half["steps"][:2]
    out["half"] = half
    return out


def gold():
    g, gt = M.v4_gold_of(REC, CAT)
    assert g and g["flow"]["steps"] and gt
    return g, gt


def scored(names, ended=None):
    g, _ = gold()
    v = variants()
    texts = [text(v[n]) for n in names]
    ended = ended or [True] * len(names)
    return g, texts, [M.score_v4(g, t, e, 0) for t, e in zip(texts, ended)]


def test_padded_answer_containing_the_gold_is_rejected():
    g, texts, v4 = scored(["padded", "gold"])
    assert not M.strict_ok(v4[0]) and M.strict_ok(v4[1]), v4
    assert v4[0]["actions"] > v4[0]["gold_actions"] and v4[0]["label"] == "extra_steps"
    # the rule before round 3 kept it: valid and every needed action in order, extra steps allowed
    old = [({"kind": "flow", "valid": True, "recall": 1.0, "solved": False, "total": 0.9}, texts[0])]
    assert M.keep_best(old, 1)[0] is not None
    best, n = M.keep_strict(v4[:1], texts[:1])
    assert best is None and n == 0
    # the fallback never takes a superset either
    assert not M.equal_ok(g, v4[0], texts[0])


def test_each_strict_condition():
    g, texts, v4 = scored(["gold", "dup", "extra_loop", "unwired", "swapped", "half", "gold"],
                          ended=[True] * 6 + [False])
    ok = [M.strict_ok(v) for v in v4]
    assert ok == [True, False, False, False, True, False, False], list(zip(ok, [v.get("label") for v in v4]))
    assert v4[1]["duplicates"] >= 2 and v4[2]["loops"] != v4[2]["gold_loops"] and v4[3]["exact"] == 0.0
    assert M.strict_ok({"kind": "state", "solved": True, "label": "ok", "ended": 1.0, "total": 1.0})   # a right stop
    assert not M.strict_ok({"kind": "state", "solved": False, "label": "early_stop", "ended": 1.0})


def test_shortest_kept_answer_wins():
    g, texts, v4 = scored(["gold", "swapped", "padded"])
    long_gold = texts[0] + "\n"                               # same answer, a little longer
    best, n = M.keep_strict([v4[0], v4[1], v4[2]], [long_gold, texts[1], texts[2]], tokens=[120, 100, 90])
    assert n == 2 and best == 1                               # the padded one is shortest but never kept


def _sample(i, names, user=None, ended=None):
    g, texts, v4 = scored(names, ended)
    return {"i": i, "user": user or f"prompt {i}", "gold_v4": g, "texts": texts, "v4": v4,
            "ended": ended or [True] * len(names), "tokens": [0] * len(names), "source": "wired:x"}


def test_select_caps_easy_and_writes_failures():
    easy = [_sample(i, ["gold", "swapped"]) for i in range(10)]                 # every answer passes
    hard = [_sample(10 + i, ["gold", "padded", "dup"]) for i in range(3)]       # one passes
    fail = [_sample(20 + i, ["padded", "half"]) for i in range(2)]              # none passes
    rows, failures, rep = M.select_strict(easy + hard + fail, min_kept=0, seed=1)
    assert rep["strict_kept"] == 13 and rep["hard_kept"] == 3 and rep["equal_kept"] == 0
    assert rep["easy_kept"] == 1 and len(rows) == 4                              # 1 of 4 = 25%
    assert rep["easy_kept"] / len(rows) <= 0.25 + 1e-9
    assert all(r["messages"][0]["content"].startswith("prompt ") for r in rows)
    assert len(failures) == 5 and all(f["gold"]["flow"] and f["answers"] for f in failures)
    assert sum(len(f["answers"]) for f in failures) == rep["failed_answers"] == 3 * 2 + 2 * 2
    # make_own_fix turns them into G4 fix rows (its --samples format)
    import make_own_fix as OF
    fix = OF.from_samples(failures, CAT)
    assert fix and all(r["kind"] == "fix" and r["problems"] and r["flow"]["steps"] for r in fix)
    assert {r["label"] for r in fix} & {"extra_steps", "dup_block", "drop_job", "missing_steps"}


def test_fallback_equal_sequence_only_when_too_few():
    rows_ = [_sample(0, ["unwired", "padded"]), _sample(1, ["padded", "half"]), _sample(2, ["gold", "half"])]
    rows, _, rep = M.select_strict(rows_, min_kept=0)
    assert rep["strict_kept"] == 1 and rep["equal_kept"] == 0 and len(rows) == 1
    rows, _, rep = M.select_strict(rows_, min_kept=5)
    assert rep["equal_kept"] == 1                                 # the unwired answer: the gold's real sequence
    kept = {r["messages"][1]["content"] for r in rows}
    assert text(variants()["unwired"]).strip() in kept and text(variants()["padded"]).strip() not in kept
    g, _ = gold()
    v = M.score_v4(g, text(variants()["swapped"]), True, 0)
    assert not M.equal_ok(g, v, text(variants()["swapped"]))      # another order is not the equal sequence


def test_superset_rule_still_reachable():
    s = {"i": 0, "user": "u", "texts": ["a", "bb"],
         "scores": [{"kind": "flow", "valid": True, "recall": 1.0, "solved": False, "total": 0.8},
                    {"kind": "flow", "valid": False, "recall": 1.0, "solved": False, "total": 0.9}]}
    rows, rep = M.select_superset([s])
    assert len(rows) == 1 and rows[0]["messages"][1]["content"] == "a" and rep["easy_share"] == 0.3
    assert M.RULES == ("strict", "superset") and M.EASY_SHARE["strict"] == 0.25


def test_pairs_have_margin_label_and_anchors():
    samples = [_sample(i, ["gold", "padded", "half"]) for i in range(6)]          # chosen: the kept gold answer
    samples += [_sample(6 + i, ["unwired", "half"]) for i in range(4)]            # none kept: chosen is the gold
    sg, sgt = M.v4_gold_of(SHORT_REC, CAT)
    samples += [{"i": 20 + i, "user": f"short {i}", "gold_v4": sg, "gold_text": sgt, "texts": [sgt], "v4":
                 [M.score_v4(sg, sgt, True, 0)], "source": "single:x"} for i in range(6)]
    pairs, rep = M.make_pairs(samples, CAT, 14, seed=3)
    sp = [p for p in pairs if p["kind"] == "sample"]
    an = [p for p in pairs if p["kind"] == "anchor"]
    assert sp and an and rep["pairs"] == len(pairs) <= 14
    for p in pairs:
        assert p["chosen_R"] - p["rejected_R"] >= M.PAIR_MARGIN - 1e-9, p
        assert p["label"] not in (None, "ok") and p["chosen"] != p["rejected"] and p["prompt"]
    assert {p["chosen_from"] for p in sp} == {"kept", "gold"}
    assert 0.2 <= len(an) / len(pairs) <= 0.4, rep                                # about 30% short anchors
    assert all(p["short"] for p in an) and rep["anchor_short"] == len(an)
    assert M.is_short(sg) and not M.is_short(gold()[0])


def test_v4_gold_and_prompt_of_job_and_state_rows():
    seen = []

    def prompt_fn(request, existing=None, state=None):
        seen.append((request, existing, state))
        return request + ("\n" + state if state else "")
    job = dict(SHORT_REC, variables=[{"name": "files", "type": "List"}])
    g, gt = M.v4_gold_of(job, CAT)
    assert g["kind"] == "flow" and g["variables"] == job["variables"] and gt
    M.user_of(job, prompt_fn)
    assert seen[-1][1] == job["variables"] and seen[-1][2] is None
    state = {"kind": "continue", "request": REQUEST, "done": [copy.deepcopy(FLOW["steps"][:2])],
             "variables": [{"name": "files", "type": "List"}], "stop": False, "flow": copy.deepcopy(SHORT)}
    u = M.user_of(state, prompt_fn)
    assert "### Done so far" in u and seen[-1][2]
    g, _ = M.v4_gold_of(state, CAT)
    assert g["kind"] == "continue" and g["flow"]["steps"]
    stop = dict(state, stop=True, flow=None)
    g, gt = M.v4_gold_of(stop, CAT)
    assert g["stop"] and gt == V.STOP_TEXT
    v = M.score_v4(g, V.STOP_TEXT, True, 0)
    assert M.strict_ok(v) and not M.strict_ok(M.score_v4(g, text(SHORT), True, 0))
    assert M.v4_gold_of({"request": "x"}, CAT) == (None, None)


def test_pick_prompts_drops_test_close_and_repeats():
    class Leak:
        def ok(self, req):
            return "secret" not in req
    rows = [dict(SHORT_REC, request=f"move csv batch {i}") for i in range(5)] + [dict(SHORT_REC, request="secret")]
    rows += [dict(SHORT_REC, request="move csv batch 0"), {"request": "no flow here"}]
    d = tempfile.mkdtemp()
    f = os.path.join(d, "p.jsonl")
    with open(f, "w", encoding="utf-8") as fo:
        fo.write("\n".join(json.dumps(r) for r in rows))
    out = M.pick_prompts(d, [f], 10, 1, log=lambda *a: None, leak=Leak())
    assert len(out) == 5 and all("secret" not in r["request"] for r in out)


def test_rescore_fills_missing_scores():
    g, texts, _ = scored(["gold", "padded"])
    s = {"i": 0, "user": "u", "texts": texts, "gold_v4": g}
    assert M.rescore(s, "strict") and len(s["v4"]) == 2 and not M.rescore(s, "strict")
    s2 = {"i": 0, "user": "u", "texts": texts, "gold_v4": g}
    assert not M.rescore(s2, "superset") and "v4" not in s2           # the old rule needs no v4 scores ...
    assert M.rescore(s2, "superset", v4=True) and "v4" in s2           # ... unless pairs are asked for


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
    print(f"{len(tests) - failed}/{len(tests)} passed" if not failed else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
