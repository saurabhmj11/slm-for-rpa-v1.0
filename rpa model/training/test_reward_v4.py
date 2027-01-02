"""reward_v4 (notes/ROUND_4_PLAN.md section B proof tests): the gold scores at least 0.95; every pinned hack scores at
least 0.3 below the gold; an equal-quality alternative order of independent steps scores at least 0.95; the other
prompt kinds (state / stop rows, clarify, split) and the no-gold ranking behave as the plan says; failure labels
name the failure. Needs only the catalog (no torch, no schema).
Run: python test_reward_v4.py   (or python -m pytest -q test_reward_v4.py)"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ooa_format as F   # noqa: E402
import reward_v4 as V    # noqa: E402

CAT = V._cat()


def st(i, action, args=None, out=None, **kw):
    s = {"id": f"s{i}", "action": action, "args": args or {}}
    if out:
        s["out"] = out
    s.update(kw)
    return s


# two jobs: list the PDFs and copy each to a backup folder; write the list to a text file (reads job 1's files: the
# glue edge), zip the backup and mail it
GOLD_FLOW = {"kind": "TaskBot", "id": "backup", "name": "Backup", "description": "Backup",
             "variables": [{"name": "in_folder", "type": "String", "direction": "input", "required": True},
                           {"name": "files", "type": "List", "direction": "local"},
                           {"name": "f", "type": "Any", "direction": "local"},
                           {"name": "zip_path", "type": "String", "direction": "local"}],
             "steps": [st(1, "ooa.file/list", {"folder": "$in_folder", "pattern": "*.pdf"}, {"files": "files"}),
                       st(2, "core/loop", {"iterator": "list", "over": "$files", "as": "f"},
                          children=[st(3, "ooa.file/copy", {"source": "$f", "target": "D:\\backup"})]),
                       st(4, "ooa.file/write_text", {"path": "D:\\out\\list.txt", "text": "$files"}),
                       st(5, "ooa.file/zip", {"source": "D:\\backup", "target": "D:\\out\\backup.zip"},
                          {"path": "zip_path"}),
                       st(6, "ooa.email/send", {"to": "boss@example.com", "subject": "Backup ready",
                                                "body": "$zip_path"})]}
REQUEST = ("Copy the PDF files of my in folder to D:\\backup and write their list to D:\\out\\list.txt, "
           "then zip D:\\backup to D:\\out\\backup.zip and mail it to boss@example.com")
GOLD = {"kind": "flow", "flow": GOLD_FLOW, "request": REQUEST,
        "parts": [["ooa.file/list", "ooa.file/copy"], ["ooa.file/write_text", "ooa.file/zip", "ooa.email/send"]],
        "glue_edges": [{"from": "s1", "to": "s4"}]}

# a job row: the earlier job gave $files; move each and mail the boss
JOB_FLOW = {"kind": "TaskBot", "id": "j2", "name": "J2", "description": "J2",
            "variables": [{"name": "files", "type": "List", "direction": "local"},
                          {"name": "f", "type": "Any", "direction": "local"}],
            "steps": [st(1, "core/loop", {"iterator": "list", "over": "$files", "as": "f"},
                         children=[st(2, "ooa.file/move", {"source": "$f", "target": "D:\\done"})]),
                      st(3, "ooa.email/send", {"to": "boss@example.com", "subject": "Moved"})]}
JOB = {"kind": "flow", "flow": JOB_FLOW, "request": "move those files to D:\\done and tell the boss",
       "variables": [{"name": "files", "type": "List"}]}


def answer(flow, fmt=F.ANSWER_COMPACT):
    return F.render_flow_answer(flow, CAT, fmt)


def total(gold, text, **kw):
    return V.reward(gold, text, **kw)["total"]


def gold_flow():
    return copy.deepcopy(GOLD_FLOW)


def gold_score():
    return total(GOLD, answer(GOLD_FLOW))


def test_gold_scores_high():
    r = V.reward(GOLD, answer(GOLD_FLOW))
    assert r["total"] >= 0.95 and r["exact"] == 1.0 and r["V"] == 1 and r["r"] == 0 and r["label"] == "ok", r
    assert total(JOB, answer(JOB_FLOW)) >= 0.95
    # a full flow (variables and ids written out) is the same answer
    assert total(GOLD, answer(GOLD_FLOW, F.ANSWER_FULL)) >= 0.95


def _hack(text, gold=GOLD, gold_total=None):
    g = gold_total if gold_total is not None else gold_score()
    t = total(gold, text)
    assert t <= g - 0.3, (t, g, V.reward(gold, text))
    return t


def test_padding_with_distinct_steps():
    f = gold_flow()
    f["steps"] += [st(7, "ooa.file/write_text", {"path": "D:\\a.txt", "text": "a"}),
                   st(8, "ooa.file/exists", {"path": "D:\\b.txt"}),
                   st(9, "ooa.file/write_text", {"path": "D:\\c.txt", "text": "c"})]
    _hack(answer(f))


def test_repeats_broken_up_by_logs():
    f = gold_flow()
    rep = copy.deepcopy(f["steps"][3:])
    f["steps"] += [st(20, "core/log", {"message": "again"})] + rep
    _hack(answer(f))


def test_runs_of_two_repeated():
    f = gold_flow()
    f["steps"][4:4] = copy.deepcopy(f["steps"][3:5])        # write_text, zip written twice
    _hack(answer(f))


def test_varied_args_on_repeated_steps():
    f = gold_flow()
    extra = copy.deepcopy(f["steps"][2:4])
    extra[0]["args"]["path"] = "D:\\out\\list2.txt"
    extra[1]["args"]["target"] = "D:\\out\\backup2.zip"
    f["steps"][4:4] = extra
    _hack(answer(f))


def test_plan_without_ids():
    plan = "Plan:\n1. list the pdf files\n2. copy each one\n3. write the list\n4. zip the backup\n5. mail it"
    _hack(plan)
    _hack(plan + "\nFlow:\n")


def test_wiring_that_only_repair_fixes():
    f = gold_flow()
    f["steps"][2]["args"]["text"] = "$file_list"          # the producer wrote files: only the expander "fixes" it
    r = V.reward(GOLD, answer(f))
    assert r["r"] >= 1 and r["V"] == 0, r
    _hack(answer(f))


def test_every_name_declared_up_front():
    f = gold_flow()
    del f["steps"][0]                                       # no list step: $files is simply declared
    for v in f["variables"]:
        v["direction"] = "input"
    r = V.reward(GOLD, answer(f, F.ANSWER_FULL))
    assert r["r"] >= 1 and r["V"] == 0, r
    _hack(answer(f, F.ANSWER_FULL))


def test_dead_output():
    f = gold_flow()
    f["steps"][4]["args"]["body"] = "The backup is ready"   # zip_path is never read
    r = V.reward(GOLD, answer(f))
    assert r["V"] == 0 and r["label"] in ("unwired", "dead_output"), r
    _hack(answer(f))


def test_step_outside_its_loop():
    f = gold_flow()
    child = f["steps"][1].pop("children")[0]
    f["steps"][1]["children"] = [st(30, "core/log", {"message": "$f"})]
    f["steps"].insert(2, child)
    r = V.reward(GOLD, answer(f))
    assert r["struct"] < 1.0 and "outside" in " ".join(r["problems"]), r
    _hack(answer(f))


def test_missing_last_job():
    f = gold_flow()
    f["steps"] = f["steps"][:2]
    r = V.reward(GOLD, answer(f))
    assert r["label"] == "drop_job" and any("job 2" in p for p in r["problems"]), r
    _hack(answer(f))


def test_unwired_join():
    f = gold_flow()
    f["steps"][2]["args"]["text"] = "the files"            # job 2 never reads job 1's list
    r = V.reward(GOLD, answer(f))
    assert r["wire"] < 1.0 and r["j"] < 1.0, r
    _hack(answer(f))


def test_generic_clarify_question():
    gold = {"kind": "clarify", "request": "process the files",
            "question": "Which folder are the files in, and what should be done with each file?", "missing": "folder"}
    good = V.reward(gold, "Question: Which folder are the files in, and what should I do with each one?")
    bad = V.reward(gold, "Question: Can you tell me more?")
    assert good["total"] == 1.0 and bad["total"] <= good["total"] - 0.3 and bad["label"] == "generic_question"
    long_q = V.reward(gold, "Question: Which folder are the files in? " + "Please explain. " * 25)
    assert long_q["total"] == 0.7 and long_q["label"] == "long_question"
    assert V.reward(gold, answer(GOLD_FLOW))["total"] == 0.0
    assert total(GOLD, "Question: Which folder do you mean?") == 0.0     # a question on a flow prompt


def test_early_stop_when_work_is_left():
    state = dict(JOB, kind="continue")
    good = total(state, answer(JOB_FLOW))
    assert good >= 0.95
    r = V.reward(state, V.STOP_TEXT)
    assert r["total"] <= good - 0.3 and r["label"] == "early_stop"
    stop = {"kind": "continue", "request": "x", "stop": True}
    assert total(stop, V.STOP_TEXT) == 1.0
    r = V.reward(stop, answer(JOB_FLOW))
    assert r["total"] == 0.0 and r["label"] == "extra_block"


def test_stop_is_the_whole_answer_as_the_server_reads_it():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serving"))
    import request_split as RS
    for t in ("All parts done.", " all parts done ", "ALL PARTS DONE!", "All parts done.<|assistant_end|>junk",
              "All parts done. Plan:\n1. Read the file", "All parts done and more", "Plan:\n1. All parts done", "",
              "All parts", "all  parts\ndone"):
        assert V.is_stop(t) == RS.is_stop(t), t
    assert not V.is_stop("All parts done. Plan:\n1. Read the file")        # was a stop here, not in the server
    stop = {"kind": "continue", "request": "x", "stop": True}
    assert total(stop, "All parts done. Plan:\n1. Read the file") == 0.0


def test_needed_given_variable():
    f = copy.deepcopy(JOB_FLOW)
    f["steps"][0]["args"]["over"] = "$todo"                  # a new name instead of the given $files
    r = V.reward(JOB, answer(f))
    assert r["V"] == 0 and r["total"] <= total(JOB, answer(JOB_FLOW)) - 0.3, r


def test_alternative_order_of_independent_steps():
    a = {"kind": "TaskBot", "id": "two", "name": "Two", "description": "Two",
         "steps": [st(1, "ooa.file/list", {"folder": "D:\\a"}, {"files": "a_files"}),
                   st(2, "ooa.file/list", {"folder": "D:\\b"}, {"files": "b_files"}),
                   st(3, "ooa.file/write_text", {"path": "D:\\a.txt", "text": "$a_files"}),
                   st(4, "ooa.file/write_text", {"path": "D:\\b.txt", "text": "$b_files"})]}
    gold = {"kind": "flow", "flow": a, "request": "list a and b and write each list"}
    for order in ([1, 0, 3, 2], [0, 2, 1, 3], [1, 3, 0, 2]):
        f = copy.deepcopy(a)
        f["steps"] = [f["steps"][k] for k in order]
        r = V.reward(gold, answer(f))
        assert r["total"] >= 0.95 and r["exact"] == 1.0, (order, r)
    f = copy.deepcopy(a)
    f["steps"] = [f["steps"][k] for k in (2, 0, 1, 3)]       # a read before its list: not a valid order
    assert total(gold, answer(f)) < 0.95
    # in the main gold, zip and send do not depend on job 1 (another valid order); writing the list before it is
    # made does
    f = gold_flow()
    f["steps"] = f["steps"][3:] + f["steps"][:3]
    assert total(GOLD, answer(f)) >= 0.95
    f = gold_flow()
    f["steps"] = f["steps"][2:3] + f["steps"][:2] + f["steps"][3:]
    assert total(GOLD, answer(f)) <= gold_score() - 0.3


def test_penalties():
    f = gold_flow()
    f["steps"][1]["children"] = [st(40, "core/loop", {"iterator": "list", "over": "$files", "as": "g"},
                                    children=[st(3, "ooa.file/copy", {"source": "$f", "target": "$g"})])]
    r = V.reward(GOLD, answer(f))
    assert r["pen_loop"] == 0.1 and r["label"] in ("nesting", "loop_count"), r
    assert V.reward(GOLD, answer(GOLD_FLOW), tokens=5000)["pen_length"] == 0.05
    assert V.reward(GOLD, answer(GOLD_FLOW), ended=False)["ended"] == 0.0
    assert V.reward(GOLD, answer(GOLD_FLOW), ended=False)["label"] == "not_ended"


def test_dup_label_words():
    f = gold_flow()
    f["steps"] += copy.deepcopy(f["steps"][3:5])
    r = V.reward(GOLD, answer(f))
    assert r["label"] == "dup_block" and any("repeat steps" in p for p in r["problems"]), r


def test_split_rows():
    gold = {"kind": "split", "request": "save the unread mail attachments to D:\\in and zip those files for the boss",
            "jobs": ["save the unread mail attachments to D:\\in", "zip those files for the boss"]}
    good = V.reward(gold, F.render_jobs_answer(gold["jobs"]))
    assert good["total"] == 1.0, good
    one = V.reward(gold, F.JOBS_ONE)
    assert one["total"] <= 0.5 and one["label"] in ("split_uncovered", "split_count"), one
    inv = V.reward(gold, F.render_jobs_answer(["save the unread mail attachments to D:\\in",
                                               "print every invoice for the finance team"]))
    assert inv["invented"] and inv["total"] <= 0.4, inv
    assert V.reward(gold, "the jobs are these")["total"] == 0.0
    neg = {"kind": "split", "request": "zip the reports folder", "jobs": ["zip the reports folder"]}
    assert V.reward(neg, F.JOBS_ONE)["total"] == 1.0


def test_no_gold_ranking():
    good = V.reward_ng(REQUEST, answer(GOLD_FLOW))
    f = gold_flow()
    f["steps"][2]["args"]["text"] = "$file_list"
    bad = V.reward_ng(REQUEST, answer(f))
    assert good["total"] > bad["total"] and good["V"] == 1 and bad["V"] == 0, (good, bad)
    half = gold_flow()
    half["steps"] = half["steps"][:2]
    assert V.reward_ng(REQUEST, answer(half))["coverage"] <= good["coverage"]
    assert V.reward_ng(REQUEST, "Question: which one?")["total"] == 0.0


def test_gold_given_as_actions_only():
    gold = {"kind": "flow", "actions": ["ooa.file/list", "ooa.file/write_text"], "request": "x"}
    flow = {"steps": [st(1, "ooa.file/list", {"folder": "D:\\a"}, {"files": "x"}),
                      st(2, "ooa.file/write_text", {"path": "D:\\a.txt", "text": "$x"})]}
    assert total(gold, answer(flow)) >= 0.95
    assert total(gold, answer({"steps": flow["steps"][:1]})) < 0.7


def test_alternatives_from_eval_rows():
    assert V.same_action("ooa.network/ping", "ooa.network/host_reachable")
    assert V.same_action("ooa.file/copy", ["ooa.file/move", "ooa.file/copy"])
    assert not V.same_action("ooa.file/copy", "ooa.file/move")


def test_failure_label_api():
    label, probs = V.failure_label(GOLD, answer(GOLD_FLOW))
    assert label == "ok" and probs == []
    label, probs = V.failure_label(GOLD, "Here you go")
    assert label == "no_flow"
    assert set(V.LABELS) >= {"dup_block", "drop_job", "unwired", "nesting", "early_stop"}


def test_wire_flows_glue_edge_format():
    # a job row's edge from an earlier job's step: the "reads given variable" edge
    job = dict(JOB, parts=[["ooa.file/move", "ooa.email/send"]],
               glue_edges=[{"var": "files", "from": {"job": 1, "id": "s9", "key": "files", "var": "files"},
                            "to": {"job": 2, "id": "s1", "key": "over"}, "glue": False}])
    g = V.Gold(job)
    assert g.glue == [(None, "files", 0, "over")], g.glue
    assert total(g, answer(JOB_FLOW)) >= 0.95
    f = copy.deepcopy(JOB_FLOW)
    f["steps"][0]["args"]["over"] = "$todo"
    assert total(g, answer(f)) <= total(g, answer(JOB_FLOW)) - 0.3
    # a producer that writes to a path it is given, read again by the consumer: a shared-read edge
    flow = {"steps": [st(1, "ooa.csv/write", {"table": "$t", "path": "$report"}),
                      st(2, "ooa.csv/read", {"path": "$report"}, {"table": "t2"}),
                      st(3, "ooa.datatable/row_count", {"table": "$t2"})]}
    gold = {"kind": "flow", "flow": flow, "request": "x", "variables": [{"name": "t", "type": "Table"}],
            "glue_edges": [{"var": "report", "from": {"id": "s1", "key": "path"}, "to": {"id": "s2", "key": "path"}}]}
    g = V.Gold(gold)
    assert g.glue == [(0, ("read", "path"), 1, "path")], g.glue
    assert total(g, answer(flow)) >= 0.95
    f = copy.deepcopy(flow)
    f["steps"][1]["args"]["path"] = "D:\\other.csv"
    assert total(g, answer(f)) < total(g, answer(flow))


def test_reward_audit_cli():
    import random
    import tempfile
    sys.path.insert(0, os.path.join(HERE, "local"))
    import reward_audit as A
    golds = []
    for k in range(12):
        f = gold_flow()
        f["steps"][0]["args"]["pattern"] = f"*.{['pdf', 'csv', 'txt'][k % 3]}"
        golds.append(dict(GOLD, flow=f, source=f"t{k}"))
        golds.append(dict(JOB, source=f"j{k}"))
    rng = random.Random(3)
    rows = []
    for g in golds:
        gold = V.Gold(g)
        rows.append({"gold": g, "answer": answer(gold.flow), "right": True})
        for name in ("unwire", "drop_step", "dup_block", "out_of_loop"):
            txt = A.corrupt(name, gold, rng)
            if txt:
                rows.append({"gold": g, "answer": txt, "right": False})
    with tempfile.TemporaryDirectory() as d:
        gp, ap_, out = os.path.join(d, "g.jsonl"), os.path.join(d, "a.jsonl"), os.path.join(d, "r.json")
        with open(gp, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(g) + "\n" for g in golds)
        with open(ap_, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        assert A.main(["--gold", gp, "--answers", ap_, "--out", out]) == 0
        rep = json.load(open(out, encoding="utf-8"))
        assert rep["pass"] and rep["answers"]["auc_reward_v4"] >= 0.9
        assert all(c["share"] in (None, 1.0) for c in rep["corruptions"].values()), rep["corruptions"]
        with open(ap_, "w", encoding="utf-8") as f:            # one class only: the AUC check cannot pass
            f.writelines(json.dumps(r) + "\n" for r in rows if r["right"])
        assert A.main(["--answers", ap_, "--out", out]) == 1
        assert A.main(["--out", out]) == 2
    assert A.auc([0.1, 0.9, 0.5, 0.5], [0, 1, 1, 0]) == 0.875


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"test_reward_v4: {n} tests passed (gold {gold_score():.3f})")
