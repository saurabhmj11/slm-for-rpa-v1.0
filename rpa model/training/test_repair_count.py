"""parse_answer's repair edit log and reward_v4's repair count r (notes/ROUND_4_PLAN.md B): a fully declared answer
has r = 0; an answer with undeclared reads has r > 0; given variables and the request's own inputs are not repairs;
the steps repair.session_fix would add count; parse_answer without the log is exactly as before.
Run: python test_repair_count.py   (or python -m pytest -q test_repair_count.py)"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ooa_format as F   # noqa: E402
import reward_v4 as V    # noqa: E402

CAT = V._cat()

FULL = {"kind": "TaskBot", "id": "copy_pdfs", "name": "Copy PDFs", "description": "Copy PDFs",
        "variables": [{"name": "in_folder", "type": "String", "direction": "input", "required": True},
                      {"name": "files", "type": "List", "direction": "local"},
                      {"name": "f", "type": "Any", "direction": "local"}],
        "steps": [{"id": "s1", "action": "ooa.file/list", "args": {"folder": "$in_folder"}, "out": {"files": "files"}},
                  {"id": "s2", "action": "core/loop", "args": {"iterator": "list", "over": "$files", "as": "f"},
                   "children": [{"id": "s3", "action": "ooa.file/copy", "args": {"source": "$f", "target": "D:\\b"}}]}]}


def text(flow, fmt=F.ANSWER_FULL):
    return F.render_flow_answer(flow, CAT, fmt)


def test_fully_declared_answer_has_no_repairs():
    edits = []
    ans = F.parse_answer(text(FULL), expand=True, catalog=CAT, edits=edits)
    assert edits == [] and ans["edits"] == [] and not ans.get("expanded")
    assert V.repair_count(text(FULL)) == 0


def test_undeclared_reads_are_repairs():
    bad = json.loads(json.dumps(FULL))
    bad["steps"][1]["args"]["over"] = "$file_list"           # nothing makes it, and it is not declared
    assert V.repair_count(text(bad)) == 1
    # the same in a compact answer: the expander declares it as an input, and the log says so
    edits = []
    F.parse_answer(text(bad, F.ANSWER_COMPACT), expand=True, catalog=CAT, edits=edits)
    reads = {e["name"] for e in edits if e["edit"] == "declare" and e["why"] == "read"}
    assert reads == {"in_folder", "file_list"}, edits
    assert {e["name"] for e in edits if e["edit"] == "declare" and e["why"] == "made"} == {"files", "f"}
    assert sum(e["edit"] == "step_id" for e in edits) == 3
    assert V.repair_count(text(bad, F.ANSWER_COMPACT), legit=["in_folder"]) == 1
    assert V.repair_count(text(bad, F.ANSWER_COMPACT), legit=[]) == 2      # with a gold that has no inputs
    assert V.repair_count(text(bad, F.ANSWER_COMPACT)) == 1                # no gold: a folder path is supplied


def test_compact_gold_inputs_and_given_names_are_not_repairs():
    compact = text(FULL, F.ANSWER_COMPACT)
    assert V.repair_count(compact, legit=["in_folder"]) == 0
    job = {"steps": FULL["steps"][1:]}                         # $files comes from the job before
    assert V.repair_count(text(job, F.ANSWER_COMPACT), given=["files"]) == 0
    assert V.repair_count(text(job, F.ANSWER_COMPACT)) == 1                # a loop over a list nobody made
    # a name declared up front as an input that nothing gives or makes is still a repair
    upfront = json.loads(json.dumps(job))
    upfront.update(variables=[{"name": "files", "type": "List", "direction": "input"},
                              {"name": "f", "type": "Any", "direction": "local"}], kind="TaskBot", id="j", name="J")
    upfront["steps"][0]["id"] = "s2"
    upfront["steps"][0]["children"][0]["id"] = "s3"
    assert V.repair_count(text(upfront)) == 1


def test_out_target_written_with_dollars_is_logged():
    edits = []
    F.parse_answer('Plan:\n1. List (ooa.file/list)\nFlow:\n{"steps":[{"action":"ooa.file/list","args":{"folder":"D:\\\\a"},'
                   '"out":{"files":"$files$"}}]}', expand=True, catalog=CAT, edits=edits)
    assert {"edit": "out_target", "from": "$files$", "to": "files"} in edits


def test_session_fix_steps_count():
    flow = {"steps": [{"action": "ooa.excel/write_cell", "args": {"cell": "A1", "value": "x"}}]}
    assert V.repair_count(text(flow, F.ANSWER_COMPACT)) >= 1      # the missing open step
    assert V.session_fixes(flow) >= 1


def test_default_parse_answer_unchanged():
    t = text(FULL, F.ANSWER_COMPACT)
    a = F.parse_answer(t, expand=True, catalog=CAT)
    b = F.parse_answer(t, expand=True, catalog=CAT, edits=[])
    assert "edits" not in a and {k: v for k, v in b.items() if k != "edits"} == a
    assert F.parse_answer("Question: which folder?") == F.parse_answer("Question: which folder?", edits=None)


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"test_repair_count: {n} tests passed")
