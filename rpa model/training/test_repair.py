"""Tests for repair.py. Run: python test_repair.py"""
import copy, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repair

CAT = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "..", "data", "catalog", "catalog.jsonl"), encoding="utf-8")}


def flow(variables, steps):
    return {"kind": "TaskBot", "id": "t", "name": "t", "description": "d", "variables": variables, "steps": steps}


def test_variable_names_with_spaces():
    f, notes = repair.repair(flow(
        [{"name": "url", "type": "String", "direction": "input"}, {"name": " page", "type": "Any", "direction": "local"},
         {"name": "page", "type": "Any", "direction": "local"}],
        [{"id": "s1", "action": "ooa.browser/open", "description": "o", "args": {"url": "$url"}, "out": {"session": " page"}},
         {"id": "s2", "action": "ooa.browser/close", "description": "c", "args": {"session": "${ page}"}}]), CAT)
    assert [v["name"] for v in f["variables"]] == ["url", "page"], f["variables"]       # duplicate merged
    assert f["steps"][0]["out"]["session"] == "page" and f["steps"][1]["args"]["session"] == "${page}", f["steps"]


def test_unknown_fixed_setting_dropped_data_key_kept():
    f, _ = repair.repair(flow([{"name": "url", "type": "String", "direction": "input"}],
        [{"id": "s1", "action": "ooa.browser/open", "description": "o", "args": {"url": "$url", "header": True, "zzz_data": "$url"}}]), CAT)
    args = f["steps"][0]["args"]
    assert "header" not in args and "zzz_data" in args, args




def test_missing_open_step_added():
    f, notes = repair.repair(flow([], [{"id": "s1", "action": "ooa.excel/row_count", "description": "n",
                                        "out": {"count": "count"}}]), CAT)
    assert [s["action"] for s in f["steps"]] == ["ooa.excel/open", "ooa.excel/row_count"], f["steps"]
    assert f["steps"][0]["args"] == {"path": "$workbook_path"} and any(v["name"] == "workbook_path" for v in f["variables"])
    assert len({s["id"] for s in f["steps"]}) == 2 and any("missing" in n for n in notes), notes


def test_open_step_not_added_when_already_open():
    steps = [{"id": "s1", "action": "ooa.excel/open", "description": "o", "args": {"path": "$p"}},
             {"id": "s2", "action": "ooa.excel/row_count", "description": "n"}]
    f, notes = repair.repair(flow([{"name": "p", "type": "String", "direction": "input"}], steps), CAT)
    assert [s["action"] for s in f["steps"]] == ["ooa.excel/open", "ooa.excel/row_count"] and not notes, notes


def test_missing_save_added_before_close():
    steps = [{"id": "s1", "action": "ooa.excel/open", "description": "o", "args": {"path": "$p"}},
             {"id": "s2", "action": "ooa.excel/write_table", "description": "w", "args": {"table": "$t"}},
             {"id": "s3", "action": "ooa.excel/close", "description": "c"}]
    f, notes = repair.repair(flow([{"name": "p", "type": "String", "direction": "input"},
                                   {"name": "t", "type": "Table", "direction": "input"}], steps), CAT)
    assert [s["action"].split("/")[1] for s in f["steps"]] == ["open", "write_table", "save", "close"], f["steps"]


def test_no_save_when_only_reading_or_already_saved():
    read = [{"id": "s1", "action": "ooa.excel/open", "description": "o", "args": {"path": "$p"}},
            {"id": "s2", "action": "ooa.excel/get_all_cells", "description": "r"}]
    f, notes = repair.repair(flow([{"name": "p", "type": "String", "direction": "input"}], read), CAT)
    assert len(f["steps"]) == 2 and not notes, notes
    saved = [{"id": "s1", "action": "ooa.word/open", "description": "o", "args": {"path": "$p"}},
             {"id": "s2", "action": "ooa.word/add_paragraph", "description": "a", "args": {"text": "$p"}},
             {"id": "s3", "action": "ooa.word/close", "description": "c", "args": {"save": True}}]
    f, notes = repair.repair(flow([{"name": "p", "type": "String", "direction": "input"}], saved), CAT)
    assert len(f["steps"]) == 3 and not notes, notes


def _containers(inner):
    """One copy of `inner` (a list of steps) in every kind of container body of flow.v1.json."""
    c = lambda: json.loads(json.dumps(inner))
    return [
        {"id": "if1", "action": "core/if", "args": {"condition": "$p"}, "children": [],
         "elseIf": [{"condition": "$p", "children": c()}]},
        {"id": "sw", "action": "core/switch", "args": {"value": "$p"},
         "cases": [{"values": ["a"], "children": c()}], "default": c()},
        {"id": "sm", "action": "core/state_machine", "states": [
            {"name": "start", "entry": c(), "transitions": [{"to": "end", "steps": c()}]},
            {"name": "end", "final": True}]}]


def test_walk_reaches_switch_state_machine_and_else_if():
    steps = _containers([{"id": "x", "action": "core/log"}])
    assert [s["action"] for s in repair.walk(steps)].count("core/log") == 5, list(repair.walk(steps))


def test_typos_fixed_inside_switch_state_machine_and_else_if():
    f, notes = repair.repair(flow([{"name": "p", "type": "String", "direction": "input"}], _containers(
        [{"id": "x", "action": "ooa.file/read_txt", "description": "r", "args": {"pth": "$p"}}])), CAT)
    inner = [s for s in repair.walk(f["steps"]) if not s["action"].startswith("core/")]
    assert len(inner) == 5 and all(s["action"] == "ooa.file/read_text" and s["args"] == {"path": "$p"} for s in inner), inner
    assert len([n for n in notes if "-> ooa.file/read_text" in n]) == 5, notes


def test_open_and_save_added_inside_switch_case_and_state():
    steps = [{"id": "sw", "action": "core/switch", "args": {"value": "$p"}, "cases": [{"values": ["a"], "children": [
        {"id": "s1", "action": "ooa.excel/row_count", "description": "n"}]}]},
             {"id": "sm", "action": "core/state_machine", "states": [{"name": "only", "final": True, "entry": [
                 {"id": "w1", "action": "ooa.word/open", "description": "o", "args": {"path": "$p"}},
                 {"id": "w2", "action": "ooa.word/add_paragraph", "description": "a", "args": {"text": "$p"}}]}]}]
    f, notes = repair.repair(flow([{"name": "p", "type": "String", "direction": "input"}], steps), CAT)
    case = f["steps"][0]["cases"][0]["children"]
    assert [s["action"] for s in case] == ["ooa.excel/open", "ooa.excel/row_count"], case
    assert [s["action"] for s in f["steps"]][-1] == "ooa.word/save", f["steps"]     # the save goes at the end of the flow
    assert any("ooa.excel/open" in n for n in notes) and any("ooa.word/save" in n for n in notes), notes



def test_add_closers_ends_sessions_where_they_started_and_only_at_serving():
    loop = [{"id": "l", "action": "core/loop", "args": {"items": "$files", "as": "f"},
             "children": [{"id": "o", "action": "ooa.excel/open", "args": {"path": "$f", "session": "wb"}},
                          {"id": "r", "action": "ooa.excel/read_range", "args": {"session": "wb"}}]},
            {"id": "c", "action": "ooa.email/connect", "args": {}},
            {"id": "m", "action": "ooa.email/send", "args": {}}]
    f = {"steps": copy.deepcopy(loop)}
    notes = repair.add_closers(f, CAT)
    assert f["steps"][0]["children"][-1] == {"id": "end_excel", "action": "ooa.excel/close",
                                             "description": CAT["ooa.excel/close"]["description"][:140].rstrip("."),
                                             "args": {"session": "wb"}}                # inside the loop, same session
    assert f["steps"][-1]["action"] == "ooa.email/disconnect" and len(notes) == 2
    again = copy.deepcopy(f)
    assert repair.add_closers(again, CAT) == [] and again == f                          # nothing twice
    closed = {"steps": [{"id": "a", "action": "ooa.excel/open", "args": {}},
                        {"id": "b", "action": "ooa.excel/close", "args": {}}]}
    assert repair.add_closers(closed, CAT) == [] and len(closed["steps"]) == 2
    # repair() itself (training data, rewards) never adds them: only the server calls add_closers
    f2, _ = repair.repair({"variables": [], "steps": copy.deepcopy(loop)}, CAT)
    assert not any(s.get("action") in ("ooa.excel/close", "ooa.email/disconnect") for s in repair.walk(f2["steps"]))



def test_add_closers_leaves_a_session_used_outside_its_branch_and_counts_the_default_session_once():
    branch = {"steps": [{"id": "i", "action": "core/if", "args": {"condition": "$x"},
                         "children": [{"id": "o", "action": "ooa.excel/open", "args": {"path": "$p"}}]},
                        {"id": "r", "action": "ooa.excel/row_count", "args": {}}]}
    assert repair.add_closers(branch, CAT) == []                     # closing in the branch would end it too early
    named = {"steps": [{"id": "a", "action": "ooa.excel/open", "args": {"path": "$p", "session": "excel"}},
                       {"id": "b", "action": "ooa.excel/open", "args": {"path": "$q"}}]}
    assert len(repair.add_closers(named, CAT)) == 1                  # "excel" is the default session: one close
    sub = {"steps": [{"id": "a", "action": "ooa.excel/open", "args": {"path": "$p"}}],
           "subflows": [{"name": "x", "steps": [{"id": "c", "action": "ooa.excel/close", "args": {}}]}]}
    assert repair.add_closers(sub, CAT) == []                        # closed in a subflow already


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("ALL PASS")
