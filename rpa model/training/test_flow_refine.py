"""flow_refine: missing connect / to_records steps are added, loops that do nothing are removed or fixed.
Run: python -m pytest training/test_flow_refine.py (needs only the catalog)."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flow_refine as FR

CAT = {}
for line in open(os.path.join(HERE, "../data/catalog/catalog.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    CAT[e["id"]] = e


def acts(steps):
    return [s["action"] for s in FR._walk(steps)]


def test_loop_over_a_table_gets_to_records():
    f = {"variables": [{"name": "rows", "type": "Table", "direction": "local"}, {"name": "row", "type": "Any", "direction": "local"}],
         "steps": [{"id": "s1", "action": "ooa.csv/read", "args": {"path": "C:\\a.csv"}, "out": {"table": "rows"}},
                   {"id": "s2", "action": "core/loop", "args": {"iterator": "list", "over": "$rows", "as": "row"},
                    "children": [{"id": "s3", "action": "core/log", "args": {"message": "$row.name"}}]}]}
    notes = FR.refine(f, CAT)
    assert acts(f["steps"]) == ["ooa.csv/read", "ooa.datatable/to_records", "core/loop", "core/log"]
    assert f["steps"][2]["args"]["over"] == "$rows_records" and notes


def test_table_rows_iterator_is_left_alone():
    f = {"variables": [{"name": "rows", "type": "Table", "direction": "local"}],
         "steps": [{"id": "s2", "action": "core/loop", "args": {"iterator": "table_rows", "over": "$rows", "as": "row"},
                    "children": [{"id": "s3", "action": "core/log", "args": {"message": "$row.name"}}]}]}
    before = json.dumps(f)
    assert FR.refine(f, CAT) == [] and json.dumps(f) == before


def test_email_steps_get_a_connect_but_send_alone_does_not():
    f = {"variables": [], "steps": [{"id": "s1", "action": "ooa.email/list", "args": {"unread_only": True}, "out": {"table": "mails"}}]}
    FR.refine(f, CAT)
    assert acts(f["steps"])[0] == "ooa.email/connect"
    assert {"imap_host", "mail_user", "mail_password"} <= {v["name"] for v in f["variables"]}
    g = {"variables": [], "steps": [{"id": "s1", "action": "ooa.email/send", "args": {"to": "a@b.c", "subject": "x"}}]}
    assert FR.refine(g, CAT) == []


def test_connect_already_there_is_not_added_twice():
    f = {"variables": [], "steps": [{"id": "c", "action": "ooa.database/connect", "args": {"server": "s"}},
                                    {"id": "q", "action": "ooa.database/query", "args": {"sql": "select 1"}}]}
    assert FR.refine(f, CAT) == []


def test_loop_that_never_uses_its_item_is_kept_and_empty_if_removed():
    # removing the loop would drop a loop the request asked for (the plan check then rejects the flow)
    f = {"variables": [{"name": "files", "type": "List", "direction": "input"}],
         "steps": [{"id": "s1", "action": "core/loop", "args": {"iterator": "list", "over": "$files", "as": "f"},
                    "children": [{"id": "s2", "action": "ooa.email/send", "args": {"to": "a@b.c", "subject": "done"}}]},
                   {"id": "s3", "action": "core/if", "args": {"condition": "true"}, "children": []}]}
    FR.refine(f, CAT)
    assert acts(f["steps"]) == ["core/loop", "ooa.email/send"]


def test_the_only_input_used_inside_the_loop_becomes_the_item():
    f = {"variables": [{"name": "files", "type": "List", "direction": "input"},
                       {"name": "source_path", "type": "String", "direction": "input"},
                       {"name": "archive", "type": "String", "direction": "input"}],
         "steps": [{"id": "s0", "action": "core/log", "args": {"message": "$archive"}},
                   {"id": "s1", "action": "core/loop", "args": {"iterator": "list", "over": "$files", "as": "f"},
                    "children": [{"id": "s2", "action": "ooa.file/move", "args": {"source": "$source_path", "target": "$archive"}}]}]}
    FR.refine(f, CAT)
    assert f["steps"][1]["children"][0]["args"] == {"source": "$f", "target": "$archive"}


def test_no_connect_is_added_to_a_part_or_when_one_is_already_in_the_flow():
    part = {"variables": [], "steps": [{"id": "s1", "action": "ooa.email/mark", "args": {}}]}
    assert FR.refine(part, CAT, connects=False) == []
    later = {"variables": [], "steps": [{"id": "s1", "action": "core/loop", "args": {"iterator": "times", "count": 2},
                                         "children": [{"id": "s2", "action": "ooa.email/mark", "args": {}}]},
                                        {"id": "s3", "action": "ooa.email/connect", "args": {"imap_host": "h", "user": "u"}}]}
    assert FR.refine(later, CAT) == []


def test_loop_using_a_lookalike_input_uses_the_item_instead():
    f = {"variables": [{"name": "invoices", "type": "List", "direction": "input"},
                       {"name": "invoice_path", "type": "String", "direction": "input"},
                       {"name": "invoice", "type": "String", "direction": "local"}],
         "steps": [{"id": "s1", "action": "core/loop", "args": {"iterator": "list", "over": "$invoices", "as": "invoice"},
                    "children": [{"id": "s2", "action": "ooa.file/move", "args": {"source": "$invoice_path", "target": "D:\\done"}}]}]}
    FR.refine(f, CAT)
    assert f["steps"][0]["children"][0]["args"]["source"] == "$invoice"
    assert "invoice_path" not in {v["name"] for v in f["variables"]}


def test_loop_inside_a_loop_over_the_same_list_is_collapsed():
    inner = {"id": "s2", "action": "core/loop", "args": {"iterator": "list", "over": "$files", "as": "f"},
             "children": [{"id": "s3", "action": "core/log", "args": {"message": "$f"}}]}
    f = {"variables": [{"name": "files", "type": "List", "direction": "input"}],
         "steps": [{"id": "s1", "action": "core/loop", "args": {"iterator": "list", "over": "$files", "as": "g"}, "children": [inner]}]}
    FR.refine(f, CAT)
    assert acts(f["steps"]) == ["core/loop", "core/log"]


def _read_dedupe(out_tbl):
    return [{"id": "a", "action": "ooa.csv/read", "args": {"path": "C:\\t.csv"}, "out": {"table": "t"}},
            {"id": "b", "action": "ooa.datatable/remove_duplicates", "args": {"table": "$t"}, "out": {"table": out_tbl}}]


def test_a_block_written_twice_in_a_row_is_removed():
    steps = _read_dedupe("clean") + [dict(x, id=x["id"] + "2") for x in _read_dedupe("clean")] + \
        [{"id": "w", "action": "ooa.csv/write", "args": {"table": "$clean", "path": "C:\\o.csv"}}]
    f = {"variables": [], "steps": steps}
    notes = FR.refine(f, CAT)
    assert acts(f["steps"]) == ["ooa.csv/read", "ooa.datatable/remove_duplicates", "ooa.csv/write"]
    assert any("written twice" in n for n in notes)


def test_a_repeat_whose_own_output_is_used_later_is_kept():
    steps = _read_dedupe("clean") + [dict(x, id=x["id"] + "2") for x in _read_dedupe("clean2")] + \
        [{"id": "w", "action": "ooa.csv/write", "args": {"table": "$clean2", "path": "C:\\o.csv"}}]
    f = {"variables": [], "steps": steps}
    FR.refine(f, CAT)
    assert len(acts(f["steps"])) == 5                       # removing it would break $clean2


def test_same_action_with_other_inputs_is_not_a_repeat():
    s1 = {"id": "a", "action": "ooa.file/copy", "args": {"source": "C:\\a.txt", "target": "D:\\"}}
    s2 = {"id": "b", "action": "ooa.file/copy", "args": {"source": "C:\\b.txt", "target": "D:\\"}}
    f = {"variables": [], "steps": [s1, s2]}
    FR.refine(f, CAT)
    assert len(f["steps"]) == 2


def test_a_pure_repeat_inside_a_loop_is_removed_but_a_side_effect_is_kept():
    get = {"id": "g", "action": "ooa.file/get_name", "args": {"path": "$f"}, "out": {"name": "nm"}}
    move = {"id": "m", "action": "ooa.file/move", "args": {"source": "$f", "target": "D:\\done"}}
    loop = {"id": "l", "action": "core/loop", "args": {"iterator": "list", "over": "$files", "as": "f"},
            "children": [get, dict(get, id="g2"), move, dict(move, id="m2")]}
    f = {"variables": [{"name": "files", "type": "List", "direction": "input"}], "steps": [loop]}
    FR.refine(f, CAT)
    assert acts(f["steps"]) == ["core/loop", "ooa.file/get_name", "ooa.file/move", "ooa.file/move"]


def test_a_copy_writing_a_flow_output_is_kept():
    s1 = {"id": "a", "action": "ooa.pdf/extract_text", "args": {"path": "$p"}, "out": {"text": "t"}}
    s2 = dict(s1, id="b", out={"text": "result"})
    f = {"variables": [{"name": "p", "type": "String", "direction": "input"},
                       {"name": "result", "type": "String", "direction": "output"}], "steps": [s1, s2]}
    FR.refine(f, CAT)
    assert len(f["steps"]) == 2                              # different outputs: not a copy


def test_counters_key_presses_and_branches_are_never_repeats():
    inc = {"id": "i", "action": "ooa.number/increment", "args": {"value": "$n"}, "out": {"result": "n"}}
    keys = {"id": "k", "action": "ooa.desktop/press_keys", "args": {"keys": "{DOWN}"}}
    log = {"id": "lg", "action": "core/log", "args": {"message": "x"}}
    if1 = {"id": "c1", "action": "core/if", "args": {"condition": "$n > 1"}, "children": [log]}
    if2 = {"id": "c2", "action": "core/if", "args": {"condition": "$n > 1"}, "else": [dict(log, id="lg2")]}
    for pair in ([inc, dict(inc, id="i2")], [keys, dict(keys, id="k2")], [if1, if2]):
        f = {"variables": [{"name": "n", "type": "Number", "direction": "local"}], "steps": [dict(x) for x in pair]}
        FR.refine(f, CAT)
        assert len(f["steps"]) == 2, pair[0]["action"]


def test_no_repeat_removal_inside_a_part():
    steps = _read_dedupe("clean") + [dict(x, id=x["id"] + "2") for x in _read_dedupe("clean")]
    f = {"variables": [], "steps": steps}
    FR.refine(f, CAT, connects=False)                         # one part of a flow built in parts
    assert len(f["steps"]) == 4


if __name__ == "__main__":                  # runs without pytest too: python training/test_flow_refine.py
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"ALL {len(tests)} REFINER TESTS PASSED")
