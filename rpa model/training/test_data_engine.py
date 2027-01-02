"""data_engine: failures are read from eval_pc's per-request results, pairs and families are counted, right answers
add nothing. Run: python -m pytest training/test_data_engine.py   (standard library only)"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data_engine as DE  # noqa: E402


def test_failures_missing_actions_and_broken_pairs():
    row = {"must": ["ooa.csv/read", "ooa.datatable/filter", "ooa.excel/write_table"]}
    missing, bad = DE.failures(row, ["ooa.csv/read", "ooa.excel/write_table"])
    assert missing == ["ooa.datatable/filter"]
    assert bad == [("ooa.csv/read", "ooa.datatable/filter"), ("ooa.datatable/filter", "ooa.excel/write_table")]
    missing, bad = DE.failures(row, ["ooa.excel/write_table", "ooa.datatable/filter", "ooa.csv/read"])
    assert missing == [] and len(bad) == 2                    # all there, but in the wrong order
    assert DE.failures(row, row["must"]) == ([], [])


def test_alternatives_and_skipped_actions():
    row = {"must": [["ooa.email/send", "ooa.outlook/send"], "core/log", "ooa.file/zip"]}
    missing, bad = DE.failures(row, ["ooa.outlook/send", "ooa.file/zip"])
    assert missing == [] and bad == []                      # an alternative counts; core/log is never a target


def test_build_counts_only_wrong_answers_and_reads_families():
    d = tempfile.mkdtemp()
    rows = [["p0", "probe", {"prompt": "a", "must": ["x/a", "x/b"], "source": "compose:famA+famB"}],
            ["p1", "probe", {"prompt": "b", "must": ["x/a", "x/c"], "source": "compose:famA+famC"}],
            ["p2", "probe", {"prompt": "c", "must": ["x/d"]}]]
    scores = {"p0": {"right": False, "verified": True, "actions": ["x/a"]},
              "p1": {"right": True, "verified": True, "actions": ["x/a", "x/c"]},
              "p2": {"right": False, "verified": False, "actions": []},
              "p3": {"right": False, "verified": False, "actions": []}}
    rows.append(["p3", "probe", {"prompt": "d", "must": ["x/e", "x/f"], "source": "compose:famD+famE"}])
    sp = os.path.join(d, "probe_scores.json")
    with open(sp, "w") as f:
        json.dump(scores, f)
    with open(os.path.join(d, "probe_scores.rows.json"), "w") as f:
        json.dump(rows, f)
    t = DE.build([sp], graph={"edges": {"x/a": [["x/b", 0.6, 5]]}})
    assert t["requests"] == 4 and t["wrong"] == 3 and t["unverified"] == 2
    assert set(t["actions"]) == {"x/b"}                       # unverified answers say nothing about missed actions
    assert list(t["pairs"]) == ["x/a|x/b"] and t["pairs_in_graph"] == 1.0
    assert set(t["families"]) == {"famA", "famB", "famD", "famE"}   # a right answer's families are not targets
    assert all(0 < w < 1 for w in t["actions"].values())


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"ALL {len(tests)} DATA ENGINE TESTS PASSED")
