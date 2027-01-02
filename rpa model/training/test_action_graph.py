"""action_graph: edges come from flows that share actions; hints offer strong neighbours the prompt does not show yet.
Run: python -m pytest training/test_action_graph.py"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import action_graph as AG

SHEET_LOOP = {"ooa.google/sheets_read", "ooa.datatable/to_records", "core/loop"}


def test_edges_carry_the_share_of_flows_with_both_actions():
    g = AG.build([SHEET_LOOP] * 6 + [{"ooa.google/sheets_read"}] * 4)
    e = {b: p for b, p, _ in g["edges"]["ooa.google/sheets_read"]}
    assert e["ooa.datatable/to_records"] == 0.6 and g["flows"] == 10


def test_rare_actions_get_no_edges():
    g = AG.build([{"ooa.x/a", "ooa.x/b"}] * (AG.MIN_FLOWS - 1))
    assert g["edges"] == {}


def test_hints_offer_missing_neighbours_only():
    g = AG.build([SHEET_LOOP] * 10)
    assert AG.hints(["ooa.google/sheets_read"], g) == ["core/loop", "ooa.datatable/to_records"]
    assert AG.hints(["ooa.google/sheets_read", "ooa.datatable/to_records", "core/loop"], g) == []
    assert AG.hints(["ooa.google/sheets_read"], g, cat={"ooa.datatable/to_records": {}}) == ["ooa.datatable/to_records"]
    assert AG.hints(["core/loop"], g) == []                     # core steps are not seeds
    assert AG.hints(["ooa.google/sheets_read"], None) == []


def test_rendered_rows_are_read():
    row = {"messages": [{"role": "user", "content": "x"},
                        {"role": "assistant", "content": 'Flow: {"steps": [{"action": "core/log"}, {"action": "ooa.csv/read"}]}'}]}
    assert AG.actions_of(AG._flow_of(row)) == {"ooa.csv/read"}


def test_shipped_graph_loads():
    g = AG.load(os.path.join(HERE, "../data/action_graph.json"))
    assert g and g["flows"] > 1000 and g["edges"]


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"ALL {len(tests)} GRAPH TESTS PASSED")
