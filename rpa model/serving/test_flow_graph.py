"""flow_graph: wiring is checked, edges are followed, loops are bounded, paths are traced and summarised; the
assistant's own graphs are complete. Run: python -m pytest serving/test_flow_graph.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "training"))
import pytest
import flow_graph as FG


def _g():
    g = FG.Graph("t", start="a")
    g.node("a", lambda c: ("again" if c.setdefault("n", 0) < 2 else "go", c.__setitem__("n", c["n"] + 1)),
           {"again": "a", "go": "b"})
    g.node("b", lambda c: ("ok", None), {"ok": "end"})
    g.node("end", lambda c: f"done after {c.n}", {})
    return g.check()


def test_runs_edges_and_traces():
    res, tr = _g().run(FG.Ctx())
    assert res == "done after 3"
    assert FG.path_of(tr) == "t.a>again > t.a>again > t.a>go > t.b>ok > t.end"


def test_bad_wiring_is_caught():
    g = FG.Graph("t", start="a").node("a", lambda c: ("x", None), {"x": "missing"})
    with pytest.raises(FG.GraphError):
        g.check()
    g = FG.Graph("t", start="a").node("a", lambda c: ("y", None), {"x": "a"})
    with pytest.raises(FG.GraphError):
        g.run(FG.Ctx())
    g = FG.Graph("t", start="a").node("a", lambda c: ("x", None), {"x": "b"}).node("b", lambda c: 1, {}) \
        .node("c", lambda c: 1, {})
    with pytest.raises(FG.GraphError, match="unreachable"):
        g.check()


def test_loops_are_bounded():
    g = FG.Graph("t", start="a").node("a", lambda c: ("x", None), {"x": "a"}, max_visits=3)
    with pytest.raises(FG.GraphError, match="more than 3"):
        g.run(FG.Ctx())


def test_path_stats_reads_traces_and_log_strings():
    rows = [{"verified": True, "path": "request.ask_first>pass > request.route>local > request.local>flow > request.finish_flow"},
            {"verified": False, "path": "request.ask_first>pass > request.route>local > request.local>failed > "
                                        "request.escalate>no_cloud > request.finish_fail"}]
    st = FG.path_stats(rows)
    assert st["ends"] == {"request.finish_flow": 1, "request.finish_fail": 1}
    assert st["failed_after"] == {"request.escalate>no_cloud": 1}
    assert st["nodes"]["request.local"]["edges"] == {"flow": 1, "failed": 1}


def test_the_assistants_graphs_are_complete():
    os.environ.setdefault("OOA_SCHEMA", "-")
    try:
        import ooa_server as S
    except Exception as ex:          # the server needs the platform schema to import here
        pytest.skip(f"ooa_server not importable here: {ex}")
    m = S.graphs_mermaid()
    assert "local -->|failed| escalate" in m["request"] and "answer -->|flow| critic" in m["team"]
