"""ooa_reward.walk_tree: the non-flattening walk. Same steps in the same order as walk(), each with its container
(parent), the body it sits in (branch) and the path of containers from the top; every container body of flow.v1.json
is named. Run: python test_walk_tree.py   (or python -m pytest -q test_walk_tree.py)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ooa_reward as R   # noqa: E402


def s(i, action="ooa.file/copy", **kw):
    return {"id": i, "action": action, **kw}


FLOW = [
    s("a", "ooa.file/list"),
    s("loop", "core/loop", children=[
        s("b"),
        s("if", "core/if", children=[s("c")], elseIf=[{"condition": "$x", "children": [s("d")]}], **{"else": [s("e")]}),
    ]),
    s("try", "core/try", children=[s("f")], catch=[{"children": [s("g")]}], **{"finally": [s("h")]}),
    s("sw", "core/switch", cases=[{"children": [s("i")]}, {"children": [s("j")]}], default=[s("k")]),
    s("sm", "core/state_machine", states=[{"entry": [s("l")], "transitions": [{"steps": [s("m")]}]}]),
    s("z", "ooa.email/send"),
]


def by_id(tree):
    return {n["step"]["id"]: n for n in tree}


def test_same_order_as_walk():
    tree = R.walk_tree(FLOW)
    assert [n["step"] for n in tree] == list(R.walk(FLOW))
    assert [n["i"] for n in tree] == list(range(len(tree)))


def test_parents_and_branches():
    t = by_id(R.walk_tree(FLOW))
    i = {k: n["i"] for k, n in t.items()}
    assert t["a"]["parent"] is None and t["a"]["branch"] is None and t["a"]["depth"] == 0 and t["a"]["path"] == ()
    assert (t["b"]["parent"], t["b"]["branch"]) == (i["loop"], "children")
    assert (t["c"]["parent"], t["c"]["branch"]) == (i["if"], "children")
    assert (t["d"]["parent"], t["d"]["branch"]) == (i["if"], "elseIf:0")
    assert (t["e"]["parent"], t["e"]["branch"]) == (i["if"], "else")
    assert t["c"]["path"] == ((i["loop"], "children"), (i["if"], "children")) and t["c"]["depth"] == 2
    assert (t["g"]["parent"], t["g"]["branch"]) == (i["try"], "catch:0")
    assert (t["h"]["parent"], t["h"]["branch"]) == (i["try"], "finally")
    assert (t["i"]["branch"], t["j"]["branch"], t["k"]["branch"]) == ("cases:0", "cases:1", "default")
    assert (t["l"]["branch"], t["m"]["branch"]) == ("entry:0", "transition:0:0")
    assert t["z"]["parent"] is None


def test_odd_input():
    assert R.walk_tree(None) == [] and R.walk_tree("x") == [] and R.walk_tree([1, "a", None]) == []
    tree = R.walk_tree([s("a", children="not a list"), s("b", elseIf=[None, {"children": [s("c")]}])])
    assert [n["step"]["id"] for n in tree] == ["a", "b", "c"] and tree[2]["branch"] == "elseIf:1"


def test_walk_unchanged():
    assert [x["id"] for x in R.walk(FLOW)] == list("a loop b if c e d try f h g sw i j k sm l m z".split())


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"test_walk_tree: {n} tests passed")
