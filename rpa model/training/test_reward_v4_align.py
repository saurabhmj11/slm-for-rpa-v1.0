"""reward_v4's alignment (notes/ROUND_4_PLAN.md B): LCS with the eval rows' id alternatives as matches, one to one,
ties broken by edges preserved, independent steps in another order still aligned; 30+ hand cases with near-miss ids,
repeats, nesting, SKIP steps and given variables. Run: python test_reward_v4_align.py (or python -m pytest -q ...)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reward_v4 as V   # noqa: E402

LIST, COPY, MOVE, ZIP, SEND, WRITE = ("ooa.file/list", "ooa.file/copy", "ooa.file/move", "ooa.file/zip",
                                      "ooa.email/send", "ooa.file/write_text")
LOOP, IF, LOG, SET = "core/loop", "core/if", "core/log", "core/set"
_n = [0]


def s(action, args=None, out=None, **kw):
    _n[0] += 1
    st = {"id": f"s{_n[0]}", "action": action, "args": args or {}}
    if out:
        st["out"] = out
    st.update(kw)
    return st


def flow(*steps):
    return {"steps": list(steps)}


def lin(*acts):
    return flow(*[s(a, {"x": i}) for i, a in enumerate(acts)])


def al(answer, gold, given=()):
    g2a, A, G = V.align(answer, gold, given)
    return g2a, A, G


def count(answer, gold, given=()):
    return len([i for i in al(answer, gold, given)[0] if V.Graph(gold).act[i] not in V.SKIP])


def pairs(answer, gold):
    """Aligned (gold action at gold seq position, answer seq position)."""
    g2a, A, G = al(answer, gold)
    return {(G.seq.index(g), A.seq.index(a)) for g, a in g2a.items() if g in G.seq}


def listed(folder, name):
    return s(LIST, {"folder": folder}, {"files": name})


def written(path, name):
    return s(WRITE, {"path": path, "text": "$" + name})


CASES = [
    # (name, answer, gold, aligned count)
    ("identical", lin(LIST, COPY, ZIP), lin(LIST, COPY, ZIP), 3),
    ("one missing", lin(LIST, ZIP), lin(LIST, COPY, ZIP), 2),
    ("one extra", lin(LIST, COPY, MOVE, ZIP), lin(LIST, COPY, ZIP), 3),
    ("alternative id ping", lin("ooa.network/ping"), lin("ooa.network/host_reachable"), 1),
    ("alternative id print", lin("ooa.printer/print_file"), lin("ooa.file/print_files"), 1),
    ("alternative excel close / save", lin("ooa.excel/close"), lin("ooa.excel/save"), 1),
    ("near miss copy vs move", lin(COPY), lin(MOVE), 0),
    ("near miss file vs folder delete", lin("ooa.folder/delete"), lin("ooa.file/delete"), 0),
    ("near miss write_text vs read_text", lin("ooa.file/read_text"), lin(WRITE), 0),
    ("swapped pair", lin(COPY, LIST), lin(LIST, COPY), 2),
    ("reversed three", lin(ZIP, COPY, LIST), lin(LIST, COPY, ZIP), 3),
    ("reversed four", lin(SEND, ZIP, COPY, LIST), lin(LIST, COPY, ZIP, SEND), 4),
    ("repeat in answer", lin(LIST, COPY, LIST, COPY), lin(LIST, COPY), 2),
    ("repeat in gold", lin(LIST), lin(LIST, LIST), 1),
    ("both repeat", lin(LIST, LIST, COPY), lin(LIST, COPY, LIST), 3),
    ("logs between", flow(s(LIST), s(LOG, {"message": "a"}), s(COPY)), lin(LIST, COPY), 2),
    ("empty answer", flow(), lin(LIST, COPY), 0),
    ("nothing shared", lin(SEND, ZIP), lin(LIST, COPY), 0),
    ("unknown action", lin("ooa.file/teleport", COPY), lin(LIST, COPY), 1),
    ("long with one deletion", lin(*([LIST, COPY, ZIP, SEND, WRITE] * 4)[:19]),
     lin(*([LIST, COPY, ZIP, SEND, WRITE] * 4)), 19),
    ("loop kept", flow(s(LOOP, {"over": "$x"}, children=[s(COPY)])),
     flow(s(LOOP, {"over": "$x"}, children=[s(COPY)])), 2),
    ("step moved out of its loop", flow(s(LOOP, {"over": "$x"}), s(COPY)),
     flow(s(LOOP, {"over": "$x"}, children=[s(COPY)])), 2),
    ("extra loop wrapper", flow(s(LOOP, {"over": "$x"}, children=[s(COPY)])), lin(COPY), 1),
    ("if branches", flow(s(IF, {"condition": "$c"}, children=[s(COPY)], **{"else": [s(MOVE)]})),
     flow(s(IF, {"condition": "$c"}, children=[s(COPY)], **{"else": [s(MOVE)]})), 3),
    ("if branches swapped", flow(s(IF, {"condition": "$c"}, children=[s(MOVE)], **{"else": [s(COPY)]})),
     flow(s(IF, {"condition": "$c"}, children=[s(COPY)], **{"else": [s(MOVE)]})), 3),
    ("only SKIP steps differ", flow(s(SET, {"variable": "n", "value": 1}), s(LIST), s(COPY)), lin(LIST, COPY), 2),
    ("alternative written twice", lin("ooa.network/ping", "ooa.network/ping"), lin("ooa.network/host_reachable"), 1),
    ("shuffle with an extra", lin(ZIP, MOVE, LIST, COPY), lin(LIST, COPY, ZIP), 3),
    ("loop inside an if", flow(s(IF, {"condition": "$c"}, children=[s(LOOP, {"over": "$x"}, children=[s(COPY)])])),
     flow(s(IF, {"condition": "$c"}, children=[s(LOOP, {"over": "$x"}, children=[s(COPY)])])), 3),
    ("SKIP-only answer", flow(s(SET, {"variable": "n", "value": 1}), s(LOG, {"message": "x"})), lin(LIST), 0),
    ("gold logs ignored", lin(LIST, COPY), flow(s(LIST), s(LOG, {"message": "x"}), s(COPY)), 2),
]


def test_hand_cases():
    bad = []
    for name, a, g, want in CASES:
        got = count(a, g)
        if got != want:
            bad.append((name, got, want))
    assert not bad, bad
    assert len(CASES) >= 30


def test_one_to_one():
    for name, a, g, _ in CASES:
        g2a, A, G = al(a, g)
        assert len(set(g2a.values())) == len(g2a), name
        assert all(V.same_action(A.act[x], G.act[y]) for y, x in g2a.items()), name


def test_tie_broken_by_edges():
    gold = flow(listed("D:\\a", "a"), listed("D:\\b", "b"), written("D:\\a.txt", "a"), written("D:\\b.txt", "b"))
    ans = flow(listed("D:\\b", "b"), written("D:\\b.txt", "b"), listed("D:\\a", "a"), written("D:\\a.txt", "a"))
    g2a, A, G = al(ans, gold)
    hit = V._edge_hits(g2a, A, set(G.edges))
    assert hit == len(G.edges) == 2, (g2a, G.edges, A.edges)
    # each gold list step is paired with the answer list step that feeds the writer its own writer is paired with
    for p, _, c, _ in G.edges:
        assert any(e[0] == g2a[p] and e[2] == g2a[c] for e in A.edges)


def test_tie_prefers_the_copy_inside_the_loop():
    gold = flow(listed("D:\\a", "files"), s(LOOP, {"iterator": "list", "over": "$files", "as": "f"},
                                            children=[s(COPY, {"source": "$f", "target": "D:\\b"})]))
    ans = flow(listed("D:\\a", "files"), s(COPY, {"source": "D:\\a", "target": "D:\\b"}),
               s(LOOP, {"iterator": "list", "over": "$files", "as": "f"},
                 children=[s(COPY, {"source": "$f", "target": "D:\\b"})]))
    g2a, A, G = al(ans, gold)
    gcopy = next(i for i in G.seq if G.act[i] == COPY)
    assert A.parent(g2a[gcopy])[0] is not None          # the copy inside the loop, which reads $f


def test_refine_keeps_the_count():
    a, g = lin(LIST, COPY, LIST, COPY, ZIP), lin(LIST, COPY, ZIP)
    A, G = V.Graph(a), V.Graph(g)
    before = V._lcs_align(A.seq, G.seq, A, G)
    after = V.refine(dict(before), A, G, set(G.edges), [])
    assert len(before) == len(after) == 3


def test_skip_steps_aligned_on_their_own():
    gold = flow(s(SET, {"variable": "n", "value": 1}), s(WRITE, {"path": "D:\\a.txt", "text": "$n"}))
    ans = flow(s(LOG, {"message": "start"}), s(SET, {"variable": "n", "value": 1}),
               s(WRITE, {"path": "D:\\a.txt", "text": "$n"}))
    g2a, A, G = al(ans, gold)
    assert len(g2a) == 2 and V._edge_hits(g2a, A, set(G.edges)) == 1


def test_given_variable_edges():
    gold = flow(s(LOOP, {"iterator": "list", "over": "$files", "as": "f"}, children=[s(MOVE, {"source": "$f"})]))
    g2a, A, G = al(gold, gold, given=["files"])
    edges = set(G.edges) | {(None, nm, c, k) for c, k, nm in G.given_reads}
    assert V._edge_hits(g2a, A, edges) == len(edges) == 2


def test_alternative_lists():
    assert V.same_action(COPY, [MOVE, COPY]) and not V.same_action(ZIP, [MOVE, COPY])
    assert V.same_action("ooa.excel/save", "ooa.excel/close") and V.same_action(COPY, COPY)


def test_order_free_alignment_keeps_order_term_honest():
    gold = flow(listed("D:\\a", "a"), written("D:\\a.txt", "a"))
    ans = flow(written("D:\\a.txt", "a"), listed("D:\\a", "a"))
    g2a, A, G = al(ans, gold)
    assert len(g2a) == 2 and g2a[G.seq[0]] > g2a[G.seq[1]]    # aligned, and the order term sees the inversion


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"test_reward_v4_align: {n} tests passed ({len(CASES)} hand cases + {n - 2} more)")
