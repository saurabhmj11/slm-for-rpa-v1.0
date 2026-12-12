"""wire_flows (round 3 G1 wired job rows): every wired process and every job row passes StrictCheck and the platform
checker, glue_edges are never empty (a glue step adds its own edges), held-out (test / val) family pairs never reach
training while the held-out set uses only test pairs, the per-skeleton and per-sequence caps hold, 3-job chains are
made, at least 60% of the job rows have no sequence word, and a seed gives the same rows.

The wiring, wording and allow-list checks need no schema. The checks on generated records need the platform flow
schema (OOA_SCHEMA, as test_glue_drills / test_reword) and are skipped without it; RPA_RECORDS (generator records)
is used when set, else records are generated here (about 25 s).
Run: python test_wire_flows.py   (or python -m pytest training/test_wire_flows.py)"""
import copy, json, os, random, sys, tempfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wire_flows as W          # noqa: E402
import make_jobs_data as M      # noqa: E402

C = W.C
ROOT = os.path.dirname(HERE)
CATALOG = os.environ.get("OOA_CATALOG") or os.path.join(ROOT, "data", "catalog", "catalog.jsonl")
SCHEMA = os.environ.get("OOA_SCHEMA") or os.path.join(ROOT, "platform", "contracts", "flow-schema", "flow.v1.json")
CAT = C.load_cat(CATALOG)


def _v(name, typ="String", direction="local", desc=None):
    v = {"name": name, "type": typ, "direction": direction}
    if direction == "input":
        v.update(required=True, description=desc or f"The {name}.")
    return v


# part A: collects records in a loop (a list a top-level core/set started) and writes a CSV to an input path
A = {"kind": "TaskBot", "id": "a", "name": "A", "description": "A",
     "variables": [_v("orders_csv", direction="input", desc="The orders CSV file."), _v("table", "Table"),
                   _v("rows", "List"), _v("row", "Dictionary"), _v("picked", "List"),
                   _v("out_csv", direction="input", desc="The CSV file to write.")],
     "steps": [{"id": "s1", "action": "ooa.csv/read", "args": {"path": "$orders_csv"}, "out": {"table": "table"}},
               {"id": "s2", "action": "ooa.datatable/to_records", "args": {"table": "$table"}, "out": {"records": "rows"}},
               {"id": "s3", "action": "core/set", "args": {"variable": "picked", "value": []}},
               {"id": "s4", "action": "core/loop", "args": {"iterator": "list", "over": "$rows", "as": "row"},
                "children": [{"id": "s5", "action": "ooa.list/add_item", "args": {"list": "$picked", "item": "$row"},
                              "out": {"list": "picked"}}]},
               {"id": "s6", "action": "ooa.csv/write", "args": {"table": "$table", "path": "$out_csv"}}]}
# part B: starts by reading its own CSV (a head), then filters it
B = {"kind": "TaskBot", "id": "b", "name": "B", "description": "B",
     "variables": [_v("vendors_csv", direction="input", desc="The Vendors CSV file."), _v("vt", "Table"),
                   _v("kept", "Table")],
     "steps": [{"id": "s1", "action": "ooa.csv/read", "args": {"path": "$vendors_csv"}, "out": {"table": "vt"}},
               {"id": "s2", "action": "ooa.datatable/filter",
                "args": {"table": "$vt", "column": "Status", "operator": "equals", "value": "Open"},
                "out": {"table": "kept"}},
               {"id": "s3", "action": "core/log", "args": {"message": "$kept"}}]}
# part Z: mails an input file
Z = {"kind": "TaskBot", "id": "z", "name": "Z", "description": "Z",
     "variables": [_v("report_file", direction="input", desc="The report file."),
                   _v("boss_email", direction="input", desc="Your boss's email address.")],
     "steps": [{"id": "s1", "action": "ooa.email/send",
                "args": {"to": "$boss_email", "subject": "Report", "attachments": ["$report_file"]}}]}


def _rec(flow, req, fam):
    return {"kind": "flow", "request": req, "flow": copy.deepcopy(flow), "source": f"dataflow:{fam}"}


# ------------------------------------------------------------------------------------------------ no schema needed

def test_allow_list_is_hand_sized_and_known_to_the_catalog():
    assert 35 <= len(W.ALLOW) <= 46, len(W.ALLOW)
    for (p, c), glue in W.ALLOW.items():
        assert p in W.PRODUCERS
        kind, rest = p.split(":", 1)
        act, key = rest.rsplit(".", 1)
        e = CAT[act]
        names = [o["name"] for o in e.get("outputs", [])] if kind == "out" else [i["name"] for i in e["inputs"]]
        assert key in names, p
        if c.startswith("arg:"):
            act, key = c[4:].rsplit(".", 1)
            assert key in [i["name"] for i in CAT[act]["inputs"]], c
        if glue:
            ik, ok, _ = W.GLUE[glue]
            assert ik in [i["name"] for i in CAT[glue]["inputs"]] and ok in [o["name"] for o in CAT[glue]["outputs"]]


def test_glue_types_match_strictcheck():
    """A glue step turns the producer's type into the consumer's: from_records List -> Table, list/size List -> Number."""
    s = C._strict(CAT)
    assert s.in_type("ooa.datatable/from_records", "records") == "List"
    assert s.out_type({"action": "ooa.datatable/from_records"}, "table") == "Table"
    assert s.out_type({"action": "ooa.list/add_item"}, "list") == "List"
    assert s.out_type({"action": "ooa.list/size"}, "count") == "Number"


def test_index_by_type():
    s = C._strict(CAT)
    ps = {p["sig"]: p for p in W.producers(A["steps"], A["variables"], s)}
    assert "out:ooa.list/add_item.list" in ps and ps["out:ooa.list/add_item.list"]["type"] == "List"
    assert "arg:ooa.csv/write.path" in ps and ps["arg:ooa.csv/write.path"]["var"] == "out_csv"
    cs = {c["sig"]: c for c in W.consumers(B["steps"], B["variables"])}
    assert cs["head:csv"]["main"] == "vt" and cs["head:csv"]["input"] == "vendors_csv"
    assert "arg:ooa.csv/read.path" in cs
    assert "arg:ooa.email/send.attachments" in {c["sig"] for c in W.consumers(Z["steps"], Z["variables"])}


def test_mentions_and_back_references():
    assert W.mention_name({"description": "The Incoming Invoices folder."}) == "Incoming Invoices"
    assert W.mention_name({"description": "The Vendors CSV file."}) == "Vendors"
    assert W.mention_name({"description": "Where to save the results CSV."}) is None
    t = "read the Vendors CSV and keep the rows where Status is Open"
    new = W.reword_mention(t, "Vendors", "table", random.Random(1))
    assert "Vendors" not in new and new.endswith("keep the rows where Status is Open")
    assert any(r in new for r in W.REFS["table"][0])
    assert W.find_mention("copy Vendors to Vendors Old", "Vendors") is None          # twice: not used
    t2 = "send each of the PDF files in Incoming Invoices to the review process"
    new2 = W.reword_mention(t2, "Incoming Invoices", "saved", random.Random(2))
    assert "Incoming Invoices" not in new2 and new2.startswith("send each of the PDF files ")
    assert W.skeleton("move files from D:\\in to D:\\out after 30 days") == W.skeleton("move files from E:\\x to F:\\y after 60 days")


def test_wire_parts_with_glue_and_edges():
    """A's collected records feed B, which read its own CSV: B's head goes, a from_records glue step opens job 2, the
    edges run A -> glue -> B's reader, and B's request points back."""
    parts = [_rec(A, "Read orders.csv and collect every row", "m.a"),
             _rec(B, "Read the Vendors CSV and keep the rows where Status is Open", "m.b")]
    why = Counter()
    proc = W.wire_parts(parts, random.Random(3), CAT, why, plan=[("out:ooa.list/add_item.list", "head:csv")])
    assert proc is not None, why
    sl = proc["slices"][1]
    assert sl[0]["action"] == "ooa.datatable/from_records" and sl[0]["args"] == {"records": "$picked"}
    assert sl[0]["out"] == {"table": "vt"} and proc["glue"][1]["id"] == sl[0]["id"]
    assert not any(s.get("action") == "ooa.csv/read" for s in sl)
    edges = proc["edges"]
    assert edges and all(e["glue"] for e in edges)
    assert edges[0]["from"] == {"job": 1, "id": "s5", "action": "ooa.list/add_item", "key": "list", "var": "picked"}
    assert edges[0]["to"]["action"] == "ooa.datatable/from_records"
    assert any(e["to"]["action"] == "ooa.datatable/filter" for e in edges[1:])
    assert "Vendors" not in proc["texts"][1]
    assert "vendors_csv" not in {v["name"] for v in proc["flow"]["variables"]}
    gold = W.gold_of(proc)
    assert gold["parts"][1] == ["ooa.datatable/from_records"] and gold["parts"][2] == ["ooa.datatable/filter"]
    parts_k, e_k = W.job_gold(proc, 2)
    assert parts_k == [["ooa.datatable/from_records"], ["ooa.datatable/filter"]] and e_k == edges


def test_wire_parts_arg_rebind_without_glue():
    parts = [_rec(A, "Read orders.csv and write the table to a CSV", "m.a"),
             _rec(Z, "Email the report file to my boss", "m.z")]
    why = Counter()
    proc = W.wire_parts(parts, random.Random(1), CAT, why, plan=[("arg:ooa.csv/write.path", "arg:ooa.email/send.attachments")])
    assert proc is not None, why
    st = proc["slices"][1][0]
    assert st["args"]["attachments"] == ["$out_csv"] and proc["glue"][1] is None
    assert proc["edges"] == [{"var": "out_csv", "from": {"job": 1, "id": "s6", "action": "ooa.csv/write", "key": "path",
                                                         "var": "out_csv"},
                              "to": {"job": 2, "id": st["id"], "action": "ooa.email/send", "key": "attachments"},
                              "glue": False}]
    assert "report file" not in proc["texts"][1]


def test_link_job_gold_is_optional():
    link = {"kind": "TaskBot", "id": "l", "name": "L", "description": "L",
            "variables": [_v("folder", direction="input"), _v("files", "List"), _v("f")],
            "steps": [{"id": "s1", "action": "ooa.file/list", "args": {"folder": "$folder"}, "out": {"files": "files"}},
                      {"id": "s2", "action": "core/loop", "args": {"iterator": "list", "over": "$files", "as": "f"},
                       "children": [{"id": "s3", "action": "ooa.file/move", "args": {"source": "$f", "target": "Done"}}]}]}
    real = M.flow_problems
    M.flow_problems = lambda *a, **k: []
    try:
        plain = M.link_job({"request": "x", "flow": link, "source": "dataflow:m.f"}, random.Random(1), {}, M.NoGuard(),
                           Counter())
        gold = M.link_job({"request": "x", "flow": link, "source": "dataflow:m.f"}, random.Random(1), {}, M.NoGuard(),
                          Counter(), gold=True)
    finally:
        M.flow_problems = real
    assert "glue_edges" not in plain and "parts" not in plain
    assert gold["parts"] == [["ooa.file/move"]]
    assert gold["glue_edges"] == [{"var": "files", "from": {"job": 1, "id": "s1", "action": "ooa.file/list",
                                                            "key": "files", "var": "files"},
                                   "to": {"job": 2, "id": "s2", "action": "core/loop", "key": "over"}, "glue": False}]


# --------------------------------------------------------------------------------------- on generated records

_REAL = {}


def _real():
    """(records, catalog) with the checker configured, or None without the platform schema."""
    if "v" in _REAL:
        return _REAL["v"]
    if not os.path.exists(SCHEMA):
        print(f"  (skipped: no platform schema at {SCHEMA}; set OOA_SCHEMA)")
        _REAL["v"] = None
        return None
    C.R.configure(CATALOG, SCHEMA)
    src = os.environ.get("RPA_RECORDS")
    if src and os.path.exists(src):
        recs = M.read_jsonl(src)[:6000]
    else:
        import gen_dataflow as G
        checker = G.Checker(CATALOG, SCHEMA)
        recs = G.generate(G.load_families(), 1300, random.Random(4), checker, G.LeakGuard(), G.StrictCheck(checker.cat))
    _REAL["v"] = (recs, C.load_cat(CATALOG))
    return _REAL["v"]


_MADE = {}


def _made(heldout=False, n=150, seed=5):
    got = _real()
    if got is None:
        return None
    key = (heldout, n, seed)
    if key not in _MADE:
        recs, cat = got
        _MADE[key] = W.make_wired_rows(recs, n, seed, cat, heldout=heldout, ix=_index())
    return _MADE[key]


def _index():
    if "ix" not in _REAL:
        _REAL["ix"] = W.index_records(_REAL["v"][0])
    return _REAL["ix"]


def test_every_row_passes_strictcheck_and_the_checker():
    got = _made()
    if got is None:
        return
    rows, procs, st = got
    _, cat = _real()
    assert len(rows) >= 120, st
    strict = C._strict(cat)
    for p in procs:
        assert not strict.problems(p["request"], p["flow"], C._NoBuilder()), p["request"]
        assert not C.R.problems(json.dumps(p["flow"], ensure_ascii=False))
    for r in rows:
        given = {v["name"] for v in r["variables"]}
        assert r["job"] >= 2 and given
        assert not M.flow_problems(cat, r["request"], r["flow"], given), r["request"]
        assert not C.R.problems(json.dumps(r["flow"], ensure_ascii=False))
        # the job reads what an earlier job made
        assert any(e["var"] in given for e in r["glue_edges"] if not (e["glue"] and e["from"]["job"] == r["job"]))


def test_glue_edges_are_never_empty():
    got = _made()
    if got is None:
        return
    rows, procs, st = got
    assert all(r["glue_edges"] and r["parts"] for r in rows)
    assert all(p["gold"]["glue_edges"] and p["gold"]["parts"] for p in procs)
    glued = [r for r in rows if any(e["glue"] for e in r["glue_edges"])]
    assert glued, st["glue"]
    for r in glued:
        gid = next(e["to"]["id"] for e in r["glue_edges"] if e["glue"] and e["from"]["job"] < r["job"])
        g = next(s for s in r["flow"]["steps"] if s.get("id") == gid)      # top level, where the head was
        assert g["action"] in W.GLUE and r["parts"][0] == [g["action"]]
        assert sum(e["glue"] for e in r["glue_edges"]) >= 2      # into the glue step, and out of it


def test_held_out_pairs_are_absent_from_training():
    got = _made()
    if got is None:
        return
    rows, procs, _ = got
    for p in procs + rows:
        fams = p["source"].split(":", 1)[1].split("+")
        assert all(C.tier(a, b) is None for i, a in enumerate(fams) for b in fams[i + 1:]), fams
    held = _made(heldout=True, n=60, seed=9)
    hrows, hprocs, _ = held
    assert hrows
    for p in hprocs:
        fams = p["source"].split(":", 1)[1].split("+")
        assert all(C.tier(fams[lk["from_job"] - 1], fams[lk["to_job"] - 1]) == "test" for lk in p["links"])
        assert "val" not in {C.tier(a, b) for i, a in enumerate(fams) for b in fams[i + 1:]}
    train_keys = {M.row_key(r) for r in rows}
    assert not train_keys & {M.row_key(r) for r in hrows}
    recs, _ = _real()
    assert W.heldout_pairs(recs)


def test_skeleton_and_sequence_caps_hold():
    got = _real()
    if got is None:
        return
    recs, cat = got
    real = W.PER_SKELETON
    W.PER_SKELETON = 2
    try:
        rows, procs, st = W.make_wired_rows(recs, 80, 21, cat, ix=_index())
    finally:
        W.PER_SKELETON = real
    sk = Counter(W.skeleton(r["request"], r["flow"]) for r in rows)
    assert rows and max(sk.values()) <= 2, sk.most_common(3)
    seq = Counter(tuple(C.must_of(p["flow"])) for p in procs)
    assert max(seq.values()) <= W.PER_SEQ


def test_three_job_chains_and_no_sequence_words():
    got = _made()
    if got is None:
        return
    rows, procs, st = got
    assert st["depths"].get(3, 0) > 0, st["depths"]
    assert any(r["of"] == 3 and r["job"] == 3 for r in rows)
    share = sum(not W.has_seq_word(r["request"]) for r in rows) / len(rows)
    assert share >= W.NO_SEQ_SHARE, share


def test_heldout_eval_processes_at_depth_2_3_4():
    got = _real()
    if got is None:
        return
    recs, cat = got
    ev, st = W.make_wired_processes(recs, 12, 3, cat, heldout=True, ix=_index())
    assert ev, st
    rows = [W.as_eval_row(r) for r, _ in ev]
    assert all(r["prompt"] and r["must"] and r["gold"]["glue_edges"] for r in rows)
    assert {r["depth"] for r in rows} <= {2, 3, 4} and len({r["depth"] for r in rows}) >= 2


def test_same_seed_same_rows_and_build_files():
    got = _real()
    if got is None:
        return
    recs, cat = got
    a = W.make_wired_rows(recs, 40, 7, cat, ix=_index())[0]
    b = W.make_wired_rows(recs, 40, 7, cat, ix=_index())[0]
    assert a == b
    d = tempfile.mkdtemp()
    M.build(recs[:400], cat, d, 0, 0, 3, n_val_jobs=0, n_val_split=0, log=lambda *_: None, n_wired=30)
    out = M.read_jsonl(os.path.join(d, "wired_jobs_records.jsonl"))
    assert out and all(r["source"].startswith("wired:") for r in out)
    assert os.path.exists(os.path.join(d, "wired_process_records.jsonl"))


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"ALL {len(tests)} WIRE FLOWS TESTS PASSED")
