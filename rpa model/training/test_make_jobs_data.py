"""make_jobs_data: job flows rebuilt in prefix order are exactly the full join, a job is given every variable of the
jobs before it, held-out family pairs never reach training, split rows are cut only where the rule splitter would
not, every split answer reads back, and a seed gives the same files. Run: python -m pytest
training/test_make_jobs_data.py (or python training/test_make_jobs_data.py)."""
import json, os, random, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_jobs_data as M
C, F, RS = M.C, M.F, M.RS

A = {"kind": "TaskBot", "id": "a", "name": "A", "description": "A",
     "variables": [{"name": "folder", "type": "String", "direction": "input", "required": True, "description": "Folder."},
                   {"name": "files", "type": "List", "direction": "local"}],
     "steps": [{"id": "s1", "action": "ooa.file/list", "args": {"folder": "$folder"}, "out": {"files": "files"}},
               {"id": "s2", "action": "core/log", "args": {"message": "$files"}}]}
B = {"kind": "TaskBot", "id": "b", "name": "B", "description": "B",
     "variables": [{"name": "folder", "type": "String", "direction": "input", "required": True, "description": "Folder."},
                   {"name": "files", "type": "Table", "direction": "local"}],
     "steps": [{"id": "s1", "action": "ooa.csv/read", "args": {"path": "$folder"}, "out": {"table": "files"}},
               {"id": "s2", "action": "core/log", "args": {"message": "${files}"}}]}
Z = {"kind": "TaskBot", "id": "z", "name": "Z", "description": "Z",
     "variables": [{"name": "source", "type": "String", "direction": "input", "required": True, "description": "Src."},
                   {"name": "zip_file", "type": "String", "direction": "local"}],
     "steps": [{"id": "s1", "action": "ooa.file/zip", "args": {"source": "$source"}, "out": {"path": "zip_file"}},
               {"id": "s2", "action": "core/log", "args": {"message": "$zip_file"}}]}
# a single flow whose later steps read what its first step made (a data-link cut at step 2)
LINK = {"kind": "TaskBot", "id": "l", "name": "L", "description": "L",
        "variables": [{"name": "folder", "type": "String", "direction": "input", "required": True, "description": "F."},
                      {"name": "files", "type": "List", "direction": "local"},
                      {"name": "f", "type": "String", "direction": "local"}],
        "steps": [{"id": "s1", "action": "ooa.file/list", "args": {"folder": "$folder"}, "out": {"files": "files"}},
                  {"id": "s2", "action": "core/loop", "args": {"iterator": "list", "over": "$files", "as": "f"},
                   "children": [{"id": "s3", "action": "ooa.file/move", "args": {"source": "$f", "target": "Done"}}]}]}

NOUNS = ["invoices", "reports", "payslips", "receipts", "orders", "tickets", "contracts", "statements"]


def _records(n_fam=24, per=4):
    """Generator-like records: n_fam families, each with its own words, flows of the kinds above."""
    recs = []
    for i in range(n_fam * per):
        fam = i % n_fam
        flow = json.loads(json.dumps([A, B, Z, LINK][fam % 4]))
        req = f"Collect the {NOUNS[fam % 8]} of region {fam} batch {i} into the archive folder"
        src = f"dataflow:mod{fam % 3}.fam{fam}" + (":reword" if i % 5 == 0 else "")
        recs.append({"kind": "flow", "request": req, "flow": flow, "source": src})
    return recs


def _fake_compose(recs, rng, cat):
    """compose() without the platform checker: compose's own request glue and join."""
    flow = C.join_flows([r["flow"] for r in recs])
    if flow is None:
        return None
    req = recs[0]["request"].strip().rstrip(" .")
    for k, r in enumerate(recs[1:], start=1):
        glue = rng.choice(C.JOIN3 if k == len(recs) - 1 and len(recs) > 2 else C.JOIN)
        tail = C.tail_request(r["request"])
        req += glue + (tail[0].upper() + tail[1:] if glue.endswith(". ") else tail)
    return {"kind": "flow", "request": req + ".", "flow": flow, "source": "compose:" + "+".join(C.family(r) for r in recs)}


class _NoCheck:
    """The checkers patched out: these tests look at the data's shape, not at the platform's rules."""

    def __enter__(self):
        self.real = C.compose, M.flow_problems
        C.compose, M.flow_problems = _fake_compose, (lambda *a, **k: [])
        return self

    def __exit__(self, *exc):
        C.compose, M.flow_problems = self.real


def _fams(row):
    src = row["source"].split(":", 1)[1]
    return src.split("+")


def test_prefix_rebuild_is_the_full_join():
    flows = [A, B, Z]
    built = M.prefix_jobs(flows)
    full = C.join_flows(flows)
    assert [s for f, _ in built for s in f["steps"]] == full["steps"]
    assert [len(f["steps"]) for f, _ in built] == [2, 2, 2]
    assert built[1][0]["steps"][0]["out"]["table"] == "files_2"           # the clash renamed as in the full join
    names = {v["name"] for v in built[1][0]["variables"]}
    assert names == {"folder", "files_2"}                                  # its own variables, the shared input too


def _split_run_have(job_flows):
    """Router._split_run's own 'existing' for each job: start empty, then add each answered job flow's variables whose
    names are new."""
    have, out = [], []
    for f in job_flows:
        out.append([dict(v) for v in have])
        names = {v.get("name") for v in have}
        have += [dict(v) for v in f.get("variables") or [] if isinstance(v, dict) and v.get("name") not in names]
    return out


def test_job_variables_are_all_earlier_variables():
    flows = [A, B, Z]
    built = M.prefix_jobs(flows)
    assert built[0][1] == []
    assert [b for _, b in built] == _split_run_have([f for f, _ in built])
    assert all(isinstance(v, dict) and v.get("direction") for _, b in built for v in b)
    assert {"files", "files_2", "folder"} <= {v["name"] for v in built[2][1]}


def test_declared_but_unused_variable_is_not_given():
    """A part that declares a variable it never uses: the server's answer for that job would not hold it, so the
    later jobs are not given it either."""
    a = json.loads(json.dumps(A))
    a["variables"].append({"name": "pdf_table", "type": "Table", "direction": "local"})
    built = M.prefix_jobs([a, B, Z])
    assert [b for _, b in built] == _split_run_have([f for f, _ in built])
    assert "pdf_table" not in {v["name"] for _, b in built for v in b}


def test_link_cut_reads_what_the_earlier_steps_made():
    assert M.link_cuts(LINK) == [1]
    assert M.link_cuts(A) == []                       # only a log after the list: no real action to cut off
    with _NoCheck():
        row = M.link_job({"request": "x", "flow": LINK, "source": "dataflow:m.f"}, random.Random(1), {},
                         M.NoGuard(), M.Counter())
    assert row["job"] == 2 and [s["id"] for s in row["flow"]["steps"]] == ["s2"]
    assert {v["name"] for v in row["variables"]} == {"folder", "files"}
    assert "files" in {v["name"] for v in row["flow"]["variables"]}


def test_compose_jobs_cut_like_the_rule_splitter_and_never_use_held_out_pairs():
    recs = _records()
    with _NoCheck():
        rows, st = M.make_jobs(recs, 200, random.Random(5), {}, "train", set(), M.NoGuard())
    assert len(rows) == 200 and st["link_rows"] > 0 and st["compose_rows"] > 0
    for r in rows:
        if r["source"].startswith("jobs:"):
            fs = _fams(r)
            assert all(C.tier(a, b) is None for i, a in enumerate(fs) for b in fs[i + 1:])
            assert ":reword" not in r["source"]
        assert (r["variables"] == []) == (r["job"] == 1)


def test_val_rows_hold_a_val_pair_and_no_test_pair():
    recs = _records(40, 3)
    with _NoCheck():
        rows, _ = M.make_jobs(recs, 40, random.Random(2), {}, "val", set(), M.NoGuard(), link_records=[])
        split, _ = M.make_split(recs, 40, random.Random(2), "val", M.NoGuard(), neg_records=[])
    assert rows and split
    for r in [x for x in rows if x["source"].startswith("jobs:")] + split:
        fs = _fams(r)
        tiers = {C.tier(a, b) for i, a in enumerate(fs) for b in fs[i + 1:]}
        assert "val" in tiers and "test" not in tiers


def test_val_jobs_hold_no_job_one_and_no_train_row():
    recs = _records(40, 3)
    with _NoCheck():
        train, _ = M.make_jobs(recs, 200, random.Random(2), {}, "train", set(), M.NoGuard())
        keys = {M.row_key(r) for r in train}
        val, st = M.make_jobs(recs, 60, random.Random(2), {}, "val", set(), M.NoGuard(), exclude=keys)
    assert val and all(r["job"] >= 2 for r in val)
    assert not keys & {M.row_key(r) for r in val}
    assert st["skipped"].get("val: job 1 left out")


def test_build_val_jobs_never_copy_train_rows():
    recs = _records()
    d = tempfile.mkdtemp()
    with _NoCheck():
        M.build(recs, {}, d, 120, 40, 3, val_records=recs, n_val_jobs=40, n_val_split=20, log=lambda *_: None)
    rd = lambda n: M.read_jsonl(os.path.join(d, n))
    train, val = {M.row_key(r) for r in rd("jobs_records.jsonl")}, rd("jobs_val_records.jsonl")
    assert val and all(r["job"] >= 2 for r in val)
    assert not train & {M.row_key(r) for r in val}


def test_negatives_are_never_requests_the_rule_splitter_cuts():
    recs = _records()
    recs[0] = dict(recs[0], request="Collect the invoices of region 0 into the archive. Finally mail the zip to my boss")
    assert len(RS.split_request(recs[0]["request"])) > 1
    why = M.Counter()
    negs = M.split_negatives(recs, len(recs), random.Random(1), M.NoGuard(), why)
    assert why["negative: rule splitter cuts it"] == 1
    assert all(len(RS.split_request(r["request"])) == 1 for r in negs)


def test_eval_processes_are_skipped():
    recs = _records()
    with _NoCheck():
        rows, _ = M.make_jobs(recs, 60, random.Random(5), {}, "train", set(), M.NoGuard(), link_records=[])
        first = next(r for r in rows if r["job"] == 1)
        proc = [r for r in rows if r["source"] == first["source"]][:first["of"]]
        flow = C.join_flows([r["flow"] for r in proc])
        skip = {C.skip_key({"source": "compose:" + first["source"].split(":", 1)[1], "flow": flow})}
        again, st = M.make_jobs(recs, 60, random.Random(5), {}, "train", skip, M.NoGuard(), link_records=[])
    assert st["skipped"].get("eval process")
    assert all(C.skip_key({"source": "compose:" + r["source"].split(":", 1)[1],
                           "flow": C.join_flows([x["flow"] for x in again if x["source"] == r["source"]][:r["of"]])})
               not in skip for r in again if r["job"] == 1)


def test_split_rows_cut_by_rule_only_with_sequence_words_and_read_back():
    rows, st = M.make_split(_records(), 300, random.Random(7), "train", M.NoGuard())
    assert st["positives"] and st["negatives"] and set(st["glue"]) == {"plain", "sequence"}
    for r in rows:
        assert F.jobs_faithful(r["request"], r["jobs"]) and len(r["request"]) <= C.MAX_REQUEST
        back = F.parse_jobs(F.render_jobs_answer(r["jobs"]))
        if r["glue"] == "one":
            assert r["jobs"] == [r["request"]] and back == []
            continue
        assert back == r["jobs"] and 2 <= len(r["jobs"]) <= F.MAX_SPLIT_JOBS
        cut = RS.split_request(r["request"])
        assert cut == (r["jobs"] if r["glue"] == "sequence" else [r["request"]])
        fs = _fams(r)
        assert all(C.tier(a, b) is None for i, a in enumerate(fs) for b in fs[i + 1:])


def test_glue_mix_is_about_seven_to_three():
    _, st = M.make_split(_records(24, 12), 600, random.Random(3), "train", M.NoGuard())   # 288 requests: enough negatives
    plain = st["glue"]["plain"] / st["positives"]
    assert 0.6 < plain < 0.8
    assert 0.3 < st["negatives"] / st["rows"] < 0.4


def test_same_seed_same_files():
    recs = _records()

    def run(seed):
        d = tempfile.mkdtemp()
        with _NoCheck():
            M.build(recs, {}, d, 80, 80, seed, val_records=recs, n_val_jobs=20, n_val_split=20, log=lambda *_: None)
        return {n: open(os.path.join(d, n), encoding="utf-8").read() for n in sorted(os.listdir(d))}
    one, two = run(3), run(3)
    assert one == two and len(one) == 5
    assert run(4)["split_records.jsonl"] != one["split_records.jsonl"]


def test_malformed_records_are_skipped_not_a_crash():
    good = {"kind": "flow", "request": "List the files in a folder", "source": "dataflow:files.list",
            "flow": {"variables": [{"name": "folder", "type": "String"}], "steps": [{"action": "ooa.file/list"}]}}
    assert M.usable(good)
    bad = [dict(good, request=5), dict(good, request="  "), dict(good, flow={"variables": []}),
           dict(good, flow={"steps": None}), dict(good, flow=dict(good["flow"], variables={"a": 1})),
           dict(good, flow=dict(good["flow"], variables=["folder"])),
           dict(good, flow=dict(good["flow"], variables=[{"type": "String"}])),
           dict(good, flow=dict(good["flow"], steps=["ooa.file/list"])), "not a record", None]
    for b in bad:
        assert not M.usable(b), b


def test_on_real_records_when_the_test_data_is_there():
    """The platform checker on real job rows (skipped without OOA_SCHEMA and RPA_RECORDS)."""
    schema, src = os.environ.get("OOA_SCHEMA"), os.environ.get("RPA_RECORDS")
    cat_p = os.environ.get("OOA_CATALOG") or os.path.join(HERE, "..", "data", "catalog", "catalog.jsonl")
    if not (schema and src and os.path.exists(schema) and os.path.exists(src) and os.path.exists(cat_p)):
        print("  (skipped: set OOA_SCHEMA and RPA_RECORDS for the real-data check)")
        return
    C.R.configure(cat_p, schema)
    cat = C.load_cat(cat_p)
    recs = M.read_jsonl(src)[:4000]
    rows, st = M.make_jobs(recs, 150, random.Random(1), cat, "train", set(), M.NoGuard())
    assert len(rows) >= 140 and st["link_rows"] > 0
    for r in rows:
        given = {v["name"] for v in r["variables"]}
        assert not M.flow_problems(cat, r["request"], r["flow"], given)
        assert not C.R.problems(json.dumps(r["flow"], ensure_ascii=False))


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"ALL {len(tests)} JOBS DATA TESTS PASSED")
