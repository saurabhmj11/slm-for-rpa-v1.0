"""make_round4_data (recipe 5one's new files): held-out prompts and the jobs the serving splitter cuts from them are
excluded by hash, the bookkeeping kinds need both halves of a pair, irrelevant variables are never ones the job names,
the given variables are the server's (vars_for_job), and end to end (needs the platform's flow schema: OOA_SCHEMA or
OOA_PLATFORM) every split-job and bookkeeping gold passes the checker, about IRRELEVANT_SHARE of the split-job rows
carry irrelevant variables, bookkeeping golds are already complete (add_closers / session_fix add nothing), val rows
are jobs 2+ and never training rows, and a seed gives the same files.
Run: python training/test_round4_data.py   (or python -m pytest training/test_round4_data.py)"""
import copy
import json
import os
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_round4_data as R4     # noqa: E402

M, C, F, RS, RP = R4.M, R4.C, R4.F, R4.RS, R4.RP
CATALOG = HERE.parent / "data" / "catalog" / "catalog.jsonl"


def _step(i, action, args=None, out=None, **kw):
    s = {"id": f"s{i}", "action": action, "args": args or {}}
    if out:
        s["out"] = out
    s.update(kw)
    return s


def test_heldout_hashes_prompts_jobs_and_split_clauses():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d, "wired_composed_eval.jsonl")
        rows = [{"prompt": "Read orders.csv from Reports and log the row count. Then zip the Archive folder into "
                           "backup.zip and email it to the team."},
                {"request": "Rename every PDF in Scans by its date", "jobs": ["List the files in Inbox"]}]
        p.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n", encoding="utf-8")
        h = R4.HeldOut(dirs=[d, os.path.join(d, "missing")])
        assert h.files == [str(p)]
        assert h.hit("read ORDERS.csv from reports, and log the row count.  then zip the archive folder into "
                     "backup.zip and email it to the team")                    # normalised text
        for job in RS.split_request(rows[0]["prompt"]):
            assert h.hit(job), job                                             # each clause the splitter cuts
        assert h.hit("Rename every PDF in Scans by its date.") and h.hit("list the files in inbox")
        assert not h.hit("Read invoices.csv from Reports and log the row count") and not h.hit("")


def test_book_kinds_need_both_halves():
    db = [_step(1, "ooa.database/connect"), _step(2, "ooa.database/query"), _step(3, "ooa.database/disconnect")]
    assert R4.book_kinds({"steps": db}) == ["connect"]
    assert R4.book_kinds({"steps": db[:2]}) == []                              # connect, never disconnected
    xl = [_step(1, "ooa.excel/open", {"path": "$p"}), _step(2, "ooa.excel/get_all_cells"), _step(3, "ooa.excel/close")]
    assert R4.book_kinds({"steps": xl}) == ["office"]
    assert R4.book_kinds({"steps": xl[:2]}) == []
    lst = [_step(1, "core/set", {"variable": "seen", "value": []}),
           _step(2, "core/loop", {"iterator": "list", "over": "$xs", "as": "x"},
                 children=[_step(3, "ooa.list/add_item", {"list": "$seen", "item": "$x"})]),
           _step(4, "ooa.list/size", {"list": "$seen"}, {"count": "n"})]
    assert R4.book_kinds({"steps": lst}) == ["list"]
    assert R4.book_kinds({"steps": [lst[0], _step(5, "core/log", {"message": "x"})]}) == []
    both = db + [_step(9, "ooa.datatable/to_records", {"table": "$t"}, {"records": "r"})]
    assert R4.book_kinds({"steps": both}) == ["connect", "records"]


def test_irrelevant_vars_are_never_named_by_the_job_and_given_follow_the_server():
    import ooa_server
    flow = {"variables": [{"name": "folder", "type": "String", "direction": "input"},
                          {"name": "files", "type": "List", "direction": "local"}],
            "steps": [_step(1, "ooa.file/list", {"folder": "$folder"}, {"files": "files"}),
                      _step(2, "core/log", {"message": "$files"})]}
    before = [{"name": "folder", "type": "String"}, {"name": "invoice_table", "type": "Table"},
              {"name": "zip_file", "type": "String"}, {"name": "row_total", "type": "Number"}]
    pool = [{"flow": {"variables": [{"name": "files", "type": "List"}, {"name": "report_path", "type": "String"}]}}]
    for seed in range(30):
        got = R4.irrelevant_vars(flow, before, [], random.Random(seed), pool)
        assert 1 <= len(got) <= R4.MAX_IRRELEVANT
        assert not {v["name"] for v in got} & R4.flow_names(flow)
        lone = R4.irrelevant_vars(flow, [], [], random.Random(seed), pool)   # job 1: borrowed, never "files"
        assert [v["name"] for v in lone] == ["report_path"]
    row = {"request": "Zip them into one file.", "flow": flow, "variables": before}
    given, n_irr = R4.job_variables(row, random.Random(1), pool, False)
    assert given == ooa_server.vars_for_job(row["request"], before) == before   # a pronoun: every earlier variable
    assert n_irr == 3                                                          # all but "folder" go unused
    row = dict(row, request="List the files in the folder.")
    given, n_irr = R4.job_variables(row, random.Random(1), pool, False)
    assert given == [] and n_irr == 0
    given, n_irr = R4.job_variables(row, random.Random(1), pool, True)
    assert given and n_irr == len(given)


# ------------------------------------------------------------------------------------------------- end to end

def _schema():
    s = os.environ.get("OOA_SCHEMA") or (os.path.join(os.environ["OOA_PLATFORM"], "contracts/flow-schema/flow.v1.json")
                                         if os.environ.get("OOA_PLATFORM") else "")
    return s if s and os.path.exists(s) else None


_RECS = {}


def test_renderer_gold_dropout_is_higher_on_composed_and_long_rows():
    with tempfile.TemporaryDirectory() as d:
        r = R4.Renderer(_sft(d), "bookkeep_train.jsonl")
        short = {"steps": [_step(i, "core/log", {"message": "x"}) for i in range(3)]}
        long_ = {"steps": [_step(i, "core/log", {"message": "x"}) for i in range(R4.HARD_ACTIONS)]}
        assert r.dropout_for({"source": "bookkeep:dataflow:a.b", "flow": short}) == 0.2      # render_report's value
        assert r.dropout_for({"source": "bookkeep:compose:a+b", "flow": short}) == R4.HARD_GOLD_DROPOUT
        assert r.dropout_for({"source": "splitjobs:a+b", "flow": long_}) == R4.HARD_GOLD_DROPOUT
        assert R4.HARD_GOLD_DROPOUT == 0.5 and R4.HARD_ACTIONS == 6


def test_bookkeep_rejects_a_held_out_clause_inside_a_composed_request():
    held = R4.HeldOut()
    held.add("Log how many are down, or that all are up.")
    q = "Read orders.csv from Reports and log the row count. Then log how many are down, or that all are up."
    jobs = RS.split_request(q)
    assert len(jobs) > 1 and not held.hit(q) and any(held.hit(j) for j in jobs)
    flow = {"steps": [_step(1, "ooa.database/connect"), _step(2, "ooa.database/disconnect")]}
    rec = {"kind": "flow", "request": q, "flow": flow, "source": "dataflow:x.y"}

    class Guard:
        def leaks(self, text):
            return False
    old = (R4.complete, R4.M.usable)
    R4.complete, R4.M.usable = (lambda f, c: True), (lambda r: True)
    try:
        rows, st = R4.make_bookkeep([rec], 1, random.Random(0), {}, set(), Guard(), held)
    finally:
        R4.complete, R4.M.usable = old
    assert rows == [] and st["skipped"].get("held-out or close to an eval prompt")


def _records(schema):
    if "r" not in _RECS:
        _RECS["r"] = R4.generate_records(450, 4, str(CATALOG), schema, log=lambda *_: None)
    return _RECS["r"]


def _sft(d):
    """A small sft_render folder: the catalog, no served examples, the base render's settings (ctx-v2, compact)."""
    sft = Path(d, "sft_render")
    sft.mkdir()
    (sft / "catalog.jsonl").write_text(CATALOG.read_text(encoding="utf-8"), encoding="utf-8")
    (sft / "examples.jsonl").write_text("", encoding="utf-8")
    (sft / "render_report.json").write_text(json.dumps({"settings": {
        "k": 12, "seed": 7, "variables_rate": 0.3, "max_chars": 12000, "max_tokens": 4068, "answer_format": "compact",
        "gold_dropout": 0.2, "dropout_frac": [0.2, 0.45], "context_version": "ctx-v2"}}), encoding="utf-8")
    return sft


def _build(records, cat, out, sft, held=None):
    return R4.build(records, cat, out, 4, n_splitjobs=150, n_bookkeep=60, n_val=20,
                    skip=M.eval_skip_keys([str(HERE.parent / "eval" / "compose_requests.jsonl")]), guard=M.leak_guard(),
                    held=held or R4.HeldOut(dirs=[str(HERE.parent / "eval")]), sft=sft, log=lambda *_: None)


def _read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def test_end_to_end_rows_checked_shares_and_seeded():
    schema = _schema()
    if not schema:
        print("  (skipped: set OOA_SCHEMA or OOA_PLATFORM)")
        return
    records = _records(schema)
    cat = C.load_cat(str(CATALOG))
    with tempfile.TemporaryDirectory() as d:
        sft = _sft(d)
        man = _build(records, cat, Path(d, "a"), sft)
        out = Path(d, "a")
        assert man["rendered"] and man["seed"] == 4
        assert json.loads((out / "manifest.json").read_text())["records"] == man["records"]
        sj = _read(out / "records" / "splitjobs_records.jsonl")
        assert len(sj) == 150 == man["rows"]["splitjobs_train.jsonl"]["rows"] == len(_read(out / "splitjobs_train.jsonl"))
        share = sum(1 for r in sj if r["irrelevant"]) / len(sj)
        assert abs(share - R4.IRRELEVANT_SHARE) < 0.08, share
        procs = {}
        for r in sj:
            assert r["kind"] == "flow" and r["source"].startswith("splitjobs:") and 1 <= r["job"] <= r["of"]
            assert not M.flow_problems(cat, r["request"], r["flow"])                  # the gold passes the checker
            names = R4.flow_names(r["flow"])
            assert r["irrelevant"] == sum(1 for v in r["variables"] if v["name"] not in names)
            assert not R4.HeldOut(dirs=[str(HERE.parent / "eval")]).hit(r["request"])
            procs.setdefault((r["source"], r["of"]), set()).add(r["job"])
        assert any(len(j) > 1 for j in procs.values())
        for line in _read(out / "splitjobs_train.jsonl")[:20]:
            assert [m["role"] for m in line["messages"]] == ["user", "assistant"]
        val = _read(out / "records" / "val_splitjobs_records.jsonl")
        keys = {M.row_key(r) for r in sj}
        assert val and all(r["job"] > 1 and M.row_key(r) not in keys for r in val)
        assert all(M.tier_ok(r["source"].split(":", 1)[1].split("+"), "val") for r in val)
        assert not any(M.tier_ok(r["source"].split(":", 1)[1].split("+"), "val") for r in sj)
        bk = _read(out / "records" / "bookkeep_records.jsonl")
        assert len(bk) == 60 == len(_read(out / "bookkeep_train.jsonl"))
        for r in bk:
            assert r["bookkeeping"] == R4.book_kinds(r["flow"]) and r["bookkeeping"]
            a, b = copy.deepcopy(r["flow"]), copy.deepcopy(r["flow"])
            assert RP.add_closers(a, cat) == [] and RP.session_fix(b, cat) == []
            assert not C.R.problems(json.dumps(r["flow"], ensure_ascii=False))
        assert len({k for r in bk for k in r["bookkeeping"]}) >= 3
        # the same seed gives the same files
        _build(records, cat, Path(d, "b"), sft)
        for f in ("splitjobs_train.jsonl", "val_splitjobs.jsonl", "bookkeep_train.jsonl",
                  "records/splitjobs_records.jsonl", "records/bookkeep_records.jsonl"):
            assert Path(d, "a", f).read_bytes() == Path(d, "b", f).read_bytes(), f


def test_end_to_end_held_out_requests_never_come_back():
    schema = _schema()
    if not schema:
        print("  (skipped: set OOA_SCHEMA or OOA_PLATFORM)")
        return
    records = _records(schema)
    cat = C.load_cat(str(CATALOG))
    with tempfile.TemporaryDirectory() as d:
        held = R4.HeldOut()
        for r in records:                       # every generator request (and so every first job) held out
            if r.get("kind") == "flow":
                held.add(r["request"])
        sft = _sft(d)
        man = R4.build(records, cat, Path(d, "o"), 4, n_splitjobs=40, n_bookkeep=30, n_val=5, held=held, sft=None,
                       log=lambda *_: None)
        assert not man["rendered"] and not Path(d, "o", "splitjobs_train.jsonl").exists()
        bk = _read(Path(d, "o", "records", "bookkeep_records.jsonl"))
        assert all(r["source"].startswith("bookkeep:compose:") for r in bk)      # no single generator request
        assert man["report"]["splitjobs"]["skipped"].get("held-out prompt", 0) > 0
        assert all(not held.hit(r["request"]) for r in _read(Path(d, "o", "records", "splitjobs_records.jsonl")))
        assert sft.exists()


def test_end_to_end_job_rft_chains_are_split_checked_held_out_free_and_seeded():
    """make_round4_data --chains (round 4 job RFT prompts): one row per train-tier composed process, its jobs exactly
    as the serving splitter cuts the request, each job's gold flow passing the checker and its must list, no held-out
    request or job, the families of the jobs; the other files are not made; a seed gives the same file."""
    schema = _schema()
    if not schema:
        print("  (skipped: set OOA_SCHEMA or OOA_PLATFORM)")
        return
    records = _records(schema)
    cat = C.load_cat(str(CATALOG))
    with tempfile.TemporaryDirectory() as d:
        held = R4.HeldOut(dirs=[str(HERE.parent / "eval")])
        skip = M.eval_skip_keys([str(HERE.parent / "eval" / "compose_requests.jsonl")])
        man = R4.build_chains(records, cat, Path(d, "a"), 4, 40, skip=skip, guard=M.leak_guard(), held=held,
                              log=lambda *_: None)
        rows = _read(Path(d, "a", "records", R4.CHAINS_FILE))
        assert len(rows) == 40 == man["report"]["rows"] and man["report"]["jobs"] == sum(len(r["jobs"]) for r in rows)
        assert json.loads(Path(d, "a", "chains_manifest.json").read_text())["asked"] == 40
        assert not Path(d, "a", "splitjobs_train.jsonl").exists() and not Path(d, "a", "manifest.json").exists()
        for r in rows:
            assert r["kind"] == "chain" and r["source"] == "jobrft:" + "+".join(r["families"])
            assert r["jobs"] == RS.split_request(r["request"]) and 2 <= len(r["jobs"]) <= 4
            assert len(r["flows"]) == len(r["must"]) == len(r["families"]) == len(r["jobs"])
            assert M.tier_ok(r["families"], "train")
            assert not held.hit(r["request"]) and not any(held.hit(j) for j in r["jobs"])
            for job, flow, must in zip(r["jobs"], r["flows"], r["must"]):
                assert must == C.must_of(flow) and must
                assert not M.flow_problems(cat, job, flow)                     # the gold passes the checker
        assert len({r["request"] for r in rows}) == len(rows)
        R4.build_chains(records, cat, Path(d, "b"), 4, 40, skip=skip, guard=M.leak_guard(), held=held,
                        log=lambda *_: None)
        a, b = (Path(d, x, "records", R4.CHAINS_FILE).read_bytes() for x in ("a", "b"))
        assert a == b


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
