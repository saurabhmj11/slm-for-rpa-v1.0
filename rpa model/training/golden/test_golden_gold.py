"""Tests for the GOLD half of the golden pipeline: map_to_flows (literal substitution, review queue format, database
questions), verify_gold (rejects bad flows, derives must / must_intent / must_glue, spot-check batches), split (group
split, eval-only sources never in training, leak filter, paraphrase bank disjointness), build_attribution (every kept
row attributed, author names only there) and an offline end-to-end run.
Run: python -m pytest "training/golden/test_golden_gold.py" -q   (needs OOA_CATALOG and OOA_SCHEMA)
"""
import copy
import csv
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import golden_common as C  # noqa: E402
import gold_lib as L  # noqa: E402

CAT, SCHEMA = L.default_paths()
pytestmark = pytest.mark.skipif(not (Path(CAT).is_file() and Path(SCHEMA).is_file()),
                                reason="needs OOA_CATALOG and OOA_SCHEMA")
CFG = C.load_sources()
_INDEX = {}


def index():
    if "i" not in _INDEX:
        L.configure(CAT, SCHEMA)
        _INDEX["i"] = L.load_index(CAT)
        _INDEX["cat"] = {e["id"]: e for e in C.read_jsonl(CAT)}
    return _INDEX["i"]


def cat():
    index()
    return _INDEX["cat"]


def var(name, typ="String", direction="input", **kw):
    v = {"name": name, "type": typ, "direction": direction}
    if direction == "input":
        v.update(required=True, description=f"The {name}.")
    v.update(kw)
    return v


def step(i, action, args, out=None):
    s = {"id": f"s{i}", "action": action, "description": action, "args": args}
    if out:
        s["out"] = out
    return s


CSV_TO_JSON = {"kind": "TaskBot", "id": "csv_to_json", "name": "csv to json", "description": "csv to json",
               "variables": [var("orders_csv"), var("json_file"), var("orders", "Table", "local")],
               "steps": [step(1, "ooa.csv/read", {"path": "$orders_csv", "header": True}, {"table": "orders"}),
                         step(2, "ooa.datatable/write_to_file", {"table": "$orders", "path": "$json_file",
                                                                 "format": "json"})]}
CSV_TO_JSON_TEXT = "Read the orders.csv file and save it as a JSON file"


def row(text, flow, rid="g-000000000001", **kw):
    import extract_requests as X
    r = {"id": rid, "text": text, "flow": flow, "src": "nodered_cookbook", "src_id": rid, "url": "u",
         "license": "Apache-2.0", "license_sa": False, "eval_only": False, "group": f"nr:{rid}",
         "format_words": X.format_words(text), "op_words": X.op_words(text), "clause_count": X.clauses(text)[1],
         "candidate_request": "", "mode": "match", "substitutions": []}
    r.update(kw)
    return r


def check(r, tier="auto"):
    import verify_gold as V
    return V.check_row(r, index(), cat(), tier)


# ------------------------------------------------------------------------------------------------------ verify

def test_verify_keeps_a_good_flow_and_derives_must():
    got, reasons, _ = check(row(CSV_TO_JSON_TEXT, CSV_TO_JSON))
    assert reasons == [] and got is not None
    assert got["must"] == ["ooa.csv/read", "ooa.datatable/write_to_file"]
    assert got["must_intent"] == got["must"] and got["must_glue"] == []


def test_verify_rejects_checker_problems():
    bad = copy.deepcopy(CSV_TO_JSON)
    bad["steps"][0]["action"] = "ooa.csv/read_everything"
    got, reasons, _ = check(row(CSV_TO_JSON_TEXT, bad))
    assert got is None and reasons[0].startswith("checker")
    bad = copy.deepcopy(CSV_TO_JSON)
    bad["steps"][1]["args"]["table"] = "$undeclared"
    got, reasons, _ = check(row(CSV_TO_JSON_TEXT, bad))
    assert got is None and "undeclared" in reasons[0]


def test_verify_rejects_a_wrong_format_word():
    xl = {"kind": "TaskBot", "id": "x", "name": "x", "description": "x",
          "variables": [var("orders_xlsx"), var("json_file"), var("orders", "Table", "local")],
          "steps": [step(1, "ooa.excel/open", {"path": "$orders_xlsx"}),
                    step(2, "ooa.excel/get_all_cells", {"header": True}, {"table": "orders"}),
                    step(3, "ooa.excel/close", {"save": False}),
                    step(4, "ooa.datatable/write_to_file", {"table": "$orders", "path": "$json_file",
                                                            "format": "json"})]}
    got, reasons, _ = check(row(CSV_TO_JSON_TEXT, xl))
    assert got is None
    assert any("csv" in r for r in reasons), reasons


def test_verify_rejects_missing_bookkeeping():
    text = "Connect to the mailbox and list the unread emails"
    f = {"kind": "TaskBot", "id": "m", "name": "m", "description": "m",
         "variables": [var("imap_host"), var("user"), var("mails", "Table", "local")],
         "steps": [step(1, "ooa.email/connect", {"imap_host": "$imap_host", "user": "$user"}),
                   step(2, "ooa.email/list", {"unread_only": True}, {"table": "mails"})]}
    got, reasons, _ = check(row(text, f))
    assert got is None and any("disconnect" in r for r in reasons), reasons
    f2 = copy.deepcopy(f)
    f2["steps"].append(step(3, "ooa.email/disconnect", {}))
    got, reasons, _ = check(row(text, f2))
    assert got is not None, reasons
    assert got["must_glue"] == ["ooa.email/connect", "ooa.email/disconnect"]
    assert got["must_intent"] == ["ooa.email/list"]


def test_verify_rejects_list_add_without_start():
    f = {"variables": [var("names", "List", "local")], "steps": [step(1, "ooa.list/add_item", {"list": "$names",
                                                                                              "item": "x"})]}
    assert any("starts" in x for x in L.bookkeeping_issues(f))
    f["steps"].insert(0, step(0, "core/set", {"variable": "names", "value": []}))
    assert not L.bookkeeping_issues(f)


def test_verify_rejects_unasked_delete_and_uncovered_clause():
    f = copy.deepcopy(CSV_TO_JSON)
    f["steps"].append(step(3, "ooa.file/delete", {"path": "$orders_csv"}))
    got, reasons, _ = check(row(CSV_TO_JSON_TEXT, f))
    assert got is None and any("ooa.file/delete" in r for r in reasons), reasons
    text = CSV_TO_JSON_TEXT + ", then email the file to the finance team"
    got, reasons, _ = check(row(text, CSV_TO_JSON))
    assert got is None and any("email" in r for r in reasons), reasons


def test_verify_rejects_ungrounded_literals_and_foreign_details():
    f = copy.deepcopy(CSV_TO_JSON)
    f["steps"].insert(1, step(9, "ooa.datatable/filter", {"table": "$orders", "column": "Region", "operator": "eq",
                                                          "value": "West"}, {"table": "orders"}))
    got, reasons, _ = check(row(CSV_TO_JSON_TEXT, f))
    assert got is None and any("Region" in r or "West" in r for r in reasons), reasons
    f = copy.deepcopy(CSV_TO_JSON)
    f["steps"][0]["description"] = "Read the Globex orders"
    got, reasons, _ = check(row(CSV_TO_JSON_TEXT, f, candidate_request="read the Globex orders csv to json"))
    assert got is None and any("Globex" in r for r in reasons), reasons


def test_verify_human_tier_only_hard_fails_on_checker():
    f = copy.deepcopy(CSV_TO_JSON)
    f["steps"].append(step(3, "ooa.file/delete", {"path": "$orders_csv"}))
    got, reasons, warn = check(row(CSV_TO_JSON_TEXT, f), tier="human")
    assert got is not None and reasons == [] and warn and got["tier"] == "human"


def test_repair_is_add_only():
    f = {"kind": "TaskBot", "id": "x", "name": "x", "description": "x",
         "variables": [var("book_xlsx")],
         "steps": [step(1, "ooa.excel/open", {"path": "$book_xlsx"}),
                   step(2, "ooa.excel/set_cell", {"cell": "A1", "value": "x"}),
                   step(3, "ooa.excel/close", {})]}
    if "ooa.excel/set_cell" not in cat():
        pytest.skip("catalog has no excel/set_cell")
    fixed, notes, removed = L.add_only_repair(f, cat())
    assert removed == [] and notes and "ooa.excel/save" in L.must_of(fixed)
    assert len(L.must_of(fixed)) == len(L.must_of(f)) + 1


def test_verify_run_spot_check_batch_and_queue(tmp_path):
    import verify_gold as V
    rows = [row(CSV_TO_JSON_TEXT, CSV_TO_JSON, rid=f"g-{i:012d}") for i in range(10)]
    auto = tmp_path / "auto_gold.jsonl"
    C.write_jsonl(auto, rows)
    kept, rej, rep = V.run(auto, tmp_path, CAT, SCHEMA, log=lambda *_: None)
    assert len(kept) == 10 and not rej
    spot = tmp_path / "spot.csv"
    spot.write_text("id,ok\ng-000000000000,yes\ng-000000000001,no\n", encoding="utf-8")
    kept, rej, rep = V.run(auto, tmp_path, CAT, SCHEMA, spot=spot, queue=tmp_path / "q", log=lambda *_: None)
    assert rep["batch_failed"] and kept == [] and len(rej) == 10       # 1/2 wrong > 5%: the batch goes back
    with open(tmp_path / "q" / "requests.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 10


# --------------------------------------------------------------------------------------------------------- map

def test_substitute_puts_literals_in_and_lifts_the_rest():
    import map_to_flows as M
    f = copy.deepcopy(CSV_TO_JSON)
    f["steps"].insert(1, step(9, "ooa.datatable/filter", {"table": "$orders", "column": "Region", "operator": "eq",
                                                          "value": "West"}, {"table": "orders"}))
    text = r"Read D:\in\orders.csv, keep rows where the \"State\" column is open, save as json"
    out, subs = M.substitute(f, text, [r"D:\in\orders.csv", '"State"'])
    vs = {v["name"]: v for v in out["variables"]}
    assert vs["orders_csv"]["default"] == r"D:\in\orders.csv"
    flt = out["steps"][1]["args"]
    assert flt["column"] == "State"                                   # the request's quoted column
    assert flt["value"].startswith("$") and vs[flt["value"][1:]]["direction"] == "input"   # West: lifted
    assert L.flow_problems(out) == []
    assert len(out["steps"]) == len(f["steps"])                         # never adds or removes a step


def test_queue_uses_gold_set_template_format(tmp_path):
    import gold_set
    import map_to_flows as M
    req = {"id": "g-abc", "text": "Zip the reports folder", "src": "tldr_pages", "src_id": "x", "url": "u",
           "license": "CC-BY-4.0", "license_sa": False, "eval_only": False}
    M.write_queue(tmp_path / "rq", [M.queue_row(req, ["no match"], CSV_TO_JSON, ["dataflow:x"])], log=lambda *_: None)
    with open(tmp_path / "rq" / "requests.csv", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header[:len(gold_set.COLUMNS)] == gold_set.COLUMNS
    rows = gold_set.read_rows(tmp_path / "rq")
    assert rows[0]["id"] == "g-abc" and rows[0]["request"] == "Zip the reports folder" and rows[0]["flow_file"] == ""
    assert (tmp_path / "rq" / "g-abc.draft.json").is_file() and (tmp_path / "rq" / "READ_ME.txt").is_file()
    M.write_queue(tmp_path / "rq", [M.queue_row(req, ["again"])], log=lambda *_: None)   # same id: not added twice
    assert len(gold_set.read_rows(tmp_path / "rq")) == 1


def _pool(n=60):
    import map_to_flows as M
    recs, _ = M.generate_pool(n, 3, CAT, SCHEMA, log=lambda *_: None)
    return M.Pool(recs, index())


def test_db_question_uses_the_source_sql():
    import map_to_flows as M
    pool = _pool(80)
    if not any(L.must_of(r["flow"]) == M.DB_SHAPE for r in pool.recs):
        pool.recs.append({"request": "query the db", "source": "dataflow:web_rest_db.x", "flow": {
            "kind": "TaskBot", "id": "q", "name": "q", "description": "q",
            "variables": [var("db_server"), var("db_name")],
            "steps": [step(1, "ooa.database/connect", {"database_type": "mysql", "server": "$db_server",
                                                       "database": "$db_name"}),
                      step(2, "ooa.database/query", {"sql": "SELECT 1"}),
                      step(3, "ooa.database/disconnect", {})]}})
    req = {"id": "g-1", "text": "How many heads are older than 56 ?"}
    got = M.db_flow(req, {"query": "SELECT count(*) FROM head WHERE age > 56", "db_id": "d"}, pool)
    assert got is not None and L.flow_problems(got["flow"]) == []
    q = [s for s in got["flow"]["steps"] if s["action"] == "ooa.database/query"][0]
    assert q["args"]["sql"] == "SELECT count(*) FROM head WHERE age > 56"
    assert L.must_of(got["flow"]) == M.DB_SHAPE
    # SQL the personal-data rule would rewrite (a long number, a name) is never made gold with a changed query
    for sql in ("SELECT * FROM card WHERE card_number = 4560596484842",
                "SELECT * FROM people WHERE name = 'Mr Smith'"):
        if M.X.scrub(sql)[0] != sql:
            assert M.db_flow(req, {"query": sql, "db_id": "d"}, pool) is None, sql


def test_map_one_routes_unmatched_requests_to_review():
    import map_to_flows as M
    pool = _pool(60)
    best, reasons = M.map_one({"id": "g-2", "text": "What is the capital of the moon kingdom?", "clauses": []},
                              pool, index())
    assert reasons                                                       # never auto gold


# ------------------------------------------------------------------------------------------------------- split

def vrow(rid, text, src, eval_only=False, sa=False, group=None, must=None, **kw):
    must = must or ["ooa.csv/read", "ooa.datatable/write_to_file"]
    r = {"id": rid, "text": text, "src": src, "src_id": rid, "url": "u", "license": "x", "license_sa": sa,
         "eval_only": eval_only, "group": group or f"{src}:{rid}", "flow": CSV_TO_JSON, "must": must,
         "must_intent": L.split_must(must)[0], "must_glue": L.split_must(must)[1], "tier": "auto",
         "format_words": [], "op_words": [], "clause_count": 1, "mode": "match", "scrubbed": [],
         "author": None, "author_url": None}
    r.update(kw)
    return r


def _split(tmp_path, ver, reqs=None, eval_dir=None):
    import split as S
    vp, rp = tmp_path / "verified.jsonl", tmp_path / "requests.jsonl"
    C.write_jsonl(vp, ver)
    C.write_jsonl(rp, reqs if reqs is not None else ver)
    ed = eval_dir or (tmp_path / "evalsets")
    ed.mkdir(exist_ok=True)
    S.run(vp, rp, tmp_path / "out", ed, CAT, log=lambda *_: None)
    return tmp_path / "out"


def test_split_never_trains_on_eval_only_sources_or_groups(tmp_path):
    words = ["invoices", "payslips", "receipts", "orders", "claims", "tickets", "stock", "leads", "bills", "notes"]
    ver = []
    for i in range(40):
        w = words[i % 10]
        ver.append(vrow(f"g-a{i:03d}", f"Read the {w} csv number {i} and convert batch {i * 7} into json", "osworld",
                        eval_only=True))
        ver.append(vrow(f"g-b{i:03d}", f"Export the {w} table {i} of the shared drive {i * 13} to a json document",
                        "stackexchange_api", sa=True, group=f"stackoverflow:{i}"))
        ver.append(vrow(f"g-c{i:03d}", f"Turn sheet {i} of {w} ledger {i * 17} into json output today",
                        "nodered_cookbook", group=f"nr:{i % 7}"))
    # a group with an eval-only member pulls its other rows to the eval side
    ver.append(vrow("g-d001", "Convert the weekly vendor csv extract to json please", "conala",
                    group="stackoverflow:shared"))
    ver.append(vrow("g-d002", "Some other words entirely about mailing a zipped folder", "odex", eval_only=True,
                    group="stackoverflow:shared"))
    out = _split(tmp_path, ver)
    train = C.read_jsonl(out / "data" / "train.jsonl")
    train_sa = C.read_jsonl(out / "data" / "train_sa.jsonl")
    ev = [r for p in (out / "eval").glob("golden_eval_*.jsonl") for r in C.read_jsonl(p)]
    eval_only = {r["id"] for r in ver if r["eval_only"]}
    tr_ids = {r["id"] for r in train + train_sa}
    assert not tr_ids & eval_only
    assert "g-d001" not in tr_ids and "g-d001" in {r["id"] for r in ev}
    assert all(not r["license_sa"] for r in train) and all(r["license_sa"] for r in train_sa)
    groups_tr = {r["group"] for r in train + train_sa}
    groups_ev = {r["group"] for r in ev}
    assert not groups_tr & groups_ev                                   # a group is on one side only
    assert all(r["needs_human_check"] and r["tier"] == "auto" for r in ev)
    assert all("author" not in r for r in train + train_sa + ev)
    assert {r["probe"] for r in ev} <= {"wording", "format", "dropclause", "glue"}
    bank = json.loads((out / "data" / "paraphrase_bank.json").read_text(encoding="utf-8"))
    for a, items in bank["sources"].items():
        assert all(it["id"] not in eval_only for it in items)


def test_split_leak_filter_difflib_and_8gram(tmp_path):
    ed = tmp_path / "evalsets"
    ed.mkdir()
    C.write_jsonl(ed / "plain_requests.jsonl", [
        {"prompt": "Read the sales csv file and save the totals as a json file", "must": ["x"]},
        {"prompt": "every monday morning pick up the vendor statements from the shared portal folder and file "
                   "them", "must": ["x"]}])
    ver = [vrow("g-x1", "Read the sales csv file and save the totals as a json file.", "nodered_cookbook"),
           vrow("g-x2", "Please could you pick up the vendor statements from the shared portal folder for me, the "
                        "accounts team keeps asking about them", "nodered_cookbook"),
           vrow("g-x3", "Unzip the archive into the downloads directory", "nodered_cookbook")]
    import split as S
    for r in ver:                         # make sure the hash puts them on the training side
        r["group"] = next(g for g in (f"nr:{r['id']}:{k}" for k in range(99)) if L.stable_frac(g, "split") >= S.EVAL_SHARE)
    out = _split(tmp_path, ver, eval_dir=ed)
    ids = {r["id"] for r in C.read_jsonl(out / "data" / "train.jsonl")}
    assert ids == {"g-x3"}
    rep = (out / "leak_report.txt").read_text(encoding="utf-8")
    assert "g-x1" in rep and "g-x2" in rep and "8-gram" in rep


def test_paraphrase_bank_is_disjoint(tmp_path):
    import split as S
    idx = index()
    reqs = [{"id": f"g-p{i}", "text": t, "src": "nodered_cookbook", "license_sa": False}
            for i, t in enumerate(["Read the csv file", "Write the csv file", "Unzip the archive file",
                                   "Delete the old log files", "Send the report by email"])]
    verified = {"g-p0": {"must": ["ooa.csv/read"]}, "g-p1": {"must": ["ooa.csv/write"]}}
    bank, sources, shared = S.paraphrase_bank(reqs, verified, idx)
    seen = {}
    for a, ps in bank.items():
        for p in ps:
            assert p not in seen, f"{p!r} in {seen.get(p)} and {a}"
            seen[p] = a
    # the same phrase claimed for two actions is dropped from both
    dup = reqs + [{"id": "g-p9", "text": "Read the csv file", "src": "nodered_cookbook", "license_sa": False}]
    bank2, _, shared2 = S.paraphrase_bank(dup, {"g-p0": {"must": ["ooa.csv/read"]},
                                                "g-p9": {"must": ["ooa.excel/open", "ooa.datatable/read_csv"]}}, idx)
    flat = [p for ps in bank2.values() for p in ps]
    assert len(flat) == len(set(flat))


# ------------------------------------------------------------------------------------------------- attribution

def test_attribution_covers_every_row_and_keeps_authors_out_of_prompts(tmp_path):
    import build_attribution as A
    ver = [vrow(f"g-s{i:03d}", f"Convert the expense csv sheet {i} for region {i * 3} into json", "stackexchange_api",
                sa=True, group=f"stackoverflow:{i}", author="Zelda Quixote", author_url="https://so/u/1")
           for i in range(30)]
    ver += [vrow(f"g-o{i:03d}", f"Convert the osworld csv sheet {i} into json", "osworld", eval_only=True)
            for i in range(10)]
    out = _split(tmp_path, ver)
    rows = A.run(out, tmp_path / "requests.jsonl", log=lambda *_: None)
    att = {r["id"]: r for r in C.read_jsonl(out / "data" / "attribution.jsonl")}
    kept = A.kept_rows(out)
    assert kept and {rid for rid, _, _ in kept} <= set(att)
    assert len(rows) == len(att)
    for r in att.values():
        assert r["license"] and r["url"] and r["used_in"] and r["changes"]
        if r["src"] == "stackexchange_api":
            assert r["author"] == "Zelda Quixote" and r["license_sa"]
    md = (out / "data" / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert "Stack Overflow" in md and "OSWorld" in md and "CC BY-SA 4.0" in md
    for p in list((out / "eval").glob("*.jsonl")) + [out / "data" / "train.jsonl", out / "data" / "train_sa.jsonl",
                                                     out / "data" / "paraphrase_bank.json"]:
        assert "Zelda" not in p.read_text(encoding="utf-8"), p


def test_split_refuses_the_repo_eval_folder(tmp_path):
    import split as S
    vp = tmp_path / "v.jsonl"
    C.write_jsonl(vp, [])
    with pytest.raises(SystemExit):
        S.run(vp, vp, C.REPO / "eval", tmp_path, CAT, log=lambda *_: None)


# ------------------------------------------------------------------------------------------------- end to end

@pytest.mark.skipif(not C.samples_dir().is_dir(), reason="vetted samples not present")
def test_run_all_offline(tmp_path):
    import run_all
    rep = run_all.run(tmp_path / "work", offline=True, pool_n=120, log=lambda *_: None)
    out = tmp_path / "work" / "golden_out"
    assert rep["verify"]["kept"] > 0 and rep["attribution"]["rows"] > 0
    reqs = {r["id"]: r for r in C.read_jsonl(tmp_path / "work" / "requests.jsonl")}
    train = C.read_jsonl(out / "data" / "train.jsonl") + C.read_jsonl(out / "data" / "train_sa.jsonl")
    assert all(not reqs[r["id"]]["eval_only"] for r in train)
    assert all(r["license_sa"] for r in C.read_jsonl(out / "data" / "train_sa.jsonl"))
    att = {r["id"] for r in C.read_jsonl(out / "data" / "attribution.jsonl")}
    import build_attribution as A
    assert {rid for rid, _, _ in A.kept_rows(out)} <= att
    for p in (out / "eval").glob("golden_eval_*.jsonl"):
        for r in C.read_jsonl(p):
            assert r["must"] and (p.name.endswith("reserve.jsonl") or r["probe"] in p.name)
    with open(tmp_path / "work" / "review_queue" / "requests.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) > 0


# ---- the audit rules (21 Dec): a generator's own details, unasked control steps, questions, unnamed formats, SQL slips
RETRY_FLOW = {"kind": "TaskBot", "id": "retry_email_the_orders_export_to_my_boss", "name": "Retry: email the orders export",
              "description": "Retry: email the orders export to my boss",
              "variables": [{"name": "boss_email", "type": "String", "direction": "input",
                             "description": "Your boss's email address."}],
              "steps": [{"id": "s1", "action": "core/loop", "args": {"iterator": "times", "count": 3, "index": "a"},
                         "children": [{"id": "s2", "action": "core/try", "args": {}, "children": [
                             {"id": "s3", "action": "ooa.email/send", "args": {
                                 "to": "$boss_email", "subject": "Orders export", "body": "The orders export.",
                                 "attachments": ["$f"]}}]}]}]}


def test_audit_rules_reject_a_retry_template_for_a_plain_email():
    text = "send an email to my sister"
    src = "Please keep trying to email the oredrs export to my boss, at most 3 attempts"
    assert {"orders", "boss"} <= set(L.foreign_words_lc(text, RETRY_FLOW, src))   # "export" is a catalog word
    got = L.unasked_control(text, RETRY_FLOW)
    assert "a repeat loop" in got and "a try / catch" in got and "an attachment" in got
    assert L.unasked_control("keep trying to email the report, 3 attempts", RETRY_FLOW) == []


def test_audit_rules_questions_formats_and_sql():
    assert L.question_issues("How do I extract Flash content from a PDF file?")
    assert L.question_issues("Getting a TypeError when I read the sheet")
    assert not L.question_issues("Copy the invoices folder to the archive")
    pdf = {"steps": [{"id": "s1", "action": "ooa.pdf/extract_text", "args": {}}]}
    assert L.unmentioned_formats("extract the audio from the wav file", pdf)
    assert not L.unmentioned_formats("extract the text from the invoice", pdf)
    assert L.sql_issues("List the names", "SELECT count(*) FROM people")
    assert L.sql_issues("Show titles", "SELECT a.t FROM album a JOIN track WHERE x = 1")
    assert L.sql_issues("Show it", "SELECT name, name FROM t")
    assert L.sql_issues("Remove old leads", "DELETE FROM leads WHERE stage = 'New'")
    assert not L.sql_issues("How many heads are older than 56?", "SELECT count(*) FROM head WHERE age > 56")
