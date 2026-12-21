"""make_state_rows (round 3 G3 state rows, kind "continue"): the state lines (request_split.state_block) and their
format, one continue row per prefix with the gold's next block as the target, the stop row, distractor rows only
where the later block shares no variable, the stop / distractor shares, the model-sample (DAgger) cut at the longest
exactly aligned prefix with the target renamed to the model's names and the gold-prefix fallback, the render (state
block right after the request, stop answer), and on generated records: every target passes make_jobs_data's checks
with the done blocks' variables given, depth 3 and 4 appear, no held-out family pair, a seed gives the same rows.

The format and row logic need no schema. The checks on generated records need the platform flow schema (OOA_SCHEMA)
and are skipped without it; RPA_RECORDS (generator records) is used when set, else records are generated (about 25 s).
Run: python test_state_rows.py   (or python -m pytest training/test_state_rows.py)"""
import copy, json, os, random, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "serving"))
import make_state_rows as S     # noqa: E402
import make_jobs_data as M      # noqa: E402
import request_split as RS      # noqa: E402

C = S.C
ROOT = os.path.dirname(HERE)
CATALOG = os.environ.get("OOA_CATALOG") or os.path.join(ROOT, "data", "catalog", "catalog.jsonl")
SCHEMA = os.environ.get("OOA_SCHEMA") or os.path.join(ROOT, "platform", "contracts", "flow-schema", "flow.v1.json")


def _v(name, typ="String", direction="local"):
    v = {"name": name, "type": typ, "direction": direction}
    if direction == "input":
        v.update(required=True, description=f"The {name}.")
    return v


def _flow(fid, variables, steps):
    return {"kind": "TaskBot", "id": fid, "name": fid, "description": fid, "variables": variables, "steps": steps}


# job 1 reads a CSV, keeps the open rows and writes them to an output CSV
J1 = _flow("j1", [_v("orders_csv", direction="input"), _v("table", "Table"), _v("kept", "Table"),
                  _v("out_csv", direction="input")],
           [{"id": "s1", "action": "ooa.csv/read", "args": {"path": "$orders_csv"}, "out": {"table": "table"}},
            {"id": "s2", "action": "ooa.datatable/filter",
             "args": {"table": "$table", "column": "Status", "operator": "equals", "value": "Open"},
             "out": {"table": "kept"}},
            {"id": "s3", "action": "ooa.csv/write", "args": {"table": "$kept", "path": "$out_csv"}}])
# job 2 lists a folder's files and logs each (shares nothing with job 1)
J2 = _flow("j2", [_v("folder", direction="input"), _v("files", "List"), _v("f")],
           [{"id": "s4", "action": "ooa.file/list", "args": {"folder": "$folder"}, "out": {"files": "files"}},
            {"id": "s5", "action": "core/loop", "args": {"iterator": "list", "over": "$files", "as": "f"},
             "children": [{"id": "s6", "action": "core/log", "args": {"message": "${f}"}}]}])
# job 3 mails job 1's output CSV (reads job 1's out_csv)
J3 = _flow("j3", [_v("out_csv", direction="input"), _v("boss_email", direction="input")],
           [{"id": "s7", "action": "ooa.email/send",
             "args": {"to": "$boss_email", "subject": "Open orders", "attachments": ["$out_csv"]}}])


def _proc(flows, request="Read orders.csv, keep the open rows and save them, list the Logs folder, mail the CSV."):
    jobs, given = [], []
    for f in flows:
        jobs.append({"flow": copy.deepcopy(f), "before": copy.deepcopy(given)})
        given = M.add_variables(given, f["variables"])
    return {"request": request, "source": "state:compose:test", "jobs": jobs}


# ---------------------------------------------------------------------------------------------- format

def test_state_block_format():
    assert RS.state_block([]) == RS.DONE_HEADER + " " + RS.NOTHING_YET + "\n" + RS.LIVE_HEADER + " " + RS.NO_VARIABLES
    b = RS.state_block([J1["steps"], J2["steps"]], J1["variables"] + J2["variables"])
    lines = b.split("\n")
    assert lines[0] == RS.DONE_HEADER
    assert lines[1] == "1. csv/read -> $table; datatable/filter -> $kept; csv/write"
    assert lines[2] == "2. file/list -> $files; loop $files: (core/log)"
    assert lines[3].startswith(RS.LIVE_HEADER + " $table(Table), $kept(Table), $files(List)")
    assert "$orders_csv(String)" in lines[3] and "$out_csv(String)" in lines[3] and "$f(" not in lines[3]
    # the server's verified blocks write $name$: the same lines
    dollar = json.loads(json.dumps(J1["steps"]).replace('"$table"', '"$table$"').replace('"$kept"', '"$kept$"'))
    assert RS.state_block([dollar], J1["variables"]) == RS.state_block([J1["steps"]], J1["variables"])
    # the stop answer is reward_v4's
    import reward_v4 as RV
    assert RS.STOP_ANSWER == RV.STOP_TEXT and RS.is_stop("All parts done.") and RS.is_stop(" all parts done ")
    assert not RS.is_stop("Plan:\n1. All parts done") and RV.is_stop(RS.STOP_ANSWER)


def test_state_user_puts_the_block_after_the_request():
    user = "Read the file.\n### Context\nActions:\n- x"
    assert RS.state_user(user, "B1\nB2") == "Read the file.\nB1\nB2\n### Context\nActions:\n- x"
    assert RS.state_budget(2600, "x" * 100) == 2499 and RS.state_budget(50, "x" * 100) == 0


def test_long_block_lines_are_cut():
    steps = [{"action": "ooa.file/copy", "args": {"source": f"$a{i}"}, "out": {"path": f"p{i}"}} for i in range(40)]
    line = RS.block_line(steps)
    assert len(line) == RS.BLOCK_CHARS and line.endswith(" ...")


# ---------------------------------------------------------------------------------------------- rows

def test_one_row_per_prefix_and_a_stop_row():
    p = _proc([J1, J2, J3])
    cont, stop, dis = S.process_rows(p, random.Random(1))
    assert [len(r["done"]) for r in cont] == [0, 1, 2]
    for k, r in enumerate(cont):
        assert r["kind"] == "continue" and not r["stop"] and r["flow"] == p["jobs"][k]["flow"] and r["job"] == k + 1
        assert r["done"] == [j["flow"]["steps"] for j in p["jobs"][:k]] and not r["distractor"]
        assert r["variables"] == p["jobs"][k]["before"]                   # Router._split_run's accumulation
    assert stop["stop"] and stop["answer"] == RS.STOP_ANSWER and len(stop["done"]) == 3 and "flow" not in stop
    assert stop["job"] == 4 and stop["of"] == 3


def test_distractor_only_where_the_later_block_shares_nothing():
    p = _proc([J1, J2, J3])
    seen = set()
    for seed in range(40):
        d = S.distractor_row(p, random.Random(seed))
        assert d is not None and d["distractor"]
        k = d["job"] - 1
        later = d["done"][-1]
        m = next(i for i, j in enumerate(p["jobs"]) if j["flow"]["steps"] == later)
        assert m > k and d["done"][:-1] == [j["flow"]["steps"] for j in p["jobs"][:k]]
        seen.add((k, m))
    # job 3 reads job 1's out_csv: never written before job 1; job 2 shares nothing with job 1 or job 3
    assert (0, 2) not in seen and seen <= {(0, 1), (1, 2)} and seen
    assert S.distractor_row(_proc([J1, J3]), random.Random(0)) is None


def test_stop_and_distractor_shares():
    procs = [_proc([J1, J2, J3], f"request number {i}") for i in range(200)] + \
            [_proc([J1, J2], f"short request {i}") for i in range(200)]
    rows, st = S.make_rows(procs, 1000, 3)
    assert len(rows) == 1000 and st["stop"] == 150 and st["distractor"] == 100, st
    assert all(r["answer"] == RS.STOP_ANSWER for r in rows if r["stop"])
    assert S.make_rows(procs, 1000, 3)[0] == rows                          # a seed gives the same rows


def test_stop_share_is_a_parameter_and_a_shortfall_is_reported():
    """Round 4 (--stop-share 0.35): the stop share is a parameter (default STOP_SHARE, the round-3 rows); too few
    stop rows are reported as stop_short instead of being hidden in continue rows."""
    procs = [_proc([J1, J2, J3], f"request number {i}") for i in range(200)] + \
            [_proc([J1, J2], f"short request {i}") for i in range(200)]
    base = S.make_rows(procs, 1000, 3)
    assert S.make_rows(procs, 1000, 3, stop_share=S.STOP_SHARE) == base
    assert "stop_short" not in base[1] and "distractor_short" not in base[1]
    rows, st = S.make_rows(procs, 1000, 3, stop_share=0.35)
    assert len(rows) == 1000 and st["stop"] == 350 and "stop_short" not in st, st
    few = procs[:100]                                       # 100 processes: 100 stop rows, 350 wanted
    rows, st = S.make_rows(few, 1000, 3, stop_share=0.35)
    assert st["stop"] == 100 and st["stop_short"] == 250, st


# ---------------------------------------------------------------------------------------------- render

def _render_env():
    import ooa_format as F, retrieval
    entries = [json.loads(l) for l in open(CATALOG, encoding="utf-8") if l.strip()]
    return F, {e["id"]: e for e in entries}, retrieval.ActionIndex(entries)


def test_render_puts_the_state_after_the_request():
    F, cat, ix = _render_env()
    p = _proc([J1, J2, J3])
    cont, stop, _ = S.process_rows(p, random.Random(1))
    for rec in cont + [stop]:
        row = S.render_state(rec, cat, ix, None, random.Random(2), 12, F.MAX_ROW_CHARS, F.MAX_ROW_TOKENS,
                             "compact", 0.0, None, F.CONTEXT_V2)
        user, answer = row["messages"][0]["content"], row["messages"][1]["content"]
        block = RS.state_block(rec["done"], rec["variables"])
        assert user.startswith(" ".join(p["request"].split()) + "\n" + block + "\n" + F.CONTEXT_HEADER), user[:400]
        assert F.row_fits(row)
        if rec["stop"]:
            assert answer == RS.STOP_ANSWER
        else:
            assert answer.startswith("Plan:") and "Flow:" in answer
            want = [s["action"] for s in rec["flow"]["steps"]]
            assert [s["action"] for s in json.loads(answer.split("Flow:", 1)[1])["steps"]] == want


# ---------------------------------------------------------------------------------------------- generated records

_REAL = {}


def _real():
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
    cat = C.load_cat(CATALOG)
    procs = S.make_processes(recs, 160, 5, cat)
    _REAL["v"] = (recs, cat, procs)
    return _REAL["v"]


def test_generated_processes_and_rows():
    got = _real()
    if got is None:
        return
    recs, cat, procs = got
    kinds = Counter(p["source"].split(":")[1] for p in procs)
    assert kinds["wired"] and kinds["compose"] and kinds["link"], kinds
    depths = Counter(len(p["jobs"]) for p in procs if p["source"].startswith("state:wired"))
    assert depths[3] and depths[4], depths                     # depth 3 / 4 appear (only as state or job rows)
    for p in procs:
        fams = p["source"].split(":", 2)[2].split("+")
        assert all(C.tier(a, b) is None for i, a in enumerate(fams) for b in fams[i + 1:]), fams
    rows, st = S.make_rows(procs, 300, 5)
    assert len(rows) == 300 and st["stop"] == 45 and st["distractor"] == 30, st
    for p in procs:
        flows = [j["flow"] for j in p["jobs"]]
        assert not any(S.block_problems(cat, p["request"], flows, k) for k in range(len(flows))), p["source"]
    for r in rows:
        if r["stop"]:
            continue
        given = {v["name"] for v in r["variables"]}
        if r["job"] == r["of"]:                                     # the last block: the full checks
            assert not M.flow_problems(cat, r["request"], r["flow"], given), (r["source"], r["job"])
        if r["source"].startswith("state:wired") and r["job"] > 1 and not r["distractor"]:
            assert r["parts"] and r["glue_edges"]
    assert S.make_processes(recs, 40, 9, cat) == S.make_processes(recs, 40, 9, cat)


def test_samples_cut_at_the_longest_aligned_prefix():
    got = _real()
    if got is None:
        return
    import ooa_format as F
    recs, cat, procs = got
    rv = S._rv(CATALOG)
    why = Counter()

    def text(flow):
        return "Plan:\n" + "\n".join(F.plan_from_flow(flow, cat)) + "\nFlow:\n" + F.compact(flow)
    renamed = 0
    for p in procs:
        f1, f2 = p["jobs"][0]["flow"], p["jobs"][1]["flow"]
        # the answer: job 1 as the gold has it (one of its products renamed), then job 2 without its real steps
        made = [n for n in M.made_by(f1["steps"]) if n in M.read_by(f2["steps"])]
        ans = copy.deepcopy(f1)
        if made:
            ans = C._rename(ans, made[0], made[0] + "_x")
            for v in ans["variables"]:
                if v["name"] == made[0]:
                    v["name"] = made[0] + "_x"
        flow = dict(ans, steps=ans["steps"] + [{"id": "zz1", "action": "core/log", "args": {"message": "done"}}])
        row, k = S.sample_row(p, text(flow), cat, rv, why)
        assert k == 1 and row["prefix"] == "sample" and not row["stop"] and row["job"] == 2
        assert len(row["done"]) == 1 and [s["action"] for s in row["done"][0]][:len(f1["steps"])] == \
            [s["action"] for s in f1["steps"]]
        if made:
            renamed += 1
            assert made[0] + "_x" in M.read_by(row["flow"]["steps"]) and made[0] not in M.read_by(row["flow"]["steps"])
            assert any(v["name"] == made[0] + "_x" for v in row["variables"])
        # the whole gold aligns: a stop row with the model's own blocks
        whole = S._gold_prefix(p, len(p["jobs"]))
        row, k = S.sample_row(p, text(dict(f1, **whole)), cat, rv, why)
        assert k == len(p["jobs"]) and row["stop"] and len(row["done"]) == k
    assert renamed, "no process whose job 2 reads a product of job 1"
    # nothing aligned: no sample row; make_rows then keeps gold prefixes (and at most SAMPLE_SHARE sample rows)
    p = procs[0]
    junk = {"variables": [], "steps": [{"id": "q", "action": "core/log", "args": {"message": "x"}}]}
    assert S.sample_row(p, text(dict(p["jobs"][0]["flow"], **junk)), cat, rv, why) is None
    samples = [(p, text(p["jobs"][0]["flow"])) for p in procs] * 3
    rows, st = S.make_rows(procs, 200, 5, samples, cat, CATALOG)
    n_cont = 200 - 30 - 20
    assert 0 < st["sample"] <= round(n_cont * S.SAMPLE_SHARE) + 30, st
    assert all(r["prefix"] == "gold" for r in S.make_rows(procs, 200, 5)[0])


def test_build_writes_the_files():
    got = _real()
    if got is None:
        return
    import tempfile
    recs, cat, _ = got
    d = tempfile.mkdtemp()
    rows, procs, st = S.build(recs[:500], cat, d, 60, 3, log=lambda *_: None)
    out = M.read_jsonl(os.path.join(d, "state_records.jsonl"))
    assert out == rows and len(out) == 60 and all(r["kind"] == "continue" for r in out)
    assert M.read_jsonl(os.path.join(d, "state_processes.jsonl")) == procs
    assert json.load(open(os.path.join(d, "state_report.json")))["rows"] == 60


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"ALL {len(tests)} STATE ROWS TESTS PASSED")
