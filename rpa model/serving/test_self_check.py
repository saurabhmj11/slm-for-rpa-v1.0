"""The serving self-check (serving/self_check.py; notes/RECURSIVE_PLAN.md idea 2): the frozen pair / cue table, the
switch (OOA_SELFCHECK, Policy.self_check_rounds, the installed settings.selfcheck; never without a table), suspect
flags (pair + cue word, List/Table type), the prefix route (the partner action forced into the answer's start), the
keep rule (verified and strictly better by code score, never a dropped step), the bounds and the result's records.

Needs the platform flow schema: OOA_PLATFORM or OOA_SCHEMA (skipped without it).
Run: python test_self_check.py PLATFORM_REPO   (or OOA_PLATFORM=... python -m pytest test_self_check.py)"""
import copy, json, os, shutil, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "training"))
sys.path.insert(0, str(HERE.parent / "assistant"))
import ooa_format as F          # noqa: E402
import self_check as SC         # noqa: E402

PLATFORM = next((a for a in sys.argv[1:] if os.path.isfile(os.path.join(a, "contracts", "flow-schema", "flow.v1.json"))),
                None) or os.environ.get("OOA_PLATFORM", "") or (str(Path(os.environ["OOA_SCHEMA"]).parents[2])
                                                                if os.environ.get("OOA_SCHEMA") else "")
CATALOG = str(HERE.parent / "data/catalog/catalog.jsonl")
ENV = ("OOA_SELFCHECK", "OOA_SELFCHECK_PAIRS", "OOA_SELFCHECK_MAX", "OOA_SELFCHECK_SECONDS", "OOA_SPLIT", "OOA_STEP",
       "OOA_STEADY")
REQ = "Create a new workbook report.xlsx and write the sales table into it"
TABLE = {"pairs": {"ooa.excel/open": ["ooa.excel/create_workbook"], "ooa.excel/create_workbook": ["ooa.excel/open"],
                   "ooa.datatable/to_records": ["ooa.datatable/from_records"],
                   "ooa.datatable/from_records": ["ooa.datatable/to_records"]},
         "cues": {"ooa.excel/create_workbook": ["create", "new workbook"], "ooa.excel/open": ["open"]}}


def _flow(first):
    return {"kind": "TaskBot", "id": "sc", "name": "sc", "description": REQ,
            "variables": [{"name": "xlsx_path", "type": "String", "direction": "input", "required": True},
                          {"name": "table", "type": "Table", "direction": "input", "required": True}],
            "steps": [{"id": "s1", "action": first, "description": "The workbook", "args": {"path": "$xlsx_path"}},
                      {"id": "s2", "action": "ooa.excel/write_table", "description": "Write the table",
                       "args": {"table": "$table"}},
                      {"id": "s3", "action": "ooa.excel/close", "description": "Save and close", "args": {"save": True}}]}


WRONG, RIGHT = _flow("ooa.excel/open"), _flow("ooa.excel/create_workbook")
CAT = {e["id"]: e for e in (json.loads(l) for l in open(CATALOG, encoding="utf-8"))}


def _answer(flow):
    return "Plan:\n" + "\n".join(F.plan_from_flow(flow, CAT)) + "\nFlow:\n" + F.compact(F.compact_flow(flow))


class Model:
    """A local model that writes WRONG, and continues a given prefix with RIGHT's rest after the forced action (or,
    broken=True, with text that is not a flow)."""
    def __init__(self, broken=False):
        self.calls, self.broken = [], broken

    def generate(self, prompt, attempt=0, max_tokens=None, prefix=None):
        self.calls.append((prompt, attempt, prefix))
        if prefix:
            if self.broken:
                return prefix + "{{{"
            text = F.compact(F.compact_flow(RIGHT))
            at = text.index('"ooa.excel/create_workbook"') + len('"ooa.excel/create_workbook"')
            return prefix + text[at:]
        return _answer(WRONG)


class _Env:
    def __init__(self, **kv):
        self.kv = kv

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in ENV}
        for k in ENV:
            os.environ.pop(k, None)
        self.d = Path(tempfile.mkdtemp())
        (self.d / "t.json").write_text(json.dumps(TABLE), encoding="utf-8")
        os.environ["OOA_SELFCHECK_PAIRS"] = str(self.d / "t.json")
        os.environ.update(self.kv)
        return self

    def __exit__(self, *exc):
        shutil.rmtree(self.d, ignore_errors=True)
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _server():
    if not PLATFORM or not os.path.isfile(os.path.join(PLATFORM, "contracts", "flow-schema", "flow.v1.json")):
        print("SKIP (no OOA_PLATFORM / OOA_SCHEMA)")
        return None
    import ooa_server as S
    return S


def _router(S, model, **policy):
    return S.Router(CATALOG, PLATFORM, S.Policy(**policy), model, None, None, "context")


# ------------------------------------------------------------------------------------------------- pure parts
def test_table_cues_and_sha():
    t = SC.load_table(None)
    assert t is None
    d = Path(tempfile.mkdtemp())
    try:
        (d / "t.json").write_text(json.dumps(dict(TABLE, pairs=dict(TABLE["pairs"], **{"x/none": ["y/none"]}))))
        t = SC.load_table(d / "t.json", CAT)
        assert "x/none" not in t["pairs"] and t["pairs"]["ooa.excel/open"] == ["ooa.excel/create_workbook"]
        assert SC.cue_hits("Make a NEW  Workbook, then open it", ["new workbook", "create"]) == ["new workbook"]
        assert SC.cue_hits("recreate the file", ["create"]) == []                 # whole words only
        a = SC.table_sha(TABLE)
        assert a == SC.table_sha(json.loads(json.dumps(TABLE))) and a != SC.table_sha(dict(TABLE, cues={}))
        (d / "bad.json").write_text("{cut")
        assert SC.load_table(d / "bad.json") is None and SC.file_sha(d / "bad.json") is None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_switch_env_policy_setting_and_no_table():
    class P:
        self_check_rounds = 0

    class R:
        check_table, selfcheck_setting = {"pairs": {}}, False
    with _Env():
        assert not SC.is_on(P, R)
        R.selfcheck_setting = True
        assert SC.is_on(P, R)
        os.environ["OOA_SELFCHECK"] = "0"
        assert not SC.is_on(P, R)
        os.environ["OOA_SELFCHECK"] = "1"
        R.check_table = None
        assert not SC.is_on(P, R)                         # never without a table
        R.check_table = {"pairs": {}}
        os.environ.pop("OOA_SELFCHECK")
        R.selfcheck_setting, P.self_check_rounds = False, 1
        assert SC.is_on(P, R) and SC.limits(P)[0] == 1


def test_forced_prefix_and_plan_swap():
    S = _server()
    if S is None:
        return
    with _Env():
        r = _router(S, Model())
        plan = F.plan_from_flow(WRONG, CAT)
        sus = SC.suspects(r, REQ, WRONG, r.check_table, plan=plan)
        pair = [x for x in sus if x["kind"] == "pair"]
        assert pair and pair[0]["action"] == "ooa.excel/open" and pair[0]["suggest"] == "ooa.excel/create_workbook"
        assert pair[0]["k"] == 0 and "create" in pair[0]["why"]
        pre = SC.forced_prefix(r, REQ, WRONG, plan, pair[0])
        assert pre.endswith('"action":"ooa.excel/create_workbook"') and pre.count("ooa.excel/write_table") == 1
        head = pre.split(F.FLOW_HEAD)[0]
        assert "(ooa.excel/create_workbook)" in head and "(ooa.excel/open)" not in head
        # its own cue said too: no flag; the partner in the flow already: no flag
        assert not [x for x in SC.suspects(r, REQ + " and open it", WRONG, r.check_table) if x["kind"] == "pair"]
        both = copy.deepcopy(WRONG)
        both["steps"].insert(0, copy.deepcopy(RIGHT["steps"][0]))
        assert not [x for x in SC.suspects(r, REQ, both, r.check_table) if x["kind"] == "pair"]
        assert SC.better((0, 0, 0, 3), (0, 1, 0, 3)) and not SC.better((0, 0, 0, 1), (0, 1, 0, 3))
        assert not SC.better((0, 1, 0, 2), (0, 1, 0, 3))      # fewer steps alone never wins


def test_type_flag_suggests_the_partner():
    S = _server()
    if S is None:
        return
    with _Env():
        r = _router(S, Model())
        flow = {"kind": "TaskBot", "id": "t", "name": "t",
                "variables": [{"name": "folder", "type": "String", "direction": "input", "required": True},
                              {"name": "files", "type": "List", "direction": "local"},
                              {"name": "records", "type": "List", "direction": "output"}],
                "steps": [{"id": "s1", "action": "ooa.file/list", "args": {"folder": "$folder$"},
                           "out": {"files": "files"}},
                          {"id": "s2", "action": "ooa.datatable/to_records", "args": {"table": "$files$"},
                           "out": {"records": "records"}}]}
        sus = [x for x in SC.suspects(r, "List the files in a folder as records", flow, r.check_table)
               if x["kind"] == "type"]
        assert sus and sus[0]["action"] == "ooa.datatable/to_records" and sus[0]["got"] == "List"
        assert sus[0]["suggest"] == "ooa.datatable/from_records"
        assert SC.fix_problems(sus[0])[0] == "ooa.datatable/to_records.table gets a List from ooa.file/list"


# ------------------------------------------------------------------------------------------------- the router
def test_router_keeps_a_strictly_better_fix_by_the_prefix_route():
    S = _server()
    if S is None:
        return
    with _Env(OOA_SELFCHECK="1", OOA_SPLIT="0", OOA_STEP="0"):
        m = Model()
        r = _router(S, m)
        assert r.check_table and S.selfcheck_on(r.policy, r)
        res = r.run(REQ, mode="fast")
        assert res["verified"], res
        acts = [s["action"] for s in json.loads(res["flow"])["steps"]]
        assert acts[0] == "ooa.excel/create_workbook", acts
        sc = res["self_check"]
        assert sc["fixed"] == 1 and sc["kept_route"] == "prefix" and sc["tries"] <= SC.MAX_GENS
        assert sc["suspects"][0]["kind"] == "pair" and sc["table"] == SC.table_sha(TABLE)
        tried = [t for t in res["attempts"] if t.get("source") == "self_check"]
        assert tried and tried[0]["route"] == "prefix" and tried[0]["ok"]
        assert any(p and p.endswith('"ooa.excel/create_workbook"') for _, _, p in m.calls)
        assert any("self-check" in x for x in res["repairs"])


def test_switch_off_and_unhelpful_fixes_leave_the_answer():
    S = _server()
    if S is None:
        return
    with _Env(OOA_SELFCHECK="0", OOA_SPLIT="0", OOA_STEP="0"):
        m = Model()
        res = _router(S, m).run(REQ, mode="fast")
        assert res["verified"] and "self_check" not in res and len(m.calls) == 1
        assert json.loads(res["flow"])["steps"][0]["action"] == "ooa.excel/open"
    with _Env(OOA_SELFCHECK="1", OOA_SPLIT="0", OOA_STEP="0", OOA_SELFCHECK_MAX="1"):
        m = Model(broken=True)                                # the retry fails the checker: the answer stays
        res = _router(S, m).run(REQ, mode="fast")
        assert res["verified"] and json.loads(res["flow"])["steps"][0]["action"] == "ooa.excel/open"
        assert res["self_check"]["fixed"] == 0 and res["self_check"]["tries"] == 1 and len(m.calls) == 2
        assert [t["ok"] for t in res["attempts"] if t.get("source") == "self_check"] == [False]


def test_installed_setting_turns_it_on():
    S = _server()
    if S is None:
        return
    d = Path(tempfile.mkdtemp())
    try:
        ex = F.ExampleIndex.from_flows([("Read a csv file and save it as excel", WRONG)])
        ex.save(d / "examples.jsonl")
        (d / "render_report.json").write_text(json.dumps({"settings": {"selfcheck": True}}), encoding="utf-8")
        (d / SC.PAIRS_FILE).write_text(json.dumps(TABLE), encoding="utf-8")
        with _Env():
            os.environ.pop("OOA_SELFCHECK_PAIRS")              # the table beside the examples
            r = S.Router(CATALOG, PLATFORM, S.Policy(), Model(), None, str(d / "examples.jsonl"), "context")
            assert r.selfcheck_setting is True and r.check_table["path"] == str(d / SC.PAIRS_FILE)
            assert S.selfcheck_on(r.policy, r)
            (d / "render_report.json").write_text(json.dumps({"settings": {"selfcheck": "yes"}}), encoding="utf-8")
            r = S.Router(CATALOG, PLATFORM, S.Policy(), Model(), None, str(d / "examples.jsonl"), "context")
            assert r.selfcheck_setting is False and not S.selfcheck_on(r.policy, r)
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print(f"PASS {name}")
    print(f"ALL {n} SELF-CHECK TESTS PASSED")
