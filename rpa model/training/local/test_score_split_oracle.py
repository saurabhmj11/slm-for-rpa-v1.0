"""score_split.py's oracle mode (round 3 step 0): the gold job split of a composed eval row, the gold split fed to
Router._split_run (a stub generator, no torch: the gold split gives exactly the gold flow, where the server's own
splitter keeps the request whole and the stub drops a job), the plan's rule and the flag the data maker reads.
The Router part needs the platform's flow schema (OOA_PLATFORM or a folder argument) and skips without it.
Run: python test_score_split_oracle.py [PLATFORM]   (or OOA_PLATFORM=... python -m pytest -q test_score_split_oracle.py)"""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA = TRAINING.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(RPA / "serving"))
import score_split as SS           # noqa: E402
import request_split as RS         # noqa: E402

PLATFORM = next((a for a in sys.argv[1:] if os.path.isfile(os.path.join(a, "contracts", "flow-schema", "flow.v1.json"))),
                None) or os.environ.get("OOA_PLATFORM", "")
HAS_PLATFORM = bool(PLATFORM) and os.path.isfile(os.path.join(PLATFORM, "contracts", "flow-schema", "flow.v1.json"))


def _skip(why):
    if "pytest" in sys.modules:                  # under pytest: a real skip; as a script: say so and go on
        sys.modules["pytest"].skip(why)
    print("SKIP:", why)
    return True


# ---------------------------------------------------------------------------------------------- the gold split
def test_gold_split_of_a_composed_row():
    row = {"prompt": "Read the sales CSV in C:\\data and keep the West rows. Once that is done, zip the "
                     "reports folder and mail it to the boss.", "source": "compose:tables.a+files.b"}
    assert SS.n_parts(row) == 2
    assert SS.oracle_jobs(row) == ["Read the sales CSV in C:\\data and keep the West rows.",
                                   "Zip the reports folder and mail it to the boss."]
    # a part that holds a join word itself: the cut is not known (never guessed)
    amb = dict(row, prompt=row["prompt"].replace(" and keep", ". Then keep"))
    assert SS.oracle_jobs(amb) is None
    # a row's own jobs win (wired eval rows, no sequence word between the parts)
    own = {"prompt": "read the csv and zip the folder", "source": "wired:a+b",
           "jobs": ["read the csv", "zip the folder and mail it"]}
    assert SS.oracle_jobs(own) == ["Read the csv.", "Zip the folder and mail it."]
    assert SS.oracle_jobs({"prompt": "list the files in a folder", "source": "set 1"}) is None


def test_eval_composed_rows_have_their_gold_split():
    rows, table = SS.oracle_rows(RPA / "eval")
    comp = [r for r in rows if r[1] == "composed"]
    assert len(comp) >= 140, len(comp)                   # 149 of 150 today (one part holds a join word itself)
    assert all(len(table[r[2]["prompt"]]) == SS.n_parts(r[2]) for r in comp)
    rows5, table5 = SS.oracle_rows(RPA / "eval", 5)
    assert len(rows5) == 5 and set(table5) == {r[2]["prompt"] for r in rows5}


def test_install_oracle_answers_the_gold_jobs_only_for_known_requests():
    req = "Read the sales CSV and keep the West rows, and zip the reports folder and mail it to the boss."
    jobs = ["Read the sales CSV and keep the West rows.", "Zip the reports folder and mail it to the boss."]
    before = RS.split_request
    try:
        orig = SS.install_oracle({req: jobs})
        assert RS.split_request(" " + req.replace(" ", "  ")) == jobs        # whitespace does not matter
        other = "List the files in C:\\in. Then email the list to the boss please."
        assert RS.split_request(other) == orig(other)
        assert SS.install_oracle({}) is orig                                 # installing again never stacks
    finally:
        RS.split_request = before


def test_oracle_score_process_installs_the_split_and_passes_the_rest(monkeypatch=None):
    d = Path(tempfile.mkdtemp())
    (d / "jobs.json").write_text(json.dumps({"a long request": ["job one here", "job two here"]}), encoding="utf-8")
    seen, before, real = [], RS.split_request, SS.E.main
    SS.E.main = lambda argv: seen.append((list(argv), RS.split_request("a long request"))) or 0
    try:
        assert SS.main(["oracle-score", "--jobs", str(d / "jobs.json"), "--rpa", "X", "--out", "Y"]) == 0
    finally:
        SS.E.main, RS.split_request = real, before
    assert seen == [(["score", "--rpa", "X", "--out", "Y"], ["job one here", "job two here"])]


# ---------------------------------------------------------------------------------------------- the rule / the flag
def test_rule_eight_of_150_sets_the_mix_flag():
    v = SS.oracle_verdict(20, 28, 150)
    assert v["oracle_minus_model"] == 8 and v["splitter_error_dominates"]
    assert v["recommend_mix"] == {"G2": 0.18, "G1": 0.24}
    v = SS.oracle_verdict(20, 27, 150)
    assert not v["splitter_error_dominates"] and v["recommend_mix"] is None
    assert SS.oracle_verdict(20, 28, 149)["splitter_error_dominates"]            # scaled to 150
    assert not SS.oracle_verdict(0, 8, 30)["splitter_error_dominates"]           # too few requests to decide
    assert not SS.oracle_verdict(30, 20, 150)["splitter_error_dominates"]


def test_data_maker_reads_the_flag():
    d = Path(tempfile.mkdtemp())
    p = d / "summary.json"
    p.write_text(json.dumps(dict(SS.oracle_verdict(20, 30, 150), mode="oracle")), encoding="utf-8")
    assert SS.recommended_mix(p) == {"G2": 0.18, "G1": 0.24}
    p.write_text(json.dumps(dict(SS.oracle_verdict(20, 22, 150), mode="oracle")), encoding="utf-8")
    assert SS.recommended_mix(p) is None
    assert SS.recommended_mix(d / "none.json") is None


# ---------------------------------------------------------------------------------------------- Router._split_run
def test_gold_split_gives_the_exact_gold_flow():
    if not HAS_PLATFORM:
        _skip("no platform folder (OOA_PLATFORM): the Router checks flows against the platform's schema")
        return
    os.environ.setdefault("OOA_PLATFORM", PLATFORM)
    import test_layers as TL                     # serving's scripted model and flows (no torch)
    import reward_v4 as V
    from model_backend import FakeModel
    F, S = TL.F, TL.S
    csv, lst = TL.CSV_TO_EXCEL, FakeModel.FLOWS["list the files in a folder"]
    request = TL.CSV_REQ + " and list the files in a folder."
    assert len(RS.split_request(request)) == 1   # the server's own splitter keeps it whole
    jobs = [TL.CSV_REQ + ".", "List the files in a folder."]
    gold = F.merge_flows([csv, lst], request)

    def answer(req, prompt, attempt):
        r = req.lower().rstrip(".")
        if r.startswith("read a csv") and "list the files" not in r:
            return TL.plan_answer(csv)
        if r == "list the files in a folder":
            return TL.plan_answer(lst)
        return TL.plan_answer(csv)               # the whole request: the stub drops the second job
    before, env = RS.split_request, os.environ.get("OOA_SPLIT")
    os.environ["OOA_SPLIT"] = "1"
    try:
        m = TL.Scripted(answer)
        r = S.Router(TL.CATALOG, PLATFORM, S.Policy(), m, None, None, "context")
        whole = r.run(request, mode="fast")
        SS.install_oracle({request: jobs})
        m = TL.Scripted(answer)
        r = S.Router(TL.CATALOG, PLATFORM, S.Policy(), m, None, None, "context")
        res = r.run(request, mode="fast")
    finally:
        RS.split_request = before
        if env is None:
            os.environ.pop("OOA_SPLIT", None)
        else:
            os.environ["OOA_SPLIT"] = env
    assert "split" not in whole
    assert res["verified"] and res["split"] == jobs, res
    assert [F.request_of(p) for p in m.prompts] == jobs
    flow = json.loads(res["flow"])
    acts = [s["action"] for s in TL.F.to_dollar_name_dollar(gold)["steps"]]
    assert [s["action"] for s in flow["steps"]] == acts
    g = {"kind": "flow", "flow": gold, "request": request}
    got = V.reward(g, TL.plan_answer(flow))
    assert got["exact"] == 1.0 and got["label"] == "ok", got
    assert V.reward(g, TL.plan_answer(json.loads(whole["flow"])))["exact"] == 0.0


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed")


def test_split_only_scores_the_job_by_job_run_alone():
    """--split-only (round3_run --code-check): one run, OOA_SPLIT=1, its median and slowest-10% times."""
    seen, saved = [], (SS.E.current_pack, SS.E.newest, SS.long_rows, SS.E.run_scoring)
    rows = [(f"r{i}", "s", {"prompt": "x"}) for i in range(10)]

    def scoring(rpa, label, *a):
        seen.append((label, os.environ.get("OOA_SPLIT")))
        return {r[0]: {"set": "composed", "right": i < 4, "verified": True, "seconds": float(i + 1)} for i, r in enumerate(rows)}
    try:
        SS.E.current_pack = lambda rpa: (Path(rpa), "c", "e", "f")
        SS.E.newest = lambda d: 20000
        SS.long_rows = lambda d, limit=0: rows
        SS.E.run_scoring = scoring
        with tempfile.TemporaryDirectory() as t:
            assert SS.main(["--rpa", t, "--out", t, "--split-only"]) == 0
            s = json.loads((Path(t) / "summary.json").read_text(encoding="utf-8"))
    finally:
        SS.E.current_pack, SS.E.newest, SS.long_rows, SS.E.run_scoring = saved
    assert seen == [("split split", "1")] and list(s["configs"]) == ["split"]
    assert s["configs"]["split"]["right"] == 4 and s["requests"] == 10 and "gained" not in s
    assert s["split_median_s"] == 6.0 and s["split_p90_s"] == 10.0
