"""The self-check's install gate and its kit parts (notes/RECURSIVE_PLAN.md idea 2), without torch:
  - round3_gate.py stage selfcheck: on / off / kill / incomplete by the plan's numbers (2 seeds averaged with --runs;
    the frozen table's sha carried into the gate JSON, two different tables = incomplete);
  - round3_suite numbers: 289 verified and the p90 / median time per request;
  - round3_suite selfcheck-install: settings.selfcheck true (and the table copied beside the examples) only when the
    gate said on, the table is the scored one and the installed model is the gated pack's; install resets it;
  - round3_suite selfcheck without a table: nothing scored (exit 2); the score runs' folders and seeds;
  - training/build_selfcheck_pairs.py: pairs from SWAPS / step 0 / mined own answers, cue words backed by training
    requests, eval files refused, eval requests dropped, an existing table kept (frozen).
Run: python training/local/test_selfcheck_gate.py   (or python -m pytest training/local/test_selfcheck_gate.py)"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA = TRAINING.parent
for _p in (str(HERE), str(TRAINING), str(RPA / "serving")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import round3_gate as G            # noqa: E402
import round3_suite as S           # noqa: E402
import self_check as SC            # noqa: E402
import build_selfcheck_pairs as B  # noqa: E402

TABLE = {"pairs": {"ooa.excel/open": ["ooa.excel/create_workbook"]}, "cues": {"ooa.excel/create_workbook": ["new"]}}
OFF = {"s289": 110, "s289_verified": 200, "composed_split": 20, "composed_n": 150, "loops": 4,
       "actions_per_needed": 1.1, "p90_seconds": 40.0, "wired_composed_right": 30}


def _on(**kw):
    return dict(OFF, **kw)


def test_gate_levers():
    lever, why = G.gate_selfcheck(_on(composed_split=27, p90_seconds=55.0), OFF)
    assert lever == "on", why
    assert G.gate_selfcheck(_on(composed_split=25), OFF)[0] == "off"                  # +5: keep off, re-test
    assert G.gate_selfcheck(_on(composed_split=22), OFF)[0] == "kill"                 # under +3
    assert G.gate_selfcheck(_on(composed_split=30, s289=107), OFF)[0] == "kill"       # 289 down 3
    assert G.gate_selfcheck(_on(composed_split=30, s289=108), OFF)[0] == "off"        # 289 down 2
    assert G.gate_selfcheck(_on(composed_split=30, s289_verified=198), OFF)[0] == "off"
    assert G.gate_selfcheck(_on(composed_split=30, p90_seconds=61.0), OFF)[0] == "off"
    assert G.gate_selfcheck(_on(composed_split=30, loops=5), OFF)[0] == "off"
    assert G.gate_selfcheck(_on(composed_split=30, actions_per_needed=1.3), OFF)[0] == "off"
    assert G.gate_selfcheck(_on(composed_split=30, wired_composed_right=29), OFF)[0] == "off"
    no_time = {k: v for k, v in _on(composed_split=30).items() if k != "p90_seconds"}
    assert G.gate_selfcheck(no_time, OFF)[0] == "off"                                # time not measured: no install
    assert G.gate_selfcheck({}, OFF)[0] == "incomplete"


def test_gate_stage_main_two_seeds_and_the_table():
    d = Path(tempfile.mkdtemp())
    try:
        files = {}
        for name, nums in (("off0", OFF), ("off1", _on(composed_split=22, s289=112)),
                           ("on0", _on(composed_split=28, selfcheck="on", selfcheck_table="abc")),
                           ("on1", _on(composed_split=26, s289=111, selfcheck="on", selfcheck_table="abc"))):
            files[name] = d / f"{name}.json"
            files[name].write_text(json.dumps(nums), encoding="utf-8")
        out = d / "gate.json"
        code = G.main(["stage", "selfcheck", "--runs", "--ref", str(files["off0"]), str(files["off1"]),
                       "--new", str(files["on0"]), str(files["on1"]), "--out", str(out)])
        rep = json.loads(out.read_text(encoding="utf-8"))
        assert code == 0 and rep["lever"] == "on" and rep["table"] == "abc", rep          # mean 27 vs 21: +6
        assert rep["new"]["composed_split"] == 27 and rep["ref"]["s289"] == 111
        files["on1"].write_text(json.dumps(_on(composed_split=26, selfcheck_table="other")), encoding="utf-8")
        code = G.main(["stage", "selfcheck", "--runs", "--ref", str(files["off0"]), "--new", str(files["on0"]),
                       str(files["on1"]), "--out", str(out)])
        rep = json.loads(out.read_text(encoding="utf-8"))
        assert code == 1 and rep["lever"] == "incomplete"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_numbers_have_verified_and_time():
    res = {f"set 1:{i}": {"set": "set 1", "right": i < 3, "verified": i < 7, "seconds": float(i), "stops": ["end"],
                          "actions": []} for i in range(10)}
    n = S.numbers_of(res)
    assert n["s289"] == 3 and n["s289_verified"] == 7 and n["median_seconds"] == 4.0 and n["p90_seconds"] == 9.0
    got = G.scores_of(n)
    assert got["s289_verified"] == 7 and got["p90_seconds"] == 9.0


def _fake_model(d, step):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"model_{step:06d}.pt").write_bytes(b"weights")
    (d / f"meta_{step:06d}.json").write_text("{}", encoding="utf-8")


def test_selfcheck_install_only_on_a_passing_gate():
    t = Path(tempfile.mkdtemp())
    old_here = SC.HERE
    try:
        rpa, pack = t / "rpa", t / "pack"
        _fake_model(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8", 2000)
        (rpa / "sft").mkdir(parents=True)
        (rpa / "sft" / "render_report.json").write_text(json.dumps({"settings": {"split": True}}), encoding="utf-8")
        (pack / "sft").mkdir(parents=True)
        (pack / "sft" / "examples.jsonl").write_text("{}\n", encoding="utf-8")
        (pack / "sft" / SC.PAIRS_FILE).write_text(json.dumps(TABLE), encoding="utf-8")
        _fake_model(pack / "nanochat_base" / "chatsft_checkpoints" / "d8", 2000)
        (pack / "pack.json").write_text(json.dumps({"install_step": 2000}), encoding="utf-8")
        SC.HERE = t / "none" / "serving"                    # no repo table: only the pack's counts
        sha = SC.table_sha(TABLE)
        gate = t / "gate.json"

        def run(lever, table=sha, with_pack=True):
            gate.write_text(json.dumps({"lever": lever, "decision": "d", "table": table}), encoding="utf-8")
            argv = ["--rpa", str(rpa), "selfcheck-install", "--gate", str(gate)] + (["--pack", str(pack)]
                                                                                    if with_pack else [])
            assert S.main(argv) == 0
            return json.loads((rpa / "sft" / "render_report.json").read_text(encoding="utf-8"))["settings"]
        assert run("off") == {"split": True, "selfcheck": False}
        assert not (rpa / "sft" / SC.PAIRS_FILE).exists()
        assert run("on", table="changed")["selfcheck"] is False                 # the table changed after scoring
        (pack / "pack.json").write_text(json.dumps({"install_step": 1500}), encoding="utf-8")
        assert run("on")["selfcheck"] is False                                  # another model is installed
        (pack / "pack.json").write_text(json.dumps({"install_step": 2000}), encoding="utf-8")
        st = run("on")
        assert st == {"split": True, "selfcheck": True}
        assert SC.file_sha(rpa / "sft" / SC.PAIRS_FILE) == sha
        gate.write_text("{cut", encoding="utf-8")
        assert S.main(["--rpa", str(rpa), "selfcheck-install", "--gate", str(gate)]) == 2
    finally:
        SC.HERE = old_here
        shutil.rmtree(t, ignore_errors=True)


def test_selfcheck_scoring_needs_a_table_and_names_its_runs():
    t = Path(tempfile.mkdtemp())
    old_here = SC.HERE
    try:
        SC.HERE = t / "none" / "serving"
        (t / "pack" / "sft").mkdir(parents=True)
        (t / "pack" / "sft" / "examples.jsonl").write_text("{}\n", encoding="utf-8")
        assert S.main(["--rpa", str(RPA), "selfcheck", "--pack", str(t / "pack"), "--out", str(t / "sc")]) == 2
        runs = S.selfcheck_runs(t / "sc", 2)
        assert [(r[0], r[2], r[3]) for r in runs] == [("off_s0", "off", 0), ("off_s1", "off", 100000),
                                                      ("on_s0", "on", 0), ("on_s1", "on", 100000)]
        a = S.build_parser().parse_args(["score", "--pack", "p", "--out", "o", "--selfcheck", "on"])
        assert a.selfcheck == "on"
    finally:
        SC.HERE = old_here
        shutil.rmtree(t, ignore_errors=True)


def test_off_s0_reuses_the_suite_answers_with_a_my_requests_file():
    """The suite's stamp ends with its --my-requests path (the runner passes one when my_requests.jsonl exists): the
    289 / wired-composed answers do not depend on it, so seed 0 off still reuses them."""
    import argparse
    t = Path(tempfile.mkdtemp())
    old_here, old_main = SC.HERE, S.main
    try:
        SC.HERE = t / "none" / "serving"
        pack = t / "pack"
        (pack / "sft").mkdir(parents=True)
        (pack / "sft" / "examples.jsonl").write_text("{}\n", encoding="utf-8")
        (pack / "sft" / SC.PAIRS_FILE).write_text(json.dumps(TABLE), encoding="utf-8")
        _fake_model(pack / "nanochat_base" / "chatsft_checkpoints" / "d8", 2000)
        suite = t / "suite"
        suite.mkdir()
        (suite / "s289.json").write_text("{}", encoding="utf-8")
        # the stamp score_main writes (suite_key: pack, eval folder, my-requests file, code, switches)
        mine_key = S.suite_key(RPA, str(pack), "ev", str(t / "my_requests.jsonl"))
        (suite / "suite_stamp.json").write_text(json.dumps(mine_key), encoding="utf-8")
        S.main = lambda argv: 4                                   # no scoring here: every run "unfinished"
        a = argparse.Namespace(rpa=str(RPA), pack=str(pack), out=str(t / "sc"), seeds=2, minutes=1, retries=0,
                               threads=2, eval_dir="ev", off_from=str(suite))
        assert S.selfcheck_main(a) == 4
        assert (t / "sc" / "off_s0" / "s289.json").exists()
        # the off_s0 stamp is the one score_main computes for that run (before: a short key that never matched, so
        # the copied answers were wiped and scored again)
        assert json.loads((t / "sc" / "off_s0" / "suite_stamp.json").read_text(encoding="utf-8")) == \
            S.suite_key(RPA, str(pack), "ev", None, threads=2)
        shutil.rmtree(t / "sc")
        (suite / "suite_stamp.json").write_text(json.dumps(["other"] + mine_key[1:]), encoding="utf-8")
        assert S.selfcheck_main(a) == 4 and not (t / "sc" / "off_s0" / "s289.json").exists()   # another model
    finally:
        SC.HERE, S.main = old_here, old_main
        shutil.rmtree(t, ignore_errors=True)


# ------------------------------------------------------------------------------------------------- the table
CAT = {"ooa.excel/open": {"id": "ooa.excel/open", "name": "Open workbook", "description": "Open an existing workbook."},
       "ooa.excel/create_workbook": {"id": "ooa.excel/create_workbook", "name": "Create workbook",
                                     "description": "Create a new empty workbook."},
       "ooa.excel/save": {"id": "ooa.excel/save", "name": "Save", "description": "Save the workbook."},
       "ooa.excel/close": {"id": "ooa.excel/close", "name": "Close", "description": "Close the workbook."}}


def _rec(req, acts):
    return {"request": req, "flow": {"steps": [{"action": a} for a in acts]}}


def test_builder_pairs_cues_and_leak_rule():
    recs = [_rec(f"Create a new workbook out{i}.xlsx", ["ooa.excel/create_workbook"]) for i in range(5)]
    recs += [_rec(f"Open the workbook in{i}.xlsx and read it", ["ooa.excel/open"]) for i in range(5)]
    recs += [_rec("Create a new workbook secret.xlsx", ["ooa.excel/create_workbook"])]
    ans = "Plan:\n1. Save (ooa.excel/save)\nFlow:\n" + json.dumps({"steps": [{"action": "ooa.excel/close"}]})
    samples = [{"gold_old": {"actions": ["ooa.excel/save"]}, "texts": [ans] * 3}]
    t = B.build(CAT, recs, samples, min_count=3, banned={B.norm("Create a new workbook secret.xlsx")})
    assert t["pairs"]["ooa.excel/open"] == ["ooa.excel/create_workbook"]
    assert t["pairs"]["ooa.excel/save"] == ["ooa.excel/close"] and t["mined_pairs"] == {
        "ooa.excel/save -> ooa.excel/close": 3}
    assert "create" in t["cues"]["ooa.excel/create_workbook"] and "open" in t["cues"]["ooa.excel/open"]
    assert t["counts"]["records_dropped_eval"] == 1 and t["cue_source"]["ooa.excel/open"] == "mined"
    # a partner description that says the word ("or create a new one") does not veto a cue the requests back
    cat2 = dict(CAT, **{"ooa.excel/open": dict(CAT["ooa.excel/open"],
                                               description="Open a workbook, or create a new one.")})
    t2 = B.build(cat2, recs, [], min_count=3)
    assert "new" in t2["cues"]["ooa.excel/create_workbook"] and "new" not in t2["cues"]["ooa.excel/open"]
    assert B.is_eval_path(Path("train_data/round3/4jobs/records/eval/wired_heldout_jobs.jsonl"))
    assert B.is_eval_path(Path("x/jobs_val_records.jsonl")) and not B.is_eval_path(Path("x/jobs_records.jsonl"))
    d = Path(tempfile.mkdtemp())
    try:
        (d / "eval").mkdir()
        (d / "eval" / "r.jsonl").write_text("{}\n", encoding="utf-8")
        try:
            B.main(["--rpa", str(RPA), "--records", str(d / "eval" / "r.jsonl"), "--samples", "--out",
                    str(d / "t.json")])
            raise AssertionError("an eval file was mined")
        except SystemExit as e:
            assert "REFUSED" in str(e)
        (d / "t.json").write_text(json.dumps(TABLE), encoding="utf-8")
        assert B.main(["--rpa", str(RPA), "--records", "--samples", "--out", str(d / "t.json")]) == 0
        assert json.loads((d / "t.json").read_text(encoding="utf-8")) == TABLE        # frozen: kept as it was
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print(f"PASS {name}")
    print(f"ALL {n} SELF-CHECK GATE TESTS PASSED")
