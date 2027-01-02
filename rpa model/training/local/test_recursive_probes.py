"""The recursive plan's cheap probes (notes/RECURSIVE_PLAN.md step 1), without torch:
  - selfcheck_offline.py: rescoring the saved actions gives the saved "right" (the real 3a answers of the user's PC,
    test_fixtures/round3_pc_suite/new_model.json), a pair flag with a cue word is counted true and its fix flips the
    answer in the oracle and the code-keep run, a flag on a right answer is a false alarm, the kill gate, the
    jobs-forced-to-ultra comparison, and the report is written without touching data/self_check_pairs.json
  - round3_suite.py score --only composed [--eval-mode ultra]: the composed rows alone, job by job, OOA_EVAL_MODE in
    their scoring env, the mode in the stamp and numbers.json, composed_* keys only
  - loop_probe.py (G0): the virtual layer order, settle / last-top-1 layers and the G0 verdict
Run: python training/local/test_recursive_probes.py   (or python -m pytest; set OOA_SCHEMA if the platform is elsewhere)"""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA = TRAINING.parent
for _p in (str(HERE), str(TRAINING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import selfcheck_offline as O     # noqa: E402
import round3_suite as S          # noqa: E402
import loop_probe as LP           # noqa: E402

FIX = HERE / "test_fixtures" / "round3_pc_suite"
CAT = RPA / "data" / "catalog" / "catalog.jsonl"
TABLE = {"pairs": {"ooa.pdf/extract_text": ["ooa.pdf/extract_tables"],
                   "ooa.pdf/extract_tables": ["ooa.pdf/extract_text"]},
         "cues": {"ooa.pdf/extract_tables": ["tables"], "ooa.pdf/extract_text": ["plain text"]}}


def _table(t):
    f = Path(t) / "pairs.json"
    f.write_text(json.dumps(TABLE), encoding="utf-8")
    cat, entries = O.load_catalog(CAT)
    return O.SC.load_table(f, cat), O.probe_router(entries)


# ------------------------------------------------------------------------------------------- selfcheck_offline
def test_rescoring_the_saved_actions_gives_the_saved_right():
    rows = O.eval_rows(RPA)
    sc = json.loads((FIX / "new_model.json").read_text(encoding="utf-8"))
    checked = 0
    for rid, s in sc.items():
        if s.get("verified"):
            assert O.is_right(rows[rid], s["actions"]) == bool(s["right"]), rid
            checked += 1
    assert checked > 200


def test_a_cued_pair_flag_is_true_and_its_fix_flips_the_answer():
    with tempfile.TemporaryDirectory() as t:
        table, router = _table(t)
        req = "Read the tables in the PDF report, then save them to a CSV file"
        rows = {"composed:0": {"prompt": req, "must": ["ooa.pdf/extract_tables", "ooa.csv/write"]},
                "set 1:0": {"prompt": "Get the plain text of the PDF and save it", "must": ["ooa.pdf/extract_text"]}}
        scores = {"composed:0": {"set": "composed", "right": False, "verified": True,
                                 "actions": ["ooa.pdf/extract_text", "ooa.csv/write"]},
                  "set 1:0": {"set": "set 1", "right": True, "verified": True, "actions": ["ooa.pdf/extract_text"]}}
        run = O.probe_run(router, rows, scores, table)
    pair = run["by_kind"]["pair"]
    assert pair["total"] >= 1 and pair["true"] >= 1 and pair["suggest_true"] >= 1
    assert run["recall"]["pair_defects"] == 1 and run["recall"]["pair_flagged"] == 1
    comp = run["sets"]["composed"]
    assert comp["oracle_flips"] == 1 and comp["code_keep_flips"] == 1
    assert not run["sets"]["short"].get("code_keep_breaks")          # "plain text" is its own cue: no flag


def test_candidates_replace_the_kth_step_and_insert_where_the_gold_wants():
    acts = ["a/x", "b/y", "a/x"]
    assert O.candidates({"kind": "pair", "action": "a/x", "k": 1, "suggest": "c/z"}, acts) == [["a/x", "b/y", "c/z"]]
    got = O.candidates({"kind": "uncovered", "action": None, "k": None, "suggest": "c/z"}, acts,
                       must=["a/x", "c/z", "b/y"])
    assert got == [["a/x", "c/z", "b/y", "a/x"]]
    assert O.candidates({"kind": "pair", "action": "a/x", "k": 0, "suggest": None}, acts) == []
    assert O.missing_of([["p/q", "c/z"], "b/y", "b/y"], ["c/z", "b/y"]) == ["b/y"]
    assert O.recall(["a/x", ["c/z", "d/w"]], ["a/x", "d/w"]) == 1.0


def test_gate_kills_on_low_precision_or_ceiling_and_goes_on_both():
    base = {"flags": {"total": 10}, "precision": 0.7, "sets_mean_per_run": {"composed": {"verified": 140,
                                                                                         "oracle_flips": 9}}}
    assert O.verdict(base)["verdict"] == "go"
    assert O.verdict(dict(base, precision=0.5))["verdict"] == "kill"
    low = dict(base, sets_mean_per_run={"composed": {"verified": 140, "oracle_flips": 7}})
    assert O.verdict(low)["verdict"] == "kill"
    assert O.verdict(dict(base, flags={}))["verdict"] == "kill"


def test_ultra_gain_compares_the_same_composed_set():
    with tempfile.TemporaryDirectory() as t:
        u, r = Path(t) / "u.json", Path(t) / "r.json"
        u.write_text(json.dumps({"composed_split": 21, "composed_n": 150, "eval_mode": "ultra"}), encoding="utf-8")
        r.write_text(json.dumps({"composed_split": 17, "composed_n": 150}), encoding="utf-8")
        assert O.ultra_gain(u, r)["composed_gain"] == 4
        assert O.ultra_gain(u, Path(t) / "none.json")["status"] == "not scored"
        r.write_text(json.dumps({"composed_split": 17, "composed_n": 140}), encoding="utf-8")
        assert "composed_gain" not in O.ultra_gain(u, r)


def test_cli_writes_the_report_on_the_real_3a_answers_and_never_the_frozen_table():
    frozen = RPA / "data" / O.SC.PAIRS_FILE
    had = frozen.exists()
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "probes" / "retry_probe.json"
        f = Path(t) / "pairs.json"
        f.write_text(json.dumps(TABLE), encoding="utf-8")
        rc = O.main(["--rpa", str(RPA), "--scores", str(FIX / "new_model.json"), str(Path(t) / "missing.json"),
                     "--table", str(f), "--catalog", str(CAT), "--out", str(out)])
        rep = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0 and len(rep["runs"]) == 1 and rep["gate"]["verdict"] in ("go", "kill")
    comp = rep["runs"][0]["sets"]["composed"]
    assert comp["verified"] >= 140 and comp["right"] == 19          # the 3jobs model's composed score on the PC
    assert rep["ultra"]["status"] == "not scored" and rep["table_sha"] == O.SC.table_sha(TABLE)
    assert frozen.exists() == had
    assert O.main(["--rpa", str(RPA), "--scores", "/nonexistent.json", "--table", "/nonexistent",
                   "--catalog", str(CAT), "--out", str(Path(tempfile.gettempdir()) / "x_probe.json")]) == 2


# ------------------------------------------------------------------------------------------- round3_suite composed
def test_composed_alone_in_ultra_is_its_own_scored_set():
    seen = []

    def fake_score_set(E, rpa, name, pack, rows, out_f, minutes, retries, threads, env):
        seen.append((name, dict(env), len(rows)))
        return {rid: {"set": "composed", "right": rid.endswith(":0"), "verified": True, "stops": ["end"],
                      "actions": ["ooa.csv/read"], "seconds": 10.0} for rid, _l, _r in rows}, True
    saved = (S.use_pack, S.score_set, S.suite_rows)
    comp = [(f"composed:{i}", "composed", {"prompt": f"req {i}", "must": ["ooa.csv/read"]}) for i in range(4)]
    short = [("set 1:0", "set 1", {"prompt": "x", "must": []})]
    S.use_pack = lambda rpa, pack: None
    S.score_set = fake_score_set
    S.suite_rows = lambda rpa, ev: (short + comp, comp, [])
    try:
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            pack = t / "pack"
            pack.mkdir()
            (pack / "pack.json").write_text(json.dumps({"step": 20000}), encoding="utf-8")
            rc = S.main(["--rpa", str(RPA), "score", "--pack", str(pack), "--out", str(t / "ultra"),
                         "--only", "composed", "--eval-mode", "ultra"])
            nums = json.loads((t / "ultra" / "numbers.json").read_text(encoding="utf-8"))
            stamp = json.loads((t / "ultra" / "suite_stamp.json").read_text(encoding="utf-8"))
            rc2 = S.main(["--rpa", str(RPA), "score", "--pack", str(pack), "--out", str(t / "auto"),
                          "--only", "composed"])
            auto = json.loads((t / "auto" / "numbers.json").read_text(encoding="utf-8"))
    finally:
        S.use_pack, S.score_set, S.suite_rows = saved
    (name, env, n), (_n2, env2, _k2) = seen
    assert rc == 0 and rc2 == 0 and n == 4 and name == "suite composed" and "OOA_EVAL_MODE" not in env2
    assert env["OOA_EVAL_MODE"] == "ultra" and env["OOA_SPLIT"] == "1" and env["OOA_STEP"] == "0"
    assert nums["eval_mode"] == "ultra" and "eval mode ultra" in stamp
    assert nums["composed_split"] == 1 and nums["composed_n"] == 4 and nums["composed_verified"] == 4
    assert nums["actions_per_needed"] == 1.0 and "s289" not in nums and nums["composed_p90_seconds"] == 10.0
    assert "eval_mode" not in auto and auto["composed_n"] == 4
    assert os.environ.get("OOA_EVAL_MODE") is None or os.environ.get("OOA_EVAL_MODE") != "ultra"


# ------------------------------------------------------------------------------------------- loop_probe (G0)
def test_loop_order_runs_the_span_twice():
    assert LP.loop_order(4) == [0, 1, 2, 3]
    assert LP.loop_order(16, (6, 11)) == list(range(12)) + list(range(6, 12)) + [12, 13, 14, 15]
    try:
        LP.loop_order(8, (6, 9))
        assert False, "a span past the last layer must stop"
    except SystemExit:
        pass


def test_settle_and_last_top1_layers():
    assert LP.settle_layer([False, True, False, True, True]) == 3
    assert LP.settle_layer([True, True]) == 0
    assert LP.settle_layer([True, False]) is None
    assert LP.last_top1([True, False, True, False]) == 2 and LP.last_top1([False, False]) is None


def test_g0_goes_only_on_late_near_ties():
    n = 16
    late_close = [{"right": False, "gold_rank": 2, "gap": 0.4, "last_top1": None} for _ in range(5)]
    right = [{"right": True, "settle": 14} for _ in range(5)]
    g = LP.g0_summary(late_close + right, n)
    assert g["verdict"] == "go" and g["close_share"] == 1.0 and g["late_share"] == 1.0
    far = [{"right": False, "gold_rank": 6, "gap": 3.0, "last_top1": 2} for _ in range(5)]
    assert LP.g0_summary(far + right, n)["verdict"] == "kill"
    assert LP.g0_summary(right, n)["verdict"] == "kill"
    tie = [{"right": False, "gold_rank": 2, "gap": 0.0, "last_top1": None, "pair": True}]
    assert LP.g0_summary(tie, n)["pairs"]["close"] == 1


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)):
        try:
            fn()
            print("ok  ", name)
        except Exception as ex:          # noqa: BLE001
            fails += 1
            print("FAIL", name, type(ex).__name__, ex)
    print(f"{fails} failure(s)")
    sys.exit(1 if fails else 0)
