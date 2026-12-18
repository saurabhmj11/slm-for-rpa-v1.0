"""round3_gate stage gates (notes/ROUND_4_PLAN.md D run as round 3 stages 3a-3d): start choice, probe, 3b go / kill /
one more epoch, the step-path check, 3c keep, 3d kill and the +-3 null-result rule.
Run: python -m pytest training/local/test_round3_gate_full.py   or   python training/local/test_round3_gate_full.py
(no torch needed)."""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import round3_gate as G   # noqa: E402


def run(tmp, stage, new=None, ref=None, lite=None, extra=()):
    tmp = Path(tmp)
    argv = ["stage", stage]
    for name, obj in (("new", new), ("ref", ref), ("lite", lite)):
        if obj is not None:
            f = tmp / f"{stage}_{name}.json"
            f.write_text(json.dumps(obj), encoding="utf-8")
            argv += [f"--{name}", str(f)]
    argv += ["--out", str(tmp / f"{stage}.json")] + list(extra)
    rc = G.main(argv)
    return rc, json.loads((tmp / f"{stage}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------- reading numbers
def test_scores_of_reads_flat_aliases_split_summary_and_dpo_report():
    s = G.scores_of({"289": 81, "loops": 6, "apn": 1.1, "other": 3, "scores": {"short_solved": 60}})
    assert s == {"s289": 81, "loops": 6, "actions_per_needed": 1.1, "short_solved": 60}
    split = {"requests": 150, "configs": {"whole": {"right": 12}, "split": {"right": 28},
                                          "step": {"right": 31, "stopped_early": 9}, "oracle": {"right": 36}}}
    s = G.scores_of(split)
    assert (s["composed_split"], s["composed_step"], s["composed_oracle"], s["composed_whole"]) == (28, 31, 36, 12)
    assert s["composed_n"] == 150 and abs(s["step_early_stop_rate"] - 0.06) < 1e-9
    assert G.scores_of({"heldout": {"pair_accuracy": 0.7, "pairs": 200}}) == {"heldout_pair_accuracy": 0.7}
    assert G.scores_of(None) == {} and G.scores_of({"s289": True}) == {}


def test_merge_scores_files_then_sets_and_bad_set_refused(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    a, b = tmp / "a.json", tmp / "b.json"
    a.write_text(json.dumps({"s289": 80, "loops": 9}), encoding="utf-8")
    b.write_text(json.dumps({"loops": 5}), encoding="utf-8")
    s, bad = G.merge_scores([a, b, tmp / "missing.json"], ["289=82"])
    assert s == {"s289": 82, "loops": 5} and bad == [str(tmp / "missing.json")]
    try:
        G.merge_scores([], ["nope=1"])
        raise AssertionError("an unknown key must be refused")
    except SystemExit:
        pass


def test_composed_is_scaled_to_150_and_best_of_split_and_step():
    assert G.per150({"composed_split": 20, "composed_n": 100}, "composed_split") == 30
    assert G.per150({"composed_split": 20}, "composed_split") == 20          # n unknown: as is
    assert G.composed_best({"composed_split": 25, "composed_step": 31}) == 31
    assert G.composed_best({"composed_step": 12}) == 12 and G.composed_best({}) is None


# ---------------------------------------------------------------------------------------------- start
def test_start_prefers_3jobs_only_when_at_least_as_good(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    e2 = {"s289": 83, "composed_split": 20}
    _, d = run(tmp, "start", {"s289": 83, "composed_split": 20}, e2, extra=["--new-path", "J", "--ref-path", "E"])
    assert d["lever"] == "3jobs" and d["start_path"] == "J", d                # a tie counts as at least as good
    _, d = run(tmp, "start", {"s289": 85, "composed_split": 19}, e2, extra=["--new-path", "J", "--ref-path", "E"])
    assert d["lever"] == "2e2" and d["start_path"] == "E"
    _, d = run(tmp, "start", {"s289": 82, "composed_split": 30}, e2)
    assert d["lever"] == "2e2" and d["start_path"] is None
    _, d = run(tmp, "start", {"s289": 90}, e2)                                # 3jobs not scored on composed
    assert d["lever"] == "2e2"
    assert G.gate_start({"s289": 90, "composed_split": 40}, {})[0] == "2e2"   # nothing to compare with


# ---------------------------------------------------------------------------------------------- probe
def test_probe_g1_rise_and_plan_lite(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    ref = {"wired_job_exact_pct": 10.0, "s289": 83}
    _, d = run(tmp, "probe", {"wired_job_exact_pct": 18.0, "s289": 83}, ref, {"wired_job_exact_pct": 17.0, "s289": 81})
    assert d["lever"] == "go" and d["plan_lite"] is True, d                  # +8 exactly; lite down 2
    _, d = run(tmp, "probe", {"wired_job_exact_pct": 17.9, "s289": 83}, ref, {"wired_job_exact_pct": 15.0, "s289": 80})
    assert d["lever"] == "kill_g1" and d["plan_lite"] is False, d
    _, d = run(tmp, "probe", {"wired_job_exact_pct": 12.0, "s289": 83}, ref, {"wired_job_exact_pct": 19.0, "s289": 84})
    assert d["lever"] == "go" and d["plan_lite"] is True                     # the best of both probe runs
    _, d = run(tmp, "probe", {"wired_job_exact_pct": 30.0, "s289": 83}, ref)
    assert d["lever"] == "go" and d["plan_lite"] is False                    # no lite run: keep descriptions
    rc, d = run(tmp, "probe", {"s289": 83}, ref)
    assert rc == 1 and d["lever"] == "incomplete"


# ---------------------------------------------------------------------------------------------- 3b
def test_3b_go_kill_and_one_more_epoch(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    ctrl = {"s289": 83, "composed_split": 20, "composed_n": 150}
    rc, d = run(tmp, "3b", {"s289": 80, "composed_split": 25, "composed_step": 30, "loops": 7}, ctrl)
    assert rc == 0 and d["lever"] == "go" and d["null_result"] is False, d    # step path 30 carries composed
    _, d = run(tmp, "3b", {"s289": 80, "composed_split": 30, "loops": 8}, ctrl)
    assert d["lever"] == "one_more_epoch", d                                  # loops over 7
    _, d = run(tmp, "3b", {"s289": 80, "composed_split": 30, "loops": 8}, ctrl, extra=["--extra-epoch-done"])
    assert d["lever"] == "undecided" and "control stays" in d["decision"]
    _, d = run(tmp, "3b", {"s289": 77, "composed_split": 40, "loops": 1}, ctrl)
    assert d["lever"] == "kill" and "revert" in d["decision"]
    _, d = run(tmp, "3b", {"s289": 85, "composed_split": 23, "composed_step": 22, "loops": 1}, ctrl)
    assert d["lever"] == "kill"
    _, d = run(tmp, "3b", {"s289": 82, "composed_split": 24, "loops": 3}, ctrl)
    assert d["lever"] == "one_more_epoch"
    # composed per 150: 20 of 100 requests is 30 of 150
    _, d = run(tmp, "3b", {"s289": 81, "composed_split": 20, "composed_n": 100, "loops": 2}, ctrl)
    assert d["lever"] == "go", d
    rc, d = run(tmp, "3b", {"s289": 81, "loops": 2}, ctrl)
    assert rc == 1 and d["lever"] == "incomplete"


def test_3b_null_result_band_against_the_control_or_the_plan_base(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    _, d = run(tmp, "3b", {"s289": 80, "composed_split": 23.5, "loops": 3}, {"s289": 83, "composed_split": 21})
    assert d["null_result"] is True, d                                        # -3 and +2.5: both inside
    _, d = run(tmp, "3b", {"s289": 86, "composed_split": 20, "loops": 3})     # no control: the plan's 83 / 20
    assert d["null_result"] is True and d["ref"] == {}
    _, d = run(tmp, "3b", {"s289": 87, "composed_split": 20, "loops": 3})
    assert d["null_result"] is False
    _, d = run(tmp, "null", {"s289": 84, "composed_split": 24}, {"s289": 83, "composed_split": 20})
    assert d["lever"] == "signal" and d["null_result"] is False
    _, d = run(tmp, "null", {"s289": 84, "composed_split": 22}, {"s289": 83, "composed_split": 20})
    assert d["lever"] == "null"


# ---------------------------------------------------------------------------------------------- step path
def test_step_path_check(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    _, d = run(tmp, "step", {"composed_split": 30, "composed_step": 28, "step_early_stop_rate": 0.10})
    assert d["lever"] == "keep", d                                            # 2 below, 10% is not over 10%
    _, d = run(tmp, "step", {"composed_split": 30, "composed_step": 27, "step_early_stop_rate": 0.0})
    assert d["lever"] == "kill"                                               # 3 below
    _, d = run(tmp, "step", {"composed_split": 30, "composed_step": 35, "step_early_stop_rate": 0.11})
    assert d["lever"] == "kill"                                               # stops early too often
    split = {"requests": 150, "configs": {"split": {"right": 30}, "step": {"right": 29, "stopped_early": 3}}}
    _, d = run(tmp, "step", split)
    assert d["lever"] == "keep" and abs(d["new"]["step_early_stop_rate"] - 0.02) < 1e-9
    rc, d = run(tmp, "step", {"composed_split": 30})
    assert rc == 1 and d["lever"] == "incomplete"


# ---------------------------------------------------------------------------------------------- 3c
def test_3c_keep_rules_and_the_3d_signal(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    b = {"s289": 82, "composed_split": 30, "loops": 4}
    good = {"s289": 80, "composed_split": 35, "loops": 6, "actions_per_needed": 1.15}
    _, d = run(tmp, "3c", good, b)
    assert d["lever"] == "keep" and d["run_3d"] is True, d                   # every bar exactly; loops 6 persist
    _, d = run(tmp, "3c", dict(good, composed_split=34), b)
    assert d["lever"] == "kill" and "revert to 3b" in d["decision"]
    _, d = run(tmp, "3c", dict(good, s289=79), b)
    assert d["lever"] == "kill"
    _, d = run(tmp, "3c", dict(good, actions_per_needed=1.16), b)
    assert d["lever"] == "kill"
    _, d = run(tmp, "3c", dict(good, loops=7), b)
    assert d["lever"] == "kill"
    # a rise over 50% kills even inside +2
    _, d = run(tmp, "3c", dict(good, loops=4), dict(b, loops=2))
    assert d["lever"] == "kill" and any("automatic kill" in w for w in d["why"]), d
    _, d = run(tmp, "3c", dict(good, loops=2, actions_per_needed=1.05), dict(b, loops=2))
    assert d["lever"] == "keep" and d["run_3d"] is False
    _, d = run(tmp, "3c", dict(good, loops=2), dict(b, loops=0))               # from 0 loops: the +2 rule only
    assert d["lever"] == "keep"
    rc, d = run(tmp, "3c", good, {"s289": 82})
    assert rc == 1 and d["lever"] == "incomplete"


# ---------------------------------------------------------------------------------------------- 3d
def test_3d_kill_rules(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    c = {"s289": 80, "composed_split": 35, "loops": 6, "short_solved": 60}
    good = {"composed_split": 40, "loops": 6, "short_solved": 58, "heldout_pair_accuracy": 0.65}
    _, d = run(tmp, "3d", good, c)
    assert d["lever"] == "keep", d
    for change in ({"heldout_pair_accuracy": 0.64}, {"composed_split": 39}, {"loops": 7}, {"short_solved": 57}):
        _, d = run(tmp, "3d", dict(good, **change), c)
        assert d["lever"] == "kill" and "revert to 3c" in d["decision"], (change, d)
    _, d = run(tmp, "3d", dict(good, heldout_pair_accuracy=70), c)            # a percentage is read as one
    assert d["lever"] == "keep"
    # dpo_pc's report gives the pair accuracy
    rep = Path(tmp_path or tempfile.mkdtemp()) / "dpo_report.json"
    rep.write_text(json.dumps({"heldout": {"pair_accuracy": 0.8, "pairs": 200}}), encoding="utf-8")
    f = Path(tmp_path or tempfile.mkdtemp()) / "n.json"
    f.write_text(json.dumps({"composed_split": 40, "loops": 5, "short_solved": 60}), encoding="utf-8")
    cf = Path(tmp_path or tempfile.mkdtemp()) / "c.json"
    cf.write_text(json.dumps(c), encoding="utf-8")
    out = Path(tmp_path or tempfile.mkdtemp()) / "g.json"
    assert G.main(["stage", "3d", "--new", str(f), str(rep), "--ref", str(cf), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["lever"] == "keep"
    rc, d = run(tmp, "3d", {"composed_split": 40, "loops": 6, "short_solved": 58}, c)
    assert rc == 1 and d["lever"] == "incomplete"


def test_set_overrides_and_routing_rule_still_default(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    out = tmp / "o.json"
    assert G.main(["stage", "3b", "--set", "s289=81", "composed_split=31", "loops=2", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["lever"] == "go"
    out2 = tmp / "r.json"                                    # no "stage": the step-1 routing rule as before
    rc = G.main(["--t1", str(tmp / "none.json"), "--t2", str(tmp / "none.json"), "--out", str(out2)])
    assert rc == 1 and json.loads(out2.read_text(encoding="utf-8"))["lever"] == "incomplete"


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            argc = fn.__code__.co_argcount
            fn(*([Path(tempfile.mkdtemp())] if argc else []))
            print("PASS", name)
        except Exception as ex:   # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print("FAIL", name, "-", ex)
    sys.exit(1 if failed else 0)
