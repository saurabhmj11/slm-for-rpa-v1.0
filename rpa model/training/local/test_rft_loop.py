"""The loop (stage 3c2, notes/RECURSIVE_PLAN.md idea 1), without torch:
  - round3_gate.py stage loop: incomplete / stop (289 lost, 0-GPU gates) / probe (gates passed, no probe yet) / go or
    stop by the probe's pass@1 gain; stage 3c-iter: revert / stop / continue / keep, --prev merged from files;
  - rft_loop.py: round_stats buckets, pass gaps and confusion hits; probe-set frozen once made;
  - make_rft_data.py: the curriculum spec, the easy prompts of an earlier round, carried rows (dedup, cap).
Run: python training/local/test_rft_loop.py   (or python -m pytest training/local/test_rft_loop.py)"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import round3_gate as G      # noqa: E402
import rft_loop as L         # noqa: E402
import make_rft_data as M    # noqa: E402

GOOD = {"s289": 110, "pass_gap_pts": 14, "pass_gap_multi_pts": 8, "pass_gap_state_pts": 6, "hard_kept": 2000,
        "confusion_hit_rate": 0.4}
REF = {"s289": 111, "loops": 4}


def test_gate_loop():
    assert G.gate_loop({"s289": 110}, REF)[0] == "incomplete"
    assert G.gate_loop(dict(GOOD, s289=100), REF)[0] == "stop"                     # 289 lost
    for k, v in (("pass_gap_pts", 9), ("pass_gap_multi_pts", 4), ("pass_gap_state_pts", 4), ("hard_kept", 1499),
                 ("confusion_hit_rate", 0.2), ("confusion_hit_rate", None)):
        assert G.gate_loop(dict(GOOD, **{k: v}), REF)[0] == "stop", (k, v)
    assert G.gate_loop(dict(GOOD, pass_gap_state_pts=None), REF)[0] == "probe"     # no state prompts: not judged
    assert G.gate_loop(GOOD, REF)[0] == "probe"
    assert G.gate_loop(dict(GOOD, probe_pass1_pct=43), dict(REF, probe_pass1_pct=40))[0] == "go"
    assert G.gate_loop(dict(GOOD, probe_pass1_pct=42.9), dict(REF, probe_pass1_pct=40))[0] == "stop"


NEW = {"s289": 110, "loops": 5, "actions_per_needed": 1.0, "hard_kept": 800, "probe_pass1_pct": 47,
       "distinct_sequences": 90}
PREV = {"probe_pass1_pct": 43, "loops": 4, "distinct_sequences": 100}


def test_gate_3c_iter():
    assert G.gate_3c_iter({}, PREV, REF)[0] == "incomplete"
    assert G.gate_3c_iter(dict(NEW, s289=108), PREV, REF)[0] == "revert"
    assert G.gate_3c_iter(dict(NEW, loops=6.5), dict(PREV, loops=4), dict(REF, loops=6))[0] == "revert"
    assert G.gate_3c_iter(NEW, PREV, REF)[0] == "continue"
    assert G.gate_3c_iter(dict(NEW, probe_pass1_pct=45.5), PREV, REF)[0] == "keep"
    assert G.gate_3c_iter(dict(NEW, probe_pass1_pct=44.9), PREV, REF)[0] == "stop"
    assert G.gate_3c_iter(dict(NEW, hard_kept=299), PREV, REF)[0] == "stop"
    for bad in ({"loops": 6.1}, {"actions_per_needed": 1.2}, {"distinct_sequences": 84}):
        assert G.gate_3c_iter(dict(NEW, **bad), dict(PREV, loops=5), REF)[0] == "stop", bad


def test_stage_cli_merges_prev():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        files = {}
        for name, d in (("n", {k: v for k, v in NEW.items() if k != "probe_pass1_pct"}),
                        ("pr", {"probe_pass1_pct": 47}), ("p1", {"loops": 4, "distinct_sequences": 100}),
                        ("p2", {"probe_pass1_pct": 43}), ("r", REF)):
            files[name] = t / f"{name}.json"
            files[name].write_text(json.dumps(d), encoding="utf-8")
        out = t / "gate.json"
        G.main(["stage", "3c-iter", "--new", str(files["n"]), str(files["pr"]), "--prev", str(files["p1"]),
                str(files["p2"]), "--ref", str(files["r"]), "--out", str(out)])
        rep = json.loads(out.read_text(encoding="utf-8"))
        assert rep["lever"] == "continue" and rep["prev"]["probe_pass1_pct"] == 43, rep
        assert "loop" in G.STAGES and "3c-iter" in G.STAGES


def test_round_stats():
    recs = [{"parts": 1}, {"parts": 2}, {"parts": 3, "kind": "continue"}]
    ok, bad = {"strict": True}, {"strict": False}
    old = M.strict_ok
    M.strict_ok = lambda v: bool(v.get("strict"))
    try:
        samples = [{"i": 0, "v4": [ok, ok], "texts": ["a", "b"]},
                   {"i": 1, "v4": [bad, ok], "texts": ["a", "b"]},
                   {"i": 2, "v4": [bad, bad], "texts": ["a", "b"]}]
        st = L.round_stats(recs, samples, lambda s, t: (None, None), {})
    finally:
        M.strict_ok = old
    assert st["prompts"] == 3 and st["hard_prompts"] == 1
    assert st["pass1_pct"] == 33.33 and st["passk_pct"] == 66.67 and st["pass_gap_pts"] == 33.33
    assert st["pass_gap_multi_pts"] == 50.0 and st["pass_gap_state_pts"] == 0.0
    assert st["buckets"]["parts1"]["pass_at_1_pct"] == 100.0 and st["confusion_hit_rate"] is None


def test_confusion():
    swaps = {"x": ["y"]}
    assert L.confusion([(["x"], False), (["y"], True)], ["y"], swaps) == (True, True)
    assert L.confusion([(["x"], False), (["z"], False)], ["y"], swaps) == (True, False)
    assert L.confusion([(["y"], False)], ["y"], swaps) == (False, False)
    # the gold already has the wrong pick once (open a workbook, then write the table): counts, not sets
    sw = {"excel/open": ["excel/write_table", "excel/create_workbook"], "excel/write_table": ["excel/open"],
          "datatable/to_records": ["datatable/from_records"], "datatable/from_records": ["datatable/to_records"]}
    gold = ["excel/open", "excel/write_table", "excel/save"]
    assert L.confusion([(["excel/open", "excel/open", "excel/save"], False), (gold, True)], gold, sw) == (True, True)
    assert L.confusion([(["excel/open", "excel/open", "excel/save"], False)], gold, sw) == (True, False)
    g2 = ["file/list", "datatable/from_records", "datatable/to_records"]
    bad = ["file/list", "datatable/to_records", "datatable/to_records"]
    assert L.confusion([(bad, False), (bad, False)], g2, sw) == (True, False)


def test_curriculum_easy_and_carry():
    assert M.parse_curriculum("") is None
    assert M.parse_curriculum("1:1,2:1") == {1: 0.5, 2: 0.5}
    assert M.n_parts({"parts": ["a", "b", "c", "d"]}) == 3 and M.n_parts({}) == 1
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        old = t / "old.jsonl"
        old.write_text("\n".join(json.dumps({"messages": [{"content": u}]}) for u in ("a", "b", "c")) + "\n",
                       encoding="utf-8")
        rows = [{"messages": [{"content": "a"}]}]
        out, rep = M.carry_rows(rows, [old], cap=3)
        assert rep["carried"] == 2 and rep["rows"] == 3 and rep["dropped"] == 1
        assert sorted(r["messages"][0]["content"] for r in out) == ["a", "b", "c"]
        out, rep = M.carry_rows(rows, [old], cap=2)
        assert rep["rows"] == 2


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:
                failed += 1
                import traceback
                traceback.print_exc()
                print(f"FAIL {name}: {e}")
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)
