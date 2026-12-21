"""Recipe 5one (round 4 SFT, notes/ROUND4_FIX_PLAN.md 4b): the token shares of the plan's data table (whole composed
flows 20%, split-job rows 18%, base singles 18%, wired + twins 15%, 3jobs replay 8%, drills 5%, decomposition + long
4%, own_fix 4%, bookkeeping 3%, state 3%, other replay 2%), each named file reaching its share in a real-sized round,
synth_train never read, the optional new files' shares going to the others when missing, plan_for_local's branch and
the split / step marks, and the 4jobs / 4rft recipes unchanged.
Standard library only. Run: python test_recipe_5one.py   (or python -m pytest training/test_recipe_5one.py)"""
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sft_setup as T             # noqa: E402

# a real-sized round 4 folder: the 4jobs files, the round files, the base SFT files, the new files
STATS = {"wired_jobs_train.jsonl": (24000, 1150), "state_train.jsonl": (11000, 1450),
         "grammar_split_train.jsonl": (7500, 130), "own_fix_train.jsonl": (5600, 1500),
         "jobs_train.jsonl": (12000, 1100), "split_train.jsonl": (12000, 300), "synth_train.jsonl": (28381, 1100),
         "natural_train.jsonl": (5484, 1100), "core_train.jsonl": (1015, 900), "chains_train.jsonl": (832, 1050),
         "combos_train.jsonl": (2048, 1100), "tools_train.jsonl": (1497, 1000), "notask_train.jsonl": (359, 250),
         "scenarios_train.jsonl": (474, 1450), "targeted_train.jsonl": (4000, 900), "v5_train.jsonl": (50000, 900),
         "beginner_train.jsonl": (20000, 800), "session_train.jsonl": (3000, 1000), "wording_train.jsonl": (1600, 900),
         "clarify_train.jsonl": (900, 700), "fix_train.jsonl": (6000, 1500), "train_flows.jsonl": (93, 1700),
         "train_catalog.jsonl": (2550, 60), "synth_pattern.jsonl": (7533, 1700),
         "dataflow_big_train.jsonl": (149400, 1960), "compose_train.jsonl": (60000, 2600),
         "compose2e2_train.jsonl": (20000, 2200), "glue2e_train.jsonl": (12000, 1800),
         "nearmiss2e_train.jsonl": (8000, 1400), "pairdrill_train.jsonl": (3000, 900),
         "decomposition_train.jsonl": (6000, 1800), "long_train.jsonl": (3000, 1700),
         "splitjobs_train.jsonl": (30000, 1000), "bookkeep_train.jsonl": (6000, 900),
         "fix2e2_train.jsonl": (6000, 1500), "reword2e_train.jsonl": (6000, 1300)}
BUDGET = 2500 * 32768          # the plan: 2,500 steps x 32,768 tokens


def _share(views, st, names):
    total = sum(views[n] * st[n][0] * st[n][1] for n in views)
    return sum(views[n] * st[n][0] * st[n][1] for n in names if n in views) / total


def test_shares_and_replay_sum_to_one_and_hold_the_plan_table():
    s = T.REFINE5_SHARES
    assert abs(sum(s.values()) + T.REFINE5_REPLAY - 1.0) < 1e-5
    groups = [(T.REFINE5_COMPOSED, 0.20), (T.REFINE5_SPLITJOBS, 0.18), (T.REFINE5_BASE, 0.18), (T.REFINE5_WIRED, 0.15),
              (T.REFINE5_JOBS, 0.08), (T.REFINE5_DRILLS, 0.05), (T.REFINE5_LONG, 0.04), (T.REFINE5_FIX, 0.04),
              (T.REFINE5_BOOKKEEP, 0.03), (T.REFINE5_STATE, 0.03)]
    for g, want in groups:
        assert abs(sum(g.values()) - want) < 1e-4, (g, want)
    assert T.REFINE5_REPLAY == 0.02
    assert set(T.REFINE5_COMPOSED) == {"compose2e2_train.jsonl", "compose_train.jsonl", "dataflow_big_train.jsonl",
                                       "glue2e_train.jsonl"}
    assert "synth_train.jsonl" not in s


def test_each_named_file_reaches_its_share_in_a_real_sized_round():
    views, st = T.plan_refine5(dict(STATS), BUDGET)
    assert "synth_train.jsonl" not in views and "synth_train.jsonl" not in st
    assert all(v <= T.REFINE2B_MAX_VIEWS + 1e-9 for v in views.values())
    capped = 0
    for n, want in T.REFINE5_SHARES.items():
        got = _share(views, st, [n])
        if views[n] >= T.REFINE2B_MAX_VIEWS - 1e-6:          # a small file read twice is all it has (notask ...)
            assert got <= want * 1.15, (n, got, want)
            capped += 1
            continue
        assert abs(got - want) < 0.15 * want + 1e-3, (n, got, want)
    assert capped <= 6
    assert abs(_share(views, st, T.REFINE5_COMPOSED) - 0.20) < 0.01        # up from about 3% in 4jobs
    others = [n for n in views if n not in T.REFINE5_SHARES]
    assert _share(views, st, others) < 0.03


def test_composed_files_get_far_more_than_in_4jobs():
    v4, st4 = T.plan_refine4(dict(STATS), BUDGET)
    v5, st5 = T.plan_refine5(dict(STATS), BUDGET)
    assert _share(v5, st5, T.REFINE5_COMPOSED) > 3 * _share(v4, st4, T.REFINE5_COMPOSED)
    assert _share(v5, st5, ["wired_jobs_train.jsonl"]) < _share(v4, st4, ["wired_jobs_train.jsonl"])
    assert _share(v5, st5, ["state_train.jsonl"]) < _share(v4, st4, ["state_train.jsonl"])


def test_missing_optional_files_give_their_share_to_the_others():
    st = {n: v for n, v in STATS.items() if n not in T.REFINE5_OPTIONAL}
    views, st = T.plan_refine5(st, BUDGET)
    assert not set(T.REFINE5_OPTIONAL) & set(views)
    assert T.recipe_missing(st, "5one") == []
    assert _share(views, st, T.REFINE5_COMPOSED) > 0.20                    # scaled up, not lost


def test_plan_for_local_branch_needs_and_marks():
    with tempfile.TemporaryDirectory() as d:
        for n in ("wired_jobs_train.jsonl", "state_train.jsonl", "v5_train.jsonl", "synth_train.jsonl",
                  "compose_train.jsonl"):
            Path(d, n).write_text('{"messages": []}\n' * 20, encoding="utf-8")
        v, st, _b, lines = T.plan_for_local(d, "refine", 40, 32768, recipe="5one")
        assert "synth_train.jsonl" not in v
        miss = T.recipe_missing(st, "5one")
        assert "compose2e2_train.jsonl" in miss and "own_fix_train.jsonl" in miss
        assert "splitjobs_train.jsonl" not in miss and "bookkeep_train.jsonl" not in miss      # optional
        assert any(l.startswith("! recipe 5one") for l in lines)
    assert "5one" in T.SPLIT_RECIPES and "5one" in T.STEP_RECIPES and T.REFINE5_RECIPES == ("5one",)
    assert "5one" not in T.REFINE4_RECIPES + T.REFINE4RFT_RECIPES


def test_4jobs_and_4rft_are_unchanged():
    """The 4jobs / 4rft shares and plans are those of the committed file before 5one (git HEAD), when git has it."""
    try:
        old_src = subprocess.run(["git", "show", "HEAD:./sft_setup.py"], cwd=HERE, capture_output=True, text=True,
                                 timeout=30)
    except (OSError, subprocess.SubprocessError):
        print("  (skipped: no git)")
        return
    if old_src.returncode != 0 or "def refine4_shares" not in old_src.stdout:
        print("  (skipped: sft_setup.py not in git HEAD)")
        return
    old = types.ModuleType("sft_setup_head")
    old.__file__ = str(HERE / "sft_setup.py")
    exec(compile(old_src.stdout, "sft_setup_head", "exec"), old.__dict__)
    assert old.refine4_shares() == T.refine4_shares() and old.REFINE4_REPLAY == T.REFINE4_REPLAY
    assert old.refine4_shares(0.24, 0.18) == T.refine4_shares(0.24, 0.18)
    assert old.plan_refine4(dict(STATS), BUDGET) == T.plan_refine4(dict(STATS), BUDGET)
    assert old.refine4rft_shares() == T.refine4rft_shares()
    st = dict(STATS, **{"rft_train.jsonl": (800, 1300)})
    assert old.plan_refine4rft(st, BUDGET // 10) == T.plan_refine4rft(st, BUDGET // 10)
    for r in ("4jobs", "4jobsprobe", "4rft", "3jobs"):
        assert old.RECIPE_NEEDS[r] == T.RECIPE_NEEDS[r]
        assert (r in old.SPLIT_RECIPES) == (r in T.SPLIT_RECIPES) and (r in old.STEP_RECIPES) == (r in T.STEP_RECIPES)


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
