"""Recipe 5rft (round 4 job RFT, notes/ROUND4_FIX_PLAN.md 4c): the kept job answers 40% (the plan's 25% plus the 15% of
verified ultra rows, which have no cheap path), the 5one mix as 60% replay in its own proportions, each file reaching
its share in a real-sized round when it has the rows, never more than four reads of a kept answer, plan_for_local's
branch, the split / step marks, train_pc's run shape (1,200 steps at lr 0.03), and 5one / 4jobs / 4rft unchanged.
Standard library only. Run: python test_recipe_5rft.py   (or python -m pytest training/test_recipe_5rft.py)"""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sft_setup as T             # noqa: E402
import test_recipe_5one as R5     # noqa: E402  (its real-sized folder STATS and _share)

KEPT = "jobrft_train.jsonl"
BUDGET = 1200 * 32768             # the plan: 1,200 steps


def test_shares_sum_to_one_and_hold_the_plan():
    shares, replay = T.refine5rft_shares()
    assert abs(sum(shares.values()) + replay - 1.0) < 1e-5
    assert T.REFINE5RFT_KEPT == {KEPT: 0.25} and T.REFINE5RFT_ULTRA == 0.15 and T.REFINE5RFT_REPLAY5 == 0.60
    assert shares[KEPT] == 0.40                                       # 25% kept + the 15% ultra share
    for n, s in T.REFINE5_SHARES.items():                             # 5one's own proportions, scaled to 60%
        assert abs(shares[n] - s * 0.60) < 1e-6
    assert abs(replay - T.REFINE5_REPLAY * 0.60) < 1e-9
    assert abs(sum(v for n, v in shares.items() if n != KEPT) + replay - 0.60) < 1e-5


def test_each_file_reaches_its_share_with_enough_kept_rows():
    st = dict(R5.STATS, **{KEPT: (9000, 1000), "rft_train.jsonl": (800, 1300)})
    views, st = T.plan_refine5rft(st, BUDGET)
    assert "synth_train.jsonl" not in views
    assert all(v <= T.REFINE2B_MAX_VIEWS + 1e-9 for v in views.values())
    assert abs(R5._share(views, st, [KEPT]) - 0.40) < 0.02
    shares, _ = T.refine5rft_shares()
    composed = sum(shares[n] for n in T.REFINE5_COMPOSED)
    assert abs(R5._share(views, st, T.REFINE5_COMPOSED) - composed) < 0.02          # 12% of the round
    assert R5._share(views, st, ["rft_train.jsonl"]) < 0.02                         # round 3's rows: small replay


def test_few_kept_rows_are_read_four_times_at_most_and_the_replay_takes_the_rest():
    st = dict(R5.STATS, **{KEPT: (800, 1000)})
    views, st = T.plan_refine5rft(st, BUDGET)
    assert T.FILE_MAX_VIEWS[KEPT] == 4.0 and abs(views[KEPT] - 4.0) < 1e-9          # their own cap, not the 2 reads
    assert all(v <= T.REFINE2B_MAX_VIEWS + 1e-9 for n, v in views.items() if n not in T.FILE_MAX_VIEWS)
    assert 0.06 < R5._share(views, st, [KEPT]) < 0.10                                # twice the 2-read share
    assert R5._share(views, st, T.REFINE5_COMPOSED) > 0.12                          # scaled up, not lost
    # a capped sampling run's yield of ~2,000 kept jobs now reaches about half of the share (2 reads: about 10%)
    views, st = T.plan_refine5rft(dict(R5.STATS, **{KEPT: (2000, 1000)}), BUDGET)
    assert R5._share(views, st, [KEPT]) > 0.18
    sh = T.token_shares(st, views)
    assert abs(sum(sh.values()) - 1.0) < 1e-3 and abs(sh[KEPT] - R5._share(views, st, [KEPT])) < 1e-3


def test_plan_for_local_branch_needs_marks_and_train_pc_shape():
    with tempfile.TemporaryDirectory() as d:
        for n in ("wired_jobs_train.jsonl", "state_train.jsonl", "compose_train.jsonl", KEPT):
            Path(d, n).write_text('{"messages": []}\n' * 20, encoding="utf-8")
        v, st, _b, lines = T.plan_for_local(d, "refine", 40, 32768, recipe="5rft")
        assert KEPT in v and "synth_train.jsonl" not in v
        miss = T.recipe_missing(st, "5rft")
        assert KEPT not in miss and "compose2e2_train.jsonl" in miss
        assert any(l.startswith("! recipe 5rft") for l in lines)
    assert T.RECIPE_NEEDS["5rft"][0] == KEPT and set(T.RECIPE_NEEDS["5one"]) < set(T.RECIPE_NEEDS["5rft"])
    assert "5rft" in T.SPLIT_RECIPES and "5rft" in T.STEP_RECIPES and T.REFINE5RFT_RECIPES == ("5rft",)
    assert "5rft" not in T.REFINE5_RECIPES + T.REFINE4_RECIPES + T.REFINE4RFT_RECIPES
    src = (HERE / "local" / "train_pc.py").read_text(encoding="utf-8")
    assert '"5rft": {"steps": 1200, "chunks": 4, "lr": 0.03, "warmup_chunks": 1, "keep_best": False' in src


def test_5one_and_the_round3_recipes_are_unchanged():
    R5.test_4jobs_and_4rft_are_unchanged()
    views, st = T.plan_refine5(dict(R5.STATS), R5.BUDGET)
    assert KEPT not in T.REFINE5_SHARES and T.REFINE5_REPLAY == 0.02 and T.REFINE5_RECIPES == ("5one",)
    assert abs(R5._share(views, st, T.REFINE5_COMPOSED) - 0.20) < 0.01


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
