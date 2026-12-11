"""make_rft_data: only checker-proven answers are kept, the best of them; requests close to a test prompt never
enter; the rft recipe replays most of the mix. Run: python -m pytest training/local/test_rft.py (no torch needed)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import make_rft_data as M  # noqa: E402
import sft_setup as T  # noqa: E402
import train_pc as P  # noqa: E402


def sc(valid=True, recall=1.0, solved=False, total=0.8, kind="flow"):
    return {"kind": kind, "valid": valid, "recall": recall, "solved": solved, "total": total}


def test_keep_best_only_correct_answers():
    scored = [(sc(valid=False, total=0.9), "a"), (sc(recall=0.8, total=0.95), "b"), (sc(total=0.7), "longer c"),
              (sc(solved=True, total=0.6), "d"), (sc(kind="question", total=1.0), "e")]
    best, n = M.keep_best(scored, 5)
    assert n == 2 and best[1] == "d"                     # solved first, never the invalid / incomplete / question
    assert M.keep_best([(sc(valid=False), "x")], 1) == (None, 0)


def test_pick_requests_mixes_and_drops_test_close(tmp_path):
    rpa = HERE.parent.parent
    test_prompt = json.loads((rpa / "eval" / "plain_requests.jsonl").read_text(encoding="utf-8").splitlines()[0])["prompt"]
    flow = {"steps": [{"id": "s1", "action": "ooa.file/list"}]}
    recs = [{"request": f"Composed request number {i} about folder X{i}", "flow": flow, "source": "compose:a+b"}
            for i in range(30)] + [{"request": f"Single request {i} for file Y{i}.csv", "flow": flow, "source": "x:y"}
                                   for i in range(30)] + [{"request": test_prompt, "flow": flow, "source": "x:y"}]
    f = tmp_path / "r.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    out = M.pick_requests(rpa, [str(f)], 20, 1, log=lambda *a: None)
    assert len(out) == 20 and sum(r["source"].startswith("compose:") for r in out) == 14
    assert all(r["request"] != test_prompt for r in out)


def test_rft_recipe_is_gentle_and_replays():
    r = P.RECIPES["rft"]
    assert r["lr"] < P.RECIPES["2e"]["lr"] and r["keep_best"] and r["steps"] % r["chunks"] == 0
    assert abs(sum(T.REFINE_RFT_SHARES.values()) + T.REFINE_RFT_REPLAY - 1.0) < 1e-9
    stats = {"rft_train.jsonl": (600, 2500), "v5_train.jsonl": (50000, 2000), "dataflow_big_train.jsonl": (149400, 1960),
             "compose_train.jsonl": (60000, 2600)}                     # the laptop's mix is far bigger than the budget
    v = T.plan_topup(stats, T.budget(r["steps"], P.TOKENS_PER_STEP), T.REFINE_RFT_SHARES, T.REFINE_RFT_REPLAY,
                     max_views=T.REFINE2B_MAX_VIEWS)
    assert v["rft_train.jsonl"] <= T.FILE_MAX_VIEWS["rft_train.jsonl"] + 1e-9 and v["v5_train.jsonl"] > 0
    assert v["rft_train.jsonl"] > 2.0                    # its own cap (4), not the recipe's 2


def test_all_in_one_recipe_is_2e2_plus_self_training():
    assert abs(sum(T.REFINE2E2RFT_SHARES.values()) + T.REFINE2E2RFT_REPLAY - 1.0) < 1e-6
    assert T.REFINE2E2RFT_SHARES["rft_train.jsonl"] == 0.10
    for k, v in T.REFINE2E2_SHARES.items():
        assert abs(T.REFINE2E2RFT_SHARES[k] - 0.9 * v) < 1e-9
    assert T.RECIPE_NEEDS["2e2rft"] == T.RECIPE_NEEDS["2e2"]                   # rft_train.jsonl stays optional
    r = P.RECIPES["2e2rft"]
    assert r["keep_best"] and r["lr"] < P.RECIPES["2e2"]["lr"] and r["steps"] % r["chunks"] == 0
    stats = {n: (20000, 2500) for n in T.RECIPE_NEEDS["2e2"]}
    stats.update({"rft_train.jsonl": (500, 2500), "compose_train.jsonl": (60000, 2600), "v5_train.jsonl": (50000, 2000)})
    v = T.plan_for_local.__globals__["plan_topup"](stats, T.budget(r["steps"], P.TOKENS_PER_STEP),
                                                  T.REFINE2E2RFT_SHARES, T.REFINE2E2RFT_REPLAY,
                                                  max_views=T.REFINE2B_MAX_VIEWS)
    assert v["rft_train.jsonl"] > 2.0 and v["glue2e_train.jsonl"] > 0
    tok = {n: v[n] * stats[n][0] * stats[n][1] for n in v}
    share = tok["rft_train.jsonl"] / sum(tok.values())
    assert 0.002 < share < 0.10                          # what the round really gives (stated in READ_ME_ALL)


def test_a_line_cut_by_a_crash_is_skipped_and_the_next_row_starts_clean(tmp_path):
    f = tmp_path / "samples.jsonl"
    f.write_text('{"i": 0, "scores": []}\n{"i": 1, "scores": [', encoding="utf-8")       # the second line was cut off
    assert [r["i"] for r in M.read_rows(f)] == [0] and not M._ends_with_newline(f)
    f.write_text('{"i": 0}\n', encoding="utf-8")
    assert M._ends_with_newline(f) and M.read_rows(tmp_path / "missing.jsonl") == []


def test_keep_best_prefers_no_duplicate_segments():
    """Round 3 reward: of two answers that both have every needed action (neither exact), the one that writes a job a
    second time loses to the one with a single extra step (rl_setup duplicate-segment penalty)."""
    import os
    import pytest
    schema = os.environ.get("OOA_SCHEMA")
    if not schema or not os.path.exists(schema):
        pytest.skip("set OOA_SCHEMA (the platform's flow.v1.json)")
    import rl_setup as RL
    import ooa_format as F
    import ooa_reward as R
    import gen_flows as G
    cat = RL.configure(str(HERE.parent.parent / "data/catalog/catalog.jsonl"), schema)
    platform = str(Path(schema).parents[2])
    req, flow = next((q, f) for q, f, _ in G.generate(list(cat.values()), platform, 120, 5)
                     if len(RL.counted_actions(R.actions_of(f))) >= 3 and len(set(R.actions_of(f))) == len(R.actions_of(f))
                     and all(not s["action"].startswith("core/") for s in f["steps"]))
    gold, _ = RL.gold_of({"kind": "flow", "request": req, "flow": flow}, cat)
    import repair
    flow = json.loads(json.dumps(flow))
    repair.session_fix(flow, cat)                    # as gold_of: the gold is the session-fixed flow
    dup = json.loads(json.dumps(flow))
    dup["steps"] = dup["steps"] + [dict(s, id=f"d{i}") for i, s in enumerate(json.loads(json.dumps(flow["steps"])))]
    extra = json.loads(json.dumps(flow))
    extra["steps"] = extra["steps"] + [dict(flow["steps"][0], id="x1")]
    scored = [(RL.reward(gold, F.render_flow_answer(f, cat, F.ANSWER_COMPACT), True, gold["tokens"]), name)
              for f, name in ((dup, "dup"), (extra, "extra"))]
    assert all(sc["recall"] == 1.0 and not sc["solved"] for sc, _ in scored), [sc for sc, _ in scored]
    assert scored[0][0]["duplicates"] >= 3 and scored[1][0]["duplicates"] == 0
    best, n = M.keep_best(scored, 2)
    assert best is not None and best[1] == "extra", scored
