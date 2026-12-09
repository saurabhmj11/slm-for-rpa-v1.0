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
    assert v["rft_train.jsonl"] <= 2.0 + 1e-9 and v["v5_train.jsonl"] > 0
