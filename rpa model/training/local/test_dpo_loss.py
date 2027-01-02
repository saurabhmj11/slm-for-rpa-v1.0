"""dpo_pc (notes/ROUND_4_PLAN.md C step 5, E13): the RPO loss (DPO beta 0.1 + 0.2 NLL on the chosen answer) against a
plain numpy reference, the pair accuracy, the held-out split (whole prompts), batches with 30% short anchors, the lr
schedule, the reference-log-prob file and --check. The torch parts (the loss twin, answer log-probs from logits) are
checked against numpy and skip cleanly without torch.
Run: python test_dpo_loss.py   (or python -m pytest -q test_dpo_loss.py)"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import dpo_pc as D          # noqa: E402

try:
    import torch            # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def skip(why):
    if "pytest" in sys.modules:                    # under pytest: its own skip
        import pytest
        pytest.skip(why)
    raise _Skip(why)


class _Skip(Exception):
    pass


def np_loss(pc, pr, rc, rr, nll_c, beta=0.1, nll=0.2):
    """The reference: -log(sigmoid(beta * ((pc - rc) - (pr - rr)))) + nll * nll_c."""
    z = beta * ((pc - rc) - (pr - rr))
    return float(-np.log(1.0 / (1.0 + np.exp(-np.float64(z)))) + nll * nll_c)


def pair(i, kind="sample", prompt=None):
    return {"prompt": prompt or f"request {i}", "chosen": f"good {i}", "rejected": f"bad {i}", "kind": kind}


# ---------------------------------------------------------------------------------------------- loss math
def test_defaults_are_the_plan():
    assert D.BETA == 0.1 and D.NLL_WEIGHT == 0.2 and D.LR == 5e-6 and D.MAX_PAIRS == 5000 and D.EPOCHS == 1
    assert D.ANCHOR_SHARE == 0.30


def test_log_sigmoid_matches_numpy_and_never_overflows():
    for x in (-800.0, -30.0, -1.0, 0.0, 0.5, 30.0, 800.0):
        want = -np.logaddexp(0.0, -x)
        assert abs(D.log_sigmoid(x) - want) < 1e-9, x


def test_loss_matches_numpy_reference():
    rng = np.random.default_rng(7)
    for _ in range(200):
        pc, pr, rc, rr = (float(v) for v in rng.uniform(-400, -5, 4))
        nll_c = float(rng.uniform(0, 3))
        t = D.dpo_terms(pc, pr, rc, rr, nll_c)
        assert abs(t["loss"] - np_loss(pc, pr, rc, rr, nll_c)) < 1e-9
        assert abs(t["loss"] - (t["dpo"] + 0.2 * t["nll"])) < 1e-12
        assert abs(t["margin"] - (t["reward_c"] - t["reward_r"])) < 1e-12


def test_policy_equal_to_reference_gives_log2():
    t = D.dpo_terms(-50.0, -60.0, -50.0, -60.0, 0.0)
    assert abs(t["dpo"] - math.log(2)) < 1e-12 and t["margin"] == 0.0
    assert abs(D.dpo_terms(-50.0, -60.0, -50.0, -60.0, 1.5)["loss"] - (math.log(2) + 0.3)) < 1e-12


def test_loss_falls_when_chosen_rises_or_rejected_falls():
    h = 1e-4
    base = D.dpo_terms(-50.0, -60.0, -52.0, -58.0, 1.0)["loss"]
    assert D.dpo_terms(-50.0 + h, -60.0, -52.0, -58.0, 1.0)["loss"] < base
    assert D.dpo_terms(-50.0, -60.0 - h, -52.0, -58.0, 1.0)["loss"] < base
    # d loss / d pc = -beta * sigmoid(-margin)
    m = D.dpo_terms(-50.0, -60.0, -52.0, -58.0, 1.0)["margin"]
    num = (D.dpo_terms(-50.0 + h, -60.0, -52.0, -58.0, 1.0)["loss"] - base) / h
    assert abs(num - (-0.1 / (1 + math.exp(m)))) < 1e-4


def test_beta_scales_the_margin():
    a = D.dpo_terms(-10.0, -20.0, -15.0, -15.0, 0.0, beta=0.1)
    b = D.dpo_terms(-10.0, -20.0, -15.0, -15.0, 0.0, beta=0.2)
    assert abs(b["margin"] - 2 * a["margin"]) < 1e-12 and b["dpo"] < a["dpo"]


def test_pair_accuracy_uses_the_implicit_reward():
    rows = [{"pc": -10, "pr": -20, "rc": -12, "rr": -18},     # chosen up 2, rejected down 2: right
            {"pc": -10, "pr": -5, "rc": -11, "rr": -7},       # chosen up 1, rejected up 2: wrong (raw logp would say
            {"pc": -30, "pr": -9, "rc": -30, "rr": -9}]       # nothing moved: not counted as right
    assert abs(D.pair_accuracy(rows) - 1 / 3) < 1e-12
    assert D.pair_accuracy([]) is None


def test_answer_positions_skip_the_prompt_and_index_0():
    assert D.answer_positions([0, 0, 0, 1, 1, 0]) == [3, 4]
    assert D.answer_positions([1, 1]) == [1]


# ---------------------------------------------------------------------------------------------- data handling
def test_read_pairs_drops_bad_rows():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "p.jsonl"
        rows = [json.dumps(pair(1)), json.dumps({"prompt": "x", "chosen": "y"}),
                json.dumps({"prompt": "x", "chosen": "same", "rejected": " same "}), "{cut"]
        f.write_text("\n".join(rows) + "\n", encoding="utf-8")
        got, bad = D.read_pairs(f)
        assert len(got) == 1 and bad == {"unreadable": 1, "incomplete": 1, "same": 1}
        assert D.read_pairs(Path(d) / "none.jsonl")[0] == []


def test_heldout_split_keeps_whole_prompts_and_is_stable():
    pairs = [pair(i, prompt=f"p{i // 2}") for i in range(1000)]          # two pairs per prompt
    pairs += [pair(i, "anchor", prompt=f"p{i}") for i in range(1000, 1200)]
    tr, ho = D.split_heldout(pairs)
    assert len(tr) + len(ho) == len(pairs)
    assert {D.prompt_key(p) for p in tr}.isdisjoint({D.prompt_key(p) for p in ho})
    assert 0.05 * len(pairs) <= len(ho) <= 0.05 * len(pairs) + 2
    tr2, ho2 = D.split_heldout(list(reversed(pairs)))
    assert {D.pair_key(p) for p in ho} == {D.pair_key(p) for p in ho2}
    small = [pair(i) for i in range(40)]
    assert len(D.split_heldout(small)[1]) == 2                            # 5% of 40, no 50 minimum
    assert D.split_heldout([]) == ([], [])


def test_batches_use_every_pair_once_with_30pct_anchors():
    pairs = [pair(i) for i in range(700)] + [pair(i, "anchor") for i in range(700, 1000)]
    bs = D.make_batches(pairs, 8, 0.3, seed=1)
    keys = [D.pair_key(p) for b in bs for p in b]
    assert len(keys) == len(set(keys)) == 1000
    assert all(len(b) == 8 for b in bs[:-1])
    full = [b for b in bs if len(b) == 8 and any(not D.is_anchor(p) for p in b)]
    assert all(sum(D.is_anchor(p) for p in b) in (2, 3) for b in full[:80])
    assert D.make_batches(pairs, 8, 0.3, seed=1) == bs                    # same seed, same order (resume)
    only = D.make_batches([pair(i, "anchor") for i in range(20)], 8, 0.3)
    assert [len(b) for b in only] == [8, 8, 4]
    assert len(D.make_batches(pairs, 8, 0.3, epochs=2)) == 2 * len(bs)


def test_lr_schedule_warms_up_then_decays():
    total = 600
    lrs = [D.lr_at(s, total) for s in range(total)]
    w = int(round(0.05 * total))
    assert lrs[0] < lrs[w - 1] and abs(lrs[w - 1] - 5e-6) < 1e-15
    assert abs(lrs[-1] - 0.1 * 5e-6) < 1e-15 and max(lrs) <= 5e-6 + 1e-18
    assert all(a >= b for a, b in zip(lrs[w:], lrs[w + 1:]))
    assert D.lr_at(0, 1) == 5e-6


def test_reference_file_is_tied_to_the_start_model():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "ref.jsonl"
        D.ref_header(f, "sigA")
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": "k1", "rc": -1.0, "rr": -2.0, "nc": 3, "nr": 4}) + "\n{cut")
        assert set(D.read_ref(f, "sigA")) == {"k1"}
        assert D.read_ref(f, "sigB") == {}
        assert D.read_ref(Path(d) / "none", "sigA") == {}


class FakeTok:
    """One token per character; the user turn is masked, the answer and the end token are not."""
    def render_conversation(self, conv, max_tokens=2048):
        u, a = conv["messages"][0]["content"], conv["messages"][1]["content"]
        ids = [1] + [ord(c) for c in u] + [2] + [ord(c) for c in a] + [3]
        mask = [0] * (len(u) + 2) + [1] * (len(a) + 1)
        return ids, mask


def test_render_pair_marks_the_answer_and_drops_long_rows():
    p = {"prompt": "ab", "chosen": "xyz", "rejected": "q"}
    (ic, pc), (ir, pr) = D.render_pair(FakeTok(), p, 100)
    assert [ic[i] for i in pc] == [ord("x"), ord("y"), ord("z"), 3]
    assert [ir[i] for i in pr] == [ord("q"), 3]
    assert D.render_pair(FakeTok(), p, 6) == "longer than the window"


def test_check_mode_needs_no_torch():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "pairs.jsonl"
        f.write_text("\n".join(json.dumps(pair(i, "anchor" if i % 3 == 0 else "sample")) for i in range(120)),
                     encoding="utf-8")
        assert D.main(["--rpa", d, "--pairs", str(f), "--check"]) == 0
        assert D.main(["--rpa", d, "--pairs", str(Path(d) / "none.jsonl"), "--check"]) == 1


def test_the_3d_gate_reads_the_report():
    import round3_gate as G
    rep = {"stage": "3d", "heldout": {"n": 250, "pair_accuracy": 0.71}}
    assert G.scores_of(rep)["heldout_pair_accuracy"] == 0.71


def test_a_finished_run_is_not_trained_again():
    """WORK/finished.json (the start model, the pairs, the settings) makes a rerun a no-op (exit 0, no torch); another
    start model, other pairs or --restart train again (here: they get past the check and need the tokenizer)."""
    import types
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        f = d / "pairs.jsonl"
        f.write_text("\n".join(json.dumps(pair(i, "anchor" if i % 3 == 0 else "sample")) for i in range(120)),
                     encoding="utf-8")
        d8 = d / "start" / "chatsft_checkpoints" / "d8"
        d8.mkdir(parents=True)
        (d8 / "model_000100.pt").write_bytes(b"w")
        (d8 / "meta_000100.json").write_text("{}", encoding="utf-8")
        work = d / "work"
        argv = ["--rpa", str(d), "--pairs", str(f), "--model", str(d / "start"), "--work", str(work)]
        a = types.SimpleNamespace(max_pairs=D.MAX_PAIRS, batch=D.BATCH, seed=2026, epochs=D.EPOCHS, beta=D.BETA,
                                  nll=D.NLL_WEIGHT, lr=D.LR)
        tr, held, batches = D.plan(D.read_pairs(f)[0], a)
        sig = D.finished_sig(D.model_sig(d8, 100, d), batches, held, a)
        out = work / "out" / "chatsft_checkpoints" / "d8"
        out.mkdir(parents=True)
        (out / "model_000013.pt").write_bytes(b"w")
        (work / "dpo_report.json").write_text("{}", encoding="utf-8")
        (work / "finished.json").write_text(json.dumps({"sig": sig}), encoding="utf-8")
        assert D.finished_ok(work / "finished.json", sig, work)
        assert D.main(argv) == 0 and (work / "finished.json").exists()           # nothing to do
        assert D.finished_sig(D.model_sig(d8, 100, d), batches[1:], held, a) != sig   # other pairs: another run
        a2 = types.SimpleNamespace(**dict(vars(a), lr=1e-5))
        assert D.finished_sig(D.model_sig(d8, 100, d), batches, held, a2) != sig     # other settings: another run
        (out / "model_000013.pt").unlink()
        assert not D.finished_ok(work / "finished.json", sig, work)              # the result is gone: train again
        (out / "model_000013.pt").write_bytes(b"w")
        try:
            D.main(argv + ["--restart"])                                           # --restart: past the check
        except (SystemExit, ImportError):
            pass
        assert not (work / "finished.json").exists()


# ---------------------------------------------------------------------------------------------- torch parts
def test_torch_loss_matches_python():
    if not HAVE_TORCH:
        skip("no torch")
    import torch
    rng = np.random.default_rng(3)
    for _ in range(50):
        pc, pr, rc, rr = (float(v) for v in rng.uniform(-300, -5, 4))
        n = float(rng.uniform(0, 2))
        loss, margin = D.dpo_loss_torch(torch.tensor(pc, dtype=torch.float64), torch.tensor(pr, dtype=torch.float64),
                                        rc, rr, torch.tensor(n, dtype=torch.float64))
        t = D.dpo_terms(pc, pr, rc, rr, n)
        assert abs(float(loss) - t["loss"]) < 1e-9 and abs(float(margin) - t["margin"]) < 1e-9


def test_torch_answer_logps_match_numpy():
    if not HAVE_TORCH:
        skip("no torch")
    import torch

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.emb = torch.nn.Embedding(16, 8)
            self.head = torch.nn.Linear(8, 16)

        def forward(self, x):
            return self.head(self.emb(x))

    m = Tiny()
    seqs = [([1, 4, 5, 6, 7], [3, 4]), ([1, 4, 9], [2])]
    out = D.seq_logps(m, "cpu", seqs)
    for (ids, pos), (s, n, nll) in zip(seqs, out):
        logits = m(torch.tensor([ids])).detach().numpy()[0].astype(np.float64)
        lsm = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        want = sum(lsm[p - 1, ids[p]] for p in pos)
        assert n == len(pos) and abs(float(s) - want) < 1e-4 and abs(float(nll) + want / n) < 1e-4
    loss, _ = D.dpo_loss_torch(out[0][0], out[1][0], -5.0, -5.0, out[0][2])
    loss.backward()
    assert m.head.weight.grad is not None


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = skipped = 0
    for n, f in tests:
        try:
            f()
            print("ok  ", n)
        except _Skip as e:
            skipped += 1
            print("skip", n, e)
        except Exception as e:                     # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print("FAIL", n, e)
    print(f"{len(tests) - failed - skipped}/{len(tests)} passed, {skipped} skipped" if not failed
          else f"{failed} FAILED")
    sys.exit(1 if failed else 0)
