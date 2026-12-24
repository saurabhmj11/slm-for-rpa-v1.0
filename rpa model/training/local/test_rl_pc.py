"""rl_pc.py round 3: profiles (laptop / rented / legacy), the R1 mini run and its kill check, keep-best as the result,
the held-out rows. No torch and no nanochat needed: the RL process is a stub that writes what the patched chat_rl
writes (checkpoints, rl_log.jsonl, chatrl_best, rl_best.json). Run: python -m pytest training/local/test_rl_pc.py"""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import rl_pc as P            # noqa: E402
import rl_setup as RL        # noqa: E402
import test_train_pc as TT   # noqa: E402  (fake laptop tree helpers)

CATALOG = HERE.parent.parent / "data" / "catalog" / "catalog.jsonl"
SCHEMA = os.environ.get("OOA_SCHEMA") or ""


class _A:
    def __init__(self, **kw):
        self.profile, self.r1, self.device_batch, self.tier2_from = "laptop", False, 0, None
        for k in ("steps", "examples_per_step", "samples", "max_new", "every"):
            setattr(self, k, None)
        self.__dict__.update(kw)


def test_profiles_and_overrides():
    s = P.settings(_A(), 8.0, True)
    assert (s["steps"], s["examples_per_step"], s["samples"], s["max_new"], s["every"]) == (200, 8, 8, 1536, 25)
    assert s["mix"] == "tiers" and s["reward"] is None and s["use_val"] and s["device_batch"] == 1   # 8 GB laptop
    r = P.settings(_A(profile="rented"), 80.0, True)
    assert (r["examples_per_step"], r["samples"], r["max_new"], r["device_batch"]) == (16, 8, 1792, 8)
    assert r["tier2_from"] == 250 and r["steps"] == 500
    assert P.settings(_A(profile="rented", samples=16), 80.0, True)["device_batch"] == 16
    assert P.settings(_A(profile="rented", samples=16), 40.0, True)["device_batch"] == 8
    assert P.settings(_A(profile="rented", samples=12), 80.0, True)["device_batch"] == 12
    assert P.rented_device_batch(80, 6) == 6 and P.rented_device_batch(80, 10) == 10 and P.rented_device_batch(40, 12) == 6
    one = P.settings(_A(r1=True, steps=None), 8.0, True)
    assert (one["steps"], one["examples_per_step"], one["samples"], one["every"], one["tier2_from"]) == (60, 8, 8, 30, 60)
    o = P.settings(_A(r1=True, steps=40, tier2_from=10, device_batch=4, max_new=900), 8.0, True)
    assert (o["steps"], o["tier2_from"], o["device_batch"], o["max_new"]) == (40, 10, 4, 900)    # explicit wins
    leg = P.settings(_A(profile="legacy"), 15.0, True)
    assert leg["mix"] == "legacy" and leg["reward"] == "v1" and not leg["use_val"] and leg["device_batch"] == 2
    assert P.settings(_A(), 8.0, False)["device_batch"] == 1                                    # the CPU


def _ev(step, d2, short, apa=14.0, d2_n=96, short_n=64):
    return {"step": step, "eval": {"heldout_join": d2, "actions_per_answer": apa, "needed_per_answer": 13.9,
                                   "second_half_miss_share": 0.55, "reward": 0.5,
                                   "tiers": {"depth2": {"n": d2_n, "join": d2}, "short": {"n": short_n,
                                                                                         "solved_n": short}}}}


def test_r1_verdict():
    watch = [{"step": 29, "watch": {"steps": 30, "seconds_per_step": 40.0}},
             {"step": 59, "watch": {"steps": 30, "seconds_per_step": 50.0}}]
    v = P.r1_verdict([_ev(0, 0.400, 60), *watch[:1], _ev(30, 0.420, 59), _ev(59, 0.432, 58), watch[1]])
    assert v["verdict"] == "go" and v["depth2_join_gain_points"] == 3.2 and v["short_solved_drop"] == 2, v
    assert v["seconds_per_step"] == 45.0 and v["best_step"] == 59 and v["evaluations"] == [0, 30, 59]
    v = P.r1_verdict([_ev(0, 0.400, 60), _ev(59, 0.425, 60)])
    assert v["verdict"] == "kill" and "2.5 points" in v["why"]
    v = P.r1_verdict([_ev(0, 0.400, 60), _ev(59, 0.500, 57)])
    assert v["verdict"] == "kill" and "lost 3 solved" in v["why"]
    v = P.r1_verdict([_ev(0, 0.400, 60, apa=19.0), _ev(59, 0.410, 60, apa=14.0)])
    assert v["verdict"] == "kill" and v["reward_hacking_warning"]          # fewer actions, no gain in join
    assert P.r1_verdict([_ev(0, 0.4, 60)])["verdict"] == "unknown"
    no_tiers = {"step": 59, "eval": {"heldout_join": None, "tiers": {}}}
    assert P.r1_verdict([_ev(0, 0.4, 60), no_tiers])["verdict"] == "unknown"


def test_read_log_skips_a_cut_line(tmp_path):
    f = tmp_path / "rl_log.jsonl"
    f.write_text(json.dumps(_ev(0, 0.4, 60)) + "\n" + '{"step": 30, "ev', encoding="utf-8")
    assert [r["step"] for r in P.read_log(f)] == [0] and P.read_log(tmp_path / "none.jsonl") == []


def test_best_result_prefers_keep_best(tmp_path):
    TT.put_model(tmp_path / "chatrl_checkpoints/d8", 59)
    assert P.best_result(tmp_path) == (tmp_path / "chatrl_checkpoints/d8", 59)
    TT.put_model(tmp_path / "chatrl_best/d8", 30)
    assert P.best_result(tmp_path) == (tmp_path / "chatrl_best/d8", 30)


# ------------------------------------------------------------------------------------------- a whole run, stubbed
def _heldout_rows():
    rows = []
    for i in range(6):
        parts = [["ooa.file/list", "ooa.file/copy"], ["ooa.csv/read", "ooa.csv/write"]]
        rows.append({"prompt": f"copy the files of batch {i} and rewrite report {i}", "must": [a for p in parts for a in p],
                     "area": "composed_heldout", "depth": 2, "gold": {"parts": parts}})
    for i in range(4):
        rows.append({"prompt": f"list the files in folder {i}", "must": ["ooa.file/list"], "area": "short_heldout",
                     "depth": 1, "gold": {"parts": [["ooa.file/list"]]}})
    return rows


class FakeRL:
    """Stands in for the patched chat_rl process: reads its arguments, writes the RL checkpoints, rl_log.jsonl and (with
    keep-best on) chatrl_best/d8 + rl_best.json as the real script does."""
    calls = []

    def __init__(self, cmd, cwd=None, env=None, **kw):
        FakeRL.calls.append(cmd)
        args = dict(x[2:].split("=", 1) for x in cmd if x.startswith("--") and "=" in x)
        steps, every = int(args["num-steps"]), int(args["eval-every"])
        base = Path(env["NANOCHAT_BASE_DIR"])
        d8 = base / "chatrl_checkpoints/d8"
        TT.put_model(d8, steps - 1)
        evals = sorted({0, *range(every, steps, every), steps - 1})
        rows = [_ev(s, 0.40 + 0.02 * k, 4 - (k > 1)) for k, s in enumerate(evals)]
        rows.append({"step": steps - 1, "watch": {"steps": steps, "seconds_per_step": 33.0}})
        (d8 / "rl_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        if args.get("best-floor") != "-1":
            TT.put_model(base / "chatrl_best/d8", evals[1])
            (d8 / "rl_best.json").write_text(json.dumps({"best": {"step": evals[1], "score": 0.42, "saved": True}}),
                                             encoding="utf-8")
        self.stdout = iter(["Step 0 | eval\n"])
        self.pid, self.returncode = 4242, 0

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return 0


@pytest.fixture
def laptop(tmp_path, monkeypatch):
    if not SCHEMA or not Path(SCHEMA).exists():
        pytest.skip("set OOA_SCHEMA (the platform's flow.v1.json) for the stubbed run")
    rpa = tmp_path / "rpa"
    data = TT.fake_train_setup(rpa)
    shutil.copy2(CATALOG, data / "catalog.jsonl")
    sch = rpa / "platform/contracts/flow-schema/flow.v1.json"
    sch.parent.mkdir(parents=True)
    shutil.copy2(SCHEMA, sch)
    (rpa / "nanochat/scripts/chat_rl.py").write_text("#\n", encoding="utf-8")
    (rpa / "eval").mkdir()
    (rpa / "eval/composed_heldout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _heldout_rows()),
                                                     encoding="utf-8")
    monkeypatch.setattr(TT.T, "nonfinite_tensors", TT.fake_nonfinite)
    monkeypatch.setattr(P, "device_info", lambda: ("cuda", "RTX 4060 Laptop", 8.0, (8, 9)))
    monkeypatch.setattr(P, "write_script", lambda nano: Path(nano) / "scripts" / "chat_rl_ooa.py")
    monkeypatch.setattr(P.subprocess, "Popen", FakeRL)
    monkeypatch.setattr(RL, "router_prompter", lambda *a, **k: (lambda q: "U: " + q))
    seen = {}

    def fake_prepare(out, *a, **kw):
        seen.update(kw)
        Path(out).mkdir(parents=True, exist_ok=True)
        row = {"messages": [{"role": "user", "content": "U: x"}, {"role": "assistant", "content": ""}],
               "gold": {"kind": "flow", "actions": ["ooa.file/list"], "request": "x", "tokens": 9, "tier": "short"}}
        for n in ("rl_train.jsonl", "rl_val.jsonl"):
            RL.write_rows(str(Path(out) / n), [row] * 3)
        return {"train": 3, "val": 3, "sources": {}, "tiers": {"short": 6}, "reworded": 0, "joins": 0,
                "joins_without_sequence_words": 0}
    monkeypatch.setattr(RL, "prepare", fake_prepare)
    FakeRL.calls.clear()
    comp = tmp_path / "comp.jsonl"
    comp.write_text("", encoding="utf-8")
    return rpa, data, seen, comp


def _arg(cmd, name):
    return next((x.split("=", 1)[1] for x in cmd if x.startswith(f"--{name}=")), None)


def test_r1_run_writes_the_verdict_and_keeps_the_best(laptop, capsys):
    rpa, data, seen, comp = laptop
    start = rpa / "train_data/drive_model"
    rc = P.main(["--rpa", str(rpa), "--data", str(data), "--start", str(start), "--r1", "--composed", str(comp)])
    assert rc == 0, capsys.readouterr().out
    cmd = FakeRL.calls[-1]
    assert _arg(cmd, "num-steps") == "60" and _arg(cmd, "eval-every") == "30" and _arg(cmd, "tier2-from") == "60"
    assert _arg(cmd, "best-floor") == "2" and _arg(cmd, "watch-every") == "30" and _arg(cmd, "device-batch-size") == "1"
    assert _arg(cmd, "val-path").endswith("rl_val_heldout.jsonl") and _arg(cmd, "eval-examples") == "10"
    assert seen["mix"] == "tiers" and seen["reward_version"] is None and seen["composed_files"] == [str(comp)]
    run = rpa / "local_run/rl_r1"
    val = [json.loads(l) for l in (run / "pool/rl_val_heldout.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["gold"]["tier"] for r in val] == ["depth2"] * 6 + ["short"] * 4
    assert val[0]["gold"]["parts"] == [["ooa.file/list", "ooa.file/copy"], ["ooa.csv/read", "ooa.csv/write"]]
    v = json.loads((run / "r1_verdict.json").read_text(encoding="utf-8"))
    assert v["verdict"] == "go" and v["depth2_join_gain_points"] == 4.0 and v["short_solved_drop"] == 1, v
    assert v["seconds_per_step"] == 33.0 and v["start_step"] == 0 and v["end_step"] == 59
    st = json.loads((run / "state.json").read_text(encoding="utf-8"))
    assert st["result"].endswith(os.path.join("chatrl_best", "d8")) and st["best_step"] == 30
    assert st["install_step"] == 12000 + 30 and st["done"] and st["r1"]
    assert "R1 verdict: GO" in capsys.readouterr().out
    assert not (rpa / "local_run/rl").exists()                    # the main RL run's folder is untouched


def test_rented_profile_and_legacy(laptop, monkeypatch, capsys):
    rpa, data, seen, comp = laptop
    start = rpa / "train_data/drive_model"
    monkeypatch.setattr(P, "device_info", lambda: ("cuda", "H100", 80.0, (9, 0)))
    assert P.main(["--rpa", str(rpa), "--data", str(data), "--start", str(start), "--profile", "rented",
                   "--steps", "50", "--composed", str(comp)]) == 0
    cmd = FakeRL.calls[-1]
    assert _arg(cmd, "max-new-tokens") == "1792" and _arg(cmd, "examples-per-step") == "16"
    assert _arg(cmd, "device-batch-size") == "8" and _arg(cmd, "tier2-from") == "250" and _arg(cmd, "num-steps") == "50"
    st = json.loads((rpa / "local_run/rl/state.json").read_text(encoding="utf-8"))
    assert st["profile"] == "rented" and "chatrl_best" in st["result"] and not (rpa / "local_run/rl/r1_verdict.json").exists()
    # legacy: the run before round 3 (old pool mix, old reward, the pool's own held-out rows, no keep-best)
    capsys.readouterr()
    assert P.main(["--rpa", str(rpa), "--data", str(data), "--start", str(start), "--profile", "legacy",
                   "--restart"]) == 0
    cmd = FakeRL.calls[-1]
    assert seen["mix"] == "legacy" and seen["reward_version"] == "v1"
    assert _arg(cmd, "val-path").endswith("rl_val.jsonl") and _arg(cmd, "best-floor") == "-1"
    assert _arg(cmd, "tier2-from") is None and _arg(cmd, "watch-every") is None
    assert (_arg(cmd, "num-steps"), _arg(cmd, "max-new-tokens"), _arg(cmd, "examples-per-step")) == ("200", "1536", "8")
    st = json.loads((rpa / "local_run/rl/state.json").read_text(encoding="utf-8"))
    assert st["result"].endswith(os.path.join("chatrl_checkpoints", "d8")) and "best_step" not in st


def test_r1_refuses_without_heldout_rows(laptop, capsys):
    rpa, data, _, _ = laptop
    (rpa / "eval/composed_heldout.jsonl").unlink()
    start = rpa / "train_data/drive_model"
    assert P.main(["--rpa", str(rpa), "--data", str(data), "--start", str(start), "--r1", "--check"]) == 1
    assert "R1 needs the held-out rows" in capsys.readouterr().out
    # a plain laptop run without them evaluates on the pool's own held-out rows
    assert P.main(["--rpa", str(rpa), "--data", str(data), "--start", str(start), "--check"]) == 0


def test_compose_fresh_uses_training_pairs_only(tmp_path):
    src = os.environ.get("RPA_RECORDS")
    if not (SCHEMA and src and Path(src).exists()):
        pytest.skip("set OOA_SCHEMA and RPA_RECORDS (generator records) for the compose check")
    import compose_flows as C
    small = tmp_path / "rec.jsonl"
    with open(src, encoding="utf-8") as f, open(small, "w", encoding="utf-8") as fo:
        for i, line in zip(range(4000), f):
            fo.write(line)
    out = P.compose_fresh(tmp_path, small, tmp_path / "composed.jsonl", 60, 99, CATALOG, SCHEMA)
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 30
    for r in rows:
        fs = r["source"][len("compose:"):].split("+")
        assert all(C.tier(x, y) is None for i, x in enumerate(fs) for y in fs[i + 1:])
        assert [a for p in r["gold"]["parts"] for a in p] == RL.real_actions(C.must_of(r["flow"]))
    assert P.compose_fresh(tmp_path, small, out, 60, 99, CATALOG, SCHEMA) == out       # written once (resume)
    assert P.compose_fresh(tmp_path, tmp_path / "missing.jsonl", tmp_path / "x.jsonl", 5, 1, CATALOG, SCHEMA) is None
