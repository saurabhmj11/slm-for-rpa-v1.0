"""eval_pc: scores made before a crash are kept, and a crashed scorer never gives a result to install on.
Run: python -m pytest training/local/test_eval_resume.py"""
import json, sys, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import eval_pc as E   # noqa: E402
import pytest         # noqa: E402


def _fake_run(code, rows):
    def run(cmd, env=None):
        out = Path(cmd[cmd.index("--out") + 1])
        done = json.loads(out.read_text()) if out.exists() else {}
        done.update({r: {"set": "s", "right": 1, "verified": 1} for r in rows})
        out.write_text(json.dumps(done))
        return types.SimpleNamespace(returncode=code)
    return run


def _args():
    return types.SimpleNamespace(minutes=1, retries=0, threads=0)


def test_a_crash_keeps_the_scores_made_and_raises(tmp_path, monkeypatch):
    rpa, work = tmp_path / "rpa", tmp_path / "work"
    (rpa / "local_run").mkdir(parents=True)
    work.mkdir()
    d8 = tmp_path / "m" / "chatsft_checkpoints" / "d8"
    d8.mkdir(parents=True)
    (d8 / "model_000001.pt").write_bytes(b"x")
    monkeypatch.setattr(E.subprocess, "run", _fake_run(1, ["a", "b"]))
    with pytest.raises(SystemExit) as e:
        E.score_cached(rpa, "new model", tmp_path / "m", tmp_path / "cat", None, "context", 1, [], ["a", "b", "c"],
                       _args(), tmp_path, work)
    assert e.value.code != 0 and "stopped" in str(e.value.code)
    cache = json.loads((rpa / "local_run" / "eval_cache.json").read_text())
    assert set(next(iter(cache.values()))) == {"a", "b"}
    # the rerun starts from those two and finishes
    seen = {}

    def run(cmd, env=None):
        out = Path(cmd[cmd.index("--out") + 1])
        seen.update(json.loads(out.read_text()))
        return _fake_run(0, ["c"])(cmd, env)
    monkeypatch.setattr(E.subprocess, "run", run)
    res = E.score_cached(rpa, "new model", tmp_path / "m", tmp_path / "cat", None, "context", 1, [], ["a", "b", "c"],
                         _args(), tmp_path, work)
    assert set(seen) == {"a", "b"} and set(res) == {"a", "b", "c"}


def test_decide_needs_every_run_and_the_margin():
    ref = "installed model"
    run = lambda new, old: ({ref: old}, new, ["x"])
    assert E.decide([run((90, 260), (83, 265))], ref)
    assert not E.decide([run((90, 260), (83, 265)), run((80, 260), (83, 265))], ref)      # lost the second run
    assert not E.decide([run((90, 260), (83, 265))], ref, margin=10)                    # +7 < +10
    assert E.decide([run((93, 250), (83, 265)), run((95, 250), (84, 265))], ref, margin=10)
    assert E.decide([run((83, 266), (83, 265))], ref) and not E.decide([run((83, 265), (83, 265))], ref)
    assert not E.decide([({ref: (83, 265)}, (99, 280), [])], ref)                         # no request finished
    assert E.decide([({}, (10, 20), ["x"])], None)                                     # nothing installed yet


def test_steady_mode_drops_the_wall_clock_limits(monkeypatch):
    sys.path.insert(0, str(Path(E.__file__).resolve().parent.parent.parent / "serving"))
    import ooa_server as S
    monkeypatch.delenv("OOA_STEADY", raising=False)
    p = S.Policy().for_mode("ultra")
    assert p.stop_after > 0 and p.time_limit > 0 and p.step_time > 0
    monkeypatch.setenv("OOA_STEADY", "1")
    q = S.Policy().for_mode("ultra")
    assert q.stop_after == 0 and q.time_limit == q.step_time == S.STEADY_LIMIT and q.best_of == p.best_of


def test_stop_counts():
    res = {"a": {"stops": ["end", "max_tokens"]}, "b": {"stops": ["loop: the same 8-token stretch"]},
           "c": {"stops": ["end"]}, "d": {}}
    assert E.stop_counts(res, ["a", "b", "c", "d"]) == (1, 1)


def test_cache_key_counts_the_server_code_and_step_switches(tmp_path, monkeypatch):
    """score_cached: the flow format, reward, flow graph, server and step builder code and OOA_STEP / OOA_STEP_ONLY
    are always in the key (before: only beside the prompt layers / a mode), so a change never reuses stale scores."""
    rpa, work = tmp_path / "rpa", tmp_path / "work"
    (rpa / "local_run").mkdir(parents=True)
    work.mkdir()
    for f in ("training/ooa_format.py", "training/ooa_reward.py", "serving/ooa_server.py", "serving/flow_graph.py",
              "serving/step_builder.py"):
        (rpa / f).parent.mkdir(parents=True, exist_ok=True)
        (rpa / f).write_text("x = 1\n")
    d8 = tmp_path / "m" / "chatsft_checkpoints" / "d8"
    d8.mkdir(parents=True)
    (d8 / "model_000001.pt").write_bytes(b"x")
    monkeypatch.setattr(E.subprocess, "run", _fake_run(0, ["a"]))
    monkeypatch.delenv("OOA_STEP", raising=False)
    monkeypatch.delenv("OOA_STEP_ONLY", raising=False)

    def keys():
        E.score_cached(rpa, "installed model", tmp_path / "m", tmp_path / "cat", None, "context", 1, [], ["a"],
                       _args(), tmp_path, work)
        return set(json.loads((rpa / "local_run" / "eval_cache.json").read_text()))
    k1 = keys()
    assert keys() == k1                                  # nothing changed: the same cache entry
    (rpa / "training" / "ooa_format.py").write_text("x = 2\n")
    k2 = keys()
    assert len(k2) == 2
    (rpa / "serving" / "flow_graph.py").write_text("x = 2\n")
    k3 = keys()
    assert len(k3) == 3
    monkeypatch.setenv("OOA_STEP", "1")
    assert len(keys()) == 4
    monkeypatch.setenv("OOA_STEP_ONLY", "1")
    assert len(keys()) == 5
