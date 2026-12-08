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
