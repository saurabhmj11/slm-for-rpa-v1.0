"""laptop_round4.py end to end with a fake scorer and a fake GPU (tiny CPU-torch models, no GPU), and its kit's
launcher. Run: python -m pytest training/local/test_laptop_round4.py"""
import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "launch"))
import build_kit as K            # noqa: E402
import laptop_round4 as L        # noqa: E402
import round3_suite as R         # noqa: E402

torch = pytest.importorskip("torch")


def model(d, step):
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"w": torch.ones(2) * (step % 7)}, str(d / f"model_{step:06d}.pt"))
    (d / f"meta_{step:06d}.json").write_text(json.dumps({"step": step}), encoding="utf-8")


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """A stand-in v7 folder with the three models; scoring answers every row without a model."""
    kit = tmp_path / "v7"
    rpa = kit / "rpa model"
    model(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8", 20000)
    model(tmp_path / L.BACKUP, 18000)
    model(rpa / "nanochat_base" / "old_model_1", 22300)
    (rpa / "nanochat_base" / "tokenizer").mkdir()
    (rpa / "nanochat_base" / "tokenizer" / "tokenizer.pkl").write_bytes(b"t")
    (rpa / "sft").mkdir()
    (rpa / "sft" / "catalog.jsonl").write_text("{}\n", encoding="utf-8")
    (rpa / "eval").mkdir()
    for f, n in (("beginner_requests.jsonl", 3), ("compose_requests.jsonl", 3)):
        (rpa / "eval" / f).write_text("".join(json.dumps({"prompt": f"p{i} {rpa}", "must": ["a/b"]}) + "\n"
                                              for i in range(n)), encoding="utf-8")
    calls = []

    def score_set(E, rpa_, name, pack, rows, out_f, minutes, retries, threads, env):
        calls.append((name, {k: os.environ.get(k) for k in ("OOA_SPLIT_JOB_MODE", "OOA_REPAIR_CLOSE", "OOA_STEADY",
                                                             "CUDA_VISIBLE_DEVICES")}))
        res = {rid: {"set": label, "right": True, "verified": True, "recall": 1.0, "seconds": 1.0, "actions": []}
               for rid, label, _row in rows}
        R.write_json(out_f, res)
        return res, True

    monkeypatch.setattr(R, "score_set", score_set)
    monkeypatch.setattr(L, "gpu_info", lambda: {"cuda": True, "name": "fake", "memory_gb": 8.0})
    old = dict(os.environ)
    yield rpa, calls
    os.environ.clear()
    os.environ.update(old)


def test_all_stages_then_resume(pc, capsys):
    rpa, calls = pc
    d8 = rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
    before = sorted((p.name, p.read_bytes()) for p in d8.iterdir())
    assert L.main(["--rpa", str(rpa), "--seeds", "1", "--threads", "2"]) == 0, capsys.readouterr().out
    work = rpa / "local_run" / "round4lap"
    ab = [e for n, e in calls if n.startswith("ab ")]
    assert [(e["OOA_SPLIT_JOB_MODE"], e["OOA_REPAIR_CLOSE"]) for e in ab] == [("same", "0"), ("fast", "1")]
    real = [e for n, e in calls if "real limits" in n]
    assert len(real) == 4 and all(e["OOA_STEADY"] == "0" and e["CUDA_VISIBLE_DEVICES"] == "-1" for e in real)
    merges = json.loads((work / "merge" / "merge_report.json").read_text(encoding="utf-8"))["candidates"]
    assert set(merges) == {m[0] for m in L.MERGES}
    assert sorted((p.name, p.read_bytes()) for p in d8.iterdir()) == before           # nothing installed
    with zipfile.ZipFile(work / L.ZIP_NAME) as z:
        names = z.namelist()
        body = "".join(z.read(n).decode("utf-8") for n in names)
    assert not [n for n in names if n.endswith((".pt", ".pkl", "catalog.jsonl", ".rows.json"))]
    assert "laptop4_results/summary.txt" in names and str(rpa.parent.parent) not in body
    n = len(calls)
    assert L.main(["--rpa", str(rpa), "--seeds", "1", "--threads", "2"]) == 0 and len(calls) == n     # stamps


def test_missing_model_no_gpu_budget_and_smoke(pc, monkeypatch, capsys):
    rpa, calls = pc
    for f in (rpa / "nanochat_base" / "old_model_1").iterdir():
        f.unlink()
    assert L.main(["--rpa", str(rpa), "--stages", "check"]) == 0
    assert "3b (step 22300)" in capsys.readouterr().out
    monkeypatch.setattr(L, "gpu_info", lambda: {"cuda": False})
    assert L.main(["--rpa", str(rpa), "--stages", "ab,merge"]) == 0 and not calls
    assert L.main(["--rpa", str(rpa), "--stages", "ab", "--gpu"]) == 1
    assert L.main(["--rpa", str(rpa), "--stages", "cpu,pack", "--hours", "0.01", "--limit", "1", "--threads", "1"]) == 3
    assert (rpa / "local_run" / "round4lap_smoke" / L.ZIP_NAME).exists() and not calls


def test_kit_and_launcher(tmp_path):
    assert K.main([str(tmp_path), "--round", "round4lap"]) == 0
    with zipfile.ZipFile(tmp_path / "round4lap_kit.zip") as z:
        names = set(z.namelist())
    for f in ("RUN_LAPTOP4.ps1", "READ_ME_LAPTOP4.txt", "rpa model/training/local/laptop_round4.py",
              "rpa model/training/local/merge_weights.py"):
        assert f"round4lap_kit/{f}" in names, f
    ps = (HERE / "launch" / "RUN_LAPTOP4.ps1").read_bytes()
    ps.decode("ascii")
    (HERE / "launch" / "READ_ME_LAPTOP4.txt").read_bytes().decode("ascii")
    flags = {o for a in L.build_parser()._actions for o in a.option_strings}
    used = {w.split('"')[0] for w in ps.decode().split('"') if w.startswith("--")}
    assert used and used <= flags, used - flags


def test_changed_installed_model_is_merged_again(pc):
    rpa, _calls = pc
    args = ["--rpa", str(rpa), "--seeds", "1", "--stages", "merge"]
    assert L.main(args) == 0
    work = rpa / "local_run" / "round4lap"
    out = work / "merge" / "m_2e2_3jobs" / "d8" / "model_090001.pt"
    before = torch.load(str(out), weights_only=True)["w"]
    d8 = rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
    torch.save({"w": torch.ones(2) * 100}, str(d8 / "model_020000.pt"))
    os.utime(d8 / "model_020000.pt", (1, 1))          # another installed model
    assert L.main(args) == 0
    report = json.loads((work / "merge" / "merge_report.json").read_text(encoding="utf-8"))
    assert set(report["candidates"]) == {m[0] for m in L.MERGES}
    assert not torch.equal(torch.load(str(out), weights_only=True)["w"], before)
