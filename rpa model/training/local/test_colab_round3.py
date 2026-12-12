"""colab_round3.py (Round 3 on Google Colab): the copies Drive <-> Colab, the local_run link, the exact model folder,
the checks and the code drop-in, on a fake Drive folder (no GPU, no model).
Run: python -m pytest training/local/test_colab_round3.py   or   python training/local/test_colab_round3.py"""
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import colab_round3 as C  # noqa: E402

RPA = HERE.parent.parent


def _kit(t):
    kit = Path(t) / "drive" / "v7_kit" / "v7_laptop_kit"
    for rel in C.NEEDED.values():
        p = kit / "rpa model" / rel
        if rel.endswith((".json", ".jsonl")):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}", encoding="utf-8")
        else:
            p.mkdir(parents=True, exist_ok=True)
    d8 = kit / "rpa model/nanochat_base/chatsft_checkpoints/d8"
    (d8 / "model_018000.pt").write_bytes(b"old")
    (d8 / "meta_018000.json").write_text("{}", encoding="utf-8")
    (kit / "rpa model/.venv/Scripts").mkdir(parents=True)
    (kit / "rpa model/.venv/Scripts/python.exe").write_bytes(b"x")
    return kit


def test_mirror_copies_only_changed_files_and_skips_folders():
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / "a", Path(t) / "b"
        (src / "x").mkdir(parents=True)
        (src / "x" / "f.txt").write_text("1")
        (src / "old_model_20261201_1200").mkdir()
        (src / "old_model_20261201_1200" / "model_018000.pt").write_text("old")
        (src / "__pycache__").mkdir()
        (src / "__pycache__" / "c.pyc").write_text("c")
        assert C.mirror(src, dst) == (1, 1)
        assert not (dst / "__pycache__").exists() and not (dst / "old_model_20261201_1200").exists()
        assert C.mirror(src, dst) == (0, 0)                     # same size and time: not copied again
        time.sleep(1.1)
        (src / "x" / "f.txt").write_text("22")
        assert C.mirror(src, dst)[0] == 1 and (dst / "x" / "f.txt").read_text() == "22"
        (dst / "only_here.txt").write_text("k")
        C.mirror(src, dst)
        assert (dst / "only_here.txt").exists()                 # mirror never deletes


def test_exact_removes_files_moved_away_by_an_install():
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / "work_d8", Path(t) / "drive_d8"
        src.mkdir()
        dst.mkdir()
        (dst / "model_018000.pt").write_bytes(b"old")
        (src / "model_020000.pt").write_bytes(b"new")
        assert C.exact(src, dst) == 1
        assert sorted(f.name for f in dst.iterdir()) == ["model_020000.pt"]


def test_check_lists_what_is_missing_on_drive():
    with tempfile.TemporaryDirectory() as t:
        kit = _kit(t)
        assert C.missing(kit / "rpa model") == []
        (kit / "rpa model/train_data/dataflow_big/train_records.jsonl").unlink()
        assert C.missing(kit / "rpa model") == ["the 2c2 records (train_data/dataflow_big/train_records.jsonl)"]


def test_prepare_copies_links_local_run_and_adds_the_code():
    with tempfile.TemporaryDirectory() as t:
        kit = _kit(t)
        (kit / "rpa model/local_run/refine3jobs").mkdir(parents=True)
        (kit / "rpa model/local_run/refine3jobs/state.json").write_text('{"done": 2}', encoding="utf-8")
        work = Path(t) / "content" / "v7_laptop_kit"
        rc = C.main(["prepare", "--drive-kit", str(kit), "--work", str(work), "--code", str(RPA)])
        assert rc == 0
        w = work / "rpa model"
        assert (w / "nanochat_base/chatsft_checkpoints/d8/model_018000.pt").read_bytes() == b"old"
        assert not (w / ".venv").exists()                       # the laptop's Windows Python is not copied
        assert (w / "local_run").is_symlink() and (w / C.RUN_STATE).read_text() == '{"done": 2}'
        assert (w / "training/local/make_round3_data.py").exists() and (w / "serving/request_split.py").exists()
        (w / "local_run/refine3jobs/chunk.txt").write_text("saved")    # written on Colab = written on Drive
        assert (kit / "rpa model/local_run/refine3jobs/chunk.txt").read_text() == "saved"
        assert C.main(["prepare", "--drive-kit", str(kit), "--work", str(work), "--code", str(RPA)]) == 0  # again: fine
        assert (kit.parent / "round3_results" / "colab_prepare.txt").exists()




def test_steps_need_the_copy_and_prepare_needs_the_code():
    with tempfile.TemporaryDirectory() as t:
        kit = _kit(t)
        work = Path(t) / "content" / "v7_laptop_kit"
        assert C.main(["train", "--drive-kit", str(kit), "--work", str(work)]) == 1
        assert C.main(["prepare", "--drive-kit", str(kit), "--work", str(work), "--code", ""]) == 1


def test_pack_zips_the_results_next_to_the_v7_folder():
    with tempfile.TemporaryDirectory() as t:
        kit = _kit(t)
        work = Path(t) / "content" / "v7_laptop_kit"
        (work / "rpa model" / "training").mkdir(parents=True)
        out = kit.parent / "round3_results"
        out.mkdir()
        (out / "train_round3.txt").write_text("log")
        assert C.main(["pack", "--drive-kit", str(kit), "--work", str(work)]) == 0
        import zipfile
        names = zipfile.ZipFile(kit.parent / "round3_results.zip").namelist()
        assert "train_round3.txt" in names


def test_float32_only_on_a_gpu_without_bfloat16():
    env = C.base_env()
    assert env["OOA_STEADY"] == "1" and env["OOA_EVAL_MODE"] == "auto"
    assert "OOA_DTYPE" not in env or env["OOA_DTYPE"] == "float32"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print("ok", n)
    print(f"{len(tests)} passed")
