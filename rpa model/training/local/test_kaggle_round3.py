"""Round 3 on Kaggle: the packer (pack_for_kaggle.py) on a fake v7 folder, the notebook (launch/round3_kaggle.ipynb),
and the helper's restore / run / save (kaggle_round3.py) on fake /kaggle trees (temp folders; KAGGLE_INPUT_DIR and
KAGGLE_WORKING_DIR point the helper at them). No GPU, no torch, no model.
Run: python training/local/test_kaggle_round3.py   or   python -m pytest training/local/test_kaggle_round3.py"""
import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAUNCH = HERE / "launch"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LAUNCH))
import kaggle_round3 as K  # noqa: E402
import pack_for_kaggle as P  # noqa: E402
import make_round3_kaggle as M  # noqa: E402

FIX = HERE / "testdata" / "round3_pc"
OLD_TIME = time.mktime((2026, 12, 12, 21, 54, 26, 0, 0, -1))    # the PC's files: days before the upload
R = "v7/rpa model"
WIN = "C:\\\\Users\\\\testuser\\\\Documents\\\\v7_kit\\\\v7_laptop_kit\\\\rpa model"   # as JSON text holds it


def _w(p, text="x", t=OLD_TIME):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    (p.write_bytes if isinstance(text, bytes) else p.write_text)(text)
    os.utime(p, (t, t))
    return p


def _pc(t):
    """A fake PC: Users/testuser/Documents/v7_kit/{v7_laptop_kit, round3_results, round3_kit}. -> (kit, code, results)."""
    docs = Path(t) / "Users" / "testuser" / "Documents" / "v7_kit"
    kit = docs / "v7_laptop_kit"
    rpa = kit / "rpa model"
    for f in ("assistant/app.py", "serving/ooa_server.py", "training/sft_setup.py", "training/local/train_pc.py",
              "eval/beginner_score.py", "data/action_graph.json", "tokenizer/README.md", "requirements.txt",
              "nanochat/nanochat/gpt.py", "nanochat/nanochat/tokenizer.py", "nanochat/scripts/chat_sft.py",
              "platform/contracts/flow-schema/flow.v1.json", "platform/docs/llms.txt",
              "nanochat_base/tokenizer/tokenizer.pkl", "nanochat_base/tokenizer/token_bytes.pt",
              "nanochat_base/chatsft_checkpoints/d8/model_020000.pt",
              "nanochat_base/chatsft_checkpoints/d8/meta_020000.json",
              "nanochat_base/chatsft_checkpoints/d8/action_tokens.json",
              "nanochat_base/old_model_20261212_215426/model_018000.pt",
              "nanochat_base/old_model_20261212_215426/meta_018000.json",
              "nanochat_base/old_model_20261212_215426/catalog.jsonl",
              "nanochat_base/topup_history.jsonl",
              "sft/catalog.jsonl", "sft/examples.jsonl", "sft/render_report.json",
              "train_data/sft_render/catalog.jsonl", "train_data/sft_render/examples.jsonl",
              "train_data/sft_render/render_report.json", "train_data/sft_render/jobs_train.jsonl",
              "train_data/sft_render/core_train.jsonl",
              "train_data/dataflow_big/train_records.jsonl", "train_data/dataflow_big/val_records.jsonl",
              "train_data/compose/records.jsonl", "train_data/round2e2/glue_records.jsonl",
              "train_data/round3/manifest.json", "train_data/round3/records/jobs_records.jsonl",
              "train_data/sft_render/ctxv1_backup/val_compose.jsonl",
              "train_data/round3/render/jobs_000.jsonl",
              "train_data/base/base_checkpoints/d8/model_005000.pt",
              "train_data/base/base_checkpoints/d8/meta_005000.json",
              "local_run/refine3jobs/train.log", "local_run/eval_split_round3/summary.json",
              "local_run/eval_split_round3/installed_step.txt"):
        _w(rpa / f, f"{f}\n")
    # left out: caches, .venv, optimizer and older steps, other old models, other runs, other data, other platform parts
    for f in (".venv/Scripts/python.exe", "training/__pycache__/sft_setup.cpython-312.pyc", "nanochat/.git/HEAD",
              "nanochat/rustbpe/target/release/big.bin", "nanochat/dev/picture.png", "platform/reference/runner.js",
              "nanochat_base/chatsft_checkpoints/d8/optim_020000_rank0.pt",
              "nanochat_base/chatsft_checkpoints/d8/model_019000.pt",
              "nanochat_base/chatsft_checkpoints/d8/meta_019000.json",
              "nanochat_base/old_model_20261201_100000/model_016000.pt",
              "nanochat_base/old_model_20261201_100000/meta_016000.json",
              "nanochat_base/base_checkpoints/d8/model_010000.pt", "nanochat_base/.drive_id",
              "train_data/sft_render/synth_train.jsonl", "train_data/sft_render/ctxv1_backup/compose_train.jsonl",
              "train_data/dataflow_big/other_records.jsonl", "train_data/drive_model/x.pt",
              "train_data/round3/records.tmp/half.jsonl",
              "train_data/base/base_checkpoints/d8/optim_005000_rank0.pt",
              "local_run/refine3jobs/chunks/chunk_000/model_000500.pt", "local_run/refine3jobs/best/model_000500.pt",
              "local_run/eval/cache.json", "local_run/full_v6/state.json", "local_run/refine2e2/state.json"):
        _w(rpa / f, "skip\n")
    st = json.loads((FIX / "round3_state.json").read_text(encoding="utf-8"))
    _w(rpa / "local_run/refine3jobs/state.json", json.dumps(st, indent=1))
    _w(rpa / "local_run/round3/audit/entered.json",
       '{"after": "x", "log": "' + WIN + '\\\\local_run\\\\round3\\\\audit"}')
    results = docs / "round3_results"
    shutil.copytree(FIX / "eval_round3", results / "eval_round3")
    shutil.copytree(FIX / "split_test", results / "split_test")
    for f in results.rglob("*"):
        os.utime(f, (OLD_TIME, OLD_TIME))
    _w(results / "round3_state.json", json.dumps(st, indent=1))
    _w(results / "eval_round3.txt", "the previous model is kept in C:\\Users\\testuser\\Documents\\v7_kit\n")
    _w(results / "system_info.txt", "event log\n")
    _w(results / "gpu_temps_20261212_101010.csv", "t\n")
    code = docs / "round3_kit" / "rpa model"
    _w(code / "training/sft_setup.py", "the kit's newer code\n")
    _w(code / "training/local/round3_run.py", "kit\n")
    _w(code.parent / "my_requests.jsonl", '{"request": "read the csv"}\n')
    return kit, code, results


def _expected():
    keep = ["assistant/app.py", "serving/ooa_server.py", "training/sft_setup.py", "training/local/train_pc.py",
            "training/local/round3_run.py", "eval/beginner_score.py", "data/action_graph.json", "tokenizer/README.md",
            "requirements.txt", "nanochat/nanochat/gpt.py", "nanochat/nanochat/tokenizer.py",
            "nanochat/scripts/chat_sft.py", "platform/contracts/flow-schema/flow.v1.json", "platform/docs/llms.txt",
            "nanochat_base/tokenizer/tokenizer.pkl", "nanochat_base/tokenizer/token_bytes.pt",
            "nanochat_base/chatsft_checkpoints/d8/model_020000.pt",
            "nanochat_base/chatsft_checkpoints/d8/meta_020000.json",
            "nanochat_base/chatsft_checkpoints/d8/action_tokens.json",
            "nanochat_base/old_model_20261212_215426/model_018000.pt",
            "nanochat_base/old_model_20261212_215426/meta_018000.json",
            "nanochat_base/old_model_20261212_215426/catalog.jsonl", "nanochat_base/topup_history.jsonl",
            "sft/catalog.jsonl", "sft/examples.jsonl", "sft/render_report.json",
            "train_data/sft_render/catalog.jsonl", "train_data/sft_render/examples.jsonl",
            "train_data/sft_render/render_report.json", "train_data/sft_render/jobs_train.jsonl",
            "train_data/sft_render/core_train.jsonl", "train_data/sft_render/ctxv1_backup/val_compose.jsonl",
            "train_data/dataflow_big/train_records.jsonl",
            "train_data/dataflow_big/val_records.jsonl", "train_data/compose/records.jsonl",
            "train_data/round2e2/glue_records.jsonl", "train_data/round3/manifest.json",
            "train_data/round3/records/jobs_records.jsonl", "train_data/round3/render/jobs_000.jsonl",
            "train_data/base/base_checkpoints/d8/model_005000.pt",
            "train_data/base/base_checkpoints/d8/meta_005000.json",
            "local_run/refine3jobs/train.log", "local_run/refine3jobs/state.json",
            "local_run/eval_split_round3/summary.json", "local_run/eval_split_round3/installed_step.txt",
            "local_run/round3/audit/entered.json"]
    out = {f"{R}/{k}" for k in keep}
    out |= {f"round3_results/{p.relative_to(FIX).as_posix()}" for p in FIX.rglob("*") if p.is_file()
            and p.parts[len(FIX.parts)] in ("eval_round3", "split_test")}
    out |= {"round3_results/round3_state.json", "round3_results/eval_round3.txt", "my_requests.jsonl"}
    return out


def _scramble(top):
    """Kaggle keeps no file times: every file of an input gets the time of the upload."""
    now = time.time()
    for f in Path(top).rglob("*"):
        if f.is_file():
            os.utime(f, (now, now))


def _env(t):
    inp, work = Path(t) / "kaggle" / "input", Path(t) / "kaggle" / "working"
    inp.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLE_INPUT_DIR"], os.environ["KAGGLE_WORKING_DIR"] = str(inp), str(work)
    return inp, work


def _times(working):
    return {rel: (v[0], v[1] // 10 ** 9) for rel, v in K.scan(working).items()}


def _upload(t, as_zip=False):
    kit, code, results = _pc(t)
    files, notes, before = P.select(kit, code, results, kit.parent / K.BACKUP, code.parent / K.MINE)
    out = Path(t) / ("kaggle_upload.zip" if as_zip else "kaggle_upload")
    man = P.write(files, out, as_zip, P.scrubber(P.user_names(kit)))
    return kit, out, man


def _stamp(rpa, stage, after, lever="ok"):
    sid = f"id-{stage}"
    K.write_json(Path(rpa) / "local_run" / "round3" / stage / "stage_done.json",
                 {"id": sid, "after": after, "stage": stage, "lever": lever, "time": "2026-12-16T10:00:00"})
    return sid


# ---------------------------------------------------------------------------------------------- the packer
def test_packer_takes_exactly_what_round3_needs_and_only_the_2e2_old_model():
    with tempfile.TemporaryDirectory() as t:
        kit, code, results = _pc(t)
        files, notes, before = P.select(kit, code, results, kit.parent / K.BACKUP, code.parent / K.MINE)
        got = set(files)
        exp = _expected()
        assert got == exp, (sorted(got - exp), sorted(exp - got))
        assert before["source"] == "old_model" and before["step"] == 18000
        assert not any("old_model_20261201" in r for r in got)
        assert files[f"{R}/training/sft_setup.py"] == code / "training/sft_setup.py"      # the kit's code wins
        assert any("step 20000" in n and "step 18000" in n for n in notes)


def test_packer_uses_the_backup_when_it_holds_the_model_before_round3():
    with tempfile.TemporaryDirectory() as t:
        kit, code, results = _pc(t)
        b = kit.parent / K.BACKUP
        for f in ("model_018000.pt", "meta_018000.json", "optim_018000_rank0.pt", "backup_done.txt",
                  "sft/catalog.jsonl"):
            _w(b / f)
        files, notes, before = P.select(kit, code, results, b, None)
        assert before["source"] == "backup"
        assert {r for r in files if r.startswith(K.BACKUP)} == {f"{K.BACKUP}/{f}" for f in (
            "model_018000.pt", "meta_018000.json", "backup_done.txt", "sft/catalog.jsonl")}
        assert not any("old_model_" in r for r in files)


def test_packer_stops_when_something_needed_is_missing():
    with tempfile.TemporaryDirectory() as t:
        kit, code, results = _pc(t)
        (kit / "rpa model/platform/contracts/flow-schema/flow.v1.json").unlink()
        try:
            P.select(kit, code, results, None, None)
        except SystemExit as e:
            assert "flow rules" in str(e)
        else:
            raise AssertionError("no stop")


def test_upload_keeps_pc_times_names_without_spaces_and_no_user_folder_name():
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        assert (out / K.MARKER).exists() and man["helper"].endswith("training/local/kaggle_round3.py")
        assert " " not in man["helper"] and all(" " not in v[2] for v in man["files"].values())
        assert not any((out / "v7").glob("rpa model"))                          # stored without the space
        size, mt, stored = man["files"][f"{R}/train_data/sft_render/jobs_train.jsonl"]
        assert int(mt // 10 ** 9) == int(OLD_TIME) and (out / stored).stat().st_size == size
        for rel, (size, mt, stored) in man["files"].items():
            assert (out / stored).stat().st_size == size, rel
        text = "".join((out / v[2]).read_text(encoding="utf-8", errors="replace") for v in man["files"].values()
                       if v[2].endswith((".json", ".jsonl", ".txt", ".log")))
        assert "testuser" not in text and "Users\\\\owner\\\\Documents" in text
        st = json.loads((out / K.stored_name(f"{R}/local_run/round3/audit/entered.json")).read_text())
        assert st["log"].startswith("C:\\Users\\owner\\")                         # still valid JSON
        # the model files are copied as they are (never scrubbed)
        assert (out / K.stored_name(f"{R}/sft/catalog.jsonl")).read_text() == "sft/catalog.jsonl\n"



def test_names_kaggle_refuses_are_encoded_and_restored():
    """eval_pc names the second scoring run 'new_model_#2.json'; Kaggle refuses '#' (and other characters) in a
    dataset's file names. The upload stores only letters, digits and . _ / -, and restore gives the real names back."""
    assert K.stored_name("round3_results/eval_round3/new_model_#2.json") == \
        "round3_results/eval_round3/new_model__x23_2.json"
    assert K.stored_name("v7/rpa model/a.txt") == "v7/rpa_sp_model/a.txt"                    # as before
    with tempfile.TemporaryDirectory() as t:
        kit, code, results = _pc(t)
        for n in ("new_model_#2.json", "installed_model_#2.rows.json"):
            _w(results / "eval_round3" / n, '{"x": 1}', OLD_TIME)
        files, notes, before = P.select(kit, code, results, kit.parent / K.BACKUP, code.parent / K.MINE)
        out = Path(t) / "kaggle_upload.zip"
        man = P.write(files, out, True, P.scrubber(P.user_names(kit)))
        names = zipfile.ZipFile(out).namelist()
        bad = [n for n in names if re.search(r"[^A-Za-z0-9._/\-]", n)]
        assert not bad, bad
        inp, work = _env(t)
        shutil.copy2(out, inp / "kaggle_upload.zip")
        K.restore(K.find_kit(), None, work)
        for n in ("new_model_#2.json", "installed_model_#2.rows.json"):
            assert (work / "round3_results" / "eval_round3" / n).read_text() == '{"x": 1}'


def test_scrubber_replaces_only_the_user_folder_name():
    s = P.scrubber({"testuser"})
    assert s('"C:\\\\Users\\\\testuser\\\\Documents"') == '"C:\\\\Users\\\\owner\\\\Documents"'
    assert s("C:\\Users\\TestUser\\x and /home/testuser/y") == "C:\\Users\\owner\\x and /home/owner/y"
    assert s("Users\\testuser2\\x testuser") == "Users\\testuser2\\x testuser"
    assert P.scrubber(set()) is None
    assert P.user_names(Path("/x/Users/owner/Documents")) - {"testuser"} <= P.user_names(Path("/nothing"))


def test_wheel_list_adds_nanochat_deps_kaggle_may_lack():
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        _w(rpa / "nanochat/pyproject.toml", '[project]\ndependencies = [\n "torch>=2.8", "tiktoken>=0.11",\n'
                                            ' "kernels>=0.11", "regex", "psutil>=7"\n]\n')
        assert P.wheel_list(rpa) == ["rustbpe", "tiktoken", "kernels"]


# ---------------------------------------------------------------------------------------------- restore / run / save
def test_two_sessions_restore_save_and_carry_on():
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "round3-kit")
        _scramble(inp)
        info = K.cell_check(need_gpu=False)
        assert info["dtype"] == "float32" and info["previous"] is None
        k = K.find_kit()
        assert K.restore(k, K.find_previous(), work) is True
        rpa = work / "v7" / "rpa model"
        assert (rpa / "local_run/refine3jobs/state.json").exists()
        assert _times(work) == {rel: (v[0], v[1] // 10 ** 9) for rel, v in man["files"].items()}
        assert K.restore(k, None, work) is False                               # re-run: progress kept
        # the run: a changed kit file, new files, an install that moves the old model away, a cache
        time.sleep(1.1)
        with open(rpa / "train_data/sft_render/jobs_train.jsonl", "a") as f:
            f.write("more\n")
        a = _stamp(rpa, "3a", "start")
        _stamp(rpa, "audit", a, "pass")
        _w(rpa / "local_run/round3/probe/pack_before/nanochat_base/chatsft_checkpoints/d8/model_018000.pt", b"m" * 100,
           time.time())
        old = rpa / "nanochat_base/old_model_20261216_101010"
        old.mkdir()
        os.replace(rpa / "nanochat_base/chatsft_checkpoints/d8/model_020000.pt", old / "model_020000.pt")
        _w(work / "round3_results/kaggle_run_log.txt", "log", time.time())
        _w(rpa / "local_run/eval/cache.json", "{}", time.time())
        _w(rpa / "training/__pycache__/x.pyc", "c", time.time())
        K.write_json(work / K.RUN_RC, {"rc": 3})
        end1 = {r: v for r, v in _times(work).items()}
        st = K.save(work)
        assert st["complete"] and not st["finished"] and st["rc"] == 3
        assert st["stages"]["audit"]["lever"] == "pass" and st["stages"]["probe"] is None
        saved = set(st["files"])
        assert f"{R}/train_data/sft_render/jobs_train.jsonl" in saved
        assert f"{R}/nanochat_base/old_model_20261216_101010/model_020000.pt" in saved
        assert f"{R}/local_run/round3/3a/stage_done.json" in saved
        assert f"{R}/nanochat_base/chatsft_checkpoints/d8/model_020000.pt" in st["deleted"]
        assert f"{R}/sft/catalog.jsonl" not in saved                           # unchanged kit files stay in the kit
        assert not any("__pycache__" in r for r in saved)
        assert not (work / "v7").exists() and not (work / "round3_results").exists()
        assert sorted(p.name for p in work.iterdir() if not p.name.startswith(".")) == [K.RUN_RC, K.WORK]
        assert K.save(work)["complete"]                                         # re-run: already saved
        # session 2: the kit and the first session's Output as inputs (times lost again)
        inp2, work2 = _env(Path(t) / "s2")
        shutil.copytree(out, inp2 / "round3-kit")
        shutil.copytree(work / K.WORK, inp2 / "round3-on-kaggle" / K.WORK)
        _scramble(inp2)
        assert K.find_previous() == inp2 / "round3-on-kaggle" / K.WORK
        K.cell_check(need_gpu=False)
        assert K.restore(K.find_kit(), K.find_previous(), work2) is True
        assert _times(work2) == {r: v for r, v in end1.items() if "__pycache__" not in r}
        assert K.read_json(work2 / K.RESTORED)["session"] == 2
        rpa2 = work2 / "v7" / "rpa model"
        assert not (rpa2 / "nanochat_base/chatsft_checkpoints/d8/model_020000.pt").exists()
        # session 2 finishes round 3 and installs a new model
        prev = "id-audit"
        for s in K.STAGES[2:]:
            prev = _stamp(rpa2, s, f"id-{K.STAMP_AFTER[s]}" if s in K.STAMP_AFTER else prev)
        _w(rpa2 / "nanochat_base/chatsft_checkpoints/d8/model_021500.pt", b"n" * 50, time.time())
        _w(rpa2 / "nanochat_base/chatsft_checkpoints/d8/meta_021500.json", "{}", time.time())
        st2 = K.save(work2)
        assert st2["finished"] and st2["session"] == 2
        assert (work2 / K.RESULTS_ZIP).exists() and (work2 / K.MODEL_ZIP).exists()
        with zipfile.ZipFile(work2 / K.MODEL_ZIP) as z:
            names = set(z.namelist())
        assert "rpa model/nanochat_base/chatsft_checkpoints/d8/model_021500.pt" in names
        assert "rpa model/sft/catalog.jsonl" in names
        # the session-1 files are saved again (the kit plus this Output alone is the next state)
        assert f"{R}/local_run/round3/3a/stage_done.json" in st2["files"]
        K.verdict(st2)


def test_selfcheck_on_without_a_new_model_still_makes_the_model_zip():
    """final installed nothing but the self-check gate passed on the installed model: the setting and the frozen
    table (sft/) must reach the PC in the model zip."""
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "round3-kit")
        K.cell_check(need_gpu=False)
        assert K.restore(K.find_kit(), K.find_previous(), work) is True
        rpa = work / "v7" / "rpa model"
        prev = "start"
        for s in K.STAGES:
            prev = _stamp(rpa, s, f"id-{K.STAMP_AFTER[s]}" if s in K.STAMP_AFTER else prev)
        st = K.read_json(rpa / "local_run/round3/final/stage_done.json")
        st.update(lever="none", selfcheck="on")
        K.write_json(rpa / "local_run/round3/final/stage_done.json", st)
        _w(rpa / "sft/self_check_pairs.json", "{}", time.time())
        _w(work / "round3_results/kaggle_run_log.txt", "log", time.time())
        st = K.save(work)
        assert st["finished"] and (work / K.MODEL_ZIP).exists()
        with zipfile.ZipFile(work / K.MODEL_ZIP) as z:
            assert "rpa model/sft/self_check_pairs.json" in set(z.namelist())


def _round4_session(t, rc, round3_final, r4_stamp, install):
    """A restored session whose run was round3_run --round4 (RUN_RC rc), round 3's final stamp there or not, round 4's
    stamp there or not, a new model installed or not. -> (save state, the verdict text)."""
    kit, out, man = _upload(t)
    inp, work = _env(t)
    shutil.copytree(out, inp / "round3-kit")
    K.cell_check(need_gpu=False)
    assert K.restore(K.find_kit(), K.find_previous(), work) is True
    rpa = work / "v7" / "rpa model"
    if round3_final:
        prev = "start"
        for s in K.STAGES:
            prev = _stamp(rpa, s, f"id-{K.STAMP_AFTER[s]}" if s in K.STAMP_AFTER else prev)
    if r4_stamp:
        K.write_json(rpa / K.ROUND4_STAMP, {"id": "r4", "stage": "round4", "time": "2026-12-20T10:00:00",
                                            "decision": "installed" if install else "kept the installed model",
                                            "why": "289 and composed pass"})
    if install:
        _w(rpa / "nanochat_base/chatsft_checkpoints/d8/model_022500.pt", b"n" * 50, time.time())
    _w(work / "round3_results/kaggle_run_log.txt", "log", time.time())
    K.write_json(work / K.RUN_RC, {"rc": rc, "extra": "--round4"})
    st = K.save(work)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        K.verdict(st, rc)
    return st, buf.getvalue(), work


def test_a_round4_session_is_finished_on_its_own_stamp_not_round3s_final():
    with tempfile.TemporaryDirectory() as t:           # round 3 finished earlier; round 4 stopped for the budget
        st, text, work = _round4_session(t, 3, True, False, False)
        assert not st["finished"] and st["round4"] is None
        assert "RUN AGAIN" in text and "ROUND 3 IS FINISHED" not in text
        assert not (work / K.RESULTS_ZIP).exists()
    with tempfile.TemporaryDirectory() as t:           # round 4 done and installed, no round-3 final at all
        st, text, work = _round4_session(t, 0, False, True, True)
        assert st["finished"] and st["round4"]["decision"] == "installed"
        assert "ROUND 4 IS FINISHED" in text and "RUN AGAIN" not in text
        assert (work / K.RESULTS_ZIP).exists() and (work / K.MODEL_ZIP).exists()
    with tempfile.TemporaryDirectory() as t:           # a stamp but rc 3 (stopped later on): run again
        st, text, work = _round4_session(t, 3, False, True, False)
        assert not st["finished"] and "RUN AGAIN" in text
    assert K.round4_run({"extra": "--hours 3 --round4"}) and not K.round4_run({"extra": "--until 3b"})
    assert not K.round4_run({}) and not K.round4_run(None)


def test_a_planlite_session_is_finished_on_its_own_stamp_only():
    for rc, stamp, done in ((0, True, True), (3, True, False), (0, False, False), (1, False, False)):
        with tempfile.TemporaryDirectory() as t:       # round 3 finished and round 4 done before, on every one
            _st, _text, work = _round4_session(t, 0, True, True, False)
            kit_dir = work / "v7" / "rpa model"
            assert not kit_dir.exists()                # saved: restore it as the next session does
            inp = Path(t) / "next"
            shutil.copytree(work / K.WORK, inp / K.WORK)
            nxt = Path(t) / "work2"
            assert K.restore(K.find_kit(), inp / K.WORK, nxt) is True
            rpa = nxt / "v7" / "rpa model"
            if stamp:
                K.write_json(rpa / K.PLANLITE_STAMP, {"id": "p", "stage": "planlite", "time": "2026-12-24T10:00:00",
                                                      "verdict": "full format better"})
            K.write_json(nxt / K.RUN_RC, {"rc": rc, "extra": "--planlite-test"})
            st = K.save(nxt)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                K.verdict(st, rc)
            text = buf.getvalue()
            assert st["finished"] == done and "ROUND" not in text, (rc, stamp, text)
            assert ("THE PLAN-LITE TEST IS FINISHED" in text) == done and ("RUN AGAIN" in text) == (not done)
            assert ("done (full format better)" in text) == stamp
            assert (nxt / K.RESULTS_ZIP).exists() == done and not (nxt / K.MODEL_ZIP).exists()
    assert K.planlite_run({"extra": "--planlite-test"}) and not K.planlite_run({"extra": "--round4"})


def _rft_session(t, rc, extra, r4_stamp, rft_stamp, r4_id="r4"):
    """A restored session whose run was round3_run with EXTRA extra (--round4-rft, maybe after --round4), round 4's and
    the RFT's stamps there or not. -> (save state, the verdict text, the working folder)."""
    kit, out, man = _upload(t)
    inp, work = _env(t)
    shutil.copytree(out, inp / "round3-kit")
    K.cell_check(need_gpu=False)
    assert K.restore(K.find_kit(), K.find_previous(), work) is True
    rpa = work / "v7" / "rpa model"
    if r4_stamp:
        K.write_json(rpa / K.ROUND4_STAMP, {"id": r4_id, "stage": "round4", "time": "2026-12-20T10:00:00",
                                            "decision": "passed, install on the PC", "why": "289 and composed pass"})
    if rft_stamp:
        K.write_json(rpa / K.ROUND4RFT_STAMP, {"id": "rft", "stage": "round4rft", "after": "r4", "pick": "rft",
                                               "time": "2026-12-21T10:00:00",
                                               "decision": "RFT passed, install on the PC",
                                               "why": "RFT: 289 and composed pass; RPO: 289 mean 104 below 108"})
    _w(work / "round3_results/kaggle_run_log.txt", "log", time.time())
    K.write_json(work / K.RUN_RC, {"rc": rc, "extra": extra})
    st = K.save(work)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        K.verdict(st, rc)
    return st, buf.getvalue(), work


def test_a_round4_rft_session_is_finished_on_the_rft_stamp_only():
    with tempfile.TemporaryDirectory() as t:           # round 4 done earlier; the RFT stopped for the budget
        st, text, work = _rft_session(t, 3, "--round4-rft", True, False)
        assert not st["finished"] and st["round4rft"] is None and "round4" not in st
        assert "round 4 RFT: not done" in text and "RUN AGAIN" in text and "IS FINISHED" not in text
        assert not (work / K.RESULTS_ZIP).exists()
    with tempfile.TemporaryDirectory() as t:           # --round4 --round4-rft: round 4's stamp alone is not the end
        st, text, work = _rft_session(t, 0, "--round4 --round4-rft", True, False)
        assert not st["finished"] and st["round4"]["decision"] and st["round4rft"] is None
        assert "round 4: done" in text and "round 4 RFT: not done" in text and "RUN AGAIN" in text
    with tempfile.TemporaryDirectory() as t:           # the RFT done: finished, the results zip, no model zip
        st, text, work = _rft_session(t, 0, "--hours 9 --round4-rft", True, True)
        assert st["finished"] and st["round4rft"]["pick"] == "rft"
        assert "ROUND 4 RFT IS FINISHED" in text and "RUN AGAIN" not in text
        assert (work / K.RESULTS_ZIP).exists() and not (work / K.MODEL_ZIP).exists()
    with tempfile.TemporaryDirectory() as t:           # its stamp, but rc 3: run again
        st, text, work = _rft_session(t, 3, "--round4-rft", True, True)
        assert not st["finished"] and "RUN AGAIN" in text
    with tempfile.TemporaryDirectory() as t:           # its stamp, but the run exited with an error: run again
        st, text, work = _rft_session(t, 1, "--round4-rft", True, True)
        assert not st["finished"] and "IS FINISHED" not in text
    for rc in (0, 1):                                  # a redone round 4 (another id): the old RFT stamp says nothing
        with tempfile.TemporaryDirectory() as t:
            st, text, work = _rft_session(t, rc, "--round4 --round4-rft", True, True, r4_id="r4-redone")
            assert not st["finished"] and st["round4rft"] is None and "IS FINISHED" not in text
            assert "round 4 RFT: not done" in text and not (work / K.RESULTS_ZIP).exists()
    assert K.round4rft_run({"extra": "--round4 --round4-rft"}) and not K.round4rft_run({"extra": "--round4"})
    assert not K.round4_run({"extra": "--round4-rft"}) and not K.round4rft_run(None)


def test_a_stopped_save_carries_on():
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "kit")
        K.restore(K.find_kit(), None, work)
        rpa = work / "v7" / "rpa model"
        for i in range(5):
            _w(rpa / f"local_run/round3/probe/f{i}.json", f"{i}" * 40, time.time())
        end = _times(work)
        real, calls = K.write_part, []

        def broken(w, part, items, working):
            calls.append(part)
            if len(calls) > 2:
                raise OSError("session ended")
            return real(w, part, items, working)
        K.write_part, K.PART_BYTES = broken, 100
        try:
            K.save(work)
        except OSError:
            pass
        finally:
            K.write_part, K.PART_BYTES = real, 2 * 10 ** 9
        st0 = K.read_json(work / K.WORK / K.WORK_STATE)
        assert not st0["complete"] and len(calls) == 3
        st = K.save(work)
        assert st["complete"] and len([r for r in st["files"] if "/probe/f" in r]) == 5
        assert st["attempt"] == 2 and {v[3][:7] for v in st["files"].values()} == {"part_01", "part_02"}
        assert not list((work / K.WORK).glob("*.tmp"))
        work2 = Path(t) / "w2"
        os.environ["KAGGLE_WORKING_DIR"] = str(work2)
        K.restore(K.find_kit(), work / K.WORK, work2)
        assert _times(work2) == end


def test_the_saved_state_is_a_few_tar_files_not_thousands():
    """Kaggle keeps a limited number of Output files: the state goes into tar parts (plus work_state.json and the
    end of the run log), whatever the number of files the run made."""
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "kit")
        K.restore(K.find_kit(), None, work)
        rpa = work / "v7" / "rpa model"
        for i in range(1200):
            _w(rpa / f"train_data/round3/4jobs/render/s{i % 7}/in_{i}.jsonl", "r" * (i % 50), time.time())
        _w(work / "round3_results" / K.RUN_LOG, "\n".join(f"line {i}" for i in range(5000)), time.time())
        end = _times(work)
        st = K.save(work)
        names = sorted(p.name for p in (work / K.WORK).iterdir())
        assert len(names) <= 4 and K.WORK_STATE in names and K.LOG_TAIL in names, names
        assert not (work / K.WORK / "files").exists()
        assert (work / K.WORK / K.LOG_TAIL).read_text().splitlines()[-1] == "line 4999"
        assert len(st["files"]) >= 1201
        work2 = Path(t) / "w2"
        os.environ["KAGGLE_WORKING_DIR"] = str(work2)
        K.restore(K.find_kit(), work / K.WORK, work2)
        assert _times(work2) == end
        assert K.plan_parts({"a": [60, 0], "b": [60, 0], "c": [10, 0]}, 3, 100) == \
            {"a": "part_03_000.r3tar", "b": "part_03_001.r3tar", "c": "part_03_001.r3tar"}


def test_an_older_save_with_a_files_folder_is_still_restored():
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "kit")
        K.restore(K.find_kit(), None, work)
        old = Path(t) / "old_work"
        rel = f"{R}/local_run/round3/3a/stage_done.json"
        _w(old / "files" / K.stored_name(rel), '{"id": "x"}', OLD_TIME)
        K.write_json(old / K.WORK_STATE, {"complete": True, "files": {rel: [11, int(OLD_TIME * 1e9),
                                                                            K.stored_name(rel)]}, "deleted": []})
        n, size, gone = K.apply_work(old, {r: work / r for r in K.ROOTS})
        assert n == 1 and (work / rel).read_text() == '{"id": "x"}'


def test_kit_as_one_zip_and_the_same_session_restoring_its_own_save():
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t, as_zip=True)
        inp, work = _env(t)
        shutil.copy2(out, inp / "kaggle_upload.zip")
        k = K.find_kit()
        assert k.is_zip and k.id == man["kit_id"]
        K.restore(k, None, work)
        assert _times(work) == {rel: (v[0], v[1] // 10 ** 9) for rel, v in man["files"].items()}
        _w(work / "v7/rpa model/local_run/round3/3a/stage_done.json", "{}", time.time())
        K.save(work)
        assert K.find_previous() == work / K.WORK
        K.restore(k, K.find_previous(), work)                                  # cell 2 again after cell 4
        assert (work / "v7/rpa model/local_run/round3/3a/stage_done.json").exists()
        st = K.save(work)                                                      # rebuilt from v7, not doubled
        assert st["complete"] and f"{R}/local_run/round3/3a/stage_done.json" in st["files"]
        assert not (work / (K.WORK + ".old")).exists()


def test_save_budget_drops_caches_first_and_kit_files_become_deleted():
    changed = {f"{R}/local_run/eval/a.json": [600, 1], f"{R}/local_run/refine4jobs/chunks/chunk_000/m.pt": [500, 1],
               f"{R}/local_run/round3/3b/train/suite/answers.jsonl": [300, 1],
               f"{R}/local_run/round3/3b/stage_done.json": [10, 1]}
    rules = [("cache", lambda r: "/local_run/eval/" in r), ("chunks", lambda r: "/chunks/" in r),
             ("answers", lambda r: r.endswith("answers.jsonl"))]
    kept, dropped = K.plan_save(changed, 1500, rules)
    assert kept == changed and not dropped
    kept, dropped = K.plan_save(changed, 850, rules)
    assert [d[0] for d in dropped] == [f"{R}/local_run/eval/a.json"]
    kept, dropped = K.plan_save(changed, 100, rules)
    assert set(kept) == {f"{R}/local_run/round3/3b/stage_done.json"} and len(dropped) == 3
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "kit")
        K.restore(K.find_kit(), None, work)
        rpa = work / "v7/rpa model"
        _w(rpa / "local_run/refine4jobs/state.json", '{"finished": "2026-12-16"}', time.time())
        _w(rpa / "local_run/refine4jobs/chunks/chunk_000/model.pt", b"c" * 4000, time.time())
        _w(rpa / "local_run/round3/3b/train/suite/numbers.json", "{}", time.time())
        _w(rpa / "local_run/round3/3b/train/suite/answers.jsonl", b"a" * 3000, time.time())
        _w(rpa / "local_run/round3/3b/stage_done.json", "{}", time.time())
        st = K.save(work, budget_gb=5000 / 1e9)
        assert f"{R}/local_run/refine4jobs/chunks/chunk_000/model.pt" in st["dropped"]
        assert f"{R}/local_run/round3/3b/stage_done.json" in st["files"]


def test_finished_runs_are_those_whose_result_became_a_pack():
    with tempfile.TemporaryDirectory() as t:
        w = Path(t)
        rpa = w / "v7" / "rpa model"
        lr = rpa / "local_run"
        K.write_json(lr / "refine4jobs/state.json", {"done": 4, "result": "C:\\Users\\owner\\v7\\rpa model\\"
                     "local_run\\refine4jobs\\chunks\\chunk_003"})
        K.write_json(lr / "round3/3b/train/trained.json", {"no_result": False, "pack": "local_run/round3/3b/train/pack",
                     "model": "C:\\Users\\owner\\v7\\rpa model\\local_run\\refine4jobs\\chunks\\chunk_003"})
        assert K.finished_runs(w) == set()                                     # no pack yet: the chunk is the model
        K.write_json(lr / "round3/3b/train/pack/pack.json", {"model_id": "m"})
        assert K.finished_runs(w) == {f"{R}/local_run/refine4jobs/"}
        # probe: plain made its pack, lite trains now in the same run folder (a new run, no result yet)
        K.write_json(lr / "refine4jobsprobe/state.json", {"done": 1})
        K.write_json(lr / "round3/probe/plain/trained.json",
                     {"no_result": False, "pack": "local_run/round3/probe/plain/pack",
                      "model": "/kaggle/working/v7/rpa model/local_run/refine4jobsprobe/chunks/chunk_003"})
        K.write_json(lr / "round3/probe/plain/pack/pack.json", {})
        assert f"{R}/local_run/refine4jobsprobe/" not in K.finished_runs(w)
        K.write_json(lr / "refine3jobs/state.json", {"result": "local_run/refine3jobs/chunks/chunk_003"})
        K.write_json(lr / "round3/3a/x/trained.json", {"pack": "local_run/round3/3b/train/pack",
                                                       "model": "local_run/refine3jobs/chunks/chunk_003"})
        assert f"{R}/local_run/refine3jobs/" not in K.finished_runs(w)        # 3a's run is never dropped


def test_run_cell_stops_the_run_at_its_hard_deadline_and_the_save_still_runs():
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "kit")
        K.cell_check(need_gpu=False)
        K.restore(K.find_kit(), None, work)
        rpa = work / "v7/rpa model"
        script = rpa / "training/local/round3_run.py"
        # a run that overruns its own estimates, with a step in its own process group (as round3_run starts them)
        script.write_text("import subprocess, sys, time\n"
                          "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], "
                          "start_new_session=True)\nprint('step started', flush=True)\ntime.sleep(120)\n")
        old = (K.MIN_START_HOURS, K.WATCH_EVERY)
        K.MIN_START_HOURS, K.WATCH_EVERY = 0, 0.2
        t0 = time.time()
        try:
            rc = K.cell_run(3 / 3600)                                          # three seconds
        finally:
            K.MIN_START_HOURS, K.WATCH_EVERY = old
        assert rc == 3 and time.time() - t0 < 60
        r = K.read_json(work / K.RUN_RC)
        assert r["killed"] is True and r["rc"] == 3
        assert K.stray_processes(rpa) == []
        assert "step started" in (work / "round3_results" / K.RUN_LOG).read_text()
        assert K.save(work)["complete"]


def test_the_weekly_quota_left_shortens_the_session():
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "kit")
        K.cell_check(need_gpu=False)
        assert 11.4 < K.session_hours_left(work) <= 11.5
        K.cell_check(need_gpu=False, quota_hours=7.5)
        assert 6.7 < K.session_hours_left(work) <= 6.75                          # 7.5 - 0.25 margin - 0.5 save
        K.restore(K.find_kit(), None, work)
        (work / "v7/rpa model/training/local/round3_run.py").write_text(
            "import json, sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(3)\n")
        assert K.cell_run(11, quota_hours=7.5) == 3
        logged = (work / "round3_results" / K.RUN_LOG).read_text()
        args = json.loads([ln for ln in logged.splitlines() if ln.startswith("[")][-1])
        assert 6.7 < float(args[args.index("--hours") + 1]) <= 6.75
        assert K.cell_run(11, quota_hours=1.0) is None                         # too little left: not started


def test_run_cell_calls_round3_run_with_root_hours_dtype_and_never_raises():
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "kit")
        assert K.cell_run(11) is None                                           # not restored yet
        K.cell_check(need_gpu=False)
        K.restore(K.find_kit(), None, work)
        script = work / "v7/rpa model/training/local/round3_run.py"
        script.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(3)\n")
        rc = K.cell_run(11, "--until 3b")
        assert rc == 3 and K.read_json(work / K.RUN_RC)["rc"] == 3
        logged = (work / "round3_results" / K.RUN_LOG).read_text()
        args = json.loads([ln for ln in logged.splitlines() if ln.startswith("[")][-1])
        assert args[:2] == ["--root", str(work / "v7")] and args[args.index("--dtype") + 1] == "float32"
        assert 10.9 < float(args[args.index("--hours") + 1]) <= 11 and args[-2:] == ["--until", "3b"]
        os.environ["OOA_KAGGLE_SESSION_HOURS"] = "0.6"
        try:
            assert K.cell_run(11) is None                                       # no time left: not started
        finally:
            del os.environ["OOA_KAGGLE_SESSION_HOURS"]


def test_unpack_puts_a_kaggle_state_back_on_the_pc():
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "kit")
        K.restore(K.find_kit(), None, work)
        rpa = work / "v7/rpa model"
        a = _stamp(rpa, "3a", "start")
        _stamp(rpa, "audit", a, "pass")
        _w(work / "round3_results/kaggle_run_log.txt", "log", time.time())
        K.save(work)
        assert K.main(["unpack", "--work", str(work / K.WORK), "--kit", str(kit)]) == 0
        assert K.stages_status(kit / "rpa model")["audit"]["lever"] == "pass"
        assert (kit.parent / "round3_results" / "kaggle_run_log.txt").exists()


def test_stage_chain_is_read_as_the_pc_kit_reads_it():
    with tempfile.TemporaryDirectory() as t:
        a = _stamp(t, "3a", "start")
        _stamp(t, "audit", "another-3a")                                       # a stamp of an earlier 3a
        st = K.stages_status(t)
        assert st["3a"] and st["audit"] is None and st["probe"] is None
        _stamp(t, "audit", a)
        assert K.stages_status(t)["audit"]
        # probes is a side branch (as round3_run's STAMP_AFTER): probe's stamp names audit's, done or not probes
        p = _stamp(t, "probe", "id-audit")
        assert K.stages_status(t)["probe"] and K.stages_status(t)["probes"] is None
        _stamp(t, "probes", "id-audit")
        _stamp(t, "3b", p)
        st = K.stages_status(t)
        assert st["probes"] and st["probe"] and st["3b"]
        import round3_run as RR
        assert tuple(RR.STAGES) == K.STAGES and RR.STAMP_AFTER == K.STAMP_AFTER


# ---------------------------------------------------------------------------------------------- notebook, kit, text
def test_notebook_is_nbformat4_and_calls_only_what_exists():
    nb = json.loads((LAUNCH / "round3_kaggle.ipynb").read_text(encoding="utf-8"))
    assert nb == json.loads(json.dumps(M.notebook())), "round3_kaggle.ipynb is stale: run make_round3_kaggle.py"
    assert nb["nbformat"] == 4 and isinstance(nb["nbformat_minor"], int)
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
    kinds = [c["cell_type"] for c in nb["cells"]]
    assert kinds == ["markdown", "code", "code", "code", "code"]
    for c in nb["cells"]:
        assert isinstance(c["source"], list) and all(isinstance(s, str) for s in c["source"])
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None and isinstance(c["metadata"], dict)
            src = "".join(c["source"])
            compile(src, "cell", "exec")
            for name in re.findall(r"\bK\.(\w+)", src):
                assert hasattr(K, name), name
            assert not re.search(r"^\s*[!%]", src, re.M), "no shell / magic lines"
    try:
        import nbformat
    except ImportError:
        nbformat = None
    if nbformat:
        nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))


def test_run_flags_are_accepted_by_round3_run():
    cmd = K.run_command("/kaggle/working", 10.5, "float32", "--until 3b --workers 3", "/kaggle/input/kit/wheels")
    assert cmd[1].endswith("v7/rpa model/training/local/round3_run.py")
    if not (HERE / "round3_run.py").exists():
        return
    import round3_run as RR
    a = RR.build_parser().parse_args(cmd[2:])
    assert a.root == "/kaggle/working/v7" and a.hours == 10.5 and a.dtype == "float32" and a.until == "3b"
    assert a.wheels == "/kaggle/input/kit/wheels"
    # the same layout on both sides: results and backup beside the v7 folder, the owner's requests beside it too
    src = (HERE / "round3_run.py").read_text(encoding="utf-8")
    for name in (K.RESULTS, K.BACKUP, K.MINE):
        assert f'"{name}"' in src, name


def test_ps1_calls_the_packer_with_flags_it_has():
    ps1 = (LAUNCH / "PACK_FOR_KAGGLE.ps1").read_text(encoding="utf-8")
    flags = set(re.findall(r'"(--[a-z-]+)"', ps1))
    assert flags == {"--kit", "--code", "--out", "--zip", "--no-wheels", "--full-sft", "--dry-run"}
    parser_flags = set(re.findall(r'add_argument\("(--[a-z-]+)"', (HERE / "pack_for_kaggle.py").read_text()))
    assert flags <= parser_flags
    assert "rpa model\\training\\local\\pack_for_kaggle.py" in ps1
    assert "round3_kaggle.ipynb" in ps1


def test_round3_kit_zip_carries_the_kaggle_files():
    import build_kit as B
    name, docs = B.KITS["round3"]
    assert {"PACK_FOR_KAGGLE.ps1", "READ_ME_KAGGLE.txt", "round3_kaggle.ipynb", "RUN_ROUND3.ps1"} <= set(docs)
    for f in ("training/local/kaggle_round3.py", "training/local/pack_for_kaggle.py", "training/local/round3_run.py"):
        assert f in B.NEEDS["round3"], f
    with tempfile.TemporaryDirectory() as t:
        assert B.main([t, "--round", "round3"]) == 0
        with zipfile.ZipFile(Path(t) / "round3_kit.zip") as z:
            names = set(z.namelist())
            nb = z.read("round3_kit/round3_kaggle.ipynb")
        assert b"\r\n" not in nb and json.loads(nb)["nbformat"] == 4
        assert "round3_kit/rpa model/training/local/kaggle_round3.py" in names
        assert "round3_kit/rpa model/training/local/pack_for_kaggle.py" in names


def test_no_personal_names_or_private_ids_in_the_new_files():
    new = [HERE / "kaggle_round3.py", HERE / "pack_for_kaggle.py", LAUNCH / "make_round3_kaggle.py",
           LAUNCH / "round3_kaggle.ipynb", LAUNCH / "PACK_FOR_KAGGLE.ps1", LAUNCH / "READ_ME_KAGGLE.txt",
           Path(__file__)]
    for p in new:
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text), p
        assert not re.search(r"github\.com/|drive\.google|/d/[\w-]{25,}|kaggle\.com/\w", text), p
        for m in re.finditer(r"Users(?:\\\\|\\|/)(\w+)", text):
            assert m.group(1).lower() in ("owner", "testuser", "testuser2"), (p, m.group(0))
        assert "testuser" not in text or p == Path(__file__), p
        assert not re.search(r"claude|anthropic|gpt-4|llama|gemini", text, re.I) or p == Path(__file__), p


def test_code_update_lays_new_code_over_an_old_kit_and_the_notebook_loads_its_helper():
    """The big kit is uploaded once; new code comes as a small second dataset (pack_for_kaggle --code-only). Cell 1
    loads kaggle_round3.py from it, and restore lays its code over the kit and the saved state."""
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "datasets" / "owner" / "ooa-model" / "kaggle_upload")
        z = Path(t) / "ooa_code.zip"
        cm = P.code_only(z)
        assert z.stat().st_size < 5e6 and len(cm["files"]) > 100 and " " not in cm["helper"]
        assert all(r.startswith(R + "/") for r in cm["files"])
        assert all(not r.endswith((".pt", ".pkl")) for r in cm["files"])
        with zipfile.ZipFile(z) as zf:                       # Kaggle extracts an uploaded zip into a folder
            zf.extractall(inp / "datasets" / "owner" / "ooa-code")
        code = K.find_code()
        assert code is not None and code.id == cm["kit_id"] and K.find_kit().id == man["kit_id"]
        # the notebook's cell 1 picks the code update's helper
        src = "".join(M.notebook()["cells"][1]["source"])
        ns = {}
        exec(src.split("_d = _helper_dir(")[0].replace("import importlib, json, os, sys, zipfile",
                                                       "import importlib, json, os, sys, zipfile"), ns)
        d = ns["_helper_dir"]("ooa_code.json")
        assert d and Path(d, "kaggle_round3.py").read_bytes() == (HERE / "kaggle_round3.py").read_bytes()
        assert ns["_helper_dir"]("kaggle_kit.json")
        # restore: the kit, then the code over it
        K.restore(K.find_kit(), None, work)
        train = work / R / "training/local/train_pc.py"
        assert train.read_bytes() != (HERE / "train_pc.py").read_bytes()          # the kit's (fake) old code
        n = K.apply_code(code, work)
        assert n == len(cm["files"]) and train.read_bytes() == (HERE / "train_pc.py").read_bytes()
        assert (work / R / "serving/self_check.py").is_file()
        assert K.read_json(work / K.CODE_APPLIED)["code_id"] == cm["kit_id"]
        assert K.apply_code(code, work) == n                                       # again: the same


# ---------------------------------------------------------------------------------------------- two GPUs
def test_cell_check_counts_the_gpus_that_work_and_the_run_gets_them():
    ok = lambda k: None                                                         # noqa: E731
    assert K.gpus_to_use(2, ok) == (2, "the run uses both: training and scoring")
    assert K.gpus_to_use(4, ok)[0] == 2                                          # at most two
    n, msg = K.gpus_to_use(2, lambda k: "RuntimeError: no kernel image" if k == 1 else None)
    assert n == 1 and "GPU 1 does not run" in msg and "no kernel" in msg
    assert K.gpus_to_use(1, ok)[0] == 1 and "T4 x2" in K.gpus_to_use(1, ok)[1]
    assert K.gpus_to_use(0, ok)[0] == 1
    with tempfile.TemporaryDirectory() as t:
        kit, out, man = _upload(t)
        inp, work = _env(t)
        shutil.copytree(out, inp / "kit")
        old = (K.gpu_info, K.gpu_works)
        tried = []
        K.gpu_info = lambda: ("Tesla T4", (7, 5), 2)
        K.gpu_works = lambda device="cuda": tried.append(device)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                info = K.cell_check()
        finally:
            K.gpu_info, K.gpu_works = old
        assert info["gpus"] == 2 and info["dtype"] == "float32" and tried == ["cuda", "cuda:1"]
        assert "2 GPU(s); the run uses both" in buf.getvalue()
        assert K.read_json(work / K.CHECK)["gpus"] == 2
        K.restore(K.find_kit(), None, work)
        script = work / "v7/rpa model/training/local/round3_run.py"
        # a round3_run.py with --gpus gets cell 1's count; an older one (no --gpus) gets no such flag
        for has, want in ((True, ["--gpus", "2"]), (False, None)):
            script.write_text("import json, sys\n" + ("# '--gpus'\nGPUS = \"--gpus\"\n" if has else "") +
                              "print(json.dumps(sys.argv[1:]))\nsys.exit(3)\n")
            assert K.cell_run(11, "--until 3b") == 3
            logged = (work / "round3_results" / K.RUN_LOG).read_text()
            args = json.loads([ln for ln in logged.splitlines() if ln.startswith("[")][-1])
            assert ("--gpus" in args) == has and args[-2:] == ["--until", "3b"]
            if want:
                assert args[args.index("--gpus"):args.index("--gpus") + 2] == want


def test_run_command_gpus_flag_is_accepted_by_round3_run():
    cmd = K.run_command("/kaggle/working", 10.5, "float32", "", None, 2)
    assert cmd[-2:] == ["--gpus", "2"] and "--gpus" not in K.run_command("/kaggle/working", 10.5, "float32")
    if not (HERE / "round3_run.py").exists():
        return
    import round3_run as RR
    assert RR.build_parser().parse_args(cmd[2:]).gpus == 2
    assert K.takes_gpus(HERE / "round3_run.py") and not K.takes_gpus(HERE / "no_such_file.py")


def test_the_hard_stop_ends_the_gpus_training_processes_and_scoring_workers():
    """A launcher whose ranks run in sessions of their own, in "rpa model/nanochat" (torch.distributed.run), and a
    scoring worker in "rpa model": once the run's group is ended, stray_processes finds them and kill_strays ends
    them."""
    if not Path("/proc").is_dir():
        return
    import subprocess
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t) / "v7" / "rpa model"
        (rpa / "nanochat").mkdir(parents=True)
        rank = ("import subprocess, sys, time\n"
                "for _ in range(2):\n"
                "    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], cwd='nanochat', "
                "start_new_session=True)\n"
                "time.sleep(120)\n")
        launcher = subprocess.Popen([sys.executable, "-c", rank], cwd=str(rpa), start_new_session=True)
        worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], cwd=str(rpa))
        found = []
        for _ in range(100):
            found = K.stray_processes(rpa)
            if len(found) >= 4:
                break
            time.sleep(0.1)
        assert launcher.pid in found and worker.pid in found and len(found) >= 4, found
        os.killpg(launcher.pid, 9)                                             # the run's group ended hard
        launcher.wait()
        left = K.kill_strays(rpa)
        worker.wait(10)
        assert left == [] and K.stray_processes(rpa) == []


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)):
        try:
            fn()
            print("ok  ", name)
        except Exception as e:                       # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print("FAIL", name, e)
    print(f"{'all passed' if not fails else str(fails) + ' failed'}")
    sys.exit(1 if fails else 0)
