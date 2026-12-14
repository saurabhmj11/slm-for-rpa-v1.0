"""Round 3 (long requests answered job by job): the split task's rows, their counts in both renderers, the 3jobs
recipe, the split flag a 3jobs model carries into the pack it is scored and installed with (and no other model does),
the data step's stamps and the kit.
Run: python -m pytest training/local/test_round3.py   or   python training/local/test_round3.py (no torch needed)."""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA = TRAINING.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(HERE / "launch"))
import ooa_format as F           # noqa: E402
import render_dataflow as RD     # noqa: E402
import render_dataset as R       # noqa: E402
import sft_setup as T            # noqa: E402
import train_pc as P             # noqa: E402
import eval_pc as E              # noqa: E402
import make_round3_data as M     # noqa: E402
import build_kit as K            # noqa: E402

CATALOG = RPA / "data" / "catalog" / "catalog.jsonl"
FLOW = {"steps": [{"id": "s1", "action": "ooa.file/list", "args": {"folder": "C:\\in"}, "out": {"files": "files"}},
                  {"id": "s2", "action": "core/log", "args": {"message": "listed"}}]}
SPLIT = {"kind": "split", "request": "Read the sales CSV, and email the totals to Ravi",
         "jobs": ["Read the sales CSV", "email the totals to Ravi"], "source": "test"}


def cat():
    entries = [json.loads(l) for l in CATALOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {e["id"]: e for e in entries}, entries


# ---------------------------------------------------------------------------------------------- render_chat
def test_split_record_renders_the_split_task_alone():
    c, entries = cat()
    import retrieval
    row = F.render_chat(SPLIT, c, retrieval.ActionIndex(entries), variables_rate=1.0, gold_dropout=1.0)
    user, answer = row["messages"][0]["content"], row["messages"][1]["content"]
    assert user == F.jobs_user(SPLIT["request"]) and F.CONTEXT_HEADER not in user and "Variables:" not in user
    assert answer == "Jobs:\n1. Read the sales CSV\n2. email the totals to Ravi"
    assert F.parse_jobs(answer) == SPLIT["jobs"]                       # what the server reads back
    one = F.render_chat(dict(SPLIT, jobs=[SPLIT["request"]]), c, None)
    assert one["messages"][1]["content"] == F.JOBS_ONE and F.parse_jobs(F.JOBS_ONE) == []
    assert F.render_chat(dict(SPLIT, jobs=[]), c, None)["messages"][1]["content"] == F.JOBS_ONE


def test_split_record_that_the_server_would_refuse_is_unusable():
    c, _ = cat()
    assert F.render_chat(dict(SPLIT, jobs=["a b", "c d", "e f", "g h", "i j"]), c, None) is None   # over MAX_SPLIT_JOBS
    assert F.render_chat(dict(SPLIT, jobs=["a b", " "]), c, None) is None
    assert F.render_chat(dict(SPLIT, jobs="a, b"), c, None) is None
    assert F.render_chat(dict(SPLIT, request=" "), c, None) is None


def test_split_record_takes_no_random_draws():
    """Its rows never shift the random stream of the rows rendered after it."""
    import random
    c, _ = cat()
    rng = random.Random(5)
    F.render_chat(SPLIT, c, None, rng)
    assert rng.random() == random.Random(5).random()


# ---------------------------------------------------------------------------------------------- the renderers
def _sft(d):
    """A rendered-data folder as render_dataflow needs it: catalog, an empty examples index, render settings."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "catalog.jsonl").write_text(CATALOG.read_text(encoding="utf-8"), encoding="utf-8")
    (d / "examples.jsonl").write_text("", encoding="utf-8")
    settings = {"answer_format": F.ANSWER_COMPACT, "gold_dropout": 0.0, "dropout_frac": [0.2, 0.45],
                "context_version": F.CONTEXT_V2, "k": F.DEFAULT_K, "variables_rate": 0.3, "max_chars": 6500,
                "max_tokens": 2020, "seed": 7}
    (d / "render_report.json").write_text(json.dumps({"settings": settings}), encoding="utf-8")


def test_render_dataflow_counts_split_rows_and_never_indexes_them():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        _sft(t / "sft")
        recs = t / "recs.jsonl"
        recs.write_text("\n".join(json.dumps(r) for r in [
            SPLIT, dict(SPLIT, request="Make a folder report", jobs=["Make a folder report"]),
            {"kind": "flow", "request": "List the files in C:\\in and log it", "flow": FLOW,
             "variables": [{"name": "report", "type": "String", "direction": "output"}]}]), encoding="utf-8")
        out = t / "out"
        RD.main([str(recs), str(t / "sft"), str(out), "--name", "part.jsonl"])
        rows = [json.loads(l) for l in (out / "part.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 3
        assert rows[0]["messages"][0]["content"].endswith(F.JOBS_HEADER)
        assert "Variables: report (String)" in rows[2]["messages"][0]["content"]   # a job row's earlier variables
        index = [json.loads(l) for l in (out / "examples_dataflow.jsonl").read_text(encoding="utf-8").splitlines() if l]
        assert len(index) == 1                                          # only the flow record joins the example index


def test_render_dataset_counts_split_in_the_totals_and_keeps_it_out_of_val_kinds():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "src").mkdir()
        extra = t / "split_train.jsonl"
        extra.write_text(json.dumps(SPLIT) + "\n", encoding="utf-8")
        rep = R.render(t / "src", t / "out", CATALOG, extra=[str(extra)], guard=None, log=lambda *a: None)
        assert rep["totals"]["split"] == 1 and rep["files"]["split_train.jsonl"]["split"] == 1
        assert rep["totals"]["think"] == 0
        row = json.loads((t / "out" / "split_train.jsonl").read_text(encoding="utf-8"))
        assert row["messages"][1]["content"].startswith(F.JOBS_HEAD)
        assert R.item_stratum({"type": "record", "record": SPLIT}, True, 6500) is None


# ---------------------------------------------------------------------------------------------- the recipe
def test_3jobs_recipe_shares_and_a_real_replay_of_the_base_mix():
    assert abs(sum(T.REFINE3_SHARES.values()) + T.REFINE3_REPLAY - 1.0) < 1e-9
    assert T.REFINE3_SHARES["jobs_train.jsonl"] == 0.25 and T.REFINE3_SHARES["split_train.jsonl"] == 0.08
    assert sum(T.REFINE3_BASE.values()) >= 0.35            # the short-request files of the base SFT, named one by one
    assert all(n in T.WANT for n in T.REFINE3_BASE)
    assert T.RECIPE_NEEDS["3jobs"] == ("jobs_train.jsonl", "split_train.jsonl") and "3jobs" in T.SPLIT_RECIPES
    stats = {"jobs_train.jsonl": (12000, 1100), "split_train.jsonl": (12000, 200), "synth_train.jsonl": (30000, 700),
             "v5_train.jsonl": (50000, 900), "dataflow_big_train.jsonl": (149400, 1960),
             "compose_train.jsonl": (60000, 2600), "other_train.jsonl": (5000, 800)}
    b = T.budget(P.RECIPES["3jobs"]["steps"], P.TOKENS_PER_STEP)
    v = T.plan_topup(stats, b, T.REFINE3_SHARES, T.REFINE3_REPLAY, max_views=T.REFINE2B_MAX_VIEWS)
    tok = {n: v[n] * stats[n][0] * stats[n][1] for n in v}
    total = sum(tok.values())
    assert v["split_train.jsonl"] <= T.FILE_MAX_VIEWS["split_train.jsonl"] + 1e-9
    assert all(v[n] <= T.REFINE2B_MAX_VIEWS + 1e-9 for n in v if n != "split_train.jsonl")
    assert tok["jobs_train.jsonl"] / total > 0.15 and tok["split_train.jsonl"] / total > 0.04
    # the 1.5 lakh data-flow rows no longer eat the replay: the base files get more tokens than they do
    assert tok["synth_train.jsonl"] + tok["v5_train.jsonl"] > tok["dataflow_big_train.jsonl"]
    with tempfile.TemporaryDirectory() as d:
        for n in ("jobs_train.jsonl", "v5_train.jsonl"):
            Path(d, n).write_text('{"messages": []}\n' * 20, encoding="utf-8")
        _v, st, _b, lines = T.plan_for_local(d, "refine", 40, 32768, recipe="3jobs")
        assert T.recipe_missing(st, "3jobs") == ["split_train.jsonl"]
        assert any(l.startswith("! recipe 3jobs") for l in lines)


def test_3jobs_validation_reads_the_held_out_job_and_split_rows_only_when_asked():
    block = T.tasks_block("/d", {"jobs_train.jsonl": 1.0})
    for v in T.VAL_JOBS_FILES:
        assert f"'/d/{v}'" in block
    assert block.count("OOA_VAL_JOBS") == len(T.VAL_JOBS_FILES)
    compile(block, "tasks_block", "exec")


def test_3jobs_run_shape_and_split_mark():
    r = P.RECIPES["3jobs"]
    assert r["steps"] == 2000 and r["chunks"] == 4 and r["keep_best"] and r["lr"] <= P.RECIPES["rft"]["lr"]
    assert P.mark_split_task({}, "3jobs")["ooa_local"] == {"recipe": "3jobs", "split_task": True}
    assert P.mark_split_task({}, "2e2")["ooa_local"] == {"recipe": "2e2"}
    assert P.mark_split_task({"ooa_local": {"mode": "refine"}}, None)["ooa_local"] == {"mode": "refine"}
    assert P.RECIPE_DATA["3jobs"] == "make_round3_data.py"


# ---------------------------------------------------------------------------------------------- the split flag
def _install_case(t, meta):
    rpa, new, data = t / "rpa", t / "new", t / "data"
    for d in (rpa / "nanochat_base/chatsft_checkpoints/d8", rpa / "sft", new, data):
        d.mkdir(parents=True, exist_ok=True)
    (new / "model_000003.pt").write_bytes(b"new")
    (new / "meta_000003.json").write_text(json.dumps(meta), encoding="utf-8")
    for f in ("catalog.jsonl", "examples.jsonl"):
        (data / f).write_text("x\n", encoding="utf-8")
    (data / "render_report.json").write_text(json.dumps({"settings": {"context_version": "ctx-v2"},
                                                         "totals": {"split": 0}}), encoding="utf-8")
    (rpa / "sft/render_report.json").write_text('{"settings": {"old": true}}', encoding="utf-8")
    return rpa, new, data


def test_a_3jobs_model_is_installed_with_the_split_flag():
    with tempfile.TemporaryDirectory() as t:
        rpa, new, data = _install_case(Path(t), P.mark_split_task({"step": 3}, "3jobs"))
        E.install(rpa, new, 3, data, {}, "s1", log=lambda *a: None)
        rep = json.loads((rpa / "sft/render_report.json").read_text(encoding="utf-8"))
        assert rep["settings"] == {"context_version": "ctx-v2", "split": True}
        assert E.pack_splits(rpa / "sft/examples.jsonl")
        assert "split" not in json.loads((data / "render_report.json").read_text(encoding="utf-8"))["settings"]
        assert (rpa / "nanochat_base/old_model_s1/render_report.json").exists() is False   # no old model: nothing kept


def test_any_other_model_gets_the_report_as_it_was_rendered():
    with tempfile.TemporaryDirectory() as t:
        rpa, new, data = _install_case(Path(t), P.mark_split_task({"step": 3}, "2e2"))
        d8 = rpa / "nanochat_base/chatsft_checkpoints/d8"
        (d8 / "model_000001.pt").write_bytes(b"old")
        (d8 / "meta_000001.json").write_text("{}", encoding="utf-8")
        E.install(rpa, new, 3, data, {}, "s2", log=lambda *a: None)
        assert (rpa / "sft/render_report.json").read_bytes() == (data / "render_report.json").read_bytes()
        assert not E.pack_splits(rpa / "sft/examples.jsonl")
        assert json.loads((rpa / "nanochat_base/old_model_s2/render_report.json").read_text())["settings"]["old"]


def test_pack_splits_reads_settings_or_totals():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        ex = t / "examples.jsonl"
        assert not E.pack_splits(ex) and not E.pack_splits(None)
        (t / "render_report.json").write_text('{"totals": {"split": 4}}', encoding="utf-8")
        assert E.pack_splits(ex)
        (t / "render_report.json").write_text('{"settings": {"split": false}, "totals": {"split": 0}}', encoding="utf-8")
        assert not E.pack_splits(ex)
        assert E.model_splits({"ooa_local": {"split_task": True}}) and not E.model_splits({"ooa_local": {}})


def test_split_pack_for_scoring_keeps_the_data_folder_unchanged():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        _rpa, _new, data = _install_case(t, {})
        before = (data / "render_report.json").read_bytes()
        c, ex = E.split_pack(data, t / "work" / "new_pack")
        assert ex.read_bytes() == (data / "examples.jsonl").read_bytes() and c.exists()
        assert E.file_id(ex) == E.file_id(data / "examples.jsonl")          # the cache key sees the same examples
        assert E.pack_splits(ex) and (data / "render_report.json").read_bytes() == before
        E.split_pack(data, t / "work" / "new_pack")                         # again over itself: no error


# ---------------------------------------------------------------------------------------------- the data step
def test_records_stamp_throws_records_of_other_options_away():
    with tempfile.TemporaryDirectory() as t:
        w = Path(t)
        assert not M.records_stamp(w, {"n_jobs": 1})
        (w / "records").mkdir()
        (w / "rendered" / "jobs").mkdir(parents=True)
        assert M.records_stamp(w, {"n_jobs": 1}) and (w / "records").exists()
        assert not M.records_stamp(w, {"n_jobs": 2})
        assert not (w / "records").exists() and not (w / "rendered").exists()


def test_render_stamp_rerenders_only_what_changed_and_names_do_not_overlap():
    with tempfile.TemporaryDirectory() as t:
        w = Path(t)
        (w / "rendered" / "jobs" / "s000").mkdir(parents=True)
        M.render_stamp(w, {"jobs": {"r": 1}, "jobs_val": {"r": 1}})
        assert not (w / "rendered" / "jobs").exists()            # rows from before any stamp: rendered again
        for name in ("jobs", "jobs_val"):
            (w / "rendered" / name / "s000").mkdir(parents=True)
            (w / "shards").mkdir(exist_ok=True)
            (w / "shards" / f"{name}_000.jsonl").write_text("x", encoding="utf-8")
        M.render_stamp(w, {"jobs": {"r": 2}, "jobs_val": {"r": 1}})
        assert not (w / "rendered" / "jobs").exists() and (w / "rendered" / "jobs_val").exists()
        assert (w / "shards" / "jobs_val_000.jsonl").exists() and not (w / "shards" / "jobs_000.jsonl").exists()


def test_put_in_place_caps_held_out_rows_and_counts_are_summed_per_file():
    with tempfile.TemporaryDirectory() as t:
        w, sft = Path(t) / "w", Path(t) / "sft"
        sft.mkdir()
        for name, n in (("split_val", M.VAL_MAX + 50), ("split", 7)):
            d = w / "rendered" / name / "s000"
            d.mkdir(parents=True)
            (d / "part.jsonl").write_text("".join(f'{{"i": {i}}}\n' for i in range(n)), encoding="utf-8")
            (w / f"shards_{name}.txt").write_text("1", encoding="utf-8")
        assert M.put_in_place(w, sft, "split_val") == M.VAL_MAX and M.put_in_place(w, sft, "split") == 7
        assert (sft / "val_split.jsonl").exists() and (sft / "split_train.jsonl").exists()
        (w / "shards").mkdir()
        (w / "shards" / "render_split_000.log").write_text('x\n{"written": 7, "split": 7} 1s -> f\n', encoding="utf-8")
        (w / "shards" / "render_split_val_000.log").write_text('{"written": 9} 1s -> f\n', encoding="utf-8")
        assert M.render_counts(w, "split") == {"written": 7, "split": 7}


def _row(request, answer, extra=""):
    return json.dumps({"messages": [{"role": "user", "content": request + extra},
                                    {"role": "assistant", "content": answer}]}) + "\n"


def test_held_out_job_rows_never_repeat_a_training_request():
    """Keep-best picks the chunk on val_jobs: a row whose request (or whole row) is a training row must not be there."""
    with tempfile.TemporaryDirectory() as t:
        w, sft = Path(t) / "w", Path(t) / "sft"
        sft.mkdir()
        rows = {"jobs": [_row("Open the OT Tracker workbook", "A", "\n### Context\nx"), _row("Read the balances", "B")],
                "jobs_val": [_row("Open the OT Tracker workbook", "other answer", "\n### Context\ny"),
                             _row("Read the balances", "B"), _row("Find the request emails", "C")]}
        for name, lines in rows.items():
            d = w / "rendered" / name / "s000"
            d.mkdir(parents=True)
            (d / "part.jsonl").write_text("".join(lines), encoding="utf-8")
            (w / f"shards_{name}.txt").write_text("1", encoding="utf-8")
        assert M.put_in_place(w, sft, "jobs") == 2 and M.put_in_place(w, sft, "jobs_val") == 1
        kept = [json.loads(l) for l in (sft / "val_jobs.jsonl").read_text(encoding="utf-8").splitlines()]
        assert kept[0]["messages"][0]["content"] == "Find the request emails"
        assert (sft / "jobs_train.jsonl").read_text(encoding="utf-8") == "".join(rows["jobs"])   # training untouched


def test_jobs_data_command_passes_the_held_out_records_when_there():
    cmd = M.jobs_data_cmd("r.jsonl", "out", "cat.jsonl", 10, 20, 3)
    assert cmd[1].endswith("make_jobs_data.py") and cmd[-2:] == ["--seed", "3"] and "--val-records" not in cmd
    assert M.jobs_data_cmd("r", "o", "c", 1, 1, 3, "val.jsonl")[-2:] == ["--val-records", "val.jsonl"]


# ---------------------------------------------------------------------------------------------- the kit
def test_round3_kit_lists_its_script_and_modules():
    name, docs = K.KITS["round3"]
    assert name == "round3_kit" and all((HERE / "launch" / d).exists() for d in docs)
    assert "training/local/make_round3_data.py" in K.NEEDS["round3"] and "training/make_jobs_data.py" in K.NEEDS["round3"]
    ps = (HERE / "launch" / "RUN_ROUND3.ps1").read_text(encoding="utf-8")
    assert '"--recipe", "3jobs"' in ps and '$env:OOA_SPLIT = "1"' in ps and "score_split.py" in ps
    assert "--margin" in ps and "--install" in ps and "round3_results" in ps
    # a PC without a GPU: -CpuOnly skips every nvidia-smi call and lets train_pc use the CPU; SETUP_PC makes the .venv
    assert "[switch]$CpuOnly" in ps and '$TrainArgs += "--allow-cpu"' in ps
    assert "if (-not $script:HasGpu) {" in ps and "} elseif (-not $FullSpeed) {" in ps     # safe mode: GPU only
    assert "if (Get-Command nvidia-smi -ErrorAction SilentlyContinue)" in ps and "-and $script:HasGpu" in ps
    setup = (HERE / "launch" / "SETUP_PC.ps1").read_text(encoding="utf-8")
    assert "download.pytorch.org/whl/cpu" in setup and "-m venv" in setup and "SETUP_PC.ps1" in K.KITS["round3"][1]



def test_refresh_renders_earlier_rounds_again_in_the_base_layout_once():
    """Step 4: an earlier round's file (rendered ctx-v1 by the old render_dataflow) is rendered again from its records
    in the base render's layout, the old file is kept aside, and a second run renders nothing."""
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t) / "rpa x"
        sft = rpa / "train_data" / "sft_render"
        _sft(sft)
        rec = rpa / "train_data" / "compose" / "records.jsonl"
        rec.parent.mkdir(parents=True)
        rec.write_text("\n".join(json.dumps({"kind": "flow", "request": f"List the files in C:\\in number {i}",
                                             "flow": FLOW, "source": "test"}) for i in range(3)), encoding="utf-8")
        (sft / "compose_train.jsonl").write_text('{"old": 1}\n', encoding="utf-8")
        work = rpa / "train_data" / "round3"
        work.mkdir(parents=True)
        empty = work / "no_new_examples.jsonl"
        empty.write_text("", encoding="utf-8")
        common = {"settings": "s", "catalog": "c", "examples": "e"}
        assert M.refresh_plan(rpa, sft, "ctx-v1") == [] and M.refresh_plan(rpa, sft, None) == []
        assert [n for n, _r in M.refresh_plan(rpa, sft, F.CONTEXT_V2)] == ["compose_train.jsonl"]
        out = M.refresh(rpa, sft, work, F.CONTEXT_V2, common, sft / "examples.jsonl", empty, 1)
        assert out == {"compose_train.jsonl": 3}
        assert (sft / M.BACKUP / "compose_train.jsonl").read_text(encoding="utf-8") == '{"old": 1}\n'
        rows = [json.loads(l) for l in (sft / "compose_train.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 3 and all(F.CONTEXT_HEADER in r["messages"][0]["content"] for r in rows)
        real = M.MB.run_parallel
        M.MB.run_parallel = lambda *a, **k: (_ for _ in ()).throw(AssertionError("rendered again"))
        try:
            assert M.refresh(rpa, sft, work, F.CONTEXT_V2, common, sft / "examples.jsonl", empty, 1) == out
        finally:
            M.MB.run_parallel = real
        assert M.sample_evenly(list(range(10)), 4) == [0, 2, 5, 7] and M.sample_evenly([1, 2], 5) == [1, 2]
        # an earlier kit's data step puts its old ctx-v1 rows back: the next run writes the file again, no render
        (sft / "compose_train.jsonl").write_text('{"old": 1}\n', encoding="utf-8")
        M.MB.run_parallel = lambda *a, **k: (_ for _ in ()).throw(AssertionError("rendered again"))
        try:
            assert M.refresh(rpa, sft, work, F.CONTEXT_V2, common, sft / "examples.jsonl", empty, 1) == out
        finally:
            M.MB.run_parallel = real
        again = [json.loads(l) for l in (sft / "compose_train.jsonl").read_text(encoding="utf-8").splitlines()]
        assert again == rows
        assert (sft / M.BACKUP / "compose_train.jsonl").read_text(encoding="utf-8") == '{"old": 1}\n'


def test_render_counts_weight_the_average_and_keep_the_maximum():
    with tempfile.TemporaryDirectory() as t:
        w = Path(t)
        (w / "shards").mkdir()
        for i, (n, avg, mx) in enumerate([(3000, 900, 4000), (1000, 500, 6000)]):
            (w / "shards" / f"render_jobs_{i:03d}.log").write_text(
                f'x\n{{"written": {n}, "part": 0, "max_chars": {mx}, "avg_chars": {avg}}} 3s -> out\n', encoding="utf-8")
        c = M.render_counts(w, "jobs")
        assert c["written"] == 4000 and c["max_chars"] == 6000 and c["avg_chars"] == 800, c


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print("ok", n)
    print(f"{len(tests)} passed")
