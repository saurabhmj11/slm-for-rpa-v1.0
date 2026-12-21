"""round3_suite.py fixes checked against the real results of the user's PC (test_fixtures/round3_pc_suite: stage
3a's eval scores of the installed 2e2 model and the 3jobs model, the 3jobs run state, the installed render report):
  - actions/needed counts real actions only (core/ ids on neither side): the 3jobs model is 1.11, not 1.60
  - the step set: only the step path's own answers count, early stops are written (step_early_stop_rate)
  - packs carry the model's real step (the 3jobs run's file says 500, it is installed as 20000), install keeps it,
    DPO counts on from its start model
  - best reads every stage's suite numbers beside its pack (3d: round3/3d/pack + round3/3d/suite)
  - answers are judged with the catalog of the pack that wrote the samples
No torch needed. Run: python training/local/test_round3_suite.py   (or python -m pytest)"""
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
import round3_suite as S         # noqa: E402
import round3_gate as G          # noqa: E402
import dpo_pc as D               # noqa: E402

FIX = HERE / "test_fixtures" / "round3_pc_suite"


def _fake_model(d, step, meta=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"model_{step:06d}.pt").write_bytes(b"weights")
    (d / f"meta_{step:06d}.json").write_text(json.dumps(meta or {}), encoding="utf-8")
    return d


def _rpa(t):
    rpa = t / "rpa"
    (rpa / "nanochat_base" / "tokenizer").mkdir(parents=True)
    (rpa / "nanochat_base" / "tokenizer" / "tokenizer.pkl").write_bytes(b"tok")
    sft = rpa / "train_data" / "sft_render"
    sft.mkdir(parents=True)
    for f in ("catalog.jsonl", "examples.jsonl"):
        (sft / f).write_text("{}\n", encoding="utf-8")
    (sft / "render_report.json").write_text((FIX / "installed_render_report.json").read_text(encoding="utf-8"),
                                            encoding="utf-8")
    return rpa


# ------------------------------------------------------------------------------------------------ finding 1
def test_actions_per_needed_counts_real_actions_on_the_real_scores():
    rows = S.suite_rows(RPA, None)[0]
    new = S.numbers_of(S.with_needed(json.loads((FIX / "new_model.json").read_text(encoding="utf-8")), rows))
    old = S.numbers_of(S.with_needed(json.loads((FIX / "installed_model.json").read_text(encoding="utf-8")), rows))
    # the PC's numbers (eval_round3): 3jobs 115 of 289 (composed 19), 2e2 103 (composed 21)
    assert (new["s289"], new["composed_split"], old["s289"], old["composed_split"]) == (115, 19, 103, 21)
    assert abs(new["actions_per_needed"] - 1.111) < 0.002, new          # was 1.604 with core/log etc. counted
    assert abs(old["actions_per_needed"] - 1.209) < 0.002, old
    assert new["actions_per_needed"] <= G.KEEP_APN < old["actions_per_needed"]


def test_actions_per_needed_ignores_core_ids_on_both_sides():
    res = {"composed:0": {"set": "composed", "verified": True, "right": True, "stops": ["end"],
                          "actions": ["ooa.csv/read", "core/loop", "core/if", "core/log", "core/set", "ooa.email/send"]}}
    rows = [("composed:0", "composed", {"must": ["ooa.csv/read", "core/loop", "ooa.email/send"]})]
    n = S.numbers_of(S.with_needed(res, rows))
    assert res["composed:0"]["needed"] == 2 and n["actions_per_needed"] == 1.0


# ------------------------------------------------------------------------------------------------ finding 2
def test_step_numbers_count_only_the_step_path_and_early_stops():
    comp = [(f"composed:{i}", "composed", {"prompt": f"request {i}"}) for i in range(10)]
    res = {f"composed:{i}": {"set": "composed", "right": i < 4, "verified": i < 6, "stops": ["end"]} for i in range(10)}
    res["composed:9"]["stops"] = ["loop: x"]
    log = [{"request": "request 0", "ok": False, "ended": "failed"},          # an earlier try, run again: last counts
           {"request": "request 0", "ok": True, "ended": "stop"},
           {"request": "request 1", "ok": True, "ended": "stop"},
           {"request": "request 2", "ok": True, "ended": "max steps"},
           {"request": "request 3", "ok": False, "ended": "failed"},          # right by a fallback: not the step path
           {"request": "request 4", "ok": True, "ended": "stop"},             # verified, stopped with work left
           {"request": "request 5", "ok": False, "ended": "stop"},            # stopped before any block
           {"request": "request 6", "ok": False, "ended": "not taken"}]
    n = S.step_numbers(res, comp, log)
    assert n["composed_step"] == 3 and n["step_early_stops"] == 2 and n["step_early_stop_rate"] == 0.2
    assert n["step_fallbacks"] == 6 and n["step_loops"] == 1
    g, why = G.gate_step({"composed_step": n["composed_step"], "composed_split": 4, "composed_n": 10,
                          "step_early_stop_rate": n["step_early_stop_rate"]})
    assert g == "kill" and any("stops early" in w for w in why)


def test_the_step_set_is_scored_by_the_step_path_alone():
    seen = {}

    def fake_score_set(E, rpa, name, pack, rows, out_f, minutes, retries, threads, env):
        seen[name] = dict(env)
        with open(env["OOA_STEP_LOG"], "a", encoding="utf-8") as f:
            for rid, _l, row in rows:
                f.write(json.dumps({"request": row["prompt"], "ok": rid.endswith(":0"), "ended": "stop"}) + "\n")
        return {rid: {"set": "composed", "right": True, "verified": True, "stops": ["end"]} for rid, _l, _r in rows}, True
    saved = (S.use_pack, S.score_set, S.suite_rows)
    comp = [(f"composed:{i}", "composed", {"prompt": f"req {i}", "must": []}) for i in range(4)]
    S.use_pack = lambda rpa, pack: None
    S.score_set = fake_score_set
    S.suite_rows = lambda rpa, ev: (comp, comp, [])
    try:
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            pack = t / "pack"
            pack.mkdir()
            (pack / "pack.json").write_text(json.dumps({"step": 22000, "step_task": True}), encoding="utf-8")
            rc = S.main(["--rpa", str(RPA), "score", "--pack", str(pack), "--out", str(t / "suite"), "--only", "step"])
            nums = json.loads((t / "suite" / "numbers.json").read_text(encoding="utf-8"))
    finally:
        S.use_pack, S.score_set, S.suite_rows = saved
    env = seen["suite step"]
    assert rc == 0 and env["OOA_STEP"] == "1" and env["OOA_STEP_ONLY"] == "1" and env["OOA_SPLIT"] == "0"
    assert nums["composed_step"] == 1 and nums["step_early_stop_rate"] == 0.75        # 3 of 4 stopped, not right
    assert G.scores_of(nums)["step_early_stop_rate"] == 0.75


# ------------------------------------------------------------------------------------------------ finding 5
def test_the_3jobs_run_is_packed_and_installed_as_step_20000():
    """The PC's 3jobs run: state.json (real) says start 18000 + 2000 steps = 20000; its best folder's file is 500."""
    st = json.loads((FIX / "round3_state.json").read_text(encoding="utf-8"))
    assert st["start_step"] == 18000 and st["install_step"] == 20000
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        rpa = _rpa(t)
        run = rpa / "local_run" / "refine3jobs"
        best = _fake_model(run / "best", 500, {"step": 500, "ooa_local": {"from_step": 18000, "steps": 2000,
                                                                          "split_task": True, "recipe": "3jobs"}})
        (run / "state.json").write_text(json.dumps(dict(st, result=str(best))), encoding="utf-8")
        assert S.real_step(best, 500) == 20000
        info = S.make_pack(rpa, best, t / "pack_3jobs")
        root, d8, cat, ex = S.pack_paths(t / "pack_3jobs")
        assert info["step"] == 20000 and info["file_step"] == 500 and S.newest(d8) == 20000
        meta = json.loads((d8 / "meta_020000.json").read_text(encoding="utf-8"))
        assert meta["step"] == 20000 and meta["install_step"] == 20000
        assert S.make_pack(rpa, best, t / "pack_3jobs") == info               # the same model again: nothing to do
        # a run state of another result (the run folder reused) is not this model's
        (run / "state.json").write_text(json.dumps(dict(st, result=str(run / "chunks" / "chunk_001"))),
                                        encoding="utf-8")
        assert S.real_step(best, 500) == 500
        # 3b from the pack: train_pc counts on from 20000 (its start step); its result packs as 20000 + 2150
        run4 = rpa / "local_run" / "refine4jobs"
        b4 = _fake_model(run4 / "best", 550, {"ooa_local": {"from_step": 20000, "split_task": True}})
        (run4 / "state.json").write_text(json.dumps({"result": str(b4), "start_step": 20000, "install_step": 22150}),
                                         encoding="utf-8")
        S.make_pack(rpa, b4, t / "3b" / "pack")
        _fake_model(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8", 20000)
        assert S.main(["--rpa", str(rpa), "install", "--pack", str(t / "3b" / "pack")]) == 0
        assert S.newest(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8") == 22150   # not 20000 + 550 or 22150 x2


def test_dpo_continues_from_its_start_models_step():
    start = {"step": 22150, "install_step": 22150, "ooa_local": {"from_step": 20000, "split_task": True}}
    m = D.out_meta(start, 22150, 340, {"dpo": {"beta": 0.1}})
    assert m["step"] == m["install_step"] == 22150 + 340 and m["ooa_local"]["from_step"] == 22150
    assert m["ooa_local"]["split_task"] is True and m["dpo"] == {"beta": 0.1}
    assert D.out_step({}, 18000, 100) == 18100                                # a model named by its real step
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        rpa = _rpa(t)
        d8 = _fake_model(t / "dpo" / "out" / "chatsft_checkpoints" / "d8", m["step"], m)
        S.make_pack(rpa, d8, t / "3d" / "pack")
        _fake_model(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8", 22150)
        assert S.main(["--rpa", str(rpa), "install", "--pack", str(t / "3d" / "pack")]) == 0
        assert S.newest(rpa / "nanochat_base" / "chatsft_checkpoints" / "d8") == 22490      # never backwards


# ------------------------------------------------------------------------------------------------ finding 4
def test_best_reads_every_stages_suite_beside_its_pack():
    """The kit's folders: 3b/3c round3/<s>/train/pack + train/suite, 3b extra extra/pack + extra/suite, 3d
    round3/3d/pack + round3/3d/suite: PACK/../suite is the stage's suite in every case."""
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        specs = []
        for st, sub, lever, r in (("3b", "extra", "go", 0.5), ("3c", "train", "keep", 0.6), ("3d", "", "keep", 0.7)):
            base = t / st / sub if sub else t / st
            (base / "pack").mkdir(parents=True)
            (base / "suite").mkdir(parents=True)
            (base / "suite" / "numbers.json").write_text(json.dumps({"heldout_mean_r": r, "short_solved": 90}),
                                                         encoding="utf-8")
            (t / st / "gate.json").write_text(json.dumps({"lever": lever}), encoding="utf-8")
            specs.append(f"{st}={t / st / 'gate.json'}={base / 'pack'}")
        out = t / "best.json"
        assert S.main(["best", "--gate"] + specs + ["--out", str(out)]) == 0
        rep = json.loads(out.read_text(encoding="utf-8"))
        assert rep["pick"] == "3d" and any("0.7" in w for w in rep["why"])


# ------------------------------------------------------------------------------------------------ finding 7
def test_answers_use_the_catalog_of_the_pack_that_wrote_the_samples():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        rpa = _rpa(t)
        pack = t / "3b" / "train" / "pack"
        (pack / "sft").mkdir(parents=True)
        (pack / "sft" / "catalog.jsonl").write_text("{}\n", encoding="utf-8")
        script = t / "make_rft_data.py"
        script.write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
        saved = S.use_pack
        S.use_pack = lambda rpa_, pack_: None
        try:
            assert S.run_main(rpa, str(pack), str(script), []) == 0
        finally:
            S.use_pack = saved
        samples = rpa / "train_data" / "rft" / "samples.jsonl"
        assert S.answers_catalog(rpa, samples) == str(pack / "sft" / "catalog.jsonl")
        assert S.answers_catalog(rpa, samples, catalog="x.jsonl") == "x.jsonl"
        other = t / "other"
        assert S.answers_catalog(rpa, samples, pack=other) == str(other / "sft" / "catalog.jsonl")
        os.remove(rpa / "train_data" / "rft" / S.SAMPLES_PACK)
        assert S.answers_catalog(rpa, samples) == str(rpa / "train_data" / "sft_render" / "catalog.jsonl")



# ------------------------------------------------------------------------------------------- round 4: stamp, CPU run
def _with_env(env, fn):
    old = {k: os.environ.get(k) for k in env}
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        return fn()
    finally:
        S.restore_env(old)


def test_suite_stamp_holds_answer_switches_and_code_but_not_gate_switches():
    with tempfile.TemporaryDirectory() as t:
        pack = Path(t) / "pack"
        _fake_model(pack / "nanochat_base" / "chatsft_checkpoints" / "d8", 100)
        clean = {k: None for k in os.environ if k.startswith("OOA_") and "/" not in os.environ[k]}
        base = _with_env(clean, lambda: S.suite_key(RPA, str(pack), "ev", None))
        assert base[:5] == S.pack_key(str(pack)) + ["ev", "-"]
        assert any(x.startswith("code ") for x in base) and "switches " in base
        # an int8 / lookup / refine run never resumes into float answers (only the serving switches were stamped)
        for sw in ({"OOA_INT8": "1"}, {"OOA_LOOKUP": "4"}, {"OOA_REFINE": "0"}, {"OOA_INT8_HEAD": "0"}):
            assert _with_env(dict(clean, **sw), lambda: S.suite_key(RPA, str(pack), "ev", None)) != base, sw
        # paths, GPU count and the gates' own switches never rescore
        for sw in ({"OOA_GPUS": "2"}, {"OOA_GATE_PAIRED": "1"}, {"OOA_SUITE_REAL_LIMITS": "1"},
                   {"OOA_STEP_LOG": str(Path(t) / "log.jsonl")}):
            assert _with_env(dict(clean, **sw), lambda: S.suite_key(RPA, str(pack), "ev", None)) == base, sw
        # a real-limits run is its own folder (threads and device in the stamp)
        real = _with_env(clean, lambda: S.suite_key(RPA, str(pack), "ev", None, real=True, threads=4))
        assert real[:len(base)] == base and "real limits" in real and "threads 4" in real


def test_suite_stamp_changes_with_the_answer_code():
    with tempfile.TemporaryDirectory() as t:
        rpa = Path(t)
        for f in S.ANSWER_CODE + ("serving/ooa_server.py",):
            (rpa / f).parent.mkdir(parents=True, exist_ok=True)
            (rpa / f).write_text("x = 1\n", encoding="utf-8")
        pack = rpa / "pack"
        _fake_model(pack / "nanochat_base" / "chatsft_checkpoints" / "d8", 100)
        k0 = S.suite_key(rpa, str(pack))
        (rpa / "training" / "ooa_format.py").write_text("x = 2\n", encoding="utf-8")
        assert S.suite_key(rpa, str(pack)) != k0


def _fake_suite(seen):
    def fake_score_set(E, rpa, name, pack, rows, out_f, minutes, retries, threads, env):
        seen.append((name, dict(env)))
        res = {rid: {"set": label, "right": True, "verified": True, "stops": ["end"], "actions": ["ooa.csv/read"],
                     "seconds": 2.0 if label != "composed" else 12.0, "recall": 1.0} for rid, label, _r in rows}
        Path(out_f).write_text(json.dumps(res), encoding="utf-8")
        return res, True
    return fake_score_set


def test_real_limits_run_scores_without_steady_and_writes_short_latency():
    seen = []
    saved = (S.use_pack, S.score_set, S.suite_rows)
    comp = [(f"composed:{i}", "composed", {"prompt": f"req {i}", "must": ["ooa.csv/read"]}) for i in range(4)]
    short = [(f"set 1:{i}", "set 1", {"prompt": "x", "must": ["ooa.csv/read"]}) for i in range(6)]
    S.use_pack, S.score_set = (lambda rpa, pack: None), _fake_suite(seen)
    S.suite_rows = lambda rpa, ev: (short + comp, comp, [])
    try:
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            pack = t / "pack"
            pack.mkdir()
            argv = ["--rpa", str(RPA), "score", "--pack", str(pack), "--only", "289", "--threads", "4"]
            assert _with_env({"OOA_SUITE_REAL_LIMITS": None},
                             lambda: S.main(argv + ["--out", str(t / "steady")])) == 0
            assert S.main(argv + ["--out", str(t / "real"), "--real-limits"]) == 0
            steady = json.loads((t / "steady" / "numbers.json").read_text(encoding="utf-8"))
            real = json.loads((t / "real" / "numbers.json").read_text(encoding="utf-8"))
            stamp = json.loads((t / "real" / "suite_stamp.json").read_text(encoding="utf-8"))
            # the env switch is the same as the flag
            assert _with_env({"OOA_SUITE_REAL_LIMITS": "1"},
                             lambda: S.main(argv + ["--out", str(t / "real2")])) == 0
            stamp2 = json.loads((t / "real2" / "suite_stamp.json").read_text(encoding="utf-8"))
    finally:
        S.use_pack, S.score_set, S.suite_rows = saved
    assert [e["OOA_STEADY"] for _n, e in seen] == ["1", "0", "0"]
    assert "real_limits" not in steady and "short_median_seconds" not in steady       # the round-3 numbers as before
    assert real["real_limits"] and real["short_median_seconds"] == 2.0 and real["short_p90_seconds"] == 2.0
    assert real["s289"] == steady["s289"] and "real limits" in stamp and stamp == stamp2


def test_off_from_stamp_is_the_one_score_main_writes():
    """selfcheck --off-from writes off_s0's stamp: the score run that follows must find it equal (before: the short
    key never matched the serving-stamped one, so the copied answers were wiped and scored again)."""
    seen = []
    saved = (S.use_pack, S.score_set, S.suite_rows)
    rows = [(f"set 1:{i}", "set 1", {"prompt": "x", "must": ["ooa.csv/read"]}) for i in range(3)]
    S.use_pack, S.score_set = (lambda rpa, pack: None), _fake_suite(seen)
    S.suite_rows = lambda rpa, ev: (rows, [], [])
    try:
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            pack = t / "pack"
            _fake_model(pack / "nanochat_base" / "chatsft_checkpoints" / "d8", 100)
            want = S.suite_key(RPA, str(pack), None, None, threads=2)
            d = t / "off_s0"
            d.mkdir()
            (d / "suite_stamp.json").write_text(json.dumps(want), encoding="utf-8")
            (d / "s289.json").write_text(json.dumps({"set 1:0": {"set": "set 1", "right": True}}), encoding="utf-8")
            assert S.main(["--rpa", str(RPA), "score", "--pack", str(pack), "--out", str(d), "--threads", "2",
                           "--seed-offset", "0", "--selfcheck", "off", "--only", "289"]) == 0
            assert json.loads((d / "suite_stamp.json").read_text(encoding="utf-8")) == want
    finally:
        S.use_pack, S.score_set, S.suite_rows = saved


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:                      # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print("FAILED" if fails else "ALL PASSED", f"({fails} failed)" if fails else "")
    sys.exit(1 if fails else 0)
