"""Tests for sft_chunks.py: SFT in saved chunks, resumable across Colab sessions (cell 7), and the skip logic of cells
6 / 6d. The planner, the state handling and the chunk loop run with a fake chat_sft (no torch); the tiny CPU run (a
real nanochat chat_sft, a session break between chunk 1 and chunks 2-3) needs torch and NANOCHAT_DIR (the pinned
nanochat). Run: python test_sft_chunks.py   or   python -m pytest -q test_sft_chunks.py"""
import hashlib
import json
import os
import re
import shutil
import time
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sft_chunks as SC      # noqa: E402
import sft_setup as T        # noqa: E402

NANO = os.environ.get("NANOCHAT_DIR")


class MP:
    """A minimal monkeypatch for the plain runner (python test_sft_chunks.py)."""
    def __init__(self):
        self.undo = []

    def setattr(self, obj, name, value):
        self.undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def restore(self):
        for obj, n, v in reversed(self.undo):
            setattr(obj, n, v)


def fake_nonfinite(path):
    """sft_setup.nonfinite_tensors without torch: a file whose bytes start with b"nan" is a broken state dict."""
    return ["wte.weight (nan)"] if Path(path).read_bytes().startswith(b"nan") else []


def put_model(d8, step, data=b"m", optim=b"o", meta=None):
    d8 = Path(d8)
    d8.mkdir(parents=True, exist_ok=True)
    (d8 / f"model_{step:06d}.pt").write_bytes(data)
    (d8 / f"meta_{step:06d}.json").write_text(json.dumps(meta or {"step": step}), encoding="utf-8")
    if optim is not None:
        (d8 / f"optim_{step:06d}_rank0.pt").write_bytes(optim)


def fake_drive(root, report="r1"):
    """A Drive base folder (base model d8 + tokenizer) and a rendered data folder."""
    root = Path(root)
    base = root / "drive" / "nanochat_base"
    put_model(base / "base_checkpoints" / "d8", 5000, meta={"step": 5000, "user_config": {"unembedding_lr": 0.008}})
    (base / "tokenizer").mkdir(parents=True)
    (base / "tokenizer" / "tokenizer.pkl").write_bytes(b"tok")
    (base / "tokenizer" / "token_bytes.pt").write_bytes(b"tb")
    data = root / "drive" / "sft_render"
    data.mkdir(parents=True)
    for n in ("val.jsonl", "beginner_train.jsonl", "long_train.jsonl"):
        (data / n).write_text("".join(json.dumps({"messages": [{"role": "user", "content": "x" * 300},
                                                               {"role": "assistant", "content": "y"}]}) + "\n"
                                      for _ in range(20)), encoding="utf-8")
    (data / "render_report.json").write_text(json.dumps({"settings": {"max_tokens": 4068}, "r": report}),
                                             encoding="utf-8")
    return base, data


class FakeSFT:
    """Stands in for run_chunk: 'trains' by writing a model to the chunk's chatsft_checkpoints, records every call."""
    def __init__(self, nan_when=None, broken_out=False):
        self.calls, self.fixes = [], []
        self.nan_when = nan_when or (lambda call: False)
        self.broken_out = broken_out

    def __call__(self, cmd, cwd, env, log, total, offset, prio, watch=None, every=10):
        flags = dict(re.match(r"--([\w-]+)=(.*)", c).groups() for c in cmd if c.startswith("--"))
        call = {"flags": flags, "offset": int(env["OOA_STEP_OFFSET"]), "base_dir": env["NANOCHAT_BASE_DIR"],
                "data_start": int(env["OOA_DATA_START"])}
        self.calls.append(call)
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text("log\n", encoding="utf-8")
        if self.nan_when(call):
            watch["nan"] = "the training loss was not a number (nan/inf) for 5 steps in a row (step 3)"
            return -15, 1.0
        tag = flags["model-tag"]
        steps = int(flags["num-iterations"]) * int(flags["max-seq-len"]) * int(flags["device-batch-size"]) \
            // int(flags["total-batch-size"])
        Path(env["OOA_DATA_OUT"]).write_text(json.dumps({"start": call["data_start"], "fetched": 10 * steps,
                                                         "size": 1000}), encoding="utf-8")
        put_model(Path(env["NANOCHAT_BASE_DIR"]) / "chatsft_checkpoints" / tag, steps,
                  data=b"nan" if self.broken_out else f"model after {offset_plus(call, steps)}".encode(),
                  meta={"step": steps, "user_config": {"init_lr_frac": float(flags["init-lr-frac"])},
                        "trained_window": int(flags["max-seq-len"])})
        return 0, 1.0


def offset_plus(call, steps):
    return call["offset"] + steps


def setup_fakes(mp, sft):
    mp.setattr(T, "nonfinite_tensors", fake_nonfinite)
    mp.setattr(SC, "run_chunk", sft)
    mp.setattr(SC, "write_script", lambda *a, **k: sft.fixes.append(tuple(a[7] if len(a) > 7 else k.get("fixes", ()))))


def run(base, data, work, **kw):
    args = dict(steps=12, chunks=3, seq=4096, device_batch=2, tokens_per_step=32768, smoltalk=0,
                nano=str(work / "nano"), training_dir=str(HERE), work=str(work / "work"))
    args.update(kw)
    return SC.colab_sft(base, data, **args)


# ------------------------------------------------------------------------------------------- the planner
def test_chunks_follow_one_run_schedule():
    """The chunks' learning-rate flags put together give one run's schedule (constant, then down to 0)."""
    def single(g):
        return 0.8 * (1.0 if g <= 0.5 else (1 - g) / 0.5)
    for steps, chunks in ((12000, 12), (12000, 7), (100, 2), (6, 3), (1001, 4)):
        b = SC.chunk_bounds(steps, chunks)
        assert b[0] == 0 and b[-1] == steps and all(b[i] < b[i + 1] for i in range(chunks))
        for k in range(chunks):
            lr0, wd, final = SC.lr_for_span(b[k] / steps, b[k + 1] / steps, 0.8)
            for p in (0.0, 0.3, 0.5, 0.9, 1.0):
                lr = lr0 if p <= 1 - wd else lr0 * ((1 - (p - (1 - wd)) / wd) + (p - (1 - wd)) / wd * final)
                g = (b[k] + p * (b[k + 1] - b[k])) / steps
                assert abs(lr - single(g)) < 1e-9, (steps, chunks, k, p)
    assert SC.lr_for_span(0, 1, 0.8) == (0.8, 0.5, 0.0)                  # one chunk = nanochat's defaults


def test_plan_run_cases():
    s = {"steps": 12000, "chunks": 12, "seq": 4096, "device_batch": 2, "tokens_per_step": 32768, "lr": 0.8,
         "smoltalk": 3000, "seed": 1, "data": "/d", "data_sig": "abc", "base": {"tag": "d8", "step": 5000}}
    assert SC.plan_run({}, s) == ("new", [])
    st = dict(s, done=4, finished=False)
    assert SC.plan_run(st, s) == ("continue", [])
    a, notes = SC.plan_run(st, dict(s, data_sig="xyz"))
    assert a == "refuse" and "training data" in notes[0] and "abc -> xyz" in notes[0]
    a, notes = SC.plan_run(st, dict(s, chunks=6, seq=2048))
    assert a == "refuse" and len(notes) == 2 and "SFT_CHUNKS: 12 -> 6" in notes[0]
    a, notes = SC.plan_run(st, dict(s, data_sig="xyz"), restart=True)
    assert a == "new" and "4 of 12 chunks done; they are thrown away" in notes[0]
    assert SC.plan_run(st, s, chunks_ok=False)[0] == "new"
    fin = dict(s, done=12, finished=True)
    assert SC.plan_run(fin, s) == ("finished", [])
    a, notes = SC.plan_run(fin, dict(s, steps=8000))
    assert a == "new" and "finished" in notes[0] and "12000 -> 8000" in notes[0]
    assert SC.plan_run(fin, s, restart=True)[0] == "new"
    # RESTART_SFT left on: the run it started is continued (also in the next session), never thrown away again
    rst = dict(st, started_by_restart=True)
    a, notes = SC.plan_run(rst, s, restart=True)
    assert a == "continue" and "RESTART_SFT = True is ignored" in notes[0]
    assert SC.plan_run(dict(fin, started_by_restart=True), s, restart=True)[0] == "finished"
    assert SC.plan_run(rst, dict(s, steps=8000), restart=True)[0] == "new"        # new settings: a new run
    msg = SC.refuse_message(notes, st)
    assert "4 of 12 chunks" in msg and "RESTART_SFT = True" in msg and "FORCE_DATA = False" in msg


# ------------------------------------------------------------------------------------------- the chunk loop
def test_resume_across_sessions_with_a_fake_chat_sft(monkeypatch=None):
    mp = monkeypatch or MP()
    try:
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            base, data = fake_drive(t)
            put_model(base / "chatsft_checkpoints" / "d8", 9000, data=b"old model")      # the previous finished model
            sft = FakeSFT()
            setup_fakes(mp, sft)
            # session 1: the first chunk, then the session ends
            r = run(base, data, t, stop_after=1)
            assert r["status"] == "paused" and r["trained_now"] == 1
            st = json.loads((base / "sft_run/state.json").read_text(encoding="utf-8"))
            assert st["done"] == 1 and st["chunks"] == 3 and st["data_sig"] == SC.data_sig(data)
            assert st["base"]["tag"] == "d8" and st["base"]["step"] == 5000
            assert st["base"]["tokenizer_sha1"] == hashlib.sha1(b"tok").hexdigest()
            assert SC.newest(base / "sft_run/chunks/chunk_000") == 4
            assert not (base / "chatsft_checkpoints").exists()                   # moved aside once, at the new run
            kept = sorted(base.glob("chatsft_checkpoints_before_*"))
            assert len(kept) == 1 and (kept[0] / "d8/model_009000.pt").read_bytes() == b"old model"
            # a disconnect in the middle of chunk 2: a half-copied chunk and the old work folder are left behind
            (base / "sft_run/chunks/chunk_001.part").mkdir()
            (base / "sft_run/chunks/chunk_001.part/model_000004.pt").write_bytes(b"half")
            # a new session with other settings: refused, nothing changes
            try:
                run(base, data, t, steps=24)
                raise AssertionError("other settings must be refused")
            except SystemExit as ex:
                assert "optimizer steps (SFT_ITERS / 4): 12 -> 24" in str(ex) and "RESTART_SFT = True" in str(ex)
            assert json.loads((base / "sft_run/state.json").read_text(encoding="utf-8"))["done"] == 1
            # the run in progress is one that started before sft_setup.FIXES (its state has no "fixes"): it is
            # continued as it started, with the old step count and the old patch
            stf = base / "sft_run/state.json"
            old = json.loads(stf.read_text(encoding="utf-8"))
            assert old.pop("fixes") == list(T.FIXES)
            stf.write_text(json.dumps(old, indent=1), encoding="utf-8")
            # session 2: continues with chunks 2 and 3, then installs the model
            r = run(base, data, t)
            assert r["status"] == "finished" and r["trained_now"] == 2
            assert len(sft.calls) == 3
            assert sft.fixes == [tuple(T.FIXES), (), ()], sft.fixes          # chunks 2-3: the old run's own patch
            for k, c in enumerate(sft.calls):                                       # one run's schedule
                lr0, wd, final = SC.lr_for_span(k / 3, (k + 1) / 3, 0.8)
                f = c["flags"]
                assert (float(f["init-lr-frac"]), float(f["warmdown-ratio"]), float(f["final-lr-frac"])) == \
                    (round(lr0, 6), round(wd, 6), round(final, 6)), (k, f)
                assert c["offset"] == 4 * k and f["num-iterations"] == str(4 * 4 + (k == 0))  # + 1: steps_exact
                assert f["unembedding-lr"] == "0.008" and f["embedding-lr"] == "0.3" and f["matrix-lr"] == "0.02"
                assert f["load-optimizer"] == "1" and f["model-tag"] == "d8"
                assert c["data_start"] == 40 * k                                    # continues the data stream
            assert sft.calls[0]["flags"]["model-step"] == "5000" and sft.calls[1]["flags"]["model-step"] == "4"
            st = json.loads((base / "sft_run/state.json").read_text(encoding="utf-8"))
            assert st["finished"] and st["done"] == 3 and [c["seed"] for c in st["chunk_log"]] == [1, 1, 1]
            assert [c["data"] for c in st["chunk_log"]] == [[0, 40, 1000], [40, 80, 1000], [80, 120, 1000]]
            assert st["data_order"] == SC.DATA_ORDER and st["data_cursor"] == 120
            assert sorted(p.name for p in (base / "sft_run/chunks").iterdir()) == ["chunk_001", "chunk_002"]
            d8 = base / "chatsft_checkpoints/d8"
            assert SC.newest(d8) == 12 and (d8 / "optim_000012_rank0.pt").exists()     # renamed to the run's step
            assert (d8 / "model_000012.pt").read_bytes() == b"model after 12"
            meta = json.loads((d8 / "meta_000012.json").read_text(encoding="utf-8"))
            assert meta["step"] == 12 and meta["ooa_colab"]["chunks"] == 3 and meta["trained_window"] == 4096
            # session 3: nothing to train; the finished model is not moved aside again
            r = run(base, data, t)
            assert r["status"] == "finished" and r["trained_now"] == 0 and len(sft.calls) == 3
            assert len(list(base.glob("chatsft_checkpoints_before_*"))) == 1
            # RESTART_SFT: a new run (the finished model moved aside); left on, it does not restart that run again
            r = run(base, data, t, restart=True, stop_after=1)
            assert r["status"] == "paused" and len(list(base.glob("chatsft_checkpoints_before_*"))) == 2
            assert not (base / "chatsft_checkpoints").exists()
            r = run(base, data, t, restart=True, stop_after=1)
            st = json.loads((base / "sft_run/state.json").read_text(encoding="utf-8"))
            assert st["done"] == 2 and st["started_by_restart"]
            # new data in the middle of a run (cells 6 / 6d made it again): refused
            (data / "render_report.json").write_text(json.dumps({"r": "r2"}), encoding="utf-8")
            try:
                run(base, data, t)
                raise AssertionError("changed data must be refused")
            except SystemExit as ex:
                assert "training data" in str(ex)
    finally:
        if not monkeypatch:
            mp.restore()


def test_a_nan_chunk_is_never_saved_and_is_retried_with_a_fresh_optimizer(monkeypatch=None):
    mp = monkeypatch or MP()
    try:
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            base, data = fake_drive(t)
            # chunk 2 goes nan with the loaded optimizer state, then trains with a fresh one
            sft = FakeSFT(nan_when=lambda c: c["offset"] == 4 and c["flags"]["load-optimizer"] == "1")
            setup_fakes(mp, sft)
            r = run(base, data, t)
            assert r["status"] == "finished"
            assert [c["flags"]["load-optimizer"] for c in sft.calls] == ["1", "1", "0", "1"]
            st = json.loads((base / "sft_run/state.json").read_text(encoding="utf-8"))
            assert st["nan_stops"][0]["chunk"] == 1 and st["nan_stops"][0]["optimizer"] == "loaded"
            assert [c["optimizer"] for c in st["chunk_log"]] == ["loaded", "fresh", "loaded"]
            # nan with a fresh optimizer too: stopped, the chunk is not saved, the run does not advance
            shutil.rmtree(base / "sft_run")
            shutil.rmtree(base / "chatsft_checkpoints")
            sft = FakeSFT(nan_when=lambda c: c["offset"] == 4)
            mp.setattr(SC, "run_chunk", sft)
            try:
                run(base, data, t)
                raise AssertionError("must stop")
            except SystemExit as ex:
                assert "running it again will not help" in str(ex)
            st = json.loads((base / "sft_run/state.json").read_text(encoding="utf-8"))
            assert st["done"] == 1 and len(st["nan_stops"]) == 2 and not (base / "sft_run/chunks/chunk_001").exists()
            assert not (base / "chatsft_checkpoints").exists()
            # the watchdog missed it but the saved weights are nan: treated the same, never saved
            shutil.rmtree(base / "sft_run")
            mp.setattr(SC, "run_chunk", FakeSFT(broken_out=True))
            try:
                run(base, data, t)
                raise AssertionError("must stop")
            except SystemExit as ex:
                assert "the model it saved has nan/inf" in str(ex)
            assert not (base / "sft_run/chunks/chunk_000").exists()
    finally:
        if not monkeypatch:
            mp.restore()


def test_v6_base_uses_its_own_tokenizer_and_state(monkeypatch=None):
    """BASE "v6": the run lives in nanochat_base_v6/sft_run and records that base's tokenizer."""
    mp = monkeypatch or MP()
    try:
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            base, data = fake_drive(t)
            v6 = base.with_name("nanochat_base_v6")
            put_model(v6 / "base_checkpoints/d8", 5760)
            (v6 / "tokenizer").mkdir(parents=True)
            (v6 / "tokenizer/tokenizer.pkl").write_bytes(b"v6 tok")
            setup_fakes(mp, FakeSFT())
            run(base, data, t, stop_after=1)
            run(v6, data, t, stop_after=1)
            s1 = json.loads((base / "sft_run/state.json").read_text(encoding="utf-8"))
            s6 = json.loads((v6 / "sft_run/state.json").read_text(encoding="utf-8"))
            assert s6["base"]["tokenizer_sha1"] == hashlib.sha1(b"v6 tok").hexdigest() != s1["base"]["tokenizer_sha1"]
            assert s6["base"]["step"] == 5760 and s1["done"] == s6["done"] == 1
            assert (t / "work/nanochat_base/tokenizer/tokenizer.pkl").read_bytes() == b"v6 tok"
    finally:
        if not monkeypatch:
            mp.restore()


# ------------------------------------------------------------------------------------------- cells 6 / 6d
def test_data_skip():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        base = t / "nanochat_base"
        out = ["sft/a.jsonl", "sft_render/render_report.json"]
        want = {"code": "c1", "synth_train": 30000, "platform": "p1"}
        skip, why = SC.data_skip(t, SC.STAMP6, want, out)
        assert not skip and "not on Drive yet" in why
        for o in out:
            (t / o).parent.mkdir(parents=True, exist_ok=True)
            (t / o).write_text("x", encoding="utf-8")
        skip, why = SC.data_skip(t, SC.STAMP6, want, out)
        assert not skip and "older notebook" in why                          # outputs without a record: made again
        SC.write_stamp(t, SC.STAMP6, want)
        skip, why = SC.data_skip(t, SC.STAMP6, dict(want, platform="p2"), out)   # the platform moved on: kept
        assert skip and "same inputs" in why
        assert not SC.data_skip(t, SC.STAMP6, want, out, force=True)[0]
        skip, why = SC.data_skip(t, SC.STAMP6, dict(want, synth_train=1500), out, base_dir=base)
        assert not skip and "synth_train" in why
        # an SFT run in progress on the data: kept even when the inputs differ now
        (base / "sft_run").mkdir(parents=True)
        SC.write_state(base / "sft_run/state.json", {"done": 3, "chunks": 12, "finished": False})
        skip, why = SC.data_skip(t, SC.STAMP6, dict(want, synth_train=1500), out, base_dir=base)
        assert skip and "3 of 12 chunks" in why and "synth_train" in why and "FORCE_DATA = True" in why
        assert not SC.data_skip(t, SC.STAMP6, dict(want, synth_train=1500), out, force=True, base_dir=base)[0]
        # RESTART_SFT: the new run must not train on data made for the old settings: made again when inputs changed
        skip, why = SC.data_skip(t, SC.STAMP6, dict(want, synth_train=1500), out, base_dir=base, restart=True)
        assert not skip and "RESTART_SFT" in why and "synth_train" in why
        assert SC.data_skip(t, SC.STAMP6, want, out, base_dir=base, restart=True)[0]   # same inputs: kept
        SC.write_state(base / "sft_run/state.json", {"done": 12, "chunks": 12, "finished": True})
        assert not SC.data_skip(t, SC.STAMP6, dict(want, synth_train=1500), out, base_dir=base)[0]
        (t / "sft/a.jsonl").write_text("", encoding="utf-8")                  # an empty output is not finished
        assert not SC.data_skip(t, SC.STAMP6, want, out)[0]
        SC.clear_stamp(t, SC.STAMP6)
        assert not (t / SC.STAMP6).exists()
        assert SC.code_sig(HERE, ("sft_chunks.py",)) != SC.code_sig(HERE, ("sft_setup.py",))


def test_state_json_atomic_with_backup():
    """state.json: tmp + os.replace, the previous good state kept as .bak; a corrupt state.json falls back to the
    .bak with a note, and with no usable backup the run stops clearly (never a silent new run)."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "state.json"
        assert SC.read_state(f) == {}
        SC.write_state(f, {"done": 1})
        assert not (Path(d) / "state.json.bak").exists() and not (Path(d) / "state.json.tmp").exists()
        SC.write_state(f, {"done": 2})
        assert SC.read_state(f) == {"done": 2}
        assert json.loads((Path(d) / "state.json.bak").read_text()) == {"done": 1}
        f.write_text('{"done": 3, "chu')                                       # cut off mid-write
        notes = []
        assert SC.read_state(f, log=notes.append) == {"done": 1} and "cannot be read" in notes[0]
        SC.write_state(f, {"done": 3})                                          # a corrupt state never becomes the .bak
        assert json.loads((Path(d) / "state.json.bak").read_text()) == {"done": 1}
        f.write_text("[]")
        (Path(d) / "state.json.bak").write_text("garbage")
        try:
            SC.read_state(f, log=notes.append)
            raise RuntimeError("no usable state must stop")
        except SystemExit as ex:
            assert "no usable backup" in str(ex) and "delete" in str(ex)
        assert SC.read_state(f, strict=False) == {}                             # a cell 6 / 6d stamp: just made again
    src = (HERE / "local" / "train_pc.py").read_text(encoding="utf-8") + (HERE / "local" / "pretrain_pc.py").read_text(
        encoding="utf-8") + (HERE / "local" / "rl_pc.py").read_text(encoding="utf-8")
    assert 'state"].write_text(' not in src and "state_f.write_text(" not in src and "state_f.read_text(" not in src


def test_run_in_progress_keeps_its_tokens_per_step():
    """A run started by the notebook before SFT_TOKENS_PER_STEP with SFT_DEVICE_BATCH = 1 (16384 tokens per step)
    keeps them, so cell 7 continues it; a new run, a finished run or RESTART_SFT gets SFT_TOKENS_PER_STEP."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "sft_run" / "state.json"
        f.parent.mkdir()
        assert SC.keep_run_tokens_per_step(d, 32768, 4096, 1, log=lambda *_: None) == 32768     # no run
        SC.write_state(f, {"seq": 4096, "device_batch": 1, "tokens_per_step": 16384, "finished": False})
        notes = []
        assert SC.keep_run_tokens_per_step(d, 32768, 4096, 1, log=notes.append) == 16384 and "continues" in notes[0]
        assert SC.keep_run_tokens_per_step(d, 32768, 4096, 1, restart=True) == 32768
        assert SC.keep_run_tokens_per_step(d, 32768, 4096, 2, log=lambda *_: None) == 32768    # other device batch
        SC.write_state(f, {"seq": 4096, "device_batch": 2, "tokens_per_step": 32768, "finished": False})
        assert SC.keep_run_tokens_per_step(d, 32768, 4096, 2, log=lambda *_: None) == 32768
        SC.write_state(f, {"seq": 4096, "device_batch": 1, "tokens_per_step": 16384, "finished": True})
        assert SC.keep_run_tokens_per_step(d, 32768, 4096, 1, log=lambda *_: None) == 32768
    assert "_SC.keep_run_tokens_per_step(" in (HERE / "make_colab_notebook.py").read_text(encoding="utf-8")


def test_legacy_cell_10_refuses_to_replace_the_ooa_model():
    """Cell 10 (legacy, OLD_FORMAT_CELLS) retrains with the unpatched chat_sft.py and moves chatsft_checkpoints aside:
    with the OOA model installed or a cell 7 run on Drive it stops first and changes nothing."""
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        assert SC.legacy_refusal(base) is None
        m = base / "chatsft_checkpoints" / "d8"
        m.mkdir(parents=True)
        (m / "meta_000100.json").write_text(json.dumps({"step": 100}), encoding="utf-8")
        assert SC.legacy_refusal(base) is None                               # an old plain-format model
        (m / "meta_000200.json").write_text(json.dumps({"step": 200, "trained_window": 4096}), encoding="utf-8")
        why = SC.legacy_refusal(base)
        assert why and "REFUSED" in why and "nothing was changed" in why and "OLD_FORMAT_CELLS = False" in why
        shutil.rmtree(base / "chatsft_checkpoints")
        (base / "sft_run").mkdir()
        (base / "sft_run" / "state.json").write_text("{}", encoding="utf-8")
        assert "SFT run of cell 7" in SC.legacy_refusal(base)
    import colab_rl_cells
    cells = []
    colab_rl_cells.build(lambda t: None, lambda t: None, cells.append)
    c10 = next(c for c in cells if "#@title 10." in c)
    i = c10.index("_SC10.legacy_refusal(")
    assert i < c10.index("raise SystemExit(_why10)") < c10.index("!cp ") and i < c10.index("shutil.move(")


def test_drive_full_is_a_clear_stop(monkeypatch=None):
    """Drive full while a chunk is saved: no traceback, the .part folder removed, the state unchanged, the message
    says to empty the trash; the next try retrains only that chunk."""
    mp = monkeypatch or MP()
    try:
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            base, data = fake_drive(t)
            sft = FakeSFT()
            setup_fakes(mp, sft)
            real = SC.copy_model

            def full(src, step, dst, *a, **k):
                if Path(dst).name == "chunk_001.part":
                    Path(dst).mkdir(parents=True, exist_ok=True)
                    (Path(dst) / "model_000008.pt").write_bytes(b"half")
                    raise OSError(28, "No space left on device")
                return real(src, step, dst, *a, **k)
            mp.setattr(SC, "copy_model", full)
            try:
                run(base, data, t)
                raise AssertionError("a full Drive must stop the cell")
            except SystemExit as ex:
                assert "TRASH" in str(ex) and "chunk 2 is trained again" in str(ex), str(ex)
            assert not (base / "sft_run/chunks/chunk_001.part").exists()
            st = json.loads((base / "sft_run/state.json").read_text(encoding="utf-8"))
            assert st["done"] == 1 and st["data_cursor"] == 40
            mp.setattr(SC, "copy_model", real)
            r = run(base, data, t)
            assert r["status"] == "finished" and r["trained_now"] == 2
            assert [c["data_start"] for c in sft.calls] == [0, 40, 40, 80]   # the retried chunk re-reads its part
    finally:
        if not monkeypatch:
            mp.restore()


def test_patched_script_continues_the_data_stream():
    """The chunk script starts its train cursor at OOA_DATA_START and writes where it stopped (pinned nanochat)."""
    if not NANO or not Path(NANO, "scripts/chat_sft.py").exists():
        print("  (skipped: set NANOCHAT_DIR to the pinned nanochat)")
        return
    with tempfile.TemporaryDirectory() as t:
        nano = Path(t) / "nano"
        shutil.copytree(Path(NANO) / "scripts", nano / "scripts")
        (nano / "tasks").mkdir()
        out = SC.write_script(nano, "/x/sft_render", {"a_train.jsonl": 1.0}, 3000, 7, True, HERE)
        s = out.read_text(encoding="utf-8")
        compile(s, "chat_sft_ooa.py", "exec")
        assert 'os.environ.get("OOA_DATA_START", "0"))) % dataset_size' in s and "_ooa_fetched[0] +=" in s
        assert s.index("_ooa_fetched = [0]") < s.index('train_loader = sft_data_generator_bos_bestfit("train")')
        assert s.index('os.environ["OOA_DATA_OUT"]') < s.index('print0(f"Total training time:')
        assert "seed=7" in s and 'SmolTalk(split="train", stop=3000)' in s
    assert SC.chunk_data({"data_order": SC.DATA_ORDER, "seed": 5, "data_cursor": 900}, 3) == (5, 900)
    assert SC.chunk_data({"seed": 5}, 3) == (8, 0)                     # a run started before: as it began


def nb_code():
    nb = json.loads((HERE / "ooa_nanochat_colab.ipynb").read_text(encoding="utf-8"))
    return nb, ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def strip_magics(src):
    """The cell as plain Python: ! / % lines (and their \\ continuation lines) become pass."""
    out, cont = [], False
    for line in src.splitlines():
        st = line.lstrip()
        if cont:
            cont = line.endswith("\\")
            continue
        if st.startswith(("!", "%")):
            out.append(line[:len(line) - len(st)] + "pass")
            cont = line.endswith("\\")
        else:
            out.append(line)
    return "\n".join(out)


def test_notebook_cells():
    nb, code = nb_code()
    for i, c in enumerate(code):
        compile(strip_magics(c), f"cell {i}", "exec")
    c1 = code[0]
    assert 'SFT_CHUNKS = 2 if PROFILE == "smoke" else 12' in c1 and "RESTART_SFT = False" in c1
    assert "FORCE_DATA = False" in c1
    c6 = next(c for c in code if c.startswith("#@title 6. Build"))
    assert '"sft_chunks.py"' in c6 and "_SC.data_skip(" in c6 and "_SC.write_stamp(" in c6
    assert c6.index("FILES.items()") < c6.index("if SKIP6:")                 # code files written even when skipped
    assert c6.index("cp /content/ooa/ooa_task.py") < c6.index("if SKIP6:")
    assert c6.count("restart=globals().get(\"RESTART_SFT\", False)") == 1
    assert "trash" in c1.lower()
    c6d = next(c for c in code if c.startswith("#@title 6d."))
    assert "restart=globals().get(\"RESTART_SFT\", False)" in c6d
    assert "SKIP6D" in c6d and c6d.index("_SC.data_skip(") < c6d.index("render_dataset.py")
    c7 = next(c for c in code if c.startswith("#@title 7."))
    assert "_SC.colab_sft(" in c7 and "restart=RESTART_SFT" in c7 and "SFT_CHUNKS" in c7
    assert "!python -m scripts.chat_sft " not in c7                          # no single unsaved run any more
    md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert "run 1 -> 2 -> 6 -> 6d -> 7" in md
    gen = (HERE / "make_colab_notebook.py").read_text(encoding="utf-8")
    assert '"sft_chunks.py": (H / "sft_chunks.py")' in gen


# ------------------------------------------------------------------------------------------- a real tiny run
def tiny_setup(t):
    """A copy of the pinned nanochat, a tiny base model (d2-sized, window 128, 300-token tokenizer) on a fake Drive and
    a few short training rows."""
    sys.path.insert(0, str(HERE / "pretrain"))
    import base_setup as B
    import random
    import pyarrow as pa
    import pyarrow.parquet as pq
    nano = t / "nanochat"
    shutil.copytree(NANO, nano, ignore=shutil.ignore_patterns("*_ooa.py", "ooa*.py", "__pycache__"))
    base = t / "drive" / "nanochat_base"
    rnd = random.Random(7)
    words = ["flow", "step", "read", "the", "file", "and", "send", "mail", "to", "team", "sheet", "copy", "rows"]
    d = base / "base_data_climbmix"
    d.mkdir(parents=True)
    for name, n in (("shard_00000.parquet", 400), ("shard_99999.parquet", 80)):
        pq.write_table(pa.table({"text": [" ".join(rnd.choice(words) for _ in range(rnd.randint(20, 80)))
                                          for _ in range(n)]}), d / name, row_group_size=100)
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(base), NANOCHAT_DTYPE="float32", PYTHONUTF8="1", OMP_NUM_THREADS="2")
    r = subprocess.run([sys.executable, "-m", "scripts.tok_train", "--max-chars=100000", "--vocab-size=300"],
                       cwd=nano, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    pinned = subprocess.run(["git", "-C", str(nano), "show", f"{SC.NANOCHAT_COMMIT}:scripts/base_train.py"],
                            capture_output=True, text=True, check=True).stdout
    (nano / "scripts" / "base_train_t.py").write_text(B.patch_base_train(pinned, compile_ok=False), encoding="utf-8")
    p = dict(B.PROFILES["tiny"], iterations=3, save_every=3, eval_every=-1)
    r = subprocess.run([sys.executable, "-m", "scripts.base_train_t"] + B.base_train_args(p, device_type="cpu"),
                       cwd=nano, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    shutil.rmtree(d)
    data = t / "drive" / "sft_render"
    data.mkdir(parents=True)
    rows = [{"messages": [{"role": "user", "content": f"read the file {i}"},
                          {"role": "assistant", "content": "send mail to team"}]} for i in range(40)]
    for n, rr in (("beginner_train.jsonl", rows), ("val.jsonl", rows[:30])):
        (data / n).write_text("".join(json.dumps(x) + "\n" for x in rr), encoding="utf-8")
    (data / "render_report.json").write_text(json.dumps({"settings": {"max_tokens": 100}}), encoding="utf-8")
    return nano, base, data, env


SESSION = """
import sys, json
sys.path.insert(0, {here!r})
import sft_chunks as SC
r = SC.colab_sft({base!r}, {data!r}, 6, 3, 128, 1, 256, smoltalk=0, nano={nano!r}, training_dir={here!r},
                 work={work!r}, eval_every=-1, device_type="cpu", compile_ok=False, stop_after={stop}, every=1)
print("RESULT", json.dumps({{"status": r["status"], "trained_now": r["trained_now"]}}))
"""


def test_tiny_cpu_run_with_a_session_break():
    """Chunk 1 of 3 in one process, then a new process (a new Colab session, after a disconnect in the middle of
    chunk 2) continues chunks 2-3; the finished model is installed to chatsft_checkpoints/<tag>. In chunk 1 the first
    micro-batch of step 1 gets a nan loss (OOA_TEST_NAN): the step guard skips that step, the training goes on and
    the chunk is saved with finite weights."""
    if not NANO or not Path(NANO, "scripts/chat_sft.py").exists():
        print("  (skipped: set NANOCHAT_DIR to the pinned nanochat)")
        return
    try:
        import torch  # noqa: F401
    except ImportError:
        print("  (skipped: no torch)")
        return
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        nano, base, data, env = tiny_setup(t)
        tag = SC.base_tag(base)
        bstep = SC.newest(base / "base_checkpoints" / tag)

        def session(stop, work, **extra):
            code = SESSION.format(here=str(HERE), base=str(base), data=str(data), nano=str(nano), work=str(work),
                                  stop=stop)
            r = subprocess.run([sys.executable, "-c", code], env=dict(env, **extra), capture_output=True, text=True,
                               timeout=1200)
            assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
            return r.stdout, json.loads(r.stdout.rsplit("RESULT ", 1)[1])

        out, res = session(1, t / "work1", OOA_TEST_NAN="1:1")
        assert res == {"status": "paused", "trained_now": 1}, out
        assert T.SKIP_MARK + " step 00001: loss not a number in micro-batch [1] of 2" in out, out
        log1 = (t / "work1/train.log").read_text(encoding="utf-8")
        assert "| skipped: 1" in log1 and "loss: nan" not in log1 and T.NAN_MARK not in log1, log1[-3000:]
        assert "NEW SFT RUN" in out and "SFT attention window" in out and "chunk 1/3 saved to Drive" in out
        assert "continues at chunk 2" in out
        st = json.loads((base / "sft_run/state.json").read_text(encoding="utf-8"))
        assert st["done"] == 1 and not (base / "chatsft_checkpoints").exists()
        # the session ended in the middle of chunk 2: a half-written chunk on Drive, a new machine (other work folder)
        (base / "sft_run/chunks/chunk_001.part").mkdir()
        (base / "sft_run/chunks/chunk_001.part/model_000002.pt").write_bytes(b"half")
        out, res = session("None", t / "work2")
        assert res == {"status": "finished", "trained_now": 2}, out
        assert "CONTINUING the SFT run" in out and "Next: chunk 2" in out and "SFT FINISHED" in out
        st = json.loads((base / "sft_run/state.json").read_text(encoding="utf-8"))
        assert st["finished"] and [c["steps"] for c in st["chunk_log"]] == [[0, 2], [2, 4], [4, 6]]
        dl = [c["data"] for c in st["chunk_log"]]                         # one data stream across the chunks
        assert dl[0][0] == 0 and all(dl[i][1] == dl[i + 1][0] for i in range(2)) and all(d[1] > d[0] for d in dl), dl
        assert len({d[2] for d in dl}) == 1 and [c["seed"] for c in st["chunk_log"]] == [1, 1, 1]
        for k, c in enumerate(st["chunk_log"]):
            assert c["lr"] == [round(x, 6) for x in SC.lr_for_span(k / 3, (k + 1) / 3, 0.8)]
            assert c["optimizer"] == ("loaded" if k else c["optimizer"])     # chunks 2-3 carry the optimizer state
        d8 = base / "chatsft_checkpoints" / tag
        assert SC.newest(d8) == 6 and (d8 / "optim_000006_rank0.pt").exists()
        meta = json.loads((d8 / "meta_000006.json").read_text(encoding="utf-8"))
        uc = meta["user_config"]
        lr0, wd, final = SC.lr_for_span(2 / 3, 1, 0.8)                     # the last chunk: the end of the warmdown
        assert abs(uc["init_lr_frac"] - lr0) < 1e-6 and abs(uc["warmdown_ratio"] - wd) < 1e-6
        assert abs(uc["final_lr_frac"] - final) < 1e-6 and uc["unembedding_lr"] == 0.008
        assert meta["step"] == 6 and meta["trained_window"] == 128 and meta["ooa_colab"]["chunks"] == 3
        assert meta["tokenizer_sha1"] == SC.file_sha1(base / "tokenizer/tokenizer.pkl")
        assert meta["ooa_colab"]["base"]["step"] == bstep
        assert T.check_model_dir(d8) == (6, [])                              # finite weights
        assert sorted(p.name for p in (base / "sft_run/chunks").iterdir()) == ["chunk_001", "chunk_002"]
        out, res = session("None", t / "work2")                              # a later session: nothing to do
        assert res == {"status": "finished", "trained_now": 0} and "already finished" in out


SESSION_FIX = """
import sys, json
sys.path.insert(0, {here!r})
import sft_chunks as SC
r = SC.colab_sft({base!r}, {data!r}, {steps}, 2, 128, 1, {tps}, smoltalk=0, nano={nano!r}, training_dir={here!r},
                 chars_per_token=20.0,  # a list long enough for every step (the tiny rows are ~15 tokens)
                 work={work!r}, eval_every=-1, device_type="cpu", compile_ok=False, stop_after=1, every=1)
print("RESULT", json.dumps({{"status": r["status"], "trained_now": r["trained_now"]}}))
"""


def test_fixes_only_for_new_runs_patch():
    """A run that started before the fixes (no state["fixes"]) gets exactly the patch it started with; a new run's
    state carries sft_setup.FIXES."""
    if not NANO or not Path(NANO, "scripts/chat_sft.py").exists():
        print("  (skipped: set NANOCHAT_DIR to the pinned nanochat)")
        return
    src = Path(NANO, "scripts/chat_sft.py").read_text(encoding="utf-8")
    old = T.patch_chat_sft(src, "/d", {"a.jsonl": 1.0})
    for mark in ("OOA EMPTY", "_ooa_k", "OOA fp16", T.WTE_MARK, "ooa_scaler", "OOA_TEST_SPIKE"):
        assert mark not in old, mark
    assert T.PROGRESS_OLD in old and T.SCALER_OLD in old
    new = T.patch_chat_sft(src, "/d", {"a.jsonl": 1.0}, fixes=T.FIXES)
    compile(new, "chat_sft_ooa.py", "exec")
    assert T.PROGRESS_NEW in new and T.SCALER_NEW in new and T.FP16_LR in new and T.META_SCALER in new
    assert new.index(T.FP16_LR) < new.index(T.OPT_SETUP_ANCHOR) and "_g.mul_(1.0 / (_ooa_gnorm + 1e-6))" in new
    cmd = " ".join(SC.chunk_command("p", 128, 1, 128, 5, (1.0, 1.0, 1.0), 0, False, SC.BASE_LRS, -1, exact=True))
    assert "--num-iterations=6" in cmd                                        # 5 steps x 1 micro-batch + 1
    assert "--num-iterations=5" in " ".join(SC.chunk_command("p", 128, 1, 128, 5, (1.0, 1.0, 1.0), 0, False,
                                                             SC.BASE_LRS, -1))
    try:
        T.patch_chat_sft(src.replace(T.SCALER_OLD, "scaler = None\n"), "/d", {"a.jsonl": 1.0}, fixes=T.FIXES)
        raise RuntimeError("a missing anchor must stop the patch")
    except AssertionError as ex:
        assert "changed upstream" in str(ex)


def _fix_run(t, steps, tps, dtype="float32", **inject):
    nano, base, data, env = tiny_setup(t)
    env = dict(env, NANOCHAT_DTYPE=dtype)
    code = SESSION_FIX.format(here=str(HERE), base=str(base), data=str(data), nano=str(nano), work=str(t / "w1"),
                              steps=steps, tps=tps)
    r = subprocess.run([sys.executable, "-c", code], env=dict(env, **inject), capture_output=True, text=True,
                       timeout=1200)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    log1 = (t / "w1/train.log").read_text(encoding="utf-8")
    code2 = code.replace("stop_after=1", "stop_after=None").replace(str(t / "w1"), str(t / "w2"))
    r2 = subprocess.run([sys.executable, "-c", code2], env=env, capture_output=True, text=True, timeout=1200)
    assert r2.returncode == 0, r2.stdout[-4000:] + r2.stderr[-4000:]
    log2 = (t / "w2/train.log").read_text(encoding="utf-8")
    st = json.loads((base / "sft_run/state.json").read_text(encoding="utf-8"))
    return base, st, log1, log2, r.stdout + r2.stdout


def test_tiny_cpu_run_new_run_fixes():
    """A NEW run (state["fixes"] = sft_setup.FIXES), one micro-batch per step (accum 1), 2 chunks of 3 steps, float32:
    each chunk trains exactly 3 steps and its last step has a learning rate above 0 (before: 2 steps, the last at lr
    0); an all-masked micro-batch is not run (its step is skipped, no nan); a gradient spike is clipped; max |wte| is
    printed with the validation."""
    if not NANO or not Path(NANO, "scripts/chat_sft.py").exists():
        print("  (skipped: set NANOCHAT_DIR to the pinned nanochat)")
        return
    try:
        import torch  # noqa: F401
    except ImportError:
        print("  (skipped: no torch)")
        return
    with tempfile.TemporaryDirectory() as t:
        base, st, log1, log2, out = _fix_run(Path(t), 6, 128, OOA_TEST_EMPTY="1:1", OOA_TEST_SPIKE="2:1")
        assert st["fixes"] == list(T.FIXES) and st["finished"], st
        for log in (log1, log2):
            steps = re.findall(r"^step (\d+) \(.*?\| lrm: ([0-9.]+)", log, re.M)
            assert [int(s) for s, _ in steps] == [1, 2, 3], steps                 # exactly the chunk's 3 steps
            assert float(steps[-1][1]) > 0, steps                                  # the last step still learns
            assert T.WTE_MARK + ": step 3 | max |wte|" in log, log[-2000:]
        assert "OOA EMPTY step 00001: micro-batch 1 has no target token" in log1, log1[-3000:]
        assert T.SKIP_MARK + " step 00001: no micro-batch had a target token" in log1
        assert "steps with clipped gradients: " in log1 and "steps with clipped gradients: 0" not in log1
        assert "loss: nan" not in log1 + log2 and T.NAN_MARK not in log1 + log2
        d8 = base / "chatsft_checkpoints" / SC.base_tag(base)
        assert T.check_model_dir(d8) == (6, [])


def test_tiny_cpu_run_float16_scaler_and_embedding_lr():
    """float16 (as on the T4; here on the CPU): the embedding lr is lowered to FP16_EMBEDDING_LR in effect, the
    GradScaler starts at FP16_INIT_SCALE, its state is saved in the chunk's meta and chunk 2 continues from it."""
    if not NANO or not Path(NANO, "scripts/chat_sft.py").exists():
        print("  (skipped: set NANOCHAT_DIR to the pinned nanochat)")
        return
    try:
        import torch  # noqa: F401
    except ImportError:
        print("  (skipped: no torch)")
        return
    with tempfile.TemporaryDirectory() as t:
        base, st, log1, log2, out = _fix_run(Path(t), 4, 256, dtype="float16")
        assert "OOA fp16: embedding lr" in log1 and "OOA fp16: embedding lr" in log2, log1[-3000:]
        m = re.search(r"OOA fp16: embedding lr \S+ -> \S+ \(effective \S+ -> ([0-9.]+),", log1)
        assert m and abs(float(m.group(1)) - T.FP16_EMBEDDING_LR) < 1e-3, log1[-3000:]
        assert f"GradScaler starts at scale {T.FP16_INIT_SCALE:g}" in log1, log1[-3000:]
        assert "GradScaler continues at scale" in log2, log2[-3000:]
        d8 = base / "chatsft_checkpoints" / SC.base_tag(base)
        meta = json.loads((d8 / "meta_000004.json").read_text(encoding="utf-8"))
        assert meta["compute_dtype"] == "float16" and meta["ooa_scaler"]["scale"] >= T.SCALE_FLOOR


# ------------------------------------------------------------------------------------------- several GPUs
TODAY_GPU = ("py -m scripts.chat_sft_ooa --max-seq-len=4096 --device-batch-size=1 --total-batch-size=32768 "
             "--num-iterations=2001 --eval-every=250 --eval-tokens=786432 --chatcore-every=-1 --run=dummy "
             "--init-lr-frac=0.040000 --warmdown-ratio=1.000000 --final-lr-frac=1.000000 --model-tag=d8 "
             "--model-step=20000 --load-optimizer=1 --embedding-lr=0.3")
TODAY_CPU = ("py -m scripts.chat_sft_ooa --max-seq-len=4096 --device-batch-size=2 --total-batch-size=32768 "
             "--num-iterations=1000 --eval-every=100 --eval-tokens=65536 --chatcore-every=-1 --run=dummy "
             "--init-lr-frac=0.040000 --warmdown-ratio=0.500000 --final-lr-frac=0.000000 --model-tag=d8 "
             "--model-step=20000 --load-optimizer=0 --embedding-lr=0.3 --device-type=cpu")


def _cmd(world=None, **kw):
    a = dict(python="py", seq=4096, device_batch=1, tokens_per_step=32768, steps_k=250, span=(0.04, 1.0, 1.0),
             from_step=20000, load_optimizer=True, base_lrs={"embedding_lr": 0.3}, eval_every=250, device_type=None,
             model_tag="d8", exact=True, eval_rows=192)
    a.update(kw)
    return SC.chunk_command(**a, **({} if world is None else {"world": world}))


def test_chunk_command_one_gpu_is_todays_and_two_gpus_keep_the_global_batch():
    # one GPU: byte for byte the command the runs before multi-GPU support used (recorded from that code)
    assert " ".join(_cmd()) == TODAY_GPU and " ".join(_cmd(world=1)) == TODAY_GPU
    cpu = dict(device_batch=2, span=(0.04, 0.5, 0.0), load_optimizer=False, eval_every=100, device_type="cpu",
               exact=False, eval_rows=None)
    assert " ".join(_cmd(**cpu)) == TODAY_CPU and " ".join(_cmd(world=1, **cpu)) == TODAY_CPU
    # two GPUs: python -m torch.distributed.run, the same module and the same tokens per step
    c = _cmd(world=2)
    assert c[:6] == ["py", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "-m"]
    assert c[6] == "scripts.chat_sft_ooa" and "torchrun" not in " ".join(c)
    f = dict(x[2:].split("=", 1) for x in c if x.startswith("--") and "=" in x and x != "--nproc_per_node=2")
    assert f["total-batch-size"] == "32768" and f["device-batch-size"] == "1"
    # nanochat: grad accumulation = total / (device batch x window x world) = 4 per GPU; --num-iterations counts each
    # rank's micro-batches: 250 steps x 4 + 1 (steps_exact), and _ooa_k = (n - 1) // accum = 250 steps
    accum = 32768 // (1 * 4096 * 2)
    assert accum == 4 and f["num-iterations"] == str(250 * accum + 1) and (int(f["num-iterations"]) - 1) // accum == 250
    # the validation reads the same 192 rows in all: 96 per GPU
    assert f["eval-tokens"] == str(4096 * 192) and int(f["eval-tokens"]) // (1 * 4096 * 2) == 96
    # rows rounded up to whole passes of every GPU; at least one pass
    g = dict(x[2:].split("=", 1) for x in _cmd(world=2, device_batch=2, eval_rows=5) if x.startswith("--eval-tokens"))
    assert int(g["eval-tokens"]) == 4096 * 8
    g = dict(x[2:].split("=", 1) for x in _cmd(world=2, eval_rows=None, exact=False) if x.startswith("--") and "=" in x)
    assert g["eval-tokens"] == str(4096 * 8) and g["num-iterations"] == str(250 * 4)
    # the divisibility rule counts the GPUs
    _cmd(world=4, device_batch=2)                                    # 32768 = 4096 x 2 x 4: one pass each
    for bad in (dict(world=3), dict(world=4, device_batch=4)):
        try:
            _cmd(**bad)
            raise AssertionError("must refuse " + str(bad))
        except ValueError as ex:
            assert "whole number of passes" in str(ex)


def test_ddp_env_and_failure_lines():
    env = {"A": "1"}
    assert SC.ddp_env(env, 1) == {"A": "1"}                              # one GPU: nothing added
    e2 = SC.ddp_env({"A": "1", "OOA_NCCL_TIMEOUT": "120"}, 2)
    assert e2["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1" and e2["OOA_NCCL_TIMEOUT"] == "120"   # an outside value wins
    assert "NCCL_P2P_DISABLE" not in e2
    assert SC.ddp_env({}, 2)["OOA_NCCL_TIMEOUT"] == str(T.DDP_TIMEOUT)
    for line in ("torch.distributed.DistBackendError: NCCL error in: ProcessGroupNCCL.cpp:1970, unhandled cuda error",
                 "[rank1]:[E ProcessGroupNCCL.cpp:563] Watchdog caught collective operation timeout",
                 "  exitcode  : -9 (pid: 4242)", "RuntimeError: The server socket has failed to listen on any local "
                 "network address. port: 29400, useIpv6: 0, code: -98, name: EADDRINUSE, message: address already in use",
                 "AssertionError: AdamW reduce_scatter requires shape[0] (8193) divisible by world_size (2)"):
        assert SC.ddp_failure(["x\n", line + "\n"]) == line.strip()[:300], line
    for line in ("torch.distributed.elastic.multiprocessing.errors.ChildFailedError:",
                 "FileNotFoundError: [Errno 2] No such file or directory: 'val.jsonl'",
                 "torch.OutOfMemoryError: CUDA out of memory.", f"{T.NAN_MARK}: Validation bpb is not a number"):
        assert SC.ddp_failure([line]) is None, line


class _Proc:
    def __init__(self, lines, rc):
        self.stdout, self.rc, self.terminated = iter(lines), rc, False

    def poll(self):
        return self.rc

    def wait(self, timeout=None):
        return self.rc

    def terminate(self):
        self.terminated = True

    kill = terminate


def test_follow_names_a_multi_gpu_failure_only_before_the_first_step():
    import io
    nccl = "torch.distributed.DistBackendError: NCCL error: unhandled system error\n"
    w = {}
    assert SC.follow(_Proc(["loading\n", nccl], 1), io.StringIO(), [], 100, 0, w) == 1
    assert w.get("ddp_fail", "").startswith("torch.distributed.DistBackendError") and not w.get("steps")
    step = ("step 00001 (1.00%) | loss: 2.500000 | lrm: 1.00 | dt: 1500.00ms | tok/sec: 1 | mfu: 1.00 | epoch: 1 | "
            "total time: 0.01m\n")
    w = {}
    assert SC.follow(_Proc(["loading\n", step, nccl], 1), io.StringIO(), [], 100, 0, w) == 1
    assert w["steps"] == 1 and "ddp_fail" not in w                     # after the first step: not a start failure
    w = {}
    assert SC.follow(_Proc(["loading\n", nccl], 0), io.StringIO(), [], 100, 0, w) == 0 and "ddp_fail" not in w
    w = {}
    oom = "[rank1]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 304.00 MiB.\n"
    step = "step 00001 (1.00%) | loss: 0.5 | lrm: 1.00 | dt: 5400.00ms | tok/sec: 1\n"
    assert SC.follow(_Proc([step, oom], 1), io.StringIO(), [], 100, 0, w) == 1
    assert w["steps"] == 1 and w["oom"].startswith("[rank1]: torch.OutOfMemoryError")
    assert SC.DDP_ENV["TORCH_NCCL_AVOID_RECORD_STREAMS"] == "1"


def test_stop_process_ends_ranks_in_their_own_sessions():
    """torch.distributed.run starts each rank in its own session: stopping the launcher must stop them too."""
    if os.name == "nt":
        print("  (skipped on Windows: several GPUs are Linux only)")
        return
    import subprocess
    code = ("import subprocess, sys, time\n"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], start_new_session=True)\n"
            "print(c.pid, flush=True)\n"
            "time.sleep(120)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    child = int(p.stdout.readline())
    try:
        assert child in SC.process_tree(p.pid)
        SC.stop_process(p, grace=5)
        assert p.poll() is not None
        for _ in range(50):
            try:
                os.kill(child, 0)
            except OSError:
                break
            try:
                os.waitpid(child, os.WNOHANG)          # not our child: only to be safe on odd platforms
            except OSError:
                pass
            time.sleep(0.1)
            if Path(f"/proc/{child}/stat").exists() and ") Z" in Path(f"/proc/{child}/stat").read_text():
                break                                  # a zombie waiting for init: it has ended
        else:
            raise AssertionError("the rank in its own session is still running")
    finally:
        SC.kill_pids([child])
        p.kill()


def _put_ranks(d8, step, world, meta_world=None, ranks=None):
    put_model(d8, step, optim=None, meta={"step": step, **({"ooa_world": meta_world} if meta_world else {})})
    for r in (range(world) if ranks is None else ranks):
        (Path(d8) / f"optim_{step:06d}_rank{r}.pt").write_bytes(b"o")


def test_optimizer_state_loads_only_on_the_number_of_gpus_it_was_saved_on(monkeypatch=None):
    mp = monkeypatch or MP()
    mp.setattr(T, "nonfinite_tensors", fake_nonfinite)
    try:
        with tempfile.TemporaryDirectory() as t:
            one, two, half, rec = (Path(t) / n for n in ("one", "two", "half", "rec"))
            _put_ranks(one, 100, 1)                                # a one-GPU chunk (no "ooa_world" in its meta)
            _put_ranks(two, 100, 2, meta_world=2)                 # a two-GPU chunk
            _put_ranks(half, 100, 2, meta_world=2, ranks=[0])     # its rank-1 file did not come along
            _put_ranks(rec, 100, 2)                               # no meta record, the run state says 2
            assert SC.saved_world(one, 100) == (1, [0]) and SC.saved_world(two, 100) == (2, [0, 1])
            assert SC.saved_world(rec, 100, recorded=2) == (2, [0, 1])
            load, why = SC.optimizer_choice(one, 100)
            assert load and "finite: loaded" in why                 # one GPU as before
            assert SC.optimizer_choice(one, 100, world=1) == (load, why)
            load, why = SC.optimizer_choice(one, 100, world=2)
            assert not load and "split over 1 GPU(s)" in why and "runs on 2" in why and "fresh" in why
            load, why = SC.optimizer_choice(two, 100, world=1)
            assert not load and "split over 2 GPU(s)" in why and "runs on 1" in why
            load, why = SC.optimizer_choice(two, 100, "load", world=1)    # --optimizer load cannot force it
            assert not load
            assert SC.optimizer_choice(two, 100, world=2)[0]
            load, why = SC.optimizer_choice(half, 100, world=2)
            assert not load and "incomplete" in why and "[0]" in why
            assert not SC.optimizer_choice(half, 100, world=1)[0]         # a shard is never loaded as a whole
            assert not SC.optimizer_choice(rec, 100, world=1, recorded=2)[0]
            assert SC.optimizer_choice(rec, 100, world=2, recorded=2)[0]
            (two / "optim_000100_rank1.pt").write_bytes(b"nan")
            load, why = SC.optimizer_choice(two, 100, world=2)
            assert not load and "rank1:" in why
    finally:
        if not monkeypatch:
            mp.restore()


def test_write_script_for_two_gpus():
    if not NANO or not Path(NANO, "scripts/chat_sft.py").exists():
        print("  (skipped: set NANOCHAT_DIR to the pinned nanochat)")
        return
    for arch in (None, T.ARCH_V7):
        with tempfile.TemporaryDirectory() as t:
            n2 = Path(t) / "nanochat"
            shutil.copytree(NANO, n2)
            kw = {"arch": arch} if arch else {}
            one = SC.write_script(n2, "/d", {"a.jsonl": 1.0}, 0, 3, True, HERE, T.FIXES, **kw).read_text(encoding="utf-8")
            one1 = SC.write_script(n2, "/d", {"a.jsonl": 1.0}, 0, 3, True, HERE, T.FIXES, world=1,
                                   **kw).read_text(encoding="utf-8")
            two = SC.write_script(n2, "/d", {"a.jsonl": 1.0}, 0, 3, True, HERE, T.FIXES, world=2,
                                  **kw).read_text(encoding="utf-8")
            assert one == one1 and T.DDP_MARK not in one
            compile(two, "chat_sft_ooa.py", "exec")
            assert two.index("dist.all_reduce(_ooa_ft, op=dist.ReduceOp.MAX)") < two.index("_ooa_json.dump(")
            assert two.count(T.DDP_MARK) >= 6 and ("_ooa_slot_sync()" in two) == (arch == T.ARCH_V7)


if __name__ == "__main__":
    import inspect
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(*([None] if "monkeypatch" in inspect.signature(fn).parameters else []))
                print("ok  ", name)
            except Exception as ex:                                   # noqa: BLE001
                failed += 1
                print("FAIL", name, type(ex).__name__, str(ex)[:800])
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)
