"""2-GPU scoring (gpu_shards.py, eval_pc.run_scoring, round3_suite --gpus) with a fake scorer process: no torch, no
GPU. Checks: the one-GPU path is the old command and never looks for GPUs; shards are disjoint and complete; the
merged answer file equals one process's (same keys, same order, same bytes); answers do not depend on N; a session
cut mid-score continues with another N (2 -> 1, 1 -> 2); a crashed worker stops the score (never finished).
Run: python training/local/test_gpu_shards.py   (or python -m pytest)"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA = TRAINING.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
import eval_pc as E           # noqa: E402
import gpu_shards as G        # noqa: E402

# A scorer like eval_pc score: resumes from --out, answers each row (the answer depends on the request and its own
# seed only), writes the whole dict after each one (indent 1). FAKE_LIMIT: answers at most that many (the time
# limit, exit 0); FAKE_CRASH: exits 3 on that request id; FAKE_LOG: appends what it ran with.
WORKER = r'''
import hashlib, json, os, sys
from pathlib import Path
a = sys.argv
def arg(k):
    return a[a.index(k) + 1]
rows = json.loads(Path(arg("--rows")).read_text(encoding="utf-8"))
out_f = Path(arg("--out"))
out = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
log = os.environ.get("FAKE_LOG")
if log:
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"cvd": os.environ.get("CUDA_VISIBLE_DEVICES"), "threads": arg("--threads"),
                            "name": arg("--name"), "n": sum(1 for r in rows if r[0] not in out), "gpus": os.environ.get("OOA_GPUS")}) + "\n")
limit = int(os.environ.get("FAKE_LIMIT", "0") or 0)
made = 0
for rid, label, row in rows:
    if rid in out:
        continue
    if limit and made >= limit:
        break
    if os.environ.get("FAKE_CRASH") == rid:
        sys.exit(3)
    seed = 1000 + int(os.environ.get("OOA_SEED_OFFSET", "0") or 0)
    h = hashlib.sha1(f"{row['prompt']}|{seed}".encode()).hexdigest()
    out[rid] = {"set": label, "right": int(h, 16) % 3 == 0, "verified": int(h, 16) % 2 == 0, "seconds": 1.0,
                "actions": [h[:6]], "stops": ["end"]}
    made += 1
    out_f.write_text(json.dumps(out, indent=1), encoding="utf-8")
sys.exit(0)
'''

FAKE_ENV = ("OOA_GPUS", "CUDA_VISIBLE_DEVICES", "FAKE_LIMIT", "FAKE_CRASH", "FAKE_LOG", "OOA_SEED_OFFSET")


def _rows(n=11):
    sets = ("set 1", "set 2", "composed")
    return [(f"{sets[i % 3]}:{i}", sets[i % 3], {"prompt": f"request number {i}", "must": []}) for i in range(n)]


class Env:
    """Set env vars for a block, restore after."""
    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in set(FAKE_ENV) | set(self.kw)}
        for k in FAKE_ENV:
            os.environ.pop(k, None)
        for k, v in self.kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        return self

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class FakeScorer:
    """eval_pc.score_cmd pointed at the fake worker (the head, i.e. the script, replaced; the arguments kept)."""
    def __init__(self, t):
        self.script = Path(t) / "fake_worker.py"
        self.script.write_text(WORKER, encoding="utf-8")

    def __enter__(self):
        self.saved = E.score_cmd
        real, script = E.score_cmd, self.script
        E.score_cmd = lambda head, *rest: real([str(script)], *rest)
        G._noted.clear()
        return self

    def __exit__(self, *exc):
        E.score_cmd = self.saved


def _model(t):
    root = Path(t) / "m"
    d8 = root / "chatsft_checkpoints" / "d8"
    d8.mkdir(parents=True)
    (d8 / "model_000005.pt").write_bytes(b"w" * 10)
    (d8 / "meta_000005.json").write_text("{}", encoding="utf-8")
    return root


def _score(t, rows, out, threads=4):
    return E.run_scoring(RPA, "suite 289", _model(t) if not (Path(t) / "m").exists() else Path(t) / "m",
                         Path(t) / "cat.jsonl", None, "context", rows, 5, 2, RPA / "platform", out, threads)


def _reference(t, rows):
    """One process answering every row: the bytes every other way must give."""
    ref = Path(t) / "ref" / "s289.json"
    ref.parent.mkdir()
    with Env():
        _score(t, rows, ref)
    return ref.read_bytes()


# ------------------------------------------------------------------------------------------------ unit
def test_shards_are_disjoint_complete_and_deterministic():
    ids = [f"r{i}" for i in range(11)]
    for n in (1, 2, 3, 4):
        sh = G.shard(ids, n)
        flat = [x for s in sh for x in s]
        assert sorted(flat) == sorted(ids) and len(flat) == len(set(flat)) == len(ids)
        assert all(s == [x for x in ids if x in s] for s in sh)        # each shard in the rows' order
        assert G.shard(ids, n) == sh
    assert G.shard(ids, 2) == [ids[0::2], ids[1::2]]
    rows = [(i, "s", {}) for i in ids + ["r3"]]                        # an id twice: answered once
    assert G.todo_ids(rows, {"r0": {}, "r5": {}}) == [i for i in ids if i not in ("r0", "r5")]


def test_one_gpu_asked_never_looks_for_gpus():
    def boom():
        raise AssertionError("nvidia-smi run")
    assert G.plan(None, {}, smi=boom) is None
    assert G.plan(None, {"OOA_GPUS": "1"}, smi=boom) is None
    assert G.plan(1, {"OOA_GPUS": "2"}, smi=boom) is None              # --gpus 1 wins over the env


def test_the_gpus_used():
    smi = lambda: ["GPU 0: Tesla T4 (UUID: GPU-a)", "GPU 1: Tesla T4 (UUID: GPU-b)"]   # noqa: E731
    one = lambda: ["GPU 0: NVIDIA GeForce RTX 4060 (UUID: GPU-c)"]                      # noqa: E731
    log = []
    assert G.plan(None, {"OOA_GPUS": "2"}, smi=smi) == ["0", "1"]
    assert G.plan("auto", {}, smi=smi) == ["0", "1"]
    assert G.plan(None, {"OOA_GPUS": "4"}, smi=smi) == ["0", "1"]       # at most what is there
    assert G.plan(None, {"OOA_GPUS": "2"}, smi=one, log=log.append) is None     # the PC: one GPU, one process
    assert G.plan(None, {"OOA_GPUS": "2"}, smi=lambda: [], log=log.append) is None   # no nvidia-smi
    assert G.plan(None, {"OOA_GPUS": "2", "CUDA_VISIBLE_DEVICES": "1,0"}, smi=one) == ["1", "0"]
    assert G.plan(None, {"OOA_GPUS": "2", "CUDA_VISIBLE_DEVICES": "0"}, smi=smi, log=log.append) is None
    assert G.plan(None, {"OOA_GPUS": "2", "CUDA_VISIBLE_DEVICES": ""}, smi=smi, log=log.append) is None
    assert G.plan(None, {"OOA_GPUS": "two"}, smi=smi, log=log.append) is None
    assert G.split_threads(4, 2, cpus=4) == 2 and G.split_threads(0, 2, cpus=4) == 2
    assert G.split_threads(1, 2, cpus=1) == 1 and G.split_threads(0, 3, cpus=4) == 1
    assert G.split_threads(2, 2, cpus=4) == 2          # Kaggle: round3_run's --threads 2, 4 cores -> 2 per worker
    assert G.split_threads(8, 2, cpus=4) == 4          # a larger --threads is kept


def test_merge_keeps_the_held_answers_first_then_the_rows_order():
    rows = _rows(6)
    ids = [r[0] for r in rows]
    done = {ids[4]: {"x": 4}, "other": {"x": -1}}
    shards = [{ids[2]: {"x": 2}, ids[0]: {"x": 0}}, {ids[5]: {"x": 5}, ids[1]: {"x": 1}, ids[4]: {"x": 99}}]
    merged, added = G.merge(done, rows, shards)
    assert list(merged) == [ids[4], "other", ids[0], ids[1], ids[2], ids[5]] and added == 4
    assert merged[ids[4]] == {"x": 4}                                   # a held answer is never replaced


# ------------------------------------------------------------------------------------------------ eval_pc
def test_the_one_gpu_path_runs_the_old_command():
    calls = []

    def run(cmd, env=None):
        calls.append((cmd, env))
        return subprocess.CompletedProcess(cmd, 0)
    saved = (E.subprocess.run, G.nvidia_smi)
    E.subprocess.run = run
    G.nvidia_smi = lambda: (_ for _ in ()).throw(AssertionError("looked for GPUs"))
    try:
        with tempfile.TemporaryDirectory() as t, Env():
            out = Path(t) / "s289.json"
            root = _model(t)
            E.run_scoring(RPA, "suite 289", root, "cat", "ex", "context", _rows(3), 5, 2, "plat", out, 4)
            assert not (Path(t) / "s289.shards").exists()
    finally:
        E.subprocess.run, G.nvidia_smi = saved
    assert len(calls) == 1
    cmd, env = calls[0]
    rows_f = out.with_suffix(".rows.json")
    assert cmd == [sys.executable, "-u", str(HERE / "eval_pc.py"), "score", "--rpa", str(RPA), "--name", "suite 289",
                   "--model-root", str(root), "--catalog", "cat", "--examples", "ex", "--format", "context",
                   "--rows", str(rows_f), "--minutes", "5", "--retries", "2", "--platform", "plat",
                   "--out", str(out), "--threads", "4"]
    assert env == dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")


def test_two_gpus_write_the_same_file_as_one():
    rows = _rows(11)
    with tempfile.TemporaryDirectory() as t, FakeScorer(t):
        ref = _reference(t, rows)
        log = Path(t) / "workers.jsonl"
        out = Path(t) / "two" / "s289.json"
        out.parent.mkdir()
        with Env(OOA_GPUS=2, CUDA_VISIBLE_DEVICES="0,1", FAKE_LOG=log):
            res = _score(t, rows, out, threads=4)
        assert out.read_bytes() == ref and list(res) == [r[0] for r in rows]
        assert json.loads(out.with_suffix(".rows.json").read_text()) == json.loads(json.dumps(rows))
        assert not (Path(t) / "two" / "s289.shards").exists()
        ran = [json.loads(l) for l in log.read_text().splitlines()]
        assert sorted(r["cvd"] for r in ran) == ["0", "1"] and all(r["threads"] == "2" for r in ran)
        assert sorted(r["n"] for r in ran) == [5, 6] and all(r["gpus"] == "1" for r in ran)
        assert all(r["name"].startswith("suite 289 [gpu ") for r in ran)
        # nothing left to answer: no worker starts
        log.unlink()
        with Env(OOA_GPUS=2, CUDA_VISIBLE_DEVICES="0,1", FAKE_LOG=log):
            _score(t, rows, out)
        assert not log.exists() and out.read_bytes() == ref


def test_a_capped_two_gpu_run_continues_on_one_gpu_and_back():
    rows = _rows(11)
    with tempfile.TemporaryDirectory() as t, FakeScorer(t):
        ref = _reference(t, rows)
        out = Path(t) / "cut" / "s289.json"
        out.parent.mkdir()
        with Env(OOA_GPUS=2, CUDA_VISIBLE_DEVICES="0,1", FAKE_LIMIT=2):   # the --minutes cap: 2 answers each
            res = _score(t, rows, out)
        assert list(res) == [r[0] for r in rows[:4]]                       # r0 r2 | r1 r3, folded in order
        with Env(FAKE_LIMIT=3):                                             # next session: one GPU, capped again
            res = _score(t, rows, out)
        assert len(res) == 7
        with Env(OOA_GPUS=2, CUDA_VISIBLE_DEVICES="0,1"):                   # and two GPUs to the end
            _score(t, rows, out)
        assert out.read_bytes() == ref


def test_a_session_cut_mid_score_keeps_the_workers_answers_for_any_n():
    rows = _rows(11)
    with tempfile.TemporaryDirectory() as t, FakeScorer(t):
        ref = _reference(t, rows)
        for n_after in (1, 2):
            out = Path(t) / f"killed{n_after}" / "s289.json"
            out.parent.mkdir()
            # a 2-GPU scoring whose parent was killed: the workers' files are there, never folded
            with Env(OOA_GPUS=2, CUDA_VISIBLE_DEVICES="0,1", FAKE_LIMIT=3):
                class Killed(Exception):
                    pass
                saved, calls = G.fold, []

                def no_fold(*a, **k):                # run_scoring's first fold runs; run_sharded's never comes
                    calls.append(1)
                    if len(calls) == 1:
                        return saved(*a, **k)
                    raise Killed()
                G.fold = no_fold
                try:
                    _score(t, rows, out)
                except Killed:
                    pass
                finally:
                    G.fold = saved
            sd = Path(t) / f"killed{n_after}" / "s289.shards"
            assert sd.is_dir() and not out.exists()
            got = {}
            for f in sd.glob("answers_*.json"):
                got.update(json.loads(f.read_text()))
            assert len(got) == 6
            log = Path(t) / f"log{n_after}.jsonl"
            env = dict(OOA_GPUS=2, CUDA_VISIBLE_DEVICES="0,1") if n_after == 2 else {}
            with Env(FAKE_LOG=log, **env):
                res = _score(t, rows, out)
            assert out.read_bytes() == ref and not sd.exists() and len(res) == 11
            ran = [json.loads(l) for l in log.read_text().splitlines()]
            assert sum(r["n"] for r in ran) == 5                        # only the 5 never answered were left to answer


def test_a_worker_file_cut_mid_write_is_reported_and_the_answer_file_is_atomic():
    rows = _rows(4)
    ids = [r[0] for r in rows]
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "s.json"
        sig = {"mode": "score"}
        sd = G.shard_dir(out)
        sd.mkdir()
        (sd / G.SIG_FILE).write_text(json.dumps(sig), encoding="utf-8")
        (sd / "answers_0.json").write_text(json.dumps({ids[0]: {"x": 0}, ids[2]: {"x": 2}}, indent=1)[:-5],
                                           encoding="utf-8")
        (sd / "answers_1.json").write_text(json.dumps({ids[1]: {"x": 1}}, indent=1), encoding="utf-8")
        log = []
        res = G.fold(out, rows, sig, log=log.append)
        assert list(res) == [ids[1]] and any("answers_0.json could not be read" in m for m in log)
        # eval_pc's scorer replaces its answer file in one step (same text as before), no temp file left behind
        E.save_answers(out, {"a": {"x": 1}})
        assert out.read_text(encoding="utf-8") == json.dumps({"a": {"x": 1}}, indent=1)
        assert sorted(p.name for p in Path(t).iterdir()) == ["s.json"]


def test_answers_of_another_scoring_are_not_folded():
    rows = _rows(4)
    with tempfile.TemporaryDirectory() as t, FakeScorer(t):
        out = Path(t) / "s289.json"
        sd = Path(t) / "s289.shards"
        sd.mkdir()
        (sd / G.SIG_FILE).write_text(json.dumps({"mode": "score", "name": "other"}), encoding="utf-8")
        (sd / "answers_0.json").write_text(json.dumps({rows[0][0]: {"set": "x", "right": True}}), encoding="utf-8")
        with Env():
            res = _score(t, rows, out)
        assert res[rows[0][0]]["set"] == rows[0][1] and not sd.exists()


def test_a_crashed_worker_stops_the_score_and_keeps_the_answers():
    rows = _rows(11)
    with tempfile.TemporaryDirectory() as t, FakeScorer(t):
        ref = _reference(t, rows)
        out = Path(t) / "crash" / "s289.json"
        out.parent.mkdir()
        with Env(OOA_GPUS=2, CUDA_VISIBLE_DEVICES="0,1", FAKE_CRASH=rows[5][0]):   # shard 1: r1 r3 | r5 crashes
            try:
                _score(t, rows, out)
                raise AssertionError("no stop")
            except E.ScoringStopped as e:
                assert "exit 3" in str(e.code)
        got = json.loads(out.read_text())
        assert set(got) == {r[0] for r in rows} - {r[0] for r in rows[5::2]}       # shard 0 all, shard 1 up to r5
        assert not (Path(t) / "crash" / "s289.shards").exists()
        with Env(OOA_GPUS=2, CUDA_VISIBLE_DEVICES="0,1"):
            _score(t, rows, out)
        assert json.loads(out.read_text()) == json.loads(ref)


def test_eval_pc_gpus_flag_sets_the_env_only_when_given():
    seen = []
    saved = E.compare_main
    E.compare_main = lambda a: seen.append(os.environ.get("OOA_GPUS")) or 0
    try:
        with Env():
            E.main(["--run-state", "x"])
            E.main(["--run-state", "x", "--gpus", "2"])
    finally:
        E.compare_main = saved
    assert seen == [None, "2"]


# ------------------------------------------------------------------------------------------------ round3_suite
def test_round3_suite_gpus_and_the_oracle_command():
    import round3_suite as S
    import score_split as SS
    seen = []
    saved = S.selfcheck_main
    S.selfcheck_main = lambda a: seen.append(os.environ.get("OOA_GPUS")) or 0
    try:
        with Env():
            S.main(["selfcheck", "--pack", "p", "--out", "o"])
            S.main(["selfcheck", "--pack", "p", "--out", "o", "--gpus", "2"])
            assert os.environ.get("OOA_GPUS") is None                   # restored
    finally:
        S.selfcheck_main = saved
    assert seen == [None, "2"]
    # the oracle set runs score_split's oracle scorer with the argv score_split.run_oracle_scoring runs
    calls = []

    def run(cmd, env=None):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)
    saved = (E.subprocess.run, SS.subprocess.run)
    E.subprocess.run = SS.subprocess.run = run
    try:
        with tempfile.TemporaryDirectory() as t, Env():
            jobs = Path(t) / "jobs.json"
            args = (RPA, "suite oracle", Path(t) / "m", "cat", None, "context", _rows(2), 5, 2, "plat",
                    Path(t) / "oracle.json", 4)
            SS.run_oracle_scoring(*args, jobs)
            E.run_scoring(*args, head=S.oracle_head(SS, jobs))
    finally:
        E.subprocess.run, SS.subprocess.run = saved
    assert len(calls) == 2 and calls[0] == calls[1]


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
