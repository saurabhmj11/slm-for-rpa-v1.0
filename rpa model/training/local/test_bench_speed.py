"""bench_speed.py without a model: configurations, numbers, the table, the sample, a stand-in child process and the
whole run with stand-in configurations (a failed one included). Run: python -m pytest test_bench_speed.py"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_speed as B          # noqa: E402

RPA = HERE.parent.parent


def test_configurations_set_every_switch():
    base = {"OOA_INT8": "1", "OOA_LOOKUP": "1", "OOA_LOOKUP_K": "8", "OOA_THREADS": "3", "PATH": "x",
            "OOA_STEADY": "0", "OOA_INT8_HEAD": "0", "OOA_SELFCHECK_PAIRS": "p.json", "OOA_SEED_OFFSET": "3"}
    env = B.apply_env(base, B.config_env("baseline", 4, 8))
    assert env["OOA_INT8"] == "0" and env["OOA_LOOKUP"] == "0" and "OOA_THREADS" not in env   # nothing leaks in
    assert not [k for k in B.CLEARED if k in env] and "OOA_LOOKUP_K" not in env
    assert env["OOA_STEADY"] == "1" and env["OOA_CACHE_SIZE"] == "0" and env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["PATH"] == "x"
    allin = B.apply_env(base, B.config_env("all", 6, 5), device="cuda", steady=False)
    assert (allin["OOA_INT8"], allin["OOA_LOOKUP"], allin["OOA_LOOKUP_K"], allin["OOA_THREADS"]) == ("1", "1", "5", "6")
    assert "OOA_STEADY" not in allin and "CUDA_VISIBLE_DEVICES" not in allin
    assert B.config_env("threads", 4, 8)["OOA_THREADS"] == "4" and B.config_env("int8", 4, 8)["OOA_INT8"] == "1"
    assert B.config_env("lookup", 4, 8)["OOA_LOOKUP_K"] == "8" and B.config_env("lookup", 4, 8)["OOA_LOOKUP"] == "1"
    assert set(B.ORDER) == set(B.LABELS)
    assert B.physical_cores() >= 1


def test_configurations_really_switch_decoding_and_threads(monkeypatch):
    """What the decoder and NanochatLocal read from each configuration's environment: copy decoding on exactly in
    'lookup' and 'all' (constrained.lookup_k), threads set only in 'threads' and 'all' (quantize.cpu_threads), so
    baseline is PyTorch's own thread count."""
    sys.path.insert(0, str(RPA / "assistant"))
    import constrained as C
    import quantize as Q
    for name in B.ORDER:
        # a shell OOA_LOOKUP_INT8=1 never leaks into the other configurations; "all" opts in (its label)
        env = B.apply_env({"OOA_LOOKUP": "1", "OOA_THREADS": "9", "OOA_LOOKUP_INT8": "1"}, B.config_env(name, 3, 8))
        assert ("OOA_LOOKUP_INT8" in env) == (name == "all"), name
        for k in ("OOA_INT8", "OOA_LOOKUP", "OOA_LOOKUP_K", "OOA_LOOKUP_INT8", "OOA_THREADS"):
            monkeypatch.delenv(k, raising=False)
            if k in env:
                monkeypatch.setenv(k, env[k])
        k = C.lookup_k("cpu", int8=env.get("OOA_INT8") == "1")
        assert k == (8 if name in ("lookup", "all") else 0), name
        n, _ = Q.cpu_threads()
        assert n == (3 if name in ("threads", "all") else None), name


def test_numbers():
    assert B.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90) == 9
    assert B.percentile([5], 90) == 5
    base = [{"id": "a", "set": "set 1", "seconds": 10, "tokens": 100, "verified": True, "answer": "x"},
            {"id": "b", "set": "composed", "seconds": 20, "tokens": 300, "verified": True, "answer": "y", "jobs": 2},
            {"id": "c", "set": "set 1", "seconds": 30, "tokens": 100, "verified": False, "answer": "z"}]
    fast = [dict(r, seconds=r["seconds"] / 4) for r in base]
    fast[2]["answer"] = "other"
    s0 = B.summarize(base, ["a", "b"])
    assert s0["median_s"] == 15 and s0["tokens_per_s"] == round(400 / 30, 1) and s0["two_job_n"] == 1
    s = B.summarize(fast, ["a", "b", "c"], base)
    assert s["same_answers"] == 2 and s["same_of"] == 3 and s["speedup"] == 4.0 and s["verified"] == 2
    assert s["under_gate"] == 1 and s["two_job_median_s"] == 5
    assert B.summarize([], ["a"]) == {"answered": 0, "compared": 0}
    ans = B.answer_id({"verified": True, "flow": "{}"})
    assert ans == B.answer_id({"verified": True, "flow": "{}"}) != B.answer_id({"question": "{}"})
    assert B.tokens_of({"attempts": [{"tokens": 5}, {"tokens": None}, "x", {"x": 1}]}) == 5


def test_best_needs_the_same_answers():
    def c(med, same, of):
        return {"summary": {"compared": of, "median_s": med, "same_answers": same, "same_of": of}}
    cfg = {"baseline": {"summary": {"compared": 20, "median_s": 12.0}}, "int8": c(4.0, 15, 20), "lookup": c(8.0, 20, 20),
           "all": {"summary": {"compared": 0}}}
    assert B.pick_best(cfg) == "lookup"                 # int8 is faster but changes a quarter of the answers
    assert B.pick_best(cfg, min_same=0.7) == "int8"
    assert B.pick_best({}) is None


def test_sample_adds_composed_requests():
    rows = B.sample(RPA, 2, 3)
    ids = [r[0] for r in rows]
    assert len(ids) == len(set(ids))
    composed = [r for r in rows if r[1] == "composed"]
    assert len(composed) == 2 + 3 and all("prompt" in r[2] for r in rows)
    assert B.sample(RPA, 2, 0) == rows[:len(rows) - 3]


def test_child_protocol_with_a_stand_in(tmp_path, monkeypatch):
    script = tmp_path / "fake_child.py"
    script.write_text(
        "import json, sys\n"
        "out = sys.argv[sys.argv.index('--out') + 1]\n"
        "rows = json.load(open(sys.argv[sys.argv.index('--rows') + 1]))\n"
        "with open(out, 'w') as f:\n"
        "    for rid, label, row in rows:\n"
        "        f.write(json.dumps({'id': rid, 'set': label, 'seconds': 1.5, 'tokens': 30, 'verified': True,"
        " 'answer': 'a'}) + '\\n')\n"
        "print('loading the model')\n"
        "print('SPEED ' + json.dumps({'threads': 4, 'answered': len(rows)}))\n"
        "sys.exit(int(sys.argv[sys.argv.index('--minutes') + 1].split('.')[0]) == 7)\n", encoding="utf-8")
    rows_file = tmp_path / "rows.json"
    rows_file.write_text(json.dumps([["set 1:0", "set 1", {"prompt": "p"}], ["set 1:1", "set 1", {"prompt": "q"}]]))
    monkeypatch.setattr(B, "child_cmd", lambda a, rf, m, out: [sys.executable, str(script), "--rows", str(rf),
                                                              "--minutes", f"{m:.2f}", "--out", str(out)])
    a = SimpleNamespace(out=str(tmp_path), rpa=str(RPA), device="cpu")
    facts, rows, err = B.run_child(a, "baseline", rows_file, 1, {**B.apply_env({}, {}), "PATH": ""})
    assert err is None and facts == {"threads": 4, "answered": 2} and [r["id"] for r in rows] == ["set 1:0", "set 1:1"]
    facts, rows, err = B.run_child(a, "int8", rows_file, 7, {})              # exits 1: rows kept, error said
    assert err.startswith("exit 1") and len(rows) == 2


def test_whole_run_writes_the_report(tmp_path, monkeypatch):
    seen = []

    def fake(a, name, rows_file, minutes, env):
        seen.append((name, env.get("OOA_INT8"), env.get("OOA_LOOKUP_K"), env.get("OOA_THREADS")))
        rows = json.loads(Path(rows_file).read_text(encoding="utf-8"))
        if name == "lookup":
            return None, [], "exit 1: no lookup decoding in this code"
        speed = {"baseline": 1.0, "threads": 0.8, "int8": 0.5, "all": 0.25}[name]
        keep = rows if name != "int8" else rows[:-1]          # stopped early: one request fewer
        return {"threads": 4}, [{"id": r[0], "set": r[1], "seconds": 10 * speed, "tokens": 50, "verified": True,
                                 "answer": "same"} for r in keep], None
    monkeypatch.setattr(B, "run_child", fake)
    out = tmp_path / "speed"
    assert B.main(["--rpa", str(RPA), "--per-set", "1", "--composed", "1", "--threads", "4", "--out", str(out),
                   "--minutes", "10"]) == 0
    assert [s[0] for s in seen] == list(B.ORDER)
    assert seen[0][1:] == ("0", None, None) and seen[-1][1:] == ("1", "8", "4")
    rep = json.loads((out / B.RESULTS).read_text(encoding="utf-8"))
    n = rep["requests"]
    assert rep["compared"] == n - 1                          # only what every configuration answered
    assert rep["configs"]["all"]["summary"]["speedup"] == 4.0 and rep["best"] == "all"
    assert rep["configs"]["lookup"]["error"].startswith("exit 1")
    text = (out / B.TABLE).read_text(encoding="utf-8")
    assert "int8+lookup+threads" in text and "no answers" in text and "MEETS the 3 s gate" in text
    assert "WARNING: int8+lookup+threads ran WITHOUT copy decoding" in text     # the stand-in reports no lookup_k
    assert json.loads((out / "requests.json").read_text(encoding="utf-8"))


def test_unknown_configuration_is_refused(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        B.main(["--configs", "warp", "--out", str(tmp_path)])


def test_score_uses_the_scorer_with_each_configuration(tmp_path, monkeypatch):
    import os
    import eval_pc as E
    calls = []

    def fake_scoring(rpa, name, root, cat, ex, fmt, rows, minutes, retries, platform, out, threads=0, head=None):
        calls.append((name, os.environ.get("OOA_INT8"), os.environ.get("OOA_LOOKUP_K"), os.environ.get("OOA_THREADS"),
                      threads, os.environ.get("OOA_STEADY"), os.environ.get("OOA_LOOKUP")))
        if "all" in name:
            raise E.ScoringStopped(name, 1, 1)                # stopped after one answer: kept and compared
        res = {r[0]: {"set": r[1], "right": True, "verified": True} for r in rows[:2 if "all" in name else 3]}
        Path(out).write_text(json.dumps(res), encoding="utf-8")
        return res
    monkeypatch.setattr(E, "run_scoring", fake_scoring)
    monkeypatch.setenv("OOA_INT8", "1")
    monkeypatch.delenv("OOA_STEADY", raising=False)
    a = SimpleNamespace(score_per_set=1, score_minutes=5, device="cpu", app_limits=False)
    out = B.score(a, ["baseline", "all"], RPA, tmp_path, 4, 8)
    # steady scoring (as the reference 289 score), lookup really off / on
    assert calls[0][1:] == ("0", None, None, 0, "1", "0") and calls[1][1:] == ("1", "8", "4", 4, "1", "1")
    assert "OOA_STEADY" not in os.environ
    assert out["baseline"]["right"] == 3 and out["all"]["error"].startswith("scoring")
    assert os.environ["OOA_INT8"] == "1"                     # the parent's environment is put back
    calls.clear()
    B.score(SimpleNamespace(score_per_set=1, score_minutes=5, device="cpu", app_limits=True), ["baseline"], RPA,
            tmp_path, 4, 8)
    assert calls[0][5] is None                               # --app-limits: the app's clock limits


def test_speed_kit_script_and_build_kit_agree():
    import re
    sys.path.insert(0, str(HERE / "launch"))
    import build_kit as K
    name, docs = K.KITS["speed"]
    assert name == "speed_kit" and all((HERE / "launch" / d).exists() for d in docs)
    put = {p.relative_to(K.RPA).as_posix() for p in K.files()}
    assert not [f for f in K.NEEDS["speed"] if f not in put]
    ps1 = (HERE / "launch" / "RUN_SPEED.ps1").read_text(encoding="utf-8")
    assert "training\\local\\bench_speed.py" in ps1 and "speed_results" in ps1 and "bench_speed\\.py" in ps1
    flags = set(re.findall(r'"(--[a-z0-9-]+)"', ps1))
    src = (HERE / "bench_speed.py").read_text(encoding="utf-8")
    known = set(re.findall(r'add_argument\("(--[a-z0-9-]+)"', src))
    assert flags and flags <= known, flags - known
    readme = (HERE / "launch" / "READ_ME_SPEED.txt").read_text(encoding="utf-8")
    assert "RUN_SPEED.ps1" in readme and "speed_results.zip" in readme and "speed_kit" in readme
