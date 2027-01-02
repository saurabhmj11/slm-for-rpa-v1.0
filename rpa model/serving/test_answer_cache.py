"""The answer cache of /v1/chat/completions (ooa_server.AnswerCache): the same request again is answered from memory,
anything that changes the answer misses, only finished verified flows are kept, feedback that rejects or edits an
answer drops it, the JSONL file survives a restart.
Run: OOA_PLATFORM=PLATFORM_REPO python -m pytest test_answer_cache.py   (needs jsonschema)"""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ooa_server as S                       # noqa: E402
import test_layers as TL                     # noqa: E402

pytestmark = pytest.mark.skipif(not TL.PLATFORM, reason="needs the platform repo (OOA_PLATFORM)")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in (S.CACHE_SIZE_ENV, S.CACHE_FILE_ENV, "OOA_INT8", "OOA_LOOKUP", "OOA_LOOKUP_K", "OOA_THREADS"):
        monkeypatch.delenv(k, raising=False)


def counting(answer=None):
    return TL.Scripted(answer or (lambda req, p, a: TL.plan_answer(TL.CSV_TO_EXCEL)))


def ask(router, text, **extra):
    return S.chat_completion(router, {"messages": [{"role": "user", "content": text}], **extra})


def test_same_request_is_answered_from_the_cache():
    m = counting()
    r = TL.router(m)
    code, first = ask(r, TL.CSV_REQ)
    assert code == 200 and first["ooa"]["verified"] and "cached" not in first["ooa"]
    calls = len(m.prompts)
    code, again = ask(r, "  " + TL.CSV_REQ.replace(" ", "   ") + "\n")      # white space does not matter
    assert code == 200 and again["ooa"]["cached"] is True and len(m.prompts) == calls
    assert again["choices"][0]["message"]["content"] == first["choices"][0]["message"]["content"]
    assert r.answer_cache.stats()["hits"] == 1


def test_what_changes_the_answer_misses(monkeypatch):
    m = counting()
    r = TL.router(m)
    ask(r, TL.CSV_REQ)
    n = len(m.prompts)
    ask(r, TL.CSV_REQ.lower())                         # case is kept: names and paths can depend on it
    assert len(m.prompts) > n
    n = len(m.prompts)
    ask(r, TL.CSV_REQ, mode="fast")                    # another mode
    assert len(m.prompts) > n
    for env, value in (("OOA_INT8", "1"), ("OOA_LOOKUP_K", "8")):
        n = len(m.prompts)
        monkeypatch.setenv(env, value)
        ask(r, TL.CSV_REQ)
        assert len(m.prompts) > n, env
    n = len(m.prompts)
    monkeypatch.setenv("OOA_THREADS", "4")             # threads never change the answer: still a hit
    ask(r, TL.CSV_REQ)
    assert len(m.prompts) == n
    n = len(m.prompts)
    r.policy = S.replace(r.policy, context_k=5)        # a policy setting that changes answers
    ask(r, TL.CSV_REQ)
    assert len(m.prompts) > n
    n = len(m.prompts)
    r.policy = S.replace(r.policy, store_logs=False, log_dir="elsewhere")    # storage only: a hit
    ask(r, TL.CSV_REQ)
    assert len(m.prompts) == n


def test_model_and_variables_are_in_the_key():
    m = counting()
    m.info = {"version": "pack-a", "step": 100}
    r = TL.router(m)
    ask(r, TL.CSV_REQ)
    n = len(m.prompts)
    m.info = {"version": "pack-a", "step": 200}        # another checkpoint
    ask(r, TL.CSV_REQ)
    assert len(m.prompts) > n
    n = len(m.prompts)
    body = TL.studio_body(TL.CSV_REQ, json.dumps([{"name": "folder", "type": "String", "direction": "input"}]))
    S.chat_completion(r, body)                         # the open agent's variables
    assert len(m.prompts) > n


def test_failures_and_questions_are_never_cached():
    m = counting(lambda req, p, a: "not a flow at all")
    r = TL.router(m, local_retries=1)
    code, out = ask(r, TL.CSV_REQ)
    assert not out["ooa"]["verified"]
    n = len(m.prompts)
    ask(r, TL.CSV_REQ)
    assert len(m.prompts) > n and len(r.answer_cache.items) == 0
    code, out = S.chat_completion(r, TL.studio_body("Automate my work"))      # ask-first question
    assert out["ooa"]["result"]["status"] != "flow" and len(r.answer_cache.items) == 0


def test_answers_the_clock_cut_are_not_cached():
    ok = {"verified": True, "result": {"status": "flow"}, "attempts": [{"source": "local", "stop": "end"}]}
    assert S.cacheable(200, ok)
    assert not S.cacheable(500, ok)
    assert not S.cacheable(200, {**ok, "attempts": [{"source": "local", "stop": "time"}]})
    assert not S.cacheable(200, {**ok, "split_tries": [{"source": "split", "ok": False, "why": "out of time"}]})
    assert not S.cacheable(200, {**ok, "problems": [S.OUT_OF_TIME]})
    assert not S.cacheable(200, {**ok, "verified": False})
    assert not S.cacheable(200, {**ok, "result": {"status": "question"}})
    assert not S.cacheable(200, {**ok, "question": "Which folder?"})
    # the self-check skipped its rounds because its clock ran out (self_check.py: rep["stopped"] = "out of time")
    assert not S.cacheable(200, {**ok, "self_check": {"stopped": "out of time"}})


def test_stamp_covers_data_schema_and_nested_code(tmp_path, monkeypatch):
    r = TL.router(counting())
    base = S.cache_stamp(r)
    assert S.cache_stamp(r) == base
    # the flow schema and the rules are read from the platform: a change there is a new stamp
    plat = tmp_path / "plat"
    (plat / "contracts" / "flow-schema").mkdir(parents=True)
    (plat / "docs").mkdir()
    schema = plat / "contracts" / "flow-schema" / "flow.v1.json"
    schema.write_text("{}", encoding="utf-8")
    (plat / "docs" / "llms.txt").write_text("rules", encoding="utf-8")
    monkeypatch.setattr(r, "platform_path", str(plat), raising=False)
    s1 = S.cache_stamp(r)
    schema.write_text('{"a": 1}', encoding="utf-8")
    s2 = S.cache_stamp(r)
    assert s1 != s2
    # the self-check table the router loaded (also a repo fallback such as data/self_check_pairs.json)
    table = tmp_path / "pairs.json"
    table.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(r, "check_table_path", table, raising=False)
    s3 = S.cache_stamp(r)
    table.write_text('{"pairs": {}}', encoding="utf-8")
    assert S.cache_stamp(r) != s3


def test_reject_or_edit_feedback_evicts():
    m = counting()
    r = TL.router(m)
    for verdict, evicts in (("inserted", False), ("discarded", True), ("edited", True)):
        ask(r, TL.CSV_REQ)
        assert len(r.answer_cache.items) == 1
        body = {"request": TL.CSV_REQ + " ", "verdict": verdict, "flow": TL.CSV_TO_EXCEL}
        if verdict == "edited":
            body["edited_flow"] = TL.CSV_TO_EXCEL
        out = r.feedback(body)                         # store_logs off: not stored, but the cache still forgets
        assert out["stored"] is False
        assert len(r.answer_cache.items) == (0 if evicts else 1), verdict
    # the PC page's own verdicts and the older {prompt, accepted} shape
    ask(r, TL.CSV_REQ)
    assert S.forget_feedback(r, {"request": TL.CSV_REQ, "verdict": "accept"}) == 0
    assert S.forget_feedback(r, {"prompt": TL.CSV_REQ, "accepted": False}) == 1
    n = len(m.prompts)
    ask(r, TL.CSV_REQ)
    assert len(m.prompts) > n                          # asked again after a reject: the model runs


def test_lru_bound_and_off(monkeypatch):
    c = S.AnswerCache(2)
    for k in "abc":
        c.put(k, "req " + k, {"v": k})
    assert list(c.items) == ["b", "c"] and c.get("a") is None
    c.get("b")                                          # used: c is now the oldest
    c.put("d", "req d", {"v": "d"})
    assert list(c.items) == ["b", "d"]
    got = c.get("b")
    got["v"] = "changed"                                # a hit is a copy
    assert c.get("b") == {"v": "b"}
    monkeypatch.setenv(S.CACHE_SIZE_ENV, "0")
    m = counting()
    r = TL.router(m)
    ask(r, TL.CSV_REQ)
    n = len(m.prompts)
    ask(r, TL.CSV_REQ)
    assert r.answer_cache is None and len(m.prompts) > n
    monkeypatch.setenv(S.CACHE_SIZE_ENV, "not a number")
    assert S.AnswerCache.from_env().size == S.CACHE_SIZE_DEFAULT


def test_file_keeps_the_cache_over_a_restart(tmp_path, monkeypatch):
    f = tmp_path / "cache" / "answers.jsonl"
    monkeypatch.setenv(S.CACHE_FILE_ENV, str(f))
    m = counting()
    r = TL.router(m)
    ask(r, TL.CSV_REQ)
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
    assert [sorted(x) for x in rows] == [["k", "r", "v"]]     # keyed by hashes: no request field of its own
    m2 = counting()
    r2 = TL.router(m2)                                  # "restart": a new router, the same file
    code, out = ask(r2, TL.CSV_REQ)
    assert out["ooa"]["cached"] is True and m2.prompts == []
    S.forget_feedback(r2, {"request": TL.CSV_REQ, "verdict": "discarded"})
    r3 = TL.router(counting())
    assert len(S.answer_cache(r3).items) == 0           # the drop is in the file too
    f.write_text(f.read_text(encoding="utf-8") + "{broken line\n", encoding="utf-8")
    assert len(S.AnswerCache(8, f).items) == 0          # a broken line is skipped


def test_file_is_compacted(tmp_path):
    f = tmp_path / "a.jsonl"
    c = S.AnswerCache(2, f)
    for i in range(40):
        c.put(f"k{i}", f"req {i}", {"v": i})
    lines = f.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 2 * 2 + 16 + 1
    again = S.AnswerCache(2, f)
    assert list(again.items) == ["k38", "k39"] and again.get("k39") == {"v": 39}


def test_a_broken_cache_never_fails_a_request():
    class Broken:
        def get(self, key):
            raise RuntimeError("disk gone")

        def put(self, *a):
            raise RuntimeError("disk gone")
    m = counting()
    r = TL.router(m)
    r.answer_cache = Broken()
    code, out = ask(r, TL.CSV_REQ)
    assert code == 200 and out["ooa"]["verified"]


def test_a_request_that_waited_behind_the_same_request_gets_its_answer():
    """The PC app asks the cache before the model wait (cached_reply) and then calls chat_completion(looked=True):
    an identical request answered during the wait is returned from the cache, not answered again, and the one
    request counts one miss."""
    m = counting()
    r = TL.router(m)
    body = {"messages": [{"role": "user", "content": TL.CSV_REQ}]}
    assert S.cached_reply(r, body) is None               # missed before the wait ...
    code, first = ask(r, TL.CSV_REQ)                     # ... while the first request is answered
    calls, c = len(m.prompts), S.answer_cache(r)
    misses = c.misses
    code, again = S.chat_completion(r, body, looked=True)
    assert code == 200 and again["ooa"].get("cached") and len(m.prompts) == calls and c.misses == misses


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_feedback_during_an_answer_keeps_the_rejected_answer_out():
    """A reject that lands while the same request is being answered: the answer made before it is not stored."""
    r = TL.router(counting())
    S.answer_cache(r)
    seen = {}
    real = S._chat_answer

    def slow(*a, **k):
        out = real(*a, **k)
        seen["dropped"] = S.forget_feedback(r, {"request": TL.CSV_REQ, "verdict": "reject"})
        return out
    S._chat_answer = slow
    try:
        assert ask(r, TL.CSV_REQ)[0] == 200
    finally:
        S._chat_answer = real
    assert "dropped" in seen
    assert S.cached_reply(r, {"messages": [{"role": "user", "content": TL.CSV_REQ}]}) is None


def test_cached_reply_answers_without_the_model_and_is_counted_once():
    m = counting()
    r = TL.router(m)
    body = {"messages": [{"role": "user", "content": TL.CSV_REQ}]}
    assert S.cached_reply(r, body) is None
    code, first = S.chat_completion(r, body, looked=True)
    assert code == 200
    cache = S.answer_cache(r)
    assert cache.misses == 1                      # looked=True: the miss of cached_reply is not counted again
    calls = len(m.prompts)
    code, hit = S.cached_reply(r, body)
    assert code == 200 and hit["ooa"]["cached"] and len(m.prompts) == calls


def test_locked_model_keeps_each_threads_stats_and_one_decode_at_a_time():
    import threading
    import time as _t

    class Backend:
        last_stats = None
        busy = 0
        most = 0

        def generate(self, prompt, deadline=None):
            Backend.busy += 1
            Backend.most = max(Backend.most, Backend.busy)
            _t.sleep(0.02)
            self.last_stats = {"stop": prompt}
            Backend.busy -= 1
            return prompt

    lm = S.LockedModel(Backend())
    assert S.takes_deadline(lm.generate) if hasattr(S, "takes_deadline") else True
    got = {}

    def run(name):
        lm.generate(name)
        _t.sleep(0.01)                            # another thread decodes meanwhile
        got[name] = lm.last_stats["stop"]
    ts = [threading.Thread(target=run, args=(f"t{i}",)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert got == {f"t{i}": f"t{i}" for i in range(4)}
    assert Backend.most == 1


def test_serve_wraps_the_local_model_once():
    r = TL.router(counting())
    srv = S.serve(r, port=0)
    try:
        assert isinstance(r.local, S.LockedModel)
        S.serve(r, port=0).server_close()
        assert not isinstance(object.__getattribute__(r.local, "_model"), S.LockedModel)
    finally:
        srv.server_close()
