"""Try several, keep the best (serving/best_of.py, OOA_BEST_OF=1) with a scripted model.
Run: OOA_PLATFORM=... python -m pytest test_best_of.py"""
import json, os, sys, time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_layers as TL                                    # noqa: E402  (puts training/ on the path)
import best_of as BO                                        # noqa: E402
from test_layers import S, F, Scripted, plan_answer         # noqa: E402

ONE = TL.CSV_TO_EXCEL
DELETE = {"kind": "TaskBot", "id": "d", "name": "d",
          "variables": [{"name": "log_path", "type": "String", "direction": "input", "required": True}],
          "steps": [{"id": "s1", "action": "ooa.file/delete", "args": {"path": "$log_path$"}}]}
BOTH = F.merge_flows([ONE, DELETE], "both")
REQ = TL.CSV_REQ + ". Then delete the old log file."
CLOCK = ("seconds", "extra_seconds", "report", "agents", "time")


@contextmanager
def env(**values):
    keys = ("OOA_BEST_OF", "OOA_SPLIT", "OOA_STEP")
    saved = {k: os.environ.pop(k, None) for k in keys}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def model(first, later):
    """The first generation writes `first`, every later one `later` (flows, or raw text)."""
    m = Scripted(None)
    text = lambda f: f if isinstance(f, str) else plan_answer(f)
    m.answer = lambda req, prompt, attempt: text(first if len(m.prompts) == 1 else later)
    return m


def router(m, **policy):
    return S.Router(TL.CATALOG, TL.PLATFORM, S.Policy(step_builder="off", **policy), m, None, None, "context")


def run(m, request=REQ, deadline=None, rows=None, **policy):
    r = router(m, **policy)
    if rows is not None:
        r.log = lambda name, row: rows.append(row)
    return r.run(request, mode="fast", deadline=deadline)


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items() if k not in CLOCK}
    return [plain(v) for v in x] if isinstance(x, list) else x


def actions(res):
    return F.actions_of(json.loads(res["flow"]))


def test_off_by_default():
    with env(OOA_SPLIT="0"):
        a = run(model(ONE, BOTH))
    with env(OOA_SPLIT="0", OOA_BEST_OF="0"):
        b = run(model(ONE, BOTH))
    assert "best_of" not in a and plain(a) == plain(b)


def test_a_better_later_path_wins_and_only_it_is_logged():
    rows, m = [], model(ONE, BOTH)
    with env(OOA_SPLIT="0", OOA_BEST_OF="1"):
        res = run(m, rows=rows, store_logs=True)
    b = res["best_of"]
    assert (b["first"], b["chosen"]) == ("whole", "ultra"), b
    assert "uncovered 1 -> 0" in b["why"] and b["extra_seconds"] >= 0 and "checks_missing" not in b
    assert b["candidates"][0]["findings"]["uncovered"] == 1
    assert "ooa.file/delete" in actions(res) and res["mode"] == "ultra" and res["mode_asked"] == "fast"
    assert len(rows) == 1 and rows[0]["flow"] == res["flow"]


def test_a_clean_first_answer_is_not_tried_again():
    m = model(BOTH, ONE)
    with env(OOA_SPLIT="0", OOA_BEST_OF="1"):
        res = run(m)
    assert len(m.prompts) == 1 and res["best_of"]["why"] == "the first answer passed every check"


def test_a_worse_tied_or_invalid_answer_never_replaces_the_first():
    for later in (DELETE, ONE, "{not json"):
        with env(OOA_SPLIT="0", OOA_BEST_OF="1"):
            res = run(model(ONE, later))
        b = res["best_of"]
        assert (b["chosen"], len(b["candidates"])) == ("whole", 2), b
        assert res["verified"] and actions(res) == F.actions_of(ONE)


def test_after_a_split_answer_the_whole_answer_is_tried():
    def answer(request, prompt, attempt):
        if "Then delete" in request:
            return plan_answer(BOTH)
        return plan_answer(ONE)                       # the job "delete the log" gets the wrong flow
    with env(OOA_SPLIT="1", OOA_BEST_OF="1"):
        res = run(Scripted(answer))
    b = res["best_of"]
    assert (b["first"], b["chosen"]) == ("split", "whole"), b
    assert "ooa.file/delete" in actions(res) and "split_by" not in res


def test_no_time_left_keeps_the_first():
    m = model(ONE, BOTH)
    with env(OOA_SPLIT="0", OOA_BEST_OF="1"):
        res = run(m, deadline=time.time() - 1)
    assert len(m.prompts) == 1 and res["best_of"]["why"] == "no time left for the ultra path"


def score(actions, **counts):
    return {**{k: 0 for k in BO.KEYS}, **counts}, actions


def test_dropped_padded_or_destructive_answers_do_not_win():
    work = ["ooa.csv/read", "ooa.excel/write_range", "ooa.email/send"]
    req = "read the csv, write it to excel, email it to Sam and delete the log"
    old = score(work, uncovered=1)
    good = score(work + ["ooa.file/delete"])
    assert BO.better(req, good, old) and not BO.better(req, old, good) and not BO.better(req, old, old)
    assert not BO.better(req, score(["ooa.file/delete"]), old)
    assert not BO.better(req, score(work + ["ooa.excel/open"] * 6), old)
    assert not BO.better(req, score(work + ["ooa.file/delete"], unrequested=1), old)
    # one step dropped while a pair is fixed, a condition removed, a risky step nobody asked for
    pairs = score(work, pairs=1)
    assert not BO.better(req, score(work[:2] + ["ooa.excel/close"]), pairs)
    assert not BO.better(req, score(work), score(work + ["core/if"], pairs=1))
    for extra in ("ooa.file/delete", "ooa.excel/delete_rows", "ooa.email/send", "ooa.database/execute"):
        assert not BO.better("read the csv file of emails", score(work + [extra]), pairs), extra
    two = score(work + ["ooa.file/delete", "ooa.file/delete"])          # one clause fixed, two deletes added
    assert not BO.better(req, two, old)


def test_unasked_and_repeated_steps_may_go_and_a_format_may_be_swapped():
    old = score(["ooa.file/copy", "ooa.email/send"], unrequested=1)
    assert BO.better("copy the file", score(["ooa.file/copy"]), old)
    old = score(["ooa.file/copy", "ooa.file/copy"], repeats=1)
    assert BO.better("copy the file", score(["ooa.file/copy"]), old)
    old = score(["ooa.excel/open", "ooa.excel/write_range"], format=1)
    assert BO.better("write a csv", score(["ooa.csv/read", "ooa.csv/write"]), old)


def test_cue_words_count_as_asked():
    checks, missing = BO._checks()
    delete = {"steps": [{"action": "ooa.file/delete", "args": {"path": "$p"}}]}
    send = {"steps": [{"action": "ooa.email/send", "args": {}}]}
    assert not missing and checks["unrequested"]("copy the file", delete) == 1
    assert checks["unrequested"]("copy the file", send) == 1
    for req in ("delete the file", "trash it after deleting", "file ko hata do"):
        assert checks["unrequested"](req, delete) == 0, req
    assert checks["unrequested"]("let the team know", send) == 0


def test_a_try_the_clock_stopped_is_not_cached():
    with env(OOA_SPLIT="0", OOA_BEST_OF="1"):
        res = run(model(ONE, BOTH), deadline=time.time() - 1)
    assert S._ran_out(res)
    with env(OOA_SPLIT="0", OOA_BEST_OF="1"):
        assert not S._ran_out(run(model(ONE, BOTH)))


def test_a_failing_try_keeps_the_first_answer():
    m = model(ONE, BOTH)
    answer = m.answer

    def boom(req, prompt, attempt):
        if m.prompts[1:]:
            raise RuntimeError("model died")
        return answer(req, prompt, attempt)
    m.answer = boom
    with env(OOA_SPLIT="0", OOA_BEST_OF="1"):
        res = run(m)
    assert res["verified"] and actions(res) == F.actions_of(ONE) and res["best_of"]["chosen"] == "whole"


def test_the_switch_is_part_of_the_cache_key():
    r = router(model(ONE, ONE))
    key = lambda: S.cache_key(r, "stamp", REQ, None, False, [], None, "fast")
    with env():
        off = key()
    with env(OOA_BEST_OF="1"):
        assert key() != off
