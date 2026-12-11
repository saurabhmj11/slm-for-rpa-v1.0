"""Tests of answering a long request job by job (request_split.py, Router._split_run) with scripted models.
Run: python -m pytest test_request_split.py"""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_layers as TL                                    # noqa: E402  (shared scripted models and flows)
from test_layers import S, F, CAT, plan_answer              # noqa: E402
from model_backend import FakeModel                        # noqa: E402
import request_split as RS                                 # noqa: E402

LIST = FakeModel.FLOWS["list the files in a folder"]
LONG = TL.CSV_REQ + ". Then list the files in a folder."


def test_split_on_sequence_words_only():
    assert RS.split_request(LONG) == [TL.CSV_REQ + ".", "List the files in a folder."]
    assert RS.split_request("Read orders.csv and keep the Paid rows. Next, email the result to the finance team.") \
        == ["Read orders.csv and keep the Paid rows.", "Email the result to the finance team."]
    assert len(RS.split_request("Invoices.xlsx padh ke Unpaid rows nikalo. Uske baad report.pdf boss ko mail karo.")) == 2
    # no sequence word, or one inside a sentence: whole
    for whole in ["Read a.csv, then filter it and save it as b.csv.", "List the files in a folder",
                  "Scrape table.list. Next button: li.next > a, then close the browser.",
                  "Read the sales csv and total it. Then mail.",                    # a job too short to be one
                  "Zip the Logs folder to Old Logs. Thanks."]:
        assert RS.split_request(whole) == [" ".join(whole.split())], whole


def test_back_references_and_closing_logs_stay_with_their_job():
    jobs = RS.split_request("For each pdf in Scans read its text into the log. Then move it to the Done folder. "
                            "After that, zip the Reports folder into Backup.zip. Finally log the total row count.")
    assert jobs == ["For each pdf in Scans read its text into the log. Then move it to the Done folder.",
                    "Zip the Reports folder into Backup.zip. Finally log the total row count."]


def test_at_most_four_jobs():
    req = " ".join(f"{'Then ' if i else ''}copy file{i}.txt to the Backup folder." for i in range(6))
    jobs = RS.split_request(req)
    assert len(jobs) == RS.MAX_JOBS and jobs[-1].lower().count("copy") == 3


def _router(answer, **policy):
    m = TL.Scripted(answer)
    return m, S.Router(TL.CATALOG, TL.PLATFORM, S.Policy(**policy), m, None, None, "context")


def _actions(res):
    return [s.get("action") for s in json.loads(res["flow"])["steps"]]


def test_long_request_answered_job_by_job(monkeypatch):
    monkeypatch.setenv("OOA_SPLIT", "1")

    def answer(req, prompt, attempt):
        r = req.lower().rstrip(".")
        return plan_answer(TL.CSV_TO_EXCEL if r.startswith("read a csv") else LIST)
    m, r = _router(answer)
    res = r.run(LONG, mode="fast")
    assert res["verified"] and res["split"] == RS.split_request(LONG), res
    assert _actions(res) == [s["action"] for s in TL.CSV_TO_EXCEL["steps"]] + [s["action"] for s in LIST["steps"]]
    assert [F.request_of(p).rstrip(".") for p in m.prompts] == [TL.CSV_REQ, "List the files in a folder"]
    # the second job is shown the variables the first one made, as the open agent's variables
    assert "Variables:" in m.prompts[1] and "Variables:" not in m.prompts[0]
    assert res["attempts"][-1]["source"] == "split" and res["attempts"][-1]["ok"]


def test_split_off_and_failed_job_answer_whole(monkeypatch):
    whole = F.merge_flows([TL.CSV_TO_EXCEL, LIST], LONG)

    def answer(req, prompt, attempt):
        r = req.lower().rstrip(".")
        if r == LONG.lower().rstrip("."):
            return plan_answer(whole)
        return plan_answer(TL.CSV_TO_EXCEL) if r.startswith("read a csv") else "{not json"
    monkeypatch.setenv("OOA_SPLIT", "0")
    m, r = _router(answer, split_request=True)                      # the switch wins over the policy
    res = r.run(LONG, mode="fast")
    assert res["verified"] and "split" not in res and len(m.prompts) == 1
    monkeypatch.setenv("OOA_SPLIT", "1")
    m, r = _router(answer)
    res = r.run(LONG, mode="fast")                                  # job 2 fails: the request is answered whole
    assert res["verified"] and "split" not in res
    assert F.request_of(m.prompts[-1]).rstrip(".") == LONG.rstrip(".")
    monkeypatch.delenv("OOA_SPLIT")
    assert not S.split_on(S.Policy()) and S.split_on(S.Policy(split_request=True))


if __name__ == "__main__":
    import pytest
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            mp = pytest.MonkeyPatch()
            try:
                fn(mp) if fn.__code__.co_argcount else fn()
            finally:
                mp.undo()
            print("ok:", name)
    print("ALL SPLIT TESTS PASSED")
