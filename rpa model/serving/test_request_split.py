"""Tests of answering a long request job by job (request_split.py, Router._split_run; the model splitter,
Router.model_split, for long requests without sequence words) with scripted models.
Run: python test_request_split.py PLATFORM_REPO   (or OOA_PLATFORM=... python -m pytest test_request_split.py)"""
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



def test_dependent_hinglish_quoted_and_listed_pieces():
    """Pieces that go on with the job before it stay with it (conditions on its result, 'for each one', 'how many',
    Hinglish back-references and closing logs); nothing is cut inside quotes or after '; then'; list numbers go."""
    whole = ["Bills folder ki saari PDFs ko Archive folder me move karo. End me total count log kar do.",
             "Sales report ko PDF me save karo. Phir is file ko manager ko mail karo.",
             "Read invoices.csv and keep the unpaid ones. Then, for each one, send a reminder to the contact.",
             "Read invoices.csv and keep Unpaid rows. Then, if there are none, log a warning and stop the flow.",
             "Read the failed payments from the bank csv. Then email the QA lead how many failed today.",
             'Read the sheet "Q1. Then Q2" from book.xlsx and save it as out.csv in Reports.',
             "Read the rejected payments from pay.csv and keep the rejected ones; then email AP the list of them."]
    for w in whole:
        assert RS.split_request(w) == [w], w
    assert RS.split_request("1. Read orders.csv and keep Paid rows. 2. Then email the paid rows to finance@x.com.") \
        == ["Read orders.csv and keep Paid rows.", "Email the paid rows to finance@x.com."]
    assert RS.split_request("Zip the Logs folder into Old.zip right now. Then for every one of the unread emails in "
                            "Leads, reply thanks.")[1] == "For every one of the unread emails in Leads, reply thanks."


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
    # selective variables (default): the second job does not refer back, so it is shown none of the first's
    assert "Variables:" not in m.prompts[1] and "Variables:" not in m.prompts[0]
    monkeypatch.setenv("OOA_SPLIT_VARS", "all")                # as before 18 Dec: every earlier variable
    m, r = _router(answer)
    assert r.run(LONG, mode="fast")["verified"]
    assert "Variables:" in m.prompts[1] and "Variables:" not in m.prompts[0]
    monkeypatch.delenv("OOA_SPLIT_VARS")
    assert res["split_tries"][-1]["source"] == "split" and res["split_tries"][-1]["ok"]
    assert all(t.get("source") != "split" for t in res["attempts"])        # the join is not a model call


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
    assert S.split_on(S.Policy()) and not S.split_on(S.Policy(split_request=False))     # on by default


# -- the model splitter (Router.model_split): a long request with no sequence words, cut by the model -----------------
# 61 words, 6 clauses (a long process for choose_mode), no "Then" / "Next" sentence: the rule splitter keeps it whole
LONG_PLAIN = (TL.CSV_REQ + ", and once the sheet is saved make sure nothing else in the workbook is changed, and also "
              "list the files in a folder so that the user can see every file name that is present in that folder "
              "right now without opening the folder at all")
PLAIN_JOBS = [TL.CSV_REQ + ", and once the sheet is saved make sure nothing else in the workbook is changed.",
              "List the files in a folder so that the user can see every file name that is present in that folder "
              "right now without opening the folder at all."]


class TextModel(TL.Scripted):
    """A scripted model that also writes free text (generate_text): the split task's answer is `jobs_text`
    (a list of jobs is rendered as the model would write it); records every free-text prompt and its options.
    text_delay: seconds the free-text answer takes, cut at its deadline as the real model's decoding is."""

    def __init__(self, answer, jobs_text, info=None, delay=0.0, text_delay=0.0):
        super().__init__(answer, {"split": True} if info is None else info)
        self.jobs_text, self.texts, self.delay, self.text_delay, self.deadlines = jobs_text, [], delay, text_delay, []

    def generate(self, prompt, attempt=0):
        import time
        time.sleep(self.delay)
        return super().generate(prompt, attempt)

    def generate_text(self, prompt, max_tokens=200, prefix=None, temperature=0.0, seed=1000, deadline=None):
        import time
        self.texts.append((prompt, prefix, temperature, max_tokens))
        self.deadlines.append(deadline)
        wait = self.text_delay if deadline is None else max(0.0, min(self.text_delay, deadline - time.time()))
        time.sleep(wait)
        if wait < self.text_delay:                  # cut at the deadline: a part of the answer, stop "time"
            self.last_stats = {"tokens": 3, "stop": "time", "seconds": round(wait, 2)}
            return (prefix or "") + ":\n1."
        self.last_stats = {"tokens": 30, "stop": "end", "seconds": round(wait, 2)}
        out = self.jobs_text if isinstance(self.jobs_text, str) else F.render_jobs_answer(self.jobs_text)
        return out if not prefix or out.startswith(prefix) else prefix + out


def job_answer(req, prompt, attempt):
    """Each job's flow by its first words; the whole long request gets the two flows joined."""
    r = req.lower()
    if r.startswith("read a csv") and "list the files" in r:
        return plan_answer(F.merge_flows([TL.CSV_TO_EXCEL, LIST], req))
    if r.startswith("read a csv"):
        return plan_answer(TL.CSV_TO_EXCEL)
    return plan_answer(LIST) if r.startswith("list the files") else "{not json"


def _text_router(jobs_text, info=None, delay=0.0, text_delay=0.0, **policy):
    m = TextModel(job_answer, jobs_text, info, delay, text_delay)
    return m, S.Router(TL.CATALOG, TL.PLATFORM, S.Policy(**policy), m, None, None, "context")


def test_model_split_used_for_a_long_request_the_rules_cannot_cut(monkeypatch):
    monkeypatch.setenv("OOA_SPLIT", "1")
    assert RS.split_request(LONG_PLAIN) == [LONG_PLAIN] and S.wants_model_split(LONG_PLAIN)
    m, r = _text_router(PLAIN_JOBS)
    res = r.run(LONG_PLAIN, mode="fast")
    assert res["verified"] and res["split"] == PLAIN_JOBS and res["split_by"] == "model", res
    assert _actions(res) == [s["action"] for s in TL.CSV_TO_EXCEL["steps"]] + [s["action"] for s in LIST["steps"]]
    prompt, prefix, temperature, max_tokens = m.texts[0]
    assert len(m.texts) == 1 and prompt == F.jobs_user(LONG_PLAIN) and prefix == S.SPLIT_PREFIX
    assert temperature == 0.0 and max_tokens == S.split_tokens(LONG_PLAIN) <= S.SPLIT_TOKENS_MAX
    assert [F.request_of(p) for p in m.prompts] == PLAIN_JOBS              # the jobs only, never the whole request
    first = res["attempts"][0]
    assert first["source"] == "split_model" and first["ok"] and first["jobs"] == 2, res["attempts"]
    assert res["split_tries"][-1]["source"] == "split" and res["split_tries"][-1]["ok"]
    assert all(t.get("source") != "split" for t in res["attempts"])        # the join is not a model call


def test_model_split_only_when_supported_long_and_the_rules_failed(monkeypatch):
    monkeypatch.setenv("OOA_SPLIT", "1")
    m, r = _text_router(PLAIN_JOBS, info={"split": False})                 # the model was not trained for it
    res = r.run(LONG_PLAIN, mode="fast")
    assert m.texts == [] and "split" not in res and res["verified"]
    assert not any(t.get("source", "").startswith("split") for t in res["attempts"])
    plain = TL.Scripted(job_answer, info={"split": True})                  # says split, but writes no free text
    r = S.Router(TL.CATALOG, TL.PLATFORM, S.Policy(), plain, None, None, "context")
    assert not r.supports_split() and "split" not in r.run(LONG_PLAIN, mode="fast")
    m, r = _text_router(PLAIN_JOBS)                                        # short: answered whole, no split call
    short = TL.CSV_REQ + " and list the files in a folder"
    assert not S.wants_model_split(short)
    assert "split" not in r.run(short, mode="fast") and m.texts == []
    m, r = _text_router(PLAIN_JOBS)                                        # the rules cut it: no model call
    res = r.run(LONG, mode="fast")
    assert res["split_by"] == "rule" and m.texts == [] and res["verified"], res
    monkeypatch.setenv("OOA_SPLIT", "0")                                   # split off: nothing is split at all
    m, r = _text_router(PLAIN_JOBS)
    assert "split" not in r.run(LONG_PLAIN, mode="fast") and m.texts == []


def test_unfaithful_or_malformed_jobs_are_answered_whole(monkeypatch):
    monkeypatch.setenv("OOA_SPLIT", "1")
    a, b = PLAIN_JOBS
    bad = {"one job": F.JOBS_ONE,
           "free text": "Sure, here are the jobs: read the file and list the folder.",
           "renumbered": f"Jobs:\n1. {a}\n3. {b}",
           "cut answer": f"Jobs:\n1. {a}\n2.",
           "one item": f"Jobs:\n1. {a}",
           "too many": [a, b, a, b, a],
           "a job too short": [a, "List the files.", b],
           "invented words": [a, b.replace("the user", "the finance manager by email")],
           "dropped clause": [TL.CSV_REQ + ".", "List the files in a folder."]}
    for why, said in bad.items():
        m, r = _text_router(said)
        assert r.model_split(LONG_PLAIN) is None, why
        res = r.run(LONG_PLAIN, mode="fast")
        assert res["verified"] and "split" not in res, (why, res)
        assert F.request_of(m.prompts[-1]) == LONG_PLAIN and len(m.prompts) == 1, why     # answered whole, once
        first = res["attempts"][0]
        assert first["source"] == "split_model" and not first["ok"] and first["why"] != "ok", (why, first)
    m, r = _text_router(PLAIN_JOBS)
    assert r.model_split(LONG_PLAIN) == PLAIN_JOBS


def test_split_support_from_backend_info_and_render_report():
    import tempfile
    d = Path(tempfile.mkdtemp())
    F.ExampleIndex.from_flows([("Read a csv file and save it as excel", TL.CSV_TO_EXCEL)]).save(d / "examples.jsonl")
    ex = str(d / "examples.jsonl")

    def router(info=None):
        return S.Router(TL.CATALOG, TL.PLATFORM, S.Policy(), TextModel(job_answer, [], info=info or {}), None, ex,
                        "context")
    assert not router().supports_split()                                   # no render report: not trained for it
    for report in ({"settings": {"split": True}}, {"totals": {"split": 120}},
                   {"settings": {"split": False}, "totals": {"split": 7}}):
        (d / "render_report.json").write_text(json.dumps(report))
        assert router().supports_split(), report
        assert not router({"split": False}).supports_split(), report       # the backend's own word wins
    for report in ({"settings": {"split": False}, "totals": {"split": 0}}, {"settings": {"split": "yes"}}, []):
        (d / "render_report.json").write_text(json.dumps(report))
        assert not router().supports_split(), report
        assert router({"split": True}).supports_split(), report
    no_text = S.Router(TL.CATALOG, TL.PLATFORM, S.Policy(), TL.Scripted(job_answer, info={"split": True}), None, ex,
                       "context")
    assert not no_text.supports_split()                                    # generate only: never asked to split


def test_fake_model_writes_free_text():
    m = FakeModel(splits={LONG_PLAIN.lower(): PLAIN_JOBS})
    text = m.generate_text(F.jobs_user(LONG_PLAIN), max_tokens=200, prefix=S.SPLIT_PREFIX, temperature=0.0)
    assert text.startswith(S.SPLIT_PREFIX) and F.parse_jobs(text) == PLAIN_JOBS
    assert F.parse_jobs(m.generate_text(F.jobs_user("Zip the Logs folder"), prefix=S.SPLIT_PREFIX)) == []
    assert m.generate_text("what does ooa.csv/read do?") == FakeModel.ANSWERS["ooa.csv/read"]
    assert FakeModel(splits={"zip the logs folder": "1. no head"}).generate_text(
        F.jobs_user("Zip the Logs folder."), prefix="Jobs") == "Jobs1. no head"
    assert "split" not in FakeModel().info                                 # the fake never claims the split task


def test_split_budget_follows_the_mode_and_the_callers_deadline(monkeypatch):
    monkeypatch.delenv("OOA_STEADY", raising=False)
    m, r = _text_router(PLAIN_JOBS)
    assert r.split_budget("fast", None, 100.0) == 100.0 + S.MODES["fast"]["time_limit"]
    assert r.split_budget("ultra", 110.0, 100.0) == 110.0 + S.HARD_GRACE    # the caller's deadline is sooner
    monkeypatch.setenv("OOA_STEADY", "1")
    assert r.split_budget("ultra", 110.0, 100.0) is None                    # scoring: no wall clock at all


def test_split_keeps_to_the_requests_time(monkeypatch):
    """Each job may take an even share of the split's time; when what is left is too little for a job, the split
    stops and the request is answered whole. OOA_STEADY scoring has no clock: the same request splits there."""
    import time
    monkeypatch.setenv("OOA_SPLIT", "1")
    monkeypatch.delenv("OOA_STEADY", raising=False)
    monkeypatch.setattr(S, "MIN_JOB_SECONDS", 0.15)
    # the request's own limit is 0.6 s away (the caller's deadline + HARD_GRACE): the jobs get 0.45 s, 0.225 s each;
    # the first job takes 0.4 s, which leaves 0.05 s for the second: too little, so the request is answered whole
    m, r = _text_router(PLAIN_JOBS, delay=0.4)
    res = r.run(LONG_PLAIN, mode="fast", deadline=time.time() - S.HARD_GRACE + 0.6)
    assert "split" not in res and res["verified"], res
    assert [F.request_of(p) for p in m.prompts] == [PLAIN_JOBS[0], LONG_PLAIN]
    stop = [t for t in res["split_tries"] if t.get("source") == "split"]
    assert stop and stop[0]["why"] == "out of time" and stop[0]["job"] == 2 and stop[0]["split_by"] == "model", stop
    assert [t["source"] for t in res["attempts"]] == ["split_model", "local"], res["attempts"]   # model calls only
    # too little time even to ask the model: no split call, answered whole
    m, r = _text_router(PLAIN_JOBS)
    res = r.run(LONG_PLAIN, mode="fast", deadline=time.time() - S.HARD_GRACE + 0.2)
    assert m.texts == [] and res["split_tries"] == [{"source": "split_model", "ok": False, "jobs": 0,
                                                     "why": "out of time"}], res
    assert [t["source"] for t in res["attempts"]] == ["local"], res["attempts"]
    # each job runs under its share: no new attempt after it, a running generation cut at the split's end
    seen = []
    real = S.Router._run

    def spy(self, request, *a, **kw):
        seen.append((F.request_of(request), self._job_deadline, self._job_hard))
        return real(self, request, *a, **kw)
    monkeypatch.setattr(S.Router, "_run", spy)
    m, r = _text_router(PLAIN_JOBS)
    t0 = time.time()
    res = r.run(LONG_PLAIN, mode="fast")
    assert res["split_by"] == "model" and [s[0] for s in seen] == PLAIN_JOBS
    end = t0 + S.SPLIT_SHARE * S.MODES["fast"]["time_limit"]
    (_, d1, h1), (_, d2, h2) = seen
    assert abs(h1 - (end - S.MIN_JOB_SECONDS)) < 1 and abs(d1 - (t0 + (end - t0) / 2)) < 1
    assert abs(h2 - end) < 1 and abs(d2 - end) < 1
    # steady scoring: no limits, the same slow jobs split as before
    monkeypatch.setenv("OOA_STEADY", "1")
    seen.clear()
    m, r = _text_router(PLAIN_JOBS, delay=0.4)
    res = r.run(LONG_PLAIN, mode="fast", deadline=time.time() - S.HARD_GRACE + 0.6)
    assert res["split_by"] == "model" and res["verified"] and all(s[1] is None and s[2] is None for s in seen)



def test_split_call_is_cut_at_the_requests_time(monkeypatch):
    """The model's split call is bounded by time, not only by tokens: it is given the moment by which two jobs
    must still fit and is cut there; a cut answer is not used and the request, answered whole, still ends inside
    its own limit. A backend that cannot be told when to stop is not asked under a limit (steady scoring asks it)."""
    import time
    monkeypatch.setenv("OOA_SPLIT", "1")
    monkeypatch.delenv("OOA_STEADY", raising=False)
    monkeypatch.setattr(S, "MIN_JOB_SECONDS", 0.15)
    m, r = _text_router(PLAIN_JOBS, text_delay=3.0)                     # a split answer that would take 3 s
    t0 = time.time()
    res = r.run(LONG_PLAIN, mode="fast", deadline=t0 - S.HARD_GRACE + 1.0)
    end = t0 + 1.0
    assert time.time() < end + 0.2, time.time() - t0                    # inside the request's own limit
    until = t0 + S.SPLIT_SHARE * (end - t0)
    assert m.deadlines and abs(m.deadlines[0] - (until - 2 * S.MIN_JOB_SECONDS)) < 0.05, m.deadlines
    assert "split" not in res and res["verified"] and F.request_of(m.prompts[-1]) == LONG_PLAIN, res
    first = res["attempts"][0]
    assert first["source"] == "split_model" and not first["ok"] and first["why"] == "out of time", first

    class NoClock(TextModel):          # generate_text without a deadline argument: it cannot be stopped in time
        def generate_text(self, prompt, max_tokens=200, prefix=None, temperature=0.0, seed=1000):
            return super().generate_text(prompt, max_tokens, prefix, temperature, seed)
    m = NoClock(job_answer, PLAIN_JOBS, text_delay=3.0)
    r = S.Router(TL.CATALOG, TL.PLATFORM, S.Policy(), m, None, None, "context")
    t0 = time.time()
    res = r.run(LONG_PLAIN, mode="fast", deadline=t0 - S.HARD_GRACE + 1.0)
    assert time.time() - t0 < 1.0 and m.texts == [] and res["verified"], res
    assert res["split_tries"][0]["why"] == "the backend cannot stop the split call in time", res
    monkeypatch.setenv("OOA_STEADY", "1")                               # scoring: no clock, the call is made
    m = NoClock(job_answer, PLAIN_JOBS)
    r = S.Router(TL.CATALOG, TL.PLATFORM, S.Policy(), m, None, None, "context")
    res = r.run(LONG_PLAIN, mode="fast", deadline=time.time() - S.HARD_GRACE + 1.0)
    assert res["split_by"] == "model" and res["verified"] and m.deadlines == [None], res


def test_a_failed_split_adds_no_attempt_in_steady_scoring(monkeypatch):
    """A rule split whose job fails leaves the whole answer's attempts as they were without the split (eval_pc
    counts them as model calls); the failed split, with the generations its jobs made (tagged by job), is reported
    under "split_tries"."""
    monkeypatch.setenv("OOA_STEADY", "1")
    monkeypatch.setenv("OOA_SPLIT", "1")
    whole = F.merge_flows([TL.CSV_TO_EXCEL, LIST], LONG)

    def answer(req, prompt, attempt):
        r = req.lower().rstrip(".")
        if r == LONG.lower().rstrip("."):
            return plan_answer(whole)
        return plan_answer(TL.CSV_TO_EXCEL) if r.startswith("read a csv") else "{not json"
    m, r = _router(answer)
    res = r.run(LONG, mode="fast")
    assert res["verified"] and "split" not in res
    assert [t["source"] for t in res["attempts"]] == ["local"], res["attempts"]
    assert res["split_tries"][-1] == {"source": "split", "ok": False, "jobs": 2, "job": 2, "split_by": "rule"}, res
    jobs = [(t["source"], t["job"]) for t in res["split_tries"][:-1]]
    assert jobs[0] == ("local", 1) and len(jobs) >= 3 and all(j == ("local", 2) for j in jobs[1:])  # fast + smart retry



def _two_job_answer(req, prompt, attempt):
    r = req.lower().rstrip(".")
    return plan_answer(TL.CSV_TO_EXCEL if r.startswith("read a csv") else LIST)


def test_split_answer_keeps_the_mode_report_and_agents_and_never_relinks(monkeypatch):
    """A split answer reports the whole request's mode, the reporter's summary and the jobs' agents (Studio's notes
    end with that report); the jobs are joined as written, never relinked by a shared word or type."""
    monkeypatch.setenv("OOA_SPLIT", "1")
    monkeypatch.setattr(F, "link_part_variables", lambda *a, **k: (_ for _ in ()).throw(AssertionError("relinked")))
    for mode in ("fast", "smart", "auto"):
        m, r = _router(_two_job_answer)
        res = r.run(LONG, mode=mode)
        assert res["verified"] and res.get("split"), (mode, res)
        assert res["mode"] in ("fast", "smart", "ultra") and res["mode_asked"] == mode, res
        assert "answered as 2 jobs" in res["mode_reason"] and res["report"], res
        assert res["agents"] and all("job" in a for a in res["agents"] if a.get("agent") != "reporter"), res


def test_jobs_never_escalate_and_are_not_logged_as_requests(monkeypatch, tmp_path=None):
    """A job that fails is never sent to the cloud model (the split fails and the whole request is answered, which may
    escalate once with the platform's prompt), and only the user's request is logged, not its jobs."""
    import tempfile
    monkeypatch.setenv("OOA_SPLIT", "1")
    whole = F.merge_flows([TL.CSV_TO_EXCEL, LIST], LONG)

    def answer(req, prompt, attempt):
        r = req.lower().rstrip(".")
        if r == LONG.lower().rstrip("."):
            return plan_answer(whole)
        return plan_answer(TL.CSV_TO_EXCEL) if r.startswith("read a csv") else "{not json"
    cloud = TL.Cloud([F.compact(LIST)])
    d = tempfile.mkdtemp()
    m = TL.Scripted(answer)
    r = S.Router(TL.CATALOG, TL.PLATFORM, S.Policy(allow_escalation=True, store_logs=True, log_dir=d), m, cloud, None,
                 "context")
    res = r.run(LONG, mode="fast")
    assert res["verified"] and "split" not in res and res["source"] == "local" and cloud.seen == [], res
    logged = [json.loads(l) for l in (Path(d) / "requests.jsonl").read_text(encoding="utf-8").splitlines() if l]
    assert len(logged) == 1, logged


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



# -- round 4 fix plan 5.1: split jobs in fast mode, one smart retry ---------------------------------------------------
def test_split_jobs_run_fast_and_retry_once_in_smart_mode(monkeypatch):
    monkeypatch.setenv("OOA_SPLIT", "1")
    monkeypatch.delenv("OOA_SPLIT_JOB_MODE", raising=False)
    seen = []
    real = S.Router.run

    def spy(self, request, *a, **k):
        if self._in_split:
            seen.append((request.rstrip("."), k.get("mode")))
        return real(self, request, *a, **k)
    monkeypatch.setattr(S.Router, "run", spy)
    m, r = _router(_two_job_answer)
    res = r.run(LONG, mode="ultra")
    assert res["verified"] and res.get("split")
    assert [md for _rq, md in seen] == ["fast", "fast"]                  # both jobs answered fast, no retry needed
    calls = {}

    def flaky(req, prompt, attempt):                                      # job 2 fails once, then is right
        q = req.lower().rstrip(".")
        calls[q] = calls.get(q, 0) + 1
        if q.startswith("list the files") and calls[q] == 1:
            return "{not json"
        return _two_job_answer(req, prompt, attempt)
    seen.clear()
    m, r = _router(flaky)
    res = r.run(LONG, mode="ultra")
    assert res["verified"] and res.get("split"), res
    assert [md for _rq, md in seen] == ["fast", "fast", "smart"]         # the failed job: one retry in smart mode


def test_split_job_mode_same_keeps_the_requests_mode(monkeypatch):
    monkeypatch.setenv("OOA_SPLIT", "1")
    monkeypatch.setenv("OOA_SPLIT_JOB_MODE", "same")
    seen = []
    real = S.Router.run

    def spy(self, request, *a, **k):
        if self._in_split:
            seen.append(k.get("mode"))
        return real(self, request, *a, **k)
    monkeypatch.setattr(S.Router, "run", spy)
    m, r = _router(_two_job_answer)
    assert r.run(LONG, mode="smart").get("split") and seen == ["smart", "smart"]
    assert S.split_job_mode() == "same"
    monkeypatch.setenv("OOA_SPLIT_JOB_MODE", "nonsense")
    assert S.split_job_mode() == "fast"


# -- round 4 fix plan 5.4: the server ends sessions the answer left open ----------------------------------------------
def test_server_closes_a_workbook_left_open_and_the_switch_turns_it_off(monkeypatch):
    text = json.dumps({"kind": "TaskBot", "id": "t", "name": "t",
                       "variables": [{"name": "path", "type": "String", "direction": "input", "required": True},
                                     {"name": "rows", "type": "Number", "direction": "output"}],
                       "steps": [{"id": "s1", "action": "ooa.excel/open", "description": "o", "args": {"path": "$path"}},
                                 {"id": "s2", "action": "ooa.excel/row_count", "description": "n", "args": {},
                                  "out": {"count": "rows"}}]})
    m, r = _router(_two_job_answer)
    monkeypatch.delenv("OOA_REPAIR_CLOSE", raising=False)
    flow, notes = r.verify(text)
    assert flow is not None and flow["steps"][-1]["action"] == "ooa.excel/close", (flow, notes)
    assert any("ooa.excel/close" in n for n in notes)
    monkeypatch.setenv("OOA_REPAIR_CLOSE", "0")
    flow, notes = r.verify(text)
    assert flow is not None and flow["steps"][-1]["action"] == "ooa.excel/row_count"
    monkeypatch.delenv("OOA_REPAIR_CLOSE")
    flow, _ = r.verify(text, part=True)                                     # one part of a flow: never
    assert flow["steps"][-1]["action"] == "ooa.excel/row_count"



# -- round 4 fix plan 5.2: selective variables, own names kept apart ---------------------------------------------------
def test_vars_for_job_only_when_the_job_refers_back():
    made = [{"name": "table"}, {"name": "invoices_table"}, {"name": "out_csv"}, {"name": "csv_path"}]
    assert [v["name"] for v in S.vars_for_job("Email them to the finance team.", made)] == [v["name"] for v in made]
    assert [v["name"] for v in S.vars_for_job("Email the invoices to boss@x.com.", made)] == ["invoices_table"]
    assert S.vars_for_job("Read orders.csv and keep the Paid rows.", made) == []          # a format word is no noun
    assert S.vars_for_job("Zip the Reports folder into Old.zip.", made) == []
    assert S.vars_for_job("Phir uska total boss ko mail karo.", made) == made             # Hinglish back-reference


def test_a_job_s_own_input_with_an_earlier_name_is_renamed_not_shared(monkeypatch):
    """Two jobs that each read their own text file both declare 'path': the second was not shown the first's, so its
    'path' is its own (path_2), not one input both jobs share."""
    monkeypatch.setenv("OOA_SPLIT", "1")
    monkeypatch.delenv("OOA_SPLIT_VARS", raising=False)
    TXT = FakeModel.FLOWS["read a text file. the flow takes path as input. it returns text"]
    req = "Read the text file notes.txt and log it. Then read the text file todo.txt and log it."

    def answer(rq, prompt, attempt):
        return plan_answer(TXT)
    m, r = _router(answer)
    res = r.run(req, mode="fast")
    assert res["verified"] and res.get("split"), res
    flow = json.loads(res["flow"])
    names = [v["name"] for v in flow["variables"]]
    assert "path" in names and "path_2" in names, names
    reads = [s["args"]["path"] for s in flow["steps"] if s["action"] == "ooa.file/read_text"]
    assert reads == ["$path$", "$path_2$"], reads


# -- the 18 Dec review's fixes ----------------------------------------------------------------------------------------
def test_a_dependent_job_s_input_named_like_an_earlier_result_links_to_it(monkeypatch):
    """'Email the paid rows ...' is not recognised as a back-reference; its input `table` must still read job 1's
    `table` (relinked), not become a new unconnected input table_2."""
    monkeypatch.setenv("OOA_SPLIT", "1")
    monkeypatch.delenv("OOA_SPLIT_VARS", raising=False)
    A = {"kind": "TaskBot", "id": "a", "name": "a",
         "variables": [{"name": "csv_path", "type": "String", "direction": "input", "required": True},
                       {"name": "table", "type": "Table", "direction": "output"}],
         "steps": [{"id": "s1", "action": "ooa.csv/read", "description": "r", "args": {"path": "$csv_path"},
                    "out": {"table": "table"}}]}
    B = {"kind": "TaskBot", "id": "b", "name": "b",
         "variables": [{"name": "table", "type": "Table", "direction": "input", "required": True}],
         "steps": [{"id": "s1", "action": "ooa.email/send", "description": "m",
                    "args": {"to": "finance@x.com", "subject": "paid", "body": "${table}"}}]}

    def answer(req, prompt, attempt):
        return plan_answer(A if req.lower().startswith("read") else B)
    m, r = _router(answer)
    res = r.run("Read orders.csv and keep the Paid rows. Then email the paid rows to finance@x.com.", mode="fast")
    assert res["verified"] and res.get("split"), res
    flow = json.loads(res["flow"])
    assert [v["name"] for v in flow["variables"]].count("table") == 1
    assert not any(v["name"].startswith("table_") for v in flow["variables"])
    assert "$table$" in json.dumps(flow["steps"][-1]["args"])


def test_back_references_only_near_the_start_and_common_output_words_do_not_count():
    made = [{"name": "row_count"}, {"name": "table"}, {"name": "result"}]
    assert S.vars_for_job("Clean up the tickets csv: dedupe on Ticket ID and save the result to a csv file.", made) == []
    assert S.vars_for_job("Keep only rows where Region is West and save the sales table.", made) == []
    assert S.vars_for_job("Save the result as report.csv in Reports.", made) == made        # at the start: refers back


def test_a_partial_step_build_is_kept_only_when_the_other_paths_fail():
    """Outside OOA_STEP_ONLY, the step path's partial build is a fallback: the split path / whole answer go first."""
    res_ok = {"verified": True, "flow": "{}", "step": {"blocks": 1, "ended": "block 2 failed", "partial": True}}
    assert S.cacheable(200, {**res_ok, "result": {"status": "flow"}}) is False                 # never cached
    assert S.cacheable(200, {"verified": True, "result": {"status": "flow"}}) is True
