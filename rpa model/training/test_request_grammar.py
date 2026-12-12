"""request_grammar (round 3 G2 split rows): at least 60% of the rows hold no sequence word, literals survive (in the
request and in their own job, verbatim), every form and about 30% single-job rows are made, the rule splitter never
cuts a request, every answer reads back, every job's words come from the request, long Hinglish (over the old
200-character limit) is there, a seed gives the same rows; reword.hinglish_text keeps the 200-character default and
lifts it only when asked; make_jobs_data.build writes the file only when asked. No platform schema needed.
Run: python test_request_grammar.py   (or python -m pytest training/test_request_grammar.py)"""
import json, os, random, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import request_grammar as G2     # noqa: E402
import reword as W               # noqa: E402

_ROWS = {}


def rows(n=1500, seed=3):
    if (n, seed) not in _ROWS:
        _ROWS[(n, seed)] = G2.make_grammar_split_rows(n, seed)
    return _ROWS[(n, seed)]


def test_count_and_format():
    rs, st = rows()
    assert len(rs) == 1500 and st["rows"] == 1500
    for r in rs:
        assert r["kind"] == "split" and r["source"].startswith("grammar:") and r["glue"] in ("grammar", "one")
        assert isinstance(r["jobs"], list) and r["jobs"]


def test_no_sequence_word_in_at_least_60_percent():
    rs, st = rows()
    share = sum(not G2.has_seq_word(r["request"]) for r in rs) / len(rs)
    assert share >= 0.6, share
    assert st["no_seq_share"] >= 0.6
    assert G2.has_seq_word("zip them, then mail the zip") and G2.has_seq_word("phir boss ko bhejo")
    assert not G2.has_seq_word("save the files to D:\\in and zip them into in.zip")


def test_literals_survive():
    rs, _ = rows()
    for r in rs:
        assert r["literals"], r
        for lit in r["literals"]:
            assert lit in r["request"], (lit, r["request"])
        assert len(r["job_literals"]) == len(r["jobs"])
        for job, ls in zip(r["jobs"], r["job_literals"]):
            for lit in ls:
                assert lit in job, (lit, job)
    # paths, file names and URLs in particular
    multi = [r for r in rs if r["glue"] == "grammar"]
    assert any("\\" in l for r in multi for l in r["literals"])
    assert any(l.startswith("https://") for r in multi for l in r["literals"])


def test_forms_and_single_share():
    rs, st = rows()
    forms = {r["form"] for r in rs}
    assert forms >= {"nested", "purpose", "list", "backref", "nojoin", "hinglish", "sequence", "one"}, forms
    one = sum(r["glue"] == "one" for r in rs) / len(rs)
    assert 0.27 <= one <= 0.33, one
    assert {len(r["jobs"]) for r in rs if r["glue"] == "grammar"} >= {2, 3, 4}


def test_rule_splitter_never_cuts_and_answers_read_back():
    rs, _ = rows()
    F, RS = G2.F, G2.RS
    for r in rs:
        assert len(RS.split_request(r["request"])) == 1, r["request"]
        back = F.parse_jobs(F.render_jobs_answer(r["jobs"]))
        if r["glue"] == "one":
            assert r["jobs"] == [r["request"]] and back == []
        else:
            assert back == r["jobs"] and 2 <= len(r["jobs"]) <= F.MAX_SPLIT_JOBS
            assert not G2.row_problems(r, [r["literals"]], r["job_literals"])


def test_jobs_come_from_the_request():
    """reward_v4 penalises a predicted job with under 50% of its content words in the request: gold jobs hold at
    least MIN_OVERLAP."""
    rs, _ = rows()
    for r in rs:
        for j in r["jobs"]:
            assert G2.overlap(j, r["request"]) >= G2.MIN_OVERLAP, (j, r["request"])


def test_human_job_texts_refer_back():
    rs, _ = rows()
    later = [j for r in rs if r["glue"] == "grammar" for j in r["jobs"][1:]]
    refs = ("those files", "the zip", "that file", "those rows")
    assert sum(any(x in j for x in refs) for j in later) >= 0.95 * len(later)
    assert not any("(ooa." in j or "$" in j for r in rs for j in r["jobs"])     # no plan wording, no variables


def test_long_hinglish_is_there():
    rs, st = rows(3000, 5)
    hing = [r for r in rs if r["form"] == "hinglish"]
    assert hing and all(W.is_hinglish(r["request"]) for r in hing)
    assert any(len(r["request"]) > W.HING_MAX_CHARS for r in hing), st["long_hinglish"]


def test_same_seed_same_rows():
    a, _ = G2.make_grammar_split_rows(300, 11)
    b, _ = G2.make_grammar_split_rows(300, 11)
    c, _ = G2.make_grammar_split_rows(300, 12)
    assert a == b and a != c


def test_reword_hinglish_limit_only_lifted_when_asked():
    long = ("Save the attachments of unread mails from Acme Supplies to D:\\in, zip those files into in.zip and mail "
            "the zip to the finance team, then move the old PDF files in D:\\Scans older than 30 days to D:\\Archive "
            "and copy them to Z:\\Team\\Monthly")
    assert len(long) > W.HING_MAX_CHARS
    assert W.hinglish_text(long, random.Random(1)) is None                       # the default: 200 characters
    lits = ["D:\\in", "in.zip", "D:\\Scans", "D:\\Archive", "Z:\\Team\\Monthly", "Acme Supplies"]
    got = [W.hinglish_text(long, random.Random(s), lits=lits, max_chars=None) for s in range(6)]
    got = [g for g in got if g]
    assert got and all(W.is_hinglish(g) for g in got)
    assert all(all(l in g for l in lits) for g in got)
    short = "move the PDF files in D:\\Scans older than 30 days to D:\\Archive"
    assert W.HING_MAX_CHARS == 200 and W.hinglish_text(short, random.Random(2), lits=["D:\\Scans"]) is not None


def test_build_writes_grammar_rows_only_when_asked():
    import make_jobs_data as M
    recs = [{"kind": "flow", "request": f"Collect the invoices of region {i} into the archive folder now",
             "source": f"dataflow:m.f{i % 6}",
             "flow": {"variables": [{"name": "folder", "type": "String", "direction": "input"}],
                      "steps": [{"id": "s1", "action": "ooa.file/list", "args": {"folder": "$folder"}}]}}
            for i in range(30)]
    real = M.flow_problems, M.C.compose
    M.flow_problems, M.C.compose = (lambda *a, **k: []), (lambda *a, **k: None)
    try:
        d1, d2 = tempfile.mkdtemp(), tempfile.mkdtemp()
        M.build(recs, {}, d1, 5, 5, 3, log=lambda *_: None)
        M.build(recs, {}, d2, 5, 5, 3, log=lambda *_: None, n_grammar_split=40)
    finally:
        M.flow_problems, M.C.compose = real
    assert "grammar_split_records.jsonl" not in os.listdir(d1)
    got = M.read_jsonl(os.path.join(d2, "grammar_split_records.jsonl"))
    assert len(got) == 40 and all(r["kind"] == "split" for r in got)
    rep1 = json.load(open(os.path.join(d1, "jobs_report.json")))
    assert set(rep1) == {"jobs_records.jsonl", "split_records.jsonl", "jobs_val_records.jsonl",
                         "split_val_records.jsonl"}
    for n in ("jobs_records.jsonl", "split_records.jsonl"):        # the 3jobs files do not move
        assert open(os.path.join(d1, n)).read() == open(os.path.join(d2, n)).read()


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"ALL {len(tests)} REQUEST GRAMMAR TESTS PASSED")
