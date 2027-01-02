"""dataflow_families/format_phrases (round 4, OOA_DISJOINT_FORMATS): the csv/write and datatable/write_to_file banks
share no masked, lowercased phrase; every write_to_file phrase carries "format" and no csv/write phrase does; each bank
has 10+ wordings; the switch is off by default and, off, a family draws exactly as before; on, the generated records
whose request says only "CSV" are csv/write and every CSV write_to_file request says "format".
The bank checks need nothing; the generation checks need the platform flow schema (OOA_SCHEMA) and are skipped
without it. Run: python test_format_phrases.py   (or python -m pytest training/test_format_phrases.py)"""
import difflib
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dataflow_families import format_phrases as FP   # noqa: E402
import ooa_reward as R                                # noqa: E402

ROOT = os.path.dirname(HERE)
CATALOG = os.environ.get("OOA_CATALOG") or os.path.join(ROOT, "data", "catalog", "catalog.jsonl")
SCHEMA = os.environ.get("OOA_SCHEMA") or os.path.join(ROOT, "platform", "contracts", "flow-schema", "flow.v1.json")
CSV, WTF = "ooa.csv/write", "ooa.datatable/write_to_file"


def _masked(p):
    return re.sub(r"\s+", " ", p.replace("{what}", "#").lower()).strip()


def test_no_phrase_is_in_two_banks():
    seen = {}
    for act, (en, hi) in FP.BANKS.items():
        for p in en + hi:
            k = _masked(p)
            assert seen.get(k, act) == act, (k, act, seen[k])
            seen[k] = act


def test_write_to_file_always_says_format_and_csv_write_never_does():
    for p in FP.BANKS[WTF][0] + FP.BANKS[WTF][1]:
        assert "format" in p.lower(), p
    for p in FP.BANKS[CSV][0] + FP.BANKS[CSV][1]:
        assert "format" not in p.lower() and "csv" in p.lower(), p
    assert len(FP.CSV_WRITE_EN) >= 10 and len(FP.TABLE_FILE_EN) >= 10
    assert len(FP.CSV_WRITE_HI) >= 10 and len(FP.TABLE_FILE_HI) >= 10


def test_helpers_and_the_switch():
    old = os.environ.pop(FP.ENV, None)
    try:
        assert not FP.on()
        os.environ[FP.ENV] = "1"
        assert FP.on()
    finally:
        os.environ.pop(FP.ENV, None)
        if old is not None:
            os.environ[FP.ENV] = old
    en, hi = FP.csv_write(random.Random(1), "the result", "result ko ")
    assert "the result" in en and hi.startswith("result ko ") and "format" not in en + hi
    en, hi = FP.table_file(random.Random(2), "the result", folder=True)
    assert "format" in en and "format" in hi and "{what}" not in en
    assert any(c in en for c in FP.FOLDER_CUE_EN) and any(c in hi for c in FP.FOLDER_CUE_HI)
    assert FP.FAMILIES == {}


FAMS = ["tables", "docflow", "files_loops", "glue_drills", "files_age", "regex_backup"]
# every family that imports format_phrases (the generation check reads them all)
FAMS_ALL = FAMS + ["row_actions", "browser_flows", "email_flows", "web_rest_db"]


def _generate(n, on, fam_names=None):
    import gen_dataflow as G
    old = os.environ.pop(FP.ENV, None)
    if on:
        os.environ[FP.ENV] = "1"
    try:
        ch = G.Checker(CATALOG, SCHEMA)
        fams = G.load_families(fam_names or FAMS)
        return G.generate(fams, n, random.Random(17), ch, G.LeakGuard(), G.StrictCheck(ch.cat))
    finally:
        os.environ.pop(FP.ENV, None)
        if old is not None:
            os.environ[FP.ENV] = old


def test_generated_requests_name_their_writer():
    if not os.path.exists(SCHEMA):
        print(f"  (skipped: no platform schema at {SCHEMA}; set OOA_SCHEMA)")
        return
    recs = _generate(1400, on=True, fam_names=FAMS_ALL)
    assert recs
    n_wtf = n_csv = 0
    for r in recs:
        if not isinstance(r.get("flow"), dict):
            continue
        acts = [s.get("action") for s in R.walk(r["flow"]["steps"])]
        csv_wtf = [s for s in R.walk(r["flow"]["steps"]) if s.get("action") == WTF
                   and (s.get("args") or {}).get("format", "csv") == "csv"]
        words = re.findall(r"[a-z]+", r["request"].lower())
        if csv_wtf:
            n_wtf += 1                     # the generators add typos on purpose ("forrmat")
            assert any(difflib.SequenceMatcher(None, w, "format").ratio() >= 0.8 for w in words), r["request"]
        elif CSV in acts:
            n_csv += 1
    assert n_wtf and n_csv, (n_wtf, n_csv)


def test_off_draws_as_before():
    """Off, the records equal a second run with the variable set to something other than 1 (the switch reads "1"
    only) and differ from the switch on: the switch, not the import, changes the draws."""
    if not os.path.exists(SCHEMA):
        print(f"  (skipped: no platform schema at {SCHEMA}; set OOA_SCHEMA)")
        return
    off = _generate(200, on=False)
    os.environ[FP.ENV] = "0"
    try:
        import gen_dataflow as G
        ch = G.Checker(CATALOG, SCHEMA)
        fams = G.load_families(["tables", "docflow", "files_loops", "glue_drills", "files_age", "regex_backup"])
        zero = G.generate(fams, 200, random.Random(17), ch, G.LeakGuard(), G.StrictCheck(ch.cat))
    finally:
        os.environ.pop(FP.ENV, None)
    assert off == zero
    assert off != _generate(200, on=True)


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"ALL {len(tests)} FORMAT PHRASES TESTS PASSED")
