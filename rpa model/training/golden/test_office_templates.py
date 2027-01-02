"""office_templates: conservative matching, runnable flows, and every kept draft passes verify_gold's checks.
Run: python -m pytest training/golden/test_office_templates.py -q   (needs OOA_CATALOG and OOA_SCHEMA)
"""
import csv

import pytest

from test_golden_gold import CAT, SCHEMA, C, L, cat, index, pytestmark  # noqa: F401
import build_human_check as B
import import_checked as I
import office_templates as T
import verify_gold as V
import extract_requests as X
import ooa_reward as R

FOLDERS = [I.FOLDER, I.FOLDER.with_name("human_check2")]
ROWS = [r for folder in FOLDERS for r in C.read_jsonl(folder / "flows.jsonl")]
MATCHED = [r for r in ROWS if T.matches(r["request"])]
DRAFTED = [r for r in ROWS if r.get("candidate_source") == B.TEMPLATE_SOURCE]


@pytest.mark.parametrize("text", [
    "Merge a list of PDF files and email the result",
    "Split each page of a PDF file into a separate file and upload it to Google Drive",
    "Copy all files from multiple subfolders into a folder, then delete the originals",
    "Recursively go through 'a' and copy any .jpg files older than a week into a directory named 'b' if new",
    "Make me a sandwich",
])
def test_no_draft_for_requests_that_ask_for_more(text):
    assert T.draft(text) is None


@pytest.mark.parametrize("r", MATCHED, ids=[r["id"] for r in MATCHED])
def test_every_template_flow_is_runnable(r):
    index()
    flow = T.candidate(r["request"])[1]
    fixed, _, removed = L.add_only_repair(flow, cat())
    assert not removed
    assert L.flow_problems(fixed) == []
    assert L.bookkeeping_issues(fixed) == []


@pytest.mark.parametrize("r", DRAFTED, ids=[r["id"] for r in DRAFTED])
def test_kept_drafts_pass_every_check(r):
    req = dict(r, text=r["request"])
    source, flow, why = B.draft_from_template(req, index(), cat())
    assert why == [] and source == B.TEMPLATE_SOURCE and flow == r["flow"]


# every one adds or changes something the reviewed flow does not do
NEAR = [
    "{} and then delete the originals", "{} and email me the result", "{} every Monday", "{} if the file is new",
    "{}, but skip hidden files", "{} and zip them", "{} older than 30 days", "{} larger than 5 MB",
    "{} and rename them with today's date", "{} without overwriting and write a log", "When a file arrives, {}",
    "Do not {}", "{} and upload a copy to SharePoint", "{}, sorted by date", "{} and print it",
    "{} except the ones from last year", "{} then move it to the archive", "How do I {}?", "{} with a password",
    "{} and notify the team in Teams",
]


@pytest.mark.parametrize("r", DRAFTED, ids=[r["id"] for r in DRAFTED])
@pytest.mark.parametrize("near", NEAR)
def test_near_miss_declines(r, near):
    text = r["request"].rstrip(" .!?")
    assert T.draft(r["request"]) is not None
    assert T.draft(near.format(text)) is None


@pytest.mark.parametrize("family", sorted(T.REVIEWED))
def test_every_reviewed_family_has_a_note(family):
    assert T.CHECK_NOTES[family]


def test_yes_on_a_copy_of_the_sheet_is_imported(tmp_path):
    folder = I.FOLDER          # the second sheet has no draft to say yes to
    assert DRAFTED
    drafted = [r for r in C.read_jsonl(folder / "flows.jsonl") if r.get("candidate_source") == B.TEMPLATE_SOURCE]
    (tmp_path / "flows.jsonl").write_bytes((folder / "flows.jsonl").read_bytes())
    with open(folder / "sheet.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {r["id"] for r in drafted}
    with open(tmp_path / "sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=B.COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, verdict="yes" if r["id"] in ids else ""))
    out, _ = I.run(tmp_path, CAT, SCHEMA, log=lambda *a: None)
    got = {r["id"]: r for v in out.values() for r in v}
    assert set(got) == ids
    assert all(got[r["id"]].get("allowed_steps") == r.get("allowed_steps") for r in drafted)


def test_second_sheet_is_separate_and_drafts_come_first():
    first, second = (C.read_jsonl(f / "flows.jsonl") for f in FOLDERS)
    assert not {r["id"] for r in first} & {r["id"] for r in second}
    has = [bool(r["flow"]) for r in second]
    assert has == sorted(has, reverse=True)


# "read data ... write to excel file" cannot be drafted exactly: a safe flow needs steps the checker says were not asked
def test_pdf_data_to_excel_declines():
    assert T.draft("Uipath(RPA) : read data from the PDF file and write to Excel file") is None


# ---- necessary steps: allowed only for a template draft a person reviews, never for auto gold
def _flow(*steps):
    return {"steps": [dict({"id": f"s{n}", "args": {}}, **s) for n, s in enumerate(steps, 1)]}


OPEN = {"action": "ooa.excel/open", "args": {"path": "$p"}}
READ = {"action": "ooa.excel/get_all_cells", "out": {"table": "rows"}}
USE = {"action": "ooa.csv/write", "args": {"table": "$rows", "path": "$o"}}
CLOSE = {"action": "ooa.excel/close"}


def test_necessary_needs_a_later_step_that_depends():
    assert L.necessary_steps(_flow(OPEN, READ, CLOSE, USE)) == {1: 2, 2: 4}
    assert L.necessary_steps(_flow(OPEN, CLOSE, READ)) == {}            # used only after the close; output unread
    assert L.necessary_steps(_flow(USE, READ)) == {}                    # consumed before, not after
    again = dict(READ, action="ooa.csv/read")
    assert L.necessary_steps(_flow(READ, again, USE)) == {2: 3}         # overwritten before anything read it
    assert L.split_necessary(_flow(READ, USE, READ), [READ["action"]]) == ([READ["action"]], [])


@pytest.mark.parametrize("step", [
    {"action": a, "args": {"table": "$x", "path": "$p"}, "out": {"table": "rows"}} for a in (
        "ooa.email/send", "ooa.file/delete", "ooa.file/move", "ooa.file/copy", "ooa.file/write_text",
        "ooa.datatable/filter", "ooa.datatable/sort", "ooa.datatable/delete_column", "ooa.excel/set_cell",
        "ooa.excel/create_workbook", "ooa.email/save_attachments", "ooa.database/query")
] + [
    dict(OPEN, args={"path": "$p", "create": True}),
    {"action": "ooa.email/get", "args": {"id": 1}, "out": {"table": "rows"}},     # marks the email read
    {"action": "ooa.pdf/extract_text", "args": {"output_file": "$o"}, "out": {"table": "rows"}},
], ids=lambda s: s["action"])
def test_data_changing_steps_are_never_necessary(step):
    flow = _flow(step, {"action": "ooa.excel/get_cell", "out": {"value": "v"}}, USE)
    assert 1 not in L.necessary_steps(flow)
    assert L.split_necessary(flow, [step["action"]]) == ([step["action"]], [])


ALLOWED = [r for r in DRAFTED if r.get("allowed_steps")]


@pytest.mark.parametrize("r", ALLOWED, ids=[r["id"] for r in ALLOWED])
def test_auto_tier_is_as_strict_as_before(r):
    row = dict(r, text=r["request"], mode="match", substitutions=[], candidate_request="",
               format_words=X.format_words(r["request"]))
    got, why, _ = V.check_row(row, index(), cat(), "auto")
    assert got is None and why and all(w.startswith("not asked for: ") for w in why)
    assert [w.split(": ")[1] for w in why] == L.unasked_actions(r["request"], r["flow"], index())
    other = dict(row, candidate_source=[])            # not a template draft: a reviewer does not loosen it either
    assert V.check_row(other, index(), cat(), "auto", person_reviews=True)[1] == why


@pytest.mark.parametrize("r", ALLOWED, ids=[r["id"] for r in ALLOWED])
def test_allowed_steps_are_recorded_and_marked(r):
    lines = B.plain_steps(r["flow"], cat(), r["allowed_steps"]).splitlines()
    plain = B.plain_steps(r["flow"], cat()).splitlines()
    for n, (a, b) in enumerate(zip(lines, plain), 1):
        hit = [x for x in r["allowed_steps"] if x["step"] == n]
        assert a == b + (f" (added: needed for step {hit[0]['needed_for']})" if hit else "")
    from ooa_format import step_text
    for x in r["allowed_steps"]:
        step = list(R.walk(r["flow"]["steps"]))[x["step"] - 1]
        assert step["action"] == x["action"] and step_text(step, cat()) in plain[x["step"] - 1]
