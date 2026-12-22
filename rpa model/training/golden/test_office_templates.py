"""office_templates: conservative matching, runnable flows, and every kept draft passes verify_gold's checks.
Run: python -m pytest training/golden/test_office_templates.py -q   (needs OOA_CATALOG and OOA_SCHEMA)
"""
import csv

import pytest

from test_golden_gold import CAT, SCHEMA, C, L, cat, index, pytestmark  # noqa: F401
import build_human_check as B
import import_checked as I
import office_templates as T

ROWS = C.read_jsonl(I.FOLDER / "flows.jsonl")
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
    assert DRAFTED
    (tmp_path / "flows.jsonl").write_bytes((I.FOLDER / "flows.jsonl").read_bytes())
    with open(I.FOLDER / "sheet.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {r["id"] for r in DRAFTED}
    with open(tmp_path / "sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=B.COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, verdict="yes" if r["id"] in ids else ""))
    out, _ = I.run(tmp_path, CAT, SCHEMA, log=lambda *a: None)
    assert {r["id"] for v in out.values() for r in v} == ids
