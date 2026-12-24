"""import_checked and build_human_check: only a checked "yes" is imported, licences stay apart, eval-only never trains.
Run: python -m pytest training/golden/test_import_checked.py -q   (needs OOA_CATALOG and OOA_SCHEMA)
"""
import csv

import pytest

from test_golden_gold import CAT, CSV_TO_JSON, SCHEMA, C, cat, pytestmark  # noqa: F401
import build_human_check as B
import import_checked as I

EVAL_SRC = sorted(I.eval_only_sources())[0]


def row(rid, flow=CSV_TO_JSON, **kw):
    return dict({"id": rid, "text": "placeholder", "src": "tldr_pages", "license": "CC-BY-4.0", "license_sa": False,
                 "eval_only": False, "flow": flow, "why": [] if flow else ["no draft"]}, **kw)


def mark(folder, marks, delim=",", encoding="utf-8-sig"):
    with open(folder / "sheet.csv", "w", encoding=encoding, newline="") as f:
        w = csv.writer(f, delimiter=delim)
        w.writerow(B.COLUMNS)
        for rid, verdict, fix in marks:
            w.writerow([rid, "edited by excel", "", "", verdict, fix])


def test_import(tmp_path):
    rows = [row("plain"), row("sa", license_sa=True), row("ev", eval_only=True), row("src_ev", src=EVAL_SRC),
            row("fix"), row("skip"), row("blank"), row("none", flow=None), row("both"),
            row("bad", flow={"steps": []})]
    B.write(tmp_path, rows, cat())
    mark(tmp_path, [("plain", " Yes ", ""), ("sa", "yes", ""), ("ev", "yes", ""), ("src_ev", "yes", ""),
                    ("fix", "fix", "wrong file"), ("skip", "skip", ""), ("blank", "", ""), ("none", "yes", ""),
                    ("both", "yes", "but"), ("bad", "yes", ""), ("plain", "yes", ""), ("zzz", "yes", "")])
    out, listed = I.run(tmp_path, CAT, SCHEMA, log=lambda *a: None)
    ids = {n: [r["id"] for r in v] for n, v in out.items()}
    assert ids == {"checked.jsonl": ["plain"], "checked_sa.jsonl": ["sa"], "checked_eval.jsonl": ["ev", "src_ev"]}
    assert out["checked.jsonl"][0]["text"] == "placeholder"
    assert [x["id"] for x in listed] == ["fix", "skip", "blank", "none", "both", "bad", "plain", "zzz"]
    assert len(C.read_jsonl(tmp_path / "checked" / "checked.jsonl")) == 1
    with open(tmp_path / "checked" / "not_imported.csv", encoding="utf-8-sig", newline="") as f:
        got = {x["id"]: x for x in csv.DictReader(f)}
    assert got["skip"]["fix"] == "" and got["skip"]["why"] == ""  # empty cells stay empty


@pytest.mark.parametrize("delim,encoding", [(";", "utf-8-sig"), (",", "cp1252")])
def test_sheet_saved_by_excel(tmp_path, delim, encoding):
    B.write(tmp_path, [row("plain")], cat())
    mark(tmp_path, [("plain", "yes", "")], delim, encoding)
    assert [r["verdict"] for r in I.read_sheet(tmp_path / "sheet.csv")] == ["yes"]
    assert B.marked(tmp_path / "sheet.csv")


def test_sheet_without_draft_says_so(tmp_path):
    B.write(tmp_path, [row("none", flow=None), row("plain", text="=1+1")], cat())
    got = I.read_sheet(tmp_path / "sheet.csv")
    assert got[0]["steps"] == B.NO_DRAFT and got[1]["steps"].startswith("1. ") and got[1]["request"] == "'=1+1"
    assert not B.marked(tmp_path / "sheet.csv")
