"""data/golden/human_check/sheet.csv (marked by a person) -> checked files.

    python training/golden/import_checked.py [--folder data/golden/human_check2]

Rows marked yes are checked again by verify_gold (the checker is the hard check, as for any person's row) and written to
    checked/checked.jsonl       may be used for training
    checked/checked_sa.jsonl    share-alike licence: may be used for training, kept apart
    checked/checked_eval.jsonl  evaluation-only sources: never training
Every other row (fix, skip, blank, or a yes that fails a check) is only listed in checked/not_imported.csv.
The request and flow come from flows.jsonl, never from the sheet, so edits Excel made to the text are ignored.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import golden_common as C  # noqa: E402
import gold_lib as L  # noqa: E402
from build_human_check import excel_safe  # noqa: E402

FOLDER = C.REPO / "data" / "golden" / "human_check"
FILES = ("checked.jsonl", "checked_sa.jsonl", "checked_eval.jsonl")


def read_sheet(path):
    """Excel may save the sheet as UTF-8 or the local code page, with commas or semicolons."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    head = text.split("\n", 1)[0]
    delim = max(",;\t", key=head.count)
    rows = list(csv.DictReader(text.splitlines(True), delimiter=delim))
    if rows and not {"id", "verdict"} <= set(rows[0]):
        raise SystemExit(f"{path}: the columns id and verdict are needed")
    return rows


def eval_only_sources():
    return {sid for sid, s in C.load_sources()["sources"].items() if s.get("eval_only")}


def run(folder, catalog, schema, log=print):
    import verify_gold as V
    folder = Path(folder)
    L.configure(catalog, schema)
    index = L.load_index(catalog)
    cat = {e["id"]: e for e in C.read_jsonl(catalog)}
    drafts = {r["id"]: r for r in C.read_jsonl(folder / "flows.jsonl")}
    banned = eval_only_sources()
    out = {n: [] for n in FILES}
    listed, seen, counts = [], set(), Counter()
    for r in read_sheet(folder / "sheet.csv"):
        rid = (r.get("id") or "").strip()
        verdict = (r.get("verdict") or "").strip().lower()
        fix = (r.get("fix") or "").strip()
        if not rid:
            continue
        why = ""
        d = drafts.get(rid)
        if rid in seen:
            why = "id appears twice"
        elif d is None:
            why = "unknown id"
        elif verdict != "yes":
            why = "" if verdict in ("fix", "skip", "") else "verdict is not yes, fix or skip"
        elif fix:
            why = "marked yes but the fix column is filled"
        elif not d.get("flow"):
            why = "marked yes but there is no draft"
        else:
            row = dict(d, text=d["request"], mode="human")
            row.pop("request")
            row.pop("no_draft_reasons", None)
            got, reasons, _ = V.check_row(row, index, cat, "human")
            if got is None:
                why = "failed the check: " + "; ".join(reasons)
            else:
                seen.add(rid)
                got.update(checked_by="person", batch=folder.name)
                name = "checked_eval.jsonl" if got.get("eval_only") or got.get("src") in banned else \
                    "checked_sa.jsonl" if got.get("license_sa") else "checked.jsonl"
                out[name].append(got)
                counts["yes"] += 1
                continue
        seen.add(rid)
        counts[verdict or "blank"] += 1
        listed.append({"id": rid, "verdict": verdict, "fix": fix, "why": why})
    for name, rows in out.items():
        C.write_jsonl(folder / "checked" / name, rows)
    with open(folder / "checked" / "not_imported.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "verdict", "fix", "why"])
        w.writeheader()
        w.writerows({k: excel_safe(v) for k, v in x.items()} for x in listed)
    log(f"[import] imported {sum(map(len, out.values()))}: " + ", ".join(f"{n} {len(v)}" for n, v in out.items()))
    log(f"[import] marks: {dict(counts)}; not imported: {len(listed)} -> {folder / 'checked' / 'not_imported.csv'}")
    return out, listed


def main(argv=None):
    cat, schema = L.default_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default=str(FOLDER))
    ap.add_argument("--catalog", default=cat)
    ap.add_argument("--schema", default=schema)
    a = ap.parse_args(argv)
    run(a.folder, a.catalog, a.schema)
    return 0


if __name__ == "__main__":
    sys.exit(main())
