"""human_check_picks.txt + requests.jsonl -> data/golden/human_check/{sheet.csv, flows.jsonl} for a person to check.

    python training/golden/build_human_check.py --requests R.jsonl --pool-dir W [--batch 2]

Request text is copied from requests.jsonl unchanged. A draft flow is kept only when map_to_flows finds one AND it
passes every automatic check of verify_gold; otherwise the row has no draft and says so. Nothing here writes text
into a request or a flow. A sheet a person already marked is not overwritten (--force to do it anyway).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import golden_common as C  # noqa: E402
import gold_lib as L  # noqa: E402

OUT = C.REPO / "data" / "golden" / "human_check"
TEMPLATE_SOURCE = "office_template"   # the same as verify_gold.TEMPLATE_SOURCE
COLUMNS = ["id", "request", "steps", "check this", "verdict", "fix"]
NO_DRAFT = "NO DRAFT - the computer could not make one it trusts. Do not mark this row yes."
KEEP = ("id", "src", "src_id", "url", "license", "license_sa", "eval_only")


def plain_steps(flow, cat, allowed=()):
    """One numbered line per step, sub-steps indented; steps the request does not word are marked."""
    from ooa_format import step_text
    lines = []

    def go(steps, depth):
        for s in steps or []:
            lines.append("   " * depth + f"{len(lines) + 1}. {step_text(s, cat)}")
            for key, value in s.items():
                if key != "args" and isinstance(value, list):
                    subs = [x for x in value if isinstance(x, dict)]
                    go([x for x in subs if "action" in x], depth + 1)
                    for x in subs:
                        if "action" not in x:
                            go(x.get("steps"), depth + 1)

    go(flow.get("steps"), 0)
    for a in allowed:
        lines[a["step"] - 1] += f" (added: needed for step {a['needed_for']})"
    asked = [v["description"] for v in flow.get("variables") or [] if v.get("direction") == "input"]
    if asked:
        lines.append("You will be asked for:")
        lines += [f" - {d}" for d in asked]
    return "\n".join(lines)


def draft_from_template(req, index, cat):
    """(candidate_source, flow, why). An office_templates draft is kept only when it passes every automatic check of
    verify_gold; a person reviews it, so necessary open / read steps pass too (put in req["allowed_steps"])."""
    import extract_requests as X
    import office_templates as T
    import verify_gold as V
    req.pop("allowed_steps", None)
    got = T.candidate(req["text"])
    if not got:
        return None, None, []
    row = dict(req, flow=got[1], candidate_source=TEMPLATE_SOURCE, candidate_request="", mode="match",
               substitutions=[], format_words=req.get("format_words") or X.format_words(req["text"]))
    kept, why, _ = V.check_row(row, index, cat, "auto", person_reviews=True)
    if kept is None:
        return None, None, [f"template {got[0]}: {w}" for w in why]
    if not T.reviewed(got[0], req["text"]):
        return None, None, [f"template {got[0]}: not reviewed for this wording"]
    if kept.get("allowed_steps"):
        req["allowed_steps"] = kept["allowed_steps"]
    return TEMPLATE_SOURCE, kept["flow"], []


def excel_safe(text):
    """A cell Excel would read as a formula gets a leading apostrophe (flows.jsonl keeps the exact text)."""
    return "'" + text if text.startswith(("=", "+", "-", "@")) else text


def marked(sheet):
    if not Path(sheet).is_file():
        return False
    text = Path(sheet).read_bytes().decode("utf-8-sig", errors="replace")
    delim = ";" if text.split("\n", 1)[0].count(";") > text.split("\n", 1)[0].count(",") else ","
    return any((r.get("verdict") or "").strip() or (r.get("fix") or "").strip()
               for r in csv.DictReader(text.splitlines(True), delimiter=delim))


def write(out, rows, cat):
    """rows: request rows, each with 'flow' (None: no draft) and 'why'."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    C.write_jsonl(out / "flows.jsonl",
                  [dict({k: r.get(k) for k in KEEP}, request=r["text"], flow=r["flow"], no_draft_reasons=r["why"],
                        **{k: r[k] for k in ("candidate_source", "allowed_steps") if r.get(k)})
                   for r in rows])
    with open(out / "sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        import office_templates as T
        for r in rows:
            steps = plain_steps(r["flow"], cat, r.get("allowed_steps") or ()) if r["flow"] else NO_DRAFT
            note = T.CHECK_NOTES.get(r["flow"]["id"], "") if r.get("candidate_source") == TEMPLATE_SOURCE else ""
            w.writerow([r["id"], excel_safe(r["text"]), steps, note, "", ""])


def main(argv=None):
    cat_path, schema = L.default_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", default=str(C.work_dir() / "requests.jsonl"))
    ap.add_argument("--pool-dir", default=str(C.work_dir()))
    ap.add_argument("--batch", type=int, default=1,
                    help="2 and up: human_check<N>_picks.txt -> data/golden/human_check<N>, drafted rows first")
    ap.add_argument("--picks")
    ap.add_argument("--out")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--templates-only", action="store_true",
                    help="rows from the existing flows.jsonl (no requests file or pool needed); only templates draft")
    a = ap.parse_args(argv)
    name = "" if a.batch == 1 else str(a.batch)
    a.picks = a.picks or str(HERE / f"human_check{name}_picks.txt")
    a.out = a.out or str(OUT.with_name(OUT.name + name))
    if marked(Path(a.out) / "sheet.csv") and not a.force:
        raise SystemExit("sheet.csv already has a person's marks; not overwritten (--force to overwrite)")
    import map_to_flows as M
    import verify_gold as V
    L.configure(cat_path, schema)
    index = L.load_index(cat_path)
    cat = {e["id"]: e for e in C.read_jsonl(cat_path)}
    rows = []
    if a.templates_only:
        for old in C.read_jsonl(Path(a.out) / "flows.jsonl"):
            req = {k: old.get(k) for k in KEEP}
            req["text"] = old["request"]
            if old.get("flow") and old.get("candidate_source") != TEMPLATE_SOURCE:
                rows.append(dict(req, flow=old["flow"], why=[]))     # a draft from map_to_flows is left as it is
                continue
            source, flow, why = draft_from_template(req, index, cat)
            base = [w for w in old.get("no_draft_reasons") or [] if not w.startswith("template ")]
            rows.append(dict(req, flow=flow, why=[] if flow else base + why, candidate_source=source))
    else:
        reqs = {r["id"]: r for r in C.read_jsonl(a.requests)}
        ids = [x.strip() for x in Path(a.picks).read_text(encoding="utf-8").splitlines()
               if x.strip() and not x.startswith("#")]
        pool = M.Pool(M.load_pool(a.pool_dir, M.POOL_N, 26, cat_path, schema), index)
        for rid in ids[:200]:
            req = reqs[rid]
            best, why = M.map_one(req, pool, index)
            flow, source = None, None
            if best and not why:
                got, why, _ = V.check_row(dict(M.auto_row(req, best)), index, cat, "auto")
                flow = got and got["flow"]
            if not flow:
                source, flow, twhy = draft_from_template(req, index, cat)
                why = [] if flow else why + twhy
            rows.append(dict(req, flow=flow, why=why, candidate_source=source))
    if a.batch > 1:
        rows.sort(key=lambda r: not r["flow"])          # drafted rows first, otherwise the picks' order
    write(a.out, rows, cat)
    print(f"[human_check] {len(rows)} requests, {sum(bool(r['flow']) for r in rows)} with a draft -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
