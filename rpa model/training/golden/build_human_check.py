"""human_check_picks.txt + requests.jsonl -> data/golden/human_check/{sheet.csv, flows.jsonl} for a person to check.

    python training/golden/build_human_check.py --requests R.jsonl --pool-dir W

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
PICKS = HERE / "human_check_picks.txt"
COLUMNS = ["id", "request", "steps", "verdict", "fix"]
NO_DRAFT = "NO DRAFT - the computer could not make one it trusts. Do not mark this row yes."
KEEP = ("id", "src", "src_id", "url", "license", "license_sa", "eval_only")


def plain_steps(flow, cat):
    """One numbered line per step, sub-steps indented."""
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
    return "\n".join(lines)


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
                  [dict({k: r.get(k) for k in KEEP}, request=r["text"], flow=r["flow"], no_draft_reasons=r["why"])
                   for r in rows])
    with open(out / "sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            steps = plain_steps(r["flow"], cat) if r["flow"] else NO_DRAFT
            w.writerow([r["id"], excel_safe(r["text"]), steps, "", ""])


def main(argv=None):
    cat_path, schema = L.default_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", default=str(C.work_dir() / "requests.jsonl"))
    ap.add_argument("--pool-dir", default=str(C.work_dir()))
    ap.add_argument("--picks", default=str(PICKS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if marked(Path(a.out) / "sheet.csv") and not a.force:
        raise SystemExit("sheet.csv already has a person's marks; not overwritten (--force to overwrite)")
    import map_to_flows as M
    import verify_gold as V
    L.configure(cat_path, schema)
    index = L.load_index(cat_path)
    cat = {e["id"]: e for e in C.read_jsonl(cat_path)}
    reqs = {r["id"]: r for r in C.read_jsonl(a.requests)}
    ids = [x.strip() for x in Path(a.picks).read_text(encoding="utf-8").splitlines()
           if x.strip() and not x.startswith("#")]
    pool = M.Pool(M.load_pool(a.pool_dir, M.POOL_N, 26, cat_path, schema), index)
    rows = []
    for rid in ids[:200]:
        req = reqs[rid]
        best, why = M.map_one(req, pool, index)
        flow = None
        if best and not why:
            got, why, _ = V.check_row(dict(M.auto_row(req, best)), index, cat, "auto")
            flow = got and got["flow"]
        rows.append(dict(req, flow=flow, why=why))
    write(a.out, rows, cat)
    print(f"[human_check] {len(rows)} requests, {sum(bool(r['flow']) for r in rows)} with a draft -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
