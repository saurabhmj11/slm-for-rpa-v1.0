"""Glue drills (dataflow_families/glue_drills.py): every row passes StrictCheck + Checker through gen_dataflow.generate,
carries its glue step, and the glue is NEEDED: dropping to_records / list/size / from_records / get_name makes
StrictCheck fail; add_item fills the very list that size / from_records reads, inside the loop; excel/close (with a
save) comes after the last edit and before the saved file is used. Also: wording variety (Hinglish, the second part
first) and distinct action sequences.
Run: python test_glue_drills.py   (from training/; set OOA_SCHEMA to the platform flow schema if it is elsewhere)"""
import json
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_dataflow as G                                       # noqa: E402
import ooa_reward as R                                         # noqa: E402
from dataflow_families import glue_drills as GD                # noqa: E402

ROOT = HERE.parent
SCHEMA = os.environ.get("OOA_SCHEMA") or str(ROOT / "platform" / "contracts" / "flow-schema" / "flow.v1.json")
CHECKER = G.Checker(str(ROOT / "data" / "catalog" / "catalog.jsonl"), SCHEMA)
STRICT = G.StrictCheck(CHECKER.cat)
GUARD = G.LeakGuard()
PER = 200
FAILS = []
GLUE = {"records_loop": ["ooa.datatable/to_records"],
        "collect_count": ["ooa.list/add_item", "ooa.list/size"],
        "records_table": ["ooa.list/add_item", "ooa.datatable/from_records"],
        "name_into": ["ooa.file/get_name"],
        "excel_edit": ["ooa.excel/close"]}
DROP = {"records_loop": "ooa.datatable/to_records", "collect_count": "ooa.list/size",
        "records_table": "ooa.datatable/from_records", "name_into": "ooa.file/get_name"}
EDITS = {"ooa.excel/set_cell", "ooa.excel/set_formula", "ooa.excel/add_sheet", "ooa.excel/write_table",
         "ooa.excel/sort_range", "ooa.excel/format_cells", "ooa.excel/autofit_columns", "ooa.excel/remove_duplicates"}
HING = re.compile(r"\b(karo|padho|banao|hai|ki|ko|aur|phir)\b")
REV = re.compile(r"(but first|before that|to do that|after you|once you have)", re.I)


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {detail}"))
    if not ok:
        FAILS.append(name)


def drop(nodes, action):
    out = []
    for s in nodes:
        if s.get("action") == action:
            continue
        s = dict(s)
        for k in ("children", "else", "finally"):
            if k in s:
                s[k] = drop(s[k], action)
        if "catch" in s:
            s["catch"] = [dict(c, children=drop(c.get("children") or [], action)) for c in s["catch"]]
        out.append(s)
    return out


def made(fam, n, seed):
    """Call the family directly (keeping the builder) -> [(request, flow, builder)]."""
    rng, rows = random.Random(seed), []
    for _ in range(n):
        holder = []

        def B():
            b = G.StrictBuilder(CHECKER.cat)
            holder.append(b)
            return b
        got = GD.FAMILIES[fam][0](B, rng)
        if got:
            rows.append((re.sub(r"\s+", " ", got[0]).strip(), got[1], holder[-1]))
    return rows


def test_catalog():
    ids = {a for v in GLUE.values() for a in v}
    check("every glue action is in the catalog", all(a in CHECKER.cat for a in ids), [a for a in ids if a not in CHECKER.cat])
    for a, k in [("ooa.datatable/to_records", "records"), ("ooa.datatable/from_records", "table"), ("ooa.list/size", "count")]:
        outs = {o["name"] for o in CHECKER.cat[a]["outputs"]}
        check(f"{a} outputs '{k}'", k in outs, outs)
    gn = {o["name"] for o in CHECKER.cat["ooa.file/get_name"]["outputs"]}
    check("file/get_name gives name and name_without_extension", {"name", "name_without_extension"} <= gn, gn)


def test_generate(fam, seed):
    rep = {}
    rows = G.generate({fam: GD.FAMILIES[fam]}, PER, random.Random(seed), CHECKER, GUARD, STRICT, report=rep)
    check(f"{fam}: {PER} rows pass StrictCheck + Checker", len(rows) == PER, f"{len(rows)} made, rejects {rep.get('why')}")
    bad = [r["request"] for r in rows if not r["source"].endswith(f"{fam}") or r["kind"] != "flow"]
    check(f"{fam}: rows are neutral flow records with the source tag", not bad, bad[:2])
    miss = [r["request"][:100] for r in rows if not set(GLUE[fam]) <= set(R.actions_of(r["flow"]))]
    check(f"{fam}: every row has its glue {GLUE[fam]}", not miss, miss[:3])
    leak = [r["request"] for r in rows if re.search(r"\booa\.|core/|\$\w", r["request"])]
    check(f"{fam}: requests name no action ids or variables", not leak, leak[:2])
    hing = sum(bool(HING.search(r["request"])) for r in rows) / len(rows)
    check(f"{fam}: some Hinglish ({hing:.0%}, 3-30%)", 0.03 <= hing <= 0.30, hing)
    return rows


def test_needed(fam, seed, n=150):
    rows = made(fam, n, seed)
    clean = [(q, f, b) for q, f, b in rows if not STRICT.problems(q, f, b)]
    check(f"{fam}: {len(clean)}/{len(rows)} built rows pass StrictCheck (>= 95%)", len(clean) >= 0.95 * len(rows))
    if fam in DROP:
        still = []
        for q, f, b in clean:
            g = dict(f, steps=drop(f["steps"], DROP[fam]))
            if not STRICT.problems(q, g, b):
                still.append(q[:100])
        check(f"{fam}: without {DROP[fam]} every flow fails StrictCheck", not still, still[:3])
    if fam in ("collect_count", "records_table"):
        bad = []
        reader = "ooa.list/size" if fam == "collect_count" else "ooa.datatable/from_records"
        for q, f, b in clean:
            loops = [s for s in R.walk(f["steps"]) if s.get("action") == "core/loop"]
            adds = [s for lp in loops for s in R.walk(lp.get("children") or []) if s.get("action") == "ooa.list/add_item"]
            rd = [s for s in R.walk(f["steps"]) if s.get("action") == reader]
            key = "list" if reader == "ooa.list/size" else "records"
            if not adds or not rd or any(a["args"]["list"] != rd[0]["args"][key] or a["out"]["list"] != a["args"]["list"].strip("$")
                                         for a in adds):
                bad.append(q[:100])
        check(f"{fam}: add_item inside the loop fills the list {reader} reads", not bad, bad[:3])
    if fam == "excel_edit":
        bad = []
        for q, f, b in clean:
            top = [s.get("action") for s in f["steps"]]
            last_edit = max(i for i, a in enumerate(top) if a in EDITS)
            closes = [i for i, a in enumerate(top) if a == "ooa.excel/close"]
            c = closes[-1] if closes else -1
            saved = f["steps"][c]["args"].get("save") is True or "ooa.excel/save" in top[last_edit:c]
            use = [i for i, a in enumerate(top) if a in ("ooa.email/send", "ooa.file/copy", "ooa.file/get_name")]
            if not (last_edit < c and saved and use and min(use) > c):
                bad.append(q[:100])
        check("excel_edit: close with save after the last edit, before the file is used", not bad, bad[:3])


def test_grounded(rows_by_fam):
    """Each row field a records_loop / collect_count flow reads is a column the request names; a count of failures
    says so; excel_edit names no sheet the flow does not use."""
    unsaid = []
    for fam in ("records_loop", "collect_count"):
        for r in rows_by_fam.get(fam, []):
            s, q = json.dumps(r["flow"]), r["request"].lower()
            its = {st["args"].get("as") for st in R.walk(r["flow"]["steps"]) if st.get("action") == "core/loop"}
            cols = set(re.findall(r"\$\{?\w+\['([^']+)'\]", s))
            cols |= {c for it in its if it for c in re.findall(r"\$\{?" + re.escape(it) + r"\.([A-Za-z]\w*)", s)}
            miss = [c for c in cols if c.lower() not in q]
            if miss:
                unsaid.append((miss, r["request"][:100]))
    check("records_loop / collect_count: every column a flow reads is named in the request", not unsaid, unsaid[:3])
    quiet = []
    for r in rows_by_fam.get("collect_count", []):
        s = json.dumps(r["flow"])
        if '"Log the failure"' in s and s.index('"Remember it"') > s.index('"Log the failure"') \
                and not re.search(r"fail", r["request"], re.I):
            quiet.append(r["request"][:120])
    check("collect_count: a count of failures says 'fail' in the request", not quiet, quiet[:3])
    lost = []
    for r in rows_by_fam.get("excel_edit", []):
        for t in re.findall(r"in sheet ([A-Z]\w*)|on the ([A-Z]\w*) sheet", r["request"]):
            nm = [x for x in t if x][0]
            if nm not in json.dumps(r["flow"]):
                lost.append(r["request"][:120])
    check("excel_edit: a sheet the request names is in the flow", not lost, lost[:3])


def test_variety(rows_by_fam):
    allrows = [r for rs in rows_by_fam.values() for r in rs]
    rev = sum(bool(REV.search(r["request"])) for r in allrows) / len(allrows)
    check(f"some requests name the second part first ({rev:.0%}, >= 8%)", rev >= 0.08, rev)
    seqs = {tuple(R.actions_of(r["flow"])) for r in allrows}
    check(f"{len(seqs)} distinct action sequences in {len(allrows)} rows (>= 25%)", len(seqs) >= 0.25 * len(allrows))
    names = {v["name"] for r in allrows for v in r["flow"]["variables"]}
    check(f"{len(names)} distinct variable names (>= 120)", len(names) >= 120)


if __name__ == "__main__":
    test_catalog()
    by = {}
    for i, fam in enumerate(GLUE):
        by[fam] = test_generate(fam, 100 + i)
        test_needed(fam, 200 + i)
    test_variety(by)
    test_grounded(by)
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
