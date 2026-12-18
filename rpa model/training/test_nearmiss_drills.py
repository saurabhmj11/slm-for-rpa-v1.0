"""Near-miss contrast drills (dataflow_families/nearmiss_drills.py): every row passes StrictCheck + Checker, both sides of
each contrast are made about equally often, and each side's action appears in a flow exactly when its decisive phrasing
appears in the request (200 rows per contrast).
Run: python test_nearmiss_drills.py   (from training/; set OOA_SCHEMA to the platform flow schema if it is elsewhere)"""
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_dataflow as G                                       # noqa: E402
import ooa_reward as R                                         # noqa: E402
from dataflow_families import nearmiss_drills as N             # noqa: E402

ROOT = HERE.parent
SCHEMA = os.environ.get("OOA_SCHEMA") or str(ROOT / "platform" / "contracts" / "flow-schema" / "flow.v1.json")
CHECKER = G.Checker(str(ROOT / "data" / "catalog" / "catalog.jsonl"), SCHEMA)
STRICT = G.StrictCheck(CHECKER.cat)
GUARD = G.LeakGuard()
PER = 200
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {detail}"))
    if not ok:
        FAILS.append(name)


def test_ids_in_catalog():
    ids = {a for sides in N.DECIDE.values() for a in sides}
    missing = sorted(a for a in ids if a not in CHECKER.cat)
    check("every contrast action is in the catalog", not missing, missing)
    check("every contrast has a family", set(N.DECIDE) == set(N.FAMILIES), sorted(set(N.DECIDE) ^ set(N.FAMILIES)))


def test_contrast(fam, seed):
    rep = {}
    fams = {k: v for k, v in G.load_families({"nearmiss_drills"}).items() if k == "nearmiss_drills." + fam}
    rows = G.generate(fams, PER, random.Random(seed), CHECKER, GUARD, STRICT, report=rep)
    check(f"{fam}: {PER} rows pass StrictCheck + Checker", len(rows) == PER,
          f"{len(rows)} made, rejects {rep.get('why')}")
    sides = N.DECIDE[fam]
    for action, rx in sides.items():
        wrong = []
        n = 0
        for r in rows:
            has = action in set(R.actions_of(r["flow"]))
            n += has
            if has != bool(rx.search(r["request"])):
                wrong.append(("has" if has else "lacks") + f" {action}: {r['request'][:120]}")
        check(f"{fam}: {action} appears iff its phrasing does", not wrong, wrong[:3])
        share = n / max(1, len(rows))
        check(f"{fam}: {action} side is {share:.0%} of rows (35-65%)", 0.35 <= share <= 0.65, share)
    both = [r["request"] for r in rows if all(rx.search(r["request"]) for rx in sides.values())]
    check(f"{fam}: no request carries both sides' phrasing", not both, both[:2])
    bad = [r["request"] for r in rows if not r["source"] == "dataflow:nearmiss_drills." + fam]
    check(f"{fam}: rows carry the source tag", not bad, bad[:2])
    moves = [st for r in rows for st in R.walk(r["flow"]["steps"]) if st.get("action") == "ooa.file/move"]
    bare = [st["args"]["target"] for st in moves if not re.search(r"\\\$\{\w+\}$", st["args"]["target"])]
    check(f"{fam}: a file moved into a folder keeps its name (folder\\name target)", not bare, bare[:2])
    lifted = [r["request"][:120] for r in rows for st in R.walk(r["flow"]["steps"])
              if str((st.get("args") or {}).get("sql", "")).startswith("$")]
    check(f"{fam}: the SQL the request spells out stays in the flow", not lifted, lifted[:2])
    plural = [r["request"][:120] for r in rows if re.search(r"\btables\b", r["request"], re.I)]
    check(f"{fam}: no request asks for 'the tables' (the flow writes the first one)", not plural, plural[:2])


def test_shared_template():
    """The two sides of the pdf contrast share the wording: with the decisive object swapped, a text request reads
    like a table request (the rest of the sentence is the same template)."""
    a = N.f_pdf_text_or_table
    rng = random.Random(3)
    seen = {True: set(), False: set()}
    for _ in range(400):
        holder = []

        def B():
            b = G.StrictBuilder(CHECKER.cat)
            holder.append(b)
            return b
        req, flow = a(B, rng)
        table = "ooa.pdf/extract_tables" in set(R.actions_of(flow))
        masked = req.lower()
        for w in sorted(N.TABLE_OBJ + N.TEXT_OBJ + [N._bare(x) for x in N.TABLE_OBJ + N.TEXT_OBJ], key=len, reverse=True):
            masked = masked.replace(w.lower(), "<OBJ>")
        tail = masked.split("<OBJ>", 1)[-1][:25] if "<OBJ>" in masked else None
        if tail is not None:
            seen[table].add(tail)
    overlap = len(seen[True] & seen[False]) / max(1, min(len(seen[True]), len(seen[False])))
    check(f"pdf contrast: sides share the wording after the object ({overlap:.0%} overlap)", overlap >= 0.3, overlap)


if __name__ == "__main__":
    test_ids_in_catalog()
    for i, fam in enumerate(N.FAMILIES):
        test_contrast(fam, 100 + i)
    test_shared_template()
    print(("FAIL" if FAILS else "PASS") + f": {len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)
