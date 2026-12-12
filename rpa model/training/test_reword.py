"""reword.py (Hinglish and casual rewordings of finished flow records): literals survive verbatim, the meaning guard
rejects a rewrite that lost only / not / if / older than / then ..., every kept row passes StrictCheck + the platform
checker on the UNCHANGED flow, the source keeps its family (":reword" suffix), both registers come out near the asked
share, and the CLI writes what it says.
Run: python test_reword.py   (from training/; set OOA_SCHEMA to the platform flow schema if it is elsewhere)"""
import copy
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compose_flows as C                                      # noqa: E402
import gen_dataflow as G                                       # noqa: E402
import reword as W                                             # noqa: E402

ROOT = HERE.parent
SCHEMA = os.environ.get("OOA_SCHEMA") or str(ROOT / "platform" / "contracts" / "flow-schema" / "flow.v1.json")
CATALOG = str(ROOT / "data" / "catalog" / "catalog.jsonl")
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {detail}"))
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------------------------------------------------ unit checks
req = "Move the PDFs older than 30 days from Downloads to D:\\Archive\\2026 and email report_q1.xlsx to ops@acme.in"
masked, keep = W.mask(req, {"Downloads": False, "30": False})
check("mask keeps names, numbers, paths, files and emails out of the rewrite",
      all(x in keep for x in ("30", "Downloads", "D:\\Archive\\2026", "report_q1.xlsx", "ops@acme.in")), keep)
check("unmask(mask(x)) == x", W.unmask(masked, keep) == req)
check("a plain sentence-start word is not masked", not any(k.startswith("Move") for k in keep), keep)
m2, k2 = W.mask("From the Report sheet take the rows", {})
check("'From the Report' masks only 'Report'", k2 == ["Report"], k2)

rng = random.Random(3)
h = [W.unmask(W.hinglish(masked, random.Random(s), keep) or "", keep) for s in range(20)]
check("Hinglish: 'older than 30 days' -> '30 din se ... purani'", all("30 din se" in x and "purani" in x for x in h),
      h[:3])
check("Hinglish: prepositions become postpositions", all("Downloads se" in x for x in h), h[:3])
check("Hinglish: literals verbatim", all(all(k in x for k in keep) for x in h), h[:3])
check("Hinglish: is_hinglish on the result", all(W.is_hinglish(x) for x in h), h[:3])

check("guard: 'only' dropped is caught", W.meaning_lost("move only the pdfs", "pdfs move karo") == ["only"])
check("guard: 'sirf' keeps 'only'", W.meaning_lost("move only the pdfs", "sirf pdfs move karo") == [])
check("guard: 'not' dropped is caught", "not" in W.meaning_lost("files not modified in 30 days", "files 30 din"))
check("guard: 'then' -> 'phir' passes, dropped fails",
      W.meaning_lost("zip it then email it", "zip karo phir email karo") == [] and
      W.meaning_lost("zip it then email it", "zip karo, email karo") == ["order"])
check("guard: 'older than' kept as 'purani'", W.meaning_lost("older than 7 days", "7 din se purani") == [])
def _hing_all(text, seeds=8):
    m, k = W.mask(text, {})
    return [W.unmask(x, k) for x in (W.hinglish(m, random.Random(s), k) for s in range(seeds)) if x]


hs = _hing_all("read orders.csv and sort by Order ID (A to Z), then sort the rows on SKU Z to A and save it")
check("Hinglish: 'A to Z' / 'Z to A' stay whole (sort direction)",
      hs and all("A to Z" in x and "Z to A" in x for x in hs), hs[:2])
hs = _hing_all("read the report and emaail it to the finance team") + \
    _hing_all("save the file and attach it in an email to Priya")
check("Hinglish: 'to <person>' after a typo'd send verb or 'an email' is never 'me'",
      hs and not any(re.search(r"(finance team|Priya) me\b", x) for x in hs), hs[:3])
hs = _hing_all("remove the files in the Orders folder older than 90 days and log it")
check("Hinglish: 'the folder older than N days' is not split into 'older me than'",
      hs and not any("me than" in x for x in hs), hs[:2])
check("guard: 'everything else' is not an 'otherwise'", W.meaning_lost("everything else goes to X", "baaki sab X me") == [])

c = W.casual(W.mask("Please delete the logs in Temp older than 7 days.", {})[0], random.Random(5))
check("casual: lowercase, no 'Please', no final period", c == c.lower() and "please" not in c and not c.endswith("."),
      c)

check("base_family strips ':reword'", W.base_family("dataflow:files_age.zip_old:reword") == "files_age.zip_old" and
      W.base_family({"source": "dataflow:files_age.zip_old"}) == "files_age.zip_old")
check("compose_flows.family still splits the reworded source (family + ':reword')",
      C.family({"source": "dataflow:a.b:reword"}) == "a.b:reword")

# 'Email Subject' after a comma is a column, not an order to email something
m3, k3 = W.mask("append From Address, Email Subject and Date to the Excel register", {})
out3 = W.unmask(W.hinglish(m3, random.Random(1), k3) or "", k3)
check("a noun-ish verb without an object word is not read as a verb", "email karo" not in out3.lower(), out3)

# ------------------------------------------------------------------------------------------------ on generated records
checker = G.Checker(CATALOG, SCHEMA)
strict = G.StrictCheck(checker.cat)
fams = G.load_families()
recs = G.generate(fams, 260, random.Random(4), checker, G.LeakGuard(), strict)
recs = [r for r in recs if r.get("kind") == "flow"]
orig = {json.dumps(r["flow"], sort_keys=True): r for r in recs}
gate = W.Gate(CATALOG, SCHEMA)
rows, rep = W.run(copy.deepcopy(recs), 150, 9, 0.6, gate, log=lambda *a: None)
pool = [r for r in recs if not W.is_hinglish(r["request"])]
check("rows made (>= 90% of the asked 150, or of the pool)", len(rows) >= 0.9 * min(150, len(pool)),
      f"{len(rows)} of {len(pool)}")
check("acceptance >= 85%", len(rows) >= 0.85 * rep["tried"], rep)
nh = rep["made"].get("hinglish", 0)
# only requests of HING_MAX_CHARS or less get Hinglish (longer ones read badly), so the made share sits below 0.6
check("Hinglish share between 0.15 and 0.75 at --hinglish-share 0.6", 0.15 <= nh / max(len(rows), 1) <= 0.75, rep["made"])
check("both registers present", rep["made"].get("casual", 0) > 0 and nh > 0, rep["made"])
bad = []
for r in rows:
    key = json.dumps(r["flow"], sort_keys=True)
    o = orig.get(key)
    if o is None:
        bad.append(("flow changed", r["request"][:80]))
        continue
    if r["source"] != o["source"] + ":reword" or W.base_family(r) != C.family(o):
        bad.append(("source", r["source"]))
    if r["request"].strip().lower() == o["request"].strip().lower():
        bad.append(("unchanged", r["request"][:80]))
    p = strict.problems(r["request"], r["flow"], C._NoBuilder())
    if p:
        bad.append(("strict", p[:2]))
    if checker.problems(r["flow"]):
        bad.append(("checker", r["request"][:80]))
    for lit in W.flow_literals(r["flow"]):
        if lit.lower() not in W.COMMON and lit in o["request"] and lit not in r["request"]:
            bad.append(("literal", lit))
    mo, mn = W.meaning_counts(W.mask(o["request"], W.flow_literals(o["flow"]))[0]), \
        W.meaning_counts(W.mask(r["request"], W.flow_literals(r["flow"]))[0])
    if any(mn[k] < mo[k] for k in mo):
        bad.append(("meaning", [k for k in mo if mn[k] < mo[k]], r["request"][:80]))
    if re.search(r"⟦|⟧", r["request"]):
        bad.append(("mask left", r["request"][:80]))
check("every row: same flow, ':reword' source, changed request, strict + checker + literals + meaning",
      not bad, bad[:5])
check("no duplicate requests", len({r["request"].lower() for r in rows}) == len(rows))
hing = [r for r in rows if W.is_hinglish(r["request"])]
check("Hinglish rows read as Hinglish (karo / me / se ...)", len(hing) >= 0.9 * nh, f"{len(hing)} vs {nh}")

# ------------------------------------------------------------------------------------------------ CLI
with tempfile.TemporaryDirectory() as td:
    src, dst = Path(td) / "in.jsonl", Path(td) / "out.jsonl"
    src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs[:80]), encoding="utf-8")
    env = dict(os.environ, OOA_SCHEMA=SCHEMA)
    p = subprocess.run([sys.executable, str(HERE / "reword.py"), str(src), str(dst), "--n", "40", "--seed", "2",
                        "--hinglish-share", "0.5"], capture_output=True, text=True, env=env)
    out = [json.loads(x) for x in dst.read_text(encoding="utf-8").splitlines()] if dst.exists() else []
    check("CLI exits 0 and writes neutral records", p.returncode == 0 and out and
          all(set(r) == {"kind", "request", "flow", "source"} and r["kind"] == "flow" for r in out),
          p.stdout[-300:] + p.stderr[-500:])
    check("CLI is deterministic for a seed", out and subprocess.run(
        [sys.executable, str(HERE / "reword.py"), str(src), str(dst) + "2", "--n", "40", "--seed", "2",
         "--hinglish-share", "0.5"], capture_output=True, text=True, env=env).returncode == 0 and
        Path(str(dst) + "2").read_text(encoding="utf-8") == dst.read_text(encoding="utf-8"))

print(f"\n{'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
