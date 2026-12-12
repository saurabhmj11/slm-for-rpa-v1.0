"""Build the test workbook (readable sheets + pairwise tests) and the full combination CSVs.
Inputs: platform_admin_inventory.json (admin inventory from the platform repo), developer_steps.py, office_cases.json."""
import csv, io, itertools, json, math, sys, zipfile
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))
from developer_steps import ITEMS as DEV  # noqa: E402

raw = json.loads((HERE / "platform_admin_inventory.json").read_text(encoding="utf-8"))
ADMIN = raw[0]["items"] + raw[1]["items"]
OFFICE = json.loads((HERE / "office_cases.json").read_text(encoding="utf-8"))
GAPS = json.loads((HERE / "office_gaps.json").read_text(encoding="utf-8"))
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
HEAD = Font(bold=True, color="FFFFFF")
FILL = PatternFill("solid", fgColor="1F4E78")
RESULT = ["Result (Pass / Fail / Blocked)", "Notes", "Tested by", "Date"]


def params(item):
    """[(name, values)]: the role first, then every option."""
    roles = [r for r in item.get("roles") or []] or ["any"]
    return [("Role", roles)] + [(d["name"], d["values"] or ["-"]) for d in item.get("dimensions") or []]


def count(item):
    return math.prod(len(v) for _n, v in params(item))


def pairwise(ps):
    """A small set of tests in which every pair of values of two different options appears at least once (greedy)."""
    if len(ps) == 1:
        return [[v] for v in ps[0][1]]
    vals = [v for _n, v in ps]
    todo = {(i, a, j, b) for i, j in itertools.combinations(range(len(vals)), 2)
            for a in range(len(vals[i])) for b in range(len(vals[j]))}
    tests = []
    while todo:
        i, a, j, b = min(todo)                       # start each test from one uncovered pair
        t = [None] * len(vals)
        t[i], t[j] = a, b
        for k in range(len(vals)):
            if t[k] is not None:
                continue
            best, gain = 0, -1
            for c in range(len(vals[k])):
                g = sum(1 for m in range(len(vals)) if t[m] is not None and
                        ((min(k, m), c if k < m else t[m], max(k, m), t[m] if k < m else c) in todo))
                if g > gain:
                    best, gain = c, g
            t[k] = best
        for x, y in itertools.combinations(range(len(vals)), 2):
            todo.discard((x, t[x], y, t[y]))
        tests.append([vals[k][t[k]] for k in range(len(vals))])
    return tests


def sheet(wb, title, header, rows, widths=None):
    ws = wb.create_sheet(title)
    ws.append(header)
    for c in ws[1]:
        c.font, c.fill = HEAD, FILL
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for r in rows:
        ws.append(r)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for k, w in enumerate(widths or [], 1):
        ws.column_dimensions[get_column_letter(k)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    return ws


def opts_text(item):
    return "\n".join(f"{d['name']}: {' | '.join(d['values'])}" for d in item.get("dimensions") or [])


wb = Workbook()
wb.remove(wb.active)
n_admin = sum(count(i) for i in ADMIN)
n_dev = sum(count(i) for i in DEV)
pw = {"A": [(i, t) for i in ADMIN for t in pairwise(params(i))], "D": [(i, t) for i in DEV for t in pairwise(params(i))]}
readme = [
    ["What", "Rows", "Where"],
    ["Office admin use cases: real admin work the model should automate (IT, HR, finance, documents, email, "
     "reports, automation). Have your team retype each request in their own words before testing.", len(OFFICE),
     "sheet Office use cases"],
    ["More admin activities to add to the office tests", len(GAPS), "sheet More to test"],
    ["One CommandCenter ADMIN activities (from the platform repo docs and code)", len(ADMIN), "sheet Admin activities"],
    ["OneAgentStudio DEVELOPER steps (from the platform docs)", len(DEV), "sheet Developer steps"],
    ["Every combination of role x every option, admin", n_admin, "all_combinations.zip > admin_combinations.csv"],
    ["Every combination of role x every option, developer", n_dev, "all_combinations.zip > developer_combinations.csv"],
    ["Pairwise tests, admin: every PAIR of option values appears at least once (manual testing)", len(pw["A"]),
     "sheet Admin pairwise"],
    ["Pairwise tests, developer", len(pw["D"]), "sheet Developer pairwise"],
    ["Combination counts per activity", len(ADMIN) + len(DEV), "sheet Combination counts"],
    ["", "", ""],
    ["How to use: run the pairwise sheets by hand (they catch most bugs that come from two options together); run "
     "the full combinations automatically (API / CLI scripts), or pick rows by filter. Fill Result, Notes, Tested by "
     "and Date. Sources name the platform file each item comes from (repo OneOfficeAutomation-Platform).", "", ""],
]
sheet(wb, "README", readme[0], readme[1:], [100, 12, 50])
sheet(wb, "Office use cases",
      ["ID", "Area", "Title", "Admin activity", "Level", "Language", "Sample request", "Key actions (catalog ids)",
       "A correct answer must", "Checker note"] + RESULT,
      [[f"O{k:03d}", c["area"], c["title"], c["activity"], c["level"], c["language"], c["request"],
        " > ".join(c["key_actions"]), c["check"], c.get("note", "")] + [""] * 4 for k, c in enumerate(OFFICE, 1)],
      [7, 18, 28, 28, 8, 9, 60, 45, 45, 30, 14, 25, 12, 10])
sheet(wb, "More to test", ["ID", "Admin activity to add"] + RESULT,
      [[f"M{k:02d}", g] + [""] * 4 for k, g in enumerate(GAPS, 1)], [6, 110, 14, 25, 12, 10])
for key, title, items in (("A", "Admin activities", ADMIN), ("D", "Developer steps", DEV)):
    sheet(wb, title,
          ["ID", "Area", "Activity", "Who may do it", "Options and their values", "Steps", "Preconditions",
           "Expected", "Negative tests", "Combinations", "Source"] + RESULT,
          [[f"{key}{k:03d}", i["area"], i["activity"], ", ".join(i.get("roles") or []), opts_text(i),
            "\n".join(f"{n}. {s}" for n, s in enumerate(i.get("steps") or [], 1)), i.get("preconditions", ""),
            i.get("expected", ""), "\n".join(i.get("negative_cases") or []), count(i), i.get("source", "")] + [""] * 4
           for k, i in enumerate(items, 1)],
          [6, 18, 32, 22, 55, 40, 25, 40, 35, 10, 30, 14, 25, 12, 10])
for key, title, items in (("A", "Admin pairwise", ADMIN), ("D", "Developer pairwise", DEV)):
    ids = {id(i): f"{key}{k:03d}" for k, i in enumerate(items, 1)}
    rows, n = [], 0
    for i, t in pw[key]:
        n += 1
        names = [nm for nm, _v in params(i)]
        rows.append([f"{key}P{n:04d}", ids[id(i)], i["area"], i["activity"], t[0],
                     "\n".join(f"{nm} = {v}" for nm, v in zip(names[1:], t[1:])), i.get("expected", "")] + [""] * 4)
    sheet(wb, title, ["Test ID", "Activity ID", "Area", "Activity", "Role", "Options for this test", "Expected"] + RESULT,
          rows, [10, 8, 18, 32, 22, 50, 40, 14, 25, 12, 10])
sheet(wb, "Combination counts", ["ID", "Area", "Activity", "Options (with number of values)", "Combinations"],
      [[f"{key}{k:03d}", i["area"], i["activity"], " x ".join(f"{n} ({len(v)})" for n, v in params(i)), count(i)]
       for key, items in (("A", ADMIN), ("D", DEV)) for k, i in enumerate(items, 1)], [6, 18, 40, 80, 12])
wb.save(OUT / "test_cases_admin_developer.xlsx")

# every combination, as CSV (UTF-8 with BOM so Excel reads Hinglish and symbols)
with zipfile.ZipFile(OUT / "all_combinations.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for key, name, items in (("A", "admin_combinations.csv", ADMIN), ("D", "developer_combinations.csv", DEV)):
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["Test ID", "Activity ID", "Area", "Activity", "Role", "Options for this test", "Expected", "Result", "Notes"])
        n = 0
        for k, i in enumerate(items, 1):
            ps = params(i)
            names = [nm for nm, _v in ps]
            for combo in itertools.product(*[v for _n, v in ps]):
                n += 1
                w.writerow([f"{key}C{n:06d}", f"{key}{k:03d}", i["area"], i["activity"], combo[0],
                            "; ".join(f"{nm} = {v}" for nm, v in zip(names[1:], combo[1:])), i.get("expected", ""), "", ""])
        z.writestr(name, "﻿" + buf.getvalue())
print(json.dumps({"office": len(OFFICE), "gaps": len(GAPS), "admin": len(ADMIN), "developer": len(DEV),
                  "admin_combinations": n_admin, "developer_combinations": n_dev,
                  "admin_pairwise": len(pw["A"]), "developer_pairwise": len(pw["D"])}))
