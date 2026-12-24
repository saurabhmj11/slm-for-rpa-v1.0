"""Second-job near-miss drills (notes/RECURSIVE_PLAN.md step 0; round 3 stage 3b data): two-job requests whose SECOND
job needs one side of a same-app pair the model confuses, decided by one word of that job. No AI model writes any of
it: the flows come from code, every process passes the platform checker (unchanged by repair) and StrictCheck, and
the job row passes make_jobs_data.flow_problems with the first job's variables given.

Why the second job: the round-3 failures concentrate there (the second job of a joined request is answered with the
first job's variables in its prompt, and the same-app wrong picks are the top error). The nearmiss_drills.py
contrasts are single requests; here the decisive word sits in job 2 and job 2 READS what job 1 made (a wired join,
the edge in "glue_edges").

Contrasts (job 2's two sides share the template; each side is drawn 50/50; ids checked against the catalog):
  excel_new_or_existing  "... into a NEW workbook"            -> excel/create_workbook + write_table + close
                         "... into the EXISTING workbook"     -> excel/open + write_table + close
  excel_write_or_read    "write the rows ... into <sheet> of that workbook" -> excel/open + write_table
                         "read the <sheet> sheet of that workbook"           -> excel/open + get_all_cells
  records_or_table       "turn those records into a table"    -> datatable/from_records (a List -> a Table)
                         "turn that table into a list of records" -> datatable/to_records (a Table -> a List)
  pdf_text_or_table      "pull the text out of that PDF"      -> pdf/extract_text
                         "pull the table out of that PDF"     -> pdf/extract_tables
  copy_or_move           "copy that CSV to the folder ..."    -> file/copy
                         "move that CSV into the folder ..."  -> file/move
DECIDE holds each side's decisive phrasing (a regex over job 2's own words); test_pair2_drills.py asserts each
side's action is in job 2's flow exactly when its phrasing is in job 2's request.

Rows (neutral records, rendered like wire_flows' job rows):
  job rows      {"kind": "flow", "request": job 2's words, "flow": job 2's flow, "variables": job 1's variables (as
                Router._split_run passes them), "source": "pairdrill:<contrast>", "job": 2, "of": 2, "parts",
                "glue_edges" (the edges into job 2), "process_request", "contrast", "side"}
  whole rows    --whole-share of the rows: the joined request answered whole ({"kind": "flow", "request", "flow",
                "source", "jobs", "gold": {"parts", "glue_edges"}, "contrast", "side"})

    python training/pair2_drills.py OUT.jsonl [--n 1500] [--seed 7] [--catalog CAT] [--schema SCHEMA]
                                    [--whole-share 0.25] [--report FILE]
"""
import argparse
import copy
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "serving"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

WHOLE_SHARE = 0.25               # whole joined requests among the rows (the rest: job 2 rows)
PER_SEQ = 150                    # rows per (contrast, side, job 1 kind, action sequence, row type) at most
_I = re.I

# ------------------------------------------------------------------------------------------ decisive phrasing
DECIDE = {
    "excel_new_or_existing": {
        "ooa.excel/create_workbook": re.compile(r"\b(?:new|fresh|blank|create)\b", _I),
        "ooa.excel/open": re.compile(r"\b(?:existing|open|already there)\b", _I)},
    "excel_write_or_read": {
        "ooa.excel/write_table": re.compile(r"\b(?:write|paste|add)\b", _I),
        "ooa.excel/get_all_cells": re.compile(r"\b(?:read|pull|take)\b", _I)},
    "records_or_table": {
        "ooa.datatable/from_records": re.compile(r"\binto (?:a|one) (?:data )?table\b", _I),
        "ooa.datatable/to_records": re.compile(r"\binto (?:a )?list of records\b", _I)},
    "pdf_text_or_table": {
        "ooa.pdf/extract_text": re.compile(r"\b(?:text|wording)\b", _I),
        "ooa.pdf/extract_tables": re.compile(r"\b(?:tables?|tabular)\b", _I)},
    "copy_or_move": {
        "ooa.file/copy": re.compile(r"\bcop(?:y|ies)\b", _I),
        "ooa.file/move": re.compile(r"\bmove\b", _I)},
}
# the same-app pairs each contrast drills (gen_fix.SWAP_PAIRS)
PAIRS = {"excel_new_or_existing": ("ooa.excel/create_workbook", "ooa.excel/open"),
         "excel_write_or_read": ("ooa.excel/write_table", "ooa.excel/open"),
         "records_or_table": ("ooa.datatable/from_records", "ooa.datatable/to_records"),
         "pdf_text_or_table": ("ooa.pdf/extract_tables", "ooa.pdf/extract_text"),
         "copy_or_move": ("ooa.file/copy", "ooa.file/move")}
WEIGHTS = {"excel_new_or_existing": 1.0, "excel_write_or_read": 1.0, "records_or_table": 1.0,
           "pdf_text_or_table": 1.0, "copy_or_move": 0.8}

ITEMS = ["orders", "invoices", "payments", "tickets", "shipments", "leads", "expenses", "timesheets", "returns",
         "stock items"]
NUMS = {"orders": "Amount", "invoices": "Balance", "payments": "Amount", "tickets": "Priority", "shipments": "Weight",
        "leads": "Score", "expenses": "Total", "timesheets": "Hours", "returns": "Refund", "stock items": "Quantity"}
DOCS = ["invoice", "bank statement", "price list", "supplier quote", "delivery note", "purchase order", "rate card",
        "monthly report", "audit report", "credit note"]
SHEETS = ["Summary", "Data", "Export", "Report", "Today", "Latest", "Raw Data", "Weekly"]
HOSTS = ["reports.northwind.local", "portal.acme-supply.com", "data.contoso.in", "files.globex.net", "erp.initech.co",
         "exports.fabrikam.com", "intranet.mycompany.com", "bi.tailspin.io"]
DIRS = ["exports", "reports", "downloads", "files", "shared/data", "api/v1/export"]
REF = {"table": ["that table", "those rows", "that data", "the rows from before"],
       "xlsx": ["that workbook", "the downloaded workbook", "the workbook from before"],
       "records": ["those records", "the records that came back", "that list of entries"],
       "pdf": ["that PDF", "the downloaded PDF", "the PDF from before"],
       "csv": ["that CSV", "the cleaned CSV", "the file you just wrote"]}
GIVE = ["I give you", "I pass in", "from me"]


def _slug(t):
    return re.sub(r"\W+", "_", t.lower()).strip("_")


def _url(rng, name, ext):
    return f"https://{rng.choice(HOSTS)}/{rng.choice(DIRS)}/{_slug(name)}.{ext}"


# ------------------------------------------------------------------------------------------ job 1 (the producer)
# each returns (steps, words, product var, the producing step, its key, kind)

def j1_table(b, rng):
    items = rng.choice(ITEMS)
    src = rng.choice(["csv", "download"])
    lits = []
    rows = rng.choice(["rows", _slug(items), _slug(items) + "_table", "data", "table"])
    if src == "csv":
        p = b.inp(_slug(items) + rng.choice(["_csv", "_file", "_export"]), f"The {items} CSV.", ext="csv")
        rd = b.s("ooa.csv/read", f"Read the {items} CSV", {"path": p}, {"table": rows})
        steps = [rd]
        words = rng.choice([f"read the {items} CSV {rng.choice(GIVE)}", f"load the {items} CSV file {rng.choice(GIVE)}"])
    else:
        url = _url(rng, items, "csv")
        lits.append(url)
        save = b.inp(rng.choice(["download_path", "save_path", "csv_path"]), "Where to save the downloaded CSV.",
                     ext="csv")
        got = rng.choice(["csv_file", "downloaded_csv", "local_csv"])
        dl = b.s("ooa.rest/download_file", "Download the CSV", {"url": url, "path": save, "overwrite": True},
                 {"path": got}, ext="csv")
        rd = b.s("ooa.csv/read", "Read the downloaded CSV", {"path": "$" + got}, {"table": rows})
        steps = [dl, rd]
        words = f"download the {items} CSV from {url} (save it where I say) and load it"
    last, key, var = rd, "table", rows
    tail = rng.random()
    if tail < 0.3:
        col = NUMS[items]
        var = rng.choice(["sorted_rows", "sorted", "sorted_" + _slug(items)])
        last = b.s("ooa.datatable/sort", f"Sort by {col}", {"table": "$" + rows, "column": col, "descending": True},
                   {"table": var})
        steps.append(last)
        words += f", sorted by {col} from high to low"
    elif tail < 0.5:
        var = rng.choice(["unique_rows", "deduped", "clean_rows"])
        last = b.s("ooa.datatable/remove_duplicates", "Drop the repeated rows", {"table": "$" + rows},
                   {"table": var})
        steps.append(last)
        words += ", dropping the repeated rows"
    return steps, words, var, last, key, "table", items


def j1_xlsx(b, rng):
    items = rng.choice(ITEMS)
    url = _url(rng, items + " workbook", "xlsx")
    save = b.inp(rng.choice(["download_path", "save_path", "workbook_path"]), "Where to save the downloaded workbook.",
                 ext="xlsx")
    var = rng.choice(["workbook_file", "downloaded_workbook", _slug(items) + "_workbook", "xlsx_file"])
    dl = b.s("ooa.rest/download_file", "Download the workbook", {"url": url, "path": save, "overwrite": True},
             {"path": var}, ext="xlsx")
    words = rng.choice([f"download the {items} workbook from {url} to the path {rng.choice(GIVE)}",
                        f"fetch the {items} Excel file at {url} and save it where I say"])
    return [dl], words, var, dl, "path", "xlsx", items


def j1_records(b, rng):
    items = rng.choice(ITEMS)
    url = f"https://{rng.choice(HOSTS)}/api/v1/{_slug(items)}"
    var = rng.choice(["entries", _slug(items), "items", "response_json", "api_" + _slug(items)])
    rq = b.s("ooa.rest/request", f"Fetch the {items}", {"url": url, "method": "GET"}, {"json": var})
    words = rng.choice([f"call {url} and get the {items} back as JSON", f"fetch the {items} from {url} (JSON)"])
    return [rq], words, var, rq, "json", "records", items


def j1_pdf(b, rng):
    doc = rng.choice(DOCS)
    url = _url(rng, doc, "pdf")
    save = b.inp(rng.choice(["download_path", "save_path", "pdf_path"]), "Where to save the downloaded PDF.", ext="pdf")
    var = rng.choice(["pdf_file", "downloaded_pdf", _slug(doc) + "_pdf", "local_pdf"])
    dl = b.s("ooa.rest/download_file", "Download the PDF", {"url": url, "path": save, "overwrite": True},
             {"path": var}, ext="pdf")
    words = rng.choice([f"download the {doc} PDF from {url} to the path {rng.choice(GIVE)}",
                        f"save the {doc} PDF at {url} to the place I say"])
    return [dl], words, var, dl, "path", "pdf", doc


def j1_csv(b, rng):
    items = rng.choice(ITEMS)
    src = b.inp(_slug(items) + rng.choice(["_csv", "_file", "_export"]), f"The {items} CSV.", ext="csv")
    var = rng.choice(["clean_csv", "cleaned_csv", "clean_" + _slug(items) + "_csv", "output_csv"])
    out = b.inp(var, "Where to write the cleaned CSV.", ext="csv")
    rows, uniq = rng.choice([("rows", "unique_rows"), ("data", "deduped"), (_slug(items), "clean_rows")])
    rd = b.s("ooa.csv/read", f"Read the {items} CSV", {"path": src}, {"table": rows})
    dd = b.s("ooa.datatable/remove_duplicates", "Drop the repeated rows", {"table": "$" + rows}, {"table": uniq})
    wr = b.s("ooa.csv/write", "Write the cleaned CSV", {"table": "$" + uniq, "path": out})
    words = rng.choice([f"clean up the {items} CSV {rng.choice(GIVE)}: drop the repeated rows and write the result "
                        "to the CSV path I give you",
                        f"take the {items} CSV {rng.choice(GIVE)}, remove the repeated rows and save it as a new CSV "
                        "where I say"])
    return [rd, dd, wr], words, var, wr, "path", "csv", items


# ------------------------------------------------------------------------------------------ job 2 (the drill)

def j2_excel_new_or_existing(b, rng, side, var, ref):
    sh = rng.choice(SHEETS)
    if side == "ooa.excel/create_workbook":
        p = b.inp("report_workbook", "Where to save the new workbook.", ext="xlsx")
        steps = [b.s("ooa.excel/create_workbook", "Create the workbook", {"path": p, "overwrite": True, "sheet": sh}),
                 b.s("ooa.excel/write_table", f"Write the rows to {sh}", {"table": "$" + var, "sheet": sh}),
                 b.s("ooa.excel/close", "Save and close the workbook", {"save": True})]
        words = rng.choice([f"put {ref} into a new workbook at the path {rng.choice(GIVE)}, on a sheet called {sh}",
                            f"create an Excel workbook (path {rng.choice(GIVE)}) and write {ref} to its {sh} sheet",
                            f"start a fresh workbook where I say and write {ref} on sheet {sh}",
                            f"write {ref} to sheet {sh} of a blank workbook saved at the path {rng.choice(GIVE)}"])
    else:
        p = b.inp("target_workbook", "The workbook to write into.", ext="xlsx")
        steps = [b.s("ooa.excel/open", "Open the workbook", {"path": p}),
                 b.s("ooa.excel/write_table", f"Write the rows to {sh}", {"table": "$" + var, "sheet": sh}),
                 b.s("ooa.excel/close", "Save and close the workbook", {"save": True})]
        words = rng.choice([f"put {ref} into the existing workbook {rng.choice(GIVE)}, on the sheet called {sh}",
                            f"open the Excel workbook {rng.choice(GIVE)} and write {ref} to its {sh} sheet",
                            f"write {ref} on sheet {sh} of the workbook that is already there (path {rng.choice(GIVE)})",
                            f"write {ref} to sheet {sh} of the existing workbook saved at the path {rng.choice(GIVE)}"])
    return steps, words, [sh]


def j2_excel_write_or_read(b, rng, side, var, ref):
    sh = rng.choice(SHEETS)
    if side == "ooa.excel/write_table":
        src = b.inp("rows_csv", "The CSV with the rows.", ext="csv")
        steps = [b.s("ooa.csv/read", "Load the CSV", {"path": src}, {"table": "new_rows"}),
                 b.s("ooa.excel/open", "Open the workbook", {"path": "$" + var}),
                 b.s("ooa.excel/write_table", f"Write the rows to {sh}", {"table": "$new_rows", "sheet": sh}),
                 b.s("ooa.excel/close", "Save and close the workbook", {"save": True})]
        words = rng.choice([f"write the rows of the CSV {rng.choice(GIVE)} into the {sh} sheet of {ref}",
                            f"add the rows from the CSV {rng.choice(GIVE)} to sheet {sh} of {ref}",
                            f"paste the CSV rows {rng.choice(GIVE)} into {ref}, sheet {sh}"])
    else:
        out = b.inp("out_csv", "Where to save the sheet as a CSV.", ext="csv")
        steps = [b.s("ooa.excel/open", "Open the workbook", {"path": "$" + var}),
                 b.s("ooa.excel/get_all_cells", f"Get the {sh} sheet", {"sheet": sh, "header": True},
                     {"table": "sheet_rows"}),
                 b.s("ooa.excel/close", "Close the workbook", {"save": False}),
                 b.s("ooa.csv/write", "Save the rows as a CSV", {"table": "$sheet_rows", "path": out})]
        words = rng.choice([f"read the {sh} sheet of {ref} and save it as a CSV at the path {rng.choice(GIVE)}",
                            f"pull the rows on sheet {sh} out of {ref} and save them as a CSV where I say",
                            f"take sheet {sh} of {ref} and store it as a CSV (path {rng.choice(GIVE)})"])
    return steps, words, [sh]


def j2_records_or_table(b, rng, side, var, ref):
    if side == "ooa.datatable/from_records":
        out = b.inp("out_csv", "Where to save the table as a CSV.", ext="csv")
        steps = [b.s("ooa.datatable/from_records", "Turn the records into a table", {"records": "$" + var},
                     {"table": "entry_table"}),
                 b.s("ooa.csv/write", "Save the table as a CSV", {"table": "$entry_table", "path": out})]
        words = rng.choice([f"turn {ref} into a table and save it as a CSV at the path {rng.choice(GIVE)}",
                            f"make {ref} into one table and write it to the CSV file {rng.choice(GIVE)}",
                            f"put {ref} into a data table and save that as a CSV where I say"])
    else:
        out = b.inp("out_json", "Where to save the records as JSON.", ext="json")
        steps = [b.s("ooa.datatable/to_records", "Turn the table into records", {"table": "$" + var},
                     {"records": "row_records"}),
                 b.s("ooa.json/write_file", "Save the records as JSON", {"path": out, "value": "$row_records",
                                                                          "pretty": True})]
        words = rng.choice([f"turn {ref} into a list of records and save them as JSON at the path {rng.choice(GIVE)}",
                            f"make {ref} into a list of records and write it to the JSON file {rng.choice(GIVE)}",
                            f"convert {ref} into list of records and store it as a JSON file where I say"])
    return steps, words, []


def j2_pdf_text_or_table(b, rng, side, var, ref):
    if side == "ooa.pdf/extract_text":
        out = b.inp("out_txt", "Where to save the text.", ext="txt")
        steps = [b.s("ooa.pdf/extract_text", "Read the text of the PDF", {"path": "$" + var}, {"text": "pdf_text"}),
                 b.s("ooa.file/write_text", "Save the text", {"path": out, "text": "$pdf_text"})]
        words = rng.choice([f"pull the text out of {ref} and save it to the .txt file {rng.choice(GIVE)}",
                            f"get all the text of {ref} and write it to a txt file where I say",
                            f"extract the wording of {ref} into the .txt path {rng.choice(GIVE)}"])
    else:
        out = b.inp("out_csv", "Where to save the table as a CSV.", ext="csv")
        steps = [b.s("ooa.pdf/extract_tables", "Read the table in the PDF", {"path": "$" + var,
                                                                            "merge_across_pages": True},
                     {"table": "pdf_rows"}),
                 b.s("ooa.csv/write", "Save the table as a CSV", {"table": "$pdf_rows", "path": out})]
        words = rng.choice([f"pull the table out of {ref} and save it as a CSV at the path {rng.choice(GIVE)}",
                            f"get the tables of {ref} and write them to a CSV file where I say",
                            f"extract the tabular data of {ref} into the CSV path {rng.choice(GIVE)}"])
    return steps, words, []


def j2_copy_or_move(b, rng, side, var, ref):
    tgt = b.inp("target_folder", "The folder to keep the file in.")
    if side == "ooa.file/copy":
        steps = [b.s("ooa.file/copy", "Copy the file", {"source": "$" + var, "target": tgt, "overwrite": True})]
        words = rng.choice([f"copy {ref} to the folder {rng.choice(GIVE)}",
                            f"make a copy of {ref} in the folder I say",
                            f"keep a copy of {ref} in the folder {rng.choice(GIVE)} as well"])
    else:
        steps = [b.s("ooa.file/move", "Move the file", {"source": "$" + var, "target": tgt, "overwrite": True})]
        words = rng.choice([f"move {ref} to the folder {rng.choice(GIVE)}",
                            f"move {ref} into the folder I say",
                            f"move {ref} over to the folder {rng.choice(GIVE)}"])
    return steps, words, []


JOB2 = {"excel_new_or_existing": (j2_excel_new_or_existing, (j1_table,)),
        "excel_write_or_read": (j2_excel_write_or_read, (j1_xlsx,)),
        "records_or_table": (j2_records_or_table, None),          # the side picks job 1 (records or a table)
        "pdf_text_or_table": (j2_pdf_text_or_table, (j1_pdf,)),
        "copy_or_move": (j2_copy_or_move, (j1_csv,))}


# the flow's name (it is part of the answer): what job 2 does with what job 1 made
NAMES = {"ooa.excel/create_workbook": "Put the {thing} into a new workbook",
         "ooa.excel/open": "Write the {thing} into the workbook",
         "ooa.excel/write_table": "Add rows to the {thing} workbook",
         "ooa.excel/get_all_cells": "Save a sheet of the {thing} workbook as CSV",
         "ooa.datatable/from_records": "Save the {thing} as a CSV table",
         "ooa.datatable/to_records": "Save the {thing} as JSON records",
         "ooa.pdf/extract_text": "Save the text of the {thing} PDF",
         "ooa.pdf/extract_tables": "Save the table of the {thing} PDF",
         "ooa.file/copy": "Clean the {thing} CSV and copy it",
         "ooa.file/move": "Clean the {thing} CSV and move it"}


# ------------------------------------------------------------------------------------------ one process
def make_process(B, rng, contrast, side=None):
    """(raw process dict) for one contrast, or None. B: a StrictBuilder factory (gen_dataflow)."""
    j2, j1s = JOB2[contrast]
    sides = list(DECIDE[contrast])
    side = side or rng.choice(sides)
    if contrast == "records_or_table":
        j1s = (j1_records,) if side == "ooa.datatable/from_records" else (j1_table,)
    b = B()
    steps1, words1, var, prod, key, kind, _thing = rng.choice(j1s)(b, rng)
    ref = rng.choice(REF[kind])
    steps2, words2, lits = j2(b, rng, side, var, ref)
    flow = b.flow(NAMES[side].format(thing=_thing), steps1 + steps2)
    return {"b": b, "flow": flow, "n1": len(steps1), "texts": [words1, words2], "var": var, "prod": prod,
            "key": key, "kind": kind, "contrast": contrast, "side": side, "job1": kind}


def edges_into(proc):
    """The edges from job 1's product into job 2 (wire_flows' glue_edges shape)."""
    import wire_flows as W
    steps2 = proc["flow"]["steps"][proc["n1"]:]
    src = {"job": 1, "id": proc["prod"]["id"], "action": proc["prod"]["action"], "key": proc["key"],
           "var": proc["var"]}
    return [{"var": proc["var"], "from": dict(src), "to": {"job": 2, "id": sid, "action": act, "key": k},
             "glue": False} for sid, act, k in W._readers(steps2, proc["var"])]


def real(flow_or_steps):
    import ooa_reward as R
    steps = flow_or_steps.get("steps") if isinstance(flow_or_steps, dict) else flow_or_steps
    return [s["action"] for s in R.walk(steps or []) if isinstance(s.get("action"), str)
            and not s["action"].startswith("core/")]


def finish(proc, rng, checker, strict, guard, why):
    """(job 2 row, whole record) of a raw process, or None (why counts the reason)."""
    import make_jobs_data as M
    import request_split as RS
    import wire_flows as W
    flow = proc["flow"]
    texts = [RS._clean(t) for t in proc["texts"]]
    req, _seq = W.join_request([t.rstrip(" .") for t in proc["texts"]], rng)
    req = req[0].upper() + req[1:]
    fixed = checker.check(flow)
    if fixed is None:
        why["checker"] += 1
        return None
    if json.dumps([fixed.get("steps"), fixed.get("variables")], sort_keys=True) != \
            json.dumps([flow.get("steps"), flow.get("variables")], sort_keys=True):
        why["repair changes it"] += 1           # the cut into jobs follows the steps as built
        return None
    proc["flow"] = flow = fixed                 # (an id tidied up)
    sp = strict.problems(req, flow, proc["b"])
    if sp:
        why["strict: " + sp[0][:60]] += 1
        return None
    if guard is not None and (guard.leaks(req) or guard.leaks(texts[1])):
        why["close to a test request"] += 1
        return None
    n1 = proc["n1"]
    job1 = M.job_flow(flow, flow["variables"], flow["steps"][:n1])
    job2 = M.job_flow(flow, flow["variables"], flow["steps"][n1:])
    given = M.add_variables([], job1["variables"])
    p2 = M.flow_problems(checker.cat, texts[1], job2, {v["name"] for v in given})
    if p2:
        why["job 2: " + p2[0][:60]] += 1
        return None
    rx = DECIDE[proc["contrast"]]
    acts2 = set(real(job2))
    for act, r in rx.items():
        if (act in acts2) != bool(r.search(texts[1])):
            why["decisive word"] += 1
            return None
    edges = edges_into(proc)
    if not edges:
        why["job 2 never reads job 1"] += 1
        return None
    src = f"pairdrill:{proc['contrast']}"
    parts = [real(job1), real(job2)]
    row = M.job_row(texts[1], job2, copy.deepcopy(given), src, 2, 2)
    row.update({"parts": [parts[1]], "glue_edges": copy.deepcopy(edges), "process_request": req,
                "contrast": proc["contrast"], "side": proc["side"]})
    whole = {"kind": "flow", "request": req, "flow": flow, "source": src, "jobs": texts,
             "gold": {"parts": parts, "glue_edges": edges}, "contrast": proc["contrast"], "side": proc["side"]}
    return row, whole


def generate(n, seed, checker, strict, guard=None, whole_share=WHOLE_SHARE, contrasts=None, report=None):
    """n rows (job 2 rows and, whole_share of them, whole joined requests), both sides of every contrast about
    equally often."""
    import gen_dataflow as G
    rng = random.Random(seed)
    names = list(contrasts or DECIDE)
    weights = [WEIGHTS.get(c, 1.0) for c in names]
    rows, seen, why, made, per_seq = [], set(), Counter(), Counter(), Counter()
    want_whole = int(round(n * whole_share))
    n_whole = tries = 0
    while len(rows) < n and tries < n * 40:
        tries += 1
        contrast = rng.choices(names, weights)[0]
        side = list(DECIDE[contrast])[made[(contrast, 0)] > made[(contrast, 1)]] if rng.random() < 0.5 else None
        proc = make_process(lambda: G.StrictBuilder(checker.cat), rng, contrast, side)
        got = finish(proc, rng, checker, strict, guard, why)
        if got is None:
            continue
        row, whole = got
        whole_row = rng.random() < whole_share
        if whole_row and n_whole >= want_whole:
            whole_row = False
        elif not whole_row and len(rows) - n_whole >= n - want_whole:
            whole_row = True
        rec = whole if whole_row else row
        # a job row is its words AND the variables it is given (the prompt's Variables line)
        key = rec["request"].lower() + ("|" + ",".join(v["name"] for v in rec.get("variables") or []) if not whole_row
                                        else "|whole")
        if key in seen:
            why["same request"] += 1
            continue
        sq = (contrast, proc["side"], proc["job1"], tuple(real(rec["flow"])), whole_row)
        if per_seq[sq] >= PER_SEQ:
            why["sequence quota"] += 1
            continue
        per_seq[sq] += 1
        n_whole += whole_row
        seen.add(key)
        made[(contrast, list(DECIDE[contrast]).index(proc["side"]))] += 1
        rows.append(rec)
    if report is not None:
        report.update({"rows": len(rows), "tries": tries, "why": dict(why.most_common()),
                       "made": {f"{c}:{s}": v for (c, s), v in sorted(made.items())},
                       "whole": sum(1 for r in rows if "job" not in r), "jobs": sum(1 for r in rows if "job" in r)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--catalog", default=str(HERE.parent / "data" / "catalog" / "catalog.jsonl"))
    ap.add_argument("--schema", default="")
    ap.add_argument("--whole-share", type=float, default=WHOLE_SHARE)
    ap.add_argument("--report", default="")
    a = ap.parse_args(argv)
    import os
    import gen_dataflow as G
    schema = a.schema or os.environ.get("OOA_SCHEMA") or str(HERE.parent / "platform" / "contracts" / "flow-schema"
                                                              / "flow.v1.json")
    checker = G.Checker(a.catalog, schema)
    strict = G.StrictCheck(checker.cat)
    rep = {}
    rows = generate(a.n, a.seed, checker, strict, G.LeakGuard(), a.whole_share, report=rep) if a.n > 0 else []
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"{len(rows)} second-job drill rows -> {a.out} | {json.dumps(rep.get('made', {}))} | "
          f"skipped {json.dumps(dict(list((rep.get('why') or {}).items())[:8]))}")
    return 0 if len(rows) or a.n <= 0 else 1


if __name__ == "__main__":
    sys.exit(main())
