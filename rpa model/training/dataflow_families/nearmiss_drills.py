"""Near-miss contrast drills: requests that differ in one decisive word (or a short phrase) and need two look-alike
actions. Each call makes ONE row; the two sides of a contrast are drawn 50/50 and share the same wording template, so
the model has to read the decisive word to pick the action.

Contrasts (ids and arguments checked against the catalog):
  pdf_text_or_table      "read the text of the PDF"        -> pdf/extract_text   (out text: Text)
                         "pull the table out of the PDF"   -> pdf/extract_tables (out table: Table)
  save_csv_or_json       "save it as a CSV"                -> csv/write          (table -> .csv; the only writer with
                                                                                  quote_all)
                         "save it as JSON"                 -> datatable/write_to_file format=json (the only writer
                                                                                  of a JSON list of records)
                         both take a Table; a list of records goes through datatable/from_records first
  db_read_or_change      "list / fetch the orders where"   -> database/query   (SELECT, out table + row_count)
                         "delete / mark the orders where"  -> database/execute (DELETE / UPDATE, out rows_affected)
  db_insert_one_or_many  "add a new order with the ..."    -> database/execute (one INSERT with ? parameters)
                         "load all the orders from the CSV" -> database/bulk_insert (every row of a Data Table or file)

DECIDE holds, per contrast, the regex of each side's decisive phrasing; test_nearmiss_drills.py asserts that each
side's action appears in a flow exactly when its phrasing appears in the request."""
import re

from gen_targeted import pick
from dataflow_families.web_rest_db import DATA, DB_KINDS, HOSTS, _db_connect, _mail, _style, _who

# --------------------------------------------------------------------------------------------- decisive phrasing

TEXT_OBJ = ["the text", "all the text", "the plain text", "the wording", "the full text", "the text content",
            "the written text"]
TABLE_OBJ = ["the table", "the table rows", "the line items table", "the tabular data",
             "the figures table", "the data table"]
PDF_VERBS = ["read", "pull", "get", "extract", "grab", "take out", "copy out", "pull out"]

CSV_FMT = ["as a CSV", "as a CSV file", "to a .csv file", "as comma-separated values", "in CSV format",
           "in a CSV file"]
JSON_FMT = ["as JSON", "as a JSON file", "to a .json file", "as a JSON list of records", "in JSON format",
            "in a JSON file"]

READ_V = ["pull", "fetch", "get", "list", "look up", "select", "find", "pull up"]
DELETE_V = ["delete", "remove", "purge", "wipe out", "clear out"]
MARK_V = ["mark", "flag", "update"]

ONE_P = ["add a new {one}", "insert one {one}", "add a single {one} record", "insert a single {one} row",
         "add one {one}", "create one {one} record"]
MANY_P = ["add all the {items}", "insert every {one}", "load all the {items}", "bulk insert the {items}",
          "insert all the rows of the {items}", "load every {one} row of the {items}", "import all the {items}"]

_I = re.I
DECIDE = {
    "pdf_text_or_table": {
        "ooa.pdf/extract_text": re.compile(r"\b(?:text|wording)\b", _I),
        "ooa.pdf/extract_tables": re.compile(r"\b(?:tables?|tabular)\b", _I)},
    "save_csv_or_json": {
        "ooa.csv/write": re.compile(r"\b(?:as|to|in)\b(?: an?| \.)?[ .]*(?:csv|comma-separated)\b", _I),
        "ooa.datatable/write_to_file": re.compile(r"\b(?:as|to|in)\b(?: an?| \.)?[ .]*json\b", _I)},
    "db_read_or_change": {
        "ooa.database/query": re.compile(r"\b(?:" + "|".join(READ_V) + r")\b", _I),
        "ooa.database/execute": re.compile(r"\b(?:" + "|".join(DELETE_V + MARK_V) + r")\b", _I)},
    "db_insert_one_or_many": {
        "ooa.database/execute": re.compile(r"\b(?:add|insert|create) (?:a new|one|a single)\b", _I),
        "ooa.database/bulk_insert": re.compile(r"\b(?:all the|every|bulk insert)\b", _I)},
}

DOCS = ["invoice", "bank statement", "price list", "supplier quote", "delivery note", "payslip", "purchase order",
        "rate card", "monthly report", "audit report", "tender document", "credit note", "shipping manifest",
        "lab report", "utility bill"]


def _bare(phrase):
    return re.sub(r"^the ", "", phrase)


def _try_wrap(b, steps, what):
    return [b.try_(steps, [b.log(f"Could not {what}: ${{error_message}}", "Log the error", "error")],
                   f"Try to {what}")]


TRY_P = ["and log the error if it fails", "and if anything fails, log the error", "logging an error if it fails"]
TRY_H = "fail ho to error log kar do"
DONE_P = ["then log that it is done", "and write a log line when finished", "then log when it's done"]

# ------------------------------------------------------------------------------- 1. pdf/extract_text vs extract_tables


def f_pdf_text_or_table(B, rng):
    b = B()
    table = rng.random() < 0.5
    obj = pick(rng, TABLE_OBJ if table else TEXT_OBJ)
    verb = pick(rng, PDF_VERBS)
    doc = pick(rng, DOCS)
    src = rng.choice(["inp", "inp", "url", "folder"])
    end = rng.choice(["out", "save", "mail"] if src != "folder" else ["save", "mail"])
    page = rng.choice([None, None, None, 1, 2, "1-2"])
    trying, done = rng.random() < 0.4, rng.random() < 0.35
    move = src != "url" and rng.random() < 0.3
    lits = [obj, _bare(obj), verb, doc]
    pre, steps = [], []
    if src == "inp":
        pdf = b.inp("pdf_path", f"The {doc} PDF.", ext="pdf")
        stxt = pick(rng, [f"the {doc} PDF", f"the {doc} PDF I give you", f"the {doc} pdf"])
        sh = f"{doc} PDF"
    elif src == "url":
        url = f"https://{rng.choice(HOSTS)}/{rng.choice(['docs', 'files', 'downloads', 'reports'])}/" \
              f"{doc.replace(' ', '_')}.pdf"
        lits.append(url)
        save = b.inp("download_path", "Where to save the downloaded PDF.", ext="pdf")
        pre.append(b.s("ooa.rest/download_file", "Download the PDF", {"url": url, "path": save, "overwrite": True},
                       {"path": "pdf_file"}, ext="pdf"))
        pdf = "$pdf_file"
        stxt = pick(rng, [f"the {doc} PDF at {url}", f"the PDF at {url}", f"the {doc} PDF from {url}"])
        sh = f"{url} wali PDF"
    else:
        folder = b.inp("pdf_folder", f"Folder with the {doc} PDFs.")
        pre.append(b.s("ooa.file/list", "List the PDFs", {"folder": folder, "pattern": "*.pdf"}, {"files": "files"}))
        pdf = "$file"
        stxt = pick(rng, [f"each {doc} PDF in the folder I give you", f"every {doc} PDF in the folder",
                          f"all the {doc} PDFs in the folder, one by one"])
        sh = f"folder ki har {doc} PDF"
    pargs = {"path": pdf}
    ptxt = ph = ""
    if page is not None:
        pargs["pages"] = str(page)
        ptxt = f" (page {page} only)" if page != "1-2" else " (pages 1-2 only)"
        ph = f" (sirf page {page})" if page != "1-2" else " (sirf pages 1-2)"
        lits.append(str(page))
    var = "table" if table else "text"
    ext_save = "csv" if table else "txt"
    in_loop = src == "folder"
    if table:
        rd = b.s("ooa.pdf/extract_tables", "Read the table in the PDF", dict(pargs, merge_across_pages=True), {"table": var})
    else:
        rd = None
    outputs = ()
    if end == "out":
        if not table:
            rd = b.s("ooa.pdf/extract_text", "Read the text of the PDF", pargs, {"text": var})
        steps = [rd]
        outputs = (var,)
        etxt = pick(rng, ["and give it back to me", "and return it", "and hand it back as the result"])
        eh = "mujhe de do"
    elif end == "save":
        op = b.inp("output_path", "The file to save it to.", ext=ext_save)
        if table:
            steps = [rd, b.s("ooa.csv/write", "Save the table", {"table": "$" + var, "path": op, "append": in_loop})]
        elif rng.random() < 0.5:
            steps = [b.s("ooa.pdf/extract_text", "Read the text of the PDF into the file", dict(pargs, output_file=op))] \
                if not in_loop else [b.s("ooa.pdf/extract_text", "Read the text of the PDF", pargs, {"text": var}),
                                     b.s("ooa.file/write_text", "Add the text to the file", {"path": op, "text": "$" + var, "append": True})]
        else:
            steps = [b.s("ooa.pdf/extract_text", "Read the text of the PDF", pargs, {"text": var}),
                     b.s("ooa.file/write_text", "Save the text", {"path": op, "text": "$" + var, "append": in_loop})]
        etxt = pick(rng, ["and save it to the file I give you", "and save it in a file", "and put it in the output file"] if not in_loop
                    else ["and add it all to one output file", "and collect it in the output file I give you"])
        eh = "file me save kar do"
    else:
        who, wv, wd = _who(rng, ["my manager", "the finance team", "the accounts team", "Priya", "Rahul", "John", "the auditors"])
        to = b.inp(wv, wd)
        lits.append(who)
        subj = f"{doc.capitalize()} from the PDF"
        if table:
            cp = b.inp("csv_path", "Where to save the table as a CSV for the email.", ext="csv")
            steps = [rd, b.s("ooa.csv/write", "Save the table for the email", {"table": "$" + var, "path": cp}),
                     _mail(b, to, subj, [cp], f"Attached: the table from the {doc} PDF.", f"Email it to {who}")]
        else:
            steps = [b.s("ooa.pdf/extract_text", "Read the text of the PDF", pargs, {"text": var}),
                     _mail(b, to, subj, body="$" + var, desc=f"Email it to {who}")]
        etxt = pick(rng, [f"and email it to {who}", f"and send it to {who} by email", f"and mail it over to {who}"])
        eh = f"{who} ko email kar do"
    if move:
        b.inp("done_folder", "Folder for PDFs that are done.")
        # one file into a folder: <folder>\<file name> (a bare folder target stops with FILE.EXISTS)
        steps += [b.s("ooa.file/get_name", "Get the PDF's file name", {"path": pdf}, {"name": "pdf_name"}),
                  b.s("ooa.file/move", "Move the PDF to the done folder",
                      {"source": pdf, "target": "${done_folder}\\${pdf_name}"})]
        etxt += pick(rng, [", then move the PDF to the done folder", ", then move the PDF into the folder for done files"])
        eh += ", phir PDF ko done folder me move kar do"
    if in_loop:
        steps = [b.loop("$files", "file", steps, "For each PDF", "String")]
    steps = pre + steps
    if trying:
        steps = _try_wrap(b, steps, "read the PDF")
        etxt += ", " + pick(rng, TRY_P)
        eh += ", " + TRY_H
    if done:
        steps.append(b.log("Done reading the PDF", "Log that it is done"))
        etxt += ", " + pick(rng, DONE_P)
        eh += ", aur end me log kar do"
    flow = b.flow(f"{'Table' if table else 'Text'} from the {doc} PDF", steps, outputs)
    prep = "from" if verb.endswith(" out") else pick(rng, ["of", "from"] if verb in ("read", "get", "grab") else ["from", "out of"])
    core = f"{verb} {obj} {prep} {stxt}{ptxt} {etxt}"
    hing = [f"{sh}{ph} se {_bare(obj)} nikaal ke {eh}", f"{sh}{ph} ka {_bare(obj)} {verb} karo aur {eh}"]
    return _style(core, rng, hing, lits), flow


# ------------------------------------------------------------------------------- 2. csv/write vs write_to_file json

def f_save_csv_or_json(B, rng):
    b = B()
    js = rng.random() < 0.5
    fmt = pick(rng, JSON_FMT if js else CSV_FMT)
    d = rng.choice(DATA)
    lits = [fmt, d["items"]]
    src = rng.choice(["csv", "xlsx", "db", "records"])
    pre, post = [], []
    if src == "csv":
        pre = [b.s("ooa.csv/read", "Read the CSV", {"path": b.inp("source_path", f"The {d['items']} CSV file.", ext="csv")}, {"table": "data"})]
        stxt = pick(rng, [f"take the {d['items']} from the CSV I give you", f"read the {d['items']} CSV file"])
        sh = f"{d['items']} wali CSV"
    elif src == "xlsx":
        pre = [b.s("ooa.excel/open", "Open the workbook", {"path": b.inp("workbook_path", f"The {d['items']} workbook.", ext="xlsx"), "read_only": True}),
               b.s("ooa.excel/get_all_cells", "Read the sheet as a table", {}, {"table": "data"}),
               b.s("ooa.excel/close", "Close the workbook", {"save": False})]
        stxt = pick(rng, [f"take the {d['items']} from the Excel workbook I give you", f"read the {d['items']} sheet of the workbook"])
        sh = f"{d['items']} wali Excel"
    elif src == "db":
        kind, names = rng.choice(DB_KINDS)
        dbname = rng.choice(names)
        lits.append(dbname)
        pre = [_db_connect(b, kind),
               b.s("ooa.database/query", f"Read the {d['items']}", {"sql": f"SELECT * FROM {d['tbl']}"}, {"table": "data"}),
               b.s("ooa.database/disconnect", "Disconnect from the database", {})]
        stxt = pick(rng, [f"take the {d['tbl']} table from {dbname}", f"read the {d['tbl']} table in {dbname}"])
        sh = f"{dbname} ki {d['tbl']} table"
    else:
        # a list of records (an API answer, rows collected in a loop): neither writer takes a List -> from_records
        url = f"https://{rng.choice(HOSTS)}/api/{d['tbl']}"
        lits.append(url)
        pre = [b.s("ooa.rest/request", f"Call the {d['items']} API", {"url": url, "method": "GET"}, {"json": "records"}),
               b.s("ooa.datatable/from_records", "Turn the records into a table", {"records": "$records"}, {"table": "data"})]
        stxt = pick(rng, [f"get the {d['items']} records from the API at {url}", f"call {url} for the list of {d['items']}"])
        sh = f"{url} se {d['items']} records"
    cur, mids, mh = "$data", [], []
    if rng.random() < 0.45:
        w = rng.choice(d["words"])
        lits += [d["st"], w]
        pre.append(b.s("ooa.datatable/filter", f"Keep the {w} rows", {"table": cur, "column": d["st"], "operator": "eq", "value": w}, {"table": "kept"}))
        cur = "$kept"
        mids.append(f"keep only the {d['items']} whose {d['st']} is {w}")
        mh.append(f"sirf {d['st']} {w} wale rakho")
    if rng.random() < 0.35:
        lits.append(d["num"])
        pre.append(b.s("ooa.datatable/sort", f"Sort by {d['num']}", {"table": cur, "column": d["num"], "descending": True}, {"table": "sorted"}))
        cur = "$sorted"
        mids.append(f"sort them by {d['num']}, biggest first")
        mh.append(f"{d['num']} se sort karo")
    if rng.random() < 0.3:
        pre.append(b.s("ooa.datatable/remove_duplicates", "Remove duplicate rows", {"table": cur}, {"table": "unique"}))
        cur = "$unique"
        mids.append("drop the duplicate rows")
        mh.append("duplicates hata do")
    op = b.inp("output_path", "Where to save the file.", ext="json" if js else "csv")
    if js:
        wr = b.s("ooa.datatable/write_to_file", "Save the table as JSON", {"table": cur, "path": op, "format": "json"})
    else:
        a = {"table": cur, "path": op}
        if rng.random() < 0.3:
            a["header"] = True
        wr = b.s("ooa.csv/write", "Save the table as CSV", a)
    end = rng.choice(["none", "none", "mail", "log"])
    etxt, eh = "", ""
    if end == "mail":
        who, wv, wd = _who(rng, d["to"])
        lits.append(who)
        post.append(_mail(b, b.inp(wv, wd), f"{d['items'].capitalize()} export", [op], f"Attached: the {d['items']}.", f"Email it to {who}"))
        etxt = pick(rng, [f", then email it to {who}", f" and send the file to {who}"])
        eh = f", phir {who} ko email kar do"
    elif end == "log":
        post.append(b.log("Saved the file", "Log that the file is saved"))
        etxt = pick(rng, [", then log that it is saved", " and write a log line when done"])
        eh = ", aur log kar do"
    steps = pre + [wr] + post
    if rng.random() < 0.25:
        steps = _try_wrap(b, steps, "save the file")
        etxt += ", " + pick(rng, TRY_P)
        eh += ", " + TRY_H
    flow = b.flow(f"Save the {d['items']} {'as JSON' if js else 'as CSV'}", steps)
    mid = (", " + ", ".join(mids)) if mids else ""
    save = pick(rng, ["save them", "save the result", "write them out", "export them", "save it"])
    core = f"{stxt}{mid} and {save} {fmt} at the path I give you{etxt}"
    if rng.random() < 0.5:
        core = f"{stxt}{mid}, then {save} {fmt}{etxt}"
    hing = [f"{sh} lo, " + (", ".join(mh) + ", " if mh else "") + f"aur {fmt} save kar do{eh}"]
    return _style(core, rng, hing, lits), flow


# ------------------------------------------------------------------------------- 3. database/query vs execute

def _db_where(b, rng, d, lits):
    """(where clause, parameters, steps before the statement, request text) for status, + amount or + age."""
    st = d["st"]
    w = rng.choice(d["words"])
    lits += [st, w]
    where, params, pre = f"{snake_col(st)} = '{w}'", [], []
    txt = f"whose {st} is {w}"
    x = rng.random()
    if x < 0.3:
        th = rng.choice(d["th"])
        where += f" AND {snake_col(d['num'])} > {th}"
        lits += [d["num"], str(th)]
        txt += f" and {d['num']} is over {th}"
    elif x < 0.55:
        days = rng.choice([7, 30, 60, 90, 180, 365])
        pre = [b.s("ooa.datetime/now", "Get the current date and time", {}, {"value": "now"}),
               b.s("ooa.datetime/subtract", f"Go back {days} days", {"value": "$now", "amount": days, "unit": "days"}, {"result": "cutoff"})]
        where += f" AND {d['date']} < ?"
        params = ["$cutoff"]
        dw = d["date"].replace("_", " ")          # the request names the date column the SQL compares
        lits.append(dw)
        txt += pick(rng, [f" and whose {dw} is older than {days} days", f" and that are older than {days} days by {dw}"])
    return where, params, pre, txt


def snake_col(c):
    return re.sub(r"\W+", "_", c.strip().lower()).strip("_")


def _count_end(b, rng, d, nvar, lits):
    """Shared endings on a count: log it, email it, give it back, email only when there are any, or two of them.
    -> (steps, flow outputs, request text, Hinglish text)."""
    end = rng.choice(["log", "mail", "out", "if", "log+mail", "out+log"])
    who = to = None
    if "mail" in end or end == "if":
        who, wv, wd = _who(rng, d["to"])
        lits.append(who)
        to = b.inp(wv, wd)
    log = b.log(f"{d['items'].capitalize()}: ${{{nvar}}} rows", "Log the count")
    mail = _mail(b, to, f"{d['items'].capitalize()} in the database", body=f"Rows: ${{{nvar}}}",
                 desc=f"Email {who} the count") if to else None
    if end == "log":
        return [log], (), pick(rng, ["and log how many rows", "and log the count", "then write the row count to the log"]), \
            "count log kar do"
    if end == "out":
        return [], (nvar,), pick(rng, ["and give me the count back", "and return how many rows", "and hand back the row count"]), \
            "count mujhe de do"
    if end == "out+log":
        return [log], (nvar,), pick(rng, ["and log the count and give it back to me", "then log how many rows and return that number"]), \
            "count log karke mujhe de do"
    if end == "mail":
        return [mail], (), pick(rng, [f"and email {who} the count", f"then tell {who} how many rows by email"]), \
            f"{who} ko count email kar do"
    if end == "log+mail":
        return [log, mail], (), pick(rng, [f"then log the count and email it to {who}", f"and log how many rows, then email {who} the count"]), \
            f"count log karo aur {who} ko email kar do"
    node = b.if_(f"${nvar} > 0", [mail], "If there are any rows", [b.log(f"No {d['items']} rows", "Log that there were none")])
    return [node], (), pick(rng, [f"and if there are any, email {who} the count, otherwise log that there were none",
                                  f"then email {who} the count only if it is above zero, else just log it"]), \
        f"rows hon to {who} ko count email karo, warna log karo"


def _tx(b, body, after=()):
    """begin_transaction ... commit, rolled back in the catch when it fails. `after` (the steps that use the count) runs
    after the commit inside the try, so a rolled-back run never reports or tests a count it did not commit."""
    return [b.try_([b.s("ooa.database/begin_transaction", "Start a transaction", {})] + body +
                   [b.s("ooa.database/commit", "Commit the changes", {})] + list(after),
                   [b.s("ooa.database/rollback", "Undo the changes", {}),
                    b.log("Rolled back: ${error_message}", "Log the error", "error")], "Change the rows in one transaction")]


def _db_run(b, rng, kind, body, d):
    """connect -> body -> disconnect, with a start line in the log half the time (shared by both sides of a contrast).
    -> (steps, (request text, Hinglish text) to append)."""
    steps = [_db_connect(b, kind)] + body + [b.s("ooa.database/disconnect", "Disconnect from the database", {})]
    if rng.random() < 0.5:
        return steps, ("", "")
    steps.insert(0, b.log(f"Starting the {d['items']} database run", "Log the start"))
    return steps, (pick(rng, ["; log a line before it starts", ", and write a start line to the log first",
                              "; first log that the run has started"]), ", shuru me ek log line likho")


TX_P = ["all in one transaction (roll back if anything fails)", "inside a transaction that is rolled back on any error",
        "as one transaction, undoing everything if it fails"]


def f_db_read_or_change(B, rng):
    b = B()
    d = rng.choice(DATA)
    kind, names = rng.choice(DB_KINDS)
    dbname = rng.choice(names)
    lits = [dbname, d["items"]]
    read = rng.random() < 0.5
    where, params, pre, wtxt = _db_where(b, rng, d, lits)
    tbl = d["tbl"]
    where_h = f"{dbname} me"
    if tbl not in d["items"]:                     # 'stock items' live in 'inventory': the request names the table
        lits.append(tbl)
        where_h = f"{dbname} ki {tbl} table me"
        dbname = f"the {tbl} table of {dbname}"
    tail = ""
    tx = False
    if read:
        verb = pick(rng, READ_V)
        a = {"sql": f"SELECT * FROM {tbl} WHERE {where}"}
        if params:
            a["parameters"] = params
        save = rng.random() < 0.3
        out = {"table": "rows", "row_count": "n"} if save else {"row_count": "n"}
        main = [b.s("ooa.database/query", f"Read the matching {d['items']}", a, out)]
        if save:
            main.append(b.s("ooa.csv/write", "Save the rows", {"table": "$rows", "path": b.inp("output_path", "The CSV file to write.", ext="csv")}))
            tail = pick(rng, [", save them to the CSV file I give you", ", write them to the output CSV"])
    else:
        if rng.random() < 0.5:
            verb = pick(rng, DELETE_V)
            sql = f"DELETE FROM {tbl} WHERE {where}"
        else:
            verb = pick(rng, MARK_V)
            w2 = rng.choice([x for x in d["words"] if x not in sql_words(where)] or d["words"])
            sql = f"UPDATE {tbl} SET {snake_col(d['st'])} = '{w2}' WHERE {where}"
            lits.append(w2)
            tail = f" as {w2}" if verb != "update" else f" to {d['st']} {w2}"
        a = {"sql": sql}
        if params:
            a["parameters"] = params
        main = [b.s("ooa.database/execute", f"Change the matching {d['items']}", a, {"rows_affected": "n"})]
        tx = rng.random() < 0.35
    lits.append(verb)
    ends, outputs, etxt, eh = _count_end(b, rng, d, "n", lits)
    trying = not tx and rng.random() < 0.3
    if tx:
        body = pre + _tx(b, main, ends)
        etxt = pick(rng, TX_P) + ", " + etxt
        eh = "ek transaction me, " + eh
    else:
        body = pre + main + ends
    if trying:
        body = _try_wrap(b, body, "run the database step")
    steps, start = _db_run(b, rng, kind, body, d)
    flow = b.flow(f"{verb.capitalize()} {d['items']} in the database", steps, outputs)
    where_first = rng.random() < 0.5
    if where_first:
        core = f"in {dbname}, {verb} the {d['items']} {wtxt}{tail} {etxt}"
    else:
        core = f"{verb} the {d['items']} {wtxt} in {dbname}{tail} {etxt}"
    if trying:
        core += ", " + pick(rng, TRY_P)
        eh += ", " + TRY_H
    hing = [f"{where_h} {d['items']} {wtxt}, unko {verb} karo{tail}, {eh}"]
    core, hing = core + start[0], [h + start[1] for h in hing]
    return _style(core, rng, hing, lits), flow


def sql_words(where):
    return set(re.findall(r"'([^']+)'", where))


# ------------------------------------------------------------------------------- 4. execute (one) vs bulk_insert

def f_db_insert_one_or_many(B, rng):
    b = B()
    d = rng.choice(DATA)
    kind, names = rng.choice(DB_KINDS)
    dbname = rng.choice(names)
    tbl = d["tbl"]
    many = rng.random() < 0.5
    lits = [dbname, d["items"], d["one"], tbl]          # (no typo in the table / columns the SQL names)
    pre = []
    if many:
        phrase = pick(rng, MANY_P).format(one=d["one"], items=d["items"])
        lits.append(phrase)
        src = rng.choice(["file", "csv", "xlsx", "filter"])
        if src == "file":
            p = b.inp("csv_path", f"The {d['items']} CSV file.", ext="csv")
            ins = b.s("ooa.database/bulk_insert", f"Insert the rows into {tbl}", {"table": tbl, "source_file": p}, {"rows_inserted": "n"})
            stxt = pick(rng, ["from the CSV file I give you", "from the CSV I attach"])
        elif src in ("csv", "filter"):
            pre.append(b.s("ooa.csv/read", "Read the CSV", {"path": b.inp("csv_path", f"The {d['items']} CSV file.", ext="csv")}, {"table": "data"}))
            cur = "$data"
            stxt = pick(rng, ["from the CSV file I give you", "from the CSV I attach"])
            if src == "filter":
                w = rng.choice(d["words"])
                lits += [d["st"], w]
                pre.append(b.s("ooa.datatable/filter", f"Keep the {w} rows", {"table": cur, "column": d["st"], "operator": "eq", "value": w}, {"table": "kept"}))
                cur = "$kept"
                stxt += f", only the ones whose {d['st']} is {w},"
            ins = b.s("ooa.database/bulk_insert", f"Insert the rows into {tbl}", {"table": tbl, "data": cur}, {"rows_inserted": "n"})
        else:
            pre += [b.s("ooa.excel/open", "Open the workbook", {"path": b.inp("workbook_path", f"The {d['items']} workbook.", ext="xlsx"), "read_only": True}),
                    b.s("ooa.excel/get_all_cells", "Read the sheet as a table", {}, {"table": "data"}),
                    b.s("ooa.excel/close", "Close the workbook", {"save": False})]
            ins = b.s("ooa.database/bulk_insert", f"Insert the rows into {tbl}", {"table": tbl, "data": "$data"}, {"rows_inserted": "n"})
            stxt = pick(rng, ["from the Excel workbook I give you", "from the spreadsheet I give you"])
        main = pre + [ins]
    else:
        phrase = pick(rng, ONE_P).format(one=d["one"], items=d["items"])
        lits.append(phrase)
        cols = [d["id"], d["num"], d["st"]]
        lits += cols
        vals = [b.inp(snake_col(c), f"The {c} of the new {d['one']}.") for c in cols]
        dbcols = [snake_col(c) for c in cols]
        stxt = pick(rng, [f"with the {cols[0]}, {cols[1]} and {cols[2]} I give you",
                          f"using the {cols[0]}, {cols[1]} and {cols[2]} I pass in"])
        if rng.random() < 0.4:      # stamped with the current date and time
            pre.append(b.s("ooa.datetime/now", "Get the current date and time", {}, {"value": "now"}))
            vals.append("$now")
            dbcols.append(d["date"])
            lits.append(d["date"].replace("_", " "))
            stxt += pick(rng, [f", with the current date and time as the {d['date'].replace('_', ' ')}",
                               f" and today's date and time in {d['date'].replace('_', ' ')}"])
        sql = f"INSERT INTO {tbl} ({', '.join(dbcols)}) VALUES ({', '.join('?' for _ in dbcols)})"
        check = rng.random() < 0.25
        ins = b.s("ooa.database/execute", f"Insert the {d['one']}", {"sql": sql, "parameters": vals},
                  None if check else {"rows_affected": "n"})
        if check:
            # only when it is not there yet: look it up first; the flow ends on that branch (no count to report)
            chk = b.s("ooa.database/query", f"Look for the {d['one']}", {"sql": f"SELECT {dbcols[0]} FROM {tbl} WHERE {dbcols[0]} = ?",
                                                                         "parameters": [vals[0]]}, {"row_count": "found"})
            main = pre + [chk, b.if_("$found == 0", [ins], f"If the {d['one']} is not there yet",
                                     [b.log(f"{d['one'].capitalize()} already there", f"Log that the {d['one']} exists")])]
            cond = pick(rng, ["but only if it isn't there yet", "unless that " + cols[0] + " already exists"])
            body = main
            trying = rng.random() < 0.3
            if trying:
                body = _try_wrap(b, body, "insert into the database")
            steps, start = _db_run(b, rng, kind, body, d)
            flow = b.flow(f"Add one {d['one']}", steps)
            core = pick(rng, [f"{phrase} {stxt} into the {tbl} table in {dbname}, {cond}",
                              f"in {dbname}, {phrase} {stxt} into the {tbl} table, {cond}"])
            hing = [f"{dbname} ki {tbl} table me {phrase} {stxt}, {cond}"]
            if trying:
                core += ", " + pick(rng, TRY_P)
                hing = [h + ", " + TRY_H for h in hing]
            core, hing = core + start[0], [h + start[1] for h in hing]
            return _style(core, rng, hing, lits), flow
        main = pre + [ins]
    ends, outputs, etxt, eh = _count_end(b, rng, d, "n", lits)
    tx = not many and rng.random() < 0.3
    if tx:
        body = _tx(b, main, ends)
        etxt = pick(rng, TX_P) + ", " + etxt
        eh = "ek transaction me, " + eh
    else:
        body = main + ends
    trying = not tx and rng.random() < 0.3
    if trying:
        body = _try_wrap(b, body, "insert into the database")
    steps, start = _db_run(b, rng, kind, body, d)
    flow = b.flow(f"Load the {d['items']} into the database" if many else f"Add one {d['one']} to the database", steps, outputs)
    core = pick(rng, [f"{phrase} {stxt} into the {tbl} table in {dbname} {etxt}",
                      f"in {dbname}, {phrase} {stxt} into the {tbl} table {etxt}"])
    if trying:
        core += ", " + pick(rng, TRY_P)
        eh += ", " + TRY_H
    hing = [f"{dbname} ki {tbl} table me {phrase} {stxt}, {eh}"]
    core, hing = core + start[0], [h + start[1] for h in hing]
    return _style(core, rng, hing, lits), flow


FAMILIES = {
    "pdf_text_or_table": (f_pdf_text_or_table, 3.4),
    "save_csv_or_json": (f_save_csv_or_json, 2.2),
    "db_read_or_change": (f_db_read_or_change, 2.4),
    "db_insert_one_or_many": (f_db_insert_one_or_many, 2.0),
}
