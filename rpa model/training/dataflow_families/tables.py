"""Table pipelines by file type: read -> shape the table -> write -> log / email.

Teaches the three readers side by side (an Excel sheet named in the request is read with excel/open +
excel/get_all_cells(sheet) + excel/close; a CSV with csv/read; a table inside a PDF with pdf/extract_tables), then the
datatable steps that keep the request's conditions (filter column / operator / value, remove_duplicates on the named
columns, sort, aggregate with group_by + summaries, sum_column, insert_column, join of two sources), each step reading
the table the step before made, and the writers (csv/write, a named sheet of a new or the same workbook via
excel/write_table, datatable/write_to_file as CSV or JSON). "Only if there are any rows" is a real test
(datatable/is_empty or $count > 0) and the file that was written is the one attached."""
import re

from gen_targeted import pick, style, snake, PEOPLE
from dataflow_families import format_phrases as FP   # OOA_DISJOINT_FORMATS (off: not read)

# ------------------------------------------------------------------------------------------------------------ slots

DOMAINS = [
    dict(things="orders", one="order", key="Order ID", num="Amount", cat="Status",
         cats=["Pending", "Shipped", "Cancelled", "Delivered", "On Hold"], grp=["Region", "Customer", "Sales Rep"],
         text="Notes", words=["urgent", "express", "gift"], file="orders", date="Order Date"),
    dict(things="invoices", one="invoice", key="Invoice No", num="Amount", cat="Status",
         cats=["Unpaid", "Paid", "Overdue", "Disputed"], grp=["Vendor", "Cost Centre", "Currency"],
         text="Description", words=["freight", "consulting", "licence"], file="invoices", date="Due Date"),
    dict(things="employees", one="employee", key="Employee ID", num="Salary", cat="Department",
         cats=["Sales", "HR", "Finance", "IT", "Operations"], grp=["Department", "Location", "Grade"],
         text="Designation", words=["manager", "intern", "lead"], file="employees", date="Joining Date"),
    dict(things="expense claims", one="claim", key="Claim ID", num="Amount", cat="Category",
         cats=["Travel", "Meals", "Hotel", "Fuel"], grp=["Employee", "Category", "Project"],
         text="Purpose", words=["client", "conference", "training"], file="expenses", date="Claim Date"),
    dict(things="support tickets", one="ticket", key="Ticket ID", num="Hours", cat="Priority",
         cats=["High", "Medium", "Low", "Critical"], grp=["Assignee", "Team", "Priority"],
         text="Subject", words=["password", "printer", "vpn"], file="tickets", date="Opened On"),
    dict(things="stock items", one="item", key="SKU", num="Quantity", cat="Warehouse",
         cats=["Pune", "Delhi", "Mumbai", "Chennai"], grp=["Warehouse", "Category", "Supplier"],
         text="Item Name", words=["cable", "bolt", "filter"], file="stock", date="Last Received"),
    dict(things="sales", one="sale", key="Invoice No", num="Total", cat="Region",
         cats=["North", "South", "East", "West"], grp=["Salesperson", "Region", "Product"],
         text="Product", words=["pro", "lite", "bundle"], file="sales", date="Sale Date"),
    dict(things="payments", one="payment", key="Transaction ID", num="Amount", cat="Mode",
         cats=["UPI", "Card", "Cash", "NEFT", "Cheque"], grp=["Branch", "Mode", "Cashier"],
         text="Remarks", words=["refund", "advance", "partial"], file="payments", date="Paid On"),
    dict(things="purchase orders", one="PO", key="PO Number", num="Value", cat="Approval",
         cats=["Approved", "Rejected", "Pending"], grp=["Supplier", "Buyer", "Department"],
         text="Item", words=["laptop", "chair", "toner"], file="purchase_orders", date="PO Date"),
    dict(things="students", one="student", key="Roll No", num="Score", cat="Result",
         cats=["Pass", "Fail", "Absent"], grp=["Class", "Section", "Subject"],
         text="Remarks", words=["retest", "medical", "late"], file="students", date="Exam Date"),
]
SHEETS = ["Sheet1", "Data", "Raw Data", "Export", "March", "April", "Q3", "FY26", "Master", "Report", "Ledger",
          "October", "Week 42", "Summary Input", "All"]
# output sheet names that fit what is on the sheet (a summary is not called "Filtered", a deduped list not "Pivot")
FILTER_SHEETS = ["Filtered", "Shortlist", "To Check", "Review", "Matches", "Selected"]
SUMMARY_SHEETS = ["Summary", "Pivot", "Totals"]          # plus "By <group column>", made per request
DEDUPE_SHEETS = ["Clean", "Deduped", "Unique Rows", "Clean Data"]
JOIN_SHEETS = ["Matched", "Joined", "Review", "Result"]
MISSING_SHEETS = ["No Match", "Missing", "To Check"]
COMBINE_SHEETS = ["Combined", "All Data", "Consolidated", "All Rows"]
PLAIN_SHEETS = ["Result", "Output", "Final"]
OUT_SHEETS = sorted(set(FILTER_SHEETS + SUMMARY_SHEETS + DEDUPE_SHEETS + JOIN_SHEETS + MISSING_SHEETS + COMBINE_SHEETS
                        + PLAIN_SHEETS))
NUM_OPS = [("over", "gt", ">"), ("more than", "gt", ">"), ("above", "gt", ">"), ("at least", "ge", ">="),
           ("below", "lt", "<"), ("under", "lt", "<"), ("less than", "lt", "<"), ("greater than", "gt", ">")]

# per domain: sensible row limits for a filter on the number column, totals for a whole-table sum (None: a sum makes
# no sense), and who would get the mail
_EXTRA = {
    "orders": ([500, 1000, 2500, 5000, 10000, 20000], [100000, 250000, 500000, 1000000],
               ["the sales team", "the operations lead", "my manager", "Priya", "Rahul"]),
    "invoices": ([1000, 5000, 10000, 25000, 50000, 100000], [200000, 500000, 1000000, 2500000],
                 ["the finance team", "the accounts team", "my manager", "the auditors", "procurement"]),
    "employees": ([30000, 50000, 75000, 100000, 150000, 200000], [2000000, 5000000, 10000000],
                  ["the HR team", "the payroll team", "my manager", "my boss"]),
    "expense claims": ([500, 1000, 2000, 5000, 10000], [50000, 100000, 250000],
                       ["the finance team", "the accounts team", "my manager", "the auditors"]),
    "support tickets": ([2, 4, 8, 24, 48], [200, 500, 1000],
                        ["the IT helpdesk", "the operations lead", "my manager", "John"]),
    "stock items": ([5, 10, 20, 50, 100], [1000, 5000, 10000],
                    ["procurement", "the operations lead", "my manager", "Rahul"]),
    "sales": ([1000, 5000, 10000, 25000, 50000], [500000, 1000000, 2500000],
              ["the sales team", "my boss", "my manager", "Priya", "the finance team"]),
    "payments": ([1000, 5000, 10000, 50000, 100000], [100000, 500000, 1000000],
                 ["the finance team", "the accounts team", "the auditors", "my boss"]),
    "purchase orders": ([10000, 25000, 50000, 100000, 500000], [500000, 1000000, 2500000],
                        ["procurement", "the finance team", "my manager"]),
    "students": ([35, 40, 50, 75, 90], None, ["the class teacher", "the principal", "the exam cell"]),
}
_DESC = dict(PEOPLE)
_DESC.update({"the class teacher": "Class teacher's email address.", "the principal": "Principal's email address.",
              "the exam cell": "Exam cell email address."})
for _d in DOMAINS:
    _d["lims"], _d["tots"], _d["people"] = _EXTRA[_d["things"]]


def dom(rng, need_total=False):
    return rng.choice([d for d in DOMAINS if d["tots"]] if need_total else DOMAINS)


def dperson(rng, d):
    """Someone who would care about this domain's data: (who, input variable, description)."""
    who = rng.choice(d["people"])
    return who, snake(who.replace("the ", "").replace("my ", "")) + "_email", _DESC[who]


def hsort_phrase(d, col, desc):
    """Hinglish wording of a sort."""
    if col == d["date"]:
        w = "nayi pehle" if desc else "purani pehle"
    elif col == d["num"]:
        w = "sabse zyada pehle" if desc else "sabse kam pehle"
    else:
        w = "Z to A" if desc else "A to Z"
    return f"{col} se sort karo ({w})"


def sort_phrase(rng, d, col, desc):
    """Direction words that fit the column: dates newest/oldest, numbers highest/lowest, ids/text Z-A / A-Z."""
    if col == d["date"]:
        w = "newest first" if desc else "oldest first"
    elif col == d["num"]:
        w = "highest first" if desc else "lowest first"
    else:
        w = rng.choice(["Z to A", "descending"]) if desc else rng.choice(["A to Z", "ascending"])
    return pick(rng, [f"sort by {col} ({w})", f"order it by {col}, {w}", f"sort the rows on {col} {w}"])


# ------------------------------------------------------------------------------------------- request styling
# style() may lowercase the whole request or add a typo. Column / sheet / value / file names are protected: they are
# swapped for placeholders first and put back afterwards, so the request keeps exactly what the flow uses.

INSERTS = [("Source", "PDF"), ("Checked", "No"), ("Batch", "B1"), ("Status", "New"), ("Entity", "India"),
           ("Matched", "Yes"), ("Checked By", "Bot"), ("Batch", "Nightly"), ("Run", "Auto")]
JOINS = [  # left things, left file, right things, right file, key, right column
    ("orders", "orders", "customers", "customers", "Customer ID", "Customer Name"),
    ("timesheets", "timesheets", "employees", "employees", "Employee ID", "Hourly Rate"),
    ("invoices", "invoices", "vendors", "vendors", "Vendor Code", "Vendor Name"),
    ("stock counts", "stock", "price list", "price_list", "SKU", "Unit Price"),
    ("sales", "sales", "targets", "targets", "Sales Rep", "Target"),
    ("payments", "payments", "invoices", "invoices", "Invoice No", "Invoice Amount"),
    ("shipments", "shipments", "orders", "orders", "Order ID", "Ship To"),
    ("attendance", "attendance", "staff list", "staff", "Staff ID", "Department"),
    ("claims", "claims", "policies", "policies", "Policy No", "Policy Holder"),
]
PDF_FOLDERS = ["Statements", "Invoices", "Reports", "Incoming", "Month End", "Vendor Docs", "Audit"]
MIX_FOLDERS = ["Exports", "Reports", "Incoming", "Shared", "Month End", "Statements", "Downloads", "Vendor Docs",
               "Audit", "Data Drops", "Branch Files"]


def _vocab():
    v = set(SHEETS) | set(OUT_SHEETS) | set(PDF_FOLDERS) | set(MIX_FOLDERS) | {"Source File"}
    for d in DOMAINS:
        for k, x in d.items():
            if isinstance(x, str):
                v.add(x)
            elif isinstance(x, list):
                v |= {y for y in x if isinstance(y, str)}
    for row in JOINS:
        v |= set(row)
    for n, x in INSERTS:
        v |= {n, x}
    return v


_VOCAB = _vocab()
DEDUPE_WORDS = ["dedupe", "duplicate-free", "duplicate", "duplicates", "repeated"]


def sty(core, rng, hing, lits=()):
    """style() with the literals (slot vocabulary + lits) kept exactly as written: no lowercasing, no typos."""
    words = sorted(_VOCAB | {x for x in lits if x}, key=len, reverse=True)
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9_])")
    keep = []

    def rep(m):
        keep.append(m.group(0))
        return f"§{len(keep) - 1}§"
    r = style(pat.sub(rep, core), rng, [pat.sub(rep, h) for h in hing])
    return re.sub(r"§(\d+)§", lambda m: keep[int(m.group(1))], r)


# ------------------------------------------------------------------------------------------------------- readers

def read_src(b, rng, d, kind, var="table", rows=None, inp=None, label=None):
    """Read one table. kind: xlsx / csv / pdf. Returns (steps, phrase naming the source)."""
    th = label or d["things"]
    base = inp or d["file"]
    out = {"table": var}
    if kind == "xlsx":
        sheet = rng.choice(SHEETS)
        p = b.inp(base + "_workbook", f"The {th} Excel workbook.", ext="xlsx")
        if rows:
            out["row_count"] = rows
        steps = [b.s("ooa.excel/open", f"Open the {th} workbook", {"path": p, "read_only": True}),
                 b.s("ooa.excel/get_all_cells", f"Read the {sheet} sheet", {"sheet": sheet, "header": True}, out),
                 b.s("ooa.excel/close", "Close the workbook", {"save": False})]
        said = pick(rng, [f"the {sheet} sheet of the {th} workbook", f"the {th} Excel file (sheet {sheet})",
                          f"the '{sheet}' tab in the {th} xlsx", f"the {th} spreadsheet, {sheet} sheet",
                          f"sheet {sheet} in the {th} excel"])
        b.hsaid = f"{th} wali excel ki {sheet} sheet"
        return steps, said
    if kind == "csv":
        p = b.inp(base + "_csv", f"The {th} CSV file.", ext="csv")
        if rows:
            out["row_count"] = rows
        steps = [b.s("ooa.csv/read", f"Read the {th} CSV", {"path": p, "header": True}, out)]
        said = pick(rng, [f"the {th} CSV", f"the {th} csv file", f"the {th} export (CSV)", f"{base}.csv"])
        b.hsaid = rng.choice([f"{th} wali csv", f"{base}.csv file"])
        return steps, said
    # pdf: a table inside a text PDF
    p = b.inp(base + "_pdf", f"The {th} PDF report.", ext="pdf")
    args = {"path": p}
    pg = ""
    if rng.random() < 0.3:
        pg = rng.choice(["1", "2", "1-2", "2-3", "3"])
        args["pages"] = pg
    out = {"table": var}
    steps = [b.s("ooa.pdf/extract_tables", f"Pull the {th} table out of the PDF", args, out)]
    pgs = f" on page{'s' if '-' in pg else ''} {pg}" if pg else ""
    doc = "statement" if th in ("invoices", "payments", "sales") else rng.choice(["report", "list"])
    said = pick(rng, [f"the {th} table in the PDF report{pgs}", f"the table{pgs} of the {th} PDF",
                      f"the {th} pdf (it has a table{pgs})", f"the table{pgs} in the {th} PDF {doc}"])
    hp = f" (page {pg})" if pg else ""
    b.hsaid = f"{th} wali pdf ka table{hp}"
    return steps, said


def hsrc(b, said):
    """The Hinglish name of the source read_src just read (falls back to the English phrase)."""
    return getattr(b, "hsaid", None) or said




# ------------------------------------------------------------------------------------------------------- filters

def filt(b, rng, d, src, out="filtered", count=None, mode=None):
    """One datatable/filter from a request slot. Returns (step, phrase like 'Amount is over 5000')."""
    mode = mode or rng.choice(["num", "num", "cat", "ne", "contains"])
    o = {"table": out}
    if count:
        o["count"] = count
    if mode == "num":
        w, op, _ = rng.choice(NUM_OPS)
        lim = rng.choice(d["lims"])
        st = b.s("ooa.datatable/filter", f"Keep rows where {d['num']} is {w} {lim}",
                 {"table": src, "column": d["num"], "operator": op, "value": lim}, o)
        return st, f"{d['num']} is {w} {lim}"
    if mode == "cat":
        v = rng.choice(d["cats"])
        st = b.s("ooa.datatable/filter", f"Keep rows where {d['cat']} is {v}",
                 {"table": src, "column": d["cat"], "operator": "eq", "value": v}, o)
        return st, pick(rng, [f"{d['cat']} is {v}", f"the {d['cat']} column says {v}", f"{d['cat']} = {v}"])
    if mode == "ne":
        v = rng.choice(d["cats"])
        st = b.s("ooa.datatable/filter", f"Drop rows where {d['cat']} is {v}",
                 {"table": src, "column": d["cat"], "operator": "ne", "value": v}, o)
        return st, pick(rng, [f"{d['cat']} is not {v}", f"{d['cat']} is anything except {v}"])
    v = rng.choice(d["words"])
    st = b.s("ooa.datatable/filter", f"Keep rows whose {d['text']} mentions {v}",
             {"table": src, "column": d["text"], "operator": "contains", "value": v}, o)
    return st, pick(rng, [f"{d['text']} contains {v}", f"the {d['text']} has the word {v} in it"])


def hcond(rng, st):
    """Hinglish wording of a filter step's condition, made from its column / operator / value."""
    a = st["args"]
    c, v, op = a["column"], a.get("value"), a["operator"]
    return {"gt": lambda: rng.choice([f"{c} {v} se zyada hai", f"{c} {v} se upar hai"]),
            "ge": lambda: f"{c} kam se kam {v} hai",
            "lt": lambda: rng.choice([f"{c} {v} se kam hai", f"{c} {v} se neeche hai"]),
            "eq": lambda: f"{c} {v} hai",
            "ne": lambda: f"{c} {v} nahi hai",
            "contains": lambda: rng.choice([f"{c} me {v} likha hai", f"{c} me '{v}' aata hai"])}[op]()


# ------------------------------------------------------------------------------------------------------- writers

def write_out(b, rng, src, d, kind=None, inp="output", bind=False, sheets=None):
    """Write table src. Returns (steps, file variable to attach, phrase). bind: the written path is used later (attached).
    sheets: output sheet names that fit the content (filtered / summary / deduped ...). Also sets b.htail, the Hinglish
    wording of the same write."""
    kind = kind or rng.choice(["csv", "csv", "xlsx", "xlsx", "json", "file_csv"])
    if kind == "csv":
        p = b.inp(inp + "_csv", "The CSV file to write.", ext="csv")
        st = [b.s("ooa.csv/write", "Save the rows to a CSV", {"table": src, "path": p, "header": True})]
        if FP.on():
            en, b.htail = FP.csv_write(rng, "the result", "result ko ")
            return st, p, en
        b.htail = rng.choice(["result ko ek nayi csv file me save karo", "result ki nayi csv bana do"])
        return st, p, pick(rng, ["save the result as a new CSV", "write it out to a csv", "export that to a CSV file"])
    if kind == "xlsx":
        sh = rng.choice(sheets or PLAIN_SHEETS)
        b.htail = f"result ko nayi excel workbook ki {sh} sheet me daalo"
        p = b.inp(inp + "_workbook", "The Excel workbook to create.", ext="xlsx")
        steps = [b.s("ooa.excel/create_workbook", "Create the output workbook", {"path": p, "sheet": sh, "overwrite": True}),
                 b.s("ooa.excel/write_table", f"Write the table to the {sh} sheet", {"table": src, "sheet": sh, "include_header": True}),
                 b.s("ooa.excel/save", "Save the workbook", {}),
                 b.s("ooa.excel/close", "Close the workbook", {})]
        return steps, p, pick(rng, [f"put the result in a new Excel workbook on a sheet called {sh}",
                                    f"write it to a new xlsx, sheet name {sh}", f"save it into a fresh workbook (sheet {sh})"])
    if kind == "json":
        p = b.inp(inp + "_json", "The JSON file to write.", ext="json")
        b.htail = "result ko json file me save karo"
        st = b.s("ooa.datatable/write_to_file", "Save the table as JSON", {"table": src, "path": p, "format": "json"},
                 {"path": "saved_file"} if bind else None)
        return [st], "$saved_file" if bind else p, pick(rng, ["save it as a JSON file", "dump the result to a json file"])
    p = b.inp(inp + "_file", "The CSV file to write.", ext="csv")
    b.htail = "result ko csv format me file me likho (folder na ho to bana do)"
    st = b.s("ooa.datatable/write_to_file", "Save the table to a file", {"table": src, "path": p, "format": "csv", "create_folders": True},
             {"path": "saved_file"} if bind else None)
    if FP.on():
        en, b.htail = FP.table_file(rng, "the result", "result ko ", folder=True)
        return [st], "$saved_file" if bind else p, en
    return [st], "$saved_file" if bind else p, pick(rng, ["save the result to a csv file (create the folder if needed)",
                                           "write the table to a file in csv format"])


def subject_of(d, st):
    """An email subject made from the filter step's column / operator / value."""
    a = st["args"]
    op = {"gt": "over", "ge": "at least", "lt": "under", "eq": "-", "ne": "not", "contains": "mentioning"}[a["operator"]]
    things = d["things"].capitalize()
    if a["operator"] == "eq":
        return f"{things} with {a['column']} {a['value']}"
    if a["operator"] == "ne":
        return f"{things} with {a['column']} other than {a['value']}"
    return f"{things} with {a['column']} {op} {a['value']}"


def emailer(b, rng, d, attach, subject, retry=None):
    who, var, desc = dperson(rng, d)
    b.inp(var, desc)
    st = b.s("ooa.email/send", f"Email the file to {who}", {"to": "$" + var, "subject": subject, "attachments": [attach],
                                                            "body": "Please find the file attached."})
    if retry is None:
        retry = rng.random() < 0.3
    said = ""
    if retry:
        n = rng.choice([2, 3, 5])
        b.retry(st, n, rng.choice([30000, 60000, 120000]))
        said = rng.choice([f" (retry the email up to {n} times if it fails)", f", retrying the send {n} times on failure"])
    return st, who, var, said


# ------------------------------------------------------------------------------------------------------ families

def f_excel_sheet_filter(B, rng):
    """xlsx sheet -> filter (-> sort) -> csv / new workbook sheet / new sheet of the same workbook -> log count."""
    b = B()
    d = dom(rng)
    sheet = rng.choice(SHEETS)
    p = b.inp(d["file"] + "_workbook", f"The {d['things']} Excel workbook.", ext="xlsx")
    same = rng.random() < 0.35
    rd = [b.s("ooa.excel/open", f"Open the {d['things']} workbook", {"path": p} if same else {"path": p, "read_only": True}),
          b.s("ooa.excel/get_all_cells", f"Read the {sheet} sheet", {"sheet": sheet, "header": True}, {"table": "table"})]
    use_rc = rng.random() < 0.4          # count with datatable/row_count instead of the filter's own count
    flt, cond = filt(b, rng, d, "$table", "filtered", None if use_rc else "kept")
    steps = rd + ([] if same else [b.s("ooa.excel/close", "Close the source workbook", {"save": False})]) + [flt]
    cur, extra, hextra = "$filtered", "", ""
    if rng.random() < 0.5:
        desc = rng.random() < 0.6
        col = rng.choice([d["num"], d["date"], d["key"]])
        steps.append(b.s("ooa.datatable/sort", f"Sort by {col}", {"table": cur, "column": col, "descending": desc}, {"table": "sorted"}))
        cur = "$sorted"
        extra = ", " + sort_phrase(rng, d, col, desc)
        hextra = ", " + hsort_phrase(d, col, desc)
    if use_rc:
        steps.append(b.s("ooa.datatable/row_count", "Count the rows that are left", {"table": cur}, {"count": "kept"}))
    lits = []
    if same:
        sh = rng.choice(FILTER_SHEETS)
        lits.append(sh)
        repl = rng.random() < 0.3
        ws = [b.s("ooa.excel/add_sheet", f"Add the {sh} sheet", {"name": sh, "replace": repl}),
              b.s("ooa.excel/write_table", f"Write the rows to {sh}", {"table": cur, "sheet": sh, "include_header": True}),
              b.s("ooa.excel/save", "Save the workbook", {})]
        rw = rng.choice([f" (replace the {sh} sheet if it is already there)", f", overwriting any existing {sh} sheet"]) if repl else ""
        tail = pick(rng, [f"write them to a new sheet called {sh} in the same workbook{rw}",
                          f"add a sheet named {sh} to that file with the result{rw}",
                          f"paste the result into a new {sh} tab of the same file{rw}"])
        hrw = f" (pehle se ho to replace kar do)" if repl else ""
        htail = f"result usi workbook me nayi {sh} sheet{hrw} me likho"
        after = [b.s("ooa.excel/close", "Close the workbook", {})]
    else:
        ws, _, tail = write_out(b, rng, cur, d, rng.choice(["csv", "xlsx", "file_csv"]), sheets=FILTER_SHEETS)
        htail = b.htail
        after = []
    if rng.random() < 0.75:
        steps += ws + after
        steps.append(b.log(f"{d['things'].capitalize()} kept: ${{kept}}", "Log how many rows were kept"))
        lg = pick(rng, [", and log how many rows were kept", ", then log the count", ". Log the number of rows"])
        body = f"{tail}{lg}"
        hbody = f"{htail}, aur kitni rows bachi log karo"
    else:
        steps.append(b.if_("$kept == 0", [b.log(f"No {d['things']} where {cond}", "Log that nothing matched", "warning")],
                           "If nothing matched", ws + [b.log("Wrote ${kept} rows", "Log the count")]))
        steps += after
        body = pick(rng, [f"if nothing matches, just log a warning and write nothing; otherwise {tail} and log the count",
                          f"when there are rows, {tail} and log how many; if there are none, put a warning in the log instead"])
        hbody = f"koi row na mile to bas warning log karo, kuch mat likho; warna {htail} aur ginti log karo"
    core = pick(rng, [f"open the {d['things']} workbook, read the {sheet} sheet, keep only the rows where {cond}{extra}; {body}",
                      f"from the {sheet} sheet of the {d['things']} excel file take only the {d['things']} where {cond}{extra}, then {body}",
                      f"in the {d['things']} xlsx (sheet {sheet}) filter to {cond}{extra}; {body}",
                      f"read sheet {sheet} of the {d['things']} spreadsheet, only rows where {cond}{extra}, then {body}"])
    hing = [f"{d['things']} wali excel ki {sheet} sheet padho, sirf woh rows rakho jinka {hcond(rng, flt)}{hextra}, phir {hbody}"]
    return sty(core, rng, hing, lits), b.flow(f"Filter {d['things']} from {sheet}", steps)


def f_csv_dedupe_sort(B, rng):
    """csv -> remove_duplicates(columns) (-> remove_empty_rows) (-> sort) -> row_count -> write -> log before/after."""
    b = B()
    d = dom(rng)
    kind = rng.choice(["csv", "csv", "csv", "xlsx"])
    steps, src = read_src(b, rng, d, kind, "table", rows="row_total")
    hs = hsrc(b, src)
    cur = "$table"
    says, hsays = [], []
    if rng.random() < 0.35:
        steps.append(b.s("ooa.datatable/remove_empty_rows", "Drop the blank rows", {"table": cur}, {"table": "no_blanks"}))
        cur = "$no_blanks"
        says.append(rng.choice(["drop the blank rows", "remove empty lines"]))
        hsays.append("khaali rows hatao")
    cols = [d["key"]] if rng.random() < 0.6 else [d["key"], d["date"]]
    steps.append(b.s("ooa.datatable/remove_duplicates", f"Remove duplicates on {' + '.join(cols)}", {"table": cur, "columns": cols}, {"table": "unique"}))
    cur = "$unique"
    says.append(pick(rng, [f"remove duplicate rows (same {' and '.join(cols)})", f"dedupe on {' + '.join(cols)}",
                           f"get rid of repeated {d['things']} - a duplicate means the same {' and '.join(cols)}"]))
    hsays.append(f"{' aur '.join(cols)} same ho to duplicate rows hatao")
    if rng.random() < 0.65:
        col = rng.choice([d["date"], d["num"], d["key"], d["cat"]])
        desc = rng.random() < 0.5
        steps.append(b.s("ooa.datatable/sort", f"Sort by {col}", {"table": cur, "column": col, "descending": desc}, {"table": "sorted"}))
        cur = "$sorted"
        says.append(sort_phrase(rng, d, col, desc))
        hsays.append(hsort_phrase(d, col, desc))
    steps.append(b.s("ooa.datatable/row_count", "Count the rows left", {"table": cur}, {"count": "left"}))
    ws, _, tail = write_out(b, rng, cur, d, sheets=DEDUPE_SHEETS)
    steps += ws
    steps.append(b.log("Read ${row_total} rows, ${left} left after removing duplicates", "Log before and after"))
    says.append(tail)
    hsays.append(b.htail)
    core = pick(rng, [f"clean up {src}: " + ", ".join(says) + ", and log how many rows there were before and after",
                      f"take {src}, " + ", then ".join(says) + ". Log the row count before and after",
                      f"make {src} duplicate-free - " + "; ".join(says) + "; finally log the counts (original vs cleaned)"])
    hing = [f"{hs} lo, " + ", ".join(hsays) + ", aur pehle aur baad ki row count log karo"]
    # the key verbs stay spelled right: a typo on "dedupe" reads as noise, not as the request
    return sty(core, rng, hing, DEDUPE_WORDS), b.flow(f"Dedupe {d['things']}", steps)


def f_pdf_tables(B, rng):
    """pdf/extract_tables -> (remove_empty_rows) -> (filter) -> (insert_column) -> write -> log; or a folder of PDFs."""
    b = B()
    d = dom(rng)
    if rng.random() < 0.35:
        folder = rng.choice(PDF_FOLDERS)
        fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
        out = b.inp("combined_csv", f"The new combined CSV file (outside the {folder} folder).", ext="csv")
        b.local("tables", "List")
        init = b.s("core/set", "Start an empty list of tables", {"variable": "tables", "value": []})
        lst = b.s("ooa.file/list", "List the PDFs", {"folder": fv, "pattern": "*.pdf"}, {"files": "pdfs"})
        body = [b.s("ooa.pdf/extract_tables", "Pull the table out of this PDF", {"path": "$pdf"}, {"table": "pdf_table"})]
        cur = "$pdf_table"
        tag = rng.random() < 0.5
        if tag:
            body.append(b.s("ooa.file/get_name", "Get the file name", {"path": "$pdf"}, {"name": "pdf_name"}))
            body.append(b.s("ooa.datatable/insert_column", "Add the file name as the first column",
                            {"table": cur, "name": "Source File", "default_value": "$pdf_name", "position": 0}, {"table": "tagged"}))
            cur = "$tagged"
        body.append(b.s("ooa.list/add_item", "Keep this table", {"list": "$tables", "item": cur}, {"list": "tables"}))
        body.append(b.log("Read the table from ${pdf}", "Log the file"))
        err = herr = ""
        if rng.random() < 0.4:          # the try goes around ONE pdf: a bad file is logged and the loop carries on
            body = [b.try_(body, [b.log("Could not read ${pdf}: ${error_message}", "Log the error", "error")], "Try this PDF")]
            err = rng.choice([" If a PDF fails, log the error and carry on with the rest.", " Log any PDF that fails and keep going."])
            herr = " Koi pdf fail ho to error log karke aage badho."
        lp = b.loop("$pdfs", "pdf", body, "For each PDF", "String")
        # count the tables actually added (not the files found), and only merge / write when there is at least one
        done = b.s("ooa.list/size", "Count the PDFs that were read", {"list": "$tables"}, {"count": "pdf_count"})
        write = [b.s("ooa.datatable/merge", "Stack all the tables into one", {"tables": "$tables"}, {"table": "combined"}),
                 b.s("ooa.csv/write", "Write the combined CSV", {"table": "$combined", "path": out, "header": True}),
                 b.log(f"Combined ${{pdf_count}} PDFs from {folder}", "Log how many PDFs")]
        steps = [init, lst, lp, done,
                 b.if_("$pdf_count > 0", write, "If any PDF was read",
                       [b.log(f"No PDF tables could be read from {folder}, nothing written", "Log that there was nothing", "warning")])]
        tg = rng.choice([" with a Source File column (first column) holding the file name",
                         ", adding a Source File column at the front"]) if tag else ""
        htg = " (pehle column Source File me file ka naam)" if tag else ""
        where, hwhere = rng.choice([(f" (the CSV goes outside the {folder} folder)", f" ({folder} folder ke bahar)"),
                                    (f" saved in a different folder, not in {folder}", f", {folder} me nahi, kisi aur folder me"),
                                    (" in another folder", " dusre folder me")])
        none = rng.choice([" If no table could be read, just log a warning.", " If nothing was read, write nothing and log a warning."])
        core = pick(rng, [f"for each PDF in the {folder} folder, pull out the table{tg}, stack them all into one new combined CSV{where}; log how many PDFs were done.{err}{none}",
                          f"go through the pdf files in {folder}, extract the table from each one{tg} and write all the rows to a single new CSV{where}, then log how many PDFs were read.{err}{none}",
                          f"combine the tables from every PDF in {folder} into one fresh csv file{where}{tg}. At the end log how many PDFs went in.{err}{none}"])
        hing = [f"{folder} folder ki har pdf ka table nikalo{htg} aur sab ko ek nayi csv me likho{hwhere}, end me kitni pdf padhi gayi log karo.{herr}"
                f" Koi table na mile to kuch mat likho, bas warning log karo."]
        return sty(core, rng, hing), b.flow(f"Combine PDF tables from {folder}", steps)
    steps, src = read_src(b, rng, d, "pdf", "table")
    hs = hsrc(b, src)
    cur, says, hsays = "$table", [], []
    if rng.random() < 0.4:
        steps.append(b.s("ooa.datatable/remove_empty_rows", "Drop the blank rows", {"table": cur}, {"table": "no_blanks"}))
        cur = "$no_blanks"
        says.append(rng.choice(["drop empty rows", "remove the blank lines"]))
        hsays.append("khaali rows hatao")
    cnt = None
    if rng.random() < 0.6:
        flt, cond = filt(b, rng, d, cur, "filtered", "kept")
        steps.append(flt)
        cur, cnt = "$filtered", "kept"
        says.append(rng.choice([f"keep only rows where {cond}", f"only the {d['things']} where {cond}"]))
        hsays.append(f"sirf woh rows rakho jinka {hcond(rng, flt)}")
    if rng.random() < 0.45:
        name, val = rng.choice(INSERTS[:5])
        steps.append(b.s("ooa.datatable/insert_column", f"Add a {name} column", {"table": cur, "name": name, "default_value": val}, {"table": "with_col"}))
        cur = "$with_col"
        says.append(rng.choice([f"add a column {name} set to {val} on every row", f"insert a {name} column filled with {val}"]))
        hsays.append(f"{name} naam ka column jodo, har row me {val}")
    if not cnt:
        steps.append(b.s("ooa.datatable/row_count", "Count the rows", {"table": cur}, {"count": "rows"}))
        cnt = "rows"
    ws, _, tail = write_out(b, rng, cur, d, sheets=FILTER_SHEETS if cnt == "kept" else PLAIN_SHEETS)
    steps += ws
    steps.append(b.log(f"Saved ${{{cnt}}} rows from the PDF", "Log the row count"))
    says.append(tail)
    hsays.append(b.htail)
    core = pick(rng, [f"extract {src}, " + ", ".join(says) + ", and log the row count",
                      f"pull the {d['things']} out of {src}, " + ", then ".join(says) + "; log how many rows",
                      f"load {src} as a data table, " + "; ".join(says) + ". Log the number of rows saved"])
    hing = [f"{hs} nikalo, " + ", ".join(hsays) + ", aur row count log karo"]
    return sty(core, rng, hing), b.flow(f"{d['things'].capitalize()} PDF table", steps)


def f_group_summary(B, rng):
    """any reader -> (filter) -> aggregate(group_by, summaries) -> sort -> write -> log groups -> (email)."""
    b = B()
    d = dom(rng)
    kind = rng.choice(["xlsx", "csv", "pdf"])
    steps, src = read_src(b, rng, d, kind, "table")
    cur, pre, hpre = "$table", "", ""
    grps = list(d["grp"])
    if rng.random() < 0.4:
        flt, cond = filt(b, rng, d, cur, "filtered", mode=rng.choice(["cat", "ne", "num"]))
        steps.append(flt)
        cur = "$filtered"
        pre = rng.choice([f"take only the rows where {cond}, then ", f"keep just the rows where {cond}; then "])
        hpre = f"sirf woh rows lo jinka {hcond(rng, flt)}, phir "
        if flt["args"]["operator"] == "eq":      # one value kept: grouping by that same column gives one group
            grps = [x for x in grps if x != flt["args"]["column"]]
    g = rng.choice(grps)
    fn, fw = rng.choice([("sum", "total"), ("sum", "total"), ("avg", "average"), ("max", "highest")])
    if d["num"] == "Total":          # no "total Total": the summary column gets its own name, said in the request
        sname = {"sum": "Sales Total", "avg": "Average Sale", "max": "Max Sale"}[fn]
        meas = rng.choice([f"{fw} of the Total column (as {sname})", f"{fw} Total, in a column called {sname}"])
        hmeas = f"Total column ka {fw} ({sname} naam ke column me)"
    else:
        sname = f"{fw.capitalize()} {d['num']}"
        meas = f"{fw} {d['num']}"
        hmeas = f"{d['num']} ka {fw}"
    summ = {sname: f"{fn}:{d['num']}"}
    cnt = rng.random() < 0.6
    if cnt:
        summ["Count"] = "count"
    steps.append(b.s("ooa.datatable/aggregate", f"Group by {g}", {"table": cur, "group_by": [g], "summaries": summ},
                     {"table": "summary", "count": "groups"}))
    cur, srt = "$summary", ""
    if rng.random() < 0.6:
        steps.append(b.s("ooa.datatable/sort", f"Sort by {sname}, largest first", {"table": cur, "column": sname, "descending": True}, {"table": "ranked"}))
        cur = "$ranked"
        srt = rng.choice([f", sorted by {sname} highest first", f", sorted on {sname} from high to low"])
    mailing = rng.random() < 0.45
    ws, attach, tail = write_out(b, rng, cur, d, rng.choice(["csv", "xlsx", "xlsx", "file_csv"]), "summary", bind=mailing,
                                 sheets=SUMMARY_SHEETS + [f"By {g}"])
    htail = b.htail
    steps += ws
    steps.append(b.log(f"{d['things'].capitalize()} summary: ${{groups}} {g} groups", "Log the number of groups"))
    mail = hmail = ""
    if mailing:
        st, who, _, rs = emailer(b, rng, d, attach, f"{d['things'].capitalize()} by {g}")
        steps.append(st)
        mail = rng.choice([f", then email it to {who}{rs}", f" and send the file to {who}{rs}"])
        hrs = f" (fail ho to {st['retry']['max']} baar retry karo)" if rs else ""
        hmail = f", phir file {who} ko mail karo{hrs}"
    hsrt = f", {sname} ke hisaab se sabse zyada pehle" if srt else ""
    cw = rng.choice([" and the number of rows", " plus a count"]) if cnt else ""
    core = pick(rng, [f"read {src}, {pre}group by {g} with the {meas} per {g}{cw}{srt}; {tail}, log how many groups{mail}",
                      f"make a summary of {src}: {pre}one row per {g} showing {sname}{cw}{srt}. {tail[0].upper() + tail[1:]} and log the number of groups{mail}",
                      f"from {src} {pre}work out the {meas} for each {g}{cw}{srt}, {tail}, log the group count{mail}"])
    hcw = " aur har group ki rows ki ginti" if cnt else ""
    hing = [f"{hsrc(b, src)} padho, {hpre}har {g} ke liye {hmeas} nikalo{hcw}{hsrt}, {htail} aur groups ki ginti log karo{hmail}"]
    return sty(core, rng, hing, [sname, f"By {g}"]), b.flow(f"{d['things'].capitalize()} by {g}", steps)


def f_total_threshold(B, rng):
    """reader -> (filter) -> sum_column -> if total vs limit -> email / log (else branch)."""
    b = B()
    d = dom(rng, need_total=True)
    kind = rng.choice(["xlsx", "csv", "csv", "pdf"])
    steps, src = read_src(b, rng, d, kind, "table")
    cur, pre, hpre = "$table", "", ""
    if rng.random() < 0.55:
        flt, cond = filt(b, rng, d, cur, "filtered", mode=rng.choice(["cat", "ne", "contains"]))
        steps.append(flt)
        cur = "$filtered"
        pre = rng.choice([f"only the rows where {cond}, ", f"for the {d['things']} where {cond} "])
        hpre = f"jin rows me {hcond(rng, flt)} unka "
    steps.append(b.s("ooa.datatable/sum_column", f"Add up {d['num']}", {"table": cur, "column": d["num"]}, {"total": "total"}))
    lim = rng.choice(d["tots"])
    w, _, sym = rng.choice([x for x in NUM_OPS if x[2] in (">", ">=")])
    who, var, desc = dperson(rng, d)
    b.inp(var, desc)
    if d["num"] == "Total":          # no "total Total"
        body = f"{d['things'].capitalize()} total is ${{total}}, the limit is {lim}."
        colw, sumw, hsum = "the Total column", "the sum of the Total column", "Total column ka sum"
    else:
        body = f"The total {d['num']} is ${{total}}, the limit is {lim}."
        colw, sumw, hsum = f"the {d['num']} column", f"total of {d['num']}", f"{d['num']} ka total"
    alert = b.s("ooa.email/send", f"Alert {who}", {"to": "$" + var, "subject": f"{d['things'].capitalize()} {d['num']} over limit",
                                                  "body": body})
    if rng.random() < 0.5:
        cond_obj = f"$total {sym} {lim}"
    else:
        cond_obj = {"condition": "ooa.number/compare", "args": {"value": "$total", "operator": "greater" if sym == ">" else "greater_or_equal",
                                                                 "other": lim}}
    els = rng.random() < 0.6
    node = b.if_(cond_obj, [alert, b.log("Total ${total} is over the limit, alert sent", "Log the alert", "warning")],
                 f"If the total is {w} {lim}", [b.log("Total ${total} is within the limit", "Log the total")] if els else None)
    steps.append(node)
    es = rng.choice(["; otherwise just log the total", ", else write the total to the log"]) if els else ""
    core = pick(rng, [f"read {src}, {pre}add up {colw} and if the sum is {w} {lim} email {who} with the total{es}",
                      f"sum {colw} in {src} ({pre.strip(', ') or 'all rows'}); when it comes to {w} {lim}, send {who} an alert{es}",
                      f"check {src}: {pre}{sumw} - if that's {w} {lim} let {who} know by email{es}"])
    hz = "se zyada" if sym == ">" else "ya usse zyada"
    hes = rng.choice(["; warna sirf total log karo", ", nahi to total log me likho"]) if els else ""
    hing = [f"{hsrc(b, src)} me {hpre}{hsum} nikalo, agar woh {lim} {hz} hai to {who} ko mail karo{hes}"]
    return sty(core, rng, hing), b.flow(f"{d['things'].capitalize()} total check", steps)


def f_join_sources(B, rng):
    """two different readers -> join(key_columns, inner/left) -> (filter on the joined column / insert_column) -> write -> log."""
    b = B()
    lt, lf, rt, rf, key, rcol = rng.choice(JOINS)
    k1, k2 = rng.sample(["xlsx", "csv", "pdf", "csv", "xlsx"], 2)
    if k1 == k2:
        k2 = "csv" if k1 != "csv" else "xlsx"
    d1 = dict(things=lt, file=lf)
    d2 = dict(things=rt, file=rf)
    s1, src1 = read_src(b, rng, d1, k1, "left_table", inp=lf)
    h1 = hsrc(b, src1)
    s2, src2 = read_src(b, rng, d2, k2, "right_table", inp=rf if rf != lf else rf + "_master")
    h2 = hsrc(b, src2)
    jt = rng.choice(["inner", "inner", "left"])
    r = rng.random()
    find_missing = jt == "left" and r < 0.5
    j = b.s("ooa.datatable/join", f"Join on {key}", {"table": "$left_table", "other": "$right_table", "key_columns": [key], "join_type": jt},
            {"table": "joined"} if find_missing else {"table": "joined", "count": "joined_rows"})
    steps = s1 + s2 + [j]
    cur, cnt = "$joined", "joined_rows"
    jw = (pick(rng, [f"match them on {key} (only rows found in both)", f"join the two on {key}, keeping only matches"]) if jt == "inner" else
          pick(rng, [f"join on {key}, keeping every one of the {lt} even with no match", f"left join on {key} so no {lt} row is lost"]))
    hjw = (f"dono ko {key} par match karo (sirf woh rows jo dono me hain)" if jt == "inner" else
           f"{key} par left join karo taaki {lt} ki koi row na chhoote")
    extra = hextra = ""
    if find_missing:
        steps.append(b.s("ooa.datatable/filter", f"Keep rows with no {rcol}", {"table": cur, "column": rcol, "operator": "empty"},
                         {"table": "missing", "count": "missing_count"}))
        cur, cnt = "$missing", "missing_count"
        extra = pick(rng, [f", then keep only the rows where {rcol} is empty (no match)", f"; keep just the ones with a blank {rcol}"])
        hextra = f", phir sirf woh rows rakho jinka {rcol} khaali hai (match nahi mila)"
    elif r < 0.45:
        name, val = rng.choice(INSERTS[5:])
        steps.append(b.s("ooa.datatable/insert_column", f"Add a {name} column", {"table": cur, "name": name, "default_value": val}, {"table": "marked"}))
        cur = "$marked"
        extra = pick(rng, [f", add a column {name} with {val} in every row", f"; insert a {name} column set to {val}"])
        hextra = f", {name} naam ka column jodo jisme har row me {val} ho"
    ws, _, tail = write_out(b, rng, cur, d1, sheets=MISSING_SHEETS if find_missing else JOIN_SHEETS)
    steps += ws
    steps.append(b.log(f"Wrote ${{{cnt}}} rows", "Log the row count"))
    core = pick(rng, [f"read {src1} and {src2}, {jw}{extra}, {tail} and log the number of rows",
                      f"combine {src1} with {src2}: {jw}{extra}. Then {tail}; log how many rows",
                      f"take {src1} and {src2} - {jw}{extra}, {tail}, log the row count"])
    hing = [f"{h1} aur {h2} lo, {hjw}{hextra}, phir {b.htail} aur kitni rows hui log karo"]
    return sty(core, rng, hing), b.flow(f"Join {lt} with {rt}", steps)


def f_filter_email_if_any(B, rng):
    """(wait_for_file) -> reader -> filter -> if is_empty / count > 0 -> write + email attachment, else log / email."""
    b = B()
    d = dom(rng)
    kind = rng.choice(["xlsx", "csv", "pdf"])
    steps = []
    waited = hwait = ""
    if rng.random() < 0.3:
        secs = rng.choice([60, 120, 300, 600, 900])
        mins = secs // 60
        steps, src = read_src(b, rng, d, kind, "table")
        p = steps[0]["args"]["path"]
        steps.insert(0, b.s("ooa.file/wait_for_file", "Wait for the file to arrive", {"path": p, "timeout_seconds": secs}))
        waited = rng.choice([f"wait up to {mins} minute{'s' if mins > 1 else ''} for the file to show up, then ",
                             f"first wait (max {mins} min) until the file is there, then "])
        hwait = f"pehle file aane ka {mins} minute tak wait karo, phir "
    else:
        steps, src = read_src(b, rng, d, kind, "table")
    flt, cond = filt(b, rng, d, "$table", "matches", "match_count")
    steps.append(flt)
    wk = rng.choice(["csv", "csv", "xlsx", "file_csv"])
    ws, attach, tail = write_out(b, rng, "$matches", d, wk, "matches", bind=True, sheets=FILTER_SHEETS)
    htail = b.htail
    subj = subject_of(d, flt)
    mail, who, var, rs = emailer(b, rng, d, attach, subj)
    then = ws + [mail, b.log(f"Sent ${{match_count}} {d['things']} to {who}", "Log what was sent")]
    r = rng.random()
    if r < 0.4:
        else_ = [b.log(f"No {d['things']} where {cond}, nothing sent", "Log that there was nothing")]
        es = rng.choice(["; if there are none, just log it", ", otherwise log that nothing matched"])
        hes = "; koi na mile to bas log kar do"
    elif r < 0.7:
        else_ = [b.s("ooa.email/send", f"Tell {who} there are none", {"to": "$" + var, "subject": f"No matching {d['things']} today",
                                                                     "body": f"Nothing matched today ({subj})."})]
        es = rng.choice([f"; if there are none, send {who} a short 'nothing today' email", f", else email {who} that there were none"])
        hes = f"; koi na mile to {who} ko chhota sa 'aaj kuch nahi' mail bhejo"
    else:
        else_, es, hes = None, "", ""
    if else_ and rng.random() < 0.35:
        node = b.if_({"condition": "ooa.datatable/is_empty", "args": {"table": "$matches"}}, else_, "If nothing matched", then)
    else:
        node = b.if_("$match_count > 0", then, "If there are any rows", else_)
    steps.append(node)
    core = pick(rng, [f"{waited}read {src}, keep only the {d['things']} where {cond}, and only if there are any rows {tail} and email it to {who} as an attachment{rs}{es}",
                      f"{waited}from {src} pick the rows where {cond}; if at least one row matches, {tail} and send that file to {who}{rs}{es}",
                      f"{waited}filter {src} down to the rows where {cond}. When the result isn't empty, {tail} and mail it to {who}{rs}{es}",
                      f"{waited}check {src} for {d['things']} where {cond} - if any, {tail} and attach it in an email to {who}{rs}{es}"])
    hrs = ""
    if rs:
        hrs = f" (fail ho to {mail['retry']['max']} baar retry karo)"
    hing = [f"{hwait}{hsrc(b, src)} me woh {d['things']} dhundo jinka {hcond(rng, flt)}; agar koi mile to {htail} aur "
            f"{who} ko attachment ke saath mail karo{hrs}{hes}"]
    return sty(core, rng, hing), b.flow(subj[:80], steps)


def f_mixed_folder_combine(B, rng):
    """list a folder -> for each file pick the reader by extension (xlsx / csv / pdf) -> tag -> append to one CSV."""
    b = B()
    d = dom(rng)
    folder = rng.choice(MIX_FOLDERS)
    sheet = rng.choice(SHEETS)
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    out = b.inp("combined_csv", f"The new combined CSV file (outside the {folder} folder).", ext="csv")
    b.local("tables", "List")
    init = b.s("core/set", "Start an empty list of tables", {"variable": "tables", "value": []})
    lst = b.s("ooa.file/list", f"List the files in {folder}", {"folder": fv}, {"files": "files"})
    tag = rng.random() < 0.5

    def tagged(var):
        if not tag:
            return [b.s("ooa.list/add_item", "Keep this table", {"list": "$tables", "item": "$" + var}, {"list": "tables"})]
        return [b.s("ooa.file/get_name", "Get the file name", {"path": "$file"}, {"name": var + "_name"}),
                b.s("ooa.datatable/insert_column", "Add the file name as the first column",
                    {"table": "$" + var, "name": "Source File", "default_value": "$" + var + "_name", "position": 0}, {"table": var + "_tagged"}),
                b.s("ooa.list/add_item", "Keep this table", {"list": "$tables", "item": "$" + var + "_tagged"}, {"list": "tables"})]
    xl = [b.s("ooa.excel/open", "Open the workbook", {"path": "$file", "read_only": True}),
          b.s("ooa.excel/get_all_cells", f"Read the {sheet} sheet", {"sheet": sheet, "header": True}, {"table": "xl_table"}),
          b.s("ooa.excel/close", "Close the workbook", {"save": False})] + tagged("xl_table")
    cs = [b.s("ooa.csv/read", "Read the CSV", {"path": "$file"}, {"table": "csv_table"})] + tagged("csv_table")
    pdf = [b.s("ooa.pdf/extract_tables", "Pull the table out of the PDF", {"path": "$file"}, {"table": "pdf_table"})] + tagged("pdf_table")
    skip = [b.log("Skipped ${file}: not a table file", "Log the skipped file", "warning")]
    use_pdf = rng.random() < 0.7
    inner_else = [b.if_({"condition": "ooa.file/has_extension", "args": {"path": "$file", "extensions": "pdf"}}, pdf, "If it is a PDF", skip)]         if use_pdf else skip
    node = b.if_({"condition": "ooa.file/has_extension", "args": {"path": "$file", "extensions": "xlsx, xlsm, xls"}}, xl, "If it is an Excel file",
                 [b.if_({"condition": "ooa.file/has_extension", "args": {"path": "$file", "extensions": "csv"}}, cs, "If it is a CSV", inner_else)])
    body = [node]
    if rng.random() < 0.35:
        body = [b.try_(body, [b.log("Could not read ${file}: ${error_message}", "Log the error", "error")], "Try this file")]
        err = rng.choice([" If a file can't be read, log it and carry on.", " Log any file that fails and keep going."])
        herr = " Koi file na padhi jaye to log karke aage badho."
    else:
        err = herr = ""
    steps = [init, lst, b.loop("$files", "file", body, "For each file", "String"),
             b.s("ooa.datatable/merge", "Stack all the tables into one", {"tables": "$tables"}, {"table": "combined"}),
             b.s("ooa.csv/write", "Write the combined CSV", {"table": "$combined", "path": out, "header": True})]
    if rng.random() < 0.5:
        steps += [b.s("ooa.datatable/row_count", "Count the combined rows", {"table": "$combined"}, {"count": "total_rows"}),
                  b.log("Combined file has ${total_rows} rows", "Log the total")]
        fin = rng.choice([" At the end log how many rows the combined CSV has.", " Finally log the total row count."])
        hfin = " End me combined csv ki total rows log karo."
    else:
        fin = hfin = ""
    where, hwhere = rng.choice([(f" (put the combined CSV outside {folder})", f" ({folder} ke bahar)"),
                                (" saved in a different folder", " dusre folder me"),
                                (f", kept outside the {folder} folder", f", {folder} folder ke bahar")])
    kinds = "Excel, CSV and PDF" if use_pdf else "Excel and CSV"
    pdfw = (rng.choice([", PDFs with table extraction", ", a PDF by extracting its table"]) if use_pdf else "")
    tg = rng.choice([" with a Source File column (first column) holding the name of the file each row came from",
                     ", tagging each row with a Source File column at the front"]) if tag else ""
    htg = ", har row ke aage Source File column me file ka naam" if tag else ""
    other = rng.choice(["log and skip anything else", "skip other file types with a warning in the log"])
    core = pick(rng, [f"the {folder} folder has a mix of {kinds} files. For each file use the right reader - Excel workbooks (xlsx, xlsm, xls) through Excel (sheet {sheet}), csv as CSV{pdfw} - and write all the rows to one new combined CSV{where}{tg}; {other}.{err}{fin}",
                      f"merge every {kinds} file in {folder} into a single new csv{where}{tg}: read Excel workbooks (xlsx / xlsm / xls) from the {sheet} sheet, CSVs directly{pdfw}; {other}.{err}{fin}",
                      f"go through {folder}; depending on the file type (excel sheet {sheet} / csv{' / pdf table' if use_pdf else ''}) read the rows and put them all in one fresh CSV{where}{tg}. {other.capitalize()}.{err}{fin}"])
    hing = [f"{folder} folder ki saari excel, csv{' aur pdf' if use_pdf else ''} files ka data ek nayi csv me jodo{hwhere}{htg}, excel ki {sheet} sheet padhna, baaki files skip karke log karo.{herr}{hfin}"]
    return sty(core, rng, hing), b.flow(f"Combine table files in {folder}", steps)


TARGET_BOOKS = [  # an EXISTING workbook a cleaned table is added to: (how the request names it, input variable)
    ("the monthly report workbook", "monthly_report"), ("the master tracker xlsx", "master_tracker"),
    ("the existing dashboard.xlsx", "dashboard"), ("our review workbook (already there)", "review_book"),
    ("the team's shared Excel file", "team_book"), ("the reconciliation workbook", "recon_book")]


def f_csv_dedupe_to_sheet(B, rng):
    """csv/read -> (remove_empty_rows) -> remove_duplicates(named column) -> sort -> excel/open an EXISTING workbook ->
    add_sheet(named) -> write_table -> save + close (or close save=true) -> (row_count + log)."""
    b = B()
    d = dom(rng)
    p = b.inp(d["file"] + "_csv", f"The {d['things']} CSV file.", ext="csv")
    steps = [b.s("ooa.csv/read", f"Read the {d['things']} CSV", {"path": p, "header": True}, {"table": "table"})]
    src = pick(rng, [f"the {d['things']} CSV", f"{d['file']}.csv", f"the {d['things']} csv export"])
    cur, says, hsays = "$table", [], []
    if rng.random() < 0.3:
        steps.append(b.s("ooa.datatable/remove_empty_rows", "Drop the blank rows", {"table": cur}, {"table": "no_blanks"}))
        cur = "$no_blanks"
        says.append(rng.choice(["drop the blank rows", "remove empty lines"]))
        hsays.append("khaali rows hatao")
    col = d["key"] if rng.random() < 0.7 else rng.choice([d["text"], d["key"]])
    steps.append(b.s("ooa.datatable/remove_duplicates", f"Remove duplicates on {col}", {"table": cur, "columns": [col]}, {"table": "unique"}))
    cur = "$unique"
    says.append(pick(rng, [f"remove duplicate rows by {col}", f"dedupe on {col}", f"keep one row per {col} (drop the duplicates)"]))
    hsays.append(f"{col} ke hisaab se duplicate rows hatao")
    scol = rng.choice([d["date"], d["num"], d["key"], d["cat"]])
    desc = rng.random() < 0.5
    steps.append(b.s("ooa.datatable/sort", f"Sort by {scol}", {"table": cur, "column": scol, "descending": desc}, {"table": "sorted"}))
    cur = "$sorted"
    says.append(sort_phrase(rng, d, scol, desc))
    hsays.append(hsort_phrase(d, scol, desc))
    bookw, bvar = rng.choice(TARGET_BOOKS)
    bk = b.inp(bvar + "_workbook", "The existing Excel workbook to add the sheet to.", ext="xlsx")
    sh = rng.choice(DEDUPE_SHEETS + [f"Unique {d['things'].title()}"])
    repl = rng.random() < 0.35
    steps.append(b.s("ooa.excel/open", f"Open {bookw}", {"path": bk}))
    steps.append(b.s("ooa.excel/add_sheet", f"Add the {sh} sheet", {"name": sh, "replace": repl}))
    steps.append(b.s("ooa.excel/write_table", f"Write the rows to {sh}", {"table": cur, "sheet": sh, "include_header": True}))
    if rng.random() < 0.5:
        steps += [b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
    else:
        steps.append(b.s("ooa.excel/close", "Save and close the workbook", {"save": True}))
    fin = hfin = ""
    if rng.random() < 0.5:
        steps += [b.s("ooa.datatable/row_count", "Count the rows written", {"table": cur}, {"count": "rows"}),
                  b.log(f"Wrote ${{rows}} unique {d['things']} to {sh}", "Log the row count")]
        fin = rng.choice([", then log how many rows went in", ". Log the row count at the end"])
        hfin = ", aur kitni rows gayi log karo"
    rw = rng.choice([f" (replace {sh} if it already exists)", f", overwriting an old {sh} sheet"]) if repl else ""
    put = pick(rng, [f"add a new sheet called {sh} to {bookw}{rw} and write the result there, save and close it",
                     f"open {bookw}, add a sheet named {sh}{rw}, paste the cleaned rows into it and save",
                     f"put the result on a new {sh} tab in {bookw}{rw} (save the workbook and close it)"])
    core = pick(rng, [f"read {src}, " + ", ".join(says) + f", then {put}{fin}",
                      f"take {src}: " + "; ".join(says) + f"; {put}{fin}",
                      f"clean {src} - " + ", ".join(says) + f" - and {put}{fin}"])
    hrw = f" (agar {sh} pehle se hai to use replace kar do)" if repl else ""
    hing = [f"{src} padho, " + ", ".join(hsays) + f", phir {bookw} kholo aur usme {sh} naam ki nayi sheet{hrw} banake result "
            f"likho, save karke band karo{hfin}"]
    return sty(core, rng, hing, DEDUPE_WORDS + [sh]), b.flow(f"Dedupe {d['things']} into {sh}", steps)


COMBINE_TAGS = [  # (column added from the file name, folders that hold one workbook per such unit, unit word)
    ("Branch", ["Branch Reports", "Branch Files", "Branches"], "branch"),
    ("Region", ["Regional Reports", "Regions", "Zone Files"], "region"),
    ("Store", ["Store Sales", "Stores", "Outlet Reports"], "store"),
    ("Site", ["Site Reports", "Plant Files"], "site"),
    ("Office", ["Office Returns", "Office Files"], "office"),
]


def f_excel_folder_combine(B, rng):
    """file/list *.xlsx -> loop: excel/open, get_all_cells(sheet), close, file/get_name, insert_column(<Tag> = name
    without extension), list/add_item -> datatable/merge -> create_workbook + write_table + save + close -> (log)."""
    b = B()
    d = dom(rng)
    tagc, folders, unit = rng.choice(COMBINE_TAGS)
    folder = rng.choice(folders)
    sheet = rng.choice(SHEETS)
    osh = rng.choice(COMBINE_SHEETS)
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder (one workbook per {unit}).")
    out = b.inp("combined_workbook", f"The new combined workbook (outside the {folder} folder).", ext="xlsx")
    b.local("tables", "List")
    init = b.s("core/set", "Start an empty list of tables", {"variable": "tables", "value": []})
    r = rng.random()                  # < 0.65: the file count is logged, so bind it
    lst = b.s("ooa.file/list", f"List the Excel files in {folder}", {"folder": fv, "pattern": "*.xlsx"},
              {"files": "workbooks", "count": "book_count"} if r < 0.65 else {"files": "workbooks"})
    pos = rng.random() < 0.5
    ins = {"table": "$sheet_table", "name": tagc, "default_value": "$book_name"}
    if pos:
        ins["position"] = 0
    body = [b.s("ooa.excel/open", "Open this workbook", {"path": "$book", "read_only": True}),
            b.s("ooa.excel/get_all_cells", f"Read the {sheet} sheet", {"sheet": sheet, "header": True}, {"table": "sheet_table"}),
            b.s("ooa.excel/close", "Close it", {"save": False}),
            b.s("ooa.file/get_name", f"Get the {unit} name from the file name", {"path": "$book"},
                {"name_without_extension": "book_name"}),
            b.s("ooa.datatable/insert_column", f"Add the {tagc} column", ins, {"table": "tagged"}),
            b.s("ooa.list/add_item", "Keep this table", {"list": "$tables", "item": "$tagged"}, {"list": "tables"})]
    err = herr = ""
    if rng.random() < 0.35:
        body = [b.try_(body, [b.log("Could not read ${book}: ${error_message}", "Log the error", "error")], "Try this workbook")]
        err = rng.choice([" If a workbook can't be read, log it and carry on.", " Log any file that fails and keep going."])
        herr = " Koi file na khule to log karke aage badho."
    steps = [init, lst, b.loop("$workbooks", "book", body, "For each workbook", "String"),
             b.s("ooa.datatable/merge", "Stack all the tables into one", {"tables": "$tables"}, {"table": "combined"})]
    # a NEW workbook is always create_workbook(overwrite): excel/open create=true only creates a missing file and would
    # reopen last run's workbook, leaving its old rows under the new ones
    steps.append(b.s("ooa.excel/create_workbook", "Create the combined workbook", {"path": out, "sheet": osh, "overwrite": True}))
    steps.append(b.s("ooa.excel/write_table", f"Write everything to {osh}", {"table": "$combined", "sheet": osh, "include_header": True}))
    if rng.random() < 0.5:
        steps += [b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
    else:
        steps.append(b.s("ooa.excel/close", "Save and close the workbook", {"save": True}))
    fin = hfin = ""
    if r < 0.35:
        steps += [b.s("ooa.datatable/row_count", "Count the combined rows", {"table": "$combined"}, {"count": "total_rows"}),
                  b.log(f"Combined ${{book_count}} workbooks from {folder}, ${{total_rows}} rows", "Log the totals")]
        fin = rng.choice([" Log how many files and rows there were.", " At the end log the file count and the total rows."])
        hfin = " End me files aur rows ki ginti log karo."
    elif r < 0.65:
        steps.append(b.log(f"Combined ${{book_count}} workbooks from {folder}", "Log the file count"))
        fin = rng.choice([" Log how many workbooks were combined.", " Then log the number of files."])
        hfin = " Kitni files jodi log karo."
    where, hwhere = rng.choice([(f" (save it outside {folder})", f" ({folder} ke bahar save karo)"),
                                (" in a different folder", " dusre folder me"),
                                (f", not inside the {folder} folder", f", {folder} folder ke andar nahi")])
    rep = rng.random() < 0.4
    rw = rng.choice([" (replace the file if it is already there from a last run)", ", overwriting any old copy"]) if rep else ""
    hrw = " (purani file ho to overwrite kar do)" if rep else ""
    fp = (rng.choice([f" as the first column", " at the front"]) if pos else "")
    hfp = " (pehle column me)" if pos else ""
    art = "an" if tagc[0] in "AEIOU" else "a"
    tagw = pick(rng, [f"add {art} {tagc} column{fp} holding the file name (without the .xlsx)",
                      f"tag every row with {art} {tagc} column{fp} = the workbook's name minus the extension",
                      f"put the {unit} name (the file name without extension) in a new {tagc} column{fp}"])
    core = pick(rng, [f"the {folder} folder has one Excel file per {unit}. Read the {sheet} sheet of each xlsx, {tagw}, stack them all and save the result in a new workbook on a sheet called {osh}{where}{rw}.{err}{fin}",
                      f"combine all the xlsx workbooks in {folder}: from each one take sheet {sheet}, {tagw}; merge everything into one table and write it to a new Excel file (sheet {osh}){where}{rw}.{err}{fin}",
                      f"for every Excel file in {folder} read the {sheet} sheet and {tagw}, then put all the rows together in a fresh workbook, sheet {osh}{where}{rw}.{err}{fin}"])
    hing = [f"{folder} folder ki har excel file ki {sheet} sheet padho, har row me file ka naam (bina .xlsx ke) {tagc} column{hfp} me "
            f"daalo, sab ko jod ke nayi workbook ki {osh} sheet me likho{hwhere}{hrw}.{herr}{hfin}"]
    return sty(core, rng, hing, [tagc, osh, sheet, folder]), b.flow(f"Combine {unit} workbooks from {folder}", steps)


FAMILIES = {
    "excel_sheet_filter": (f_excel_sheet_filter, 1.3),
    "csv_dedupe_sort": (f_csv_dedupe_sort, 1.0),
    "pdf_tables": (f_pdf_tables, 1.0),
    "group_summary": (f_group_summary, 1.1),
    "total_threshold": (f_total_threshold, 0.9),
    "join_sources": (f_join_sources, 1.0),
    "filter_email_if_any": (f_filter_email_if_any, 1.3),
    "mixed_folder_combine": (f_mixed_folder_combine, 0.7),
    "csv_dedupe_to_sheet": (f_csv_dedupe_to_sheet, 1.05),
    "excel_folder_combine": (f_excel_folder_combine, 1.05),
}
