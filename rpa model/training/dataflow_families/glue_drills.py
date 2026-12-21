"""Glue drills: short two-part requests whose join NEEDS one glue step, the steps the 2d model most often left out
when it put two parts together (most missed actions of the composed test: list/add_item, list/size,
datatable/from_records, datatable/to_records, file/get_name, excel/close).

Each family is "part A + part B" and the glue sits between them, wired into the data flow so that leaving it out
breaks the flow (a test drops the glue step and StrictCheck must then fail, except for excel/close, which is checked
by order: the close with save comes after the last edit and before the file is used):
  - records_loop:    a table (CSV / Excel sheet / database query, maybe filtered / sorted / deduped) -> to_records ->
                     list loop over the rows doing something with each row's fields (email, folder, note file, log,
                     copy a template);
  - collect_count:   a loop that acts on some rows / files (a condition or a try decides which) -> list/add_item for
                     each one acted on -> list/size -> the count is logged / emailed / written / tested;
  - records_table:   a loop that makes one record per file / row (name + a value the loop step produced) ->
                     list/add_item -> datatable/from_records -> CSV (csv/write or datatable/write_to_file) or Excel;
  - name_into:       files moved / copied into a folder keeping their names, or into a folder named after each file
                     -> file/get_name gives name / name_without_extension for the target path;
  - excel_edit:      open a workbook, edit it (cells, formula, new sheet, a table written in, sort, bold, autofit),
                     excel/close with save (or save + close), then use the saved file (email it / copy it).
The wording varies the apps, nouns, variable and column names, register (casual / formal / Hinglish via style()), and
which part the request says first ("..., then ..." / "... - but first ...")."""
import re

from gen_targeted import pick, style, snake
from dataflow_families import format_phrases as FP   # OOA_DISJOINT_FORMATS (off: not read)

# ------------------------------------------------------------------------------------------------------------ slots

DOMAINS = [
    dict(things="customers", one="customer", files=["Customers", "Client List", "CRM Export", "Accounts"],
         key="Customer ID", name="Customer Name", email=["Email", "Contact Email", "Email Address"],
         nums=[("Balance", [500, 1000, 5000]), ("Credit Limit", [10000, 25000]), ("Orders", [5, 10, 50])],
         status="Status", stats=["Active", "Inactive", "On Hold", "VIP", "New"],
         to=["the sales team", "the account manager", "my manager", "Priya"]),
    dict(things="employees", one="employee", files=["Employees", "Staff List", "HR Master", "Headcount"],
         key="Employee ID", name="Name", email=["Email", "Work Email"],
         nums=[("Leave Balance", [5, 10, 20]), ("Overtime Hours", [10, 20, 40]), ("Salary", [50000, 100000])],
         status="Department", stats=["Sales", "HR", "Finance", "IT", "Operations"],
         to=["the HR team", "the payroll team", "my manager", "Rahul"]),
    dict(things="vendors", one="vendor", files=["Vendors", "Supplier Master", "Vendor List"],
         key="Vendor Code", name="Vendor Name", email=["Email", "Vendor Email", "Contact Email"],
         nums=[("Open Amount", [1000, 5000, 20000]), ("Late Deliveries", [3, 5, 10])],
         status="Approval", stats=["Approved", "Pending", "Blocked", "Under Review"],
         to=["procurement", "the finance team", "the purchase manager"]),
    dict(things="students", one="student", files=["Students", "Class Register", "Results", "Fee Register"],
         key="Roll No", name="Student Name", email=["Parent Email", "Email", "Guardian Email"],
         nums=[("Score", [35, 40, 75]), ("Attendance", [60, 75, 80]), ("Fees Due", [500, 1000])],
         status="Result", stats=["Pass", "Fail", "Absent"],
         to=["the class teacher", "the principal", "the exam cell"]),
    dict(things="invoices", one="invoice", files=["Invoices", "Open Invoices", "AR Ledger", "Billing"],
         key="Invoice No", name="Customer", email=["Customer Email", "Billing Email", "Email"],
         nums=[("Amount", [1000, 5000, 25000]), ("Balance", [100, 1000, 5000]), ("Days Overdue", [15, 30, 60])],
         status="Status", stats=["Unpaid", "Overdue", "Disputed", "Paid"],
         to=["the accounts team", "the finance team", "the auditors", "my boss"]),
    dict(things="tickets", one="ticket", files=["Tickets", "Helpdesk Export", "Support Queue"],
         key="Ticket ID", name="Requester", email=["Requester Email", "Email"],
         nums=[("Age Days", [3, 7, 14, 30]), ("Reopen Count", [2, 3])],
         status="Priority", stats=["High", "Medium", "Low", "Critical"],
         to=["the IT helpdesk", "the support lead", "John"]),
    dict(things="members", one="member", files=["Members", "Membership", "Member List"],
         key="Member ID", name="Member Name", email=["Email", "Email Address"],
         nums=[("Points", [100, 500, 1000]), ("Dues", [50, 100, 250])],
         status="Tier", stats=["Gold", "Silver", "Lapsed", "Suspended"],
         to=["the membership desk", "the club secretary", "Priya"]),
    dict(things="leads", one="lead", files=["Leads", "Webinar Signups", "Prospects"],
         key="Lead ID", name="Company", email=["Email", "Contact Email"],
         nums=[("Score", [50, 70, 90]), ("Employees", [50, 200, 1000])],
         status="Stage", stats=["New", "Qualified", "Contacted", "Lost"],
         to=["the sales team", "the marketing lead", "Rahul"]),
    dict(things="suppliers", one="supplier", files=["Suppliers", "Approved Suppliers", "Supplier Ratings"],
         key="Supplier Code", name="Supplier Name", email=["Contact Email", "Email"],
         nums=[("Rating", [2, 3, 4]), ("Lead Time", [7, 14, 30])],
         status="Category", stats=["Packaging", "Raw Material", "Logistics", "Services"],
         to=["procurement", "the operations lead", "my manager"]),
]
DESC = {"my manager": "Email address of your manager.", "my boss": "Your boss's email address.",
        "Priya": "Priya's email address.", "Rahul": "Rahul's email address.", "John": "John's email address."}
OPS = [(">", ["over", "more than", "above", "greater than"]), (">=", ["at least"]), ("<", ["below", "under", "less than"])]
HOP = {">": "se zyada", ">=": "ya usse zyada", "<": "se kam"}
FOLDERS = ["Reports", "Archive", "Processed", "Backup", "Shared", "Outbox", "Month End", "Done", "Sorted", "Filed",
           "Customer Files", "Review", "To Send", "Audit", "Old Files", "Handled"]
SRC_FOLDERS = ["Downloads", "Incoming", "Scans", "Inbox Files", "Exports", "Drop Folder", "Desktop Files", "Uploads",
               "Statements", "Vendor Docs", "New Files", "Received"]
FTYPES = [("pdf", ["PDFs", "PDF files", "pdf files"], "pdf"), ("xlsx", ["Excel files", "xlsx files", "workbooks"], "excel"),
          ("csv", ["CSV files", "csv files", "CSVs"], "csv"), ("docx", ["Word documents", "docx files"], "word"),
          ("txt", ["text files", "txt files"], "txt"), ("jpg", ["photos", "jpg images"], "photo"),
          ("zip", ["zip files", "zips"], "zip"), ("xml", ["XML files", "xml files"], "xml")]
ITEMS = ["row", "rec", "entry", "r", "line"]
PAIR_EN = ["{a}, then {b}", "{a} and then {b}", "{a}. After that, {b}", "first {a}; then {b}", "{a}, and {b}",
           "{a} - once that's done, {b}"]
PAIR_REV = ["{b}, but first {a}", "{b} - before that, {a}", "{b}; to do that, {a} first"]


def cap(t):
    return t[0].upper() + t[1:]


def who(rng, d):
    p = rng.choice(d["to"])
    var = snake(p.replace("the ", "").replace("my ", "")) + "_email"
    return p, var, DESC.get(p, f"{p[0].upper() + p[1:]} email address.")


def hname(p):
    return ("mere " + p[3:]) if p.startswith("my ") else p.replace("the ", "")


def fld(it, col):
    return f"${it}.{col}" if " " not in col else f"${it}['{col}']"


def tpl(it, col):
    return "${" + it + "." + col + "}" if " " not in col else "${" + it + "['" + col + "']}"


def pair(rng, a, b, rev=None):
    """Join part A and part B; sometimes the request names B first (rev: B worded to stand alone)."""
    if rev and rng.random() < 0.35:
        return pick(rng, PAIR_REV).format(a=a, b=rev)
    return pick(rng, PAIR_EN).format(a=a, b=b)


def say(core, rng, hing, lits):
    """style() with the literal names (columns, sheets, values, folders, people, file kinds) kept exactly as the flow
    uses them (no lowercasing or typo inside them)."""
    lits = {str(x) for x in lits if x}
    lits |= {hname(x) for x in lits if x.startswith(("the ", "my "))}
    lits |= {"Excel", "excel", "xlsx", "workbook", "workbooks", "spreadsheet", "CSV", "csv", "PDF", "PDFs", "pdf", "Word",
             "docx", "txt", "text", "photos", "jpg", "zip", "zips", "xml", "XML"}
    lits = sorted(lits, key=len, reverse=True)

    def prot(t):
        for i, x in enumerate(lits):
            t = re.sub(r"(?<![A-Za-z0-9§])" + re.escape(x) + r"(?![A-Za-z0-9])", f"§{i}§", t)
        return t
    r = style(prot(core), rng, [prot(h) for h in hing])
    for i, x in enumerate(lits):
        r = r.replace(f"§{i}§", x)
    return r


def fin(b, rng, name, steps, d=None):
    return b.flow(name, steps)


def tail(b, rng, d, attach=None, p_none=0.45):
    """An optional last step after the two parts: a log line or a note to someone (with the written file attached
    when there is one). Returns (steps, english, hinglish, lits)."""
    x = rng.random()
    if x < p_none:
        return [], "", "", []
    if x < p_none + 0.2:
        return [b.log("Finished", "Log that it is done")], pick(rng, ["; log when it's finished", ", and log a line at the end"]), \
            ", end me log karo", []
    p, var, desc = who(rng, d)
    b.inp(var, desc)
    args = {"to": "$" + var, "subject": "Done", "body": "The job has finished."}
    if attach:
        args.update(subject="File attached", body="Here is the file.", attachments=[attach])
        return [b.s("ooa.email/send", f"Email it to {p}", args)], \
            pick(rng, [f", and email that file to {p}", f"; then send it to {p} as an attachment"]), \
            f", aur woh file {hname(p)} ko mail karo", [p]
    return [b.s("ooa.email/send", f"Tell {p} it is done", args)], \
        pick(rng, [f", and let {p} know by email when it's done", f"; email {p} once finished"]), \
        f", phir {hname(p)} ko done ka mail karo", [p]


# ---------------------------------------------------------------------------------------------------------- readers

class Src:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def read_src(b, rng, d, var, kinds=("csv", "csv", "xlsx", "xlsx", "db")):
    kind = rng.choice(kinds)
    fname = rng.choice(d["files"])
    closers, lits = [], [fname]
    if kind == "csv":
        p = b.inp(snake(fname) + "_csv", f"The {fname} CSV file.", ext="csv")
        steps = [b.s("ooa.csv/read", f"Read the {fname} CSV", {"path": p}, {"table": var})]
        said = pick(rng, [f"{fname}.csv", f"the {fname} CSV", f"the {fname} csv file", f"our {fname} CSV export"])
        short = f"{fname}.csv"
    elif kind == "xlsx":
        p = b.inp(snake(fname) + "_workbook", f"The {fname} Excel workbook.", ext="xlsx")
        sheet = rng.choice([None, None, "Sheet1", "Data", "Master", d["things"].capitalize()])
        steps = [b.s("ooa.excel/open", f"Open the {fname} workbook", {"path": p, "read_only": True}),
                 b.s("ooa.excel/get_all_cells", "Read the sheet as a table", {"sheet": sheet} if sheet else {},
                     {"table": var}),
                 b.s("ooa.excel/close", "Close the workbook", {"save": False})]
        said = pick(rng, [f"{fname}.xlsx", f"the {fname} workbook", f"the {fname} Excel file", f"the {fname} spreadsheet"])
        short = f"{fname}.xlsx"
        if sheet:
            said += pick(rng, [f" (sheet {sheet})", f" (the {sheet} sheet)"])
            short += f" ({sheet} sheet)"
            lits.append(sheet)
    else:
        tbl = snake(fname)
        dbt = rng.choice([("sqlserver", "SQL Server"), ("postgresql", "Postgres"), ("mysql", "MySQL")])
        steps = [b.s("ooa.database/connect", "Connect to the database",
                     {"database_type": dbt[0], "server": b.inp("db_server", "Database server."),
                      "database": b.inp("db_name", "Database name."), "user": b.inp("db_user", "Database user."),
                      "password": b.inp("db_password", "Database password.", "Credential")}),
                 b.s("ooa.database/query", "Read the table", {"sql": f"SELECT * FROM {tbl}"}, {"table": var})]
        closers.append(b.s("ooa.database/disconnect", "Disconnect from the database", {}))
        said = pick(rng, [f"the {tbl} table in our {dbt[1]} database", f"the {dbt[1]} table {tbl}"])
        short = f"{dbt[1]} ki {tbl} table"
        lits.append(tbl)
    return Src(kind=kind, steps=steps, said=said, short=short, closers=closers, lits=lits)


def shape(b, rng, d, src_var, out_var):
    """Maybe narrow / order the table before the rows are used. Returns (steps, english, hinglish, lits, table var)."""
    x = rng.random()
    if x < 0.3:
        st = rng.choice(d["stats"])
        return ([b.s("ooa.datatable/filter", f"Keep the {st} rows", {"table": "$" + src_var, "column": d["status"],
                                                                       "operator": "eq", "value": st}, {"table": out_var})],
                pick(rng, [f"keep only the rows where {d['status']} is {st}", f"take just the {st} ones ({d['status']} column)"]),
                f"sirf {d['status']} = {st} wali rows rakho", [d["status"], st], out_var)
    if x < 0.55:
        col, lims = rng.choice(d["nums"])
        n = rng.choice(lims)
        op, ws = rng.choice(OPS)
        opn = {">": "gt", ">=": "ge", "<": "lt"}[op]
        w = rng.choice(ws)
        return ([b.s("ooa.datatable/filter", f"Keep the rows with {col} {w} {n}", {"table": "$" + src_var, "column": col,
                                                                                   "operator": opn, "value": n}, {"table": out_var})],
                pick(rng, [f"keep the rows where {col} is {w} {n}", f"filter it to {col} {w} {n}"]),
                f"jinka {col} {n} {HOP[op]} hai wahi rakho", [col], out_var)
    if x < 0.7:
        col = rng.choice([c for c, _ in d["nums"]])
        return ([b.s("ooa.datatable/sort", f"Sort by {col}", {"table": "$" + src_var, "column": col, "descending": True},
                     {"table": out_var})],
                pick(rng, [f"sort it by {col}, highest first", f"order the rows by {col} (biggest first)"]),
                f"{col} se sort karo (sabse zyada pehle)", [col], out_var)
    if x < 0.82:
        return ([b.s("ooa.datatable/remove_duplicates", f"Drop repeated {d['key']}s",
                     {"table": "$" + src_var, "columns": [d["key"]]}, {"table": out_var})],
                pick(rng, [f"drop duplicate {d['key']} rows", f"remove the repeated {d['key']}s"]),
                f"duplicate {d['key']} hatao", [d["key"]], out_var)
    return [], "", "", [], src_var


def per_row(b, rng, d, it, used=None):
    """One action on each row, reading that row's fields. Returns (steps, english, hinglish, lits)."""
    kinds = ["email", "folder", "note", "log", "template"]
    if used:
        kinds = [k for k in kinds if k not in used]
    k = rng.choice(kinds)
    if k == "email":
        em = rng.choice(d["email"])
        subj = rng.choice(["Reminder", "Update", "Quick note", "Notice"])
        st = b.s("ooa.email/send", "Email this row's contact",
                 {"to": fld(it, em), "subject": f"{subj} about your {d['one']}",
                  "body": f"Hello, this is {'an' if subj[0] in 'AEIOU' else 'a'} {subj.lower()} about your {d['one']}."})
        return [st], pick(rng, [f"email the address in its {em} column",
                                f"send a short {subj.lower()} to its {em}",
                                f"mail the {em} on that row"]), f"har row ke {em} pe mail bhejo", [em], k
    if k == "folder":
        base = rng.choice(FOLDERS)
        bv = b.inp(snake(base) + "_folder", f"The {base} folder.")
        col = rng.choice([d["name"], d["key"]])
        st = b.s("ooa.folder/create", "Make this row's folder", {"path": "${" + bv[1:] + "}\\" + tpl(it, col)})
        return [st], pick(rng, [f"create a folder for each one inside {base}, named by its {col}",
                                f"make a folder per row under {base} called after the {col}"]), \
            f"har row ke liye {base} me {col} naam ka folder banao", [base, col], k
    if k == "note":
        base = rng.choice(FOLDERS)
        bv = b.inp(snake(base) + "_folder", f"The {base} folder.")
        col = rng.choice([c for c, _ in d["nums"]])
        st = b.s("ooa.file/write_text", "Write the row's note",
                 {"path": "${" + bv[1:] + "}\\" + tpl(it, d["key"]) + ".txt",
                  "text": f"{d['one'].capitalize()} {tpl(it, d['key'])} ({tpl(it, d['name'])}): {col} {tpl(it, col)}"})
        return [st], pick(rng, [f"write a .txt note per row into {base} (file named by {d['key']}) with the {d['name']} and {col}",
                                f"save one text file for each in {base}, named by {d['key']}, holding its {d['name']} and {col}"]), \
            f"har row ki {d['key']} naam ki txt file {base} me likho jisme {d['name']} aur {col} ho", [base, d["key"], d["name"], col], k
    if k == "log":
        col = rng.choice([c for c, _ in d["nums"]])
        st = b.log(f"{tpl(it, d['key'])} {tpl(it, d['name'])}: {col} {tpl(it, col)}", "Log the row")
        return [st], pick(rng, [f"log each row's {d['key']}, {d['name']} and {col}",
                                f"write a log line per {d['one']} with its {d['key']}, {d['name']} and {col}"]), \
            f"har row ka {d['key']}, {d['name']} aur {col} log karo", [d["key"], d["name"], col], k
    base = rng.choice(FOLDERS)
    bv = b.inp(snake(base) + "_folder", f"The {base} folder.")
    tv = b.inp("template_file", "The template Word document.", ext="docx")
    st = b.s("ooa.file/copy", "Copy the template for this row",
             {"source": tv, "target": "${" + bv[1:] + "}\\" + tpl(it, d["key"]) + ".docx"})
    return [st], pick(rng, [f"copy the template document into {base} once per row, saved as <{d['key']}>.docx",
                            f"make a copy of the template in {base} for every {d['one']} (file name = its {d['key']} plus .docx)"]), \
        f"template ki copy har {d['one']} ke liye {base} me banao, naam {d['key']}.docx", [base, d["key"]], k


# ---------------------------------------------------------------------------------------------- 1. to_records + loop

def f_records_loop(B, rng):
    b = B()
    d = rng.choice(DOMAINS)
    it = rng.choice(ITEMS + [d["one"]])
    recs = rng.choice(["rows", "records", snake(d["things"]) + "_rows", "items"])
    src = read_src(b, rng, d, "table")
    sh, she, shh, shl, tv = shape(b, rng, d, "table", rng.choice(["picked", "subset", "work"]))
    body, be, bh, bl, _ = per_row(b, rng, d, it)
    if rng.random() < 0.4:
        more, me, mh, ml, _ = per_row(b, rng, d, it, used={_k for _k in ["email", "folder", "note", "log", "template"]
                                                          if any(s["action"] == {"email": "ooa.email/send", "folder": "ooa.folder/create",
                                                                 "note": "ooa.file/write_text", "log": "core/log",
                                                                 "template": "ooa.file/copy"}[_k] for s in body)})
        body, be, bh, bl = body + more, f"{be} and {me}", f"{bh} aur {mh}", bl + ml
    steps = src.steps + sh + [
        b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$" + tv}, {"records": recs}),
        b.loop("$" + recs, it, body, "For each row", "Dictionary")] + src.closers
    ts, te, th, tl = tail(b, rng, d)
    steps += ts
    be += te
    bh += th
    bl += tl
    a = f"read {src.said}" + (f" and {she}" if she else "")
    core = pair(rng, a, f"for each row {be}", rev=f"for each {d['one']} in {src.said} {be}" if not she else None)
    if rng.random() < 0.3:
        core = pick(rng, [f"take {src.said}{', ' + she + ',' if she else ''} and go through it row by row: {be}",
                          f"loop over the rows of {src.said}{' (' + she + ')' if she else ''} and {be}"])
    hing = [f"{src.short} padho{', ' + shh if shh else ''}, phir {bh}"]
    return say(core, rng, hing, src.lits + shl + bl), fin(b, rng, f"Each row of {src.lits[0]}", steps)


# ------------------------------------------------------------------------------------- 2. add_item + size: count it

def count_use(b, rng, d, n, lst, noun):
    """Use the count: log / email / write it / only-if-any. Returns (steps, english, hinglish, lits)."""
    k = rng.choice(["log", "email", "email", "file", "ifany", "log_email"])
    if k == "log_email":
        p, var, desc = who(rng, d)
        b.inp(var, desc)
        return [b.log(f"{cap(noun)}: ${{{n}}}", "Log the count"),
                b.s("ooa.email/send", "Email the count", {"to": "$" + var, "subject": f"{cap(noun)}: ${{{n}}}",
                                                          "body": f"There were ${{{n}}} {noun}."})], \
            pick(rng, [f"log how many {noun} there were and email {p} the same number",
                       f"count the {noun}, write it to the log and mail it to {p}"]), \
            f"kitne {noun} hue woh log karo aur {hname(p)} ko mail karo", [p]
    if k == "log":
        return [b.log(f"{cap(noun)}: ${{{n}}}", "Log the count")], \
            pick(rng, [f"log how many {noun} there were", f"write the number of {noun} to the log",
                       f"count the {noun} and log it"]), f"kitne {noun} hue woh log karo", []
    if k in ("email", "ifany"):
        p, var, desc = who(rng, d)
        b.inp(var, desc)
        if k == "email":
            st = b.s("ooa.email/send", "Email the count", {"to": "$" + var, "subject": f"{cap(noun)}: ${{{n}}}",
                                                            "body": f"There were ${{{n}}} {noun}."})
            return [st], pick(rng, [f"tell {p} how many {noun} there were", f"email {p} the count of {noun}",
                                    f"send {p} a mail saying how many {noun}"]), f"{hname(p)} ko mail karo kitne {noun} hue", [p]
        js = b.s("ooa.list/join", f"List the {noun}", {"list": "$" + lst, "separator": ", "}, {"text": lst + "_text"})
        st = b.s("ooa.email/send", "Email the list", {"to": "$" + var, "subject": f"${{{n}}} {noun}",
                                                       "body": f"{cap(noun)} (${{{n}}}): ${{{lst}_text}}"})
        return [b.if_(f"${n} > 0", [js, st], "Only if there are any")], \
            pick(rng, [f"if there are any {noun}, email {p} how many and which ones",
                       f"count the {noun} and, only when the count is above zero, mail {p} the list"]), \
            f"agar ek bhi {noun} ho to {hname(p)} ko ginti aur list mail karo", [p]
    fv = rng.choice(FOLDERS)
    b.inp(snake(fv) + "_folder", f"The {fv} folder.")
    st = b.s("ooa.file/write_text", "Write the count", {"path": "${" + snake(fv) + "_folder}\\count.txt",
                                                         "text": f"{cap(noun)}: ${{{n}}}"})
    return [st], pick(rng, [f"write how many {noun} there were into count.txt in {fv}",
                            f"save the number of {noun} to count.txt in the {fv} folder"]), \
        f"{noun} ki ginti {fv} folder ki count.txt me likho", [fv]


def f_collect_count(B, rng):
    b = B()
    d = rng.choice(DOMAINS)
    rows = rng.random() < 0.55
    count_failed = not rows and rng.random() < 0.5
    lst = rng.choice(["failed", "not_done", "errors", "skipped"] if count_failed else
                     ["done", "handled", "matched", "picked", "hits", "touched"]) + rng.choice(["", "_list", "_items"])
    n = rng.choice(["n", "count", "total", "how_many", lst.split("_")[0] + "_count"])
    b.local(lst, "List")
    init = b.s("core/set", "Start an empty list", {"variable": lst, "value": []})
    if rows:          # rows with a condition inside the loop
        it = rng.choice(ITEMS + [d["one"]])
        recs = rng.choice(["rows", "records", "items"])
        src = read_src(b, rng, d, "table")
        sh, she, shh, shl, tv = shape(b, rng, d, "table", "shaped") if rng.random() < 0.4 else ([], "", "", [], "table")
        act, ae, ah, al, _ = per_row(b, rng, d, it)
        # a pre-filter on the status column already fixes every row's status: the per-row test is then on a number
        # (a status test there would either repeat the filter or never match)
        status_pre = bool(sh) and sh[0]["action"] == "ooa.datatable/filter" and shl[:1] == [d["status"]]
        if rng.random() < 0.5 and not status_pre:
            st = rng.choice(d["stats"])
            cond = f"lower({fld(it, d['status'])}) == '{st.lower()}'"
            cw, ch, cl = f"whose {d['status']} is {st}", f"jinka {d['status']} {st} hai", [d["status"], st]
        else:
            col, lims = rng.choice(d["nums"])
            v = rng.choice(lims)
            op, ws = rng.choice(OPS)
            w = rng.choice(ws)
            cond = f"{fld(it, col)} {op} {v}"
            cw, ch, cl = f"with {col} {w} {v}", f"jinka {col} {v} {HOP[op]} hai", [col]
        add = b.s("ooa.list/add_item", "Remember this one", {"list": "$" + lst, "item": fld(it, d["key"])}, {"list": lst})
        node = b.if_(cond, act + [add], f"Only the {d['things']} {cw}")
        size = b.s("ooa.list/size", "Count them", {"list": "$" + lst}, {"count": n})
        noun = rng.choice([f"{d['things']} handled", f"matching {d['things']}", d["things"]])
        use, ue, uh, ul = count_use(b, rng, d, n, lst, noun)
        steps = src.steps + sh + [b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$" + tv},
                                 {"records": recs}), init, b.loop("$" + recs, it, [node], f"For each {d['one']}", "Dictionary"),
                             size] + use + src.closers
        sw = f" ({she})" if she else ""
        # the list holds each one's key column: the request names it
        ae += pick(rng, [f", noting its {d['key']}", f" and keep a list of their {d['key']}s"])
        ah += f", unka {d['key']} list me rakho"
        cl = cl + [d["key"]]
        a = f"go through {src.said}{sw} and for every {d['one']} {cw}, {ae}"
        core = pair(rng, a, ue, rev=ue)
        hing = [f"{src.short} ki har row dekho{', ' + shh if shh else ''}, {ch} unke liye {ah}; phir {uh}"]
        lits = src.lits + al + cl + ul + shl + [noun]
        return say(core, rng, hing, lits), fin(b, rng, f"Count {d['things']}", steps)
    # files: a try decides which ones count (copied / failed)
    sf = rng.choice(SRC_FOLDERS)
    ext, kws, _ = rng.choice(FTYPES)
    kw = rng.choice(kws)
    dest = rng.choice([f for f in FOLDERS if f != sf])
    sv = b.inp(snake(sf) + "_folder", f"The {sf} folder.")
    dv = b.inp(snake(dest) + "_folder", f"The {dest} folder.")
    it = rng.choice(["f", "doc", "file", "item", "path"])
    nm = rng.choice(["fname", "file_name", "name", "base_name"])
    lst_files = rng.choice(["files", "found", "to_copy", ext + "_files"])
    verb = rng.choice(["copy", "copy", "move", "zip", "text"])
    if verb == "text":
        ext, kw = "pdf", rng.choice(["PDFs", "PDF files"])
    gn = b.s("ooa.file/get_name", "Get the file name", {"path": "$" + it}, {"name": nm, "name_without_extension": "stem"}
             if verb in ("zip", "text") else {"name": nm})
    if verb in ("copy", "move"):
        op = [b.s(f"ooa.file/{verb}", f"{verb.capitalize()} it to {dest}",
                  {"source": "$" + it, "target": "${" + dv[1:] + "}\\${" + nm + "}"})]
        what = pick(rng, [f"{verb} every {ext} file from {sf} to {dest}{{keep}}", f"{verb} all the {kw} in {sf} into {dest}{{keep}}"])
        hwhat = f"{sf} ki saari {ext} files {dest} me {verb} karo"
    elif verb == "zip":
        op = [b.s("ooa.file/zip", "Zip it", {"source": "$" + it, "target": "${" + dv[1:] + "}\\${stem}.zip"})]
        what = pick(rng, [f"zip each {ext} file in {sf} on its own into {dest} (zip named like the file, .zip)",
                          f"make a separate zip in {dest} for every one of the {kw} in {sf}, called <name>.zip"])
        hwhat = f"{sf} ki har {ext} file ki alag zip {dest} me banao (naam file wala .zip)"
    else:
        op = [b.s("ooa.pdf/extract_text", "Read its text", {"path": "$" + it}, {"text": "pdf_text"}),
              b.s("ooa.file/write_text", "Save the text", {"path": "${" + dv[1:] + "}\\${stem}.txt", "text": "$pdf_text"})]
        what = pick(rng, [f"pull the text out of every PDF in {sf} and save it in {dest} as <same name>.txt",
                          f"for each PDF in {sf}, extract the text and write it to a .txt file in {dest} with the same base name"])
        hwhat = f"{sf} ki har PDF ka text nikaal ke {dest} me same naam ki .txt file me likho"
    add = b.s("ooa.list/add_item", "Remember it", {"list": "$" + lst, "item": "$" + nm}, {"list": lst})
    lg = b.log(f"Could not handle ${{{nm}}}: ${{error_message}}", "Log the failure", "warning")
    # the name is read in the catch too (the log line): get it before the try
    body = [gn, b.try_(op, [lg, add], "Try it") if count_failed else b.try_(op + [add], [lg], "Try it")]
    done = {"copy": "copied", "move": "moved", "zip": "zipped", "text": "converted to text"}[verb]
    noun = f"{kw} that failed" if count_failed else f"{kw} {done}"
    size = b.s("ooa.list/size", "Count them", {"list": "$" + lst}, {"count": n})
    use, ue, uh, ul = count_use(b, rng, d, n, lst, noun)
    steps = [init, b.s("ooa.file/list", f"List the {kw}", {"folder": sv, "pattern": f"*.{ext}"}, {"files": lst_files}),
             b.loop("$" + lst_files, it, body, "For each file", "String"), size] + use
    keep = rng.choice([" (same file names)", " keeping their names", ""]) if verb in ("copy", "move") else ""
    a = what.replace("{keep}", keep) + pick(rng, [", carrying on if one fails", f"; if one can't be {done}, log it and go on",
                                                 " (log any failure and keep going)"])
    core = pair(rng, a, ue)
    hing = [f"{hwhat}, koi fail ho to log karke aage badho; phir {uh}"]
    # every ending names the noun ('... that failed' vs '... copied'), kept whole (no typo in the decisive word)
    return say(core, rng, hing, [sf, dest, noun] + ul), fin(b, rng, f"{verb.capitalize()} {kw} and count", steps)


# ------------------------------------------------------------------------- 3. add_item + from_records -> write table

def table_out(b, rng, tv, things):
    """Write the made table: CSV (csv/write or datatable/write_to_file) or a new workbook. Returns (steps, english,
    hinglish, lits)."""
    k = rng.choice(["csv", "csv", "dt", "xlsx"])
    if k == "csv":
        p = b.inp(snake(things) + "_csv", f"Where to save the {things} CSV.", ext="csv")
        st = [b.s("ooa.csv/write", "Write the CSV", {"table": "$" + tv, "path": p})]
        if FP.on():
            return (st,) + FP.csv_write(rng, rng.choice(["it", "that", "the list"])) + ([], p)
        return st, \
            pick(rng, ["write it to a CSV", "save that as a csv file", "put the list in a CSV"]), "CSV me likho", [], p
    if k == "dt":
        p = b.inp(snake(things) + "_file", f"Where to save the {things} file.", ext="csv")
        st = [b.s("ooa.datatable/write_to_file", "Save the table as CSV", {"table": "$" + tv, "path": p, "format": "csv"})]
        if FP.on():
            return (st,) + FP.table_file(rng, rng.choice(["it", "that table"])) + ([], p)
        return st, \
            pick(rng, ["save it as a CSV file", "export that table to csv"]), "csv file me save karo", [], p
    p = b.inp(snake(things) + "_workbook", f"Where to save the {things} workbook.", ext="xlsx")
    sheet = rng.choice([None, "Summary", "List", "Report"])
    ca, wa = {"path": p, "overwrite": True}, {"table": "$" + tv}
    if sheet:
        ca["sheet"] = wa["sheet"] = sheet
    close = ([b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
             if rng.random() < 0.5 else [b.s("ooa.excel/close", "Save and close the workbook", {"save": True})])
    sw = f" (sheet {sheet})" if sheet else ""
    return [b.s("ooa.excel/create_workbook", "Create the workbook", ca), b.s("ooa.excel/write_table", "Write the rows", wa)] + close, \
        pick(rng, [f"write it to a new Excel workbook{sw}", f"save the list as an Excel file{sw}"]), \
        f"nayi excel workbook{sw} me likho", [sheet], p


def f_records_table(B, rng):
    b = B()
    d = rng.choice(DOMAINS)
    lst = rng.choice(["lines", "found", "collected", "report_rows", "results", "out_rows"])
    tv = rng.choice(["report", "summary", "result_table", "out"])
    b.local(lst, "List")
    init = b.s("core/set", "Start an empty list", {"variable": lst, "value": []})
    kind = rng.choice(["pdf_pages", "xlsx_rows", "csv_rows", "copy_log", "folder_log", "row_folder"])
    if kind == "row_folder":       # rows: make a folder per row, record key + folder path
        it = rng.choice(ITEMS + [d["one"]])
        src = read_src(b, rng, d, "table")
        base = rng.choice(FOLDERS)
        bv = b.inp(snake(base) + "_folder", f"The {base} folder.")
        fcol = vcol = rng.choice(["Folder", "Path", "Folder Path"])
        body = [b.s("ooa.folder/create", "Make the folder", {"path": "${" + bv[1:] + "}\\" + tpl(it, d["name"])}, {"path": "made"}),
                b.s("ooa.list/add_item", "Record it", {"list": "$" + lst, "item": {d["key"]: fld(it, d["key"]), fcol: "$made"}},
                    {"list": lst})]
        pre = src.steps + [b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$table"}, {"records": "rows"})]
        loop = b.loop("$rows", it, body, "For each row", "Dictionary")
        things = f"{d['one']} folders"
        a = f"for each {d['one']} in {src.said} create a folder in {base} named by {d['name']}"
        cols = f"{d['key']} and {fcol}"
        hpart = f"{src.short} ki har row ke liye {base} me {d['name']} naam ka folder banao"
        lits = src.lits + [base, d["name"], d["key"], fcol]
        post = src.closers
    else:
        sf = rng.choice(SRC_FOLDERS)
        sv = b.inp(snake(sf) + "_folder", f"The {sf} folder.")
        it = rng.choice(["f", "doc", "file", "item"])
        nm = rng.choice(["fname", "file_name", "name"])
        fcol = rng.choice(["File", "File Name", "Name"])
        gn = b.s("ooa.file/get_name", "Get the file name", {"path": "$" + it}, {"name": nm})
        post, pre = [], []
        if kind == "pdf_pages":
            vcol = rng.choice(["Pages", "Page Count"])
            ext, kw = "pdf", rng.choice(["PDFs", "PDF files"])
            body = [gn, b.s("ooa.pdf/page_count", "Count its pages", {"path": "$" + it}, {"count": "pages"}),
                    b.s("ooa.list/add_item", "Record it", {"list": "$" + lst, "item": {fcol: "$" + nm, vcol: "$pages"}}, {"list": lst})]
            a = f"for every PDF in {sf} get the file name and the number of pages"
            hpart = f"{sf} ki har PDF ka naam aur pages gino"
        elif kind == "xlsx_rows":
            vcol = rng.choice(["Rows", "Row Count"])
            ext, kw = "xlsx", rng.choice(["Excel files", "workbooks"])
            body = [gn, b.s("ooa.excel/open", "Open it", {"path": "$" + it, "read_only": True}),
                    b.s("ooa.excel/get_all_cells", "Read the first sheet", {}, {"row_count": "nrows"}),
                    b.s("ooa.excel/close", "Close it", {"save": False}),
                    b.s("ooa.list/add_item", "Record it", {"list": "$" + lst, "item": {fcol: "$" + nm, vcol: "$nrows"}}, {"list": lst})]
            a = f"open each xlsx workbook in {sf} and note its file name and how many rows it has"
            hpart = f"{sf} ki har excel file kholo, naam aur rows ki ginti nikalo"
        elif kind == "csv_rows":
            vcol = rng.choice(["Rows", "Row Count", "Lines"])
            ext, kw = "csv", rng.choice(["CSV files", "CSVs"])
            body = [gn, b.s("ooa.csv/read", "Read it", {"path": "$" + it}, {"row_count": "nrows"}),
                    b.s("ooa.list/add_item", "Record it", {"list": "$" + lst, "item": {fcol: "$" + nm, vcol: "$nrows"}}, {"list": lst})]
            a = pick(rng, [f"read every CSV in {sf} and note its file name and row count",
                           f"for each csv file in {sf}, get the name and how many rows it has"])
            hpart = f"{sf} ki har csv padho, naam aur rows ki ginti note karo"
        elif kind == "copy_log":
            vcol = rng.choice(["Copied To", "New Path", "Backup Path"])
            ext, kws, _ = rng.choice(FTYPES)
            kw = rng.choice(kws)
            dest = rng.choice(FOLDERS)
            dv = b.inp(snake(dest) + "_folder", f"The {dest} folder.")
            body = [gn, b.s("ooa.file/copy", f"Copy it to {dest}", {"source": "$" + it, "target": "${" + dv[1:] + "}\\${" + nm + "}"},
                            {"path": "copied"}),
                    b.s("ooa.list/add_item", "Record it", {"list": "$" + lst, "item": {fcol: "$" + nm, vcol: "$copied"}}, {"list": lst})]
            a = f"copy all the {ext} files from {sf} to {dest} with the same names and note each file name and where it went"
            hpart = f"{sf} ki {ext} files same naam se {dest} me copy karo, har file ka naam aur naya path note karo"
            sf_l = [dest]
        else:
            vcol = rng.choice(["Base Name", "Without Extension", "Stem"])
            ext, kws, _ = rng.choice(FTYPES)
            kw = rng.choice(kws)
            body = [b.s("ooa.file/get_name", "Get the file name", {"path": "$" + it}, {"name": nm, "name_without_extension": "stem"}),
                    b.s("ooa.list/add_item", "Record it", {"list": "$" + lst, "item": {fcol: "$" + nm, vcol: "$stem"}}, {"list": lst})]
            a = f"go through the {kw} in {sf} and note each one's full file name and its name without the extension"
            hpart = f"{sf} ki {ext} files ka poora naam aur bina extension wala naam note karo"
        pre = [b.s("ooa.file/list", f"List the {kw}", {"folder": sv, "pattern": f"*.{ext}"}, {"files": "files"})]
        loop = b.loop("$files", it, body, "For each file", "String")
        things = rng.choice(["file list", "files", "inventory"])
        cols = f"{fcol} and {vcol}"
        lits = [sf, fcol, vcol] + (sf_l if kind == "copy_log" else [])
    mk = [b.s("ooa.datatable/from_records", "Make a table of them", {"records": "$" + lst}, {"table": tv})]
    scol = vcol if kind != "row_folder" else d["key"]
    if rng.random() < 0.3:
        desc_ = kind in ("pdf_pages", "xlsx_rows", "csv_rows") and rng.random() < 0.6
        mk.append(b.s("ooa.datatable/sort", f"Sort by {scol}", {"table": "$" + tv, "column": scol, "descending": desc_},
                      {"table": "sorted_" + tv}))
        tv = "sorted_" + tv
        cols += pick(rng, [f", sorted by {scol}", f", sorted on {scol}"]) + (pick(rng, [", biggest first", " (largest first)"]) if desc_ else "")
        lits.append(scol)
    out, oe, oh, ol, op = table_out(b, rng, tv, things)
    ts, te, th, tl = tail(b, rng, d, attach=op, p_none=0.55)
    steps = [init] + pre + [loop] + mk + out + post + ts
    bpart = pick(rng, [f"{oe} with columns {cols}", f"{oe} (columns {cols})", f"collect them as rows ({cols}) and {oe}"]) + te
    oh += th
    ol = ol + tl
    core = pair(rng, a, bpart, rev=f"{oe} with one row per item ({cols}){te}")
    hing = [f"{hpart}, phir sab ko ek table ({cols}) bana ke {oh}"]
    return say(core, rng, hing, lits + ol), fin(b, rng, f"Table of {things}", steps)


# ------------------------------------------------------------------------------------------ 4. get_name for targets

LIST_FILES = ["Files To Send", "Document List", "Attachments List", "Transfer List", "File Register"]
PATH_COLS = ["Path", "File Path", "Full Path", "Location"]


def f_name_into(B, rng):
    b = B()
    d = rng.choice(DOMAINS)
    sf = rng.choice(SRC_FOLDERS)
    dest = rng.choice([f for f in FOLDERS if f != sf])
    ext, kws, _ = rng.choice(FTYPES)
    kw = rng.choice(kws)
    it = rng.choice(["f", "doc", "file", "item", "src"])
    files = rng.choice(["files", "found", ext + "_files", "matches"])
    verb = rng.choice(["move", "copy", "copy"])
    kind = rng.choice(["same_name", "same_name", "own_folder", "own_folder", "single", "rename_prefix", "zip_each",
                       "from_rows"])

    def dvar():
        return b.inp(snake(dest) + "_folder", f"The {dest} folder.")
    if kind == "single":
        dv = dvar()
        fv = b.inp(rng.choice(["report_file", "the_file", "source_file", "input_file"]), "The file to handle.", ext=ext)
        nm = rng.choice(["fname", "file_name", "name"])
        p, var, desc = who(rng, d)
        b.inp(var, desc)
        op = b.s(f"ooa.file/{verb}", f"{verb.capitalize()} it to {dest}",
                 {"source": fv, "target": "${" + dv[1:] + "}\\${" + nm + "}"}, {"path": "new_path"})
        steps = [b.s("ooa.file/get_name", "Get the file name", {"path": fv}, {"name": nm}), op,
                 b.s("ooa.email/send", f"Email {p}", {"to": "$" + var, "subject": "File ${" + nm + "}",
                                                     "body": "The file is now at ${new_path}.",
                                                     **({"attachments": ["$new_path"]} if rng.random() < 0.5 else {})})]
        att = "attachments" in steps[-1]["args"]
        a = pick(rng, [f"{verb} the {ext} file I give you into {dest}, keeping the same file name",
                       f"{verb} the given {ext} file to the {dest} folder under its own name"])
        bp = (f"email it to {p}" if att else f"email {p} where it now is")
        core = pair(rng, a, bp, rev=f"{bp} after you {verb} the given {ext} file into {dest} with the same name")
        hing = [f"di hui {ext} file ko same naam se {dest} me {verb} karo, phir {hname(p)} ko mail karo"]
        return say(core, rng, hing, [dest, p]), fin(b, rng, f"{verb.capitalize()} file to {dest}", steps)
    pre, lits = [], [sf, dest]
    nm = rng.choice(["fname", "file_name", "name", "base", "full_name"])
    if kind == "from_rows":      # the file paths come from a column of a list file
        lf = rng.choice(LIST_FILES)
        col = rng.choice(PATH_COLS)
        src = read_src(b, rng, {"files": [lf], "things": "files"}, "table", kinds=("csv", "xlsx"))
        it = rng.choice(ITEMS)
        dv = dvar()
        body = [b.s("ooa.file/get_name", "Get the file name", {"path": fld(it, col)}, {"name": nm}),
                b.s(f"ooa.file/{verb}", f"{verb.capitalize()} it to {dest}",
                    {"source": fld(it, col), "target": "${" + dv[1:] + "}\\${" + nm + "}"})]
        pre = src.steps + [b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$table"}, {"records": "rows"})]
        over, it_type, lits = "$rows", "Dictionary", [dest, col] + src.lits
        a = pick(rng, [f"read {src.said}", f"open {src.said}, which has a {col} column"])
        bp = pick(rng, [f"{verb} the file in each row's {col} column into {dest}, keeping its file name",
                        f"for every row {verb} the file named in {col} to {dest} with the same name"])
        core = pair(rng, a, bp, rev=f"{verb} every file listed in the {col} column of {src.said} into {dest} under its own name")
        hing = [f"{src.short} padho, har row ke {col} wali file same naam se {dest} me {verb} karo"]
    else:
        sv = b.inp(snake(sf) + "_folder", f"The {sf} folder.")
        pre = [b.s("ooa.file/list", f"List the {kw}", {"folder": sv, "pattern": f"*.{ext}"}, {"files": files})]
        over, it_type = "$" + files, "String"
        if kind == "same_name":
            dv = dvar()
            body = [b.s("ooa.file/get_name", "Get the file name", {"path": "$" + it}, {"name": nm}),
                    b.s(f"ooa.file/{verb}", f"{verb.capitalize()} it to {dest}",
                        {"source": "$" + it, "target": "${" + dv[1:] + "}\\${" + nm + "}",
                         **({"overwrite": True} if rng.random() < 0.3 else {})})]
            le = lh = ""
            if rng.random() < 0.4:
                body.append(b.log(("Moved" if verb == "move" else "Copied") + f" ${{{nm}}}", "Log it"))
                le, lh = pick(rng, [" and log each file name", ", logging every name"]), " aur har naam log karo"
            overw = "overwrite" in body[1]["args"]
            a = pick(rng, [f"find the {kw} in {sf}", f"list every {ext} file in {sf}", f"look in {sf} for {kw}"])
            bp = pick(rng, [f"{verb} each one into {dest} keeping the same name", f"{verb} them to {dest} with their original file names",
                            f"{verb} every one to {dest}, same file name"]) + (" (overwrite if it's there)" if overw else "") + le
            core = pair(rng, a, bp, rev=f"{verb} the {kw} from {sf} into {dest} under the same names")
            hing = [f"{sf} me jo {ext} files hain unhe same naam se {dest} me {verb} karo{' (pehle se ho to overwrite)' if overw else ''}{lh}"]
        elif kind == "own_folder":
            dv = dvar()
            stem = rng.choice(["stem", "base_name", "short_name", "folder_name"])
            body = [b.s("ooa.file/get_name", "Get the file name", {"path": "$" + it}, {"name": nm, "name_without_extension": stem}),
                    b.s("ooa.folder/create", "Make a folder named after the file", {"path": "${" + dv[1:] + "}\\${" + stem + "}"},
                        {"path": "sub"}),
                    b.s(f"ooa.file/{verb}", f"{verb.capitalize()} the file into it", {"source": "$" + it, "target": "${sub}\\${" + nm + "}"})]
            a = pick(rng, [f"for every {ext} file in {sf}, make a folder in {dest} named after the file (without the extension)",
                           f"go through the {kw} in {sf} and create a folder under {dest} with each file's name minus the extension"])
            bp = pick(rng, [f"{verb} the file into its folder", f"{verb} each file into the folder made for it",
                            f"{verb} it in there with the same name"])
            core = pair(rng, a, bp)
            hing = [f"{sf} ki har {ext} file ke naam (bina extension) ka folder {dest} me banao aur file ko usme {verb} karo"]
        elif kind == "zip_each":
            dv = dvar()
            stem = rng.choice(["stem", "base_name", "short_name"])
            body = [b.s("ooa.file/get_name", "Get the file name", {"path": "$" + it}, {"name_without_extension": stem}),
                    b.s("ooa.file/zip", "Zip it on its own", {"source": "$" + it, "target": "${" + dv[1:] + "}\\${" + stem + "}.zip"})]
            nm, verb = stem, "zip"
            a = pick(rng, [f"take the {kw} in {sf}", f"list the {ext} files in {sf}"])
            bp = pick(rng, [f"zip each one separately into {dest}, the zip named like the file (name.zip)",
                            f"make one zip per file in {dest}, each called <file name without extension>.zip"])
            core = pair(rng, a, bp)
            hing = [f"{sf} ki har {ext} file ki alag zip {dest} me banao, naam file wala hi .zip ke saath"]
        else:                        # rename_prefix
            pfx = rng.choice(["OLD", "Done", "Archived", "Checked", "Sent", "FY26", "Copy"])
            sep = rng.choice(["_", "-", " "])
            body = [b.s("ooa.file/get_name", "Get the file name", {"path": "$" + it}, {"name": nm}),
                    b.s("ooa.file/rename", f"Put {pfx} in front of the name", {"path": "$" + it, "new_name": f"{pfx}{sep}${{{nm}}}"})]
            verb = "rename"
            shown = {"_": f"{pfx}_", "-": f"{pfx}-", " ": f"'{pfx} ' (with a space)"}[sep]
            a = pick(rng, [f"find the {kw} in {sf}", f"go through the {ext} files in {sf}"])
            bp = pick(rng, [f"rename each one so its name starts with {shown}, keeping the rest of the old name",
                            f"put {shown} in front of every file name (keep the original name after it)"])
            core = pair(rng, a, bp)
            hing = [f"{sf} ki {ext} files ke naam ke aage {shown} lagao, baaki naam same rakho"]
            lits = [sf, pfx]
    if rng.random() < 0.3:       # one file that fails must not stop the rest
        body = [body[0], b.try_(body[1:], [b.log(f"Could not {verb} ${{{nm}}}: ${{error_message}}", "Log the failure",
                                                 "warning")], f"Try to {verb} it")]
        core += pick(rng, ["; if a file fails, log it and keep going", " (log any file that fails and carry on)"])
        hing = [h + ", koi file fail ho to log karke aage badho" for h in hing]
    if kind in ("same_name", "own_folder", "zip_each", "from_rows") and rng.random() < 0.25:
        pre.insert(0, b.s("ooa.folder/create", f"Make sure {dest} exists", {"path": "$" + snake(dest) + "_folder"}))
        core += pick(rng, [f" (create {dest} first if it isn't there)", f"; make the {dest} folder first if needed"])
        hing = [h + f", {dest} folder na ho to pehle banao" for h in hing]
    ts, te, th, tl = tail(b, rng, d)
    steps = pre + [b.loop(over, it, body, "For each file", it_type)] + ts
    return say(core + te, rng, [h + th for h in hing], lits + tl), fin(b, rng, f"{verb.capitalize()} {kw} from {sf}", steps)


# ---------------------------------------------------------------------------------------- 5. excel/close after edits

CELL_VALS = ["Approved", "Done", "Checked", "Final", "Submitted", "Closed", "Reviewed", "Paid", "Yes", "Sent"]
CELLS = ["B2", "C1", "D5", "F2", "A1", "H10", "E3", "B14", "G1"]


def edits(b, rng, d):
    """1-2 edits of the open workbook. Returns (steps, english list, hinglish list, lits, pre-steps)."""
    pool = ["cell", "formula", "sheet", "table", "sort", "bold", "autofit", "dedupe"]
    picks = rng.sample(pool, rng.choice([1, 1, 2]))
    steps, en, hi, lits, pre = [], [], [], [], []
    # add_sheet takes no sheet: a sheet named for it alone would never reach the flow
    sheet = None if "table" in picks or picks == ["sheet"] else rng.choice([None, None, "Sheet1", "Data", "Summary", "Master"])
    sa = {"sheet": sheet} if sheet else {}
    if sheet:
        lits.append(sheet)
    for k in picks:
        if k == "cell":
            c, v = rng.choice(CELLS), rng.choice(CELL_VALS)
            steps.append(b.s("ooa.excel/set_cell", f"Set {c}", {"cell": c, "value": v, **sa}))
            en.append(f"set cell {c} to {v}")
            hi.append(f"{c} me {v} likho")
            lits += [v]
        elif k == "formula":
            col = rng.choice(["B", "C", "D", "E"])
            last = rng.choice([50, 100, 200, 500])
            c = f"{col}{last + 1}"
            fx = rng.choice(["SUM", "AVERAGE", "MAX"])
            f = f"={fx}({col}2:{col}{last})"
            steps.append(b.s("ooa.excel/set_formula", f"Put the {fx.lower()} in {c}", {"cell": c, "formula": f, **sa}))
            en.append(f"put {f} in cell {c}")
            hi.append(f"{c} me {f} formula daalo")
        elif k == "sheet":
            nm = rng.choice(["Notes", "Checked", "Archive", "Q4", "Summary 2", "Pivot"])
            steps.append(b.s("ooa.excel/add_sheet", f"Add the {nm} sheet", {"name": nm}))
            en.append(f"add a sheet called {nm}")
            hi.append(f"{nm} naam ki nayi sheet jodo")
            lits.append(nm)
        elif k == "table":
            fname = rng.choice(d["files"])
            p = b.inp(snake(fname) + "_csv", f"The {fname} CSV file.", ext="csv")
            tsheet = rng.choice(["Import", "Raw", "Data In", "Latest"])
            pre.append(b.s("ooa.csv/read", f"Read the {fname} CSV", {"path": p}, {"table": "incoming"}))
            steps.append(b.s("ooa.excel/write_table", f"Write it to {tsheet}", {"table": "$incoming", "sheet": tsheet}))
            en.append(f"paste the rows of {fname}.csv into its {tsheet} sheet")
            hi.append(f"{fname}.csv ki rows {tsheet} sheet me daalo")
            lits += [fname, tsheet]
        elif k == "sort":
            col = rng.choice([c for c, _ in d["nums"]])
            steps.append(b.s("ooa.excel/sort_range", f"Sort by {col}", {"column": col, "descending": True, "header": True, **sa}))
            en.append(f"sort the sheet by {col}, largest first")
            hi.append(f"{col} se sort karo (bada pehle)")
            lits.append(col)
        elif k == "bold":
            rg = rng.choice(["A1:F1", "A1:H1", "A1:D1", "1:1"])
            steps.append(b.s("ooa.excel/format_cells", "Make the header bold", {"range": rg, "bold": True, **sa}))
            en.append(f"make {rg} bold")
            hi.append(f"{rg} bold karo")
        elif k == "autofit":
            steps.append(b.s("ooa.excel/autofit_columns", "Autofit the columns", {"column": "A", "count": 10, **sa}))
            en.append("autofit columns A to J")
            hi.append("columns A se J autofit karo")
        else:
            steps.append(b.s("ooa.excel/remove_duplicates", f"Remove repeated {d['key']}s", {"columns": [d["key"]], "header": True, **sa}))
            en.append(f"remove duplicate rows by {d['key']}")
            hi.append(f"{d['key']} ke duplicate hatao")
            lits.append(d["key"])
    return steps, en, hi, lits, pre, sheet


def f_excel_edit(B, rng):
    b = B()
    d = rng.choice(DOMAINS)
    wb = rng.choice(["Budget", "Tracker", "Sales Report", "Weekly Report", "Stock Sheet", "Payroll", "Targets",
                     "Collections", d["files"][0]])
    pv = b.inp(snake(wb) + "_workbook", f"The {wb} workbook.", ext="xlsx")
    ed, en, hi, lits, pre, sheet = edits(b, rng, d)
    close = ([b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
             if rng.random() < 0.4 else [b.s("ooa.excel/close", "Save and close the workbook", {"save": True})])
    then = rng.choice(["email", "email", "copy", "copy_email"])
    p, var, desc = who(rng, d)
    if then == "email":
        b.inp(var, desc)
        use = [b.s("ooa.email/send", f"Email the workbook to {p}", {"to": "$" + var, "subject": f"{wb} updated",
                                                                    "body": "The updated workbook is attached.", "attachments": [pv]})]
        bp, bh, ul = f"email the updated workbook to {p}", f"updated file {hname(p)} ko mail karo", [p]
    else:
        dest = rng.choice(FOLDERS)
        dv = b.inp(snake(dest) + "_folder", f"The {dest} folder.")
        nm = rng.choice(["wb_name", "file_name", "fname"])
        use = [b.s("ooa.file/get_name", "Get the file name", {"path": pv}, {"name": nm}),
               b.s("ooa.file/copy", f"Copy it to {dest}", {"source": pv, "target": "${" + dv[1:] + "}\\${" + nm + "}"},
                   {"path": "copy_path"} if then == "copy_email" else None)]
        bp, bh, ul = f"copy the saved file into {dest} with the same name", f"save hui file same naam se {dest} me copy karo", [dest]
        if then == "copy_email":
            b.inp(var, desc)
            use.append(b.s("ooa.email/send", f"Email the copy to {p}", {"to": "$" + var, "subject": f"{wb} updated",
                                                                        "body": "The copy in " + dest + " is attached.",
                                                                        "attachments": ["$copy_path"]}))
            bp, bh, ul = bp + f" and email that copy to {p}", bh + f", aur woh copy {hname(p)} ko mail karo", [dest, p]
    steps = pre + [b.s("ooa.excel/open", f"Open the {wb} workbook", {"path": pv})] + ed + close + use
    ew = (pick(rng, [f"on the {sheet} sheet ", f"in sheet {sheet} "]) if sheet else "") + " and ".join(en)
    sv = rng.choice(["save and close it", "save it and close Excel", "save the workbook and close it"])
    a = pick(rng, [f"open the {wb} workbook, {ew}, {sv}", f"in {wb}.xlsx {ew}, then {sv}",
                   f"update the {wb} Excel file: {ew}; {sv}"])
    core = pair(rng, a, bp, rev=bp)
    hing = [f"{wb} workbook kholo, {sheet + ' sheet me ' if sheet else ''}{' aur '.join(hi)}, save karke band karo, phir {bh}"]
    return say(core, rng, hing, [wb] + lits + ul), fin(b, rng, f"Update {wb}", steps)


FAMILIES = {
    "records_loop": (f_records_loop, 1.0),
    "collect_count": (f_collect_count, 1.0),
    "records_table": (f_records_table, 1.0),
    "name_into": (f_name_into, 0.9),
    "excel_edit": (f_excel_edit, 0.9),
}
