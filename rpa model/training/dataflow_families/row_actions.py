"""Per-row actions: read rows (Excel / CSV / database), turn them into records, loop, test each row's values, and act
on that row (email the person in it, create a folder named from a field, set a status cell, add a row to an output
table), then write the result. Also two-source reconciliation (join or lookup on a key, keep the mismatches, write
them, email someone only if there are any).

Teaches: the loop goes over the records the reader produced; conditions are real tests on $row fields (number
compare, status equals, due date before today via datetime/now + is_before on calendar dates, days remaining via
datetime/start_of + datetime/difference); the per-row action uses that row's fields ($row.Email, ${row.Customer Name});
the result built in the loop is what gets written / attached afterwards. Excel output always goes through
excel/create_workbook + write_table + save + close (datatable/write_to_file writes only CSV or JSON)."""
import re

from gen_targeted import pick, style, snake
from dataflow_families import format_phrases as FP   # OOA_DISJOINT_FORMATS (off: not read)

# ------------------------------------------------------------------------------------------------------------ slots

DOMAINS = [
    {"things": "invoices", "one": "invoice", "files": ["Invoices", "Open Invoices", "AR Ledger", "Billing"],
     "key": "Invoice No", "name": "Customer", "email": ["Email", "Customer Email", "Billing Email"],
     "nums": [("Amount", [500, 1000, 2500, 5000, 10000]), ("Balance", [100, 250, 1000, 5000]),
              ("Outstanding", [200, 1500, 3000, 7500])],
     "status": ["Unpaid", "Overdue", "Disputed", "Paid", "On Hold"], "dates": ["Due Date", "Payment Due"],
     "folder_base": ["Invoices", "Collections", "Customer Files"],
     "to": ["the accounts team", "the finance team", "the collections lead", "the credit controller"]},
    {"things": "employees", "one": "employee", "files": ["Employees", "Staff List", "HR Master", "Headcount"],
     "key": "Employee ID", "name": "Name", "email": ["Email", "Work Email", "Email Address"],
     "nums": [("Leave Balance", [5, 10, 15, 20]), ("Overtime Hours", [10, 20, 40]), ("Training Score", [50, 60, 70])],
     "status": ["Active", "On Notice", "Probation", "New Joiner"], "dates": ["Contract End", "Probation End", "Review Date"],
     "folder_base": ["HR Documents", "Employee Files", "Personnel"],
     "to": ["the HR team", "the HR manager", "the payroll team"]},
    {"things": "customers", "one": "customer", "files": ["Customers", "Client List", "Accounts", "CRM Export"],
     "key": "Customer ID", "name": "Customer Name", "email": ["Email", "Contact Email", "Email Address"],
     "nums": [("Balance", [500, 1000, 5000]), ("Credit Limit", [10000, 25000, 50000]), ("Orders", [5, 10, 50])],
     "status": ["Active", "Inactive", "On Hold", "VIP", "New"], "dates": ["Renewal Date", "Contract End"],
     "folder_base": ["Clients", "Customer Files", "Accounts"],
     "to": ["the account manager", "the sales team", "the customer success lead"]},
    {"things": "vendors", "one": "vendor", "files": ["Vendors", "Supplier Master", "Vendor List"],
     "key": "Vendor Code", "name": "Vendor Name", "email": ["Email", "Contact Email", "Vendor Email"],
     "nums": [("Open Amount", [1000, 5000, 20000]), ("Rating", [2, 3]), ("Late Deliveries", [3, 5, 10])],
     "status": ["Approved", "Pending", "Blocked", "Under Review"], "dates": ["Contract Expiry", "Insurance Expiry"],
     "folder_base": ["Vendor Docs", "Suppliers", "Procurement"],
     "to": ["procurement", "the purchase manager", "the finance team"]},
    {"things": "students", "one": "student", "files": ["Students", "Class Register", "Results", "Fee Register"],
     "key": "Roll No", "name": "Student Name", "email": ["Email", "Parent Email", "Guardian Email"],
     "nums": [("Score", [35, 40, 50, 75, 90]), ("Attendance", [60, 75, 80]), ("Fees Due", [500, 1000, 2000])],
     "status": ["Passed", "Failed", "Pending", "Enrolled"], "dates": ["Fee Due Date", "Submission Date"],
     "folder_base": ["Students", "Admissions", "Class Files"],
     "to": ["the class teacher", "the principal", "the admissions office"]},
    {"things": "members", "one": "member", "files": ["Members", "Membership", "Member List"],
     "key": "Member ID", "name": "Name", "email": ["Email", "Email Address"],
     "nums": [("Points", [100, 500, 1000]), ("Dues", [50, 100, 250])],
     "status": ["Active", "Lapsed", "Suspended", "Gold"], "dates": ["Membership Expiry", "Renewal Date"],
     "folder_base": ["Members", "Membership Files"],
     "to": ["the membership desk", "the club secretary"]},
    {"things": "tickets", "one": "ticket", "files": ["Tickets", "Helpdesk Export", "Support Queue"],
     "key": "Ticket ID", "name": "Requester", "email": ["Requester Email", "Email", "Assignee Email"],
     "nums": [("Age Days", [3, 7, 14, 30]), ("Priority", [1, 2]), ("Reopen Count", [2, 3])],
     "status": ["Open", "Escalated", "Waiting", "Resolved"], "dates": ["SLA Due", "Due Date"],
     "folder_base": ["Tickets", "Support Cases"],
     "to": ["the support lead", "the IT helpdesk", "the service desk manager"]},
    {"things": "policies", "one": "policy", "files": ["Policies", "Policy Register", "Renewals"],
     "key": "Policy No", "name": "Holder", "email": ["Holder Email", "Email"],
     "nums": [("Premium", [1000, 5000, 10000]), ("Sum Insured", [100000, 500000]), ("Claims", [1, 2, 3])],
     "status": ["Active", "Lapsed", "Pending Renewal", "Cancelled"], "dates": ["Renewal Date", "Expiry Date"],
     "folder_base": ["Policies", "Policy Docs", "Claims"],
     "to": ["the renewals team", "the underwriting team", "the claims manager"]},
    {"things": "orders", "one": "order", "files": ["Orders", "Sales Orders", "Order Book"],
     "key": "Order ID", "name": "Customer", "email": ["Customer Email", "Email"],
     "nums": [("Total", [500, 1000, 5000, 20000]), ("Quantity", [10, 50, 100]), ("Discount", [10, 15, 20])],
     "status": ["Pending", "Shipped", "Cancelled", "Backordered", "Delivered"], "dates": ["Delivery Date", "Ship By"],
     "folder_base": ["Orders", "Order Files", "Dispatch"],
     "to": ["the dispatch team", "the warehouse lead", "the sales team", "the operations lead"]},
]

# statuses that mean "finished": not something to follow up on
CLOSED = {"Paid", "Resolved", "Delivered", "Passed", "Cancelled", "Lapsed", "Inactive", "Shipped", "Approved"}
# statuses that make a passed date not worth a reminder (the bill is paid, the ticket solved, the order delivered, the
# policy cancelled). Not Approved / Shipped / Inactive / Lapsed: an approved vendor's expired contract is the one that
# matters, a shipped order can still be late, a lapsed membership is exactly what a renewal reminder is for.
FINISHED = {"Paid", "Resolved", "Cancelled", "Delivered"}

OPS = [(">", "greater", "gt", ["more than", "over", "above", "greater than"]),
       (">=", "greater_or_equal", "ge", ["at least", "{n} or more"]),
       ("<", "less", "lt", ["less than", "below", "under"]),
       ("<=", "less_or_equal", "le", ["{n} or less", "at most"])]

GENERAL_TO = ["my manager", "Priya", "Rahul", "John"]

# domains whose rows are people (so "email that employee" / "email them" reads right); for the others (invoices,
# orders, tickets, policies) the request says to email the contact / the address in the email column.
PERSON = {"employees", "customers", "students", "members", "vendors"}


def fld(col):
    """A field of the loop row as a value: $row.Amount, or $row['Due Date'] when the column name has a space (the
    runner's paths take [..] for those)."""
    return "$row." + col if " " not in col else "$row['" + col + "']"


def tpl(col):
    """The same field inside text: ${row.Amount} / ${row['Due Date']}."""
    return "${row." + col + "}" if " " not in col else "${row['" + col + "']}"


HING_OP = {">": "se zyada", ">=": "ya usse zyada", "<": "se kam", "<=": "ya usse kam"}


def opword(op, n, rng):
    w = rng.choice(op[3])
    return w.replace("{n}", str(n)) if "{n}" in w else f"{w} {n}"


def recipient(rng, options):
    """Someone who plausibly gets this report: mostly from the domain's own list, sometimes a neutral person.
    Returns (phrase for the request, input variable, input description)."""
    p = rng.choice(options) if rng.random() < 0.75 else rng.choice(GENERAL_TO)
    var = snake(p.replace("the ", "").replace("my ", "")) + "_email"
    return p, var, f"Email address of {p}."


def hname(who):
    """The recipient for a Hinglish sentence: no leading 'the', 'my manager' -> 'mere manager'."""
    if who.startswith("the "):
        return who[4:]
    if who.startswith("my "):
        return "mere " + who[3:]
    return who


def date_kind(dc):
    """How a date column is talked about: (past-tense verb for the email, yes-word, no-word choices)."""
    if "Expiry" in dc:
        return "expired on", [("Expired", "Valid"), ("Expired", "Active")]
    if dc.endswith(" End"):
        return "ended on", [("Ended", "Current"), ("Past End", "OK")]
    if "Renewal" in dc:
        return "was due for renewal on", [("Renewal Due", "OK"), ("Overdue", "OK")]
    return "was due on", [("Overdue", "On Time"), ("Late", "OK")]


def outgoing(b, rng, args):
    """Every email/send needs an outgoing server: no step here creates a mailbox session, and a send with an empty
    smtp_host and no session holding one fails with EMAIL.NO_SMTP. Mostly signs in too; sometimes an internal relay
    (no user / password)."""
    args["smtp_host"] = b.inp("smtp_host", "Outgoing (SMTP) mail server.")
    if rng.random() < 0.75:
        args["user"] = b.inp("mail_user", "User name for the outgoing mail server.")
        args["password"] = b.inp("mail_password", "Password for the outgoing mail server.", "Credential")
    return args


def guarded(b, rng, d, body):
    """Per-row sends read their address from the data, so one blank or bad cell (EMAIL.BAD_ADDRESS / NO_RECIPIENT)
    would stop the loop part-way. Sometimes wrap the row's send (and what depends on it) in core/try, log the row's key
    and go on. (skip_invalid_addresses does not help a single-address send: with no valid address left it still
    fails.) Returns (steps, English tail, Hinglish tail)."""
    if rng.random() >= 0.35:
        return body, "", ""
    t = b.try_(body, [b.log(f"Could not email {d['one']} {tpl(d['key'])}: ${{error_message}}",
                            "Log the row that failed and go on", "warning")], f"Try to email this {d['one']}")
    en = rng.choice([f"; if an email can't be sent (a blank or bad address, say), log the {d['key']} and carry on with the rest",
                     f", and if one email fails, log that {d['key']} and keep going",
                     f". a bad address in one row shouldn't stop the others: log its {d['key']} and move on"])
    return [t], en, f", koi mail fail ho to {d['key']} log karke aage badho"


def say(core, rng, hing, lits):
    """style() with the literal names (columns, sheets, statuses, words written into cells) protected, so the
    lowercase register and the typo pass keep them exactly as the flow uses them."""
    lits = sorted({x for x in lits if x}, key=len, reverse=True)

    def prot(t):
        for i, x in enumerate(lits):
            t = re.sub(r"(?<![A-Za-z0-9§])" + re.escape(x) + r"(?![A-Za-z0-9])", f"§{i}§", t)
        return t

    r = style(prot(core), rng, [prot(h) for h in hing])
    for i, x in enumerate(lits):
        r = r.replace(f"§{i}§", x)
    return r


class Src:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def read_source(b, rng, d, kinds=("csv", "excel", "db"), var="table", role=None, avoid_sheet=None):
    """Steps that read the domain's rows into a Table named var. Returns a Src with kind, steps, said (English),
    short (a compact name for Hinglish), sheet, closers."""
    kind = rng.choice(kinds)
    fname = role or rng.choice(d["files"])
    closers, sheet = [], None
    if kind == "csv":
        p = b.inp(snake(fname) + "_csv", f"The {fname} CSV file.", ext="csv")
        steps = [b.s("ooa.csv/read", f"Read the {fname} CSV", {"path": p}, {"table": var})]
        said = rng.choice([f"{fname}.csv", f"the {fname} CSV", f"the {fname} csv file", f"our {fname} CSV export"])
        short = f"{fname}.csv"
    elif kind == "excel":
        p = b.inp(snake(fname) + "_workbook", f"The {fname} Excel workbook.", ext="xlsx")
        sheets = [s for s in ["Sheet1", "Data", d["things"].capitalize(), "Master"] if s != avoid_sheet]
        sheet = rng.choice([None, None] + sheets)
        ga = {"sheet": sheet} if sheet else {}
        steps = [b.s("ooa.excel/open", f"Open the {fname} workbook", {"path": p, "read_only": True}),
                 b.s("ooa.excel/get_all_cells", "Read the sheet as a table", ga, {"table": var}),
                 b.s("ooa.excel/close", "Close the workbook", {"save": False})]
        said = rng.choice([f"{fname}.xlsx", f"the {fname} workbook", f"the {fname} Excel file", f"the {fname} spreadsheet"])
        short = f"{fname}.xlsx"
        if sheet:
            said += rng.choice([f" (sheet {sheet})", f" (the {sheet} sheet)", f" on the {sheet} sheet"])
            short += f" ({sheet} sheet)"
    else:
        tbl = snake(fname)
        dbt = rng.choice([("sqlserver", "SQL Server"), ("postgresql", "Postgres"), ("mysql", "MySQL")])
        steps = [b.s("ooa.database/connect", "Connect to the database",
                     {"database_type": dbt[0], "server": b.inp("db_server", "Database server."),
                      "database": b.inp("db_name", "Database name."), "user": b.inp("db_user", "Database user."),
                      "password": b.inp("db_password", "Database password.", "Credential")}),
                 b.s("ooa.database/query", f"Read the {d['things']}", {"sql": f"SELECT * FROM {tbl}"}, {"table": var})]
        closers.append(b.s("ooa.database/disconnect", "Disconnect from the database", {}))
        said = rng.choice([f"the {tbl} table in our {dbt[1]} database", f"the {dbt[1]} table {tbl}",
                           f"our {dbt[1]} database (table {tbl})"])
        short = f"{dbt[1]} ki {tbl} table"
    names = [fname, tbl] if kind == "db" else [fname]
    return Src(kind=kind, steps=steps, said=said, short=short, sheet=sheet, closers=closers, names=names)


def records(b, table="table", out="rows"):
    return b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$" + table}, {"records": out})


def counter(b, name, item):
    """Count by collecting: an empty list before the loop, add the row's key inside, list/size after it -> $name.
    (No literal 0 start value, which would not be in the request.)"""
    lst = name + "_keys"
    b.local(lst, "List")
    return (b.s("core/set", "Start an empty list", {"variable": lst, "value": []}),
            b.s("ooa.list/add_item", "Remember this row", {"list": "$" + lst, "item": item}, {"list": lst}),
            b.s("ooa.list/size", "Count them", {"list": "$" + lst}, {"count": name}))


def excel_out(b, rng, table, var, desc, sheets=("Report", "Results", "Summary")):
    """Write a table to a new workbook: create_workbook, write_table, save, close. Names a sheet only sometimes (and
    then the caller must say it). Returns (path variable, steps, sheet or None)."""
    p = b.inp(var, desc, ext="xlsx")
    sheet = rng.choice([None, None, *sheets])
    ca = {"path": p, "overwrite": True}
    wa = {"table": "$" + table, "include_header": True}
    if sheet:
        ca["sheet"] = sheet
        wa["sheet"] = sheet
    if rng.random() < 0.5:
        wa["start_cell"] = "A1"
    close = ([b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
             if rng.random() < 0.6 else [b.s("ooa.excel/close", "Save and close the workbook", {"save": True})])
    return p, [b.s("ooa.excel/create_workbook", "Create the output workbook", ca),
               b.s("ooa.excel/write_table", "Write the rows", wa)] + close, sheet


def today_step(b):
    """Today at midnight: datetime/now then start_of day, so whole-day differences come out as whole numbers."""
    return [b.s("ooa.datetime/now", "Get the current date and time", {}, {"value": "now"}),
            b.s("ooa.datetime/start_of", "Take the start of the current day", {"value": "$now", "unit": "day"}, {"result": "today"})]


# --------------------------------------------------------------------------------------------------------- families

def f_threshold_email(B, rng):
    """For each row whose number column passes a threshold, email the person in that row."""
    b = B()
    d = rng.choice(DOMAINS)
    col, lims = rng.choice(d["nums"])
    n = rng.choice(lims)
    op = rng.choice(OPS)
    em = rng.choice(d["email"])
    src = read_source(b, rng, d)
    steps, said = src.steps, src.said
    ow = opword(op, n, rng)
    topic = rng.choice(["a reminder", "a heads-up", "a notice", "a short note", "an alert"])
    subj = f"{d['one'].capitalize()} {tpl(d['key'])}: {col} {ow}"
    body = f"{d['one'].capitalize()} {tpl(d['key'])} has {col} {tpl(col)}, which is {ow}."
    send = b.s("ooa.email/send", f"Email {topic} to the {d['one'] if d['things'] in PERSON else d['one'] + "'s contact"}",
               outgoing(b, rng, {"to": fld(em), "subject": subj, "body": body}))
    if rng.random() < 0.3:
        send = b.retry(send, rng.choice([2, 3]), rng.choice([30000, 60000]))
    shape = rng.choice(["if", "if", "cond", "filter"])
    count_it = rng.random() < 0.4
    tail = ""
    if shape == "filter":
        flt = b.s("ooa.datatable/filter", f"Keep the rows where {col} is {ow}",
                  {"table": "$table", "column": col, "operator": op[2], "value": n}, {"table": "matches", "count": "match_count"})
        rec = records(b, "matches")
        gbody, gtail, ghtail = guarded(b, rng, d, [send, b.log(f"Emailed {tpl(d['key'])} at {tpl(em)}", "Log who was emailed")])
        lp = b.loop("$rows", "row", gbody, f"For each matching {d['one']}", "Dictionary")
        none = b.log(f"No {d['things']} with {col} {ow}", "Log that nobody matched")
        node = b.if_("$match_count > 0", [rec, lp, b.log(f"Emailed ${{match_count}} {d['things']}", "Log the total")],
                     "If any rows matched", [none] if rng.random() < 0.6 else None)
        steps += [flt, node]
        if node.get("else"):
            tail = rng.choice([f"; if there are none just log it", f", and log it when nobody qualifies"])
    else:
        body_steps = [send]
        if count_it:
            init, inc, size = counter(b, "sent_count", fld(d["key"]))
            body_steps.append(inc)
        body_steps, gtail, ghtail = guarded(b, rng, d, body_steps)
        cond = (f"{fld(col)} {op[0]} {n}" if shape == "if" else
                {"condition": "ooa.number/compare", "args": {"value": fld(col), "operator": op[1], "other": n}})
        els = None
        if rng.random() < 0.35:
            els = [b.log(f"Skipped {tpl(d['key'])}: {col} is {tpl(col)}", "Log the skipped row")]
            tail = rng.choice(["; log the ones you skip", ", and write a log line for the rest"])
        node = b.if_(cond, body_steps, f"Only if {col} is {ow}", els)
        rec = records(b)
        lp = b.loop("$rows", "row", [node], f"For each {d['one']}", "Dictionary")
        steps += ([init] if count_it else []) + [rec, lp]
        if count_it:
            steps += [size, b.log(f"Sent ${{sent_count}} emails", "Log how many were sent")]
            tail += rng.choice([", then log how many emails went out", " and log how many emails were sent at the end"])
    steps += src.closers
    tail0 = tail
    tail += gtail
    if d["things"] in PERSON:
        tmpl = [f"go through {said}; only where {col} is {ow}, email that {d['one']} ({em} column) {topic}{tail}",
                f"check each {d['one']} in {said} and if the {col} is {ow} send them {topic} at their {em}{tail}",
                f"email {topic} to each {d['one']} in {said} whose {col} is {ow}, using the {em} column as the address{tail}"]
    else:
        tmpl = [f"go through {said}; only where {col} is {ow}, email {topic} to the address in the {em} column of that {d['one']}{tail}",
                f"check each {d['one']} in {said} and if the {col} is {ow} send {topic} to the contact in its {em} column{tail}",
                f"email {topic} to the contact of each {d['one']} in {said} with {col} {ow}, using the {em} column as the address{tail}"]
    core = pick(rng, [
        f"read {said} and for each {d['one']} whose {col} is {ow}, send {topic} to the address in the {em} column{tail}",
        f"email the address in the {em} column for every row in {said} with {col} {ow}{tail}"] + tmpl)
    htail = (", aur kitne mail gaye woh log karo" if count_it and shape != "filter" else "") +         ((", koi na mile to log karo" if shape == "filter" else ", baaki rows log karo")
         if tail0 and not (count_it and shape != "filter") else "") + ghtail
    hing = [f"{src.short} padho, jis {d['one']} ka {col} {n} {HING_OP[op[0]]} hai {'usko' if d['things'] in PERSON else 'uske'} {em} pe mail karo{htail}"]
    return say(core, rng, hing, [col, em, src.sheet, d["key"]] + src.names), b.flow(f"Email {d['things']} by {col}", steps)


def f_status_folder(B, rng):
    """For each row with a given status, create a folder named from a row field (or skip when it exists)."""
    b = B()
    d = rng.choice(DOMAINS)
    st = rng.choice(d["status"])
    namecol = rng.choice([d["name"], d["key"]])
    base = rng.choice(d["folder_base"])
    src = read_source(b, rng, d)
    steps, said = src.steps, src.said
    bv = b.inp(snake(base) + "_folder", f"The {base} folder.")
    path = "${" + bv[1:] + "}\\" + tpl(namecol)
    mk = b.s("ooa.folder/create", f"Create a folder named after the {namecol}", {"path": path})
    check = rng.random() < 0.45
    if check:
        inner = b.if_({"condition": "ooa.folder/exists", "args": {"path": path}},
                      [b.log(f"Folder for {tpl(namecol)} already exists", "Log that it exists")],
                      "If the folder already exists", [mk, b.log(f"Created folder for {tpl(namecol)}", "Log the new folder")])
        act = [inner]
        extra = rng.choice(["; skip it if that folder already exists",", unless the folder is already there"])
    else:
        act = [mk]
        extra = ""
    cond = f"lower($row.Status) == '{st.lower()}'"
    node = b.if_(cond, act, f"Only {d['things']} with status {st}")
    count_it = rng.random() < 0.35
    body = [node]
    if count_it:
        init, inc, size = counter(b, "made", tpl(namecol))
        (inner["else"] if check else node["children"]).append(inc)
        steps.append(init)
    steps += [records(b), b.loop("$rows", "row", body, f"For each {d['one']}", "Dictionary")]
    tail = ""
    if count_it:
        steps += [size, b.log("Created ${made} folders", "Log how many folders were made")]
        tail = rng.choice([", then log how many folders were created", "; log the number of new folders"])
    steps += src.closers
    core = pick(rng, [
        f"create a folder in {base} for each {d['one']} in {said} whose Status is {st}, named after its {namecol}{extra}{tail}",
        f"read {said}; for rows with Status {st} make a new folder under {base} called the {namecol} value{extra}{tail}",
        f"create one folder per {st} {d['one']} inside {base}, using the {namecol} column as the folder name, from {said}{extra}{tail}",
        f"go through {said} and, only where the Status column says {st}, make a {base} subfolder named by {namecol}{extra}{tail}"])
    hing = [f"{src.short} me jinka Status {st} hai, unke {namecol} ke naam se {base} me folder bana do{extra}{tail}"]
    return say(core, rng, hing, [st, namecol, "Status", base, src.sheet] + src.names), b.flow(f"Folders for {st} {d['things']}", steps)


def f_overdue_reminder(B, rng):
    """Due date before today (datetime/now, then is_before on dates) -> email the row's person; optional status
    test, else."""
    b = B()
    d = rng.choice(DOMAINS)
    dc = rng.choice(d["dates"])
    em = rng.choice(d["email"])
    src = read_source(b, rng, d)
    steps, said = src.steps, src.said
    now = b.s("ooa.datetime/now", "Get today's date", {}, {"value": "today"})
    subj = rng.choice([f"Reminder: the {dc} for {d['one']} {tpl(d['key'])} was {tpl(dc)}",
                       f"Reminder: {dc} passed for {d['one']} {tpl(d['key'])}"])
    send = b.s("ooa.email/send", f"Remind the {d['one'] if d['things'] in PERSON else d['one'] + "'s contact"}",
               outgoing(b, rng, {"to": fld(em), "subject": subj,
                                 "body": f"Hello, the {dc} for {d['one']} {tpl(d['key'])} was {tpl(dc)}, "
                                         f"which has now passed."}))
    who = None
    if rng.random() < 0.3:
        who, var, desc = recipient(rng, d["to"])
        send["args"]["cc"] = b.inp(var, desc)
    late = {"condition": "ooa.datetime/is_before", "args": {"value": fld(dc), "other": "$today", "include_time": False}}
    skip_st = None
    if rng.random() < 0.45:
        done = [s for s in d["status"] if s in FINISHED]
        skip_st = rng.choice(done) if done else None
    act, gtail, ghtail = guarded(b, rng, d, [send])
    if skip_st:
        inner = b.if_(late, act, f"If the {dc} is before today's date")
        node = b.if_(f"lower($row.Status) != '{skip_st.lower()}'", [inner], f"Skip the ones already {skip_st}")
    nd = ""
    if not skip_st:
        els = None
        if rng.random() < 0.4:
            els = [b.log(f"{tpl(d['key'])}: {dc} has not passed yet", "Log the ones not due")]
            nd = rng.choice([f"; log the ones whose {dc} has not passed yet", ", and write a log line for the rest"])
        node = b.if_(late, act, f"If the {dc} is before today's date", els)
    lp = b.loop("$rows", "row", [node], f"For each {d['one']}", "Dictionary")
    order = rng.random() < 0.5
    steps = ([now] + steps if order else steps + [now]) + [records(b), lp] + src.closers
    extra = f" and cc {who}" if who else ""
    sk = (f" (ignore rows whose Status is {skip_st})" if skip_st else "") + nd + gtail
    noun = "a renewal reminder" if "Renewal" in dc else ("an expiry notice" if "Expiry" in dc else "a reminder")
    if d["things"] in PERSON:
        tmpl = [f"check each row of {said}: if the {dc} has already passed, email that {d['one']} at their {em}{extra}{sk}",
                f"find the {d['things']} in {said} whose {dc} is earlier than today's date and email each one {noun} using the {em} column{extra}{sk}"]
    else:
        tmpl = [f"check each row of {said}: if the {dc} has already passed, email the contact of that {d['one']} at the address in its {em} column{extra}{sk}",
                f"find the {d['things']} in {said} whose {dc} is earlier than today's date and send {noun} to the address in the {em} column of each one{extra}{sk}"]
    core = pick(rng, [
        f"open {said}, and for every {d['one']} whose {dc} is before today send {noun} to the address in {em}{extra}{sk}"] + tmpl + [
        f"compare the {dc} of every {d['one']} in {said} with today; if it is in the past, send {noun} to {em}{extra}{sk}"])
    hx = f" aur {hname(who)} ko cc karo" if who else ""
    hsk = (f" (jinka Status {skip_st} hai unko chhod do)" if skip_st else "") + (", baaki rows log karo" if nd else "") + ghtail
    hing = [f"{src.short} me jinki {dc} aaj se pehle ki hai, unko {em} pe reminder mail bhejo{hx}{hsk}"]
    return say(core, rng, hing, [dc, em, skip_st, "Status", src.sheet, d["key"]] + src.names), b.flow(f"Overdue {d['things']} reminders", steps)


def f_days_remaining(B, rng):
    """days_left = difference(start of today, row date); if 0..N days -> email; optional collect into a report."""
    b = B()
    d = rng.choice(DOMAINS)
    dc = rng.choice(d["dates"])
    em = rng.choice(d["email"])
    n = rng.choice([7, 10, 14, 15, 30, 45, 60, 90])
    src = read_source(b, rng, d)
    steps, said = src.steps, src.said
    today = today_step(b)
    diff = b.s("ooa.datetime/difference", f"Days left until the {dc}",
               {"start": "$today", "end": fld(dc), "unit": "days"}, {"result": "days_left"})
    send = b.s("ooa.email/send", f"Warn the {d['one'] if d['things'] in PERSON else d['one'] + "'s contact"}",
               outgoing(b, rng, {"to": fld(em), "subject": f"{dc} in ${{days_left}} days",
                                 "body": f"Hello, the {dc} for {d['one']} {tpl(d['key'])} is {tpl(dc)}, ${{days_left}} days from now."}))
    act = [send]
    report = rng.random() < 0.45
    tail, htail = "", ""
    after = []
    if report:
        b.local("expiring", "List")
        init = b.s("core/set", "Start an empty list", {"variable": "expiring", "value": []})
        add = b.s("ooa.list/add_item", "Add the row to the list",
                  {"list": "$expiring", "item": {d["key"]: fld(d["key"]), dc: fld(dc), "Days Left": "$days_left"}}, {"list": "expiring"})
        act.append(add)
        tbl = b.s("ooa.datatable/from_records", "Make a table of them", {"records": "$expiring"}, {"table": "report"})
        out = rng.choice(["csv", "xlsx"])
        if out == "csv":
            wr = [b.s("ooa.csv/write", "Save the report as CSV", {"table": "$report", "path": b.inp("report_path", "The report CSV to write.", ext="csv")})]
            tail = rng.choice([f", and save those {d['things']} ({d['key']}, {dc}, days left) to a CSV report", "; also write those rows (with days left) to a CSV"])
            htail = ", aur list ek CSV report me save karo"
        else:
            _, wr, sheet = excel_out(b, rng, "report", "report_workbook", "The report workbook to create.",
                                     ("Expiring", "Report", "Upcoming"))
            sh = f" on a sheet called {sheet}" if sheet else ""
            tail = rng.choice([f", and put the list in a new Excel report{sh}", f"; then save those {d['things']} to a new xlsx{sh} with the {d['key']}, {dc} and days left"])
            htail = f", aur list ek nayi Excel file me daalo" + (f" ({sheet} sheet)" if sheet else "")
        steps = [init] + steps
        after = [tbl] + wr
    # the row goes on the report whether or not its email got through
    gact, gtail, ghtail = guarded(b, rng, d, [send])
    act = gact + act[1:]
    tail += gtail
    htail += ghtail
    cond = rng.choice([f"$days_left >= 0 and $days_left <= {n}",
                       {"condition": "ooa.number/compare", "args": {"value": "$days_left", "operator": "less_or_equal", "other": n}}])
    if isinstance(cond, dict):
        node = b.if_({"condition": "ooa.number/compare", "args": {"value": "$days_left", "operator": "greater_or_equal", "other": 0}},
                     [b.if_(cond, act, f"If it is {n} days away or less")], "If the date has not passed yet")
    else:
        node = b.if_(cond, act, f"If it is within {n} days")
    lp = b.loop("$rows", "row", [diff, node], f"For each {d['one']}", "Dictionary")
    steps = steps + today + [records(b), lp] + after + src.closers
    if d["things"] in PERSON:
        tmpl = [f"read {said}, work out how many days are left until each {d['one']}'s {dc}, and if it is {n} days or less away email them at {em}{tail}",
                f"check {said} for {d['things']} whose {dc} is coming up in {n} days or fewer and email each of them (column {em}) with the days remaining{tail}"]
    else:
        tmpl = [f"read {said}, work out how many days are left until each {d['one']}'s {dc}, and if it is {n} days or less away email the address in its {em} column{tail}",
                f"check {said} for {d['things']} whose {dc} is coming up in {n} days or fewer and email the contact of each one (column {em}) with the days remaining{tail}"]
    core = pick(rng, tmpl + [
        f"go through every {d['one']} in {said} and, if the {dc} falls within the next {n} days, send a warning to the {em} address{tail}",
        f"calculate the days remaining to the {dc} for each row of {said}; email the ones with {n} days or less left{tail}"])
    hing = [f"{src.short} me jinki {dc} agle {n} din me aa rahi hai unko {em} pe mail karo{htail}"]
    return say(core, rng, hing, [dc, em, src.sheet, d["key"]] + src.names), b.flow(f"Upcoming {dc} warnings", steps)


def f_build_output_table(B, rng):
    """Loop rows, keep the ones passing a test into a new table (list/add_item -> from_records, or add_row to an
    existing CSV table), then write it out (CSV, a new Excel workbook, or write_to_file as CSV) and optionally email it."""
    b = B()
    d = rng.choice(DOMAINS)
    mode = rng.choice(["list", "list", "add_row"])
    src = read_source(b, rng, d)
    steps, said = src.steps, src.said
    test = rng.choice(["num", "status", "date"])
    pre = []
    T = d["things"].capitalize()
    lits = [src.sheet] + src.names
    if test == "num":
        col, lims = rng.choice(d["nums"])
        n = rng.choice(lims)
        op = rng.choice(OPS)
        cond = rng.choice([f"{fld(col)} {op[0]} {n}",
                           {"condition": "ooa.number/compare", "args": {"value": fld(col), "operator": op[1], "other": n}}])
        ow = opword(op, n, rng)
        what = f"{d['things']} with {col} {ow}"
        subj = f"{T} with {col} {ow}"
        hwhat = f"{col} {n} {HING_OP[op[0]]} wale {d['things']}"
        cols = [d["key"], d["name"], col]
        lits += [col]
    elif test == "status":
        opts = d["status"] if mode == "list" else [s for s in d["status"] if s not in CLOSED]
        st = rng.choice(opts)
        cond = f"lower($row.Status) == '{st.lower()}'"
        what = rng.choice([f"{d['things']} whose Status is {st}", f"{d['things']} marked {st} in the Status column"])
        subj = f"{st} {d['things']}"
        hwhat = f"Status {st} wale {d['things']}"
        cols = [d["key"], d["name"], "Status"]
        lits += [st, "Status"]
    else:
        dc = rng.choice(d["dates"])
        pre = [b.s("ooa.datetime/now", "Get today's date", {}, {"value": "today"})]
        cond = {"condition": "ooa.datetime/is_before", "args": {"value": fld(dc), "other": "$today", "include_time": False}}
        what = rng.choice([f"{d['things']} whose {dc} is before today", f"{d['things']} past their {dc}"])
        subj = f"{T} past their {dc}"
        hwhat = f"{dc} aaj se pehle wale {d['things']}"
        cols = [d["key"], d["name"], dc]
        lits += [dc]
    lits += cols
    after, init = [], []
    if mode == "list":
        b.local("picked", "List")
        init = [b.s("core/set", "Start an empty list", {"variable": "picked", "value": []})]
        add = b.s("ooa.list/add_item", "Add this row", {"list": "$picked", "item": {c: fld(c) for c in cols}}, {"list": "picked"})
        after.append(b.s("ooa.datatable/from_records", "Turn the list into a table", {"records": "$picked"}, {"table": "result"}))
    else:
        logname = rng.choice(["Follow Up", "Exceptions", "Action List", "Review Queue"])
        lp_ = b.inp(snake(logname) + "_csv", f"The {logname} CSV (has the header row).", ext="csv")
        init = [b.s("ooa.csv/read", f"Read the {logname} CSV", {"path": lp_}, {"table": "result"})]
        add = b.s("ooa.datatable/add_row", "Add the row to the table", {"table": "$result", "values": {c: fld(c) for c in cols}},
                  {"table": "result"})
    node = b.if_(cond, [add], f"Keep only {what}")
    lp = b.loop("$rows", "row", [node], f"For each {d['one']}", "Dictionary")
    out = rng.choice(["csv", "xlsx", "wtf"]) if mode == "list" else "back"
    wtf = None
    if out == "csv":
        after.append(b.s("ooa.csv/write", "Write the CSV", {"table": "$result", "path": b.inp("output_csv", "The CSV file to write.", ext="csv")}))
        wsay = rng.choice(["save them to a new CSV", "write them out as a CSV file"])
        hsay = "ek nayi CSV me save karo"
        att = "$output_csv"
    elif out == "xlsx":
        att, wr, sheet = excel_out(b, rng, "result", "output_workbook", "The Excel file to create.",
                                   ("Results", "Report", "Flagged", "Summary"))
        after += wr
        if sheet:
            wsay = rng.choice([f"put them in a new Excel workbook on a sheet called {sheet}",
                               f"write them to a new xlsx on a sheet named {sheet}"])
            hsay = f"nayi Excel file ki {sheet} sheet me likho"
            lits.append(sheet)
        else:
            wsay = rng.choice(["put them in a new Excel workbook", "save them as a new xlsx", "export them to an Excel file"])
            hsay = "nayi Excel file me daalo"
    elif out == "wtf":
        wtf = b.s("ooa.datatable/write_to_file", "Write the CSV file", {"table": "$result",
                  "path": b.inp("output_csv", "The CSV file to write.", ext="csv"), "format": "csv"})
        if rng.random() < 0.4:
            wtf["args"]["delimiter"] = ";"
            if FP.on():     # csv/write takes a delimiter too: the "format" cue still names write_to_file
                wsay, hsay = FP.table_file(rng, "them")
                wsay, hsay = wsay + ", with ; as the delimiter", hsay + ", ; delimiter ke saath"
            else:
                wsay = rng.choice(["save them as a semicolon-separated CSV (delimiter ;)", "export them to a CSV using ; as the delimiter"])
                hsay = "; delimiter wali CSV me save karo"
        elif FP.on():
            wsay, hsay = FP.table_file(rng, "them")
        else:
            wsay = rng.choice(["save them as a CSV file", "export them to a csv"])
            hsay = "CSV file me save karo"
        after.append(wtf)
        att = "$saved"
    else:
        after.append(b.s("ooa.csv/write", f"Save the {logname} CSV", {"table": "$result", "path": lp_}))
        wsay = rng.choice([f"add each of them as a new row to the {logname} CSV and save it",
                           f"append them to the {logname} csv (same file)"])
        hsay = f"{logname} CSV me nayi rows add karke save karo"
        lits.append(logname)
        att = lp_
    tail, htail = "", ""
    if rng.random() < 0.35:
        who, var, desc = recipient(rng, d["to"])
        if wtf is not None:   # attach the path the writer reports, bound only when it is used
            b.local("saved", "String")
            wtf["out"] = {"path": "saved"}
        after.append(b.s("ooa.email/send", f"Email the file to {who}", outgoing(b, rng, {"to": b.inp(var, desc), "subject": subj,
                                                                                         "attachments": [att]})))
        tail = rng.choice([f", then email the file to {who}", f" and send it to {who}"])
        htail = f", phir file {hname(who)} ko mail karo"
    steps = init + pre + steps + [records(b), lp] + after + src.closers
    cl = ", ".join(cols)
    core = pick(rng, [
        f"go through {said}, pick out the {what}, and {wsay} with the columns {cl}{tail}",
        f"from {said} take every row for {what}; {wsay}, keeping just {cl}{tail}",
        f"loop over {said} and collect the {what} ({cl}), then {wsay}{tail}",
        f"build a list of {what} from {said} with {cl} and {wsay}{tail}"])
    hing = [f"{src.short} me se {hwhat} nikalo ({cl}) aur {hsay}{htail}"]
    return say(core, rng, hing, lits), b.flow(f"Collect {d['things']}", steps)


def f_mark_cells(B, rng):
    """Excel in place: for each row (with its index), test a value and write a status into a column of that row."""
    b = B()
    d = rng.choice(DOMAINS)
    fname = rng.choice(d["files"])
    p = b.inp(snake(fname) + "_workbook", f"The {fname} Excel workbook.", ext="xlsx")
    sheet = rng.choice([None, "Sheet1", "Data", d["things"].capitalize()])
    letter = rng.choice(["F", "G", "H", "J", "K", "M"])
    test = rng.choice(["num", "date", "status"])
    pre = []
    if test == "num":
        col, lims = rng.choice(d["nums"])
        n = rng.choice(lims)
        op = rng.choice(OPS)
        cond = rng.choice([f"{fld(col)} {op[0]} {n}",
                           {"condition": "ooa.number/compare", "args": {"value": fld(col), "operator": op[1], "other": n}}])
        if op[0] in (">", ">="):
            yes, no = rng.choice([("Flagged", "OK"), ("Review", "Fine"), ("High", "Normal"), ("Over Limit", "OK")])
        else:
            yes, no = rng.choice([("Low", "OK"), ("Below", "Fine"), ("Short", "OK"), ("Flagged", "OK")])
        why = f"the {col} is {opword(op, n, rng)}"
        hwhy = f"{col} {n} {HING_OP[op[0]]} hai"
        lit = [col]
    elif test == "date":
        dc = rng.choice(d["dates"])
        pre = [b.s("ooa.datetime/now", "Get today's date", {}, {"value": "today"})]
        cond = {"condition": "ooa.datetime/is_before", "args": {"value": fld(dc), "other": "$today", "include_time": False}}
        yes, no = rng.choice(date_kind(dc)[1])
        why = f"the {dc} is before today"
        hwhy = f"{dc} aaj se pehle ki hai"
        lit = [dc]
    else:
        st = rng.choice(d["status"])
        cond = f"lower($row.Status) == '{st.lower()}'"
        yes, no = rng.choice([("Follow up", "Done"), ("Yes", "No"), ("Chase", "Skip")])
        why = f"the Status is {st}"
        hwhy = f"Status {st} hai"
        lit = ["Status", st]
    with_else = rng.random() < 0.6
    op_args = {"path": p}
    if sheet:
        op_args["sheet"] = sheet
    steps = [b.s("ooa.excel/open", f"Open the {fname} workbook", op_args),
             b.s("ooa.excel/get_all_cells", "Read the rows, keeping blank ones so row positions match the sheet",
                 {"header": True, "keep_blank_rows": True}, {"table": "table"}), records(b)]
    b.local("i", "Number")
    calc = b.s("ooa.number/calculate", "Work out the sheet row number, allowing for the header row",
               {"operation": "add", "a": "$i", "b": 2}, {"result": "sheet_row"})
    addr = b.s("ooa.excel/cell_address", f"Cell in column {letter}", {"column": letter, "row": "$sheet_row"}, {"cell": "cell"})
    set_y = b.s("ooa.excel/set_cell", f"Write {yes}", {"cell": "$cell", "value": yes})
    set_n = b.s("ooa.excel/set_cell", f"Write {no}", {"cell": "$cell", "value": no})
    node = b.if_(cond, [set_y], f"If {why}", [set_n] if with_else else None)
    lp = b.loop("$rows", "row", [calc, addr, node], f"For each {d['one']}", "Dictionary")
    lp["args"]["index"] = "i"
    count = rng.random() < 0.3
    if count:
        init, inc, size = counter(b, "flagged", "$sheet_row")
        node["children"].append(inc)
        steps.insert(0, init)
    steps = pre + steps + [lp]
    if rng.random() < 0.5:
        steps += [b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
    else:
        steps += [b.s("ooa.excel/close", "Save and close the workbook", {"save": True})]
    if count:
        steps += [size]
        steps.append(b.log(f"Marked ${{flagged}} rows as {yes}", "Log how many rows were marked"))
    els = f", otherwise write {no}" if with_else else ""
    hels = f", warna {no} likho" if with_else else ""
    sh = f" (sheet {sheet})" if sheet else ""
    hsh = f" ({sheet} sheet)" if sheet else ""
    ct = rng.choice([f", and log how many rows got {yes}", f"; log how many rows got {yes}"]) if count else ""
    hct = f", aur kitni rows me {yes} likha woh log karo" if count else ""
    core = pick(rng, [
        f"open {fname}.xlsx{sh} and for each row, if {why}, put {yes} in column {letter} of that row{els}; save it{ct}",
        f"in the {fname} workbook{sh}, go row by row: where {why} write {yes} into column {letter}{els}, then save and close{ct}",
        f"mark the {d['things']} in {fname}.xlsx{sh}: column {letter} gets {yes} when {why}{els}. save the file{ct}",
        f"update column {letter} of the {fname} Excel file{sh} - {yes} for every {d['one']} where {why}{els}{ct}"])
    hing = [f"{fname}.xlsx{hsh} me har row check karo, agar {hwhy} to column {letter} me {yes} likho{hels}, phir save karo{hct}"]
    return say(core, rng, hing, lit + [yes, no, sheet, letter, fname]), b.flow(f"Mark {d['things']} in {fname}", steps)


RECON = [  # (A things, A file, B file, key, A value col, B value col, who gets the report)
    ("invoices", "Invoices", "Bank Statement", "Invoice No", "Amount", "Paid Amount",
     ["the accounts team", "the finance team", "the finance controller"]),
    ("orders", "Purchase Orders", "Goods Received", "PO Number", "Qty Ordered", "Qty Received",
     ["procurement", "the warehouse lead", "the purchase manager"]),
    ("payroll", "Payroll", "Bank Payments", "Employee ID", "Net Pay", "Amount Paid",
     ["the payroll team", "the HR manager", "the finance controller"]),
    ("stock", "Stock Ledger", "Stock Count", "SKU", "System Qty", "Counted Qty",
     ["the warehouse lead", "the inventory manager", "the operations lead"]),
    ("payments", "Payments Sent", "Supplier Statement", "Reference", "Amount", "Statement Amount",
     ["the accounts payable team", "the finance team"]),
    ("claims", "Claims Register", "Insurer Report", "Claim No", "Claimed", "Settled",
     ["the claims manager", "the finance team"]),
    ("expenses", "Expense Claims", "Card Transactions", "Transaction ID", "Claimed Amount", "Card Amount",
     ["the finance team", "the expenses team", "the accounts team"]),
    ("sales", "Sales Ledger", "CRM Deals", "Deal ID", "Booked Value", "CRM Value",
     ["the sales manager", "the finance controller", "the sales ops team"]),
]


def _recon_dom(things):
    return {"things": things, "files": [things.capitalize()]}


def f_reconcile_join(B, rng):
    """Read two sources, join on the key, keep rows whose values differ (numeric compare), write the differences,
    email if any."""
    b = B()
    things, fa, fb, key, ca, cb, tos = rng.choice(RECON)
    d = _recon_dom(things)
    A = read_source(b, rng, d, ("csv", "excel"), "first", fa)
    Bs = read_source(b, rng, d, ("csv", "excel", "csv"), "second", fb, avoid_sheet=A.sheet)
    saida, saidb = A.said, Bs.said
    jt = rng.choice(["inner", "inner", "left"])
    j = b.s("ooa.datatable/join", f"Join the two on {key}", {"table": "$first", "other": "$second", "key_columns": [key], "join_type": jt},
            {"table": "joined"})
    b.local("diffs", "List")
    init = b.s("core/set", "Start an empty list of differences", {"variable": "diffs", "value": []})
    add = b.s("ooa.list/add_item", "Add the mismatch", {"list": "$diffs", "item": {key: fld(key), ca: fld(ca), cb: fld(cb)}}, {"list": "diffs"})
    tol = rng.random() < 0.4
    cargs = {"value": fld(ca), "operator": "not_equal", "other": fld(cb)}
    if tol:
        cargs["tolerance"] = 0.01
    cmp = {"condition": "ooa.number/compare", "args": cargs}
    if jt == "left":   # rows of the first with no partner have an empty value from the second: decide that on purpose
        miss = b.s("ooa.list/add_item", f"Add the row missing from {fb}",
                   {"list": "$diffs", "item": {key: fld(key), ca: fld(ca), cb: fld(cb)}}, {"list": "diffs"})
        node = b.if_({"condition": "ooa.string/is_empty", "args": {"text": fld(cb)}}, [miss], f"If the {key} is missing from {fb}")
        node["elseIf"] = [{"condition": cmp, "children": [add]}]
    else:
        node = b.if_(cmp, [add], f"If {ca} and {cb} differ")
    lp = b.loop("$rows", "row", [node], "For each joined row", "Dictionary")
    tbl = b.s("ooa.datatable/from_records", "Make a table of the differences", {"records": "$diffs"}, {"table": "differences"})
    cnt = b.s("ooa.list/size", "Count the differences", {"list": "$diffs"}, {"count": "diff_count"})
    outk = rng.choice(["csv", "xlsx"])
    lits = [key, ca, cb, A.sheet, Bs.sheet, fa, fb] + A.names + Bs.names
    if outk == "csv":
        op_ = b.inp("differences_csv", "The CSV file for the differences.", ext="csv")
        wr = [b.s("ooa.csv/write", "Write the differences", {"table": "$differences", "path": op_})]
        wsay, hsay = "a differences CSV", "differences CSV"
    else:
        op_, wr, sheet = excel_out(b, rng, "differences", "differences_workbook", "The Excel file for the differences.",
                                   ("Differences", "Mismatches"))
        wsay = "a new Excel file of differences" + (f" (sheet {sheet})" if sheet else "")
        hsay = "nayi Excel file" + (f" ({sheet} sheet)" if sheet else "")
        lits.append(sheet)
    who, var, desc = recipient(rng, tos)
    send = b.s("ooa.email/send", f"Email the differences to {who}", outgoing(b, rng, {
        "to": b.inp(var, desc), "subject": f"{things.capitalize()} reconciliation: ${{diff_count}} mismatches",
        "body": f"{fa} and {fb} differ on ${{diff_count}} rows, see attached.", "attachments": [op_]}))
    if rng.random() < 0.3:
        send = b.retry(send, 3, 60000)
    els = [b.log("No differences found", "Log a clean match")] if rng.random() < 0.6 else None
    fin = b.if_("$diff_count > 0", wr + [send], "Only if there are differences", els)
    steps = A.steps + Bs.steps + [j, records(b, "joined"), init, lp, cnt, tbl, fin]
    if rng.random() < 0.5:   # write the file always, email only if any
        fin["children"] = [send]
        steps = A.steps + Bs.steps + [j, records(b, "joined"), init, lp, tbl] + wr + [cnt, fin]
        wtxt = f"always save the mismatches to {wsay} (even if empty), and only if there are any, email it to {who}"
        htxt = f"saare mismatch {hsay} me save karo (khaali ho tab bhi), aur agar koi hai tabhi {hname(who)} ko mail karo"
    else:
        wtxt = f"if any rows differ, write them to {wsay} and email it to {who}"
        htxt = f"agar koi row alag hai to unhe {hsay} me likho aur {hname(who)} ko mail karo"
    lefttxt = (rng.choice([f" (keep every row of the first one; a row with no {cb} counts as a difference)",
                           f" (keep every row of {fa}, and treat rows missing from {fb} as differences)"]) if jt == "left" else "")
    hleft = f" (pehli file ki saari rows rakho, jiska {cb} na mile woh bhi difference hai)" if jt == "left" else ""
    tt = " (allow a 0.01 difference)" if tol else ""
    htt = " (0.01 tak ka farak chalega)" if tol else ""
    el = rng.choice(["; otherwise just log that everything matches", ", else log that it all matched"]) if els else ""
    hel = "; warna log karo ki sab match hai" if els else ""
    core = pick(rng, [
        f"reconcile {saida} against {saidb}: match rows on {key}{lefttxt}, compare {ca} with {cb}{tt}, {wtxt}{el}",
        f"join {saida} and {saidb} on the {key} column{lefttxt}, find the rows where {ca} is not equal to {cb}{tt}, and {wtxt}{el}",
        f"compare {saida} with {saidb} by {key}{lefttxt}. any row where {ca} and {cb} don't match is a difference{tt}; {wtxt}{el}",
        f"match {saida} to {saidb} using {key}{lefttxt} and check {ca} vs {cb}{tt}; {wtxt}{el}"])
    hing = [f"{A.short} aur {Bs.short} ko {key} pe match karo{hleft}, jahan {ca} aur {cb} alag hai{htt} woh rows nikalo; {htxt}{hel}"]
    return say(core, rng, hing, lits), b.flow(f"Reconcile {fa} and {fb}", steps + A.closers + Bs.closers)


def f_reconcile_lookup(B, rng):
    """Per row of the first source, look the key up in the second: not found -> an 'Missing' issue, found but the
    amounts differ (number/compare) -> a 'Mismatch' issue (elseIf). The issues list becomes a table that is written
    and emailed only when it is not empty."""
    b = B()
    things, fa, fb, key, ca, cb, tos = rng.choice(RECON)
    d = _recon_dom(things)
    A = read_source(b, rng, d, ("csv", "excel", "db"), "first", fa)
    Bs = read_source(b, rng, d, ("csv", "excel"), "second", fb, avoid_sheet=A.sheet)
    saida, saidb = A.said, Bs.said
    look = b.s("ooa.datatable/lookup", f"Find the {key} in {fb}", {"table": "$second", "column": key, "value": fld(key), "return_column": cb},
               {"value": "other_value", "found": "found"})
    b.local("issues", "List")
    init = b.s("core/set", "Start an empty list", {"variable": "issues", "value": []})
    miss = b.s("ooa.list/add_item", "Note it as missing", {"list": "$issues", "item": {key: fld(key), ca: fld(ca), "Issue": "Missing"}}, {"list": "issues"})
    bad = b.s("ooa.list/add_item", "Note the mismatch", {"list": "$issues", "item": {key: fld(key), ca: fld(ca), cb: "$other_value", "Issue": "Mismatch"}},
              {"list": "issues"})
    tol = rng.random() < 0.35
    cargs = {"value": fld(ca), "operator": "not_equal", "other": "$other_value"}
    if tol:
        cargs["tolerance"] = 0.01
    node = b.if_("not $found", [miss], f"If the {key} is not in {fb}")
    node["elseIf"] = [{"condition": {"condition": "ooa.number/compare", "args": cargs}, "children": [bad]}]
    if rng.random() < 0.4:
        node["else"] = [b.log(f"{tpl(key)} matches", "Log the match", "debug")]
    lp = b.loop("$rows", "row", [look, node], f"For each row of {fa}", "Dictionary")
    tbl = b.s("ooa.datatable/from_records", "Make a table of the issues", {"records": "$issues"}, {"table": "issue_table"})
    empty = {"condition": "ooa.datatable/is_empty", "args": {"table": "$issue_table"}}
    outk = rng.choice(["csv", "xlsx"])
    lits = [key, ca, cb, "Missing", "Mismatch", A.sheet, Bs.sheet, fa, fb] + A.names + Bs.names
    if outk == "csv":
        op_ = b.inp("exceptions_csv", "The CSV file for the exceptions.", ext="csv")
        wr = [b.s("ooa.csv/write", "Write the exceptions", {"table": "$issue_table", "path": op_})]
        wsay = rng.choice(["an exceptions CSV", "a CSV"])
        hsay = "ek CSV"
    else:
        op_, wr, sheet = excel_out(b, rng, "issue_table", "exceptions_workbook", "The Excel file for the exceptions.",
                                   ("Exceptions", "Issues"))
        wsay = rng.choice(["a new Excel exceptions file", "a new xlsx"]) + (f" (sheet {sheet})" if sheet else "")
        hsay = "ek nayi Excel file" + (f" ({sheet} sheet)" if sheet else "")
        lits.append(sheet)
    who, var, desc = recipient(rng, tos)
    send = b.s("ooa.email/send", f"Send the exceptions to {who}", outgoing(b, rng, {"to": b.inp(var, desc),
                                                                                    "subject": f"{things.capitalize()} exceptions",
                                                                                    "attachments": [op_]}))
    fin = b.if_(empty, [b.log("Everything matched, nothing to send", "Log a clean run")], "If there are no exceptions", wr + [send])
    steps = A.steps + Bs.steps + [records(b, "first"), init, lp, tbl, fin] + A.closers + Bs.closers
    tt = " (a difference up to 0.01 is fine)" if tol else ""
    htt = " (0.01 tak ka farak chalega)" if tol else ""
    core = pick(rng, [
        f"take every row in {saida} and look up its {key} in {saidb}: if it is not there mark it Missing, if {ca} differs from {cb}{tt} mark it Mismatch; write those to {wsay} and email {who}, unless there are no exceptions",
        f"check each {key} of {saida} against {saidb}. missing ones and ones where {ca} is not the same as {cb}{tt} go into {wsay}, which is emailed to {who} only if there are any",
        f"go row by row through {saida}, find the same {key} in {saidb} and compare {ca} to {cb}{tt}; list missing and mismatched rows in {wsay} and send it to {who} if the list isn't empty",
        f"reconcile {saida} with {saidb} on {key}: flag rows missing from {fb} and rows where {ca} and {cb} disagree{tt}, save them to {wsay}, email {who} when there's at least one"])
    hing = [f"{A.short} ki har row ka {key} {Bs.short} me dhoondo; na mile to Missing, {ca} aur {cb} alag ho{htt} to Mismatch. "
            f"yeh rows {hsay} me daalo aur agar koi hai to {hname(who)} ko mail karo"]
    return say(core, rng, hing, lits), b.flow(f"Check {fa} against {fb}", steps)


FAMILIES = {
    "threshold_email": (f_threshold_email, 1.3),
    "status_folder": (f_status_folder, 0.9),
    "overdue_reminder": (f_overdue_reminder, 1.1),
    "days_remaining": (f_days_remaining, 1.0),
    "build_output_table": (f_build_output_table, 1.2),
    "mark_cells": (f_mark_cells, 0.9),
    "reconcile_join": (f_reconcile_join, 0.9),
    "reconcile_lookup": (f_reconcile_lookup, 0.8),
}
