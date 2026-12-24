"""Document Automation (DocFlow) from an agent: send documents to a named process, wait for reading / review, take the
fields, tables and confidence that come back, and act on them.

Teaches: ooa.documents/send with the process named word for word in the request (wait when the fields are used at
once), wait_for_document until read / reviewed with a timeout computed from the hours the request gives, branches on
the real status values (success / validation / invalid / failed; validated after a review), fields read as
$data.Total with the field names the request states, tables.Items for line items, confidence per field against a
threshold from the request, list_finished -> loop over document_ids -> get_result -> register -> mark_collected with
the same collector name, download with the kind the request asks for (delete_after only when asked), update_result
with a correction rule from the request, and email intake (save the PDF attachments, send each one to the process).
A register table is made with datatable/create_table before a loop and written after it (Excel through the excel
actions, or CSV). A file is moved to <folder>/<its name> (get_name first; a bare folder target fails or renames it).
validation (read, waiting for a reviewer) is never treated as unreadable; wait_for_document throws DOCS.WAIT_TIMEOUT
rather than returning a status, so a timeout is only promised to be handled when a try catches it."""
import re

import ooa_reward as R
from gen_targeted import pick, style, snake
from dataflow_families import format_phrases as FP   # OOA_DISJOINT_FORMATS (off: not read)

# ------------------------------------------------------------------------------------------------------------ slots

PROCS = [
    dict(name="Supplier Invoices", docs="supplier invoices", one="invoice", party="Vendor", num="Total", ref="InvoiceNo",
         fields=["Vendor", "Total", "Date", "Currency", "InvoiceNo", "GSTIN", "DueDate", "Tax"],
         tables=["Items", "LineItems", "Lines"], lims=[25000, 50000, 100000, 200000, 500000],
         folders=["Invoices", "AP Scans", "Incoming Invoices", "Vendor Bills", "Scans"],
         people=["the AP team", "the accounts team", "my manager", "Priya", "the finance controller"], bind="inv"),
    dict(name="Expense Claims", docs="expense claims", one="claim", party="Employee", num="Amount", ref="ClaimId",
         fields=["Employee", "Amount", "Date", "Category", "Merchant", "ClaimId", "Currency"],
         tables=["Lines", "Receipts", "Expenses"], lims=[2000, 5000, 10000, 25000],
         folders=["Expense Claims", "Claims", "Receipts", "Travel Claims"],
         people=["the payroll team", "my manager", "the HR team", "Rahul", "the finance team"], bind="claim"),
    dict(name="Purchase Orders", docs="purchase orders", one="PO", party="Supplier", num="Total", ref="PONumber",
         fields=["Supplier", "Total", "PONumber", "Date", "Buyer", "Currency"],
         tables=["Items", "Lines", "OrderLines"], lims=[50000, 100000, 250000, 1000000],
         folders=["Purchase Orders", "PO Scans", "Procurement", "Incoming POs"],
         people=["procurement", "the purchase manager", "my manager", "John"], bind="po"),
    dict(name="Delivery Notes", docs="delivery notes", one="delivery note", party="Supplier", num="Quantity",
         ref="NoteNumber", fields=["Supplier", "NoteNumber", "Date", "PONumber", "Quantity", "Vehicle"],
         tables=["Items", "Packages", "Lines"], lims=[100, 500, 1000, 5000],
         folders=["Delivery Notes", "Stores", "GRN Scans", "Dispatch"],
         people=["the stores team", "the warehouse lead", "procurement", "Rahul"], bind="note"),
    dict(name="KYC Forms", docs="KYC forms", one="KYC form", party="Name", num=None, ref="PAN",
         fields=["Name", "PAN", "DOB", "Address", "Phone", "Email"], tables=[], lims=[],
         folders=["KYC", "Onboarding", "New Customers", "KYC Scans"],
         people=["the compliance team", "the onboarding desk", "my manager", "Priya"], bind="kyc"),
    dict(name="Insurance Claims", docs="insurance claims", one="claim", party="Claimant", num="Amount", ref="PolicyNo",
         fields=["PolicyNo", "Claimant", "Amount", "Date", "Hospital", "ClaimType"],
         tables=["Bills", "Charges", "Items"], lims=[50000, 100000, 200000, 500000],
         folders=["Claims", "Insurance Claims", "Hospital Bills", "Claim Scans"],
         people=["the claims desk", "the claims manager", "my manager", "John"], bind="claim"),
    dict(name="Utility Bills", docs="utility bills", one="bill", party="Provider", num="Amount", ref="AccountNo",
         fields=["Provider", "AccountNo", "Amount", "DueDate", "Period", "Currency"],
         tables=["Charges", "Lines"], lims=[5000, 10000, 50000, 100000],
         folders=["Utility Bills", "Bills", "Facilities", "Electricity Bills"],
         people=["the facilities team", "the accounts team", "my manager", "Priya"], bind="bill"),
    dict(name="Bank Statements", docs="bank statements", one="statement", party="Bank", num="ClosingBalance",
         ref="AccountNo", fields=["Bank", "AccountNo", "Period", "OpeningBalance", "ClosingBalance"],
         tables=["Transactions", "Entries"], lims=[100000, 500000, 1000000],
         folders=["Bank Statements", "Statements", "Treasury"],
         people=["the treasury team", "the accounts team", "my manager", "the auditors"], bind="stmt"),
]
PROC_ALIASES = {"Supplier Invoices": ["Vendor Invoices", "AP Invoices"], "Expense Claims": ["Employee Expenses"],
                "Purchase Orders": ["PO Intake"], "KYC Forms": ["Customer KYC"], "Insurance Claims": ["Health Claims"],
                "Delivery Notes": ["Goods Receipts"], "Utility Bills": ["Bills Payable"], "Bank Statements": ["Statements"]}
PAYABLE = {"Supplier Invoices", "Expense Claims", "Purchase Orders", "Insurance Claims", "Utility Bills"}
REVIEW = ["Review", "To Check", "Needs Review", "Manual Check", "Check"]
FAILED = ["Failed", "Rejected", "Errors", "Unreadable", "Not Read"]
DONE = ["Processed", "Done", "Posted", "Archive", "Completed"]
REG_SHEETS = ["Register", "Posted", "Results", "Extracted", "Data", "Collected", "Summary", "Documents"]
ITEM_SHEETS = ["Line Items", "Items", "Lines", "Results", "Data", "Extracted"]
PAY_SHEETS = ["Payments", "Payment List", "To Pay", "Data"]
OUT_SHEETS = sorted(set(REG_SHEETS) | set(ITEM_SHEETS) | set(PAY_SHEETS))
TRACK_SHEETS = ["Tracker", "Register", "Approved", "Log", "Sheet1", "Entries", "Payments"]
COLLECTORS = ["AP Bot", "Finance Bot", "month-end-agent", "ERP Loader", "claims-bot", "Night Collector", "Posting Agent",
              "sap-sync", "Register Bot"]
FILE_COLS = ["File", "File Name", "Source File", "Document"]
KINDS = [("pdf", "PDFs", "PDF"), ("pdf", "PDF files", "PDF"), ("pdf", "scanned PDFs", "PDF"), ("jpg", "JPG scans", "JPG"),
         ("png", "PNG images", "PNG"), ("tif", "TIFF scans", "TIFF")]
DESCS = {}


def proc(rng, need=None, only=None):
    ps = [p for p in PROCS if (not need or all(p.get(k) for k in need)) and (not only or p["name"] in only)]
    p = dict(rng.choice(ps))
    p["base"] = p["name"]
    if rng.random() < 0.12:                       # some teams name the process differently
        p["name"] = rng.choice(PROC_ALIASES[p["name"]])
    return p


def who_of(rng, p):
    w = rng.choice(p["people"])
    var = snake(w.replace("the ", "").replace("my ", "")) + "_email"
    return w, var, f"Email address of {w.replace('the ', '').replace('my ', 'your ')}."


def flist(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def pick_fields(rng, p, k=None, must=()):
    k = k or rng.choice([2, 2, 3, 3, 4])
    rest = [f for f in p["fields"] if f not in must]
    return list(must) + rng.sample(rest, min(k - len(must), len(rest)))


def hours_phrase(rng, h):
    return pick(rng, [f"{h} hour{'s' if h > 1 else ''}", f"up to {h} hour{'s' if h > 1 else ''}",
                      f"a maximum of {h} hour{'s' if h > 1 else ''}"])


# ------------------------------------------------------------------------------------------------- request styling

SCHED = re.compile(r"\b(every (morning|day|evening|night|week|weekday|monday|friday|month|hour|quarter)|"
                   r"each (morning|day|week|month)|(run|do) (it|this) (daily|weekly|monthly)|"
                   r"har (subah|din|roz|hafte|mahine)|roz (subah|sham))\b", re.I)


def _lits(flow, acc):
    """Every literal the flow carries (process, collector, sheet, folder words, column names): kept exactly."""
    def grab(v):
        if isinstance(v, str):
            if "$" not in v:
                acc.add(v)
        elif isinstance(v, dict):
            for k, x in v.items():
                acc.add(k)
                grab(x)
        elif isinstance(v, list):
            for x in v:
                grab(x)
    for s in R.walk(flow["steps"]):
        grab(s.get("args") or {})
    return acc


def finish(core, hing, flow, lits=()):
    """style() with the literals protected from typos / lowercasing and no schedule wording."""
    words = {x for x in _lits(flow, set(lits)) if isinstance(x, str) and len(x.strip()) > 1}
    words |= VOCAB
    words = sorted(words, key=len, reverse=True)
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9_])")
    keep = []

    def rep(m):
        keep.append(m.group(0))
        return f"§{len(keep) - 1}§"
    c, hs = pat.sub(rep, core), [pat.sub(rep, h) for h in (hing if isinstance(hing, list) else [hing])]
    r = None
    for _ in range(12):
        r = style(c, rng_holder[0], hs)
        if not SCHED.search(r):
            break
    else:
        r = c[0].upper() + c[1:] + "."
    return re.sub(r"§(\d+)§", lambda m: keep[int(m.group(1))], r), flow


rng_holder = [None]
VOCAB = ({p["name"] for p in PROCS} | {a for v in PROC_ALIASES.values() for a in v} | set(REVIEW) | set(FAILED) | set(DONE)
         | set(OUT_SHEETS) | set(TRACK_SHEETS) | set(COLLECTORS) | set(FILE_COLS) | {"Document ID", "Reviewed By", "Source File"}
         | {x for p in PROCS for k in ("fields", "tables", "folders") for x in p[k]}
         | {w for p in PROCS for w in p["people"] if w[0].isupper()}
         | {"Results", "DocFlow Exports", "Extracted", "Downloads", "Document Results", "JSON Results", "CSV Results",
            "Inbox", "Invoices", "Claims", "Scans", "Documents", "Accounts", "Document Automation"})


# --------------------------------------------------------------------------------------------------------- helpers

def send(b, p, path, wait, out, desc=None, version=None):
    args = {"process": p["name"], "path": path, "wait": wait}
    if version:
        args["process_version"] = version
    return b.s("ooa.documents/send", desc or f"Send it to the {p['name']} process", args, out)


def writer(b, rng, table, base, kind=None, sheets=REG_SHEETS, what="it"):
    """Write a table to a new file. `what` names the table in the wording ("it", "the Items table", ...).
    Returns (steps, path var, english, hinglish)."""
    kind = kind or rng.choice(["xlsx", "xlsx", "csv", "file_csv"])
    tw = "the table" if what == "it" else what
    if kind == "xlsx":
        sh = rng.choice(sheets)
        pth = b.inp(base + "_workbook", "The Excel workbook to create.", ext="xlsx")
        steps = [b.s("ooa.excel/create_workbook", "Create the workbook", {"path": pth, "sheet": sh, "overwrite": True}),
                 b.s("ooa.excel/write_table", f"Write the rows to the {sh} sheet",
                     {"table": table, "sheet": sh, "include_header": True}),
                 b.s("ooa.excel/save", "Save the workbook", {}),
                 b.s("ooa.excel/close", "Close the workbook", {})]
        return steps, pth, pick(rng, [f"write {what} to a new Excel workbook on a sheet named {sh}",
                                      f"save {what} as a new xlsx with the sheet {sh}",
                                      f"put {what} in a fresh Excel file, sheet {sh}"]), \
            f"nayi excel workbook ki {sh} sheet me likho"
    if kind == "csv":
        pth = b.inp(base + "_csv", "The CSV file to write.", ext="csv")
        st = [b.s("ooa.csv/write", "Write the CSV", {"table": table, "path": pth, "header": True})]
        if FP.on():
            return (st, pth) + FP.csv_write(rng, what)
        return st, pth, \
            pick(rng, [f"save {what} as a CSV", f"write {what} out to a csv file", f"export {what} to a CSV"]), "csv file me save karo"
    pth = b.inp(base + "_file", "The CSV file to write.", ext="csv")
    st = [b.s("ooa.datatable/write_to_file", "Save the table as CSV", {"table": table, "path": pth, "format": "csv"})]
    if FP.on():
        return (st, pth) + FP.table_file(rng, tw)
    return st, \
        pth, pick(rng, [f"save {tw} to a csv file", f"write {tw} to a file in CSV format"]), "csv file me likho"


def append_row(b, rng, values, base, label="register", cols=None):
    """Add one row to an existing register (cols: the wording of the values, default their names).
    Returns (steps, english, hinglish)."""
    cols = cols or flist(list(values))
    if rng.random() < 0.5:
        sh = rng.choice(TRACK_SHEETS)
        pth = b.inp(base + "_tracker", "The existing Excel tracker.", ext="xlsx")
        steps = [b.s("ooa.excel/open", "Open the tracker", {"path": pth}),
                 b.s("ooa.excel/get_all_cells", f"Read the {sh} sheet", {"sheet": sh, "header": True}, {"table": "tracker"}),
                 b.s("ooa.datatable/add_row", "Add the new row", {"table": "$tracker", "values": values}, {"table": "tracker"}),
                 b.s("ooa.excel/write_table", f"Write the {sh} sheet back",
                     {"table": "$tracker", "sheet": sh, "include_header": True}),
                 b.s("ooa.excel/close", "Save and close the tracker", {"save": True})]
        return steps, pick(rng, [f"add a row ({cols}) to the {sh} sheet of the {label} workbook",
                                 f"append {cols} as a new row on the {sh} sheet of our {label} Excel file"]), \
            f"{label} excel ki {sh} sheet me ek row ({cols}) jodo"
    pth = b.inp(base + "_csv", f"The existing {label} CSV.", ext="csv")
    steps = [b.s("ooa.datatable/from_records", "Make the row", {"records": [values]}, {"table": "row"}),
             b.s("ooa.csv/write", f"Append the row to the {label}", {"table": "$row", "path": pth, "append": True,
                                                                      "header": False})]
    return steps, pick(rng, [f"append a row with {cols} to the {label} CSV", f"add {cols} as a line in the {label} csv"]), \
        f"{label} csv me {cols} wali row add karo"


def mailer(b, rng, p, subject, body, attach=None):
    w, var, desc = who_of(rng, p)
    b.inp(var, desc)
    args = {"to": "$" + var, "subject": subject, "body": body}
    if attach:
        args["attachments"] = [attach]
    return b.s("ooa.email/send", f"Email {w}", args), w


def into(b, rng, src, fvar, desc, name="$doc_name"):
    """file/move of ONE file into a folder: the target is <folder>\\<file name> (a bare folder target would stop with
    FILE.EXISTS when the folder is there, or rename the file to the folder's name when it is not). The caller gets the
    name with file/get_name first. Returns (step, english, hinglish) - the wording says keep both when it is set."""
    args = {"source": src, "target": "${" + fvar[1:] + "}\\${" + name[1:] + "}"}
    if rng.random() < 0.4:
        args["keep_both"] = True
        return b.s("ooa.file/move", desc, args), \
            pick(rng, [" (keep both if a file of that name is already there)", ", keeping both if the name is taken"]), \
            " (same naam ki file pehle se ho to dono rakho)"
    return b.s("ooa.file/move", desc, args), "", ""


def get_name(b, src, out="doc_name"):
    return b.s("ooa.file/get_name", "Get the file name", {"path": src}, {"name": out})


def vals(fields, bind, extra=None):
    v = dict(extra or {})
    for f in fields:
        v[f] = f"${bind}.{f}"
    return v


# ------------------------------------------------------------------------------------------------------- families

def f_send_folder_register(B, rng):
    """file/list -> create_table -> loop: send(wait) -> if success add_row / elif validation review / else failed ->
    write the register -> log counts."""
    b = B()
    p = proc(rng)
    folder = rng.choice(p["folders"])
    ext, kw, hk = rng.choice(KINDS)
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    fields = pick_fields(rng, p)
    fc = rng.choice(FILE_COLS)
    bind = p["bind"]
    logtot = rng.random() < 0.5
    lst = b.s("ooa.file/list", f"List the {kw}", {"folder": fv, "pattern": f"*.{ext}"},
              {"files": "docs", **({"count": "doc_count"} if logtot else {})})
    mk = b.s("ooa.datatable/create_table", "Start the register", {"columns": [fc] + fields}, {"table": "register"})
    use_nr = rng.random() < 0.3
    version = rng.choice([2, 3, 4, 5]) if rng.random() < 0.12 else None
    sout = {"status": "status", "fields": bind}
    if use_nr:
        sout["needs_review"] = "needs_review"
    counting = rng.random() < 0.5
    steps = [lst, mk]
    if counting:
        b.local("to_review", "List")
        b.local("not_read", "List")
        steps += [b.s("core/set", "Start the list of files for review", {"variable": "to_review", "value": []}),
                  b.s("core/set", "Start the list of failed files", {"variable": "not_read", "value": []})]
    ok = [b.s("ooa.datatable/add_row", "Add the document to the register",
              {"table": "$register", "values": vals(fields, bind, {fc: "$doc_name"})}, {"table": "register"})]
    # review branch
    rmode = rng.choice(["move", "move", "log", "mail"])
    if rmode == "move":
        rf = rng.choice(REVIEW)
        rv = b.inp(snake(rf) + "_folder", f"The {rf} folder.")
        mvs, kbw, hkb = into(b, rng, "$doc", rv, f"Move it to {rf}")
        rev = [mvs]
        rw = pick(rng, [f"move the file to the {rf} folder", f"put it in the {rf} folder"]) + kbw
        hrw = f"file ko {rf} folder me move karo{hkb}"
    elif rmode == "log":
        rev = [b.log("Needs review: ${doc}", "Log that it needs a review", "warning")]
        rw, hrw = "log a warning that it needs a review", "warning log karo ki review chahiye"
    else:
        st, w = mailer(b, rng, p, f"{p['name']}: document needs review",
                       "This document is waiting for a review in Document Automation: ${doc}")
        rev = [st]
        rw, hrw = f"email {w} that it needs a review", f"{w} ko mail karo ki review chahiye"
    # failed branch
    fmode = rng.choice(["move", "log"])
    if fmode == "move":
        ff = rng.choice(FAILED)
        fvv = b.inp(snake(ff) + "_folder", f"The {ff} folder.")
        mvs, kbw, hkb = into(b, rng, "$doc", fvv, f"Move it to {ff}")
        bad = [mvs, b.log("Could not read ${doc}: ${status}", "Log the failure", "error")]
        fw = pick(rng, [f"move it to the {ff} folder{kbw} and log an error", f"put it in {ff}{kbw} and write an error to the log"])
        hfw = f"{ff} folder me move karo{hkb} aur error log karo"
    else:
        bad = [b.log("Could not read ${doc}: ${status}", "Log the failure", "error")]
        fw, hfw = "log an error with the status", "status ke saath error log karo"
    if counting:
        rev.append(b.s("ooa.list/add_item", "Remember it for the count", {"list": "$to_review", "item": "$doc"}, {"list": "to_review"}))
        bad.append(b.s("ooa.list/add_item", "Remember the failure", {"list": "$not_read", "item": "$doc"}, {"list": "not_read"}))
    node = b.if_("$status == 'success'", ok, "If it was read and checked", bad)
    node["elseIf"] = [{"condition": "$needs_review" if use_nr else "$status == 'validation'", "children": rev}]
    body = [get_name(b, "$doc"), send(b, p, "$doc", True, sout, version=version), node]
    steps.append(b.loop("$docs", "doc", body, f"For each {kw[:-1] if kw.endswith('s') else kw}", "String"))
    steps.append(b.s("ooa.datatable/row_count", "Count the posted documents", {"table": "$register"}, {"count": "posted"}))
    ws, _, wen, whi = writer(b, rng, "$register", "register", what="the register")
    steps += ws
    msg = "Posted ${posted}" + (" of ${doc_count}" if logtot else "") + " documents"
    if counting:
        msg += ", ${len($to_review)} for review, ${len($not_read)} failed"
    steps.append(b.log(msg, "Log the counts"))
    cnt = pick(rng, ["log how many were posted", "log the counts"]) + (
        rng.choice([" out of the total", " and how many files there were"]) if logtot else "") + (
        ", how many went for review and how many failed" if counting else "")
    rvw = "if it needs a review" if not use_nr else "if a person needs to review it"
    vw = f" (only while the process is still on version {version})" if version else ""
    core = pick(rng, [
        f"go through the {kw} in the {folder} folder and send each one to the {p['name']} process in Document Automation, waiting for the result{vw}. "
        f"If it comes back success, add a row to a register with columns {flist([fc] + fields)}; {rvw}, {rw}; anything else (invalid, failed or not read in time), {fw}. "
        f"At the end {wen} and {cnt}",
        f"for every {hk} file in {folder}: read it with the {p['name']} process (wait for it){vw}, then success -> register row ({fc} plus {flist(fields)}), "
        f"needs review -> {rw}, anything else (invalid, failed, still processing) -> {fw}. Finally {wen}; {cnt}",
        f"send all the {kw} from {folder} to Document Automation ({p['name']} process) one by one and wait for each{vw}. Keep a register of the good ones "
        f"with {fc}, {flist(fields)}; {rvw} {rw}, otherwise (failed, invalid or not done in time) {fw}. After the loop {wen} and {cnt}"])
    hing = [f"{folder} folder ki saari {hk} files ko {p['name']} process me bhejo (result ka wait karo){vw}; success ho to register me row daalo "
            f"({fc}, {flist(fields)}), review chahiye to {hrw}, kuch aur ho (invalid, failed ya time pe read nahi hua) to {hfw}. End me register {whi} aur counts log karo"]
    return finish(core, hing, b.flow(f"{p['name']} folder to register", steps))


def f_send_wait_reviewed(B, rng):
    """send (no wait) -> wait_for_document until reviewed (timeout from hours) -> approved: append to tracker + move;
    invalid: email with reviewed_by; else log."""
    b = B()
    p = proc(rng)
    ext, kw, hk = rng.choice(KINDS)
    doc = b.inp(snake(p["one"]) + "_file", f"The {p['one']} to send ({hk}).", ext=ext)
    bind = p["bind"]
    h = rng.choice([1, 2, 3, 4, 6, 8, 12, 24])
    every = rng.choice([None, 60, 120, 300, 600])
    wargs = {"document_id": "$doc_id", "until": "reviewed", "timeout_seconds": h * 3600}
    if every:
        wargs["check_every_seconds"] = every
    fields = pick_fields(rng, p, rng.choice([2, 3]))
    add_by = rng.random() < 0.4
    values = vals(fields, bind)
    if add_by:
        values["Reviewed By"] = "$reviewer"           # last, the same order as the request lists it
    rej = rng.random() < 0.75
    wout = {"status": "status", "fields": bind}
    if add_by or rej:
        wout["reviewed_by"] = "reviewer"
    steps = [send(b, p, doc, False, {"document_id": "doc_id"}),
             b.s("ooa.documents/wait_for_document", f"Wait up to {h} h for the review", wargs, wout)]
    if len(steps) and rng.random() < 0.3:
        steps[1] = b.try_([steps[1]], [b.log("Not reviewed in time: ${error_message}", "Log the timeout", "warning"),
                                       b.s("core/stop", "Stop here", {})], "Wait for the review")
        to = rng.choice([f"; if nobody reviews it within {h} hours, log a warning and stop",
                         f" (if the wait runs out, log it and stop)"])
        hto = f"; {h} ghante me review na ho to warning log karke ruk jao"
    else:
        to = hto = ""
    ap, apen, aphi = append_row(b, rng, values, "approved", rng.choice(["tracker", "approved register"]),
                                cols=flist(fields + ["the reviewer's name (Reviewed By)"]) if add_by else None)
    mv = rng.random() < 0.55
    if mv:
        df = rng.choice(DONE)
        dv = b.inp(snake(df) + "_folder", f"The {df} folder.")
        mvs, kbw, hkb = into(b, rng, doc, dv, f"Move the file to {df}")
        ap += [get_name(b, doc), mvs]
        mvw, hmv = f", then move the file to the {df} folder{kbw}", f", phir file {df} folder me move karo{hkb}"
    else:
        mvw = hmv = ""
    ap.append(b.log(f"{p['one'][0].upper() + p['one'][1:]} approved and recorded", "Log the approval"))
    node = b.if_("$status == 'validated' or $status == 'success'", ap, "If it was approved")
    if rej:
        st, w = mailer(b, rng, p, f"{p['name']}: document rejected",
                       f"The {p['one']} you sent was rejected in review by ${{reviewer}}.")
        node["elseIf"] = [{"condition": "$status == 'invalid'", "children": [
            st, b.log("Rejected by ${reviewer}", "Log the rejection", "warning")]}]
        rjw = pick(rng, [f"if it was rejected (invalid), email {w} saying who rejected it and log it",
                         f"when the reviewer rejects it, mail {w} with the reviewer's name and write a warning to the log"])
        hrj = f"reject (invalid) ho to {w} ko reviewer ke naam ke saath mail karo aur log karo"
    else:
        rjw = hrj = ""
    if rng.random() < 0.5:
        node["else"] = [b.log("Review ended with status ${status}", "Log any other result", "warning")]
        ew, hew = "; anything else, log the status", "; kuch aur ho to status log karo"
    else:
        ew = hew = ""
    steps.append(node)
    ck = f", checking every {every} seconds" if every else ""
    hck = f", har {every} second me check karte hue" if every else ""
    # until=reviewed returns at once with success when the document needed no review: that counts as approved too
    nr = pick(rng, [" (or it needed no review at all)", " (or came back success without needing a review)"])
    core = pick(rng, [
        f"send the {p['one']} file to the {p['name']} process without waiting, then wait until a person has reviewed it, {hours_phrase(rng, h)}{ck}{to}. "
        f"If it was approved{nr}, {apen}{mvw}" + (f"; {rjw}" if rjw else "") + ew,
        f"push this {hk} to Document Automation ({p['name']}) and wait for the review to finish - give it {hours_phrase(rng, h)}{ck}{to}. "
        f"Approved{nr} -> {apen}{mvw}" + (f". {rjw[0].upper() + rjw[1:]}" if rjw else "") + ew])
    hing = [f"{p['one']} file ko {p['name']} process me bhejo, bina wait kiye, phir review hone tak {h} ghante wait karo{hck}{hto}. "
            f"Approve ho (ya review ki zarurat hi na pade) to {aphi}{hmv}" + (f"; {hrj}" if hrj else "") + hew]
    return finish(core, hing, b.flow(f"{p['name']} review", steps), ["Reviewed By"])


def f_collect_finished(B, rng):
    """list_finished(process, collector) -> if count > 0: create_table -> loop ids: get_result -> add_row -> write ->
    mark_collected (same collector) -> email the file; else log."""
    b = B()
    p = proc(rng)
    bind = p["bind"]
    coll = rng.choice(COLLECTORS) if rng.random() < 0.75 else None
    rev = rng.random() < 0.4
    largs = {"process": p["name"]}
    if coll:
        largs["collector"] = coll
    if rev:
        largs["reviewed_only"] = True
    lim = rng.choice([25, 50, 200]) if rng.random() < 0.2 else None
    if lim:
        largs["limit"] = lim
    fields = pick_fields(rng, p)
    by = rng.random() < 0.4
    # finished = success, validated or invalid: a rejected (invalid) document is either skipped or marked by a Status column
    skip = rng.random() < 0.6
    cols = ["Document ID"] + fields + (["Reviewed By"] if by else []) + ([] if skip else ["Status"])
    gout = {"status": "status", "fields": bind}
    if by:
        gout["reviewed_by"] = "reviewer"
    v = vals(fields, bind, {"Document ID": "$doc_id"})
    if by:
        v["Reviewed By"] = "$reviewer"
    if not skip:
        v["Status"] = "$status"
    lst = b.s("ooa.documents/list_finished", f"List the finished {p['name']} documents", largs, {"document_ids": "doc_ids", "count": "doc_count"})
    add = b.s("ooa.datatable/add_row", "Add it to the table", {"table": "$collected", "values": v}, {"table": "collected"})
    if skip:
        add = b.if_("$status == 'invalid'", [b.log("Skipped ${doc_id}: rejected in review", "Log the rejected document", "warning")],
                    "If a reviewer rejected it", [add])
    loop = b.loop("$doc_ids", "doc_id", [
        b.s("ooa.documents/get_result", "Get the document's result", {"document_id": "$doc_id"}, gout), add],
        "For each finished document", "String")
    sw = pick(rng, ["; leave out the ones a reviewer rejected (invalid) and log a warning for each",
                    " - skip rejected (invalid) documents, logging them"]) if skip else \
        pick(rng, [" (with a Status column so rejected ones stand out)", ", including each one's Status"])
    hsw = " - reject (invalid) wale chhod do aur unki warning log karo" if skip else " (Status column ke saath)"
    ws, pth, wen, whi = writer(b, rng, "$collected", "collected", what="the table")
    margs = {"document_ids": "$doc_ids"}
    if coll:
        margs["collector"] = coll
    logm = rng.random() < 0.5
    then = [b.s("ooa.datatable/create_table", "Start the table", {"columns": cols}, {"table": "collected"}), loop] + ws + [
        b.s("ooa.documents/mark_collected", "Mark them collected", margs, {"marked": "marked"} if logm else None)]
    mail = rng.random() < 0.7
    if mail:
        st, w = mailer(b, rng, p, f"{p['name']} results", "Attached are the documents collected from Document Automation.", pth)
        then.append(st)
        mw, hmw = pick(rng, [f", then email the file to {w} as an attachment", f" and send that file to {w}"]), f" aur file {w} ko mail karo"
    else:
        mw = hmw = ""
    then.append(b.log("Collected ${marked} documents" if logm else "Collected ${doc_count} documents", "Log the count"))
    steps = [lst, b.if_("$doc_count > 0", then, "If there is anything to collect",
                        [b.log("Nothing to collect", "Log that there was nothing")])]
    cw = f" as {coll}" if coll else ""
    hcw = f" ({coll} naam se)" if coll else ""
    rw = " (only the ones a person has reviewed)" if rev else ""
    lw = f", at most {lim}" if lim else ""
    core = pick(rng, [
        f"collect the finished documents of the {p['name']} process{rw}{lw}{cw}: for each one get the result and put {flist(cols)} in a table{sw}, {wen}, mark them collected{cw}{mw}, and log how many. If there is nothing to collect, just log 'nothing to collect'",
        f"pick up what Document Automation has finished for {p['name']}{rw}{lw}, using the collector name {coll or 'default'}; if there are any, build a table with columns {flist(cols)} from each document's result{sw}, {wen}, mark them as collected{mw}, then log the count - otherwise log that there is nothing",
        f"check the {p['name']} process for finished documents{rw}{lw}{cw}. When there are some, read each result ({flist(cols)}){sw}, {wen}, mark them collected{cw}{mw} and log it; when there are none, log nothing to collect"])
    if not coll:
        core = core.replace(", using the collector name default", "")
    hing = [f"{p['name']} process ke finished documents{' (sirf reviewed)' if rev else ''} uthao{hcw}; agar kuch hai to har document ka result lekar {flist(cols)} ki table banao{hsw}, {whi}, unhe collected mark karo{hmw} aur count log karo; kuch na ho to 'nothing to collect' log karo"]
    return finish(core, hing, b.flow(f"Collect {p['name']}", steps), cols)


def f_line_items(B, rng):
    """send -> wait_for_document / get_result -> tables.<Name> -> write; or a folder: tag each doc's items with the file
    name and merge them."""
    b = B()
    p = proc(rng, need=["tables"])
    tn = rng.choice(p["tables"])
    if rng.random() < 0.5:
        ext, kw, hk = rng.choice(KINDS)
        doc = b.inp(snake(p["one"]) + "_file", f"The {p['one']} ({hk}).", ext=ext)
        how = rng.choice(["wait_doc", "send_wait"])
        if how == "wait_doc":
            steps = [send(b, p, doc, False, {"document_id": "doc_id"}),
                     b.s("ooa.documents/wait_for_document", "Wait until it is read", {"document_id": "$doc_id", "until": "read"},
                         {"tables": "doc_tables"})]
            hw = "wait until it is read"
        else:
            steps = [send(b, p, doc, True, {"document_id": "doc_id"}),
                     b.s("ooa.documents/get_result", "Get the full result", {"document_id": "$doc_id"}, {"tables": "doc_tables"})]
            hw = "wait for it, then get the full result"
        cnt = rng.random() < 0.5
        if cnt:
            steps.append(b.s("ooa.datatable/row_count", f"Count the {tn} rows", {"table": f"$doc_tables.{tn}"}, {"count": "lines"}))
        ws, _, wen, whi = writer(b, rng, f"$doc_tables.{tn}", "items", sheets=ITEM_SHEETS, what="@W@")
        steps += ws
        if cnt:
            steps.append(b.log(f"Saved ${{lines}} {tn} rows", "Log the row count"))
        cw = ", and log how many lines there were" if cnt else ""
        core = pick(rng, [
            f"send the {p['one']} ({hk}) to the {p['name']} process, {hw}, take the {tn} table out of the result and {wen.replace('@W@', 'it')}{cw}",
            f"use Document Automation ({p['name']}) to read this {p['one']} - {hw} - then {wen.replace('@W@', f'the {tn} table')}{cw}",
            f"get the line items (the {tn} table) of the {p['one']} file from the {p['name']} process and {wen.replace('@W@', 'them')}{cw}"])
        hing = [f"{p['one']} file ko {p['name']} process me bhejo, read hone ka wait karo, result ki {tn} table nikalo aur {whi}{' aur lines ki ginti log karo' if cnt else ''}"]
        return finish(core, hing, b.flow(f"{p['name']} {tn}", steps), [tn])
    folder = rng.choice(p["folders"])
    ext, kw, hk = rng.choice(KINDS)
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    b.local("item_tables", "List")
    sc = rng.choice(["Source File", "File", "Document"])
    # a document that failed (or has no such table) must not stop the folder: only tag the ones that were read
    tag = [b.s("ooa.file/get_name", "Get the file name", {"path": "$doc"}, {"name": "doc_name"}),
           b.s("ooa.datatable/insert_column", f"Add the {sc} column",
               {"table": f"$doc_tables.{tn}", "name": sc, "default_value": "$doc_name", "position": 0}, {"table": "tagged"}),
           b.s("ooa.list/add_item", "Keep this document's lines", {"list": "$item_tables", "item": "$tagged"}, {"list": "item_tables"})]
    body = [send(b, p, "$doc", False, {"document_id": "doc_id"}),
            b.s("ooa.documents/wait_for_document", "Wait until it is read", {"document_id": "$doc_id", "until": "read"},
                {"status": "status", "tables": "doc_tables"}),
            b.if_(f"($status == 'success' or $status == 'validation') and not isEmpty($doc_tables.{tn})", tag,
                  "If it was read and has the table",
                  [b.log(f"No {tn} from ${{doc}} (${{status}})", "Log the skipped document", "warning")])]
    gw = pick(rng, [f" (skip, with a warning in the log, any file that was not read - failed or invalid - or has no {tn} table)",
                    f"; a file that fails to read or has no {tn} table is skipped with a warning"])
    hgw = f" (jo file read na ho ya jisme {tn} table na ho use warning ke saath chhod do)"
    lp = b.loop("$docs", "doc", body, "For each document", "String")
    err = hr = ""
    if rng.random() < 0.3:
        lp = b.try_([lp], [b.log("Stopped: ${error_message}", "Log the error", "error")], "Read the documents")
        err, hr = " If anything fails, log the error.", " Kuch fail ho to error log karo."
    logc = rng.random() < 0.6
    steps = [b.s("core/set", "Start an empty list of tables", {"variable": "item_tables", "value": []}),
             b.s("ooa.file/list", f"List the {kw}", {"folder": fv, "pattern": f"*.{ext}"},
                 {"files": "docs", **({"count": "doc_count"} if logc else {})}), lp,
             b.s("ooa.datatable/merge", "Stack all the line items", {"tables": "$item_tables"}, {"table": "all_items"})]
    ws, _, wen, whi = writer(b, rng, "$all_items", "line_items", sheets=ITEM_SHEETS)
    steps += ws
    if logc:
        steps.append(b.log("Merged line items from ${doc_count} documents", "Log how many documents"))
    lw = " and log how many documents were read" if logc else ""
    core = pick(rng, [
        f"for each of the {kw} in {folder}, send it to the {p['name']} process, wait until it is read and take its {tn} table{gw}; add a {sc} column with the file name at the front, merge all of them into one table and {wen}{lw}.{err}",
        f"collect the line items ({tn}) of every {hk} in the {folder} folder via Document Automation ({p['name']}){gw}, tag each row with a {sc} column holding the file name, then combine them and {wen}{lw}.{err}"])
    hing = [f"{folder} folder ki har {hk} file ko {p['name']} process me bhejo, read hone ka wait karo, uski {tn} table lo{hgw}, aage {sc} column me file ka naam daalo, sab ko jodo aur {whi}{' aur kitne documents hue log karo' if logc else ''}.{hr}"]
    return finish(core, hing, b.flow(f"{p['name']} line items from {folder}", steps), [tn, sc])


def f_confidence_gate(B, rng):
    """send -> wait_for_document(read) -> if confidence.<Field> < threshold: email the file / move to a check folder,
    else post to the register."""
    b = B()
    p = proc(rng)
    bind = p["bind"]
    th = rng.choice([0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
    key = p["num"] or p["ref"]
    two = rng.random() < 0.3
    key2 = rng.choice([f for f in p["fields"] if f != key]) if two else None
    cond = f"$conf.{key} < {th}" + (f" or $conf.{key2} < {th}" if two else "")
    kw_ = f"{key} or {key2}" if two else key
    pct = f" ({int(round(th * 100))}%)" if rng.random() < 0.4 else ""
    fields = pick_fields(rng, p, rng.choice([2, 3]), must=[key])
    folder_mode = rng.random() < 0.5
    ext, kw, hk = rng.choice(KINDS)
    if folder_mode:
        folder = rng.choice(p["folders"])
        fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
        doc = "$doc"
    else:
        doc = b.inp(snake(p["one"]) + "_file", f"The {p['one']} ({hk}).", ext=ext)
    sg = rng.random() < 0.5                       # check the status before trusting the confidence
    read = [send(b, p, doc, False, {"document_id": "doc_id"}),
            b.s("ooa.documents/wait_for_document", "Wait until it is read", {"document_id": "$doc_id", "until": "read"},
                {**({"status": "status"} if sg else {}), "fields": bind, "confidence": "conf"})]

    def gate(node, what):
        if not sg:
            return node
        return b.if_("$status == 'success' or $status == 'validation'", [node], "If it was read",
                     [b.log(f"Could not read {what}: ${{status}}", "Log that it could not be read", "error")])
    # wait_for_document throws DOCS.WAIT_TIMEOUT when time runs out (no status comes back): the status gate covers
    # failed / invalid only; a timeout is caught by the try of the folder variant (tw) or stops the run
    sgw = pick(rng, ["; if it could not be read at all (failed or invalid), log an error instead",
                     "; when reading fails (anything but success or waiting for validation), just log an error"]) if sg else ""
    hsg = "; read hi na ho (failed ya invalid) to error log karo" if sg else ""
    lowm = rng.choice(["mail", "move"])
    if lowm == "mail":
        st, w = mailer(b, rng, p, f"Please check this {p['one']}",
                       f"Document Automation is not sure about {kw_}. Please check the attached file.", doc)
        low = [st]
        lw, hlw = f"email the file to {w} to check by hand", f"file {w} ko check karne ke liye mail karo"
    else:
        cf = rng.choice(REVIEW)
        cv = b.inp(snake(cf) + "_folder", f"The {cf} folder.")
        mvs, kbw, hkb = into(b, rng, doc, cv, f"Move it to {cf}")
        low = ([] if folder_mode else [get_name(b, doc)]) + [mvs]
        lw, hlw = f"move the file to the {cf} folder for a person{kbw}", f"file ko {cf} folder me move karo{hkb}"
    if rng.random() < 0.5:
        low.append(b.log(f"Low confidence on {kw_}: ${{{bind}.{key}}}", "Log the low confidence", "warning"))
        lw += " and log a warning"
        hlw += " aur warning log karo"
    if folder_mode:
        fc = rng.choice(FILE_COLS)
        ok = [b.s("ooa.datatable/add_row", "Add it to the register", {"table": "$register", "values": vals(fields, bind, {fc: "$doc_name"})},
                  {"table": "register"})]
        node = b.if_(cond, low, f"If {kw_} is uncertain", ok)
        ws, _, wen, whi = writer(b, rng, "$register", "register", what="the register")
        lbody = [get_name(b, "$doc")] + read + [gate(node, "${doc}")]
        tw = htw = ""
        if rng.random() < 0.5:                    # a wait that runs out (or any error) skips that file, not the folder
            lbody = [b.try_(lbody, [b.log("Could not process ${doc}: ${error_message}", "Log the error and go on", "error")],
                            "Read and file this document")]
            tw = pick(rng, [". If waiting runs out of time or anything else goes wrong with a file, log the error and go on with the next one",
                            ". Any error on a file (including the wait timing out) is logged and the loop carries on"])
            htw = ". Kisi file pe error ho (wait ka time khatam ho jaaye to bhi) to error log karke agli file pe jao"
        steps = [b.s("ooa.file/list", f"List the {kw}", {"folder": fv, "pattern": f"*.{ext}"}, {"files": "docs"}),
                 b.s("ooa.datatable/create_table", "Start the register", {"columns": [fc] + fields}, {"table": "register"}),
                 b.loop("$docs", "doc", lbody, "For each document", "String")] + ws
        okw = f"add {flist([fc] + fields)} to a register"
        hok = f"register me {flist([fc] + fields)} daalo"
        tail, htail = f"{tw}. When all are done, {wen}", f"{htw}. End me register {whi}"
        src, hsrc = f"each of the {kw} in {folder}", f"{folder} folder ki har {hk} file"
    else:
        ok, okw, hok = append_row(b, rng, vals(fields, bind), "register")
        node = b.if_(cond, low, f"If {kw_} is uncertain", ok)
        steps = read + [gate(node, f"the {p['one']}")]
        tail = htail = ""
        src, hsrc = f"the {p['one']} file", f"{p['one']} file"
    core = pick(rng, [
        f"send {src} to the {p['name']} process and wait until it is read. If the confidence for {kw_} is below {th}{pct}, {lw}; otherwise {okw}{sgw}{tail}",
        f"read {src} with Document Automation ({p['name']}); when it is less than {th}{pct} sure about {kw_}, {lw}, else {okw}{sgw}{tail}",
        f"run {src} through {p['name']} and check how confident it was on {kw_}: under {th}{pct} -> {lw}; {th} or more -> {okw}{sgw}{tail}"])
    hing = [f"{hsrc} ko {p['name']} process me bhejo aur read hone ka wait karo; agar {kw_} ki confidence {th} se kam hai to {hlw}, warna {hok}{hsg}{htail}"]
    return finish(core, hing, b.flow(f"{p['name']} confidence check", steps), [key] + ([key2] if two else []))


def f_email_intake(B, rng):
    """connect -> email/list (subject / sender filters) -> to_records -> loop mails: save_attachments *.pdf -> loop
    files: send(wait) -> reply / log per result -> disconnect."""
    b = B()
    p = proc(rng)
    bind = p["bind"]
    box = rng.choice(["Inbox", "Inbox", "Documents", {"Supplier Invoices": "Invoices", "Expense Claims": "Claims",
                                                      "Purchase Orders": "Purchasing", "Delivery Notes": "Dispatch",
                                                      "KYC Forms": "Onboarding", "Insurance Claims": "Claims",
                                                      "Utility Bills": "Accounts", "Bank Statements": "Accounts"}[p["base"]]])
    subj = rng.choice({"Supplier Invoices": ["Invoice", "Tax Invoice", "Bill"], "Expense Claims": ["Expense", "Claim"],
                       "Purchase Orders": ["Purchase Order", "PO"], "Delivery Notes": ["Delivery Note", "Challan"],
                       "KYC Forms": ["KYC", "Documents"], "Insurance Claims": ["Claim", "Hospital Bill"],
                       "Utility Bills": ["Bill", "Electricity Bill"], "Bank Statements": ["Statement"]}
                      [p["base"]])
    sender = rng.choice(["@vendorhub.com", "billing@acme.com", "Ravi Traders", "@globex.in", "claims@tpa.in"]) if rng.random() < 0.35 else None
    reply = rng.random() < 0.6
    args = {"imap_host": b.inp("imap_host", "Incoming mail server."), "user": b.inp("mail_user", "Mailbox user name."),
            "password": b.inp("mail_password", "Mailbox password.", "Credential")}
    if reply:
        args["smtp_host"] = b.inp("smtp_host", "Outgoing mail server.")
    largs = {"folder": box, "subject_contains": subj, "has_attachments_only": True}
    unread = rng.random() < 0.85                  # unread + mark read: a second run does not send / reply again
    if unread:
        largs["status"] = "unread"
    if sender:
        largs["from_contains"] = sender
    tgt = rng.choice(p["folders"])
    tv = b.inp(snake(tgt) + "_folder", f"The {tgt} folder for the saved attachments.")
    ok_fields = pick_fields(rng, p, 2, must=[p["ref"]])
    okmsg = f"Read {p['one']} " + " ".join(f"${{{bind}.{f}}}" for f in ok_fields)
    ok = [b.log(okmsg, "Log what was read")]
    okw, hok = f"log the {flist(ok_fields)} it read", f"{flist(ok_fields)} log karo"
    pre, post, aw, haw, unr = [], [], "", "", None  # one reply per email, after all its PDFs
    if reply and rng.random() < 0.5:
        b.local("read_refs", "List")
        pre = [b.s("core/set", "Start the list of numbers read", {"variable": "read_refs", "value": []})]
        ok = [b.s("ooa.list/add_item", f"Keep the {p['ref']}", {"list": "$read_refs", "item": f"${bind}.{p['ref']}"},
                  {"list": "read_refs"})]
        post = [b.if_("len($read_refs) > 0", [
            b.s("ooa.email/reply", "Confirm receipt", {"id": "$mail.id", "folder": box,
                                                       "body": f"Thank you, we have received: ${{join($read_refs, ', ')}}."})],
            "If any of its PDFs was read")]
        okw, hok = f"note its {p['ref']}", f"uska {p['ref']} note karo"
        # validation = read, waiting for a reviewer: received, so its number goes in the confirmation too
        val = [b.s("ooa.list/add_item", f"Keep the {p['ref']}", {"list": "$read_refs", "item": f"${bind}.{p['ref']}"},
                   {"list": "read_refs"}),
               b.log("Waiting for review: ${pdf}", "Log that it waits for a review")]
        vw, hvw = pick(rng, [f"if it waits for a review (validation), note its {p['ref']} too and log that it is waiting for review",
                             f"when it needs a review (validation), also note the {p['ref']} and log it as waiting for review"]), \
            f"validation (review baaki) ho to bhi {p['ref']} note karo aur 'waiting for review' log karo"
        aw = pick(rng, [f". When an email's PDFs are done, reply to the sender once, confirming the {p['ref']} values that were noted (no reply if none were)",
                        f". Then send one reply per email to the sender listing the {p['ref']} of each PDF that was noted, if there were any"])
        haw = f". Har email ke PDFs ho jaane ke baad sender ko ek hi reply karo jisme note kiye gaye {p['ref']} hon"
        bad = [b.log("Could not read ${pdf}: ${status}", "Log the problem", "warning")]
        bw, hb = "otherwise (failed, invalid or still processing) log a warning", "warna (failed, invalid ya abhi processing) warning log karo"
    elif reply:
        b.local("unread_pdfs", "List")
        pre = [b.s("core/set", "Start the list of unreadable PDFs", {"variable": "unread_pdfs", "value": []})]
        val = [b.log("Waiting for review: ${pdf}", "Log that it waits for a review")]
        vw, hvw = pick(rng, ["if it waits for a review (validation), log that it is waiting for review",
                             "a PDF that needs a review (validation) was read, so just log it as waiting for review"]), \
            "validation (review baaki) ho to 'waiting for review' log karo"
        # only failed / invalid count as unreadable; still processing after the wait is logged, nobody is asked
        bad = [b.log("Still processing: ${pdf}", "Log that it is not done yet", "warning")]
        unr = [b.s("ooa.list/add_item", "Remember the unreadable PDF", {"list": "$unread_pdfs", "item": "$pdf"}, {"list": "unread_pdfs"}),
               b.log("Could not read ${pdf}: ${status}", "Log the problem", "warning")]
        post = [b.if_("len($unread_pdfs) > 0", [
            b.s("ooa.email/reply", "Ask for a clearer copy", {"id": "$mail.id", "folder": box,
                                                              "body": "We could not read ${len($unread_pdfs)} of the attached documents. Please send a clearer copy."})],
            "If any of its PDFs could not be read")]
        bw, hb = pick(rng, ["if it could not be read (failed or invalid), log a warning; if it is still processing, log that",
                            "when reading failed or the document is invalid, log a warning (and log any that are still processing)"]), \
            "failed ya invalid ho to warning log karo, abhi processing ho to woh log karo"
        aw = pick(rng, [". If any PDF of an email could not be read (failed or invalid), reply to that email once asking for a clearer copy",
                        ". After each email's PDFs, send the sender a single reply asking for a clearer copy when some of them failed or were invalid"])
        haw = ". Kisi email ka koi PDF failed ya invalid ho to us email ko ek hi reply karo, clear copy maango"
    else:
        val = [b.log("Waiting for review: ${pdf}", "Log that it waits for a review")]
        vw, hvw = "if it waits for a review (validation), log that", "validation ho to 'waiting for review' log karo"
        bad = [b.log("Could not read ${pdf}: ${status}", "Log the problem", "warning")]
        bw, hb = "otherwise log a warning with the status", "warna status ke saath warning log karo"
    gate = b.if_("$status == 'success'", ok, "If it was read", bad)
    gate["elseIf"] = [{"condition": "$status == 'validation'", "children": val}]
    if unr:
        gate["elseIf"].append({"condition": "$status == 'failed' or $status == 'invalid'", "children": unr})
    inner = b.loop("$saved", "pdf", [send(b, p, "$pdf", True, {"status": "status", "fields": bind}), gate],
                   "For each saved PDF", "String")
    sargs = {"id": "$mail.id", "target_folder": tv, "name_pattern": "*.pdf", "folder": box}
    if unread:                                    # else the next run takes the same emails again
        sargs["mark_read"] = True
    body = pre + [b.s("ooa.email/save_attachments", "Save the PDF attachments", sargs, {"files": "saved"}), inner] + post
    mrw = " and mark the email read" if unread else ""
    hmr = " aur email ko read mark karo" if unread else ""
    bw, hb = f"{vw}; {bw}", f"{hvw}; {hb}"
    steps = [b.s("ooa.email/connect", "Sign in to the mailbox", args),
             b.s("ooa.email/list", "Find the emails", largs, {"table": "emails"}),
             b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$emails"}, {"records": "mails"}),
             b.loop("$mails", "mail", body, "For each email", "Dictionary"),
             b.s("ooa.email/disconnect", "Sign out of the mailbox", {})]
    mw = ("unread " if unread else "") + f"emails in {box if box != 'Inbox' else 'the inbox'} with '{subj}' in the subject" + (
        f" from {sender}" if sender else "") + " that have attachments" + (
        "" if unread else " (all of them, read or not, each time this runs)")
    hmw = f"{box} me " + ("unread " if unread else "") + f"mails jinke subject me {subj} hai" + (f" aur {sender} se aaye hain" if sender else "") + (
        "" if unread else " (har baar saare, read hon ya na hon)")
    core = pick(rng, [
        f"find the {mw}, save their PDF attachments to the {tgt} folder{mrw}, send each PDF to the {p['name']} process and wait for it; if it is read successfully, {okw}, {bw}{aw}",
        f"for each of the {mw}: save the pdf attachments into {tgt}{mrw}, then read every saved PDF with Document Automation ({p['name']}, wait for the result) - success -> {okw}; {bw}{aw}",
        f"go through the {mw}. Save the PDF files attached to each into the {tgt} folder{mrw} and push them to {p['name']} in Document Automation (wait). When reading succeeds {okw}; {bw}{aw}"])
    hing = [f"{hmw}, unke PDF attachments {tgt} folder me save karo{hmr}, har PDF ko {p['name']} process me bhejo aur wait karo; success ho to {hok}, {hb}{haw}"]
    return finish(core, hing, b.flow(f"{p['name']} from email", steps), [subj, tgt] + ([sender] if sender else []))


def f_threshold_approval(B, rng):
    """send(wait) -> if success: if toNumber(<num>) > limit email approval else add to the payment list; else log."""
    b = B()
    p = proc(rng, need=["num"], only=PAYABLE)
    bind = p["bind"]
    lim = rng.choice(p["lims"])
    num = p["num"]
    show = pick_fields(rng, p, 2, must=[num, p["party"]] if p["party"] != num else [num])
    st, w = mailer(b, rng, p, f"Approval needed: {p['one']} over {lim}",
                   f"{p['one'][0].upper() + p['one'][1:]} from ${{{bind}.{p['party']}}} for ${{{bind}.{num}}} ({p['ref']} ${{{bind}.{p['ref']}}}) needs approval.")
    mailw = pick(rng, [f"email {w} for approval with the {p['party']}, {num} and {p['ref']}",
                       f"send {w} an approval request showing {p['party']}, {num} and {p['ref']}"])
    hmail = f"{w} ko approval ke liye mail karo ({p['party']}, {num}, {p['ref']} ke saath)"
    cond = f"toNumber(${bind}.{num}) > {lim}"
    ext, kw, hk = rng.choice(KINDS)
    if rng.random() < 0.5:
        doc = b.inp(snake(p["one"]) + "_file", f"The {p['one']} ({hk}).", ext=ext)
        add, aw, haw = append_row(b, rng, vals(show, bind), "payment_list", "payment list")
        inner = b.if_(cond, [st, b.log(f"Sent for approval: ${{{bind}.{num}}}", "Log the approval request")],
                      f"If {num} is over {lim}", add)
        steps = [send(b, p, doc, True, {"status": "status", "fields": bind}),
                 b.if_("$status == 'success'", [inner], "If it was read", [b.log("Not read cleanly: ${status}", "Log the status", "warning")])]
        src, hsrc, tail, htail = f"the {p['one']} file", f"{p['one']} file", "", ""
    else:
        folder = rng.choice(p["folders"])
        fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
        fc = rng.choice(FILE_COLS)
        add = [b.s("ooa.file/get_name", "Get the file name", {"path": "$doc"}, {"name": "doc_name"}),
               b.s("ooa.datatable/add_row", "Add it to the payment list",
                   {"table": "$payments", "values": vals(show, bind, {fc: "$doc_name"})}, {"table": "payments"})]
        inner = b.if_(cond, [st], f"If {num} is over {lim}", add)
        ws, _, wen, whi = writer(b, rng, "$payments", "payment_list", sheets=PAY_SHEETS, what="the payment list")
        steps = [b.s("ooa.file/list", f"List the {kw}", {"folder": fv, "pattern": f"*.{ext}"}, {"files": "docs"}),
                 b.s("ooa.datatable/create_table", "Start the payment list", {"columns": [fc] + show}, {"table": "payments"}),
                 b.loop("$docs", "doc", [send(b, p, "$doc", True, {"status": "status", "fields": bind}),
                                         b.if_("$status == 'success'", [inner], "If it was read",
                                               [b.log("Not read cleanly: ${doc} (${status})", "Log the status", "warning")])],
                        "For each document", "String")] + ws
        aw = f"add {flist([fc] + show)} to the payment list"
        haw = f"payment list me {flist([fc] + show)} daalo"
        src, hsrc = f"every {hk} in the {folder} folder", f"{folder} folder ki har {hk} file"
        tail, htail = f". At the end {wen}", f". End me payment list {whi}"
    lw = rng.choice([f"over {lim}", f"more than {lim}", f"above {lim}"])
    core = pick(rng, [
        f"read {src} with the {p['name']} process (wait for the result). If the {num} is {lw}, {mailw}; otherwise {aw}. If it was not read cleanly, log a warning{tail}",
        f"send {src} to Document Automation ({p['name']}) and wait; when {num} comes out {lw} {mailw}, else {aw}; log a warning when reading fails{tail}"])
    hing = [f"{hsrc} ko {p['name']} process se padho (wait karo); {num} {lim} se zyada ho to {hmail}, warna {haw}; read na ho to warning log karo{htail}"]
    return finish(core, hing, b.flow(f"{p['name']} approval check", steps), [num, p["party"], p["ref"]])


KIND_WORDS = {"csv": (["the results as CSV (one row per field)", "the field results in csv form", "a CSV of the fields for each"],
                      "har document ka csv result"),
              "json": (["the full results as JSON", "everything that was read, as json", "the JSON result of each"],
                       "har document ka poora json result"),
              "original": (["the original documents", "the original files as they were sent", "the original of each document"],
                           "original documents")}


def f_download_results(B, rng):
    """list_finished -> if count > 0: loop ids: download(kind, folder, delete_after when asked) -> after: mark_collected."""
    b = B()
    p = proc(rng)
    kind = rng.choice(["csv", "csv", "json", "json", "original"])
    dest = rng.choice(["Results", "DocFlow Exports", "Extracted", "Downloads", "Document Results", "JSON Results" if kind == "json" else "CSV Results"])
    dv = b.inp(snake(dest) + "_folder", f"The {dest} folder.")
    dele = rng.random() < 0.35
    coll = rng.choice(COLLECTORS) if rng.random() < 0.7 else None
    rev = rng.random() < 0.3
    largs = {"process": p["name"]}
    if coll:
        largs["collector"] = coll
    if rev:
        largs["reviewed_only"] = True
    dargs = {"document_id": "$doc_id", "kind": kind, "folder": dv, "delete_after": dele}
    perlog = rng.random() < 0.6
    body = [b.s("ooa.documents/download", f"Download the {kind} result", dargs, {"path": "saved"} if perlog else None)]
    if perlog:
        body.append(b.log("Saved ${saved}", "Log the saved file"))
    margs = {"document_ids": "$doc_ids"}
    if coll:
        margs["collector"] = coll
    logm = rng.random() < 0.5
    then = [b.loop("$doc_ids", "doc_id", body, "For each finished document", "String"),
            b.s("ooa.documents/mark_collected", "Mark them collected", margs, {"marked": "marked"} if logm else None)]
    if logm:
        then.append(b.log("Marked ${marked} documents collected", "Log the count"))
    tell = rng.random() < 0.35
    if tell:
        st, w = mailer(b, rng, p, f"{p['name']} results downloaded",
                       f"${{doc_count}} {p['name']} documents were downloaded to the {dest} folder.")
        then.append(st)
    els = rng.random() < 0.6
    steps = [b.s("ooa.documents/list_finished", f"List the finished {p['name']} documents", largs,
                 {"document_ids": "doc_ids", "count": "doc_count"}),
             b.if_("$doc_count > 0", then, "If anything is finished",
                   [b.log("No finished documents", "Log that there was nothing")] if els else None)]
    kw = rng.choice(KIND_WORDS[kind][0])
    dw = rng.choice([" and have Document Automation delete its copy afterwards", ", deleting the copy in Document Automation once saved",
                     " (remove them from Document Automation after downloading)"]) if dele else rng.choice(["", " but keep the copy in Document Automation", " (don't delete anything there)"])
    hdw = " aur Document Automation se unki copy delete karwa do" if dele else ""
    cw = f" with the collector name {coll}" if coll else ""
    rw = " that a person has reviewed" if rev else ""
    rw2 = " (only the ones a person has reviewed)" if rev else ""
    ew = rng.choice(["; if there are none, log it", ", otherwise log that nothing is finished"]) if els else ""
    lw = (" and log how many were marked" if logm else "") + (f", then email {w} how many were downloaded" if tell else "")
    lw += rng.choice([" (log each saved file)", ", logging each file saved"]) if perlog else ""
    core = pick(rng, [
        f"for the finished {p['name']} documents{rw}, download {kw} into the {dest} folder{dw}, then mark them collected{cw}{lw}{ew}",
        f"get the documents Document Automation has finished in the {p['name']} process{rw2}{cw} and save {kw} to {dest}{dw}; after that mark them all collected{lw}{ew}",
        f"download {kw} for every finished {p['name']} document{rw} into the {dest} folder{dw}. Mark them as collected{cw} at the end{lw}{ew}"])
    hing = [f"{p['name']} process ke finished documents{' (reviewed wale)' if rev else ''} ke {KIND_WORDS[kind][1]} {dest} folder me download karo{hdw}, phir unhe collected mark karo{f' ({coll} naam se)' if coll else ''}{f' aur {w} ko mail karo kitne download hue' if tell else ''}"]
    return finish(core, hing, b.flow(f"Download {p['name']} results", steps), [dest])


RULES = {  # field -> (english, hinglish, value builder or None for the Currency rule)
    "trim": ("trim the spaces around {f}", "{f} ke aage peeche ke spaces hatao", lambda bd, f: f"${{trim(${bd}.{f})}}"),
    "upper": ("make {f} upper case", "{f} ko capital letters me karo", lambda bd, f: f"${{upper(${bd}.{f})}}"),
    "nospace": ("remove the spaces inside {f}", "{f} ke andar ke spaces hatao", lambda bd, f: f"${{replace(${bd}.{f}, ' ', '')}}"),
}
UPPER_OK = {"PAN", "GSTIN", "InvoiceNo", "PONumber", "NoteNumber", "PolicyNo", "ClaimId", "Vehicle"}
NOSPACE_OK = {"GSTIN", "AccountNo", "Phone", "PAN", "PolicyNo"}
CURRENCIES = ["INR", "USD", "EUR", "AED", "GBP"]


def f_correct_and_approve(B, rng):
    """get_result -> update_result with a rule from the request (trim / upper / remove spaces, Currency default when
    empty; saving counts as an approval and the request says so) -> log the new status. One document id (optionally
    gated on success / validation), or every finished document (always gated on success / validated: a rejected
    document is never approved)."""
    b = B()
    p = proc(rng)
    bind = p["bind"]
    opts = [("trim", p["party"])] + [("upper", f) for f in p["fields"] if f in UPPER_OK] + \
           [("nospace", f) for f in p["fields"] if f in NOSPACE_OK]
    rules = rng.sample(opts, 1 if rng.random() < 0.6 or len(opts) < 2 else 2)
    if len({f for _, f in rules}) < len(rules):
        rules = rules[:1]
    cur = rng.choice(CURRENCIES) if "Currency" in p["fields"] and rng.random() < 0.5 else None
    if cur and rng.random() < 0.4:
        rules = []
    fixes = {f: RULES[r][2](bind, f) for r, f in rules}
    upd = []
    if fixes:
        upd.append(b.s("ooa.documents/update_result", "Save the corrected fields", {"document_id": "$doc_id", "fields": fixes},
                       {"status": "new_status"}))
    if cur:
        upd.append(b.if_(f"isEmpty(${bind}.Currency)", [
            b.s("ooa.documents/update_result", f"Set Currency to {cur}", {"document_id": "$doc_id", "fields": {"Currency": cur}},
                {"status": "new_status"} if not fixes else None)], "If Currency is empty"))
    if fixes:
        upd.append(b.log("Corrected ${doc_id}, status now ${new_status}", "Log the new status"))
    else:
        upd[-1]["children"].append(b.log("Set Currency on ${doc_id}, status now ${new_status}", "Log the new status"))
    rw = [RULES[r][0].format(f=f) for r, f in rules] + ([f"set Currency to {cur} when it is empty"] if cur else [])
    hrw = [RULES[r][1].format(f=f) for r, f in rules] + ([f"Currency khali ho to {cur} daalo"] if cur else [])
    single = rng.random() < 0.5
    aw = pick(rng, [" (saving it approves the document)", " (this counts as approving it)",
                    " (which approves it)"])
    haw = " (save karne se document approve ho jaata hai)"
    if single:
        # one document by id: it may still be waiting for validation, so success or validation are both fine to fix
        gate = rng.random() < 0.6
        if gate:
            strict = rng.random() < 0.35          # some only touch documents that were read and checked
            cond = "$status == 'success'" if strict else "$status == 'validation' or $status == 'success'"
            body = [b.s("ooa.documents/get_result", "Get the document's result", {"document_id": "$doc_id"}, {"status": "status", "fields": bind}),
                    b.if_(cond, upd, "If it has been read",
                          [b.log("Not ready (${status}), nothing changed", "Log that it is not ready", "warning")])]
            gw = (" - only if it was read and checked (success); otherwise log a warning and change nothing" if strict else
                  " - only if it has been read (success or waiting for validation); otherwise log a warning and change nothing")
            hgw = (" - sirf success ho to, warna warning log karo" if strict else
                   " - sirf tab jab read ho chuka ho (success ya validation), warna warning log karo")
        else:
            body = [b.s("ooa.documents/get_result", "Get the document's result", {"document_id": "$doc_id"}, {"fields": bind})] + upd
            gw = hgw = ""
        b.inp("doc_id", "The document id from Document Automation.")
        steps = body
        core = pick(rng, [
            f"get the result of the {p['name']} document (its id is an input), {flist(rw)}, save the correction back to Document Automation{aw} and log the new status{gw}",
            f"for the given document id in the {p['name']} process: fetch the fields, {flist(rw)}, update the result{aw} and log what the status is now{gw}"])
        hing = [f"{p['name']} document (id input me milega) ka result lo, {flist(hrw)}, correction Document Automation me save karo{haw} aur naya status log karo{hgw}"]
    else:
        # finished documents are success, validated or invalid: never approve the ones a reviewer rejected
        body = [b.s("ooa.documents/get_result", "Get the document's result", {"document_id": "$doc_id"}, {"status": "status", "fields": bind}),
                b.if_("$status == 'success' or $status == 'validated'", upd, "If it was not rejected",
                      [b.log("Skipped ${doc_id}: ${status}", "Log the skipped document", "warning")])]
        gw = pick(rng, [" - skip the ones a reviewer rejected (invalid) and log a warning for them",
                        " (only the success and validated ones; leave rejected documents alone and log them as skipped)"])
        hgw = " - reject (invalid) wale chhod do aur unke liye warning log karo"
        coll = rng.choice(COLLECTORS) if rng.random() < 0.6 else None
        largs = {"process": p["name"]}
        margs = {"document_ids": "$doc_ids"}
        if coll:
            largs["collector"] = coll
            margs["collector"] = coll
        steps = [b.s("ooa.documents/list_finished", f"List the finished {p['name']} documents", largs, {"document_ids": "doc_ids"}),
                 b.loop("$doc_ids", "doc_id", body, "For each finished document", "String"),
                 b.s("ooa.documents/mark_collected", "Mark them collected", margs)]
        cw = f" (collector name {coll})" if coll else ""
        core = pick(rng, [
            f"go through the finished documents of the {p['name']} process{cw}: for each, {flist(rw)}, write the correction back{aw} and log the new status{gw}; then mark them all collected{cw}",
            f"clean up the {p['name']} results: take every finished document{cw}, {flist(rw)}, update it in Document Automation{aw} and log the status{gw}. Mark them collected when done"])
        hing = [f"{p['name']} process ke finished documents{f' ({coll})' if coll else ''} lo, har ek me {flist(hrw)}, update karo{haw} aur status log karo{hgw}; phir sab ko collected mark karo"]
    lits = [f for _, f in rules] + (["Currency", cur] if cur else [])
    return finish(core, hing, b.flow(f"Correct {p['name']} fields", steps), lits)


def _wrap(fn):
    def run(B, rng):
        rng_holder[0] = rng
        return fn(B, rng)
    return run


FAMILIES = {
    "send_folder_register": (_wrap(f_send_folder_register), 1.4),
    "send_wait_reviewed": (_wrap(f_send_wait_reviewed), 1.1),
    "collect_finished": (_wrap(f_collect_finished), 1.2),
    "line_items": (_wrap(f_line_items), 1.0),
    "confidence_gate": (_wrap(f_confidence_gate), 1.0),
    "email_intake": (_wrap(f_email_intake), 1.0),
    "threshold_approval": (_wrap(f_threshold_approval), 1.0),
    "download_results": (_wrap(f_download_results), 0.9),
    "correct_and_approve": (_wrap(f_correct_and_approve), 0.9),
}
