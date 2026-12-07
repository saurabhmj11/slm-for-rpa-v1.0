"""Whole business processes (7-12 steps, cleanly wired): invoice intake, order / PO follow-up, onboarding, request
mails checked against a balance sheet, threshold reports per person, two-sheet comparison and a payment run.

Teaches: a reader that fits the file type, a loop over the records (or files) an earlier step produced, conditions taken
from the request (amount over N, status equals X AND date before today, days late over N, balance enough or not), the
per-item action using that item's own fields, the result built in the loop (register rows, a list of exceptions, updated
status cells) written back afterwards, and the follow-up email that attaches what was just written, sent only when there
is something to send.

Wording rules kept here (on top of gen_dataflow.StrictCheck):
  - say() replaces gen_targeted.style(): the literals a flow uses (column names, labels, statuses, folder and file names,
    sheet names) are masked before typos / lowercasing, and no schedule phrase ("every morning") is ever added, since
    these flows have no trigger;
  - final() drops a record whose request does not name, verbatim, every $row.X / $row['X'] column and every text marker
    the flow uses;
  - a single file moved or copied always gets a full target path (folder + file name), never a bare folder;
  - each family sends its reports to people who should get them (payroll to payroll, stock to the warehouse ...)."""
import json
import re

from gen_targeted import pick, snake, typo


# ---------------------------------------------------------------------------------------------------------- helpers

def fld(col, var="row"):
    return f"${var}." + col if re.fullmatch(r"[A-Za-z_]\w*", col) else f"${var}['" + col + "']"


def tpl(col, var="row"):
    return "${" + var + "." + col + "}" if re.fullmatch(r"[A-Za-z_]\w*", col) else "${" + var + "['" + col + "']}"


def ref(v):
    return "${" + v.lstrip("$") + "}"


def records(b, table, out="rows"):
    return b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$" + table}, {"records": out})


def counter(b, name, item):
    """A list that collects one item per hit, and its size afterwards (in $<name>_count)."""
    b.local(name, "List")
    return (b.s("core/set", f"Start an empty {name.replace('_', ' ')} list", {"variable": name, "value": []}),
            b.s("ooa.list/add_item", "Remember it", {"list": "$" + name, "item": item}, {"list": name}),
            b.s("ooa.list/size", "Count them", {"list": "$" + name}, {"count": name + "_count"}))


DATE_PATS = ["yyyy-MM-dd", "yyyy-MM-dd", "dd-MM-yyyy", "yyyyMMdd"]


def today_midnight(b, var="today"):
    """Today's date in ONE time zone: datetime/now is UTC, so take the runner's local calendar date as text, then read
    that text back as a plain date (midnight, the same form as a date read from a sheet). Date differences against it
    come out in whole days (an item due today is 0) and date comparisons use time_zone UTC, where both stay on their
    own calendar day. $today_text (ISO date, 2026-03-31) is there for writing today's date into a cell."""
    return [b.s("ooa.datetime/now", "Get the current date and time", {}, {"value": "now"}),
            b.s("ooa.datetime/format", "Write today's local date as text", {"value": "$now", "standard": "ISO_LOCAL_DATE",
                                                                           "time_zone": "local"}, {"text": "today_text"}),
            b.s("ooa.datetime/parse", "Read it back as today's date (midnight)", {"text": "$today_text", "standard": "ISO_LOCAL_DATE",
                                                                                "time_zone": "UTC"}, {"value": var})]


DATE_EXAMPLE = {"yyyy-MM-dd": "2026-03-31", "dd-MM-yyyy": "31-03-2026", "yyyyMMdd": "20260331"}


def out_file(b, rng, folder_var, base, ext, dated_p=0.5, now_var=None):
    """An output path = folder input + a file name the request states, optionally with today's date in it.
    now_var: a $now the flow already has (no second datetime/now then).
    Returns (steps, path_template, how the request names it, literals to protect)."""
    if rng.random() < dated_p:
        pat = rng.choice(DATE_PATS)
        steps = [] if now_var else [b.s("ooa.datetime/now", "Get today's date", {}, {"value": "run_time"})]
        steps.append(b.s("ooa.datetime/format", "Write the date for the file name",
                         {"value": now_var or "$run_time", "pattern": pat, "time_zone": "local"}, {"text": "stamp"}))
        ex = f"{base} {DATE_EXAMPLE[pat]}.{ext}"
        said = rng.choice([f"'{base} <date>.{ext}' (a space, then today's date as {pat})",
                           f"'{base} <date>.{ext}' with the date written as {pat}",
                           f"'{base}' plus a space and today's date as {pat}, e.g. {ex}"])
        return steps, ref(folder_var) + f"\\{base} ${{stamp}}.{ext}", said, [base, pat, ex]
    return [], ref(folder_var) + f"\\{base}.{ext}", f"{base}.{ext}", [base + "." + ext]


def xlsx_write(b, rng, table, path, sheet=None, desc="Write the rows"):
    """A new .xlsx: create_workbook overwrite=true -> write_table -> save/close. Never datatable/write_to_file, and never
    excel/open create=true: that opens last run's file when the name is taken, and write_table leaves its older rows
    below the new ones."""
    st = [b.s("ooa.excel/create_workbook", "Create the workbook (replace any earlier one)",
              {"path": path, "overwrite": True, **({"sheet": sheet} if sheet else {})})]
    st.append(b.s("ooa.excel/write_table", desc, {"table": table, "start_cell": "A1", "include_header": True,
                                                    **({"sheet": sheet} if sheet else {})}))
    if rng.random() < 0.5:
        st.append(b.s("ooa.excel/close", "Save and close the workbook", {"save": True}))
    else:
        st += [b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
    return st


def read_table(b, rng, fname, var, kinds=("xlsx", "csv"), sheet_opts=(None,), keep_open=False, inname=None):
    """Steps that read a file into a Table named var. Returns (kind, steps, said, path_var, sheet)."""
    kind = rng.choice(kinds)
    base = inname or snake(fname)
    if kind == "csv":
        p = b.inp(base + "_csv", f"The {fname} CSV file.", ext="csv")
        steps = [b.s("ooa.csv/read", f"Read the {fname} CSV", {"path": p, "detect_types": True}, {"table": var})]
        said = rng.choice([f"{fname}.csv", f"the {fname} CSV", f"the {fname} csv file"])
        return kind, steps, said, p, None
    p = b.inp(base + "_workbook", f"The {fname} Excel workbook.", ext="xlsx")
    sheet = rng.choice(list(sheet_opts))
    oargs = {"path": p}
    if not keep_open:
        oargs["read_only"] = True
    ga = {"sheet": sheet} if sheet else {}
    steps = [b.s("ooa.excel/open", f"Open the {fname} workbook", oargs),
             b.s("ooa.excel/get_all_cells", "Read the sheet as a table", ga, {"table": var})]
    if not keep_open:
        steps.append(b.s("ooa.excel/close", "Close the workbook", {"save": False}))
    said = rng.choice([f"{fname}.xlsx", f"the {fname} workbook", f"the {fname} Excel file", f"the {fname} spreadsheet"])
    if sheet:
        said += rng.choice([f" (sheet {sheet})", f", sheet {sheet}", f" on the {sheet} sheet"])
    return kind, steps, said, p, sheet


# wording ------------------------------------------------------------------------------------------------------------

CASUAL = ["can you {r}", "pls {r}", "i need a bot to {r}", "{r} pls", "hey, {r}", "could you {r}", "{r} thanks",
          "need to {r}", "quick one: {r}", "{r}, thanks in advance"]
FORMAL = ["Please {r}.", "I would like an automation that will {r}.", "Create an automation to {r}.",
          "Build a flow that will {r}.", "Kindly {r}.", "We need a process that will {r}.", "Set up a flow to {r}."]


def say(core, rng, hing=None, lits=(), p_hing=0.125):
    """style() with the literals protected: they are masked before the register change and the typos, so a column such
    as 'Refund By' or a marker such as 'Grand Total:' reaches the request exactly as the flow uses it."""
    lits = sorted({x for x in lits if x}, key=len, reverse=True)

    def mask(t):
        for i, x in enumerate(lits):
            t = t.replace(x, f"\x01{i}\x02")
        return t

    def unmask(t):
        for i, x in enumerate(lits):
            t = t.replace(f"\x01{i}\x02", x)
        return t

    if hing and rng.random() < p_hing:
        r = mask(rng.choice(hing) if isinstance(hing, list) else hing)
        return unmask(typo(r, rng) if rng.random() < 0.1 else r)
    c = mask(core)
    x = rng.random()
    if x < 0.35:
        r = c[0].upper() + c[1:]
        r = r if r.endswith((".", "?", "!")) else r + "."
    elif x < 0.6:
        r = rng.choice(CASUAL).format(r=c[0].lower() + c[1:]).rstrip(".")
    elif x < 0.85:
        r = rng.choice(FORMAL).format(r=c[0].lower() + c[1:].rstrip("."))
    else:
        r = c.lower().rstrip(".")
    if rng.random() < 0.12:
        r = typo(r, rng)
    return unmask(r)


def final(req, flow, extra=()):
    """Keep the record only if every row column and every text marker the flow uses is named verbatim in the request."""
    s = json.dumps(flow, ensure_ascii=False)
    cols = set(re.findall(r"\$\{?row\.([A-Za-z_]\w*)", s)) | set(re.findall(r"\$\{?row\['([^']+)'\]", s))
    for st in _walk(flow["steps"]):
        if st.get("action") == "ooa.string/extract_text":
            cols.add(st["args"].get("after", ""))
    for c in list(cols) + list(extra):
        if c and c not in req:
            return None
    return req, flow


def _walk(nodes):
    for n in nodes:
        yield n
        for k in ("children", "else", "finally"):
            yield from _walk(n.get(k) or [])
        for br in n.get("elseIf") or []:
            yield from _walk(br.get("children") or [])
        for c in n.get("catch") or []:
            yield from _walk(c.get("children") or [])


def who_of(rng, pool):
    return rng.choice(pool)


# ======================================================================================================= 1. intake

INTAKE = [
    {"what": "supplier invoices", "one": "invoice", "key": "Invoice No", "label": "Invoice No:", "party": "supplier",
     "tot": ["Grand Total:", "Total Due:", "Amount Due:"], "src": ["AP Inbox", "Supplier Invoices", "Incoming Invoices", "Invoices\\New"]},
    {"what": "vendor bills", "one": "bill", "key": "Bill No", "label": "Bill No:", "party": "vendor",
     "tot": ["Total Payable:", "Amount Due:", "Bill Total:"], "src": ["Vendor Bills", "Bills To Book", "Incoming Bills"]},
    {"what": "freight invoices", "one": "freight invoice", "key": "Invoice No", "label": "Invoice Number:", "party": "carrier",
     "tot": ["Total Charges:", "Amount Due:", "Grand Total:"], "src": ["Freight Invoices", "Logistics Bills", "Carrier Invoices"]},
    {"what": "expense receipts", "one": "receipt", "key": "Receipt No", "label": "Receipt No:", "party": "merchant",
     "tot": ["Total Paid:", "Amount Paid:"], "src": ["Expense Receipts", "Receipts\\Pending", "Claims Inbox"]},
    {"what": "credit notes", "one": "credit note", "key": "Credit Note No", "label": "Credit Note:", "party": "supplier",
     "tot": ["Credit Total:", "Total Credit:"], "src": ["Credit Notes", "Incoming Credit Notes"]},
    {"what": "utility bills", "one": "utility bill", "key": "Account No", "label": "Account Number:", "party": "provider",
     "tot": ["Amount Due:", "Total Due:"], "src": ["Utility Bills", "Electricity Bills", "Facility Bills"]},
    {"what": "contractor invoices", "one": "contractor invoice", "key": "Invoice No", "label": "Invoice #", "party": "contractor",
     "tot": ["Invoice Total:", "Total Due:"], "src": ["Contractor Invoices", "Freelancer Bills"]},
    {"what": "maintenance invoices", "one": "maintenance invoice", "key": "Invoice No", "label": "Invoice Ref:", "party": "contractor",
     "tot": ["Grand Total:", "Total Payable:"], "src": ["Maintenance Invoices", "Facilities\\Invoices"]},
]
APPROVERS = [("the approvals team", "approvals_email", "Approvals team email address."),
             ("the finance controller", "finance_controller_email", "Finance controller email address."),
             ("the CFO", "cfo_email", "CFO email address."), ("my manager", "manager_email", "Your manager's email address."),
             ("the accounts head", "accounts_head_email", "Accounts head email address."),
             ("the budget owner", "budget_owner_email", "Budget owner email address."),
             ("Anita in finance", "anita_email", "Anita's email address.")]
DONE = ["Processed", "Done", "Booked", "Posted", "Filed", "Entered"]
APPROVAL_BODY = [
    "{One} {n} totals {t}, above the {lim} limit. The PDF is attached - please approve.",
    "Please review and approve {one} {n} for {t}; it is over the {lim} limit. PDF attached.",
    "Hi, {one} {n} came in at {t}, which needs approval above {lim}. The original PDF is attached.",
    "{One} {n} ({t}) is over the {lim} approval limit. Could you approve it? The file is attached."]


def f_invoice_intake(B, rng):
    b = B()
    d = rng.choice(INTAKE)
    src = rng.choice(d["src"])
    done = rng.choice(DONE)
    lim = rng.choice([5000, 10000, 25000, 50000, 75000, 100000, 250000, 500000])
    limw = f"{lim:,}" if rng.random() < 0.5 else str(lim)
    who, var, desc = rng.choice(APPROVERS)
    scanned = rng.random() < 0.25
    mode = rng.choice(["ai", "ai", "text"])
    reg_kind = rng.choice(["xlsx", "xlsx", "csv"])
    regname = rng.choice(["Invoice Register", "AP Register", "Bills Log", "Intake Register", "Purchase Ledger"])
    count = rng.random() < 0.35
    # every PDF is moved out of the source folder, so the per-file work is always guarded: a PDF that fails half way
    # never leaves earlier PDFs moved without a register row, and the run carries on (the row is added last)
    err_folder = rng.random() < 0.6
    split = rng.random() < 0.4         # over the limit -> approval folder, else processed
    lits = [src, done, regname, d["key"]]

    sv = b.inp(snake(src) + "_folder", f"The {src} folder.")
    lst = b.s("ooa.file/list", f"List the PDFs in {src}", {"folder": sv, "pattern": "*.pdf"},
              {"files": "files"})
    rp = b.inp(snake(regname) + ("_workbook" if reg_kind == "xlsx" else "_csv"),
               f"The {regname} " + ("workbook." if reg_kind == "xlsx" else "CSV file."), ext=reg_kind)
    if reg_kind == "xlsx":
        pre = [b.s("ooa.excel/open", "Open the register", {"path": rp}),
               b.s("ooa.excel/get_all_cells", "Read the register", {"header": True}, {"table": "register"})]
        post = [b.s("ooa.excel/write_table", "Write the register back", {"table": "$register", "start_cell": "A1",
                                                                          "include_header": True}),
                b.s("ooa.excel/close", "Save and close the register", {"save": True})]
        regw = rng.choice([f"{regname}.xlsx", f"the {regname} workbook", f"our {regname} spreadsheet"])
    else:
        pre = [b.s("ooa.csv/read", "Read the register", {"path": rp, "header": True}, {"table": "register"})]
        post = [b.s("ooa.csv/write", "Save the register", {"table": "$register", "path": rp, "header": True})]
        regw = rng.choice([f"{regname}.csv", f"the {regname} CSV"])

    gn = b.s("ooa.file/get_name", "Get the file name", {"path": "$file"}, {"name": "file_name"})
    work = [b.s("ooa.pdf/read_text_ocr", "Read the scanned PDF with OCR", {"path": "$file"}, {"text": "text"}) if scanned else
            b.s("ooa.pdf/extract_text", "Read the PDF text", {"path": "$file"}, {"text": "text"})]
    if mode == "ai":
        flds = {"number": f"the {d['one']} number", d["party"]: f"the {d['party']} name", "total": "the total amount"}
        with_date = rng.random() < 0.5
        if with_date:
            flds["date"] = f"the {d['one']} date"
        work += [b.s("ooa.genai/extract", f"Pull out the {d['one']} number, {d['party']} and total",
                     {"text": "$text", "fields": flds}, {"fields": "fields"}),
                 b.s("ooa.string/to_number", "Turn the total into a number", {"text": "$fields.total", "ignore_currency": True},
                     {"result": "total"})]
        numv = "$fields.number"
        vals = {d["key"]: numv, d["party"].capitalize(): f"$fields.{d['party']}", "Total": "$total", "File": "$file_name"}
        if with_date:
            vals["Date"] = "$fields.date"
        ex = (f"the {d['one']} number, {d['party']}, " + ("date " if with_date else "") + "and total")
        exw = rng.choice([f"pull out {ex}", f"extract {ex} with AI", f"have AI read {ex}"])
        nt = "${fields.number}"
    else:
        tl = rng.choice(d["tot"])
        lits += [d["label"], tl]
        work += [b.s("ooa.string/extract_text", f"Take the {d['one']} number after '{d['label']}'",
                     {"text": "$text", "after": d["label"], "before": "\n", "trim": True, "ignore_case": True},
                     {"result": "doc_number"}),
                 b.s("ooa.string/extract_text", f"Take the amount after '{tl}'",
                     {"text": "$text", "after": tl, "before": "\n", "trim": True, "ignore_case": True}, {"result": "total_text"}),
                 b.s("ooa.string/to_number", "Turn the total into a number", {"text": "$total_text", "ignore_currency": True},
                     {"result": "total"})]
        numv = "$doc_number"
        vals = {d["key"]: numv, "Total": "$total", "File": "$file_name"}
        exw = rng.choice([f"take the {d['one']} number after '{d['label']}' and the amount after '{tl}'",
                          f"find the number that follows {d['label']} and the amount that follows {tl}",
                          f"read the {d['one']} number (after {d['label']}) and the total (after {tl})"])
        nt = "${doc_number}"
    tt = "${total}"
    av = b.inp(var, desc)
    One = d["one"][0].upper() + d["one"][1:]
    send = b.s("ooa.email/send", f"Ask {who} to approve it",
               {"to": av, "subject": rng.choice([f"Approval needed: {d['one']} {nt} for {tt}", f"Please approve {d['one']} {nt} ({tt})",
                                                 f"{One} {nt} over {limw} - approval required"]),
                "body": rng.choice(APPROVAL_BODY).format(One=One, one=d["one"], n=nt, t=tt, lim=limw),
                "attachments": ["$file"]})
    if rng.random() < 0.25:
        b.retry(send, 3, 30000)
    cond = rng.choice(["$total > " + str(lim), {"condition": "ooa.number/compare",
                                                "args": {"value": "$total", "operator": "greater", "other": lim}}])
    dv = b.inp(snake(done) + "_folder", f"The {done} folder.")

    def into(fv):
        return ref(fv) + "\\${file_name}"
    if split:
        hold = rng.choice(["Needs Approval", "Awaiting Approval", "For Approval", "On Hold"])
        lits.append(hold)
        hv = b.inp(snake(hold) + "_folder", f"The {hold} folder.")
        work.append(b.if_(cond, [send, b.s("ooa.file/move", f"Move it to {hold}", {"source": "$file", "target": into(hv)})],
                          f"If the total is over {limw}",
                          [b.s("ooa.file/move", f"Move it to {done}", {"source": "$file", "target": into(dv)})]))
        movew = rng.choice([f"if the total is over {limw}, email {who} for approval and move the PDF to {hold}; otherwise move it to {done}",
                            f"anything above {limw} goes to {who} by email and into the {hold} folder, the rest is moved to {done}"])
    else:
        work += [b.if_(cond, [send], f"If the total is over {limw}"),
                 b.s("ooa.file/move", f"Move it to {done}", {"source": "$file", "target": into(dv)})]
        movew = rng.choice([f"email {who} with the PDF when the total is more than {limw}, then move the file to the {done} folder",
                            f"move each PDF to {done} afterwards, and if its total is above {limw} also send it to {who} for approval",
                            f"if the amount is over {limw} mail it to {who}; either way move the PDF into {done}"])
    work.append(b.s("ooa.datatable/add_row", "Add a row to the register", {"table": "$register", "values": vals},
                    {"table": "register"}))
    # the register already exists: the request names its columns, so add_row's keys are the user's own headers
    cl = list(vals)
    colsw = ", ".join(cl[:-1]) + " and " + cl[-1]
    descw = {d["key"]: f"the {d['one']} number", "Total": "the total", "File": "the PDF's file name", "Date": f"the {d['one']} date",
             d["party"].capitalize(): f"the {d['party']} name"}
    mapw = ", ".join(f"{descw[c]} under {c}" for c in cl)
    regpart = rng.choice([f"and finally add a row to {regw} with its columns {colsw} filled in",
                          f"and only then record it as a new row in {regw} ({mapw})",
                          f"and last, log it in {regw}, whose columns are {colsw}"])
    lits += cl + [who]
    steps = [lst] + pre
    if count:
        init, inc, size = counter(b, "processed", "$file_name")
        work.append(inc)
        steps.insert(0, init)
    if err_folder:
        ev = b.inp("error_folder", "Folder for files that could not be processed.")
        catch = [b.s("ooa.file/move", "Move the file to the error folder", {"source": "$file", "target": into(ev)}),
                 b.log("Could not process ${file_name}: ${error_message}", "Log the error", "error")]
        errw = rng.choice(["; if a file can't be processed, move it to an error folder and log why (no register row for it)",
                           ". Any PDF that fails goes to the error folder with a log line and is not added to the register"])
    else:
        catch = [b.log("Could not process ${file_name}, left in place: ${error_message}", "Log the error", "error")]
        errw = rng.choice([f"; if a file can't be processed, log why and leave it in {src} (no register row for it), then carry on",
                           f". A PDF that fails stays in {src} with an error logged and gets no register row; go on with the next one"])
    body = [gn, b.try_(work, catch, f"Try to process the {d['one']}")]
    steps += [b.loop("$files", "file", body, f"For each {d['one']} PDF", "String")] + post
    cntw = ""
    if count:
        steps += [size, b.log(f"Processed ${{processed_count}} {d['what']}", "Log how many went through")]
        cntw = rng.choice(["; at the end log how many were processed successfully", ", and log how many went through without errors"])
    sc = "scanned " if scanned else ""
    core = pick(rng, [
        f"process the {sc}{d['what']} in {src}: for every PDF, {exw}, {movew}, {regpart}{errw}{cntw}",
        f"go through each {sc}pdf in the {src} folder, {exw}; {movew}, {regpart}{errw}{cntw}",
        f"{d['one']} intake - read every {sc}PDF in {src}, {exw}, then {movew}, {regpart}{errw}{cntw}",
        f"for all {sc}{d['what']} (PDF) sitting in {src}: read the text, {exw}, {movew}, {regpart}{errw}{cntw}"])
    hing = [f"{src} folder ki har {sc}pdf padho" + (" (OCR se, scan hain)" if scanned else "") +
            f", {exw}, phir {movew}, aur aakhir me {regw} me row add karo ({colsw} columns){errw}{cntw}"]
    req = say(core, rng, hing, lits)
    return final(req, b.flow(f"{One} intake", steps), cl + [who] + ([d["label"]] if mode == "text" else []))


# ================================================================================================= 2. follow-up

# dates: (column, how the body says it, how the request says late)
FOLLOW = [
    {"things": "purchase orders", "one": "PO", "files": ["PO Tracker", "Open POs", "PO Register", "Purchasing Log"],
     "key": ["PO Number", "PO No"], "email": ["Supplier Email", "Vendor Email"],
     "dates": [("Delivery Date", "was due for delivery on"), ("Expected Date", "was expected on"), ("ETA", "had an ETA of")],
     "open": ["Open", "Pending", "Confirmed"], "new": ["Chased", "Followed Up", "Reminder Sent"], "party": "supplier",
     "ask": [("asking for a delivery update", ["Could you send us an updated delivery date?", "Please let us know when it will be delivered."]),
             ("asking when it will ship", ["When can we expect it to ship?", "Please confirm the shipping date."]),
             ("chasing the delivery", ["We still need these goods - please confirm delivery as soon as possible."])],
     "boss": [("procurement", "procurement_email", "Procurement team email address."),
              ("the purchasing manager", "purchasing_manager_email", "Purchasing manager email address.")]},
    {"things": "customer orders", "one": "order", "files": ["Order Book", "Backorders", "Open Orders"],
     "key": ["Order No", "Order ID"], "email": ["Customer Email", "Contact Email"],
     "dates": [("Promised Date", "was promised for"), ("Ship By", "should have shipped by")],
     "open": ["Pending", "Backordered", "In Production"], "new": ["Notified", "Delay Sent"], "party": "customer",
     "ask": [("apologising for the delay", ["We are sorry for the delay and are working to get it to you quickly."]),
             ("with a delay notice", ["This is to let you know it is delayed; we will send a new date shortly."])],
     "boss": [("customer service", "customer_service_email", "Customer service team email address."),
              ("the sales ops team", "sales_ops_email", "Sales ops team email address.")]},
    {"things": "quotations", "one": "quote", "files": ["Quotes Log", "Sent Quotes", "Proposal Tracker"],
     "key": ["Quote No", "Quote ID"], "email": ["Client Email", "Contact Email"],
     "dates": [("Valid Until", "expired on"), ("Follow Up Date", "was due for a follow-up on")],
     "open": ["Sent", "Awaiting Reply"], "new": ["Followed Up", "Chased"], "party": "client",
     "ask": [("asking if they want to go ahead", ["Would you like to go ahead? We can refresh the quote if needed."]),
             ("with a gentle follow-up", ["Just a gentle follow-up - do let us know if you have any questions.",
                                          "Just checking in gently: is there anything else you need from us?"])],
     "boss": [("the sales manager", "sales_manager_email", "Sales manager email address."),
              ("the sales team", "sales_team_email", "Sales team email address.")]},
    {"things": "repair jobs", "one": "job", "files": ["Service Jobs", "Workshop Tracker", "Repairs"],
     "key": ["Job No", "Ticket No"], "email": ["Customer Email", "Owner Email"],
     "dates": [("Promised Date", "was promised for"), ("Due Date", "was due on")],
     "open": ["In Progress", "Waiting Parts"], "new": ["Updated", "Customer Informed"], "party": "customer",
     "ask": [("with a status update", ["Here is a quick status update: we are still working on it."]),
             ("saying it is running late", ["We are sorry, it is running late; we will contact you when it is ready."])],
     "boss": [("the workshop manager", "workshop_manager_email", "Workshop manager email address."),
              ("the service manager", "service_manager_email", "Service manager email address.")]},
    {"things": "sample requests", "one": "request", "files": ["Sample Requests", "Lab Queue"],
     "key": ["Request ID", "Sample No"], "email": ["Requester Email", "Email"],
     "dates": [("Due Date", "was due on"), ("Target Date", "had a target date of")],
     "open": ["Open", "Queued"], "new": ["Escalated", "Chased"], "party": "requester",
     "ask": [("about the delay", ["We are sorry about the delay; the lab is working on it."]),
             ("with an update", ["Here is an update: it is still in the queue and we will report back soon."])],
     "boss": [("the lab manager", "lab_manager_email", "Lab manager email address.")]},
    {"things": "unpaid invoices", "one": "invoice", "files": ["Receivables", "AR Ledger", "Sales Invoices"],
     "key": ["Invoice No", "Invoice Number"], "email": ["Customer Email", "Billing Email"],
     "dates": [("Due Date", "was due for payment on"), ("Payment Due", "was payable by")],
     "open": ["Unpaid", "Outstanding"], "new": ["Reminder Sent", "Dunned"], "party": "customer",
     "ask": [("with a payment reminder", ["This is a friendly reminder - please arrange payment at your earliest convenience."]),
             ("asking when they will pay", ["Could you let us know when we can expect payment?"])],
     "boss": [("the credit controller", "credit_controller_email", "Credit controller email address."),
              ("the accounts team", "accounts_team_email", "Accounts team email address.")]},
    {"things": "equipment loans", "one": "loan", "files": ["Equipment Loans", "Laptop Loans", "Asset Checkouts"],
     "key": ["Asset Tag", "Loan ID"], "email": ["Borrower Email", "Employee Email"],
     "dates": [("Return Date", "was due back on"), ("Due Back", "was due back on")],
     "open": ["Out", "On Loan"], "new": ["Reminded", "Chased"], "party": "borrower",
     "ask": [("asking them to return it", ["Please return it to the IT desk as soon as you can."]),
             ("with a return reminder", ["A quick reminder to bring it back, or reply if you need it longer."])],
     "boss": [("the IT asset team", "it_asset_team_email", "IT asset team email address.")]},
    {"things": "KYC cases", "one": "case", "files": ["KYC Tracker", "Document Requests", "Onboarding Checks"],
     "key": ["Case ID", "Application No"], "email": ["Client Email", "Applicant Email"],
     "dates": [("Deadline", "had a deadline of"), ("Submission Due", "was due by")],
     "open": ["Awaiting Documents", "Pending"], "new": ["Reminder Sent", "Chased"], "party": "applicant",
     "ask": [("asking for the missing documents", ["We are still waiting for your documents - please upload them as soon as possible."]),
             ("with a document reminder", ["This is a reminder that some documents are still missing from your file."])],
     "boss": [("the compliance team", "compliance_team_email", "Compliance team email address.")]},
]
FOLLOW_BODY = [
    "Hello, {one} {key} {verb} {date} and is still marked {st} on our side. {ask}",
    "Hi, a quick note about {one} {key}: it {verb} {date} and we still show it as {st}. {ask}",
    "Dear {party}, {one} {key} {verb} {date}. {ask} Thank you.",
    "Re {one} {key} ({verb} {date}): {ask} Many thanks.",
]


def f_followup(B, rng):
    b = B()
    d = rng.choice(FOLLOW)
    fname = rng.choice(d["files"])
    key = rng.choice(d["key"])
    em, (dc, verb) = rng.choice(d["email"]), rng.choice(d["dates"])
    st, new = rng.choice(d["open"]), rng.choice(d["new"])
    ask, asks = rng.choice(d["ask"])
    ask += rng.choice([f" quoting the {key}", f" (mention the {key})", f", giving the {key}", f" about that {key}"])
    late_days = rng.choice([None, None, 3, 5, 7, 10, 14, 30])
    shape = rng.choice(["update", "update", "report"])
    sheet = rng.choice([None, None, "Sheet1", "Open", d["things"].title(), "Tracker"])
    lits = [fname, key, em, dc, st, new, "Status"] + ([sheet] if sheet else [])
    steps = []
    now = today_midnight(b)
    one = d["one"]
    One = one if one.isupper() else one.capitalize()
    mail = b.s("ooa.email/send", f"Email the {d['party']}",
               {"to": fld(em), "subject": rng.choice([f"{One} {tpl(key)} is past its {dc}", f"Follow-up: {one} {tpl(key)}",
                                                      f"{One} {tpl(key)} - {dc} {tpl(dc)}"]),
                "body": rng.choice(FOLLOW_BODY).format(one=one, key=tpl(key), verb=verb, date=tpl(dc), st=st,
                                                       party=d["party"], ask=rng.choice(asks))})
    if rng.random() < 0.2:
        b.retry(mail, 2, 60000)
    if late_days:
        diff = b.s("ooa.datetime/difference", f"Days since the {dc}", {"start": fld(dc), "end": "$today", "unit": "days"},
                   {"result": "days_late"})
        late_cond = f"$days_late > {late_days}"
        latew = rng.choice([f"more than {late_days} days past the {dc}", f"over {late_days} days late against the {dc}"])
    else:
        diff = None
        late_cond = {"condition": "ooa.datetime/is_before", "args": {"value": fld(dc), "other": "$today", "include_time": False,
                                                                     "time_zone": "UTC"}}
        latew = rng.choice([f"whose {dc} is before today", f"with a {dc} already in the past", f"past the {dc}"])
    count = rng.random() < 0.35
    stamp, dcol = False, None
    who = None
    if shape == "update":
        p = b.inp(snake(fname) + "_workbook", f"The {fname} Excel workbook.", ext="xlsx")
        steps += [b.s("ooa.excel/open", f"Open the {fname} workbook", {"path": p, **({"sheet": sheet} if sheet else {})}),
                  b.s("ooa.excel/get_all_cells", "Read the rows", {"header": True, **({"sheet": sheet} if sheet else {})},
                      {"table": "table"}),
                  ] + now
        stamp = rng.random() < 0.4
        inner = [mail, b.s("ooa.datatable/set_value", f"Set Status to {new}",
                           {"table": "$table", "row": "$i", "column": "Status", "value": new}, {"table": "table"})]
        dcol = rng.choice(["Last Chased", "Chased On", "Follow Up Sent"])
        if stamp:
            lits.append(dcol)
            inner.append(b.s("ooa.datatable/set_value", f"Put today's date in {dcol}",
                             {"table": "$table", "row": "$i", "column": dcol, "value": "$today_text"}, {"table": "table"}))
        if count:
            init, inc, size = counter(b, "chased", fld(key))
            inner.append(inc)
            steps.insert(0, init)
        late_if = b.if_(late_cond, inner, "If it is late")
        body = ([diff] if diff else []) + [late_if]
        # one bad row (an empty date, a mail error) is logged and skipped: the loop finishes and the Status changes of
        # every mail already sent are saved below, so a rerun does not chase them again
        body = [b.try_(body, [b.log(f"Could not chase {one} {tpl(key)}: ${{error_message}}", "Log the row that failed", "error")],
                       f"Try to chase this {one}")]
        node = b.if_(rng.choice([f"$row.Status == '{st}'", f"lower($row.Status) == '{st.lower()}'"]), body,
                     f"Only {st} {d['things']}")
        b.local("i", "Number")
        lp = b.loop("$rows", "row", [node], f"For each {one}", "Dictionary")
        lp["args"]["index"] = "i"
        steps += [records(b, "table"), lp,
                  b.s("ooa.excel/write_table", "Write the updated rows back",
                      {"table": "$table", "start_cell": "A1", "include_header": True, **({"sheet": sheet} if sheet else {})})]
        if rng.random() < 0.5:
            steps.append(b.s("ooa.excel/close", "Save and close the workbook", {"save": True}))
        else:
            steps += [b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
        upd = f"set its Status to {new}" + (f" and put today's date in the {dcol} column" if stamp else "")
        tail = rng.choice([", then save the workbook", "; save the file when done", ", and save it"])
        tail += rng.choice(["; if a row fails (say an empty date or a mail error), log it and carry on with the next",
                            " - a row that fails is logged and skipped, the rest still go through"])
        if count:
            steps += [size, b.log(f"Chased ${{chased_count}} {d['things']}", "Log how many were chased")]
            tail += rng.choice(["; log how many you chased", " and log the count"])
        sh = f" (sheet {sheet})" if sheet else ""
        core = pick(rng, [
            f"open {fname}.xlsx{sh}; for each {one} with Status {st} {latew}, email the {d['party']} at the {em} column {ask}, {upd}{tail}",
            f"chase the {d['things']} in the {fname} workbook{sh}: only rows where Status is {st} and that are {latew.replace('whose ', 'with their ').replace('with a ', 'having a ')} - mail the {em} address {ask} and {upd}{tail}",
            f"go through {fname}.xlsx{sh} and chase every {st} {one} {latew}: send an email to the {em} {ask}, then {upd}{tail}",
            f"check each row of the {fname} spreadsheet{sh}; if the Status is {st} and it's {latew.replace('whose ', 'its ').replace('with a ', 'its ')}, email the {d['party']} ({em}) {ask} and {upd}{tail}"])
        hing = [f"{fname}" + (f" (sheet {sheet})" if sheet else "") + f" me jo {d['things']} Status {st} hain aur {latew} hain, unke {em} pe mail karo {ask} aur Status {new} kar do"
                + (f", {dcol} me aaj ki date daalo" if stamp else "") + " phir file save karo; koi row fail ho to log karke aage badho"]
    else:
        kind, rs, said, _, rsheet = read_table(b, rng, fname, "table", sheet_opts=(None, None, "Sheet1", "Open"))
        if rsheet:
            lits.append(rsheet)
        flt = b.s("ooa.datatable/filter", f"Keep only {st} rows", {"table": "$table", "column": "Status", "operator": "eq", "value": st},
                  {"table": "open_rows"})
        b.local("chased", "List")
        init = b.s("core/set", "Start an empty list", {"variable": "chased", "value": []})
        add = b.s("ooa.list/add_item", "Remember it", {"list": "$chased", "item": {key: fld(key), dc: fld(dc), em: fld(em)}},
                  {"list": "chased"})
        late_if = b.if_(late_cond, [mail, add], "If it is late")
        body = ([diff] if diff else []) + [late_if]
        lp = b.loop("$rows", "row", body, f"For each {st} {one}", "Dictionary")
        outp = b.inp("chased_csv", "CSV file listing what was chased.", ext="csv")
        yes = [b.s("ooa.datatable/from_records", "Make a table of the chased rows", {"records": "$chased"}, {"table": "chased_table"}),
               b.s("ooa.csv/write", "Write the chase list", {"table": "$chased_table", "path": outp})]
        who = None
        if rng.random() < 0.45:
            who, var, desc = rng.choice(d["boss"])
            yes.append(b.s("ooa.email/send", f"Send the chase list to {who}",
                           {"to": b.inp(var, desc), "subject": f"{d['things'].capitalize()} chased: ${{chased_count}}",
                            "body": rng.choice([f"Attached are the ${{chased_count}} {d['things']} we chased.",
                                                f"The chase list ({d['things']}) is attached."]),
                            "attachments": [outp]}))
        quiet = rng.random() < 0.5
        steps += rs + [flt] + now + [records(b, "open_rows"), init, lp,
                       b.s("ooa.list/size", "Count the chased ones", {"list": "$chased"}, {"count": "chased_count"}),
                       b.if_("$chased_count > 0", yes, "Only if anything was chased",
                             [b.log(f"No late {d['things']} to chase", "Log that nothing was late")] if quiet else None)]
        sent = f" and email that CSV to {who}" if who else ""
        onlyw = rng.choice([f"; if any were chased, save them to a CSV{sent}", f". Only when at least one was chased, write them to a csv{sent}",
                            f"; save the chased ones to a CSV{sent} - skip this if nothing was late"])
        qw = rng.choice(["; otherwise just log that nothing was late", ", else log that there was nothing to chase"]) if quiet else ""
        core = pick(rng, [
            f"read {said}, keep only the rows with Status {st}, and for each one {latew} email the {d['party']} ({em} column) {ask}{onlyw}{qw}",
            f"from {said} take the {d['things']} with Status {st}; any that are {latew.replace('whose ', 'with their ').replace('with a ', 'with the ')} get an email to their {em} {ask}{onlyw}{qw}",
            f"filter {said} to Status {st}, chase each {one} {latew} by mailing the {em} address {ask}{onlyw}{qw}"])
        hing = [f"{said} se Status {st} wale {d['things']} nikalo, jo {latew} hain unke {em} pe mail karo {ask}; agar koi chase hua to unki list csv me save karo"
                + (f" aur {who} ko bhejo" if who else "")]
    ppl = [who] if who else []
    return final(say(core, rng, hing, lits + ppl), b.flow(f"Follow up late {d['things']}", steps), ppl)


# ================================================================================================= 3. onboarding

ONBOARD = [
    {"who": "new joiners", "one": "joiner", "files": ["New Joiners", "Starters", "Joiners This Month", "Hires"],
     "key": ["Employee ID", "Emp Code"], "name": ["Full Name", "Employee Name"], "email": ["Personal Email", "Email"],
     "base": ["Employees", "HR\\Staff Files", "Personnel"], "pack": ["Welcome Pack.pdf", "Employee Handbook.pdf", "Induction Guide.pdf"],
     "status": ["New", "Confirmed"], "subs": ["Documents", "Payslips", "Contracts"],
     "cc": [("the HR team", "hr_team_email", "HR team email address."), ("the IT helpdesk", "it_helpdesk_email", "IT helpdesk email address.")]},
    {"who": "new clients", "one": "client", "files": ["New Clients", "Client Signups", "Won Deals"],
     "key": ["Client Code", "Account ID"], "name": ["Company", "Client Name"], "email": ["Contact Email", "Primary Email"],
     "base": ["Clients", "Customer Files", "Accounts\\Clients"], "pack": ["Client Welcome Kit.pdf", "Service Guide.pdf"],
     "status": ["Signed", "Won"], "subs": ["Contracts", "Correspondence", "Invoices"],
     "cc": [("the account manager", "account_manager_email", "Account manager email address."),
            ("the sales team", "sales_team_email", "Sales team email address.")]},
    {"who": "new students", "one": "student", "files": ["Admissions", "New Enrolments", "Intake 2026"],
     "key": ["Student ID", "Roll No"], "name": ["Student Name", "Name"], "email": ["Parent Email", "Email"],
     "base": ["Students", "Student Records"], "pack": ["Orientation Guide.pdf", "Prospectus.pdf"],
     "status": ["Admitted", "Fees Paid"], "subs": ["Assignments", "Reports"],
     "cc": [("the admissions office", "admissions_email", "Admissions office email address.")]},
    {"who": "new suppliers", "one": "supplier", "files": ["Supplier Onboarding", "New Vendors", "Vendor Signups"],
     "key": ["Vendor Code", "Supplier ID"], "name": ["Vendor Name", "Supplier Name"], "email": ["Vendor Email", "Contact Email"],
     "base": ["Vendor Docs", "Suppliers"], "pack": ["Supplier Handbook.pdf", "Code of Conduct.pdf"],
     "status": ["Approved", "Verified"], "subs": ["Certificates", "Bank Details"],
     "cc": [("procurement", "procurement_email", "Procurement team email address.")]},
    {"who": "new tenants", "one": "tenant", "files": ["New Tenants", "Lease Starts"],
     "key": ["Unit No", "Tenant ID"], "name": ["Tenant Name", "Name"], "email": ["Tenant Email", "Email"],
     "base": ["Tenants", "Property Files"], "pack": ["Move-in Guide.pdf", "House Rules.pdf"],
     "status": ["Signed", "Deposit Paid"], "subs": ["Lease", "Inspections"],
     "cc": [("the property manager", "property_manager_email", "Property manager email address.")]},
    {"who": "new members", "one": "member", "files": ["New Members", "Membership Signups"],
     "key": ["Member No", "Membership ID"], "name": ["Member Name", "Name"], "email": ["Member Email", "Email"],
     "base": ["Members", "Club\\Members"], "pack": ["Member Handbook.pdf", "Club Rules.pdf"],
     "status": ["Paid", "Active"], "subs": ["Forms", "Receipts"],
     "cc": [("the membership secretary", "membership_secretary_email", "Membership secretary email address.")]},
    {"who": "new patients", "one": "patient", "files": ["New Registrations", "Patient Signups"],
     "key": ["Patient ID", "MRN"], "name": ["Patient Name", "Name"], "email": ["Patient Email", "Email"],
     "base": ["Patient Files", "Clinic\\Patients"], "pack": ["Patient Information.pdf", "Clinic Guide.pdf"],
     "status": ["Registered", "Confirmed"], "subs": ["Consent Forms", "Referrals"],
     "cc": [("the front desk", "front_desk_email", "Front desk email address.")]},
]
WELCOME_BODY = [
    "Dear {name}, welcome! Your reference is {key}.",
    "Hi {name}, we are glad to have you. Please quote {key} in any message to us.",
    "Hello {name}, welcome on board. Your {keyname} is {key}.",
    "Dear {name}, thank you for joining us. Your reference number is {key}.",
]


def f_onboarding(B, rng):
    b = B()
    d = rng.choice(ONBOARD)
    fname = rng.choice(d["files"])
    key, em, nm = rng.choice(d["key"]), rng.choice(d["email"]), rng.choice(d["name"])
    base, pack = rng.choice(d["base"]), rng.choice(d["pack"])
    kind, steps, said, _, rsheet = read_table(b, rng, fname, "table", sheet_opts=(None, None, "Sheet1", "Joiners" if d["one"] == "joiner" else "Data"))
    bv = b.inp(snake(base) + "_folder", f"The {base} folder.")
    pv = b.inp(snake(pack.rsplit(".", 1)[0]) + "_pdf", f"The {pack} file.", ext="pdf")
    path = ref(bv) + "\\" + tpl(key)
    mk = b.s("ooa.folder/create", f"Create the folder named by {key}", {"path": path, "fail_if_exists": False})
    sub = rng.choice(d["subs"]) if rng.random() < 0.35 else None
    in_sub = bool(sub) and rng.random() < 0.5
    attach = rng.random() < 0.6
    dest = (path + "\\" + sub if in_sub else path) + "\\" + pack
    cp = b.s("ooa.file/copy", f"Copy {pack} into " + (f"the {sub} subfolder" if in_sub else "the new folder"),
             {"source": pv, "target": dest, "overwrite": True}, {"path": "pack_copy"} if attach else None)
    body_txt = rng.choice(WELCOME_BODY).format(name=tpl(nm), key=tpl(key), keyname=key)
    margs = {"to": fld(em), "subject": rng.choice([f"Welcome, {tpl(nm)}!", f"Welcome aboard {tpl(nm)}",
                                                   f"Your {d['one']} pack ({tpl(key)})", f"Welcome - {tpl(key)}"]),
             "body": body_txt + (rng.choice([" Please find the attached guide.", f" Your {pack.rsplit('.', 1)[0]} is attached."]) if attach else "")}
    if attach:
        margs["attachments"] = ["$pack_copy"]
    cc = None
    if rng.random() < 0.3:
        cc, var, desc = rng.choice(d["cc"])
        margs["cc"] = b.inp(var, desc)
    send = b.s("ooa.email/send", f"Send the welcome email to the {d['one']}", margs)
    body = [mk]
    if sub:
        body.append(b.s("ooa.folder/create", f"Create the {sub} subfolder", {"path": path + "\\" + sub, "fail_if_exists": False}))
    body += [cp, send]
    count = rng.random() < 0.35
    if count:
        init, inc, size = counter(b, "welcomed", fld(key))
        body.append(inc)
        steps.insert(0, init)
    skip = rng.random() < 0.3
    if skip:
        body = [b.if_({"condition": "ooa.folder/exists", "args": {"path": path}},
                      [b.log(f"{tpl(key)} already set up, skipped", "Log the skip")], "If the folder already exists", body)]
    filt = rng.random() < 0.35
    st = rng.choice(d["status"])
    if filt:
        body = [b.if_(f"$row.Status == '{st}'", body, f"Only {st} rows")]
    steps += [records(b, "table"), b.loop("$rows", "row", body, f"For each {d['one']}", "Dictionary")]
    tail = ""
    if count:
        steps += [size, b.log(f"Onboarded ${{welcomed_count}} {d['who']}", "Log how many were onboarded")]
        tail = rng.choice(["; log how many were done", ", then log the total"])
    who_ = f"the {d['one']}" + (f" (cc {cc})" if cc else "")
    att = rng.choice([" with the pack attached", ", attaching the copied file"]) if attach else ""
    namew = rng.choice([f" (greet them by their {nm})", f", addressed by {nm}"])
    if in_sub:
        subw = f", add {'an' if sub[0] in 'AEIOU' else 'a'} {sub} subfolder inside it"
        cpw = rng.choice([f"copy {pack} into that {sub} subfolder", f"put a copy of {pack} in the {sub} subfolder"])
    elif sub:
        subw = f", add {'an' if sub[0] in 'AEIOU' else 'a'} {sub} subfolder inside it"
        cpw = rng.choice([f"copy {pack} into the {key} folder itself (not the subfolder)", f"put a copy of {pack} in the main {key} folder"])
    else:
        subw = ""
        cpw = rng.choice([f"copy {pack} into it", f"put a copy of {pack} in that folder"])
    sk = rng.choice([" (skip anyone whose folder already exists)", "; if the folder is already there, skip that row"]) if skip else ""
    fw = rng.choice([f" whose Status is {st}", f" marked {st} in the Status column"]) if filt else ""
    core = pick(rng, [
        f"onboard the {d['who']} listed in {said}: for each one{fw}, make a folder under {base} named with their {key}{subw}, {cpw} and email {who_} at their {em}{namew}{att}{sk}{tail}",
        f"read {said} and for every {d['one']}{fw} create {base}\\<{key}>{subw}, {cpw}, then send a welcome mail to the {em} column"
        + (f" with {cc} in cc" if cc else "") + f"{namew}{att}{sk}{tail}",
        f"set up each {d['one']}{fw} from {said}: new folder in {base} called after the {key}{subw}, {cpw}, and a welcome email to {who_} ({em}){namew}{att}{sk}{tail}"])
    # Hinglish gets its own phrasing for every part (no English fragments spliced into Hindi grammar)
    said_h = (f"{fname}.csv" if kind == "csv" else rng.choice([f"{fname}.xlsx", f"{fname} wali Excel"])) + \
        (f" ki {rsheet} sheet" if rsheet else "")
    fw_h = rng.choice([f" jinka Status {st} hai", f" jo Status me {st} hain"]) if filt else ""
    subw_h = f", uske andar {sub} subfolder bhi banao" if sub else ""
    if in_sub:
        cpw_h = f"{pack} ki copy {sub} subfolder me daalo"
    elif sub:
        cpw_h = f"{pack} ki copy seedha {key} wale folder me daalo (subfolder me nahi)"
    else:
        cpw_h = f"{pack} ki copy usme daalo"
    cc_h = f", {cc} ko cc me rakho" if cc else ""
    name_h = rng.choice([f" ({nm} se greet karke)", f", {nm} likh ke"])
    att_h = rng.choice([", pack attach karke", ", copy ki hui file attach karke"]) if attach else ""
    sk_h = "; jiska folder pehle se hai uski row skip karo" if skip else ""
    tail_h = "; aakhir me kitne hue woh log karo" if count else ""
    hing = [f"{said_h} me har {d['one']}{fw_h} ke liye {base} me uske {key} ke naam se folder banao{subw_h}, {cpw_h}, "
            f"aur {em} pe welcome mail bhejo{name_h}{att_h}{cc_h}{sk_h}{tail_h}"]
    lits = [fname, key, em, nm, base, pack, st, "Status"] + ([sub] if sub else []) + ([rsheet] if rsheet else []) + ([cc] if cc else [])
    # every person the mail goes to (cc included) must be named in the request
    return final(say(core, rng, hing, lits), b.flow(f"Onboard {d['who']}", steps), [cc] if cc else [])


# ============================================================================================ 4. request vs balance

REQS = [
    {"what": "leave requests", "subj": ["Leave Request", "Leave Application", "Time Off"], "book": ["Leave Balances", "Leave Tracker"],
     "key": "Employee ID", "bal": ["Balance", "Days Left", "Leave Balance"], "ask": ("days", "number of days requested", "days"),
     "idf": ("employee_id", "the employee ID"), "unit": "days"},
    {"what": "holiday requests", "subj": ["Holiday Request", "Annual Leave"], "book": ["Holiday Allowance", "Annual Leave"],
     "key": "Staff No", "bal": ["Remaining", "Allowance Left"], "ask": ("days", "number of holiday days asked for", "days"),
     "idf": ("staff_no", "the staff number"), "unit": "days"},
    {"what": "expense approval mails", "subj": ["Expense Approval", "Spend Request"], "book": ["Department Budgets", "Budget Tracker"],
     "key": "Cost Centre", "bal": ["Remaining Budget", "Budget Left"], "ask": ("amount", "amount requested as a number", "amount"),
     "idf": ("cost_centre", "the cost centre code"), "unit": "amount"},
    {"what": "training requests", "subj": ["Training Request", "Course Approval"], "book": ["Training Budgets", "L&D Budget"],
     "key": "Employee ID", "bal": ["Training Budget", "Budget Left"], "ask": ("cost", "course cost as a number", "cost"),
     "idf": ("employee_id", "the employee ID"), "unit": "cost"},
    {"what": "overtime requests", "subj": ["Overtime Request", "OT Approval"], "book": ["Overtime Caps", "OT Tracker"],
     "key": "Employee ID", "bal": ["Hours Left", "OT Hours Remaining"], "ask": ("hours", "overtime hours requested", "hours"),
     "idf": ("employee_id", "the employee ID"), "unit": "hours"},
    {"what": "stationery requests", "subj": ["Stationery Request", "Supplies Order"], "book": ["Team Allowances", "Supplies Budget"],
     "key": "Team Code", "bal": ["Allowance Left", "Budget Left"], "ask": ("amount", "order value as a number", "amount"),
     "idf": ("team_code", "the team code"), "unit": "amount"},
]


def f_request_balance(B, rng):
    b = B()
    d = rng.choice(REQS)
    subj, book, bal = rng.choice(d["subj"]), rng.choice(d["book"]), rng.choice(d["bal"])
    box = rng.choice(["Inbox", "Inbox", "HR", "Requests", "Approvals"])
    unread = rng.random() < 0.7
    reduce_ = rng.random() < 0.6
    nf_reply = rng.random() < 0.5
    # a handled mail must leave the set the next run lists, or it gets a second reply (and a second deduction):
    # unread -> mark it read (explicitly, or by reading it with email/get) or move it; all mails -> move it
    after = rng.choice(["mark", "move", "read"]) if unread else "move"
    done = rng.choice(["Processed", "Answered", "Done", "Handled"])
    con = b.s("ooa.email/connect", "Sign in to the mailbox", {"imap_host": b.inp("imap_host", "Incoming mail server."),
                                                             "user": b.inp("mail_user", "Mailbox user name."),
                                                             "password": b.inp("mail_password", "Mailbox password.", "Credential"),
                                                             "smtp_host": b.inp("smtp_host", "Outgoing mail server.")})
    rphrase = rphrase_h = ""
    if rng.random() < 0.25:
        n, secs = rng.choice([(3, 30), (3, 60), (5, 30)])
        b.retry(con, n, secs * 1000)
        rphrase = rng.choice([f"; retry the mailbox login {n} times, {secs} seconds apart", f" (if sign-in fails, try again up to {n} times with {secs}s waits)"])
        rphrase_h = f"; login fail ho to {n} baar try karo, {secs} second ruk ke"
    bp = b.inp(snake(book) + "_workbook", f"The {book} workbook.", ext="xlsx")
    largs = {"folder": box, "subject_contains": subj}
    if unread:
        largs["status"] = "unread"
    steps = [b.s("ooa.excel/open", f"Open the {book} workbook", {"path": bp}),
             b.s("ooa.excel/get_all_cells", "Read the balances", {"header": True}, {"table": "balances"}),
             con,
             b.s("ooa.email/list", "Find the request emails", largs, {"table": "emails"}),
             b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$emails"}, {"records": "mails"})]
    an, adesc, aw = d["ask"]
    idn, idd = d["idf"]
    gargs = {"id": "$mail.id", "folder": box}
    if after != "read":
        gargs["mark_read"] = False          # marked or moved explicitly at the end of the loop
    body = [b.s("ooa.email/get", "Read the email" + (" (this marks it read)" if after == "read" else ""), gargs, {"email": "email"}),
            b.s("ooa.genai/extract", f"Pull out the {d['key']} and the {aw}",
                {"text": "$email.text", "fields": {idn: idd, an: adesc}}, {"fields": "req"}),
            b.s("ooa.string/to_number", f"Turn the {aw} into a number", {"text": f"$req.{an}"}, {"result": "asked"}),
            b.s("ooa.datatable/lookup", f"Look up the {bal} for that {d['key']}",
                {"table": "$balances", "column": d["key"], "value": f"$req.{idn}", "return_column": bal},
                {"value": "balance", "found": "found", **({"row": "bal_row"} if reduce_ else {})})]
    ok = [b.s("ooa.email/reply", "Reply approved", {"id": "$mail.id", "folder": box,
                                                     "body": rng.choice([f"Approved: you asked for ${{asked}} ({aw}) and your {bal} was ${{balance}}.",
                                                                         f"Good news - your request for ${{asked}} {aw} is approved."])})]
    if reduce_:
        ok += [b.s("ooa.number/calculate", f"Take the {aw} off the balance", {"formula": "$balance - $asked"}, {"result": "new_balance"}),
               b.s("ooa.datatable/set_value", f"Write the new {bal}", {"table": "$balances", "row": "$bal_row", "column": bal,
                                                                      "value": "$new_balance"}, {"table": "balances"}),
               # saved after every approval: a later failure never leaves a sent approval without its deduction
               b.s("ooa.excel/write_table", "Write the balances back", {"table": "$balances", "start_cell": "A1", "include_header": True}),
               b.s("ooa.excel/save", "Save the workbook", {})]
    no = [b.s("ooa.email/reply", "Reply rejected", {"id": "$mail.id", "folder": box,
                                                    "body": rng.choice([f"Sorry, rejected: you asked for ${{asked}} ({aw}) but your {bal} is only ${{balance}}.",
                                                                        f"We can't approve this one: only ${{balance}} left against ${{asked}} requested."])})]
    enough = rng.choice(["$balance >= $asked", {"condition": "ooa.number/compare",
                                                "args": {"value": "$balance", "operator": "greater_or_equal", "other": "$asked"}}])
    if nf_reply:
        node = b.if_("not $found", [b.s("ooa.email/reply", f"Say the {d['key']} was not found",
                                        {"id": "$mail.id", "folder": box, "body": f"We could not find {d['key']} ${{req.{idn}}} in our records."})],
                     f"If the {d['key']} is not in {book}", no)
        node["elseIf"] = [{"condition": enough, "children": ok}]
        nfw = rng.choice([f"; if the {d['key']} isn't in the sheet, reply saying so", f" (reply that the {d['key']} is unknown when it's not found)"])
        nfw_h = f"; {d['key']} sheet me na mile to reply me bata do"
    else:
        # an unknown code must never reach the balance comparison (an empty balance would stop the run half way)
        node = b.if_("not $found", [b.log(f"{d['key']} ${{req.{idn}}} not found in {book}, skipped", f"Log the unknown {d['key']}", "warning")],
                     f"If the {d['key']} is not in {book}", no)
        node["elseIf"] = [{"condition": enough, "children": ok}]
        nfw = rng.choice([f"; if the {d['key']} isn't in the sheet, just log a warning and send no reply",
                          f" (log a warning and give no answer when the {d['key']} is not found)"])
        nfw_h = f"; {d['key']} sheet me na mile to sirf warning log karo, reply mat karo"
    body.append(node)
    if after == "mark":
        body.append(b.s("ooa.email/mark", "Mark it read", {"id": "$mail.id", "folder": box, "status": "read"}))
    elif after == "move":
        body.append(b.s("ooa.email/move", f"Move it to {done}", {"id": "$mail.id", "folder": box, "to_folder": done, "create_folder": True}))
    steps.append(b.loop("$mails", "mail", body, "For each request", "Dictionary"))
    steps.append(b.s("ooa.excel/close", "Close the workbook" + (" (saved after each approval)" if reduce_ else ""), {"save": False}))
    steps.append(b.s("ooa.email/disconnect", "Sign out", {}))
    mails = ("unread " if unread else "") + f"emails with '{subj}' in the subject" + (f" in the {box} folder" if box != "Inbox" else "")
    redw = rng.choice([f" and take the {aw} off the {bal} column (save the workbook after each one)",
                       f", reduce their {bal} by the {aw} and save {book} straight away"]) if reduce_ else ""
    redw_h = f", {bal} me se {aw} kam karke {book} save karo" if reduce_ else ""
    # the mark / move step runs for every mail, unknown codes included: the request says so
    aft = {"mark": rng.choice([", then mark every mail read either way", "; mark each one as read, answered or not"]),
           "move": rng.choice([f"; move every mail to {done} either way", f"; afterwards file each mail in {done}, answered or not"]),
           "read": rng.choice(["; opening a mail marks it read, so the next run skips it", " (reading each mail marks it read, so none is handled twice)"])}[after]
    aft_h = {"mark": ", phir har mail ko read mark karo (reply hua ho ya nahi)", "move": f", phir har mail ko {done} folder me daal do (reply hua ho ya nahi)",
             "read": " (mail padhte hi read ho jaye, taaki dobara na aaye)"}[after]
    howmany = f"how many {aw} are asked for" if aw in ("days", "hours") else f"the {aw} asked for"
    core = pick(rng, [
        f"handle the {d['what']}: read the {mails}, pull out the {d['key']} and {aw} from each, look up that {d['key']} in {book}.xlsx and if the {bal} covers it reply Approved{redw}, otherwise reply Rejected with the {bal}{nfw}{aft}",
        f"for each of the {mails}, extract the {d['key']} and {howmany}, check the {bal} column for that {d['key']} in the {book} workbook; enough left -> approve by reply{redw}, not enough -> reply rejected{nfw}{aft}",
        f"go through {mails}. find the {d['key']} and {aw} in the message, find the {d['key']} row in {book}.xlsx, approve when the {bal} is at least the {aw} asked{redw}, else reject{nfw}{aft}"])
    hing = [f"{box} me " + ("unread " if unread else "") + f"'{subj}' subject wali mails padho, {d['key']} aur {aw} nikaalo, {book} me {bal} check karo, kaafi ho to Approved reply karo{redw_h} warna Rejected{nfw_h}{aft_h}{rphrase_h}"]
    lits = [subj, book, bal, d["key"], box, done]
    return final(say(core + rphrase, rng, hing, lits), b.flow(f"Answer {d['what']}", steps))


# ======================================================================================== 5. threshold per person

THRESH = [
    {"what": "attendance", "files": ["Attendance", "Monthly Attendance", "Attendance Register"], "col": ["Days Present", "Present Days"],
     "lims": [15, 16, 18, 20], "boss": ["Manager Email", "Reporting Manager Email"], "name": ["Employee Name", "Name"], "one": "employee",
     "sheets": ["October", "November", "Summary", "This Month"],
     "to": [("the HR team", "hr_team_email", "HR team email address."), ("the HR manager", "hr_manager_email", "HR manager email address.")]},
    {"what": "timesheet", "files": ["Timesheets", "Hours Logged", "Timesheet Summary"], "col": ["Hours Logged", "Billable Hours"],
     "lims": [120, 140, 150, 160], "boss": ["Team Lead Email", "Manager Email"], "name": ["Name", "Consultant"], "one": "consultant",
     "sheets": ["Week 47", "November", "Totals"],
     "to": [("the delivery manager", "delivery_manager_email", "Delivery manager email address."),
            ("the resourcing team", "resourcing_email", "Resourcing team email address.")]},
    {"what": "training compliance", "files": ["Training Status", "Compliance Tracker", "LMS Export"], "col": ["Modules Completed", "Courses Done"],
     "lims": [3, 4, 5, 6], "boss": ["Manager Email", "Supervisor Email"], "name": ["Employee", "Employee Name"], "one": "employee",
     "sheets": ["Q4", "Mandatory", "Status"],
     "to": [("the L&D team", "ld_team_email", "Learning and development team email address."),
            ("the compliance officer", "compliance_officer_email", "Compliance officer email address.")]},
    {"what": "sales target", "files": ["Sales Scorecard", "Rep Performance", "Target Tracker"], "col": ["Achievement %", "Target Achieved"],
     "lims": [60, 70, 75, 80], "boss": ["Regional Manager Email", "Area Manager Email"], "name": ["Rep Name", "Salesperson"], "one": "rep",
     "sheets": ["Q3", "October", "YTD"],
     "to": [("the head of sales", "head_of_sales_email", "Head of sales email address."),
            ("the sales director", "sales_director_email", "Sales director email address.")]},
    {"what": "call quality", "files": ["QA Scores", "Call Audits", "Quality Report"], "col": ["QA Score", "Quality Score"],
     "lims": [65, 70, 75, 80], "boss": ["Supervisor Email", "Team Lead Email"], "name": ["Agent", "Agent Name"], "one": "agent",
     "sheets": ["Week 46", "November"],
     "to": [("the QA lead", "qa_lead_email", "QA lead email address."),
            ("the contact centre manager", "contact_centre_manager_email", "Contact centre manager email address.")]},
    {"what": "safety training", "files": ["Safety Records", "Site Inductions"], "col": ["Safety Hours", "Toolbox Talks"],
     "lims": [4, 6, 8, 10], "boss": ["Site Manager Email", "Foreman Email"], "name": ["Worker Name", "Name"], "one": "worker",
     "sheets": ["Site A", "November"],
     "to": [("the safety officer", "safety_officer_email", "Safety officer email address.")]},
]
THRESH_BODY = [
    "{name} has {col} of {val}, which is {ow}. Please follow up.",
    "Hi, {name} is at {val} for {col} ({ow}). Could you have a word with them?",
    "Heads-up: {col} for {name} is {val} - that is {ow}. Please check in with them this week.",
    "{name}: {col} = {val} ({ow}). Please review and follow up.",
]


def f_threshold_people(B, rng):
    b = B()
    d = rng.choice(THRESH)
    fname, col, boss, nm = rng.choice(d["files"]), rng.choice(d["col"]), rng.choice(d["boss"]), rng.choice(d["name"])
    lim = rng.choice(d["lims"])
    kind, steps, said, _, sheet = read_table(b, rng, fname, "table", kinds=("xlsx", "xlsx", "csv"),
                                             sheet_opts=(None, None) + tuple(d["sheets"]))
    op = rng.choice([("<", "lt", "less", ["less than", "below", "under"]), ("<=", "le", "less_or_equal", ["{n} or less", "at most"])])
    w = rng.choice(op[3])
    ow = w.replace("{n}", str(lim)) if "{n}" in w else f"{w} {lim}"
    owh = (f"{lim} se kam" if op[0] == "<" else f"{lim} ya usse kam")
    if rng.random() < 0.45:
        ofold = rng.choice(["Reports", "HR Reports", "Exceptions", "Shared"])
        ofv = b.inp(snake(ofold) + "_folder", f"The {ofold} folder for the exception list.")
        pre, outp, oname, olits = out_file(b, rng, ofv, f"{d['what'].title()} Exceptions", "csv", 0.7)
        olits.append(ofold)
        csvw = f"a CSV {oname} in {ofold}"
    else:
        pre, olits, csvw = [], [], "a CSV"
        outp = b.inp(snake(d["what"]) + "_exceptions_csv", "CSV file listing the people below the threshold.", ext="csv")
    mail = b.s("ooa.email/send", f"Tell the manager about the {d['one']}",
               {"to": fld(boss), "subject": rng.choice([f"{d['what'].capitalize()}: {tpl(nm)} is at {tpl(col)}",
                                                        f"{col} {ow}: {tpl(nm)}", f"Follow-up needed for {tpl(nm)}"]),
                "body": rng.choice(THRESH_BODY).format(name=tpl(nm), col=col, val=tpl(col), ow=ow)})
    shape = rng.choice(["loop", "filter"])
    summary = rng.random() < 0.4
    if summary:
        who, var, desc = rng.choice(d["to"])
        hr = b.inp(var, desc)
        ssub = rng.choice([f"{d['what'].capitalize()} - {col} {ow}: ${{low_count}} people", f"${{low_count}} people with {col} {ow}"])
        sbody = rng.choice([f"Attached: ${{low_count}} people with {col} {ow}.",
                            f"Hi, the attached CSV lists the ${{low_count}} people whose {col} is {ow}. Their managers have been emailed.",
                            f"Please find attached the {d['what']} exceptions: ${{low_count}} people with {col} {ow}."])
    if shape == "loop":
        b.local("flagged", "List")
        init = b.s("core/set", "Start an empty list", {"variable": "flagged", "value": []})
        add = b.s("ooa.list/add_item", "Add them to the list", {"list": "$flagged", "item": {nm: fld(nm), col: fld(col), boss: fld(boss)}},
                  {"list": "flagged"})
        cond = rng.choice([f"{fld(col)} {op[0]} {lim}", {"condition": "ooa.number/compare", "args": {"value": fld(col), "operator": op[2], "other": lim}}])
        yes = [b.s("ooa.datatable/from_records", "Make a table of them", {"records": "$flagged"}, {"table": "low_table"})] + pre +               [b.s("ooa.csv/write", "Write the list", {"table": "$low_table", "path": outp, "header": True})]
        if summary:
            yes.append(b.s("ooa.email/send", f"Send the list to {who}", {"to": hr, "subject": ssub, "body": sbody, "attachments": [outp]}))
        steps += [records(b, "table"), init, b.loop("$rows", "row", [b.if_(cond, [mail, add], f"If {col} is {ow}")], f"For each {d['one']}", "Dictionary"),
                  b.s("ooa.list/size", "Count them", {"list": "$flagged"}, {"count": "low_count"}),
                  b.if_("$low_count > 0", yes, "Only if anyone was flagged")]
    else:
        steps += [b.s("ooa.datatable/filter", f"Keep rows where {col} is {ow}", {"table": "$table", "column": col, "operator": op[1], "value": lim},
                      {"table": "low_table", "count": "low_count"})]
        yes = pre + [b.s("ooa.csv/write", "Write the list", {"table": "$low_table", "path": outp, "header": True}), records(b, "low_table"),
               b.loop("$rows", "row", [mail], f"For each flagged {d['one']}", "Dictionary")]
        if summary:
            yes.append(b.s("ooa.email/send", f"Send the list to {who}", {"to": hr, "subject": ssub, "body": sbody, "attachments": [outp]}))
        steps.append(b.if_("$low_count > 0", yes, "If anyone is below the line",
                           [b.log(f"Nobody has {col} {ow}", "Log a clean result")] if rng.random() < 0.6 else None))
    sm = rng.choice([f"; if anyone was flagged send that CSV to {who}", f", and email the CSV to {who} when there is at least one"]) if summary else ""
    smh = f"; koi flag hua ho to woh CSV {who} ko bhejo" if summary else ""
    core = pick(rng, [
        f"read {said}; for each {d['one']} with {col} {ow}, email their manager at the {boss} column with the {nm} and {col}, and write all of them to {csvw}{sm}",
        f"{d['what']} check: in {said} find everyone whose {col} is {ow}, mail the address in {boss} about each one (using their {nm}), then save those rows to {csvw}{sm}",
        f"go through {said} - anyone with {col} {ow} gets reported to their manager ({boss}), naming them by {nm}; also list them in {csvw}{sm}",
        f"take {said}, flag each {d['one']} where {col} is {ow}, send the {boss} a note per person naming the {nm}, and put the flagged list in {csvw}{sm}"])
    hing = [f"{said} padho, jinka {col} {owh} hai unke manager ({boss}) ko unke {nm} ke saath mail karo aur un sabki list {csvw} me likho{smh}"]
    lits = [fname, col, boss, nm] + olits + ([sheet] if sheet else [])
    ppl = [who] if summary else []
    return final(say(core, rng, hing, lits + ppl), b.flow(f"Flag {col} {ow} in {fname}", steps), ppl)


# ================================================================================================ 6. two sources

COMPARE = [
    {"what": "stock", "a": ["System Stock", "ERP Stock", "Book Stock"], "b": ["Physical Count", "Stock Take", "Cycle Count"],
     "key": ["Item Code", "SKU", "Part No"], "ca": ["System Qty", "Book Qty"], "cb": ["Counted Qty", "Physical Qty"], "sheets": ("System", "Count"),
     "to": [("the warehouse manager", "warehouse_manager_email", "Warehouse manager email address."),
            ("the inventory controller", "inventory_controller_email", "Inventory controller email address.")]},
    {"what": "price", "a": ["Old Price List", "Price List 2025"], "b": ["New Price List", "Price List 2026"],
     "key": ["SKU", "Product Code"], "ca": ["Old Price", "Previous Price"], "cb": ["New Price", "Current Price"], "sheets": ("Old", "New"),
     "to": [("the pricing team", "pricing_team_email", "Pricing team email address."),
            ("sales ops", "sales_ops_email", "Sales ops team email address.")]},
    {"what": "bank", "a": ["Cash Book", "GL Export"], "b": ["Bank Statement", "Bank Export"],
     "key": ["Reference", "Txn Ref"], "ca": ["Ledger Amount", "Book Amount"], "cb": ["Bank Amount", "Statement Amount"], "sheets": ("Ledger", "Bank"),
     "to": [("the finance controller", "finance_controller_email", "Finance controller email address."),
            ("the accounts team", "accounts_team_email", "Accounts team email address.")]},
    {"what": "payroll", "a": ["Payroll Run", "Salary Register"], "b": ["HR Master", "Approved Salaries"],
     "key": ["Employee ID", "Emp No"], "ca": ["Paid Salary", "Net Paid"], "cb": ["Approved Salary", "Contract Salary"], "sheets": ("Payroll", "HR"),
     "to": [("the payroll lead", "payroll_lead_email", "Payroll lead email address."),
            ("the HR manager", "hr_manager_email", "HR manager email address.")]},
    {"what": "transfer", "a": ["Dispatch Log", "Goods Sent"], "b": ["Goods Received", "Receiving Log"],
     "key": ["Transfer No", "Consignment No"], "ca": ["Qty Sent", "Dispatched Qty"], "cb": ["Qty Received", "Received Qty"], "sheets": ("Sent", "Received"),
     "to": [("the logistics manager", "logistics_manager_email", "Logistics manager email address."),
            ("the warehouse manager", "warehouse_manager_email", "Warehouse manager email address.")]},
    {"what": "billing", "a": ["Timesheet Hours", "Hours Worked"], "b": ["Invoiced Hours", "Billing Export"],
     "key": ["Project Code", "Job Code"], "ca": ["Hours Worked", "Logged Hours"], "cb": ["Hours Billed", "Invoiced Hours"], "sheets": ("Logged", "Billed"),
     "to": [("the billing team", "billing_team_email", "Billing team email address.")]},
    {"what": "commission", "a": ["CRM Deals", "Closed Deals"], "b": ["Commission Paid", "Payout Report"],
     "key": ["Deal ID", "Opportunity ID"], "ca": ["Expected Commission", "Commission Due"], "cb": ["Commission Paid", "Paid Amount"],
     "sheets": ("Due", "Paid"),
     "to": [("the sales ops team", "sales_ops_email", "Sales ops team email address."),
            ("the commissions analyst", "commissions_analyst_email", "Commissions analyst email address.")]},
]


def f_two_source_diff(B, rng):
    b = B()
    d = rng.choice(COMPARE)
    fa, fb, key = rng.choice(d["a"]), rng.choice(d["b"]), rng.choice(d["key"])
    ca, cb = rng.choice(d["ca"]), rng.choice(d["cb"])
    if ca == cb:
        return None
    same_book = rng.random() < 0.3
    if same_book:
        book = rng.choice([f"{d['what'].capitalize()} Check", "Reconciliation", f"{d['what'].capitalize()} Compare"])
        sa, sb = d["sheets"]
        p = b.inp(snake(book) + "_workbook", f"The {book} workbook.", ext="xlsx")
        steps = [b.s("ooa.excel/open", f"Open {book}", {"path": p, "read_only": True}),
                 b.s("ooa.excel/get_all_cells", f"Read the {sa} sheet", {"sheet": sa}, {"table": "first"}),
                 b.s("ooa.excel/get_all_cells", f"Read the {sb} sheet", {"sheet": sb}, {"table": "second"}),
                 b.s("ooa.excel/close", "Close the workbook", {"save": False})]
        srcw = rng.choice([f"the {sa} and {sb} sheets of {book}.xlsx", f"sheets {sa} and {sb} in the {book} workbook"])
        an, bn = f"the {sa} sheet", f"the {sb} sheet"
        lits = [book, sa, sb]
        short_b = f"{sb} sheet"
    else:
        _, s1, saida, _, sh1 = read_table(b, rng, fa, "first")
        _, s2, saidb, _, sh2 = read_table(b, rng, fb, "second")
        steps = s1 + s2
        srcw = f"{saida} and {saidb}"
        an, bn = saida, saidb
        lits = [fa, fb] + [x for x in (sh1, sh2) if x]
        short_b = fb
    lits += [key, ca, cb]
    jt = rng.choice(["inner", "inner", "left"])
    steps.append(b.s("ooa.datatable/join", f"Join on {key}", {"table": "$first", "other": "$second", "key_columns": [key], "join_type": jt},
                     {"table": "joined"}))
    b.local("diffs", "List")
    with_diff = rng.random() < 0.5
    item = {key: fld(key), ca: fld(ca), cb: fld(cb)}
    if jt == "left":
        item["Issue"] = "different"
    then = []
    if with_diff:
        then.append(b.s("ooa.number/calculate", "Work out the difference", {"formula": f"{fld(cb)} - {fld(ca)}"}, {"result": "gap"}))
        item["Difference"] = "$gap"
    then.append(b.s("ooa.list/add_item", "Add the mismatch", {"list": "$diffs", "item": item}, {"list": "diffs"}))
    tol = d["what"] in ("bank", "payroll", "price", "commission") and rng.random() < 0.4
    cond = ({"condition": "ooa.number/compare", "args": {"value": fld(ca), "operator": "not_equal", "other": fld(cb), "tolerance": 0.01}}
            if tol else rng.choice([f"{fld(ca)} != {fld(cb)}", {"condition": "ooa.number/compare",
                                                                 "args": {"value": fld(ca), "operator": "not_equal", "other": fld(cb)}}]))
    if jt == "left":
        miss = f"missing in {short_b}"
        mitem = {key: fld(key), ca: fld(ca), cb: "", "Issue": miss}
        if with_diff:
            mitem["Difference"] = ""
        node = b.if_({"condition": "ooa.string/is_empty", "args": {"text": fld(cb)}},
                     [b.s("ooa.list/add_item", f"Add it as {miss}", {"list": "$diffs", "item": mitem}, {"list": "diffs"})],
                     f"If there is no {cb} (no match in {short_b})")
        node["elseIf"] = [{"condition": cond, "children": then}]
        loopd = "For each row"
    else:
        node = b.if_(cond, then, f"If {ca} and {cb} differ")
        loopd = "For each matched row"
    steps += [records(b, "joined"), b.s("core/set", "Start an empty list", {"variable": "diffs", "value": []}),
              b.loop("$rows", "row", [node], loopd, "Dictionary"),
              b.s("ooa.list/size", "Count the differences", {"list": "$diffs"}, {"count": "diff_count"})]
    outk = rng.choice(["csv", "csv", "xlsx"])
    ofold = rng.choice(["Reports", "Reconciliations", "Checks", "Outbox"])
    ofv = b.inp(snake(ofold) + "_folder", f"The {ofold} folder for the output file.")
    obase = rng.choice(["differences", f"{d['what'].capitalize()} Differences", f"{d['what'].capitalize()} Mismatches"])
    pre, op_, oname, olits = out_file(b, rng, ofv, obase, outk, 0.45)
    lits += olits + [ofold]
    if outk == "csv":
        wr = [b.s("ooa.csv/write", "Write the differences", {"table": "$diff_table", "path": op_, "header": True})]
        ww = f"{oname} in {ofold}"
    else:
        wr = xlsx_write(b, rng, "$diff_table", op_, desc="Write the differences")
        ww = rng.choice([f"an Excel file {oname} in {ofold}", f"{oname} (a new workbook) in {ofold}"])
    who, var, desc = rng.choice(d["to"])
    send = b.s("ooa.email/send", f"Email the differences to {who}",
               {"to": b.inp(var, desc), "subject": rng.choice([f"{ca} vs {cb}: ${{diff_count}} differences",
                                                               f"${{diff_count}} {key} mismatches ({ca} vs {cb})"]),
                "attachments": [op_],
                "body": rng.choice([f"{an[0].upper() + an[1:]} and {bn} differ on ${{diff_count}} rows. Details attached.",
                                    f"Hi, the comparison on {key} found ${{diff_count}} differences; the file is attached.",
                                    f"Please review the attached list of ${{diff_count}} {key} rows where {ca} and {cb} do not match."])})
    tbl = b.s("ooa.datatable/from_records", "Make a table of the differences", {"records": "$diffs"}, {"table": "diff_table"})
    els = [b.log("No differences found", "Log a clean match")] if rng.random() < 0.5 else None
    # the file is written only when something differs: an empty record list would give an empty, headerless file
    steps.append(b.if_("$diff_count > 0", [tbl] + pre + wr + [send], "Only if there are differences", els))
    vals = f"({key}, {ca}, {cb}" + (", difference" if with_diff else "") + ")"
    wt = rng.choice([f"if anything differs, save those rows with both values" + (" and the difference" if with_diff else "") + f" to {ww} and send it to {who}",
                     f"only when there are differences, write them {vals} to {ww} and email it to {who}"])
    el = rng.choice(["; otherwise log that all matched", ", else just log it"]) if els else ""
    tt = " (ignore differences under 0.01)" if tol else ""
    if jt == "left":
        lt = f" keeping every row of {an}"
        mw = rng.choice([f"; any {key} with no match in {short_b} counts as a difference, marked '{miss}'",
                         f" - rows that have no {cb} because {short_b} lacks that {key} go in as '{miss}'"])
        lits.append(miss)
    else:
        lt = mw = ""
    core = pick(rng, [
        f"compare {srcw} on {key}{lt}, find the rows where {ca} is not the same as {cb}{tt}{mw}; {wt}{el}",
        f"{d['what']} check: match {srcw} by {key}{lt}; every {key} whose {ca} and {cb} don't agree{tt} is a difference{mw}. {wt}{el}",
        f"join {srcw} using {key}{lt} and compare {ca} with {cb}{tt}{mw}. {wt}{el}"])
    hing = [f"{srcw} ko {key} pe milao{lt}, jahan {ca} aur {cb} alag hain{tt}{mw}: {wt}{el}"]
    return final(say(core, rng, hing, lits + [who]), b.flow(f"Compare {ca} with {cb} on {key}", steps), [who])


# =============================================================================================== 7. payment run

PAYRUN = [
    {"what": "supplier payments", "files": ["AP Ageing", "Payables", "Bills Due"], "amt": ["Amount", "Amount Due"], "date": ["Due Date", "Pay By"],
     "status": ["Approved", "Ready To Pay"], "key": ["Invoice No", "Bill Ref"]},
    {"what": "customer refunds", "files": ["Refund Queue", "Refunds Approved"], "amt": ["Refund Amount", "Amount"], "date": ["Refund By", "Due Date"],
     "status": ["Approved", "Verified"], "key": ["Refund ID", "Case No"]},
    {"what": "commission payouts", "files": ["Commission Sheet", "Payouts"], "amt": ["Commission", "Payout"], "date": ["Pay Date", "Due Date"],
     "status": ["Approved", "Signed Off"], "key": ["Agent ID", "Rep Code"]},
    {"what": "contractor payments", "files": ["Contractor Bills", "Freelancer Invoices"], "amt": ["Fee", "Amount"], "date": ["Due Date"],
     "status": ["Approved", "Checked"], "key": ["Bill No", "Invoice Ref"]},
    {"what": "expense reimbursements", "files": ["Expense Claims", "Claims To Pay"], "amt": ["Claim Amount", "Total"], "date": ["Pay By", "Due Date"],
     "status": ["Approved", "Manager Approved"], "key": ["Claim ID", "Claim No"]},
    {"what": "rent payments", "files": ["Lease Payments", "Rent Schedule"], "amt": ["Rent", "Amount"], "date": ["Due Date", "Payment Date"],
     "status": ["Approved", "Scheduled"], "key": ["Lease ID", "Property Code"]},
]
TREASURY = [("treasury", "treasury_email", "Treasury team email address."), ("the finance team", "finance_team_email", "Finance team email address."),
            ("the CFO", "cfo_email", "CFO email address."), ("Meera in accounts", "meera_email", "Meera's email address."),
            ("the payments desk", "payments_desk_email", "Payments desk email address.")]


def f_payment_run(B, rng):
    b = B()
    d = rng.choice(PAYRUN)
    fname, amt, dc, st = rng.choice(d["files"]), rng.choice(d["amt"]), rng.choice(d["date"]), rng.choice(d["status"])
    key = rng.choice(d["key"])
    days = rng.choice([3, 5, 7, 10, 14, 15, 30])
    overdue = rng.random() < 0.4          # True: overdue items are included too
    kind, steps, said, _, sheet = read_table(b, rng, fname, "table", sheet_opts=(None, None, "Open Items", "Due"))
    steps += [b.s("ooa.datatable/filter", f"Keep only {st} rows", {"table": "$table", "column": "Status", "operator": "eq", "value": st},
                  {"table": "approved"})] + today_midnight(b) + [records(b, "approved")]
    b.local("batch", "List")
    steps.append(b.s("core/set", "Start an empty batch", {"variable": "batch", "value": []}))
    diff = b.s("ooa.datetime/difference", f"Days until the {dc}", {"start": "$today", "end": fld(dc), "unit": "days"}, {"result": "days_left"})
    add = b.s("ooa.list/add_item", "Add it to the batch", {"list": "$batch", "item": {key: fld(key), amt: fld(amt), dc: fld(dc)}},
              {"list": "batch"})
    cond = f"$days_left <= {days}" if overdue else f"$days_left >= 0 and $days_left <= {days}"
    steps.append(b.loop("$rows", "row", [diff, b.if_(cond, [add], f"If due within {days} days" + (", overdue included" if overdue else ""))],
                        "For each approved row", "Dictionary"))
    xl = rng.random() < 0.35
    srt = kind == "xlsx" and rng.random() < 0.5
    logt = rng.random() < 0.35
    who, var, desc = rng.choice(TREASURY)
    yes = [b.s("ooa.datatable/from_records", "Make the batch table", {"records": "$batch"}, {"table": "batch_table"})]
    if srt:
        yes.append(b.s("ooa.datatable/sort", f"Sort by {dc}", {"table": "$batch_table", "column": dc}, {"table": "batch_table"}))
    ofold = rng.choice(["Payment Runs", "Payments", "Outbox", "Treasury"])
    ofv = b.inp(snake(ofold) + "_folder", f"The {ofold} folder for the payment file.")
    obase = rng.choice(["Payment Batch", f"{d['what'].title()}", "Payment Run"])
    pre, outp, oname, olits = out_file(b, rng, ofv, obase, "xlsx" if xl else "csv", 0.6, now_var="$now")
    yes += pre
    if xl:
        yes += xlsx_write(b, rng, "$batch_table", outp, desc="Write the payment file")
    else:
        yes.append(b.s("ooa.csv/write", "Write the payment file", {"table": "$batch_table", "path": outp, "header": True}))
    yes += [b.s("ooa.datatable/sum_column", f"Total the {amt}", {"table": "$batch_table", "column": amt}, {"total": "batch_total"})]
    if logt:
        yes.append(b.log(f"Batch of ${{batch_count}} {d['what']}, total ${{batch_total}}", "Log the batch total"))
    span = (f"due within {days} days or already overdue" if overdue else f"due in the next {days} days")
    yes += [b.s("ooa.email/send", f"Send the batch to {who}", {"to": b.inp(var, desc),
                                                              "subject": rng.choice([f"Payment run: ${{batch_count}} {d['what']}, total ${{batch_total}}",
                                                                                     f"{d['what'].capitalize()} batch - ${{batch_total}}"]),
                                                              "body": rng.choice([f"Attached are the {d['what']} {span}: ${{batch_count}} items, ${{batch_total}} in total.",
                                                                                  f"Hi, please find the payment file attached ({d['what']} {span}). Sum of {amt}: ${{batch_total}}."]),
                                                              "attachments": [outp]})]
    steps += [b.s("ooa.list/size", "Count the batch", {"list": "$batch"}, {"count": "batch_count"}),
              b.if_("$batch_count > 0", yes, "Only if anything is due",
                    [b.log(f"No {d['what']} {span}", "Log that nothing is due")] if rng.random() < 0.6 else None)]
    fmt = (f"an Excel file {oname} in {ofold}" if xl else f"a CSV {oname} in {ofold}")
    extra = (f" sorted by {dc}" if srt else "")
    lg = rng.choice(["; also log the batch total", " and log the count and total"]) if logt else ""
    if overdue:
        when = rng.choice([f"whose {dc} is within {days} days (overdue ones included)", f"due within {days} days by {dc}, including anything already overdue"])
        whenh = f"jinki {dc} {days} din ke andar hai (overdue bhi, yaani {span})"
    else:
        when = rng.choice([f"whose {dc} falls in the next {days} days (not the overdue ones)", f"due in the next {days} days by {dc}, leaving out anything already past due"])
        whenh = f"jinki {dc} agle {days} din me hai (overdue wale nahi, yaani {span})"
    core = pick(rng, [
        f"prepare the {d['what']} run: from {said} take the rows with Status {st} {when}, write them{extra} to {fmt} with the {key}, total the {amt} column and email the file with the total to {who}; skip the email if nothing is due{lg}",
        f"read {said}, keep the items with Status {st} {when}, save them ({key}, {amt}, {dc}){extra} as {fmt} and send it to {who} with the sum of {amt}, but only when there is at least one{lg}",
        f"build the {d['what']} batch - rows in {said} where Status is {st} {when} go into {fmt} ({key}, {amt}, {dc}){extra}; add up {amt} and mail the file plus the total to {who} if the batch isn't empty{lg}"])
    hing = [f"{said} me se Status {st} wale {whenh} unko {fmt} me daalo ({key}, {amt}, {dc}){extra}, {amt} ka total nikaalo aur {who} ko bhejo agar batch khaali nahi hai{lg}"]
    lits = [fname, amt, dc, st, key, "Status", ofold] + olits + ([sheet] if sheet else [])
    return final(say(core, rng, hing, lits + [who]), b.flow(f"{d['what'].capitalize()} run", steps), [who])


# ======================================================================================== 8. two-way reconciliation

RECON = [  # bank file names, ledger file names, bank-only marker columns, ledger-only marker columns
    {"bank": ["Bank Statement", "Bank Export", "HDFC Statement", "Statement November"],
     "ledger": ["Cash Book", "GL Export", "Bank Ledger", "Ledger November"],
     "bmark": ["Value Date", "Bank Narration", "Transaction ID"], "lmark": ["Voucher No", "Entry No", "Posting Date"]},
    {"bank": ["Card Settlements", "Gateway Payouts", "Razorpay Settlements"],
     "ledger": ["Sales Ledger", "Receipts Book", "AR Receipts"],
     "bmark": ["Settlement Date", "Payout ID"], "lmark": ["Receipt No", "Voucher No"]},
]
REF_COLS = [("Reference", "Reference"), ("Ref No", "Ref No"), ("Txn Ref", "Txn Ref"), ("UTR", "UTR"),
            ("Reference", "Bank Ref"), ("Cheque No", "Instrument No")]
AMT_COLS = [("Amount", "Amount"), ("Amount", "Amount"), ("Credit", "Credit"), ("Amount", "Ledger Amount"), ("Net Amount", "Net Amount")]
SHEETS2 = [("Unmatched Bank", "Unmatched Ledger"), ("Missing In Ledger", "Missing In Bank"), ("Bank Only", "Ledger Only"),
           ("Not In Books", "Not In Bank")]
RECON_TO = [("the finance controller", "finance_controller_email", "Finance controller email address."),
            ("the accounts team", "accounts_team_email", "Accounts team email address."),
            ("my manager", "manager_email", "Your manager's email address."),
            ("the CFO", "cfo_email", "CFO email address."), ("Meera in accounts", "meera_email", "Meera's email address."),
            ("the auditors", "auditors_email", "Auditors' email address.")]


def f_recon_two_way(B, rng):
    """bank CSV + ledger xlsx -> left join both ways on two keys -> keep the rows whose other-side marker column is empty
    -> one workbook, two named sheets -> email it."""
    b = B()
    d = rng.choice(RECON)
    fb, fl = rng.choice(d["bank"]), rng.choice(d["ledger"])
    bm, lm = rng.choice(d["bmark"]), rng.choice(d["lmark"])
    (rb, rl), (ab, al) = rng.choice(REF_COLS), rng.choice(AMT_COLS)
    s1, s2 = rng.choice(SHEETS2)
    lsheet = rng.choice([None, None, "Sheet1", "Entries", "November"])
    who, var, desc = rng.choice(RECON_TO)
    same = rb == rl and ab == al
    bp = b.inp(snake(fb) + "_csv", f"The {fb} CSV file.", ext="csv")
    lp = b.inp(snake(fl) + "_workbook", f"The {fl} Excel workbook.", ext="xlsx")
    steps = [b.s("ooa.csv/read", f"Read the {fb} CSV", {"path": bp, "header": True, "detect_types": True}, {"table": "bank"}),
             b.s("ooa.excel/open", f"Open the {fl} workbook", {"path": lp, "read_only": True}),
             b.s("ooa.excel/get_all_cells", "Read the ledger rows", {"header": True, **({"sheet": lsheet} if lsheet else {})},
                 {"table": "ledger"}),
             b.s("ooa.excel/close", "Close the ledger", {"save": False})]
    if rng.random() < 0.3:
        steps.insert(1, b.s("ooa.datatable/remove_empty_rows", "Drop blank statement lines", {"table": "$bank"}, {"table": "bank"}))
        blank = rng.choice([" (drop blank lines from the statement first)", ", skipping empty statement rows"])
    else:
        blank = ""
    j1 = {"table": "$bank", "other": "$ledger", "key_columns": [rb, ab], "join_type": "left"}
    j2 = {"table": "$ledger", "other": "$bank", "key_columns": [rl, al], "join_type": "left"}
    if not same:
        j1["other_key_columns"] = [rl, al]
        j2["other_key_columns"] = [rb, ab]
    keep_b = rng.random() < 0.5
    f1 = {"table": "$bank_join", "column": lm, "operator": "empty"}
    f2 = {"table": "$ledger_join", "column": bm, "operator": "empty"}
    if keep_b:            # keep only each side's own columns in the report
        f1["columns"] = [rb, ab, bm]
        f2["columns"] = [rl, al, lm]
    counts = rng.random() < 0.6
    steps += [b.s("ooa.datatable/join", f"Match bank rows to the ledger on {rb} and {ab}", j1, {"table": "bank_join"}),
              b.s("ooa.datatable/filter", f"Keep bank rows with no ledger match (empty {lm})", f1,
                  {"table": "unmatched_bank", **({"count": "bank_missing"} if counts else {})}),
              b.s("ooa.datatable/join", f"Match ledger rows to the bank on {rl} and {al}", j2, {"table": "ledger_join"}),
              b.s("ooa.datatable/filter", f"Keep ledger rows with no bank match (empty {bm})", f2,
                  {"table": "unmatched_ledger", **({"count": "ledger_missing"} if counts else {})})]
    ofold = rng.choice(["Reconciliations", "Bank Recs", "Month End", "Reports"])
    ofv = b.inp(snake(ofold) + "_folder", f"The {ofold} folder for the reconciliation workbook.")
    obase = rng.choice(["Bank Reconciliation", "Recon", "Unmatched Items", f"{fb} Recon"])
    pre, outp, oname, olits = out_file(b, rng, ofv, obase, "xlsx", 0.6)
    steps += pre
    steps.append(b.s("ooa.excel/create_workbook", "Create the reconciliation workbook", {"path": outp, "sheet": s1, "overwrite": True}))
    steps += [b.s("ooa.excel/write_table", f"Write the bank-only rows to {s1}", {"table": "$unmatched_bank", "sheet": s1, "start_cell": "A1",
                                                                               "include_header": True}),
              b.s("ooa.excel/add_sheet", f"Add the {s2} sheet", {"name": s2}),
              b.s("ooa.excel/write_table", f"Write the ledger-only rows to {s2}", {"table": "$unmatched_ledger", "sheet": s2, "start_cell": "A1",
                                                                                  "include_header": True})]
    if rng.random() < 0.5:
        steps += [b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
    else:
        steps.append(b.s("ooa.excel/close", "Save and close the workbook", {"save": True}))
    to = b.inp(var, desc)
    if counts:
        subj = rng.choice([f"Bank reconciliation: ${{bank_missing}} bank / ${{ledger_missing}} ledger items unmatched",
                           f"Unmatched items - {fb} vs {fl}"])
        body = rng.choice([f"{s1}: ${{bank_missing}} rows, {s2}: ${{ledger_missing}} rows. The workbook is attached.",
                           "Hi, the reconciliation is attached. ${bank_missing} bank rows are missing from the ledger and "
                           "${ledger_missing} ledger rows from the bank."])
    else:
        subj = rng.choice([f"Reconciliation {fb} vs {fl}", "Unmatched bank and ledger items"])
        body = rng.choice([f"Please find the reconciliation attached ({s1} and {s2} sheets).",
                           "Hi, attached are the unmatched items from both sides."])
    send = b.s("ooa.email/send", f"Email the workbook to {who}", {"to": to, "subject": subj, "body": body, "attachments": [outp]})
    rw = ""
    if rng.random() < 0.25:
        n, secs = rng.choice([(3, 30), (3, 60), (2, 120)])
        b.retry(send, n, secs * 1000)
        rw = rng.choice([f"; retry the email up to {n} times, {secs} seconds apart", f" (if sending fails, try {n} times with a {secs}s wait)"])
    steps.append(send)
    lgw = ""
    if counts and rng.random() < 0.5:
        steps.append(b.log(f"Unmatched: ${{bank_missing}} in {s1}, ${{ledger_missing}} in {s2}", "Log the counts"))
        lgw = rng.choice(["; log both counts at the end", ", then log how many were unmatched on each side"])
    keys = (f"{rb} and {ab}" if same else f"{rb} + {ab} on the bank side against {rl} + {al} in the ledger")
    sheetw = f" (sheet {lsheet})" if lsheet else ""
    markw = rng.choice([f"a bank row is unmatched when its {lm} comes back empty after the join, a ledger row when its {bm} is empty",
                        f"use the ledger's {lm} and the bank's {bm} columns to spot rows with no match (empty after joining)"])
    colw = (rng.choice([f"; keep only {rb}, {ab}, {bm} for the bank rows and {rl}, {al}, {lm} for the ledger rows",
                        f" with just {rb}, {ab}, {bm} (bank) and {rl}, {al}, {lm} (ledger)"]) if keep_b else "")
    outw = rng.choice([f"put them in a new workbook {oname} in {ofold}: bank rows on a sheet called {s1}, ledger rows on {s2}",
                       f"write both lists into one Excel file {oname} in the {ofold} folder, sheets {s1} and {s2}"])
    core = pick(rng, [
        f"reconcile {fb}.csv with the {fl} workbook{sheetw}{blank}: match on {keys}, find the bank rows missing in the ledger and the "
        f"ledger rows missing in the bank ({markw}){colw}; {outw}, save it and email it to {who}{lgw}{rw}",
        f"do a two-way bank rec: read the {fb} CSV{blank} and {fl}.xlsx{sheetw}, join them both ways on {keys} and keep what has no match "
        f"on the other side ({markw}){colw}. Then {outw}, save and mail the workbook to {who} as an attachment{lgw}{rw}",
        f"compare the {fb} csv against our {fl} Excel{sheetw} using two keys, {keys}{blank}; {markw}. "
        f"{outw[0].upper() + outw[1:]}{colw}, then save and send the file to {who}{lgw}{rw}"])
    hing = [f"{fb} csv aur {fl} Excel{sheetw} ko {keys} pe dono taraf se milao{blank}; {markw}. {outw}, save karke {who} ko "
            f"attachment me bhejo{lgw}{rw}"]
    lits = [fb, fl, rb, rl, ab, al, bm, lm, s1, s2, ofold, who] + olits + ([lsheet] if lsheet else [])
    return final(say(core, rng, hing, lits), b.flow(f"Two-way reconciliation {fb} vs {fl}", steps), [bm, lm, s1, s2, who])


FAMILIES = {
    "invoice_intake": (f_invoice_intake, 1.3),
    "followup_overdue": (f_followup, 1.2),
    "onboarding": (f_onboarding, 1.0),
    "request_vs_balance": (f_request_balance, 1.1),
    "threshold_people": (f_threshold_people, 1.0),
    "two_source_diff": (f_two_source_diff, 1.0),
    "payment_run": (f_payment_run, 0.8),
    "recon_two_way": (f_recon_two_way, 1.0),
}
