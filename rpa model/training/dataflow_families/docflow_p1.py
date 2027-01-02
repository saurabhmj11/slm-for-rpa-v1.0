"""Enterprise accounts-payable automation with Document Automation (DocFlow), the P1 patterns on top of docflow.py:
three-way match (invoice + PO sheet + goods-receipt sheet, tolerance from the request), duplicate check against the
register before posting, an approval chain in amount bands, an SLA review queue (wait until reviewed with a timeout,
escalate in the catch), a time-stamped collection export that never replaces an earlier one (mark collected only after the file is saved, same collector) and an
AP exception report (invalid / failed documents plus the review queue).

Habits every flow shows where they apply: sends retried with a wait (step retry) inside a try whose catch logs the error
and parks the file in a Failed folder (nothing is dropped), unread / review results routed to a Review folder, an AUDIT
log line per document (file, document id, status, outcome), notifications that carry the values and attach the file,
registers read once, changed in memory and written back once (Excel through the excel actions), password-protected
workbooks opened with a Credential input, and the exact names from the request (process, collector, sheets, columns)."""
import re

from gen_targeted import pick, snake
from dataflow_families.docflow import flist, finish, _wrap, REVIEW, FAILED, DONE, COLLECTORS

# ------------------------------------------------------------------------------------------------------------ slots

AP_PROCS = ["Supplier Invoices", "Vendor Invoices", "AP Invoices", "Domestic Invoices", "Import Invoices",
            "Service Invoices", "GST Invoices", "Freight Invoices", "Capex Invoices", "Raw Material Invoices"]
UNITS = ["the Pune plant", "our Chennai unit", "Mumbai HQ", "the Bengaluru R&D centre", "the Gurugram office",
         "the Singapore entity", "the UK subsidiary", "the Dubai branch", "the Hyderabad shared services centre",
         "the Ahmedabad warehouse", "the Noida factory", "the Frankfurt office", "the Kolkata depot"]
IN_FOLDERS = ["Invoices", "AP Inbox", "Incoming Invoices", "Vendor Bills", "Scanned Invoices", "Invoice Scans",
              "AP Scans", "Bills Received"]
F_VENDOR = ["Vendor", "Supplier", "VendorName"]
F_INVNO = ["InvoiceNo", "InvoiceNumber", "BillNo"]
F_TOTAL = ["Total", "InvoiceTotal", "GrandTotal", "NetAmount"]
F_PO = ["PONumber", "PONo", "PurchaseOrder"]
F_QTY = ["Quantity", "Qty", "TotalQty"]
F_EXTRA = ["InvoiceDate", "DueDate", "GSTIN", "Currency", "TaxAmount"]
HOLD = ["Hold", "On Hold", "Mismatch", "Match Exceptions", "Pending Match"]
DUPES = ["Duplicates", "Duplicate Invoices", "Dupes"]
REG_SHEETS = ["Register", "AP Register", "Posted", "Invoices", "Ledger", "Entries"]
PO_SHEETS = ["POs", "Open POs", "Orders", "PO Register", "Purchase Orders"]
GRN_SHEETS = ["GRN", "Receipts", "Goods Receipts", "GRN Register"]
PO_KEYS = ["PO Number", "PO No", "Order No"]
PO_AMTS = ["PO Amount", "Order Value", "Amount"]
GRN_QTYS = ["Received Qty", "GRN Qty", "Qty Received"]
BUYERS = [("the buyer", "buyer_email"), ("the purchase team", "purchase_team_email"), ("procurement", "procurement_email"),
          ("the category manager", "category_manager_email"), ("Anil from purchasing", "anil_email")]
AP_TEAM = [("the AP team", "ap_team_email"), ("the AP lead", "ap_lead_email"), ("Meera in accounts payable", "meera_email"),
           ("the payables desk", "payables_desk_email"), ("the finance ops team", "finance_ops_email")]
MANAGERS = ["the department manager", "the cost centre manager", "the reporting manager", "the plant manager"]
FIN_HEADS = ["the finance head", "the Head of Finance", "the finance controller", "the VP Finance"]
CFOS = ["the CFO", "the Chief Financial Officer", "the group CFO"]
LEADS = [("the AP lead", "ap_lead_email"), ("the AP supervisor", "ap_supervisor_email"), ("the team lead", "team_lead_email"),
         ("Suresh (AP lead)", "suresh_email"), ("the finance controller", "finance_controller_email")]
WAITS = [(10, "10 seconds"), (30, "30 seconds"), (60, "a minute"), (60, "60 seconds"), (120, "2 minutes"), (300, "5 minutes")]
TRIES = [2, 3, 3, 4, 5]
EXPORT_NAMES = ["AP_Export", "Invoice_Export", "Reviewed_Invoices", "DocFlow_Export", "AP_Collected", "Posted_Invoices"]
DATE_FMTS = ["yyyy-MM-dd", "yyyyMMdd", "dd-MM-yyyy"]
STAMP_FMTS = ["yyyy-MM-dd_HHmmss", "yyyyMMdd_HHmmss", "dd-MM-yyyy_HHmmss", "yyyy-MM-dd_HH-mm-ss"]   # a second run the same day gets its own file
SHARES = [r"\\fileserver\finance\exports", r"\\ap-nas01\payables\exports", r"\\corp-fs\AP\DocFlow", r"\\finsrv\shared\ap"]


def doc_kind(rng):
    return rng.choice([("pdf", "PDF invoices", "PDF"), ("pdf", "invoice PDFs", "PDF"), ("pdf", "scanned PDFs", "PDF"),
                       ("tif", "TIFF scans", "TIFF"), ("jpg", "JPG scans", "JPG")])


def ind(n):
    """Indian digit grouping: 500000 -> 5,00,000."""
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


def money(rng, cur, n):
    if cur == "INR":
        opts = [f"INR {n}", f"Rs {n}", f"₹{ind(n)}", f"INR {ind(n)}", f"Rs. {ind(n)}"]
        if n % 100000 == 0 and n >= 100000:
            opts.append(f"{n // 100000} lakh" + ("" if n // 100000 == 1 else ""))
        return rng.choice(opts)
    return rng.choice([f"USD {n}", f"{n} USD", f"USD {n:,}"])


def tries_words(rng, n, w):
    return pick(rng, [f"retry the send up to {n} times, {w} apart", f"if the upload to Document Automation fails, try again up to {n} times with {w} between tries",
                      f"retry it {n} times, waiting {w} each time, when sending fails", f"on a send error retry up to {n} times waiting {w} each time"])


def snd(b, proc, path, wait, out, n, secs):
    return b.retry(b.s("ooa.documents/send", f"Send it to the {proc} process", {"process": proc, "path": path, "wait": wait}, out),
                   n, secs * 1000)


def audit(b, filev, outcome, level="info", status=True):
    msg = f"AUDIT file=${{{filev}}} document_id=${{doc_id}}" + (" status=${status}" if status else "") + f" outcome={outcome}"
    return b.log(msg, f"Audit line: {outcome}", level)


def unit_words(rng):
    u = rng.choice(UNITS) if rng.random() < 0.5 else None
    return (f" for {u}", f" ({u.replace('the ', '').replace('our ', '')})") if u else ("", "")


def register_io(b, rng, label="AP register"):
    """Read the register once (Excel or CSV), change it in memory, write it back once.
    Returns (pre steps, post steps, english, hinglish, literals)."""
    if rng.random() < 0.6:
        sh = rng.choice(REG_SHEETS)
        pth = b.inp(snake(label) + "_workbook", f"The {label} workbook.", ext="xlsx")
        oargs = {"path": pth}
        pw = rng.random() < 0.25
        if pw:
            oargs["password"] = b.inp("register_password", f"Password of the {label} workbook (vault credential).", "Credential")
        pre = [b.s("ooa.excel/open", f"Open the {label}", oargs),
               b.s("ooa.excel/get_all_cells", f"Read the {sh} sheet", {"sheet": sh, "header": True}, {"table": "register"})]
        post = [b.s("ooa.excel/write_table", f"Write the {sh} sheet back", {"table": "$register", "sheet": sh, "include_header": True}),
                b.s("ooa.excel/close", f"Save and close the {label}", {"save": True})]
        pww = pick(rng, [" (it is password protected - take the password from the credential vault)",
                         " - the workbook has a password, use the stored credential"]) if pw else ""
        return pre, post, f"the {sh} sheet of the {label} workbook{pww}", f"{label} workbook ki {sh} sheet" + (
            " (password vault credential se lo)" if pw else ""), [sh]
    pth = b.inp(snake(label) + "_csv", f"The {label} CSV.", ext="csv")
    pre = [b.s("ooa.csv/read", f"Read the {label}", {"path": pth, "header": True}, {"table": "register"})]
    post = [b.s("ooa.csv/write", f"Write the {label} back", {"table": "$register", "path": pth, "header": True})]
    return pre, post, f"the {label} CSV", f"{label} csv", []


def failed_catch(b, rng, filev):
    """Exception path: log the error and park the file in a Failed folder. Every branch moves its file as its LAST step
    (mails attach the original path before that), so the file is still in place when the catch runs; use it with
    guarded(), whose catch goes on past its own errors (continueOnError), so one bad file never stops the loop or the
    register write-back after it. Returns (catch, english, hinglish, folder)."""
    ff = rng.choice(FAILED)
    fv = b.inp(snake(ff) + "_folder", f"The {ff} folder.")
    return ([b.log(f"AUDIT file=${{{filev}}} outcome=error: ${{error_message}}", "Log the error", "error"),
             b.s("ooa.file/move", f"Move it to {ff}", {"source": "$" + filev, "target": fv})],
            pick(rng, [f"if it still fails (or anything else breaks), log the error and move the file to the {ff} folder - one bad file must not stop the others",
                       f"when it keeps failing, write an error to the log, put the file in {ff} and carry on with the next one"]),
            f"phir bhi fail ho to error log karo, file {ff} folder me move karo aur agli file pe chalo", ff)


def guarded(b, body, cat, desc):
    """try [body] catch-all [cat] whose own errors are logged and skipped (the loop always goes on)."""
    t = b.try_(body, cat, desc)
    t["catch"][0]["continueOnError"] = True
    return t


def review_branch(b, rng, filev):
    rf = rng.choice(REVIEW)
    rv = b.inp(snake(rf) + "_folder", f"The {rf} folder.")
    return ([audit(b, filev, "review", "warning"),
             b.s("ooa.file/move", f"Move it to {rf}", {"source": "$" + filev, "target": rv})],
            pick(rng, [f"if it was not read cleanly (needs validation, invalid or failed), move the file to the {rf} folder",
                       f"put anything that does not come back success into the {rf} folder"]),
            f"success na ho to file {rf} folder me move karo", rf)


def done_move(b, rng, filev, names=None):
    df = rng.choice(names or DONE)
    return b.s("ooa.file/move", f"Move it to {df}", {"source": "$" + filev, "target": b.inp(snake(df) + "_folder", f"The {df} folder.")}), df


def staged_done(b, rng):
    """Posted files are only remembered inside the loop and moved to Done AFTER the register is written back: when the
    write-back fails, they are still in the inbox and the next run posts them again (nothing is lost), and a move that
    fails on a name clash only logs a warning. Returns (init step, remember step, after-save steps, Done folder name)."""
    df = rng.choice(DONE)
    dv = b.inp(snake(df) + "_folder", f"The {df} folder.")
    b.local("posted_files", "List")
    init = b.s("core/set", "Start the list of posted files", {"variable": "posted_files", "value": []})
    add = b.s("ooa.list/add_item", "Remember the posted file", {"list": "$posted_files", "item": "$doc"}, {"list": "posted_files"})
    mv = b.try_([b.s("ooa.file/move", f"Move it to {df}", {"source": "$posted_file", "target": dv})],
                [b.log(f"Could not move ${{posted_file}} to {df}: ${{error_message}}", "Log the failed move", "warning")],
                f"Move it to {df}")
    after = [b.loop("$posted_files", "posted_file", [mv], f"For each posted file", "String")]
    return init, add, after, df


def staged_words(rng, df):
    return (pick(rng, [f"only after the register is saved, move the posted files to the {df} folder (a move that fails just logs a warning)",
                       f"once the register is written back, move every posted file to {df} - if a move fails, log a warning"]),
            f"register save hone ke baad hi posted files {df} folder me move karo (move fail ho to warning log)")


def hours(h):
    return f"{h} hour" + ("s" if h != 1 else "")


APPROVAL_FOLDERS = ["Awaiting Approval", "Sent for Approval", "Pending Approval"]

# names the style pass must never lowercase or misspell (folders, fields, sheets, abbreviations)
P1_VOCAB = sorted(set(AP_PROCS + IN_FOLDERS + HOLD + DUPES + APPROVAL_FOLDERS + F_VENDOR + F_INVNO + F_TOTAL + F_PO + F_QTY
                      + F_EXTRA + REG_SHEETS + PO_SHEETS + GRN_SHEETS + PO_KEYS + PO_AMTS + GRN_QTYS + EXPORT_NAMES
                      + ["PO", "GRN", "AP", "SLA", "CFO", "INR", "USD", "GSTIN", "Excel", "CSV", "PO workbook", "GRN workbook",
                         "AP register", "Credit Notes", "Debit Notes", "Document ID", "Reviewed By", "Meera", "Anil", "Suresh",
                         "Kavita"] + MANAGERS + FIN_HEADS + CFOS
                      + [x[0] for x in BUYERS + AP_TEAM + LEADS]))


def done(core, hing, flow, lits=()):
    """finish() with this module's names protected too."""
    return finish(core, hing, flow, list(lits) + P1_VOCAB)


def lower1(s):
    return s[0].lower() + s[1:]


# ------------------------------------------------------------------------------------------------------- families

def f_three_way_match(B, rng):
    """PO sheet + GRN sheet + register read once -> loop invoices: guarded try [send(wait, retry) -> success: lookup the
    PO amount, filter the receipt rows of the PO and sum their qty (partial deliveries) -> within tolerance: register
    row + audit + move to Done; else email the buyer both values (invoice attached) + audit + move to Hold; not success
    -> Review] catch [error log + Failed] -> write the register back. Every handled file leaves the inbox."""
    b = B()
    proc = rng.choice(AP_PROCS)
    uw, uh = unit_words(rng)
    folder = rng.choice(IN_FOLDERS)
    ext, kw, hk = doc_kind(rng)
    fvn, fin, ftot, fpo, fqty = rng.choice(F_VENDOR), rng.choice(F_INVNO), rng.choice(F_TOTAL), rng.choice(F_PO), rng.choice(F_QTY)
    inv_folder = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    po_sheet, po_key, po_amt = rng.choice(PO_SHEETS), rng.choice(PO_KEYS), rng.choice(PO_AMTS)
    grn_qty = rng.choice(GRN_QTYS)
    grn_key = po_key if rng.random() < 0.7 else rng.choice(["PO Ref", "Against PO"])
    n, (secs, ww) = rng.choice(TRIES), rng.choice(WAITS)
    cur = rng.choice(["INR", "INR", "USD"])
    # PO and GRN
    po_path = b.inp("po_workbook", "The purchase order workbook.", ext="xlsx")
    steps = [b.s("ooa.excel/open", "Open the PO workbook", {"path": po_path}),
             b.s("ooa.excel/get_all_cells", f"Read the {po_sheet} sheet", {"sheet": po_sheet, "header": True}, {"table": "po_rows"}),
             b.s("ooa.excel/close", "Close the PO workbook", {"save": False})]
    lits = [po_sheet, po_key, po_amt, grn_qty, grn_key]
    if rng.random() < 0.5:
        grn_sheet = rng.choice(GRN_SHEETS)
        gp = b.inp("grn_workbook", "The goods receipt workbook.", ext="xlsx")
        steps += [b.s("ooa.excel/open", "Open the GRN workbook", {"path": gp}),
                  b.s("ooa.excel/get_all_cells", f"Read the {grn_sheet} sheet", {"sheet": grn_sheet, "header": True}, {"table": "grn_rows"}),
                  b.s("ooa.excel/close", "Close the GRN workbook", {"save": False})]
        grnw, hgrn = f"the {grn_sheet} sheet of the GRN workbook", f"GRN workbook ki {grn_sheet} sheet"
        lits.append(grn_sheet)
    else:
        gp = b.inp("grn_csv", "The goods receipt CSV export.", ext="csv")
        steps.append(b.s("ooa.csv/read", "Read the goods receipts", {"path": gp, "header": True}, {"table": "grn_rows"}))
        grnw, hgrn = "the GRN csv export", "GRN csv"
    pre, post, regw, hreg, rl = register_io(b, rng, "AP register")
    steps += pre
    lits += rl
    # tolerance
    if rng.random() < 0.5:
        pct = rng.choice([1, 2, 2, 3, 5])
        amt_ok = f"abs(toNumber($inv.{ftot}) - toNumber($po_amount)) <= toNumber($po_amount) * {pct / 100}"
        tolw = pick(rng, [f"within {pct}%", f"within {pct} percent", f"within a {pct}% tolerance"])
        htol = f"{pct}% ke andar"
    else:
        tv = rng.choice([100, 500, 1000, 2000]) if cur == "INR" else rng.choice([5, 10, 25, 50])
        amt_ok = f"abs(toNumber($inv.{ftot}) - toNumber($po_amount)) <= {tv}"
        tolw = pick(rng, [f"within {money(rng, cur, tv)}", f"within {money(rng, cur, tv)} either way"])
        htol = f"{cur} {tv} ke andar"
    qexact = rng.random() < 0.6
    if qexact:
        qty_ok = f"toNumber($inv.{fqty}) == toNumber($received)"
        qw, hq = "the quantity must equal the received quantity", "quantity received qty ke barabar ho"
    else:
        qt = rng.choice([1, 2, 5])
        qty_ok = f"abs(toNumber($inv.{fqty}) - toNumber($received)) <= {qt}"
        qw, hq = f"the quantity may differ from the received quantity by at most {qt}", f"quantity me {qt} tak ka fark chalega"
    cond = f"$po_found and $grn_count > 0 and {amt_ok} and {qty_ok}"
    # matched / mismatch branches: every branch moves its file out of the inbox as its LAST step (nothing is sent twice)
    cols = ["Document ID", fvn, fin, fpo, ftot]
    st_init, st_add, st_after, df = staged_done(b, rng)
    sw_, hsw_ = staged_words(rng, df)
    matched = [b.s("ooa.datatable/add_row", "Post it to the AP register",
                   {"table": "$register", "values": {"Document ID": "$doc_id", **{c: f"$inv.{c}" for c in cols[1:]}}}, {"table": "register"}),
               audit(b, "doc", "posted"), st_add]
    hold = rng.choice(HOLD)
    hv = b.inp(snake(hold) + "_folder", f"The {hold} folder.")
    buyer_col = rng.choice(["Buyer Email", "Buyer Mail"]) if rng.random() < 0.5 else None
    # partial deliveries: several receipt rows per PO -> add up their quantities
    look = [b.s("ooa.datatable/lookup", f"Find the {po_amt} of the PO",
                {"table": "$po_rows", "column": po_key, "value": f"$inv.{fpo}", "return_column": po_amt},
                {"value": "po_amount", "found": "po_found"}),
            b.s("ooa.datatable/filter", "Find every receipt row of the PO",
                {"table": "$grn_rows", "column": grn_key, "operator": "eq", "value": f"$inv.{fpo}"},
                {"table": "receipts", "count": "grn_count"}),
            b.s("ooa.datatable/sum_column", f"Add up the {grn_qty}", {"table": "$receipts", "column": grn_qty}, {"total": "received"})]
    if buyer_col:
        look.append(b.s("ooa.datatable/lookup", "Find the buyer of the PO",
                        {"table": "$po_rows", "column": po_key, "value": f"$inv.{fpo}", "return_column": buyer_col},
                        {"value": "buyer"}))
        to, bw, hbw = "$buyer", f"the buyer (the {buyer_col} column of the PO sheet)", f"buyer ko ({buyer_col} column se)"
        lits.append(buyer_col)
    else:
        bn, bvar = rng.choice(BUYERS)
        to = b.inp(bvar, f"Email address of {bn}.")
        bw, hbw = bn, f"{bn} ko"
    body = (f"Invoice ${{inv.{fin}}} from ${{inv.{fvn}}} does not match PO ${{inv.{fpo}}}.\n"
            f"Invoice amount: ${{inv.{ftot}}} / {po_amt}: ${{po_amount}}\n"
            f"Invoice quantity: ${{inv.{fqty}}} / {grn_qty} (all receipts): ${{received}}\nThe invoice is attached and is on hold.")
    mism = [b.s("ooa.email/send", "Email the buyer both values",
                {"to": to, "subject": f"Three-way match failed: invoice ${{inv.{fin}}}", "body": body, "attachments": ["$doc"]}),
            audit(b, "doc", "hold", "warning"),
            b.s("ooa.file/move", f"Move it to {hold}", {"source": "$doc", "target": hv})]
    rev, rvw, hrv, rf = review_branch(b, rng, "doc")
    inner = look + [b.if_(cond, matched, "If invoice, PO and receipt agree", mism)]
    tbody = [snd(b, proc, "$doc", True, {"document_id": "doc_id", "status": "status", "fields": "inv"}, n, secs),
             b.if_("$status == 'success'", inner, "If it was read and checked", rev)]
    cat, cw, hcw, ff = failed_catch(b, rng, "doc")
    steps += [st_init, b.s("ooa.file/list", f"List the {kw}", {"folder": inv_folder, "pattern": f"*.{ext}"}, {"files": "docs"}),
              b.loop("$docs", "doc", [guarded(b, tbody, cat, "Match this invoice")], "For each invoice", "String")]
    steps += post + st_after
    amtw = f"the invoice {ftot} against the {po_amt} on the PO sheet ({tolw}; each invoice bills its whole PO)"
    rcvw = pick(rng, [f"add up {grn_qty} over all receipt rows of that PO (deliveries can be partial)",
                      f"total the {grn_qty} of every receipt row for the PO, since one PO can be received in parts"])
    core = pick(rng, [
        f"run a three-way match on the {kw} in the {folder} folder{uw}: send each to the {proc} process in Document Automation and wait for it ({tries_words(rng, n, ww)}). "
        f"Read the open POs from the {po_sheet} sheet of the PO workbook and the goods receipts from {grnw}, look up the invoice's {fpo} in the {po_key} column" + (f" (the {grn_key} column in the receipts)" if grn_key != po_key else " of both") + ", "
        f"compare {amtw}, {rcvw} and compare {fqty} against it - {qw}. If everything matches, post {flist(cols)} to {regw}; if not (or the PO / receipt is missing), "
        f"email {bw} both values with the invoice attached and move the file to the {hold} folder. {rvw[0].upper() + rvw[1:]}; {cw}. Write the register back once at the end; {sw_}. Write an audit log line per invoice (file, document id, status, outcome)",
        f"do a 3-way match for every {hk} in {folder}{uw}: {proc} process in Document Automation reads it (wait; {tries_words(rng, n, ww)}), PO data comes from the {po_sheet} sheet, "
        f"receipts from {grnw}. Match on {fpo} = {po_key}" + (f" (receipts use {grn_key})" if grn_key != po_key else "") + f"; {ftot} must be {tolw} of {po_amt} (invoices bill the whole PO); {rcvw}, and {qw} ({fqty} vs that total). "
        f"Matched -> add {flist(cols)} to {regw}. Mismatch -> mail {bw} with invoice and PO amounts and quantities, attaching the invoice, then put the file in {hold}. "
        f"{rvw[0].upper() + rvw[1:]}; {cw}. Save the register once at the end; {sw_}. Log file, document id, status and outcome for each one"])
    hing = [f"{folder} folder ki har {hk} invoice{uh} ko {proc} process me bhejo aur wait karo (send fail ho to {n} baar retry, {ww} gap). "
            f"PO workbook ki {po_sheet} sheet aur {hgrn} padho, {fpo} ko {po_key} column se match karo" + (f" (receipts me {grn_key} column)" if grn_key != po_key else "") + f"; {ftot} {po_amt} se {htol} ho (invoice poore PO ka hota hai). "
            f"PO ke saare receipt rows ka {grn_qty} jodo (partial delivery hoti hai) aur {hq} ({fqty} vs total). "
            f"Match ho to {flist(cols)} {hreg} me post karo, warna {hbw} dono values ke saath invoice attach karke mail karo aur file {hold} folder me daalo. "
            f"{hrv}; {hcw}. End me register ek baar save karo; {hsw_}. Har invoice ki audit log line likho (file, document id, status, outcome)"]
    return done(core, hing, b.flow(f"{proc} three-way match", steps), lits + cols + [fqty, folder, hold, df])


def f_duplicate_check(B, rng):
    """register read once -> loop invoices: try [send(wait, retry) -> success: filter register on vendor + invoice no ->
    duplicate: (mail AP) + warning audit + move to Duplicates; new: add_row + audit + move to Done; else Review]
    catch [Failed] -> write back. Every handled file leaves the inbox, so the next run never re-posts it."""
    b = B()
    proc = rng.choice(AP_PROCS)
    uw, uh = unit_words(rng)
    folder = rng.choice(IN_FOLDERS)
    ext, kw, hk = doc_kind(rng)
    fvn, fin, ftot = rng.choice(F_VENDOR), rng.choice(F_INVNO), rng.choice(F_TOTAL)
    extra = rng.sample(F_EXTRA, rng.choice([0, 1, 2]))
    rc_v = rng.choice(["Vendor", "Supplier", "Vendor Name"])
    rc_i = rng.choice(["Invoice No", "Invoice Number", "Bill No"])
    rc_t = rng.choice(["Amount", "Total", "Invoice Amount"])
    n, (secs, ww) = rng.choice(TRIES), rng.choice(WAITS)
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    pre, post, regw, hreg, rl = register_io(b, rng, rng.choice(["AP register", "invoice register", "posting register"]))
    dup = rng.choice(DUPES)
    dv = b.inp(snake(dup) + "_folder", f"The {dup} folder.")
    chk = b.s("ooa.datatable/filter", "Look for the same vendor and invoice number in the register",
              {"table": "$register", "column": rc_i, "operator": "eq", "value": f"$inv.{fin}",
               "more_conditions": [{"column": rc_v, "operator": "eq", "value": f"$inv.{fvn}"}], "match": "all"},
              {"count": "dup_count"})
    values = {"Document ID": "$doc_id", rc_v: f"$inv.{fvn}", rc_i: f"$inv.{fin}", rc_t: f"$inv.{ftot}"}
    for e in extra:
        values[e] = f"$inv.{e}"
    dupb = [audit(b, "doc", "duplicate", "warning"), b.s("ooa.file/move", f"Move it to {dup}", {"source": "$doc", "target": dv})]
    mail_dup = rng.random() < 0.35
    if mail_dup:
        an, av = rng.choice(AP_TEAM)
        dupb.insert(0, b.s("ooa.email/send", "Tell AP about the duplicate",
                           {"to": b.inp(av, f"Email address of {an}."), "subject": f"Duplicate invoice ${{inv.{fin}}} skipped",
                            "body": f"Invoice ${{inv.{fin}}} from ${{inv.{fvn}}} for ${{inv.{ftot}}} is already in the register and was not posted again. The file is attached.",
                            "attachments": ["$doc"]}))
        dmw, hdm = f" (first email {an} the vendor, invoice number and amount with the file attached)", f" (pehle {an} ko vendor, invoice no aur amount file ke saath mail karo)"
    else:
        dmw = hdm = ""
    st_init, st_add, st_after, df = staged_done(b, rng)
    newb = [b.s("ooa.datatable/add_row", "Add the new invoice to the register", {"table": "$register", "values": values}, {"table": "register"}),
            audit(b, "doc", "posted"), st_add]
    sw_, hsw_ = staged_words(rng, df)
    xw_ = f"; {sw_}, so they are not picked up again"
    hxw = f"; {hsw_} taaki dobara na uthe"
    rev, rvw, hrv, rf = review_branch(b, rng, "doc")
    tbody = [snd(b, proc, "$doc", True, {"document_id": "doc_id", "status": "status", "fields": "inv"}, n, secs),
             b.if_("$status == 'success'", [chk, b.if_("$dup_count > 0", dupb, "If it is already in the register", newb)],
                   "If it was read and checked", rev)]
    cat, cw, hcw, ff = failed_catch(b, rng, "doc")
    steps = pre + [st_init, b.s("ooa.file/list", f"List the {kw}", {"folder": fv, "pattern": f"*.{ext}"}, {"files": "docs"}),
                   b.loop("$docs", "doc", [guarded(b, tbody, cat, "Check and post this invoice")], "For each invoice", "String")] + post + st_after
    cols = list(values)
    core = pick(rng, [
        f"post the {kw} from the {folder} folder{uw} without double posting: read {regw} first, then send each file to the {proc} process in Document Automation and wait ({tries_words(rng, n, ww)}). "
        f"Before posting, look up the {fvn} and {fin} in the {rc_v} and {rc_i} columns of the register - if that vendor + invoice number is already there it is a duplicate: skip it, log a warning and move the file to the {dup} folder{dmw}. "
        f"If it is new, add a row with {flist(cols)} ({fvn} -> {rc_v}, {fin} -> {rc_i}, {ftot} -> {rc_t}){xw_}. {rvw[0].upper() + rvw[1:]}; {cw}. Save the register at the end and keep an audit log line per file (file, document id, status, outcome)",
        f"run a duplicate check for {proc}{uw}: every {hk} in {folder} goes to Document Automation ({proc}, wait for the result; {tries_words(rng, n, ww)}). "
        f"Compare against {regw}: same {rc_v} and same {rc_i} as the invoice's {fvn} / {fin} means duplicate -> don't post, move it to {dup}, warning in the log{dmw}. "
        f"Otherwise append {flist(cols)} (the {rc_t} is the {ftot}){xw_}. {rvw[0].upper() + rvw[1:]}; {cw}. Write the register back once at the end; audit log per document with file, document id, status and outcome"])
    hing = [f"{folder} folder ke {hk} invoices{uh} ko {proc} process me bhejo (wait karo, fail pe {n} baar retry {ww} gap). Post karne se pehle {hreg} me {rc_v} + {rc_i} check karo "
            f"({fvn}, {fin}); pehle se hai to duplicate hai - skip karo, warning log karo aur file {dup} folder me move karo{hdm}. Naya ho to {flist(cols)} ki row jodo ({rc_t} = {ftot}){hxw}. "
            f"{hrv}; {hcw}. End me register save karo, har file ki audit log line (file, document id, status, outcome)"]
    return done(core, hing, b.flow(f"{proc} duplicate check", steps), cols + [rc_v, rc_i, rc_t, dup, fvn, fin, ftot, folder, df] + extra)


def f_approval_chain(B, rng):
    """try [send(wait, retry) -> success: else-if bands on Total -> auto-post (register row) / manager / finance head /
    CFO (email with values + the invoice attached) + audit; else Review] catch [error log + notify AP / Failed folder].
    One invoice, or every invoice in a folder (register read once, written back once; auto-posted files move to Done,
    routed ones to an Awaiting Approval folder, so a later run neither re-posts nor re-asks)."""
    b = B()
    proc = rng.choice(AP_PROCS)
    uw, uh = unit_words(rng)
    ext, kw, hk = doc_kind(rng)
    fvn, fin, ftot = rng.choice(F_VENDOR), rng.choice(F_INVNO), rng.choice(F_TOTAL)
    cur = rng.choice(["INR", "INR", "INR", "USD"])
    if cur == "INR":
        a, m, c = rng.choice([(25000, 200000, 1000000), (50000, 500000, 2500000), (10000, 100000, 500000), (100000, 1000000, 5000000)])
    else:
        a, m, c = rng.choice([(1000, 10000, 50000), (500, 5000, 25000), (2500, 25000, 100000)])
    folder_mode = rng.random() < 0.45
    if folder_mode:
        folder = rng.choice(IN_FOLDERS)
        fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
        filev = "doc"
    else:
        b.inp("invoice_file", f"The invoice ({hk}).", ext=ext)
        filev = "invoice_file"
    doc = "$" + filev
    n, (secs, ww) = rng.choice(TRIES), rng.choice(WAITS)
    mgr, fh, cfo = rng.choice(MANAGERS), rng.choice(FIN_HEADS), rng.choice(CFOS)
    tot = f"toNumber($inv.{ftot})"
    show = f"Invoice ${{inv.{fin}}} from ${{inv.{fvn}}} for {cur} ${{inv.{ftot}}} needs your approval."

    appr = rng.choice(APPROVAL_FOLDERS) if folder_mode else None
    apv = b.inp(snake(appr) + "_folder", f"The {appr} folder.") if folder_mode else None

    def approver(who, band):
        var = snake(who.replace("the ", "")) + "_email"
        st = [b.s("ooa.email/send", f"Ask {who} to approve",
                  {"to": b.inp(var, f"Email address of {who}."), "subject": f"Approval needed: invoice ${{inv.{fin}}}",
                   "body": show + f"\nYou approve the {band} band. Document id: ${{doc_id}}. The invoice is attached.", "attachments": [doc]}),
              audit(b, filev, f"sent to {who.replace('the ', '')}")]
        if folder_mode:     # out of the inbox, so the next run does not ask again
            st.append(b.s("ooa.file/move", f"Move it to {appr}", {"source": doc, "target": apv}))
        return st
    row = {"Document ID": "$doc_id", fvn: f"$inv.{fvn}", fin: f"$inv.{fin}", ftot: f"$inv.{ftot}"}
    pre, post_loop, lits = [], [], []
    if folder_mode:
        pre, post_loop, regw, hreg, lits = register_io(b, rng, "AP register")
        post = [b.s("ooa.datatable/add_row", "Auto-post the invoice", {"table": "$register", "values": row}, {"table": "register"})]
        pw, hpw = f"auto-post it: add Document ID, {fvn}, {fin} and {ftot} to {regw}", f"{hreg} me Document ID, {fvn}, {fin}, {ftot} jodo"
    elif rng.random() < 0.5:
        sh = rng.choice(REG_SHEETS)
        rp = b.inp("ap_register_workbook", "The AP register workbook.", ext="xlsx")
        post = [b.s("ooa.excel/open", "Open the AP register", {"path": rp}),
                b.s("ooa.excel/get_all_cells", f"Read the {sh} sheet", {"sheet": sh, "header": True}, {"table": "register"}),
                b.s("ooa.datatable/add_row", "Add the invoice", {"table": "$register", "values": row}, {"table": "register"}),
                b.s("ooa.excel/write_table", f"Write the {sh} sheet back", {"table": "$register", "sheet": sh, "include_header": True}),
                b.s("ooa.excel/close", "Save and close", {"save": True})]
        pw, hpw = f"auto-post it: add Document ID, {fvn}, {fin} and {ftot} to the {sh} sheet of the AP register workbook", f"AP register workbook ki {sh} sheet me Document ID, {fvn}, {fin}, {ftot} jodo"
        lits = [sh]
    else:
        rp = b.inp("ap_register_csv", "The AP register CSV.", ext="csv")
        post = [b.s("ooa.datatable/from_records", "Make the register row", {"records": [row]}, {"table": "row"}),
                b.s("ooa.csv/write", "Append it to the AP register", {"table": "$row", "path": rp, "append": True, "header": False})]
        pw, hpw = f"auto-post it: append Document ID, {fvn}, {fin} and {ftot} to the AP register CSV", f"AP register csv me Document ID, {fvn}, {fin}, {ftot} append karo"
    mvw = hmv = ""
    post.append(audit(b, filev, "auto-posted"))
    df = None
    st_init, st_after = None, []
    if folder_mode:     # a folder run always clears the inbox, but only once the register is saved
        st_init, st_add, st_after, df = staged_done(b, rng)
        post.append(st_add)
        sw_, hsw_ = staged_words(rng, df)
        mvw, hmv = f" ({sw_})", f" ({hsw_})"
    elif rng.random() < 0.4:     # one file: moved only when asked
        mv, df = done_move(b, rng, filev)
        post.append(mv)
        mvw, hmv = f" and move the file to the {df} folder", f" aur file {df} folder me move karo"
    A, M, C = money(rng, cur, a), money(rng, cur, m), money(rng, cur, c)
    node = b.if_(f"{tot} <= {a}", post, f"Up to {a}: auto-post")
    # the mail names the band, not its amount (the request may write it as 50 lakh or Rs 50,00,000)
    node["elseIf"] = [{"condition": f"{tot} <= {m}", "children": approver(mgr, "middle")},
                      {"condition": f"{tot} <= {c}", "children": approver(fh, "upper")}]
    node["else"] = approver(cfo, "top")
    rev, rvw, hrv, rf = review_branch(b, rng, filev)
    tbody = [snd(b, proc, doc, True, {"document_id": "doc_id", "status": "status", "fields": "inv"}, n, secs),
             b.if_("$status == 'success'", [node], "If it was read and checked", rev)]
    if folder_mode:
        cat, cw, hcw, ff = failed_catch(b, rng, filev)
        steps = pre + [st_init, b.s("ooa.file/list", f"List the {kw}", {"folder": fv, "pattern": f"*.{ext}"}, {"files": "docs"}),
                       b.loop("$docs", "doc", [guarded(b, tbody, cat, "Route this invoice")], "For each invoice", "String")] + post_loop + st_after
        src, hsrc = f"every {hk} invoice in the {folder} folder{uw}", f"{folder} folder ki har {hk} invoice{uh}"
        what = "each"
        aw = f" After an approval mail, move the file to the {appr} folder so nobody is asked twice."
        haw = f" Approval mail ke baad file {appr} folder me move karo."
    else:
        an, av = rng.choice(AP_TEAM)
        cat = [b.log("AUDIT file=${invoice_file} outcome=error: ${error_message}", "Log the error", "error"),
               b.s("ooa.email/send", f"Tell {an}", {"to": b.inp(av, f"Email address of {an}."), "subject": "Invoice could not be processed",
                                                   "body": "${invoice_file} could not be processed: ${error_message}", "attachments": [doc]})]
        steps = [b.try_(tbody, cat, "Route the invoice")]
        cw, hcw = (pick(rng, [f"if sending fails for good or anything after it fails (the register, a mail), log the error and email {an} with the file and the error",
                              f"if the send or any later step fails, log the error and mail {an} the file with what went wrong"]),
                   f"send ya uske baad kuch bhi fail ho to error log karke {an} ko file aur error ke saath mail karo")
        src, hsrc = f"this {hk} invoice{uw}", f"invoice{uh}"
        what = "it"
        aw = haw = ""
    bands = pick(rng, [
        f"up to {A} -> {pw}{mvw}; above that up to {M} -> email {mgr}; up to {C} -> email {fh}; anything over {C} -> email {cfo}",
        f"{ftot} of {A} or less: {pw}{mvw}. More than {A} but not over {M}: {mgr} approves. Over {M} up to {C}: {fh}. Above {C}: {cfo}"])
    core = pick(rng, [
        f"route {src} for approval: send {what} to the {proc} process in Document Automation and wait ({tries_words(rng, n, ww)}). Based on the {ftot}: {bands}. "
        f"Each approval email must show the {fin}, {fvn} and amount and have the invoice attached.{aw} {rvw[0].upper() + rvw[1:]}; {cw}. Log an audit line (file, document id, status, outcome)",
        f"set up the {proc} approval chain for {src}: read {what} with Document Automation (wait for the result, {tries_words(rng, n, ww)}), then {bands}. "
        f"Mails carry {fvn}, {fin}, {ftot} and the document id plus the invoice as attachment.{aw} {rvw[0].upper() + rvw[1:]}; {cw}. Audit log line with file, document id, status and outcome"])
    hing = [f"{hsrc} ko {proc} process me bhejo, wait karo (fail ho to {n} baar retry, {ww} gap). {ftot} {a} tak ho to {hpw}{hmv}; {m} tak {mgr} ko approval mail; "
            f"{c} tak {fh} ko; usse upar {cfo} ko. Har mail me {fvn}, {fin}, amount aur invoice attachment ho.{haw} {hrv}; {hcw}. Audit log line likho"]
    extra_l = ([folder, appr] if folder_mode else []) + ([df] if df else [])
    return done(core, hing, b.flow(f"{proc} approval chain", steps), lits + [ftot, fvn, fin, "Document ID"] + extra_l)


def f_sla_review_queue(B, rng):
    """try [send(no wait, retry) -> wait_for_document until reviewed, SLA timeout -> validated/success: register +
    audit (+ move to Done); invalid: notify with reviewed_by and the read fields (a reviewer gives no reason; `error`
    is only why READING failed); failed: error log with that error; else log] catch DOCS.WAIT_TIMEOUT [SLA
    escalation email + warning] catch-all [error log + failure email with the error]."""
    b = B()
    proc = rng.choice(AP_PROCS + ["Credit Notes", "Debit Notes"])
    uw, uh = unit_words(rng)
    ext, kw, hk = doc_kind(rng)
    doc = b.inp("document_file", f"The document to send ({hk}).", ext=ext)
    h = rng.choice([1, 2, 4, 6, 8, 12, 24])
    every = rng.choice([None, 60, 300, 600])
    n, (secs, ww) = rng.choice(TRIES), rng.choice(WAITS)
    fvn, fin, ftot = rng.choice(F_VENDOR), rng.choice(F_INVNO), rng.choice(F_TOTAL)
    wargs = {"document_id": "$doc_id", "until": "reviewed", "timeout_seconds": h * 3600}
    if every:
        wargs["check_every_seconds"] = every
    wait = b.s("ooa.documents/wait_for_document", f"Wait up to {h} h (SLA) for the review", wargs,
               {"status": "status", "fields": "inv", "reviewed_by": "reviewer", "error": "read_error"})
    cols = ["Document ID", fvn, fin, ftot, "Reviewed By"]
    vals = {"Document ID": "$doc_id", fvn: f"$inv.{fvn}", fin: f"$inv.{fin}", ftot: f"$inv.{ftot}", "Reviewed By": "$reviewer"}
    if rng.random() < 0.5:
        sh = rng.choice(REG_SHEETS)
        rp = b.inp("approved_workbook", "The approved invoices workbook.", ext="xlsx")
        ok = [b.s("ooa.excel/open", "Open the approved register", {"path": rp}),
              b.s("ooa.excel/get_all_cells", f"Read the {sh} sheet", {"sheet": sh, "header": True}, {"table": "register"}),
              b.s("ooa.datatable/add_row", "Add the approved document", {"table": "$register", "values": vals}, {"table": "register"}),
              b.s("ooa.excel/write_table", f"Write the {sh} sheet back", {"table": "$register", "sheet": sh, "include_header": True}),
              b.s("ooa.excel/close", "Save and close", {"save": True})]
        okw, hok, lits = f"add {flist(cols)} to the {sh} sheet of the approved workbook", f"approved workbook ki {sh} sheet me {flist(cols)} jodo", [sh]
    else:
        rp = b.inp("approved_csv", "The approved register CSV.", ext="csv")
        ok = [b.s("ooa.datatable/from_records", "Make the row", {"records": [vals]}, {"table": "row"}),
              b.s("ooa.csv/write", "Append it to the approved register", {"table": "$row", "path": rp, "append": True, "header": False})]
        okw, hok, lits = f"append {flist(cols)} to the approved register CSV", f"approved register csv me {flist(cols)} append karo", []
    mvw = hmv = ""
    if rng.random() < 0.45:
        df = rng.choice(DONE)
        ok.append(b.s("ooa.file/move", f"Move the file to {df}", {"source": doc, "target": b.inp(snake(df) + "_folder", f"The {df} folder.")}))
        mvw, hmv = f" and move the file to the {df} folder", f" aur file {df} folder me move karo"
    ok.append(audit(b, "document_file", "posted"))
    rn, rvar = rng.choice(AP_TEAM)
    rej = [b.s("ooa.email/send", f"Tell {rn} it was rejected",
               {"to": b.inp(rvar, f"Email address of {rn}."), "subject": f"{proc}: document rejected in review",
                "body": f"${{document_file}} (document ${{doc_id}}) was rejected in review by ${{reviewer}}.\n{fvn}: ${{inv.{fvn}}}\n{fin}: ${{inv.{fin}}}\n{ftot}: ${{inv.{ftot}}}\nThe file is attached.",
                "attachments": [doc]}),
           audit(b, "document_file", "rejected", "warning")]
    node = b.if_("$status == 'validated' or $status == 'success'", ok, "If it was approved (or read cleanly with no review needed)",
                 [b.log("Review ended with ${status}", "Log any other result", "warning")])
    node["elseIf"] = [{"condition": "$status == 'invalid'", "children": rej},
                      {"condition": "$status == 'failed'", "children": [
                          b.log("AUDIT file=${document_file} document_id=${doc_id} status=${status} outcome=read failed: ${read_error}",
                                "Log why reading failed", "error")]}]
    ln, lvar = rng.choice(LEADS)
    lto = b.inp(lvar, f"Email address of {ln}.")
    hw = hours(h)
    esc = [b.s("ooa.email/send", f"Escalate to {ln}",
               {"to": lto, "subject": f"SLA breach: {proc} review not done in {hw}", "importance": "high",
                "body": f"${{document_file}} was not reviewed within the {h} hour SLA: ${{error_message}}", "attachments": [doc]}),
           b.log(f"AUDIT file=${{document_file}} outcome=escalated: ${{error_message}}", "Log the SLA breach", "warning")]
    fail = [b.log(f"AUDIT file=${{document_file}} outcome=error: ${{error_message}}", "Log the error", "error"),
            b.s("ooa.email/send", f"Tell {ln} it failed",
                {"to": lto, "subject": f"{proc}: document could not be processed",
                 "body": f"${{document_file}} could not be processed: ${{error_message}}", "attachments": [doc]})]
    t = b.try_([snd(b, proc, doc, False, {"document_id": "doc_id"}, n, secs), wait, node], esc, "Send and wait for the review")
    t["catch"][0]["codes"] = ["DOCS.WAIT_TIMEOUT"]
    t["catch"].append({"message_to": "error_message", "children": fail})
    steps = [t]
    ck = f", checking every {every} seconds" if every else ""
    hg = "1 ghanta" if h == 1 else f"{h} ghante"
    core = pick(rng, [
        f"send this {hk} document{uw} to the {proc} process in Document Automation without waiting ({tries_words(rng, n, ww)}), then wait until a reviewer has finished - the SLA is {hw}{ck}. "
        f"Approved (validated), or read cleanly without needing a review (success) -> {okw}{mvw}. Rejected (invalid) -> email {rn} who rejected it plus the {fvn}, {fin} and {ftot}, attaching the file. "
        f"If reading failed, log an error with the reason Document Automation gives for the failure. Any other status: log a warning. "
        f"If the SLA runs out, escalate by email to {ln} (high importance, file attached) and log a warning; if anything else fails (the upload, the register), log the error and email {ln} what went wrong with the file. Keep an audit log line (file, document id, status, outcome)",
        f"review queue with an SLA of {hw}: push the document to {proc} (don't wait for reading; {tries_words(rng, n, ww)}) and wait for the human review{ck}. "
        f"When it is validated (or comes back success because it needed no review) {okw}{mvw}; when it is invalid mail {rn} who rejected it with the {fvn}, {fin} and {ftot}, document attached; "
        f"when reading failed, log the error it gives as an error; otherwise warn in the log. "
        f"No review within {hw} -> high-importance escalation mail to {ln} with the file, plus a warning log. Any other failure -> error log and a mail to {ln} with the error and the file. Audit line per document"])
    hing = [f"document{uh} ko {proc} process me bhejo bina wait kiye (fail ho to {n} baar retry, {ww} gap), phir review ka wait karo, SLA {hg}. "
            f"Validated ho (ya bina review ke success) to {hok}{hmv}; invalid ho to {rn} ko reviewer ka naam aur {fvn}, {fin}, {ftot} ke saath file attach karke mail karo; "
            f"reading fail ho to uska error, error log me likho; kuch aur ho to warning log. "
            f"{h} ghante me review na ho to {ln} ko high importance escalation mail (file attach) aur warning log; koi aur error ho to error log karke {ln} ko error aur file mail karo. Audit log line likho"]
    return done(core, hing, b.flow(f"{proc} SLA review", steps), lits + cols + ["validated", "success", "invalid", "failed"])


def f_collection_export(B, rng):
    """list_finished(reviewed_only, collector) -> if count: create_table -> loop: get_result -> validated: add_row
    (+ download the original to an archive, delete_after=False: DocFlow keeps its copy) + audit, else warning -> time-stamped workbook (overwrite off) or CSV (retry every write on a share)
    -> mark_collected (same collector) AFTER the save -> email with the file + counts; else log."""
    b = B()
    proc = rng.choice(AP_PROCS + ["Credit Notes", "Debit Notes"])
    uw, uh = unit_words(rng)
    coll = rng.choice(COLLECTORS + ["AP Export Bot", "erp-export", "Payables Collector"])
    fvn, fin, ftot = rng.choice(F_VENDOR), rng.choice(F_INVNO), rng.choice(F_TOTAL)
    extra = rng.sample(F_EXTRA, rng.choice([0, 1, 2]))
    fields = [fvn, fin, ftot] + extra
    cols = ["Document ID"] + fields + ["Reviewed By"]
    lim = rng.choice([100, 200, 500]) if rng.random() < 0.3 else None
    largs = {"process": proc, "reviewed_only": True, "collector": coll}
    if lim:
        largs["limit"] = lim
    on_share = rng.random() < 0.5
    share = rng.choice(SHARES) if on_share else None
    if not on_share:
        b.inp("export_folder", "The folder for the export files.")
    base = rng.choice(EXPORT_NAMES)
    fmt = rng.choice(STAMP_FMTS)
    xl = rng.random() < 0.65
    sh = rng.choice(["Reviewed", "Export", "Invoices", "Collected", "Data"])
    folder_expr = share if on_share else "${export_folder}"
    b.local("export_path", "String")
    n, (secs, ww) = rng.choice(TRIES), rng.choice(WAITS)
    vals = {"Document ID": "$doc_id", **{f: f"$inv.{f}" for f in fields}, "Reviewed By": "$reviewer"}
    okb = [b.s("ooa.datatable/add_row", "Add it to the export", {"table": "$export", "values": vals}, {"table": "export"})]
    arch = rng.random() < 0.35
    if arch:
        af = rng.choice(["Invoice Archive", "Originals", "Approved Originals", "DMS Upload"])
        afv = snake(af) + "_folder"
        b.inp(afv, f"The {af} folder.")
        # one subfolder per document (the trailing \ makes it a folder): download replaces a same-named file, and two
        # documents may both be scan001.pdf
        okb.append(b.s("ooa.documents/download", "Keep a copy of the original", {"document_id": "$doc_id", "kind": "original",
                                                                             "folder": f"${{{afv}}}\\${{doc_id}}\\",
                                                                             "delete_after": False},
                       {"path": "original"}))
        okb.append(b.log("AUDIT document_id=${doc_id} status=${status} file=${original} outcome=exported", "Audit line: exported"))
        aw, haw = (pick(rng, [f", download its original into a subfolder named after the document id in the {af} folder (Document Automation keeps its own copy)",
                               f", save a copy of the original in the {af} folder, one subfolder per document id so same-named files do not replace each other, without removing it from Document Automation"]),
                    f", original {af} folder me document id naam ke subfolder me download karo (Document Automation ki copy delete mat karna)")
    else:
        okb.append(b.log("AUDIT document_id=${doc_id} status=${status} outcome=exported", "Audit line: exported"))
        aw = haw = ""
    body = [b.s("ooa.documents/get_result", "Get the document's result", {"document_id": "$doc_id"},
                {"status": "status", "fields": "inv", "reviewed_by": "reviewer"}),
            b.if_("$status == 'validated'", okb, "If it was approved",
                  [b.log("AUDIT document_id=${doc_id} status=${status} reviewer=${reviewer} outcome=not exported (rejected)",
                         "Audit line: rejected", "warning")])]
    an, av = rng.choice(AP_TEAM)
    then = [b.s("ooa.datatable/create_table", "Start the export table", {"columns": cols}, {"table": "export"}),
            b.loop("$doc_ids", "doc_id", body, "For each reviewed document", "String"),
            b.s("ooa.datetime/now", "Get the date and time", {}, {"value": "now"}),
            b.s("ooa.datetime/format", f"Format it as {fmt}", {"value": "$now", "pattern": fmt, "time_zone": "local"}, {"text": "stamp"})]
    if xl:
        fname = f"{base}_<date and time>.xlsx"
        save = b.s("ooa.excel/save", "Save the workbook", {})
        # never replace an earlier export: its documents are already marked collected and are never listed again
        mk = b.s("ooa.excel/create_workbook", "Create the time-stamped workbook", {"path": "$export_path", "sheet": sh, "overwrite": False})
        then += [b.s("core/set", "Build the export file name", {"variable": "export_path", "value": f"{folder_expr}\\{base}_${{stamp}}.xlsx"}),
                 b.retry(mk, n, secs * 1000) if on_share else mk,
                 b.s("ooa.excel/write_table", f"Write the {sh} sheet", {"table": "$export", "sheet": sh, "include_header": True}),
                 b.retry(save, n, secs * 1000) if on_share else save,
                 b.s("ooa.excel/close", "Close the workbook", {})]
        kindw, hkind = f"a new Excel file named {fname} (sheet {sh}; never replace an existing file)", f"{fname} naam ki nayi Excel (sheet {sh}; purani file overwrite mat karna)"
    else:
        fname = f"{base}_<date and time>.csv"
        wr = b.s("ooa.csv/write", "Write the time-stamped CSV", {"table": "$export", "path": "$export_path", "header": True})
        then += [b.s("core/set", "Build the export file name", {"variable": "export_path", "value": f"{folder_expr}\\{base}_${{stamp}}.csv"}),
                 b.retry(wr, n, secs * 1000) if on_share else wr]
        kindw, hkind = f"a CSV named {fname}", f"{fname} naam ki csv"
    cnt = rng.random() < 0.5
    if cnt:
        then.insert(2, b.s("ooa.datatable/row_count", "Count the approved ones", {"table": "$export"}, {"count": "approved"}))
        mbody = f"${{marked}} reviewed {proc} documents were collected; ${{approved}} approved ones are in the attached file."
        cw, hcw = " with how many were collected and how many were approved", " (collected aur approved count ke saath)"
    else:
        mbody = f"${{marked}} reviewed {proc} documents were collected; the approved ones are in the attached file."
        cw, hcw = " with how many were collected", " (count ke saath)"
    then += [b.s("ooa.documents/mark_collected", "Mark them collected (after the file is saved)", {"document_ids": "$doc_ids", "collector": coll}, {"marked": "marked"}),
             b.s("ooa.email/send", f"Email {an} the export",
                 {"to": b.inp(av, f"Email address of {an}."), "subject": f"{proc} export ${{stamp}}", "body": mbody, "attachments": ["$export_path"]})]
    steps = [b.s("ooa.documents/list_finished", f"List the reviewed {proc} documents", largs, {"document_ids": "doc_ids", "count": "doc_count"}),
             b.if_("$doc_count > 0", then, "If there is anything to collect", [b.log("Nothing to collect", "Log that there was nothing")])]
    where = f"the network share {share}" if on_share else "the export folder"
    hwhere = f"network share {share}" if on_share else "export folder"
    rt = f" The share is flaky: {lower1(pick(rng, [f'retry every write to it (creating and saving the file) up to {n} times, {ww} apart', f'if creating or saving the file there fails, try again up to {n} times with {ww} in between']))}." if on_share else ""
    hrt = f" Share pe file banana ya save karna fail ho to {n} baar retry karo, {ww} gap." if on_share else ""
    lw = f" (at most {lim})" if lim else ""
    core = pick(rng, [
        f"collect the reviewed documents of the {proc} process{uw}{lw} with the collector name {coll}. For each one get the result; if it was approved (validated) add {flist(cols)} to a table{aw}, "
        f"otherwise log a warning that it was rejected. Save the table in {where} as {kindw}, stamped with the date and time as {fmt} so a second run the same day gets its own file.{rt} "
        f"Only after the file is saved, mark the documents collected as {coll}, then email {an} the file{cw}. If nothing is finished, log nothing to collect. Audit log line per document",
        f"export what reviewers finished in {proc}{uw}: list the reviewed-only documents{lw} as {coll}, read each result, keep the validated ones ({flist(cols)}){aw} and warn in the log for rejected ones. "
        f"Write them to {where} as {kindw} (date and time {fmt}, so runs never overwrite each other).{rt} Mark collected with the same collector {coll} only once the file is saved, and send {an} the file{cw}. "
        f"Nothing there -> log it. One audit line per document"])
    hing = [f"{proc} process ke reviewed documents{uh}{lw} {coll} collector naam se uthao, har ek ka result lo; validated ho to {flist(cols)} table me daalo{haw}, warna warning log. "
            f"Table ko {hwhere} me {hkind} me save karo, date aur time {fmt} (har run ki alag file).{hrt} File save hone ke baad hi unhe {coll} naam se collected mark karo, phir {an} ko file mail karo{hcw}. "
            f"Kuch na ho to 'nothing to collect' log karo"]
    return done(core, hing, b.flow(f"{proc} collection export", steps), cols + [coll, sh, base, fmt] + ([share] if share else []))


def f_ap_exception_report(B, rng):
    """list_finished (limit 500; it lists success / validated / invalid only) -> filter status invalid -> exceptions;
    sent log -> ids -> loop: get_result -> needs review or failed: add_row -> row_count -> if > 0: write CSV + email the AP lead (counts, file attached); else log."""
    b = B()
    proc = rng.choice(AP_PROCS)
    uw, uh = unit_words(rng)
    inc = rng.random() < 0.4
    coll = rng.choice(COLLECTORS) if rng.random() < 0.4 else None
    largs = {"process": proc, "limit": 500}
    if inc:
        largs["include_collected"] = True
    if coll:
        largs["collector"] = coll
    steps = [b.s("ooa.documents/list_finished", f"List the finished {proc} documents", largs, {"documents": "finished"}),
             b.s("ooa.datatable/filter", "Keep the rejected (invalid) ones",
                 {"table": "$finished", "column": "status", "operator": "eq", "value": "invalid",
                  "columns": ["document_id", "file_name", "status", "reviewed_by"]},
                 {"table": "exceptions", "count": "bad_count"})]
    idc = rng.choice(["Document ID", "DocumentId", "Doc ID"])
    if rng.random() < 0.5:
        sp = b.inp("sent_log_csv", "The CSV log of documents sent to Document Automation.", ext="csv")
        steps.append(b.s("ooa.csv/read", "Read the sent log", {"path": sp, "header": True}, {"table": "sent"}))
        sw, hsw = "the sent log CSV", "sent log csv"
        lits = []
    else:
        ssh = rng.choice(["Sent", "Log", "Sent Log", "Submissions"])
        sp = b.inp("sent_log_workbook", "The workbook that logs documents sent to Document Automation.", ext="xlsx")
        steps += [b.s("ooa.excel/open", "Open the sent log", {"path": sp}),
                  b.s("ooa.excel/get_all_cells", f"Read the {ssh} sheet", {"sheet": ssh, "header": True}, {"table": "sent"}),
                  b.s("ooa.excel/close", "Close the sent log", {"save": False})]
        sw, hsw = f"the {ssh} sheet of the sent log workbook", f"sent log workbook ki {ssh} sheet"
        lits = [ssh]
    steps += [b.s("ooa.datatable/column_to_list", f"Take the {idc} column", {"table": "$sent", "column": idc, "skip_empty": True}, {"list": "sent_ids"}),
              # the sent log only grows and Document Automation drops its copies, so an unknown id is skipped, not fatal
              b.loop("$sent_ids", "sent_id", [b.try_([
                  b.s("ooa.documents/get_result", "Check the document", {"document_id": "$sent_id"},
                      {"needs_review": "needs_review", "status": "status", "file_name": "file_name"}),
                  b.if_("$needs_review or $status == 'failed'", [b.s("ooa.datatable/add_row", "Add it (failed, or waiting for review)",
                                              {"table": "$exceptions", "values": {"document_id": "$sent_id", "file_name": "$file_name",
                                                                                   "status": "$status", "reviewed_by": ""}},
                                              {"table": "exceptions"})], "If it failed or is still in the review queue")],
                  [b.log("Skipped ${sent_id}: ${error_message}", "Log the unknown document and go on", "warning")], "Check this document")],
                  "For each sent document", "String"),
              b.s("ooa.datatable/row_count", "Count the exceptions", {"table": "$exceptions"}, {"count": "total"})]
    ln, lvar = rng.choice([("the AP lead", "ap_lead_email"), ("the AP manager", "ap_manager_email"), ("Kavita (AP lead)", "kavita_email"),
                           ("the payables controller", "payables_controller_email")])
    if rng.random() < 0.5:
        rp = b.inp("exception_report_csv", "The exception report CSV to write.", ext="csv")
        wr = b.s("ooa.csv/write", "Write the exception report", {"table": "$exceptions", "path": rp, "header": True})
        attach, ww, hww = rp, "write them to the exception report CSV", "exception report csv me likho"
    else:
        b.local("report_path", "String")
        fmt = rng.choice(DATE_FMTS)
        rf = b.inp("reports_folder", "The folder for the exception reports.")
        name = rng.choice(["AP_Exceptions", "DocFlow_Exceptions", "Invoice_Exceptions"])
        wr = [b.s("ooa.datetime/now", "Get today's date", {}, {"value": "now"}),
              b.s("ooa.datetime/format", f"Format it as {fmt}", {"value": "$now", "pattern": fmt, "time_zone": "local"}, {"text": "stamp"}),
              b.s("core/set", "Build the report name", {"variable": "report_path", "value": f"${{reports_folder}}\\{name}_${{stamp}}.csv"}),
              b.s("ooa.csv/write", "Write the exception report", {"table": "$exceptions", "path": "$report_path", "header": True})]
        attach = "$report_path"
        ww, hww = f"write them to a CSV named {name}_<date>.csv in the reports folder (date as {fmt})", f"reports folder me {name}_<{fmt}>.csv likho"
        lits += [name, fmt]
    wr = wr if isinstance(wr, list) else [wr]
    mail = b.s("ooa.email/send", f"Email {ln} the report",
               {"to": b.inp(lvar, f"Email address of {ln}."), "subject": f"{proc} exceptions: ${{total}} documents",
                "body": f"${{bad_count}} documents were rejected (invalid); the rest failed to read or are waiting in the review queue (${{total}} in all). The report is attached.",
                "attachments": [attach]})
    steps.append(b.if_("$total > 0", wr + [mail, b.log("Exception report: ${total} documents (${bad_count} rejected)", "Log the counts")],
                       "If there are exceptions", [b.log("No exceptions today", "Log that all is clear")]))
    iw = " (including ones already collected)" if inc else ""
    cw = f" as {coll}" if coll else ""
    core = pick(rng, [
        f"build an AP exception report for the {proc} process{uw}: take up to 500 finished documents{iw}{cw} and keep the rejected ones (status invalid; document_id, file_name, status, reviewed_by), "
        f"then go through the {idc} column of {sw} and check each document: add every one that failed to read or is still waiting for review (an id Document Automation no longer knows only gets a warning in the log and is skipped). If there is anything, {ww} and email it to {ln} with the counts; if not, log that there are no exceptions",
        f"prepare an exception report for {ln}{uw}: list finished {proc} documents{iw}{cw} (limit 500), keep the ones with status invalid, and add from {sw} ({idc} column) every document whose result is failed or that still needs a review "
        f"(when an id can no longer be found, log a warning and skip it). "
        f"When the list is not empty {ww} and mail it to {ln} with how many were rejected and the total; otherwise just log no exceptions"])
    hing = [f"{proc} process{uh} ke finished documents{' (collected wale bhi)' if inc else ''}{f' ({coll} collector)' if coll else ''} (max 500) me se status invalid wale lo, phir {hsw} ke {idc} column ke documents me se jo failed hain ya abhi review queue me hain unhe bhi jodo (jo id ab mile hi nahi use warning log karke skip karo). "
            f"Kuch mile to {hww} aur {ln} ko counts ke saath mail karo, warna 'no exceptions' log karo"]
    return done(core, hing, b.flow(f"{proc} exception report", steps), lits + [idc, "invalid", "failed"] + ([coll] if coll else []))


FAMILIES = {
    "three_way_match": (_wrap(f_three_way_match), 1.3),
    "duplicate_check": (_wrap(f_duplicate_check), 1.2),
    "approval_chain": (_wrap(f_approval_chain), 1.1),
    "sla_review_queue": (_wrap(f_sla_review_queue), 1.05),
    "collection_export": (_wrap(f_collection_export), 1.0),
    "ap_exception_report": (_wrap(f_ap_exception_report), 0.9),
}
