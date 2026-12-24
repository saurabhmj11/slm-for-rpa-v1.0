"""Enterprise Document Automation (DocFlow) flows, second wave: the business checks that sit around reading a document.

Families: expense_policy (receipt Category / Amount against a per-category limit sheet -> approve or manager),
onboarding_completeness (joiner folder per employee ID -> document_type of each -> required set from the request ->
missing list to HR, or a new employee folder), kyc_check (document_type + name match with the application row +
confidence gate -> approve; a document DocFlow itself sent for review waits for the reviewer), claims_intake (policy
lookup, duplicate claim check, amount over limit -> surveyor, else register), customer_po_intake (e-mailed POs -> order
row, duplicate check, reply to the sender, mails marked read / moved only after the order book is saved),
logistics_docs (delivery notes -> shipment row status, discrepancies notified), bank_statement_lines (statement table
joined with the ledger, unmatched lines on two sheets), contract_renewals (expiry date in a stated format -> whole days
left from today -> alert the owner), gst_checks (GSTIN format + tax total check -> flagged list), mailroom_routing
(classifier document_type -> else-if routing to processes / folders).

Platform contract these flows follow (OneOfficeAutomation-Platform, DocumentAutomationPackage / DocFlowProxy):
- document_type is DocFlow's doctype id: the lower-case hyphen slug of the type's name (pan-card, delivery-note) or
  the library category (invoice), so flows compare with those ids and the request names them that way;
- wait_for_document until=reviewed only waits when DocFlow itself put the document in 'validation': it does not
  start a review, so a review wait sits behind $status == 'validation';
- documents/send wait=true holds one HTTP call (5-minute proxy timeout), and a step retry around it can upload the
  document twice, so every flow uploads with wait=false (retried) and then calls wait_for_document;
- email/send needs an outgoing server: smtp_host on the step (plus user and a Credential password when the server
  wants a sign-in), or a mailbox session opened by email/connect with smtp_host (EMAIL.NO_SMTP otherwise; no default
  mail session exists), so mail() always gives one and the request says how mail goes out;
- 'validated' after a review only means a reviewer confirmed what was read, not that a business check passed, so
  a reviewed document is checked again on the reviewed values;
- datetime/parse needs a pattern or a standard format.

Every flow shows the enterprise habits where they apply: send retried with a wait, a catch that logs, notifies and
moves the file to a failed folder (never dropped), one audit log line per document (file, document id, status,
outcome), handled files moved to a done folder (a second run does not repeat them), duplicate check before posting,
review waits with a timeout keeping reviewed_by, Credential inputs only, notifications that carry the values and
attach the file, xlsx only through the excel actions."""
from gen_targeted import pick, snake
from dataflow_families import docflow as DF
from dataflow_families.docflow import flist, KINDS, writer

# ------------------------------------------------------------------------------------------------------------ slots

FAILED = ["Failed", "Errors", "Exceptions", "Not Processed", "Failed Docs"]
REVIEW = ["Review", "Manual Review", "To Check", "Exceptions Review", "Needs Review"]
DONE = ["Processed", "Done", "Completed", "Archive", "Processed Docs"]
OPS = ["the RPA support team", "the IT helpdesk", "the automation CoE", "the ops lead", "Vikram Rao"]
RWAITS = [("30 seconds", 30000), ("45 seconds", 45000), ("1 minute", 60000), ("2 minutes", 120000), ("5 minutes", 300000)]
INDIA = {"INR", "Rs.", "USD"}
UNITS = {"": None, "the Pune plant": INDIA, "the Mumbai HO": INDIA, "the Chennai branch": INDIA, "the Bengaluru GCC": INDIA,
         "the Gurugram office": INDIA, "the Hyderabad shared services centre": INDIA, "the Dubai branch": {"AED", "USD"},
         "the Singapore hub": {"SGD", "USD"}, "our UK entity": {"GBP"}}
# file/list patterns are one glob each: .tif / .jpg are named with their extension so a .tiff / .jpeg is not promised
KINDS = [k for k in KINDS if k[0] not in ("tif", "jpg")] + [("tif", ".tif scans", ".tif"), ("jpg", ".jpg scans", ".jpg")]
PDF = [k for k in KINDS if k[0] == "pdf"]
TYPE_IDS = ["(the type ids Document Automation gives)", "(as Document Automation's type ids)",
            "(Document Automation type ids)", "(written as Document Automation's document type ids)"]


def unit_of(rng, cur=None):
    """A business unit that fits the currency (none, or a unit whose country uses it)."""
    us = [u for u, c in UNITS.items() if not u or cur is None or cur in c]
    u = rng.choice(us + [""] * 3)
    return (f" for {u}" if u else ""), (f" ({u})" if u else "")


def email_var(who):
    return snake(who.replace("the ", "").replace("my ", "")) + "_email"


_MAIL = [None]          # None: the flow sends no mail of its own; True / False: SMTP with / without a sign-in
SMTP_EN = {True: ["Send the emails through our SMTP server, signing in with the mail account (password from the vault)",
                  "Mail goes out through the company SMTP server with the mail account's sign-in (password kept in the vault)"],
           False: ["Send the emails through our internal SMTP relay (no sign-in needed)",
                   "Mail goes out through the company SMTP relay, which needs no sign-in"]}
SMTP_HI = {True: "Saare mail hamare SMTP server se bhejo, mail account se sign in karke (password vault se)",
           False: "Saare mail hamare internal SMTP relay se bhejo (sign-in nahi chahiye)"}


def smtp_args(b):
    """The outgoing server for an email/send: none when the flow signed in with email/connect (smtp_host there)."""
    if getattr(b, "p2_session", False):
        return {}
    if not hasattr(b, "p2_auth"):
        b.p2_auth = _REC[0].rng.random() < 0.5
    _MAIL[0] = b.p2_auth
    args = {"smtp_host": b.inp("smtp_host", "Outgoing (SMTP) mail server.")}
    if b.p2_auth:
        args["user"] = b.inp("smtp_user", "User name for the outgoing mail server.")
        args["password"] = b.inp("smtp_password", "Password for the outgoing mail server.", "Credential")
    return args


def mail(b, who, subject, body, attach=None, desc=None):
    b.inp(email_var(who), f"Email address of {who.replace('the ', '').replace('my ', 'your ')}.")
    args = {"to": "$" + email_var(who), "subject": subject, "body": body}
    if attach:
        args["attachments"] = [attach]
    args.update(smtp_args(b))
    return b.s("ooa.email/send", desc or f"Email {who}", args)


def rsend(b, rng, process, path, wait, out, desc=None):
    """documents/send with a step-level retry. Returns (step, english, hinglish)."""
    st = b.s("ooa.documents/send", desc or f"Send it to the {process} process", {"process": process, "path": path,
                                                                                  "wait": wait}, out)
    n, w = rng.choice([2, 3, 3, 4, 5]), rng.choice(RWAITS)
    b.retry(st, n, w[1])
    en = pick(rng, [f"retry the send up to {n} times, {w[0]} apart", f"if Document Automation does not answer, try again up to {n} times with {w[0]} between tries",
                    f"give the upload {n} tries, waiting {w[0]} between them", f"on a send error retry {n} times ({w[0]} gap)"])
    return st, en, f"send fail ho to {n} baar try karo, {w[0]} ke gap pe"


def rread(b, rng, process, path, outs, what="it"):
    """Read a document: upload with wait=false (step retry) and then wait_for_document until read. Never send
    wait=true with a retry: the proxy's call times out after 5 minutes while DocFlow keeps the upload, so the retry
    would upload the document again. outs: output -> variable; document_id is always doc_id.
    Returns (steps, english, hinglish)."""
    st, en, hi = rsend(b, rng, process, path, False, {"document_id": "doc_id"})
    m = rng.choice([5, 10, 15, 20, 30])
    wt = b.s("ooa.documents/wait_for_document", f"Wait up to {m} minutes for the read",
             {"document_id": "$doc_id", "until": "read", "timeout_seconds": m * 60}, dict(outs))
    en = pick(rng, [f"upload {what} to the {process} process in Document Automation without waiting ({en}), then wait up to {m} minutes for the read",
                    f"send {what} to Document Automation's {process} process ({en}) and then wait for it to be read (max {m} minutes)",
                    f"hand {what} to the {process} process in Document Automation ({en}) and wait up to {m} minutes until it is read",
                    f"upload {what} to the {process} process in Document Automation ({en}; the upload does not wait), then wait for the read, at most {m} minutes"])
    hi = f"{process} process me upload karo ({hi}), phir {m} minute tak read hone ka wait karo"
    return [st, wt], en, hi


def audit(b, doc, outcome, level="info", status="status", docid="doc_id"):
    msg = f"Audit | file ${{{doc}}} | document ${{{docid}}} | status ${{{status}}} | {outcome}"
    return b.log(msg, "Write the audit line", level)


AUDIT_EN = ["write one audit log line per file with the file name, document id, status and outcome",
            "log an audit line for every document (file, document id, status, what was done)",
            "keep an audit trail in the log: file, document id, status and outcome for each one"]
AUDIT_HI = "har file ke liye audit log line likho (file, document id, status, outcome)"


def failpath(b, rng, doc="doc", stop=False):
    """Catch body: error log (+ notify) + move to the failed folder. Returns (steps, english, hinglish)."""
    ff = rng.choice(FAILED)
    fv = b.inp(snake(ff) + "_folder", f"The {ff} folder for documents that could not be processed.")
    steps = [b.log(f"Audit | file ${{{doc}}} | outcome failed | ${{error_message}}", "Log the error", "error")]
    notify = rng.random() < 0.5
    who = rng.choice(OPS)
    if notify:
        steps.append(mail(b, who, "Document Automation failure", f"Could not process ${{{doc}}}: ${{error_message}}",
                          desc=f"Tell {who} about the failure"))
    steps.append(b.s("ooa.file/move", f"Move it to {ff}", {"source": "$" + doc, "target": into(fv, doc)}))
    if stop:
        steps.append(b.s("core/stop", "Stop the run", {"status": "failed"}))
    nw = f", email {who} the error" if notify else ""
    en = pick(rng, [f"if it still fails, log an error{nw} and move the file to the {ff} folder",
                    f"when all tries fail, log the error{nw} and move the file into {ff}"])
    hi = f"phir bhi fail ho to error log karo{f', {who} ko error mail karo' if notify else ''} aur file {ff} folder me move karo"
    return steps, en, hi


def folder_inp(b, name, what="documents"):
    return b.inp(snake(name) + "_folder", f"The {name} folder for {what}.")


def into(folder_var, doc):
    """file/move of ONE file into a folder needs <folder>\\<file name> as the target: a bare folder target stops with
    FILE.EXISTS when the folder is there (FilePackage.transfer). The loop gets the name first with name_of()."""
    return "${" + folder_var.lstrip("$") + "}\\${" + doc + "_name}"


def name_of(b, doc="doc"):
    return b.s("ooa.file/get_name", "Get the file name", {"path": "$" + doc}, {"name": doc + "_name"})


def mv(b, doc, var, name):
    return b.s("ooa.file/move", f"Move it to {name}", {"source": "$" + doc, "target": into(var, doc)})


def open_sheet(b, var, label, sheet, out, close=True):
    pth = b.inp(var, f"The {label} workbook.", ext="xlsx")
    st = [b.s("ooa.excel/open", f"Open the {label}", {"path": pth}),
          b.s("ooa.excel/get_all_cells", f"Read the {sheet} sheet", {"sheet": sheet, "header": True}, {"table": out})]
    if close:
        st.append(b.s("ooa.excel/close", f"Close the {label}", {}))
    return st


def write_back(b, table, sheet):
    return [b.s("ooa.excel/write_table", f"Write the {sheet} sheet back", {"table": table, "sheet": sheet, "include_header": True}),
            b.s("ooa.excel/close", "Save and close the workbook", {"save": True})]


def cap(s):
    return s[0].upper() + s[1:]


def slug(name):
    """DocFlow's doctype id for a type name (its _slug): lower case, words joined by hyphens."""
    return "-".join(name.lower().split())


class Rec:
    """The family's rng, recording every slot string it picks so the request keeps them exactly (no typos, no
    lowercasing of folder names, people, sheets, document types)."""

    def __init__(self, rng):
        self.rng, self.seen = rng, set()

    def _keep(self, x):
        if isinstance(x, str):
            self.seen.add(x)
        elif isinstance(x, (tuple, list)):
            for y in x:
                self._keep(y)
        return x

    def choice(self, xs):
        return self._keep(self.rng.choice(xs))

    def sample(self, xs, k):
        return self._keep(self.rng.sample(xs, k))

    def __getattr__(self, k):
        return getattr(self.rng, k)


_REC = [None]


def finish(core, hing, flow, lits=()):
    if _MAIL[0] is not None:                  # how the mail goes out: the outgoing server the send steps use
        core = f"{core}. {_REC[0].rng.choice(SMTP_EN[_MAIL[0]])}"
        hing = [f"{h}. {SMTP_HI[_MAIL[0]]}" for h in (hing if isinstance(hing, list) else [hing])]
    keep = {w for w in _REC[0].seen if len(w) > 2 and not w.startswith(("the ", "my ", "our ", "a ", "an ")) and " " not in w[:1]}
    keep |= {w[4:] for w in _REC[0].seen if w.startswith("the ") and w[4:5].isupper()}
    keep |= {w for w in _REC[0].seen if w[:1].isupper()}
    return DF.finish(core, hing, flow, list(lits) + sorted(keep))


def _wrap(fn):
    def run(B, rng):
        r = Rec(rng)
        _REC[0] = r
        _MAIL[0] = None
        DF.rng_holder[0] = rng
        return fn(B, r)
    return run


# ------------------------------------------------------------------------------------------------------- families

def f_expense_policy(B, rng):
    """limits sheet -> list receipts -> loop: try[read(retry) -> success: lookup limit (found) -> not found: mail
    manager 'not in policy' / over: mail manager (attach) / else add_row approved; each then moved to the done folder;
    else review folder] catch[fail path] -> write approved -> mail payroll."""
    b = B()
    proc = rng.choice(["Expense Claims", "Expense Receipts", "Travel Receipts", "Employee Expenses", "T&E Receipts"])
    folder = rng.choice(["Receipts", "Expense Receipts", "Travel Claims", "Claims Inbox"])
    sheet = rng.choice(["Limits", "Category Limits", "Expense Policy", "Policy"])
    catcol = rng.choice(["Category", "Expense Head", "Expense Type"])
    limcol = rng.choice(["Limit", "Max Amount", "Per Claim Limit", "Cap"])
    cur = rng.choice(["INR", "INR", "USD", "AED", "GBP"])
    mgr = rng.choice(["the reporting manager", "the finance controller", "my manager", "Priya Nair", "the cost centre head"])
    pay = rng.choice(["the payroll team", "the reimbursements desk", "the accounts payable team", "Rahul Mehta"])
    ext, kw, hk = rng.choice(PDF + [k for k in KINDS if k[0] == "jpg"])
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    dn = rng.choice(DONE)
    dv = folder_inp(b, dn, "handled receipts")
    rf = rng.choice(REVIEW)
    rv = folder_inp(b, rf, "receipts to check by hand")
    fc = rng.choice(["File", "Receipt File", "Source File"])
    cols = [fc, "Employee", "Category", "Amount"] + (["Merchant"] if rng.random() < 0.4 else [])
    vals = {c: ("$doc" if c == fc else f"$exp.{c}") for c in cols}
    rsteps, ren, rhi = rread(b, rng, proc, "$doc", {"status": "status", "fields": "exp"})
    nocat = [mail(b, mgr, "Expense category not in policy: ${exp.Category}",
                  f"${{exp.Employee}} claimed {cur} ${{exp.Amount}} under ${{exp.Category}}, which is not in the expense policy. "
                  "Please approve or reject it. Receipt attached.", "$doc", f"Ask {mgr} about the category"),
             mv(b, "doc", dv, dn), audit(b, "doc", "category not in policy, sent to manager", "warning")]
    over = [mail(b, mgr, f"Expense over policy: ${{exp.Employee}} - ${{exp.Category}}",
                 f"${{exp.Employee}} claimed {cur} ${{exp.Amount}} under ${{exp.Category}}; the policy limit is {cur} ${{limit}}. Receipt attached.",
                 "$doc", f"Send it to {mgr} for approval"),
            mv(b, "doc", dv, dn), audit(b, "doc", "over limit, sent to manager", "warning")]
    ok = [b.s("ooa.datatable/add_row", "Add it to the approved list", {"table": "$approved", "values": vals}, {"table": "approved"}),
          mv(b, "doc", dv, dn), audit(b, "doc", "approved")]
    node = b.if_("not $cat_found", nocat, "If the category is not in the policy")
    node["elseIf"] = [{"condition": "toNumber($exp.Amount) > toNumber($limit)", "children": over}]
    node["else"] = ok
    good = [b.s("ooa.datatable/lookup", f"Look up the {catcol} limit",
                {"table": "$limits", "column": catcol, "value": "$exp.Category", "return_column": limcol},
                {"value": "limit", "found": "cat_found"}), node]
    fsteps, fen, fhi = failpath(b, rng)
    body = [name_of(b), b.try_(rsteps + [b.if_("$status == 'success'", good, "If it was read",
                                   [mv(b, "doc", rv, rf), audit(b, "doc", "sent for review", "warning")])],
                   fsteps, "Read and check the receipt")]
    steps = open_sheet(b, "policy_workbook", "policy", sheet, "limits") + [
        b.s("ooa.file/list", f"List the {kw}", {"folder": fv, "pattern": f"*.{ext}"}, {"files": "receipts"}),
        b.s("ooa.datatable/create_table", "Start the approved list", {"columns": cols}, {"table": "approved"}),
        b.loop("$receipts", "doc", body, "For each receipt", "String"),
        b.s("ooa.datatable/row_count", "Count the approved claims", {"table": "$approved"}, {"count": "approved_count"})]
    ws, pth, wen, whi = writer(b, rng, "$approved", "approved", what="the approved list",
                              sheets=["Approved", "Approved Claims", "Within Policy"])
    steps += ws + [mail(b, pay, "Approved expense claims: ${approved_count}",
                        "${approved_count} claims are within policy and approved. The list is attached.", pth)]
    uw, uh = unit_of(rng, cur)
    core = pick(rng, [
        f"check the {kw} in the {folder} folder against our expense policy{uw}. The limits are in the {sheet} sheet of the policy workbook "
        f"(columns {catcol} and {limcol}). For each receipt, {ren}. When it is read, look up its Category in that sheet: if the category is not "
        f"in the sheet, email {mgr} that it is not in the policy, with the employee and amount and the receipt attached; if the Amount is above the "
        f"{limcol} ({cur}), email {mgr} the employee, category, amount and limit with the receipt attached; otherwise add {flist(cols)} to an "
        f"approved list. After that move the receipt to the {dn} folder so it is not claimed twice. Anything that is not read cleanly goes to the "
        f"{rf} folder; {fen}. {cap(AUDIT_EN[rng.randrange(3)])}. At the end {wen} and email it to {pay} with the approved count",
        f"run an expense policy check{uw}: read the per-category limits ({catcol} -> {limcol}) from the {sheet} sheet of the policy Excel, then for every "
        f"{hk} in {folder}: {ren}. Category missing from the sheet -> mail {mgr} that the category is not in the policy (receipt attached); over the "
        f"limit -> mail {mgr} the details in {cur} with the receipt attached; within the limit -> approved list with {flist(cols)}. Every receipt "
        f"handled this way then moves to {dn}; not read -> move to {rf}. {cap(fen)}. {cap(AUDIT_EN[rng.randrange(3)])}. Finally {wen} and send it "
        f"to {pay} with how many were approved"])
    hing = [f"{folder} folder ki {hk} receipts{uh}: {rhi}. Policy workbook ki {sheet} sheet se {catcol} ke hisaab se {limcol} dekho; category "
            f"sheet me na ho to {mgr} ko mail karo ki category policy me nahi hai (receipt attach), Amount limit se zyada ho to {mgr} ko employee, "
            f"category, amount aur limit ({cur}) ke saath receipt attach karke mail karo, warna approved list me {flist(cols)} daalo. Uske baad "
            f"receipt {dn} folder me move karo. Read na ho to {rf} folder me move karo; {fhi}. {AUDIT_HI}. End me approved list {whi} aur {pay} "
            f"ko count ke saath bhejo"]
    return finish(core, hing, b.flow(f"{proc} policy check", steps), [catcol, limcol, sheet, "Category", "Amount", cur, dn, rf])


REQ_SETS = [["ID Proof", "PAN Card", "Offer Letter"], ["Aadhaar Card", "PAN Card", "Offer Letter", "Relieving Letter"],
            ["Passport", "Offer Letter", "Degree Certificate"], ["PAN Card", "Cancelled Cheque", "Offer Letter", "Address Proof"],
            ["Photo ID", "Signed NDA", "Offer Letter"], ["Aadhaar Card", "PAN Card", "Bank Details", "Signed Offer Letter"],
            ["Passport", "Visa Copy", "Offer Letter", "Address Proof"]]


def f_onboarding_completeness(B, rng):
    """list_subfolders -> loop per employee: list docs -> loop: try[upload(retry) -> wait read -> add document_type id]
    catch[fail] -> list/subtract required ids - found -> missing: mail HR / else create the employee folder + move."""
    b = B()
    proc = rng.choice(["Joiner Documents", "Onboarding Documents", "HR Onboarding", "New Joiner KYC"])
    root = rng.choice(["New Joiners", "Joiners", "Onboarding Inbox", "Pre-Joining Docs"])
    dest = rng.choice(["Employee Files", "Employees", "Personnel Files", "HR Records"])
    req = [slug(x) for x in rng.choice(REQ_SETS)]
    hr = rng.choice(["the HR team", "the onboarding team", "HR operations", "Anita Desai", "the talent acquisition team"])
    rv = b.inp(snake(root) + "_folder", f"The {root} folder (one subfolder per employee ID).")
    dv = b.inp(snake(dest) + "_folder", f"The {dest} folder.")
    b.local("found_types", "List")
    rsteps, ren, rhi = rread(b, rng, proc, "$doc", {"status": "status", "document_type": "doc_type"})
    fsteps, fen, fhi = failpath(b, rng)
    rf = rng.choice(REVIEW)
    rvv = folder_inp(b, rf, "joining documents to check by hand")
    # only a cleanly read document counts; one that is not goes to the review folder (so it is not uploaded again)
    inner = [name_of(b), b.try_(rsteps + [b.if_("$status == 'success'", [
        b.s("ooa.list/add_item", "Remember its document type", {"list": "$found_types", "item": "$doc_type"}, {"list": "found_types"}),
        audit(b, "doc", "type ${doc_type}")], "If it was read",
        [mv(b, "doc", rvv, rf), audit(b, "doc", "not read cleanly, not counted", "warning")])], fsteps, "Read the document")]
    missing_mail = mail(b, hr, "Joining documents missing for ${emp_id}",
                        "Employee ${emp_id} has not submitted: ${join($missing, ', ')}. Please follow up.")
    # the whole employee folder moves into the records folder, so a filed employee is never listed (or mailed) again
    tell = rng.random() < 0.5
    complete = [b.s("ooa.folder/move", "Move the employee folder into the records folder", {"source": "$emp_dir", "destination": dv},
                    {"path": "emp_folder"} if tell else None),
                b.log("Onboarding complete for ${emp_id}", "Log the complete set")]
    if tell:
        complete.append(mail(b, hr, "Joining documents complete for ${emp_id}",
                             "All required documents for ${emp_id} are in. Filed at ${emp_folder}.", desc=f"Tell {hr} the set is complete"))
    tw = f", then tell {hr} it is complete (with the folder path)" if tell else ""
    thw = f", phir {hr} ko folder path ke saath complete ka mail karo" if tell else ""
    check = [b.s("core/set", "Start the list of document types", {"variable": "found_types", "value": []}),
             b.loop("$docs", "doc", inner, "For each document", "String"),
             b.s("ooa.list/subtract", "Find the missing documents", {"list": list(req), "other": "$found_types"},
                 {"list": "missing", "count": "missing_count"}),
             b.if_("$missing_count > 0", [missing_mail, b.log("Missing for ${emp_id}: ${join($missing, ', ')}", "Log the gap", "warning")],
                   "If anything is missing", complete)]
    per_emp = [b.s("ooa.file/get_name", "Get the employee ID from the folder name", {"path": "$emp_dir"}, {"name": "emp_id"}),
               b.s("ooa.file/list", "List the PDFs", {"folder": "$emp_dir", "pattern": "*.pdf"}, {"files": "docs", "count": "doc_count"}),
               b.if_("$doc_count == 0", [b.log("No PDFs yet for ${emp_id}, skipped", "Log the empty folder")], "If the folder has no PDFs",
                     check)]
    steps = [b.s("ooa.folder/list_subfolders", "List the employee folders", {"path": rv}, {"folders": "joiner_dirs"}),
             b.loop("$joiner_dirs", "emp_dir", per_emp, "For each employee", "String")]
    rq = flist(req)
    ti = rng.choice(TYPE_IDS)
    core = pick(rng, [
        f"check joining documents for completeness. The {root} folder has one subfolder per employee ID with their PDFs. Skip an employee "
        f"folder with no PDFs in it. For each PDF in an employee's folder, {ren}; only a document that is read successfully counts, with its "
        f"document type, and one that is not goes to the {rf} folder. The required set {ti} is {rq}. If any are missing, email {hr} the "
        f"employee ID and the list of missing documents; if the set is complete, move the employee's folder (named with the employee ID) into "
        f"{dest}{tw}. {cap(fen)}. {cap(AUDIT_EN[rng.randrange(3)])}",
        f"go through every employee folder under {root} (folder name = employee ID; a folder with no PDFs is skipped): for each pdf, {ren}; "
        f"collect the document types of the ones read successfully (anything not read cleanly -> move it to {rf}) and compare them with the "
        f"required list {ti} - {rq}. Missing anything -> mail {hr} which ones; all there -> move the whole employee folder into {dest} so it "
        f"ends up as {dest}\\<employee ID>{tw}. {cap(fen)}; {AUDIT_EN[rng.randrange(3)]}"])
    hing = [f"{root} folder me har employee ID ka ek subfolder hai; jis folder me koi PDF na ho use skip karo. Har employee ki har PDF: {rhi}; "
            f"sirf successfully read hui document ka type gino, baaki {rf} folder me move karo. Zaroori document types {ti}: {rq}. Koi missing "
            f"ho to {hr} ko employee ID aur missing list mail karo, sab ho to poora employee folder {dest} me move karo{thw}. {cap(fhi)}. "
            f"{AUDIT_HI}"]
    return finish(core, hing, b.flow(f"{proc} completeness", steps), req + [root, dest, rf])


ID_TYPES = ["pan-card", "aadhaar-card", "passport", "driving-licence", "voter-id"]


def f_kyc_check(B, rng):
    """applications sheet -> list ID scans -> loop: try[file name = application no -> upload(retry) -> wait read ->
    lookup applicant (found) -> not found: mail + manual review / type id + name + confidence gate: approved row + done
    folder / (DocFlow sent it for review: wait reviewed with timeout -> validated: approved with reviewed type +
    reviewer / else manual review) / else mail + manual review] catch[fail] -> write approved."""
    b = B()
    proc = rng.choice(["KYC Forms", "Customer KYC", "ID Verification", "Account Opening KYC"])
    folder = rng.choice(["KYC Scans", "ID Documents", "Account Opening", "KYC Uploads"])
    sheet = rng.choice(["Applications", "Applicants", "KYC Register", "New Accounts"])
    appcol = rng.choice(["Application No", "ApplicationId", "Application ID"])
    namecol = rng.choice(["Applicant Name", "Customer Name", "Name As Per Application"])
    types = rng.sample(ID_TYPES, rng.choice([1, 2, 2]))
    th = rng.choice([0.8, 0.85, 0.9, 0.95])
    ext, kw, hk = rng.choice(KINDS)
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    comp = rng.choice(["the compliance team", "the KYC desk", "the onboarding ops team", "Fatima Shaikh"])
    dn = rng.choice(["Approved", "KYC Approved", "Verified", "Processed"])
    dv = folder_inp(b, dn, "approved scans")
    rf = rng.choice(REVIEW)
    rv = folder_inp(b, rf, "scans to check by hand")
    hitl = rng.random() < 0.5
    cols = [appcol, namecol, "Document Type"] + (["Reviewed By"] if hitl else [])
    rsteps, ren, rhi = rread(b, rng, proc, "$doc", {"status": "status", "document_type": "doc_type", "fields": "kyc", "confidence": "conf"})
    tcond = " or ".join(f"$doc_type == '{t}'" for t in types)
    cond = (f"({tcond})" if len(types) > 1 else tcond) + f" and upper(trim($kyc.Name)) == upper(trim($app_name)) and $conf.Name >= {th}"
    row = {appcol: "$app_no", namecol: "$app_name", "Document Type": "$doc_type"}
    ok = [b.s("ooa.datatable/add_row", "Add it to the approved list",
              {"table": "$approved", "values": dict(row, **({"Reviewed By": "auto"} if hitl else {}))}, {"table": "approved"}),
          mv(b, "doc", dv, dn), audit(b, "doc", "approved")]
    notfound = [mail(b, comp, "KYC: application ${app_no} not found",
                     f"The scan ${{doc}} is named ${{app_no}}, but that {appcol} is not in the {sheet} sheet. Scan attached.", "$doc",
                     f"Tell {comp} the application is unknown"),
                mv(b, "doc", rv, rf), audit(b, "doc", "application not found, manual review", "warning")]
    manual = [mail(b, comp, "KYC needs manual review: ${app_no}",
                   "Application ${app_no}: document type ${doc_type}, name read '${kyc.Name}' vs application '${app_name}', "
                   "name confidence ${conf.Name}.", "$doc"),
              mv(b, "doc", rv, rf), audit(b, "doc", "manual review", "warning")]
    node = b.if_("not $app_found", notfound, f"If the {appcol} is not in the sheet")
    node["elseIf"] = [{"condition": cond, "children": ok}]
    tw = " or ".join(types)
    ti = rng.choice(TYPE_IDS)
    mw = (f"email {comp} the application number, document type, both names and the confidence with the scan attached, then move it to the "
          f"{rf} folder")
    mh = f"{comp} ko application number, document type, dono naam aur confidence ke saath scan attach karke mail karo, phir {rf} folder me move karo"
    if hitl:
        hh = rng.choice([2, 4, 8, 24])
        rok = [b.s("ooa.datatable/add_row", "Add it with the reviewed type and the reviewer's name",
                   {"table": "$approved", "values": dict(row, **{"Document Type": "$reviewed_type", "Reviewed By": "$reviewer"})},
                   {"table": "approved"}),
               mv(b, "doc", dv, dn), audit(b, "doc", "approved in review by ${reviewer}", status="review_status")]
        # 'validated' only says a reviewer confirmed what was read: the KYC rule is checked again on the reviewed values
        rtcond = " or ".join(f"$reviewed_type == '{t}'" for t in types)
        rcond = (f"$review_status == 'validated' and " + (f"({rtcond})" if len(types) > 1 else rtcond)
                 + " and upper(trim($rkyc.Name)) == upper(trim($app_name))")
        rmanual = [mail(b, comp, "KYC still not passed after review: ${app_no}",
                        "Application ${app_no}: review status ${review_status} by ${reviewer}, document type ${reviewed_type}, "
                        "name '${rkyc.Name}' vs application '${app_name}'.", "$doc", f"Tell {comp} it still needs a manual check"),
                   mv(b, "doc", rv, rf), audit(b, "doc", "not passed after review by ${reviewer}, moved to manual review", "warning",
                                               status="review_status")]
        node["elseIf"].append({"condition": "$status == 'validation'", "children": [
            b.s("ooa.documents/wait_for_document", f"Wait up to {hh} h for the reviewer",
                {"document_id": "$doc_id", "until": "reviewed", "timeout_seconds": hh * 3600},
                {"status": "review_status", "document_type": "reviewed_type", "fields": "rkyc", "reviewed_by": "reviewer"}),
            b.if_(rcond, rok, "If it was approved in review and now passes the check", rmanual)]})
        lw = (f"if it fails the check but Document Automation has sent it for review (status validation), wait up to {hh} hours for the "
              f"reviewer. Approved in review is not enough on its own: only when it was approved, the reviewed document type is {tw} and the "
              f"reviewed Name now matches the {namecol}, add it to the approved list with the reviewed document type and the reviewer's name in "
              f"Reviewed By and move it to {dn}; otherwise email {comp} the review status, reviewer, type and both names with the scan attached "
              f"and move it to the {rf} folder. Any other failure: {mw}")
        lh = (f"check fail ho par Document Automation ne review me bheja ho (status validation) to {hh} ghante tak reviewer ka wait karo; "
              f"sirf tab approve karo jab review me approve hua ho, reviewed document type {tw} ho aur reviewed Name {namecol} se match kare: "
              f"reviewed document type aur reviewer ke naam (Reviewed By) ke saath approved list me daalo aur {dn} me move karo; warna {comp} ko "
              f"review status, reviewer, type aur dono naam ke saath scan attach karke mail karo aur {rf} folder me move karo. Baaki fail me {mh}")
    else:
        lw, lh = f"otherwise {mw}", f"warna {mh}"
    node["else"] = manual
    fsteps, fen, fhi = failpath(b, rng)
    body = [b.s("ooa.file/get_name", "The file name is the application number", {"path": "$doc"},
                {"name_without_extension": "app_no", "name": "doc_name"}),
            b.try_(rsteps + [
                    b.s("ooa.datatable/lookup", "Find the applicant", {"table": "$apps", "column": appcol, "value": "$app_no",
                                                                       "return_column": namecol}, {"value": "app_name", "found": "app_found"}),
                    node], fsteps, "Check the ID document")]
    steps = open_sheet(b, "applications_workbook", "applications", sheet, "apps") + [
        b.s("ooa.file/list", f"List the {kw}", {"folder": fv, "pattern": f"*.{ext}"}, {"files": "id_docs"}),
        b.s("ooa.datatable/create_table", "Start the approved list", {"columns": cols}, {"table": "approved"}),
        b.loop("$id_docs", "doc", body, "For each ID document", "String")]
    ws, _, wen, whi = writer(b, rng, "$approved", "kyc_approved", what="the approved list",
                            sheets=["Approved", "KYC Approved", "Verified"])
    steps += ws
    core = pick(rng, [
        f"run the KYC check on the {kw} in {folder}. Each file is named with the {appcol}. For each one, {ren}, then find the {namecol} for that "
        f"{appcol} in the {sheet} sheet of the applications workbook. If the {appcol} is not in the sheet, email {comp} with the scan attached and "
        f"move it to the {rf} folder. Approve it only if the document type {ti} is {tw}, the Name read matches the {namecol} (ignore case and "
        f"spaces at the ends) and the Name confidence is at least {th}: add {flist(cols)} to an approved list and move the scan to {dn}; {lw}. "
        f"{cap(fen)}. {cap(AUDIT_EN[rng.randrange(3)])}. At the end {wen}",
        f"run a KYC gate on {folder} ({hk}, file name = {appcol}): {ren}; look up the applicant in the {sheet} sheet ({appcol} -> {namecol}); "
        f"unknown {appcol} -> mail {comp} and move the scan to {rf}. Pass = type {tw} {ti} + name matches + Name confidence {th} or more -> "
        f"approved list ({flist(cols)}) and the scan moves to {dn}; {lw}. {cap(fen)}. {cap(AUDIT_EN[rng.randrange(3)])}. Finally {wen}"])
    hing = [f"{folder} ki {hk} files (naam = {appcol}): {rhi}. Applications workbook ki {sheet} sheet se {appcol} ke hisaab se {namecol} lo; "
            f"{appcol} sheet me na mile to {comp} ko scan ke saath mail karo aur {rf} me move karo. Document type {ti} {tw} ho, Name {namecol} "
            f"se match kare aur Name ki confidence {th} ya zyada ho to approved list me {flist(cols)} daalo aur scan {dn} me move karo; {lh}. "
            f"{cap(fhi)}. {AUDIT_HI}. End me approved list {whi}"]
    return finish(core, hing, b.flow(f"{proc} check", steps), cols + types + [appcol, namecol, sheet, "Name", dn, rf])


def f_claims_intake(B, rng):
    """claims workbook (Policies + Register sheets) -> list claim packs -> loop: try[read(retry) -> success:
    lookup policy status, duplicate find -> dup: log + done / not active: review / over limit: mail surveyor + Survey
    folder / else add_row + done] catch[fail] -> write Register back."""
    b = B()
    proc = rng.choice(["Insurance Claims", "Health Claims", "Motor Claims", "Cashless Claims", "Reimbursement Claims"])
    folder = rng.choice(["Claim Packs", "Claims Inbox", "Hospital Bills", "Claim Scans"])
    psheet = rng.choice(["Policies", "Policy Master", "Active Policies"])
    rsheet = rng.choice(["Register", "Claims Register", "Claims"])
    polcol = rng.choice(["PolicyNo", "Policy Number"])
    stcol = rng.choice(["Status", "Policy Status"])
    keycol = rng.choice(["ClaimNo", "Claim Number"])
    lim = rng.choice([50000, 100000, 200000, 250000, 500000])
    cur = rng.choice(["INR", "INR", "Rs."])
    sur = rng.choice(["the surveyor desk", "the claims manager", "the investigation team", "John Mathews"])
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    dn = rng.choice(DONE)
    dv = folder_inp(b, dn, "handled claim packs")
    rf = rng.choice(REVIEW)
    rv = folder_inp(b, rf, "claim packs to check by hand")
    sf = rng.choice(["Survey", "Survey Pending", "Investigation"])
    sv = folder_inp(b, sf, "claims waiting for a survey")
    cols = [keycol, polcol, "Claimant", "Amount"] + (["Hospital"] if rng.random() < 0.5 else [])
    vals = {c: f"$claim.{c.replace(' ', '')}" for c in cols}
    rsteps, ren, rhi = rread(b, rng, proc, "$doc", {"status": "status", "fields": "claim"})
    node = b.if_("$dup", [mv(b, "doc", dv, dn), audit(b, "doc", "duplicate claim, skipped", "warning")],
                 "If the claim is already registered")
    node["elseIf"] = [
        {"condition": "$policy_status != 'Active'", "children": [mv(b, "doc", rv, rf),
                                                                 audit(b, "doc", "policy ${policy_status}, sent for review", "warning")]},
        {"condition": f"toNumber($claim.Amount) > {lim}", "children": [
            mail(b, sur, f"Survey needed: claim ${{claim.{keycol.replace(' ', '')}}} for {cur} ${{claim.Amount}}",
                 f"Claim ${{claim.{keycol.replace(' ', '')}}} on policy ${{claim.{polcol.replace(' ', '')}}} by ${{claim.Claimant}} is for "
                 f"{cur} ${{claim.Amount}}, above the {cur} {lim} limit. Claim pack attached.", "$doc", f"Send it to {sur}"),
            mv(b, "doc", sv, sf), audit(b, "doc", "over limit, sent to surveyor", "warning")]}]
    node["else"] = [b.s("ooa.datatable/add_row", "Register the claim", {"table": "$register", "values": vals}, {"table": "register"}),
                    mv(b, "doc", dv, dn), audit(b, "doc", "registered")]
    good = [b.s("ooa.datatable/lookup", "Look up the policy", {"table": "$policies", "column": polcol,
                                                               "value": f"$claim.{polcol.replace(' ', '')}", "return_column": stcol,
                                                               "if_not_found": ""}, {"value": "policy_status"}),
            b.s("ooa.datatable/find", "Check whether the claim is already registered",
                {"table": "$register", "value": f"$claim.{keycol.replace(' ', '')}", "column": keycol, "match": "equals"}, {"found": "dup"}),
            node]
    fsteps, fen, fhi = failpath(b, rng)
    body = [name_of(b), b.try_(rsteps + [b.if_("$status == 'success'", good, "If it was read",
                                   [mv(b, "doc", rv, rf), audit(b, "doc", "not read cleanly", "warning")])],
                   fsteps, "Process the claim")]
    pth = b.inp("claims_workbook", "The claims workbook.", ext="xlsx")
    steps = [b.s("ooa.excel/open", "Open the claims workbook", {"path": pth}),
             b.s("ooa.excel/get_all_cells", f"Read the {psheet} sheet", {"sheet": psheet, "header": True}, {"table": "policies"}),
             b.s("ooa.excel/get_all_cells", f"Read the {rsheet} sheet", {"sheet": rsheet, "header": True}, {"table": "register"}),
             b.s("ooa.file/list", "List the claim PDFs", {"folder": fv, "pattern": "*.pdf"}, {"files": "claim_files"}),
             b.loop("$claim_files", "doc", body, "For each claim", "String")] + write_back(b, "$register", rsheet)
    sw = sh = ""
    if rng.random() < 0.5:
        ops = rng.choice(["the claims ops team", "the TPA coordinator", "Sanjay Verma"])
        steps.append(mail(b, ops, f"{proc} intake finished", "Claims intake run is complete. The updated claims workbook is attached.", pth))
        sw, sh = f" and email the workbook to {ops}", f" aur workbook {ops} ko mail karo"
    uw, uh = unit_of(rng, cur)
    core = pick(rng, [
        f"do claims intake{uw} for the PDF claim packs (claim form plus bills) in {folder}. For each pack, {ren}. If it is read, look up its "
        f"{polcol} on the {psheet} sheet of the claims workbook and check the {stcol} column; also check the {rsheet} sheet for the same {keycol}. "
        f"Already there -> log it as a duplicate and move the pack to {dn}; policy not Active -> move the pack to the {rf} folder; amount over "
        f"{cur} {lim} -> email {sur} the claim number, policy, claimant and amount with the pack attached, then move the pack to the {sf} folder; "
        f"otherwise add {flist(cols)} to the {rsheet} sheet and move the pack to {dn}. Not read cleanly -> {rf} folder too. {cap(fen)}. "
        f"{cap(AUDIT_EN[rng.randrange(3)])}. Save the workbook at the end{sw}",
        f"do the claims intake - for every claim pdf in the {folder} folder, {ren}. Using the claims workbook - {psheet} sheet ({polcol}, "
        f"{stcol}) and {rsheet} sheet ({keycol}) - skip duplicates with a warning (move them to {dn}), send packs whose policy is not Active to "
        f"{rf}, mail {sur} (pack attached, with claim number, policy, claimant, amount) when the Amount is above {cur} {lim} and move those packs "
        f"to {sf}, and register the rest ({flist(cols)}), moving them to {dn}. Packs that are not read go to {rf}. {cap(fen)}. "
        f"{cap(AUDIT_EN[rng.randrange(3)])}, then write the {rsheet} sheet back and save{sw}"])
    hing = [f"{folder} ki claim PDFs{uh}: {rhi}. Claims workbook ki {psheet} sheet me {polcol} se {stcol} dekho aur {rsheet} sheet me same "
            f"{keycol} check karo: duplicate ho to warning log karke pack {dn} me move karo, policy Active na ho to {rf} folder me move karo, "
            f"Amount {cur} {lim} se zyada ho to {sur} ko details ke saath pack attach karke mail karo aur pack {sf} folder me move karo, warna "
            f"{rsheet} sheet me {flist(cols)} daalo aur pack {dn} me move karo. Read na ho to bhi {rf}. {cap(fhi)}. {AUDIT_HI}. End me workbook "
            f"save karo{sh}"]
    return finish(core, hing, b.flow(f"{proc} intake", steps), cols + [polcol, stcol, keycol, psheet, rsheet, "Active", cur, dn, rf, sf])


def f_customer_po_intake(B, rng):
    """connect (Credential) -> email/list -> to_records -> order book (xlsx sheet or CSV) -> loop mails:
    save_attachments -> loop pdfs: try[read(retry) -> success: duplicate find -> dup: reply or log / else add_row
    + reply with details; else reply asking for a clearer copy] catch[error log + notify with the PDF] -> remember the
    mail -> write back -> mark each handled mail read (or move it) -> disconnect."""
    b = B()
    proc = rng.choice(["Customer POs", "Sales Orders", "Customer Purchase Orders", "Order Intake"])
    box = rng.choice(["Inbox", "Orders", "Sales", "Customer Orders"])
    subj = rng.choice(["Purchase Order", "PO", "Order", "New Order"])
    pocol = rng.choice(["PONumber", "PO Number", "Customer PO"])
    tgt = rng.choice(["PO Attachments", "Customer POs", "Order PDFs"])
    csvbook = rng.random() < 0.4
    sheet = rng.choice(["Orders", "Order Book", "Open Orders", "Sales Orders"])
    cols = [pocol, "Customer", "Total"] + rng.sample(["DeliveryDate", "Currency", "ShipTo"], rng.choice([0, 1, 2]))
    vals = {c: f"$po.{c.replace(' ', '')}" if c != pocol else "$po.PONumber" for c in cols}
    vals["Source File"] = "$pdf"
    b.p2_session = True                       # email/connect below keeps smtp_host: the sends use that session
    args = {"imap_host": b.inp("imap_host", "Incoming mail server."), "user": b.inp("mail_user", "Mailbox user name."),
            "password": b.inp("mail_password", "Mailbox password.", "Credential"), "smtp_host": b.inp("smtp_host", "Outgoing mail server.")}
    tv = b.inp(snake(tgt) + "_folder", f"The {tgt} folder for the saved attachments.")
    rsteps, ren, rhi = rread(b, rng, proc, "$pdf", {"status": "status", "fields": "po"})
    det = "PO ${po.PONumber}, total ${po.Total}" + (", delivery ${po.DeliveryDate}" if "DeliveryDate" in cols else "")
    dup_reply = rng.random() < 0.6
    dupk = [audit(b, "pdf", "duplicate PO, not booked", "warning")]
    if dup_reply:
        dupk.insert(0, b.s("ooa.email/reply", "Tell the sender it is already booked", {"id": "$mail.id", "folder": box,
                                                                                    "body": "We already have PO ${po.PONumber} on our order book; no new order was created."}))
        dw, dh = "reply that it is already booked", "sender ko reply karo ki already booked hai"
    else:
        dw, dh = "log a duplicate warning and book nothing", "duplicate warning log karo, kuch book mat karo"
    dupn = b.if_("$dup", dupk, "If the PO is already booked",
                 [b.s("ooa.datatable/add_row", "Add the order", {"table": "$orders", "values": vals}, {"table": "orders"}),
                  b.s("ooa.email/reply", "Confirm the order to the sender", {"id": "$mail.id", "folder": box,
                                                                             "body": f"Thank you. Your order is booked: {det}."}),
                  audit(b, "pdf", "order created")])
    good = [b.s("ooa.datatable/find", "Check the order book for this PO", {"table": "$orders", "value": "$po.PONumber", "column": pocol,
                                                                           "match": "equals"}, {"found": "dup"}), dupn]
    bad = [b.s("ooa.email/reply", "Ask for a clearer copy", {"id": "$mail.id", "folder": box,
                                                             "body": "We could not read the attached purchase order. Please send a clearer copy."}),
           audit(b, "pdf", "not read, asked for a new copy", "warning")]
    who = rng.choice(OPS + ["the sales ops team", "the order desk"])
    catch = [b.log("Audit | file ${pdf} | outcome failed | ${error_message}", "Log the error", "error"),
             mail(b, who, "PO intake failure", "Could not process ${pdf} (mail: ${mail.subject}): ${error_message}", "$pdf")]
    ew, eh = f"log the error and email {who} with the PDF attached", f"log karo aur {who} ko PDF ke saath mail karo"
    inner = b.loop("$saved", "pdf", [b.try_(rsteps + [b.if_("$status == 'success'", good, "If it was read", bad)], catch, "Book the PO")],
                   "For each saved PDF", "String")
    largs = {"folder": box, "subject_contains": subj, "has_attachments_only": True, "status": "unread"}
    if csvbook:
        pth = b.inp("orders_csv", "The order book CSV.", ext="csv")
        load = [b.s("ooa.csv/read", "Read the order book", {"path": pth, "header": True}, {"table": "orders"})]
        save = [b.s("ooa.csv/write", "Write the order book back", {"table": "$orders", "path": pth, "header": True})]
        bookw, bookh, where = "the order book CSV", "order book CSV", "the order book CSV"
    else:
        pth = b.inp("orders_workbook", "The order book workbook.", ext="xlsx")
        load = [b.s("ooa.excel/open", "Open the order book", {"path": pth}),
                b.s("ooa.excel/get_all_cells", f"Read the {sheet} sheet", {"sheet": sheet, "header": True}, {"table": "orders"})]
        save = write_back(b, "$orders", sheet)
        bookw, bookh, where = f"the {sheet} sheet of the order book", f"order book ki {sheet} sheet", f"the {sheet} sheet"
    b.local("handled", "List")
    if rng.random() < 0.5:
        done = b.s("ooa.email/mark", "Mark the mail read", {"id": "$mid", "folder": box, "status": "read"})
        mw = pick(rng, ["mark every handled mail read", "mark each mail it handled as read"])
        mh = "har handled mail ko read mark karo"
    else:
        pf = rng.choice(["Processed", "Booked", "Orders Done", "Done"])
        done = b.s("ooa.email/move", f"Move the mail to {pf}", {"id": "$mid", "folder": box, "to_folder": pf, "create_folder": True})
        mw = f"move every handled mail to the {pf} mail folder"
        mh = f"har handled mail ko {pf} mail folder me move karo"
    steps = [b.s("ooa.email/connect", "Sign in to the mailbox", args),
             b.s("ooa.email/list", "Find the PO emails", largs, {"table": "emails"}),
             b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$emails"}, {"records": "mails"})] + load + [
             b.s("core/set", "Start the list of handled mails", {"variable": "handled", "value": []}),
             b.loop("$mails", "mail", [b.s("ooa.email/save_attachments", "Save the PDF attachments",
                                           {"id": "$mail.id", "target_folder": tv, "name_pattern": "*.pdf", "folder": box}, {"files": "saved"}),
                                       inner,
                                       b.s("ooa.list/add_item", "Remember the mail as handled", {"list": "$handled", "item": "$mail.id"},
                                           {"list": "handled"})], "For each email", "Dictionary")] + save + [
        b.loop("$handled", "mid", [done], "For each handled mail", "Number"),
        b.s("ooa.email/disconnect", "Sign out of the mailbox", {})]
    bw = box if box != "Inbox" else "the inbox"
    core = pick(rng, [
        f"take customer purchase orders from email: unread mails in {bw} with '{subj}' in the subject and attachments. Save the PDF attachments to "
        f"{tgt}; for each PDF, {ren}. If it is read, check {bookw} for the same {pocol}: already there -> {dw}; new -> add {flist(cols)} and the "
        f"Source File and reply to the sender with the PO number, total" + (" and delivery date" if "DeliveryDate" in cols else "") + ". If it "
        f"cannot be read, reply asking for a clearer copy. If a PO errors out, {ew}. {cap(AUDIT_EN[rng.randrange(3)])}. Save the order book at the "
        f"end, and only after it is saved {mw} so the next run does not pick them up again",
        f"do PO intake from the {box} mailbox (unread, subject contains '{subj}', with attachments): save the pdfs into {tgt}; for each one, {ren}; "
        f"when the {pocol} is already in {where}, {dw}, else book it ({flist(cols)}, Source File) and reply with the order details; unreadable -> "
        f"ask for a clearer copy. Errors -> {ew}. {cap(AUDIT_EN[rng.randrange(3)])}; write the order book back at the end, then {mw}"])
    hing = [f"{box} me '{subj}' subject wale unread mails ke PDF attachments {tgt} me save karo; har PDF: {rhi}. {cap(bookh)} me same {pocol} "
            f"ho to {dh}, warna {flist(cols)} aur Source File daalo aur sender ko PO number aur total ke saath reply karo. Read na ho to clear copy "
            f"maango. Error aaye to {eh}. {AUDIT_HI}. End me order book save karo, uske baad hi {mh}"]
    return finish(core, hing, b.flow(f"{proc} from email", steps), cols + [subj, box, tgt, sheet, pocol, "Source File"])


def f_logistics_docs(B, rng):
    """shipments sheet -> list notes -> loop: try[read(retry) -> success: find shipment row -> found: already ok ->
    skip / qty equal: set ok / else set discrepancy + mail (attach); each then moved to the done folder; not found:
    review] catch[fail] -> write back."""
    b = B()
    proc = rng.choice(["Delivery Notes", "Bills of Lading", "Proof of Delivery", "Goods Receipts", "Lorry Receipts"])
    folder = rng.choice(["POD Scans", "Delivery Notes", "BOL Inbox", "Inbound Docs", "Dispatch Returns"])
    sheet = rng.choice(["Shipments", "Open Shipments", "Dispatch Plan", "Inbound"])
    keycol = rng.choice(["ShipmentId", "Shipment No", "LR Number", "Consignment No"])
    fld = keycol.replace(" ", "")
    qcol = rng.choice(["Ordered Qty", "Dispatched Qty", "Expected Qty"])
    scol = rng.choice(["Status", "Delivery Status"])
    okv = rng.choice(["Delivered", "Received", "Closed"])
    badv = rng.choice(["Discrepancy", "Short Delivered", "Mismatch", "Qty Mismatch"])
    who = rng.choice(["the logistics control tower", "the transport team", "the warehouse lead", "Suresh Iyer", "the 3PL coordinator"])
    ext, kw, hk = rng.choice(KINDS)
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    dn = rng.choice(DONE)
    dv = folder_inp(b, dn, "handled documents")
    rf = rng.choice(REVIEW)
    rv = folder_inp(b, rf, "documents to check by hand")
    rsteps, ren, rhi = rread(b, rng, proc, "$doc", {"status": "status", "fields": "note"})
    veh = rng.random() < 0.5
    mbody = (f"{keycol} ${{note.{fld}}}: expected ${{expected}}, received ${{note.Quantity}}"
             + (", vehicle ${note.Vehicle}" if veh else "") + ". Document attached.")
    cmp = [b.s("ooa.datatable/get_value", f"Read the {qcol}", {"table": "$shipments", "row": "$row", "column": qcol}, {"value": "expected"}),
           b.if_("toNumber($note.Quantity) == toNumber($expected)",
                 [b.s("ooa.datatable/set_value", f"Mark it {okv}", {"table": "$shipments", "row": "$row", "column": scol, "value": okv},
                      {"table": "shipments"}), audit(b, "doc", okv.lower())],
                 "If the quantity matches",
                 [b.s("ooa.datatable/set_value", f"Mark it {badv}", {"table": "$shipments", "row": "$row", "column": scol, "value": badv},
                      {"table": "shipments"}),
                  mail(b, who, f"{badv}: {keycol} ${{note.{fld}}}", mbody, "$doc"),
                  audit(b, "doc", f"{badv.lower()}, expected ${{expected}} got ${{note.Quantity}}", "warning")])]
    found = [b.s("ooa.datatable/get_value", f"Read the current {scol}", {"table": "$shipments", "row": "$row", "column": scol},
                 {"value": "current"}),
             b.if_(f"$current == '{okv}'", [audit(b, "doc", f"already {okv.lower()}, skipped")], f"If it is already {okv}", cmp),
             mv(b, "doc", dv, dn)]
    good = [b.s("ooa.datatable/find", "Find the shipment row", {"table": "$shipments", "value": f"$note.{fld}", "column": keycol, "match": "equals"},
                {"first_row": "row", "found": "found"}),
            b.if_("$found", found, f"If the shipment is on the {sheet} sheet",
                  [mv(b, "doc", rv, rf), audit(b, "doc", f"shipment not on the {sheet} sheet", "warning")])]
    fsteps, fen, fhi = failpath(b, rng)
    body = [name_of(b), b.try_(rsteps + [b.if_("$status == 'success'", good, "If it was read",
                                   [mv(b, "doc", rv, rf), audit(b, "doc", "not read cleanly", "warning")])],
                   fsteps, "Process the document")]
    steps = open_sheet(b, "shipments_workbook", "shipments", sheet, "shipments", close=False) + [
        b.s("ooa.file/list", f"List the {kw}", {"folder": fv, "pattern": f"*.{ext}"}, {"files": "notes"}),
        b.loop("$notes", "doc", body, "For each document", "String")] + write_back(b, "$shipments", sheet)
    sw = sh = ""
    if rng.random() < 0.4:
        boss = rng.choice(["the supply chain head", "the plant logistics manager", "Ritu Bansal"])
        steps.append(mail(b, boss, f"{sheet} updated from {proc}", f"The {sheet} sheet has been updated from today's documents. Workbook attached.",
                          "$shipments_workbook"))
        sw, sh = f" and email the workbook to {boss}", f" aur workbook {boss} ko mail karo"
    vw = " and vehicle" if veh else ""
    core = pick(rng, [
        f"update shipment status from the {kw} in {folder}. For each document, {ren}. Find its {keycol} on the {sheet} sheet of the shipments "
        f"workbook. If its {scol} is already {okv}, just log it and skip it. If the Quantity read equals the {qcol}, set {scol} to {okv}; if not, "
        f"set it to {badv} and email {who} the {keycol}, expected and received quantity{vw} with the document attached. Then move the document to "
        f"the {dn} folder. If the shipment is not on the {sheet} sheet or the document is not read, move it to the {rf} folder. {cap(fen)}. "
        f"{cap(AUDIT_EN[rng.randrange(3)])}. Save the sheet at the end{sw}",
        f"reconcile the {proc.lower()}: for every {hk} in {folder}, {ren}; match the {keycol} to the {sheet} sheet - {scol} already {okv} -> log "
        f"and skip; otherwise compare Quantity with {qcol}: same -> {scol} = {okv}; different -> {scol} = {badv} plus a mail to {who} with the "
        f"numbers{vw} and the file attached. Matched documents then move to {dn}; unknown shipment or unreadable -> {rf} folder. {cap(fen)}. "
        f"{cap(AUDIT_EN[rng.randrange(3)])}; write the sheet back{sw}"])
    hing = [f"{folder} ki {hk} files: {rhi}. Shipments workbook ki {sheet} sheet me {keycol} dhoondo; {scol} pehle se {okv} ho to log karke "
            f"skip karo, warna Quantity {qcol} ke barabar ho to {scol} {okv} karo, nahi to {badv} karo aur {who} ko {keycol}, expected aur received "
            f"quantity{vw} ke saath file attach karke mail karo. Phir file {dn} folder me move karo. Shipment na mile ya read na ho to {rf} folder "
            f"me move karo. {cap(fhi)}. {AUDIT_HI}. End me sheet save karo{sh}"]
    return finish(core, hing, b.flow(f"{proc} status update", steps), [keycol, qcol, scol, okv, badv, sheet, "Quantity", dn, rf])


def f_bank_statement_lines(B, rng):
    """ledger sheet -> try[upload(retry) -> wait read] catch[log, notify, move failed, stop] -> success: join(full) ->
    filter both sides' empty column -> two sheets -> mail treasury with counts + file; else review."""
    b = B()
    proc = rng.choice(["Bank Statements", "Statements", "Current Account Statements", "Bank Statement Reader"])
    bank = rng.choice(["HDFC", "ICICI", "SBI", "Axis", "Citi", "HSBC", "Kotak"])
    tn = rng.choice(["Transactions", "Entries", "Lines"])
    lsheet = rng.choice(["Ledger", "Bank Book", "GL Entries", "Cash Book"])
    key = rng.choice(["Reference", "UTR", "Cheque No", "Txn Ref"])
    scol = rng.choice(["Narration", "Description", "Bank Narration"])
    lcol = rng.choice(["Voucher", "Voucher No", "GL Code"])
    s1, s2 = rng.choice([("Bank Only", "Ledger Only"), ("Not In Ledger", "Not In Bank"), ("Unmatched Bank", "Unmatched Ledger")])
    who = rng.choice(["the treasury team", "the accounts team", "the bank reco team", "Meera Kulkarni", "the finance controller"])
    st = b.inp("statement_file", f"The {bank} bank statement (PDF).", ext="pdf")
    rsteps, ren, rhi = rread(b, rng, proc, st, {"status": "status", "tables": "stmt"}, "the statement")
    clean = rng.random() < 0.4
    src = f"$stmt.{tn}"
    pre = []
    cw = chw = ""
    if clean:
        pre = [b.s("ooa.datatable/remove_empty_rows", "Drop the empty statement lines", {"table": src}, {"table": "lines"})]
        src = "$lines"
        cw, chw = " (drop its empty rows first)", " (pehle khali rows hatao)"
    csvl = rng.random() < 0.35
    ff = rng.choice(FAILED)
    fv = b.inp(snake(ff) + "_folder", f"The {ff} folder.")
    rf = rng.choice(REVIEW)
    rv = folder_inp(b, rf, "statements to check by hand")
    catch = [b.log("Audit | file ${statement_file} | outcome failed | ${error_message}", "Log the error", "error"),
             mail(b, who, f"{bank} statement could not be read", "Document Automation failed on ${statement_file}: ${error_message}"),
             b.s("ooa.file/move", f"Move it to {ff}", {"source": st, "target": into(fv, "statement_file")}),
             b.s("core/stop", "Stop the run", {"status": "failed"})]
    out = b.inp("reco_workbook", "The reconciliation workbook to create.", ext="xlsx")
    ok = [b.s("ooa.datatable/join", "Join the statement lines with the ledger",
              {"table": src, "key_columns": [key], "other": "$ledger", "join_type": "full"}, {"table": "joined"}),
          b.s("ooa.datatable/filter", "Keep the bank lines with no ledger entry", {"table": "$joined", "column": lcol, "operator": "empty"},
              {"table": "bank_only", "count": "bank_only_count"}),
          b.s("ooa.datatable/filter", "Keep the ledger entries with no bank line", {"table": "$joined", "column": scol, "operator": "empty"},
              {"table": "ledger_only", "count": "ledger_only_count"}),
          b.s("ooa.excel/create_workbook", "Create the reconciliation workbook", {"path": out, "sheet": s1, "overwrite": True}),
          b.s("ooa.excel/write_table", f"Write the {s1} sheet", {"table": "$bank_only", "sheet": s1, "include_header": True}),
          b.s("ooa.excel/add_sheet", f"Add the {s2} sheet", {"name": s2}),
          b.s("ooa.excel/write_table", f"Write the {s2} sheet", {"table": "$ledger_only", "sheet": s2, "include_header": True}),
          b.s("ooa.excel/close", "Save and close", {"save": True}),
          audit(b, "statement_file", "${bank_only_count} bank-only, ${ledger_only_count} ledger-only"),
          mail(b, who, f"{bank} reconciliation: ${{bank_only_count}} / ${{ledger_only_count}} unmatched",
               f"{s1}: ${{bank_only_count}} lines, {s2}: ${{ledger_only_count}} entries. Workbook attached.", out)]
    ok = pre + ok
    if csvl:
        lpth = b.inp("ledger_csv", "The ledger export (CSV).", ext="csv")
        load = [b.s("ooa.csv/read", "Read the ledger export", {"path": lpth, "header": True}, {"table": "ledger"})]
        lw, lh = "the ledger CSV export", "ledger CSV export"
    else:
        load = open_sheet(b, "ledger_workbook", "ledger", lsheet, "ledger")
        lw, lh = f"the {lsheet} sheet of the ledger workbook", f"ledger workbook ki {lsheet} sheet"
    steps = load + [
        name_of(b, "statement_file"),
        b.try_(rsteps, catch, "Read the statement"),
        b.if_("$status == 'success'", ok, "If it was read",
              [b.s("ooa.file/move", f"Move it to {rf}", {"source": st, "target": into(rv, "statement_file")}),
               audit(b, "statement_file", "not read cleanly, sent for review", "warning")])]
    core = pick(rng, [
        f"reconcile the {bank} bank statement PDF with our ledger: {ren}, and take the {tn} table{cw}. Join it with {lw} on {key} (keep both "
        f"sides). Lines with an empty {lcol} are bank-only, rows with an empty {scol} are ledger-only: write them to a new workbook on two sheets, "
        f"{s1} and {s2}, log an audit line with both counts and email it to {who} with the counts. If the read fails after the retries, log the "
        f"error, mail {who}, move the PDF to {ff} and stop; if it comes back but not clean, move it to the {rf} folder",
        f"reconcile the {bank} statement against the ledger - {ren}; then full-join its {tn} table{cw} with {lw} on {key}; empty {lcol} -> {s1} "
        f"sheet, empty {scol} -> {s2} sheet of a new Excel workbook. Mail {who} the two counts with the workbook attached and log them. Not read "
        f"cleanly -> {rf} folder; errors -> error log, mail {who}, move it to {ff} and stop"])
    hing = [f"{bank} statement PDF: {rhi}, aur {tn} table lo{chw}. {cap(lh)} ke saath {key} pe full join karo; {lcol} khali -> {s1}, {scol} "
            f"khali -> {s2} - nayi workbook ki do sheets me likho, counts log karo aur {who} ko counts ke saath workbook mail karo. Read clean na "
            f"ho to {rf} folder me move karo; error ho to log karo, {who} ko mail karo, PDF {ff} me move karke ruk jao"]
    return finish(core, hing, b.flow(f"{bank} statement reconciliation", steps), [tn, lsheet, key, scol, lcol, s1, s2, bank, rf])


DATE_FORMATS = [("dd/MM/yyyy", None, "like 31/03/2027"), ("dd-MM-yyyy", None, "like 31-03-2027"), ("dd MMM yyyy", None, "like 31 Mar 2027"),
                ("MM/dd/yyyy", None, "US style, like 03/31/2027"), (None, "ISO_LOCAL_DATE", "an ISO date like 2027-03-31")]


def f_contract_renewals(B, rng):
    """today (start of day) -> list contracts -> loop: try[read(retry) -> success: parse ExpiryDate with the stated
    pattern / ISO standard -> whole days left -> expired: warn / due within N: mail owner (attach) / else log]
    catch[fail]; optional due list written + mailed."""
    b = B()
    proc = rng.choice(["Contracts", "Vendor Contracts", "Customer Agreements", "Lease Agreements", "AMC Contracts"])
    folder = rng.choice(["Contracts", "Signed Agreements", "Legal Repository", "Vendor Contracts"])
    n = rng.choice([15, 30, 45, 60, 90])
    pat, std, eg = rng.choice(DATE_FORMATS)
    fmt_en = f"the ExpiryDate is written as {pat} ({eg})" if pat else f"the ExpiryDate is {eg}"
    fmt_hi = f"ExpiryDate {pat} format me hai ({eg})" if pat else f"ExpiryDate ISO date hai ({eg})"
    owner_lookup = rng.random() < 0.5
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    rsteps, ren, rhi = rread(b, rng, proc, "$doc", {"status": "status", "fields": "ctr"})
    subj = "Renewal due in ${days_left} days: ${ctr.ContractNo} (${ctr.Party})"
    mbody = "Contract ${ctr.ContractNo} with ${ctr.Party} expires on ${ctr.ExpiryDate} (${days_left} days left). Please start the renewal. Contract attached."
    lw_pre = []
    if owner_lookup:
        osheet = rng.choice(["Owners", "Contract Owners", "Register"])
        ocol = rng.choice(["Owner Email", "Owner Mail", "Business Owner Email"])
        kcol = rng.choice(["ContractNo", "Contract No"])
        lw_pre = open_sheet(b, "owners_workbook", "contract owners", osheet, "owners")
        dflt = rng.choice(["the legal team", "the contracts desk", "Neha Kapoor"])
        b.inp(email_var(dflt), f"Email address of {dflt.replace('the ', '')}.")
        notify = [b.s("ooa.datatable/lookup", "Find the contract owner", {"table": "$owners", "column": kcol, "value": "$ctr.ContractNo",
                                                                         "return_column": ocol, "if_not_found": "$" + email_var(dflt)},
                      {"value": "owner_email"}),
                  b.s("ooa.email/send", "Alert the owner", dict({"to": "$owner_email", "subject": subj, "body": mbody,
                                                                  "attachments": ["$doc"]}, **smtp_args(b)))]
        ow = f"the owner from the {osheet} sheet of the contract owners workbook ({kcol} -> {ocol}; {dflt} when it is not listed)"
        oh = f"owner ko ({osheet} sheet me {kcol} se {ocol}, na mile to {dflt})"
        lits = [osheet, ocol, kcol]
    else:
        own = rng.choice(["the legal team", "the procurement head", "the contract owner", "Arjun Menon", "the vendor management office"])
        notify = [mail(b, own, subj, mbody, "$doc", f"Alert {own}")]
        ow, oh, lits = own, f"{own} ko", []
    due_list = rng.random() < 0.4
    due_add = []
    if due_list:
        due_add = [b.s("ooa.datatable/add_row", "Add it to the due list", {"table": "$due", "values": {
            "ContractNo": "$ctr.ContractNo", "Party": "$ctr.Party", "ExpiryDate": "$ctr.ExpiryDate", "Days Left": "$days_left"}}, {"table": "due"})]
    node = b.if_("$days_left < 0", [audit(b, "doc", "already expired ${days_left} days", "warning")], "If it has already expired")
    node["elseIf"] = [{"condition": f"$days_left <= {n}", "children": notify + due_add + [audit(b, "doc", "renewal due in ${days_left} days, owner alerted")]}]
    node["else"] = [audit(b, "doc", "not due (${days_left} days)")]
    pargs = {"text": "$ctr.ExpiryDate"}
    pargs.update({"pattern": pat} if pat else {"standard": std})
    good = [b.s("ooa.datetime/parse", "Read the expiry date", pargs, {"value": "expiry"}),
            b.s("ooa.datetime/difference", "Whole days until expiry", {"start": "$today", "end": "$expiry", "unit": "days"}, {"result": "days_left"}),
            node]
    rf = rng.choice(REVIEW)
    rv = folder_inp(b, rf, "contracts to check by hand")
    fsteps, fen, fhi = failpath(b, rng)
    body = [name_of(b), b.try_(rsteps + [b.if_("$status == 'success'", good, "If it was read",
                                   [mv(b, "doc", rv, rf), audit(b, "doc", "not read cleanly", "warning")])],
                   fsteps, "Check the contract")]
    steps = lw_pre + [b.s("ooa.datetime/now", "Get the current time", {}, {"value": "now"}),
                      b.s("ooa.datetime/start_of", "Today's date (midnight)", {"value": "$now", "unit": "day"}, {"result": "today"}),
                      b.s("ooa.file/list", "List the contract PDFs", {"folder": fv, "pattern": "*.pdf"}, {"files": "contracts"})]
    if due_list:
        steps.append(b.s("ooa.datatable/create_table", "Start the due list", {"columns": ["ContractNo", "Party", "ExpiryDate", "Days Left"]},
                         {"table": "due"}))
    steps.append(b.loop("$contracts", "doc", body, "For each contract", "String"))
    tail = htail = ""
    if due_list:
        ws, pth, wen, whi = writer(b, rng, "$due", "renewals_due", what="the due list", sheets=["Due", "Renewals Due", "Due List"])
        lt = rng.choice(["the legal head", "the CFO office", "Kavita Sharma"])
        steps += ws + [mail(b, lt, f"Contracts due for renewal in the next {n} days", "The list of contracts due for renewal is attached.", pth)]
        tail = f". Also keep a due list (ContractNo, Party, ExpiryDate, Days Left), {wen} at the end and email it to {lt}"
        htail = f". Due list (ContractNo, Party, ExpiryDate, Days Left) bhi banao, end me {whi} aur {lt} ko mail karo"
    core = pick(rng, [
        f"track contract renewals: for every contract PDF in {folder}, {ren}. {cap(fmt_en)}; count the whole days from today's date to it (a "
        f"contract expiring today has 0 days left). Already expired -> log a warning; due within {n} days -> email {ow} the ContractNo, Party, "
        f"ExpiryDate and days left with the contract attached; otherwise just log it. Not read cleanly -> move to the {rf} folder. {cap(fen)}. "
        f"{cap(AUDIT_EN[rng.randrange(3)])}{tail}",
        f"send renewal alerts for the {folder} folder: for each contract pdf, {ren}; {fmt_en}. Work out the days left from today (date only, so "
        f"today counts as 0); if the ExpiryDate is {n} days away or less (and not past), alert {ow} with ContractNo, Party, ExpiryDate, days left "
        f"and the PDF; expired ones get a warning in the log, the rest an info line. Unreadable -> {rf}. {cap(fen)}. "
        f"{cap(AUDIT_EN[rng.randrange(3)])}{tail}"])
    hing = [f"contract renewal check: {folder} ki har contract PDF: {rhi}. {fmt_hi}; aaj ki date se poore din gino (aaj expire ho to 0). Expire ho chuka ho to warning "
            f"log karo, {n} din ke andar ho to {oh} ContractNo, Party, ExpiryDate aur days left ke saath contract attach karke mail karo, warna "
            f"sirf log karo. Read na ho to {rf} folder me move karo. {cap(fhi)}. {AUDIT_HI}{htail}"]
    return finish(core, hing, b.flow(f"{proc} renewals", steps),
                  lits + ["ExpiryDate", "ContractNo", "Party", "Days Left", rf] + ([pat] if pat else []))


GSTIN_RX = "[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]"


def f_gst_checks(B, rng):
    """list invoices -> create flagged -> loop: try[read(retry) -> success: GSTIN matches_pattern ->
    taxable + tax vs total (tolerance) -> flag / pass; bad GSTIN -> flag; then move to the done folder; else review]
    catch[fail] -> count -> flagged: write + mail tax team / else log."""
    b = B()
    proc = rng.choice(["Supplier Invoices", "GST Invoices", "Vendor Invoices", "AP Invoices", "Purchase Invoices"])
    folder = rng.choice(["GST Invoices", "AP Scans", "Vendor Bills", "Incoming Invoices", "Purchase Bills"])
    tol = rng.choice([1, 2, 5, 10])
    taxable = rng.choice(["TaxableValue", "Subtotal", "NetAmount"])
    tax = rng.choice(["TaxAmount", "GSTAmount", "TotalTax"])
    who = rng.choice(["the tax team", "the GST compliance team", "the AP team", "Deepak Agarwal", "the indirect tax lead"])
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    dn = rng.choice(["Checked", "GST Checked", "Processed", "Done"])
    dv = folder_inp(b, dn, "checked invoices")
    rf = rng.choice(REVIEW)
    rv = folder_inp(b, rf, "invoices to check by hand")
    fc = rng.choice(["File", "Source File", "Invoice File"])
    cols = [fc, "InvoiceNo", "Vendor", "GSTIN", "Reason"]
    r1, r2 = rng.choice([("Invalid GSTIN", "Tax total mismatch"), ("Bad GSTIN", "Totals do not add up"), ("GSTIN format", "Tax mismatch")])
    row = lambda why: {fc: "$doc", "InvoiceNo": "$inv.InvoiceNo", "Vendor": "$inv.Vendor", "GSTIN": "$inv.GSTIN", "Reason": why}
    rsteps, ren, rhi = rread(b, rng, proc, "$doc", {"status": "status", "fields": "inv"})
    flag2 = [b.s("ooa.datatable/add_row", f"Flag: {r2}", {"table": "$flagged", "values": row(r2)}, {"table": "flagged"}),
             audit(b, "doc", r2.lower(), "warning")]
    totals = b.if_(f"abs(toNumber($inv.{taxable}) + toNumber($inv.{tax}) - toNumber($inv.Total)) > {tol}", flag2, "If the totals do not add up",
                   [audit(b, "doc", "GST checks passed")])
    gst = b.if_({"condition": "ooa.string/matches_pattern", "args": {"text": "$inv.GSTIN", "pattern": GSTIN_RX, "whole_text": True}},
                [totals], "If the GSTIN has the right format",
                [b.s("ooa.datatable/add_row", f"Flag: {r1}", {"table": "$flagged", "values": row(r1)}, {"table": "flagged"}),
                 audit(b, "doc", r1.lower(), "warning")])
    fsteps, fen, fhi = failpath(b, rng)
    body = [name_of(b), b.try_(rsteps + [b.if_("$status == 'success'", [gst, mv(b, "doc", dv, dn)], "If it was read",
                                   [mv(b, "doc", rv, rf), audit(b, "doc", "not read cleanly", "warning")])],
                   fsteps, "Check the invoice")]
    ws, pth, wen, whi = writer(b, rng, "$flagged", "gst_flagged", what="the flagged list",
                              sheets=["Flagged", "GST Flagged", "Exceptions"])
    steps = [b.s("ooa.file/list", "List the invoice PDFs", {"folder": fv, "pattern": "*.pdf"}, {"files": "invoices"}),
             b.s("ooa.datatable/create_table", "Start the flagged list", {"columns": cols}, {"table": "flagged"}),
             b.loop("$invoices", "doc", body, "For each invoice", "String"),
             b.s("ooa.datatable/row_count", "Count the flagged invoices", {"table": "$flagged"}, {"count": "flagged_count"}),
             b.if_("$flagged_count > 0", ws + [mail(b, who, "GST check: ${flagged_count} invoices flagged",
                                                    "${flagged_count} invoices failed the GSTIN or tax total check. Details attached.", pth)],
                   "If anything was flagged", [b.log("GST check: no invoices flagged", "Log the clean run")])]
    lits = cols + [taxable, tax, "Total", r1, r2, dn, rf]
    if rng.random() < 0.3:
        ge, gh = f"the GSTIN must match the pattern {GSTIN_RX} (whole value)", f"GSTIN pattern {GSTIN_RX} se poora match hona chahiye"
        lits.append(GSTIN_RX)
    else:
        ge = rng.choice(["the GSTIN must be a valid 15-character GSTIN (standard GSTIN format)",
                         "the GSTIN has to be in the proper GSTIN format (15 characters: state code, PAN, entity number, Z, check character)",
                         "the GSTIN must have the valid GSTIN structure"])
        gh = "GSTIN sahi 15-character GSTIN format me hona chahiye"
    core = pick(rng, [
        f"run GST checks on the invoice PDFs in {folder}. For each invoice, {ren}. Once it is read, {ge}, and {taxable} + {tax} must equal Total within "
        f"Rs. {tol}. Bad GSTIN -> flag it with reason '{r1}'; totals off -> flag it with '{r2}'; flagged rows hold {flist(cols)}. Every checked "
        f"invoice then moves to the {dn} folder; not read cleanly -> {rf} folder. {cap(fen)}. {cap(AUDIT_EN[rng.randrange(3)])}. If anything was "
        f"flagged, {wen} and email it to {who} with the count; if nothing was flagged just log that",
        f"run GST validation on {folder} (pdf invoices): {ren}; {ge}; {taxable} plus {tax} has to be within {tol} of Total. Failures go on a "
        f"flagged list ({flist(cols)}) with reason '{r1}' or '{r2}'; checked invoices move to {dn}, unreadable files move to {rf}. {cap(fen)}. "
        f"{cap(AUDIT_EN[rng.randrange(3)])}. At the end, when something is flagged {wen} and mail {who} the count with the file, else log a clean run"])
    hing = [f"{folder} ki invoice PDFs: {rhi}. {cap(gh)} aur {taxable} + {tax} Total ke {tol} rupaye ke andar hona chahiye. GSTIN galat ho to "
            f"'{r1}', total galat ho to '{r2}' reason ke saath flagged list ({flist(cols)}) me daalo. Check hone ke baad invoice {dn} folder me "
            f"move karo; read na ho to {rf} folder me. {cap(fhi)}. {AUDIT_HI}. Kuch flag hua ho to list {whi} aur {who} ko count ke saath mail "
            f"karo, warna log karo"]
    return finish(core, hing, b.flow(f"{proc} GST checks", steps), lits)


ROUTES = [("invoice", "Supplier Invoices", "Invoices"), ("purchase-order", "Purchase Orders", "Purchase Orders"),
          ("delivery-note", "Delivery Notes", "Stores"), ("bank-statement", "Bank Statements", "Treasury"),
          ("legal-notice", None, "Legal"), ("resume", None, "HR Resumes"), ("kyc-form", "KYC Forms", "KYC"),
          ("credit-note", "Credit Notes", "Credit Notes"), ("insurance-claim", "Insurance Claims", "Claims")]


def f_mailroom_routing(B, rng):
    """list scans -> loop: try[upload to the classifier (retry) -> wait read -> document_type id if / else-if: send on
    to the next process (optional) and move to its folder; else unsorted folder] catch[fail]."""
    b = B()
    cls = rng.choice(["Mailroom Classifier", "Inbound Mail Sorting", "Document Classifier", "Mailroom Triage"])
    folder = rng.choice(["Mailroom Scans", "Scanned Batch", "Inbound Post", "Scanner Output"])
    ext, kw, hk = rng.choice(KINDS)
    fv = b.inp(snake(folder) + "_folder", f"The {folder} folder.")
    routes = rng.sample(ROUTES, rng.choice([2, 3, 3, 4]))
    send_on = rng.random() < 0.6
    rsteps, ren, rhi = rread(b, rng, cls, "$doc", {"status": "status", "document_type": "doc_type"})
    branches, words, hwords = [], [], []
    for dt, pr, fd in routes:
        kids, w, hw = [], [], []
        if pr and send_on:
            kids.append(b.s("ooa.documents/send", f"Send it on to the {pr} process", {"process": pr, "path": "$doc", "wait": False},
                            {"document_id": "routed_id"}))
            w.append(f"send it to the {pr} process")
            hw.append(f"{pr} process me bhejo")
        tv = b.inp(snake(fd) + "_folder", f"The {fd} folder.")
        kids.append(b.s("ooa.file/move", f"Move it to {fd}", {"source": "$doc", "target": into(tv, "doc")}))
        w.append(f"move it to the {fd} folder")
        hw.append(f"{fd} folder me move karo")
        out = f"routed as {dt}" + (" -> ${routed_id}" if any(k["action"] == "ooa.documents/send" for k in kids) else "")
        kids.append(audit(b, "doc", out))
        branches.append((f"$doc_type == '{dt}'", kids))
        words.append(f"{dt} -> {' and '.join(w)}")
        hwords.append(f"{dt} ho to {' aur '.join(hw)}")
    uf = rng.choice(["Unsorted", "Manual Sort", "Unknown Documents", "Mailroom Review"])
    uv = b.inp(snake(uf) + "_folder", f"The {uf} folder.")
    node = b.if_(branches[0][0], branches[0][1], f"If it is a {routes[0][0]}")
    node["elseIf"] = [{"condition": c, "children": k} for c, k in branches[1:]]
    node["else"] = [b.s("ooa.file/move", f"Move it to {uf}", {"source": "$doc", "target": into(uv, "doc")}),
                    audit(b, "doc", "unknown type ${doc_type}, left for manual sorting", "warning")]
    fsteps, fen, fhi = failpath(b, rng)
    body = [name_of(b), b.try_(rsteps + [node], fsteps, "Classify and route")]
    steps = [b.s("ooa.file/list", f"List the {kw}", {"folder": fv, "pattern": f"*.{ext}"}, {"files": "scans"}),
             b.loop("$scans", "doc", body, "For each scan", "String")]
    uw, uh = unit_of(rng)
    ti = rng.choice(TYPE_IDS)
    core = pick(rng, [
        f"sort the mailroom{uw}: for each of the {kw} in {folder}, {ren} (the {cls} process classifies it). Route by document type {ti}: "
        f"{'; '.join(words)}; any other type -> move it to the {uf} folder with a warning. {cap(fen)}. {cap(AUDIT_EN[rng.randrange(3)])}",
        f"route the mailroom scans in the {folder} folder ({hk}): classify each scan - {ren}; then by document type {ti}: "
        f"{'; '.join(words)}; else move it to {uf} and log a warning. {cap(fen)}. {cap(AUDIT_EN[rng.randrange(3)])}"])
    hing = [f"{folder}{uh} ki har {hk} file: {rhi} ({cls} classify karega). Document type {ti} ke hisaab se: {'; '.join(hwords)}; koi aur type "
            f"ho to {uf} folder me move karke warning log karo. {cap(fhi)}. {AUDIT_HI}"]
    lits = [r[0] for r in routes] + [r[1] for r in routes if r[1]] + [r[2] for r in routes] + [uf, cls]
    return finish(core, hing, b.flow(f"{cls} routing", steps), lits)


FAMILIES = {
    "expense_policy": (_wrap(f_expense_policy), 1.0),
    "onboarding_completeness": (_wrap(f_onboarding_completeness), 1.0),
    "kyc_check": (_wrap(f_kyc_check), 1.0),
    "claims_intake": (_wrap(f_claims_intake), 1.0),
    "customer_po_intake": (_wrap(f_customer_po_intake), 1.0),
    "logistics_docs": (_wrap(f_logistics_docs), 1.0),
    "bank_statement_lines": (_wrap(f_bank_statement_lines), 0.8),
    "contract_renewals": (_wrap(f_contract_renewals), 1.0),
    "gst_checks": (_wrap(f_gst_checks), 1.0),
    "mailroom_routing": (_wrap(f_mailroom_routing), 1.0),
}
