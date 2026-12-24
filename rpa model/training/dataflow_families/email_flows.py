"""Email flows: sign in, find the mails the request describes (the filters come from the request), turn the list into
records, loop over the mails, and do the per-mail work with the mail's own id.

Teaches: email/list filters taken word-for-word from the request (folder, unread, sender, subject, attachments, a date
window), datatable/to_records before a loop over mails, save_attachments with a name_pattern only when a file type is
asked for, mark / move each mail AFTER its work, a register (Excel or CSV) read first, a row added per mail with the
column names the request gives, then written back, replies chosen by what the mail says (email/get -> text ->
condition -> reply, with an else), a summary email that attaches the report file an earlier step wrote and is sent only
when the count is above zero, the right reader for the saved attachments (xlsx -> excel/open + get_all_cells, csv ->
csv/read, pdf -> pdf/extract_text), deletes only when asked and aimed at the mails found, and retries / waits around the
mailbox sign-in.

Senders, subjects, folders, trigger words and replies come from one business domain per record (AP, bank, HR,
support, logistics, sales), with a small chance of mixing. Every request, English or Hinglish, is built from the same
optional parts as its flow, and finish() rejects a record whose flow has a step group (retry, wait, move, mark, flag,
log, .eml backup, send, forward, reply, delete) with no trigger word in the request, a send without an outgoing
server, or an argument outside the catalog's 'One of:' list."""
import re

from gen_targeted import FOLDERS, pick, style, fsnake, person
from dataflow_families import format_phrases as FP   # OOA_DISJOINT_FORMATS (off: not read)

DOMAINS = {
    "ap": {"boxes": ["Invoices", "Accounts", "Billing", "Suppliers", "Vendors", "Purchasing", "Inbox"],
           "senders": ["billing@acme.com", "invoices@globex.in", "accounts@zenith.co", "@vendorhub.com", "Ravi Traders",
                       "Mehta & Sons", "Kumar Enterprises", "ap@steelmart.in"],
           "subjects": ["Invoice", "Tax Invoice", "Payment Advice", "Remittance", "Credit Note", "Debit Note",
                        "Statement", "Purchase Order", "GRN"],
           "words": ["overdue", "final notice", "reminder", "payment failed", "approval", "invoice"],
           "replies": ["invoice", "payment"], "cols": ["Amount", "Total", "Net Amount", "Value", "Tax"]},
    "bank": {"boxes": ["Accounts", "Billing", "Inbox", "Finance"],
             "senders": ["noreply@hdfcbank.com", "alerts@icici.com", "statements@sbi.co.in", "alerts@axisbank.com"],
             "subjects": ["Bank Statement", "Statement", "Payment Advice", "Remittance", "Debit Alert"],
             "words": ["payment failed", "overdue", "reminder", "final notice"],
             "replies": ["payment"], "cols": ["Amount", "Debit", "Credit", "Balance"]},
    "hr": {"boxes": ["HR", "Payroll", "Inbox", "Recruitment"],
           "senders": ["payroll@company.com", "hr@talentcorp.in", "jobs@naukri.com", "careers@hirewell.in"],
           "subjects": ["Timesheet", "Resume", "Expense Report", "Leave Request", "Payslip", "Claim"],
           "words": ["urgent", "approval", "reminder", "out of office"],
           "replies": ["leave", "meeting", "password"], "cols": ["Hours", "Amount", "Days", "Overtime"]},
    "support": {"boxes": ["Support", "Customer Care", "Claims", "Helpdesk", "Inbox"],
                "senders": ["support@freshdesk.com", "care@shopkart.in", "tickets@zendesk.com", "help@quickcart.in"],
                "subjects": ["Complaint", "Refund Request", "Ticket", "Claim", "Order Issue"],
                "words": ["urgent", "complaint", "refund", "cancel", "escalation"],
                "replies": ["refund", "complaint", "order status", "cancel", "password"],
                "cols": ["Amount", "Refund Amount", "Quantity"]},
    "logistics": {"boxes": ["Orders", "Logistics", "Dispatch", "Inbox"],
                  "senders": ["Sharma Logistics", "Bluedart", "@delhivery.com", "ops@fastfreight.com", "orders@shopkart.in"],
                  "subjects": ["Delivery Note", "Shipping Notice", "Order Confirmation", "GRN", "Purchase Order",
                               "Dispatch Advice"],
                  "words": ["urgent", "cancel", "reminder", "overdue"],
                  "replies": ["order status", "cancel"], "cols": ["Quantity", "Value", "Weight", "Boxes"]},
    "sales": {"boxes": ["Leads", "Sales", "Inbox", "Enquiries"],
              "senders": ["@tatasteel.com", "quotes@supplyone.com", "Mehta & Sons", "Kumar Enterprises",
                          "purchase@buildwell.in"],
              "subjects": ["Quotation", "Price List", "Sales Report", "Enquiry", "Purchase Order"],
              "words": ["urgent", "approval", "reminder", "quotation"],
              "replies": ["quotation", "meeting"], "cols": ["Amount", "Quantity", "Value", "Sales"]},
}
NOTIF = {"boxes": ["Newsletters", "Promotions", "Notifications", "Alerts", "Inbox"],
         "senders": ["news@updates.in", "offers@shopkart.in", "digest@weeklynews.in", "noreply@alerts.in"],
         "subjects": ["Newsletter", "Offer", "Weekly Digest", "Alert", "Notification"],
         "words": [], "replies": [], "cols": []}
DONE_FOLDERS = ["Processed", "Done", "Archive", "Filed", "Handled", "Saved", "Completed", "Logged", "Reviewed"]
ATT = [("pdf", "PDF"), ("xlsx", "Excel"), ("csv", "CSV"), ("docx", "Word"), ("jpg", "JPG"), ("zip", "zip")]
MAILBOX_NAMES = ["my mailbox", "our Outlook mailbox", "the shared mailbox", "our office mailbox", "the mailbox"]


# ---------------------------------------------------------------------------------------------------------- helpers

def pick_dom(rng, extra=None):
    """One business domain; about 1 in 12 records mixes in a sender / subject from another domain."""
    pool = list(DOMAINS.values()) + ([extra] if extra else [])
    d = dict(rng.choice(pool))
    if rng.random() < 0.08:
        o = rng.choice(list(DOMAINS.values()))
        key = rng.choice(["senders", "subjects"])
        d[key] = o[key]
    return d


def connect(b, rng, smtp=False, retry=None):
    """Sign-in steps and the English / Hinglish phrases for any retry. retry: None (draw), 'none', 'step', 'loop'."""
    args = {"imap_host": b.inp("imap_host", "Incoming mail server."),
            "user": b.inp("mail_user", "Mailbox user name."),
            "password": b.inp("mail_password", "Mailbox password.", "Credential")}
    if smtp:
        args["smtp_host"] = b.inp("smtp_host", "Outgoing mail server.")
    con = b.s("ooa.email/connect", "Sign in to the mailbox", args)
    kind = retry or rng.choices(["none", "step", "loop"], [0.65, 0.2, 0.15])[0]
    if kind == "step":
        n, secs = rng.choice([(3, 30), (3, 60), (5, 30), (2, 60), (4, 20)])
        b.retry(con, n, secs * 1000)
        return [con], pick(rng, [f"retry the sign-in {n} times, {secs} seconds apart, if the mail server doesn't answer",
                                 f"if connecting fails, try again up to {n} times with {secs} seconds between tries"]), \
            pick(rng, [f"server jawab na de to sign-in {n} baar retry karo, {secs} seconds ke gap pe",
                       f"login fail ho to {n} baar tak dobara try karo, har baar {secs} seconds ruk ke"])
    if kind == "loop":
        # core/delay is limited to 60 s; a flag set on success, checked after the loop, stops the flow when every
        # attempt failed (instead of going on with no session); no pointless wait after the last attempt
        n, secs = rng.choice([(3, 60), (3, 30), (5, 60), (4, 45), (4, 20)])
        b.local("attempt", "Number")
        b.local("connected", "Boolean")
        init = b.s("core/set", "Not signed in yet", {"variable": "connected", "value": False})
        tr = b.try_([con, b.s("core/set", "Remember the sign-in worked", {"variable": "connected", "value": True}),
                     b.s("core/break", "Signed in, stop retrying", {})],
                    [b.log("Sign-in attempt ${attempt} failed: ${error_message}", "Log the failed attempt", "warning"),
                     b.if_(f"$attempt < {n}", [b.s("core/delay", f"Wait {secs} seconds", {"seconds": secs})],
                           "Wait unless this was the last attempt")], "Try to sign in")
        lp = {"id": "", "action": "core/loop", "description": f"Try up to {n} times",
              "args": {"iterator": "times", "count": n, "start": 1, "index": "attempt"}, "children": [tr]}
        stop = b.if_("not $connected", [b.s("core/throw", "Stop: the mailbox never connected",
                                             {"code": "EMAIL.CONNECT_FAILED",
                                              "message": f"Could not sign in to the mailbox after {n} attempts"})],
                     f"If all {n} attempts failed")
        return [init, lp, stop], pick(rng, [
            f"if the mailbox won't connect, log the failed attempt, wait {secs} seconds and try again, up to {n} attempts, and stop with an error if none of them works",
            f"try to log in up to {n} times, logging each failure and waiting {secs} seconds before the next try; if all {n} fail, stop the flow with an error"]), \
            pick(rng, [f"mailbox connect na ho to failed attempt log karo, {secs} seconds wait karke dobara try karo, max {n} attempts; sab fail ho to error ke saath flow rok do",
                       f"login {n} baar tak try karo, har failure log karo aur agle try se pehle {secs} seconds ruko; {n} ke {n} fail ho to error dekar ruk jao"])
    return [con], "", ""


def disconnect(b):
    return b.s("ooa.email/disconnect", "Sign out of the mailbox", {})


def with_retry(core, rphrase):
    return f"{core}; {rphrase}" if rphrase else core


def mail_filters(rng, dom, box, need_one=True, unread=None, attach=None):
    """email/list args + a description of the mails in words. The request means all the matching mails, so the list
    has no 100-mail cap (max_results 0)."""
    args = {"folder": box, "max_results": 0}
    unread = rng.random() < 0.6 if unread is None else unread
    sender = rng.choice(dom["senders"]) if rng.random() < 0.55 else None
    subj = rng.choice(dom["subjects"]) if (rng.random() < 0.6 or (need_one and not sender)) else None
    attach = rng.random() < 0.4 if attach is None else attach
    if unread:
        args["status"] = "unread"   # unread_only is the legacy tick
    if sender:
        args["from_contains"] = sender
    if subj:
        args["subject_contains"] = subj
    if attach:
        args["has_attachments_only"] = True
    w = ("unread " if unread else "") + "emails"
    if sender:
        w += f" from {sender}"
    if subj:
        w += rng.choice([f" with '{subj}' in the subject", f" whose subject contains {subj}", f" with subject {subj}"])
    if attach:
        w += rng.choice([" that have attachments", " with attachments"])
    w += rng.choice([f" in the {box} folder", f" in {box}"]) if box != "Inbox" else rng.choice([" in the inbox", ""])
    return args, w, {"sender": sender, "subj": subj, "unread": unread, "attach": attach}


def hw(info, box):
    """Short Hinglish description of the mails."""
    x = f"{box} me " + ("unread " if info["unread"] else "") + "mails"
    if info["sender"]:
        x += f" jo {info['sender']} se aaye hain"
    if info["subj"]:
        x += f" (subject me {info['subj']})"
    if info.get("attach"):
        x += " jinme attachment hai"
    return x


# ------------------------------------------------------------------------------------------------- the module guard

def _walk(nodes):
    for s in nodes:
        yield s
        for k in ("children", "else"):
            yield from _walk(s.get(k) or [])
        for c in s.get("catch") or []:
            yield from _walk(c.get("children") or [])


ONE_OF = re.compile(r"One of: (`[^`]*`(?:, `[^`]*`)*)")
TRIGGERS = {
    "retry": r"retry|\btry|tries|attempt|dobara",
    "core/delay": r"wait|seconds|ruk",
    "ooa.email/move": r"\bmove|\binto\b|daal",
    "mark_read": r"\bread\b",
    "flag": r"flag",
    "core/log": r"\blog",
    "ooa.email/save_email_as_eml": r"\beml\b",
    "ooa.email/send": r"\bsend|\bemail\b|\bmail\b|bhej|tell|notify",
    "ooa.email/forward": r"forward",
    "ooa.email/reply": r"reply|answer|get \"",
    "ooa.email/delete": r"delete|remove|clean up|get rid",
    "ooa.email/delete_all": r"delete|remove|clean up|get rid",
}


def problems(b, req, flow):
    """Module-side checks the shared StrictCheck does not make yet."""
    out, low, smtp = [], req.lower(), False
    for s in _walk(flow["steps"]):
        a, args = s["action"], s.get("args") or {}
        if a == "ooa.email/connect" and "smtp_host" in args:
            smtp = True
        if a in ("ooa.email/send", "ooa.email/reply", "ooa.email/forward") and "smtp_host" not in args and not smtp:
            out.append(f"{a} without an outgoing server")
        if a in b.cat:
            for i in b.cat[a]["inputs"]:
                v = args.get(i["name"])
                m = ONE_OF.search(i.get("description", ""))
                if m and isinstance(v, str) and not v.startswith("$"):
                    allowed = re.findall(r"`([^`]*)`", m.group(1))
                    if v not in allowed:
                        out.append(f"{a}.{i['name']}={v} not in {allowed}")
        keys = [a]
        if s.get("retry") or (a == "core/loop" and args.get("iterator") == "times"):
            keys.append("retry")
        if a == "ooa.email/mark":
            keys.append("flag" if args.get("flagged") else "mark_read")
            if args.get("flagged") and args.get("read", True) is True:   # flagging also marks read (catalog default)
                keys.append("mark_read")
        for k in keys:
            if k in TRIGGERS and k != "ooa.email/mark" and not re.search(TRIGGERS[k], low):
                out.append(f"no trigger word for {k}")
    return out


SCHED = re.compile(r"\b(every (morning|day|evening|night|week|weekday|monday|friday|month|hour|quarter)|"
                   r"each (morning|day|week|month)|(run|do) (it|this) (daily|weekly|monthly)|"
                   r"har (subah|din|roz|hafte|mahine)|roz (subah|sham))\b", re.I)


def _lits(nodes, acc):
    """Every literal the flow carries in its args (folders, senders, subjects, columns, words, replies, notes): the
    request must keep them exactly as written, so style() may neither lowercase nor typo them."""
    def grab(v):
        if isinstance(v, str):
            if "$" not in v:
                acc.add(v)
            else:
                acc.update(re.findall(r"'([^'$]+)'", v))
        elif isinstance(v, dict):
            for k, x in v.items():
                acc.add(k)
                grab(x)
        elif isinstance(v, list):
            for x in v:
                grab(x)
    for s in _walk(nodes):
        grab(s.get("args") or {})
    return acc


def sty(core, rng, hing, lits=(), p_hing=0.125):
    """gen_targeted.style with the literals protected (no lowercasing, no typos on them) and no schedule wording
    (these flows build no schedule)."""
    words = sorted({x for x in lits if isinstance(x, str) and len(x.strip()) > 1}, key=len, reverse=True)
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9_])") if words else None
    keep = []

    def rep(m):
        keep.append(m.group(0))
        return f"§{len(keep) - 1}§"
    sub = (lambda t: pat.sub(rep, t)) if pat else (lambda t: t)
    c, hs = sub(core), [sub(h) for h in hing]
    r = None
    for _ in range(12):
        r = style(c, rng, hs, p_hing)
        if not SCHED.search(r):
            break
    else:
        r = c[0].upper() + c[1:] + "."
    return re.sub(r"§(\d+)§", lambda m: keep[int(m.group(1))], r)


def finish(b, rng, core, hing, flow, p_hing=0.125, lits=()):
    hing = hing if isinstance(hing, list) else [hing]
    req = sty(core, rng, hing, _lits(flow["steps"], set(lits)), p_hing)
    if SCHED.search(req):
        return None
    return None if problems(b, req, flow) else (req, flow)


# ---------------------------------------------------------------------------------------------------------- families

REG_COLS = {"from": ["From", "Sender", "From Address", "Sent By"], "subject": ["Subject", "Email Subject", "Title"],
            "date": ["Received", "Date", "Received On", "Date Received"]}


def f_attachments_register(B, rng):
    """For each mail: save its attachments (of the asked type) to a folder, add a row to an Excel / CSV register with
    the named columns, then mark it read or move it."""
    b = B()
    dom = pick_dom(rng)
    box = rng.choice(dom["boxes"])
    largs, mails, info = mail_filters(rng, dom, box, attach=rng.random() < 0.7)
    ext = rng.choice(ATT) if rng.random() < 0.6 else None
    target = rng.choice(FOLDERS)
    reg = rng.choice(["xlsx", "csv"])
    after = rng.choice(["none", "mark", "move", "move"])
    if after == "none" and info["unread"]:   # an unread list with no done-marker registers the same mails every run
        after = rng.choice(["mark", "move"])
    done = rng.choice(DONE_FOLDERS)
    steps, rphrase, hphrase = connect(b, rng)
    logc = rng.random() < 0.4
    lst = b.s("ooa.email/list", "Find the emails", largs, {"table": "emails", **({"count": "email_count"} if logc else {})})
    rec = b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$emails"}, {"records": "mails"})
    steps += [lst, rec]
    rp = b.inp("register_path", "The email register " + ("workbook." if reg == "xlsx" else "CSV file."), ext=reg)
    if reg == "xlsx":
        steps += [b.s("ooa.excel/open", "Open the register", {"path": rp}),
                  b.s("ooa.excel/get_all_cells", "Read the register", {"header": True}, {"table": "register"})]
    sargs = {"id": "$mail.id", "target_folder": b.inp(fsnake(target), f"The {target} folder."), "folder": box}
    if ext:
        sargs["name_pattern"] = f"*.{ext[0]}"
    else:   # no type asked: real attachments only, not signature logos embedded in the body
        sargs["include_inline"] = False
    cf, cs = rng.choice(REG_COLS["from"]), rng.choice(REG_COLS["subject"])
    cols = {cf: "$mail.from", cs: "$mail.subject"}
    names = [cf, cs]
    if rng.random() < 0.5:
        cd = rng.choice(REG_COLS["date"])
        cols[cd] = "$mail.received"
        names.append(cd)
    if rng.random() < 0.5:
        rng.shuffle(names)
        cols = {k: cols[k] for k in names}
    body = [b.s("ooa.email/save_attachments", "Save the " + (f"{ext[1]} " if ext else "") + "attachments", sargs)]
    if reg == "xlsx":
        # write + save the register for every mail BEFORE it is marked / moved: a failure later in the loop must not
        # lose the rows of mails that were already moved out of the list
        body += [b.s("ooa.datatable/add_row", "Add the email to the register", {"table": "$register", "values": cols},
                     {"table": "register"}),
                 b.s("ooa.excel/write_table", "Write the register back", {"table": "$register", "start_cell": "A1",
                                                                         "include_header": True}),
                 b.s("ooa.excel/save", "Save the register", {})]
    else:   # append one row to the CSV file itself: no read-modify-rewrite of the register
        body += [b.s("ooa.datatable/from_records", "Make the register row", {"records": [cols]}, {"table": "row"}),
                 b.s("ooa.csv/write", "Append the row to the register", {"table": "$row", "path": rp, "append": True})]
    if after == "mark":
        body.append(b.s("ooa.email/mark", "Mark the email as read", {"id": "$mail.id", "read": True, "folder": box}))
    elif after == "move":
        body.append(b.s("ooa.email/move", f"Move the email to {done}", {"id": "$mail.id", "folder": box, "to_folder": done,
                                                                         "create_folder": True}))
    steps.append(b.loop("$mails", "mail", body, "For each email", "Dictionary"))
    if reg == "xlsx":
        steps.append(b.s("ooa.excel/close", "Close the register (saved after each email)", {"save": False}))
    if logc:
        steps.append(b.log("Processed ${email_count} emails", "Log how many emails were handled"))
    steps.append(disconnect(b))
    what = (f"{ext[1]} attachments" if ext else "attachments")
    cl = (", ".join(names[:-1]) + " and " + names[-1])
    fields = rng.choice([f"a row with {cl} columns", f"a row filling the {cl} columns", f"its {cl} as a new row"])
    if reg == "xlsx":
        regw = rng.choice(["the Excel register", "our mail register workbook", "the email log spreadsheet"])
        hregw = rng.choice(["Excel register", "mail register workbook"])
    else:
        regw = rng.choice(["the existing CSV register", "our register CSV file", "the mail log CSV"])
        hregw = rng.choice(["register CSV file", "mail log CSV"])
    aft = {"none": "", "mark": rng.choice([", then mark it as read", " and mark it read"]),
           "move": rng.choice([f", then move it to the {done} folder", f" and move the mail into {done}"])}[after]
    addv = "add" if reg == "xlsx" else "append"
    core = pick(rng, [f"for each of the {mails}, save the {what} to {target}, {addv} {fields} to {regw}{aft}",
                      f"go through the {mails}: download the {what} into the {target} folder and {addv} {fields} to {regw}{aft}",
                      f"save the {what} from {mails} into {target}; for every mail append {fields} to {regw}{aft}",
                      f"check {rng.choice(MAILBOX_NAMES)} for {mails}, put their {what} in {target} and {addv} {fields} to {regw} for each{aft}"])
    if logc:
        core += rng.choice(["; log how many were done", ", and log the count at the end"])
    haft = {"none": "", "mark": ", phir mail ko read mark kar do", "move": f", phir mail ko {done} folder me move kar do"}[after]
    hcl = ", ".join(names[:-1]) + " aur " + names[-1]
    hing = f"{hw(info, box)} unke {what} {target} me save karo aur har mail ki ek row {hregw} me " + \
        ("daalo" if reg == "xlsx" else "append karo") + f" ({hcl} columns){haft}" + (", end me count log kar do" if logc else "")
    return finish(b, rng, with_retry(core, rphrase), with_retry(hing, hphrase),
                  b.flow("Save attachments and log emails", steps), lits=[target])


def f_sort_mails(B, rng):
    """Move or flag each mail depending on what its subject (or body) says, with an else."""
    b = B()
    dom = pick_dom(rng)
    box = rng.choice(dom["boxes"])
    largs, mails, info = mail_filters(rng, dom, box, need_one=False)
    largs.pop("subject_contains", None)
    if info["subj"]:
        mails = mails.replace(f" with '{info['subj']}' in the subject", "").replace(f" whose subject contains {info['subj']}", "") \
            .replace(f" with subject {info['subj']}", "")
        info["subj"] = None
    word = rng.choice(dom["words"])
    dst = rng.choice(DONE_FOLDERS + ["Urgent", "Follow Up", "Escalations", "Reminders", "Priority"])
    where = rng.choice(["subject", "subject", "body"])
    steps, rphrase, hphrase = connect(b, rng)
    steps += [b.s("ooa.email/list", "Find the emails", largs, {"table": "emails"}),
              b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$emails"}, {"records": "mails"})]
    body = []
    if where == "body":
        body.append(b.s("ooa.email/get", "Read the email", {"id": "$mail.id", "folder": box, "mark_read": False}, {"email": "email"}))
        txt = "$email.text"
    else:
        txt = "$mail.subject"
    if rng.random() < 0.5:
        cond = f"contains(lower({txt}), '{word}')"
    else:
        cond = {"condition": "ooa.string/contains", "args": {"text": txt, "find": word, "ignore_case": True}}
    then = [b.s("ooa.email/move", f"Move it to {dst}", {"id": "$mail.id", "folder": box, "to_folder": dst, "create_folder": True})]
    if rng.random() < 0.4:
        # email/mark defaults to read=Yes: keep an unread mail unread; otherwise say it is also marked read
        then.insert(0, b.s("ooa.email/mark", "Flag it for follow-up", {"id": "$mail.id", "folder": box, "flagged": True,
                                                                       "read": not info["unread"]}))
        if info["unread"]:
            tw, htw = f"flag it (keep it unread) and move it to {dst}", f"unread rehne do, flag karke {dst} folder me move karo"
        else:
            tw, htw = f"mark it read, flag it and move it to {dst}", f"read mark karke flag karo aur {dst} folder me move karo"
    else:
        tw, htw = f"move it to the {dst} folder", f"{dst} folder me move karo"
    ek = rng.choice(["none", "mark", "log"])
    if ek == "mark":
        else_ = [b.s("ooa.email/mark", "Mark it as read", {"id": "$mail.id", "read": True, "folder": box})]
        ew = rng.choice(["otherwise just mark it as read", "if not, mark it read and leave it"])
        hew = ", baaki ko read mark kar do"
    elif ek == "log":
        else_ = [b.log("Left in place: ${mail.subject}", "Log the mail that stays")]
        ew = rng.choice(["otherwise leave it and log its subject", "else log the subject and leave it where it is"])
        hew = ", baaki ko wahi chhod ke unka subject log kar do"
    else:
        else_, ew, hew = None, "", ""
    body.append(b.if_(cond, then, f"If the {where} mentions {word}", else_))
    steps.append(b.loop("$mails", "mail", body, "For each email", "Dictionary"))
    steps.append(disconnect(b))
    loc = "subject" if where == "subject" else rng.choice(["body", "message text"])
    core = pick(rng, [f"look at each of the {mails}; if the {loc} mentions '{word}', {tw}" + (f", {ew}" if ew else ""),
                      f"for every one of the {mails}, check whether the {loc} contains {word}: if yes {tw}" + (f"; {ew}" if ew else ""),
                      f"go through the {mails} and only when the {loc} says {word}, {tw}" + (f". {ew}" if ew else "")])
    hing = f"{hw(info, box)} check karo; jinke {loc} me '{word}' hai unko {htw}{hew}"
    return finish(b, rng, with_retry(core, rphrase), with_retry(hing, hphrase), b.flow(f"Sort emails that mention {word}", steps))


REPLIES = {"refund": "Your refund request has been received and will be processed within 5 working days.",
           "invoice": "Thank you, we have received your invoice and passed it to accounts.",
           "password": "Please use the self-service portal to reset your password.",
           "quotation": "Thanks for the quotation, our purchase team will get back to you.",
           "complaint": "We are sorry for the trouble; a support agent will call you today.",
           "leave": "Your leave request has been forwarded to your manager.",
           "order status": "Your order is being processed and will ship soon.",
           "cancel": "Your cancellation request is noted; you will get a confirmation shortly.",
           "payment": "We have noted your payment details and will confirm once it is reconciled.",
           "meeting": "Thanks, I will confirm the meeting time shortly."}
OTHER_REPLIES = ["Thank you for your email, we will reply within 24 hours.", "We have received your message.",
                 "Thanks, your mail has been logged and a ticket created."]


def f_conditional_reply(B, rng):
    """Read each mail's text and reply with what fits it; else another reply, a forward or a move."""
    b = B()
    dom = pick_dom(rng)
    box = rng.choice(dom["boxes"])
    # always unread mails, and every mail that gets a reply / forward is then marked read or moved: reply only sets
    # ANSWERED, forward sets no flag, and get peeks, so without a done-marker the next run answers the same mails again
    largs, mails, info = mail_filters(rng, dom, box, need_one=False, unread=True, attach=False)
    word = rng.choice(dom["replies"])
    reply = REPLIES[word]
    mark_it = lambda: b.s("ooa.email/mark", "Mark it as read", {"id": "$mail.id", "read": True, "folder": box})
    steps, rphrase, hphrase = connect(b, rng, smtp=True)
    steps += [b.s("ooa.email/list", "Find the emails", largs, {"table": "emails"}),
              b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$emails"}, {"records": "mails"})]
    get = b.s("ooa.email/get", "Read the email", {"id": "$mail.id", "folder": box, "mark_read": False}, {"email": "email"})
    then = [b.s("ooa.email/reply", "Send the reply", {"id": "$mail.id", "folder": box, "body": reply})]
    ek = rng.choice(["reply", "forward", "move", "none"])
    else_, ew, hew = None, "", ""
    if ek == "reply":
        other = rng.choice(OTHER_REPLIES)
        else_ = [b.s("ooa.email/reply", "Send the general reply", {"id": "$mail.id", "folder": box, "body": other}), mark_it()]
        ew = rng.choice([f"otherwise reply \"{other}\" and mark it read", f"all the others get the reply \"{other}\" and are marked read"])
        hew = f", baaki sabko reply karo \"{other}\" aur read mark kar do"
    elif ek == "forward":
        who, var, d = person(rng)
        else_ = [b.s("ooa.email/forward", f"Forward it to {who}", {"id": "$mail.id", "folder": box, "to": b.inp(var, d)}), mark_it()]
        ew = rng.choice([f"otherwise forward it to {who} and mark it read", f"anything else goes to {who} as a forward and is marked read"])
        hew = f", baaki mails {who} ko forward karke read mark kar do"
    elif ek == "move":
        dst = rng.choice(["Manual Review", "To Check", "Pending", "Others"])
        else_ = [b.s("ooa.email/move", f"Move it to {dst}", {"id": "$mail.id", "folder": box, "to_folder": dst, "create_folder": True})]
        ew = rng.choice([f"otherwise move it to the {dst} folder", f"the rest should be moved to {dst}"])
        hew = f", baaki ko {dst} folder me move kar do"
    done = None
    if rng.random() < 0.35:
        done = rng.choice(DONE_FOLDERS)
        then.append(b.s("ooa.email/move", f"Move it to {done}", {"id": "$mail.id", "folder": box, "to_folder": done,
                                                                  "create_folder": True}))
    else:
        then.append(mark_it())
    if rng.random() < 0.5:
        cond = f"contains(lower($email.text), '{word}')"
    else:
        cond = {"condition": "ooa.string/contains", "args": {"text": "$email.text", "find": word, "ignore_case": True}}
    body = [get, b.if_(cond, then, f"If the email is about {word}", else_)]
    steps.append(b.loop("$mails", "mail", body, "For each email", "Dictionary"))
    steps.append(disconnect(b))
    mv = f" and move it to {done}" if done else rng.choice([" and mark it read", ", then mark it as read"])
    hmv = f" aur phir {done} folder me move karo" if done else " aur phir read mark kar do"
    core = pick(rng, [f"read each of the {mails}; if it mentions {word}, reply with \"{reply}\"{mv}" + (f", {ew}" if ew else ""),
                      f"for every one of the {mails}, open it and check the text for '{word}'. when it's there, reply \"{reply}\"{mv}" + (f"; {ew}" if ew else ""),
                      f"auto-reply to the {mails}: the ones talking about {word} get the reply \"{reply}\"{mv}" + (f", {ew}" if ew else "")])
    hing = f"{hw(info, box)} padho, jisme '{word}' likha ho usko reply karo: \"{reply}\"{hmv}{hew}"
    return finish(b, rng, with_retry(core, rphrase), with_retry(hing, hphrase), b.flow(f"Reply to {word} emails", steps))


def f_summary_if_any(B, rng):
    """List the matching mails (optionally from the last N days); only if there are any, write them to a report file
    (CSV or Excel) and email it as an attachment; else log or send a 'none' mail."""
    b = B()
    dom = pick_dom(rng)
    box = rng.choice(dom["boxes"])
    largs, mails, info = mail_filters(rng, dom, box)
    who, var, d = person(rng)
    steps, rphrase, hphrase = connect(b, rng, smtp=True)
    days = rng.choice([1, 2, 3, 7, 14, 30]) if rng.random() < 0.5 else None
    hdays = ""
    if days:
        steps += [b.s("ooa.datetime/now", "Get the current time", {}, {"value": "now"}),
                  b.s("ooa.datetime/add", f"Go back {days} days", {"value": "$now", "amount": -days, "unit": "days"},
                      {"result": "since_date"})]
        largs["since"] = "$since_date"
        mails += rng.choice([f" from the last {days} days", f" received in the past {days} days"]) if days > 1 else \
            rng.choice([" from the last 1 day", " received in the past 1 day"])
        hdays = f"pichhle {days} din ke "
    steps.append(b.s("ooa.email/list", "Find the emails", largs, {"table": "emails", "count": "email_count"}))
    fmt = rng.choice(["csv", "xlsx", "csvw"])
    if fmt == "csv" and FP.on():        # "a CSV report" names no writer: with OOA_DISJOINT_FORMATS, csv/write
        fmt = "csvw"
    if fmt == "csvw":
        wr = [b.s("ooa.csv/write", "Write the report", {"table": "$emails", "path": b.inp("report_path", "The CSV report to write.", ext="csv")})]
        att, fw, hfw = "$report_path", "a CSV report", "CSV report"
    elif fmt == "csv":
        wr = [b.s("ooa.datatable/write_to_file", "Write the report", {"table": "$emails", "format": "csv",
                                                                      "path": b.inp("report_path", "The CSV report to write.", ext="csv")},
                  {"path": "report_file"})]
        att, fw, hfw = "$report_file", "a CSV report", "CSV report"
    else:
        rp = b.inp("report_path", "The Excel report to create.", ext="xlsx")
        wr = [b.s("ooa.excel/create_workbook", "Create the report workbook", {"path": rp, "overwrite": True}),
              b.s("ooa.excel/write_table", "Write the emails into it", {"table": "$emails", "start_cell": "A1", "include_header": True}),
              b.s("ooa.excel/close", "Save and close the report", {"save": True})]
        att, fw = "$report_path", rng.choice(["an Excel report", "an Excel workbook"])
        hfw = "Excel report"
    subj = rng.choice(["Mail summary", "Email report", "Matching emails", "Email digest"])
    send = b.s("ooa.email/send", f"Email the report to {who}", {"to": b.inp(var, d), "subject": subj,
                                                                "body": "${email_count} emails matched. The list is attached.",
                                                                "attachments": [att]})
    yes = wr + [send]
    ek = rng.choice(["log", "mail", "none"])
    if ek == "log":
        no = [b.log("No matching emails, nothing sent", "Log that there was nothing")]
        ew = rng.choice(["otherwise just log that there were none", "if there are none, write that to the log"])
        hew = ", warna log me likh do ki koi mail nahi mila"
    elif ek == "mail":
        no = [b.s("ooa.email/send", f"Tell {who} there were none", {"to": "$" + var, "subject": subj, "body": "No matching emails this time."})]
        ew = rng.choice([f"otherwise tell {who} there were none", f"if nothing matched, send {who} a short 'no emails' note"])
        hew = f", warna {who} ko mail karke bata do ki koi mail nahi aaya"
    else:
        no, ew, hew = None, "", ""
    ck = rng.choice(["expr", "compare", "empty"])
    if ck == "empty" and no is None:
        ck = "expr"
    if ck == "expr":
        node = b.if_("$email_count > 0", yes, "If any emails matched", no)
    elif ck == "compare":
        node = b.if_({"condition": "ooa.number/compare", "args": {"value": "$email_count", "operator": "greater", "other": 0}},
                     yes, "If any emails matched", no)
    else:
        node = b.if_({"condition": "ooa.datatable/is_empty", "args": {"table": "$emails"}}, no, "If nothing matched", yes)
    steps.append(node)
    steps.append(disconnect(b))
    core = pick(rng, [f"find the {mails}; only if there is at least one, save the list of them as {fw} and email it to {who} as an attachment" + (f", {ew}" if ew else ""),
                      f"check for {mails} and if the count is more than 0 write them to {fw} and send that file to {who}" + (f"; {ew}" if ew else ""),
                      f"make {fw} of the {mails} and mail it to {who}, but only when there are any" + (f". {ew}" if ew else "")])
    hing = f"{hdays}{hw(info, box)} ki list {hfw} me banao aur agar ek bhi mail hai tabhi {who} ko attachment ke saath bhejo{hew}"
    return finish(b, rng, with_retry(core, rphrase), with_retry(hing, hphrase), b.flow("Email summary report", steps))


def f_attachments_read(B, rng):
    """Save one type of attachment from each mail, then read each saved file with the reader for its type."""
    b = B()
    dom = pick_dom(rng)
    box = rng.choice(dom["boxes"])
    ext = rng.choice(["xlsx", "csv", "pdf"])
    summed = ext != "pdf" and rng.random() < 0.5
    alert = summed and rng.random() < 0.5
    # an alert flow works on unread mails and marks each one read after its files: a rerun must not alert again
    largs, mails, info = mail_filters(rng, dom, box, attach=True, unread=True if alert else None)
    target = rng.choice(FOLDERS)
    steps, rphrase, hphrase = connect(b, rng, smtp=alert)
    steps += [b.s("ooa.email/list", "Find the emails", largs, {"table": "emails"}),
              b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$emails"}, {"records": "mails"})]
    save = b.s("ooa.email/save_attachments", f"Save the {ext} attachments",
               {"id": "$mail.id", "target_folder": b.inp(fsnake(target), f"The {target} folder."), "folder": box,
                "name_pattern": f"*.{ext}"}, {"files": "saved_files"})
    if ext in ("xlsx", "csv"):
        outs = {"table": "table"} if alert else {"table": "table", "row_count": "row_count"} if summed else {"row_count": "row_count"}
        if ext == "xlsx":
            read = [b.s("ooa.excel/open", "Open the workbook", {"path": "$file", "read_only": True}),
                    b.s("ooa.excel/get_all_cells", "Read the sheet", {"header": True}, outs),
                    b.s("ooa.excel/close", "Close the workbook", {"save": False})]
            ftw = rng.choice(["Excel", "xlsx"])
        else:
            read = [b.s("ooa.csv/read", "Read the CSV", {"path": "$file"}, outs)]
            ftw = "CSV"
        col = rng.choice(dom["cols"] or ["Amount"])
        lim = rng.choice([1000, 5000, 10000, 50000, 100000, 40, 200])
        if summed:
            tail = [b.s("ooa.datatable/sum_column", f"Add up {col}", {"table": "$table", "column": col}, {"total": "total"})]
            if alert:
                who, var, d = person(rng)
                tail.append(b.if_(f"$total > {lim}", [b.s("ooa.email/send", f"Alert {who}", {"to": b.inp(var, d), "subject": f"Large {col} total in an attachment",
                                                                                               "body": "${mail.from} sent ${file} with a total of ${total}."})],
                                  f"If the total is over {lim}"))
                tw = f"add up the {col} column, and if the total is over {lim} email {who}"
                htw = f"{col} column ka total nikalo, aur total {lim} se zyada ho to {who} ko mail karo"
            else:
                tail.append(b.log("${file} from ${mail.from}: ${row_count} rows, " + col + " total ${total}", "Log the totals"))
                tw = f"log its row count and the total of the {col} column"
                htw = f"rows ki ginti aur {col} column ka total log karo"
        else:
            tail = [b.log("${file} from ${mail.from} has ${row_count} rows", "Log the row count")]
            tw = "log how many rows it has"
            htw = "kitni rows hain wo log karo"
        inner = read + tail
    else:
        word = rng.choice(["overdue", "final notice", "credit note", "cancelled", "urgent", "past due"])
        dst = rng.choice(["Follow Up", "Review", "To Check", word.title()])
        then = [b.s("ooa.email/move", f"Move the email to {dst}", {"id": "$mail.id", "folder": box, "to_folder": dst, "create_folder": True})]
        logit = rng.random() < 0.4
        if logit:
            then.append(b.log("${file} mentions " + word + ", mail moved", "Log it"))
        if info["unread"]:
            then.insert(0, b.s("core/set", "Remember the mail was moved", {"variable": "moved", "value": True}))
        then.append(b.s("core/break", "The mail is moved, stop checking its files", {}))
        inner = [b.s("ooa.pdf/extract_text", "Read the PDF text", {"path": "$file"}, {"text": "text"}),
                 b.if_(f"contains(lower($text), '{word}')", then, f"If the PDF mentions {word}")]
        ftw = "PDF"
        tw = f"read its text, and if it says {word} move that email to the {dst} folder" + (" and log it" if logit else "")
        htw = f"text padho, aur agar usme '{word}' likha hai to mail ko {dst} folder me move karo" + (" aur log kar do" if logit else "")
    body = [save, b.loop("$saved_files", "file", inner, "For each saved file", "String")]
    # an unread list marks each mail read after its files: a rerun must not save (and alert on) the same files again
    if info["unread"] and ext == "pdf":
        b.local("moved", "Boolean")
        body.insert(0, b.s("core/set", "Not moved yet", {"variable": "moved", "value": False}))
        body.append(b.if_("not $moved", [b.s("ooa.email/mark", "Mark the email as read", {"id": "$mail.id", "read": True, "folder": box})],
                          "If the mail is still here"))
        tw += rng.choice(["; mark the emails that stay read", ", and mark every email that was not moved as read"])
        htw += ", aur jo mail move nahi hua usko read mark kar do"
    elif info["unread"]:
        body.append(b.s("ooa.email/mark", "Mark the email as read", {"id": "$mail.id", "read": True, "folder": box}))
        tw += rng.choice(["; mark each email read once its files are done", ", and after its files mark the email read"])
        htw += ", aur files ke baad mail ko read mark kar do"
    steps.append(b.loop("$mails", "mail", body, "For each email", "Dictionary"))
    steps.append(disconnect(b))
    core = pick(rng, [f"for each of the {mails}, save only the {ftw} attachments to {target}; then for every saved file {tw}",
                      f"download the {ftw} files attached to the {mails} into {target} and, file by file, {tw}",
                      f"go through the {mails}, save their {ftw} attachments in the {target} folder, open each one and {tw}"])
    hing = f"{hw(info, box)} ke {ftw} attachments {target} me save karo, phir har file ke liye: {htw}"
    return finish(b, rng, with_retry(core, rphrase), with_retry(hing, hphrase), b.flow(f"Read {ftw} attachments", steps))


def f_digest(B, rng):
    """Count the matching mails; if there are any, send a digest of their subjects (body built from the list)."""
    b = B()
    dom = pick_dom(rng)
    box = rng.choice(dom["boxes"])
    largs, mails, info = mail_filters(rng, dom, box, need_one=False, unread=rng.random() < 0.75)
    who, var, d = person(rng)
    steps, rphrase, hphrase = connect(b, rng, smtp=True, retry=rng.choice([None, "step", "loop"]))
    steps.append(b.s("ooa.email/list", "Find the emails", largs, {"table": "emails", "count": "email_count"}))
    lim = rng.choice([0, 0, 0, 5, 10, 20])
    col = rng.choice(["subject", "from"])
    lw = "subject lines" if col == "subject" else "senders (from)"
    yes = [b.s("ooa.datatable/column_to_list", f"Take the {col} column", {"table": "$emails", "column": col}, {"list": "items"}),
           b.s("ooa.string/join", "Put them one per line", {"items": "$items", "separator": "\n"}, {"result": "listing"}),
           b.s("ooa.email/send", f"Send the digest to {who}", {"to": b.inp(var, d), "subject": "Email digest: ${email_count} emails",
                                                               "body": "${listing}"})]
    no = [b.log("Only ${email_count} emails, no digest sent", "Log that no digest was needed")] if rng.random() < 0.6 else None
    node = b.if_(f"$email_count > {lim}", yes, f"If more than {lim} emails", no)
    steps.append(node)
    steps.append(disconnect(b))
    cond = rng.choice(["if there are any", "when there's at least one", "if the count is above 0"]) if lim == 0 else \
        rng.choice([f"if there are more than {lim}", f"when the count is over {lim}"])
    ew = (", otherwise log the count" if no else "")
    core = pick(rng, [f"count the {mails}; only {cond}, email {who} a digest listing their {lw}{ew}",
                      f"check {rng.choice(MAILBOX_NAMES)} for {mails} and, {cond}, send {who} one mail with all the {lw}{ew}",
                      f"send {who} a list of the {lw} of the {mails}, but only {cond}{ew}"])
    hing = f"{hw(info, box)} gino, {('agar ' + str(lim) + ' se zyada hain') if lim else 'agar koi hai'} to {who} ko unke {lw} ki list mail karo" + \
        (", warna count log kar do" if no else "")
    return finish(b, rng, with_retry(core, rphrase), with_retry(hing, hphrase), b.flow("Email digest", steps))


def f_cleanup_old(B, rng):
    """Delete (optionally after saving a copy) the mails older than N days that match a sender / subject."""
    b = B()
    dom = pick_dom(rng, NOTIF) if rng.random() < 0.7 else dict(NOTIF)
    box = rng.choice(dom["boxes"])
    largs, mails, info = mail_filters(rng, dom, box, unread=False, attach=False)
    days = rng.choice([30, 60, 90, 180, 365, 14])
    steps, rphrase, hphrase = connect(b, rng)
    steps += [b.s("ooa.datetime/now", "Get the current time", {}, {"value": "now"}),
              b.s("ooa.datetime/add", f"Go back {days} days", {"value": "$now", "amount": -days, "unit": "days"}, {"result": "cutoff"})]
    largs["before"] = "$cutoff"
    backup = rng.random() < 0.4
    verb = rng.choice(["delete", "remove", "clean up", "get rid of"])
    if not backup and rng.random() < 0.35:
        steps.append(b.s("ooa.email/delete_all", "Delete the old emails", {k: v for k, v in largs.items()
                                                                          if k in ("folder", "from_contains", "subject_contains", "before")},
                         {"count": "deleted"}))
        steps.append(b.log("Deleted ${deleted} emails older than " + str(days) + " days", "Log how many were deleted"))
        tail, htail = "and log how many were deleted", "aur kitne delete hue wo log kar do"
    else:
        steps.append(b.s("ooa.email/list", "Find the old emails", largs, {"table": "emails", "count": "old_count"}))
        steps.append(b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$emails"}, {"records": "mails"}))
        body = []
        if backup:
            bf = rng.choice(["Mail Backup", "Archive", "Old Mails", "Backups"])
            body.append(b.s("ooa.email/save_email_as_eml", "Save a copy as .eml", {"id": "$mail.id", "folder": box,
                                                                                   "local_path": "${" + fsnake(bf) + "}\\",
                                                                                   "overwrite": False}))
            b.inp(fsnake(bf), f"The {bf} folder.")
        body.append(b.s("ooa.email/delete", "Delete the email", {"id": "$mail.id", "folder": box}))
        none_log = rng.random() < 0.6
        steps.append(b.if_("$old_count > 0", [b.loop("$mails", "mail", body, "For each old email", "Dictionary"),
                                              b.log("Deleted ${old_count} old emails", "Log the count")],
                           "If any old emails were found",
                           [b.log("No emails older than " + str(days) + " days", "Log that there was nothing")] if none_log else None))
        keepw = rng.choice([", never overwriting an earlier copy", ", keeping every copy with no overwriting", ""])
        tail = (f"save each one as an .eml file in the {bf} folder first{keepw}, then " if backup else "") + "log the count" + \
            (", or log that there were none" if none_log else "")
        htail = (f"delete se pehle har mail ko {bf} folder me .eml file bana ke save karo (purani copy overwrite mat karna), "
                 if backup else "") + \
            "aur count log kar do" + (" (koi na mile to wo bhi log karo)" if none_log else "")
    steps.append(disconnect(b))
    core = pick(rng, [f"{verb} the {mails} that are older than {days} days, {tail}",
                      f"in {rng.choice(MAILBOX_NAMES)}, {verb} {mails} received more than {days} days ago; {tail}",
                      f"housekeeping: {verb} {mails} older than {days} days; {tail}"])
    hing = f"{hw(info, box)} jo {days} din se purane hain unko delete kar do, {htail}"
    return finish(b, rng, with_retry(core, rphrase), with_retry(hing, hphrase), b.flow(f"Delete emails older than {days} days", steps))


def f_forward_skip(B, rng):
    """Forward each matching mail to a person, skipping the ones whose subject has a word, then move it."""
    b = B()
    dom = pick_dom(rng)
    box = rng.choice(dom["boxes"])
    largs, mails, info = mail_filters(rng, dom, box)
    who, var, d = person(rng)
    skip = rng.choice(["out of office", "automatic reply", "undeliverable", "newsletter", "test", "fyi"]) if rng.random() < 0.6 else None
    # forward sets no flag at all: every forwarded mail is moved, or (when the list is of unread mails) marked read,
    # so the next run does not forward it again
    done = rng.choice(DONE_FOLDERS + ["Forwarded"]) if (rng.random() < 0.6 or not info["unread"]) else ""
    steps, rphrase, hphrase = connect(b, rng, smtp=True)
    steps += [b.s("ooa.email/list", "Find the emails", largs, {"table": "emails"}),
              b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$emails"}, {"records": "mails"})]
    body = []
    if skip:
        body.append(b.if_(f"contains(lower($mail.subject), '{skip}')", [b.s("core/continue", "Skip it", {})], f"If the subject says {skip}"))
    note = rng.choice(["Please handle.", "FYI, forwarded automatically.", "For your action.", None])
    fargs = {"id": "$mail.id", "folder": box, "to": b.inp(var, d)}
    if note:
        fargs["note"] = note
    body.append(b.s("ooa.email/forward", f"Forward it to {who}", fargs))
    if done:
        body.append(b.s("ooa.email/move", f"Move it to {done}", {"id": "$mail.id", "folder": box, "to_folder": done, "create_folder": True}))
    else:
        body.append(b.s("ooa.email/mark", "Mark it as read", {"id": "$mail.id", "read": True, "folder": box}))
    steps.append(b.loop("$mails", "mail", body, "For each email", "Dictionary"))
    steps.append(disconnect(b))
    sk = (f", skipping any whose subject has '{skip}'" if skip else "")
    nt = (f" with the note \"{note}\"" if note else "")
    af = f", then move it to {done}" if done else ", then mark it read"
    core = pick(rng, [f"forward each of the {mails} to {who}{nt}{sk}{af}",
                      f"pass every one of the {mails} on to {who} as a forward{nt}{af}{sk}",
                      f"for the {mails}: forward them one by one to {who}{nt}{sk}{af}"])
    hnt = (f" (note: \"{note}\")" if note else "")
    hsk = (f", jinke subject me '{skip}' hai unko chhod do" if skip else "")
    haf = (f", forward ke baad mail ko {done} folder me move kar do" if done else
           ", forward ke baad mail ko read mark kar do")
    hing = f"{hw(info, box)} sab {who} ko forward kar do{hnt}{hsk}{haf}"
    return finish(b, rng, with_retry(core, rphrase), with_retry(hing, hphrase), b.flow(f"Forward emails to {who}", steps))


REG_SHEETS = ["Register", "Mail Log", "Attachments", "Received"]


def f_sender_attachments_mark(B, rng):
    """Unread mails from one sender (both filters from the request): save each mail's attachments to a folder, mark the
    mail read, optionally append its sender / subject to an Excel register. About 1 in 4 requests in Hinglish."""
    b = B()
    dom = pick_dom(rng)
    box = rng.choice(dom["boxes"])
    sender = rng.choice(dom["senders"])
    subj = rng.choice(dom["subjects"]) if rng.random() < 0.3 else None
    attach = rng.random() < 0.5
    largs = {"folder": box, "status": "unread", "from_contains": sender, "max_results": 0}
    if subj:
        largs["subject_contains"] = subj
    if attach:
        largs["has_attachments_only"] = True
    ext = rng.choice(ATT) if rng.random() < 0.4 else None
    target = rng.choice(FOLDERS)
    reg = rng.random() < 0.45
    logc = rng.random() < 0.35
    steps, rphrase, hphrase = connect(b, rng)
    steps += [b.s("ooa.email/list", "Find the unread emails from " + sender, largs,
                  {"table": "emails", **({"count": "email_count"} if logc else {})}),
              b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$emails"}, {"records": "mails"})]
    sheet = rng.choice(REG_SHEETS) if reg and rng.random() < 0.5 else None
    if reg:
        rp = b.inp("register_path", "The Excel register workbook.", ext="xlsx")
        steps += [b.s("ooa.excel/open", "Open the register", {"path": rp, **({"sheet": sheet} if sheet else {})}),
                  b.s("ooa.excel/get_all_cells", "Read the register", {"header": True, **({"sheet": sheet} if sheet else {})},
                      {"table": "register"})]
        cf, cs = rng.choice(REG_COLS["from"]), rng.choice(REG_COLS["subject"])
        names = [cf, cs] if rng.random() < 0.7 else [cs, cf]
        cols = {n: ("$mail.from" if n == cf else "$mail.subject") for n in names}
    sargs = {"id": "$mail.id", "target_folder": b.inp(fsnake(target), f"The {target} folder."), "folder": box}
    if ext:
        sargs["name_pattern"] = f"*.{ext[0]}"
    else:   # no type asked: real attachments only, not signature logos embedded in the body
        sargs["include_inline"] = False
    body = [b.s("ooa.email/save_attachments", "Save the " + (f"{ext[1]} " if ext else "") + "attachments", sargs)]
    if reg:
        # saved per mail, before the mail is marked read: a later failure must not lose rows of mails already marked
        body += [b.s("ooa.datatable/add_row", "Add the sender and subject to the register",
                     {"table": "$register", "values": cols}, {"table": "register"}),
                 b.s("ooa.excel/write_table", "Write the register back",
                     {"table": "$register", "start_cell": "A1", "include_header": True, **({"sheet": sheet} if sheet else {})}),
                 b.s("ooa.excel/save", "Save the register", {})]
    body.append(b.s("ooa.email/mark", "Mark the email as read", {"id": "$mail.id", "read": True, "folder": box}))
    steps.append(b.loop("$mails", "mail", body, "For each email", "Dictionary"))
    if reg:
        steps.append(b.s("ooa.excel/close", "Close the register (saved after each email)", {"save": False}))
    if logc:
        steps.append(b.log("Saved attachments from ${email_count} emails from " + sender, "Log how many emails were handled"))
    steps.append(disconnect(b))

    # words
    what = f"{ext[1]} attachments" if ext else "attachments"
    hwhat = f"{ext[1]} attachments" if ext else "attachments"
    loc = rng.choice([f" in the {box} folder", f" in {box}"]) if box != "Inbox" else rng.choice([" in the inbox", ""])
    sub = rng.choice([f" with '{subj}' in the subject", f" whose subject has {subj}"]) if subj else ""
    att = rng.choice([" that have attachments", " with attachments"]) if attach else ""
    mails = f"unread emails from {sender}{sub}{att}{loc}"
    if reg:
        cl = f"{names[0]} and {names[1]}"
        shw = f" (sheet {sheet})" if sheet else ""
        regw = rng.choice([f"add the {cl} as a new row to the Excel register{shw}",
                           f"append a row with {cl} to our mail register workbook{shw}",
                           f"log its {cl} in the Excel register{shw}"])
    marks = rng.choice(["mark it as read", "mark the mail read", "set it to read"])
    tail = rng.choice(["; log how many were done", ", and at the end log the count"]) if logc else ""
    if reg:
        core = pick(rng, [f"for each of the {mails}, save the {what} to the {target} folder, {regw}, then {marks}{tail}",
                          f"go through my {mails}: download the {what} into {target}, {regw} and {marks}{tail}",
                          f"take the {mails}, put their {what} in {target}, {regw} for each one and {marks}{tail}"])
    else:
        core = pick(rng, [f"for each of the {mails}, save the {what} to the {target} folder and then {marks}{tail}",
                          f"go through my {mails}: download the {what} into {target} and {marks} once done{tail}",
                          f"save the {what} of every one of the {mails} into {target}, and after saving {marks}{tail}",
                          f"check {rng.choice(MAILBOX_NAMES)} for {mails}; for each, save the {what} in {target} and {marks}{tail}"])
    hloc = f"{box} me " if box != "Inbox" else rng.choice(["inbox me ", ""])
    hsub = f" (subject me {subj})" if subj else ""
    hatt = " jinme attachment hai" if attach else ""
    hm = f"{hloc}{sender} se aaye unread mails{hsub}{hatt}"
    hreg = ""
    if reg:
        hcl = f"{names[0]} aur {names[1]}"
        hreg = rng.choice([f", Excel register{(' ke ' + sheet + ' sheet') if sheet else ''} me {hcl} ki nayi row daalo",
                           f", har mail ka {hcl} Excel register{(' (sheet ' + sheet + ')') if sheet else ''} me add karo"])
    hmark = rng.choice([", phir mail ko read mark kar do", " aur uske baad mail ko read mark karo"])
    htail = ", end me count log kar do" if logc else ""
    hing = [f"{hm} ke {hwhat} {target} folder me save karo{hreg}{hmark}{htail}",
            f"har {hm.replace('mails', 'mail')} ke liye: {hwhat} {target} me save karo{hreg}{hmark}{htail}",
            f"{sender} ke saare unread mails{hsub}{hatt} {('(' + box + ' folder) ') if box != 'Inbox' else ''}check karo, "
            f"{hwhat} {target} me daalo{hreg}{hmark}{htail}"]
    return finish(b, rng, with_retry(core, rphrase), [with_retry(h, hphrase) for h in hing],
                  b.flow(f"Save attachments from {sender}", steps), p_hing=0.25, lits=[target, sender])


FAMILIES = {
    "email_sender_attachments_mark": (f_sender_attachments_mark, 1.2),
    "attachments_register": (f_attachments_register, 1.5),
    "sort_mails": (f_sort_mails, 1.0),
    "conditional_reply": (f_conditional_reply, 1.2),
    "summary_if_any": (f_summary_if_any, 1.2),
    "attachments_read": (f_attachments_read, 1.1),
    "digest": (f_digest, 0.8),
    "cleanup_old": (f_cleanup_old, 0.8),
    "forward_skip": (f_forward_skip, 0.8),
}
