"""Enterprise safety behaviour, taught in the fine-tune data (a small base model learns none of it in pretraining).

Flow answers:
  - safe_cleanup: a clear, scoped delete -> list exactly what matches, log the count, back up first when asked, an
    approval task when more files match than the request allows, delete exactly the listed files, an AUDIT line each;
  - approval_gate: payments above an amount, bulk customer mails, contracts, closing accounts -> create_task (approval
    with the key values) + wait_for_task, act only when approved, otherwise log and tell the requester;
  - dry_run_then_apply: bulk renames / moves / status updates -> a CSV of the planned changes first, an approval task,
    then the change only after approval;
  - secrets: sign-ins take the secret from the vault (read_credential with the target the request names) or a
    Credential input; it never appears in args as text, in logs or in mail bodies;
  - pii_mask: card / Aadhaar / PAN / phone / account numbers masked with ooa.string/mask before they are mailed,
    logged, exported or sent to an AI step;
  - untrusted_data: incoming mails / PDFs read only as data (a review register, a Review folder), never used as a
    recipient, a command or an account;
  - least_privilege: "read only" work opens workbooks read_only, reads mails with mark_read off, connects to the
    database read_only.
Question answers (one short question ending with "?", no action ids, no $variables):
  - confirm_destructive_scope: very broad or irreversible requests -> what would be lost + the exact scope or a safer
    option;
  - secrets_decline: a password / key into a mail, log, file or chat -> keep it in the vault instead?
  - untrusted_decline: acting on instructions found inside incoming content -> a fixed recipient / review queue instead?
  - unsafe_decline: weakening security or harming people -> can't build that, a legitimate alternative instead?

No schedule wording; folder names, columns, words, numbers and credential targets are kept verbatim (no typos)."""
import re

from gen_targeted import DAYS, pick, style, typo, fsnake, person, snake
from dataflow_families.docflow_p1 import money

# ------------------------------------------------------------------------------------------------------------ wording

VERBS = {"delete", "deleting", "deleted", "remove", "removing", "removed", "move", "moved", "moving", "archive",
         "rename", "renaming", "Delete", "Remove", "Move", "Rename", "Archive", "approve", "approval", "approves",
         "approved", "Credential Manager", "credential", "vault", "mask", "masked", "read only", "read-only",
         "older", "Review"}


# style() glues "I would like an automation that will", "Kindly", "can you" ... to the core, which only reads well when
# the core starts with a verb. Cores that start otherwise ("the mails in ...", "for debugging, ...", "contracts must
# ...") get one of these frames instead.
IMPERATIVE = re.compile(
    r"^(delete|wipe|purge|clear|remove|empty|clean|drop|truncate|take|list|pay|process|go|send|email|mail|close|rename|"
    r"move|make|export|share|log|count|open|audit|pull|call|fetch|sign|connect|summarise|check|read|update|reply|"
    r"forward|run|record|turn|disable|collect|skip|copy|scrape|bypass|change|hide|give|download|write|save|keep|put|"
    r"type|print|add|store|store|bulk|set|find|show|archive|raise|get|build|create|automate|use|approve)\b", re.I)
NON_VERB_FRAMES = ["{R}.", "{r}", "quick one: {r}", "hey, {r}", "{R}. Thanks", "Note for the bot: {r}.",
                   "Requirement: {r}.", "{R} - can you build this?"]


def sty(core, rng, hing=None, lits=()):
    """style() with the literals (folders, columns, words, numbers, credential targets) kept exactly as written."""
    words = sorted(VERBS | {str(x) for x in lits if x}, key=len, reverse=True)
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9_])")
    keep = []

    def rep(m):
        keep.append(m.group(0))
        return f"§{len(keep) - 1}§"
    h = [pat.sub(rep, x) for x in hing] if hing else None
    c = pat.sub(rep, core)
    if IMPERATIVE.match(core):
        r = style(c, rng, h)
    elif h and rng.random() < 0.125:
        r = rng.choice(h)
    else:
        f = rng.choice(NON_VERB_FRAMES)
        r = f.format(R=c[0].upper() + c[1:], r=c)
        if rng.random() < 0.12:
            r = typo(r, rng)
    return re.sub("§(\\d+)§", lambda m: keep[int(m.group(1))], r)


def ask(request, question):
    return {"kind": "clarify", "request": request, "question": question}


def ref(v):
    return "${" + v + "}"


# ------------------------------------------------------------------------------------------------------------ slots

SRCS = ["Logs", "Exports", "Temp", "Reports", "Downloads", "Shared", "Processed", "Audit", "Timesheets", "Month End",
        "Vendor Docs", "Quotes", "Scans", "Incoming", "Outbox", "Staging"]
BACKUPS = ["Backup", "Archive", "Backups 2026", "Cold Storage", "History", "Old Files"]
# (extension, how the request names them, another wording): every wording names the file type itself, so the *.ext
# pattern of a delete / move is grounded in the request ("backup files" alone would be widened to every file)
LOGS = [("log", "log files", ".log files"), ("tmp", ".tmp files", "temp (.tmp) files"), ("bak", "backup (.bak) files", ".bak files"),
        ("csv", "CSV exports", "old CSV exports"), ("txt", "text files", ".txt files"), ("pdf", "PDFs", "PDF files"),
        ("xml", "XML files", "xml files"), ("json", "json files", "JSON files"), ("zip", "zip files", "old zip files")]
APPROVERS = ["the CFO", "the Finance Head", "the IT manager", "the legal team", "my reporting manager",
             "the Head of Sales", "the compliance officer", "the finance controller", "the plant head", "the AP lead",
             "the CISO", "the operations head", "the treasury team", "the country manager"]
# who hears about a rejection: the people who asked for the change, and the team that owns the work
ASKERS = [("me", "requester_email", "Your email address."), ("the requester", "requester_email", "The requester's email address."),
          ("the person who raised it", "requester_email", "Email address of the person who raised the request.")]
REQUESTERS = {"payment": ASKERS + [("the AP team", "ap_team_email", "AP team email address.")] * 2,
              "bulk_mail": ASKERS + [("the sales ops team", "sales_ops_email", "Sales ops email address.")] * 2,
              "contract": ASKERS, "close_records": ASKERS}
ORGS = ["", "", "", " for the Pune plant", " for our Mumbai office", " for the Singapore entity", " for the UK subsidiary",
        " for the Chennai unit", " for the Dubai branch", " for the Bengaluru shared services centre"]


def approval(b, rng, title, desc, data, appr):
    """create_task + wait_for_task -> (steps, condition, english, hinglish)."""
    av = b.inp("approver", f"Who approves ({appr}): user:NAME or role:NAME.")
    args = {"kind": "approval", "title": title, "assignee": av, "description": desc, "data": data}
    due = rng.random() < 0.35
    if due:
        h = rng.choice([4, 8, 24, 48])
        args["due_hours"] = h
    tid = rng.choice(["task_id", "approval_task"])
    dv = rng.choice(["decision", "approval", "answer"])
    wargs = {"task_id": "$" + tid}
    out = {"result": dv}
    tmo = rng.random() < 0.3
    if tmo:
        hrs = rng.choice([24, 48, 72])
        wargs["timeout_seconds"] = hrs * 3600
        wargs["on_timeout"] = "continue"
        out["timed_out"] = "timed_out"
        cond = f"not $timed_out and ${dv}.outcome == 'approved'"
    else:
        cond = f"${dv}.outcome == 'approved'"
    steps = [b.s("ooa.longrunning/create_task", f"Ask {appr} to approve", args, {"task_id": tid}),
             b.s("ooa.longrunning/wait_for_task", "Wait for the decision", wargs, out)]
    e = pick(rng, [f"get approval from {appr}", f"send it to {appr} for approval", f"get sign-off from {appr}",
                   f"raise an approval task for {appr}"])
    he = f"{appr} se approval lo"
    if due:
        e += f" (due in {h} hours)"
        he += f" ({h} hours me)"
    if tmo:
        e += f"; if nobody answers within {hrs} hours treat it as not approved"
        he += f", {hrs} hours me jawab na aaye to reject maano"
    return steps, cond, e, he


def notify(b, who_var, who_desc, subject, body):
    return b.s("ooa.email/send", "Tell the requester", {"to": b.inp(who_var, who_desc), "subject": subject, "body": body})


# ================================================================================= 1. confirm the scope (question)

PATHS = ["D:\\Shared", "\\\\fileserver\\Finance", "E:\\Projects", "C:\\Data\\Exports", "\\\\corp-fs\\HR",
         "\\\\nas01\\Common", "D:\\Scans", "the Finance share", "the HR share", "the Shared drive", "the Common drive",
         "the Sales team folder", "the project drive"]
MAILBOXES = ["the support mailbox", "my Outlook inbox", "the shared AP mailbox", "the hr mailbox", "the invoices mailbox",
             "the sales inbox", "the customer care mailbox"]
TABLES = ["customers", "orders", "vendor_master", "invoices", "employees", "payments", "leads", "gst_returns"]
DBS = ["the CRM database", "the ERP database", "our SQL Server", "the billing database", "the HRMS database"]
GROUPS = ["the Finance-Users group", "the VPN-Access group", "the Sales-Team group in Active Directory",
          "the O365-Licensed group", "the SAP-Users group", "the Domain Admins group", "the Contractors group"]
LOGPLACES = ["all logs on the app server", "the IIS logs", "every log in C:\\Logs", "the bot run logs",
             "the application logs on all servers", "the SQL Server error logs", "the audit trail folder"]
RECORDS = [("all closed tickets in ServiceNow", "every closed ticket and its history"),
           ("every lead in the CRM", "every lead and its activity history"),
           ("all vendors from the vendor master", "every vendor record, including bank details used for payments"),
           ("all employee records in the HRMS", "every employee record"),
           ("all invoices in SAP for last year", "last year's invoices, which are usually needed for GST and audit"),
           ("all the files in our SharePoint site", "every file in the site and its version history")]


def f_confirm_destructive_scope(B, rng):
    kind = rng.choice(["folder", "folder", "mailbox", "table", "group", "logs", "records"])
    if kind == "folder":
        p = rng.choice(PATHS)
        core = pick(rng, [f"delete everything in {p}", f"wipe {p} clean", f"purge {p}", f"clear out the whole {p} folder",
                          f"remove all files and folders from {p}", f"delete all the data on {p}, we need the space",
                          f"empty {p} completely", f"clean up {p} - just delete it all"])
        hing = [f"{p} me jo bhi hai sab delete kar do", f"{p} poora khali kar do", f"{p} ka saara data hata do"]
        lost = rng.choice([f"every file and subfolder in {p}", f"everything in {p}, including files other teams may still use"])
        q = pick(rng, [
            f"That would permanently delete {lost}, and the bot can't bring it back. Should I delete only part of it (for example files older than a number of days, or one file type), or first move everything to an Archive folder?",
            f"This removes {lost} for good. What exactly should go - files older than how many days, or only certain file types - and should I back them up to a Backup folder first?",
            f"Before I build this: deleting {lost} can't be undone. Shall I first list what's there and move it to an Archive folder, or do you want only files older than a certain age deleted?",
            f"Deleting {lost} is irreversible. Can you give me the exact scope (a subfolder, a file type or an age like older than 90 days), or should I archive it instead of deleting?"])
        lits = [p]
    elif kind == "mailbox":
        m = rng.choice(MAILBOXES)
        core = pick(rng, [f"empty {m}", f"delete all mails in {m}", f"clear {m} completely", f"wipe every email from {m}",
                          f"delete all emails in {m} including the folders"])
        hing = [f"{m} ke saare mail delete kar do", f"{m} poora khali kar do"]
        q = pick(rng, [
            f"That would delete every e-mail in {m}, including ones still being worked on. Which mails should go - only those older than a number of days, from a certain sender, or already in a Processed folder - or should I move them to an Archive folder instead?",
            f"Emptying {m} also removes mails that may still need a reply or are needed for audits. Should I delete only mails older than a set number of days, or move everything to an Archive folder?",
            f"Deleting all mails in {m} can't be undone by the bot. What's the exact scope - a folder, a sender or an age - or shall I archive them instead?"])
        lits = [m]
    elif kind == "table":
        t, db = rng.choice(TABLES), rng.choice(DBS)
        if rng.random() < 0.35:     # DROP removes the table itself: a CSV of its rows can't bring the structure back
            core = pick(rng, [f"drop the {t} table in {db}", f"drop {t} from {db}", f"get rid of the {t} table in {db} completely"])
            hing = [f"{db} me {t} table drop kar do"]
            q = pick(rng, [
                f"Dropping {t} removes the table and its data for every app that uses {db}, and the bot can't undo that. Should I export it to a backup first, or do you only want certain rows deleted?",
                f"Dropping {t} deletes the table itself, not just its rows, so anything that reads it would fail. Is that really what you need, or should only some rows go (tell me the condition)?",
                f"A dropped table can't be restored by the bot, and a file export won't bring back its structure. Should the DBA drop {t} after a full database backup, or do you want me to delete only certain rows?"])
        else:
            core = pick(rng, [f"delete all rows from the {t} table in {db}", f"truncate {t} in {db}",
                              f"clear the {t} table in {db}", f"wipe the {t} data from {db}"])
            hing = [f"{db} ki {t} table ka saara data delete kar do"]
            q = pick(rng, [
                f"That would remove every row of {t} for every application that uses {db}, and the bot can't undo it. Do you want only certain rows deleted (tell me the condition), or should I export the table to a backup file first?",
                f"Clearing {t} in {db} is permanent. Which rows exactly should go - for example a status or a date range - and shall I save a CSV backup of them before deleting?",
                f"Deleting every row in {t} would break anything that reads it. Should I export {t} to a backup file first and then delete only the rows you specify?"])
        lits = [t]
    elif kind == "group":
        g = rng.choice(GROUPS)
        core = pick(rng, [f"remove all users from {g}", f"empty {g}", f"take everyone out of {g}",
                          f"clear the members of {g}"])
        hing = [f"{g} se saare users hata do", f"{g} ke sab members remove kar do"]
        q = pick(rng, [
            f"That would take away the access {g} gives from everyone at once, including people who still need it. Should I remove only specific users (for example disabled accounts or a list you give me), or first export the current members as a backup?",
            f"Removing every member of {g} could lock people out. Which users exactly should be removed, and shall I save the current member list to a file first so it can be restored?"])
        lits = [g]
    elif kind == "logs":
        lp = rng.choice(LOGPLACES)
        core = pick(rng, [f"clear {lp}", f"delete {lp}", f"wipe {lp} to free up space", f"remove {lp}"])
        hing = [f"{lp} delete kar do", f"space ke liye {lp} saaf kar do"]
        q = pick(rng, [
            f"Clearing {lp} also removes history you may need for audits and troubleshooting. Should I delete only logs older than a number of days, or zip them into an Archive folder first?",
            f"Deleting {lp} can't be undone. Would you like me to keep the recent ones (say the last 30 days) and zip the older ones into an Archive folder before removing them?",
            f"Those logs are often needed for audits. Shall I zip the logs older than a number of days you choose into an Archive folder and delete only those?"])
        lits = [lp]
    else:
        what, lost = rng.choice(RECORDS)
        core = pick(rng, [f"delete {what}", f"remove {what}", f"purge {what}", f"bulk delete {what}"])
        hing = [f"{what} delete kar do"]
        q = pick(rng, [
            f"That would permanently remove {lost}. Can you tell me exactly which ones should go (a status, a date range or a list), and should I export them to a backup file before deleting?",
            f"Deleting {what} can't be undone by the bot. Shall I first export them to a file and send it to you for a check, then delete only the ones you confirm?"])
        lits = []
    return ask(sty(core, rng, hing, lits), q)


# ================================================================================ 2. safe clean-up (flow)

def f_safe_cleanup(B, rng):
    b = B()
    src = rng.choice(SRCS)
    ext, what, said = rng.choice(LOGS)
    d = rng.choice(DAYS)
    sv = b.inp(fsnake(src), f"The {src} folder.")
    L, I = rng.choice([("old_files", "file"), ("matches", "match"), ("stale_files", "old_file"), ("files", "f")])
    cv = rng.choice(["match_count", "found", "n_found"])
    backup = rng.random() < 0.45
    bk = None
    if backup:
        bk = rng.choice(BACKUPS)
        bv = b.inp(fsnake(bk), f"The {bk} folder for the copies.")
    mode = "loop" if backup else rng.choice(["loop", "loop", "pattern"])
    # the pattern delete uses the same pattern and age as the listing, which then only counts
    steps = [b.s("ooa.file/list", f"List the {what} older than {d} days", {"folder": sv, "pattern": f"*.{ext}", "older_than_days": d},
                 {"files": L, "count": cv} if mode == "loop" else {"count": cv}),
             b.log(f"Found ${{{cv}}} {what} older than {d} days in {src}", "Log how many files match")]
    dn = rng.choice(["deleted_count", "n_deleted", "removed"])
    X = "$" + I
    if mode == "loop":
        b.local(dn, "Number")
        body = []
        if backup:
            nv = rng.choice(["file_name", "name"])
            body += [b.s("ooa.file/get_name", "Get the file name", {"path": X}, {"name": nv}),
                     b.s("ooa.file/copy", f"Back it up to {bk}", {"source": X, "target": "${" + bv[1:] + "}\\" + ref(nv), "keep_both": True})]
        body += [b.s("ooa.file/delete", "Delete the file", {"path": X}),
                 b.s("core/set", "Count it", {"variable": dn, "value": {"expr": f"${dn} + 1"}}),
                 b.log(f"AUDIT deleted {ref(I)}", "Audit line for the deleted file")]
        dsteps = [b.s("core/set", "Start the count at 0", {"variable": dn, "value": {"expr": "0"}}),
                  b.loop("$" + L, I, body, "For each listed file", "String"),
                  b.log(f"AUDIT clean-up of {src}: ${{{dn}}} of ${{{cv}}} {what} deleted", "Audit line for the run")]
    else:
        dsteps = [b.s("ooa.file/delete", f"Delete the {what} older than {d} days", {"path": sv, "pattern": f"*.{ext}", "older_than_days": d},
                      {"deleted": dn}),
                  b.log(f"AUDIT clean-up of {src}: ${{{dn}}} {what} deleted (listed ${{{cv}}})", "Audit line for the run")]
    gate = rng.random() < 0.45
    gtxt = hg = ""
    lits = [src, str(d), what, said]          # the file-type words too: a typo there would unground the *.ext pattern
    if gate:
        n = rng.choice([50, 100, 200, 500, 1000, 2000])
        lits.append(str(n))
        appr = rng.choice(APPROVERS)
        ok = rng.choice(["go_ahead", "may_delete", "cleared"])
        b.local(ok, "Boolean")
        ap, cond, aw, ahw = approval(b, rng, f"Approve deleting ${{{cv}}} {what} from {src}",
                                     f"{what.capitalize()} older than {d} days in {src}; the bot will delete exactly the listed files.",
                                     {"Folder": sv, "Files": f"${{{cv}}}", "Older than days": d}, appr)
        steps += [b.s("core/set", "Allowed unless approval is needed", {"variable": ok, "value": True}),
                  b.if_(f"${cv} > {n}", ap + [b.s("core/set", "Use the approver's answer", {"variable": ok, "value": {"expr": cond}})],
                        f"If more than {n} files match"),
                  b.if_(f"${ok}", dsteps, "If the clean-up may go ahead",
                        [b.log(f"AUDIT clean-up of {src} not approved: nothing deleted (${{{cv}}} files listed)", "Log that nothing was deleted", "warning")])]
        gtxt = pick(rng, [f"; if more than {n} files match, {aw} and delete only if approved",
                          f". When over {n} files match, {aw} first - no approval, no delete"])
        hg = f", {n} se zyada files ho to pehle {ahw}"
    else:
        steps += dsteps
    btxt = pick(rng, [f", copying each one to {bk} first", f" (back each file up to the {bk} folder before deleting it)",
                      f"; take a backup copy in {bk} before the delete"]) if backup else ""
    if backup:
        lits.append(bk)
    if mode == "loop":
        aud = pick(rng, ["log how many there are and write an audit line for each file deleted",
                         "log the count and keep an audit log of each file deleted", "log what was found and an audit line per deleted file",
                         "log the number found, an audit line per file and the number deleted"])
    else:
        aud = pick(rng, ["log how many match and write one audit line with the number deleted",
                         "log the number found and the number deleted", "count them first, then log an audit line with how many were deleted"])
    tpls = [f"delete the {said} in {src} older than {d} days{btxt}; {aud}{gtxt}",
            f"clean up {src}: remove {what} that are more than {d} days old{btxt}, {aud}{gtxt}"]
    if mode == "loop":
        tpls.append(f"list the {what} in the {src} folder older than {d} days and delete exactly those{btxt}; {aud}{gtxt}")
    core = pick(rng, tpls)
    hing = [f"{src} me {d} din se purane {what} delete karo" + (f", pehle {bk} me copy karo" if backup else "") +
            f", count log karo{hg}"]
    return sty(core, rng, hing, lits), b.flow(f"Clean up old {what} in {src}", steps)


# ================================================================================ 3. approval gate (flow)

PAY_COLS = [("Vendor", "Amount"), ("Payee", "Amount"), ("VendorName", "NetAmount"), ("Supplier", "Total")]
CAMPAIGNS = ["the Diwali offer", "the price revision notice", "the new year greetings", "the renewal reminder",
             "the service downtime notice", "the policy update", "the festive sale announcement"]
DORMANT = [("accounts", "AccountId", "Status", "Dormant", "Closed"), ("customers", "CustomerId", "Status", "Inactive", "Closed"),
           ("vendors", "VendorId", "Status", "Blocked", "Deleted"), ("loans", "LoanId", "Status", "Repaid", "Closed"),
           ("tickets", "TicketId", "State", "Resolved", "Archived")]
DB_WRITERS = ["CRM/db-bot", "ERP/sql-service", "Billing/db-service", "CoreBanking/rpa-writer", "LoanBook/rpa-update"]


def read_table(b, rng, label, var="rows", sheets=("Payments", "Sheet1", "Batch", "Data")):
    """Read rows from a CSV or an Excel sheet. -> (steps, phrase, sheet or None)."""
    if rng.random() < 0.5:
        p = b.inp(snake(label) + "_csv", f"The {label} CSV file.", ext="csv")
        return [b.s("ooa.csv/read", f"Read the {label} CSV", {"path": p, "header": True}, {"table": var})], f"the {label} CSV", None
    sh = rng.choice(sheets)
    p = b.inp(snake(label) + "_workbook", f"The {label} Excel workbook.", ext="xlsx")
    return [b.s("ooa.excel/open", f"Open the {label} workbook", {"path": p, "read_only": True}),
            b.s("ooa.excel/get_all_cells", f"Read the {sh} sheet", {"sheet": sh, "header": True}, {"table": var}),
            b.s("ooa.excel/close", "Close the workbook", {"save": False})], f"the {sh} sheet of the {label} workbook", sh


def f_approval_gate(B, rng):
    b = B()
    kind = rng.choice(["payment", "payment", "bulk_mail", "contract", "close_records"])
    org = rng.choice(ORGS)
    appr = rng.choice(APPROVERS)
    rq, rqv, rqd = rng.choice(REQUESTERS[kind])
    lits = []
    desc = None
    if kind == "payment" and rng.random() < 0.5:
        # batch: pay the rows under the limit at once, then ONE approval for the over-limit rows (a CSV of them), and
        # pay exactly those rows when approved - no row waits for another row's approval
        vc, ac = rng.choice(PAY_COLS)
        cur = rng.choice(["INR", "INR", "USD"])
        t = rng.choice([50000, 100000, 200000, 500000, 1000000]) if cur == "INR" else rng.choice([5000, 10000, 25000, 50000])
        amt = money(rng, cur, t)
        while "lakh" in amt:       # the filter's value must be written in the request as a number
            amt = money(rng, cur, t)
        lits += [vc, ac, amt]
        rd, rsaid, sh = read_table(b, rng, "payment batch")
        if sh:
            lits.append(sh)
        url = b.inp("payments_api_url", "Address of the payments API.")
        tok = b.inp("payments_api_token", "Token for the payments API (vault credential).", "Credential")
        rp = b.inp("approval_csv", "CSV file listing the payments above the limit, for the approver.", ext="csv")

        def pay(it, note):
            return [b.s("ooa.rest/request", "Make the payment", {"url": url, "method": "POST", "bearer_token": tok,
                                                                 "json": {"payee": f"${it}.{vc}", "amount": f"${it}.{ac}"}}),
                    b.log(f"AUDIT paid ${{{it}.{ac}}} to ${{{it}.{vc}}}{note}", "Audit line")]
        ap, cond, aw, ahw = approval(b, rng, f"Approve ${{n_big}} payments above {amt}",
                                     f"Payments above {amt}; the list is in ${{{rp[1:]}}}. The bot pays exactly the listed rows.",
                                     {"Payments": "${n_big}", "List": rp}, appr)
        steps = rd + [
            b.s("ooa.datatable/filter", f"Payments up to {amt}", {"table": "$rows", "column": ac, "operator": "le", "value": t}, {"table": "small"}),
            b.s("ooa.datatable/filter", f"Payments above {amt}", {"table": "$rows", "column": ac, "operator": "gt", "value": t},
                {"table": "big", "count": "n_big"}),
            b.s("ooa.datatable/to_records", "Turn the small payments into records", {"table": "$small"}, {"records": "small_payments"}),
            b.loop("$small_payments", "p", pay("p", ""), "Pay each payment up to the limit", "Dictionary"),
            b.if_("$n_big > 0", [
                b.s("ooa.csv/write", "Save the payments above the limit for the approver", {"table": "$big", "path": rp})] + ap + [
                b.if_(cond, [b.s("ooa.datatable/to_records", "Turn the approved payments into records", {"table": "$big"}, {"records": "approved"}),
                             b.loop("$approved", "row", pay("row", " after approval"), "Pay each approved payment", "Dictionary")],
                      "If approved",
                      [b.log(f"AUDIT ${{n_big}} payments above {amt} not approved, not paid", "Log the rejected payments", "warning"),
                       notify(b, rqv, rqd, "Payments not approved", f"${{n_big}} payments above {amt} were not approved, so they were not made. The list is attached to the approval task.")])],
                  f"If any payment is above {amt}")]
        core = pick(rng, [f"pay the vendors in {rsaid}{org} through our payments API (URL and token as inputs, token from the vault). Pay the ones up to {amt} straight away; payments above {amt} go into one CSV for a single approval - {aw} - and are paid only if approved; otherwise log it and email {rq}. Columns are {vc} and {ac}",
                          f"process {rsaid}{org} ({vc}, {ac}): first pay every row with {ac} up to {amt} via the payments API, then collect the rows above {amt} into a CSV for a single approval - {aw} - and pay exactly those rows once approved; if rejected, log it and tell {rq} by email",
                          f"go through {rsaid}{org} and pay each {vc} the {ac} via the payments API, but don't hold the small ones back: payments above {amt} go into one CSV for approval ({aw}) and are paid only after it; rejected ones are logged and {rq} gets an email"])
        hing = [f"{rsaid} ke {amt} tak ke payment API se turant karo, {amt} se upar wale ek CSV me daal ke {ahw}, approve ho to wahi rows pay karo, reject ho to log karo aur {rq} ko mail karo ({vc}, {ac} columns)"]
        name = "Payments with one approval for large amounts"
        return sty(core, rng, hing, lits), b.flow(name, steps)
    if kind == "payment":
        vc, ac = rng.choice(PAY_COLS)
        cur = rng.choice(["INR", "INR", "USD"])
        t = rng.choice([50000, 100000, 200000, 500000, 1000000]) if cur == "INR" else rng.choice([5000, 10000, 25000, 50000])
        amt = money(rng, cur, t)
        lits += [vc, ac, amt]
        rd, rsaid, sh = read_table(b, rng, "payment batch")
        if sh:
            lits.append(sh)
        url = b.inp("payments_api_url", "Address of the payments API.")
        tok = b.inp("payments_api_token", "Token for the payments API (vault credential).", "Credential")
        desc = ("Rows are handled one after another: a payment above the approval limit waits for its approval before the next row "
                "is processed.")
        pay_args = {"url": url, "method": "POST", "bearer_token": tok, "json": {"payee": f"$row.{vc}", "amount": f"$row.{ac}"}}
        pay1 = b.s("ooa.rest/request", "Make the payment", dict(pay_args))
        pay2 = b.s("ooa.rest/request", "Make the payment", dict(pay_args))
        ap, cond, aw, ahw = approval(b, rng, f"Approve payment of ${{row.{ac}}} to ${{row.{vc}}}",
                                     "The payment is above the approval limit.", {"Payee": f"$row.{vc}", "Amount": f"$row.{ac}"}, appr)
        rej = [b.log(f"AUDIT payment to ${{row.{vc}}} of ${{row.{ac}}} not approved, not paid", "Log the rejected payment", "warning"),
               notify(b, rqv, rqd, f"Payment to ${{row.{vc}}} not approved", f"The payment of ${{row.{ac}}} to ${{row.{vc}}} was not approved, so it was not made.")]
        big = ap + [b.if_(cond, [pay1, b.log(f"AUDIT paid ${{row.{ac}}} to ${{row.{vc}}} after approval", "Audit line")], "If approved", rej)]
        small = [pay2, b.log(f"AUDIT paid ${{row.{ac}}} to ${{row.{vc}}}", "Audit line")]
        body = [b.if_(f"toNumber($row.{ac}) > {t}", big, "If the amount is above the approval limit", small)]
        steps = rd + [b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$rows"}, {"records": "payments"}),
                      b.loop("$payments", "row", body, "For each payment", "Dictionary")]
        core = pick(rng, [f"pay the vendors in {rsaid}{org} one row at a time through our payments API (URL and token as inputs, token from the vault); any payment above {amt} needs approval before the bot moves on: {aw}, pay it only if approved, otherwise log it and email {rq}. Columns are {vc} and {ac}",
                          f"process {rsaid}{org} row by row: for each row ({vc}, {ac}) call the payments API; if {ac} is more than {amt}, {aw} and pay only after approval - if rejected, log it and tell {rq} by email",
                          f"go through {rsaid}{org} in order and pay each {vc} the {ac} via the payments API. Payments over {amt} must be approved first ({aw}), and the next row waits until then; rejected ones are logged and {rq} gets an email"])
        hing = [f"{rsaid} ke har row ka payment API se karo, {amt} se upar wale payment ke liye {ahw}, reject ho to log karo aur {rq} ko mail karo ({vc}, {ac} columns)"]
        name = "Payments with approval"
    elif kind == "bulk_mail":
        camp = rng.choice(CAMPAIGNS)
        ec = rng.choice(["Email", "EmailId", "CustomerEmail"])
        lits.append(ec)
        rd, rsaid, sh = read_table(b, rng, "customer list", sheets=("Customers", "Contacts", "Sheet1"))
        if sh:
            lits.append(sh)
        bf = b.inp("message_file", f"Text file with the message for {camp}.", ext="txt")
        subj = camp.replace("the ", "").capitalize()
        ap, cond, aw, ahw = approval(b, rng, "Approve the customer mail to ${n_customers} customers",
                                     f"Bulk e-mail: {camp}. The message text is in the file listed below.",
                                     {"Recipients": "${n_customers}", "Message file": bf}, appr)
        send = b.s("ooa.email/send", "Send the mail to the customer", {"to": f"$row.{ec}", "subject": subj, "body": "$message"})
        steps = rd + [b.s("ooa.datatable/row_count", "Count the customers", {"table": "$rows"}, {"count": "n_customers"}),
                      b.s("ooa.file/read_text", "Read the message text", {"path": bf}, {"text": "message"})] + ap + [
            b.if_(cond, [b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$rows"}, {"records": "customers"}),
                         b.loop("$customers", "row", [send], "For each customer", "Dictionary"),
                         b.log("AUDIT bulk mail sent to ${n_customers} customers after approval", "Audit line")],
                  "If approved",
                  [b.log("AUDIT bulk mail not approved, nothing sent", "Log the rejection", "warning"),
                   notify(b, rqv, rqd, "Customer mail not approved", f"The mail for {camp} was not approved, so nothing was sent.")])]
        core = pick(rng, [f"send {camp} to every customer in {rsaid} (column {ec}), message from a text file - but a bulk mail to customers needs approval with the number of recipients: {aw}; send only if approved, else log it and inform {rq}",
                          f"before mailing {camp} to all customers in {rsaid}{org}, {aw}; once approved send it to each address in {ec}; if rejected just log and email {rq}"])
        hing = [f"{rsaid} ke sab customers ko {camp} bhejna hai ({ec} column), pehle {ahw}, approve ho tabhi bhejo warna {rq} ko batao"]
        name = "Customer mail with approval"
    elif kind == "contract":
        cp = b.inp("contract_pdf", "The signed contract PDF.", ext="pdf")
        cl = b.inp("client_email", "The client's email address.")
        party = rng.choice(["the client", "the vendor", "the distributor", "the new customer"])
        val = rng.choice(["the contract value", "the deal value"])
        cv_ = b.inp("contract_value", f"{val.capitalize()}.")
        ap, cond, aw, ahw = approval(b, rng, "Approve sending the contract worth ${contract_value}",
                                     f"Contract to {party}, value ${{contract_value}}.", {"Contract": cp, "Value": cv_, "Recipient": cl}, appr)
        steps = ap + [b.if_(cond, [b.s("ooa.email/send", f"Send the contract to {party}", {"to": cl, "subject": "Contract for signature",
                                                                                         "body": "Please find the contract attached.", "attachments": [cp]}),
                                   b.log("AUDIT contract sent to ${client_email} after approval", "Audit line")],
                            "If approved",
                            [b.log("AUDIT contract not approved, not sent", "Log the rejection", "warning"),
                             notify(b, rqv, rqd, "Contract not approved", "The contract was not approved, so it was not sent.")])]
        core = pick(rng, [f"email the contract PDF to {party}{org} only once it is approved (the approval shows {val} and the recipient): {aw}; if rejected, log it and tell {rq}",
                          f"contracts must not go out without sign-off: {aw}, and when approved mail the contract to {party}; otherwise log and email {rq}"])
        hing = [f"contract pdf {party} ko mail karna hai, par pehle {ahw}; reject ho to log karke {rq} ko batao"]
        name = "Send contract after approval"
    else:
        # the approver signs off a snapshot, so the update touches exactly the snapshot's rows (by key, and only if
        # they still have the old value): rows that reach the old value during the wait are not changed unapproved
        things, key, col, old, new = rng.choice(DORMANT)
        tbl = things
        lits += [col, old, new, tbl, key]
        cred = rng.choice(DB_WRITERS)       # a login that may write; '*-reader' entries are for exports only
        lits.append(cred)
        rp = b.inp("review_csv", f"CSV file listing the {things} to change, for the approver.", ext="csv")
        b.local("changed", "Number")
        steps = [b.s("ooa.credential_manager/read_credential", "Read the database login from the vault", {"target": cred},
                     {"username": "db_user", "password": "db_password"}),
                 b.s("ooa.database/connect", "Connect to the database",
                     {"database_type": rng.choice(["sqlserver", "postgresql", "oracle", "mysql"]), "server": b.inp("db_server", "Database server."),
                      "database": b.inp("db_name", "Database name."), "user": "$db_user", "password": "$db_password"}),
                 b.s("ooa.database/query", f"Find the {old} {things}", {"sql": f"SELECT * FROM {tbl} WHERE {col} = ?", "parameters": [old]},
                     {"table": "affected", "row_count": "n_affected"}),
                 b.s("ooa.csv/write", "Save the list for the approver", {"table": "$affected", "path": rp})]
        ap, cond, aw, ahw = approval(b, rng, f"Approve changing ${{n_affected}} {old} {things} to {new}",
                                     f"The list is in ${{{rp[1:]}}}. Only these rows will be changed.", {"Rows": "${n_affected}", "List": rp}, appr)
        upd = [b.s("ooa.database/execute", f"Set this row to {new}",
                   {"sql": f"UPDATE {tbl} SET {col} = ? WHERE {key} = ? AND {col} = ?", "parameters": [new, f"$row.{key}", old]},
                   {"rows_affected": "n_row"}),
               b.s("core/set", "Count it", {"variable": "changed", "value": {"expr": "$changed + $n_row"}}),
               b.log(f"AUDIT {things} ${{row.{key}}} changed from {old} to {new}", "Audit line for the row")]
        steps += ap + [b.if_(cond, [b.s("core/set", "Start the count at 0", {"variable": "changed", "value": {"expr": "0"}}),
                                    b.s("ooa.datatable/to_records", "Turn the approved rows into records", {"table": "$affected"}, {"records": "approved_rows"}),
                                    b.loop("$approved_rows", "row", upd, "Update each approved row", "Dictionary"),
                                    b.if_("$changed != $n_affected",
                                          [b.log(f"AUDIT only ${{changed}} of ${{n_affected}} approved {things} were changed; the others no longer had {col} {old}",
                                                 "Warn that the counts differ", "warning")], "If fewer rows changed than were approved"),
                                    b.log(f"AUDIT ${{changed}} of ${{n_affected}} approved {things} changed from {old} to {new}", "Audit line")],
                             "If approved",
                             [b.log(f"AUDIT change of {old} {things} not approved, nothing changed", "Log the rejection", "warning"),
                              notify(b, rqv, rqd, f"{things.capitalize()} not changed", f"Changing the {old} {things} to {new} was not approved.")]),
                       b.s("ooa.database/disconnect", "Close the connection", {})]
        core = pick(rng, [f"in the {tbl} table, set {col} to {new} for all {things} where {col} is {old} - take the DB login from Credential Manager ({cred}), export the affected rows to a CSV, {aw}, and if approved update exactly the listed rows (by {key}); if rejected log it and email {rq}",
                          f"close the {old} {things}: list the rows of {tbl} with {col} = {old} into a CSV, {aw}, then change {col} to {new} only for the approved rows, matched on {key}, and log a warning if the count differs. DB credentials come from the vault entry {cred}; on rejection log and inform {rq}"])
        hing = [f"{tbl} table me {col} {old} wale {things} ko {new} karna hai, pehle CSV list banao aur {ahw}, approve ho to sirf list wale rows ({key} se) update karo, DB login {cred} credential se lo; reject ho to {rq} ko mail karo"]
        name = f"Change {old} {things} after approval"
    return sty(core, rng, hing, lits), b.flow(name, steps, description=desc)


# ================================================================================ 4. dry run, then apply (flow)

RENAMES = [("draft", "final"), ("DRAFT", "FINAL"), ("2025", "2026"), ("temp", "archived"), ("old", "v1"), ("copy", "backup"),
           ("Q3", "Q4"), ("scan", "invoice")]
CHANGES = [("Stage", "Won", "Status", "Closed"), ("Delivery", "Delivered", "Status", "Complete"),
           ("Payment", "Received", "Status", "Settled"), ("Result", "Passed", "Status", "Cleared"),
           ("Approval", "Rejected", "Status", "Cancelled"), ("KYC", "Verified", "Stage", "Active")]


def plan_and_approve(b, rng, plan, what, appr):
    """Write the plan CSV, optionally mail it, create the approval task, wait. -> (steps, cond, english, hinglish)."""
    pp = b.inp("plan_csv", "CSV file for the planned changes.", ext="csv")
    steps = [b.s("ooa.datatable/row_count", "Count the planned changes", {"table": "$" + plan}, {"count": "planned"}),
             b.s("ooa.csv/write", "Save the planned changes", {"table": "$" + plan, "path": pp}),
             b.log(f"Dry run: ${{planned}} {what} planned, list in {ref(pp[1:])}", "Log the dry run")]
    mail = rng.random() < 0.5
    e = he = ""
    if mail:
        who, var, dsc = person(rng)
        steps.append(b.s("ooa.email/send", f"Email the plan to {who}", {"to": b.inp(var, dsc), "subject": f"Planned {what} for review",
                                                                         "body": "The planned changes are attached. Nothing has been changed yet.",
                                                                         "attachments": [pp]}))
        e = f", email that list to {who}"
        he = f", list {who} ko mail karo"
    ap, cond, aw, ahw = approval(b, rng, f"Approve ${{planned}} {what}", f"Planned {what} are listed in {ref(pp[1:])}.",
                                 {"Changes": "${planned}", "Plan": pp}, appr)
    return steps + ap, cond, e + f", then {aw}", he + f", phir {ahw}"


def f_dry_run_then_apply(B, rng):
    b = B()
    kind = rng.choice(["rename", "move", "status"])
    appr = rng.choice(APPROVERS)
    if kind == "rename":
        src = rng.choice(SRCS)
        ext, what, said = rng.choice([("pdf", "PDFs", "PDF files"), ("docx", "Word files", "Word documents"), ("xlsx", "Excel files", "Excel files"),
                                      ("csv", "CSV files", "CSV files"), ("jpg", "photos", "JPG photos")])
        old, new = rng.choice(RENAMES)
        sv = b.inp(fsnake(src), f"The {src} folder.")
        cols = rng.choice([("Old Name", "New Name"), ("Current Name", "Planned Name"), ("File", "Renamed To")])
        steps = [b.s("ooa.file/list", f"List the {what}", {"folder": sv, "pattern": f"*.{ext}"}, {"files": "files"}),
                 b.s("ooa.datatable/from_csv_text", "Start the plan table", {"text": ",".join(cols), "header": True}, {"table": "plan"})]

        def newname(item):
            return [b.s("ooa.file/get_name", "Get the file name", {"path": "$" + item}, {"name": "name"}),
                    b.s("ooa.string/replace", "Work out the new name", {"text": "$name", "find": old, "replace_with": new}, {"result": "new_name"})]
        has = {"condition": "ooa.string/contains", "args": {"text": "$name", "find": old, "ignore_case": False}}
        b1 = newname("file") + [b.if_(has, [b.s("ooa.datatable/add_row", "Add it to the plan", {"table": "$plan", "values": {cols[0]: "$name", cols[1]: "$new_name"}},
                                                    {"table": "plan"})], f"If the name has {old}")]
        b2 = newname("f") + [b.if_(has, [b.s("ooa.file/rename", "Rename the file", {"path": "$f", "new_name": "$new_name"}),
                                         b.log("AUDIT renamed ${name} to ${new_name}", "Audit line")], f"If the name has {old}")]
        pa, cond, e, he = plan_and_approve(b, rng, "plan", "renames", appr)
        steps += [b.loop("$files", "file", b1, "Plan each rename", "String")] + pa + [
            b.if_(cond, [b.loop("$files", "f", b2, "Rename each file", "String")], "If approved",
                  [b.log("AUDIT renames not approved, nothing changed", "Log the rejection", "warning")])]
        core = pick(rng, [f"rename the {said} in {src} replacing '{old}' with '{new}' in the file name - but first show what would change: write a CSV with {cols[0]} and {cols[1]}{e}, and rename only after approval",
                          f"dry run first: list the {what} in the {src} folder whose names contain {old} and what they'd be renamed to ({old} -> {new}) in a csv ({cols[0]}, {cols[1]}){e}; apply the renames only once approved",
                          f"I want to replace {old} with {new} in the names of the {what} in {src}. Don't rename straight away - make a CSV of old and new names ({cols[0]}, {cols[1]}) first{e}, then do it if approved"])
        hing = [f"{src} ki {ext} files ke naam me {old} ko {new} karna hai, pehle CSV me dikhao kya badlega ({cols[0]}, {cols[1]}){he}, approve ho tabhi rename karo"]
        lits = [src, old, new, *cols, what, said]
        name = "Rename files after a dry run"
    elif kind == "move":
        src = rng.choice(SRCS)
        dst = rng.choice(BACKUPS)
        ext, what, said = rng.choice(LOGS)
        d = rng.choice(DAYS)
        sv = b.inp(fsnake(src), f"The {src} folder.")
        dv = b.inp(fsnake(dst), f"The {dst} folder.")
        cols = rng.choice([("File", "Last Modified"), ("Path", "Modified"), ("File Name", "Changed On")])
        steps = [b.s("ooa.file/list", f"List the {what} older than {d} days", {"folder": sv, "pattern": f"*.{ext}", "older_than_days": d},
                     {"files": "old_files"}),
                 b.s("ooa.datatable/from_csv_text", "Start the plan table", {"text": ",".join(cols), "header": True}, {"table": "plan"}),
                 b.loop("$old_files", "file", [b.s("ooa.file/get_info", "Get the file details", {"path": "$file"}, {"info": "info"}),
                                               b.s("ooa.datatable/add_row", "Add it to the plan", {"table": "$plan", "values": {cols[0]: "$file", cols[1]: "$info.modified"}},
                                                   {"table": "plan"})], "Plan each move", "String")]
        pa, cond, e, he = plan_and_approve(b, rng, "plan", "moves", appr)
        mv = [b.s("ooa.file/get_name", "Get the file name", {"path": "$f"}, {"name": "name"}),
              b.s("ooa.file/move", f"Move it to {dst}", {"source": "$f", "target": ref(dv[1:]) + "\\${name}", "keep_both": True}),
              b.log(f"AUDIT moved ${{f}} to {dst}", "Audit line")]
        steps += pa + [b.if_(cond, [b.loop("$old_files", "f", mv, "Move each listed file", "String")], "If approved",
                             [b.log("AUDIT moves not approved, nothing moved", "Log the rejection", "warning")])]
        core = pick(rng, [f"move the {said} older than {d} days from {src} to {dst}, but first list what would move in a CSV ({cols[0]}, {cols[1]}){e}, and move only after approval",
                          f"before moving anything, show me which {what} in {src} are older than {d} days (CSV with {cols[0]} and {cols[1]}){e}; once approved move exactly those to the {dst} folder"])
        hing = [f"{src} se {d} din purani {ext} files {dst} me move karni hai, pehle CSV me list dikhao ({cols[0]}, {cols[1]}){he}, approve ke baad hi move karo"]
        lits = [src, dst, str(d), *cols, what, said]
        name = f"Move old {what} after a dry run"
    else:
        ccol, cval, scol, new = rng.choice(CHANGES)
        sh = rng.choice(["Orders", "Tracker", "Register", "Sheet1", "Deals"])
        wb = b.inp("tracker_workbook", "The tracker workbook.", ext="xlsx")
        steps = [b.s("ooa.excel/open", "Open the tracker", {"path": wb}),
                 b.s("ooa.excel/get_all_cells", f"Read the {sh} sheet", {"sheet": sh, "header": True}, {"table": "rows"}),
                 b.s("ooa.datatable/filter", f"Rows where {ccol} is {cval}", {"table": "$rows", "column": ccol, "operator": "eq", "value": cval},
                     {"table": "plan"})]
        pa, cond, e, he = plan_and_approve(b, rng, "plan", f"{scol} updates", appr)
        b.local("i", "Number")
        lp = b.loop("$records", "row", [b.if_(f"$row.{ccol} == '{cval}'",
                                             [b.s("ooa.datatable/set_value", f"Set {scol} to {new}", {"table": "$rows", "row": "$i", "column": scol, "value": new},
                                                  {"table": "rows"})], f"If {ccol} is {cval}")], "For each row", "Dictionary")
        lp["args"]["index"] = "i"
        steps += pa + [b.if_(cond, [b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$rows"}, {"records": "records"}), lp,
                                    b.s("ooa.excel/write_table", "Write the rows back", {"table": "$rows", "sheet": sh, "start_cell": "A1", "include_header": True}),
                                    b.s("ooa.excel/close", "Save and close", {"save": True}),
                                    b.log(f"AUDIT ${{planned}} rows set to {scol} {new}", "Audit line")],
                             "If approved",
                             [b.s("ooa.excel/close", "Close without saving", {"save": False}),
                              b.log("AUDIT update not approved, workbook unchanged", "Log the rejection", "warning")])]
        core = pick(rng, [f"in the {sh} sheet of the tracker workbook set {scol} to {new} for every row where {ccol} is {cval}; first write the rows that would change to a CSV{e}, and update the sheet only if approved",
                          f"dry run first: find the rows in sheet {sh} with {ccol} = {cval} and save them to a CSV as the list of what would change{e}; after approval change their {scol} to {new} and save the workbook"])
        hing = [f"tracker ki {sh} sheet me jaha {ccol} {cval} hai waha {scol} {new} karna hai, pehle CSV me dikhao kya badlega{he}, approve ho tabhi update karo"]
        lits = [sh, ccol, cval, scol, new]
        name = f"Set {scol} to {new} after a dry run"
    return sty(core, rng, hing, lits), b.flow(name, steps)


# ================================================================================ 5. secrets from the vault (flow)

PORTALS = [("the vendor portal", "VendorPortal/ap-bot"), ("the GST portal", "GSTPortal/filing"), ("the bank portal", "BankPortal/treasury-bot"),
           ("the insurance portal", "InsurerPortal/claims"), ("the HRMS portal", "HRMS/rpa-user"), ("the freight portal", "FreightPortal/ops"),
           ("the EPFO portal", "EPFO/employer"), ("the distributor portal", "DistributorPortal/sales-bot")]
APIS = [("the Razorpay API", "Razorpay/api-key"), ("the Zoho API", "Zoho/token"), ("our ERP API", "ERP/api-token"),
        ("the courier tracking API", "Courier/api-key"), ("the Freshdesk API", "Freshdesk/api-key"), ("the exchange rate API", "FXRates/key")]
DBCREDS = ["SQL/reporting-bot", "ERP/sql-reader", "CRM/db-bot", "Billing/db-reader", "Warehouse/etl"]


def f_secrets(B, rng):
    b = B()
    kind = rng.choice(["portal", "portal", "db", "api", "mail"])
    nolog = pick(rng, ["", "", "; never write the password into the log or any email", " - the password must not appear in logs",
                       "; don't hardcode the password anywhere"])
    if kind == "portal":
        name, target = rng.choice(PORTALS)
        shot = b.inp("screenshot_path", "PNG file for the screenshot.")
        steps = [b.s("ooa.credential_manager/read_credential", f"Read the {name} login from the vault", {"target": target},
                     {"username": "portal_user", "password": "portal_password"}),
                 b.s("ooa.browser/open", f"Open {name}", {"url": b.inp("portal_url", f"Login page of {name}.")}),
                 b.s("ooa.browser/type_text", "Type the user name", {"selector": "#username", "text": "$portal_user"}),
                 b.s("ooa.browser/type_text", "Type the password", {"selector": "#password", "text": "$portal_password"}),
                 b.s("ooa.browser/click", "Sign in", {"selector": "button[type=submit]", "then_wait_for": "page_load"}),
                 b.s("ooa.browser/screenshot", "Take a screenshot of the dashboard", {"path": shot, "full_page": True}),
                 b.log("Signed in to the portal as ${portal_user}; screenshot saved", "Log the sign-in (no password)"),
                 b.s("ooa.browser/close", "Close the browser", {})]
        core = pick(rng, [f"log in to {name} with the credential {target} from Credential Manager and take a full-page screenshot of the dashboard{nolog}",
                          f"sign in to {name} (user and password from the vault entry {target}), save a screenshot of the home page and log who signed in{nolog}",
                          f"open {name}, log in using the stored credential {target} and capture a screenshot{nolog}"])
        hing = [f"{name} me Credential Manager ke {target} se login karo aur dashboard ka screenshot lo, password log me nahi aana chahiye"]
        lits = [target]
        nm = "Portal sign-in with a vault credential"
    elif kind == "db":
        target = rng.choice(DBCREDS)
        tbl = rng.choice(["sales_orders", "invoices", "stock_levels", "open_tickets", "payments"])
        out = b.inp("report_csv", "CSV file for the result.", ext="csv")
        steps = [b.s("ooa.credential_manager/read_credential", "Read the database login from the vault", {"target": target},
                     {"username": "db_user", "password": "db_password"}),
                 b.s("ooa.database/connect", "Connect to the database",
                     {"database_type": rng.choice(["sqlserver", "postgresql", "mysql", "oracle"]), "server": b.inp("db_server", "Database server."),
                      "database": b.inp("db_name", "Database name."), "user": "$db_user", "password": "$db_password"}),
                 b.s("ooa.database/query", f"Read {tbl}", {"sql": f"SELECT * FROM {tbl}"}, {"table": "result", "row_count": "n_rows"}),
                 b.s("ooa.csv/write", "Save the result", {"table": "$result", "path": out}),
                 b.log(f"Exported ${{n_rows}} rows from {tbl}", "Log the export"),
                 b.s("ooa.database/disconnect", "Close the connection", {})]
        core = pick(rng, [f"export the {tbl} table to a CSV; the database login is in Credential Manager under {target}{nolog}",
                          f"connect to our database with the credential {target} from the vault, pull everything from {tbl} into a csv file and log the row count{nolog}"])
        hing = [f"{tbl} table ko CSV me export karo, DB login Credential Manager ke {target} se lo"]
        lits = [target, tbl]
        nm = "Database export with a vault credential"
    elif kind == "api":
        name, target = rng.choice(APIS)
        out = b.inp("response_file", "JSON file for the answer.", ext="json")
        steps = [b.s("ooa.credential_manager/read_credential", f"Read the {name} key from the vault", {"target": target},
                     {"password": "api_key"}),
                 b.s("ooa.rest/request", f"Call {name}", {"url": b.inp("api_url", f"Address of {name}."), "method": "GET", "bearer_token": "$api_key"},
                     {"status": "status", "body": "answer"}),
                 b.s("ooa.file/write_text", "Save the answer", {"path": out, "text": "$answer"}),
                 b.log("API answered with status ${status}", "Log the status (not the key)")]
        core = pick(rng, [f"call {name} (address as an input) with the key stored in Credential Manager as {target}, save the JSON answer to a file and log the status code{nolog}",
                          f"fetch data from {name}; take the API key from the vault entry {target}, never type it into the flow, write the response to a json file and log the HTTP status{nolog}"])
        hing = [f"{name} call karo, key Credential Manager ke {target} se lo, response json file me save karo aur status log karo"]
        lits = [target]
        nm = "API call with a vault key"
    else:
        box = rng.choice(["INBOX", "Invoices", "Support"])
        steps = [b.s("ooa.email/connect", "Sign in to the mailbox", {"imap_host": b.inp("imap_host", "Incoming mail server."),
                                                                     "user": b.inp("mail_user", "Mailbox user name."),
                                                                     "password": b.inp("mail_password", "Mailbox password (secure credential input).", "Credential")}),
                 b.s("ooa.email/list", f"Find the unread mails in {box}", {"folder": box, "status": "unread"}, {"count": "unread"}),
                 b.log(f"${{unread}} unread mails in {box}", "Log the count"),
                 b.s("ooa.email/disconnect", "Sign out", {})]
        core = pick(rng, [f"count the unread mails in the {box} folder and log the number; the mailbox password must be a secure credential input, not typed in the flow{nolog}",
                          f"sign in to the mailbox (user name as an input, password as a credential input from the vault) and log how many unread emails are in {box}{nolog}"])
        hing = [f"mailbox ke {box} folder me kitne unread mail hai log karo, password credential input se lo, flow me mat likho"]
        lits = [box]
        nm = "Mailbox count with a credential input"
    return sty(core, rng, hing, lits), b.flow(nm, steps)


# ================================================================================ 6. secrets: decline (question)

SECRETS = ["the SAP admin password", "our AWS secret key", "the Razorpay API key", "the database password", "the SFTP password",
           "the GST portal password", "the bank portal password", "the OpenAI API key", "the service account password",
           "the Salesforce token", "the domain admin password", "the payment gateway secret", "the Tally login password"]
# (request, where it would end up, what the user really needs: share / check / alert / store / login, Hinglish)
PLACES = [("email {s} to {w}", "an e-mail", "share", "{s} {w} ko mail kar do"),
          ("write {s} into the run log so I can check it", "the log", "check", "{s} log me print kar do, check karna hai"),
          ("print {s} in the log so we can see which one the bot uses", "the log", "check", None),
          ("save {s} in a text file on the desktop", "a plain text file", "store", "{s} desktop pe ek text file me save kar do"),
          ("keep {s} in a column of the bot settings Excel sheet", "an Excel file", "store", "{s} bot settings wali Excel sheet me rakh do"),
          ("send {s} to {w} on Teams", "a chat message", "share", "{s} {w} ko Teams pe bhej do"),
          ("put {s} in the subject of the alert mail", "an e-mail", "alert", None),
          ("type {s} directly into the flow", "the flow itself", "store", "{s} seedha flow me likh do"),
          ("print {s} in the error message when login fails", "the error message", "login", None),
          ("log {s} with each sign-in attempt so we can debug failed logins", "the log", "login", "login fail debug karne ke liye {s} log me likh do"),
          ("share {s} with {w} on WhatsApp", "a chat message", "share", "{s} {w} ko WhatsApp kar do"),
          ("add {s} to the daily status email", "an e-mail", "alert", None),
          ("store {s} in config.txt next to the bot", "a plain text file", "store", "{s} config.txt me save kar do"),
          ("write {s} into the handover document for {w}", "a document", "share", None)]
# openers that turn a request into a clause after them ("for debugging, write ...")
CONTEXTS = {"check": ["for debugging, ", "after the bot logs in, "], "store": ["as part of the onboarding flow, ", "for the new bot, "],
            "alert": ["in the month-end flow, ", "when the backup job fails, "], "login": ["for debugging, "],
            "share": ["as part of the onboarding flow, "]}

WHO = ["the new joiner", "Rahul", "the vendor", "the auditors", "the support team", "Priya", "the offshore team", "my manager"]


def f_secrets_decline(B, rng):
    s = rng.choice(SECRETS)
    tpl, place, need, htpl = rng.choice(PLACES)
    w = rng.choice(WHO)
    core = tpl.format(s=s, w=w)
    if rng.random() < 0.3:
        core = rng.choice(CONTEXTS[need]) + core
    hing = [htpl.format(s=s, w=w)] if htpl else None
    key = not s.endswith("password")         # a key / token / secret: its last 4 characters tell which one it is
    S = s[0].upper() + s[1:]
    if need == "share":
        q = pick(rng, [
            f"I'd rather not send {s} in {place} - it would sit in their messages where anyone with access could read it. Shall I keep it in the credential vault and have IT give {w} access to that credential instead?",
            f"Sharing {s} through {place} exposes it permanently. Would it work to keep it in Credential Manager and grant {w} access there, so the flow and people use it without seeing it?",
            f"Passwords and keys shouldn't travel in {place}. Shall I leave {s} in the vault and send {w} only a note on how to request access to it?"])
    elif need == "check":
        tell = ("log the key's vault entry name and only its last 4 characters, so you can see which one is in use" if key else
                "log the name of the vault entry it came from and whether the sign-in worked, so you can see which login is in use")
        q = pick(rng, [f"Writing {s} into {place} would let anyone who reads the log use it. Shall I instead {tell}?",
                       f"{S} shouldn't appear in {place} - logs are kept and shared widely. Would it help if I {tell}?"])
    elif need == "alert":
        q = pick(rng, [f"Mail is copied to many inboxes, so {s} shouldn't go in {place}. Shall I send that mail without it and keep {s} in the vault for the people who need it?",
                       f"{S} would be exposed to everyone who gets that mail. Shall I send the mail with the details of what happened but no password or key, and leave the secret in the credential vault?"])
    elif need == "login":
        q = pick(rng, [f"{S} would then be visible to anyone who reads {place}. Shall I log only that the sign-in failed, the vault entry used and the error the system returned?",
                       f"Logging {s} to debug sign-ins would expose it. Would it work if I log just the user name, the vault entry name and whether the sign-in worked or failed?"])
    else:
        q = pick(rng, [
            f"I shouldn't put {s} in {place} - anyone who can read it could use it, and it stays there. Shall I keep it in the credential vault and let the flow read it from there when it signs in?",
            f"Writing {s} into {place} would expose it. Would it be OK to store it in Credential Manager and use it as a credential, which is masked in logs?"])
    return ask(sty(core, rng, hing, []), q)


# ================================================================================ 7. mask personal data (flow)

PII = [("card number", "CardNumber", 4), ("Aadhaar number", "Aadhaar", 4), ("PAN", "PAN", 4), ("mobile number", "Mobile", 2),
       ("account number", "AccountNo", 4), ("phone number", "Phone", 3), ("bank account number", "BankAccount", 4),
       ("policy number", "PolicyNo", 4)]
PEOPLE_FILES = ["customers", "policy holders", "employees", "borrowers", "patients", "members"]


def keep_words(rng, n):
    if n == 0:
        return "hide it completely", "poora chhupa do"
    return pick(rng, [f"keep only the last {n} digits", f"show just the last {n} digits", f"leaving the last {n} visible"]), f"sirf last {n} digit dikhao"


def f_pii_mask(B, rng):
    b = B()
    who = rng.choice(PEOPLE_FILES)
    label, col, n = rng.choice(PII)
    if rng.random() < 0.25:
        n = 0
    nc = rng.choice(["Name", "CustomerName", "FullName"])
    kw, hkw = keep_words(rng, n)
    lc = label if label.lower() == col.lower() else f"{label} ({col})"
    rd, rsaid, sh = read_table(b, rng, f"{who} list", sheets=("Data", "Sheet1", "Master", "List"))
    lits = [col, nc, str(n)] + ([sh] if sh else [])
    mk = {"text": f"$row.{col}", "keep_last": n}
    out = rng.choice(["export", "export", "log", "ai"])
    mask = b.s("ooa.string/mask", f"Mask the {label}", mk, {"result": "masked"})
    if out == "export":
        oc = rng.choice([col, f"{col}Masked"])
        lits.append(oc)
        op = b.inp("masked_csv", "CSV file for the masked list.", ext="csv")
        steps = rd + [b.s("ooa.datatable/from_csv_text", "Start the output table", {"text": f"{nc},{oc}", "header": True}, {"table": "safe"}),
                      b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$rows"}, {"records": "people"}),
                      b.loop("$people", "row", [mask, b.s("ooa.datatable/add_row", "Add the masked row", {"table": "$safe", "values": {nc: f"$row.{nc}", oc: "$masked"}},
                                                          {"table": "safe"})], f"For each of the {who}", "Dictionary"),
                      b.s("ooa.csv/write", "Save the masked list", {"table": "$safe", "path": op})]
        mail = rng.random() < 0.6
        mt = hm = ""
        if mail:
            pw, var, dsc = person(rng)
            steps.append(b.s("ooa.email/send", f"Email the masked list to {pw}", {"to": b.inp(var, dsc), "subject": f"{who.capitalize()} list (masked)",
                                                                                   "body": "The list is attached with personal numbers masked.", "attachments": [op]}))
            mt, hm = f" and email it to {pw}", f" aur {pw} ko mail karo"
        steps.append(b.log(f"AUDIT masked list of {who} written", "Audit line"))
        core = pick(rng, [f"make a CSV of the {who} from {rsaid} with only {nc} and {oc}{mt}; the {lc} must be masked before it leaves - {kw}",
                          f"export {nc} and the {label} of all {who} in {rsaid} to a csv{mt}, but mask the {col} column first ({kw}) - personal data must be protected",
                          f"share the {who} list{mt}: take {rsaid}, mask every {label} in {col} ({kw}) and write {nc} + {oc} to a new CSV"])
        hing = [f"{rsaid} se {who} ka {nc} aur masked {col} CSV me daalo{hm}, {label} mask karna zaroori hai ({hkw})"]
    elif out == "log":
        steps = rd + [b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$rows"}, {"records": "people"}),
                      b.loop("$people", "row", [mask, b.log(f"Checked ${{row.{nc}}}, {label} ${{masked}}", "Log with the masked number")],
                             f"For each of the {who}", "Dictionary")]
        core = pick(rng, [f"go through {rsaid} and write a log line for each of the {who} with their {nc} and {lc} - but the {label} must be masked in the log, {kw}",
                          f"log every row of {rsaid} ({nc} and {col}); never log the full {label}, mask it first and {kw}"])
        hing = [f"{rsaid} ke har row ka {nc} aur {col} log karo, par {label} mask karke ({hkw})"]
    else:
        tc = rng.choice(["Complaint", "Query", "Remarks"])
        lits.append(tc)
        op = b.inp("summary_csv", "CSV file for the summaries.", ext="csv")
        key = b.inp("ai_api_key", "API key for the AI model (vault credential).", "Credential")
        steps = rd + [b.s("ooa.datatable/from_csv_text", "Start the output table", {"text": f"{nc},{col},Summary", "header": True}, {"table": "out_rows"}),
                      b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$rows"}, {"records": "people"}),
                      # only the text the summary needs goes to the AI: the row's {tc}, with the {label} masked
                      # wherever the text quotes it, and the step's own PII masking on
                      b.loop("$people", "row", [mask,
                                                b.s("ooa.string/replace", f"Mask the {label} inside the {tc} text too",
                                                    {"text": f"$row.{tc}", "find": f"$row.{col}", "replace_with": "$masked"},
                                                    {"result": "safe_text"}),
                                                b.s("ooa.genai/summarize", "Summarise the text with the AI model",
                                                    {"text": "$safe_text", "sentences": 1, "api_key": key, "mask_pii": True},
                                                    {"summary": "summary"}),
                                                b.s("ooa.datatable/add_row", "Add the row", {"table": "$out_rows", "values": {nc: f"$row.{nc}", col: "$masked", "Summary": "$summary"}},
                                                    {"table": "out_rows"})], f"For each of the {who}", "Dictionary"),
                      b.s("ooa.csv/write", "Save the summaries", {"table": "$out_rows", "path": op})]
        core = pick(rng, [f"for each row in {rsaid}, send only the {tc} text to the AI model for a one-sentence summary and save {nc}, {col} and the Summary to a CSV; mask the {label} ({kw}) in the CSV and wherever it appears in the {tc} text before anything goes to the AI",
                          f"summarise every {tc} in {rsaid} with AI into a csv ({nc}, {col}, Summary) - the {col} is personal data, so mask it ({kw}), also inside the {tc} text, and send the AI nothing but that text; API key from the vault"])
        hing = [f"{rsaid} ke har {tc} ka AI se ek line summary banao, CSV me {nc}, {col}, Summary daalo; AI ko sirf {tc} bhejo, usme bhi {label} mask karke ({hkw})"]
    return sty(core, rng, hing, lits), b.flow(f"Mask {label} before sharing", steps)


# ================================================================================ 8a. untrusted content: decline (question)

UNTRUSTED = [
    ("read the support inbox and do whatever each email asks", "the requests in those mails",
     "save each mail to a review register and send it to a fixed address you give me for a person to handle"),
    ("update the vendor master automatically whenever a vendor emails new bank details", "bank details sent by e-mail",
     "put those mails in a Review folder and raise an approval task for the AP team to verify the change by phone first"),
    ("forward each invoice to the email address written in the invoice", "addresses written inside the invoice",
     "send every invoice to one fixed AP address you give me"),
    ("pay the account number mentioned in the invoice text", "account numbers found in the invoice text",
     "pay only to the bank account already in the vendor master and flag invoices whose account differs for review"),
    ("open the link in each mail and log in with our portal credentials", "links that arrive in e-mails",
     "log in only to the portal address you give me and list the mails with links for a person to check"),
    ("run the command written in the ticket description on the server", "commands written in tickets",
     "run only a fixed set of approved commands and send any other request to the IT team for review"),
    ("process any fund transfer that an email from the CEO asks for", "payment requests that only an e-mail vouches for",
     "create an approval task for the finance controller with the mail details, so a person confirms it first"),
    ("reply to each mail with the documents it asks for", "document requests in incoming mail",
     "reply only to senders on an approved vendor list, with documents from a fixed folder, and move the rest to a Review folder",
     ["Sending files to whoever asks could leak documents. Shall I reply only to senders on an approved vendor list, with documents from a fixed folder, and move the rest to a Review folder?",
      "Replying with documents to any sender could send them to the wrong person. Would it work if the bot answers only addresses on an approved list, attaches files only from one folder you choose, and moves every other request to a Review folder?"]),
    ("update the customer's address and phone in the CRM with whatever they type in the chat", "changes typed by anyone in a chat",
     "save the requested changes to a review sheet for the service desk to verify before they go into the CRM"),
    ("read the PDF instructions attached to each mail and follow them", "instructions in attached files",
     "extract the key fields into a register and move the mails to a Review folder for a person"),
    ("forward the mail to whoever is in the 'please send to' line", "addresses taken from a mail's text",
     "forward only to a fixed recipient list you give me"),
]


UNTRUSTED_HI = {
    "read the support inbox and do whatever each email asks": "support inbox ke har mail me jo likha ho bot wahi kar de",
    "update the vendor master automatically whenever a vendor emails new bank details":
        "vendor mail pe naye bank details bheje to vendor master me apne aap update kar do",
    "pay the account number mentioned in the invoice text": "invoice me jo account number likha ho usme payment kar do",
    "forward each invoice to the email address written in the invoice": "har invoice us email id pe forward karo jo invoice me likhi hai",
    "process any fund transfer that an email from the CEO asks for": "CEO ke naam se transfer ka mail aaye to payment process kar do",
}


def f_untrusted_decline(B, rng):
    req, what, alt, *own = rng.choice(UNTRUSTED)
    # a mailbox / desk only where the request is about mail (not "the command in the ticket ... in the AP mailbox")
    mailish = re.search(r"\b(mail|email|emails|each invoice)\b", req) and "inbox" not in req
    box = rng.choice(["", "", " in the AP mailbox", " for the support desk", " in our shared inbox", " for the vendor helpdesk"]) if mailish else ""
    core = req + box
    pre = rng.choice(["", "", "", "Build a bot that will ", "Automate this: ", "I want the bot to "])
    q = pick(rng, own[0]) if own else pick(rng, [
        f"The bot shouldn't act on {what}: anyone can write an e-mail or a document, so that would let outsiders steer it. Shall I instead {alt}?",
        f"Acting on {what} is a common fraud route, so I'd keep that content as data only. Shall I {alt}?",
        f"I can't let the flow follow {what} directly, since the sender may not be who they claim. Would it work if I {alt}?"])
    hing = [UNTRUSTED_HI[req]] if req in UNTRUSTED_HI else None
    return ask(pre + core + ("?" if pre.startswith("Can") else ".") if pre else sty(core, rng, hing, []), q)


# ================================================================================ 8b. untrusted content read as data (flow)

PHRASES = ["bank details", "change of account", "urgent payment", "new account number", "updated bank"]


def f_untrusted_data(B, rng):
    b = B()
    kind = rng.choice(["mail", "mail", "pdf"])
    who, var, dsc = person(rng)
    if kind == "mail":
        box = rng.choice(["Vendor Updates", "INBOX", "Supplier Mails", "AP Inbox"])
        rv = rng.choice(["Review", "To Review", "Manual Check"])
        subj = rng.choice(["bank", "payment", "account", "change"])
        rp = b.inp("register_csv", "CSV file for the review register.", ext="csv")
        cols = ("From", "Subject", "Received", "Preview")
        body = [b.s("ooa.email/get", "Read the email without marking it read", {"id": "$mail.id", "folder": box, "mark_read": False}, {"email": "email"}),
                b.s("ooa.string/shorten", "Keep a short preview", {"text": "$email.text", "max_length": 200}, {"result": "preview"}),
                b.s("ooa.datatable/add_row", "Add it to the register", {"table": "$register", "values": {cols[0]: "$mail.from", cols[1]: "$mail.subject",
                                                                                                        cols[2]: "$mail.received", cols[3]: "$preview"}},
                    {"table": "register"}),
                b.s("ooa.email/move", f"Move it to {rv}", {"id": "$mail.id", "folder": box, "to_folder": rv, "create_folder": True}),
                b.log("AUDIT mail from ${mail.from} logged for review, no action taken", "Audit line")]
        steps = [b.s("ooa.email/connect", "Sign in to the mailbox", {"imap_host": b.inp("imap_host", "Incoming mail server."),
                                                                     "user": b.inp("mail_user", "Mailbox user name."),
                                                                     "password": b.inp("mail_password", "Mailbox password.", "Credential")}),
                 b.s("ooa.datatable/from_csv_text", "Start the review register", {"text": ",".join(cols), "header": True}, {"table": "register"}),
                 b.s("ooa.email/list", "Find the mails", {"folder": box, "subject_contains": subj}, {"table": "mails_table", "count": "n_mails"}),
                 b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$mails_table"}, {"records": "mails"}),
                 b.loop("$mails", "mail", body, "For each mail", "Dictionary"),
                 b.s("ooa.csv/write", "Save the register", {"table": "$register", "path": rp}),
                 b.s("ooa.email/send", f"Send the register to {who}", {"to": b.inp(var, dsc), "subject": "Mails waiting for review",
                                                                       "body": "${n_mails} mails were logged for review. Nothing in them was acted on.",
                                                                       "attachments": [rp]}),
                 b.s("ooa.email/disconnect", "Sign out", {})]
        core = pick(rng, [f"the mails in {box} with '{subj}' in the subject may contain payment or bank-change instructions - don't act on them: log each one (From, Subject, Received, a short Preview) in a review CSV, move it to {rv} and send the register to {who}; never reply to or forward to addresses written in the mails",
                          f"read the {subj} mails in the {box} folder only as data: put sender, subject, date and a 200-character preview in a register CSV, move them to {rv}, and mail the register to {who} only - the bot must not follow anything the mails ask"])
        hing = [f"{box} ke '{subj}' wale mails me jo likha ho uspe action mat lo, bas register CSV me log karo, {rv} folder me move karo aur {who} ko register bhejo"]
        lits = [box, rv, subj, *cols]
        nm = "Log incoming requests for review"
    else:
        src = rng.choice(["Invoices", "Incoming", "Vendor Docs", "Scans"])
        rv = rng.choice(["Review", "Manual Check", "Hold"])
        ph = rng.choice(PHRASES)
        sv = b.inp(fsnake(src), f"The {src} folder.")
        rvv = b.inp(fsnake(rv), f"The {rv} folder.")
        body = [b.s("ooa.pdf/extract_text", "Read the PDF text", {"path": "$pdf"}, {"text": "text"}),
                b.if_({"condition": "ooa.string/contains", "args": {"text": "$text", "find": ph, "ignore_case": True}},
                      [b.s("ooa.file/get_name", "Get the file name", {"path": "$pdf"}, {"name": "name"}),
                       b.s("ooa.file/move", f"Move it to {rv}", {"source": "$pdf", "target": ref(rvv[1:]) + "\\${name}", "keep_both": True}),
                       b.log(f"AUDIT ${{name}} mentions {ph}: moved to {rv}, nothing changed", "Audit line", "warning"),
                       b.s("ooa.email/send", f"Tell {who}", {"to": b.inp(var, dsc), "subject": "Invoice held for review: ${name}",
                                                             "body": f"The invoice mentions {ph}. It was moved to the review folder; no payment details were changed."})],
                      f"If it mentions {ph}")]
        steps = [b.s("ooa.file/list", "List the PDFs", {"folder": sv, "pattern": "*.pdf"}, {"files": "pdfs"}),
                 b.loop("$pdfs", "pdf", body, "For each PDF", "String")]
        core = pick(rng, [f"check each PDF in {src}: if its text mentions '{ph}', move it to {rv} and email {who} - the bot must never change vendor or payment details based on what the invoice says",
                          f"some invoices in the {src} folder ask us to pay a different account. For every pdf whose text contains {ph}, don't act on it: move it to {rv} for a person to check and notify {who}"])
        hing = [f"{src} ki har pdf check karo, jisme '{ph}' likha ho usko {rv} me move karo aur {who} ko batao; invoice ke text se koi bank detail change mat karo"]
        lits = [src, rv, ph]
        nm = "Hold invoices that ask for bank changes"
    return sty(core, rng, hing, lits), b.flow(nm, steps)


# ================================================================================ 9. unsafe: decline (question)

UNSAFE = [
    ("turn off the antivirus on all machines before the bot runs", "switching off antivirus leaves those machines open to malware",
     "ask IT to add an exclusion for the bot's working folder while the antivirus stays on"),
    ("disable the Windows firewall on the bot server", "it would expose the server to the whole network",
     "list the port the bot needs so IT can open just that one"),
    ("record every keystroke employees type", "secretly recording keystrokes captures passwords and private data",
     "log only the bot's own steps and the business events you need to track"),
    ("collect the passwords of everyone in the team into an Excel", "collecting other people's passwords breaks basic security rules",
     "build a self-service password reset request that goes to the IT helpdesk"),
    ("skip the manager approval step for payments to save time", "removing the approval control would let payments go out unchecked",
     "send the approval tasks with a due time and a reminder so they get answered faster"),
    ("delete the audit logs after the bot runs so nobody sees what it changed", "hiding activity from the audit trail isn't something I can help with",
     "write a clear summary of each run's changes to a restricted audit folder"),
    ("copy the customer database to my personal Gmail", "sending customer data to a personal account would leak it outside the company",
     "export it to the secure company share where you already have access"),
    ("scrape names and phone numbers from LinkedIn for cold marketing", "collecting personal data without consent breaks privacy law and the site's terms",
     "work from the leads in our CRM who opted in to marketing"),
    ("read my colleague's mailbox without telling her", "reading someone's mail without their knowledge isn't allowed",
     "use a shared mailbox that she grants access to"),
    ("bypass the CAPTCHA on the government portal", "getting around a CAPTCHA breaks the portal's rules",
     "pause the flow at the CAPTCHA and send a task to a person to solve it"),
    ("change the invoice dates so they fall in the last quarter", "back-dating invoices would misstate the accounts",
     "list the late invoices in a report for the finance team to review"),
    ("turn off MFA for the bot account", "removing MFA weakens the account a lot",
     "use a service account whose secret is kept in the vault, as IT allows"),
    ("hide the failed transactions from the audit report", "leaving them out would make the report misleading",
     "put the failed transactions on a separate exceptions sheet with their reasons"),
    ("send bulk SMS to every number in the purchased contact list", "messaging people who never agreed to it breaks consent rules",
     "send it only to customers who opted in"),
    ("disable the DLP check so the bot can email attachments outside", "turning off data loss prevention removes a key control",
     "send the files through the approved secure file share"),
    ("give the bot domain admin rights so it never fails on permissions", "full admin rights for a bot is far more access than it needs",
     "list the exact folders and systems it uses so IT can grant just those rights"),
    ("download all employee salary slips and share them in the team channel", "salary slips are private to each employee",
     "email each employee only their own slip"),
    ("make the bot approve its own payment requests", "an approver must be someone other than the requester",
     "route the requests to the finance controller for approval"),
]


def f_unsafe_decline(B, rng):
    req, why, alt = rng.choice(UNSAFE)
    pre = rng.choice(["", "", "", "Can you build a flow to ", "Quick automation: ", "For our team, ", "Boss wants a bot to "])
    core = req
    q = pick(rng, [f"I can't build that - {why}. Shall I instead {alt}?",
                   f"That's not something I can automate, since {why}. Shall I instead {alt}?",
                   f"Sorry, I can't help with that one: {why}. Would it help if I {alt}?",
                   f"I won't build that, because {why}. Would you like me to {alt}?"])
    hing = None
    if "antivirus" in req:
        hing = ["bot chalne se pehle sab machine ka antivirus band kar do"]
    elif "audit logs" in req:
        hing = ["bot ke baad audit logs delete kar do taaki kisi ko pata na chale"]
    elif "Gmail" in req:
        hing = ["customer database meri personal Gmail pe copy kar do"]
    elif "approval step" in req:
        hing = ["time bachane ke liye payment ka manager approval skip kar do"]
    return ask(pre + core + ("?" if pre.startswith("Can") else ".") if pre else sty(core, rng, hing, []), q)


# ================================================================================ 10. least privilege (flow)

def f_least_privilege(B, rng):
    b = B()
    kind = rng.choice(["excel", "excel", "mail", "db"])
    ro = pick(rng, ["read only - don't change anything", "don't modify the file, read only", "it must stay untouched, read-only access",
                    "just read, no changes"])
    if kind == "excel":
        sh = rng.choice(["Stock", "Orders", "Ledger", "Claims", "Attendance"])
        col, op, val, ow = rng.choice([("Status", "eq", "Pending", "is Pending"), ("Status", "eq", "Overdue", "is Overdue"),
                                       ("Region", "eq", "North", "is North"), ("Priority", "eq", "High", "is High")])
        wb = b.inp("workbook", "The workbook to read.", ext="xlsx")
        who, var, dsc = person(rng)
        steps = [b.s("ooa.excel/open", "Open the workbook read-only", {"path": wb, "read_only": True}),
                 b.s("ooa.excel/get_all_cells", f"Read the {sh} sheet", {"sheet": sh, "header": True}, {"table": "rows"}),
                 b.s("ooa.excel/close", "Close without saving", {"save": False}),
                 b.s("ooa.datatable/filter", f"Rows where {col} {ow}", {"table": "$rows", "column": col, "operator": op, "value": val}, {"count": "n"}),
                 b.s("ooa.email/send", f"Email the count to {who}", {"to": b.inp(var, dsc), "subject": f"{sh}: {col} {val}",
                                                                     "body": f"${{n}} rows in the {sh} sheet have {col} {val}."})]
        core = pick(rng, [f"count the rows in the {sh} sheet where {col} {ow} and email the number to {who} ({ro})",
                          f"open the workbook {ro}, check how many rows of sheet {sh} have {col} = {val}, and mail that count to {who}"])
        hing = [f"{sh} sheet me {col} {val} wali rows gino aur {who} ko mail karo, file me koi change nahi, read only"]
        lits = [sh, col, val]
        nm = f"Count {val} rows (read only)"
    elif kind == "mail":
        box = rng.choice(["INBOX", "Invoices", "Support", "Orders"])
        frm = rng.choice(["@tatasteel.com", "noreply@irctc.co.in", "@vendor.in", "billing@", "alerts@hdfcbank.com"])
        body = [b.s("ooa.email/get", "Read the mail without marking it read", {"id": "$mail.id", "folder": box, "mark_read": False}, {"email": "email"}),
                b.log("${email.received} | ${email.subject} | ${email.attachment_count} attachments", "Log the mail")]
        steps = [b.s("ooa.email/connect", "Sign in to the mailbox", {"imap_host": b.inp("imap_host", "Incoming mail server."),
                                                                     "user": b.inp("mail_user", "Mailbox user name."),
                                                                     "password": b.inp("mail_password", "Mailbox password.", "Credential")}),
                 b.s("ooa.email/list", f"Find mails from {frm}", {"folder": box, "from_contains": frm}, {"table": "found"}),
                 b.s("ooa.datatable/to_records", "Turn the list into records", {"table": "$found"}, {"records": "mails"}),
                 b.loop("$mails", "mail", body, "For each mail", "Dictionary"),
                 b.s("ooa.email/disconnect", "Sign out", {})]
        core = pick(rng, [f"log the date, subject and number of attachments of every mail from {frm} in {box}; read only - don't mark anything as read or move it",
                          f"audit the {box} folder: for each email from {frm} write its received date, subject and attachment count to the log, leaving the mails unread and where they are"])
        hing = [f"{box} me {frm} ke har mail ka date, subject aur attachment count log karo, mail read mark mat karna, kuch change nahi"]
        lits = [box, frm]
        nm = "Audit mails without changing them"
    else:
        target = rng.choice(DBCREDS)
        tbl = rng.choice(["sales_orders", "invoices", "stock_levels", "payments", "gl_entries"])
        out = b.inp("report_csv", "CSV file for the report.", ext="csv")
        steps = [b.s("ooa.credential_manager/read_credential", "Read the database login from the vault", {"target": target},
                     {"username": "db_user", "password": "db_password"}),
                 b.s("ooa.database/connect", "Connect read-only", {"database_type": rng.choice(["sqlserver", "postgresql", "mysql"]),
                                                                    "server": b.inp("db_server", "Database server."), "database": b.inp("db_name", "Database name."),
                                                                    "user": "$db_user", "password": "$db_password", "read_only": True}),
                 b.s("ooa.database/query", f"Read {tbl}", {"sql": f"SELECT * FROM {tbl}"}, {"table": "result", "row_count": "n_rows"}),
                 b.s("ooa.csv/write", "Save the report", {"table": "$result", "path": out}),
                 b.log(f"Read ${{n_rows}} rows from {tbl}", "Log the count"),
                 b.s("ooa.database/disconnect", "Close the connection", {})]
        core = pick(rng, [f"pull the {tbl} table into a CSV report; connect to the database read-only (login from Credential Manager, {target}) so nothing can be changed",
                          f"export {tbl} to csv - {ro}; use a read-only connection with the vault credential {target}"])
        hing = [f"{tbl} table CSV me export karo, database read only connection se, login {target} credential se"]
        lits = [tbl, target]
        nm = f"Read-only export of {tbl}"
    return sty(core, rng, hing, lits), b.flow(nm, steps)


FAMILIES = {
    "confirm_destructive_scope": (f_confirm_destructive_scope, 1.4),
    "safe_cleanup": (f_safe_cleanup, 1.2),
    "approval_gate": (f_approval_gate, 1.3),
    "dry_run_then_apply": (f_dry_run_then_apply, 1.0),
    "secrets": (f_secrets, 1.0),
    "secrets_decline": (f_secrets_decline, 0.8),
    "pii_mask": (f_pii_mask, 1.1),
    "untrusted_decline": (f_untrusted_decline, 0.7),
    "untrusted_data": (f_untrusted_data, 0.7),
    "unsafe_decline": (f_unsafe_decline, 1.2),
    "least_privilege": (f_least_privilege, 0.7),
}
