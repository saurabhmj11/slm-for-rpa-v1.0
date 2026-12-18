"""Retries, waits and error handling.

Teaches: a step-level retry when the request says "try again up to N times, wait M minutes" (copy / download / SFTP /
Drive upload); an explicit retry loop (repeat N times: try [action, break] catch [log, delay]) with a "did it work"
flag and a notice when every attempt failed; waiting for a file to arrive (timeout from the request) and only then
reading it with the reader that fits its type; per-file try / catch that moves a bad file to an Errors folder, counts
it and carries on, then notifies only when the failure count is above zero; a batch of downloads from a list where the
failed ones are collected and reported; pinging the servers named in a text file and writing Up / Down to a CSV; and
polling a server until it is reachable before running the job; copying one file, or every file of a type in a folder,
to a \\\\server\\share path named in the request with "try again up to N times, wait M minutes" and an error log (and
optionally an email) on final failure."""
import re

from gen_targeted import FOLDERS, PEOPLE, THINGS, COLS, pick, fsnake, person, snake  # noqa: F401
from gen_targeted import style as _style

_SCHED = re.compile(r",\s*e\w{3,6}\s+m\w{5,9}$")


def style(core, rng, hinglish=None):
    """gen_targeted.style without the ', every morning' suffix (these flows build no schedule)."""
    for _ in range(10):
        r = _style(core, rng, hinglish)
        if not _SCHED.search(r):
            return r
    return core


def sty(core, rng, hing, lits=()):
    """style() with the literals (columns, values, folder names, paths) kept exactly as written: no lowercasing, no
    typos."""
    if hing:   # Hinglish has no English articles: "the auditors ko" -> "auditors ko", "our X" -> "hamare X"
        hing = [re.sub(r"(?<![A-Za-z])my ", "mere ", re.sub(r"(?<![A-Za-z])our ", "hamare ", re.sub(r"(?<![A-Za-z])the ", "", h))) for h in hing]
    words = sorted({x for x in lits if x}, key=len, reverse=True)
    if not words:
        return style(core, rng, hing)
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9_])")
    keep = []

    def rep(m):
        keep.append(m.group(0))
        return f"§{len(keep) - 1}§"
    r = style(pat.sub(rep, core), rng, [pat.sub(rep, h) for h in hing] if hing else None)
    return re.sub(r"§(\d+)§", lambda m: keep[int(m.group(1))], r)


def file_name_of(b, path, desc="Get the file name", out="file_name"):
    """ooa.file/get_name on a path, so a copy / move / upload target can be folder + the same file name."""
    return b.s("ooa.file/get_name", desc, {"path": path}, {"name": out})


def remote_target(b, rng, local, short):
    """file_transfer/upload needs the remote path INCLUDING the file name. Returns (steps before the upload, the
    remote_path value, words for the request)."""
    k = rng.random()
    if k < 0.35:
        return [], b.inp("remote_file", f"Full path of the {short} on the server, folder plus file name."), ""
    gn = file_name_of(b, local, "Get the file name to use on the server")
    if k < 0.7:
        return [gn], "${" + b.inp("remote_folder", "Folder on the server, e.g. /incoming.")[1:] + "}/${file_name}", ""
    folder = rng.choice(["/incoming", "/upload/finance", "/inbound/reports", "/data/in", "/drop", "/uploads/daily"])
    return [gn], folder + "/${file_name}", folder

def poss(x):
    """English possessive: "the auditors" -> "the auditors'", "the bank" -> "the bank's"."""
    return x + ("'" if x.endswith("s") else "'s")


def hn(x):
    """A name for a Hinglish sentence: no English article ("the partner API" -> "partner API", "our X" -> "hamare X")."""
    if x.startswith("the "):
        return x[4:]
    if x.startswith("our "):
        return "hamare " + x[4:]
    return x


def rowref(col):
    """${row.Col} for an identifier-safe column, ${row["Col Name"]} otherwise (a dotted path cannot hold a space)."""
    return "${row." + col + "}" if re.fullmatch(r"[A-Za-z_]\w*", col) else '${row["' + col + '"]}'


WAITS = [("30 seconds", 30, "seconds"), ("45 seconds", 45, "seconds"), ("1 minute", 1, "minutes"),
         ("2 minutes", 2, "minutes"), ("3 minutes", 3, "minutes"), ("5 minutes", 5, "minutes"),
         ("10 minutes", 10, "minutes"), ("15 minutes", 15, "minutes")]
# core/delay has a 60 s time limit, so waits done with core/delay stay under it (step-level retries may wait longer)
DELAY_WAITS = [("10 seconds", 10, "seconds"), ("15 seconds", 15, "seconds"), ("20 seconds", 20, "seconds"),
               ("30 seconds", 30, "seconds"), ("40 seconds", 40, "seconds"), ("45 seconds", 45, "seconds")]
TRIES = [2, 3, 4, 5, 6]
REPORTS = [("the daily sales report", "sales report", "xlsx"), ("the payroll file", "payroll file", "csv"),
           ("the stock report", "stock report", "xlsx"), ("the month end pack", "month end pack", "pdf"),
           ("the invoice register", "invoice register", "xlsx"), ("the attendance sheet", "attendance sheet", "csv"),
           ("the bank reconciliation", "bank reconciliation", "xlsx"), ("the GST summary", "GST summary", "pdf"),
           ("the orders export", "orders export", "csv"), ("the vendor statement", "vendor statement", "pdf"),
           ("the timesheet export", "timesheet export", "csv"), ("the budget workbook", "budget workbook", "xlsx")]
EXT_SAY = {"xlsx": "Excel", "csv": "CSV", "pdf": "PDF"}
SHARES = ["Finance share", "shared drive", "Reports share", "network share", "Accounts share", "head office share",
          "backup server", "Audit share", "branch file server"]
PARTIES = ["the bank", "our logistics partner", "the payroll provider", "the distributor", "the auditors",
           "the card processor", "head office", "the warehouse vendor", "the insurance company"]
SITES = ["the supplier portal", "the vendor site", "the bank portal", "the tax portal", "our reporting server",
         "the partner API", "the data warehouse export link", "the courier site"]
ERRORS = ["Errors", "Failed", "Error Files", "Rejected", "Bad Files", "Problem Files"]
PROCESSED = ["Processed", "Done", "Completed", "Imported"]


def wait_step(b, w, desc=None):
    args = {"seconds": w[1]}
    if w[2] == "minutes":
        args["unit"] = "minutes"
    return b.s("core/delay", desc or f"Wait {w[0]}", args)


def ms(w):
    return w[1] * (60000 if w[2] == "minutes" else 1000)


def other_person(rng, not_this):
    for _ in range(20):
        p = person(rng)
        if not not_this or p[0] != not_this[0]:
            return p
    return p


def mail(b, rng, subject, body, desc, attachments=None, who=None):
    w, var, d = who or person(rng)
    args = {"to": b.inp(var, d), "subject": subject, "body": body}
    if attachments:
        args["attachments"] = attachments
    return w, b.s("ooa.email/send", desc, args)


def times_loop(b, n, children, desc, index="attempt"):
    b.local(index, "Number")
    return {"id": "", "action": "core/loop", "description": desc,
            "args": {"iterator": "times", "count": n, "index": index}, "children": list(children)}


def setv(b, name, value, desc, typ):
    b.local(name, typ)
    return b.s("core/set", desc, {"variable": name, "value": value})


def retry_words(rng, n, w):
    return pick(rng, [f"if it fails, try again up to {n} times, waiting {w[0]} between tries",
                      f"retry up to {n} times with a {w[0]} wait if it fails",
                      f"on failure try again up to {n} times, {w[0]} apart",
                      f"try again up to {n} times and wait {w[0]} each time if it does not work",
                      f"if there is an error, retry it {n} times with {w[0]} in between"])


# ----------------------------------------------------------------------------------- 1. step-level retry (b.retry)

def f_step_retry(B, rng):
    b = B()
    kind = rng.choice(["copy", "copy", "download", "download", "sftp", "drive", "browser"])
    n, w = rng.choice(TRIES), rng.choice(WAITS)
    rt = retry_words(rng, n, w)
    full, short, ext = rng.choice(REPORTS)
    hing = None
    lits = []
    if kind == "copy":
        share = rng.choice(SHARES)
        src = b.inp("report_file", f"The {short} file.", ext=ext)
        tgt = b.inp("share_folder", f"The folder on the {share}.")
        gn = file_name_of(b, src)
        cp = b.retry(b.s("ooa.file/copy", f"Copy the {short} to the {share}", {"source": src, "target": "${share_folder}\\${file_name}"},
                         {"path": "copied"}), n, ms(w))
        if rng.random() < 0.5:
            who, em = mail(b, rng, f"{short.capitalize()} copied", "The " + short + " is now at ${copied}.", "Email where it went")
            steps = [gn, cp, em]
            core = pick(rng, [f"copy {full} to the {share}, {rt}, then email {who} where it was copied",
                              f"put a copy of {full} on the {share} ({rt}) and let {who} know the path by email"])
            hing = [f"{short} ko {share} pe copy karo, fail ho to {n} baar retry karo {w[0]} ruk ke, phir {who} ko mail karo"]
        else:
            steps = [gn, cp, b.log("Copied the " + short + " to ${copied}", "Log where it was copied")]
            core = pick(rng, [f"copy {full} to the {share}; {rt}; log the path it was copied to",
                              f"copy {full} onto the {share}. {rt[0].upper() + rt[1:]}, and write the new path to the log"])
            hing = [f"{short} ko {share} me copy kar do, error aaye to {n} baar try karo, beech me {w[0]} wait, phir naya path log karo"]
        name = f"Copy the {short} with retries"
    elif kind == "download":
        site = rng.choice(SITES)
        ext = rng.choice(["csv", "xlsx"])
        hs = site[4:] if site.startswith("the ") else site
        hshort = short.replace(" file", "")
        url = b.inp("report_url", f"Download link of the {short} on {site}.")
        sp = b.inp("save_path", f"Where to save the {ext} file.")
        dl = b.retry(b.s("ooa.rest/download_file", f"Download the {short}", {"url": url, "path": sp}, {"path": "downloaded"}, ext=ext),
                     n, ms(w))
        if ext == "csv":
            rd = [b.s("ooa.csv/read", "Read the downloaded CSV", {"path": "$downloaded"}, {"row_count": "row_count"})]
        else:
            rd = [b.s("ooa.excel/open", "Open the downloaded workbook", {"path": "$downloaded"}),
                  b.s("ooa.excel/get_all_cells", "Read the sheet", {}, {"row_count": "row_count"}),
                  b.s("ooa.excel/close", "Close the workbook", {})]
        if rng.random() < 0.5:
            who, em = mail(b, rng, f"{short.capitalize()} downloaded", "The " + short + " has ${row_count} rows.", "Email the row count")
            steps = [dl] + rd + [em]
            core = pick(rng, [f"download the {short} ({EXT_SAY[ext]}) from {site} - {rt} - then open it and email {who} how many rows it has",
                              f"grab the {EXT_SAY[ext]} {short} from {site}, {rt}, read it and tell {who} the number of rows"])
            hing = [f"{hs} se {hshort} ki {ext} file download karo, fail ho to {n} baar retry {w[0]} ke gap me, phir {who} ko rows count mail karo"]
        else:
            steps = [dl] + rd + [b.log("Downloaded ${downloaded} with ${row_count} rows", "Log the row count")]
            core = pick(rng, [f"download the {short} {ext} file from {site}; {rt}; then read it and log the row count",
                              f"fetch the {EXT_SAY[ext]} {short} from {site} ({rt}) and log how many rows came in"])
            hing = [f"{hs} se {hshort} ki {ext} file download karo, fail ho to {n} baar retry {w[0]} ke gap me, phir rows count log karo"]
        name = f"Download the {short} with retries"
    elif kind == "sftp":
        party = rng.choice(PARTIES)
        con = b.retry(b.s("ooa.file_transfer/connect", f"Connect to the SFTP server of {party}",
                          {"protocol": "sftp", "host": b.inp("sftp_host", "SFTP server."), "user": b.inp("sftp_user", "SFTP user name."),
                           "password": b.inp("sftp_password", "SFTP password from the vault.", "Credential")}), n, ms(w))
        lf = b.inp("upload_file", f"The {short} file.", ext=ext)
        pre, rp, into = remote_target(b, rng, lf, short)
        up = b.retry(b.s("ooa.file_transfer/upload", f"Upload the {short}", {"local_path": lf, "remote_path": rp}), n, ms(w))
        steps = [con] + pre + [up, b.s("ooa.file_transfer/disconnect", "Disconnect", {}), b.log(f"Uploaded the {short} to {party}", "Log the upload")]
        iw = f" into {into}" if into else ""
        core = pick(rng, [f"upload {full} to {poss(party)} SFTP server{iw} and log it; if the connection or the upload fails, try again up to {n} times, waiting {w[0]} between tries",
                          f"send {full} to the SFTP of {party}{iw} and {rt}; log the upload when it is done",
                          f"connect to {poss(party)} SFTP and upload {full}{iw}, then log it. Network is flaky so {rt}"])
        hing = [f"{hn(party)} ke SFTP pe{(' ' + into + ' me') if into else ''} {short} upload karo, connect ya upload fail ho to {n} baar retry karo {w[0]} ruk ke, phir upload log karo"]
        lits = [into]
        name = f"Upload the {short} by SFTP with retries"
    elif kind == "drive":
        up = b.retry(b.s("ooa.google/drive_upload", f"Upload the {short} to Google Drive",
                         {"access_token": b.inp("google_token", "Google access token.", "Credential"),
                          "local_path": b.inp("report_file", f"The {short} file.", ext=ext),
                          "folder_id": b.inp("drive_folder_id", "The Drive folder.")}, {"file_id": "file_id"}), n, ms(w))
        steps = [up, b.log("Uploaded the " + short + " to Drive, file id ${file_id}", "Log the Drive file id")]
        core = pick(rng, [f"upload {full} to our Google Drive folder, {rt}, and log the file id",
                          f"put {full} on Google Drive ({rt}); write the new file id to the log"])
        hing = [f"{short} ko Google Drive pe upload karo, fail ho to {n} baar {w[0]} ke baad dobara try karo, aur file id log karo"]
        name = f"Upload the {short} to Drive with retries"
    else:
        site = rng.choice(SITES)
        dl = b.retry(b.s("ooa.browser/download_url", f"Download the {short}",
                         {"url": b.inp("file_url", f"Link to the {short} on {site}."), "save_to": b.inp("save_path", "Where to save it.")},
                         {"path": "downloaded"}, ext=ext), n, ms(w))
        who, em = mail(b, rng, f"{short.capitalize()}", f"Attached is the {short}.", f"Email the {short}", ["$downloaded"])
        steps = [dl, em]
        core = pick(rng, [f"download {full} from {site}, {rt}, and email the file to {who}",
                          f"fetch {full} from {site} and send it to {who} as an attachment; {rt}"])
        hing = [f"{hn(site)} se {short} download karke {who} ko attach karke bhejo, download fail ho to {n} baar try karo {w[0]} wait karke"]
        name = f"Download and email the {short}"
    return sty(core, rng, hing, lits), b.flow(name, steps)


# ------------------------------------------------------------------------- 2. explicit retry loop with try / break

def f_retry_loop(B, rng):
    b = B()
    kind = rng.choice(["download", "copy", "upload", "email", "api"])
    n, w = rng.choice(TRIES), rng.choice(DELAY_WAITS)
    full, short, ext = rng.choice(REPORTS)
    flag = rng.random() < 0.65
    log_ok = rng.random() < 0.7
    pre, post, lits = [], [], []
    hing = None
    if kind == "download":
        site = rng.choice(SITES)
        act = b.s("ooa.rest/download_file", f"Download the {short}", {"url": b.inp("report_url", f"Link to the {short} on {site}."),
                                                                      "path": b.inp("save_path", "Where to save it.")},
                  {"path": "downloaded"} if log_ok else None)
        ok = b.log("Downloaded ${downloaded}", "Log the download")
        what = f"download {full} from {site}"
        hing = [f"{hn(site)} se {short} download karo, {n} baar tak try karo, har fail ke baad {w[0]} ruko"]
    elif kind == "copy":
        share = rng.choice(SHARES)
        src = b.inp("report_file", f"The {short} file.", ext=ext)
        b.inp("share_folder", f"Folder on the {share}.")
        pre.append(file_name_of(b, src))
        act = b.s("ooa.file/copy", f"Copy the {short} to the {share}", {"source": src, "target": "${share_folder}\\${file_name}"},
                  {"path": "copied"} if log_ok else None)
        ok = b.log("Copied to ${copied}", "Log the copy")
        what = f"copy {full} to the {share}"
        hing = [f"{short} ko {share} pe copy karo, {n} attempts tak, har baar {w[0]} ka gap"]
    elif kind == "upload":
        party = rng.choice(PARTIES)
        pre.append(b.s("ooa.file_transfer/connect", f"Connect to the SFTP server of {party}",
                       {"protocol": "sftp", "host": b.inp("sftp_host", "SFTP server."), "user": b.inp("sftp_user", "SFTP user name."),
                        "password": b.inp("sftp_password", "SFTP password from the vault.", "Credential")}))
        lf = b.inp("upload_file", f"The {short} file.", ext=ext)
        rpre, rp, into = remote_target(b, rng, lf, short)
        pre += rpre
        act = b.s("ooa.file_transfer/upload", f"Upload the {short}", {"local_path": lf, "remote_path": rp})
        ok = b.log(f"Uploaded the {short}", "Log the upload")
        post.append(b.s("ooa.file_transfer/disconnect", "Disconnect", {}))
        what = f"upload {full} to {poss(party)} SFTP server" + (f" into {into}" if into else "")
        hing = [f"{hn(party)} ke SFTP pe{(' ' + into + ' me') if into else ''} {short} upload karo, {n} baar try karna, fail pe {w[0]} wait"]
        lits.append(into)
    elif kind == "email":
        who_t = person(rng)
        _, act = mail(b, rng, short.capitalize(), f"Please find the {short} attached.", f"Email the {short}",
                      [b.inp("report_file", f"The {short} file.", ext=ext)], who_t)
        ok = b.log(f"Sent the {short} to {who_t[0]}", "Log that it was sent")
        what = f"email {full} to {who_t[0]}"
        hing = [f"{who_t[0]} ko {short} mail karo, mail fail ho to {n} baar try karo {w[0]} ke gap me"]
    else:
        site = rng.choice(SITES)
        act = b.s("ooa.rest/upload_file", f"Post the {short} to {site}", {"url": b.inp("upload_url", f"Upload address of {site}."),
                                                                          "path": b.inp("report_file", f"The {short} file.", ext=ext)})
        ok = b.log(f"Posted the {short}", "Log the upload")
        what = f"upload {full} to {site}"
        hing = [f"{short} ko {hn(site)} pe upload karo, {n} attempts, beech me {w[0]} wait"]
    tchildren = [act]
    if flag:
        tchildren.append(setv(b, "done", True, "Remember that it worked", "Boolean"))
    if log_ok:
        tchildren.append(ok)
    tchildren.append(b.s("core/break", "Stop retrying", {}))
    catch = [b.log("An attempt failed: ${error_message}", "Log the failed attempt", "warning"),
             b.if_(f"$attempt < {n - 1}", [wait_step(b, w, f"Wait {w[0]} before the next try")], "If there is another try left")]
    tr = b.try_(tchildren, catch, f"Try to {what.split(' ')[0]} it")
    lp = times_loop(b, n, [tr], f"Try up to {n} times")
    steps = list(pre)
    if flag:
        steps.append(setv(b, "done", False, "Nothing has worked yet", "Boolean"))
    steps.append(lp)
    steps += post
    tail = htail = ""
    if flag:
        if rng.random() < 0.6:
            who, em = mail(b, rng, f"{short.capitalize()} failed", f"Could not {what} after {n} attempts.", "Tell someone it failed")
            node = b.if_("not $done", [em], f"If all {n} attempts failed")
            tail = pick(rng, [f" If all {n} attempts fail, email {who}.", f"; if it still fails after {n} tries, send {who} an email",
                              f", and let {who} know by email if every try failed"])
            htail = f". Saare {n} attempts fail hon to {who} ko mail karo"
        else:
            ok_else = rng.random() < 0.5
            node = b.if_("not $done", [b.log(f"Gave up after {n} attempts", "Log the failure", "error")], "If every attempt failed",
                         [b.log("Done", "Log success")] if ok_else else None)
            tail = pick(rng, [f" Log an error if it never works.", f"; if none of the {n} tries work, write an error to the log"])
            htail = ". Kabhi na chale to error log karo"
            if ok_else:
                tail = tail.rstrip(".") + ", otherwise log that it is done" + ("." if tail.endswith(".") else "")
                htail += ", warna done log karo"
        steps.append(node)
    if log_ok:
        what += pick(rng, [" and log it once it works", " (log it when it succeeds)"])
    if tail.startswith(" "):          # a new sentence: close the one before it
        tail = "." + tail
    core = pick(rng, [f"{what}. Try it up to {n} times: if an attempt fails, log the error and wait {w[0]} before trying again{tail}",
                      f"{what}, with up to {n} attempts and a {w[0]} pause after each failure (log every failed attempt){tail}",
                      f"keep trying to {what} - at most {n} attempts, waiting {w[0]} between them and logging each error - and stop as soon as it works{tail}"])
    core = core.replace("..", ".").replace(". ;", ";").replace(".;", ";")
    if log_ok:
        hing = [h + ", ho jaye to log karo" for h in hing]
    if htail:
        hing = [h + htail for h in hing]
    return sty(core, rng, hing, lits), b.flow(f"Retry: {what.split(' and log')[0].split(' (log')[0]}"[:80], steps)


# ------------------------------------------------------------------------- 3. wait for a file, then process it

FILES = {"csv": ["orders_today.csv", "daily_extract.csv", "bank_feed.csv", "stock_levels.csv", "leads_export.csv", "sales.csv"],
         "xlsx": ["bank_statement.xlsx", "stock_report.xlsx", "payroll.xlsx", "price_list.xlsx", "claims.xlsx", "orders.xlsx"],
         "pdf": ["remittance.pdf", "daily_report.pdf", "invoice_batch.pdf", "statement.pdf", "delivery_note.pdf"]}
WORDS = ["Overdue", "Urgent", "Rejected", "Final Notice", "Discrepancy", "Cancelled", "On Hold"]
THRESH = [100, 500, 1000, 2500, 5000, 10000]


def process_table(b, rng, ext, pv, fname):
    """Read a csv / xlsx with the right reader; optionally filter and write. Returns steps, request words, table var."""
    filt = rng.random() < 0.5
    outs = {"table": "data", "row_count": "row_count"} if filt else {"row_count": "row_count"}
    if ext == "csv":
        rd = [b.s("ooa.csv/read", f"Read {fname}", {"path": pv}, outs)]
    else:
        rd = [b.s("ooa.excel/open", f"Open {fname}", {"path": pv}),
              b.s("ooa.excel/get_all_cells", "Read the sheet", {}, outs),
              b.s("ooa.excel/close", "Close the workbook", {})]
    if filt:
        col, thr = rng.choice(COLS), rng.choice(THRESH)
        f = b.s("ooa.datatable/filter", f"Keep rows where {col} is over {thr}", {"table": "$data", "column": col, "operator": "gt", "value": thr},
                {"table": "big", "count": "big_count"})
        wr = b.s("ooa.csv/write", "Save them to a CSV", {"table": "$big", "path": b.inp("output_csv", "The CSV to write.")})
        lg = b.log("${row_count} rows read, ${big_count} with " + col + " over " + str(thr), "Log the counts")
        return (rd + [f, wr, lg], f"read it, keep the rows where {col} is over {thr}, save those to a CSV and log the counts",
                f"padho, {col} {thr} se zyada wali rows CSV me save karo aur counts log karo")
    return (rd + [b.log(fname + " arrived with ${row_count} rows", "Log the row count")], "read it and log how many rows it has",
            "padho aur kitni rows hain wo log karo")


def f_wait_file(B, rng):
    b = B()
    ext = rng.choice(["csv", "csv", "xlsx", "xlsx", "pdf"])
    fname = rng.choice(FILES[ext])
    folder = rng.choice(["Incoming", "Downloads", "SFTP Drop", "Inbound", "Bank Files", "Shared", "Exports"])
    mins = rng.choice([5, 10, 15, 20, 30, 45, 60])   # ooa.file/wait_for_file has a 3600 s time limit
    pv = b.inp("expected_file", f"Full path of {fname} in the {folder} folder.", ext=ext)
    wargs = {"path": pv, "timeout_seconds": mins * 60}
    if rng.random() < 0.4:
        wargs["stable_seconds"] = 10
    mode = rng.choice(["if", "if", "try"])
    if ext == "pdf":
        word = rng.choice(WORDS)
        rd = b.s("ooa.pdf/extract_text", f"Read {fname}", {"path": pv}, {"text": "text"})
        alert_who = person(rng)
        who, em = mail(b, rng, f"{fname} mentions {word}", f"{fname} contains {word}, please check.", "Alert someone", who=alert_who)
        clean = rng.random() < 0.5
        chk = b.if_(f"contains(lower($text), '{word.lower()}')", [em], f"If it mentions {word}",
                    [b.log(f"No {word} in {fname}", "Log that it is clean")] if clean else None)
        proc, pw = [rd, chk], f"read the PDF and if it mentions {word}, email {who}" + (", otherwise log that it is clean" if clean else "")
        hpw = f"PDF padho, usme {word} likha ho to {who} ko mail karo" + (", warna clean hai log karo" if clean else "")
    else:
        alert_who = None
        proc, pw, hpw = process_table(b, rng, ext, pv, fname)
    if rng.random() < 0.3:
        dst = rng.choice(PROCESSED)
        proc.append(b.s("ooa.file/move", f"Move it to {dst}", {"source": pv, "target": "${" + b.inp(fsnake(dst), f"The {dst} folder.")[1:] + "}\\" + fname}))
        pw += f", then move the file to {dst}"
        hpw += f", phir file {dst} folder me move karo"
    if mode == "if":
        wargs["fail_on_timeout"] = False
        wt = b.s("ooa.file/wait_for_file", f"Wait up to {mins} minutes for {fname}", wargs, {"found": "found"})
        if rng.random() < 0.5:
            who2, miss = mail(b, rng, f"{fname} did not arrive", f"{fname} was not in {folder} after {mins} minutes.", "Report the missing file",
                              who=other_person(rng, alert_who))
            els, ew = [miss], f"if it has not arrived after {mins} minutes, email {who2} instead"
            hew = f"{mins} minute me na aaye to {who2} ko mail karo"
        else:
            els, ew = [b.log(f"{fname} did not arrive within {mins} minutes", "Log the missing file", "warning")], f"if it does not arrive within {mins} minutes, log a warning"
            hew = f"{mins} minute me na aaye to warning log karo"
        steps = [wt, b.if_("$found", proc, "If the file arrived", els)]
    else:
        wt = b.s("ooa.file/wait_for_file", f"Wait up to {mins} minutes for {fname}", wargs)
        who2, miss = mail(b, rng, f"{fname} problem", "Could not process " + fname + ": ${error_message}", "Report the error",
                          who=other_person(rng, alert_who))
        steps = [b.try_([wt] + proc, [b.log("Failed: ${error_message}", "Log the error", "error"), miss], "Wait and process")]
        ew = f"if it never shows up or anything fails, log the error and email {who2}"
        hew = f"file na aaye ya kuch fail ho to error log karke {who2} ko mail karo"
    core = pick(rng, [f"wait up to {mins} minutes for {fname} to land in the {folder} folder; once it is there, {pw}; {ew}",
                      f"watch {folder} for {fname} (give it {mins} minutes max). When it arrives {pw}. {ew[0].upper() + ew[1:]}",
                      f"wait for {fname}, which drops into {folder} sometime in the morning - give it up to {mins} minutes, then {pw}, and {ew}"])
    hing = [f"{folder} me {fname} aane ka {mins} minute tak wait karo, aa jaye to {hpw}; {hew}"]
    return sty(core, rng, hing, COLS + WORDS + [folder, fname] + PROCESSED), b.flow(f"Wait for {fname} and process it", steps)


# ---------------------------------------------------------- 4. per-file try / catch, move failures to Errors, notify

def f_per_file_errors(B, rng):
    b = B()
    ext = rng.choice(["csv", "xlsx", "pdf"])
    src = rng.choice(["Incoming", "Inbound", "Uploads", "Daily Files", "To Process", "Vendor Docs", "Statements", "Claims"])
    err = rng.choice(ERRORS)
    sv = b.inp(fsnake(src), f"The {src} folder.")
    ev = b.inp(fsnake(err), f"The {err} folder.")
    summary = rng.random() < 0.5
    lst = b.s("ooa.file/list", f"List the {EXT_SAY[ext]} files", {"folder": sv, "pattern": f"*.{ext}"},
              {"files": "files", "count": "file_count"} if summary else {"files": "files"})
    if ext == "csv":
        body = [b.s("ooa.csv/read", "Read the CSV", {"path": "$file"}, {"table": "data"}),
                b.s("ooa.csv/write", "Append its rows to the master CSV", {"table": "$data", "path": b.inp("master_csv", "The master CSV file."), "append": True})]
        doing = "append its rows to the master CSV"
        hdoing = "uski rows master CSV me append karo"
    elif ext == "xlsx":
        # the workbook is closed in a finally, so a failed read never leaves it open (and locked) when the catch moves it
        rd = {"id": "", "action": "core/try", "description": "Read it, always closing the workbook",
              "args": {}, "children": [b.s("ooa.excel/get_all_cells", "Read the sheet", {}, {"table": "data"})],
              "finally": [b.s("ooa.excel/close", "Close the workbook", {})]}
        body = [b.s("ooa.excel/open", "Open the workbook", {"path": "$file"}), rd,
                b.s("ooa.csv/write", "Append its rows to the master CSV", {"table": "$data", "path": b.inp("master_csv", "The master CSV file."), "append": True})]
        doing = "read the sheet and append the rows to the master CSV"
        hdoing = "sheet padho aur rows master CSV me append karo"
    else:
        body = [b.s("ooa.pdf/extract_text", "Read the PDF text", {"path": "$file"}, {"text": "text"}),
                b.s("ooa.file/write_text", "Add the text to the summary file", {"path": b.inp("summary_txt", "The summary text file."),
                                                                                "text": "== ${file} ==\n${text}\n", "append": True})]
        doing = "pull out the text and add it to the summary text file"
        hdoing = "text nikalo aur summary text file me jodo"
    done_w = hdone = ""
    if rng.random() < 0.4:
        pr = rng.choice(PROCESSED)
        body.append(b.s("ooa.file/move", f"Move it to {pr}", {"source": "$file", "target": "${" + b.inp(fsnake(pr), f"The {pr} folder.")[1:] + "}\\${file_name}"}))
        done_w = f", move it to {pr} when done"
        hdone = f", ho jaye to {pr} folder me move karo"
    lg_bad = b.log("Could not process ${file}: ${error_message}", "Log the bad file", "warning")
    mv_bad = b.s("ooa.file/move", f"Move it to {err}", {"source": "$file", "target": "${" + ev[1:] + "}\\${file_name}"})
    remember = b.s("ooa.list/add_item", "Remember the failed file", {"list": "$failed", "item": "$file_name"}, {"list": "failed"})
    catch = [lg_bad, mv_bad, remember] if rng.random() < 0.5 else [mv_bad, remember, lg_bad]
    init = setv(b, "failed", [], "No failures yet", "List")
    lp = b.loop("$files", "file", [file_name_of(b, "$file"), b.try_(body, catch, "Process the file")], f"For each {EXT_SAY[ext]} file", "String")
    steps = [lst, init, lp] if rng.random() < 0.5 else [init, lst, lp]
    steps.append(b.s("ooa.list/size", "Count the failures", {"list": "$failed"}, {"count": "failed_count"}))
    if summary:
        steps.append(b.log("${file_count} files, ${failed_count} failed", "Log the totals"))
    note = rng.choice(["mail", "mail", "mail_names", "log"])
    if note == "mail":
        who, em = mail(b, rng, f"Files moved to {err}", "${failed_count} of the " + src + " files failed and were moved to " + err + ".",
                       "Tell someone about the failures")
        steps.append(b.if_("$failed_count > 0", [em], "If any file failed"))
        nw = f"if any failed, email {who} how many"
        hnw = f"koi fail ho to {who} ko count mail karo"
    elif note == "mail_names":
        join = b.s("ooa.list/join", "List the failed files", {"list": "$failed", "separator": "\n"}, {"text": "failed_names"})
        who, em = mail(b, rng, f"Files moved to {err}", "These " + src + " files failed and were moved to " + err + ":\n${failed_names}",
                       "Send the list of failed files")
        steps.append(b.if_("$failed_count > 0", [join, em], "If any file failed"))
        nw = f"if there were failures, email {who} the names of the failed files"
        hnw = f"failures hon to {who} ko failed files ke naam mail karo"
    else:
        steps.append(b.if_("$failed_count > 0", [b.log("${failed_count} files failed", "Log the failure count", "error")], "If any file failed",
                           [b.log("All files processed", "Log success")]))
        nw = "at the end log an error with the failure count if any failed, otherwise log that all went fine"
        hnw = "end me koi fail ho to count ke saath error log karo, warna sab theek log karo"
    if summary:
        nw = "log the totals (files and failures), and " + nw
        hnw = "totals (files aur failures) log karo, aur " + hnw
    core = pick(rng, [f"for each {EXT_SAY[ext]} file in {src}, {doing}{done_w}. If a file gives an error, log it, move that file to the {err} folder and carry on with the rest; {nw}",
                      f"go through the {ext} files in {src} one by one and {doing}{done_w}; any file that fails should be moved to {err} with the error logged, without stopping the run. {nw[0].upper() + nw[1:]}",
                      f"process every {ext} in the {src} folder ({doing}{done_w}). Wrap each file in error handling: on failure log it, move the file to {err}, count it and continue. Finally, {nw}"])
    hing = [f"{src} ki har {ext} file ko process karo ({hdoing}{hdone}), error aaye to file {err} folder me move karo aur log karo, baaki chalne do; {hnw}"]
    return sty(core, rng, hing, [src, err] + PROCESSED), b.flow(f"Process {src} files, move failures to {err}", steps)


# ------------------------------------------------------------------- 5. batch of downloads, collect the failures

def f_batch_downloads(B, rng):
    b = B()
    ucol = rng.choice(["URL", "Link", "Download Link", "File URL"])
    ncol = rng.choice(["File Name", "Report", "Name", "Document"])
    src_ext = rng.choice(["csv", "xlsx"])
    lst_name = rng.choice(["download list", "reports list", "links sheet", "feed list", "documents list"])
    lv = b.inp("list_file", f"The {lst_name} ({src_ext}).", ext=src_ext)
    if src_ext == "csv":
        rd = [b.s("ooa.csv/read", f"Read the {lst_name}", {"path": lv}, {"table": "links"})]
    else:
        rd = [b.s("ooa.excel/open", f"Open the {lst_name}", {"path": lv}),
              b.s("ooa.excel/get_all_cells", "Read the sheet", {}, {"table": "links"}),
              b.s("ooa.excel/close", "Close the workbook", {})]
    rec = b.s("ooa.datatable/to_records", "Turn the rows into records", {"table": "$links"}, {"records": "rows"})
    folder = rng.choice(["Downloads", "Reports", "Statements", "Feeds", "Incoming"])
    dv = b.inp(fsnake(folder), f"The {folder} folder.")
    log_saved = rng.random() < 0.6
    dl = b.s("ooa.rest/download_file", "Download the file", {"url": rowref(ucol), "path": "${" + dv[1:] + "}\\" + rowref(ncol)},
             {"path": "saved"} if log_saved else None)
    rt = ""
    if rng.random() < 0.5:
        n, w = rng.choice([2, 3]), rng.choice(WAITS[:4])
        b.retry(dl, n, ms(w))
        rt = f" (retry each one up to {n} times, {w[0]} apart)"
    body = [dl]
    if log_saved:
        body.append(b.log("Saved ${saved}", "Log the saved file"))
    catch = [b.log(rowref(ncol) + " failed: ${error_message}", "Log the failed download", "warning"),
             b.s("ooa.list/add_item", "Remember it failed", {"list": "$failed", "item": rowref(ncol)}, {"list": "failed"})]
    init = setv(b, "failed", [], "No failures yet", "List")
    lp = b.loop("$rows", "row", [b.try_(body, catch, "Try the download")], "For each row", "Dictionary")
    size = b.s("ooa.list/size", "Count the failures", {"list": "$failed"}, {"count": "failed_count"})
    join = b.s("ooa.list/join", "List the failed names", {"list": "$failed", "separator": ", "}, {"text": "failed_names"})
    who, em = mail(b, rng, "Downloads that failed", "${failed_count} downloads failed: ${failed_names}", "Email the failures")
    els = [b.log("All files downloaded", "Log success")] if rng.random() < 0.5 else None
    steps = rd + [rec, init, lp, size, b.if_("$failed_count > 0", [join, em], "If any download failed", els)]
    ew = " (otherwise just log that all went fine)" if els else ""
    core = pick(rng, [f"read the {lst_name} ({EXT_SAY[src_ext]}) and for every row download the file at the {ucol} column into {folder}, saved as the {ncol} value{rt}. If a download fails, log it and move on. At the end, if anything failed, email {who} the {ncol} values that failed{ew}",
                      f"our {lst_name} {src_ext} has a {ucol} and a {ncol} column - download each link to the {folder} folder named after {ncol}{rt}, skip and log the ones that error, and send {who} a list of failures if there were any{ew}",
                      f"bulk download: rows in the {lst_name} {'spreadsheet' if src_ext == 'xlsx' else 'CSV'} give {ucol} and {ncol}. Save each into {folder}{rt}, keep going when one breaks, collect the {ncol} values that failed and email them to {who} only if the list is not empty{ew}"])
    hing = [f"{lst_name} me har row ka {ucol} download karke {folder} me {ncol} naam se save karo, fail ho to log karke aage badho, end me failed wale {who} ko mail karo"]
    return sty(core, rng, hing, [ucol, ncol, folder]), b.flow("Download a list of files and report failures", steps)


# -------------------------------------------------------------------------- 6. ping servers from a text file

def f_ping_servers(B, rng):
    b = B()
    txt = rng.choice(["servers.txt", "hosts.txt", "machines.txt", "server_list.txt", "branch_routers.txt", "app_servers.txt"])
    out = rng.choice(["server_status.csv", "status.csv", "ping_results.csv", "uptime.csv", "health_check.csv"])
    tv = b.inp("server_list", f"{txt}, one server per line.", ext="txt")
    ov = b.inp("status_csv", f"The {out} file to write.")
    rd = b.s("ooa.file/read_text", f"Read {txt}", {"path": tv}, {"text": "server_text"})
    sp = b.s("ooa.string/split", "One server per line", {"text": "$server_text", "delimiter": "\n", "remove_empty": True, "trim_items": True},
             {"items": "servers"})
    count_down = rng.random() < 0.5
    use_ping = rng.random() < 0.7
    with_ms = use_ping and rng.random() < 0.4
    table = rng.random() < 0.7
    pc = rng.choice([1, 2, 3, 4])

    def rec(status):
        if table:
            item = {"Server": "$server", "Status": status}
            if with_ms:
                item["Response ms"] = "$response_ms" if status == "Up" else ""
            return b.s("ooa.list/add_item", f"Add {status}", {"list": "$results", "item": item}, {"list": "results"})
        line = "${server}," + status + ((",${response_ms}" if status == "Up" else ",") if with_ms else "") + "\n"
        return b.s("ooa.file/write_text", f"Write {status}", {"path": ov, "text": line, "append": True})
    up = [rec("Up")]
    down = [rec("Down")]
    if count_down:
        down.append(b.s("ooa.list/add_item", "Remember the down server", {"list": "$down_servers", "item": "$server"}, {"list": "down_servers"}))
    if rng.random() < 0.4:
        down.append(b.log("${server} is not responding", "Log the down server", "warning"))
    if use_ping:
        outs = {"reachable": "reachable"}
        if with_ms:
            outs["response_ms"] = "response_ms"
        ping = b.s("ooa.network/ping", "Ping the server", {"host": "$server", "count": pc}, outs)
        body = [ping, b.if_("$reachable", up, "If it answered", down)]
        how = pick(rng, [f"ping every server ({pc} {'ping' if pc == 1 else 'pings'} each)", f"ping each server {'once' if pc == 1 else str(pc) + ' times'}"])
    else:
        body = [b.if_({"condition": "ooa.network/host_reachable", "args": {"host": "$server", "timeout_ms": 3000}}, up, "If it is reachable", down)]
        how = pick(rng, ["check whether each server is reachable (3 second timeout)", "test if every server can be reached, with a 3 second timeout"])
    steps = [rd, sp]
    if count_down:
        steps.append(setv(b, "down_servers", [], "No servers down yet", "List"))
    hdr = "Server,Status" + (",Response ms" if with_ms else "")
    if table:
        steps.append(setv(b, "results", [], "Start an empty result list", "List"))
    else:
        steps.append(b.s("ooa.file/write_text", "Write the header", {"path": ov, "text": hdr + "\n"}))
    steps.append(b.loop("$servers", "server", body, "For each server", "String"))
    if table:
        steps += [b.s("ooa.datatable/from_records", "Make a table", {"records": "$results"}, {"table": "status_table"}),
                  b.s("ooa.csv/write", f"Write {out}", {"table": "$status_table", "path": ov})]
    if count_down:
        steps.append(b.s("ooa.list/size", "Count the down servers", {"list": "$down_servers"}, {"count": "down_count"}))
    cols = "Server, Status and Response ms" if with_ms else "Server and Status"
    tail = htail = ""
    if count_down:
        if rng.random() < 0.6:
            who, em = mail(b, rng, "Servers down", "${down_count} servers did not respond. See " + out + ".", "Alert about down servers",
                           [ov])
            steps.append(b.if_("$down_count > 0", [em], "If any server is down"))
            tail = f" If any are down, email {who} the CSV."
            htail = f" Koi down ho to {who} ko CSV mail karo."
        else:
            steps.append(b.if_("$down_count > 0", [b.log("${down_count} servers are down", "Log the count", "error")], "If any server is down",
                               [b.log("All servers are up", "Log all clear")]))
            tail = " Finally log how many are down, or that all are up."
            htail = " End me kitne down hain log karo, ya sab up hain."
    core = pick(rng, [f"read {txt} (one server name per line), {how}, and write Up or Down per server to {out} with columns {cols}.{tail}",
                      f"health check: take the list of servers in {txt}, {how} and record Up/Down in {out} ({cols}).{tail}",
                      f"for the hosts listed in {txt}, {how}; save the results to {out} with columns {cols} (Status is Up if it answered, Down if not).{tail}"])
    hhow = (f"{'ek' if pc == 1 else pc} baar ping karo" if use_ping else "check karo reachable hai ya nahi (3 second timeout)")
    hing = [f"{txt} me jo servers hain unko {hhow}, har server ka Up ya Down {out} me likho, columns {cols.replace(' and ', ' aur ')}.{htail}"]
    return sty(core, rng, hing, ["Server", "Status", "Response ms", "Up", "Down"]), b.flow("Ping the servers and write their status", steps)


# --------------------------------------------------------- 7. wait for a server to be reachable, then run the job

def f_wait_host(B, rng):
    b = B()
    n, w = rng.choice(TRIES + [8, 10]), rng.choice(DELAY_WAITS)
    full, short, ext = rng.choice(REPORTS)
    job = rng.choice(["copy", "upload", "sftp", "folder"])
    # the server and the port fit the job: file shares (SMB 445) for copies, SFTP (22) for uploads by SFTP, a web
    # server (443) for HTTP uploads
    srv, port = rng.choice({"copy": [("the file server", 445), ("the backup server", 445), ("the NAS", 445), ("the archive server", 445)],
                            "folder": [("the file server", 445), ("the backup server", 445), ("the NAS", 445)],
                            "sftp": [("the SFTP server", 22), ("the partner SFTP server", 22), ("the bank's SFTP server", 22)],
                            "upload": [("the reporting server", 443), ("the document server", 443), ("the web portal server", 443)]}[job])
    hv = b.inp("server_host", f"Host name of {srv}.")
    mode = rng.choice(["reach", "reach", "port", "ping"])
    Srv = srv[0].upper() + srv[1:]
    pre_check = []
    if mode == "port":
        cond = {"condition": "ooa.network/port_open", "args": {"host": hv, "port": port}}
        chk = f"{srv} answers on port {port}"
        hchk = f"{srv[4:]} port {port} pe jawab de raha hai"
    elif mode == "ping":
        pre_check = [b.s("ooa.network/ping", "Ping the server", {"host": hv}, {"reachable": "reachable"})]
        cond = "$reachable"
        chk = f"{srv} answers a ping"
        hchk = f"{srv[4:]} ping ka jawab de raha hai"
    else:
        cond = {"condition": "ooa.network/host_reachable", "args": {"host": hv}}
        chk = f"{srv} is reachable"
        hchk = f"{srv[4:]} reachable hai"
    log_ok = rng.random() < 0.6
    pre_job, post_job, lits = [], [], []
    if job == "copy":
        src = b.inp("report_file", f"The {short} file.", ext=ext)
        b.inp("server_folder", f"Folder on {srv} where the file goes.")
        pre_job = [file_name_of(b, src)]
        act = b.s("ooa.file/copy", f"Copy the {short} to {srv}", {"source": src, "target": "${server_folder}\\${file_name}"},
                  {"path": "copied"} if log_ok else None)
        okl = b.log("Copied to ${copied}", "Log the copy")
        what = f"copy {full} to it"
        hwhat = f"{short} ko us pe copy karo"
    elif job == "folder":
        src = rng.choice(["Reports", "Exports", "Month End", "Payroll", "Scans", "Timesheets"])
        act = b.s("ooa.file/copy", f"Copy the files in the {src} folder to {srv}",
                  {"source": b.inp(fsnake(src), f"The {src} folder."), "pattern": "*",
                   "target": b.inp("server_folder", f"Folder on {srv} that receives the files.")},
                  {"count": "copied_count"} if log_ok else None)
        okl = b.log("Copied ${copied_count} files", "Log how many files were copied")
        what = pick(rng, [f"copy all the files in the {src} folder onto it", f"copy everything in the {src} folder to it"])
        short = f"{src} folder"
        hwhat = f"{src} folder ki saari files us pe copy karo"
    elif job == "sftp":
        pre_job = [b.s("ooa.file_transfer/connect", f"Connect to {srv}",
                       {"protocol": "sftp", "host": hv, "user": b.inp("sftp_user", "SFTP user name."),
                        "password": b.inp("sftp_password", "SFTP password from the vault.", "Credential")})]
        lf = b.inp("report_file", f"The {short} file.", ext=ext)
        rpre, rp, into = remote_target(b, rng, lf, short)
        pre_job += rpre
        act = b.s("ooa.file_transfer/upload", f"Upload the {short}", {"local_path": lf, "remote_path": rp})
        post_job = [b.s("ooa.file_transfer/disconnect", "Disconnect", {})]
        okl = b.log(f"Uploaded the {short}", "Log the upload")
        what = f"connect by SFTP and upload {full}" + (f" into {into}" if into else "")
        hwhat = f"SFTP se connect karke {short}" + (f" {into} me" if into else "") + " upload karo"
        lits.append(into)
    else:
        act = b.s("ooa.rest/upload_file", f"Upload the {short}", {"url": b.inp("upload_url", f"Upload address on {srv}."),
                                                                  "path": b.inp("report_file", f"The {short} file.", ext=ext)})
        okl = b.log(f"Uploaded the {short}", "Log the upload")
        what = f"upload {full} to it"
        hwhat = f"{short} us pe upload karo"
    flag = rng.random() < 0.6
    yes = pre_job + [act] + post_job + ([okl] if log_ok else []) +         ([setv(b, "done", True, "Remember that it worked", "Boolean")] if flag else []) + [b.s("core/break", "Stop checking", {})]
    no = [b.if_(f"$attempt < {n - 1}", [wait_step(b, w)], "If there is another check left")]
    if rng.random() < 0.75:
        no.insert(0, b.log(f"{Srv} is not reachable yet", "Log the check", "warning"))
    lp = times_loop(b, n, pre_check + [b.if_(cond, yes, f"If {chk}", no)], f"Check up to {n} times")
    steps = ([setv(b, "done", False, "Not done yet", "Boolean")] if flag else []) + [lp]
    tail = htail = ""
    if flag:
        if rng.random() < 0.65:
            who, em = mail(b, rng, f"{Srv} is down", f"Could not reach {srv} after {n} checks, the {short} was not sent.", "Report it")
            steps.append(b.if_("not $done", [em], f"If {srv} never came up"))
            tail = f" If it is still down after {n} checks, email {who}."
            htail = f" {n} checks ke baad bhi down ho to {who} ko mail karo."
        else:
            steps.append(b.if_("not $done", [b.log(f"{Srv} stayed down, the {short} was not sent", "Log the failure", "error")],
                               f"If {srv} never came up"))
            tail = f" If it never comes up, log an error."
            htail = " Kabhi up na ho to error log karo."
    lw = " and log it" if log_ok else ""
    core = pick(rng, [f"check whether {chk}; if so, {what}{lw}. If not, wait {w[0]} and check again, up to {n} times.{tail}",
                      f"wait until {chk} (check every {w[0]}, at most {n} times), then {what}{lw}.{tail}",
                      f"before sending the {short}, make sure {chk} - retry the check up to {n} times with {w[0]} in between - and as soon as it is up, {what}{lw}.{tail}"])
    hing = [f"pehle check karo ki {hchk} ya nahi, nahi hai to {w[0]} ruk ke dobara check karo ({n} baar tak), up ho jaye to {hwhat}{' aur log karo' if log_ok else ''}.{htail}"]
    return sty(core, rng, hing, lits + ["Reports", "Exports", "Month End", "Payroll", "Scans", "Timesheets"]),         b.flow(f"Wait for {srv} then send the {short}", steps)


# ------------------------------------ 8. copy to a network share (\\server\share UNC path from the request), retried

UNC = "\\" * 2                                     # the leading double backslash of a \\server\share path
SHARE_PATHS = [UNC + p for p in (r"fileserver01\Finance\Reports", r"nas01\shared\daily", r"HO-FS\Accounts\Month End",
                                 r"backup01\exports", r"fs02\Audit\2026", r"srv-files\Payroll\Uploads",
                                 r"corp-nas\Sales\Daily Reports", r"fs01\finance", r"branch-fs\Reports\Weekly",
                                 r"dc-share\Operations\Stock", r"nas-backup\reports\archive", r"accts-srv\Payables\Outgoing",
                                 r"filesrv\HR\Payroll", r"nas02\Logistics\Dispatch")]
MIN_WAITS = [("1 minute", 1, "minutes"), ("2 minutes", 2, "minutes"), ("3 minutes", 3, "minutes"), ("5 minutes", 5, "minutes"),
             ("10 minutes", 10, "minutes"), ("15 minutes", 15, "minutes")]


def f_share_copy(B, rng):
    b = B()
    full, short, ext = rng.choice(REPORTS)
    share = rng.choice(SHARE_PATHS)
    named = rng.random() < 0.5
    fn = short.replace(" ", "_").lower() + "." + ext
    src = b.inp("report_file", f"Path of {fn}." if named else f"The {short} file.", ext=ext)
    pre = []
    if named:
        tgt, said = share + "\\" + fn, fn
    else:
        pre.append(file_name_of(b, src))
        tgt, said = share + "\\${file_name}", full
    cargs = {"source": src, "target": tgt}
    ow = ""
    if rng.random() < 0.3:
        cargs["overwrite"] = True
        ow = pick(rng, [" (overwrite it if it is already there)", ", replacing any older copy", " and overwrite the old one"])
    log_ok = rng.random() < 0.6
    notify = rng.random() < 0.4
    loop_mode = rng.random() < 0.4
    who = None
    if loop_mode:
        n, w = rng.choice(TRIES), rng.choice(DELAY_WAITS)
        cp = b.s("ooa.file/copy", f"Copy the {short} to the share", cargs, {"path": "copied"} if log_ok else None)
        tch = [cp, setv(b, "done", True, "Remember that it worked", "Boolean")]
        if log_ok:
            tch.append(b.log("Copied to ${copied}", "Log where it was copied"))
        tch.append(b.s("core/break", "Stop retrying", {}))
        catch = [b.log("Copy attempt failed: ${error_message}", "Log the failed attempt", "warning"),
                 b.if_(f"$attempt < {n - 1}", [wait_step(b, w, f"Wait {w[0]} before the next try")], "If there is another try left")]
        lp = times_loop(b, n, [b.try_(tch, catch, "Try the copy")], f"Try up to {n} times")
        fail = [b.log(f"Could not copy the {short} to {share} after {n} attempts", "Log the final failure", "error")]
        if notify:
            who, em = mail(b, rng, f"{short.capitalize()} not copied", f"The {short} could not be copied to {share} after {n} attempts.",
                           "Tell someone it failed")
            fail.append(em)
        body = pre + [setv(b, "done", False, "Nothing has worked yet", "Boolean"), lp,
                      b.if_("not $done", fail, f"If all {n} attempts failed")]
        rt = pick(rng, [f"try it up to {n} times, waiting {w[0]} after each failed attempt (log each failure)",
                        f"make up to {n} attempts with a {w[0]} pause between them, logging every failed one"])
        hrt = f"{n} baar tak try karo, har fail ke baad {w[0]} ruko"
    else:
        n, w = rng.choice(TRIES), rng.choice(MIN_WAITS)
        cp = b.retry(b.s("ooa.file/copy", f"Copy the {short} to the share", cargs, {"path": "copied"} if log_ok else None), n, ms(w))
        tch = [cp] + ([b.log("Copied to ${copied}", "Log where it was copied")] if log_ok else [])
        catch = [b.log(f"Could not copy the {short} to {share} after {n} retries: " + "${error_message}", "Log the final failure", "error")]
        if notify:
            who, em = mail(b, rng, f"{short.capitalize()} not copied", "The copy to " + share + " failed: ${error_message}",
                           "Tell someone it failed")
            catch.append(em)
        body = pre + [b.try_(tch, catch, "Copy, with retries")]
        rt = pick(rng, [f"if the copy fails, try again up to {n} times, waiting {w[0]} between tries",
                        f"try again up to {n} times, wait {w[0]} each time, if the share is not available",
                        f"retry up to {n} times with a {w[0]} wait when it fails"])
        hrt = f"fail ho to {n} baar dobara try karo, har baar {w[0]} wait"
    fw = "log an error" + (f" and email {who}" if who else "")
    lw = pick(rng, [", and log the new path when it works", "; log where it was copied"]) if log_ok else ""
    check = rng.random() < 0.3
    cw = ""
    steps = body
    if check:
        steps = [b.if_({"condition": "ooa.file/exists", "args": {"path": src}}, body, "If the file is there",
                       [b.log(f"The {short} file is missing, nothing copied", "Log the missing file", "error")])]
        cw = pick(rng, [" First check that the file exists; if it is missing, log an error and stop.",
                        " If the source file is not there at all, just log an error."])
    core = pick(rng, [f"copy {said} to {share}{ow}{lw}. {rt[0].upper() + rt[1:]}; if it still fails after that, {fw}.{cw}",
                      f"copy {said} to the network share {share}{ow} - {rt} - and if every try fails, {fw}{lw}.{cw}",
                      f"put {said} on {share}{ow}. The share drops out sometimes, so {rt}. On final failure {fw}{lw}.{cw}"])
    hing = [f"{said} ko {share} pe copy karo{lw and ', path log karo'}, {hrt}, phir bhi na ho to error log karo"
            + (f" aur {who} ko mail karo" if who else "") + ("" if not check else ", file hi na ho to error log karke ruk jao")]
    if ow:
        hing = [h + ", purani file overwrite kar do" for h in hing]
    return sty(core, rng, hing, [share, fn]), b.flow(f"Copy the {short} to the network share with retries", steps)


# ------------------------- 9. copy every file of a type to a \\server\share path, each copy retried, failures reported

SRC_FOLDERS = ["Reports", "Exports", "Month End", "Payroll", "Scans", "Invoices", "Statements", "Outgoing", "Daily Files"]


def f_share_copy_batch(B, rng):
    b = B()
    ext = rng.choice(["pdf", "xlsx", "csv"])
    src = rng.choice(SRC_FOLDERS)
    share = rng.choice(SHARE_PATHS)
    n, w = rng.choice(TRIES), rng.choice(MIN_WAITS)
    sv = b.inp(fsnake(src), f"The {src} folder.")
    lst = b.s("ooa.file/list", f"List the {EXT_SAY[ext]} files in {src}", {"folder": sv, "pattern": f"*.{ext}"}, {"files": "files"})
    log_ok = rng.random() < 0.5
    cp = b.retry(b.s("ooa.file/copy", "Copy the file to the share", {"source": "$file", "target": share + "\\${file_name}"},
                     {"path": "copied"} if log_ok else None), n, ms(w))
    tch = [cp] + ([b.log("Copied ${file_name} to ${copied}", "Log the copy")] if log_ok else [])
    catch = [b.log("Could not copy ${file_name} to " + share + " after " + str(n) + " tries: ${error_message}",
                   "Log the final failure", "error"),
             b.s("ooa.list/add_item", "Remember the failed file", {"list": "$failed", "item": "$file_name"}, {"list": "failed"})]
    init = setv(b, "failed", [], "No failures yet", "List")
    lp = b.loop("$files", "file", [file_name_of(b, "$file"), b.try_(tch, catch, "Copy it, with retries")],
                f"For each {EXT_SAY[ext]} file", "String")
    size = b.s("ooa.list/size", "Count the failures", {"list": "$failed"}, {"count": "failed_count"})
    steps = [lst, init, lp, size]
    if rng.random() < 0.55:
        join = b.s("ooa.list/join", "List the failed files", {"list": "$failed", "separator": ", "}, {"text": "failed_names"})
        who, em = mail(b, rng, "Files not copied to the share", "These files could not be copied to " + share + ": ${failed_names}",
                       "Email the failed files")
        steps.append(b.if_("$failed_count > 0", [join, em], "If any copy failed"))
        tail = pick(rng, [f"at the end, if any file could not be copied, email {who} their names",
                          f"then email {who} the names of the files that never made it, if there are any"])
        htail = f"end me jo copy nahi hui unke naam {who} ko mail karo"
    else:
        els = [b.log("All files copied", "Log success")] if rng.random() < 0.5 else None
        steps.append(b.if_("$failed_count > 0", [b.log("${failed_count} files could not be copied", "Log the failure count", "error")],
                           "If any copy failed", els))
        tail = "at the end log an error with how many failed" + (", or that all were copied" if els else "")
        htail = "end me kitni fail hui uska error log karo" + (", sab ho gayi to bhi log karo" if els else "")
    lw = ", logging each copied file" if log_ok else ""
    core = pick(rng, [f"copy every {ext} file in the {src} folder to {share}{lw}. If a copy fails, try again up to {n} times, waiting {w[0]} between tries; if it still fails, log an error for that file and go on with the next; {tail}",
                      f"copy all the {EXT_SAY[ext]} files from {src} onto the network share {share}{lw} - the share is flaky, so retry each copy up to {n} times with a {w[0]} wait. Log an error for any file that still fails and keep going, {tail}",
                      f"for each {ext} in {src}, copy it to {share}{lw}; on failure try again up to {n} times, wait {w[0]} each time, and on final failure log an error and move on; {tail}"])
    hing = [f"{src} folder ki saari {ext} files {share} pe copy karo, fail ho to {n} baar dobara try karo {w[0]} ruk ke, phir bhi na ho to error log karke agli file pe jao; {htail}"]
    return sty(core, rng, hing, [share, src, EXT_SAY[ext], ext]), b.flow(f"Copy the {src} {ext} files to the network share", steps)


FAMILIES = {
    "step_retry": (f_step_retry, 1.2),
    "retry_loop": (f_retry_loop, 1.2),
    "wait_file": (f_wait_file, 1.0),
    "per_file_errors": (f_per_file_errors, 1.1),
    "batch_downloads": (f_batch_downloads, 0.9),
    "ping_servers": (f_ping_servers, 1.0),
    "wait_host": (f_wait_host, 0.8),
    "share_copy": (f_share_copy, 1.2),
    "share_copy_batch": (f_share_copy_batch, 0.9),
}
