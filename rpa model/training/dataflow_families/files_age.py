"""Backups and clean-ups by age, zip variety, and content-based moves.

Teaches:
  - zip FIRST, then delete the old ORIGINALS (the source folder with a pattern + age, or the loop items of a listing),
    never the zip that was just made;
  - a zip name built from today's date (datetime/now + datetime/format) inside a backup folder input, so runs on
    different days write different zips; when the originals are deleted after zipping, the dated zip is written with
    add_to_existing (a same-day rerun keeps what the first run archived instead of replacing that zip, the only copy
    of the files it deleted); zipping one file, a whole folder, or only the files matching a pattern;
  - keeping only the newest N backups (list sorted newest first, loop with an index, delete from position N on);
  - "older than N days" as a real test: a file/list filter, ooa.file/date_is inside the loop, or a cut-off date
    (now - N days) compared with ooa.datetime/is_before on the file's modified date;
  - archive exactly the old files into a dated zip, then delete exactly those files (loop over the listed old files);
  - move old files into Year\\Month folders built from each file's modified date (get_info + get_part / format,
    folder/create, get_name, move to <folder>\\<name> with keep_both);
  - write a CSV report of the old files BEFORE deleting them;
  - for each PDF, read it with the reader that fits (OCR for scans), and if the text has a word (whole word, ignore
    case) move it to <folder>\\<file name>.

No schedule wording (these flows build no trigger); folder names, words and patterns are kept verbatim in the request
(no typos on literals)."""
import re

from gen_targeted import DAYS, pick, style, fsnake, person
from dataflow_families import format_phrases as FP   # OOA_DISJOINT_FORMATS (off: not read)

# ------------------------------------------------------------------------------------------------------------ wording

LITS = {"Logs", "Exports", "Temp", "Reports", "Backups", "Archive", "Backup", "Old Logs", "Backups 2026", "Invoices",
        "Scans", "Incoming", "Statements", "Contracts", "Claims", "Receipts", "Overdue", "Urgent", "Cancelled",
        "Final Notice", "Confidential", "Disputed", "Duplicate", "Void", "Downloads", "Payroll", "Shared", "Processed",
        "Old Files", "Cold Storage", "History", "Zips", "Daily Backups", "Weekly Backups", "Snapshots", "Outbox",
        "Audit", "Timesheets", "Month End", "Vendor Docs", "Quotes", "Delivery Notes", "HR Documents"}
# the verbs that license a delete / move must survive style()'s typos too
VERBS = {"delete", "deleting", "deleted", "remove", "removing", "removed", "move", "moved", "moving", "archive",
         "clean up", "zip", "older", "newest", "latest", "Delete", "Remove", "Move", "Archive"}


def sty(core, rng, hing=None, lits=()):
    """style() with folder names, words, patterns and numbers kept exactly as written (no typos, no lower-casing)."""
    words = sorted(LITS | VERBS | {w for t in LOGS for w in t[1:]} | {x for x in lits if x}, key=len, reverse=True)
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9_])")
    keep = []

    def rep(m):
        keep.append(m.group(0))
        return f"§{len(keep) - 1}§"
    h = [pat.sub(rep, x) for x in hing] if hing else None
    r = style(pat.sub(rep, core), rng, h)
    return re.sub("§(\\d+)§", lambda m: keep[int(m.group(1))], r)


def ref(v):
    return "${" + v + "}"


def under(*parts):
    """A Windows path built from variables: ${a}\\${b}."""
    return "\\".join(ref(p) for p in parts)


# ------------------------------------------------------------------------------------------------------------ slots

SRCS = ["Logs", "Exports", "Temp", "Reports", "Downloads", "Payroll", "Shared", "Processed", "Audit", "Timesheets",
        "Month End", "Vendor Docs", "Quotes", "Delivery Notes", "HR Documents", "Invoices", "Scans"]
BACKUPS = ["Backup", "Archive", "Old Logs", "Backups 2026", "Zips", "Daily Backups", "Weekly Backups", "Snapshots",
           "Cold Storage", "History"]
LOGS = [("log", "log files", ".log files"), ("tmp", "temp files", ".tmp files"), ("bak", "backup files", ".bak files"),
        ("csv", "CSV exports", "old CSV exports"), ("txt", "text files", ".txt files"), ("pdf", "PDFs", "PDF files"),
        ("xlsx", "Excel files", "xlsx workbooks"), ("xml", "XML files", "xml files"), ("json", "json files", "JSON files")]
FILES1 = [("Monthly Report.xlsx", "xlsx", "monthly report workbook"), ("payroll.csv", "csv", "payroll CSV"),
          ("contract.pdf", "pdf", "contract PDF"), ("audit log.txt", "txt", "audit log text file"),
          ("stock.xlsx", "xlsx", "stock workbook"), ("ledger.csv", "csv", "ledger CSV export")]
DATE_FMTS = [(None, "today's date"), ("yyyy-MM-dd", "today's date as yyyy-MM-dd"), ("yyyyMMdd", "today's date (yyyyMMdd)"),
             ("dd-MM-yyyy", "the date in dd-MM-yyyy form"), (None, "the current date")]
LIST_NAMES = [("old_files", "file"), ("files", "f"), ("stale_files", "item"), ("old_ones", "old_file"),
              ("matches", "match")]
NEUTRAL_NAMES = [("files", "file"), ("files", "f"), ("all_files", "file"), ("matches", "match")]


def age_words(rng, d):
    return rng.choice([f"older than {d} days", f"more than {d} days old", f"not modified in the last {d} days",
                       f"last changed over {d} days ago"])


def stamp_steps(b, rng):
    """datetime/now + datetime/format -> (steps, stamp var, phrase)."""
    pat, said = rng.choice(DATE_FMTS)
    nv = rng.choice(["now", "today", "run_time"])
    sv = rng.choice(["stamp", "today_text", "date_text", "run_date"])
    fa = {"value": "$" + nv}
    if pat:
        fa["pattern"] = pat
    else:
        fa["standard"] = "ISO_LOCAL_DATE"
    fa["time_zone"] = "local"                 # today's date where the robot runs, not the UTC date
    return [b.s("ooa.datetime/now", "Get the current date and time", {}, {"value": nv}),
            b.s("ooa.datetime/format", "Format today's date for the zip name", fa, {"text": sv})], sv, said, pat


def old_listing(b, rng, sv, ext, what, d, how, iv=None, want_count=True):
    """List the files to act on. how: 'list' (older_than_days on file/list), 'date_is' or 'cutoff' (the test is done in
    the loop). Returns (pre steps, list step, list var, item var, count var, wrap) where wrap(body) puts the per-file
    test around the body."""
    # only a file/list with older_than_days really holds old files; an unfiltered listing gets neutral names
    L, I = rng.choice(LIST_NAMES if how == "list" else NEUTRAL_NAMES + ([(f"{ext}_files", f"{ext}_file")] if ext else []))
    args = {"folder": sv}
    if ext:
        args["pattern"] = f"*.{ext}"
    out = {"files": L}
    cnt = None
    if how == "list":
        args["older_than_days"] = d
        if want_count and rng.random() < 0.5:
            cnt = rng.choice(["old_count", "count", "n_old"])
            out["count"] = cnt
    lst = b.s("ooa.file/list", f"List the {what} older than {d} days" if how == "list" else f"List the {what}", args, out)
    pre = []
    X = "$" + I
    if how == "list":
        def wrap(body):
            return body
    elif how == "date_is":
        def wrap(body):
            cond = {"condition": "ooa.file/date_is", "args": {"path": X, "operator": "older_than_days", "days": d}}
            return [b.if_(cond, body, f"If it is older than {d} days")]
    else:
        nv = rng.choice(["now", "today"])
        cv = rng.choice(["cutoff", "cut_off", "oldest_kept"])
        pre = [b.s("ooa.datetime/now", "Get the current date and time", {}, {"value": nv}),
               b.s("ooa.datetime/subtract", f"Work out the date {d} days ago", {"value": "$" + nv, "amount": d, "unit": "days"},
                   {"result": cv})]
        iv = iv or rng.choice(["info", "details"])

        def wrap(body):
            cond = {"condition": "ooa.datetime/is_before", "args": {"value": f"${iv}.modified", "other": "$" + cv}}
            return [b.s("ooa.file/get_info", "Get the file details", {"path": X}, {"info": iv}),
                    b.if_(cond, body, f"If it was last changed before the cut-off")]
    return pre, lst, L, I, cnt, wrap


# ---------------------------------------------------------------------------------------- 1. zip, then delete the old

def f_zip_then_delete_old(B, rng):
    b = B()
    src = rng.choice(SRCS)
    dst = rng.choice([f for f in BACKUPS if f != src])
    ext, what, said = rng.choice(LOGS)
    days = rng.choice(DAYS)
    sv = b.inp(fsnake(src), f"The {src} folder.")
    dv = rng.choice([fsnake(dst), "backup_folder"])
    b.inp(dv, f"The {dst} folder where the zip goes.")
    # always a dated zip, and add_to_existing: the zip is the only copy of what this run deletes, so neither the next
    # day's run (new name) nor a same-day rerun (adds to the zip instead of replacing it) may destroy it. No
    # folder/create: ooa.file/zip creates the target's folder itself.
    steps = []
    st, stv, dsaid, dpat = stamp_steps(b, rng)
    steps += st
    target = under(dv) + "\\" + re.sub(r"\W+", "_", src) + "_" + ref(stv) + ".zip"
    ztxt = rng.choice([f" named with {dsaid}", f" (with {dsaid} in the zip name)"])
    zf = rng.choice(["zip_file", "backup_zip", "zip_path"])
    zout = {"path": zf}
    log_added = rng.random() < 0.5
    if log_added:
        zout["added"] = "zipped"
    zargs = {"source": sv, "target": target, "add_to_existing": True}
    steps.append(b.s("ooa.file/zip", f"Zip the {src} folder into {dst} (adding to today's zip if a rerun finds it)", zargs, zout))
    cnt_txt = "${zipped} files to " if log_added else ""
    zi = len(steps)
    if rng.random() < 0.5:
        # one step: delete with a pattern and an age, aimed at the SOURCE folder
        dvn = rng.choice(["deleted", "removed"])
        steps.append(b.s("ooa.file/delete", f"Delete {what} older than {days} days from {src}",
                         {"path": sv, "pattern": f"*.{ext}", "older_than_days": days}, {"deleted": dvn}))
        steps.append(b.log(f"Zipped {cnt_txt}{ref(zf)}; deleted {ref(dvn)} old {what}", "Log what was done"))
    else:
        # list the old files, then delete each one (the loop item, not the zip)
        L, I = rng.choice(LIST_NAMES)
        lst = b.s("ooa.file/list", f"Find the {what} older than {days} days",
                  {"folder": sv, "pattern": f"*.{ext}", "older_than_days": days}, {"files": L, "count": "old_count"})
        d = b.s("ooa.file/delete", "Delete the file", {"path": "$" + I})
        per = [d, b.log(f"Deleted {ref(I)}", "Log the deleted file")] if rng.random() < 0.6 else [d]
        lp = b.loop("$" + L, I, per, "For each old file", "String")
        steps += [lst, lp, b.log(f"Zipped {cnt_txt}{ref(zf)}; ${{old_count}} old {what} deleted", "Log the totals")]
    # sometimes: delete only once the zip is really there
    safe = rng.random() < 0.4
    if safe:
        chk = {"condition": "ooa.file/exists", "args": {"path": "$" + zf}}
        steps = steps[:zi] + [b.if_(chk, steps[zi:], "If the zip was made",
                                    [b.log(f"No zip in {dst}, nothing deleted", "Log the problem", "warning")])]
    stxt = rng.choice([" (only if the zip was really created)", ", but only once the zip exists"]) if safe else ""
    core = pick(rng, [f"zip the {src} folder into a backup in {dst}{ztxt}, then delete the {said} in {src} older than {days} days{stxt}",
                      f"back up {src} as a zip file in {dst}{ztxt} and after that remove {said} older than {days} days from {src}{stxt}",
                      f"first zip everything in {src} to {dst}{ztxt}; then clean up {src} by deleting {said} that are more than {days} days old{stxt}",
                      f"make a zip backup of the {src} folder in {dst}{ztxt}, then delete any {what} in {src} older than {days} days{stxt}"])
    hing = [f"{src} folder ko aaj ki date" + (f" ({dpat})" if dpat else "") + f" wale zip me {dst} me rakho, "
            f"phir {src} se {days} din se purani {ext} files delete kar do"]
    return sty(core, rng, None if safe else hing, [str(days)] + ([dpat] if dpat else [])), b.flow("Zip then delete old files", steps)


# --------------------------------------------------------------------------------- 2. PDFs that mention a word: move

WORDS = ["Overdue", "Urgent", "Cancelled", "Final Notice", "Confidential", "Disputed", "Duplicate", "Void"]


def f_pdf_word_move(B, rng):
    b = B()
    src = rng.choice(["Invoices", "Scans", "Incoming", "Statements", "Contracts", "Claims", "Receipts"])
    word = rng.choice(WORDS)
    dst = rng.choice([f"{src}\\{word}", word])
    scanned = rng.random() < 0.3
    sv = b.inp(fsnake(src), f"The {src} folder.")
    tv = rng.choice(["target_folder", "dest_folder", fsnake(word)])
    b.inp(tv, f"The {dst} folder.")
    L, I = rng.choice([("files", "file"), ("pdfs", "pdf"), ("pdf_files", "pdf_file"), ("docs", "doc")])
    X = "$" + I
    steps = []
    # the target is often a new subfolder: always make sure it exists before moving into it
    steps.append(b.s("ooa.folder/create", f"Make sure the {word} folder exists", {"path": "$" + tv}))
    steps.append(b.s("ooa.file/list", "List the PDFs", {"folder": sv, "pattern": "*.pdf"}, {"files": L}))
    txt = rng.choice(["text", "pdf_text", "content"])
    rd = (b.s("ooa.pdf/read_text_ocr", "Read the scanned PDF", {"path": X}, {"text": txt}) if scanned else
          b.s("ooa.pdf/extract_text", "Read the PDF text", {"path": X}, {"text": txt}))
    nv = rng.choice(["file_name", "name", "fname"])
    gn = b.s("ooa.file/get_name", "Get the file name", {"path": X}, {"name": nv})
    # overwrite only when the request asks to replace same-named files; otherwise keep both (or the default: stop)
    kk = rng.choice(["none", "none", "keep_both", "overwrite"])
    clash = "overwrite" if kk == "overwrite" else ("keep_both" if kk == "keep_both" or rng.random() < 0.6 else None)
    margs = {"source": X, "target": under(tv, nv)}
    if clash:
        margs[clash] = True
    mo = rng.choice(["moved_to", "new_path"])
    mv = b.s("ooa.file/move", f"Move it to {word}", margs, {"path": mo})
    cond = {"condition": "ooa.string/contains", "args": {"text": "$" + txt, "find": word, "ignore_case": True, "whole_word": True}}
    other = rng.random() < 0.3
    els = [b.log(f"{ref(I)} does not mention {word}, left in {src}", "Log the skipped file")] if other else None
    body = [rd, b.if_(cond, [gn, mv, b.log(f"Moved {ref(I)} to {ref(mo)}", "Log the move")], f"If it mentions {word}", els)]
    steps.append(b.loop("$" + L, I, body, "For each PDF", "String"))
    n = "scanned " if scanned else ""
    ctxt = rng.choice(["", "", " (as a whole word)"])
    ktxt = {"none": "", "keep_both": " and keep both if a file with that name is already there",
            "overwrite": " and replace any file with the same name"}[kk]
    core = pick(rng, [f"for every {n}PDF in {src}, read its text and if it contains the word {word}{ctxt}, move it to {dst}{ktxt}",
                      f"go through the {n}PDFs in the {src} folder; any that mention {word}{ctxt} should be moved to {dst}{ktxt}",
                      f"check each {n}pdf in {src} and move only the ones that say {word} into {dst}{ktxt}",
                      f"read all {n}PDF files in {src} one by one, and move a file to {dst} only if its text has {word} in it{ktxt}"])
    if other:
        core += rng.choice([", and log the ones that stay", "; log each file that is left where it is"])
    hing = [f"{src} ki har pdf padho, jisme {word} likha ho usko {dst} me move kar do"] if not other and kk == "none" else None
    return sty(core, rng, hing, [word, dst]), b.flow(f"Move PDFs that mention {word}", steps)


# ------------------------------------------------------------------------------------------- 3. zip backups, varied

def f_zip_backup(B, rng):
    b = B()
    kind = rng.choice(["folder", "file", "pattern", "pattern"])
    dst = rng.choice(BACKUPS)
    dv = rng.choice([fsnake(dst), "backup_folder", "zip_folder"])
    b.inp(dv, f"The {dst} folder for the zip.")
    steps = []
    lits = []
    if kind == "file":
        fname, ext, fsaid = rng.choice(FILES1)
        srcv = rng.choice(["source_file", "file_path", re.sub(r"\W+", "_", fsaid.split(" ")[0].lower()) + "_file"])
        b.inp(srcv, f"The {fsaid}.", ext=ext)
        base = re.sub(r"\W+", "_", fname.rsplit(".", 1)[0])
        what = f"the {fsaid}"
        src = None
    else:
        src = rng.choice(SRCS)
        srcv = fsnake(src)
        b.inp(srcv, f"The {src} folder.")
        base = re.sub(r"\W+", "_", src)
        what = f"the {src} folder"
    pext = None
    if kind == "pattern":
        pext, pw, _ = rng.choice(LOGS)
        what = f"only the {pw} from {src}"
    dated = rng.random() < 0.65
    dpat = None
    if dated:
        st, stv, dsaid, dpat = stamp_steps(b, rng)
        steps += st
        target = under(dv) + "\\" + base + "_" + ref(stv) + ".zip"
        ntxt = rng.choice([f", with {dsaid} in the zip name", f"; name the zip after {dsaid}", f" as a zip named {base}_ plus {dsaid}"])
    else:
        target = under(dv) + "\\" + base + ".zip"
        ntxt = rng.choice(["", f" as {base}.zip"])
        lits.append(f"{base}.zip")
    zargs = {"source": "$" + srcv, "target": target}
    if pext:
        zargs["pattern"] = f"*.{pext}"
    comp = rng.random() < 0.25
    ctxt = ""
    if comp:
        c = rng.choice(["fast", "store"])
        zargs["compression"] = c
        ctxt = " (fast compression)" if c == "fast" else " in store mode (no compression)"
    pw = rng.random() < 0.2
    ptxt = ""
    if pw:
        zargs["password"] = b.inp("zip_password", "Password for the zip.", "Credential")
        ptxt = rng.choice([", protected with a password", " and password-protect it"])
    if not dated:
        zargs["overwrite"] = rng.random() < 0.5
        if zargs["overwrite"]:                # only when the request says so
            ntxt += rng.choice([" (replace the old zip if it is there)", ", overwriting the previous zip"])
        else:
            ntxt += " (stop if that zip already exists)"
    zf = rng.choice(["zip_file", "backup_zip", "archive_path"])
    out = {"path": zf}
    cnt = rng.random() < 0.5
    if cnt:
        out["added"] = "added"
    steps.append(b.s("ooa.file/zip", f"Zip {what} into {dst}", zargs, out))
    tail = rng.choice(["log", "log", "mail"])
    if tail == "mail":
        who, var, dsc = person(rng)
        steps.append(b.s("ooa.email/send", f"Email the zip to {who}",
                         {"to": b.inp(var, dsc), "subject": "Backup zip", "body": "The backup zip is attached.", "attachments": ["$" + zf]}))
        if cnt:
            steps.append(b.log(f"Sent {ref(zf)} with ${{added}} files", "Log the backup"))
        mtxt = f", then email the zip to {who}"
    else:
        steps.append(b.log(f"Backup saved to {ref(zf)}" + (" (${added} files)" if cnt else ""), "Log where the zip is"))
        mtxt = rng.choice(["", " and log where it was saved"])
    tpls = [f"zip {what} into the {dst} folder{ntxt}{ctxt}{ptxt}{mtxt}",
            f"make a zip backup of {what} and put it in the {dst} folder{ntxt}{ctxt}{ptxt}{mtxt}",
            f"create a backup zip of {what}, saved into the {dst} folder{ntxt}{ctxt}{ptxt}{mtxt}"]
    if zargs.get("compression") != "store":   # "compress ... in store mode" contradicts itself
        tpls.append(f"compress {what} into a zip in the {dst} folder{ntxt}{ctxt}{ptxt}{mtxt}")
    core = pick(rng, tpls)
    hing = None
    if kind == "folder" and not comp and not pw and tail == "log":
        hing = [f"{src} folder ka zip bana ke {dst} me save karo" +
                ((", naam me aaj ki date daalo" + (f" ({dpat})" if dpat else "")) if dated else "")]
    return sty(core, rng, hing, lits + [base] + ([dpat] if dated and dpat else [])), b.flow(f"Zip backup to {dst}", steps)


# ------------------------------------------------------------------------------------ 4. keep only the last N backups

def f_keep_last_n(B, rng):
    b = B()
    dst = rng.choice(BACKUPS)
    n = rng.choice([3, 5, 7, 10, 14, 30])
    dv = rng.choice([fsnake(dst), "backup_folder"])
    b.inp(dv, f"The {dst} folder with the backup zips.")
    steps = []
    make = rng.random() < 0.55
    src = None
    if make:
        src = rng.choice(SRCS)
        sv = b.inp(fsnake(src), f"The {src} folder.")
        st, stv, dsaid, dpat = stamp_steps(b, rng)
        steps += st
        zf = rng.choice(["new_zip", "todays_zip", "fresh_backup"])
        steps.append(b.s("ooa.file/zip", f"Zip {src} into today's backup",
                         {"source": sv, "target": under(dv) + "\\" + re.sub(r"\W+", "_", src) + "_" + ref(stv) + ".zip"},
                         {"path": zf}))
        steps.append(b.log(f"Created {ref(zf)}", "Log the new backup"))
    L, I = rng.choice([("backups", "zip"), ("zips", "zip_file"), ("files", "backup")])
    steps.append(b.s("ooa.file/list", "List the backup zips, newest first",
                     {"folder": "$" + dv, "pattern": "*.zip", "sort_by": "modified", "descending": True}, {"files": L}))
    iv = rng.choice(["i", "pos", "index"])
    b.local(iv, "Number")
    dl = b.s("ooa.file/delete", "Delete this older backup", {"path": "$" + I})
    cond = rng.choice([f"${iv} >= {n}", {"condition": "ooa.number/compare", "args": {"value": "$" + iv, "operator": "greater_or_equal", "other": n}}])
    body = [b.if_(cond, [dl, b.log(f"Deleted old backup {ref(I)}", "Log the deleted backup")], f"If it is not one of the newest {n}")]
    lp = b.loop("$" + L, I, body, "For each backup zip", "String")
    lp["args"]["index"] = iv
    steps.append(lp)
    keep = rng.choice([f"keep only the {n} newest zip backups in {dst} and delete the older ones",
                       f"delete all but the last {n} zip files in {dst}",
                       f"clean up {dst} so only the latest {n} backup zips are left, removing the rest"])
    if make:
        core = pick(rng, [f"zip the {src} folder into {dst} with {dsaid} in the name, then {keep}",
                          f"make today's zip backup of {src} in {dst} (named with {dsaid}); after that {keep}",
                          f"back up {src} to a zip in {dst} dated with {dsaid} and {keep}"])
        hing = [f"{src} ka aaj ki date wala zip {dst} me banao" + (f" ({dpat})" if dpat else "") +
                f", phir sirf latest {n} zip rakho, baaki delete kar do"]
    else:
        core = keep
        hing = [f"{dst} me sirf latest {n} zip backups rakho, purane delete kar do"]
    return sty(core, rng, hing, [str(n)] + ([dpat] if make and dpat else [])), b.flow(f"Keep the last {n} backups", steps)


# ------------------------------------------------------ 5. archive the old files into a dated zip, delete exactly those

def f_archive_old_then_delete(B, rng):
    b = B()
    src = rng.choice(SRCS)
    dst = rng.choice([f for f in BACKUPS if f != src])
    ext, what, said = rng.choice(LOGS)
    d = rng.choice(DAYS)
    sv = b.inp(fsnake(src), f"The {src} folder.")
    dv = rng.choice([fsnake(dst), "archive_folder"])
    b.inp(dv, f"The {dst} folder for the zip.")
    st, stv, dsaid, dpat = stamp_steps(b, rng)
    how = rng.choice(["list", "list", "date_is", "cutoff"])
    pre, lst, L, I, cnt, wrap = old_listing(b, rng, sv, ext, what, d, how)
    X = "$" + I
    zpath = under(dv) + "\\" + re.sub(r"\W+", "_", src) + "_old_" + ref(stv) + ".zip"
    zf = rng.choice(["zip_file", "archive_zip"])
    mode = rng.choice(["two_loops", "two_loops", "same_loop", "delete_originals"]) if how == "list" else \
        rng.choice(["same_loop", "delete_originals"])
    steps = st + pre + [lst]
    # count what really went into the zip so the closing log never reads an unset zip path
    nv = rng.choice(["archived", "n_archived", "zipped_count"])
    b.local(nv, "Number")
    steps.append(b.s("core/set", "Start the archived count at 0", {"variable": nv, "value": {"expr": "0"}}))
    inc = b.s("core/set", "Count the archived file", {"variable": nv, "value": {"expr": f"${nv} + 1"}})
    arch_log = b.log(f"${{{nv}}} old {what} archived in {ref(zf)}", "Log the archive")
    # with a count guard (below) the whole run already sits inside "if there are any old files"
    endlog = arch_log if cnt else b.if_(f"${nv} > 0", [arch_log], "If anything was archived",
                                        [b.log(f"No {what} older than {d} days, nothing archived", "Log that nothing was old")])
    if mode == "delete_originals":
        z = b.s("ooa.file/zip", "Add the file to the dated zip and delete the original",
                {"source": X, "target": zpath, "add_to_existing": True, "delete_originals": True}, {"path": zf})
        steps.append(b.loop("$" + L, I, wrap([z, inc, b.log(f"Archived and deleted {ref(I)}", "Log it")]), f"For each of the {what}", "String"))
        steps.append(endlog)
    elif mode == "same_loop":
        z = b.s("ooa.file/zip", "Add the file to the dated zip", {"source": X, "target": zpath, "add_to_existing": True}, {"path": zf})
        dl = b.s("ooa.file/delete", "Delete the original file", {"path": X})
        steps.append(b.loop("$" + L, I, wrap([z, dl, inc, b.log(f"Archived and deleted {ref(I)}", "Log it")]), f"For each of the {what}", "String"))
        steps.append(endlog)
    else:
        z = b.s("ooa.file/zip", "Add the file to the dated zip", {"source": X, "target": zpath, "add_to_existing": True}, {"path": zf})
        I2 = I + "_2" if rng.random() < 0.3 else I
        if I2 != I:
            b.local(I2, "String")
        dl = b.s("ooa.file/delete", "Delete the original", {"path": "$" + I2})
        del_loop = b.loop("$" + L, I2, [dl], "Delete each archived file", "String")
        chk = {"condition": "ooa.file/exists", "args": {"path": "$" + zf}}
        made = b.if_(chk, [del_loop, b.log(f"Archived ${{{nv}}} old {what} in {ref(zf)} and deleted the originals", "Log it")],
                     "If the zip was made", [b.log("The zip was not created, nothing deleted", "Log the problem", "warning")])
        steps += [b.loop("$" + L, I, [z, inc], f"Zip each of the {what}", "String"),
                  made if cnt else b.if_(f"${nv} > 0", [made], "If anything was archived",
                                         [b.log(f"No {what} older than {d} days, nothing archived", "Log that nothing was old")])]
    if cnt:
        cond = rng.choice([f"${cnt} > 0", {"condition": "ooa.number/compare", "args": {"value": "$" + cnt, "operator": "greater", "other": 0}}])
        body = steps[steps.index(lst) + 1:]
        steps = steps[:steps.index(lst) + 1] + [b.if_(cond, body, f"If there are any old {what}",
                                                       [b.log(f"No {what} older than {d} days", "Log that nothing is old")])]
        etxt = rng.choice([" (do nothing if there are none)", ", and just log it if there are none"])
    else:
        etxt = ""
    aw = age_words(rng, d)
    deltxt = rng.choice(["delete exactly those originals", "then delete those same files", "remove the originals that went into the zip"])
    if mode == "two_loops":
        deltxt = rng.choice(["once the zip exists delete those originals", "after checking the zip was made, delete exactly those files"])
    elif mode == "delete_originals":
        deltxt = rng.choice(["delete the originals as they are zipped", "delete each original once it is in the zip"])
    core = pick(rng, [f"archive the {said} in {src} {aw} into a zip in {dst} named with {dsaid}, then {deltxt}{etxt}",
                      f"find the {what} in {src} {aw}, put them in a dated zip ({dsaid}) in {dst}, and {deltxt}{etxt}",
                      f"zip up only the {what} in {src} {aw} into {dst} with {dsaid} in the zip name; {deltxt}{etxt}",
                      f"move the {what} {aw} from {src} into a zip archive in {dst} ({dsaid} in the name) and {deltxt}{etxt}"])
    hing = [f"{src} me {d} din se purani {ext} files ko aaj ki date" + (f" ({dpat})" if dpat else "") +
            f" wale zip me {dst} me daalo, phir wahi files delete kar do"]
    return sty(core, rng, hing if not etxt else None, [str(d)] + ([dpat] if dpat else [])), b.flow(f"Archive old {what} from {src}", steps)


# ----------------------------------------------------------------------------- 6. move old files into Year\Month folders

def f_move_year_month(B, rng):
    b = B()
    src = rng.choice(SRCS)
    dst = rng.choice(["Archive", "Old Files", "Cold Storage", "History", "Backup"])
    ext, what, said = rng.choice(LOGS + [(None, "files", "files")])
    d = rng.choice(DAYS)
    sv = b.inp(fsnake(src), f"The {src} folder.")
    dv = rng.choice([fsnake(dst), "archive_folder", "target_folder"])
    b.inp(dv, f"The {dst} folder.")
    how = rng.choice(["list", "date_is", "cutoff", "all"])
    if how == "all":                          # no age filter: names that do not imply one
        L, I = rng.choice([("files", "file"), ("files", "f"), ("all_files", "file"), ("matches", "match")] +
                          ([(f"{ext}_files", f"{ext}_file")] if ext else []))
        args = {"folder": sv}
        if ext:
            args["pattern"] = f"*.{ext}"
        pre, lst = [], b.s("ooa.file/list", f"List the {what}", args, {"files": L})

        def wrap(body):
            return body
        aw = ""
    else:
        iv = rng.choice(["info", "file_info", "meta"])
        pre, lst, L, I, _, wrap = old_listing(b, rng, sv, ext, what, d, how, iv, want_count=False)
        aw = " " + age_words(rng, d)
    X = "$" + I
    if how != "cutoff":                       # in cutoff mode wrap() already read the details into iv
        iv = rng.choice(["info", "file_info", "meta"])
    body = [] if how == "cutoff" else [b.s("ooa.file/get_info", "Get the file details", {"path": X}, {"info": iv})]
    style_ = rng.choice(["parts", "parts_name", "format"])
    if style_ == "format":
        fp = rng.choice(["yyyy\\MM", "yyyy\\MM-MMM", "yyyy\\yyyy-MM"])
        sub = rng.choice(["sub", "ym_folder", "year_month"])
        body.append(b.s("ooa.datetime/format", "Turn its modified date into a Year\\Month folder name",
                        {"value": f"${iv}.modified", "pattern": fp, "time_zone": "local"}, {"text": sub}))
        folder = under(dv, sub)
        ftxt = f"folders named {fp} from the modified date"
    else:
        yv, mv = rng.choice([("year", "month"), ("yr", "mon"), ("file_year", "file_month")])
        body.append(b.s("ooa.datetime/get_part", "Get the year it was modified", {"value": f"${iv}.modified", "part": "year", "time_zone": "local"}, {"result": yv}))
        mpart = "month_name" if style_ == "parts_name" else "month"
        body.append(b.s("ooa.datetime/get_part", "Get the month it was modified", {"value": f"${iv}.modified", "part": mpart, "time_zone": "local"}, {"result": mv}))
        folder = under(dv, yv, mv)
        ftxt = rng.choice(["a Year\\Month folder for its modified date", "year and month folders by modified date"]) + \
            (" (like 2025\\March)" if mpart == "month_name" else " (like 2025\\3)")
    body.append(b.s("ooa.folder/create", "Create the Year\\Month folder if it is missing", {"path": folder}, None))
    nv = rng.choice(["file_name", "name", "fname"])
    body.append(b.s("ooa.file/get_name", "Get the file name", {"path": X}, {"name": nv}))
    tgt = folder + "\\" + ref(nv)
    # overwrite only when the request asks to replace same-named files; otherwise keep both (or the default: stop)
    kk = rng.choice(["none", "none", "keep_both", "overwrite"])
    clash = "overwrite" if kk == "overwrite" else ("keep_both" if kk == "keep_both" or rng.random() < 0.7 else None)
    logit = rng.random() < 0.6
    margs = {"source": X, "target": tgt}
    if clash:
        margs[clash] = True
    if logit:
        mo = rng.choice(["moved_to", "new_path"])
        body += [b.s("ooa.file/move", "Move the file into it", margs, {"path": mo}), b.log(f"Moved {ref(I)} to {ref(mo)}", "Log the move")]
    else:
        body.append(b.s("ooa.file/move", "Move the file into it", margs))
    steps = pre + [lst, b.loop("$" + L, I, wrap(body), f"For each of the {what}", "String")]
    ktxt = {"none": "", "keep_both": " (keep both if the name is taken)", "overwrite": " (replace files with the same name)"}[kk]
    core = pick(rng, [f"move the {said} in {src}{aw} into {dst}, sorted into {ftxt}{ktxt}",
                      f"for each of the {what} in {src}{aw}, move it to {dst} under {ftxt}{ktxt}",
                      f"tidy up {src}: the {what}{aw} should be moved to {dst}, each in {ftxt}{ktxt}",
                      f"archive the {what} from {src}{aw} into {dst}, filed by year and month ({ftxt}){ktxt}"])
    hing = [f"{src} ki {d} din se purani files ko {dst} me saal aur mahine ke folder me move karo"]         if how != "all" and ext is None and style_ != "format" and kk == "none" else None
    return sty(core, rng, hing, [str(d)] + ([fp] if style_ == "format" else [])), b.flow(f"File {what} by month" if how == "all" else f"File old {what} by month", steps)


# ------------------------------------------------------------------------- 7. report the old files, then delete them

def f_report_then_delete(B, rng):
    b = B()
    src = rng.choice(SRCS)
    ext, what, said = rng.choice(LOGS)
    d = rng.choice(DAYS)
    sv = b.inp(fsnake(src), f"The {src} folder.")
    rpn = rng.choice(["report_path", "report_file", "csv_report"])
    b.inp(rpn, "The CSV report to write.", ext="csv")
    cols = rng.choice([("File", "Size (bytes)", "Last Modified"), ("Name", "Bytes", "Modified"), ("File Name", "Size", "Changed On")])
    rv = rng.choice(["report", "rows", "report_table"])
    steps = [b.s("ooa.datatable/from_csv_text", "Start an empty report table", {"text": ",".join(cols), "header": True}, {"table": rv})]
    how = rng.choice(["list", "list", "date_is", "cutoff"])
    iv = rng.choice(["info", "details", "meta"])
    pre, lst, L, I, cnt, wrap = old_listing(b, rng, sv, ext, what, d, how, iv)
    X = "$" + I
    steps = pre + steps + [lst]
    add = b.s("ooa.datatable/add_row", "Add a row for this file",
              {"table": "$" + rv, "values": {cols[0]: f"${iv}.name", cols[1]: f"${iv}.size_bytes", cols[2]: f"${iv}.modified"}}, {"table": rv})
    if how == "cutoff":
        body = wrap([add])                      # wrap() reads the details into iv first
    else:
        body = wrap([b.s("ooa.file/get_info", "Get the file details", {"path": X}, {"info": iv}), add])
    steps.append(b.loop("$" + L, I, body, f"For each of the {what}", "String"))
    out = rng.choice(["csv", "csv", "table_file"])
    if out == "csv" or FP.on():         # one wording for both: with OOA_DISJOINT_FORMATS, csv/write (the draw is kept)
        steps.append(b.s("ooa.csv/write", "Save the report as CSV", {"table": "$" + rv, "path": "$" + rpn}))
        att = "$" + rpn
    else:
        sp = rng.choice(["saved_report", "saved_path"])
        steps.append(b.s("ooa.datatable/write_to_file", "Save the report as CSV", {"table": "$" + rv, "path": "$" + rpn, "format": "csv"}, {"path": sp}))
        att = "$" + sp
    mail = rng.random() < 0.35
    mtxt = ""
    if mail:
        who, var, dsc = person(rng)
        steps.append(b.s("ooa.email/send", f"Email the report to {who}",
                         {"to": b.inp(var, dsc), "subject": f"Old {what} deleted from {src}", "body": "The list of deleted files is attached.",
                          "attachments": [att]}))
        mtxt = f", email it to {who}"
    elif out == "table_file":
        steps.append(b.log("Report saved to " + ref(att[1:]), "Log where the report is"))
    # delete pass: exactly the files in the report
    I2 = rng.choice([I, "old_file" if how == "list" else "file2", "f2"]) if I not in ("old_file", "f2", "file2") else I
    if I2 != I:
        b.local(I2, "String")
    X2 = "$" + I2
    # the 'Deleted' log goes with the delete, inside the age test: kept files must not be logged as deleted
    del_steps = [b.s("ooa.file/delete", "Delete the file", {"path": X2})]
    if rng.random() < 0.5:
        del_steps.append(b.log(f"Deleted {ref(I2)}", "Log the deleted file"))
    if how == "list":
        dbody = del_steps
    elif how == "date_is":
        dbody = [b.if_({"condition": "ooa.file/date_is", "args": {"path": X2, "operator": "older_than_days", "days": d}},
                       del_steps, f"If it is older than {d} days")]
    else:
        iv2 = iv + "_2"
        cv = next(s for s in pre if s["action"] == "ooa.datetime/subtract")["out"]["result"]
        dbody = [b.s("ooa.file/get_info", "Get the file details", {"path": X2}, {"info": iv2}),
                 b.if_({"condition": "ooa.datetime/is_before", "args": {"value": f"${iv2}.modified", "other": "$" + cv}},
                       del_steps, "If it is older than the cut-off")]
    steps.append(b.loop("$" + L, I2, dbody, "Delete each old file", "String"))
    empty_chk = rng.random() < 0.3
    if empty_chk:
        i0 = steps.index(lst) + 1
        steps = steps[:i0 + 1] + [b.if_({"condition": "ooa.datatable/is_empty", "args": {"table": "$" + rv}},
                                         [b.log(f"No {what} older than {d} days", "Log that nothing is old")],
                                         "If no file is old enough", steps[i0 + 1:])]
        etxt = " (if none are old enough, just log that)"
    else:
        etxt = ""
    if cnt:
        steps.append(b.log(f"${{{cnt}}} old {what} reported and deleted", "Log the total"))
    aw = age_words(rng, d)
    ctxt = f"{cols[0]}, {cols[1]} and {cols[2]}"
    core = pick(rng, [f"before deleting anything, write a CSV report of the {said} in {src} {aw} (columns {ctxt}){mtxt}, then delete those files{etxt}",
                      f"list the {what} in {src} {aw} into a csv report with {ctxt}{mtxt}; after that delete them{etxt}",
                      f"find the {what} in {src} {aw}, save their {ctxt} to a CSV first{mtxt}, and then remove exactly those files{etxt}",
                      f"make a csv log ({ctxt}) of every one of the {what} in {src} {aw}{mtxt}, then delete them from {src}{etxt}"])
    hing = [f"{src} me {d} din se purani {ext} files ki CSV report banao ({ctxt}), phir unhe delete kar do"]
    return sty(core, rng, hing if not (mail or etxt) else None, list(cols) + [str(d)]), b.flow(f"Report and delete old {what}", steps)


FAMILIES = {
    "zip_then_delete_old": (f_zip_then_delete_old, 1.0),
    "pdf_word_move": (f_pdf_word_move, 1.0),
    "zip_backup": (f_zip_backup, 1.2),
    "keep_last_n": (f_keep_last_n, 0.8),
    "archive_old_then_delete": (f_archive_old_then_delete, 1.2),
    "move_year_month": (f_move_year_month, 1.0),
    "report_then_delete": (f_report_then_delete, 1.0),
}
