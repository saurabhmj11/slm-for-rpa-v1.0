"""Regular expressions on document text, and program runs whose result is checked.

Teaches:
  - regex_route: list the PDFs, read each (pdf/extract_text, OCR for scans), string/extract_pattern with the regex the
    request gives (INV-\\d+, PO\\d{6} ...); if found, move the file to <match>.pdf in the target folder and log it, else
    move it to a Review folder (or log a warning);
  - regex_condition: ooa.string/matches_pattern as a real condition on each line of a text / log file, on each file
    name of a folder, on a column of each CSV row, or on one input value;
  - extract_many: string/find_all -> (only if any) list/join -> datatable/from_csv_text -> a CSV, from one document or
    from every PDF of a folder (matches collected with list/append_list);
  - backup_job: application/run_program on the .bat / .cmd the request names, with a timeout and fail_on_error off,
    exit_code == 0 checked, file/exists on the export, a zip named with today's date (datetime/now + format), then the
    zips older than N days listed and deleted one by one (never the new one), all in core/try with an error log (and
    an optional email) in the catch;
  - run_check_output: run a program (step retry or a times-loop of try/break), branch on string/contains in its output;
  - run_parse_number: run a program, extract_pattern a number from its output, to_number, number/compare with the
    limit the request gives.

Regexes, program paths, folder names, words and numbers are kept verbatim in the request (no typos, no lower-casing).
No schedule wording."""
import re

from gen_targeted import pick, style, fsnake, person
from dataflow_families import format_phrases as FP   # OOA_DISJOINT_FORMATS (off: not read)

# ------------------------------------------------------------------------------------------------------------ wording

LITS = {"Incoming", "Scans", "Inbox Docs", "Downloads", "Unsorted", "To Process", "Shared", "Vendor Docs", "Filed",
        "Sorted", "Processed", "Renamed", "Archive", "Review", "Needs Review", "Manual Check", "Unmatched", "Exceptions",
        "Matched", "Logs", "Reports", "Backups", "Daily Backups", "Zips", "Snapshots"}
VERBS = {"delete", "deleting", "deleted", "remove", "removing", "removed", "move", "moved", "moving", "Delete", "Move",
         "Remove", "older"}


def sty(core, rng, hing=None, lits=()):
    """style() with folder names, regexes, paths, words and numbers kept exactly as written."""
    words = sorted(LITS | VERBS | {str(x) for x in lits if x}, key=len, reverse=True)
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9_])")
    keep = []

    def rep(m):
        keep.append(m.group(0))
        return f"\u00a7{len(keep) - 1}\u00a7"
    h = [pat.sub(rep, x) for x in hing] if hing else None
    r = style(pat.sub(rep, core), rng, h)
    return re.sub("\u00a7(\\d+)\u00a7", lambda m: keep[int(m.group(1))], r)


def ref(v):
    return "${" + v.lstrip("$") + "}"


# ------------------------------------------------------------------------------------------------------------ slots

IDS = [  # what, documents, regex (file-name safe), column name for a table of them
    ("invoice number", "invoices", r"INV-\d+", "Invoice No"),
    ("invoice number", "invoices", r"INV-\d{6}", "Invoice No"),
    ("PO number", "purchase orders", r"PO\d{6}", "PO Number"),
    ("PO number", "purchase orders", r"PO-\d{5}", "PO Number"),
    ("order number", "order confirmations", r"ORD-\d{6}", "Order ID"),
    ("claim number", "claim forms", r"CLM\d{7}", "Claim No"),
    ("policy number", "policy documents", r"POL-\d{8}", "Policy No"),
    ("ticket number", "ticket exports", r"TKT-\d{5}", "Ticket ID"),
    ("AWB number", "shipping documents", r"AWB\d{10}", "AWB"),
    ("employee ID", "HR forms", r"EMP\d{5}", "Employee ID"),
    ("PAN", "KYC documents", r"[A-Z]{5}\d{4}[A-Z]", "PAN"),
    ("contract number", "contracts", r"CN-\d{4}-\d{3}", "Contract No"),
    ("receipt number", "receipts", r"RCPT\d{8}", "Receipt No"),
    ("delivery note number", "delivery notes", r"DN\d{7}", "Delivery Note"),
]
SRC = ["Incoming", "Scans", "Inbox Docs", "Downloads", "Unsorted", "To Process", "Shared", "Vendor Docs"]
DST = ["Filed", "Sorted", "Processed", "Renamed", "Archive", "Matched"]
REV = ["Review", "Needs Review", "Manual Check", "Unmatched", "Exceptions"]


def regex_words(rng, rx):
    return pick(rng, [f"the pattern {rx}", f"the regex {rx}", f"regex {rx}", f"the regular expression {rx}",
                      f"pattern {rx}"])


def reader(b, rng, X, scanned, tv):
    if scanned:
        return b.s("ooa.pdf/read_text_ocr", "Read the scanned PDF with OCR", {"path": X}, {"text": tv})
    return b.s("ooa.pdf/extract_text", "Read the text of the PDF", {"path": X}, {"text": tv})


# --------------------------------------------------------------------------------------------- 1. regex route

def f_regex_route(B, rng):
    b = B()
    what, docs, rx, _ = rng.choice(IDS)
    src = rng.choice(SRC)
    dst = rng.choice(DST)
    rev = rng.choice(REV)
    scanned = rng.random() < 0.25
    sv = b.inp(fsnake(src), f"The {src} folder with the PDFs.")
    dv = b.inp(fsnake(dst), f"The {dst} folder for the renamed files.")
    L, I = rng.choice([("pdfs", "pdf"), ("files", "file"), ("documents", "doc"), ("pdf_files", "pdf_file")])
    tv = rng.choice(["text", "pdf_text", "content"])
    fv, mv = rng.choice([("found", "match"), ("has_id", "doc_id"), ("found", "number"), ("matched", "ref_no")])
    X = "$" + I
    ic = rng.random() < 0.3
    eargs = {"text": "$" + tv, "pattern": rx}
    if ic:
        eargs["ignore_case"] = True
    log_new = rng.random() < 0.5
    mo = {"path": "new_path"} if log_new else None
    margs = {"source": X, "target": f"{ref(dv)}\\{ref(mv)}.pdf"}
    # two PDFs can carry the same ID: never an unprotected rename-move; overwrite only when the request says replace
    clash = rng.choice(["keep_both", "keep_both", "keep_both", "overwrite"])
    margs[clash] = True
    if clash == "overwrite":
        cw, hcw = " (replace any file already there with that name)", " (same naam ki file ho to replace karo)"
    else:
        cw, hcw = rng.choice([("", ""), (" (keep both if the name is already taken)", " (naam pehle se ho to dono rakho)")])
    yes = [b.s("ooa.file/move", f"Move it to {dst} as <{what}>.pdf", margs, mo),
           b.log(f"{ref(I)} -> {ref('new_path') if log_new else ref(mv) + '.pdf'}", "Log the renamed file")]
    else_kind = rng.choice(["review", "review", "log"])
    if else_kind == "review":
        rv = b.inp(fsnake(rev), f"The {rev} folder for files without a {what}.")
        nv = rng.choice(["file_name", "name"])
        no = [b.s("ooa.file/get_name", "Get the file name", {"path": X}, {"name": nv}),
              b.s("ooa.file/move", f"Move it to {rev}", {"source": X, "target": f"{ref(rv)}\\{ref(nv)}", "keep_both": True}),
              b.log(f"No {what} in {ref(nv)}, moved to {rev}", "Log the file sent for review", "warning")]
        etxt = pick(rng, [f"otherwise move it to {rev}", f"if there is none, move the file to the {rev} folder",
                          f"else put it in {rev} for someone to check"])
        htxt = f"na mile to {rev} folder me move kar do"
    else:
        no = [b.log(f"No {what} found in {ref(I)}", "Log the file without a match", "warning")]
        etxt = pick(rng, [f"otherwise leave it and log a warning", f"if no {what} is found just log a warning"])
        htxt = "na mile to warning log karo"
    count = rng.random() < 0.4
    pre, post = [], []
    if count:
        b.local("moved", "List")
        pre = [b.s("core/set", "Start an empty list of moved files", {"variable": "moved", "value": []})]
        yes.append(b.s("ooa.list/add_item", "Remember the moved file", {"list": "$moved", "item": X}, {"list": "moved"}))
        post = [b.s("ooa.list/size", "Count the moved files", {"list": "$moved"}, {"count": "moved_count"}),
                b.log("Moved ${moved_count} files", "Log the total")]
    body = [reader(b, rng, X, scanned, tv),
            b.s("ooa.string/extract_pattern", f"Find the {what}", eargs, {"found": fv, "match": mv}),
            b.if_("$" + fv, yes, f"If a {what} was found", no)]
    steps = pre + [b.s("ooa.file/list", f"List the PDFs in {src}", {"folder": sv, "pattern": "*.pdf"}, {"files": L}),
                   b.loop("$" + L, I, body, "For each PDF", "String")] + post
    kind = "scanned PDFs" if scanned else rng.choice(["PDFs", "PDF files", "pdf"])
    rxw = regex_words(rng, rx)
    icw = " (ignore case)" if ic else ""
    ctw = ", and at the end log how many were moved" if count else ""
    core = pick(rng, [
        f"go through the {kind} in {src}, read each one and find the {what} with {rxw}{icw}; if it is found, move the file to {dst} named <{what}>.pdf{cw} and log it, {etxt}{ctw}",
        f"for every {kind[:-1] if kind.endswith('s') else kind} in the {src} folder pull out the {what} using {rxw}{icw}, then move and rename the file to {dst} as that number .pdf{cw} and log it; {etxt}{ctw}",
        f"sort the {docs} in {src}: read the text of each {'scanned PDF with OCR' if scanned else 'PDF'}, match {rxw}{icw} and move the file into {dst} renamed to the match plus .pdf{cw}, logging each one; {etxt}{ctw}"])
    hing = [f"{src} folder ki har pdf padho, {rx} pattern se {what} nikalo; mile to file ko {dst} me <number>.pdf naam se move karo{hcw} aur log karo, {htxt}"]
    return sty(core, rng, hing if not scanned else None, [rx]), b.flow(f"Route the PDFs by {what}", steps)


# ------------------------------------------------------------------------------------------ 2. regex condition

LINE_PATS = [("errors with a code", r"ERROR \d{3}"), ("failed runs", r"^\d{4}-\d{2}-\d{2} .*FAILED"),
             ("timeouts", r"timeout after \d+ ms"), ("server errors", r"HTTP 5\d\d"),
             ("exceptions", r"Exception: \w+"), ("locked accounts", r"user \w+ locked"),
             ("disk warnings", r"disk [A-Z]: \d+% full")]
NAME_PATS = [(r"^INV-\d+", "invoice files"), (r"\d{4}-\d{2}-\d{2}", "dated files"), (r"_v\d+", "versioned files"),
             (r"PO\d{6}", "PO files"), (r"^\d{8}_", "files starting with a date"), (r"_final", "final versions")]
# rows / value modes match the whole text (whole_text: true), so these patterns carry no ^ / $ anchors
COL_PATS = [("Email", r"[\w.+-]+@[\w-]+\.[\w.]+", "customers"), ("PAN", r"[A-Z]{5}\d{4}[A-Z]", "vendors"),
            ("IFSC", r"[A-Z]{4}0[A-Z0-9]{6}", "payees"), ("Pincode", r"\d{6}", "addresses"),
            ("Phone", r"[6-9]\d{9}", "leads"), ("Order ID", r"ORD-\d{6}", "orders")]
VAL_PATS = [("order number", r"ORD-\d{6}"), ("PAN", r"[A-Z]{5}\d{4}[A-Z]"), ("employee ID", r"EMP\d{5}"),
            ("invoice number", r"INV-\d+"), ("pincode", r"\d{6}")]


def f_regex_condition(B, rng):
    b = B()
    mode = rng.choice(["lines", "lines", "names", "rows", "value"])
    if mode == "lines":
        what, rx = rng.choice(LINE_PATS)
        ext = rng.choice(["log", "txt"])
        fname = rng.choice(["app", "server", "job", "import", "sync"])
        p = b.inp(f"{fname}_{ext}", f"The {fname} {ext} file.", ext=ext)
        tv, lv, li = rng.choice([("content", "lines", "line"), ("log_text", "log_lines", "entry")])
        cond = {"condition": "ooa.string/matches_pattern", "args": {"text": "$" + li, "pattern": rx, "whole_text": False}}
        steps = [b.s("ooa.file/read_text", f"Read the {ext} file", {"path": p}, {"text": tv}),
                 b.s("ooa.string/split", "Split it into lines", {"text": "$" + tv, "delimiter": "\\R", "regex": True,
                                                                 "remove_empty": True}, {"items": lv})]
        if rng.random() < 0.5:
            out = b.inp("matches_txt", "The text file for the matching lines.", ext="txt")
            b.local("hits", "List")
            steps += [b.s("core/set", "Start an empty list of matching lines", {"variable": "hits", "value": []}),
                      b.loop("$" + lv, li, [b.if_(cond, [b.s("ooa.list/add_item", "Keep the line", {"list": "$hits", "item": "$" + li},
                                                             {"list": "hits"})], "If the line fits the pattern")],
                             "For each line", "String"),
                      b.s("ooa.list/size", "Count them", {"list": "$hits"}, {"count": "hits_n"}),
                      b.s("ooa.list/join", "Put the lines together", {"list": "$hits", "separator": "\\n", "escape_sequences": True},
                          {"text": "hit_text"}),
                      b.s("ooa.file/write_text", "Write the matching lines to the file", {"path": out, "text": "$hit_text"}),
                      b.log("Saved ${hits_n} matching lines", "Log it")]
            tail = pick(rng, ["save the matching lines into a new text file", "write those lines out to a txt file"])
            htail = "matching lines ek txt file me save karo"
        else:
            steps.append(b.loop("$" + lv, li, [b.if_(cond, [b.log("Found: ${" + li + "}", "Log the matching line", "warning")],
                                                     "If the line fits the pattern")], "For each line", "String"))
            tail = pick(rng, ["log each matching line as a warning", "write a warning to the log for every hit"])
            htail = "har matching line warning me log karo"
        core = pick(rng, [f"read the {fname} {ext} file line by line and for every line matching {regex_words(rng, rx)} ({what}), {tail}",
                          f"check each line of the {fname}.{ext} file against {regex_words(rng, rx)} to catch {what}; {tail}"])
        hing = [f"{fname}.{ext} file ki har line {rx} pattern se check karo, {htail}"]
        return sty(core, rng, hing, [rx, fname]), b.flow(f"Find {what} in the {ext} file", steps)
    if mode == "names":
        rx, what = rng.choice(NAME_PATS)
        src, dst = rng.choice(SRC), rng.choice(DST)
        sv = b.inp(fsnake(src), f"The {src} folder.")
        dv = b.inp(fsnake(dst), f"The {dst} folder.")
        L, I = rng.choice([("files", "file"), ("all_files", "f")])
        cond = {"condition": "ooa.string/matches_pattern", "args": {"text": "$name", "pattern": rx, "whole_text": False}}
        no = [b.log("Skipped ${name}", "Log the skipped file")] if rng.random() < 0.5 else None
        body = [b.s("ooa.file/get_name", "Get the file name", {"path": "$" + I}, {"name": "name"}),
                b.if_(cond, [b.s("ooa.file/move", f"Move it to {dst}", {"source": "$" + I, "target": f"{ref(dv)}\\${{name}}"}),
                             b.log(f"Moved ${{name}} to {dst}", "Log the move")], "If the name fits the pattern", no)]
        steps = [b.s("ooa.file/list", f"List the files in {src}", {"folder": sv}, {"files": L}),
                 b.loop("$" + L, I, body, "For each file", "String")]
        sk = " and log the ones skipped" if no else ""
        core = pick(rng, [f"move the {what} from {src} to {dst}: only files whose name matches {regex_words(rng, rx)}{sk}",
                          f"in {src}, check every file name against {regex_words(rng, rx)} and move the matching ones to {dst}{sk}"])
        hing = [f"{src} me jin files ka naam {rx} se match kare unhe {dst} me move karo"]
        return sty(core, rng, hing, [rx]), b.flow(f"Move {what}", steps)
    if mode == "rows":
        col, rx, things = rng.choice(COL_PATS)
        p = b.inp(f"{things}_csv", f"The {things} CSV file.", ext="csv")
        cref = "${row." + col + "}" if " " not in col else "${row['" + col + "']}"
        cond = {"condition": "ooa.string/matches_pattern", "args": {"text": cref, "pattern": rx, "whole_text": True,
                                                                    "ignore_case": col == "Email"}}
        b.local("valid", "List")
        steps = [b.s("ooa.csv/read", f"Read the {things} CSV", {"path": p, "header": True}, {"table": "table"}),
                 b.s("core/set", "Start an empty list of good values", {"variable": "valid", "value": []}),
                 b.loop("$table", "row", [b.if_(cond, [b.s("ooa.list/add_item", "Keep the good value", {"list": "$valid", "item": cref},
                                                           {"list": "valid"})], f"If {col} fits the pattern",
                                               [b.log(f"Bad {col}: {cref}", f"Log the bad {col}", "warning")])],
                        "For each row", "Dictionary", "table_rows"),
                 b.s("ooa.list/size", "Count the good values", {"list": "$valid"}, {"count": "valid_count"}),
                 b.log(f"${{valid_count}} rows have a valid {col}", "Log the total")]
        core = pick(rng, [f"read the {things} CSV and check that the whole {col} value of every row matches {regex_words(rng, rx)}; log a warning for each one that doesn't match and log how many were valid",
                          f"validate {col} in the {things} csv with {regex_words(rng, rx)} (the full value must match), warn in the log about every bad value and log the count of valid ones"])
        hing = [f"{things} csv ke har row ka {col} {rx} pattern se poora match karo, galat wale warning me log karo aur valid kitne hai log karo"]
        return sty(core, rng, hing, [rx, col]), b.flow(f"Validate {col}", steps)
    what, rx = rng.choice(VAL_PATS)
    vn = re.sub(r"\W+", "_", what.lower())
    v = b.inp(vn, f"The {what} to check.")
    cond = {"condition": "ooa.string/matches_pattern", "args": {"text": v, "pattern": rx, "whole_text": True}}
    yes = [b.log(f"{what} {ref(vn)} is valid", "Log that it is valid")]
    if rng.random() < 0.5:
        no = [b.s("core/throw", "Stop: the value is not valid", {"code": "INPUT.INVALID", "message": f"{ref(vn)} is not a valid {what}"})]
        nt, ht = "otherwise stop with an error", "warna error dekar ruk jao"
    else:
        no = [b.log(f"{ref(vn)} is not a valid {what}", "Log that it is not valid", "error")]
        nt, ht = "otherwise log an error", "warna error log karo"
    steps = [b.if_(cond, yes, f"If the {what} fits the pattern", no)]
    core = pick(rng, [f"check that the {what} I give matches {regex_words(rng, rx)} exactly; if it does log it as valid, {nt}",
                      f"validate the input {what} against {regex_words(rng, rx)} (the whole value must match): log valid when it fits, {nt}"])
    hing = [f"jo {what} du wo {rx} se poora match kare to valid log karo, {ht}"]
    return sty(core, rng, hing, [rx]), b.flow(f"Validate the {what}", steps)


# --------------------------------------------------------------------------------------------- 3. extract many

def f_extract_many(B, rng):
    b = B()
    what, docs, rx, col = rng.choice(IDS)
    out = b.inp("output_csv", f"The CSV file for the {what}s.", ext="csv")
    uniq = rng.random() < 0.5
    fa = {"find": rx}
    if uniq:
        fa["unique"] = True
    multi = rng.random() < 0.4
    steps = []
    if multi:
        src = rng.choice(SRC)
        sv = b.inp(fsnake(src), f"The {src} folder with the PDFs.")
        b.local("all_ids", "List")
        steps += [b.s("core/set", "Start an empty list", {"variable": "all_ids", "value": []}),
                  b.s("ooa.file/list", f"List the PDFs in {src}", {"folder": sv, "pattern": "*.pdf"}, {"files": "pdfs"}),
                  b.loop("$pdfs", "pdf", [
                      b.s("ooa.pdf/extract_text", "Read the PDF", {"path": "$pdf"}, {"text": "text"}),
                      b.s("ooa.string/find_all", f"Find every {what}", dict(fa, text="$text"), {"matches": "found"}),
                      b.s("ooa.list/append_list", "Add them to the full list", {"list": "$all_ids", "other": "$found"}, {"list": "all_ids"})],
                      "For each PDF", "String")]
        lv = "all_ids"
        if uniq:
            steps.append(b.s("ooa.list/remove_duplicates", "Drop repeats", {"list": "$all_ids"}, {"list": "ids"}))
            lv = "ids"
        steps.append(b.s("ooa.list/size", "Count them", {"list": "$" + lv}, {"count": "count"}))
        srcw = f"every PDF in the {src} folder"
        hsrc = f"{src} folder ki saari pdf"
    else:
        kind = rng.choice(["pdf", "pdf", "scan", "txt"])
        if kind == "txt":
            p = b.inp(f"{docs.split()[0]}_txt", f"The {docs} text file.", ext="txt")
            steps.append(b.s("ooa.file/read_text", "Read the text file", {"path": p}, {"text": "text"}))
            srcw, hsrc = f"the {docs} text file", f"{docs} wali txt file"
        else:
            p = b.inp(f"{docs.split()[0]}_pdf", f"The {docs} PDF.", ext="pdf")
            steps.append(reader(b, rng, p, kind == "scan", "text"))
            srcw = f"the scanned {docs} PDF" if kind == "scan" else f"the {docs} PDF"
            hsrc = f"{docs} wali pdf"
        steps.append(b.s("ooa.string/find_all", f"Find every {what}", dict(fa, text="$text"), {"matches": "ids", "count": "count"}))
        lv = "ids"
    hdr = rng.random() < 0.5
    if hdr:
        mk = [b.s("ooa.list/add_item", "Put the column name first", {"list": "$" + lv, "item": col, "position": 0}, {"list": "rows"}),
              b.s("ooa.list/join", "One per line", {"list": "$rows", "separator": "\\n", "escape_sequences": True}, {"text": "csv_text"}),
              b.s("ooa.datatable/from_csv_text", "Make a table", {"text": "$csv_text", "header": True}, {"table": "table"})]
        tv = "table"
    else:
        mk = [b.s("ooa.list/join", "One per line", {"list": "$" + lv, "separator": "\\n", "escape_sequences": True}, {"text": "csv_text"}),
              b.s("ooa.datatable/from_csv_text", "Make a table", {"text": "$csv_text", "header": False}, {"table": "raw"}),
              b.s("ooa.datatable/rename_column", f"Name the column {col}", {"table": "$raw", "column_index": 0, "new_name": col},
                  {"table": "table"})]
        tv = "table"
    # the request says only "in a CSV": with OOA_DISJOINT_FORMATS that is csv/write (the draw is kept)
    if rng.random() < 0.5 or FP.on():
        mk.append(b.s("ooa.csv/write", "Write the CSV", {"table": "$" + tv, "path": out, "header": True}))
    else:
        mk.append(b.s("ooa.datatable/write_to_file", "Write the CSV", {"table": "$" + tv, "path": out, "format": "csv"}))
    mk.append(b.log(f"Saved ${{count}} {what}s", "Log the count"))
    mail = rng.random() < 0.3
    mt, hm = "", ""
    if mail:
        who, var, desc = person(rng)
        b.inp(var, desc)
        mk.append(b.s("ooa.email/send", f"Email the CSV to {who}", {"to": "$" + var, "subject": f"{what[0].upper() + what[1:]}s found",
                                                                    "attachments": [out], "body": "The list is attached."}))
        mt, hm = f" and email it to {who}", f" aur {who} ko mail karo"
    steps.append(b.if_("$count > 0", mk, "Only if anything was found",
                       [b.log(f"No {what}s found", "Log that nothing matched", "warning")]))
    uw = " (each one once)" if uniq else ""
    core = pick(rng, [
        f"pull every {what} matching {regex_words(rng, rx)} out of {srcw}{uw} and save them in a CSV with one column called {col}{mt}; if none are found log a warning",
        f"find all matches of {regex_words(rng, rx)} in {srcw}{uw}, put them in a table with the column {col} and write it to a csv file{mt}; log a warning when there are none"])
    hing = [f"{hsrc} se {rx} wale saare {what} nikalo aur {col} column wali csv me save karo{hm}, kuch na mile to warning log karo"]
    return sty(core, rng, hing, [rx, col]), b.flow(f"Extract {what}s to CSV", steps)


# --------------------------------------------------------------------------------------------- 4. backup job

JOBS = [  # backup script, export file it writes, zip base name
    (r"C:\Scripts\nightly_backup.bat", r"D:\Exports\db_dump.bak", "db_backup"),
    (r"D:\Jobs\export_db.cmd", r"D:\Backup\staging\export.sql", "sql_backup"),
    (r"C:\ERP\export_ledger.cmd", r"C:\ERP\out\ledger_export.csv", "ledger"),
    (r"C:\Scripts\dump_tally.bat", r"C:\Data\tally_export.xml", "tally"),
    (r"E:\Batch\run_export.bat", r"E:\Exports\crm_export.json", "crm"),
    (r"D:\Ops\sql_backup.cmd", r"D:\Ops\out\sales_db.bak", "sales_db"),
    (r"C:\Tools\backup.bat", r"C:\Tools\out\files_export.dat", "files"),
]
FMTS = ["yyyy-MM-dd", "yyyy-MM-dd", "yyyyMMdd", "dd-MM-yyyy"]


def f_backup_job(B, rng):
    b = B()
    prog, exp, base = rng.choice(JOBS)
    mins = rng.choice([5, 10, 15, 30, 60])
    days = rng.choice([7, 14, 30, 60, 90])
    fmt = rng.choice(FMTS)
    bv = b.inp("backup_folder", "The folder that keeps the backup zips.")
    lit_exp = rng.random() < 0.6
    ev = exp if lit_exp else b.inp("export_file", "The export file to zip.")
    rp = b.s("ooa.application/run_program", "Run the backup script",
             {"program": prog, "timeout_seconds": mins * 60, "fail_on_error": False}, {"exit_code": "exit_code"})
    secs = rng.random() < 0.4
    tw = f"{mins * 60} seconds" if secs else f"{mins} minutes"
    zip_ = b.s("ooa.file/zip", "Zip the export with today's date", {"source": ev, "target": f"${{backup_folder}}\\{base}_${{stamp}}.zip"},
               {"path": "zip_file"})
    cnt = rng.random() < 0.5
    lo = {"files": "old_zips"}
    if cnt:
        lo["count"] = "old_count"
    ok = [b.s("ooa.datetime/now", "Get the current date and time", {}, {"value": "now"}),
          b.s("ooa.datetime/format", f"Format the date as {fmt}", {"value": "$now", "pattern": fmt, "time_zone": "local"},
              {"text": "stamp"}),
          zip_,
          b.log("Created ${zip_file}", "Log the new zip"),
          b.s("ooa.file/list", f"List the zips older than {days} days", {"folder": bv, "pattern": "*.zip", "older_than_days": days}, lo),
          b.loop("$old_zips", "old_zip", [b.s("ooa.file/delete", "Delete the old zip", {"path": "$old_zip"}),
                                          b.log("Deleted ${old_zip}", "Log the deleted zip")], "For each old zip", "String"),
          b.log("Backup finished: ${zip_file}" + ("; ${old_count} old zips deleted" if cnt else ""), "Log success")]
    miss = rng.choice(["throw", "log"])
    if miss == "throw":
        nofile = [b.s("core/throw", "Stop: no export file", {"code": "BACKUP.NO_EXPORT", "message": "The export file was not created"})]
        mt, hmt = "fail with an error", "export na mile to error dekar ruk jao"
    else:
        nofile = [b.log("The export file is missing, nothing zipped", "Log the missing export", "warning")]
        mt, hmt = "log a warning", "export na mile to warning log karo"
    exists = b.if_({"condition": "ooa.file/exists", "args": {"path": ev}}, ok, "If the export file is there", nofile)
    bad = [b.s("core/throw", "Stop: the script failed", {"code": "BACKUP.FAILED", "message": "The backup script ended with exit code ${exit_code}"})]
    catch = [b.log("Backup failed: ${error_message}", "Log the error", "error")]
    mail = rng.random() < 0.5
    mw, hm = "", ""
    if mail:
        who, var, desc = person(rng)
        b.inp(var, desc)
        catch.append(b.s("ooa.email/send", f"Tell {who}", {"to": "$" + var, "subject": "Backup failed", "body": "${error_message}"}))
        mw, hm = f" and email {who}", f" aur {who} ko mail karo"
    steps = [b.try_([rp, b.if_("$exit_code == 0", [exists], "If the script succeeded", bad)], catch, "Run the backup safely")]
    expw = exp if lit_exp else "the export file"
    core = pick(rng, [
        f"run {prog} with a timeout of {tw}; if it exits with code 0 and {expw} exists, zip it into the backup folder as {base}_<date>.zip using the date format {fmt}, then delete the zips in the backup folder older than {days} days (not the new one). If the export is missing {mt}. Log success, and if anything fails log the error{mw}",
        f"start the backup script {prog} (give it at most {tw}), check the exit code is 0, then if {expw} is there make a zip of it named {base}_<date>.zip (date as {fmt}) in the backup folder and remove backup zips older than {days} days; log when done, {mt} if the export isn't there, and on any error log it{mw}",
        f"call {prog}, wait up to {tw}; when it succeeds and {expw} exists, zip that file to the backup folder as {base}_<today's date>.zip ({fmt}), delete old zip backups older than {days} days and log success; if the export is missing {mt}, and on any failure log an error{mw}"])
    hing = [f"{prog} chalao ({tw} timeout), exit code 0 ho aur {expw} mile to usko {base}_<date>.zip naam se ({fmt} date) backup folder me zip karo, {days} din se purane zip delete karo aur success log karo; {hmt}; koi error aaye to log karo{hm}"]
    return sty(core, rng, hing, [prog, exp, fmt, base, "export file", "export", "exit code", "backup folder",
                                  str(days), str(mins), str(mins * 60)]), b.flow("Backup job", steps)


# ---------------------------------------------------------------------------------------- 5. run and check output

# these programs exit non-zero exactly when they report a problem, so run_program has fail_on_error off and the
# flow branches on the output. contains defaults to ignore_case on and whole_word off, so upper-case status words are
# matched with ignore_case off, and every word ending in a letter or digit as a whole word ("10 errors" must not count
# as "0 errors"); a bare "OK" is never used (it is inside "broken", "token", "NOT OK")
RUNS = [  # program, args, word, good?, what it is
    (r"C:\Tools\healthcheck.cmd", [], "STATUS: OK", True, "the health check"),
    ("ping", ["-n", "2", "fileserver01"], "TTL=", True, "a ping to fileserver01"),
    (r"C:\Scripts\check_disk.bat", [], "LOW SPACE", False, "the disk check script"),
    ("sc", ["query", "Spooler"], "RUNNING", True, "sc query Spooler"),
    (r"C:\ERP\sync.exe", ["--dry-run"], "0 errors", True, "the ERP sync dry run"),
    ("python", [r"C:\Scripts\validate.py"], "VALIDATION PASSED", True, "the validation script"),
    (r"D:\Jobs\license_check.cmd", [], "EXPIRED", False, "the licence check"),
    (r"C:\Scripts\vpn_status.bat", [], "DISCONNECTED", False, "the VPN status script"),
]


def f_run_check_output(B, rng):
    b = B()
    prog, args, word, good, what = rng.choice(RUNS)
    ra = {"program": prog}
    if args:
        ra["arguments"] = list(args)
    ra["fail_on_error"] = False
    run = b.s("ooa.application/run_program", f"Run {what}", ra, {"output": "output"})
    retry = rng.choice(["none", "none", "step", "loop"])
    rtxt, htxt = "", ""
    pre, post = [], []
    if retry == "step":
        n, s = rng.choice([(3, 30), (2, 60), (5, 10), (3, 15)])
        b.retry(run, n, s * 1000)
        rtxt = f" (retry it up to {n} times, {s} seconds apart, if it fails to start)"
        htxt = f" (start na ho to {n} baar retry, {s} sec gap)"
        runs = [run]
    elif retry == "loop":
        n, s = rng.choice([(3, 30), (4, 20), (3, 60), (5, 15)])
        # attempts count from 1; a flag set when the program ran, checked after the loop, stops the flow when every
        # attempt failed (instead of checking an output that was never set); no wait after the last attempt
        b.local("attempt", "Number")
        b.local("ran", "Boolean")
        tr = b.try_([run, b.s("core/set", "Remember it ran", {"variable": "ran", "value": True}),
                     b.s("core/break", "It ran, stop retrying", {})],
                    [b.log("Attempt ${attempt} failed: ${error_message}", "Log the failed attempt", "warning"),
                     b.if_(f"$attempt < {n}", [b.s("core/delay", f"Wait {s} seconds", {"seconds": s})],
                           "Wait unless this was the last attempt")], "Try to run it")
        runs = [b.s("core/set", "Not run yet", {"variable": "ran", "value": False}),
                {"id": "", "action": "core/loop", "description": f"Try up to {n} times",
                 "args": {"iterator": "times", "count": n, "start": 1, "index": "attempt"}, "children": [tr]},
                b.if_("not $ran", [b.s("core/throw", "Stop: the program never ran",
                                       {"code": "RUN.FAILED", "message": f"Could not run {what} after {n} attempts"})],
                      f"If all {n} attempts failed")]
        rtxt = f"; if it fails to start, log it, wait {s} seconds and try again, {n} tries at most, and stop with an error if none of them works"
        htxt = f" (start na ho to {s} sec ruk ke {n} baar tak try karo, sab fail ho to error dekar ruk jao)"
    else:
        runs = [run]
    save = rng.random() < 0.35
    if save:
        lp = b.inp("output_log", "The text file to keep the program output in.", ext="txt")
        post.append(b.s("ooa.file/write_text", "Save the output", {"path": lp, "text": "$output"}))
    alert = rng.choice(["mail", "log", "throw"])
    if alert == "mail":
        who, var, desc = person(rng)
        b.inp(var, desc)
        al = [b.s("ooa.email/send", f"Alert {who}", {"to": "$" + var, "subject": f"Problem with {what}", "body": "${output}"})]
        aw, ha = f"email {who} the output", f"{who} ko output mail karo"
    elif alert == "log":
        al = [b.log(f"Problem with {what}: ${{output}}", "Log the problem", "error")]
        aw, ha = "log an error with the output", "error log karo"
    else:
        al = [b.s("core/throw", "Stop with an error", {"code": "CHECK.FAILED", "message": f"{what} reported a problem"})]
        aw, ha = "stop with an error", "error dekar ruk jao"
    whole = word[-1].isalnum()                     # "TTL=" is followed by the number, so it is not a whole word
    exact = any(c.isalpha() for c in word) and word == word.upper()
    cond = {"condition": "ooa.string/contains", "args": {"text": "$output", "find": word}}
    if exact:
        cond["args"]["ignore_case"] = False
    if whole:
        cond["args"]["whole_word"] = True
    q = [x for x, on in (("exact case", exact), ("whole word", whole)) if on]
    ww = hww = f" ({', '.join(q)})" if q else ""
    okl = [b.log(f"{what} is fine", "Log that all is well")]
    if good:
        node = b.if_(cond, okl, f"If the output says {word}", al)
        cw = f"if the output contains {word}{ww} log that all is fine, otherwise {aw}"
        hc = f"output me {word}{hww} ho to theek hai log karo, warna {ha}"
    else:
        node = b.if_(cond, al, f"If the output says {word}", okl)
        cw = f"if the output contains {word}{ww}, {aw}; otherwise log that all is fine"
        hc = f"output me {word}{hww} aaye to {ha}, warna theek hai log karo"
    steps = pre + runs + post + [node]
    cmd = " ".join([prog] + list(args))
    sw = " and save the output to a text file" if save else ""
    core = pick(rng, [f"run {cmd}{sw}{rtxt}; {cw}",
                      f"execute {cmd} and read what it prints{sw}{rtxt}: {cw}"])
    hing = [f"{cmd} chalao{htxt}, {hc}"]
    return sty(core, rng, hing, [cmd, prog, word] + list(args)), b.flow(f"Check {what}", steps)


# ---------------------------------------------------------------------------------------- 6. run and parse a number

NUMS = [  # program, regex, what, op, words, limits
    (r"C:\Scripts\export_orders.bat", r"Exported (\d+) rows", "number of rows exported", "less", "fewer than", [5, 10, 100, 500]),
    (r"C:\Tools\import.cmd", r"(\d+) errors", "error count", "greater", "more than", [0, 5, 10, 25]),
    (r"D:\Ops\disk_free.bat", r"Free space: (\d+) GB", "free space in GB", "less", "below", [10, 20, 50, 100]),
    (r"C:\ERP\post_batch.exe", r"Processed (\d+) records", "number of records processed", "less", "under", [10, 50, 200, 1000]),
    (r"C:\Scripts\queue_depth.cmd", r"Queue length: (\d+)", "queue length", "greater", "above", [50, 100, 500, 1000]),
]


def f_run_parse_number(B, rng):
    b = B()
    prog, rx, what, op, ow, lims = rng.choice(NUMS)
    lim = rng.choice(lims)
    # a non-zero exit (import.cmd printing "N errors") must not stop the flow before the number is checked
    run = b.s("ooa.application/run_program", "Run the program", {"program": prog, "fail_on_error": False}, {"output": "output"})
    if rng.random() < 0.3:
        b.retry(run, 3, 30000)
        rt, hr = " (retry 3 times, 30 seconds apart, if it fails to start)", " (start na ho to 3 baar retry, 30 sec gap)"
    else:
        rt, hr = "", ""
    alert = rng.choice(["mail", "log"])
    if alert == "mail":
        who, var, desc = person(rng)
        b.inp(var, desc)
        al = [b.s("ooa.email/send", f"Alert {who}", {"to": "$" + var, "subject": f"Check the {what}",
                                                     "body": f"The {what} is ${{amount}}."})]
        aw, ha = f"email {who}", f"{who} ko mail karo"
    else:
        al = [b.log(f"The {what} is ${{amount}}", "Log the warning", "warning")]
        aw, ha = "log a warning", "warning log karo"
    cmp = {"condition": "ooa.number/compare", "args": {"value": "$amount", "operator": op, "other": lim}}
    yes = [b.s("ooa.string/to_number", "Turn it into a number", {"text": "${groups[0]}"}, {"result": "amount"}),
           b.if_(cmp, al, f"If the {what} is {ow} {lim}", [b.log(f"The {what} is ${{amount}}, fine", "Log the value")])]
    steps = [run, b.s("ooa.string/extract_pattern", f"Find the {what} in the output", {"text": "$output", "pattern": rx},
                      {"found": "found", "groups": "groups"}),
             b.if_("$found", yes, "If the number was found",
                   [b.log(f"Could not find the {what} in the output", "Log the missing number", "warning")])]
    core = pick(rng, [f"run {prog}{rt}, take the {what} from its output with {regex_words(rng, rx)} and if it is {ow} {lim}, {aw}; otherwise just log it. If the number isn't in the output log a warning",
                      f"execute {prog}{rt} and read the {what} from the output using {regex_words(rng, rx)}; when it's {ow} {lim} {aw}, else log the value (warn if it can't be found)"])
    hing = [f"{prog} chalao{hr}, output se {rx} pattern se {what} nikalo, {lim} se {'kam' if op == 'less' else 'zyada'} ho to {ha}"]
    return sty(core, rng, hing, [prog, rx, str(lim)]), b.flow(f"Check the {what}", steps)


FAMILIES = {
    "regex_route": (f_regex_route, 3),
    "regex_condition": (f_regex_condition, 3),
    "extract_many": (f_extract_many, 3),
    "backup_job": (f_backup_job, 3),
    "run_check_output": (f_run_check_output, 2),
    "run_parse_number": (f_run_parse_number, 2),
}
