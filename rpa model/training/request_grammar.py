"""Split rows with a new request grammar (round 3, stage 3b data G2; no AI model, word lists and templates only).

make_jobs_data's split rows join generator requests with ", and" / "; " / sequence words, and its job rows are worded
by ooa_format.chunk_request (plan wording). People write long requests differently: one job inside another ("after
saving each attachment, ..."), a purpose clause that is really the next job ("... so my boss gets the zip by mail"),
plain lists, sentences that only point back ("Zip those files into in.zip."), no joiners at all, and long Hinglish.
Here those forms are built from small job frames (a source job that makes files / a file / a table, then jobs that
use what the one before made), and the gold jobs are short texts a person would write ("Zip those files into
in.zip."), each holding the literals of its own part verbatim.

Row format: make_jobs_data's split rows ({"kind": "split", "request", "jobs", "source", "glue"}) plus "literals" (in
the request verbatim), "job_literals" (per job, in that job's text verbatim) and "form":
  nested    "After saving the attachments of unread mails from Acme to D:\\in, zip them into in.zip and ..."
  purpose   "Zip the PDF files in D:\\Scans into scans.zip so my boss gets it by mail"
  list      "save ..., zip them into in.zip and mail the zip to my boss"
  backref   "Save ... to D:\\in. Zip those files into in.zip. Mail the zip to my boss."
  nojoin    "save ... to D:\\in zip them into in.zip mail the zip to my boss"
  hinglish  "Acme ke unread mails ke attachments D:\\in me save karke un files ko in.zip me zip karo aur ..."
            (half from Hinglish templates, half through reword.hinglish_text with its 200-character limit lifted)
  sequence  a list with a sequence word inside the sentence (", then ", "; after that ")
  one       SINGLE_SHARE of the rows: one job, often long (a loop, a condition, a purpose that is not a job):
            jobs [request], glue "one", as make_jobs_data's negatives
Every row: 2-4 jobs (or one), the rule splitter (serving/request_split.py) does not cut the request (the server asks
the model only then), the answer reads back (ooa_format.parse_jobs), every job has at least MIN_OVERLAP of its
content words in the request (reward_v4's invented-job guard is 50%), and every literal (folder, file, URL, column,
value, number, person) is in the request and in its own job verbatim. At least NO_SEQ_SHARE of the rows hold no
sequence word.

    python training/request_grammar.py OUT.jsonl [--n 7500] [--seed 5]
"""
import argparse, json, os, random, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "serving"))
import ooa_format as F          # noqa: E402
import request_split as RS      # noqa: E402
import reword as W              # noqa: E402

SINGLE_SHARE = 0.3
NO_SEQ_SHARE = 0.6
MIN_OVERLAP = 0.6               # share of a job's content words found in the request
MAX_REQUEST = 900
FORMS = (("nested", 0.15), ("purpose", 0.15), ("list", 0.2), ("backref", 0.15), ("nojoin", 0.1), ("hinglish", 0.15),
         ("sequence", 0.1))
SIZES = ((2, 0.55), (3, 0.33), (4, 0.12))
SEQ_RX = re.compile(r"\b(?:then|after|afterwards|next|finally|first|once|before|lastly|at the end|phir|fir|uske baad|"
                    r"iske baad|baad me|baad mein|pehle|end me|aakhir me)\b", re.I)

# ------------------------------------------------------------------------------------------------------- slots
FOLDERS = ["D:\\in", "D:\\Scans", "C:\\Reports\\Daily", "E:\\Invoices\\2026", "D:\\Archive", "C:\\Exports",
           "D:\\Vendor Docs", "C:\\Data\\Incoming", "E:\\HR\\Payslips", "D:\\Claims\\New", "Downloads", "Desktop"]
FOLDERS2 = ["D:\\Done", "D:\\Archive\\Old", "E:\\Processed", "C:\\Backup", "D:\\Checked", "E:\\Review",
            "C:\\Reports\\Sent", "D:\\Moved"]
SHARES = ["\\\\fileserver\\shared\\reports", "\\\\nas01\\backup", "Z:\\Team\\Monthly", "\\\\corp-nas\\finance\\in",
          "S:\\Common\\Uploads"]
PEOPLE = [("my boss", "mere boss"), ("the finance team", "finance team"), ("the HR team", "HR team"),
          ("the auditors", "auditors"), ("the sales lead", "sales lead"), ("my manager", "mere manager"),
          ("the IT helpdesk", "IT helpdesk"), ("the accounts team", "accounts team"), ("the store manager", "store manager")]
SENDERS = ["Acme Supplies", "Northwind", "Globex", "the bank", "the courier company", "our CA", "the vendor portal",
           "Contoso Retail"]
ZIPS = ["in.zip", "scans.zip", "attachments.zip", "invoices_backup.zip", "week_32.zip", "claims.zip", "payslips.zip"]
CSVS = ["summary.csv", "pending_orders.csv", "late_payments.csv", "export.csv", "matches.csv", "open_items.csv"]
XLSX = ["Sales 2026.xlsx", "Vendor Master.xlsx", "Attendance.xlsx", "Stock.xlsx", "Fees.xlsx", "Tracker.xlsx"]
SHEETS = ["Data", "March", "Pending", "Sheet1", "Summary", "Open"]
COLS = [("Status", ["Pending", "Overdue", "Open", "Rejected"]), ("Region", ["West", "North", "South"]),
        ("Priority", ["High", "Critical"]), ("Stage", ["New", "Lost"])]
NUMCOLS = [("Amount", ["5000", "10000", "25000"]), ("Days Overdue", ["30", "60", "90"]), ("Quantity", ["100", "500"])]
EMAILCOLS = ["Email", "Contact Email", "Manager Email", "Parent Email"]
URLS = ["https://portal.example.com/reports/daily.csv", "https://intranet.example.in/export/stock",
        "https://reports.example.org/sales/latest", "https://vendor.example.net/statements"]
TABLE_URLS = ["https://rates.example.com/today", "https://intranet.example.in/holidays", "https://status.example.org/queue"]
DBS = [("SQL Server", "orders"), ("Postgres", "payments"), ("MySQL", "tickets"), ("Oracle", "invoices")]
REMOTES = ["/upload/in", "/incoming/reports", "/drop/finance", "/inbox/scans"]
EXTS = [("PDF", "PDF"), ("Excel", "Excel"), ("CSV", "CSV"), ("Word", "Word"), ("jpg", "jpg")]
DAYS = ["7", "15", "30", "60", "90", "180"]

# references to what the job before made: in a request (varied, pronouns allowed), explicit (a sentence that only
# points back: no "it" / "them"), in Hinglish
# (with its postposition), and in the gold job text (always explicit)
REF_EN = {"files": ["them", "those files", "these files", "all of them", "the files"],
          "zip": ["it", "the zip", "that zip"], "file": ["it", "that file", "the report"],
          "table": ["those rows", "that table", "the result", "them"]}
REF_EXPLICIT = {"files": ["those files", "these files", "the saved files", "the same files"],
                "zip": ["the zip", "that zip"], "file": ["that file", "the report"],
                "table": ["those rows", "that table", "the result"]}
REF_HI = {"files": ["un files ko", "unhe", "in files ko"], "zip": ["us zip ko", "zip ko"],
          "file": ["us file ko", "usko"], "table": ["un rows ko", "us table ko"]}
REF_HI_IN = {"files": ["un files", "in files"], "zip": ["us zip"], "file": ["us file"], "table": ["un rows", "us table"]}
REF_JOB = {"files": "those files", "zip": "the zip", "file": "that file", "table": "those rows"}
OPEN = ["", "", "", "pls ", "can you ", "I need you to ", "hey, ", "quick one: ", "kindly ", "we need to "]
CLOSE = ["", "", "", " thanks", " pls", ", thx", " asap"]
HI_OPEN = ["", "", "bhai, ", "please ", "ek kaam karo: "]
HI_CLOSE = ["", "", " please", " jaldi", " thanks"]


def pick(rng, xs):
    return rng.choice(xs)


# ------------------------------------------------------------------------------------------------------ frames
# A frame is one job: {"gives": kind or None, "en", "ger" (gerund, for "after ..."), "hi", "hik" (Hinglish "... karke"),
# "job" (the gold job text), "lits", "purpose" (a "so that ..." wording, only for jobs that send or store)}.
# A consumer's texts hold {ref} / {rhi} / {rin} / {jref}, filled for the kind the job before gave.

def src_frames(rng):
    folder, sender, n = pick(rng, FOLDERS), pick(rng, SENDERS), pick(rng, DAYS)
    ext, _ = pick(rng, EXTS)
    sheet, xlsx, csv = pick(rng, SHEETS), pick(rng, XLSX), pick(rng, CSVS)
    col, vals = pick(rng, COLS)
    val = pick(rng, vals)
    url, turl = pick(rng, URLS), pick(rng, TABLE_URLS)
    db, tbl = pick(rng, DBS)
    return [
        dict(gives="files", lits=[sender, folder],
             en=f"save the attachments of unread mails from {sender} to {folder}",
             ger=f"saving the attachments of unread mails from {sender} to {folder}",
             hi=f"{sender} ke unread mails ke attachments {folder} me save karo",
             hik=f"{sender} ke unread mails ke attachments {folder} me save karke",
             job=f"Save the attachments of unread mails from {sender} to {folder}"),
        dict(gives="files", lits=[ext, folder, n],
             en=f"find the {ext} files in {folder} older than {n} days",
             ger=f"finding the {ext} files in {folder} older than {n} days",
             hi=f"{folder} me {n} din se purani {ext} files dhoondo",
             hik=f"{folder} me {n} din se purani {ext} files dhoond ke",
             job=f"Find the {ext} files in {folder} older than {n} days"),
        dict(gives="files", lits=[ext, folder],
             en=f"pick up every {ext} file in {folder}", ger=f"picking up every {ext} file in {folder}",
             hi=f"{folder} ki saari {ext} files lo", hik=f"{folder} ki saari {ext} files leke",
             job=f"Pick up every {ext} file in {folder}"),
        dict(gives="file", lits=[url, folder],
             en=f"download the report from {url} into {folder}", ger=f"downloading the report from {url} into {folder}",
             hi=f"{url} se report {folder} me download karo", hik=f"{url} se report {folder} me download karke",
             job=f"Download the report from {url} into {folder}"),
        dict(gives="table", lits=[sheet, xlsx],
             en=f"read the {sheet} sheet of {xlsx}", ger=f"reading the {sheet} sheet of {xlsx}",
             hi=f"{xlsx} ki {sheet} sheet padho", hik=f"{xlsx} ki {sheet} sheet padh ke",
             job=f"Read the {sheet} sheet of {xlsx}"),
        dict(gives="table", lits=[csv, col, val],
             en=f"open {csv} and keep only the rows where {col} is {val}",
             ger=f"opening {csv} and keeping only the rows where {col} is {val}",
             hi=f"{csv} kholo aur sirf woh rows rakho jahan {col} {val} hai",
             hik=f"{csv} khol ke sirf woh rows rakh ke jahan {col} {val} hai",
             job=f"Open {csv} and keep only the rows where {col} is {val}"),
        dict(gives="table", lits=[tbl, db],
             en=f"pull the {tbl} table from the {db} database", ger=f"pulling the {tbl} table from the {db} database",
             hi=f"{db} database se {tbl} table nikalo", hik=f"{db} database se {tbl} table nikal ke",
             job=f"Pull the {tbl} table from the {db} database"),
        dict(gives="table", lits=[turl],
             en=f"copy the table on {turl}", ger=f"copying the table on {turl}",
             hi=f"{turl} wali table copy karo", hik=f"{turl} wali table copy karke",
             job=f"Copy the table on {turl}"),
    ]


def cons_frames(rng, kind):
    """Jobs that can use what a job of this kind made."""
    zp, f2, share = pick(rng, ZIPS), pick(rng, FOLDERS2), pick(rng, SHARES)
    who, who_hi = pick(rng, PEOPLE)
    remote, csv, xlsx, sheet = pick(rng, REMOTES), pick(rng, CSVS), pick(rng, XLSX), pick(rng, SHEETS)
    col, vals = pick(rng, COLS)
    val = pick(rng, vals)
    ncol, nums = pick(rng, NUMCOLS)
    num = pick(rng, nums)
    ecol = pick(rng, EMAILCOLS)
    out = []
    if kind == "files":
        out += [
            dict(gives="zip", lits=[zp], en=f"zip {{ref}} into {zp}", ger=f"zipping {{ref}} into {zp}",
                 hi=f"{{rhi}} {zp} me zip karo", hik=f"{{rhi}} {zp} me zip karke", job=f"Zip {{jref}} into {zp}"),
            dict(gives="files", lits=[f2], en=f"move {{ref}} to {f2}", ger=f"moving {{ref}} to {f2}",
                 hi=f"{{rhi}} {f2} me move karo", hik=f"{{rhi}} {f2} me move karke", job=f"Move {{jref}} to {f2}"),
            dict(gives="files", lits=[], en="rename {ref} with today's date in front",
                 ger="renaming {ref} with today's date in front", hi="{rin} ke naam ke aage aaj ki date lagao",
                 hik="{rin} ke naam ke aage aaj ki date laga ke", job="Rename {jref} with today's date in front"),
            dict(gives=None, lits=[], en="delete {ref}", ger="deleting {ref}", hi="{rhi} delete kar do",
                 hik="{rhi} delete karke", job="Delete {jref}"),
        ]
    if kind in ("files", "zip", "file"):
        out += [
            dict(gives=kind, lits=[share], en=f"copy {{ref}} to {share}", ger=f"copying {{ref}} to {share}",
                 hi=f"{{rhi}} {share} pe copy karo", hik=f"{{rhi}} {share} pe copy karke", job=f"Copy {{jref}} to {share}",
                 purpose=f"so there is a copy of {{ref}} in {share}"),
            dict(gives=None, lits=[], en=pick(rng, [f"mail {{ref}} to {who}", f"send {{ref}} to {who} as an attachment",
                                                      f"email {{ref}} to {who}"]),
                 ger=f"mailing {{ref}} to {who}", hi=pick(rng, [f"{{rhi}} {who_hi} ko mail karo", f"{{rhi}} {who_hi} ko bhejo"]),
                 hik=f"{{rhi}} {who_hi} ko mail karke", job=f"Mail {{jref}} to {who}", lits_en=[who], lits_hi=[who_hi],
                 purpose=pick(rng, [f"so that {who} gets {{ref}} by mail", f"so {who} has {{ref}} in the mail"])),
        ]
    if kind in ("zip", "file"):
        out.append(dict(gives=None, lits=[remote], en=f"upload {{ref}} to the SFTP folder {remote}",
                        ger=f"uploading {{ref}} to the SFTP folder {remote}", hi=f"{{rhi}} SFTP folder {remote} pe upload karo",
                        hik=f"{{rhi}} SFTP folder {remote} pe upload karke", job=f"Upload {{jref}} to the SFTP folder {remote}",
                        purpose=f"so {{ref}} ends up in the SFTP folder {remote}"))
    if kind == "table":
        out += [
            dict(gives="table", lits=[ncol, num], en=f"from {{ref}} keep only the ones where {ncol} is over {num}",
                 ger=f"keeping only the ones in {{ref}} where {ncol} is over {num}",
                 hi=f"{{rin}} me se sirf woh rows rakho jahan {ncol} {num} se zyada hai",
                 hik=f"{{rin}} me se sirf {ncol} {num} se zyada wali rows rakh ke",
                 job=f"From {{jref}} keep only the ones where {ncol} is over {num}"),
            dict(gives="file", lits=[csv], en=f"save {{ref}} as {csv}", ger=f"saving {{ref}} as {csv}",
                 hi=f"{{rhi}} {csv} me save karo", hik=f"{{rhi}} {csv} me save karke", job=f"Save {{jref}} as {csv}"),
            dict(gives="file", lits=[sheet, xlsx], en=f"put {{ref}} in a new sheet {sheet} of {xlsx}",
                 ger=f"putting {{ref}} in a new sheet {sheet} of {xlsx}", hi=f"{{rhi}} {xlsx} ki nayi sheet {sheet} me daalo",
                 hik=f"{{rhi}} {xlsx} ki nayi sheet {sheet} me daal ke", job=f"Put {{jref}} in a new sheet {sheet} of {xlsx}"),
            dict(gives=None, lits=[ecol], en=f"email each person in {{ref}} at the address in the {ecol} column",
                 ger=f"emailing each person in {{ref}} at the address in the {ecol} column",
                 hi=f"{{rin}} me har person ko {ecol} column wale address pe mail karo",
                 hik=f"{{rin}} me har person ko {ecol} column wale address pe mail karke",
                 job=f"Email each person in {{jref}} at the address in the {ecol} column"),
            dict(gives=None, lits=[col, val], en=f"count the ones in {{ref}} where {col} is {val} and email the count to {who}",
                 ger=f"counting the ones in {{ref}} where {col} is {val} and emailing the count to {who}",
                 hi=f"{{rin}} me {col} {val} wali rows gin ke count {who_hi} ko mail karo",
                 hik=f"{{rin}} me {col} {val} wali rows gin ke count {who_hi} ko mail karke",
                 job=f"Count the ones in {{jref}} where {col} is {val} and email the count to {who}",
                 lits_en=[who], lits_hi=[who_hi]),
        ]
    return out


def fill(fr, kind, rng, explicit=False):
    """A consumer frame with its references filled for the kind the job before made."""
    ref = pick(rng, REF_EXPLICIT[kind] if explicit else REF_EN[kind])
    f = dict(fr)
    for k in ("en", "ger", "hi", "hik", "job", "purpose"):
        if k in f:
            f[k] = f[k].format(ref=ref, rhi=pick(rng, REF_HI[kind]), rin=pick(rng, REF_HI_IN[kind]), jref=REF_JOB[kind])
    return f


def chain(rng, k):
    """k frames: a source job, then jobs that each use what the one before made (only the last may make nothing)."""
    src = pick(rng, src_frames(rng))
    out, kind = [src], src["gives"]
    used = set()
    for i in range(1, k):
        opts = [c for c in cons_frames(rng, kind) if (i == k - 1 or c["gives"]) and c["job"].split()[0] not in used]
        if not opts:
            return None
        c = pick(rng, opts)
        used.add(c["job"].split()[0])                  # one zip / one copy / one filter per request
        out.append(dict(c, need=kind))
        kind = c["gives"]
    return out


# ------------------------------------------------------------------------------------------------------- forms

def _cap(t):
    return t[:1].upper() + t[1:]


def _list(clauses, rng):
    if len(clauses) == 1:
        return clauses[0]
    return ", ".join(clauses[:-1]) + pick(rng, [" and ", ", and "]) + clauses[-1]


_OWN_START = re.compile(r"(?:save|find|pick|download|read|open|pull|copy|after|once|for|go|check|zip|move|delete|"
                        r"hey|pls|can|kindly|we|quick|i|ek|bhai|please)\b", re.I)


def _wrap(core, rng, hi=False, opens=None):
    o, c = pick(rng, opens or (HI_OPEN if hi else OPEN)), pick(rng, HI_CLOSE if hi else CLOSE)
    t = o + core + c
    if rng.random() < 0.7 and _OWN_START.match(t):     # never a literal's first letter ("summary.csv", "the bank")
        t = _cap(t)
    if rng.random() < 0.5 and t[-1:].isalnum():
        t += "."
    return t


def _lits(f, lang):
    return list(f.get("lits") or []) + list(f.get("lits_hi" if lang == "hi" else "lits_en") or [])


def build(form, frames, rng):
    """(request, jobs, literals the request must hold, literals per job) for one form, or None. A job's literals are
    its own frame's (English); the request holds the same values (a person in Hinglish when the template is)."""
    filled = [frames[0]] + [fill(f, f["need"], rng, explicit=(form == "backref")) for f in frames[1:]]
    jobs = [f["job"] + "." for f in [frames[0]] + [fill(f, f["need"], rng) for f in frames[1:]]]
    job_lits = [_lits(f, "en") for f in filled]
    lits = job_lits
    if form == "list":
        req = _wrap(_list([f["en"] for f in filled], rng), rng)
    elif form == "sequence":
        cl = [f["en"] for f in filled]
        req = cl[0]
        for c in cl[1:]:
            req += pick(rng, [", then ", "; after that ", " and then ", ", and after that "]) + c
        req = _wrap(req, rng)
    elif form == "nested":
        rest = _list([f["en"] for f in filled[1:]], rng)
        req = _wrap(pick(rng, ["after ", "once you are done ", "after "]) + filled[0]["ger"] + ", " + rest, rng,
                    opens=["", "", "hey, ", "pls, ", "quick one: "])
    elif form == "purpose":
        if "purpose" not in filled[-1]:
            return None
        head = _list([f["en"] for f in filled[:-1]], rng)
        req = _wrap(head + " " + filled[-1]["purpose"], rng)
    elif form == "backref":
        sep = pick(rng, [". ", "; "])
        req = _cap(filled[0]["en"]) + sep + sep.join(_cap(f["en"]) if sep == ". " else f["en"] for f in filled[1:]) + "."
    elif form == "nojoin":
        req = " ".join(f["en"] for f in filled)
        if rng.random() < 0.5:
            req = req + pick(rng, [" thanks", " pls", ""])
    elif form == "hinglish":
        if rng.random() < 0.5:
            parts = [f["hik"] if i < len(filled) - 1 and rng.random() < 0.6 else f["hi"] for i, f in enumerate(filled)]
            req = parts[0]
            for p_ in parts[1:]:
                req += (" " if req.endswith("karke") or req.endswith(" ke") else pick(rng, [" aur ", ", aur ", ", "])) + p_
            req = _wrap(req, rng, hi=True)
            lits = [_lits(f, "hi") for f in filled]
        else:
            eng = _list([f["en"] for f in filled], rng)
            req = W.hinglish_text(eng, rng, lits=[l for ls in lits for l in ls], max_chars=None)
            if req is None:
                return None
    else:
        return None
    return " ".join(req.split()), jobs, lits, job_lits


SINGLE = [
    "for every {ext} file in {folder} older than {n} days, move it to {f2} and log its name",
    "go through each unread mail from {sender} and if it has an attachment, save it to {folder}",
    "check {xlsx} and if any row has {col} {val}, email {who} the list of those rows",
    "read {csv}, keep the rows where {ncol} is over {num} and save the result as {csv2}",
    "zip the {ext} files in {folder} into {zip} to save some space",
    "move the {ext} files in {folder} older than {n} days to {f2} so the folder stays clean",
    "for each row of the {sheet} sheet in {xlsx}, if {col} is {val}, send a reminder to the address in the {ecol} column",
    "download the report from {url} into {folder} every time it changes and keep the old copy",
    "delete the {ext} files in {folder} older than {n} days but keep anything modified this week",
    "save the attachments of unread mails from {sender} to {folder}, but only the {ext} ones",
    "copy every {ext} file from {folder} to {share} unless a file with the same name is already there",
    "{folder} me {n} din se purani {ext} files {f2} me move karo aur har file ka naam log karo",
    "{sender} ke har unread mail ka attachment {folder} me save karo, sirf {ext} wale",
    "{xlsx} me jahan {col} {val} hai un rows ko {who_hi} ko mail karo",
]


def single(rng):
    col, vals = pick(rng, COLS)
    ncol, nums = pick(rng, NUMCOLS)
    who, who_hi = pick(rng, PEOPLE)
    slots = dict(ext=pick(rng, EXTS)[0], folder=pick(rng, FOLDERS), n=pick(rng, DAYS), f2=pick(rng, FOLDERS2),
                 sender=pick(rng, SENDERS), xlsx=pick(rng, XLSX), col=col, val=pick(rng, vals), who=who,
                 who_hi=who_hi, csv=pick(rng, CSVS), csv2=pick(rng, CSVS), ncol=ncol, num=pick(rng, nums),
                 zip=pick(rng, ZIPS), sheet=pick(rng, SHEETS), ecol=pick(rng, EMAILCOLS), url=pick(rng, URLS),
                 share=pick(rng, SHARES))
    t = pick(rng, SINGLE)
    used = re.findall(r"\{(\w+)\}", t)
    core = t.format(**slots)
    req = _wrap(core, rng, hi=W.is_hinglish(core))
    return " ".join(req.split()), [slots[u] for u in used]


# -------------------------------------------------------------------------------------------------- the rows

def overlap(job, request):
    words = F._content_words(job)
    have = set(F._content_words(request))
    return sum(w in have for w in words) / len(words) if words else 0.0


def has_seq_word(text):
    return bool(SEQ_RX.search(str(text)))


def row_problems(row, lits=None, job_lits=None):
    """What is wrong with one grammar split row ([] when nothing). lits: per job, the literals the request must hold;
    job_lits: per job, the literals that job's text must hold."""
    req, jobs = row["request"], row["jobs"]
    p = []
    if len(RS.split_request(req)) != 1:
        p.append("the rule splitter cuts it")
    if row["glue"] == "one":
        if jobs != [req]:
            p.append("a one-job row must hold the request as its job")
        return p
    if not 2 <= len(jobs) <= F.MAX_SPLIT_JOBS:
        p.append("job count")
    if F.parse_jobs(F.render_jobs_answer(jobs)) != [" ".join(j.split()) for j in jobs]:
        p.append("answer does not read back")
    for j in jobs:
        if overlap(j, req) < MIN_OVERLAP:
            p.append(f"job words not in the request: {j}")
    for ls in lits or []:
        for lit in ls:
            if lit not in req:
                p.append(f"literal lost from the request: {lit}")
    for j, ls in zip(jobs, job_lits or []):
        for lit in ls:
            if lit not in j:
                p.append(f"literal lost from its job: {lit}")
    return p


def make_grammar_split_rows(n, seed, guard=None, single_share=SINGLE_SHARE, max_tries=None):
    """n split rows of the new grammar. Returns (rows, stats)."""
    rng = random.Random(seed)
    why, forms, seen = Counter(), Counter(), set()
    rows, n_seq, tries = [], 0, 0
    max_tries = max_tries or n * 40
    while len(rows) < n and tries < max_tries:
        tries += 1
        one = forms["one"] < single_share * (len(rows) + 1)
        if one:
            req, lits = single(rng)
            row = {"kind": "split", "request": req, "jobs": [req], "source": "grammar:one", "glue": "one", "form": "one"}
            lit_groups, job_groups = [lits], None
        else:
            form = rng.choices([f for f, _ in FORMS], [w for _, w in FORMS])[0]
            k = rng.choices([s for s, _ in SIZES], [w for _, w in SIZES])[0]
            frames = chain(rng, k)
            if frames is None:
                why["no chain"] += 1
                continue
            got = build(form, frames, rng)
            if got is None:
                why[f"{form}: not built"] += 1
                continue
            req, jobs, lit_groups, job_groups = got
            row = {"kind": "split", "request": req, "jobs": jobs, "source": f"grammar:{form}", "glue": "grammar",
                   "form": form}
        if len(row["request"]) > MAX_REQUEST:
            why["too long"] += 1
            continue
        if row["request"].lower() in seen:
            why["same request"] += 1
            continue
        p = row_problems(row, lit_groups, job_groups)
        row["literals"] = sorted({l for ls in lit_groups for l in ls})       # in the request, verbatim
        row["job_literals"] = job_groups or lit_groups                       # per job, in that job's text
        if p:
            why[f"{row['form']}: " + p[0].split(":")[0]] += 1
            continue
        seq = has_seq_word(row["request"])
        if seq and n_seq + 1 > (1 - NO_SEQ_SHARE) * (len(rows) + 1):
            why["sequence-word quota"] += 1
            continue
        if guard is not None and guard.leaks(row["request"]):
            why["close to an eval prompt"] += 1
            continue
        seen.add(row["request"].lower())
        n_seq += seq
        forms[row["form"]] += 1
        rows.append(row)
    stats = {"rows": len(rows), "forms": dict(forms), "jobs": dict(Counter(len(r["jobs"]) for r in rows)),
             "no_seq_share": round(1 - n_seq / max(1, len(rows)), 3),
             "long_hinglish": sum(1 for r in rows if r["form"] == "hinglish" and len(r["request"]) > W.HING_MAX_CHARS),
             "tries": tries, "skipped": dict(why.most_common())}
    return rows, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=7500)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--examples", type=int, default=0, help="print K rows")
    a = ap.parse_args(argv)
    rows, st = make_grammar_split_rows(a.n, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, a.out)
    print(f"wrote {len(rows):,} grammar split rows to {a.out}  " + json.dumps({k: v for k, v in st.items() if k != "skipped"}))
    print("   skipped: " + json.dumps(st["skipped"]))
    for r in random.Random(a.seed).sample(rows, min(a.examples, len(rows))):
        print(f"[{r['form']}] {r['request']}\n    => {r['jobs']}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
