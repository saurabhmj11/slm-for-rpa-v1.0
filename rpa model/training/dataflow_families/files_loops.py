"""Per-file loops with conditions: list the files, then decide for EACH file what to do with it.

Teaches (beyond files_age.py): the test sits INSIDE the loop on the loop item (file/date_is older / newer, file/size_is,
file/get_info size_bytes, file/has_extension routing with else-if, file/exists before a copy), copy-then-delete the
ORIGINAL (the loop item), rename by moving to a name built from the item, read each file with the reader that fits its
type and act on what it says, and collect a report row per file into a table / CSV written at the end.

Single-file copy / move always targets a FILE path built from the destination folder and the item's name
(file/get_name -> "${dest_folder}/${file_name}"), never the bare folder. When the request does not ask for a per-file
check, the filter sometimes sits on file/list itself (older_than_days / modified_within_days / min_size_bytes / sort_by).
List / item / destination / name variables are randomised so the model does not learn one fixed spelling."""
import re

from gen_targeted import FOLDERS, DAYS, pick, fsnake, person, typo, CASUAL, FORMAL
from dataflow_families import format_phrases as FP   # OOA_DISJOINT_FORMATS (off: not read)

# ------------------------------------------------------------------------------------------------------------ wording

CASUAL_NS = [c for c in CASUAL if "morning" not in c]   # these flows have no trigger: no schedule phrases
# a core that opens with 'for each ...' / 'for every ...' is not a verb phrase: 'i need a bot to for each file' and
# 'Build a flow that will for each ...' are broken English, so such cores only get wrappers that end in ':' or ','
CASUAL_FOR = ["hey, {r}", "{r} pls", "{r} thanks", "quick one: {r}", "need a bot for this: {r}", "can you set this up: {r}"]
FORMAL_FOR = ["I need a bot that does this: {r}.", "Please build a flow that does the following: {r}.",
              "Create an automation for this: {r}.", "We need a process that works like this: {r}.", "Please, {r}."]


def style(core, rng, hinglish=None, p_hing=0.125):
    """gen_targeted.style without the schedule suffix ('..., every morning'): nothing in these flows schedules them."""
    if hinglish and rng.random() < p_hing:
        r = rng.choice(hinglish) if isinstance(hinglish, list) else hinglish
        return typo(r, rng) if rng.random() < 0.1 else r
    not_verb = core.lower().startswith("for ")
    x = rng.random()
    if x < 0.35:
        r = core[0].upper() + core[1:]
        r = r if r.endswith((".", "?", "!")) else r + "."
    elif x < 0.6:
        r = rng.choice(CASUAL_FOR if not_verb else CASUAL_NS).format(r=core[0].lower() + core[1:]).rstrip(".")
    elif x < 0.85:
        r = rng.choice(FORMAL_FOR if not_verb else FORMAL).format(r=core[0].lower() + core[1:].rstrip("."))
    else:
        r = core.lower().rstrip(".")
    if rng.random() < 0.12:
        r = typo(r, rng)
    return r


def ref(v):
    return "${" + v + "}"


def sty(core, rng, hing=None, lits=(), p_hing=0.125):
    """style() with the literals kept exactly as written (no lowercasing, no typos): folder names, column / sheet names,
    words searched for, regexes, prefixes ... from the slot vocabulary below, plus lits."""
    words = sorted({w for w in (_VOCAB | set(lits)) if w}, key=len, reverse=True)
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9_])")
    keep = []

    def rep(m):
        keep.append(m.group(0))
        return f"§{len(keep) - 1}§"
    h = [pat.sub(rep, x) for x in hing] if hing else None
    r = style(pat.sub(rep, core), rng, h, p_hing)
    return re.sub(r"§(\d+)§", lambda m: keep[int(m.group(1))], r)


# ------------------------------------------------------------------------------------------------------------ slots

FT = [("pdf", "PDFs", "PDF files"), ("xlsx", "Excel files", "xlsx workbooks"), ("csv", "CSV files", "csv exports"),
      ("docx", "docx files", "Word .docx files"), ("txt", "text files", "txt files"), ("log", "log files", "log files"),
      ("jpg", "jpg photos", "jpg images"), ("zip", "zip files", "zip archives"), ("png", "png images", "png screenshots"),
      ("xml", "XML files", "xml files")]
DESTS = ["Archive", "Old Files", "Processed", "Done", "Backup", "Review", "Cold Storage", "Checked", "History", "Completed"]
OTHERS = ["Current", "Active", "Recent", "Working", "Live"]
MOVE_SUBS = ["Archive", "Old", "Done", "Review", "Hold", "Sorted", "Moved", "Flagged"]
COPY_SUBS = ["Review", "Flagged", "Copies", "For Review", "Check", "Escalations"]
WORDS = ["Overdue", "Urgent", "Error", "Failed", "Cancelled", "Approved", "Rejected", "Pending", "Duplicate", "Refund"]
STATUS_COLS = ["Status", "Result", "State", "Stage"]
NUM_COLS = ["Amount", "Total", "Balance", "Value", "Outstanding", "Net Amount", "Invoice Total", "Quantity"]
SHEETS = ["Sheet1", "Data", "Summary", "Invoices", "Orders", "Report", "Q3", "Export"]
MB = [1, 2, 5, 10, 20, 25, 50, 100, 200]
KB = [1, 2, 5, 10, 20, 50, 100]
BIG = [0.5, 1, 2, 3]   # millions of bytes

LIST_NAMES = {
    None: [("files", "file"), ("items", "item"), ("file_list", "f"), ("matches", "match"), ("entries", "entry"), ("files", "file")],
    "pdf": [("pdfs", "pdf"), ("pdf_files", "pdf_file"), ("files", "file"), ("docs", "doc")],
    "xlsx": [("workbooks", "workbook"), ("excel_files", "xl_file"), ("files", "file"), ("books", "wb")],
    "csv": [("csv_files", "csv_file"), ("exports", "export"), ("files", "file")],
    "docx": [("docs", "doc"), ("word_files", "word_file"), ("files", "file")],
    "txt": [("text_files", "txt_file"), ("files", "file"), ("notes", "note")],
    "log": [("logs", "log_file"), ("log_files", "lf"), ("files", "file")],
    "jpg": [("photos", "photo"), ("images", "img"), ("files", "file")],
    "png": [("images", "image"), ("screenshots", "shot"), ("files", "file")],
    "zip": [("zips", "zip_file"), ("archives", "archive"), ("files", "file")],
    "xml": [("xml_files", "xml_file"), ("files", "file"), ("docs", "doc")],
}
NAME_VARS = ["file_name", "name", "fname", "filename"]
COUNT_VARS = ["file_count", "n_files", "total_files", "how_many"]
SORTS = [("modified", False, "oldest first"), ("modified", True, "newest first"), ("size", True, "largest first"),
         ("size", False, "smallest first"), ("name", False, "sorted by name")]


def ftype(rng, allow_all=True, choices=None):
    """(ext or None, plural word); None = every file in the folder (no pattern)."""
    if allow_all and rng.random() < 0.2:
        return None, "files"
    ext, a, c = rng.choice(choices or FT)
    return ext, rng.choice([a, c])


def each(ext, what):
    """'every file' for an untyped listing, else 'each of the PDFs'."""
    return "every file" if ext is None else f"each of the {what}"


def listing(b, rng, sv, ext, desc, count=False, subfolders=False, extra=None):
    """file/list with randomised output / item names. Returns (step, list var, item var, count var or None)."""
    lname, item = rng.choice(LIST_NAMES.get(ext, LIST_NAMES[None]))
    args = {"folder": sv}
    if ext:
        args["pattern"] = f"*.{ext}"
    if subfolders:
        args["include_subfolders"] = True
    args.update(extra or {})
    out = {"files": lname}
    cnt = None
    if count:
        cnt = rng.choice(COUNT_VARS)
        out["count"] = cnt
    return b.s("ooa.file/list", desc, args, out), lname, item, cnt


def dest(b, rng, folder, desc=None):
    """Declare a destination-folder input under a varied name that no other input uses yet."""
    opts = [fsnake(folder), fsnake(folder), "target_folder", "dest_folder", "destination_folder", "out_folder"]
    rng.shuffle(opts)
    name = next((n for n in opts if n not in b.declared), fsnake(folder) + "_2")
    b.inp(name, desc or f"The {folder} folder.")
    return name


def get_name(b, rng, item, out_ext=False):
    nv = rng.choice(NAME_VARS)
    out = {"name": nv}
    if out_ext:
        out["extension"] = "ext"
    return b.s("ooa.file/get_name", rng.choice(["Get the file name", "Get the name of the file", "Read the file's name"]),
               {"path": "$" + item}, out), nv


def into(dv, nv):
    return ref(dv) + "/" + ref(nv)


def clash(rng, act, p=0.5):
    """What to do when a file of that name is already in the target (file/copy and file/move stop with an error by
    default, which ends the run halfway through the loop, and every re-run of a copy hits it). Returns (policy or None,
    request text); the text must go into the request whenever the policy is set."""
    if rng.random() >= p:
        return None, ""
    if act == "copy" and rng.random() < 0.45:
        return "overwrite", rng.choice(["; if a file with the same name is already there, overwrite it",
                                        " (replace any copy of the same name that is already there)",
                                        "; replace files of the same name that are already in the target folder"])
    return "keep_both", rng.choice(["; if a file with the same name is already there, keep both",
                                    " (when the name is already taken there, keep both files)",
                                    "; never replace a file that is already there - keep both under a free name"])


def move_or_copy(b, rng, act, item, dv, nv, desc, log=None, overwrite=False, policy=None):
    """One file/move or file/copy of the loop item to <folder>/<name>; with log=(templates) also a log line using the
    step's output path; policy 'overwrite' / 'keep_both' says what to do when the target name is taken. Returns the
    list of steps."""
    args = {"source": "$" + item, "target": into(dv, nv)}
    if overwrite or policy == "overwrite":
        args["overwrite"] = True
    elif policy == "keep_both":
        args["keep_both"] = True
    if log:
        ov = rng.choice(["moved_to", "new_path", "dest_path"] if act == "move" else ["copied_to", "copy_path", "dest_path"])
        st = b.s(f"ooa.file/{act}", desc, args, {"path": ov})
        msg = rng.choice(log).replace("{item}", ref(item)).replace("{name}", ref(nv)).replace("{out}", ref(ov))
        return [st, b.log(msg, rng.choice(["Log it", f"Log the {act}", "Write a log line"]))]
    return [b.s(f"ooa.file/{act}", desc, args)]


MOVE_LOGS = ["Moved {item} to {out}", "{name} moved to {out}", "Moved {name} -> {out}"]
COPY_LOGS = ["Copied {item} to {out}", "{name} copied to {out}", "Copy of {name} saved as {out}"]


# --------------------------------------------------------------------------------------------- 1. age inside loop

AGE_OLD = [("is older than {d} days", "are older than {d} days"), ("is more than {d} days old", "are more than {d} days old"),
           ("was last modified over {d} days ago", "were last modified over {d} days ago"),
           ("has not been changed in the last {d} days", "have not been changed in the last {d} days")]
AGE_NEW = [("was modified in the last {d} days", "were modified in the last {d} days"),
           ("was changed within the last {d} days", "were changed within the last {d} days"),
           ("is less than {d} days old", "are less than {d} days old")]
CREATED_OLD = [("was created more than {d} days ago", "were created more than {d} days ago")]
CREATED_NEW = [("was created in the last {d} days", "were created in the last {d} days")]


def f_age_branch(B, rng):
    b = B()
    src = rng.choice(FOLDERS)
    dst = rng.choice([d for d in DESTS if d != src])
    other = rng.choice(OTHERS)
    ext, what = ftype(rng)
    ev = each(ext, what)
    days = rng.choice(DAYS)
    created = rng.random() < 0.2
    shape = rng.choice(["old_move", "old_move_else_copy", "old_delete", "new_copy", "new_copy_else_move", "old_move"])
    old = shape.startswith("old")
    a1, ap = rng.choice((CREATED_OLD if old else CREATED_NEW) if created else (AGE_OLD if old else AGE_NEW))
    age1, agep = a1.format(d=days), ap.format(d=days)
    sv = b.inp(fsnake(src), f"The {src} folder.")
    final = rng.random() < 0.4
    subf = rng.random() < 0.15 and shape != "new_copy"    # flat copies with overwrite would clobber same-named files
    if shape == "new_copy":
        dst = rng.choice([d for d in DESTS if d not in ("Old Files", "Cold Storage", "History", src)])
    prefilter = not created and shape in ("old_move", "old_delete", "new_copy") and rng.random() < 0.35
    extra = ({"older_than_days": days} if old else {"modified_within_days": days}) if prefilter else None
    lst, L, I, cnt = listing(b, rng, sv, ext, f"List the {what} in {src}" + (f" that {agep}" if prefilter else ""),
                             count=final, subfolders=subf, extra=extra)
    X = "$" + I
    sub = rng.choice([" (subfolders too)", " including subfolders"]) if subf else ""
    logit = rng.random() < 0.75
    else_, tail, pre = None, "", []
    # what to do when the name is taken in the target (new_copy always overwrites); moves never overwrite here
    pol, ptxt = clash(rng, "move") if shape != "new_copy" and shape != "old_delete" else (None, "")
    if shape == "old_move":
        dv = dest(b, rng, dst)
        nm, nv = get_name(b, rng, I)
        body = [nm] + move_or_copy(b, rng, "move", I, dv, nv, f"Move it to {dst}", MOVE_LOGS if logit else None, policy=pol)
        if not prefilter and rng.random() < 0.35:
            else_ = [b.log(rng.choice(["Kept " + ref(I), ref(I) + " stays in " + src, "Not old enough: " + ref(I)]), "Log the file that stays")]
            tail = rng.choice([", and log the ones that stay", "; log every file that is kept"])
        temps = [f"go through {ev} in {src}{sub} one by one and move it to {dst} if it {age1}{tail}",
                 f"check {ev} in the {src} folder{sub}; the ones that {agep} should be moved to {dst}{tail}",
                 f"for {ev} in {src}{sub}, if it {age1}, archive it into {dst}{tail}",
                 f"move only the {what} in {src}{sub} that {agep} into the {dst} folder{tail}"]
        hing = [f"{src} folder ki {what} check karo, jo {days} din se purani hai unko {dst} me move kar do"] if old and not created and not subf else None
    elif shape == "old_move_else_copy":
        dv, ov = dest(b, rng, dst), dest(b, rng, other)
        nm, nv = get_name(b, rng, I)
        pre = [nm]
        body = move_or_copy(b, rng, "move", I, dv, nv, f"Move it to {dst}", MOVE_LOGS if logit else None, policy=pol)
        else_ = move_or_copy(b, rng, "copy", I, ov, nv, f"Copy it to {other}", COPY_LOGS if logit else None, policy=pol)
        temps = [f"for {ev} in {src}: if it {age1} move it to {dst}, otherwise copy it to {other}",
                 f"sort the {what} in {src} by age - anything that {age1} gets moved into {dst}, and the rest get copied to {other}",
                 f"loop over the {what} in {src}{sub}; move the ones that {agep} to {dst} and put a copy of the rest in {other}"]
        hing = None
    elif shape == "old_delete":
        dl = b.s("ooa.file/delete", "Delete the file", {"path": X}, {"deleted": "deleted"} if logit and rng.random() < 0.3 else None)
        body = [dl]
        if logit:
            body.append(b.log(("Deleted " + ref(I) + " (${deleted})") if dl.get("out") else
                              rng.choice(["Deleted " + ref(I), "Removed old file " + ref(I)]), "Log the deleted file"))
        if not prefilter and rng.random() < 0.4:
            else_ = [b.log(rng.choice(["Kept " + ref(I), ref(I) + " is recent, kept"]), "Log the file that is kept")]
            tail = rng.choice([", and write a log line for each file that is kept", "; log the files that are kept"])
        temps = [f"check {ev} in {src}{sub} and delete it if it {age1}{tail}",
                 f"go through the {what} in {src} one at a time and remove the ones that {agep}{tail}",
                 f"clean up {src}: for {ev}, delete it only when it {age1}{tail}",
                 f"delete the {what} in {src}{sub} that {agep}{tail}"]
        hing = [f"{src} me jo {what} {days} din se purani hai unko delete kar do"] if old and not created and not subf else None
    elif shape == "new_copy":
        dv = dest(b, rng, dst)
        nm, nv = get_name(b, rng, I)
        body = [nm] + move_or_copy(b, rng, "copy", I, dv, nv, f"Copy it to {dst}", COPY_LOGS if logit else None, overwrite=True)
        temps = [f"copy the {what} in {src} that {agep} into {dst}, replacing older copies there",
                 f"for {ev} in {src}{sub}, if it {age1}, copy it to {dst} (overwrite if it's already there)",
                 f"back up only the recent {what}: anything in {src} that {age1} should be copied over to {dst}, overwriting"]
        hing = None
    else:  # new_copy_else_move
        dv, ov = dest(b, rng, other), dest(b, rng, dst)
        nm, nv = get_name(b, rng, I)
        pre = [nm]
        body = move_or_copy(b, rng, "copy", I, dv, nv, f"Copy it to {other}", COPY_LOGS if logit else None, policy=pol)
        else_ = move_or_copy(b, rng, "move", I, ov, nv, f"Move it to {dst}", MOVE_LOGS if logit else None, policy=pol)
        temps = [f"go through the {what} in {src}: the ones that {agep} get copied to {other}, everything else is moved to {dst}",
                 f"for {ev} in {src}, copy it to {other} if it {age1}; if not, move it into {dst}"]
        hing = None
    if prefilter:
        # the filter sits on file/list, so the request must read as a filter, not as a per-file "if it ..." test
        temps = [t for t in temps if not any(w in t for w in ("one by one", "one at a time", " if it ", "when it "))]
        inner = pre + body
    else:
        cargs = {"path": X, "operator": "older_than_days" if old else "newer_than_days", "days": days}
        if created:
            cargs["which"] = "created"
        inner = pre + [b.if_({"condition": "ooa.file/date_is", "args": cargs}, body, f"If it {age1}", else_)]
    core = pick(rng, temps)
    if subf and sub not in core:      # every template that lacks the slot still has to say it
        core += rng.choice(["; include the subfolders", " (look in subfolders too)"])
    core += ptxt
    steps = [lst, b.loop("$" + L, I, inner, rng.choice([f"For each file in {src}", f"For each of the {what}", "Go through the files"]), "String")]
    if final and prefilter:   # file/list kept only the matching files: its count is the number acted on, not checked
        done = {"old_move": "moved", "old_delete": "deleted", "new_copy": "copied"}[shape]
        steps.append(b.log(rng.choice([f"{done.capitalize()} {ref(cnt)} files from {src}", f"{src}: {ref(cnt)} files {done}"]),
                           f"Log how many files were {done}"))
        core += rng.choice([f", then log how many files were {done}", f"; at the end log the number of files {done}"])
    elif final:
        steps.append(b.log(rng.choice([f"Checked {ref(cnt)} files in {src}", f"{src}: {ref(cnt)} files looked at"]), "Log how many files were checked"))
        core += rng.choice([", then log how many files were checked", "; at the end log the number of files looked at"])
    if tail or final or pol:      # the Hinglish lines only say the core action
        hing = None
    return sty(core, rng, hing, [src, dst, other]), b.flow(f"{src}: act on files by age", steps)


# ----------------------------------------------------------------------------------------------- 2. size per file

def f_size_check(B, rng):
    b = B()
    src = rng.choice(FOLDERS)
    ext, what = ftype(rng)
    ev = each(ext, what)
    shape = rng.choice(["big_move", "small_flag", "empty_delete", "bytes_report", "big_move"])
    sv = b.inp(fsnake(src), f"The {src} folder.")
    final = rng.random() < 0.3
    logit = rng.random() < 0.75
    else_, pre, after, head, tail = None, [], [], [], ""
    extra = None
    if shape == "bytes_report":
        m = rng.choice(BIG)
        nbytes = int(m * 1000000)
        prefilter = rng.random() < 0.4
        if prefilter:
            extra = {"min_size_bytes": nbytes}
    lst, L, I, cnt = listing(b, rng, sv, ext, f"List the {what} in {src}", count=final, extra=extra)
    X = "$" + I
    if shape == "big_move":
        n = rng.choice(MB)
        dst = rng.choice(["Large Files", "Big Files", "Oversized", "To Compress", "Review"])
        cond = {"condition": "ooa.file/size_is", "args": {"path": X, "operator": "gt", "size": n, "unit": "MB"}}
        dv = dest(b, rng, dst)
        nm, nv = get_name(b, rng, I)
        body0 = [nm] + move_or_copy(b, rng, "move", I, dv, nv, f"Move it to {dst}", MOVE_LOGS if logit else None)
        if rng.random() < 0.3:
            else_ = [b.log(rng.choice([ref(I) + " is under the limit", ref(I) + " is small enough, left in place"]), "Log the files that stay")]
            tail = rng.choice([", and log the ones that are fine", "; write a log line for every file that stays"])
        size = rng.choice([f"bigger than {n} MB", f"larger than {n} MB", f"over {n} MB", f"more than {n} MB in size"])
        core = pick(rng, [f"check the size of {ev} in {src} and move any that are {size} into {dst}{tail}",
                          f"for {ev} in the {src} folder, if it's {size}, move it to {dst}{tail}",
                          f"go through the {what} in {src} file by file and shift the ones {size} to the {dst} folder{tail}"])
        hing = [f"{src} me jo {what} {n} MB se badi hai unko {dst} me daal do"]
        desc = f"If it is over {n} MB"
    elif shape == "small_flag":
        n = rng.choice(KB)
        dst = rng.choice(["Check", "Incomplete", "Suspect", "Broken", "Review"])
        cond = {"condition": "ooa.file/size_is", "args": {"path": X, "operator": "lt", "size": n, "unit": "KB"}}
        dv = dest(b, rng, dst)
        nm, nv = get_name(b, rng, I)
        pre = [nm]
        body0 = move_or_copy(b, rng, "move", I, dv, nv, f"Move it to {dst}", None) + \
            [b.log(ref(nv) + rng.choice([f" is smaller than {n} KB, moved to {dst}", f" looks incomplete (under {n} KB)"]), "Log a warning", "warning")]
        if rng.random() < 0.5:
            ok = rng.choice(["Processed", "Ready", "Good"])
            ov = dest(b, rng, ok)
            else_ = move_or_copy(b, rng, "copy", I, ov, nv, f"Copy it to {ok}", COPY_LOGS if logit else None)
            tail = rng.choice([f"; the others should be copied to {ok}", f", and copy the rest to {ok}"])
        size = rng.choice([f"smaller than {n} KB", f"under {n} KB", f"less than {n} KB"])
        core = pick(rng, [f"for {ev} in {src}, if it is {size} it is probably incomplete - move it to {dst} and log a warning{tail}",
                          f"look at {ev} in {src}; move any file {size} to {dst} with a warning in the log{tail}"])
        hing = None
        desc = f"If it is under {n} KB"
    elif shape == "empty_delete":
        iv = rng.choice(["info", "details", "props"])
        pre = [b.s("ooa.file/get_info", "Get the file details", {"path": X}, {"info": iv})]
        cond = f"${iv}.size_bytes == 0"
        body0 = [b.s("ooa.file/delete", "Delete the empty file", {"path": X})]
        if logit:
            body0.append(b.log(f"Deleted empty file ${{{iv}.name}}", "Log it"))
        if rng.random() < 0.5:
            else_ = [b.log(f"${{{iv}.name}}: ${{{iv}.size_bytes}} bytes", "Log the size of the others")]
            tail = ", and log the size of every other file"
        core = pick(rng, [f"delete {'every file' if ext is None else 'each of the ' + what} in {src} that is empty (0 bytes){tail}",
                          f"go through the {what} in {src}, get each file's size, and if it is 0 bytes remove it{tail}",
                          f"clean up {src} by deleting the 0 byte {what}{tail}"])
        hing = [f"{src} me jo {what} 0 bytes ki hai (khaali) unko delete kar do"]
        desc = "If the file is empty"
    else:  # bytes_report
        rp = rng.choice(["report_path", "report_file", "big_files_report"])
        b.inp(rp, f"The text report of large files in {src}.", ext="txt")
        rpv = "$" + rp
        head = [b.s("ooa.file/write_text", "Start the report with a header line", {"path": rpv, "text": "File,Size in bytes\n"})]
        iv = rng.choice(["info", "details", "props"])
        pre = [b.s("ooa.file/get_info", "Get the file details", {"path": X}, {"info": iv})]
        line = b.s("ooa.file/write_text", "Add a line to the report", {"path": rpv, "text": f"${{{iv}.name}},${{{iv}.size_bytes}}\n", "append": True})
        if prefilter:
            cond, body0 = None, [line]
            core = pick(rng, [f"list only the {what} in {src} that are at least {nbytes} bytes and write each one's name and size in bytes as a line in a report text file, after a header line",
                              f"make a report of the {what} in {src} of {nbytes} bytes or more: one line per file with the name and the size in bytes, header line first"])
        else:
            cond = f"${iv}.size_bytes > {nbytes}"
            body0 = [line]
            core = pick(rng, [f"for {ev} in {src}, read its size and if it is over {nbytes} bytes add its name and size as a line to a report text file",
                              f"make a report of the {what} in {src} bigger than {nbytes} bytes: one line per file with the name and the size in bytes, after a header line",
                              f"list the {what} in {src}, check each one's size in bytes, and write the ones above {nbytes} bytes into a report file"])
        if logit:
            after = [b.log("Large file report written to " + ref(rp), "Log where the report is")]
            core += rng.choice([", then log where the report is", "; log the report path at the end"])
        hing = None
        desc = f"If it is over {nbytes} bytes"
    inner = pre + ([b.if_(cond, body0, desc, else_)] if cond else body0)
    steps = head + [lst, b.loop("$" + L, I, inner, rng.choice(["For each file", f"For each of the {what}", f"Go through {src}"]), "String")] + after
    if final:
        steps.append(b.log(rng.choice([f"Looked at {ref(cnt)} files in {src}", f"{ref(cnt)} files checked"]), "Log the total"))
        core += rng.choice([", then log how many files there were", " and finally log the file count"])
    if tail or final:
        hing = None
    return sty(core, rng, hing, [src]), b.flow(f"{src}: act on files by size", steps)


# ------------------------------------------------------------------------------------------ 3. extension routing

# (target folder, [(what the request calls them, the extensions that name covers)]): a generic name ('Word documents',
# 'images') takes every extension of that kind; a name that spells the extension ('docx files', 'jpg and png images')
# takes only those, so a .doc / .jpeg the user did not name is left alone
CATS = [("PDFs", [("PDFs", "pdf"), ("PDF files", "pdf"), ("pdf files", "pdf")]),
        ("Excel", [("Excel files", "xlsx, xls"), ("spreadsheets", "xlsx, xls"), ("xlsx files", "xlsx")]),
        ("Word", [("Word documents", "docx, doc"), ("Word files", "docx, doc"), ("docx files", "docx")]),
        ("Images", [("images", "jpg, jpeg, png"), ("photos", "jpg, jpeg, png"), ("jpg and png images", "jpg, png")]),
        ("CSV", [("CSV files", "csv"), ("csv exports", "csv")]), ("Zips", [("zip files", "zip"), ("zip archives", "zip")]),
        ("Text", [("text files", "txt"), ("txt files", "txt")]),
        ("Presentations", [("PowerPoint decks", "pptx, ppt"), ("pptx files", "pptx")])]


def f_ext_route(B, rng):
    b = B()
    src = rng.choice(["Downloads", "Incoming", "Shared", "Scans", "Desktop", "Inbox Files", "Unsorted", "Vendor Docs", "Temp"])
    k = rng.choice([2, 2, 3, 3, 4])
    cats = rng.sample(CATS, k)
    copy = rng.random() < 0.25
    via_name = rng.random() < 0.3
    sv = b.inp(fsnake(src), f"The {src} folder.")
    final = rng.random() < 0.3
    subf = rng.random() < 0.15
    lst, L, I, cnt = listing(b, rng, sv, None, f"List the files in {src}", count=final, subfolders=subf)
    sub = " (including subfolders)" if subf else ""
    act = "copy" if copy else "move"
    verb = act.capitalize()
    nm, nv = get_name(b, rng, I, out_ext=via_name)
    logit = rng.random() < 0.3
    pol, ptxt = clash(rng, act, 0.45)
    branches, parts, parts_h = [], [], []
    for folder, names in cats:
        nmw, exts = rng.choice(names)
        # with subfolders listed, a target inside src would be listed again (and copied onto itself): keep it outside
        dname = f"{src}\\{folder}" if rng.random() < 0.5 and not subf else folder
        dv = dest(b, rng, folder, f"The {dname} folder.")
        st = move_or_copy(b, rng, act, I, dv, nv, f"{verb} it to {dname}", (MOVE_LOGS if act == "move" else COPY_LOGS) if logit else None,
                          policy=pol)
        es = [e.strip() for e in exts.split(",")]
        if via_name:
            cond = " or ".join(f"lower($ext) == '{e}'" for e in es)
        else:
            cond = {"condition": "ooa.file/has_extension", "args": {"path": "$" + I, "extensions": exts}}
        branches.append((cond, st, f"If it is one of the {nmw}"))
        fw = dname if "\\" in dname else f"the {dname} folder"      # never 'PDFs to PDFs'
        parts.append(f"{nmw} to {fw}")
        parts_h.append(f"{nmw} {dname} folder me")
    els = rng.choice(["other", "log", "none"])
    else_ = None
    if els == "other":
        ot = rng.choice(["Other", "Misc", "Unsorted Files", "Everything Else"])
        ov = dest(b, rng, ot)
        else_ = move_or_copy(b, rng, act, I, ov, nv, f"{verb} it to {ot}", None, policy=pol)
        etail = rng.choice([f", and anything else to the {ot} folder", f"; everything else goes to the {ot} folder", f". Any other file type: the {ot} folder"])
    elif els == "log":
        else_ = [b.log(rng.choice([f"Left {ref(nv)} where it is (unknown type)", f"No folder for {ref(nv)}, skipped"]), "Log the file that is not sorted")]
        etail = rng.choice([". Leave other files where they are but log them", "; log any other file and leave it alone"])
    else:
        etail = rng.choice(["", ". Leave everything else alone"])
    first, rest = branches[0], branches[1:]
    node = b.if_(first[0], first[1], first[2], else_)
    if rest:
        node["elseIf"] = [{"condition": c, "children": ch} for c, ch, _ in rest]
    body = [nm, node]
    steps = [lst, b.loop("$" + L, I, body, f"For each file in {src}", "String")]
    lst_txt = ", ".join(parts[:-1]) + " and " + parts[-1]
    if copy:
        core = pick(rng, [f"for each file in {src}{sub}, copy it by type: {lst_txt}{etail}",
                          f"go through {src}{sub} and copy every file into a folder by its extension - {lst_txt}{etail}",
                          f"check the type of each file in {src}{sub} and copy {lst_txt}{etail}"])
    else:
        core = pick(rng, [f"sort the files in {src}{sub} by type: move {lst_txt}{etail}",
                          f"go through every file in {src}{sub} and move it by extension - {lst_txt}{etail}",
                          f"for each file in my {src} folder{sub}, check its extension and move {lst_txt}{etail}",
                          f"tidy up {src}{sub}: one file at a time, move {lst_txt}{etail}"])
    core += ptxt
    if final and els == "other":   # every listed file was moved / copied somewhere: the list count is the number sorted
        steps.append(b.log(rng.choice([f"Sorted {ref(cnt)} files from {src}", f"{src}: {ref(cnt)} files handled"]), "Log the total"))
        core += rng.choice([", then log how many files were sorted", "; log the count at the end"])
    elif final:                    # some files were left alone: file/list's count is the files looked at, not sorted
        steps.append(b.log(rng.choice([f"Checked {ref(cnt)} files in {src}", f"{src}: {ref(cnt)} files looked at"]), "Log how many files were checked"))
        core += rng.choice([", then log how many files were looked at", "; at the end log the number of files checked"])
    hing = None if els != "none" else         [f"{src}{' (subfolders bhi)' if subf else ''} ki files ko type ke hisaab se alag folders me {act} karo: " + ", ".join(parts_h[:-1]) + " aur " + parts_h[-1]]
    if final or pol:
        hing = None
    return sty(core, rng, hing, [src] + parts + parts_h), b.flow(f"Sort {src} by file type", steps)


# --------------------------------------------------------------------------------- 4. copy unless already there

def f_copy_if_missing(B, rng):
    b = B()
    src, dst = rng.sample(FOLDERS, 2)
    dst = rng.choice([dst, f"{dst} Backup", f"Backup\\{src}", "Shared Drive", f"Archive {src}"])
    ext, what = ftype(rng)
    ev = each(ext, what)
    del_orig = rng.random() < 0.35
    retry = rng.choice(["none", "none", "step", "loop"])
    mk = rng.random() < 0.3
    sv = b.inp(fsnake(src), f"The {src} folder.")
    dv = dest(b, rng, dst)
    steps = []
    if mk:
        steps.append(b.s("ooa.folder/create", f"Create {dst} if it is missing", {"path": "$" + dv, "fail_if_exists": False}))
    lst, L, I, _ = listing(b, rng, sv, ext, f"List the {what} in {src}")
    steps.append(lst)
    nm, nv = get_name(b, rng, I)
    cond = {"condition": "ooa.file/exists", "args": {"path": into(dv, nv)}}
    skip = [b.log(ref(nv) + rng.choice([" is already in " + dst + ", skipped", " exists in " + dst + ", not copied"]), "Log the skipped file")]
    # the exists check ran first, so on a retry a target of that name can only be this run's half-written copy:
    # retried copies overwrite it, else every attempt after a partial copy fails on 'already exists'
    done = move_or_copy(b, rng, "copy", I, dv, nv, f"Copy it to {dst}", COPY_LOGS, overwrite=retry != "none")
    cp = done[0]
    if del_orig:
        done.append(b.s("ooa.file/delete", "Delete the original", {"path": "$" + I}))
    rtxt = ""
    if retry == "step":
        n, sec = rng.choice([2, 3, 3, 5]), rng.choice([10, 30, 60])
        b.retry(cp, n, sec * 1000)
        rtxt = rng.choice([f"If a copy fails, retry it up to {n} times, {sec} seconds apart.",
                           f"The share is flaky, so retry each copy {n} times with a {sec} second wait."])
        rtxt = rtxt[:-1] + rng.choice([" (a retry may overwrite the half-written copy).", "; a retry replaces any partial copy it left."])
        else_ = done
    elif retry == "loop":
        # only the copy (and its log) is retried; the delete of the original happens after the loop, once a copy
        # worked; attempts count from 1; no wait after the last attempt (core/delay is limited to 60 s)
        n, sec = rng.choice([3, 3, 4, 5]), rng.choice([15, 30, 60])
        b.local("attempt", "Number")
        fl = rng.choice(["copied", "copy_ok", "done_ok"])
        b.local(fl, "Boolean")
        init = b.s("core/set", "Not copied yet", {"variable": fl, "value": False})
        tr = b.try_(done[:2] + [b.s("core/set", "Remember the copy worked", {"variable": fl, "value": True}),
                                b.s("core/break", "Copied, stop retrying", {})],
                    [b.log("Attempt ${attempt} of " + str(n) + " failed for " + ref(nv) + ": ${error_message}", "Log the failure", "warning"),
                     b.if_(f"$attempt < {n}", [b.s("core/delay", f"Wait {sec} seconds", {"seconds": sec})],
                           "Wait unless this was the last attempt")], "Try the copy")
        lp = {"id": "", "action": "core/loop", "description": f"Up to {n} attempts",
              "args": {"iterator": "times", "count": n, "start": 1, "index": "attempt"}, "children": [tr]}
        fail = b.log(f"Gave up on {ref(nv)} after {n} attempts", "Log the file that could not be copied", "error")
        if del_orig:
            after = b.if_(f"${fl}", [done[2]], "If the copy worked", [fail])
        else:
            after = b.if_(f"not ${fl}", [fail], f"If all {n} attempts failed")
        else_ = [init, lp, after]
        rtxt = rng.choice([f"Try each copy up to {n} times and wait {sec} seconds after a failure; if all {n} attempts fail, log an error",
                           f"If copying a file fails, wait {sec} seconds and try again, {n} attempts at most, and log an error when it never works"])
        if del_orig:
            rtxt += rng.choice([" and keep that original.", " (its original stays where it is)."])
        else:
            rtxt += "."
        rtxt += rng.choice([" A retry may overwrite the half-written copy.", " Each new attempt replaces any partial copy left by the last one."])
    else:
        else_ = done
    body = [nm, b.if_(cond, skip, f"If {dst} already has it", else_)]
    steps.append(b.loop("$" + L, I, body, rng.choice([f"For each file in {src}", f"For each of the {what}"]), "String"))
    dtxt = rng.choice([" and delete the original once it has been copied", ", and delete each original after its copy is made",
                       "; after copying a file, remove it from " + src]) if del_orig else ""
    mtxt = rng.choice([f"create the {dst} folder if it doesn't exist, then ", f"make sure {dst} exists and "]) if mk else ""
    core = pick(rng, [f"{mtxt}copy {'every file' if ext is None else 'all the ' + what} from {src} to {dst}, but skip any file that is already there{dtxt}",
                      f"{mtxt}for {ev} in {src}, check whether a file with the same name exists in {dst}; if it does, log it and skip it, otherwise copy it over{dtxt}",
                      f"{mtxt}back up the {what} in {src} to {dst} without overwriting - only copy files that aren't in {dst} yet{dtxt}"])
    if rtxt:
        core = core.rstrip(".") + ". " + rtxt
    hing = [f"{src} ki {what} ko {dst} me copy karo, jo pehle se hai usko skip karo" + (" aur copy ke baad original delete kar do" if del_orig else "")]         if retry == "none" and not mk else None
    return sty(core.strip(), rng, hing, [src, dst]), b.flow(f"Copy new files from {src} to {dst}", steps)


# --------------------------------------------------------------------------------------------- 5. rename by move

PREFIXES = ["INV_", "Processed_", "DONE_", "Archived_", "2026_", "FY26_", "Client_", "Scan_", "OLD_", "Final_"]


def f_rename_move(B, rng):
    b = B()
    src = rng.choice(FOLDERS)
    dst = rng.choice([f"{src}\\Renamed", f"{src}\\Done", "Processed", "Archive", "Outgoing", "Ready", "Filed"])
    ext, what = ftype(rng, allow_all=False)
    how = rng.choice(["prefix", "suffix", "mdate", "today", "upper", "spaces"])
    filt = rng.choice(["none", "none", "word", "age", "agelist"])
    sv = b.inp(fsnake(src), f"The {src} folder.")
    dv = dest(b, rng, dst)
    D = ref(dv)
    pre_loop = []
    rn_h = None
    d = rng.choice(DAYS)
    lst, L, I, _ = listing(b, rng, sv, ext, f"List the {what} in {src}",
                           extra={"older_than_days": d} if filt == "agelist" else None)
    X = "$" + I
    bv = rng.choice(["base", "stem", "old_name"])
    body = [b.s("ooa.file/get_name", "Get the name without the extension", {"path": X}, {"name_without_extension": bv})]
    B_ = ref(bv)
    if how == "prefix":
        p = rng.choice(PREFIXES)
        target = D + "/" + p + B_ + "." + ext
        rn = rng.choice([f"add {p} to the front of its name", f"rename it to {p} plus the old name", f"prefix the name with {p}"])
        rn_h = f"naam ke aage {p} lagao"
    elif how == "suffix":
        p = rng.choice(["_done", "_checked", "_v2", "_final", "_archived", "_sent"])
        target = D + "/" + B_ + p + "." + ext
        rn = rng.choice([f"add {p} to the end of its name", f"rename it so the name ends with {p}"])
        rn_h = f"naam ke end me {p} lagao"
    elif how == "mdate":
        pat = rng.choice([None, "yyyy-MM-dd", "ddMMyyyy", "yyyyMMdd", "dd-MM-yyyy"])
        iv = rng.choice(["info", "details"])
        body.append(b.s("ooa.file/get_info", "Get the file details", {"path": X}, {"info": iv}))
        fa = {"value": f"${iv}.modified", "time_zone": "local"}     # the runner's own day, not UTC
        if pat:
            fa["pattern"] = pat
        else:
            fa["standard"] = "ISO_LOCAL_DATE"
        fd = rng.choice(["file_date", "mdate", "changed_on"])
        body.append(b.s("ooa.datetime/format", "Format its modified date", fa, {"text": fd}))
        target = D + "/" + ref(fd) + "_" + B_ + "." + ext
        ptxt = f" as {pat}" if pat else ""
        rn = rng.choice([f"put its last modified date{ptxt} in front of the name", f"rename it to its modified date{ptxt}, an underscore, then the old name"])
    elif how == "today":
        pat = rng.choice([None, "yyyy-MM-dd", "ddMMyyyy", "yyyyMMdd"])
        pre_loop.append(b.s("ooa.datetime/now", "Get the current date and time", {}, {"value": "now"}))
        fa = {"value": "$now", "time_zone": "local"}     # 'today' on the runner, not in UTC
        if pat:
            fa["pattern"] = pat
        else:
            fa["standard"] = "ISO_LOCAL_DATE"
        tv = rng.choice(["today_text", "today", "stamp"])
        pre_loop.append(b.s("ooa.datetime/format", "Format today's date", fa, {"text": tv}))
        target = D + "/" + B_ + "_" + ref(tv) + "." + ext
        ptxt = f" ({pat})" if pat else ""
        rn = rng.choice([f"add today's date{ptxt} to the end of its name", f"rename it to the old name followed by _ and today's date{ptxt}"])
    elif how == "upper":
        nn = rng.choice(["new_name", "upper_name"])
        body.append(b.s("ooa.string/change_case", "Make the name upper case", {"text": "$" + bv, "case": "upper"}, {"result": nn}))
        target = D + "/" + ref(nn) + "." + ext
        rn = rng.choice(["rename it to upper case", "change its name to all capitals"])
    else:
        nn = rng.choice(["new_name", "clean_name"])
        body.append(b.s("ooa.string/replace", "Replace spaces with underscores", {"text": "$" + bv, "find": " ", "replace_with": "_"}, {"result": nn}))
        target = D + "/" + ref(nn) + "." + ext
        rn = rng.choice(["replace the spaces in its name with underscores", "rename it so there are underscores instead of spaces"])
    logit = rng.random() < 0.75
    if logit:
        npv = rng.choice(["new_path", "renamed_to", "moved_to"])
        act = [b.s("ooa.file/move", f"Move it to {dst} under the new name", {"source": X, "target": target}, {"path": npv}),
               b.log(rng.choice([f"Renamed {ref(I)} to {ref(npv)}", f"{ref(bv)} -> {ref(npv)}"]), "Log the new name")]
    else:
        act = [b.s("ooa.file/move", f"Move it to {dst} under the new name", {"source": X, "target": target})]
    ftxt = ""
    if filt == "word":
        w = rng.choice(["draft", "final", "copy", "scan", "invoice", "signed", "old", "temp"])
        cond = {"condition": "ooa.string/contains", "args": {"text": "$" + bv, "find": w, "ignore_case": True}}
        body = body[:1] + [b.if_(cond, body[1:] + act, f"If the name contains {w}")]
        ftxt = rng.choice([f" (only the ones with {w} in the name)", f", but only files whose name contains {w}"])
    elif filt == "age":
        cond = {"condition": "ooa.file/date_is", "args": {"path": X, "operator": "older_than_days", "days": d}}
        body = [b.if_(cond, body + act, f"If it is older than {d} days")]
        ftxt = rng.choice([f" (only those older than {d} days)", f", but only for files more than {d} days old"])
    elif filt == "agelist":
        body = body + act
        ftxt = rng.choice([f" that are older than {d} days", f" not modified in the last {d} days"])
    else:
        body = body + act
    steps = pre_loop + [lst, b.loop("$" + L, I, body, f"For each of the {what}", "String")]
    core = pick(rng, [f"for each of the {what} in {src}{ftxt}, {rn} and move it to {dst}",
                      f"go through the {what} in the {src} folder{ftxt}: {rn}, and put the renamed file in {dst}",
                      f"rename the {what} in {src}{ftxt} - {rn} - and move them into {dst}",
                      f"take each of the {what} from {src}{ftxt}, {rn}, then move it to {dst}"])
    hing = [f"{src} ki har {ext} file ka {rn_h} aur {dst} me move kar do"] if filt == "none" and how in ("prefix", "suffix") else None
    return sty(core, rng, hing, [src, dst]), b.flow(f"Rename {what} from {src}", steps)


# ------------------------------------------------------------------------------- 6. read each file, act on content

def f_content_route(B, rng):
    b = B()
    src = rng.choice(FOLDERS)
    kind = rng.choice(["xlsx", "xlsx", "csv", "csv", "txt", "pdf"])
    act = rng.choice(["move", "move", "copy"])
    dst = rng.choice(MOVE_SUBS if act == "move" else COPY_SUBS)
    dname = rng.choice([f"{src}\\{dst}", dst])
    sv = b.inp(fsnake(src), f"The {src} folder.")
    dv = dest(b, rng, dst, f"The {dname} folder.")
    steps = []
    wtxt, wtxt_h = "", ""
    txt_ext = rng.choice(["log", "txt"])
    if rng.random() < 0.2:
        mins = rng.choice([5, 10, 15, 30])
        pat = {"xlsx": "*.xlsx", "csv": "*.csv", "txt": f"*.{txt_ext}", "pdf": "*.pdf"}[kind]
        steps.append(b.s("ooa.file/wait_for_file", "Wait for the first file to arrive",
                         {"path": "${" + fsnake(src) + "}/" + pat, "timeout_seconds": mins * 60, "stable_seconds": 5}))
        wtxt_h = f"{src} me file aane ka {mins} minutes tak wait karo, phir "
        # file/wait_for_file returns at once when a matching file is already there (it only waits for it to stop
        # growing), so the request never promises to wait for a NEW file
        wtxt = rng.choice([f"wait up to {mins} minutes for a file to land in {src}, then ",
                           f"first wait (max {mins} minutes) until there is at least one {pat[2:]} file in {src}; after that "])
    body = []
    tv = rng.choice(["table", "data", "rows"])
    if kind in ("xlsx", "csv"):
        what = rng.choice(["Excel files", "workbooks", "xlsx files"]) if kind == "xlsx" else rng.choice(["CSV files", "csv exports"])
        lst, L, I, _ = listing(b, rng, sv, kind, f"List the {what}")
        X = "$" + I
        if kind == "xlsx":
            sheet = rng.choice(SHEETS) if rng.random() < 0.4 else None
            body.append(b.s("ooa.excel/open", "Open the workbook", {"path": X, "read_only": True}))
            body.append(b.s("ooa.excel/get_all_cells", "Read the sheet as a table", {"sheet": sheet} if sheet else {}, {"table": tv}))
            body.append(b.s("ooa.excel/close", "Close the workbook", {"save": False}))
            stxt = f" (the {sheet} sheet)" if sheet else ""
        else:
            check0 = rng.random()
            body.append(b.s("ooa.csv/read", "Read the CSV", {"path": X}, {"row_count": "row_count"} if check0 < 0.3 else {"table": tv}))
            stxt = ""
        test = "rows" if kind == "csv" and "row_count" in body[-1]["out"] else rng.choice(["sum", "filter", "empty", "filter"])
        if test == "sum":
            col, n = rng.choice(NUM_COLS), rng.choice([1000, 5000, 10000, 25000, 50000, 100000])
            body.append(b.s("ooa.datatable/sum_column", f"Add up the {col} column", {"table": "$" + tv, "column": col}, {"total": "total"}))
            cond, ctxt = f"$total > {n}", rng.choice([f"the {col} column adds up to more than {n}", f"the total of {col} is over {n}"])
            ctxt_h = f"{col} column ka total {n} se zyada ho"
            logm = ref(I) + ": " + col + " total ${total}"
        elif test == "filter":
            col, w = rng.choice(STATUS_COLS), rng.choice(WORDS)
            body.append(b.s("ooa.datatable/filter", f"Keep the rows where {col} is {w}", {"table": "$" + tv, "column": col, "operator": "eq", "value": w}, {"count": "match_count"}))
            cond, ctxt = "$match_count > 0", rng.choice([f"any row has {w} in the {col} column", f"at least one row's {col} is {w}"])
            ctxt_h = f"kisi bhi row me {col} column {w} ho"
            logm = ref(I) + ": ${match_count} rows with " + w
        elif test == "empty":
            cond, ctxt = {"condition": "ooa.datatable/is_empty", "args": {"table": "$" + tv}}, rng.choice(["it has no data rows", "it is empty"])
            ctxt_h = "usme koi data row na ho"
            logm = ref(I) + " has no rows"
        else:
            n = rng.choice([0, 10, 50, 100, 500, 1000])
            cond = "$row_count == 0" if n == 0 else f"$row_count > {n}"
            ctxt = "it has no rows (0 rows)" if n == 0 else f"it has more than {n} rows"
            ctxt_h = "usme 0 rows ho" if n == 0 else f"usme {n} se zyada rows ho"
            logm = ref(I) + ": ${row_count} rows"
    elif kind == "txt":
        ext = txt_ext
        what = "log files" if ext == "log" else "text files"
        lst, L, I, _ = listing(b, rng, sv, ext, f"List the {what}")
        X = "$" + I
        stxt = ""
        xv = rng.choice(["text", "content", "body_text"])
        body.append(b.s("ooa.file/read_text", "Read the file", {"path": X}, {"text": xv}))
        w = rng.choice(["ERROR", "FATAL", "Exception", "Timeout", "Failed", "Access denied", "WARNING"])
        if rng.random() < 0.5:
            cond, ctxt = f"contains(lower(${xv}), '{w.lower()}')", rng.choice([f"it contains {w} (any case)", f"the text mentions {w}, upper or lower case"])
            ctxt_h = f"usme {w} likha ho (case koi bhi ho)"
            logm = ref(I) + " mentions " + w
        else:
            n = rng.choice([2, 3, 5, 10, 20])
            if rng.random() < 0.5:
                args = {"text": "$" + xv, "find": w, "match_case": False}
                ctxt = rng.choice([f"{w} appears more than {n} times (ignoring case)", f"the word {w}, in any case, shows up more than {n} times"])
                ctxt_h = f"{w} {n} se zyada baar aaye (case ignore karke)"
            else:
                args = {"text": "$" + xv, "find": w, "match_case": True}
                ctxt = rng.choice([f'"{w}" (exact case) appears more than {n} times', f"{w}, written exactly like that, appears more than {n} times"])
                ctxt_h = f"{w} (bilkul isi case me) {n} se zyada baar aaye"
            body.append(b.s("ooa.string/count_occurrences", f"Count {w} in the text", args, {"count": "hits"}))
            cond = f"$hits > {n}"
            logm = ref(I) + ": ${hits} times " + w
    else:  # pdf
        scanned = rng.random() < 0.3
        what = "scanned PDFs" if scanned else "PDFs"
        lst, L, I, _ = listing(b, rng, sv, "pdf", f"List the {what}")
        X = "$" + I
        stxt = ""
        if rng.random() < 0.4 and not scanned:
            n = rng.choice([2, 5, 10, 20, 50])
            body.append(b.s("ooa.pdf/page_count", "Count the pages", {"path": X}, {"count": "pages"}))
            cond, ctxt = f"$pages > {n}", rng.choice([f"it has more than {n} pages", f"it is longer than {n} pages"])
            ctxt_h = f"usme {n} se zyada pages ho"
            logm = ref(I) + ": ${pages} pages"
        else:
            xv = rng.choice(["text", "pdf_text", "content"])
            body.append(b.s("ooa.pdf/read_text_ocr" if scanned else "ooa.pdf/extract_text", "Read the text", {"path": X}, {"text": xv}))
            w = rng.choice(["Invoice Number", "Signature", "PO Number", "GST", "Total Due", "Account Number"])
            cond, ctxt = f"not contains(lower(${xv}), '{w.lower()}')", rng.choice([f"it does NOT mention {w}", f"the words {w} are missing from it"])
            ctxt_h = f"usme {w} nahi likha ho"
            logm = ref(I) + " has no " + w
    verb = act.capitalize()
    pol, ptxt = clash(rng, act, 0.45)
    nm, nv = get_name(b, rng, I)
    body.append(nm)
    ov_ = rng.choice(["dest_path", "new_path", "moved_to" if act == "move" else "copied_to"])
    oargs = {"source": "$" + I, "target": into(dv, nv)}
    if pol:
        oargs[pol] = True
    op = b.s(f"ooa.file/{act}", f"{verb} it to {dname}", oargs, {"path": ov_})
    yes = [op, b.log(logm + " -> " + ref(ov_), "Log what was done")]
    else_ = None
    etxt = ""
    if rng.random() < 0.35:
        ok = rng.choice(["Clean", "OK", "Processed", "Passed"])
        okv = dest(b, rng, ok)
        else_ = move_or_copy(b, rng, act, I, okv, nv, f"{verb} it to {ok}", None, policy=pol)
        etxt = rng.choice([f", otherwise {act} it to {ok}", f"; the rest go to {ok}"])
    body.append(b.if_(cond, yes, "If " + ctxt, else_))
    steps += [lst, b.loop("$" + L, I, body, f"For each of the {what}", "String")]
    vt = rng.choice(["move", "shift"]) if act == "move" else "copy"
    core = pick(rng, [f"{wtxt}open each of the {what} in {src}{stxt} and if {ctxt}, {vt} it to {dname}{etxt}",
                      f"{wtxt}go through the {what} in {src} one by one, read each file{stxt}, and {vt} it to {dname} when {ctxt}{etxt}",
                      f"{wtxt}for each of the {what} in {src}: read it{stxt}; if {ctxt} {vt} the file into {dname}{etxt}",
                      f"{wtxt}check the contents of the {what} in {src}{stxt} - {vt} the ones where {ctxt} to {dname}{etxt}"])
    core += ptxt
    sh = f" ({stxt.strip(' ()').replace('the ', '')})" if stxt else ""
    hing = None if pol else [f"{wtxt_h}{src} ki saari {what}{sh} ek ek karke padho, agar {ctxt_h} to usko {dname} me {act} kar do" + (f", warna {ok} me {act} karo" if else_ else "")]
    return sty(core, rng, hing, [src, dname]), b.flow(f"Route {what} in {src} by content", steps)


# ---------------------------------------------------------------------------------------- 7. per-file report

def f_file_report(B, rng):
    b = B()
    src = rng.choice(FOLDERS)
    ext, what = ftype(rng)
    filt = rng.choice(["all", "old", "oldlist", "big", "word", "all"])
    out = rng.choice(["csv", "csv", "xlsx", "table_file", "lines"])
    mail = rng.random() < 0.35
    sv = b.inp(fsnake(src), f"The {src} folder.")
    steps = []
    cols = rng.choice([("File", "Size (bytes)", "Last Modified"), ("Name", "Bytes", "Modified"), ("File Name", "Size", "Changed On")])
    iv = rng.choice(["info", "details", "meta"])
    I_ = ref(iv)[:-1]
    rv = rng.choice(["report", "rows", "report_table"])
    rpn = rng.choice(["report_path", "report_file", "output_path"])
    if out == "lines":
        b.inp(rpn, f"The report file for {src}.", ext="csv")
        rp = rpn
        steps.append(b.s("ooa.file/write_text", "Write the header line", {"path": "$" + rp, "text": ",".join(cols) + "\n"}))
    else:
        steps.append(b.s("ooa.datatable/from_csv_text", "Start an empty report table", {"text": ",".join(cols), "header": True}, {"table": rv}))
    d = rng.choice(DAYS)
    extra = {}
    sort_txt = sort_raw = ""
    if filt == "oldlist":
        extra["older_than_days"] = d
    if rng.random() < 0.35:
        key, desc_, sort_txt = rng.choice(SORTS)
        extra["sort_by"] = key
        if desc_:
            extra["descending"] = True
        sort_raw = sort_txt
        sort_txt = f" ({sort_txt})"
    lst, L, I, _ = listing(b, rng, sv, ext, f"List the {what} in {src}", extra=extra)
    X = "$" + I
    info = b.s("ooa.file/get_info", "Get the file details", {"path": X}, {"info": iv})
    if out == "lines":
        add = b.s("ooa.file/write_text", "Append a line for this file",
                  {"path": "$" + rp, "text": f"{I_}.name}},{I_}.size_bytes}},{I_}.modified}}\n", "append": True})
    else:
        add = b.s("ooa.datatable/add_row", "Add a row for this file",
                  {"table": "$" + rv, "values": {cols[0]: f"${iv}.name", cols[1]: f"${iv}.size_bytes", cols[2]: f"${iv}.modified"}}, {"table": rv})
    steps.append(lst)
    if filt in ("all", "oldlist"):
        body = [info, add]
        ftxt = "" if filt == "all" else rng.choice([f" that are older than {d} days", f" not touched in {d} days"])
    elif filt == "old":
        cond = {"condition": "ooa.file/date_is", "args": {"path": X, "operator": "older_than_days", "days": d}}
        body, ftxt = [b.if_(cond, [info, add], f"If it is older than {d} days")], rng.choice([f" that are older than {d} days", f" not touched in {d} days"])
    elif filt == "big":
        n = rng.choice(MB)
        cond = {"condition": "ooa.file/size_is", "args": {"path": X, "operator": "gt", "size": n, "unit": "MB"}}
        body, ftxt = [b.if_(cond, [info, add], f"If it is over {n} MB")], rng.choice([f" bigger than {n} MB", f" over {n} MB"])
    else:
        w = rng.choice(["draft", "copy", "final", "backup", "old", "invoice"])
        nm, nv = get_name(b, rng, I)
        cond = f"contains(lower(${nv}), '{w}')"
        body, ftxt = [nm, b.if_(cond, [info, add], f"If the name has {w} in it")], rng.choice([f" with {w} in the name", f" whose name contains {w}"])
    steps.append(b.loop("$" + L, I, body, rng.choice(["For each file", f"For each of the {what}"]), "String"))
    if out == "csv":
        b.inp(rpn, "The CSV report to write.", ext="csv")
        rp = rpn
        steps.append(b.s("ooa.csv/write", "Save the report as CSV", {"table": "$" + rv, "path": "$" + rp}))
        att = "$" + rp
        if FP.on():
            otxt, otxt_h = FP.csv_write(rng, rng.choice(["it", "the table", "the list"]), "table ko ")
        else:
            otxt, otxt_h = rng.choice([("save it as a CSV", "CSV me save karo"), ("write the table to a csv file", "table ko csv file me likh do"),
                                       ("save the list as a CSV report", "list ko CSV report me save karo")])
    elif out == "xlsx":
        b.inp(rpn, "The Excel report to create.", ext="xlsx")
        rp = rpn
        sheet = rng.choice(["Files", "Report", "Inventory", "Sheet1", "File List"])
        wt = {"table": "$" + rv}
        if rng.random() < 0.5:
            wt["sheet"] = sheet
        steps += [b.s("ooa.excel/create_workbook", f"Create the report workbook with a {sheet} sheet", {"path": "$" + rp, "overwrite": True, "sheet": sheet}),
                  b.s("ooa.excel/write_table", f"Write the table to the {sheet} sheet", wt),
                  b.s("ooa.excel/save", "Save the workbook", {}), b.s("ooa.excel/close", "Close the workbook", {})]
        att = "$" + rp
        otxt, otxt_h = rng.choice([(f"put it in a new Excel workbook on a sheet called {sheet}", f"naye Excel workbook me {sheet} sheet pe daalo"),
                                   (f"save it to an xlsx file, sheet {sheet}", f"xlsx file me save karo, sheet {sheet}")])
    elif out == "table_file":
        b.inp(rpn, "Where to save the report.", ext="csv")
        rp = rpn
        sv_ = rng.choice(["saved_report", "saved_path"])
        steps.append(b.s("ooa.datatable/write_to_file", "Save the report table", {"table": "$" + rv, "path": "$" + rp}, {"path": sv_}))
        att = "$" + sv_
        if FP.on():
            otxt, otxt_h = FP.table_file(rng, rng.choice(["the table", "the report"]), "table ko ")
        else:
            otxt, otxt_h = rng.choice([("save the table to a csv file", "table ko csv file me save karo"),
                                       ("write it out to a report file", "report file me likh do")])
    else:
        att = "$" + rp
        otxt, otxt_h = "write one line per file to a csv text file, header line first", "csv text file me har file ki ek line likho, pehle header line"
    ctxt = f"{cols[0]}, {cols[1]} and {cols[2]}"
    if mail:
        who, var, dsc = person(rng)
        ev = b.inp(var, dsc)
        snd = b.s("ooa.email/send", f"Email the report to {who}", {"to": ev, "subject": f"{src} file report", "body": "The file report is attached.", "attachments": [att]})
        if out != "lines" and rng.random() < 0.5:
            steps.append(b.if_({"condition": "ooa.datatable/is_empty", "args": {"table": "$" + rv}},
                               [b.log("No matching files, nothing to send", "Log that there is nothing to send")], "If no file matched", [snd]))
            mtxt, mtxt_h = f", and email it to {who} (unless no file matched)", f", aur {who} ko email karo (agar koi file mili ho)"
        else:
            steps.append(snd)
            mtxt, mtxt_h = f", then email it to {who}", f", phir {who} ko email kar do"
    else:
        if out == "table_file":
            steps.append(b.log("Report saved to " + ref(att[1:]), "Log where the report is"))
            mtxt, mtxt_h = rng.choice([("", ""), (" and log where it was saved", " aur log me path likho")])
        else:
            mtxt, mtxt_h = "", ""
    s2 = (", " + (sort_raw if sort_raw.startswith("sorted") else "sorted " + sort_raw) + ",") if sort_raw else ""
    core = pick(rng, [f"make a list of the {what} in {src}{ftxt}{sort_txt} with columns {ctxt}, {otxt}{mtxt}",
                      f"go through the {what} in {src}{ftxt}, collect each file's name, size and modified date ({ctxt}){s2} and {otxt}{mtxt}",
                      f"build a report of the {what} in {src}{ftxt}{sort_txt}: one row per file with {ctxt}; {otxt}{mtxt}"])
    sort_h = (", " + sort_txt.strip(" ()")) if sort_txt else ""
    hing = [f"{src} ki {what} ki list banao ({ctxt}){sort_h}, {otxt_h}{mtxt_h}"] if not ftxt else None
    return sty(core, rng, hing, [src, *cols]), b.flow(f"Report on {what} in {src}", steps)

# --------------------------------------------------------------------- 8. pdf totals: extract, compare, move, report

PDF_SRC = ["Invoices", "Vendor Bills", "Bills", "Incoming", "Scans", "Purchase Orders", "Statements", "Claims", "Month End"]
BIG_DESTS = ["High Value", "Big Bills", "Approval Needed", "Manager Review", "Above Limit", "Finance Check", "Large Invoices"]
LABELS = ["Grand Total", "Total Amount", "Amount Due", "Net Payable", "Invoice Total", "Balance Due"]
AMT_COLS = [("File Name", "Total"), ("File", "Amount"), ("PDF Name", "Total Amount"), ("Invoice File", "Grand Total"),
            ("Name", "Total Due")]
MOVED_COLS = ["Moved", "Big", "Over Limit"]
LIMITS = [10000, 20000, 25000, 50000, 75000, 100000, 200000, 500000]


def f_pdf_amount_move_report(B, rng):
    """List the PDFs, read each one's text, pull the total amount out (regex with a named group, or the text after a
    label), compare it with a limit, move the big ones to a folder, collect file name + total rows, write a CSV."""
    b = B()
    src = rng.choice(PDF_SRC)
    dst = rng.choice([d for d in BIG_DESTS if d != src])
    dname = rng.choice([dst, f"{src}\\{dst}"])
    label = rng.choice(LABELS)
    n = rng.choice(LIMITS)
    c0, c1 = rng.choice(AMT_COLS)
    how = rng.choice(["regex", "regex", "after"])
    rows = rng.choice(["all", "all", "moved", "flag"])
    cflag = rng.choice(MOVED_COLS) if rows == "flag" else None
    cmp_obj = rng.random() < 0.5
    mk = rng.random() < 0.3
    logit = rng.random() < 0.5
    sv = b.inp(fsnake(src), f"The {src} folder.")
    dv = dest(b, rng, dst, f"The {dname} folder.")
    rpn = rng.choice(["report_path", "report_csv", "totals_csv", "output_path"])
    b.inp(rpn, "The CSV report to write.", ext="csv")
    rv = rng.choice(["report", "totals", "report_table"])
    cols = [c0, c1] + ([cflag] if cflag else [])
    steps = []
    if mk:
        steps.append(b.s("ooa.folder/create", f"Create {dname} if it is missing", {"path": "$" + dv, "fail_if_exists": False}))
    steps.append(b.s("ooa.datatable/from_csv_text", "Start an empty report table", {"text": ",".join(cols), "header": True}, {"table": rv}))
    lname, I = rng.choice([("pdfs", "pdf"), ("pdf_files", "pdf_file"), ("files", "file"), ("invoices", "invoice")])
    steps.append(b.s("ooa.file/list", f"List the PDFs in {src}", {"folder": sv, "pattern": "*.pdf"}, {"files": lname}))
    X = "$" + I
    xv = rng.choice(["text", "pdf_text", "content"])
    body = [b.s("ooa.pdf/extract_text", "Read the PDF text", {"path": X}, {"text": xv})]
    av = rng.choice(["amount", "total", "total_amount"])
    pat = None
    if how == "regex":
        # the group always starts and ends on a digit: no trailing full stop / comma for to_number to choke on
        num = r"(?<amount>\d[\d,]*(?:\.\d+)?)"
        pat = rng.choice([label + r":?\s*" + num, label + r"\s*:?\s*" + num, label + r"[^\d]*" + num])
        fv, gv = rng.choice([("found", "parts"), ("has_total", "groups_found"), ("found", "named")])
        body.append(b.s("ooa.string/extract_pattern", f"Find the {label} amount", {"text": "$" + xv, "pattern": pat, "ignore_case": True},
                        {"found": fv, "named": gv}))
        conv = b.s("ooa.string/to_number", "Turn the amount into a number", {"text": f"${gv}.amount"}, {"result": av})
        have = f"${fv}"
        htxt = rng.choice([f"pull the total out with the regex {pat}", f"get the amount using the pattern {pat}",
                           f"find the {label} figure with the regex {pat}"])
        htxt_h = rng.choice([f"regex {pat} se total amount nikalo", f"pattern {pat} se amount nikaal lo"])
    else:
        # the marker includes the colon, so 'Total Amount: 12,345.00' gives '12,345.00'; text that is still not a number
        # ('12,345.00 as of 01/11') makes to_number fail: that failure is caught, logged as a warning and the PDF skipped
        tv = rng.choice(["amount_text", "total_text", "raw_total"])
        mark = label + ":"
        body.append(b.s("ooa.string/extract_text", f"Take the text after {mark} on that line",
                        {"text": "$" + xv, "after": mark, "until": "end_of_line", "ignore_case": True}, {"result": tv}))
        conv0 = b.s("ooa.string/to_number", "Turn the amount into a number", {"text": "$" + tv}, {"result": av})
        have = f"${tv} != ''"
        htxt = rng.choice([f"take the rest of the line after \"{mark}\" and turn it into a number",
                           f"read the {label} figure (the text after {mark} on the same line) as a number"])
        htxt_h = rng.choice([f"\"{mark}\" ke aage wala amount number me badlo", f"usme {mark} ke baad jo amount likha hai wo number bana ke nikalo"])
        nan_t = rng.choice([" (if that text is not a number, log a warning and skip the PDF)",
                            " (when it can't be read as a number, write a warning to the log and move on to the next PDF)"])
        nan_h = ", number na bane to bhi warning log karke agli PDF pe jao"
    nm, nv = get_name(b, rng, I)
    if how == "after":
        conv = b.try_([conv0], [b.log(rng.choice([f"{ref(nv)}: the {label} text '{ref(tv)}' is not a number, skipped",
                                                  f"Could not read '{ref(tv)}' in {ref(nv)} as a number: ${{error_message}}"]),
                                      "Log the unreadable amount", "warning"),
                                b.s("core/continue", "Skip to the next PDF", {})], "Try to read the amount as a number")
        htxt += nan_t
        htxt_h += nan_h
    if cmp_obj:
        cond = {"condition": "ooa.number/compare", "args": {"value": "$" + av, "operator": "greater", "other": n}}
    else:
        cond = f"${av} > {n}"
    mv_args = {"source": X, "target": into(dv, nv)}
    if logit:
        mo = rng.choice(["moved_to", "new_path"])
        mv = [b.s("ooa.file/move", f"Move it to {dname}", mv_args, {"path": mo}),
              b.log(f"{ref(nv)}: {ref(av)} is over {n}, moved to {ref(mo)}", "Log the move")]
    else:
        mv = [b.s("ooa.file/move", f"Move it to {dname}", mv_args)]

    def row(flag=None):
        vals = {c0: "$" + nv, c1: "$" + av}
        if cflag:
            vals[cflag] = flag
        return b.s("ooa.datatable/add_row", "Add a row to the report", {"table": "$" + rv, "values": vals}, {"table": rv})
    if rows == "all":
        inner = [conv, row(), b.if_(cond, mv, f"If the amount is over {n}")]
        rtxt = rng.choice([f"add a row with {c0} and {c1} for every PDF", f"collect {c0} and {c1} for each PDF"])
        rtxt_h = f"har PDF ka {c0} aur {c1}"
    elif rows == "moved":
        inner = [conv, b.if_(cond, mv + [row()], f"If the amount is over {n}")]
        rtxt = rng.choice([f"collect {c0} and {c1} of the moved ones", f"note {c0} and {c1} of every file that was moved"])
        rtxt_h = f"jo files move hui unka {c0} aur {c1}"
    else:
        inner = [conv, b.if_(cond, mv + [row("Yes")], f"If the amount is over {n}", [row("No")])]
        rtxt = rng.choice([f"add a row with {c0}, {c1} and {cflag} (Yes or No) for every PDF",
                           f"collect {c0}, {c1} and a {cflag} column saying Yes or No for each PDF"])
        rtxt_h = f"har PDF ka {c0}, {c1} aur {cflag} (Yes/No)"
    miss = [b.log(rng.choice([f"No {label} found in {ref(nv)}", f"{ref(nv)}: could not read the {label}"]), "Log the PDF without a total", "warning")]
    body += [nm, b.if_(have, inner, "If an amount was found", miss)]
    steps.append(b.loop("$" + lname, I, body, rng.choice([f"For each PDF in {src}", "For each PDF"]), "String"))
    steps.append(b.s("ooa.csv/write", "Write the report CSV", {"table": "$" + rv, "path": "$" + rpn}))
    tail, tail_h = "", ""
    if rng.random() < 0.4:
        steps.append(b.log("Report written to " + ref(rpn), "Log where the report is"))
        tail, tail_h = rng.choice([(". Log where the report was saved", " aur report ka path log karo"),
                                   (". At the end, log the report path", ", end me path log kar do")])
    mtxt = rng.choice([f"create the {dname} folder if needed, then ", f"make sure {dname} exists, then "]) if mk else ""
    mtxt_h = f"pehle {dname} folder bana lo agar nahi hai, phir " if mk else ""
    miss_t = rng.choice(["; if a PDF has no total, log a warning and skip it", " (log a warning for any PDF where the total is missing)"])
    over = rng.choice([f"more than {n}", f"over {n}", f"above {n}", f"greater than {n}"])
    core = pick(rng, [
        f"{mtxt}go through the PDFs in {src}, read each one's text and {htxt}; if the amount is {over}, move the PDF to {dname}. "
        f"Also {rtxt} and write them to a CSV report{miss_t}{tail}",
        f"{mtxt}for each PDF in the {src} folder: extract the text, {htxt}, and move the file into {dname} when the total is {over}; "
        f"{rtxt} and save it all as a CSV{miss_t}{tail}",
        f"{mtxt}check the total amount in every PDF in {src} ({htxt}). PDFs with a total {over} should be moved to {dname}. "
        f"Then {rtxt} into a CSV file{miss_t}{tail}",
    ])
    hing = [
        f"{mtxt_h}{src} folder ki saari PDFs padho, har PDF ka text nikaal ke {htxt_h}, agar amount {n} se zyada hai to us PDF ko "
        f"{dname} me move kar do. {rtxt_h[0].upper() + rtxt_h[1:]} ek CSV report me likh do, total na mile to warning log karo{tail_h}",
        f"{mtxt_h}{src} ke har pdf me {htxt_h}; jinka total {n} se upar hai unko {dname} folder me shift karo aur {rtxt_h} "
        f"wali CSV bana do, total na mile to warning log kar do{tail_h}",
        f"bhai {mtxt_h}{src} me jitni PDFs hai unka text padh ke {htxt_h}, {n} se bade amount wali files {dname} me daal do, "
        f"phir {rtxt_h} CSV file me save karo (total na mile to warning log karo){tail_h}",
    ]
    lits = [src, dst, dname, label, c0, c1, cflag, pat]
    return sty(core, rng, hing, [x for x in lits if x], p_hing=0.6), b.flow(f"Move big PDFs from {src} and report totals", steps)


def _vocab():
    v = set(FOLDERS) | set(DESTS) | set(OTHERS) | set(MOVE_SUBS) | set(COPY_SUBS) | set(WORDS) | set(STATUS_COLS)
    v |= set(NUM_COLS) | set(SHEETS) | set(PREFIXES) | set(PDF_SRC) | set(BIG_DESTS) | set(LABELS) | set(MOVED_COLS)
    v |= {c for cs in AMT_COLS for c in cs} | {c[0] for c in CATS}
    v |= {"Files", "Report", "Inventory", "File List", "File", "Size (bytes)", "Last Modified", "Name", "Bytes", "Modified",
          "File Name", "Size", "Changed On", "Large Files", "Big Files", "Oversized", "To Compress", "Check", "Incomplete",
          "Suspect", "Broken", "Processed", "Ready", "Good", "Other", "Misc", "Unsorted Files", "Everything Else", "Clean",
          "OK", "Passed", "Invoice Number", "Signature", "PO Number", "GST", "Total Due", "Account Number", "ERROR", "FATAL",
          "Exception", "Timeout", "Failed", "Access denied", "WARNING", "Shared Drive", "Renamed", "Outgoing", "Filed",
          "move", "moved", "delete", "remove", "shift", "archive", "copy", "copied", "count", "log", "logs", "sorted",
          "warning", "error", "attempts", "retry", "local",
          "yyyy-MM-dd", "ddMMyyyy", "yyyyMMdd", "dd-MM-yyyy", "_done", "_checked", "_v2", "_final", "_archived", "_sent"}
    return v


_VOCAB = _vocab()


FAMILIES = {
    "age_branch": (f_age_branch, 1.0),
    "size_check": (f_size_check, 1.0),
    "ext_route": (f_ext_route, 1.0),
    "copy_if_missing": (f_copy_if_missing, 1.0),
    "rename_move": (f_rename_move, 1.0),
    "content_route": (f_content_route, 1.3),
    "file_report": (f_file_report, 1.0),
    "pdf_amount_move_report": (f_pdf_amount_move_report, 1.3),
}
