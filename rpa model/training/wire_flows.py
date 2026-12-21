"""Wired job rows (round 3, stage 3b data G1; no AI model): two to four generator flows of different families joined so
that a later job READS what an earlier job made, the gold the job-by-job path and reward_v4's wire term need.

make_jobs_data's composed processes never pass data between their parts, and its data-link rows only cut one flow.
Here one input of job B is rebound to job A's variable:

  index      every generator record's products (variables a step makes or a file / folder a step writes) and its
             consumer slots (an input the flow reads, or a head that reads its own table / lists its own files), keyed
             by step signature; types come from gen_dataflow.StrictCheck.out_type / in_type
  allow-list ALLOW: about 40 hand-kept (producer, consumer) pairs, so no odd pair is made (a zip is never read as a CSV)
  rebind     "arg":  B's input u (a file or a folder) becomes A's variable p ("$u" -> "$p" in B's steps);
             "head": B's first steps that read its own table / list its own files are dropped and B goes on with A's
                     variable (a Table, a List of files) under its own name;
             glue:   when the types differ a glue step from glue_drills goes first in job B: datatable/from_records
                     (collected records -> the table B wants), list/size (saved files -> the count B tests)
  wording    B's request says where its data came from ("the Scans folder", "Backorders.xlsx (sheet Open)"); that
             mention is replaced by a back-reference ("that folder", "the table from before", "the files you just
             saved"); a candidate whose mention cannot be found once is not used
  checks     the whole wired flow passes the platform checker, flow_refine leaves it as it is and StrictCheck passes on
             the whole request; every job row passes make_jobs_data.flow_problems (checker + StrictCheck with the
             earlier jobs' variables given)
  gold       each process carries gold {"parts": real actions per part, a glue step as its own part, "glue_edges":
             every edge that crosses a job boundary}; each job row carries its own "parts" and "glue_edges" (the edges
             into it: "reads given variable v", the glue edges included)
  caps       at most PER_SEQ processes per action sequence and PER_SKELETON rows per job-request skeleton (the request
             with its literals masked by reword.mask); about NO_SEQ_SHARE of the job rows and processes hold no
             sequence word ("then", "after that", "phir" ...)
  held out   family pairs of compose_flows.tier "test" are never wired for training (nor any process holding one);
             heldout=True wires only test pairs (every wired link a test pair, no val pair): eval's 300 held-out wired
             job rows and its 150 wired-composed requests at depth 2/3/4 (make_wired_processes, as_eval_row)

    python training/wire_flows.py RECORDS OUT_DIR [--n 20000] [--seed 11] [--heldout] [--depths 2,3]
                                  [--n-processes 0] [--include-first] [--catalog CAT] [--schema SCHEMA]
                                  [--first-share 0.3] [--twin-share 1.0] [--head-skip-sessions]
                                  [--in-loop-folders] [--train-big]   (round-4 switches, all off by default)
writes OUT_DIR/wired_jobs_records.jsonl (job rows), wired_process_records.jsonl (the whole processes),
wired_report.json; --heldout also writes wired_eval.jsonl (eval rows: prompt, must, area, source, gold).
"""
import argparse, copy, json, os, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "serving"))
import compose_flows as C       # noqa: E402
import ooa_reward as R          # noqa: E402
import request_split as RS      # noqa: E402
from reword import base_family, mask, flow_literals, is_hinglish   # noqa: E402

PER_SEQ = 40                    # processes per action sequence
PER_SKELETON = 25               # job rows per request skeleton (literals masked)
NO_SEQ_SHARE = 0.6              # rows and processes with no sequence word
DEPTHS_TRAIN = ((2, 0.65), (3, 0.35))
DEPTHS_EVAL = ((2, 1 / 3), (3, 1 / 3), (4, 1 / 3))
FIRST_SHARE = 0.0               # job 1 rows kept (a job 1 is a plain single flow, the base data has plenty)
# Round-4 opt-in switches (notes/ROUND4_FIX_PLAN.md 3 and 4b). Each default keeps the round-3 wired data byte for byte;
# make_wired_rows takes each as a parameter (wire_flows --first-share / --twin-share / --head-skip-sessions /
# --in-loop-folders / --train-big, make_jobs_data --wired-*).
#   FIRST_SHARE         > 0: about this share of processes also give their job 1 row (drawn per process; 0 draws
#                       nothing). Before, job 1 rows came only with include_first, which the round driver never set.
#   TWIN_SHARE          > 0: a wired job row also gets a contrastive twin with this probability: the same job B in its
#                       own words, un-wired (it keeps its own csv/read, excel open/close or file/list) with the same
#                       earlier variables given, A's product among them as a distractor. Serving hands every earlier
#                       variable to each job, so without twins job B learns to drop its own read whenever an earlier
#                       variable is in context (round 3: csv/read missed in 17 of 40 independent requests).
#   HEAD_SKIP_SESSIONS  the head scan also skips a leading */connect step and the connect retry block (loop + its
#                       "all attempts failed" if), which stay before the head: a mailbox flow can then be job B.
#   IN_LOOP_FOLDERS     a folder-kind arg producer inside a loop (email/save_attachments target_folder) counts when
#                       the arg is a plain declared input: the folder is the same one on every pass.
#   TRAIN_DEPTH4_BIG    training rows at depth >= 4 use the eval caps (EVAL_MAX_REQUEST / EVAL_MAX_JSON); with the
#                       training caps a depth-4 request rarely fits and the drawer spends its tries there.
TWIN_SHARE = 0.0
HEAD_SKIP_SESSIONS = False
IN_LOOP_FOLDERS = False
TRAIN_DEPTH4_BIG = False
EVAL_MAX_REQUEST = 1100         # depth 4 eval requests and flows may be longer than training's caps
EVAL_MAX_JSON = 16000

# ----------------------------------------------------------------------------------------------- the allow-list
# producer signatures: "out:<action>.<out key>" (a variable a step makes) or "arg:<action>.<arg key>" (a file or folder
# a step writes to, the input variable it names); the kind is what job B gets
PRODUCERS = {
    "out:ooa.datatable/filter.table": "table", "out:ooa.datatable/sort.table": "table",
    "out:ooa.datatable/join.table": "table", "out:ooa.datatable/remove_duplicates.table": "table",
    "out:ooa.datatable/aggregate.table": "table", "out:ooa.database/query.table": "table",
    "out:ooa.browser/extract_table.table": "table", "out:ooa.pdf/extract_tables.table": "table",
    "out:ooa.datatable/merge.table": "table",
    "out:ooa.list/add_item.list": "records",
    "out:ooa.email/save_attachments.files": "saved", "out:ooa.file/unzip.files": "unzipped",
    "out:ooa.file/list.files": "listed",
    "arg:ooa.csv/write.path": "csv", "arg:ooa.datatable/write_to_file.path": "csv",
    "arg:ooa.excel/create_workbook.path": "xlsx", "arg:ooa.excel/save_as.path": "xlsx",
    "out:ooa.file/zip.path": "zip",
    "arg:ooa.email/save_attachments.target_folder": "folder", "arg:ooa.file/move.target": "folder",
    "arg:ooa.file/copy.target": "folder", "arg:ooa.folder/create.path": "folder",
    "arg:ooa.browser/download.folder": "folder",
}
# consumer signatures: "head:csv" (B starts by reading its own CSV), "head:excel" (open / get_all_cells / close),
# "head:list" (B lists its own files and loops over them), "head:count" (B only counts them), or "arg:<action>.<key>"
# (an input of B read there)
_TABLES = [p for p, k in PRODUCERS.items() if k == "table"]
_FILES_OUT = ["out:ooa.email/save_attachments.files", "out:ooa.file/unzip.files", "out:ooa.file/list.files"]
_TABLES = [p for p in _TABLES if p != "out:ooa.datatable/merge.table"]       # a merge of many files: odd as a source
_SEND = ["arg:ooa.email/send.attachments", "arg:ooa.file/copy.source", "arg:ooa.file_transfer/upload.local_path",
         "arg:ooa.google/drive_upload.local_path", "arg:ooa.rest/upload_file.path"]
ALLOW = {}
for _p in _TABLES:                                                        # a table -> the job that read its own table
    ALLOW[(_p, "head:csv")] = None
    ALLOW[(_p, "head:excel")] = None
ALLOW[("out:ooa.list/add_item.list", "head:csv")] = "ooa.datatable/from_records"      # collected records -> a table
ALLOW[("out:ooa.list/add_item.list", "head:excel")] = "ooa.datatable/from_records"
for _p in _FILES_OUT:                                                     # files -> the job that listed its own files
    ALLOW[(_p, "head:list")] = None

ALLOW[("out:ooa.email/save_attachments.files", "head:count")] = "ooa.list/size"     # ... or only counted them
for _p in ("arg:ooa.csv/write.path", "arg:ooa.datatable/write_to_file.path"):    # a written CSV -> read / send it
    ALLOW[(_p, "arg:ooa.csv/read.path")] = None
    ALLOW[(_p, "arg:ooa.email/send.attachments")] = None
    ALLOW[(_p, "arg:ooa.file/copy.source")] = None
ALLOW[("arg:ooa.csv/write.path", "arg:ooa.file_transfer/upload.local_path")] = None
ALLOW[("arg:ooa.excel/create_workbook.path", "arg:ooa.excel/open.path")] = None          # a written workbook
ALLOW[("arg:ooa.excel/create_workbook.path", "arg:ooa.email/send.attachments")] = None
ALLOW[("arg:ooa.excel/save_as.path", "arg:ooa.email/send.attachments")] = None
ALLOW[("arg:ooa.excel/create_workbook.path", "arg:ooa.google/drive_upload.local_path")] = None
for _c in _SEND:                                                          # a zip -> send / copy / upload it
    ALLOW[("out:ooa.file/zip.path", _c)] = None
for _p in ("arg:ooa.email/save_attachments.target_folder", "arg:ooa.file/move.target", "arg:ooa.file/copy.target",
           "arg:ooa.folder/create.path", "arg:ooa.browser/download.folder"):     # a folder filled -> list / zip it
    ALLOW[(_p, "arg:ooa.file/list.folder")] = None
ALLOW[("arg:ooa.email/save_attachments.target_folder", "arg:ooa.file/zip.source")] = None
ALLOW[("arg:ooa.file/move.target", "arg:ooa.file/zip.source")] = None
CONSUMERS = sorted({c for _, c in ALLOW})

# glue action -> (arg key it reads, out key it makes, step description)
GLUE = {"ooa.datatable/from_records": ("records", "table", "Turn the collected records into a table"),
        "ooa.list/size": ("list", "count", "Count the files")}

# back-references: kind -> (English, Hinglish); "place" kinds replace "in <folder>" (the files B listed)
REFS = {
    "table": (["the table from before", "those rows", "that data", "the rows from the last step", "the same table"],
              ["wahi table", "un rows", "wahi data"]),
    "records": (["those records", "the list from before", "the collected rows"], ["un records", "wahi list"]),
    "csv": (["that CSV", "the CSV from before", "that file", "the file you just wrote", "the same CSV"],
            ["wahi CSV", "us file", "wahi file"]),
    "xlsx": (["that workbook", "the workbook from before", "the Excel file you just made", "that file"],
             ["wahi workbook", "us Excel file", "wahi file"]),
    "zip": (["that zip", "the zip from before", "the zip file", "that file"], ["wahi zip", "us zip file"]),
    "folder": (["that folder", "the same folder", "the folder from before"], ["usi folder", "wahi folder"]),
    "saved": (["you just saved", "that were just saved", "saved from the mails"], None),
    "unzipped": (["you just unzipped", "from the zip"], None),
    "listed": (["from before", "from that list", "you just went through"], None),
}
PLACE = {"saved", "unzipped", "listed"}
SEQ_WORDS = re.compile(r"\b(?:" + "|".join(re.escape(g.strip()) for g in RS.GLUE
                                            if g.strip() and g.strip() not in ("also", "last", "next")) +
                       r"|first|before that|next,|last,)(?![\w])", re.I)
NO_SEQ_JOIN = [". ", "; ", ", and ", " and "]
HI_JOIN = [" aur ", ", aur "]


def has_seq_word(text):
    return bool(SEQ_WORDS.search(str(text)))


# ---------------------------------------------------------------------------------------------- the type index

def _walk_ctx(nodes, in_loop=False, depth=0):
    """(step, inside a loop, depth) in walk order."""
    for n in nodes if isinstance(nodes, list) else []:
        if isinstance(n, dict):
            yield n, in_loop, depth
            inner = in_loop or n.get("action") == "core/loop"
            for b in R.bodies(n):
                yield from _walk_ctx(b, inner, depth + 1)


def _plain_ref(v):
    """'u' for "$u" / "${u}" (a whole variable), else None."""
    if not isinstance(v, str):
        return None
    m = re.fullmatch(r"\$\{?\s*([A-Za-z_]\w*)\s*\}?", v.strip())
    return m.group(1) if m else None


def _reads(steps, name):
    return any(name in R.refs(s.get("args") or {}) or
               any(name in R.refs(b.get("condition")) for b in s.get("elseIf") or [])
               for s in R.walk(steps))


def _uses(steps, name):
    return C.flow_refine._uses(steps, name)


def producers(steps, variables, strict=None):
    """Products of one part's steps: [{"sig", "kind", "var", "id", "action", "key", "type"}]. A variable made inside a
    loop is one item's, not a product (except a list/add_item list a top-level core/set started); a file written
    inside a loop is many files, not one."""
    top_set = {(s.get("args") or {}).get("variable") for s in steps if isinstance(s, dict) and s.get("action") == "core/set"}
    declared = {v.get("name"): v for v in variables if isinstance(v, dict)}
    out = []
    for st, in_loop, _ in _walk_ctx(steps):
        act = st.get("action") or ""
        for k, v in (st.get("out") or {}).items() if isinstance(st.get("out"), dict) else []:
            sig = f"out:{act}.{k}"
            if sig not in PRODUCERS or not isinstance(v, str):
                continue
            if in_loop and not (act == "ooa.list/add_item" and v in top_set):
                continue
            t = strict.out_type(st, k) if strict else None
            out.append({"sig": sig, "kind": PRODUCERS[sig], "var": v, "id": st.get("id"), "action": act, "key": k,
                        "type": t})
        if in_loop and not IN_LOOP_FOLDERS:
            continue
        for k, v in (st.get("args") or {}).items() if isinstance(st.get("args"), dict) else []:
            sig = f"arg:{act}.{k}"
            name = _plain_ref(v)
            if in_loop and not (PRODUCERS.get(sig) == "folder" and name and declared.get(name, {}).get("direction") == "input"):
                continue                      # IN_LOOP_FOLDERS: only a folder input, the same folder on every pass
            if sig in PRODUCERS and name and name in declared:
                out.append({"sig": sig, "kind": PRODUCERS[sig], "var": name, "id": st.get("id"), "action": act,
                            "key": k, "type": strict.in_type(act, k) if strict else None})
    seen, uniq = set(), []
    for p in out:
        if (p["sig"], p["var"]) not in seen:
            seen.add((p["sig"], p["var"]))
            uniq.append(p)
    return uniq


def _inputs(variables):
    return {v["name"]: v for v in variables if isinstance(v, dict) and v.get("direction") == "input" and v.get("name")}


def _opens_session(st):
    return isinstance(st, dict) and str(st.get("action") or "").endswith("/connect")


def _session_head(top, h):
    """HEAD_SKIP_SESSIONS: top[h] is a session opening the head scan may pass over: a */connect step, the connect
    retry loop (a core/loop with a */connect inside), or the "every attempt failed" if (a core/if that throws) right
    after that loop."""
    st = top[h]
    if _opens_session(st):
        return True
    if st.get("action") == "core/loop" and any(_opens_session(x) for x in R.walk([st])):
        return True
    return (st.get("action") == "core/if" and h > 0 and top[h - 1].get("action") == "core/loop"
            and any(_opens_session(x) for x in R.walk([top[h - 1]]))
            and any(x.get("action") == "core/throw" for x in R.walk([st])))


def consumers(steps, variables):
    """Consumer slots of one part's steps: [{"sig", "mode": "head"|"arg", "input": u, "main": the variable B goes on
    with (head), "drop": top-level positions a head removes, "at": position of the head}]."""
    ins = _inputs(variables)
    top = [s for s in steps if isinstance(s, dict)]
    out = []
    h = 0
    while h < len(top) and (top[h].get("action") in ("core/set", "core/log", "core/comment")
                            or (HEAD_SKIP_SESSIONS and _session_head(top, h))):
        h += 1
    if h < len(top):
        s0 = top[h]
        a0, args0, out0 = s0.get("action"), s0.get("args") or {}, s0.get("out") or {}
        rest = top[:h]
        if a0 == "ooa.csv/read" and _plain_ref(args0.get("path")) in ins and isinstance(out0.get("table"), str):
            out.append({"sig": "head:csv", "mode": "head", "input": _plain_ref(args0["path"]), "main": out0["table"],
                        "drop": [h], "at": h, "after": top[h + 1:], "before": rest})
        if (a0 == "ooa.excel/open" and _plain_ref(args0.get("path")) in ins and h + 2 < len(top)
                and top[h + 1].get("action") == "ooa.excel/get_all_cells"
                and isinstance((top[h + 1].get("out") or {}).get("table"), str)
                and top[h + 2].get("action") == "ooa.excel/close"
                and not (top[h + 2].get("args") or {}).get("save")
                and not set(args0) - {"path", "read_only"}):
            out.append({"sig": "head:excel", "mode": "head", "input": _plain_ref(args0["path"]),
                        "main": top[h + 1]["out"]["table"], "drop": [h, h + 1, h + 2], "at": h,
                        "after": top[h + 3:], "before": rest})
        if a0 == "ooa.file/list" and _plain_ref(args0.get("folder")) in ins:
            after = top[h + 1:]
            files, count = out0.get("files"), out0.get("count")
            reads_files = isinstance(files, str) and _reads(after, files)
            reads_count = isinstance(count, str) and _reads(after, count)
            first = out0.get("first")
            if not (isinstance(first, str) and _reads(after, first)):
                if reads_files and not reads_count:
                    out.append({"sig": "head:list", "mode": "head", "input": _plain_ref(args0["folder"]),
                                "main": files, "drop": [h], "at": h, "after": after, "before": rest})
                elif reads_count and not reads_files:
                    out.append({"sig": "head:count", "mode": "head", "input": _plain_ref(args0["folder"]),
                                "main": count, "drop": [h], "at": h, "after": after, "before": rest})
    for st, _, _ in _walk_ctx(steps):
        act = st.get("action") or ""
        for k, v in (st.get("args") or {}).items() if isinstance(st.get("args"), dict) else []:
            sig = f"arg:{act}.{k}"
            if sig not in CONSUMERS:
                continue
            vals = v if isinstance(v, list) else [v]
            for x in vals:
                name = _plain_ref(x)
                if name in ins:
                    out.append({"sig": sig, "mode": "arg", "input": name, "main": name, "id": st.get("id")})
    seen, uniq = set(), []
    for c in out:
        if (c["sig"], c["input"]) not in seen:
            seen.add((c["sig"], c["input"]))
            uniq.append(c)
    return uniq


def index_records(records):
    """{"by": family -> records, "prod": producer sig -> [records], "cons": consumer sig -> [records]} over the usable
    generator records whose request can be a part (make_jobs_data.by_family)."""
    import make_jobs_data as M
    by = M.by_family(records)
    prod, cons, psigs = defaultdict(list), defaultdict(list), {}
    for fam in sorted(by):
        for r in by[fam]:
            f = r["flow"]
            ps = sorted({p["sig"] for p in producers(f["steps"], f.get("variables") or [])})
            psigs[id(r)] = ps
            for s in ps:
                prod[s].append(r)
            for s in sorted({c["sig"] for c in consumers(f["steps"], f.get("variables") or [])}):
                cons[s].append(r)
    pairs = sorted(pc for pc in ALLOW if prod.get(pc[0]) and cons.get(pc[1]))
    return {"by": by, "prod": prod, "cons": cons, "psigs": psigs, "pairs": pairs}


# --------------------------------------------------------------------------------------------- the wording

_TYPE_WORDS = r"(?:csv|excel|xlsx|xls|pdf|zip|word|text|txt)"
_NOUN_WORDS = r"(?:files?|workbook|spreadsheet|export|folder|sheet|report|log|list|register|archive)"


def mention_name(var):
    """The name a request uses for an input, from its description ("The Incoming Invoices folder." -> "Incoming
    Invoices"); None when the description gives none."""
    d = str((var or {}).get("description") or "").strip()
    m = re.match(r"^(?:the |your |our )?(.+?)(?:'s?)?(?: " + _TYPE_WORDS + r")?(?: " + _NOUN_WORDS + r")?"
                 r"(?: (?:to|for|with|of|that|in|on|from|where|which|one|outside|keeping)\b.*)?\.?$", d, re.I)
    if not m:
        return None
    name = m.group(1).strip(" .,'\"")
    if len(name) < 3 or not re.search(r"[A-Za-z]", name) or name.lower() in ("the", "where", "folder", "file",
                                                                             "workbook", "csv", "excel"):
        return None
    if re.match(r"^(?:where|which|what|email|link|(?:incoming|outgoing) mail|database|mailbox|api)\b", name, re.I):
        return None
    return name


def _name_rx(name):
    return r"\s+".join(re.escape(w) for w in name.split())


def find_mention(text, name, place=False, hinglish=False):
    """The one span of text that names the input: (start, end) or None (not found, or found more than once).
    place: the "in <folder>" phrase of the files B listed."""
    if not name or len(re.findall(r"(?<![\w])" + _name_rx(name) + r"(?![\w])", text, re.I)) != 1:
        return None
    sheet_of = (r"(?:(?:the\s+)?(?:sheet|tab)\s+['\"]?[\w-]+(?:\s[\w-]+)?['\"]?\s+(?:of|in|from)\s+|"
                r"(?:the\s+)?['\"]?[\w-]+(?:\s[\w-]+)?['\"]?\s+(?:sheet|tab)\s+(?:of|in|from)\s+)?")
    np_ = (("" if place else sheet_of) + r"(?:(?:the|our|my|a|an|this)\s+)?" + _name_rx(name) + r"(?:\.(?:csv|xlsx|xls|xlsm|pdf|zip|txt))?"
           r"(?:\s+" + _TYPE_WORDS + r")?(?:\s+" + _NOUN_WORDS + r")?"
           r"(?:\s*\((?:sheet|the|tab)\b[^()]{0,30}\))?")
    if place:
        if hinglish:
            return None
        rx = r"(?<![\w])(?:in|from|inside|under|within)\s+" + np_ + r"(?![\w])"
    else:
        rx = r"(?<![\w\\])" + np_ + r"(?![\w])"
    found = list(re.finditer(rx, text, re.I))
    if len(found) != 1:
        return None
    return found[0].span()


def back_ref(kind, rng, hinglish=False):
    en, hi = REFS[kind]
    return rng.choice(hi if hinglish and hi else en)


def reword_mention(text, name, kind, rng):
    """text with its mention of the input replaced by a back-reference to the earlier job's result, or None."""
    hing = is_hinglish(text)
    place = kind in PLACE
    span = find_mention(text, name, place=place, hinglish=hing)
    if span is None:
        return None
    s, e = span
    ref = back_ref(kind, rng, hing)
    before = text[:s]
    if not place:
        # "Open the table from before" reads oddly: a table or rows are taken, not opened
        if kind in ("table", "records") and re.search(r"\b(?:open|read|load)\s+$", before, re.I):
            before = re.sub(r"\b(open|read|load)\s+$", lambda m: ("Take " if m.group(1)[0].isupper() else "take "),
                            before, flags=re.I)
    new = before + ref + text[e:]
    new = re.sub(r"\s{2,}", " ", new).strip()
    return new if new[:1] else None


def skeleton(text, flow=None):
    """The sentence skeleton of a request: its literals masked (reword.mask), lowercased, numbers folded."""
    lits = flow_literals(flow) if isinstance(flow, dict) else {}
    masked, _ = mask(str(text), lits)
    return re.sub(r"\s+", " ", re.sub(r"⟦\d+⟧", "#", masked).lower()).strip()


# ---------------------------------------------------------------------------------------------- the wiring

def _strip_unused(flow):
    """Variables no step uses any more are dropped (a rebound input, a head's table name)."""
    import ooa_format as F
    used = F._names_used(flow["steps"])
    flow["variables"] = [v for v in flow.get("variables") or [] if not isinstance(v, dict) or v.get("name") in used]
    return flow


def _new_id(ids, base):
    i, sid = 2, base
    while sid in ids:
        sid, i = f"{base}_{i}", i + 1
    ids.add(sid)
    return sid


def _readers(steps, name, skip_id=None):
    """(id, action, key) of every step arg that reads variable name (conditions as key 'condition')."""
    out = []
    for st in R.walk(steps):
        if st.get("id") == skip_id:
            continue
        for k, v in (st.get("args") or {}).items() if isinstance(st.get("args"), dict) else []:
            if name in R.refs(v):
                out.append((st.get("id"), st.get("action"), k))
        for b in st.get("elseIf") or []:
            if name in R.refs(b.get("condition")):
                out.append((st.get("id"), st.get("action"), "condition"))
    return out


def apply_link(slices, variables, j, k, prod, cons, glue, text, rng, ids):
    """Wire part k to part j's product (in place on copies the caller made). Returns (new slice k, new text, edges,
    glue step or None) or None when it cannot be done here."""
    steps = slices[k]
    var_k = {v["name"]: v for v in variables if isinstance(v, dict) and v.get("name")}
    u = cons["input"]
    if any(_uses(slices[i], u) for i in range(len(slices)) if i != k):
        return None                                   # an input other parts read too: not B's own
    if prod["var"] == u:
        return None
    kind = PRODUCERS[prod["sig"]]
    name = mention_name(var_k.get(u))
    if not name:
        return None
    new_text = reword_mention(text, name, kind, rng)
    if new_text is None:
        return None
    gstep = None
    pv = prod["var"]
    if cons["mode"] == "head":
        top = [s for s in steps]
        kept = [s for i, s in enumerate(top) if i not in cons["drop"]]
        if _uses(kept, u):
            return None
        main = cons["main"]
        if glue:
            in_key, out_key, desc = GLUE[glue]
            gstep = {"id": _new_id(ids, f"g{k + 1}"), "action": glue, "description": desc,
                     "args": {in_key: "$" + pv}, "out": {out_key: main}}
            kept = kept[:cons["at"]] + [gstep] + kept[cons["at"]:]
            new = kept
            reads_from = main
        else:
            if any(_uses(slices[i], main) for i in range(len(slices)) if i != k):
                return None
            new = C._rename({"steps": kept}, main, pv)["steps"]
            reads_from = pv
    else:
        if glue:
            return None
        new = C._rename({"steps": steps}, u, pv)["steps"]
        reads_from = pv
    if not _reads(new, pv):
        return None
    src = {"job": j + 1, "id": prod["id"], "action": prod["action"], "key": prod["key"], "var": pv}
    edges = []
    if gstep:
        edges.append({"var": pv, "from": src, "to": {"job": k + 1, "id": gstep["id"], "action": glue,
                                                     "key": GLUE[glue][0]}, "glue": True})
        gsrc = {"job": k + 1, "id": gstep["id"], "action": glue, "key": GLUE[glue][1], "var": reads_from}
        for sid, act, key in _readers(new, reads_from, skip_id=gstep["id"]):
            edges.append({"var": reads_from, "from": gsrc, "to": {"job": k + 1, "id": sid, "action": act, "key": key},
                          "glue": True})
    else:
        for sid, act, key in _readers(new, pv):
            edges.append({"var": pv, "from": src, "to": {"job": k + 1, "id": sid, "action": act, "key": key},
                          "glue": False})
    if len(edges) < (2 if gstep else 1):
        return None
    return new, new_text, edges, gstep


def part_text(rec, first):
    """A part's words: the first keeps its opening; the others lose it (compose_flows.tail_request, and the 'will' an
    opening such as 'a flow that will ...' leaves behind)."""
    t = rec["request"].strip() if first else C.tail_request(rec["request"])
    if not first:
        t = re.sub(r"^(?:an?\s+)?(?:process|job|script|task|routine)\s+(?:that|which|to)\s+", "", t, flags=re.I)
        t = re.sub(r"^(?:will|would|should|can|shall)\s+(?=[a-z])", "", t)
    return t.rstrip(" .?!")


def wire_parts(parts, rng, cat, why, plan=None, max_request=C.MAX_REQUEST, max_json=C.MAX_JSON):
    """One wired process from the generator records parts (2-4, different families), or None (why counts the reason).
    plan: [(producer sig, consumer sig)] per link, tried first. Each part k >= 2 is wired to a product of part k-1
    (or, failing that, of an earlier part).

    Returns {"request", "flow", "jobs": [job texts], "slices": [steps per part], "edges", "glue": [glue step per
    part or None], "parts" (records), "links"}."""
    flows = [copy.deepcopy(r["flow"]) for r in parts]
    joined = C.join_flows(flows)
    if joined is None:
        why["wire: two parts open one session"] += 1
        return None
    bounds, at = [], 0
    for f in flows:
        bounds.append((at, at + len(f["steps"])))
        at += len(f["steps"])
    slices = [joined["steps"][a:b] for a, b in bounds]
    variables = joined.get("variables") or []
    ids = {s.get("id") for s in R.walk(joined["steps"])}
    texts = [part_text(r, i == 0) for i, r in enumerate(parts)]
    orig_slices, orig_texts = copy.deepcopy(slices), list(texts)       # before linking: the twins' (TWIN_SHARE)
    strict = C._strict(cat)
    edges, glues, links = [], [None] * len(parts), []
    for k in range(1, len(parts)):
        cons = consumers(slices[k], variables)
        if not cons:
            why["wire: no consumer slot"] += 1
            return None
        want = plan[k - 1] if plan and k - 1 < len(plan) else None
        cands = []
        for j in range(k - 1, -1, -1):
            prods = producers(slices[j], variables, strict)
            for p in prods:
                for c in cons:
                    if (p["sig"], c["sig"]) in ALLOW:
                        hit = want is not None and (p["sig"], c["sig"]) == tuple(want)
                        cands.append((0 if hit else 1, k - 1 - j, rng.random(), j, p, c))
        if not cands:
            why["wire: no allowed pair"] += 1
            return None
        cands.sort(key=lambda x: x[:3])
        done = None
        for _, _, _, j, p, c in cands[:8]:
            glue = ALLOW[(p["sig"], c["sig"])]
            got = apply_link(slices, variables, j, k, p, c, glue, texts[k], rng, ids)
            if got is not None:
                done = (j, p, c, glue, got)
                break
        if done is None:
            why["wire: no mention to refer back to"] += 1
            return None
        j, p, c, glue, (new, new_text, e, gstep) = done
        slices[k], texts[k] = new, new_text
        edges += e
        glues[k] = gstep
        links.append({"from_job": j + 1, "to_job": k + 1, "producer": p["sig"], "consumer": c["sig"], "glue": glue,
                      "var": p["var"]})
    flow = dict(joined, steps=[s for sl in slices for s in sl], variables=copy.deepcopy(variables))
    flow = _strip_unused(flow)
    text = json.dumps(flow, ensure_ascii=False)
    if len(text) > max_json:
        why["wire: flow too long"] += 1
        return None
    return {"flow": flow, "texts": texts, "slices": slices, "edges": edges, "glue": glues, "parts": parts,
            "links": links, "max_request": max_request, "orig_slices": orig_slices, "orig_texts": orig_texts,
            "orig_variables": copy.deepcopy(variables)}


def join_request(texts, rng, seq=None):
    """(the process request, sequence words used): parts joined with no sequence word (NO_SEQ_JOIN, " aur " for a
    Hinglish part) or with compose's own (JOIN, JOIN3 before the last of 3+)."""
    if seq is None:
        seq = rng.random() >= NO_SEQ_SHARE
    req, used = texts[0], []
    for k, t in enumerate(texts[1:], start=1):
        if seq:
            glue = rng.choice(C.JOIN3 if k == len(texts) - 1 and len(texts) > 2 else C.JOIN)
            used.append(glue.strip(" .,"))
        elif is_hinglish(t):
            glue = rng.choice(HI_JOIN)
        else:
            glue = rng.choice(NO_SEQ_JOIN)
        req += glue + (t[0].upper() + t[1:] if glue.endswith(". ") else t)
    return req + ".", used


def gold_of(proc):
    """Process gold: real actions per part (a glue step is its own part, before the part it opens) and every edge
    that crosses a job boundary."""
    parts = []
    for k, sl in enumerate(proc["slices"]):
        g = proc["glue"][k]
        if g:
            parts.append([g["action"]])
        acts = [a for a in C.must_of({"steps": [s for s in sl if not g or s.get("id") != g["id"]]})
                if not a.startswith("core/")]
        parts.append(acts)
    return {"parts": parts, "glue_edges": copy.deepcopy(proc["edges"])}


def job_gold(proc, k):
    """Job k's own gold (1-based): its glue part and its own part; the edges into it."""
    sl, g = proc["slices"][k - 1], proc["glue"][k - 1]
    parts = ([[g["action"]]] if g else []) + [[a for a in C.must_of({"steps": [s for s in sl if not g or s.get("id") != g["id"]]})
                                                if not a.startswith("core/")]]
    return parts, [copy.deepcopy(e) for e in proc["edges"] if e["to"]["job"] == k]


def finish_process(proc, rng, cat, why, guard=None, skip=(), seq=None):
    """The process record (checked whole) or None."""
    import make_jobs_data as M
    req, used = join_request(proc["texts"], rng, seq)
    if len(req) > proc["max_request"]:
        why["wire: request too long"] += 1
        return None
    flow = proc["flow"]
    fams = [base_family(r) for r in proc["parts"]]
    p = C.R.problems(json.dumps(flow, ensure_ascii=False))
    if p:
        why["wire: checker"] += 1
        return None
    if C.flow_refine.refine(copy.deepcopy(flow), cat):
        why["wire: flow_refine would change it"] += 1
        return None
    sp = C._strict(cat).problems(req, flow, C._NoBuilder())
    if sp:
        why["wire: strict"] += 1
        return None
    rec = {"kind": "flow", "request": req, "flow": flow, "source": "wired:" + "+".join(fams),
           "jobs": [RS._clean(t) for t in proc["texts"]], "links": proc["links"], "seq_words": used}
    if skip and (C.skip_key(dict(rec, source="compose:" + "+".join(fams))) in skip or C.skip_key(rec) in skip):
        why["wire: eval process"] += 1
        return None
    if guard is not None and guard.leaks(req):
        why["wire: close to an eval prompt"] += 1
        return None
    rec["gold"] = gold_of(proc)
    return rec


def job_rows(proc, rec, cat, why, include_first=False, first_share=0.0, twin_share=0.0, rng=None):
    """The job rows of a finished wired process (make_jobs_data.job_row plus parts / glue_edges), or None when one
    fails make_jobs_data.flow_problems.

    first_share (FIRST_SHARE) > 0: the job 1 row is also kept for about that share of processes (one rng draw per
    process; a job 1 row that fails the checks is left out, the process is kept). twin_share (TWIN_SHARE) > 0: after
    each wired row, with that probability, its un-wired twin (twin_row). Both 0 (the defaults): no draw, the rows of
    round 3."""
    import make_jobs_data as M
    first = include_first
    if not first and first_share > 0:
        first = rng.random() < first_share
    rows, given = [], []
    for k, (r, sl) in enumerate(zip(proc["parts"], proc["slices"]), 1):
        flow = M.job_flow(r["flow"], rec["flow"]["variables"], sl)
        job = rec["jobs"][k - 1]
        if not C.must_of(flow):
            why["wire: job with no real action"] += 1
            return None
        names = {v["name"] for v in given}
        keep = k > 1 or first
        if keep and M.flow_problems(cat, job, flow, names):
            if k == 1 and not include_first:          # a drawn job 1 row (first_share): only that row is left out
                why["wire: job 1 row problems"] += 1
                keep = False
            else:
                why["wire: job flow problems"] += 1
                return None
        if keep:
            parts, edges = job_gold(proc, k)
            row = M.job_row(job, flow, copy.deepcopy(given), rec["source"], k, len(proc["parts"]))
            row.update({"parts": parts, "glue_edges": edges, "process_request": rec["request"]})
            rows.append(row)
            if k > 1 and twin_share > 0 and rng.random() < twin_share:
                tw = twin_row(proc, rec, cat, why, k, given)
                if tw is not None:
                    rows.append(tw)
        given = M.add_variables(given, flow["variables"])
    return rows


def twin_row(proc, rec, cat, why, k, given):
    """The contrastive twin of wired job k (TWIN_SHARE): job k's own words and flow as they were before the link (it
    reads its own input: csv/read, excel open / get_all_cells / close, file/list stay), with the same earlier
    variables given (the earlier job's product among them, a distractor it must not read). Source "<wired>:twin",
    no glue edges. None when it is the same as the wired row or fails make_jobs_data.flow_problems."""
    import make_jobs_data as M
    sl = proc["orig_slices"][k - 1]
    flow = M.job_flow(proc["parts"][k - 1]["flow"], proc["orig_variables"], sl)
    job = RS._clean(proc["orig_texts"][k - 1])
    if not C.must_of(flow) or (job == rec["jobs"][k - 1] and sl == proc["slices"][k - 1]):
        why["wire: twin same as the wired row"] += 1
        return None
    if M.flow_problems(cat, job, flow, {v["name"] for v in given}):
        why["wire: twin problems"] += 1
        return None
    parts = [[a for a in C.must_of(flow) if not a.startswith("core/")]]
    row = M.job_row(job, flow, copy.deepcopy(given), rec["source"] + ":twin", k, len(proc["parts"]))
    row.update({"parts": parts, "glue_edges": [], "process_request": rec["request"], "twin": True})
    return row


# ---------------------------------------------------------------------------------------------- the driver

def _tier_ok(fams, links, heldout):
    """train: no pair of the process held out (compose_flows.tier None); heldout: every wired link a "test" pair and
    no "val" pair."""
    tiers = {C.tier(a, b) for i, a in enumerate(fams) for b in fams[i + 1:]}
    if not heldout:
        return tiers == {None}
    if "val" in tiers:
        return False
    return all(C.tier(fams[lk["from_job"] - 1], fams[lk["to_job"] - 1]) == "test" for lk in links)


def _pool(ix, fam, sig, heldout):
    """The records with consumer slot sig whose family pairs with fam in the wanted tier (test when heldout, else
    none), cached on the index."""
    key = (fam, sig, heldout)
    cache = ix.setdefault("pools", {})
    if key not in cache:
        cache[key] = [r for r in ix["cons"].get(sig, ())
                      if C.tier(fam, base_family(r)) == ("test" if heldout else None)]
    return cache[key]


def _draw_parts(ix, rng, depth, heldout):
    """Parts for one process: a chain of allowed pairs drawn from the type index (each next part has a consumer slot
    for a product of the part before). Returns (parts, plan) or None."""
    pairs = ix["pairs"]
    if not pairs:
        return None
    by_prod = defaultdict(list)
    for pc in pairs:
        by_prod[pc[0]].append(pc)
    want = rng.choice(pairs)
    parts, plan = [rng.choice(ix["prod"][want[0]])], []
    for step in range(depth - 1):
        prev = parts[-1]
        if want is None:
            opts = [pc for s in ix["psigs"].get(id(prev), ()) for pc in by_prod.get(s, ())]
            if not opts:
                return None
            want = rng.choice(opts)
        pool = _pool(ix, base_family(prev), want[1], heldout)
        if not pool:
            return None
        fams = {base_family(r) for r in parts}
        last = step == depth - 2
        nxt = None
        for _ in range(12):
            b = rng.choice(pool)
            fb = base_family(b)
            if fb in fams:
                continue
            if not last and not any(by_prod.get(s) for s in ix["psigs"].get(id(b), ())):
                continue
            nxt = b
            break
        if nxt is None:
            return None
        parts.append(nxt)
        plan.append(want)
        want = None
    return parts, plan


def wire_process(parts, rng, cat, why, plan=None, seq=None, guard=None, skip=(), heldout=False, big=False):
    """wire_parts + the held-out rule + finish_process: (process record, inner process) or None."""
    proc = wire_parts(parts, rng, cat, why, plan,
                      max_request=EVAL_MAX_REQUEST if big else C.MAX_REQUEST,
                      max_json=EVAL_MAX_JSON if big else C.MAX_JSON)
    if proc is None:
        return None
    if not _tier_ok([base_family(r) for r in parts], proc["links"], heldout):
        why["held-out pair"] += 1
        return None
    rec = finish_process(proc, rng, cat, why, guard, skip, seq=seq)
    return None if rec is None else (rec, proc)


class _Drawer:
    """Depth and parts for the next process: the depth furthest below its share goes next (deeper chains fail more
    often, so plain weighted draws would under-fill them; a random draw breaks ties), and the sequence-word share of
    the joined requests is kept at most 1 - NO_SEQ_SHARE."""

    def __init__(self, ix, rng, depths, heldout):
        self.ix, self.rng, self.depths, self.heldout = ix, rng, depths, heldout
        self.made, self.n_seq, self.n = Counter(), 0, 0
        self.tried = Counter()                 # draws per depth (make_wired_rows' depth stats)

    def draw(self):
        total = sum(w for _, w in self.depths)
        if self.rng.random() < 0.7:
            d = max(self.depths, key=lambda dw: (dw[1] / total * (self.n + 1) - self.made[dw[0]], self.rng.random()))[0]
        else:                  # a plain weighted draw now and then: a depth that keeps failing never stalls the run
            d = self.rng.choices([x for x, _ in self.depths], [w for _, w in self.depths])[0]
        self.tried[d] += 1
        got = _draw_parts(self.ix, self.rng, d, self.heldout)
        seq = self.n_seq + 1 <= (1 - NO_SEQ_SHARE) * (self.n + 1) and self.rng.random() < 0.5
        return got, seq

    def kept(self, rec):
        self.n += 1
        self.made[len(rec["jobs"])] += 1
        self.n_seq += bool(rec["seq_words"])


def make_wired_processes(records, n, seed, cat, heldout=False, depths=None, guard=None, skip=(), ix=None,
                         per_seq=None, max_tries=None, why=None):
    """n wired processes: [(record with gold, inner process)]. heldout: only test pairs (eval: depth 2/3/4, one
    process per action sequence); depths: ((depth, weight), ...)."""
    rng = random.Random(seed)
    ix = ix or index_records(records)
    depths = depths or (DEPTHS_EVAL if heldout else DEPTHS_TRAIN)
    per_seq = per_seq if per_seq is not None else (1 if heldout else PER_SEQ)
    why = why if why is not None else Counter()
    out, shapes, seen, tries = [], Counter(), set(), 0
    max_tries = max_tries or max(200, n * (400 if heldout else 80))
    big = heldout and any(d >= 4 for d, _ in depths)
    dr = _Drawer(ix, rng, depths, heldout)
    while len(out) < n and tries < max_tries:
        tries += 1
        got, seq = dr.draw()
        if got is None:
            why["draw: no chain"] += 1
            continue
        parts, plan = got
        done = wire_process(parts, rng, cat, why, plan, seq, guard, skip, heldout, big)
        if done is None:
            continue
        rec, proc = done
        shape = tuple(C.must_of(rec["flow"]))
        if shapes[shape] >= per_seq:
            why["sequence quota"] += 1
            continue
        if rec["request"] in seen:
            why["same request"] += 1
            continue
        shapes[shape] += 1
        seen.add(rec["request"])
        dr.kept(rec)
        out.append((rec, proc))
    return out, {"tries": tries, "skipped": dict(why.most_common())}


def parse_depths(text):
    """"2,3" (equal weights) or "2:0.5,3:0.35,4:0.15" (weights, scaled to sum 1) -> ((depth, weight), ...); None for an
    empty text."""
    if not text or not str(text).strip():
        return None
    out = []
    for x in str(text).split(","):
        x = x.strip()
        if not x:
            continue
        d, _, w = x.partition(":")
        out.append((int(d), float(w) if w else 1.0))
    if not out or any(d < 1 or w <= 0 for d, w in out):
        raise ValueError(f"bad depths {text!r}: want e.g. 2,3 or 2:0.5,3:0.35,4:0.15")
    tot = sum(w for _, w in out)
    return tuple((d, w / tot) for d, w in out)


class _Switches:
    """HEAD_SKIP_SESSIONS / IN_LOOP_FOLDERS set for one call (make_wired_rows), then put back."""

    def __init__(self, head_skip_sessions, in_loop_folders):
        self.want = {"HEAD_SKIP_SESSIONS": head_skip_sessions, "IN_LOOP_FOLDERS": in_loop_folders}

    def __enter__(self):
        g = globals()
        self.old = {k: g[k] for k in self.want}
        g.update({k: bool(v) for k, v in self.want.items() if v is not None})
        return self

    def __exit__(self, *exc):
        globals().update(self.old)
        return False


def make_wired_rows(records, n, seed, cat, heldout=False, depths=None, guard=None, skip=(), include_first=False,
                    ix=None, exclude=frozenset(), first_share=None, twin_share=None, head_skip_sessions=None,
                    in_loop_folders=None, train_big=None):
    """n wired job rows through make_jobs_data.compose_jobs(wire=True). Returns (rows, process records, stats).
    heldout: rows of held-out (test) family pairs only, for eval. Rows whose make_jobs_data.row_key is in exclude
    are dropped.

    Round-4 switches (None: the module constant, whose default keeps round 3's rows): first_share (FIRST_SHARE),
    twin_share (TWIN_SHARE), head_skip_sessions (HEAD_SKIP_SESSIONS), in_loop_folders (IN_LOOP_FOLDERS), train_big
    (TRAIN_DEPTH4_BIG). With head_skip_sessions / in_loop_folders set the index is rebuilt with them (ix is not
    used). Stats gain twins / job-1 rows / per-depth tries / email-disconnect rows only when a switch is on."""
    sw = _Switches(head_skip_sessions, in_loop_folders)
    if any(v is not None and bool(v) != globals()[k] for k, v in sw.want.items()):
        ix = None                              # the index's slots depend on the switches
    with sw:
        return _make_wired_rows(records, n, seed, cat, heldout, depths, guard, skip, include_first, ix, exclude,
                                FIRST_SHARE if first_share is None else float(first_share),
                                TWIN_SHARE if twin_share is None else float(twin_share),
                                TRAIN_DEPTH4_BIG if train_big is None else bool(train_big))


def _make_wired_rows(records, n, seed, cat, heldout, depths, guard, skip, include_first, ix, exclude, first_share,
                     twin_share, train_big):
    import make_jobs_data as M
    rng = random.Random(seed)
    ix = ix or index_records(records)
    depths = depths or DEPTHS_TRAIN            # job rows: depth 2/3 (held out too); depth 4 is for whole processes
    big = (heldout or train_big) and any(d >= 4 for d, _ in depths)
    why = Counter()
    rows, procs, skel, keys, shapes, seen = [], [], Counter(), set(), Counter(), set()
    n_seq, tries = 0, 0
    max_tries = max(200, n * (300 if heldout else 60))
    dr = _Drawer(ix, rng, depths, heldout)
    while len(rows) < n and tries < max_tries:
        tries += 1
        got, seq = dr.draw()
        if got is None:
            why["draw: no chain"] += 1
            continue
        parts, plan = got
        done = M.compose_jobs(parts, rng, cat, skip, guard or M.NoGuard(), why, wire=True, plan=plan, seq=seq,
                              heldout=heldout, include_first=include_first, big=big,
                              **({"first_share": first_share} if first_share > 0 else {}),
                              **({"twin_share": twin_share} if twin_share > 0 else {}))
        if done is None:
            continue
        new, rec = done
        shape = tuple(C.must_of(rec["flow"]))
        if shapes[shape] >= (1 if heldout else PER_SEQ):
            why["sequence quota"] += 1
            continue
        if rec["request"] in seen:
            why["same request"] += 1
            continue
        keep = []
        for r in new:
            key = M.row_key(r)
            sk = skeleton(r["request"], r["flow"])
            if key in keys or key in exclude:
                why["same job row"] += 1
                continue
            if skel[sk] >= PER_SKELETON:
                why["skeleton quota"] += 1
                continue
            if has_seq_word(r["request"]) and n_seq + 1 > (1 - NO_SEQ_SHARE) * (len(rows) + len(keep) + 1):
                why["sequence-word quota"] += 1
                continue
            keep.append((r, key, sk))
        # the last process gives only the rows still wanted (before, all of them went in and the list was cut after
        # the loop: the same rows, but the quotas and counters then held rows that were not written)
        keep = keep[:n - len(rows)]
        if not keep:
            continue
        shapes[shape] += 1
        seen.add(rec["request"])
        dr.kept(rec)
        for r, key, sk in keep:
            skel[sk] += 1
            keys.add(key)
            n_seq += has_seq_word(r["request"])
            rows.append(r)
        procs.append(rec)
    glue = Counter(lk["glue"] or "none" for p in procs for lk in p["links"])
    stats = {"rows": len(rows), "processes": len(procs), "tries": tries,
             "depths": dict(Counter(len(p["jobs"]) for p in procs)),
             "links": dict(Counter(f"{lk['producer']} -> {lk['consumer']}" for p in procs for lk in p["links"])),
             "glue": dict(glue),
             "no_seq_share": round(1 - sum(has_seq_word(r["request"]) for r in rows) / max(1, len(rows)), 3),
             "process_no_seq_share": round(1 - sum(bool(p["seq_words"]) for p in procs) / max(1, len(procs)), 3),
             "skipped": dict(why.most_common())}
    if first_share > 0 or twin_share > 0 or train_big or HEAD_SKIP_SESSIONS or IN_LOOP_FOLDERS:
        stats.update({
            "twins": sum(bool(r.get("twin")) for r in rows),
            "job1_rows": sum(r["job"] == 1 for r in rows),
            "depth_tried": {str(d): dr.tried[d] for d in sorted(dr.tried)},
            "depth_made": {str(d): dr.made[d] for d in sorted(dr.made)},
            "email_disconnect_rows": sum(any(s.get("action") == "ooa.email/disconnect" for s in R.walk(r["flow"]["steps"]))
                                         for r in rows),
            "switches": {"first_share": first_share, "twin_share": twin_share, "train_big": bool(train_big),
                         "head_skip_sessions": HEAD_SKIP_SESSIONS, "in_loop_folders": IN_LOOP_FOLDERS}})
    return rows, procs, stats


def as_eval_row(rec):
    """An eval row (compose_flows' format: prompt, must, area, source) with the wired gold."""
    return {"prompt": rec["request"], "must": [a for a in C.must_of(rec["flow"]) if not a.startswith("core/")],
            "area": "wired", "source": rec["source"], "depth": len(rec["jobs"]), "gold": rec["gold"]}


def heldout_pairs(records):
    """The family pairs never wired for training (compose_flows.tier "test") among the records' families."""
    import make_jobs_data as M
    fams = sorted(M.by_family(records))
    return {C.pair_key(a, b) for i, a in enumerate(fams) for b in fams[i + 1:] if C.tier(a, b) == "test"}


# ------------------------------------------------------------------------------------------------------- running

def write_jsonl(path, rows):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main(argv=None):
    import make_jobs_data as M
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records")
    ap.add_argument("out_dir")
    ap.add_argument("--n", type=int, default=20000, help="job rows")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--heldout", action="store_true", help="test family pairs only (eval sets)")
    ap.add_argument("--depths", default=None,
                    help="e.g. 2,3 (equal weights) or 2:0.5,3:0.35,4:0.15; default 2,3 train / 2,3,4 held out")
    ap.add_argument("--n-processes", type=int, default=0, help="--heldout: also this many whole processes as eval rows")
    ap.add_argument("--include-first", action="store_true", help="also write job 1 rows")
    ap.add_argument("--first-share", type=float, default=None, help="job 1 rows for this share of processes")
    ap.add_argument("--twin-share", type=float, default=None, help="un-wired twin per wired row with this probability")
    ap.add_argument("--head-skip-sessions", action="store_true", default=None, help="HEAD_SKIP_SESSIONS on")
    ap.add_argument("--in-loop-folders", action="store_true", default=None, help="IN_LOOP_FOLDERS on")
    ap.add_argument("--train-big", action="store_true", default=None, help="TRAIN_DEPTH4_BIG on")
    ap.add_argument("--catalog", default=str(HERE.parent / "data" / "catalog" / "catalog.jsonl"))
    ap.add_argument("--schema", default=os.environ.get("OOA_SCHEMA") or
                    str(HERE.parent / "platform" / "contracts" / "flow-schema" / "flow.v1.json"))
    ap.add_argument("--skip-requests", nargs="*", default=[str(HERE.parent / "eval" / "compose_requests.jsonl")])
    ap.add_argument("--no-leak-guard", action="store_true")
    a = ap.parse_args(argv)
    C.R.configure(a.catalog, a.schema)
    cat = C.load_cat(a.catalog)
    records = M.read_jsonl(a.records)
    depths = parse_depths(a.depths)
    guard = M.NoGuard() if a.no_leak_guard else M.leak_guard()
    skip = M.eval_skip_keys(a.skip_requests)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ix = index_records(records)
    rows, procs, st = make_wired_rows(records, a.n, a.seed, cat, a.heldout, depths, guard, skip, a.include_first, ix=ix,
                                      first_share=a.first_share, twin_share=a.twin_share,
                                      head_skip_sessions=a.head_skip_sessions, in_loop_folders=a.in_loop_folders,
                                      train_big=a.train_big)
    write_jsonl(out / "wired_jobs_records.jsonl", rows)
    write_jsonl(out / "wired_process_records.jsonl", procs)
    report = {"jobs": st}
    if a.heldout and a.n_processes:
        ev, est = make_wired_processes(records, a.n_processes, a.seed + 1, cat, True, depths or DEPTHS_EVAL, guard,
                                       skip, ix=ix)
        write_jsonl(out / "wired_eval.jsonl", [as_eval_row(r) for r, _ in ev])
        report["eval"] = dict(est, rows=len(ev), depths=dict(Counter(len(r["jobs"]) for r, _ in ev)))
    with open(out / "wired_report.json", "w", encoding="utf-8") as fo:
        json.dump(report, fo, indent=1)
    print(f"wired job rows: {len(rows):,} from {len(procs):,} processes  " +
          json.dumps({k: v for k, v in st.items() if k not in ("skipped", "links")}))
    print("   skipped: " + json.dumps(st["skipped"]))
    if "eval" in report:
        print(f"wired eval processes: {report['eval']['rows']}  depths {report['eval']['depths']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
