"""Shared rules for the GOLD half of the golden pipeline (map_to_flows, verify_gold, split, build_attribution).

Everything here is a rule over the in-house action catalog and the in-house generators' flows. No outside model reads,
writes or rewrites a request or a flow.

  must        the flow's actions in order, core/* left out (the eval rows' "must", as gold_set.py)
  must_glue   the bookkeeping actions in must (connect / disconnect, open-session closers and savers, list start / add /
              size, to_records / from_records, file/get_name): the "missing bookkeeping" failure type
  must_intent must without the glue: what the request asks for
"""
import copy
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
import golden_common as C  # noqa: E402

GLUE_EXACT = {"ooa.list/create", "ooa.list/add_item", "ooa.list/size", "ooa.datatable/to_records",
              "ooa.datatable/from_records", "ooa.file/get_name", "ooa.excel/save", "ooa.word/save",
              "ooa.powerpoint/save"}
GLUE_SUFFIX = ("/connect", "/disconnect", "/close", "/end_session", "/start_session")
SESSION_OPENS = {"ooa.excel": {"ooa.excel/open", "ooa.excel/create_workbook"},
                 "ooa.word": {"ooa.word/open", "ooa.word/create_document"},
                 "ooa.powerpoint": {"ooa.powerpoint/open", "ooa.powerpoint/create"}}

# format word (extract_requests.FORMAT_WORDS keys) -> how a flow serves it
FORMAT_TOOLKITS = {"csv": ("ooa.csv",), "xlsx": ("ooa.excel", "ooa.excel_desktop"), "pdf": ("ooa.pdf",),
                   "docx": ("ooa.word",), "pptx": ("ooa.powerpoint", "ooa.powerpoint_desktop"),
                   "json": ("ooa.json",), "xml": ("ooa.xml", "ooa.soap"),
                   "sql": ("ooa.database", "ooa.databricks", "ooa.snowflake")}
FORMAT_ALSO = {"pdf": ("ooa.ocr", "ooa.documents", "ooa.idp"), "json": ("ooa.rest",), "zip": (),
               "csv": ("ooa.database/export_to_file",)}
ZIP_ACTIONS = {"ooa.file/zip", "ooa.file/unzip"}
CHECKED_FORMATS = ("csv", "xlsx", "pdf", "docx", "pptx", "json", "xml", "zip", "sql")
# a flow format that contradicts a format-explicit request (the "wrong format word" failure type)
FLOW_FORMATS = {"ooa.csv": "csv", "ooa.excel": "xlsx", "ooa.excel_desktop": "xlsx", "ooa.pdf": "pdf",
                "ooa.word": "docx", "ooa.powerpoint": "pptx", "ooa.powerpoint_desktop": "pptx", "ooa.json": "json",
                "ooa.xml": "xml"}
# a request word that already implies one of these flow formats (a "sheet" is a spreadsheet ...)
IMPLIED = {"xlsx": re.compile(r"\b(?:sheets?|cells?|macros?|vba|pivot|vlookup)\b", re.I),
           "csv": re.compile(r"\bcomma\b", re.I),
           "pdf": re.compile(r"\b(?:invoices?|scans?|scanned|receipts?)\b", re.I),
           "json": re.compile(r"\b(?:api|rest|endpoint)\b", re.I)}

LITERAL_KEYS = {"column", "value", "find", "days", "older_than_days", "modified_within_days", "pattern", "cell",
                "subject_contains", "from_contains", "body_contains", "sheet", "name_pattern", "count",
                "subject", "body", "message"}   # a generator's own subject / body text is never gold for another request
CAP_WORD = re.compile(r"(?<![\w$.{])([A-Z][A-Za-z]{2,})\b")
COMMON_CAPS = set("""The This That These Those Then When Each Every For From With Without Into Only If Else Otherwise
Open Close Save Read Write Send Email Mail List Loop Log Add Set Get Make Move Copy Delete Find Check Create Start
Stop Wait Retry Try Count Sum Sort Filter Join Merge Total Table Sheet File Files Folder Excel Word PDF CSV JSON XML
Zip Text Data Row Rows Column Columns Report Error Done Result Results Output Input New Old All None Yes No True
False Date Time Today Name Status Path Value Values Summary Number Amount Total Clean Combined Archive Backup Failed
Subject Body Hello Dear Hi Thanks Please Team Attached Your Our Not Could Can Rows Matched Missing Review Final""".split())


def must_of(flow):
    import ooa_reward as R
    return [a for a in R.actions_of(flow) if isinstance(a, str) and not a.startswith("core/")]


def is_glue(action):
    return action in GLUE_EXACT or action.endswith(GLUE_SUFFIX)


def split_must(must):
    """(must_intent, must_glue), both in flow order."""
    return [a for a in must if not is_glue(a)], [a for a in must if is_glue(a)]


def _strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from _strings(v)


def _norm(t):
    return " ".join(re.sub(r"[^a-z0-9<>]+", " ", str(t).lower()).split())


def flow_formats(flow):
    """Formats a flow reads or writes (toolkit, datatable/write_to_file format arg, .ext in a path default)."""
    import ooa_reward as R
    out = set()
    for s in R.walk(flow.get("steps")):
        a = str(s.get("action") or "")
        tk = a.split("/")[0]
        if tk in FLOW_FORMATS:
            out.add(FLOW_FORMATS[tk])
        fmt = str((s.get("args") or {}).get("format") or "").lower()
        if a == "ooa.datatable/write_to_file" and fmt in ("csv", "json"):
            out.add(fmt)
    return out


def _serves(flow, fmt):
    import ooa_reward as R
    toolkits = FORMAT_TOOLKITS.get(fmt, ()) + FORMAT_ALSO.get(fmt, ())
    for s in R.walk(flow.get("steps")):
        a = str(s.get("action") or "")
        if a.split("/")[0] in toolkits or a in toolkits:
            return True
        if fmt == "zip" and (a in ZIP_ACTIONS or a.endswith("_zip")):
            return True
        args = s.get("args") or {}
        if str(args.get("format") or "").lower() == fmt:
            return True
        for v in _strings(args):
            if not v.startswith("$") and re.search(r"\." + {"xlsx": "xlsx?", "docx": "docx?"}.get(fmt, fmt) + r"\b", v,
                                                    re.I) and fmt in ("csv", "xlsx", "json", "xml", "pdf", "docx"):
                return True
    for v in flow.get("variables") or []:
        d = str((v or {}).get("default") or "")
        if fmt in ("csv", "xlsx", "json", "xml", "pdf", "docx") and d.lower().endswith("." + fmt):
            return True
    return False


def format_issues(text, fmt_words, flow):
    """Format words the flow does not serve, and flow formats a format-explicit request never names."""
    issues = []
    fw = [f for f in fmt_words if f in CHECKED_FORMATS]
    for f in fw:
        if not _serves(flow, f):
            issues.append(f"format word '{f}' has no {f} step")
    if fw:
        for f in sorted(flow_formats(flow) - set(fmt_words)):
            if f == "xlsx" and "csv" in fw:          # excel/open reads a csv too, but a csv request wants csv steps
                issues.append("flow uses xlsx steps but the request names csv")
                continue
            if IMPLIED.get(f) and IMPLIED[f].search(text):
                continue
            issues.append(f"flow uses {f} but the request names {'/'.join(fw)}")
    return issues


def _produced_before(steps_flat, upto, name):
    for s in steps_flat[:upto]:
        if any(v == name for v in (s.get("out") or {}).values() if isinstance(v, str)):
            return True
        a = s.get("action")
        args = s.get("args") or {}
        if a == "core/set" and args.get("variable") == name:
            return True
        if a == "core/loop" and args.get("as") == name:
            return True
    return False


def bookkeeping_issues(flow):
    """The bookkeeping pairs: <toolkit>/connect without its disconnect, an Excel / Word / PowerPoint session opened
    and never closed (or changed and never saved), ooa.list/add_item on a list nothing started."""
    import ooa_reward as R
    import repair
    flat = list(R.walk(flow.get("steps")))
    for sf in flow.get("subflows") or []:
        if isinstance(sf, dict):
            flat += list(R.walk(sf.get("steps")))
    acts = [str(s.get("action") or "") for s in flat]
    have = set(acts)
    issues = []
    for a in sorted(have):
        if a.endswith("/connect"):
            tk = a.rsplit("/", 1)[0]
            if f"{tk}/disconnect" not in have:
                issues.append(f"{a} without {tk}/disconnect")
    for tk, opens in SESSION_OPENS.items():
        if have & opens:
            if not any(x.startswith(tk + "/close") for x in have):
                issues.append(f"{tk} session opened and never closed")
            changed = [k for k, x in enumerate(acts) if x.startswith(tk + "/") and x not in opens
                       and repair.CHANGES.match(x.split("/", 1)[1])]
            if changed:
                last = changed[-1]
                saved = any(acts[k] in (f"{tk}/save", f"{tk}/save_as") or
                            (acts[k] == f"{tk}/close" and str((flat[k].get("args") or {}).get("save", "")).lower()
                             in ("true", "yes", "1")) for k in range(last + 1, len(flat)))
                if not saved:
                    issues.append(f"{tk} changes are never saved")
    declared_in = {v.get("name") for v in flow.get("variables") or []
                   if isinstance(v, dict) and (v.get("direction") in ("input", "in_out") or "default" in v)}
    for k, s in enumerate(flat):
        if s.get("action") == "ooa.list/add_item":
            ref = R.refs((s.get("args") or {}).get("list"))
            for name in ref:
                if name not in declared_in and not _produced_before(flat, k, name):
                    issues.append(f"ooa.list/add_item on ${name}, which no earlier step starts")
    return list(dict.fromkeys(issues))


def literal_issues(text, flow):
    """Literal args (column, sheet, value, pattern, days ...) whose value the request never gives."""
    import ooa_reward as R
    t = _norm(text)
    tn = re.sub(r"[,]", "", text)
    out = []
    for s in R.walk(flow.get("steps")):
        for k, v in (s.get("args") or {}).items():
            if k not in LITERAL_KEYS or isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                if str(int(v)) not in tn and not (k == "count" and v <= 10):
                    out.append(f"{s.get('action')} {k}={v} is not in the request")
            elif isinstance(v, str) and "$" not in v and _norm(v) and _norm(v.strip("*.")) not in t:
                if k == "pattern" and re.fullmatch(r"\*(?:\.\*)?", v.strip()):
                    continue
                out.append(f"{s.get('action')} {k}='{v[:40]}' is not in the request")
    return out


def foreign_words(text, flow, source_text):
    """Capitalised words in the flow's texts (step descriptions, args, variable descriptions) that came from the
    generator's own request (source_text) and that the human request never says: details of another request."""
    if not source_text:
        return []
    import ooa_reward as R
    req = set(_norm(text).split())
    src = set(CAP_WORD.findall(source_text))
    found = []
    vals = []
    for s in R.walk(flow.get("steps")):
        vals.append(str(s.get("description") or ""))
        vals.extend(_strings(s.get("args") or {}))
    for v in flow.get("variables") or []:
        if isinstance(v, dict):
            vals.append(str(v.get("description") or ""))
            if isinstance(v.get("default"), str):
                vals.append(v["default"])
    for val in vals:
        for w in CAP_WORD.findall(re.sub(r"\$\{?[A-Za-z_][\w.\[\]]*\}?", " ", val)):
            if w in src and w not in COMMON_CAPS and w.lower() not in req and w not in found:
                found.append(w)
    return found


# ---- rules from the auto-gold audit (21 Dec: 0 of 305 non-database auto rows were right). All plain rules.
RETRY_WORDS = re.compile(r"\b(?:retr(?:y|ies|ied|ying)|try again|keep trying|attempts?|until it (?:works|succeeds)|"
                         r"on failure|if it fails|fails?|failed)\b", re.I)
WAIT_WORDS = re.compile(r"\b(?:wait|waiting|delay|pause|sleep|seconds?|minutes?|hours?|later)\b", re.I)
COND_WORDS = re.compile(r"\b(?:if|when|whenever|unless|only|whether|in case|otherwise|condition)\b", re.I)
EACH_WORDS = re.compile(r"\b(?:each|every|all|loop|one by one|times|repeat)\b", re.I)
LOG_WORDS = re.compile(r"\b(?:log|logs|logged|logging|record|note down|write down)\b", re.I)
ATTACH_WORDS = re.compile(r"\b(?:attach\w*|enclos\w*|files?|documents?|reports?|pdfs?|spreadsheets?|sheets?|"
                          r"xlsx?|csv|photos?|images?|pictures?|exports?|invoices?)\b|\.[a-z0-9]{2,4}\b", re.I)
QUESTION = re.compile(r"(?:^\s*(?:how|why|what|which|where|is there|are there|any way|anyway|can i|can we|can you|"
                      r"could|does|do i|do you|should|trying to|i am trying|i'm trying|error|unable|cannot|can't|"
                      r"problem|issue)\b)|\?\s*$|\b(?:\w*error|\w*exception|not working|doesn'?t work|does not work|"
                      r"issue with|problem with|traceback|stack ?trace)\b", re.I)
FLOW_NEEDS_WORD = {"ooa.pdf": re.compile(r"\bpdfs?\b|\binvoices?\b|\bscan|\breceipts?\b|\bstatements?\b", re.I),
                   "ooa.database": re.compile(r"\b(?:sql|database|db|tables?|mysql|postgres\w*|query|queries|"
                                              r"records?|rows?)\b", re.I)}
_LC_STOP = set("""a an the to of and or in on at for with from by it them this that is be my me i you your our we as
into up out all any some then than its his her their once each every not no do does please also just""".split())
_GENERIC = None


def _lc_tokens(s):
    return {w for w in re.findall(r"[a-z]+", str(s or "").lower()) if len(w) > 2 and w not in _LC_STOP}


def generic_words(catalog=None):
    """Words that may appear in any flow (every catalog action id and name, and common flow words)."""
    global _GENERIC
    if _GENERIC is None:
        g = set("""file files save saved text new run done server database user password name question rows row
count start started result results value values data output input item items list path folder""".split())
        cat = catalog or default_paths()[0]
        try:
            with open(cat, encoding="utf-8") as fh:
                for line in fh:
                    e = json.loads(line)
                    g |= _lc_tokens(re.sub(r"[/._]", " ", str(e.get("id", ""))) + " " + str(e.get("name", "")))
        except (OSError, ValueError):
            pass
        _GENERIC = g
    return _GENERIC


def _near(w, words):
    """w equals a word, is an anagram of one (typos like 'oredrs'), or is one edit from one."""
    if w in words:
        return True
    sw = sorted(w)
    for x in words:
        if abs(len(x) - len(w)) > 1:
            continue
        if sorted(x) == sw:
            return True
        if len(x) == len(w) and sum(a != b for a, b in zip(x, w)) == 1 and len(w) > 4:
            return True
    return False


def foreign_words_lc(text, flow, source_text):
    """Lowercase details of the generator's request carried into the flow (its name, description, message args and
    input variable names / descriptions) that the human request never says ("orders export", "boss", "lab
    report"). foreign_words only saw capitalised words, and generator requests are lowercase."""
    if not source_text:
        return []
    import ooa_reward as R
    req, src, gen = _lc_tokens(text), _lc_tokens(source_text), generic_words()
    vals = [flow.get("name", ""), flow.get("description", "")]
    for st in R.walk(flow.get("steps")):
        a = st.get("args") or {}
        for k in ("subject", "body", "message", "text", "sql", "to", "cc"):
            if isinstance(a.get(k), str):
                vals.append(re.sub(r"\$\{?[\w.\[\]]+\}?", " ", a[k]))
    for v in flow.get("variables") or []:
        if isinstance(v, dict) and v.get("direction") in ("input", "in_out"):
            vals += [str(v.get("name", "")).replace("_", " "), v.get("description", "")]
    found = []
    for val in vals:
        for w in sorted(_lc_tokens(val)):
            if w in req or w in gen or w in found or _near(w, req):
                continue
            if _near(w, src):
                found.append(w)
    return found


def unasked_control(text, flow):
    """Control steps and send options nothing in the request asks for: a retry loop, try, delay, condition, a step
    retry, a log step, attachments on a send. must_of() leaves core/* out, so unasked_actions never saw them."""
    import ooa_reward as R
    out = []
    for st in R.walk(flow.get("steps")):
        a, args = st.get("action") or "", st.get("args") or {}
        if a == "core/loop" and args.get("iterator") == "times" and not (RETRY_WORDS.search(text) or
                                                                          EACH_WORDS.search(text)):
            out.append("a repeat loop")
        elif a == "core/try" and not RETRY_WORDS.search(text):
            out.append("a try / catch")
        elif a == "core/delay" and not WAIT_WORDS.search(text):
            out.append("a wait")
        elif a == "core/if" and not COND_WORDS.search(text):
            out.append("a condition")
        elif a == "core/log" and not LOG_WORDS.search(text):
            out.append("a log step")
        if st.get("retry") and not RETRY_WORDS.search(text):
            out.append(f"a retry on {a}")
        if a.startswith("ooa.") and a.endswith(("/send", "/reply", "/forward")) and args.get("attachments") and \
                not ATTACH_WORDS.search(text):
            out.append("an attachment")
    return list(dict.fromkeys(out))


def question_issues(text):
    """A how-to question or an error report is not a task: never auto gold."""
    return ["a question or error report, not a task"] if QUESTION.search(str(text or "")) else []


def unmentioned_formats(text, flow):
    """Flow toolkits (PDF, database) the request gives no word for: a PDF step for a WAV file, a DELETE query for a
    shell command. format_issues only looked when the request named a format."""
    out = []
    for a in must_of(flow):
        tk = a.split("/")[0]
        if tk in FLOW_NEEDS_WORD and not FLOW_NEEDS_WORD[tk].search(text) and tk not in out:
            out.append(tk)
    return [f"flow uses {tk} but the request never mentions it" for tk in out]


DESTRUCTIVE_SQL = re.compile(r"^\s*(?:DELETE|DROP|TRUNCATE|UPDATE|ALTER|INSERT)\b", re.I)


def sql_issues(question, sql):
    """Rule checks on a dataset's own SQL (its annotators' gold has known slips): a JOIN without ON, a count for a
    'list' question, a column selected twice, a query that changes data."""
    out, q = [], str(question or "").strip().lower()
    if DESTRUCTIVE_SQL.search(sql):
        out.append("the query changes data")
    if re.search(r"\bJOIN\s+\w+(?:\s+(?:AS\s+)?\w+)?\s*(?:WHERE|GROUP|ORDER|LIMIT|JOIN|$)", sql, re.I) and \
            not re.search(r"\bNATURAL\s+JOIN\b", sql, re.I):
        out.append("a JOIN without ON")
    m = re.match(r"\s*SELECT\s+(?:DISTINCT\s+)?(.*?)\s+FROM\b", sql, re.I | re.S)
    if m:
        items = [re.sub(r"\s+", " ", x.strip().lower()) for x in re.split(r",(?![^(]*\))", m.group(1))]
        if len(items) != len(set(items)):
            out.append("a column selected twice")
        if re.match(r"(?:list|show|give|which|what are|name)\b", q) and items and items[0].startswith("count("):
            out.append("a count for a question that asks for a list")
    return out


def coverage_issues(text, flow, index):
    """ooa_format.uncovered_clauses: request clauses that name something to do and no step covers."""
    import ooa_format as F
    return list(F.uncovered_clauses(text, flow, index))


DELETE_WORDS = re.compile(r"\b(?:delete|deletes|deleted|deleting|remove|removes|removed|removing|clean ?up|clear out|"
                          r"purge|get rid|wipe|erase|discard|trash)\b", re.I)
MOVE_WORDS = re.compile(r"\b(?:move|moves|moved|moving|archive|archives|archived|shift|transfer|relocate|put|file "
                        r"(?:it|them) (?:in|into)|sort)\b", re.I)
DESTRUCTIVE = {"ooa.file/delete": DELETE_WORDS, "ooa.folder/delete": DELETE_WORDS, "ooa.email/delete": DELETE_WORDS,
               "ooa.file/move": MOVE_WORDS, "ooa.email/move": MOVE_WORDS}


def unasked_actions(text, flow, index, k_whole=10, k_clause=6):
    """The reverse of uncovered_clauses: intent actions of the flow that nothing in the request asks for (not among
    the request's or a clause's best catalog matches, the action's verb not said, under 2 shared words), and
    delete / move steps the request never asks for. An over-built gold flow teaches the model to over-build."""
    import ooa_format as F
    import retrieval
    intent, _ = split_must(must_of(flow))
    hits = {e["id"] for e in index.search(text, k_whole)}
    for c in F.request_clauses(text):
        hits |= {e["id"] for e in index.search(c, k_clause)}
    verbs = F._verbs(text)
    words = set(retrieval.tokens(text))
    out = []
    for a in dict.fromkeys(intent):
        if a in DESTRUCTIVE and not DESTRUCTIVE[a].search(text):
            out.append(f"{a} (the request never asks to {'delete' if 'delete' in a else 'move'})")
            continue
        if a in hits:
            continue
        e = index.by_id.get(a) or {}
        tk = a.split("/")[0].replace("ooa.", "")
        name_words = set(re.findall(r"[a-z]+", (a.split("/")[-1] + " " + str(e.get("name", ""))).lower()))
        if name_words & verbs and (tk in words or tk.rstrip("s") in words or len(words & name_words) >= 1):
            continue
        if len(words & (name_words | {tk})) >= 2:
            continue
        out.append(a)
    return out


# Steps a request need not word, for a template draft a person reviews only (never for auto gold): opening what a later
# step uses, and finding / reading what a later step consumes. Anything not listed here is never "necessary".
NEEDED_OPENS = {"ooa.excel/open", "ooa.word/open", "ooa.powerpoint/open", "ooa.browser/open"}
NEEDED_READS = {"ooa.excel/get_cell", "ooa.excel/get_range", "ooa.excel/get_all_cells", "ooa.excel/get_sheet_names",
                "ooa.email/list", "ooa.email/get", "ooa.file/list", "ooa.folder/list_subfolders",
                "ooa.microsoft365/get_list_items", "ooa.csv/read", "ooa.pdf/extract_text", "ooa.pdf/extract_tables",
                "ooa.browser/extract_table", "ooa.list/get_item"}
_NOT_A_USE = ("open", "close", "save", "connect", "disconnect", "start_session", "end_session")


def _changes_data(action, args):
    """An option that makes an open / read step write something (a new file, a read mark, a label)."""
    def on(key, default="no"):
        return str(args.get(key, default)).strip().lower() not in ("", "no", "false", "0", "none")
    if action == "ooa.email/get":
        # the action's own default marks the email as read, so only an explicit "no" is safe (empty is the default)
        return str(args.get("mark_read", "yes")).strip().lower() not in ("no", "false", "0")
    return on("create") or on("output_file") or on("sensitivity_label")


def necessary_steps(flow):
    """{step number: number of the first later step that needs it} for the allow-listed steps of a flow. Numbers are
    the sheet's (1-based, depth first). An opener needs a later step of its toolkit and session before the close; a
    reader needs a later step that reads its output."""
    import ooa_reward as R
    if flow.get("subflows"):
        return {}
    steps = list(R.walk(flow.get("steps")))
    out = {}
    for i, s in enumerate(steps):
        a, args = str(s.get("action") or ""), s.get("args") or {}
        if a not in NEEDED_OPENS | NEEDED_READS or _changes_data(a, args):
            continue
        tk = a.split("/")[0]
        names = {v for v in (s.get("out") or {}).values() if isinstance(v, str)}
        for j in range(i + 1, len(steps)):
            later = steps[j]
            b, bargs = str(later.get("action") or ""), later.get("args") or {}
            if a in NEEDED_OPENS:
                if b.split("/")[0] != tk or bargs.get("session", "") != args.get("session", ""):
                    continue
                if b == f"{tk}/close":
                    break
                if b.split("/", 1)[1] not in _NOT_A_USE:
                    out[i + 1] = j + 1
                    break
            else:
                if b not in ("core/set", "core/log") and names & R.refs(bargs):
                    out[i + 1] = j + 1
                    break
                names -= set((later.get("out") or {}).values())     # overwritten before anything read it
    return out


def split_necessary(flow, unasked):
    """(still unasked, allowed steps). An action unasked_actions flagged is allowed only when EVERY step of it is
    necessary."""
    import ooa_reward as R
    needed = necessary_steps(flow)
    steps = list(R.walk(flow.get("steps")))
    left, allowed = [], []
    for a in unasked:
        nums = [n for n, s in enumerate(steps, 1) if s.get("action") == a]
        if nums and all(n in needed for n in nums):
            allowed += [{"step": n, "action": a, "needed_for": needed[n]} for n in nums]
        else:
            left.append(a)
    return left, sorted(allowed, key=lambda x: x["step"])


def _action_words(a, index):
    e = (index.by_id.get(a) if index is not None else None) or {}
    w = set(re.findall(r"[a-z]+", (a.split("/")[-1] + " " + str(e.get("name", ""))).lower()))
    return w | {x[:-1] for x in w if x.endswith("s")}


def verb_issues(text, flow, index):
    """Strict clause check on top of uncovered_clauses: an action clause whose verbs (ooa_format._verbs, verb groups
    folded) no step of the flow names ("generate a pdf" is not covered by pdf/extract_text). A request with no action
    clause at all is a question, not a task: it gets one issue too."""
    import ooa_format as F
    acts = set(must_of(flow))
    words = set()
    for a in acts:
        words |= _action_words(a, index)
    cl = [c for c in F.request_clauses(text) if F.clause_has_action(c)]
    if not cl:
        return ["no clause of the request names something to do"]
    return [c for c in cl if not (F._verbs(c) & words)]


def load_index(catalog):
    import retrieval
    return retrieval.ActionIndex(C.read_jsonl(catalog))


def configure(catalog, schema):
    import ooa_reward as R
    R.configure(str(catalog), str(schema))


def flow_problems(flow):
    import ooa_reward as R
    return R.problems(json.dumps(flow, ensure_ascii=False))


def add_only_repair(flow, cat):
    """repair.session_fix on a copy (it only adds steps). Returns (flow, notes, removed actions): removed is never
    expected; a non-empty list means the repair broke the add-only rule and the row is rejected."""
    import repair
    from collections import Counter
    f = copy.deepcopy(flow)
    notes = repair.session_fix(f, cat)
    before, after = Counter(must_of(flow)), Counter(must_of(f))
    removed = sorted((before - after).elements())
    return f, notes, removed


def ngrams(text, n=8):
    w = _norm(text).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def norm(text):
    return _norm(text)


def stable_frac(key, salt="golden"):
    """A number in [0, 1) from a hash of key: the same on every machine."""
    import hashlib
    return int(hashlib.sha1(f"{salt}:{key}".encode("utf-8")).hexdigest()[:8], 16) / 0x100000000


def default_paths():
    import os
    cat = os.environ.get("OOA_CATALOG") or str(C.REPO / "data" / "catalog" / "catalog.jsonl")
    plat = os.environ.get("OOA_PLATFORM") or str(C.REPO / "platform")
    schema = os.environ.get("OOA_SCHEMA") or str(Path(plat) / "contracts" / "flow-schema" / "flow.v1.json")
    return cat, schema
