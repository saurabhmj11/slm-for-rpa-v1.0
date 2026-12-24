"""Grounding check for SFT records: which details does a record's flow or text hold that its request never gave?

A flow constant in a detail argument (an email address, a path / folder / file name, an archive / index / item path,
a URL, a saved connection, an AD distinguished name, a team / channel / sheet / table / site / group / project name,
an id, a file type filter, a database type) that the request (and, for a step-builder part, the listed known
variables) does not name teaches the model to invent details. Such a value belongs in an input variable. The same
holds for the free text the flow sends (subjects, bodies, messages, descriptions: no made-up link, path, address,
company or AD name) and for the record's texts ("clear", "understand", "facts", the flow and step descriptions and
the "steps" lines): they may only repeat what the request says, and they must read cleanly (no "the given folder"
when the request gives none, no "2 copy/copies" template text).

Paths: a path is "said" when the request writes it (or its folder, for a file the flow writes there). A new file
name is fine only where the flow itself writes it ("derived": a csv/write, save_as, download, zip ... target inside
a folder the request names); a step that reads a file reads one the request names or one an earlier step wrote --
the same text, so a value turned into a variable must be turned into it in every step that uses it.

Also flagged: a bare `$name.field` written inside other text ("D:\\out\\$row.Name.txt"), which the runner sends
literally (only `${...}` or `$path$` is replaced inside text, plat docs 01-agents §3; runner/expressions._INTERP).

Run: python grounding_check.py FILE.jsonl ...   -> counts per file and kind, a few examples; exit 1 when any issue.
Standard library only (ooa_format for the step walk)."""
import collections, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ooa_format as F

# arguments whose literal value is a detail only the user can give
DETAIL_KEYS = {
    "to", "cc", "bcc", "attendees", "recipients", "recipient", "email", "emails", "from_address", "reply_to",
    "path", "paths", "folder", "file", "files", "target", "target_folder", "target_path", "source", "source_folder",
    "destination", "local_path", "remote_path", "remote_folder", "local_folder", "attachments", "output_path",
    "template", "template_path", "workbook", "public_key_file", "private_key_file", "key_file", "save_to",
    "archive", "index_file", "item", "to_folder", "new_path", "output", "output_folder", "dest",
    "url", "site_url", "base_url", "endpoint", "drive", "site", "site_id", "instance_url", "org_url", "account_url",
    "connection", "team_name", "channel_name", "channel", "team", "sheet", "sheet_name", "table_name", "procedure",
    "group", "groups", "assignment_group", "project", "queue", "list", "list_name", "database", "schema", "bucket",
    "container", "repo", "owner", "topic", "host", "username", "mailbox", "shared_mailbox", "plan", "plan_id",
    "warehouse", "warehouse_id", "job_id", "spreadsheet_id", "document_id", "calendar_id", "folder_id", "drive_id",
    "board", "board_id", "workspace", "space", "space_key", "report", "report_path", "integration", "eib",
    "consumer_group", "server", "domain", "ou", "manager", "assignee", "approver", "user", "login",
    "from_contains", "sender", "from", "pattern", "location", "printer",
    "target_ou_dn", "base_dn", "group_dn", "ou_dn", "dn", "user_dn", "extension", "database_type", "container_dn",
    "from_currency", "to_currency", "range", "documents",
}
DN_KEYS = {"target_ou_dn", "base_dn", "group_dn", "ou_dn", "dn", "user_dn", "ou", "container_dn"}
# free text the flow sends or stores: checked for made-up links, paths, addresses, company and AD names
TEXT_KEYS = {"subject", "body", "message", "text", "description", "short_description", "summary", "notes", "comment",
             "title", "name", "close_notes", "work_notes", "html", "content", "caption", "reply", "comments",
             "email_subject", "note", "prompt", "question", "details", "value"}
# platform constants that translate a request word, not user details
SYSTEM_VALUES = {
    "incident", "change_request", "sc_req_item", "sc_task", "problem", "sys_user", "sc_request", "task",
    "inbox", "sent items", "sent", "drafts", "archive", "me", "primary", "localhost", "root",
}
# fixed parts of a platform address, not user details (Workday custom report paths)
SYSTEM_PREFIXES = ("/ccx/service/customreport2/${wd_tenant}/", "/ccx/service/customreport2/")
# arguments read as an expression, where a bare $name.field is a reference
EXPRESSION_KEYS = {"condition", "expr", "expression", "formula", "where"}
# code / query text: not checked for details (its table and column names are the query's)
CODE_KEYS = {"sql", "soql", "jql", "query", "script", "code", "command", "xpath", "selector", "filter", "regex"}
# words a request uses for a file type
EXT_WORDS = {
    "xlsx": ("xlsx", "excel", "workbook", "spreadsheet"), "xls": ("xls", "excel", "workbook", "spreadsheet"),
    "xlsm": ("xlsm", "excel", "workbook"), "csv": ("csv",), "pdf": ("pdf",), "txt": ("txt", "text file"),
    "docx": ("docx", "word"), "doc": ("doc", "word"), "jpg": ("jpg", "jpeg", "photo", "image", "picture"),
    "jpeg": ("jpg", "jpeg", "photo", "image"), "png": ("png", "image", "screenshot"), "zip": ("zip",),
    "xml": ("xml",), "json": ("json",), "msg": ("msg",), "eml": ("eml",), "log": ("log",), "tif": ("tif", "tiff"),
}
DB_WORDS = {"sqlserver": ("sql server", "sqlserver", "mssql", "ms sql"), "postgresql": ("postgres", "postgresql"),
            "mysql": ("mysql",), "oracle": ("oracle",), "sqlite": ("sqlite",), "mariadb": ("mariadb",),
            "db2": ("db2",), "snowflake": ("snowflake",)}
# company / domain names the generators wrote; a text may name one only when the request does
ORG_WORDS = ("ourfirm", "acme", "contoso", "clientco", "ourpayrollvendor", "adsplatform", "acme-corp", "globex",
             "initech", "northwind", "fabrikam")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"https?://[^\s\"'<>)]+")
_WINPATH = re.compile(r"(?:[A-Za-z]:\\|\\\\)[^\s\"'<>|,;()]*")
_FILE = re.compile(r"(?<![\w$.{\\/-])[\w][\w.-]*?\.(?:csv|xlsx|xls|xlsm|docx|doc|pdf|txt|json|xml|zip|msg|eml|log|asc|"
                   r"pgp|gpg|png|jpg|html|py|ps1|bat|sql|tsv|dat|ini|bak|sha256)\b", re.I)
_GLOB = re.compile(r"(?<![\w$])\*\.([A-Za-z0-9]{2,5})\b")
_HASH = re.compile(r"(?<![\w&])#[a-z][\w-]+")
_IDENT = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")        # UPPER_SNAKE names (tables, procedures)
_SAVED_CONN = re.compile(r"saved connection[s]? ['\"]?([\w.-]+)", re.I)
_DN_PART = re.compile(r"\b(DC|OU|CN)=([^,()]+)", re.I)
_ORG = re.compile(r"(?<![\w$])(" + "|".join(re.escape(o) for o in ORG_WORDS) + r")(?![\w-])", re.I)
_DBNAME = re.compile(r"\b(SQL Server|PostgreSQL|Postgres|MySQL|Oracle|MariaDB)\b", re.I)
_TEMPLATE = re.compile(r"\b\w+\(s\)|\b\d+ (\w+)/(\w+)\b")
_REF = re.compile(r"\$\{[^}]*\}|\$[A-Za-z_][\w]*(?:\.[\w]+|\[[^\]]*\])*\$?")
_BARE_IN_TEXT = re.compile(r"\$(?!\{)[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_FULL_REF = re.compile(r"\$[A-Za-z_]\w*(?:\.[A-Za-z0-9_]+|\[[^\]]+\])*\$?")
_INTERP_OK = re.compile(r"\$\{[^}]*\}|\$[A-Za-z_]\w*(?:\.[A-Za-z0-9_]+|\[[^\]$]+\])*\$(?![0-9])")
_EXT = re.compile(r"\.[a-z0-9]{2,6}$", re.I)

# (action pattern, key) where a step writes the path it is given: a new file name there is the flow's own output
PRODUCERS = [
    (r"/(?:write|write_text|append|save_as|save|create_workbook|export_to_file|export|export_to_pdf)$", "path"),
    (r"/(?:copy|move|zip|encrypt|merge|rename|convert)$", "target"),
    (r"^ooa\.(?:pdf|pgp)/", "target"), (r"/download_file$", "path"), (r"/(?:download|drive_download)$", "local_path"),
    (r"/end_session$", "save_to"),
    (r"^ooa\.log/write$", "path"), (r"/export_to_pdf$", "local_path"), (r"/save_all$", "save_to"),
    (r"^ooa\.folder/create$", "path"),
]


def norm(text):
    return " ".join(str(text or "").replace("\\\\", "\\").lower().split())


def haystack(rec):
    """What the record's answer may use: the request, plus the known variables of a step-builder part."""
    parts = [rec.get("request") or ""]
    for v in rec.get("variables") or []:
        if isinstance(v, dict) and v.get("name"):
            parts.append(str(v["name"]))
    return norm(" ".join(parts))


def words_hay(hay):
    """The haystack without its links and addresses: a folder name is said only as a word or path of the request,
    not because a link happens to hold it ('rates' of https://x.org/rates/fx.zip)."""
    return _EMAIL.sub(" ", _URL.sub(" ", hay))


def _bounded(w, hay):
    return re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", hay) is not None


def _word_in(word, hay):
    """Is one name / path segment said? Whole words only (no '<3 letters are fine', no 'rate' for 'Rates')."""
    w = word.strip(" ._-'\"").lower()
    if not w:
        return True
    if w.isdigit():
        return _bounded(w, hay)                          # a year / version / count is said only as written
    for c in {w, w.replace("_", " "), w.replace("-", " "), w.replace("_", "-"), w.replace("-", "_"),
              w.replace("_", ""), w.replace(" ", "_")}:
        if c and (_bounded(c, hay) or _bounded(c + "s", hay) or _bounded(c + "es", hay)):
            return True
    stem = re.sub(r"\.[a-z0-9]{2,5}$", "", w)
    if stem != w and len(stem) >= 5 and re.search(r"[_-]", stem):   # 'date_merchant.jpg' for 'rename it
        return _bounded(stem, hay)                                    # date_merchant' (written as one name)
    return False


def path_parts(value):
    """A path / link value -> (folder part, last part) of its literal text ('' folder when it has none); the
    variables written in it (${x}, $x$) are kept as they are."""
    v = str(value).rstrip("\\/")
    m = re.match(r"^(.*[\\/])([^\\/]*)$", v)
    return (m.group(1), m.group(2)) if m else ("", v)


def _is_abs(text):
    return bool(re.match(r"^(?:[a-z]:\\|\\\\)", norm(text)))


def _folder_said(folder, hay):
    """A drive / network folder is said when the request writes it (or a path inside it); a relative folder
    ('Shared Documents/Payroll', 'Reports/Sales') when the request writes it too (a single name: as a word)."""
    f = norm(_REF.sub("", folder)).rstrip("\\/ ")
    if not f:
        return True
    if _is_abs(f):
        hay_paths = [norm(m.group(0)).rstrip(".,;:\\") for m in _WINPATH.finditer(hay)]
        return any(p == f or p.startswith(f + "\\") or p.startswith(f + " ") for p in hay_paths) or _in_text(f, hay)
    g = f.strip("/")
    cands = (f,) if f.startswith("/") else (f, g, g.replace("/", " / "), g.replace("/", " > "), g.replace("/", "\\"),
                                             g.replace("/", " "))
    for c in cands:
        if c and re.search(r"(?<![\w/\\])" + re.escape(c) + r"(?![\w])", hay):
            return True
    if "/" in g or "\\" in g or f.startswith("/"):
        return False                       # a folder path of two or more names, or a server folder: as written
    w = re.escape(g)
    return re.search(r"(?<![a-z0-9])(?:" + w + r"s? (?:folder|directory|dir)|(?:folder|directory) ['\"]?" + w +
                     r"|['\"]" + w + r"['\"])(?![a-z0-9])", words_hay(hay)) is not None


def _in_text(v, hay):
    """v inside hay; a drive / network path only as a whole path or a folder of one ('D:\\Scans\\Payslips' is not
    said by 'D:\\Scans\\payslips_all.pdf')."""
    if not _is_abs(v):
        return v in hay
    return re.search(re.escape(v) + r"(?![\w-]|\.\w)", hay) is not None


def _parts_said(text, hay):
    lit = _REF.sub(" ", text)
    parts = [p for p in re.split(r"[\\/]+|\*|\?|\s+-\s+", norm(lit)) if p.strip(" ._-:")]
    parts = [p for p in parts if p not in ("https:", "http:")]
    return all(_word_in(p, hay) for p in parts)


def judge(value, hay, producer=False):
    """'said' (the request names it), 'derived' (a new file the flow writes inside a folder the request names, or
    inside a folder held in a variable), 'folder' (the folder part is not said, the name is), else 'invented'."""
    for p in SYSTEM_PREFIXES:
        if value.startswith(p):
            value = value[len(p):]
    v = norm(value)
    if not v or _in_text(v, hay) or v in SYSTEM_VALUES:
        return "said"
    if re.fullmatch(r"[\d.,:%\s-]+", v):
        return "said"                                        # numbers / times: not checked here
    if _EMAIL.fullmatch(v):
        return "said" if v in hay else "invented"
    if v.startswith("#") and _bounded(v[1:], hay):
        return "said"
    lit = _REF.sub(" ", value)                               # literal parts around ${...} / $x
    if "$" in value and not lit.strip(" \\/._-:"):
        return "said"
    if re.fullmatch(r"\*(?:\.\*)?", v):
        return "said"                                        # every file
    if _DN_PART.search(value):
        return "said" if all(_word_in(p, words_hay(hay)) for _, p in _DN_PART.findall(value)) else "invented"
    if _URL.match(value.strip()):
        return "said" if v.rstrip("/") in hay else "invented"
    if not re.search(r"[\\/]", lit):
        parts = [p for p in re.split(r"\*|\?|\s+-\s+", norm(lit)) if p.strip(" ._-:")]
        return "said" if all(_word_in(p, words_hay(hay)) for p in parts or [v]) else "invented"
    if lit.strip().startswith("/") and not _EXT.search(lit.strip()) and "$" not in value:
        return "said" if _folder_said(value, hay) else "invented"      # a server folder: as the request writes it
    folder, last = path_parts(value)
    if _is_abs(value) and "$" not in value and "*" not in value and not _EXT.search(last):
        return "said" if _folder_said(value, hay) else "invented"      # a drive folder: as the request writes it
    folder_lit = _REF.sub("", folder).strip(" \\/:")
    folder_ok = _folder_said(folder, hay) if folder_lit else bool(folder)
    last_lit = _REF.sub("", last)
    last_ok = (not _EXT.sub("", last_lit).strip(" ._-")) or _word_in(last_lit, words_hay(hay)) or \
        bool(_EXT.search(last)) and _bounded(norm(last), hay)          # 'fx_rates.zip' of the link
    if folder_ok and last_ok:
        return "said"
    if not folder and last_ok:
        return "said"
    if folder and folder_ok and producer and _EXT.search(last_lit or last) and "*" not in last:
        return "derived"
    if folder and not folder_ok and (last_ok or producer and _EXT.search(last_lit or last)):
        return "folder"
    return "invented"


def grounded(value, hay):
    """Is a literal value said by the haystack (or a file the flow makes in a folder it names)?"""
    return judge(value, hay) in ("said", "derived")


def is_producer(action, key, step=None):
    """Does this argument name a file the step writes? An upload's remote path only when the file keeps the name
    of the local file it sends (a made-up remote name is not the flow's own)."""
    if any(key == k and re.search(a, action or "") for a, k in PRODUCERS):
        return True
    if step is not None and key == "remote_path" and re.search(r"/(?:upload|upload_file|upload_files)$", action or ""):
        local = (step.get("args") or {}).get("local_path")
        val = (step.get("args") or {}).get("remote_path")
        return isinstance(local, str) and isinstance(val, str) and not _FULL_REF.fullmatch(local.strip()) and \
            norm(path_parts(local)[1]) == norm(path_parts(val)[1])
    return False


def _values(x, key):
    if isinstance(x, dict):
        if set(x) <= {"op", "left", "right"} or "expr" in x or "literal" in x:
            return
        for k, v in x.items():
            yield from _values(v, k if k not in ("args", "fields", "source_inputs", "iterator_args", "value") or
                               not isinstance(v, dict) else key)
    elif isinstance(x, list):
        for v in x:
            yield from _values(v, key)
    elif isinstance(x, str):
        yield key, x


def all_values(step):
    """(key, value) of every string a step's arguments hold, the key being the innermost argument name."""
    for k, v in (step.get("args") or {}).items():
        yield from _values(v, k)


_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*|\[\d+\])+")
_ACTION_ID = re.compile(r"(?:core|ooa\.[a-z0-9_]+)/[a-z0-9_]+")
FILE_TOOLKITS = ("ooa.file/", "ooa.file_transfer/", "ooa.sftp/", "core/loop", "ooa.ftp/", "ooa.salesforce/",
                 "ooa.email/", "ooa.outlook_desktop/", "ooa.microsoft365/", "ooa.google/", "ooa.pdf/", "ooa.box/")
DATA_TOOLKITS = ("ooa.json/", "ooa.rest/", "ooa.xml/", "ooa.dictionary/", "core/")


def ext_said(ext, hay):
    ext = ext.lower().lstrip(".")
    if any(_bounded(w, hay) or _bounded(w + "s", hay) for w in EXT_WORDS.get(ext, (ext,))):
        return True
    return re.search(r"\." + re.escape(ext) + r"(?![a-z0-9])", hay) is not None


def exempt(action, key, value):
    """A value that is no user detail: a JSON / data path ('shipment.status'), an action id ('ooa.servicenow/query'),
    a date pattern."""
    v = value.strip()
    if _ACTION_ID.fullmatch(v):
        return True
    if key == "pattern" and not action.startswith(FILE_TOOLKITS):
        return True                                          # a date / text pattern
    if key == "path" and action.startswith(DATA_TOOLKITS) and bool(_DOTTED.fullmatch(v)):
        return True
    return key == "item" and not re.search(r"[\\/.]", v)     # an item id / name, not a path


def type_filter_issue(action, key, value, hay):
    """A file type filter ('*.pdf', extension 'jpg') the request does not ask for ('all files', 'the exports')."""
    if key == "extension":
        exts = [e for e in re.split(r"[,;\s]+", value.lower().strip(" .")) if e]
        return not all(ext_said(e, hay) for e in exts)
    if key in ("pattern", "name_pattern") and action.startswith(FILE_TOOLKITS):
        m = re.fullmatch(r"\*\.(\w+)", value.strip())
        if m:
            return not ext_said(m.group(1), hay)
    return False


def db_type_said(value, hay):
    return any(_bounded(w, hay) for w in DB_WORDS.get(value.lower(), (value.lower(),)))


DATE_PARSE_ACTIONS = {"ooa.datetime/parse"}
BROWSER_EXTRACT = {"ooa.browser/extract_table", "ooa.browser/extract_list"}
# SQL only one kind of database runs: the flow must know which database it talks to
DIALECT_SQL = re.compile(r"\b(?:GETDATE|DATEADD|DATEDIFF|DATEFROMPARTS|ISNULL|IFNULL|NVL|SYSDATE|CURDATE|DATE_SUB|"
                         r"date_trunc|now|TRUNC)\s*\(|\bTOP\s+\d+\b|::\w+|\bINTERVAL\s+'|"
                         # Oracle / ANSI dates: SQL Server has no SYSDATE, CURRENT_DATE or date arithmetic
                         r"\b(?:SYSDATE|SYSTIMESTAMP|CURRENT_DATE)\b|\bCURRENT_TIMESTAMP\s*[-+]", re.I)


def date_pattern_said(value, hay):
    """The format of the date text to read ('dd/MM/yyyy') is said only when the request writes it."""
    return norm(value) in hay


def site_said(name, hay):
    """A SharePoint site name is said when the request names the site ('the Legal site', 'Finance SharePoint',
    'sites/HR'), not because the word appears elsewhere ('Finance > Payables' in Teams, C:\\Legal\\...)."""
    n = re.escape(str(name).lower())
    return re.search(rf"(?<![\w\\/])(?:{n}(?:'s)? (?:sharepoint|site|team site)\b|sharepoint (?:site )?(?:\(|'|\")?{n}\b|"
                     rf"sites/{n}\b)", words_hay(hay)) is not None


def unused_mail_session(fl):
    """A mailbox connection (IMAP) no step uses: the flow only sends, and every send names its own SMTP server."""
    steps = [s for s, _ in F.walk(fl.get("steps") if isinstance(fl, dict) else [])]
    mail = [s for s in steps if str(s.get("action") or "").startswith("ooa.email/")]
    if not any(s.get("action") == "ooa.email/connect" for s in mail):
        return False
    if any(s.get("action") not in ("ooa.email/connect", "ooa.email/disconnect", "ooa.email/send") for s in mail):
        return False
    for s in steps:
        it = (s.get("args") or {}).get("iterator") if s.get("action") == "core/loop" else None
        if isinstance(it, str) and it.startswith("ooa.email/"):
            return False
    return all((s.get("args") or {}).get("smtp_host") for s in mail if s.get("action") == "ooa.email/send")


def dialect_sql(fl, hay):
    """[(step id, sql)] of SQL written for one kind of database while the request names no kind (the database
    type is the user's): the query is the user's too."""
    out = []
    steps = [s for s, _ in F.walk(fl.get("steps") if isinstance(fl, dict) else [])]
    types = [(s.get("args") or {}).get("database_type") for s in steps if s.get("action") == "ooa.database/connect"]
    if not types or all(isinstance(t, str) and not t.startswith("$") and db_type_said(t, hay) for t in types):
        return out
    for s in steps:
        if not str(s.get("action") or "").startswith("ooa.database/"):
            continue
        for k in SQL_ARGS & set(s.get("args") or {}):
            v = s["args"][k]
            if isinstance(v, str) and not v.strip().startswith("$") and DIALECT_SQL.search(v) and \
                    norm(v) not in hay:
                out.append((s.get("id"), v))
    return out


def flow_constants(flow):
    """[(step id, key, value)] for every detail argument literal in the flow (nested args, iterator_args, fields)."""
    out = []
    for s, _ in F.walk(flow.get("steps") if isinstance(flow, dict) else []):
        for key, val in all_values(s):
            if key in DETAIL_KEYS and val.strip() and not _FULL_REF.fullmatch(val.strip()) \
                    and not exempt(s.get("action") or "", key, val):
                out.append((s.get("id"), key, val))
    return out


def bare_refs(flow):
    """[(step id, key, value)] where a $name.field sits inside other text (sent literally by the runner)."""
    out = []
    for s, _ in F.walk(flow.get("steps") if isinstance(flow, dict) else []):
        for key, val in all_values(s):
            if key in EXPRESSION_KEYS or "$" not in val or _FULL_REF.fullmatch(val.strip()):
                continue
            rest = _INTERP_OK.sub(" ", val)
            if _BARE_IN_TEXT.search(rest):
                out.append((s.get("id"), key, val))
    return out


_EXAMPLE = re.compile(r"\b(?:e\.g\.|for example)\s*:?\s*[^;)]*?(?=[;)]|\.\s|\.?$)", re.I)


def text_details(text):
    """The detail tokens written in a text: addresses, links, paths, file names, file type globs, #channels,
    UPPER_SNAKE names, saved connection names, AD name parts, company names, database names. An example ("e.g.
    ourfirm.zendesk.com", "for example D:\\AP\\Invoices") is not a detail of the flow."""
    t = _EXAMPLE.sub(" ", _REF.sub(" ", str(text or "")))
    found = []
    for rx in (_EMAIL, _URL, _WINPATH):
        for m in rx.finditer(t):
            found.append(m.group(0).rstrip(".,;:"))
    t2 = _WINPATH.sub(" ", _URL.sub(" ", _EMAIL.sub(" ", t)))
    for rx in (_FILE, _HASH, _IDENT):
        found += [m.group(0).strip() for m in rx.finditer(t2)]
    found += ["*." + m.group(1) for m in _GLOB.finditer(t2)]
    found += [m.group(1) for m in _SAVED_CONN.finditer(t)]
    found += [m.group(0) for m in _DN_PART.finditer(t2)]
    found += [m.group(1) for m in _ORG.finditer(t2)]
    found += ["db:" + m.group(1) for m in _DBNAME.finditer(t2)]
    return [f for f in found if f]


def detail_said(tok, hay, made=()):
    """Is a detail token of a text said by the request (or a file the flow writes)?"""
    n = norm(tok)
    if n in made or norm(path_parts(tok)[1]) in made:
        return True
    if tok.startswith("db:"):
        return _bounded(tok[3:].lower(), hay)
    if tok.startswith("*."):
        return ext_said(tok[2:], hay)
    m = _DN_PART.fullmatch(tok)
    if m:
        return _word_in(m.group(2), words_hay(hay))
    if tok.lower() in ORG_WORDS:
        return _bounded(tok.lower(), words_hay(hay))
    if _URL.match(tok):
        return n.rstrip("/.") in hay
    return grounded(tok, hay)


REQUEST_TEXTS = ("clear", "understand", "flow.description")
_SITE_IN_TEXT = re.compile(r"\b([\w-]+) SharePoint site\b|/sites/([\w-]+)")


def record_texts(rec):
    """(where, text) for the texts a record trains on besides the flow's arguments."""
    out = []
    for k in ("clear", "understand"):
        if rec.get(k):
            out.append((k, rec[k]))
    for i, line in enumerate(rec.get("steps") or []):
        out.append(("steps", str(line).split(" -> ")[0]))
    fl = rec.get("flow")
    if isinstance(fl, dict):
        out.append(("flow.description", fl.get("description") or ""))
        for s, _ in F.walk(fl.get("steps")):
            out.append(("step.description", s.get("description") or ""))
        for v in fl.get("variables") or []:
            if isinstance(v, dict) and v.get("description"):
                out.append(("variable.description", v["description"]))
    return out


def site_aliases(value):
    """How a text names a SharePoint site value 'host:/sites/HR': 'the HR SharePoint site', 'the HR site', ..."""
    m = re.search(r"/sites/([\w-]+)", str(value))
    if not m:
        return []
    n = re.escape(m.group(1))
    return [re.compile(rf"\b{n} SharePoint site\b"), re.compile(rf"\bSharePoint site {n}\b"),
            re.compile(rf"\bthe {n} site\b"), re.compile(rf"\bSharePoint \({n}\)")]


_GIVEN = re.compile(r"\bthe given (?:folder|file|path|site|team|channel)\b", re.I)
_AWKWARD = re.compile(r"\bthe the\b|\(for example the or\b|\bor the\)|\bon the sheet[,.]|\bsave it as the file\b|\bas the file\b|"
                      r"\bto the file\b to\b|\bfolder in the folder\b|\bin the folder in\b|\binto the folder folder\b|"
                      r"\bon the sheet\b(?! (?-i:[A-Z]))|\b(?:read|open) the sheet of\b|\b(?:index|file|workbook|folder|document|report|template|script) the [\w ]{0,20}(?:file|folder|workbook|document|report|script|PDF)\b|\bthe file file\b|\bthe folder folder\b|\(\s*\)|\s[,.](?=\s|$)|"
                      r"\b(?:each|every) (?:new )?(?:scanned )?PDFs\b", re.I)


def text_style_issues(text, hay):
    """Wording a rewrite or a template left behind: 'the given folder' when the request gives none, '2 copy/copies',
    doubled words."""
    out = []
    if _GIVEN.search(text) and not _WINPATH.search(hay) and "given" not in hay:
        out.append(_GIVEN.search(text).group(0))
    for m in _TEMPLATE.finditer(text):
        a, b = (m.group(1) or "").lower(), (m.group(2) or "").lower()
        if a and b not in (a + "s", a + "es", a[:-1] + "ies"):
            continue                                          # '2 Reports/Sales' is a path, not a template
        out.append(m.group(0))
    m = _AWKWARD.search(text)
    if m:
        out.append(m.group(0))
    return out


def flow_issues(fl, hay):
    """[(kind, step id, key, value)] of a flow's arguments, the step order kept: a path a step reads is said, or
    written by an earlier step (the same text)."""
    issues, invented, made, written = [], [], set(), set()
    for s, _ in F.walk(fl.get("steps")):
        action = s.get("action") or ""
        for key, val in all_values(s):
            v = val.strip()
            if not v or _FULL_REF.fullmatch(v):
                continue
            if key == "pattern" and action in DATE_PARSE_ACTIONS:
                if not date_pattern_said(v, hay):
                    issues.append(("date_pattern", s.get("id"), key, val))
                continue
            if key in DETAIL_KEYS and not exempt(action, key, val):
                if key == "extension" or key == "pattern" and v.startswith("*."):
                    if type_filter_issue(action, key, val, hay):
                        issues.append(("type_filter", s.get("id"), key, val))
                    continue
                if key == "database_type":
                    if not db_type_said(v, hay):
                        issues.append(("flow_constant", s.get("id"), key, val))
                    continue
                if key in ("from_currency", "to_currency"):
                    if not _bounded(v.lower(), words_hay(hay)):
                        issues.append(("flow_constant", s.get("id"), key, val))
                    continue
                if key == "range":
                    if "!" in v and not _word_in(v.split("!")[0].strip("'"), words_hay(hay)):
                        issues.append(("flow_constant", s.get("id"), key, val))
                    continue
                if key == "location":
                    if not re.search(r"\b(?:location|room|venue|online|at)\b", hay) or not _word_in(v, hay):
                        issues.append(("flow_constant", s.get("id"), key, val))
                    continue
                prod = is_producer(action, key, s)
                if norm(v) in written:
                    j = "said"
                else:
                    j = judge(val, hay, producer=prod)
                if j in ("said", "derived"):
                    made.add(norm(path_parts(v)[1]))
                    made.add(norm(v))
                    if prod:
                        written.add(norm(v))
                else:
                    issues.append(("flow_constant", s.get("id"), key, val))
                    invented.append(val)
            elif _DN_PART.search(v) and key not in DETAIL_KEYS:
                if not all(_word_in(p, words_hay(hay)) for _, p in _DN_PART.findall(v)):
                    issues.append(("ad_name", s.get("id"), key, val))
                    invented.append(val)
            elif key in TEXT_KEYS or key not in CODE_KEYS | EXPRESSION_KEYS and re.search(r"[\\@]|https?:", v):
                for tok in text_details(val):
                    if tok.startswith("#") or _IDENT.fullmatch(tok):
                        continue                              # ticket tags / codes inside a message
                    if not detail_said(tok, hay, made | written):
                        issues.append(("flow_text", s.get("id"), key, tok))
        if action.startswith(("ooa.json/", "ooa.rest/")):
            for key, val in all_values(s):
                if key == "path" and _DOTTED.fullmatch(val.strip()):
                    last = [x for x in re.split(r"[.\[\]]", val) if x and not x.isdigit()][-1]
                    if not _word_in(last, words_hay(hay)):
                        issues.append(("data_path", s.get("id"), key, val))    # a guessed field of the reply
        for k in custom_fields(s):
            if not _word_in(re.sub(r"__c$", "", k), words_hay(hay)):
                issues.append(("flow_constant", s.get("id"), "field", k))
        if action in BROWSER_EXTRACT:
            a = s.get("args") or {}
            sels = [a.get("selector")] + (list(a["fields"].values()) if isinstance(a.get("fields"), dict) else [])
            for v in sels:
                if isinstance(v, str) and v.strip() and not v.strip().startswith("$") and norm(v) not in hay:
                    issues.append(("guessed_selector", s.get("id"), "selector", v))
    if unused_mail_session(fl):
        issues.append(("unused_session", "", "ooa.email/connect", ""))
    for sid, v in dialect_sql(fl, hay):
        issues.append(("dialect_sql", sid, "sql", v))
    return issues, invented, made | written


def custom_fields(step):
    """Salesforce custom field names (Name__c) a step writes or reads: a field the request does not name is made
    up."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if isinstance(k, str) and k.endswith("__c"):
                    out.append(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            out.extend(re.findall(r"\b[A-Za-z]\w*__c\b", x))
    walk(step.get("args") or {})
    return out


def check_record(rec):
    """[(kind, where, key, value)] grounding issues of one record (empty when every detail is the user's)."""
    hay = haystack(rec)
    issues = []
    fl = rec.get("flow")
    made, invented = set(), []                 # file names the flow makes; values the request does not give
    if isinstance(fl, dict):
        fi, invented, made = flow_issues(fl, hay)
        issues += fi
        for sid, k, v in bare_refs(fl):
            issues.append(("bare_ref_in_text", sid, k, v))
    for where, text in record_texts(rec):
        for tok in text_details(text):
            # the rewrite of the request (clear, understand, the flow's description) names only the user's
            # files; a file the flow writes is named by its steps
            if not detail_said(tok, hay, () if where in REQUEST_TEXTS else made):
                issues.append(("text_detail", where, "", tok))
        for v in invented:                       # a made-up flow value repeated in the text
            m = re.search(r"/sites/([\w-]+)", v)
            said_site = bool(m) and site_said(m.group(1), hay)             # 'SharePoint (Legal)': name said
            pats = ([] if said_site else site_aliases(v)) + ([re.compile(r"(?<![\w@.-])" + re.escape(v) + r"(?![\w@-])")]
                                      if len(v) >= 3 else [])
            if any(p.search(text) for p in pats) and v not in text_details(text):
                issues.append(("text_detail", where, "", v))
        for bad in text_style_issues(text, hay):
            issues.append(("text_style", where, "", bad))
        for m in _SITE_IN_TEXT.finditer(text):
            name = m.group(1) or m.group(2)
            if name.lower() not in ("the", "a", "our", "name", "sharepoint") and not site_said(name, hay):
                issues.append(("text_detail", where, "", m.group(0)))   # a SharePoint site the request never names
    if rec.get("variables") is not None and rec.get("understand") and \
            norm(rec["understand"]) != norm(rec.get("request")):
        issues.append(("text_changed", "understand", "", rec["understand"]))   # a part's understand is its request
    for bad in text_style_issues(str(rec.get("request") or ""), hay):
        if _TEMPLATE.search(bad):
            issues.append(("text_style", "request", "", bad))
    for pair in rec.get("facts") or []:
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] != "schedule" and pair[0] != "filter":
            if not grounded(str(pair[1]), hay) and not detail_said(str(pair[1]), hay, made):
                issues.append(("fact", "facts", pair[0], str(pair[1])))
    for k in ("question",):
        if rec.get(k):
            for tok in text_details(rec[k]):
                if not detail_said(tok, hay):
                    issues.append(("text_detail", k, "", tok))
    if rec.get("kind") == "clarify" and not rec.get("missing"):
        issues.append(("clarify_without_missing", "missing", "", ""))
    issues += word_issues(rec)
    return issues


# ---------------------------------------------------------------- made-up facts in the words of a record
# numbers the request gives in words (also Hinglish), and the unit changes a flow makes of them
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
                "fifty": 50, "sixty": 60, "ninety": 90, "hundred": 100, "a day": 1, "an hour": 1, "a week": 1,
                "a month": 1, "a year": 1, "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "das": 10,
                "single": 1, "fortnight": 14, "half an hour": 30, "quarter": 15, "daily": 1, "hourly": 1,
                "weekly": 1, "monthly": 1, "every day": 1, "every hour": 1, "every minute": 1}
_NUM_TOKEN = re.compile(r"(?<![\w.$/\\-])\d+(?:,\d{3})*(?:\.\d+)?(?![\w/\\])")
ALWAYS_NUMBERS = {"0", "1", "365", "200", "201", "204"}      # counters, "Microsoft 365", HTTP success codes
# time words a text may use only when the request does (Hinglish words in brackets)
TIME_WORDS = {
    "today": ("today", "aaj", "tonight"), "tomorrow": ("tomorrow", "kal"), "yesterday": ("yesterday", "kal", "next morning"),
    "tonight": ("tonight", "aaj raat"), "week": ("week", "hafte", "hafta", "weekly"),
    "month": ("month", "mahine", "mahina", "monthly", "month-end", "month end"),
    "morning": ("morning", "subah"), "evening": ("evening", "shaam"), "night": ("night", "raat"),
    "daily": ("daily", "every day", "each day", "roz", "rozana", "har din", "everyday"),
    "weekly": ("weekly", "every week", "each week", "har hafte", "every monday", "every tuesday",
               "every wednesday", "every thursday", "every friday", "each monday", "each friday", "har friday",
               "har monday"),
    "monthly": ("monthly", "every month", "each month", "har mahine"), "hourly": ("hourly", "every hour", "har ghante"),
    **{d: (d,) for d in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")},
}
_TIME_OK = re.compile(r"today's date|date today|the time now|time now|today's run", re.I)
# teams / departments a text may name only when the request (or an address in it) does
DEPT_UPPER = ("HR", "IT", "Ops", "OPS")
DEPT_LOWER = ("finance", "sales", "legal", "payroll", "marketing", "procurement", "support", "ops", "treasury",
              "staff")
# what a loop goes through: a text may call the items only what the request calls them ('claims' for mobile bills)
ITEM_NOUNS = ("claim", "lead", "hire", "candidate", "contract", "deal", "refund", "bill")
_ITEM_SYNONYMS = {"hire": ("joiner", "starter", "new hire", "hires"), "employee": ("staff", "people", "person"),
                  "customer": ("client",), "vendor": ("supplier",), "supplier": ("vendor",), "deal": ("opportunit",),
                  "case": ("cases",), "order": ("po", "purchase"), "payment": ("paid", "pay", "receipt"),
                  "claim": ("expense", "reimburse")}
# file type words in a question or its understand: only what the request says
TYPE_WORDS = {"pdf": ("pdf",), "csv": ("csv",), "excel": ("excel", "xlsx", "xls", "workbook", "spreadsheet", "sheet"),
              "word": ("word", "docx")}
# arguments that hold a number or a level only the user can give (a made-up one changes what the flow does)
NUMBER_ARGS = {"copies", "max_results", "max_messages", "sentences", "max_seconds", "limit", "top", "max_items"}
LEVEL_FIELDS = {"urgency", "impact", "priority"}
_LEVEL_SAID = re.compile(r"urgen|priorit|impact|\bp[1-5]\b|critical|severity|\bhigh\b|\blow\b|\bmedium\b|jaldi", re.I)
NAME_KEYS = {"sheet", "sheet_name", "team_name", "team", "channel_name"}
_SQL_TEXT = re.compile(r"\bSELECT\b[^()]*?\bFROM\b", re.I)
_JQL_PROJECT = re.compile(r"\bproject\s*(?:=|in)\s*\(?\"?([A-Z][A-Z0-9_]+)", re.I)
_REQUEST_TEMPLATE = re.compile(r"\b1 (printouts|copies|prints|files|rows|emails|tickets|times)\b", re.I)
# claims a sent text makes that only the user can make
PROMISES = (re.compile(r"\bwithin \d+ (?:hours?|days?|minutes?)\b", re.I),
            re.compile(r"\bdid not (?:answer|reply|respond) for\b", re.I),
            re.compile(r"\bOur records show\b", re.I))


# facts a text (a ticket, a message, the rewrite) may state only when the request does: (pattern, said by)
FACT_PHRASES = [(re.compile(p, re.I), re.compile(g, re.I)) for p, g in (
    (r"\blaptops?\b", r"laptop"),
    (r"\bbackups?\b", r"backup|\.bak\b"),
    (r"\busual place\b", r"usual place"),
    (r"\bshared separately\b", r"separately"),
    (r"\brenew(?:al|als|ed|ing)?\b", r"renew"),
    (r"\bshortlist(?:ed)?\b", r"shortlist"),
    (r"\b(?:we )?always use\b", r"alw\w* use"),
    (r"\bclose code\b(?![^?]*\?)", r"close code|close_code|close notes"),     # asking for one is fine
    (r"\ba task was created\b", r"\btasks?\b"),
    (r"\bpolicy\b", r"polic"),
    (r"\bsupplier invoices?\b", r"supplier"),
    (r"\bof Inbox\b", r"inbox"),
    (r"\bopen shipments?\b", r"open[ _]shipment"),
    (r"\bshipment is delayed\b", r"^(?![\s\S]*exception)"),
    (r"\bprices?\b", r"pr+ice|cost|^(?![\s\S]*\brate\b)[\s\S]*pricing"),
    (r"(?-i:\bERP\b)", r"\berp\b"),
    (r"\bthe count and (?:the )?hash\b", r"\bcount\b"),
    (r"\blogistics mailbox\b", r"logistic"),
    (r"\bbank statements?\b", r"bank"),
    (r"(?<![\w@.-])partner(?![\w@-])", r"partner"),
    (r"\bsalespe(?:rson|ople)\b", r"\bsales\b(?![\\/])|salespe"),
    (r"\bwhose Achieved\b", r"achiev"),
    (r"\blet's talk\b", r"\btalk\b"),
    (r"\bapprove or reject\b", r"approv|reject"),
    (r"\btheir own group\b", r"\bown group|\bdept\b|department|\bteam group|their (?:own |dept |team )?groups?\b"),
)]
# a schedule fact is said only by a schedule of the same kind in the request (not by a file 'daily_receipts.csv',
# a folder C:\Backups\Daily or a meeting 'Weekly Sales Review')
SCHEDULE_UNITS = (
    ("friday", r"friday|shukravar"), ("monday", r"monday|somvar"), ("morning", r"morning|subah"),
    ("evening", r"evening|shaam"), ("hour", r"every hour|hourly|har ghant"),
    ("month", r"monthly|every month|each month|month[- ]end|har mahin"),
    ("week", r"(?-i:\b[Ww]eekly\b(?! [A-Z]))|every week|each week|once a week|har haft"),
    ("da", r"\bdaily\b|every ?day|each day|har din|\broz\b"),
)


def schedule_said(value, request):
    """Does the request give the schedule of a 'schedule' fact (Every Friday, Daily at 8, Weekly)?"""
    req = _FILE.sub(" ", _WINPATH.sub(" ", _URL.sub(" ", str(request or ""))))
    req = re.sub(r"'[^']*'|\"[^\"]*\"", " ", req)
    req = re.sub(r"[\w.-]*(?:/[\w.-]+)+", " ", req)          # a OneDrive / server folder 'Reports/Weekly'

    v = str(value or "").lower()
    units = [(u, g) for u, g in SCHEDULE_UNITS if u in v]
    if not units:
        return True
    return all(re.search(g, req, re.I) for u, g in units[:1])


# a step the request does not ask for, a value only the user knows, an ask the flow drops (round 6)
_NEW_FILES_ASK = re.compile(r"\b(?:every time|whenever) (?:a )?new [\w*. ]{0,12}files? (?:comes?|arrives?|lands?)|"
                            r"\bnew files (?:come|arrive|land)", re.I)
_WHO_FILTER = re.compile(r"\b(?:all|every|each) (?:the |of the )?\w+ who (?:still |already )?(?:have|has|are|is)\b", re.I)
_PAREN_PATH = re.compile(r" \(((?:[A-Za-z]:\\|\\\\)[^()\s]+)\)")
_APP_SAID = {"ooa.microsoft365/teams_message": r"\bteams\b|microsoft|\bm365\b|office 365"}


def _said_col(col, hay_full):
    if _bounded(str(col).lower(), hay_full):
        return True
    words = re.sub(r"(?<=[a-z])(?=[A-Z])|_", " ", str(col)).lower().split()
    return bool(words) and all(_fuzzy_said(w, hay_full) or _fuzzy_said(w.rstrip("s"), hay_full) for w in words)


def table_columns(fl):
    """{table variable: (create step, [add_row value dicts])} of the tables a flow builds row by row."""
    out = {}
    for s, _ in F.walk(fl.get("steps")):
        if (s.get("action") or "").endswith("datatable/create_table") and isinstance((s.get("out") or {}).get("table"), str):
            out.setdefault(s["out"]["table"], [None, []])[0] = s
    for s, _ in F.walk(fl.get("steps")):
        a = s.get("args") or {}
        if (s.get("action") or "").endswith("datatable/add_row") and isinstance(a.get("values"), dict):
            t = re.sub(r"^\$\{?|\}$", "", str(a.get("table") or ""))
            out.setdefault(t, [None, []])[1].append(a["values"])
    return out


def made_up_columns(fl, hay_full, part=False):
    """Columns of a table the flow builds that the request never names and that only copy a row field of the same
    name ('Payer': '$r.Payer' for "reference and amount"), or that no row ever fills: [(table, column)]."""
    out = []
    for t, (ct, rows) in table_columns(fl).items():
        cols = [c for c in ((ct or {}).get("args") or {}).get("columns") or [] if isinstance(c, str)]
        keys = set()
        for vals in rows:
            for k, v in vals.items():
                keys.add(k)
                if isinstance(v, str) and re.fullmatch(r"\$\{?\w+\." + re.escape(k) + r"\}?", v.strip()) and \
                        not _said_col(k, hay_full):
                    out.append((t, k))
        for c in cols:
            if (rows or part) and c not in keys and not _said_col(c, hay_full) and (t, c) not in out:
                out.append((t, c))
    return out


def sql_result_columns(fl):
    """Columns later steps read from the result of a query that is an input ($sql_...) but that the input's
    description does not list: [(step id, variable, column)]."""
    desc = {v.get("name"): str(v.get("description") or "") for v in fl.get("variables") or [] if isinstance(v, dict)}
    tables = {}
    for s, _ in F.walk(fl.get("steps")):
        a, o = s.get("args") or {}, s.get("out") or {}
        if (s.get("action") or "").startswith(SQL_TOOLKITS):
            for k in SQL_ARGS & set(a):
                m = re.fullmatch(r"\$\{?(\w+)\}?", str(a[k]).strip())
                if m and m.group(1) in desc:
                    for ov in o.values():
                        if isinstance(ov, str):
                            tables[ov] = m.group(1)
    out = []
    for s, _ in F.walk(fl.get("steps")):
        a = s.get("args") or {}
        t = re.sub(r"^\$\{?|\}$", "", str(a.get("table") or ""))
        if t in tables and isinstance(a.get("column"), str) and not a["column"].startswith("$"):
            col, var = a["column"], tables[t]
            if not re.search(r"(?<![\w])" + re.escape(col) + r"(?![\w])", desc[var]):
                out.append((s.get("id"), var, col))
    return out


def round6_issues(rec, req, known, hay_full, fl):
    out = []
    for f in rec.get("facts") or []:
        if isinstance(f, (list, tuple)) and len(f) == 2 and f[0] == "schedule" and not schedule_said(f[1], req):
            out.append(("made_up_schedule", "facts", "schedule", str(f[1])))
    if fl:
        for t, c in made_up_columns(fl, hay_full, rec.get("variables") is not None):
            out.append(("made_up_column", t, "columns", c))
        for sid, var, col in sql_result_columns(fl):
            out.append(("sql_column_unlisted", sid, var, col))
        has_filter = False
        for s, _ in F.walk(fl.get("steps")):
            action, a, sid = s.get("action") or "", s.get("args") or {}, s.get("id")
            desc = str(s.get("description") or "")
            if action == "core/if" or "filter" in action or "where" in json.dumps(a).lower():
                has_filter = True
            if action == "ooa.outlook_desktop/move_all" and a.get("folder") == "Inbox" and \
                    not re.search(r"inbox", req.replace(str(a.get("to_folder") or "\0"), " "), re.I):
                out.append(("made_up_value", sid, "folder", "Inbox"))     # the action's own default, not said
            fields = a.get("fields") if isinstance(a.get("fields"), dict) else {}
            cc = fields.get("close_code")
            if isinstance(cc, str) and not cc.startswith("$") and not re.search(r"close code|close_code", req, re.I):
                out.append(("made_up_value", sid, "close_code", cc))
            if action.endswith("word/replace_text") and isinstance(a.get("find"), str) and \
                    not a["find"].startswith("$") and a["find"] not in req:
                out.append(("made_up_value", sid, "find", a["find"]))      # a placeholder only the template knows
            if action in _APP_SAID and not re.search(_APP_SAID[action], req + " " + known, re.I) and \
                    rec.get("variables") is None:
                out.append(("made_up_app", sid, "action", action))
            if action == "ooa.pdf/merge" and isinstance(a.get("folder"), str) and isinstance(a.get("target"), str):
                tgt = a["target"]
                if path_parts(tgt)[0].rstrip("\\").lower() == a["folder"].rstrip("\\").lower() and \
                        norm(tgt) not in norm(req):
                    out.append(("made_up_path", sid, "target", tgt))   # the merged file inside the merged folder
            if re.search(r"\btheir own group\b", desc) and isinstance(a.get("group"), str) and \
                    not a["group"].startswith("$row.") and not a["group"].startswith("$r."):
                out.append(("made_up_step", sid, "group", a["group"]))    # one fixed group for 'their own group'
        if _WHO_FILTER.search(req) and not has_filter and not re.search(r"\bare listed\b|\beach gets\b", req):
            out.append(("dropped_ask", "flow", "", _WHO_FILTER.search(req).group(0)))
    if _NEW_FILES_ASK.search(req) and isinstance(rec.get("clear"), str) and \
            not re.search(r"\bnew\b", rec["clear"], re.I):
        out.append(("dropped_ask", "clear", "", _NEW_FILES_ASK.search(req).group(0)))
    for where in ("clear", "understand"):
        t = rec.get(where)
        if isinstance(t, str) and not (where == "understand" and rec.get("variables") is not None):
            for m in _PAREN_PATH.finditer(t):
                if norm(m.group(1)) not in norm(req):
                    out.append(("text_detail", where, "", m.group(1)))   # a file the flow makes, named as the user's
    if isinstance(fl, dict) and isinstance(fl.get("description"), str):
        for m in _PAREN_PATH.finditer(fl["description"]):
            if norm(m.group(1)) not in norm(req):
                out.append(("text_detail", "flow.description", "", m.group(1)))
    if rec.get("kind") == "clarify" and isinstance(rec.get("understand"), str):
        u = rec["understand"]
        for m in re.finditer(r"\bthe (\w+) thing\b", u):
            if not re.search(r"\b" + re.escape(m.group(1)) + r" th+ing", req, re.I):
                out.append(("text_changed", "understand", "", m.group(0)))
        m = re.search(r"\bevery (?:evening|morning|day|week|month|friday|monday)\b|\bdaily\b",
                      _FILE.sub(" ", _WINPATH.sub(" ", _URL.sub(" ", req))), re.I)
        same = {"daily": ("daily", "every day"), "every day": ("daily", "every day")}
        if m and not any(x in u.lower() for x in same.get(m.group(0).lower(), (m.group(0).lower(),))):
            out.append(("dropped_ask", "understand", "", m.group(0)))
    return out
# the free text a step sends (a ticket, a message, an email)
SENT_KEYS = {"subject", "body", "message", "text", "description", "short_description", "summary", "notes",
             "comment", "title", "close_notes", "work_notes"}
GENERIC_WORDS = {"please", "your", "have", "from", "with", "were", "been", "will", "their", "there", "this", "that",
                 "they", "them", "here", "what", "when", "which", "does", "could", "would", "should", "into", "over",
                 "about", "after", "before", "than", "then", "also", "only", "just", "none", "some", "each", "every",
                 "thanks", "thank", "dear", "hello", "send"}
_SENTENCE_SPLIT = re.compile(r"((?<=[.!?])\s+|:\s+|;\s+)")


def unsaid_sentences(text, hay_full):
    """The sentences of a sent text that name something the request (and the known variables) never gives and
    carry no value of the flow: 'Backup missing' for "Open a Zendesk ticket."."""
    out = []
    for sen in _SENTENCE_SPLIT.split(str(text or ""))[::2]:
        if not sen.strip() or _REF.search(sen):
            continue
        words = re.findall(r"[a-z]{4,}", _strip_for_words(sen).lower())
        if any(w not in GENERIC_WORDS and not _fuzzy_said(w, hay_full) and not _fuzzy_said(w.rstrip("s"), hay_full)
               for w in words):
            out.append(sen)
    return out


def sent_texts(step):
    """[(holder dict, key, text)] of the free texts a step sends, also inside its record fields."""
    a = step.get("args") if isinstance(step.get("args"), dict) else {}
    out = [(a, k, v) for k, v in a.items() if k in SENT_KEYS and isinstance(v, str)]
    if isinstance(a.get("fields"), dict):
        out += [(a["fields"], k, v) for k, v in a["fields"].items() if k in SENT_KEYS and isinstance(v, str)]
    return out


def slack_html(fl, request):
    """[(step id, var)] of an HTML table (ooa.datatable/to_html) that only a Slack message sends: Slack shows the
    tags as text, so unless the request asks for HTML the table goes as CSV text."""
    if re.search(r"html", str(request or ""), re.I) or not isinstance(fl, dict):
        return []
    steps = [s for s, _ in F.walk(fl.get("steps"))]
    out = []
    for s in steps:
        h = (s.get("out") or {}).get("html") if s.get("action") == "ooa.datatable/to_html" else None
        if not h:
            continue
        users = [x for x in steps if x is not s and re.search(r"\$\{?" + re.escape(h) + r"\b", json.dumps(x.get("args")))]
        if users and all(x.get("action") == "ooa.slack/post_message" for x in users):
            out.append((s.get("id"), h))
    return out


def part_attachments(rec):
    """[(step id, value)] of files a step-builder part attaches though its request asks for no file: the part's own
    input, not a known variable."""
    if rec.get("variables") is None or not isinstance(rec.get("flow"), dict):
        return []
    req = str(rec.get("request") or "")
    if re.search(r"attach|\bfiles?\b|workbook|\bcsv\b|\bpdf|excel|\blist\b|report|document|\.\w{3,4}\b", req, re.I):
        return []
    known = {str(v.get("name")) for v in rec.get("variables") or [] if isinstance(v, dict)}
    out = []
    for s, _ in F.walk(rec["flow"].get("steps")):
        att = (s.get("args") or {}).get("attachments")
        for v in att if isinstance(att, list) else [att] if isinstance(att, str) else []:
            m = re.match(r"\$\{?(\w+)", str(v))
            if m and m.group(1) not in known:
                out.append((s.get("id"), v))
    return out


def request_numbers(text):
    """The numbers a request gives (digits or words) and the same amounts in the units a flow uses."""
    t = str(text or "").lower()
    base = set()
    for m in re.finditer(r"\d+(?:,\d{3})*(?:\.\d+)?", t):
        base.add(m.group(0).replace(",", ""))
    for w, n in NUMBER_WORDS.items():
        if re.search(r"(?<![a-z])" + w + r"(?![a-z])", t):
            base.add(str(n))
    out = set(base)
    for x in base:
        if re.fullmatch(r"\d+", x):
            v = int(x)
            out |= {str(v * k) for k in (60, 24, 7, 1000, 30, 3600, 1440, 100)}
            out |= {str(v // k) for k in (60, 1000, 24) if v % k == 0}
        else:
            out.add(x.rstrip("0").rstrip("."))
    return out


def _strip_for_words(text):
    """A text without the parts the other checks own: references, addresses, links, paths, file names, dates,
    ids and identifiers."""
    t = _REF.sub(" ", str(text or ""))
    t = _EMAIL.sub(" ", _URL.sub(" ", t))
    t = _WINPATH.sub(" ", t)
    t = _FILE.sub(" ", t)
    t = re.sub(r"\b\d{4}-\d{2}-\d{2}(?:[T ][\d:]+)?\b|\b\d{1,2}:\d{2}\b", " ", t)
    t = re.sub(r"\b[A-Z]{2,}[-_ ]?\d+\b|\b\w+_\w+\b|\b\w+-\d+\b|\b\d+-\w+\b", " ", t)
    return t


def word_texts(rec):
    """(where, text) of the record's own texts and of the free text its flow sends (subjects, bodies, prompts)."""
    out = [(w, t) for w, t in record_texts(rec)
           if not (w == "understand" and rec.get("variables") is not None)]
    if rec.get("question"):
        out.append(("question", _EXAMPLE.sub(" ", rec["question"])))
    fl = rec.get("flow")
    if isinstance(fl, dict):
        for s, _ in F.walk(fl.get("steps")):
            for k, v in all_values(s):
                if k in TEXT_KEYS and k not in ("name", "value"):
                    out.append(("arg." + k, v))
    return out


def _fuzzy_said(word, hay_full):
    """A word is said, also misspelt ('invices', 'custoemr') or in the plural."""
    if _said_word(word, hay_full) or _said_word(word + "s", hay_full):
        return True
    for h in set(re.findall(r"[a-z]{4,}", hay_full)):
        if abs(len(h) - len(word)) <= 2 and h[0] == word[0] and _edits(h.rstrip("s"), word) <= 2:
            return True
    return False


def _edits(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _said_word(word, hay_full):
    return re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", hay_full) is not None


_NAME_LEAD = {"the", "a", "an", "on", "in", "of", "from", "to", "into", "our", "my", "this", "that", "your", "its",
              "their", "new", "same", "which", "and", "or", "se", "me", "ki", "ka", "ke", "wali", "wala"}


def name_said(value, request):
    """A sheet / team / channel name is said when the request writes it as a name: in its own case, next to the
    word sheet / tab / team / channel, or in quotes ('Export' is not said by 'the ticket export'). A word that is
    only part of the spreadsheet's own name ('Responses' in 'the NPS responses Google Sheet') names no tab."""
    v = value.strip()
    if not v or v.lower() in SYSTEM_VALUES:
        return True
    req = str(request or "")
    low = req.lower()
    if len(low) != len(req):
        low = "".join(c.lower() if len(c.lower()) == 1 else c for c in req)
    e = re.escape(v.lower())
    for m in re.finditer(r"(?<![\w])" + e + r"(s?)(?![\w])", low):
        before, after = low[:m.start()], low[m.end():]
        prev = re.search(r"(\w+)\s+$", before)
        exact = not m.group(1) and req[m.start():m.end()] == v
        if re.match(r"\s+(?:google\s+)?(?:sheet|spreadsheet|workbook)\b", after) and prev and \
                prev.group(1) not in _NAME_LEAD and (not exact or req[prev.start(1)].isupper()):
            continue                                       # part of the spreadsheet's name, not a tab
        if exact:
            return True
        if re.match(r" (?:sheet|tab|team|channel|worksheet)(?![a-z0-9])", after) or \
                re.search(r"(?:sheet|tab|team|channel) ['\"]?$", before) or \
                re.search(r"['\"]$", before) and after[:1] in ("'", '"') or \
                re.search(r"> ?$", before) or re.match(r" ?>", after):
            return True
    return False


SQL_ARGS = {"sql", "query"}
SQL_TOOLKITS = ("ooa.database/", "ooa.snowflake/", "ooa.databricks/", "ooa.bigquery/")   # tables only the user knows


SQL_WORDS = {
    "select", "from", "where", "and", "or", "not", "null", "is", "in", "as", "on", "join", "left", "right", "inner",
    "outer", "full", "cross", "update", "set", "insert", "into", "values", "delete", "order", "by", "group", "having",
    "limit", "top", "distinct", "count", "sum", "avg", "min", "max", "like", "between", "case", "when", "then", "else",
    "end", "asc", "desc", "exec", "execute", "true", "false", "with", "union", "all", "exists", "offset", "fetch",
    "rows", "only", "first", "next", "dbo", "public", "lower", "upper", "coalesce", "cast", "convert", "round",
    "abs", "len", "length", "trim", "date", "day", "days", "month", "year", "interval", "current_date",
    "current_timestamp", "sysdate", "systimestamp", "trunc", "getdate", "dateadd", "datediff", "now", "date_trunc",
    "isnull", "ifnull", "nvl", "curdate", "date_sub", "varchar", "int", "integer", "decimal", "numeric", "text"}
# short column names written out in words ('invoice_no' is said by "invoice number")
SQL_ABBREV = {"no": ("number", "no", "num", "#"), "num": ("number",), "qty": ("quantity", "qty"),
              "amt": ("amount",), "emp": ("employee", "staff"), "dept": ("department", "dept"), "id": ("id",),
              "desc": ("description",), "dt": ("date",), "addr": ("address",)}


def _sql_word_said(word, req_words):
    alts = SQL_ABBREV.get(word, ()) + (word,)
    return any(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?:s|es)?(?![a-z0-9])", req_words) for a in alts)


def sql_unsaid(sql, request):
    """What a literal SQL takes from the database that the request does not give: [(kind, name)] for each table,
    column or quoted value the request never names, and the query when it names no table at all. Empty when the
    request quotes the query itself. Only the user knows the schema, so the flow must not guess it."""
    req = norm(request)
    if norm(sql) in req:
        return []
    req_words = re.sub(r"[_.]", " ", req)
    body = re.sub(r"--[^\n]*", " ", str(sql))
    values = re.findall(r"'((?:[^']|'')*)'", body)
    body = re.sub(r"'(?:[^']|'')*'", " ", body)
    body = re.sub(r"[@:]\w+|\?|\$\{?[\w.]+\}?", " ", body)                 # parameters
    tables = re.findall(r"\b(?:FROM|UPDATE|INTO|JOIN)\s+([\w.\[\]\"]+)", body, re.I)
    out = []
    if not tables:
        return [("query", sql)]
    table_parts = set()
    for t in tables:
        for x in re.sub(r"[\[\]\"]", "", t).split("."):
            if x.lower() in ("dbo", "public"):
                continue
            table_parts.add(x.lower())
            if not _bounded(x.lower(), req) and not _bounded(x.lower().replace("_", " "), req_words):
                out.append(("table", x))
    aliases = {a.lower() for a in re.findall(r"\bAS\s+(\w+)", body, re.I)}
    aliases |= {a.lower() for a in re.findall(r"\b(?:FROM|JOIN|UPDATE)\s+[\w.\[\]\"]+\s+(?!(?:WHERE|SET|ON|JOIN|LEFT|"
                                              r"RIGHT|INNER|ORDER|GROUP|WITH|AS)\b)(\w+)", body, re.I)}
    seen = set()
    for tok in re.findall(r"[A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)*", body):
        col = tok.split(".")[-1].lower()
        if col in SQL_WORDS or col in table_parts or col in aliases or col in seen or tok.lower() in table_parts:
            continue
        seen.add(col)
        if _bounded(col, req) or _bounded(col.replace("_", " "), req_words):
            continue
        if all(_sql_word_said(p, req_words) for p in col.split("_") if p):
            continue
        out.append(("column", tok.split(".")[-1]))
    for v in values:
        if v.strip() and not _bounded(v.strip().lower(), req):
            out.append(("value", v))
    return out


def sql_said(sql, request):
    """The request gives the SQL itself, or every table, column and value the SQL uses."""
    return not sql_unsaid(sql, request)


def stale_facts(rec):
    """A fact names an argument the flow now takes from a variable (or no longer has): the fact must go too."""
    fl = rec.get("flow")
    facts = rec.get("facts")
    if not isinstance(fl, dict) or not isinstance(facts, list):
        return []
    args = collections.defaultdict(list)
    for s, _ in F.walk(fl.get("steps")):
        for k, v in all_values(s):
            args[k].append(v)
    body = json.dumps(fl.get("steps"), ensure_ascii=False)
    out = []
    for f in facts:
        if not (isinstance(f, list) and len(f) == 2 and isinstance(f[1], str)):
            continue
        k, v = f
        if k in args and all(isinstance(x, str) and x.strip().startswith("$") for x in args[k]) and \
                json.dumps(v, ensure_ascii=False)[1:-1] not in body:
            out.append(("stale_fact", "facts", k, v))
    return out


def word_issues(rec):
    """Made-up facts written in words: numbers, times, teams, SQL text, promises the request never gives."""
    req = str(rec.get("request") or "")
    known = " ".join(str(v.get("name")) for v in rec.get("variables") or [] if isinstance(v, dict))
    hay_full = norm(req + " " + known).replace(".", " ").replace("_", " ").replace("@", " ").replace("-", " ")
    nums = request_numbers(req + " " + known) | ALWAYS_NUMBERS
    fl = rec.get("flow") if isinstance(rec.get("flow"), dict) else {}
    for s, _ in F.walk(fl.get("steps")):
        if isinstance((s.get("args") or {}).get("count"), int):
            nums.add(str(s["args"]["count"]))                # 'failed (3 tries)' of a ping with count 3
    out = []
    made_tables = set()                          # tables of SQL the request does not give, by their full name
    for s, _ in F.walk(fl.get("steps")):
        for k in SQL_ARGS & set(s.get("args") or {}):
            v = s["args"][k]
            if isinstance(v, str) and not v.strip().startswith("$"):
                if sql_unsaid(v, req + " " + known):
                    made_tables |= {t.lower() for t in re.findall(r"\b(?:FROM|UPDATE|INTO|JOIN)\s+([\w.]+)", v, re.I)}
    for where, text in word_texts(rec):
        t = _strip_for_words(re.sub(r"^\s*\d+\.\s*", "", text) if where == "steps" else text)
        for m in _NUM_TOKEN.finditer(t):
            n = m.group(0).replace(",", "")
            if n not in nums and n.rstrip("0").rstrip(".") not in nums:
                out.append(("made_up_number", where, "", m.group(0)))
        low = _TIME_OK.sub(" ", t).lower()
        for w, said_by in TIME_WORDS.items():
            if re.search(r"(?<![a-z])" + w + r"(?:'s|s)?(?![a-z])", low) and not any(
                    _said_word(x, hay_full) or _said_word(x + "s", hay_full) for x in said_by):
                out.append(("made_up_time", where, "", w))
        for w in DEPT_UPPER:
            if re.search(r"(?<![\w@.-])" + w + r"(?![\w@-])", t) and not _said_word(w.lower(), hay_full):
                out.append(("made_up_team", where, "", w))
        for w in DEPT_LOWER:
            if re.search(r"(?<![\w@.#/-])" + w + r"(?![\w@-])", t.lower()) and not _said_word(w, hay_full):
                out.append(("made_up_team", where, "", w))
        if where in ("clear", "understand", "steps", "step.description", "flow.description") or \
                where.startswith("arg.") and where[4:] in ("subject", "body", "text", "message"):
            for noun in ITEM_NOUNS:
                if re.search(r"(?<![a-z])(?:each|every|per|read the|the) " + noun + r"(?:s|es)?(?![a-z])", t.lower()) \
                        and not _fuzzy_said(noun, hay_full) and \
                        not any(x in hay_full for x in _ITEM_SYNONYMS.get(noun, ())):
                    out.append(("made_up_item", where, "", noun))
        if rec.get("kind") == "clarify" and where in ("understand", "question"):
            for w, said_by in TYPE_WORDS.items():
                pre = r"(?<![a-z])the (?:[a-z]+ )?" if where == "question" else r"(?<![a-z])"   # a question's options
                if re.search(pre + w + r"s?(?![a-z])", re.sub(r"\([^)]*\)", " ", t).lower()) and \
                        not any(_said_word(x, hay_full) or _said_word(x + "s", hay_full) for x in said_by):
                    out.append(("made_up_type", where, "", w))
        if not where.startswith("flow.") and _SQL_TEXT.search(text) and not _SQL_TEXT.search(req):
            out.append(("made_up_sql_text", where, "", _SQL_TEXT.search(text).group(0)))
        for p, g in FACT_PHRASES:
            m = p.search(text)
            if m and not g.search(req + " " + known):
                out.append(("made_up_fact", where, "", m.group(0)))
        if where.startswith("arg."):
            for p in PROMISES:
                m = p.search(text)
                if m and m.group(0).lower() not in req.lower():
                    out.append(("made_up_claim", where, "", m.group(0)))
    for s, _ in F.walk(fl.get("steps")):
        action, args = s.get("action") or "", s.get("args") or {}
        for k, v in args.items():
            if k in NUMBER_ARGS and isinstance(v, (int, float, str)) and not str(v).startswith("$") and \
                    str(v) not in nums:
                out.append(("made_up_number", s.get("id"), k, str(v)))
            if k == "priority" and isinstance(v, str) and not v.startswith("$") and not _LEVEL_SAID.search(req):
                out.append(("made_up_level", s.get("id"), k, v))
            if k == "fields" and isinstance(v, dict):
                for fk in LEVEL_FIELDS & set(v):
                    if not str(v[fk]).startswith("$") and not _LEVEL_SAID.search(req):
                        out.append(("made_up_level", s.get("id"), fk, str(v[fk])))
            if k in NAME_KEYS and isinstance(v, str) and not _FULL_REF.fullmatch(v.strip()) and "$" not in v \
                    and not name_said(v, req + " " + known):
                out.append(("made_up_name", s.get("id"), k, v))
            if k == "jql" and isinstance(v, str):
                for p in _JQL_PROJECT.findall(v):
                    if not _bounded(p.lower(), norm(req + " " + known)):
                        out.append(("made_up_name", s.get("id"), "jql project", p))
            if k == "fields" and action.endswith("genai/extract") and isinstance(v, dict):
                for fk in v:
                    words = re.sub(r"(?<=[a-z])(?=[A-Z])|_", " ", str(fk)).lower().split()
                    if words and not all(_said_word(w, hay_full) or _said_word(w.rstrip("s"), hay_full)
                                         for w in words):
                        out.append(("made_up_field", s.get("id"), "fields", fk))
            if k == "range" and action.endswith("sheets_append") and isinstance(v, str) and \
                    re.fullmatch(r"[A-Z]+:[A-Z]+", v.strip()) and v.strip() not in req:
                out.append(("made_up_range", s.get("id"), k, v))
            if k in SQL_ARGS and action.startswith(SQL_TOOLKITS) and isinstance(v, str) and \
                    not v.strip().startswith("$"):
                bad = sql_unsaid(v, req + " " + known)
                if bad:
                    out.append(("made_up_sql", s.get("id"), k,
                                ", ".join(f"{a} {b}" for a, b in bad[:4]) + " | " + v[:80]))
    if rec.get("variables") is not None:        # a step-builder part: its texts say only what its request does
        hay_part = norm(req + " " + re.sub(r"(?<=[a-z])(?=[A-Z])", " ", known)).replace("_", " ").replace("-", " ")
        for s, _ in F.walk(fl.get("steps")):
            for _, k, v in sent_texts(s):
                if not v.strip().startswith("$"):
                    for sen in unsaid_sentences(v, hay_part):
                        out.append(("made_up_text", s.get("id"), k, sen))
        for sid, v in part_attachments(rec):
            out.append(("made_up_attachment", sid, "attachments", v))
    for where, text in word_texts(rec):
        for t in re.findall(r"\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*){1,2}\b|\b[a-z]+_[a-z_]+\b", _REF.sub(" ", text)):
            if t.lower() in made_tables and not _bounded(t.lower(), norm(req)):
                out.append(("made_up_sql_text", where, "", t))
    for sid, h in slack_html(fl, req):
        out.append(("html_in_slack", sid, "html", h))
    out += stale_facts(rec)
    for url in _URL.findall(req):
        u = url.rstrip(".,;:)!?")
        flow_text = json.dumps(fl, ensure_ascii=False)
        if u not in flow_text and u.rstrip("/") not in flow_text and \
                any("link" in v.get("name", "") or v.get("name") in ("api_url", "url", "site_url")
                    for v in fl.get("variables") or [] if isinstance(v, dict) and v.get("direction") == "input"):
            out.append(("said_link_lost", "flow", "", u))
    if re.search(r"\b(?:let|tell|inform|notify)\b[^.]{0,20}\battendees\b", req, re.I) and \
            "attendee" not in str(rec.get("clear") or "attendee").lower():
        out.append(("dropped_ask", "clear", "", "let the attendees know"))
    for s, _ in F.walk(fl.get("steps")):
        for k, v in (s.get("args") or {}).items():
            if k in ("new_name", "path", "target") and isinstance(v, str) and "$" in v and \
                    (k == "new_name" or is_producer(s.get("action") or "", k)):
                lit = _REF.sub("", path_parts(v)[1])
                m2 = re.fullmatch(r"[\s_.-]*\.([A-Za-z0-9]{2,5})", lit)
                e2, h2 = m2.group(1).lower() if m2 else "", norm(req + " " + known)
                if m2 and not (ext_said(e2, h2) if e2 not in ("jpg", "jpeg", "png", "gif", "tif") else
                               re.search(r"(?<![a-z0-9])\.?" + re.escape(e2) + r"s?(?![a-z0-9])", h2)):
                    # an image type as written ('.jpg'), not 'image'
                    out.append(("made_up_extension", s.get("id"), k, v))
    m = _REQUEST_TEMPLATE.search(req)
    if m:
        out.append(("text_style", "request", "", m.group(0)))
    out += round6_issues(rec, req, known, hay_full, fl)
    return out


def scan(paths, examples=3):
    import collections
    report = {}
    for p in paths:
        c, recs, ex = collections.Counter(), 0, collections.defaultdict(list)
        n = 0
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            if not line.strip():
                continue
            n += 1
            iss = check_record(json.loads(line))
            if iss:
                recs += 1
            for kind, where, k, v in iss:
                c[kind] += 1
                if len(ex[kind]) < examples:
                    ex[kind].append((i, where, k, v))
        report[os.path.basename(p)] = {"records": n, "records_with_issues": recs, "issues": dict(c),
                                       "examples": dict(ex)}
    return report


if __name__ == "__main__":
    rep = scan(sys.argv[1:])
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    sys.exit(1 if any(r["records_with_issues"] for r in rep.values()) else 0)
