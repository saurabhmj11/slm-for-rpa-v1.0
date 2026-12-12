"""Companion actions: the glue steps a process needs that people almost never say ("turn the table into records",
"get today's date", "sign in to the mailbox"). Measured on the set-3 test requests (7 Dec): only 77% of the
required actions reached the model's prompt, and the missing ones were mostly these (datatable/to_records in 8 of 24
requests, datetime/now / parse, connect steps). The rules use only the catalog and plain request words, never the
test requests themselves; the actions they return are added to the prompt's action list (Router.prompt: required,
so trimming keeps them). They only offer actions: the model still decides, and the checker still checks.

hints(request, shown_ids, cat) -> [action id] (not already shown, in the catalog)."""
import re

_I = re.I
EACH = re.compile(r"\b(?:each|every|all (?:the|of the|rows|records|items|entries|customers|orders|users|messages|"
                  r"payments|invoices|files)|one by one|per (?:row|record|item|customer|order)|har|sab(?:hi|ko)?)\b", _I)
TIME_NOW = re.compile(r"\b(?:today|todays|today's|tomorrow|yesterday|now|this (?:week|month|year)|next \d+ (?:days?|"
                      r"weeks?|hours?)|last \d+ (?:days?|weeks?)|older than|newer than|overdue|expir\w*|due\b|deadline|"
                      r"days? (?:ago|old|left|since|before|after)|aaj|kal)\b", _I)
DATE_TEXT = re.compile(r"\b(?:dates?|due|expir\w*|deadline|valid[- ]until|joined|joining|received on|created on|"
                       r"birthday|renewal)\b", _I)
DATE_DIFF = re.compile(r"\b(?:older than|newer than|overdue|how (?:long|many days)|days? (?:since|until|left|old)|"
                       r"(?:before|after) (?:it|they|the \w+) expir\w*|within \d+ days?|in the last \d+|aged?)\b", _I)
DATE_ADD = re.compile(r"\b(?:in|after|within|next|plus|add) \d+ (?:working |business )?(?:days?|weeks?|months?|hours?)\b|"
                      r"\b\d+ (?:working |business )?days? (?:after|before|from)\b", _I)
WORKING = re.compile(r"\b(?:working|business) days?\b", _I)
MAILBOX = re.compile(r"\b(?:inbox|mailbox|unread|e-?mails? (?:whose|with|that|from|in)|sign in to the \w* ?mail)", _I)
DB = re.compile(r"\b(?:database|sql|table in (?:the )?(?:db|database)|db\b|oracle|postgres|mysql|sql server)\b", _I)
SFTP = re.compile(r"\b(?:s?ftp|file transfer)\b", _I)

# near-miss guard (9 Dec, the 2d composed answers): the request names what it wants, the model picks a look-alike
# or leaves out a glue step. Each rule kept only at 80%+ precision on the TRAINING flows (data/extra_sft, 9 Dec):
# extract_tables 100%, bulk_insert 100%, excel/close 100%; rules for write_to_file, database/execute and
# list/add_item, file/get_name were tried and dropped (0-16% precision)
PDF_TABLE = re.compile(r"\b(?:table|tables|rows|columns|line items)\b[^.;]{0,60}\bpdf\b|\bpdf\b[^.;]{0,60}\b(?:table|tables|"
                       r"rows|columns|line items)\b", _I)
PDF_OUT = re.compile(r"\b(?:to|as|into|in(?:to)? a|make|create|export|print|save|convert)\b[^.;]{0,25}\bpdfs?\b", _I)
DB_BULK = re.compile(r"\b(?:bulk[- ]?insert|bulk[- ]?load|load (?:it|them|the \w+|all \w+) into|insert (?:all|every|"
                     r"them|it|the (?:rows|records|file|csv|table)))\b", _I)
EXCEL = re.compile(r"\b(?:excel|workbook|xlsx|xls|spreadsheet)\b", _I)

SESSION_USERS = {"ooa.email/connect": ("ooa.email/",), "ooa.database/connect": ("ooa.database/",),
                 "ooa.file_transfer/connect": ("ooa.file_transfer/",)}


def _outputs_table(a, cat):
    return any(o.get("type") == "Table" for o in (cat.get(a) or {}).get("outputs", []))


def hints(request, shown_ids, cat):
    text = request or ""
    shown = [a for a in shown_ids if a in cat]
    out = []
    if EACH.search(text) and any(_outputs_table(a, cat) for a in shown):
        out.append("ooa.datatable/to_records")
    if TIME_NOW.search(text):
        out.append("ooa.datetime/now")
    if DATE_TEXT.search(text) and (TIME_NOW.search(text) or DATE_DIFF.search(text) or DATE_ADD.search(text)):
        out.append("ooa.datetime/parse")
    if DATE_DIFF.search(text):
        out.append("ooa.datetime/difference")
    if DATE_ADD.search(text) and (WORKING.search(text) or DATE_TEXT.search(text)):   # a date moved by a number of days
        out.append("ooa.datetime/add_working_days" if WORKING.search(text) else "ooa.datetime/add")
    if MAILBOX.search(text):
        out.append("ooa.email/connect")
    if DB.search(text) and any(a.startswith("ooa.database/") for a in shown):
        out.append("ooa.database/connect")
    if SFTP.search(text):
        out.append("ooa.file_transfer/connect")
    if PDF_TABLE.search(text) and not PDF_OUT.search(text):        # read tables FROM a pdf, not write one to it
        out.append("ooa.pdf/extract_tables")
    if DB.search(text) and DB_BULK.search(text):
        out.append("ooa.database/bulk_insert")
    if EXCEL.search(text) and any(a in shown for a in ("ooa.excel/open", "ooa.excel/create_workbook")):
        out.append("ooa.excel/close")
    have = set(shown)
    return [a for a in dict.fromkeys(out) if a in cat and a not in have]
