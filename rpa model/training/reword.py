"""Hinglish and casual rewordings of finished flow records (no LLM, rules and word lists only).

Takes neutral records ({"kind": "flow", "request", "flow", "source"}, e.g. gen_dataflow.py's) and writes the SAME flow
with its request reworded into
  - Hinglish: romanized Hindi-English ("orders.csv me jinka Status Cancelled hai unko hata do" style): English
    linking words swapped for their Hindi ones (agar, sirf, phir, warna, har, se zyada ...), prepositions turned into
    postpositions ("from Downloads" -> "Downloads se"), the verb of a simple clause moved to its end ("move karo",
    "bhejo", "padho");
  - casual English: lowercase, the polite opening dropped, "pls", "u", short forms, a typo or two.

Nothing the flow uses may change: every flow literal (file names, paths, column names, values, numbers, quoted words,
emails, URLs, app names) and every capitalised name is masked before the rewrite and put back verbatim after it.
A rewrite is kept only when
  - every flow literal the original request held (case-sensitive) is still in it;
  - the meaning guard holds: each meaning word (only / if / not / older than / more than / then / after / finally /
    each / or / count ...) of the original is still there, in English or as its Hindi equivalent (counted per
    concept: the rewrite must have at least as many as the original);
  - gen_dataflow.StrictCheck (on the finished record, as compose_flows does), the platform checker
    (ooa_reward.problems through gen_targeted.Checker, on the unchanged flow), the grounding check (when present) and
    the test-leak guard all pass.
The flow is never changed. Records whose request is already Hinglish, and "clarify" records, are skipped.

Output source: the input source with ":reword" appended ("dataflow:files_age.zip_old:reword"); base_family() gives the
family back without it.

Usage: python reword.py RECORDS.jsonl OUT.jsonl [--n 8000] [--seed 7] [--hinglish-share 0.4]
       [--catalog CATALOG.jsonl] [--schema flow.v1.json] [--examples K]
"""
import argparse
import difflib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ooa_reward as R                                                       # noqa: E402
from gen_targeted import typo, Checker, LeakGuard, CASUAL                    # noqa: E402

try:
    import grounding_check as GROUND                                         # noqa: E402
except ImportError:
    GROUND = None

SUFFIX = ":reword"
PH = re.compile(r"⟦(\d+)⟧")
PHX = r"⟦\d+⟧"


def base_family(rec_or_source):
    """The family of a (possibly reworded) record: compose_flows.family() without the ':reword' suffix."""
    s = rec_or_source if isinstance(rec_or_source, str) else str(rec_or_source.get("source") or "")
    if s.endswith(SUFFIX):
        s = s[:-len(SUFFIX)]
    return s.split(":", 1)[1] if ":" in s else s


# --------------------------------------------------------------------------------------------------- masking literals

def _strings(x, out):
    if isinstance(x, str):
        out.append(x)
    elif isinstance(x, bool) or x is None:
        return
    elif isinstance(x, (int, float)):
        out.append(str(int(x)) if float(x).is_integer() else str(x))
    elif isinstance(x, list):
        for v in x:
            _strings(v, out)
    elif isinstance(x, dict):
        for v in x.values():
            _strings(v, out)


def flow_literals(flow, drop_common=True):
    """Literal strings the flow uses: argument values (and the quoted / plain parts of expressions), numbers,
    conditions' constants."""
    raw = []
    for st in R.walk(flow.get("steps") or []):
        _strings(st.get("args") or {}, raw)
        for br in st.get("elseIf") or []:
            _strings(br.get("condition"), raw)
    for v in flow.get("variables") or []:
        if isinstance(v, dict) and "default" in v:
            _strings(v.get("default"), raw)
    lits = {}                  # literal -> True when it must match case-sensitively (a word taken out of an expression)
    for s in raw:
        s = s.strip()
        if not s:
            continue
        if "$" not in s:
            lits[s] = False
            continue
        for q in re.findall(r"'([^']+)'|\"([^\"]+)\"", s):        # constants inside an expression
            lits.setdefault((q[0] or q[1]).strip(), False)
        for tok in re.findall(r"(?<![$\w.])(\d+(?:\.\d+)?|[A-Z][\w-]*(?: [A-Z][\w-]*)*)", s):
            lits.setdefault(tok, True)
        for fld in re.findall(r"\$\{?\w+\.(\w+)", s):                 # $row.hours: a column, any case
            lits.setdefault(fld, False)
    return {x: cs for x, cs in lits.items() if x and not (drop_common and x.lower() in COMMON)}


# literal values that are ordinary words of any request (log levels, operators, articles): not masked
COMMON = {"the", "a", "an", "and", "or", "to", "of", "in", "on", "it", "is", "info", "warning", "warn", "error",
          "debug", "ne", "eq", "gt", "lt", "ge", "le", "true", "false", "yes", "no", "not", "if", "then", "else",
          "all", "any", "list", "text", "name", "file", "files", "folder", "row", "rows", "value", "this", "that"}


PROTECT_RES = [
    re.compile(r"https?://[^\s,;()]+[^\s,;().]"),                                  # URLs
    re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),                                    # emails
    re.compile(r"(?:[A-Za-z]:\\|\\\\)[^\s,;]*[^\s,;.]|(?<![\w])/[\w.\-/]+|[\w.-]+(?:\\[\w.-]+)+\\?"),  # paths
    re.compile(r"(?<![\w])'[^'\s][^'\n]{0,80}'(?![\w])|\"[^\"]{1,80}\"|`[^`]+`|<[^<>\s][^<>]{0,40}>"),  # quoted
    re.compile(r"\b\w+'(?:s|t|ll|re|ve|d|m)\b|\b\w+(?:-\w+)+\b"),           # contractions, possessives, hyphenated
    re.compile(r"\*?[\w-]+(?:\.[\w-]+)*\.[A-Za-z0-9]{2,5}\b|\*\.\w+"),            # file names, patterns
    re.compile(r"(?<![\w])(?:[a-z]+)?[#.][A-Za-z][\w-]*(?:\[[^\]]*\])?(?:\s*>\s*[a-z]*[#.]?[\w-]+(?:\[[^\]]*\])?)*"
               r"|\b[a-z]+\[[^\]]+\]"),                                                 # css selectors
    re.compile(r"\d[\d,.:/-]*\d|\d"),                                               # numbers, dates, times
    re.compile(r"\b(?:[Aa] ?(?:to|-) ?[Zz]|[Zz] ?(?:to|-) ?[Aa])\b"),                     # sort direction: A to Z / Z to A
    re.compile(r"\b\w+_\w+\b|\b\w*[A-Z]\w*[A-Z]\w*\b|\b\w*\d\w*\b"),               # snake / CamelCase / with digits
]
CAP = re.compile(r"\b[A-Z][\w'&-]*(?:\s+(?:of|and|&|the|de|-)?\s*[A-Z][\w'&-]*)*")


def mask(text, lits):
    """(masked text, spans): literal spans replaced by ⟦k⟧. Spans: the flow's literals found in the text
    (case-insensitive), the PROTECT_RES patterns, and capitalised names (a sentence-start word that is a plain English
    word stays unmasked so it can be reworded)."""
    spans = []
    low = text.lower()
    for lit in sorted(lits, key=len, reverse=True):
        cs = isinstance(lits, dict) and lits[lit]
        ll = lit if cs else lit.lower()
        if len(ll) < 3 and not ll.isdigit():
            continue
        pre = r"(?<![\w])" if re.match(r"\w", ll) else ""
        post = r"(?![\w])" if re.search(r"\w$", ll) else ""
        for m in re.finditer(pre + re.escape(ll) + post, text if cs else low):
            spans.append((m.start(), m.end()))
    for rx in PROTECT_RES:
        for m in rx.finditer(text):
            spans.append((m.start(), m.end()))
    for m in CAP.finditer(text):
        s, e = m.start(), m.end()
        first = re.match(r"[\w'&-]+", text[s:e]).group(0)
        at_start = s == 0 or re.search(r"[.;:!?(]\s*$|^\s*$", text[:s]) is not None
        plain = first.isalpha() and (first[1:].islower() or len(first) == 1)
        if (at_start and plain) or first == "I":
            rest = text[s + len(first):e]
            m2 = re.match(r"\s*(?:(?:of|and|&|the|de|-)\s+)*", rest)
            k = m2.end()
            if s + len(first) + k < e:
                spans.append((s + len(first) + k, e))
            continue
        spans.append((s, e))
    spans.sort(key=lambda x: (x[0], -x[1]))
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    out, keep, last = [], [], 0
    for s, e in merged:
        out.append(text[last:s])
        out.append(f"⟦{len(keep)}⟧")
        keep.append(text[s:e])
        last = e
    out.append(text[last:])
    return "".join(out), keep


def unmask(text, keep):
    return PH.sub(lambda m: keep[int(m.group(1))], text)


# --------------------------------------------------------------------------------------------------- meaning guard

# concept -> regex over the lowercased text: the English words AND their Hinglish equivalents. A rewrite must keep
# at least as many hits per concept as the original had.
MEANING = {
    "not": r"\bnot\b|n't\b|\bdont\b|\bcant\b|\bwont\b|\bisnt\b|\bdoesnt\b|\bno\b|\bnever\b|\bwithout\b|\bnone\b|"
           r"\bnothing\b|\bnahi\b|\bnahin\b|\bmat\b|\bbina\b|\bna\b|\bkabhi\b",
    "only": r"\bonly\b|\bjust\b|\bexactly\b|\bsirf\b|\bbas\b|\bhi\b",
    "if": r"\bif\b|\bin case\b|\bwhen\b|\bwhenever\b|\bunless\b|\bagar\b|\bjab\b|\bwhere\b|\bjahan\b",
    "else": r"\botherwise\b|(?<!everything )(?<!anything )(?<!nothing )(?<!something )(?<!someone )(?<!anyone )"
            r"\belse\b|\bwarna\b|\bnahi to\b",
    "older": r"\bolder\b|\bold\b|\bpurani\b|\bpurane\b",
    "within": r"\bwithin\b|\bin the last\b|\bpast\b|\bnewer\b|\brecent\b|\bpichhle\b|\bandar\b",
    "more": r"\bmore\b|\bgreater\b|\bover\b|\babove\b|\bexceed\w*|\bat least\b|\bhigher\b|\blarger\b|\bbigger\b|"
            r"\bzyada\b|\bkam se kam\b|\bupar\b",
    "less": r"\bless\b|\bfewer\b|\bunder\b|\bbelow\b|\bat most\b|\bup to\b|\blower\b|\bsmaller\b|\bkam\b|"
            r"\bneeche\b|\btak\b",
    "order": r"\bthen\b|\bafter\b|\bafterwards\b|\bfinally\b|\bfirst\b|\bnext\b|\bbefore\b|\bonce\b|\blast(?:ly)?\b|"
             r"\bat the end\b|\bphir\b|\bbaad\b|\baakhir\b|\bend me\b|\bpehle\b|\btab\b",
    "each": r"\beach\b|\bevery\b|\ball\b|\bper\b|\bhar\b|\bsaari\b|\bsaare\b|\bsab\b|\bsabhi\b",
    "or": r"\bor\b|\bya\b|\beither\b",
    "count": r"\bcount\w*\b|\bhow many\b|\bnumber of\b|\btotal\b|\bkitne\b|\bkitni\b|\bginti\b|\bgin\w*\b",
    "until": r"\buntil\b|\btill\b|\btak\b|\bjab tak\b",
    "same": r"\bsame\b|\bmatch\w*\b|\bequal\w*\b|\bbarabar\b|\bmilta\b|\bmilti\b",
    "dup": r"\bduplicate\w*\b|\bunique\b|\bdistinct\b",
}
MEANING_RX = {k: re.compile(v) for k, v in MEANING.items()}


def meaning_counts(text):
    t = PH.sub(" ", text.lower()) if "⟦" in text else text.lower()
    return {k: len(rx.findall(t)) for k, rx in MEANING_RX.items()}


def meaning_lost(before, after):
    """Concepts whose words the rewrite lost (compared on the masked texts, so literals do not count)."""
    a, b = meaning_counts(before), meaning_counts(after)
    return [k for k in a if b[k] < a[k]]


# --------------------------------------------------------------------------------------------------- word lists

HINDI = re.compile(r"\b(karo|kar do|kardo|karna|karke|me|se|ko|ki|ka|ke|wali|wale|sirf|agar|warna|phir|pehle|baad|"
                   r"saari|saare|har|nahi|jinka|jinki|jo|hai|hain|purani|zyada|kam|bhejo|daalo|hata|nikalo|banao|rakho|"
                   r"likho|padho|kholo|band|ruko|tak|din|aur|ya|ek|nayi|naya|uske|jab|bas|mat|bina|saath|liye|par|"
                   r"unhe|use|kitne|ginti|aakhir|hamare|wahan|lo|do|chahiye|dhundo|chalao)\b")

OPENING = re.compile(
    r"^\s*(?:hey|hi|hello|ok|okay)?[,!]?\s*"
    r"(?:(?:please|kindly|pls)\s+)?"
    r"(?:(?:can|could|would|will) you\s+(?:please\s+)?)?"
    r"(?:(?:i|we)\s+(?:would like|'d like|need|want|have to)\s+(?:to\s+)?)?"
    r"(?:(?:build|create|make|set up|write|automate)\s+(?:me\s+|us\s+)?(?:an?\s+|the\s+)?"
    r"(?:automation|bot|flow|task|taskbot|process|job|workflow|script)\s*(?:that will|that|to|which will|which|for)?\s*)?"
    r"(?:(?:i|we)\s+(?:would like|need|want)\s+(?:an?\s+)?(?:automation|bot|flow|process|workflow)\s+"
    r"(?:that will|that|to|which)\s*)?"
    r"(?:(?:we|i)\s+need\s+(?:an?\s+)?(?:process|flow|bot)\s+that will\s*)?"
    r"(?:(?:an?\s+)?(?:automation|bot|flow|taskbot|workflow|process|job|script)\s+(?:that|to|which)\s+(?:will\s+)?)?"
    r"(?:quick one:\s*|need to\s+)?", re.I)

# English verb -> Hinglish forms (the verb goes to the end of a simple clause). Verbs that the strict check reads as
# "delete" / "move" (DELETE_WORDS / MOVE_WORDS) keep an English or listed Hindi word so the request still says it.
VERBS = {
    "move": ["move karo", "move kar do"], "copy": ["copy karo", "copy kar do"],
    "delete": ["delete karo", "delete kar do", "hata do"], "remove": ["remove karo", "hata do"],
    "archive": ["archive karo"], "zip": ["zip karo", "zip bana do"], "unzip": ["unzip karo"],
    "extract": ["extract karo", "nikalo"], "rename": ["rename karo", "rename kar do"],
    "send": ["bhejo", "bhej do", "send karo"], "email": ["email karo", "email kar do", "mail karo"],
    "mail": ["mail karo", "mail kar do"], "forward": ["forward karo"], "reply": ["reply karo"],
    "save": ["save karo", "save kar do"], "read": ["padho", "read karo"], "open": ["kholo", "open karo"],
    "close": ["band karo", "close karo"], "write": ["likho", "write karo"], "create": ["banao", "create karo"],
    "make": ["banao", "bana do"], "build": ["banao"], "list": ["list karo", "list nikalo"],
    "log": ["log karo", "log kar do"], "wait": ["wait karo"], "check": ["check karo", "check kar lo"],
    "keep": ["rakho", "keep karo"], "add": ["add karo", "daalo"], "append": ["append karo"],
    "upload": ["upload karo"], "download": ["download karo", "download kar lo"], "click": ["click karo"],
    "type": ["type karo"], "fill": ["fill karo", "bharo"], "find": ["dhundo", "find karo"],
    "count": ["count karo", "gino"], "sort": ["sort karo"], "filter": ["filter karo"], "attach": ["attach karo"],
    "print": ["print karo"], "run": ["run karo", "chalao"], "start": ["start karo"], "stop": ["stop karo", "roko"],
    "get": ["lo", "le lo"], "fetch": ["fetch karo", "le aao"], "merge": ["merge karo"], "compare": ["compare karo"],
    "convert": ["convert karo"], "notify": ["notify karo"], "update": ["update karo"], "insert": ["insert karo"],
    "export": ["export karo"], "import": ["import karo"], "scrape": ["scrape karo"], "search": ["search karo"],
    "collect": ["collect karo"], "group": ["group karo"], "sum": ["sum karo"], "calculate": ["calculate karo"],
    "split": ["split karo"], "take": ["lo"], "use": ["use karo"], "mark": ["mark karo"], "set": ["set karo"],
    "raise": ["raise karo"], "retry": ["retry karo"], "post": ["post karo"], "visit": ["kholo"],
    "process": ["process karo"], "approve": ["approve karo"], "parse": ["parse karo"], "query": ["query karo"],
    "store": ["store karo"], "record": ["record karo"], "go": ["jao"], "press": ["dabao", "press karo"],
    "hit": ["dabao"], "pull": ["nikalo"], "load": ["load karo"], "trim": ["trim karo"], "format": ["format karo"],
    "skip": ["skip karo", "chhod do"], "ask": ["poochho"], "apply": ["apply karo"], "reload": ["reload karo"],
    "classify": ["classify karo"], "route": ["route karo"], "tag": ["tag karo"], "drop": ["drop karo"],
    "join": ["join karo"], "share": ["share karo"], "submit": ["submit karo"], "enter": ["enter karo", "daalo"],
    "select": ["select karo"], "verify": ["verify karo"], "validate": ["validate karo"], "replace": ["replace karo"],
    "print,": ["print karo"], "transfer": ["transfer karo"], "publish": ["publish karo"], "call": ["call karo"],
    "fill,": ["fill karo"], "flag": ["flag karo"], "remind": ["remind karo"], "schedule": ["schedule karo"],
    "post,": ["post karo"], "install": ["install karo"], "unlock": ["unlock karo"], "reset": ["reset karo"],
    "catch": ["pakdo", "catch karo"], "spot": ["pakdo"], "track": ["track karo"], "see": ["dekho"],
    "show": ["dikhao"], "confirm": ["confirm karo"], "detect": ["detect karo"], "tell": ["batao"],
}
VERB2 = {"pull out": ["nikalo"], "clean up": ["clean up karo"], "look up": ["dekho", "look up karo"],
         "log in": ["login karo"], "sign in": ["sign in karo"], "write down": ["likho"], "fill in": ["fill karo"],
         "make sure": ["pakka karo"], "set up": ["set up karo"], "log out": ["logout karo"],
         "sign out": ["sign out karo"], "back up": ["backup lo"], "carry on": ["continue karo", "aage badho"],
         "keep going": ["continue karo", "aage badho"], "add up": ["jodo", "add karo"], "go back": ["wapas jao"],
         "move on": ["aage badho"], "send out": ["bhejo"], "type in": ["type karo"]}
# phrasal particles: never a preposition right after these verbs
PARTICLE = {(v.split()[0], v.split()[1]) for v in VERB2} | {("go", "through"), ("go", "on"), ("hold", "on"),
                                                          ("turn", "on"), ("switch", "on"), ("depending", "on")}
PRONOUN = {"it": ["use", "usko"], "them": ["unhe", "unko"]}
# words that are verbs at the start of a clause but usually nouns inside a noun phrase
NOUNISH = {"process", "list", "log", "record", "set", "count", "filter", "sort", "type", "group", "check", "query",
           "format", "mail", "email", "post", "sum", "split", "store", "zip", "run", "update", "export", "import",
           "search", "copy", "start", "use", "load", "mark", "archive", "stop", "attach", "reply", "print", "drop",
           "tag", "route", "share", "flag", "call", "reset", "schedule", "enter", "join", "backup", "hit", "press",
           "catch", "track", "show", "confirm"}
# preposition -> postposition (the noun phrase after it moves in front of it)
PREPS = {"in": "me", "into": "me", "inside": "me", "from": "se", "to": "me", "for": "ke liye", "with": "ke saath",
         "on": "par", "onto": "par", "by": "se", "via": "se"}
TO_PERSON = {"send", "email", "mail", "forward", "reply", "notify", "remind", "share", "send out"}
TO_PLACE = {"go", "go back", "visit", "upload", "post", "publish"}
# 'to X' -> 'X me' only after a verb that puts something into a place; after any other verb (an unknown or typo'd
# one, 'attach') 'to' stays as it is: 'me' would turn a person into a place
TO_DEST = {"move", "copy", "save", "write", "export", "add", "append", "transfer", "extract", "unzip", "zip",
           "download", "convert", "store", "load", "insert", "import", "split", "merge", "rename", "archive"}
TO_NOUN = {"email", "mail", "message", "note", "reminder", "notice", "alert", "reply"}     # 'an email to Priya'


def _person_verb_typo(w):
    """'emaail', 'emial', 'emmail', 'sned': a typo of a verb that sends to a person."""
    if w in VERBS or not w.isalpha() or len(w) < 4 or (w.endswith("s") and (w[:-1] in VERBS or w[:-1] in TO_NOUN)):
        return False                     # 'emails', 'mails': nouns
    return any(w[0] == v[0] and difflib.SequenceMatcher(None, w, v).ratio() >= 0.8
               for v in ("email", "mail", "send", "forward", "notify"))
HIN_FN = {"aur", "ya", "phir", "agar", "jo", "jab", "jahan", "warna", "nahi", "sirf", "har", "saari", "saare", "sab",
          "me", "se", "ko", "ke", "ki", "ka", "liye", "saath", "par", "bina", "kam", "zyada", "tak", "mat", "to", "din",
          "purani", "pichhle", "upar", "neeche", "pehle", "baad", "uske", "bas", "kabhi", "khali", "hai", "ho"}
HIN_POST = HIN_FN - {"to"}         # Hindi words that end a noun phrase which already belongs to a Hindi phrase
STOP = set(PREPS) | HIN_FN | {"and", "or", "then", "if", "that", "which", "where", "who", "whose", "when", "but", "so",
                              "as", "unless", "until", "till", "while", "than", "is", "are", "was", "were", "be", "has",
                              "have", "do", "does", "not", "only", "each", "every", "all", "before", "after", "once",
                              "of", "also", "too", "at", "since", "because", "without", "plus", "minus", "about",
                              "against", "between", "across", "within", "like", "vs", "including", "except", "per",
                              "ek", "karke", "it", "them", "its", "their", "his", "her"}
SUBORD = {"that", "which", "where", "who", "whose", "when", "if", "unless", "until", "till", "while", "because", "so",
          "agar", "jab", "jahan", "jo", "than", "but", "whether", "how", "what", "since", "is", "are", "was", "were"}
CONNECT = ["aur phir", "uske baad", "aakhir me", "end me", "nahi to", "saath me", "phir", "pehle", "aur", "warna",
           "to", "sirf", "bas", "also", "then", "and"]
CONJ = {"and", "or", "aur", "ya"}

# phrase rules on the masked, lowercased text (applied in order). N = a masked literal or a number; rules marked
# numeric apply only when that literal is a number ('under 0.01', not 'under Clinic').
N = r"(⟦\d+⟧|\d[\d,.]*)"
# a unit right after the number goes with it ('5 lakh se zyada', not '5 se zyada lakh'); a masked unit ('KB') counts
# only when its text is a unit (checked in hinglish())
UNITS = r"lakhs?|crores?|thousand|million|k|kb|mb|gb|bytes?|rupees|rs|%|percent|seconds?|minutes?|mins|hours?|weeks?|" \
        r"months?|years?|times|tries|attempts|retries|rows|records|items|files|emails|mails"
U = r"(?: (" + UNITS + r"|⟦\d+⟧))?"
UNIT_RX = re.compile(r"(?:" + UNITS + r")", re.I)
PHRASES = [
    (r"\bnot (?:been )?(?:modified|changed|touched|updated) (?:in|within|during) the (?:last|past) " + N + r" days?\b",
     [r"pichhle \1 din me modify nahi hui", r"pichhle \1 din me change nahi hui"], 0),
    (r"\b(?:modified |changed |created )?(?:in|within|during) the (?:last|past) " + N + r" days?\b",
     [r"pichhle \1 din me", r"pichhle \1 din ke andar"], 0),
    (r"\bnot (?:modified|changed|touched|updated|accessed|used|opened) (?:in|for|within) " + N + r" days?\b",
     [r"\1 din se modify nahi hui", r"\1 din se touch nahi hui"], 0),
    (r"\b(?:more|greater) than " + N + r" days? old\b", [r"\1 din se zyada purani"], 0),
    (r"\b(?:less|fewer) than " + N + r" days? old\b", [r"\1 din se kam purani"], 0),
    (r"\bolder than " + N + r" days?\b", [r"\1 din se purani", r"\1 din se zyada purani"], 0),
    (r"\bolder than " + N + r" (hours?|weeks?|months?|years?)\b", [r"\1 \2 se purani"], 0),
    (r"\b" + N + r" days? old\b", [r"\1 din purani"], 0),
    (r"\bin " + N + r" days? or (?:fewer|less)\b", [r"\1 din ya usse kam me"], 0),
    (r"\b" + N + U + r" or (?:fewer|less)\b", [r"\1\2 ya usse kam"], 1),
    (r"\b" + N + U + r" or more\b", [r"\1\2 ya usse zyada"], 1),
    (r"\b(?:more|greater) than " + N + U, [r"\1\2 se zyada"], 1),
    (r"\b(?:over|above) " + N + U, [r"\1\2 se upar", r"\1\2 se zyada"], 1),
    (r"\b(?:less|fewer) than " + N + U, [r"\1\2 se kam"], 1),
    (r"\b(?:under|below) " + N + U, [r"\1\2 se kam", r"\1\2 se neeche"], 1),
    (r"\bat least " + N + U, [r"kam se kam \1\2"], 1),
    (r"\bat most " + N + U, [r"zyada se zyada \1\2"], 1),
    (r"\bup to " + N + U, [r"\1\2 tak"], 1),
    (r"\b(?:tell|let) me (?:know )?(?:by|via|over) (?:e-?mail|mail)\b", ["mujhe email se batao", "mujhe mail karke batao"], 0),
    (r"\bif there (?:are|is) any\b", ["agar koi ho to", "agar kuch ho to"], 0),
    (r"\bif (?:it is|it's|they are|they're) empty\b", ["agar khali ho"], 0),
    (r"\bis not empty\b|\bisn't empty\b", ["khali nahi hai"], 0),
    (r"\bis empty\b", ["khali hai"], 0),
    (r"\bone by one\b", ["ek ek karke"], 0),
    (r"\bhow many\b", ["kitne"], 0),
    (r"\bthe number of (\w+)\b", [r"\1 ki ginti"], 0),
    (r"\band then\b", ["aur phir"], 0),
    (r"\bafter that\b|\bafterwards\b", ["uske baad"], 0),
    (r"\bonce (?:that is|that's|it is|it's|this is) (?:done|finished)\b", ["uske baad", "ye ho jaye uske baad"], 0),
    (r"\bwhen (?:it's|it is) (?:done|finished)\b", ["uske baad"], 0),
    (r"\bat the end\b", ["end me", "aakhir me"], 0),
    (r"\bfinally\b", ["aakhir me", "end me"], 0),
    (r"(^|[.;] )next, ", [r"\1phir, "], 0),
    (r"\bthen\b", ["phir"], 0),
    (r"\bfirst\b(?! (?:row|sheet|column|line|page|one|name|cell|file|item|match|result|\d|⟦))", ["pehle"], 0),
    (r"\bif not\b", ["nahi to"], 0),
    (r"\beverything else\b", ["baaki sab"], 0),
    (r"\banything else\b", ["kuch aur"], 0),
    (r"\botherwise\b|(?<!nothing )(?<!something )(?<!someone )(?<!anyone )\belse\b", ["warna", "nahi to"], 0),
    (r"(^|[.;,:] |\bphir |\baur |\bto )do not\b", [r"\1mat", r"\1kabhi mat"], 0),
    (r"\bdo not\b|\bdoes not\b", ["nahi"], 0),
    (r"\bnever\b", ["kabhi mat", "kabhi nahi"], 0),
    (r"\bwithout\b", ["bina"], 0),
    (r"\b(it|one|a file|anything|a row|the send|the step|a step|the run|the download) fails\b",
     [r"\1 fail ho", r"\1 fail ho jaye"], 0),
    (r"\bit (is|was|has|does|doesn't|isn't|can't|cannot|fails|works)\b", [r"ye \1"], 0),
    (r"\b(?:is|are) not there\b", ["nahi hai", "maujood nahi hai"], 0),
    (r"\bat all\b", ["bilkul"], 0),
    (r"\s*\band leave it alone\b|\s*,?\s*\bleave it alone\b", [", use chhod do", ", usko waise hi chhod do"], 0),
    (r"\s*\band leave them alone\b|\s*,?\s*\bleave them alone\b", [", unhe chhod do", ", unko waise hi chhod do"], 0),
    (r"\bnot\b", ["nahi"], 0),
    (r"\bonly\b", ["sirf"], 0),
    (r"\bjust\b", ["bas", "sirf"], 0),
    (r"\b(?:each|every) of them\b", ["har ek ko"], 0),
    (r"\bfor (?:each|every) one\b", ["har ek ke liye"], 0),
    (r"\b(?:for )?(?:each|every) of (?:the )?", ["har "], 0),
    (r"\bfor (?:each|every) (?!of\b)(\w+)\b", [r"har \1 ke liye"], 0),
    (r"\bfor (?:each|every)\b(?=\s*(?:[,.;:!?)]|$))", ["har ek ke liye"], 0),       # '... for each.'
    (r"\b(?:each|every) one\b", ["har ek"], 0),
    (r"\beach\b|\bevery\b", ["har"], 0),
    (r"\ball (?:of )?the\b|\ball\b", ["saari", "saare", "sab"], 0),
    (r"\bif\b", ["agar"], 0),
    (r"\bwhen\b", ["jab"], 0),
    (r"\bwhere\b", ["jahan"], 0),
    (r"\bwhich\b", ["jo"], 0),
    (r"\bin " + N + r" days\b", [r"\1 din me"], 0),
    (r"\bdays\b|\bday\b", ["din"], 0),
    (r"\bhours\b", ["ghante"], 0),
    (r"\bin it\b", ["usme"], 0),
    (r"\bin them\b", ["unme"], 0),
    (r"\bthese\b", ["ye"], 0),
    (r"\bthose\b", ["wo"], 0),
    (r"\bour\b", ["hamare"], 0),
    (r"\bnew\b", ["nayi", "naya"], 0),
    (r"\b(?:is|are) already there\b", ["pehle se hai", "already hai"], 0),
    (r"\balso\b", ["aur", "saath me"], 0),
]
PHRASES = [(re.compile(p), reps, num) for p, reps, num in PHRASES]
WORDS = [(re.compile(r"\band\b"), ["aur"]), (re.compile(r"\bor\b"), ["ya"]),
         (re.compile(r"\b(?:the|a|an)\s+"), [""])]

CASUAL_SUBS = [
    (re.compile(r"\bplease\b"), ["pls", "plz", "pls"], 1.0), (re.compile(r"\byou\b"), ["u"], 0.6),
    (re.compile(r"\byour\b"), ["ur"], 0.6), (re.compile(r"\bthanks\b|\bthank you\b"), ["thx", "ty"], 0.8),
    (re.compile(r"\band\b"), ["&", "n"], 0.15), (re.compile(r"\bwith\b"), ["w/"], 0.25),
    (re.compile(r"\bbecause\b"), ["cuz", "coz"], 0.8), (re.compile(r"\bminutes\b"), ["mins"], 0.6),
    (re.compile(r"\bseconds\b"), ["secs"], 0.6), (re.compile(r"\binformation\b"), ["info"], 0.8),
    (re.compile(r"\bdocuments\b"), ["docs"], 0.5), (re.compile(r"\bmessage\b"), ["msg"], 0.4),
    (re.compile(r"\bdo not\b|\bdon't\b"), ["dont"], 0.7), (re.compile(r"\bit is\b|\bit's\b"), ["its"], 0.7),
    (re.compile(r"\bthe\s+"), [""], 0.35), (re.compile(r"\bthat is\b"), ["thats"], 0.6),
    (re.compile(r"\bas soon as possible\b"), ["asap"], 1.0), (re.compile(r"\bthrough\b"), ["thru"], 0.4),
    (re.compile(r"\bokay\b"), ["ok"], 1.0), (re.compile(r"\bwant to\b"), ["wanna"], 0.5),
]
CASUAL_WRAP = [t for t in CASUAL if "every" not in t] + ["{r} asap", "{r} thx", "yo {r}", "{r} pls", "{r}",
                                                         "{r}", "{r} ty", "ok so {r}", "need a bot that can {r}"]
HING_WRAP = ["{r}", "{r}", "{r}", "{r} please", "{r} pls", "bhai, {r}", "ek bot banao jo ye kare: {r}",
             "ek flow chahiye: {r}", "ye kaam automate karna hai: {r}", "{r}, thik hai?", "suno, {r}",
             "mujhe ek automation chahiye - {r}"]


def is_hinglish(text):
    return len(HINDI.findall(PH.sub(" ", text.lower()))) >= 3


def _lower_unmasked(t):
    return "".join(p if PH.fullmatch(p) else p.lower() for p in re.split(r"(" + PHX + r")", t))


def strip_opening(t):
    t2 = OPENING.sub("", t, count=1).strip()
    return t2 if len(t2) >= 12 else t.strip()


def _sub(rx, reps, t, rng, p=1.0, ok=None):
    def one(m):
        if rng.random() >= p or (ok is not None and not ok(m)):
            return m.group(0)
        return m.expand(rng.choice(reps))
    return rx.sub(one, t)


# --------------------------------------------------------------------------------------------------- Hinglish

TOK = re.compile(PHX + r"|->|=>|[\w'&/*-]+|[^\w\s]")
NUMLIT = re.compile(r"[\d.,]+(?:\s*%)?|\d+(?:\.\d+)?\s*(?:k|kb|mb|gb|lakh|crore)")


NOUN_ED_ING = {"shared", "unread", "pending", "meeting", "billing", "shipping", "marketing", "onboarding", "booking",
               "accounting", "heading", "building", "training", "opening", "closing", "mailing", "staging", "landing",
               "archived", "related", "outstanding", "incoming", "outgoing", "existing", "scanned", "signed", "approved",
               "rejected", "failed", "processed", "completed", "matched", "unmatched", "missing", "remaining", "received",
               "selected", "combined", "merged", "cleaned", "filtered", "sorted", "zipped", "printed", "posted", "paid"}
FEM = {"sheet", "file", "files", "list", "table", "row", "rows", "column", "columns", "value", "values", "date", "entry",
       "line", "lines", "copy", "mail", "email", "emails", "summary", "id", "amount", "details", "sheets", "tab"}


def _participle(w):
    return len(w) > 4 and w.endswith(("ing", "ed")) and w not in NOUN_ED_ING and not PH.fullmatch(w)


def _np_end(toks, i):
    """End (exclusive) of the noun phrase starting at toks[i]: up to the next stop word, verb, participle
    ('named', 'using'), punctuation."""
    j = i
    while j < len(toks) and j - i < 6:
        w = toks[j]
        if (j > i and _participle(w)) or w in STOP or (j > i and w in VERBS and w not in NOUNISH) or (re.fullmatch(r"[^\w⟦]+", w)
                                                                         and w not in ("+", "&", "/")) \
                or (j > i and PH.fullmatch(w) and PH.fullmatch(toks[j - 1])):     # 'in Invoices 60 ...'
            break
        j += 1
    return j


def _postpose(toks, verb=None):
    """'from X to Y' -> 'X se Y me' (to a person after send / email: 'ko'; go to a site: 'par'). A noun phrase that
    goes on with and / or is left alone (moving half of it would change what the step acts on)."""
    out, i = [], 0
    while i < len(toks):
        w = toks[i]
        prev = toks[i - 1] if i else ""
        if w in VERBS and w not in NOUNISH:
            verb = w
        elif _person_verb_typo(w):
            verb = "email"
        if (w in PREPS and i + 1 < len(toks) and toks[i + 1] not in STOP and (prev, w) not in PARTICLE
                and not (toks[i + 1] in VERBS and toks[i + 1] not in NOUNISH)):
            j = _np_end(toks, i + 1)
            np_ = toks[i + 1:j]
            if j < len(toks) and toks[j] == "of":          # 'in the Register sheet of the tracker workbook'
                k = _np_end(toks, j + 1 + (toks[j + 1:j + 2] in (["the"], ["a"], ["an"])))
                if j + 1 < k and k - j - 1 <= 5 and not (k < len(toks) and (toks[k] in CONJ or toks[k] in HIN_POST)):
                    head = np_[-1] if np_ else ""
                    np_ = toks[j + 1:k] + ["ki" if head in FEM else "ka"] + np_
                    j = k
            if j > i + 1 and len(np_) <= 9 and not _participle(toks[i + 1]) and \
                    any(x not in ("the", "a", "an") for x in np_) and \
                    not (j < len(toks) and (toks[j] in CONJ or toks[j] in HIN_POST or toks[j] == "than")):
                pp = toks[i - 2] if i > 1 else ""
                if (w == "to" and _participle(prev)) or \
                        (w == "with" and any(x in ("replace", "replacing", "swap", "substitute") for x in toks[:i])) or \
                        (PH.fullmatch(prev) and PH.fullmatch(np_[0]) and pp in VALUE_OF):
                    out.append(w)                # 'renamed to X', 'replace A with B', 'subject contains A in B': kept
                    i += 1
                    continue
                post = PREPS[w]                  # ('the folder older than 90 days': 'than' belongs to the phrase)
                if w == "to" and (verb in TO_PERSON or prev in TO_NOUN or _person_verb_typo(prev)):
                    post = "ko"
                elif w == "to" and verb in TO_PLACE:
                    post = "par"
                elif w == "to" and verb not in TO_DEST:
                    out.append(w)
                    i += 1
                    continue
                out += np_ + post.split()
                i = j
                continue
        out.append(w)
        i += 1
    return out


# a literal after one of these is a value being tested or named: 'X in Y' after it stays (postposing gives 'X Y me')
VALUE_OF = {"contains", "contain", "containing", "is", "are", "named", "called", "equals", "matches", "like", "says"}


SEPS = (",", ".", ";", ":", "!", "?", "(", ")", "-", "->")


def _clauses(toks):
    """Split tokens into clauses at , . ; : and at linking words that start a new verb ('aur move karo')."""
    cl, cur = [], []
    for w in toks:
        if w in SEPS:
            cl.append((cur, w))
            cur = []
            continue
        cur.append(w)
    cl.append((cur, ""))
    out = []
    for c, sep in cl:
        start = 0
        for k in range(1, len(c) - 1):
            if c[k] in ("aur", "phir", "ya", "and", "or") and (c[k + 1] in VERBS or " ".join(c[k + 1:k + 3]) in VERB2):
                out.append((c[start:k], ""))
                start = k
        out.append((c[start:], sep))
    return out


def _lead(c):
    i = 0
    while i < len(c):
        if " ".join(c[i:i + 2]) in CONNECT:
            i += 2
        elif c[i] in CONNECT:
            i += 1
        else:
            break
    return i


DETERMINER = {"the", "a", "an", "it", "them", "this", "that", "these", "those", "each", "every", "all", "har", "saari",
              "saare", "sab", "sirf", "its", "their", "his", "her", "my", "our", "hamare", "unhe", "unko", "use", "usko",
              "ye", "wo", "kitne", "how", "any", "both", "only", "just", "bas", "every", "one", "out", "back", "up",
              "nayi", "naya", "new", "what", "who", "whether", "me", "us", "him"}


def _verb_of(rest):
    """(verb, its length) at the start of a clause. A word that is often a noun ('email', 'log', 'list') counts as
    the verb only when an object word follows it ('email the team', 'log how many'; not 'Email Subject')."""
    two = " ".join(rest[:2])
    if two in VERB2:
        return two, 2
    if rest and rest[0] in VERBS:
        if rest[0] in NOUNISH and (len(rest) < 2 or rest[1] not in DETERMINER):
            return None, 0
        return rest[0], 1
    return None, 0


def _starts_verb(c):
    return _verb_of(c[_lead(c):])[0] is not None


def _verb_final(c, rng):
    """'move pdfs from X to Y' -> 'pdfs X se Y me move karo' for a simple clause (no subordinate words), else None."""
    i = _lead(c)
    lead, rest = c[:i], c[i:]
    verb, k = _verb_of(rest)
    if verb is None or (k == 1 and tuple(rest[:2]) in PARTICLE):
        return None
    body = rest[k:]
    if any(w in SUBORD for w in body) or len(body) > 14 or not body:
        return None
    hv = rng.choice(VERB2[verb] if verb in VERB2 else VERBS[verb])
    body = [rng.choice(PRONOUN[w]) if w in PRONOUN else w for w in body]
    return lead + _postpose(body, verb) + hv.split()


# English words left stranded next to a Hindi one by the word-by-word swaps ('for har', 'at saare', '3 tak times')
BROKEN = re.compile(r"\bfor (?:har|saari|saare|sab)\b|\bat (?:saari|saare|sab)\b|\btak (?:times|tries|attempts)\b|"
                    r"\b(?:me|se|tak) (?:days?|hours?|weeks?|months?|lakhs?|crores?|kb|mb|gb)\b|"
                    r"\bhar (?:them|unhe|unko|it|use|usko)\b|\bleave (?:use|usko|unhe|unko)\b|"
                    r"\b(?:is|are) nahi\b|\b(?:use|usko|unhe|unko) (?:par|me|se|ko)\b", re.I)


def hinglish(masked, rng, keep=()):
    """The masked request reworded into Hinglish (masked literals untouched), or None when no rule applied."""
    t = _lower_unmasked(strip_opening(masked))
    t = re.sub(r"^please\s+|^kindly\s+", "", t)

    def numeric(m):
        g = m.group(1)
        mm = PH.fullmatch(g)
        if not NUMLIT.fullmatch(keep[int(mm.group(1))] if mm else g):
            return False
        u = m.group(2) if m.re.groups >= 2 else None       # a masked word after the number moves only if it is a unit
        mu = PH.fullmatch(u) if u else None
        return not mu or bool(UNIT_RX.fullmatch(keep[int(mu.group(1))]))
    for rx, reps, num in PHRASES:
        t = _sub(rx, reps, t, rng, ok=numeric if num else None)
    toks = TOK.findall(t)
    cls = _clauses(toks)
    out, moved, cond = [], 0, False
    for k, (c, sep) in enumerate(cls):
        nxt = cls[k + 1][0] if k + 1 < len(cls) else []
        ends = sep in (".", ";", "!", "?", "") or k + 1 == len(cls) or _starts_verb(nxt)
        c2 = _verb_final(c, rng) if ends else None   # a comma list follows: reordering would split the objects
        if c2 is None:
            c2 = _postpose(c, _verb_of(c[_lead(c):])[0])
        else:
            moved += 1
        if cond and c2 and c2[0] not in ("to", "agar", "warna", "nahi", "phir") and rng.random() < 0.7:
            c2 = ["to"] + c2                         # "agar X fail ho, to warning log karo"
        cond = bool(c) and c[0] == "agar" and sep == ","
        out += c2 + ([sep] if sep else [])
    s = " ".join(out)
    for rx, reps in WORDS:
        s = _sub(rx, reps, s, rng)
    s = re.sub(r"\s+([,.;:!?)])", r"\1", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,")
    s = re.sub(r"\b(me|se|ko|aur|par|ya) \1\b", r"\1", s)                      # "me me", "aur aur"
    if BROKEN.search(PH.sub(" X ", s)):                 # word-by-word leftovers no speaker would write
        return None
    if not moved and len(HINDI.findall(PH.sub(" ", s))) < 4:
        return None
    s = s.rstrip(".,; ")
    s = rng.choice(HING_WRAP).format(r=s)
    if s[-1:].isalnum() and rng.random() < 0.35:
        s += "."
    if rng.random() < 0.5 and s[:1].isalpha():
        s = s[0].upper() + s[1:]
    return s


# --------------------------------------------------------------------------------------------------- casual

TYPO_GUARD = re.compile("|".join(MEANING.values()) + r"|\b(delete|remove|move|archive|copy|zip|email|send|mail)\b")


def _safe_typo(text, rng, protect=()):
    """gen_targeted.typo, but never on a meaning word, a delete / move word or a word of a flow literal (masked
    literals are not letters anyway)."""
    words = text.split(" ")
    hold = {}
    for k, w in enumerate(words):
        if TYPO_GUARD.search(w.lower()) or re.sub(r"\W", "", w.lower()) in protect:
            hold[k] = w
            words[k] = f"⟦h{k}⟧"
    t = typo(" ".join(words), rng)
    out = t.split(" ")
    if len(out) != len(words):
        return text
    for k, w in hold.items():
        out[k] = w
    return " ".join(out)


def casual(masked, rng, protect=()):
    t = _lower_unmasked(strip_opening(masked))
    t = re.sub(r"^please\s+|^kindly\s+", "", t)
    for rx, reps, p in CASUAL_SUBS:
        t = _sub(rx, reps, t, rng, p)
    t = re.sub(r"\s{2,}", " ", t).strip().rstrip(".")
    t = re.sub(r"\. (\w)", lambda m: (". " if rng.random() < 0.5 else ", ") + m.group(1), t)
    t = rng.choice(CASUAL_WRAP).format(r=t)
    if rng.random() < 0.6:
        t = _safe_typo(t, rng, protect)
    return t


# --------------------------------------------------------------------------------------------------- checking

class Gate:
    """The checks a reworded record must pass (the flow is never changed)."""

    def __init__(self, catalog, schema, guard=True):
        self.checker = Checker(catalog, schema)
        import gen_dataflow
        import compose_flows
        self.strict = gen_dataflow.StrictCheck(self.checker.cat)
        self.nob = compose_flows._NoBuilder()
        self.guard = LeakGuard() if guard else None
        self.why = Counter()

    def flow_ok(self, flow):
        return not self.checker.problems(flow)

    def problems(self, orig, new, flow, lits):
        p = []
        for lit in lits:                # ordinary words (COMMON) are left to the strict check's literal rule
            if lit.lower() not in COMMON and lit in orig and lit not in new:
                p.append(f"literal lost: {lit}")
        if p:
            return p
        sp = self.strict.problems(new, flow, self.nob)
        if sp:
            return ["strict: " + sp[0]]
        if GROUND is not None:
            before = {(k, w, v) for k, w, _, v in GROUND.check_record({"kind": "flow", "request": orig, "flow": flow})}
            after = {(k, w, v) for k, w, _, v in GROUND.check_record({"kind": "flow", "request": new, "flow": flow})}
            if after - before:
                return ["grounding: " + str(sorted(after - before)[0])[:120]]
        if self.guard is not None and self.guard.leaks(new):
            return ["close to a test request"]
        return []


def reword_one(rec, mode, rng, gate, tries=3):
    """(new request, why-not) for one record in 'hinglish' / 'casual' mode."""
    req, flow = rec["request"], rec["flow"]
    lits = flow_literals(flow)
    masked, keep = mask(req, lits)
    all_lits = flow_literals(flow, drop_common=False)
    keep_lits = {x for x in all_lits if x.lower() in req.lower()}
    protect = {w.lower() for x in all_lits for w in re.findall(r"\w+", x)}
    last = "no rule applied"
    for _ in range(tries):
        out = hinglish(masked, rng, keep) if mode == "hinglish" else casual(masked, rng, protect)
        if out is None:
            last = "no rule applied"
            continue
        lost = meaning_lost(masked, out)
        if lost:
            last = "meaning lost: " + ",".join(lost)
            continue
        if PH.sub("", out).count("⟦") or len(PH.findall(out)) != len(set(PH.findall(out))) or \
                sorted(PH.findall(out), key=int) != [str(i) for i in range(len(keep))]:
            last = "literal mask broken"
            continue
        new = re.sub(r"\s+", " ", unmask(out, keep)).strip()
        if new.lower() == req.lower():
            last = "unchanged"
            continue
        if mode == "hinglish" and not is_hinglish(new):
            last = "not hinglish enough"
            continue
        probs = gate.problems(req, new, flow, keep_lits)
        if probs:
            last = probs[0].split(":")[0]
            continue
        return new, None
    return None, last


HING_MAX_CHARS = 200          # longer requests come out as rough word-by-word mixing: those get the casual rewrite


def hinglish_text(text, rng, lits=(), max_chars=HING_MAX_CHARS, tries=3):
    """A free text (no flow record) reworded into Hinglish, or None: the given literals (and every PROTECT_RES /
    capitalised span) masked and put back verbatim, the meaning guard held, every literal of the original still in
    it. max_chars: longer texts are not reworded (the default keeps run()'s 200-character rule); None lifts the limit,
    only for a caller that asks (round 3 G2's long Hinglish split requests, request_grammar.py)."""
    if max_chars is not None and len(text) > max_chars:
        return None
    lits = {x: False for x in lits} if not isinstance(lits, dict) else lits
    masked, keep = mask(text, lits)
    for _ in range(tries):
        out = hinglish(masked, rng, keep)
        if out is None or meaning_lost(masked, out):
            continue
        if PH.sub("", out).count("⟦") or sorted(PH.findall(out), key=int) != [str(i) for i in range(len(keep))]:
            continue
        new = re.sub(r"\s+", " ", unmask(out, keep)).strip()
        if new.lower() == text.lower() or not is_hinglish(new):
            continue
        if any(x in text and x not in new for x in lits):
            continue
        return new
    return None


def run(records, n, seed, share, gate, log=print, hing_max=HING_MAX_CHARS):
    """Reword up to n records (each source record at most once); about `share` of them Hinglish, the rest casual. A
    record whose Hinglish rewrite fails every check falls back to the casual one."""
    rng = random.Random(seed)
    pool = [r for r in records if r.get("kind", "flow") == "flow" and isinstance(r.get("flow"), dict)
            and isinstance(r.get("request"), str) and not is_hinglish(r["request"])]
    rng.shuffle(pool)
    out, seen, made, why, tried = [], set(), Counter(), Counter(), 0
    examples = []
    for rec in pool:
        if len(out) >= n:
            break
        if not gate.flow_ok(rec["flow"]):
            why["flow fails the checker"] += 1
            continue
        tried += 1
        want_h = made["hinglish"] < share * (len(out) + 1) and len(rec["request"]) <= hing_max
        modes = ["hinglish", "casual"] if want_h else ["casual"]
        for mode in modes:
            new, bad = reword_one(rec, mode, rng, gate)
            if new is None:
                why[f"{mode}: {bad}"] += 1
                continue
            if new.lower() in seen:
                why[f"{mode}: same request"] += 1
                continue
            seen.add(new.lower())
            made[mode] += 1
            out.append({"kind": "flow", "request": new, "flow": rec["flow"],
                        "source": str(rec.get("source") or "") + SUFFIX})
            examples.append((mode, rec["request"], new))
            break
    log(f"pool {len(pool)} (Hinglish originals and clarify rows skipped), tried {tried}, kept {len(out)} "
        f"({len(out) / max(tried, 1):.1%}); hinglish {made['hinglish']}, casual {made['casual']}")
    return out, {"tried": tried, "made": dict(made), "why": dict(why), "examples": examples}


def main(argv=None):
    root = HERE.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hinglish-share", type=float, default=0.4)
    ap.add_argument("--catalog", default=str(root / "data" / "catalog" / "catalog.jsonl"))
    ap.add_argument("--schema", default=os.environ.get("OOA_SCHEMA") or
                    str(root / "platform" / "contracts" / "flow-schema" / "flow.v1.json"))
    ap.add_argument("--hinglish-max-chars", type=int, default=HING_MAX_CHARS)
    ap.add_argument("--examples", type=int, default=0, help="print K random before / after pairs")
    a = ap.parse_args(argv)
    recs = [json.loads(x) for x in open(a.records, encoding="utf-8") if x.strip()]
    gate = Gate(a.catalog, a.schema)
    rows, rep = run(recs, a.n, a.seed, a.hinglish_share, gate, hing_max=a.hinglish_max_chars)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} to {a.out}")
    print("rejected:", json.dumps(dict(Counter(rep["why"]).most_common()), indent=1))
    if a.examples:
        for mode, b, c in random.Random(a.seed).sample(rep["examples"], min(a.examples, len(rep["examples"]))):
            print(f"[{mode}]\n  - {b}\n  + {c}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
