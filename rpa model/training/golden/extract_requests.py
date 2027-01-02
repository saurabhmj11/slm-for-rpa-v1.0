"""clean/<src>.jsonl -> requests.jsonl: office-automation requests, scrubbed, deduplicated and tagged.

    python training/golden/extract_requests.py                     # $OOA_GOLDEN_DIR/clean -> $OOA_GOLDEN_DIR/requests.jsonl
    python training/golden/extract_requests.py --clean C --out R.jsonl --catalog data/catalog/catalog.jsonl

Steps, all rule-based (no model writes or rewrites anything):
  1. scrub   e-mail addresses, phone numbers, credentials / keys / tokens and personal names become placeholders
             (<EMAIL>, <PHONE>, <SECRET>, <NAME>); author names of the sources are scrubbed from the text too (they
             stay only in the attribution fields)
  2. keep    office-automation rows: 3+ search terms, mostly English, and (for `relevance: keywords` sources) an
             office noun plus an action verb
  3. dedupe  on a normalized text key; a duplicate is merged into the first row (its src_id goes to `dupes`), and
             the kept row becomes eval_only / sa when any duplicate was (so nothing eval-only can leak to training)
  4. tag     family (a dataflow_families module), format words, operation words, verbs, literals, clauses and
             clause count (ooa_format.request_clauses), and BM25 candidate actions (retrieval.ActionIndex) when a
             catalog is given

Output row (one JSON object per line):
  id, text, src, src_id, url, author, author_url, license, license_sa, eval_only, group, split, created, edited,
  family, families, format_words, op_words, verbs, literals, clauses, clause_count, top_actions, scrubbed, dupes
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import golden_common as C  # noqa: E402
import ooa_format  # noqa: E402
import retrieval  # noqa: E402

# ------------------------------------------------------------------------------------------------------- scrubbing
EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
SPOKEN_EMAIL = re.compile(r"\b[a-z0-9._]+(?:\s+dot\s+[a-z0-9]+)*\s+at\s+[a-z0-9]+(?:\s+dot\s+[a-z0-9]+)*\s+dot\s+"
                          r"(?:com|org|net|edu|gov|in|co|uk|io)\b", re.I)
URL_CRED = re.compile(r"\b([a-z][a-z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@", re.I)
SECRET_KV = re.compile(r"\b((?:password|passwd|pwd|pass|api[ _-]?key|apikey|secret|token|access[ _-]?key|"
                       r"client[ _-]?secret|auth)\s*(?:[:=]|\bis\b)\s*)(['\"]?)[^\s'\",;]{3,}\2", re.I)
SECRET_QUOTED = re.compile(r"\b((?:password|passwd|pwd|passcode|pin|api[ _-]?key|token|secret)\s+)(['\"])[^'\"\s]{2,}\2", re.I)
BEARER = re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{12,}", re.I)
AWS_KEY = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
LONG_TOKEN = re.compile(r"(?<![\w/.])(?=[A-Za-z0-9_\-]{32,}(?![\w/.]))(?=[A-Za-z_\-]*\d)(?=[\d_\-]*[A-Za-z])"
                        r"[A-Za-z0-9_\-]{32,}")
PHONE = re.compile(r"(?<![\w/.-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\d{2,5}(?:[\s.-]\d{2,5}){1,4}(?![\w/-])"
                   r"|(?<![\w/.-])\+?\d{10,13}(?![\w/-])")
DATE_LIKE = re.compile(r"^\d{4}[-./]\d{1,2}[-./]\d{1,2}(?:\D|$)|^\d{1,2}[-./]\d{1,2}[-./]\d{2,4}(?:\D|$)")
HONORIFIC = re.compile(r"\b((?i:mr|mrs|ms|dr|prof|madam|mister))(\.?\s+)([A-Za-z][a-z'-]+)")
GREETING = re.compile(r"^(\s*(?:hi|hello|hey|dear)\s+)([A-Z][a-z'-]+)\b")
SIGNOFF = re.compile(r"\b((?:thanks|thank you|regards|cheers|best|sincerely)[,!.]?\s+)([A-Z][a-z'-]+)\s*[.!]?\s*$")
MY_NAME = re.compile(r"\b(my name is\s+|i am called\s+|this is\s+(?=[A-Z][a-z]+\s+(?:from|here)\b))([A-Z]?[a-z'-]+)", re.I)
HANDLE = re.compile(r"(?<![\w.@>/:])@([A-Za-z][A-Za-z0-9_]{2,})\b(?!\s*\()")
PERSON_CTX = (r"(?:e-?mail|mail|message|text|call|tell|ask|remind|cc|bcc|ping|notify|invite|meet(?:ing)? with|"
              r"forward (?:it|this|that|them) to|send (?:it|this|that|them|an? (?:e-?mail|mail|message|note|invite|"
              r"reminder)) to|reply to|share (?:it|this|that) with|from|to|with|and)")
CTX_CAP = re.compile(r"\b(" + PERSON_CTX + r")\s+([A-Z][a-z-]+)\b")
CTX_ANY = re.compile(r"\b((?i:" + PERSON_CTX + r"))\s+([A-Za-z][a-z-]+)\b")
ANY_FIRST = re.compile(r"(?<![\w<@`.])([A-Za-z][a-z-]+)\b")
PLACE_BEFORE = re.compile(r"(?:\b(?:san|santa|st|saint|lake|mount|mt|port|fort|new|cape|el|la|los|las)\.?\s+)$", re.I)
SURNAME_AFTER = re.compile(r"<NAME>((?:\s+(?:[A-Z][a-z]+(?:-[A-Z][a-z]+)?|(?:van|von|de|di|da|del|le)\b))+)")
# common first names (whole word, after a person verb); words that are also ordinary nouns or months are left out
FIRST_NAMES = set("""
aaron abby adam adrian aisha alan albert alex alexander alice alicia amanda amit amy ana andrea andrew angela
anil anita ankit ann anna anne anthony anuj arjun arun ashley barbara ben benjamin beth betty bob brandon brian
brittany bruce carl carlos caroline catherine charles charlie chris christina christine christopher cindy
claire craig cynthia dan daniel danielle david deborah debra deepak denise dennis diana diane donald donna dorothy
doug douglas dylan edward elizabeth ellen emily emma eric erica erin ethan evelyn gary george gloria
gregory hannah harry heather helen henry ian isabella jacob james jane janet jason jeff jeffrey jennifer jenny
jeremy jerry jessica jim joan joe john jonathan jose joseph joshua joyce juan judith judy julia julie justin
karen kate katherine kathleen kathy kavya keith kelly kenneth kevin kim kimberly kyle larry laura lauren lawrence
linda lisa liz lori lucy luis manoj margaret maria marie marilyn martha martin mary matt matthew
megan melissa michael michelle mike mohammed mohit monica nancy natalie nathan neha nicholas nicole nikhil noah
olivia pamela patricia patrick paul peter philip pooja priya rachel rahul raj rajesh ralph randy raymond rebecca
richard rick rita robert roger ronald roy russell ruth ryan sam samantha samuel sandra sara sarah scott sean
sharon shirley simon sophia stephanie stephen steve steven susan tanya teresa terry thomas tim timothy tina todd
tom tony tyler vijay vikram vincent walter wayne william zachary
""".split())
NOT_NAMES = set("""
excel word outlook gmail teams slack sharepoint onedrive google microsoft office windows linux mac apple python vba
sql pdf csv json xml html http https api uipath power automate zapier chrome firefox edge drive dropbox box sap
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september
october november december i the a an all my our your their his her this that these those it them me us him everyone
everybody someone team boss manager finance hr sales support it admin ftp sftp ssh excel's azure aws jira trello
asana zoom skype libreoffice calc writer impress thunderbird vlc gimp ubuntu bash powershell cmd notepad acrobat
access project visio forms flow dynamics paint dos store edge
""".split())


def namey(word, strict=False):
    """Could word be a personal name here? Never a product / weekday / pronoun; strict: must be a known first name
    (lowercase text) or capitalized."""
    lw = word.lower()
    if lw in NOT_NAMES or len(lw) < 2:
        return False
    return lw in FIRST_NAMES or (not strict and word[:1].isupper())


def _name_set(names, vocab=()):
    """Author names safe to scrub as whole words: 4+ characters, not a product word, and (for a one-word name) not
    an ordinary word of the vocabulary or an office noun / verb ("Data", "Macro" stay)."""
    out = set()
    for n in names or ():
        for part in re.split(r"\s*,\s*", str(n or "")):
            part = part.strip()
            if len(part) < 4 or part.lower() in NOT_NAMES or part.isdigit():
                continue
            if " " not in part and (part.lower() in vocab or OFFICE_NOUNS.fullmatch(part) or ACTION_VERBS.fullmatch(part)):
                continue
            out.add(part)
    return out


_NAMES_RX = {}


def _names_rx(names):
    """One pattern for a set of author names (longest first, whole words), built once per set: a pattern per name
    per row made a 30,000-row run with 5,000 authors take hours."""
    if not names:
        return None
    rx = _NAMES_RX.get(names)
    if rx is None:
        alt = "|".join(re.escape(n) for n in sorted(names, key=lambda n: (-len(n), n)))
        rx = _NAMES_RX[names] = re.compile(r"(?<![\w@])(?:" + alt + r")(?!\w)")
        if len(_NAMES_RX) > 8:
            _NAMES_RX.pop(next(iter(_NAMES_RX)))
    return rx


def scrub(text, names=(), vocab=()):
    """(text with personal data replaced by placeholders, sorted list of placeholder kinds used)."""
    kinds = set()
    t = str(text or "")

    def sub(rx, repl, kind, s):
        new, n = rx.subn(repl, s)
        if n:
            kinds.add(kind)
        return new

    t = sub(URL_CRED, r"\1<SECRET>@", "SECRET", t)
    t = sub(EMAIL, "<EMAIL>", "EMAIL", t)
    t = sub(SPOKEN_EMAIL, "<EMAIL>", "EMAIL", t)
    t = sub(BEARER, r"\1 <SECRET>", "SECRET", t)
    t = sub(AWS_KEY, "<SECRET>", "SECRET", t)
    t = sub(SECRET_KV, r"\1<SECRET>", "SECRET", t)
    t = sub(SECRET_QUOTED, r"\1\2<SECRET>\2", "SECRET", t)
    t = sub(LONG_TOKEN, "<SECRET>", "SECRET", t)

    def phone(m):
        s = m.group(0)
        digits = sum(ch.isdigit() for ch in s)
        nxt = m.string[m.end():m.end() + 1]
        if digits < 10 or digits > 15 or DATE_LIKE.match(s.strip()) or nxt == ":":
            return s
        kinds.add("PHONE")
        return "<PHONE>"
    t = PHONE.sub(phone, t)

    rx = _names_rx(frozenset(names if isinstance(names, set) else _name_set(names, vocab)))
    if rx is not None:                            # source author names never stay in a request
        t = sub(rx, "<NAME>", "NAME", t)

    def named(m, keep, word, strict=False):
        if not namey(m.group(word), strict):
            return m.group(0)
        kinds.add("NAME")
        return keep(m) + "<NAME>"
    t = HONORIFIC.sub(lambda m: named(m, lambda m: m.group(1) + m.group(2), 3, strict=m.group(1).lower() == "ms"
                                      and not m.group(3)[:1].isupper()), t)
    t = GREETING.sub(lambda m: named(m, lambda m: m.group(1), 2), t)
    t = SIGNOFF.sub(lambda m: named(m, lambda m: m.group(1), 2), t)
    t = MY_NAME.sub(lambda m: named(m, lambda m: m.group(1), 2), t)
    t = sub(HANDLE, "@<NAME>", "NAME", t)

    def ctx(m, need_known):
        w = m.group(2)
        lw = w.lower()
        if lw in NOT_NAMES or (need_known and lw not in FIRST_NAMES):
            return m.group(0)
        if not need_known and lw not in FIRST_NAMES and m.group(1).lower() in ("from", "to", "with", "and"):
            return m.group(0)        # "to Excel", "from Sales": capitalized words after a bare preposition need the list
        kinds.add("NAME")
        return f"{m.group(1)} <NAME>"

    def anywhere(m):
        if m.group(1).lower() not in FIRST_NAMES or m.group(1).lower() in NOT_NAMES \
                or PLACE_BEFORE.search(m.string[max(0, m.start() - 12):m.start()]):
            return m.group(0)
        kinds.add("NAME")
        return "<NAME>"
    t = CTX_CAP.sub(lambda m: ctx(m, False), t)
    t = CTX_ANY.sub(lambda m: ctx(m, True), t)
    t = ANY_FIRST.sub(anywhere, t)
    def surname(m):                                               # "<NAME> Smith" / "<NAME> di Resta" -> "<NAME>"
        words = m.group(1).split()
        keep = []
        for w in words:
            if w.lower() in NOT_NAMES or w.lower() in retrieval.STOP:
                break
            keep.append(w)
        rest = m.group(1)
        for w in keep:
            rest = rest.split(w, 1)[1]
        return "<NAME>" + rest if keep else m.group(0)
    t = SURNAME_AFTER.sub(surname, t)
    t = re.sub(r"<NAME>(?:\s+<NAME>)+", "<NAME>", t)
    return t, sorted(kinds)


# ------------------------------------------------------------------------------------------------------- relevance
OFFICE_NOUNS = re.compile(r"\b(?:excel|xlsx?|xlsm|csv|spreadsheets?|worksheets?|workbooks?|sheets?|cells?|columns?|"
                          r"rows?|tables?|pdfs?|docx?|word (?:document|doc|file)s?|documents?|e-?mails?|mails?|"
                          r"inbox|outlook|gmail|attachments?|folders?|director(?:y|ies)|files?|zip|archives?|"
                          r"calendar|meetings?|invites?|appointments?|events?|database|sql|query|queries|records?|"
                          r"https?|api|rest|urls?|websites?|web ?pages?|browser|downloads?|uploads?|s?ftp|sharepoint|"
                          r"onedrive|teams|slack|json|xml|reports?|invoices?|txt|text files?|images?|printers?|"
                          r"schedule|forms?|macros?|vba|clipboard|screenshots?|messages?|reminders?|contacts?|"
                          r"orders?|customers?|payments?|employees?|invoices?|"
                          r"powerpoint|slides?|presentations?|workflows?|backups?)\b", re.I)
ACTION_VERBS = re.compile(r"\b(?:read|write|copy|copies|move|send|sent|extract|convert|merge|join|combine|save|open|"
                          r"close|export|import|download|upload|filter|sort|delete|remove|rename|create|update|insert|"
                          r"add|append|parse|split|compare|attach|print|schedule|loop|iterate|find|search|list|zip|"
                          r"unzip|compress|email|e-mail|mail|fill|generate|scrape|click|log ?in|fetch|get|set|change|"
                          r"replace|count|sum|calculate|compute|format|check|notify|remind|forward|reply|archive|"
                          r"back ?up|sync|publish|post|run|automate|trigger|refresh|look ?up|match|highlight|transfer|"
                          r"collect|process|retry|wait|repeat|load|store|show|display|tell|set up|book|cancel|"
                          r"query|select|return|give|put|make|change|clean|dedupe|remove duplicates|link|share|"
                          r"post|call|receive|handle|approve|track|monitor|watch|record)\w*\b", re.I)
ASCII_SHARE = 0.9
MIN_TERMS = 3
MAX_CHARS = 1500


def relevant(text, mode="keywords"):
    """(keep?, reason) for office-automation relevance."""
    if len(retrieval.tokens(text)) < MIN_TERMS:
        return False, "too_short"
    if len(text) > MAX_CHARS:
        return False, "too_long"
    letters = [ch for ch in text if ch.isalpha()]
    if letters and sum(ch.isascii() for ch in letters) / len(letters) < ASCII_SHARE:
        return False, "not_english"
    if mode == "all":
        return True, ""
    if not OFFICE_NOUNS.search(text):
        return False, "no_office_noun"
    if not ACTION_VERBS.search(text):
        return False, "no_action_verb"
    return True, ""


# ------------------------------------------------------------------------------------------------------- tagging
FORMAT_WORDS = [
    ("csv", r"\bcsv\b|\.csv\b|comma[- ]separated"),
    ("xlsx", r"\bexcel\b|\.xlsx?\b|\bxlsx?\b|\bxlsm\b|spreadsheet|workbook|worksheet"),
    ("json", r"\bjson\b"),
    ("xml", r"\bxml\b"),
    ("pdf", r"\bpdfs?\b"),
    ("docx", r"\bdocx\b|\.docx?\b|\bword (?:document|doc|file)s?\b|\bms word\b"),
    ("txt", r"\btxt\b|\.txt\b|\btext files?\b|plain text"),
    ("zip", r"\bzip(?:ped|s)?\b|\bunzip\w*\b|\.zip\b|\btar\b|\bgzip\b|\b7z\b|\barchive\b"),
    ("html", r"\bhtml?\b|\bweb ?pages?\b"),
    ("yaml", r"\bya?ml\b"),
    ("sql", r"\bsql\b|\bdatabase\b|\bsqlite\b|\bpostgres\w*\b|\bmysql\b"),
    ("image", r"\bpng\b|\bjpe?g\b|\bimages?\b|\bscreenshots?\b"),
    ("pptx", r"\bpowerpoint\b|\bpptx?\b"),
]
FORMAT_RX = [(k, re.compile(v, re.I)) for k, v in FORMAT_WORDS]
OP_WORDS = [("merge", r"\bmerg\w*"), ("join", r"\bjoin\w*"), ("concat", r"\bconcat\w*"), ("combine", r"\bcombin\w*"),
            ("append", r"\bappend\w*"), ("split", r"\bsplit\w*"), ("union", r"\bunion\b"),
            ("lookup", r"\bv?look ?up\w*|\bxlookup\b"), ("pivot", r"\bpivot\w*"),
            ("dedupe", r"\bdedup\w*|\bduplicates?\b"), ("sort", r"\bsort\w*"), ("filter", r"\bfilter\w*"),
            ("group", r"\bgroup(?:ed|ing)? by\b|\bsubtotal\w*"), ("transpose", r"\btranspos\w*")]
OP_RX = [(k, re.compile(v, re.I)) for k, v in OP_WORDS]
FAMILY_FAMILIES = sorted(p.stem for p in (HERE.parent / "dataflow_families").glob("*.py")
                         if not p.stem.startswith("_") and p.stem not in ("format_phrases",))
FAMILY_RULES = [
    ("email_flows", r"\be-?mails?\b|\bmails?\b|\binbox\b|\boutlook\b|\bgmail\b|\battachments?\b|\breply\b|\bforward\b|\bsend\b.*\bto\b"),
    ("tables", r"\bexcel\b|\bcsv\b|\bspreadsheets?\b|\bworkbooks?\b|\bworksheets?\b|\bsheets?\b|\bcolumns?\b|\btables?\b|"
               r"\bpivot\b|\bvlookup\b|\bcells?\b"),
    ("row_actions", r"\b(?:each|every|per) (?:row|record|line|entry|customer|employee)\b|\bfor each row\b"),
    ("docflow", r"\bpdfs?\b|\bword (?:document|doc|file)s?\b|\bdocx\b|\binvoices?\b|\breceipts?\b|\bocr\b|\bscanned\b"),
    ("browser_flows", r"\bbrowser\b|\bwebsite\b|\bweb ?pages?\b|\bclick\b|\blog ?in\b|\bsign ?in\b|\bscrap\w+\b|\bchrome\b|\bfirefox\b"),
    ("web_rest_db", r"\bhttps?\b|\bapi\b|\brest\b|\bendpoint\b|\bjson\b|\bsql\b|\bdatabase\b|\bquery\b|\bs?ftp\b|\burl\b|"
                    r"\bdownload\b|\bupload\b|\bhow many\b|\bwhat is the\b|\blist (?:all|the)\b"),
    ("files_age", r"\bolder than\b|\bdays? old\b|\bclean ?up\b|\bbackup\b|\bback up\b|\bzip\b|\barchive\b|\bcompress\b"),
    ("files_loops", r"\bfiles?\b|\bfolders?\b|\bdirector(?:y|ies)\b|\brename\b|\bcopy\b|\bmove\b|\bdelete\b"),
    ("regex_backup", r"\bregex\w*\b|\bregular expressions?\b|\bwildcards?\b"),
    ("retry_wait", r"\bretry\b|\btry again\b|\bwait\b|\btimeout\b|\buntil\b|\berror\b|\bexception\b|\bcatch\b|\bfail\w*\b"),
    ("processes", r"\bprocess(?:es)?\b|\bapprov\w+\b|\bonboard\w*\b|\bworkflow\b|\bschedul\w+\b|\bevery (?:day|week|month|morning)\b"),
]
FAMILY_RX = [(k, re.compile(v, re.I)) for k, v in FAMILY_RULES if k in FAMILY_FAMILIES]
LITERAL_RX = [re.compile(r"\b[A-Za-z]:\\[^\s,;\"']+"), re.compile(r"(?<![\w:])(?:~|\.{1,2})?/(?:[\w.-]+/)+[\w.-]*"),
              re.compile(r"\bhttps?://[^\s\"'<>)]+"), re.compile(r"\b[\w-]+\.(?:csv|xlsx?|json|xml|pdf|docx?|txt|zip|png|jpe?g|pptx?)\b", re.I),
              re.compile(r"\"[^\"]{1,60}\"|“[^”]{1,60}”|'[^'\s][^']{0,58}[^'\s]'"), re.compile(r"<(?:EMAIL|PHONE|NAME|SECRET)>")]


def format_words(text):
    return [k for k, rx in FORMAT_RX if rx.search(text)]


def op_words(text):
    return [k for k, rx in OP_RX if rx.search(text)]


def verbs(text):
    return sorted({m.group(0).lower() for m in ACTION_VERBS.finditer(text)})


def literals(text):
    out = []
    for rx in LITERAL_RX:
        for m in rx.finditer(text):
            s = m.group(0).strip(" .,")
            if s and s not in out:
                out.append(s)
    return out[:20]


def families(text):
    """Matched dataflow_families modules, strongest first (number of distinct cue hits); [] when none."""
    sc = []
    for k, rx in FAMILY_RX:
        n = len({m.group(0).lower() for m in rx.finditer(text)})
        if n:
            sc.append((n, k))
    return [k for n, k in sorted(sc, key=lambda x: (-x[0], [f for f, _ in FAMILY_RULES].index(x[1])))]


def clauses(text):
    cl = ooa_format.request_clauses(text)
    return cl, max(1, len(cl))


NORM = re.compile(r"[^a-z0-9<>]+")


def norm_key(text):
    return NORM.sub(" ", text.lower()).strip()


def load_catalog(path):
    if not path or not Path(path).is_file():
        return None
    return retrieval.ActionIndex(C.read_jsonl(path))


# ------------------------------------------------------------------------------------------------------- pipeline

def extract(rows, cfg, index=None, k=3, log=print):
    """(request rows, Counter of drop reasons) from clean rows (all sources together, in order)."""
    sources = cfg["sources"]
    vocab = set()
    if index is not None:
        for e in index.entries:
            vocab.update(w.lower() for w in re.findall(r"[A-Za-z]+", f"{e.get('name', '')} {e.get('description', '')}"))
    names = _name_set({r.get("author") for r in rows if r.get("author")}, vocab)
    why = Counter()
    by_key, out = {}, []
    for r in rows:
        mode = (sources.get(r["src"]) or {}).get("relevance", "keywords")
        text, kinds = scrub(r["text"], names)
        ok, reason = relevant(text, mode)
        if not ok:
            why[f"{r['src']}:{reason}"] += 1
            continue
        key = norm_key(text)
        if key in by_key:
            keep = by_key[key]
            keep["dupes"].append(f"{r['src']}:{r['src_id']}")
            keep["eval_only"] = keep["eval_only"] or bool(r.get("eval_only"))
            keep["license_sa"] = keep["license_sa"] or bool(r.get("sa"))
            why[f"{r['src']}:duplicate"] += 1
            continue
        cl, n = clauses(text)
        fams = families(text)
        hint = (sources.get(r["src"]) or {}).get("family_hint")
        if hint and hint not in fams:
            fams.append(hint)
        req = dict(
            id="g-" + hashlib.sha1(f"{r['src']}:{r['src_id']}".encode("utf-8")).hexdigest()[:12],
            text=text, src=r["src"], src_id=r["src_id"], url=r.get("url"), author=r.get("author"),
            author_url=r.get("author_url"), license=r.get("license"), license_sa=bool(r.get("sa")),
            eval_only=bool(r.get("eval_only")), group=r.get("group"), split=r.get("split"),
            created=r.get("created"), edited=r.get("edited"),
            family=fams[0] if fams else "other", families=fams, format_words=format_words(text),
            op_words=op_words(text), verbs=verbs(text), literals=literals(text), clauses=cl, clause_count=n,
            top_actions=[e["id"] for e in index.search(text, k)] if index is not None else [],
            scrubbed=kinds, dupes=[])
        by_key[key] = req
        out.append(req)
    return out, why


def run(clean, out, catalog=None, cfg=None, only=None, log=print):
    cfg = cfg or C.load_sources()
    clean = Path(clean)
    rows = []
    for sid in cfg["sources"]:                        # sources.yaml order: earlier sources win duplicates
        p = clean / f"{sid}.jsonl"
        if p.is_file() and (not only or sid in only):
            rows += C.read_jsonl(p)
    index = load_catalog(catalog)
    reqs, why = extract(rows, cfg, index)
    C.write_jsonl(out, reqs)
    rep = dict(read=len(rows), kept=len(reqs), dropped=dict(sorted(why.items())),
               per_source=dict(Counter(r["src"] for r in reqs)), families=dict(Counter(r["family"] for r in reqs)),
               clause_counts=dict(Counter(r["clause_count"] for r in reqs)),
               eval_only=sum(r["eval_only"] for r in reqs), license_sa=sum(r["license_sa"] for r in reqs))
    Path(str(out) + ".report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    log(f"[extract] {len(reqs)}/{len(rows)} requests -> {out}")
    return reqs, rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", default=str(C.work_dir() / "clean"))
    ap.add_argument("--out", default=str(C.work_dir() / "requests.jsonl"))
    ap.add_argument("--catalog", default=os.environ.get("OOA_CATALOG") or str(C.REPO / "data" / "catalog" / "catalog.jsonl"))
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    only = [x.strip() for x in a.only.split(",") if x.strip()] or None
    run(a.clean, a.out, catalog=a.catalog, only=only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
