"""Data-flow training data (no LLM): multi-step flows whose steps are WIRED together, written to fix what the complex-task
test of 26 Nov 2026 measured (48 flows, none correct): loops over an unrelated input, outputs that never feed the next
step, missing conditions ("only", "if", "older than"), .xlsx / .pdf read with file/read_text, a delete aimed at the zip
or copy that was just made, retries without waits, and garbage text in args.

Every example passes TWO checks:
  1. StrictCheck (this file), on the flow as built, before anything repairs it:
     - data flow: every $name a step reads is a declared input, or was produced EARLIER (an `out`, a loop item inside
       its body, a catch's message_to inside the catch); FlowBuilder.flow's auto-declared inputs count as errors;
     - no dead outputs: every `out` target is read later (or is a flow output);
     - loops go over a List / Table that an earlier step produced (never over a bare input), with the right iterator,
       and the loop item is used in the body;
     - a Table / List argument gets a variable whose producer made that type (no List into datatable/filter);
     - right reader for the file type (xlsx -> excel/open + get_all_cells, csv -> csv/read, pdf -> pdf/extract_text or
       OCR, txt -> file/read_text), using the extension carried by inputs, file/list patterns and loop items;
     - destructive steps: delete / move only when the request says so, and never aimed at what a copy / move / zip /
       download step just produced;
     - literal values (column names, words searched for, days, amounts, file patterns, cells) appear in the request;
     - the request leaks no action ids or JSON.
  2. gen_targeted.Checker (repair + ooa_reward.problems == []), as for every other generator.

Families live in training/dataflow_families/*.py, each exposing FAMILIES = {name: (fn, weight)}; fn(B, rng) returns
(request, flow) or None, where B() gives a StrictBuilder (a FlowBuilder with inp(..., ext=), retry(), table/list helpers).

Writes NEUTRAL records: {"kind": "flow", "request": str, "flow": obj, "source": "dataflow:<family>"}.

Usage:
  python gen_dataflow.py CATALOG.jsonl SCHEMA.json OUT.jsonl [n=6000] [seed=26]          all families
  python gen_dataflow.py CATALOG.jsonl SCHEMA.json OUT.jsonl 200 1 --only excel_tables   one module (for testing)
  python gen_dataflow.py ... --report                                                     per-family stats + rejects
"""
import importlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ooa_reward as R                                                      # noqa: E402
from gen_targeted import (FlowBuilder, Checker, LeakGuard, style, pick, write_jsonl, flow_record,  # noqa: E402,F401
                          snake, fsnake, person, FOLDERS, PEOPLE, THINGS, COLS, DAYS)

# the model repo (slm-for-rpa) has a grounding gate: a flow hard-codes only details its request gives. When its
# modules are present (training/grounding_check.py, fix_grounding.py), every example is fixed by it or dropped.
try:
    import grounding_check as GROUND                                             # noqa: E402
    import fix_grounding as GFIX                                                 # noqa: E402
except ImportError:
    GROUND = GFIX = None

# ------------------------------------------------------------------------------------------------------ the builder

READERS = {  # reader action -> path arg, the extensions it may read
    "ooa.file/read_text": ("path", {"txt", "log", "json", "xml", "md", "html", "htm", "ini", "cfg"}),
    "ooa.csv/read": ("path", {"csv", "tsv"}),
    "ooa.excel/open": ("path", {"xlsx", "xls", "xlsm", "csv"}),
    "ooa.pdf/extract_text": ("path", {"pdf"}),
    "ooa.pdf/extract_tables": ("path", {"pdf"}),
    "ooa.pdf/read_text_ocr": ("path", {"pdf", "png", "jpg", "jpeg", "tif", "tiff"}),
    "ooa.word/open": ("path", {"docx", "doc"}),
}
PRODUCES_NEW_FILE = {"ooa.file/copy", "ooa.file/move", "ooa.file/zip", "ooa.browser/download", "ooa.browser/download_url",
                     "ooa.rest/download_file", "ooa.datatable/write_to_file", "ooa.excel/save_as", "ooa.file/unzip",
                     "ooa.email/save_attachments", "ooa.email/save_all_attachments", "ooa.pdf/merge"}
DESTRUCTIVE = {"ooa.file/delete": ("path",), "ooa.file/move": ("source",), "ooa.folder/delete": ("path",),
               "ooa.email/delete": ("id",)}
DELETE_WORDS = re.compile(r"\b(delete|deletes|deleted|remove|removes|clean ?up|clear out|purge|get rid|wipe|hata|hatao|"
                          r"mita|mitao|delete kar)\b", re.I)
MOVE_WORDS = re.compile(r"\b(move|moves|moved|archive|archives|shift|put|file (?:it|them) (?:in|into)|sort|transfer|"
                        r"rakh|daal|bhej)\b", re.I)
LITERAL_KEYS = {"column", "value", "find", "days", "older_than_days", "modified_within_days", "pattern", "cell",
                "subject_contains", "from_contains", "body_contains", "sheet", "group_by", "key_columns", "name_pattern",
                "url", "count"}
FREE_TEXT_KEYS = {"message", "body", "subject", "description", "text", "level", "operator", "iterator", "unit", "format",
                  "which", "keep", "match", "descending", "header", "read", "overwrite", "append", "include_header",
                  "unread_only", "has_attachments_only", "create_folder", "remove_empty", "delimiter", "standard"}
EXT_WORDS = {"xlsx": ("xlsx", "excel", "workbook", "spreadsheet", "sheet"), "xls": ("xls", "excel"),
             "csv": ("csv",), "pdf": ("pdf",), "txt": ("txt", "text file", "text"), "docx": ("docx", "word"),
             "log": ("log",), "jpg": ("jpg", "photo", "image"), "png": ("png", "image"), "zip": ("zip",),
             "xml": ("xml",), "json": ("json",), "tmp": ("tmp", "temp"), "bak": ("bak", "backup"),
             "jpeg": ("jpeg", "jpg", "photo", "image"), "tif": ("tif", "tiff", "scan"), "html": ("html", "htm", "web page")}


SCHEDULE = re.compile(r"\b(every (morning|day|evening|night|week|weekday|monday|friday|month|hour|quarter)|"
                      r"each (morning|day|week|month)|(run|do) (it|this) (daily|weekly|monthly)|"
                      r"har (subah|din|roz|hafte|mahine)|roz (subah|sham))\b", re.I)
ONE_OF = re.compile(r"One of: ((?:`[^`]+`(?:, )?)+)")
NAMEISH = re.compile(r"^[A-Z][A-Za-z0-9]*(?: [A-Z0-9][A-Za-z0-9]*){0,3}$")      # Title Case, 1-4 words: a column / sheet
NAMEISH_SKIP_KEYS = FREE_TEXT_KEYS | {"to", "cc", "bcc", "url", "sql", "selector", "program", "arguments", "target",
                                      "source", "path", "folder", "local_path", "remote_path", "imap_host", "user",
                                      "smtp_host", "server", "database", "connection", "summaries", "values", "regex"}
# the flows build no schedule, so a request must not ask for one: drop gen_targeted's ", every morning" wording
import gen_targeted as _GT                                                       # noqa: E402
_GT.CASUAL[:] = [c for c in _GT.CASUAL if not SCHEDULE.search(c)]


def default_of(cat, action, key):
    e = cat.get(action) or {}
    return next((i.get("default") for i in e.get("inputs", []) if i["name"] == key), None)


def allowed_values(cat, action, key):
    e = cat.get(action) or {}
    for i in e.get("inputs", []):
        if i["name"] == key:
            m = ONE_OF.search(i.get("description") or "")
            return {x.lower() for x in re.findall(r"`([^`]+)`", m.group(1))} if m else None
    return None


class StrictBuilder(FlowBuilder):
    """FlowBuilder plus what StrictCheck needs: the inputs declared on purpose, the file extension each variable carries,
    and helpers for retries. Use b.inp(name, desc, typ, ext="xlsx") for a file input of a known type."""

    def __init__(self, cat):
        super().__init__(cat)
        self.declared, self.ext, self.auto = set(), {}, set()

    def inp(self, name, desc, typ="String", ext=None):
        self.declared.add(name)
        if ext:
            self.ext[name] = ext
        return super().inp(name, desc, typ)

    def s(self, action, desc, args=None, out=None, ext=None):
        """ext: the file type of what this step outputs (e.g. a download of a .csv)."""
        st = super().s(action, desc, args, out)
        pat = (args or {}).get("pattern") or (args or {}).get("name_pattern")
        if out:
            for k, v in out.items():
                if ext:
                    self.ext[v] = ext
                elif action in ("ooa.file/list", "ooa.email/save_attachments") and isinstance(pat, str):
                    m = re.match(r"^\*\.(\w+)$", pat)
                    if m:
                        self.ext[v] = m.group(1).lower()
        return st

    def loop(self, over, item, children, desc, item_type="Any", iterator="list"):
        root = over.strip("$").split(".")[0]
        if root in self.ext:
            self.ext[item] = self.ext[root]
        return super().loop(over, item, children, desc, item_type, iterator)

    def retry(self, step, max_=3, delay_ms=60000, backoff="fixed"):
        step["retry"] = {"max": max_, "backoff": backoff, "delayMs": delay_ms}
        return step

    def flow(self, name, steps, outputs=(), description=None):
        before = set(self.vars)
        f = super().flow(name, steps, outputs, description)
        self.auto = set(self.vars) - before
        return f


# ------------------------------------------------------------------------------------------------- the strict check

def _root(v):
    if not isinstance(v, str):
        return None
    m = re.fullmatch(r"\$\{?\s*([A-Za-z_]\w*)(?:[.\[][^$}]*)?\}?\$?", v.strip())
    return m.group(1) if m else None


def _ntext(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.@:/\\ -]+", " ", str(t).lower())).strip()


class StrictCheck:
    def __init__(self, cat):
        self.cat = cat
        self.why = Counter()

    def out_type(self, step, key):
        e = self.cat.get(step.get("action"), {})
        return next((o["type"] for o in e.get("outputs", []) if o["name"] == key), "Any")

    def in_type(self, action, key):
        e = self.cat.get(action, {})
        return next((i["type"] for i in e.get("inputs", []) if i["name"] == key), "Any")

    def problems(self, request, flow, b):
        p = []
        if b.auto:
            p.append(f"undeclared reads became inputs: {sorted(b.auto)}")
        if re.search(r"\booa\.\w+/|core/\w+|\{\s*\"|\$\w", request):
            p.append("request leaks ids, JSON or variables")
        if SCHEDULE.search(request) and not flow.get("triggers") and not flow.get("schedule"):
            p.append("request asks for a schedule the flow does not build")
        # catalog "One of:" values; Title Case names (columns, sheets) the request must contain word for word
        for st in R.walk(flow["steps"]):
            act = st.get("action", "")
            for k, v in (st.get("args") or {}).items():
                if isinstance(v, str) and "$" not in v:
                    ok = allowed_values(self.cat, act, k)
                    if ok and v.lower() not in ok:
                        p.append(f"{act}.{k}='{v}' is not one of {sorted(ok)}")
                    if (k not in NAMEISH_SKIP_KEYS and NAMEISH.match(v) and not act.startswith("core/")
                            and not re.fullmatch(r"[A-Z]{1,3}\d+|[A-Z]{2,7}", v)        # a cell (A1) or GET / POST
                            and str(default_of(self.cat, act, k) or "").lower() != v.lower()
                            and v.lower() not in request.lower()):
                        p.append(f"{act}.{k}='{v}' is not in the request")
        inputs = {v["name"] for v in flow["variables"] if v.get("direction") in ("input", "in_out")}
        outputs = {v["name"] for v in flow["variables"] if v.get("direction") == "output"}
        producer = {}          # var -> (step, out key)
        reads_after = defaultdict(int)
        order = []             # every step in document order, with the scope it sees

        def visit(nodes, scope):
            scope = set(scope)
            for st in nodes:
                order.append((st, frozenset(scope)))
                act = st.get("action", "")
                args = st.get("args") or {}
                if act == "core/loop":
                    over = args.get("over")
                    it = args.get("iterator")
                    r = _root(over) if over is not None else None
                    if it in ("list", "table_rows"):
                        if r is None:
                            p.append("loop has no 'over' variable")
                        elif r not in producer:
                            p.append(f"loop goes over '{r}', which no earlier step produced")
                        else:
                            t = self.out_type(*producer[r])
                            want = "List" if it == "list" else "Table"
                            if t not in (want, "Any"):
                                p.append(f"loop '{it}' over '{r}' of type {t}")
                    item = args.get("as")
                    inner = scope | {x for x in (item, args.get("index")) if x}
                    if item and not any(item in R.refs(s.get("args") or {}) or
                                        any(item in R.refs(c.get("condition")) for c in s.get("elseIf") or [])
                                        for s in R.walk(st.get("children") or [])):
                        p.append(f"loop item '{item}' is never used")
                    for ref in R.refs({k: v for k, v in args.items() if k not in ("as", "index")}):
                        if ref not in scope:
                            p.append(f"'{ref}' is read before anything produces it")
                    visit(st.get("children") or [], inner)
                    for s2 in R.walk(st.get("children") or []):      # what the body made is visible after the loop
                        for v in (s2.get("out") or {}).values():
                            scope.add(v)
                    continue
                for ref in R.refs(args):
                    if ref not in scope:
                        p.append(f"'{ref}' is read before anything produces it")
                    reads_after[ref] += 1
                for br in st.get("elseIf") or []:
                    for ref in R.refs(br.get("condition")):
                        if ref not in scope:
                            p.append(f"'{ref}' is read before anything produces it")
                        reads_after[ref] += 1
                # typed arguments
                for k, v in args.items():
                    r = _root(v)
                    if r and r in producer and isinstance(v, str) and v.strip("$") == r:
                        want, got = self.in_type(act, k), self.out_type(*producer[r])
                        if want in ("Table", "List") and got not in (want, "Any"):
                            p.append(f"{act}.{k} needs a {want} but '{r}' is a {got}")
                # reader vs file type
                if act in READERS:
                    key, ok = READERS[act]
                    r = _root(args.get(key))
                    ext = b.ext.get(r) if r else None
                    lit = args.get(key) if isinstance(args.get(key), str) and not r else None
                    if lit:
                        m = re.search(r"\.(\w+)$", lit)
                        ext = m.group(1).lower() if m else None
                    if ext and ext not in ok:
                        p.append(f"{act} reads a .{ext} file")
                # destructive steps
                if act in DESTRUCTIVE:
                    words = DELETE_WORDS if act != "ooa.file/move" else MOVE_WORDS
                    if not words.search(request):
                        p.append(f"{act} but the request does not ask for it")
                    for k in DESTRUCTIVE[act]:
                        r = _root(args.get(k))
                        if r and r in producer and producer[r][0].get("action") in PRODUCES_NEW_FILE:
                            p.append(f"{act} targets '{r}', the file a {producer[r][0]['action']} step just made")
                # writes
                for k, v in (st.get("out") or {}).items():
                    producer[v] = (st, k)
                    scope.add(v)
                if act == "core/set" and args.get("variable"):
                    scope.add(args["variable"])
                for b_ in ("children", "else"):
                    if b_ in st:
                        visit(st[b_], scope)
                for br in st.get("elseIf") or []:
                    visit(br.get("children") or [], scope)
                for c in st.get("catch") or []:
                    visit(c.get("children") or [], scope | {x for x in (c.get("message_to"), c.get("as"), c.get("line_to")) if x})
                if "finally" in st:
                    visit(st["finally"], scope)
                # names produced inside an if / try / loop body are visible after it (lenient)
                for s2 in R.walk([st]):
                    for v in (s2.get("out") or {}).values():
                        scope.add(v)
                        producer.setdefault(v, (s2, next(k for k, x in s2["out"].items() if x == v)))
            return scope

        visit(flow["steps"], inputs | {"sys", "global"})
        # dead outputs: produced but never read anywhere
        all_reads = Counter()
        for st in R.walk(flow["steps"]):
            for ref in R.refs(st.get("args") or {}):
                all_reads[ref] += 1
            for br in st.get("elseIf") or []:
                for ref in R.refs(br.get("condition")):
                    all_reads[ref] += 1
        for v, (st, k) in producer.items():
            if v not in outputs and not all_reads[v]:
                p.append(f"output '{v}' of {st.get('action')} is never used")
        # literals must come from the request
        req = _ntext(request)
        destructive = any(st.get("action") in DESTRUCTIVE for st in R.walk(flow["steps"]))
        for st in R.walk(flow["steps"]):
            for k, v in (st.get("args") or {}).items():
                if k not in LITERAL_KEYS:
                    continue
                for lit in (v if isinstance(v, list) else [v]):
                    if isinstance(lit, bool) or lit is None or isinstance(lit, dict):
                        continue
                    s = str(lit)
                    if "$" in s:
                        continue
                    m = re.fullmatch(r"\*\.(\w+)", s)
                    if m:
                        ext = m.group(1).lower()
                        if not any(w in req for w in EXT_WORDS.get(ext, (ext,))):
                            p.append(f"pattern {s} but the request names no {ext} files")
                        elif destructive and GROUND is not None and not GROUND.ext_said(ext, GROUND.norm(request)):
                            # the grounding fixer would widen it to '*': a delete / move would then hit every file
                            p.append(f"pattern {s} of a flow that deletes or moves, but the request never names .{ext} files")
                        continue
                    if isinstance(lit, (int, float)):
                        if str(int(lit)) not in re.sub(r"[,]", "", request) and not (k == "count" and lit <= 10):
                            p.append(f"{k}={lit} is not in the request")
                        continue
                    if _ntext(s) and _ntext(s) not in req:
                        p.append(f"{k}='{s}' is not in the request")
        return p


# ---------------------------------------------------------------------------------------------------------- running

DRILL_MODULES = ("glue_drills", "nearmiss_drills")   # round 2e2 drills: made only on request (--only), so an
                                                    # all-families run (make_big_dataflow) stays as it was


def load_families(only=None):
    pkg = HERE / "dataflow_families"
    fams = {}
    for f in sorted(pkg.glob("*.py")):
        if f.stem.startswith("_") or (only and f.stem not in only) or (not only and f.stem in DRILL_MODULES):
            continue
        mod = importlib.import_module(f"dataflow_families.{f.stem}")
        for k, (fn, w) in mod.FAMILIES.items():
            fams[f"{f.stem}.{k}"] = (fn, w)
    return fams


SCOPE_KEYS = ("pattern", "name_pattern", "extension", "older_than_days", "modified_within_days", "recursive")


def scope_of(flow):
    """For a flow that deletes or moves: the file selection of its file / folder / email steps, in order; else None."""
    steps = list(R.walk(flow["steps"]))
    if not any(st.get("action") in DESTRUCTIVE for st in steps):
        return None
    return [(st.get("action"), tuple((k, json.dumps((st.get("args") or {}).get(k))) for k in SCOPE_KEYS))
            for st in steps if str(st.get("action", "")).startswith(("ooa.file/", "ooa.folder/", "ooa.email/"))]


def generate(families, n, rng, checker, guard, strict, max_per_seq=25, report=None):
    names, weights = zip(*[(k, w) for k, (_, w) in families.items()])
    quota = {k: max(1, round(n * w / sum(weights))) for k, w in zip(names, weights)}
    made, rows, seen, why, per_seq = Counter(), [], set(), Counter(), Counter()
    rejects = defaultdict(list)
    tries = 0
    while len(rows) < n and tries < n * 30:
        tries += 1
        fam = rng.choices(names, weights)[0]
        if made[fam] >= quota[fam] and any(made[k] < quota[k] for k in names):
            continue
        holder = []

        def B():
            b = StrictBuilder(checker.cat)
            holder.append(b)
            return b
        got = families[fam][0](B, rng)          # an AssertionError here is a bug in the family: let it raise
        if not got:
            why[f"{fam}: no flow"] += 1
            continue
        if isinstance(got, dict) and got.get("kind") == "clarify":
            # a question instead of a flow: a detail only the user can give, or a safety stop (confirm the scope of a
            # destructive request, decline an unsafe one and offer the safe alternative). No flow to check.
            req = re.sub(r"\s+", " ", got["request"]).strip()
            q = re.sub(r"\s+", " ", got["question"]).strip()
            if req.lower() in seen:
                why[f"{fam}: same request"] += 1
                continue
            if not q.endswith("?") or re.search(r"\booa\.\w+/|core/\w+|\$\w", q + " " + req):
                why[f"{fam}: question shape"] += 1
                if len(rejects[fam]) < 6:
                    rejects[fam].append((req, ["a question must end with '?' and name no action ids or variables"]))
                continue
            if guard.leaks(req):
                why[f"{fam}: close to a test request"] += 1
                continue
            rec = {"kind": "clarify", "request": req, "question": q,
                   "missing": got.get("missing") or "confirmation", "source": f"dataflow:{fam}"}
            if GROUND is not None:      # the question may only repeat what the request gives (no made-up folder,
                try:                    # team or number in a suggested alternative)
                    GFIX.fix_record(rec)
                except Exception as e:
                    why[f"{fam}: grounding"] += 1
                    if len(rejects[fam]) < 6:
                        rejects[fam].append((req, [str(e)[:200]]))
                    continue
            seen.add(req.lower())
            made[fam] += 1
            rows.append(rec)
            continue
        req, flow = got
        req = re.sub(r"\s+", " ", req).strip()
        if req.lower() in seen:
            why[f"{fam}: same request"] += 1
            continue
        probs = strict.problems(req, flow, holder[-1])
        if probs:
            why[f"{fam}: strict"] += 1
            if len(rejects[fam]) < 6:
                rejects[fam].append((req, probs[:4]))
            continue
        if guard.leaks(req):
            why[f"{fam}: close to a test request"] += 1
            continue
        fixed = checker.check(flow)
        if fixed is None:
            why[f"{fam}: checker"] += 1
            if len(rejects[fam]) < 6:
                rejects[fam].append((req, checker.problems(flow)[:4]))
            continue
        if GROUND is not None:      # the model repo's grounding gate: no detail the request did not give
            scope_before = scope_of(fixed)
            rec = flow_record(req, json.loads(json.dumps(fixed)), f"dataflow:{fam}")
            try:
                GFIX.fix_record(rec)
            except Exception as e:  # Unfixable, or a fixer error: drop the example
                why[f"{fam}: grounding"] += 1
                if len(rejects[fam]) < 6:
                    rejects[fam].append((req, [str(e)[:200]]))
                continue
            again = checker.check(rec["flow"])
            if again is None:
                why[f"{fam}: checker after grounding fix"] += 1
                continue
            if scope_before is not None and scope_of(again) != scope_before:
                # the fixer changed which files a flow that deletes / moves selects (a pattern widened to '*', an
                # age dropped): keeping the repaired flow would teach a destructive step wider than the request
                why[f"{fam}: grounding fix widened a delete / move"] += 1
                if len(rejects[fam]) < 6:
                    rejects[fam].append((req, ["grounding fix changed the file selection of a destructive flow"]))
                continue
            req, fixed = rec["request"], again
        key = tuple(R.actions_of(fixed))
        if per_seq[key] >= max_per_seq:
            why[f"{fam}: sequence quota"] += 1
            continue
        per_seq[key] += 1
        seen.add(req.lower())
        made[fam] += 1
        rows.append(flow_record(req, fixed, f"dataflow:{fam}"))
    if report is not None:
        report.update({"made": dict(made), "quota": quota, "why": dict(why), "rejects": dict(rejects),
                       "tries": tries, "sequences": len(per_seq)})
    return rows


def main(argv):
    flags = [a for a in argv if a.startswith("--")]
    args = [a for a in argv if not a.startswith("--")]
    only = None
    if "--only" in argv:
        only = set(argv[argv.index("--only") + 1].split(","))
        args = [a for a in args if a not in only and a != argv[argv.index("--only") + 1]]
    cat_path, schema, out = args[0], args[1], args[2]
    n = int(args[3]) if len(args) > 3 else 6000
    seed = int(args[4]) if len(args) > 4 else 26
    rng = random.Random(seed)
    checker, guard = Checker(cat_path, schema), LeakGuard()
    strict = StrictCheck(checker.cat)
    fams = load_families(only)
    rep = {}
    rows = generate(fams, n, rng, checker, guard, strict, report=rep)
    write_jsonl(out, rows)
    print(f"wrote {len(rows)} records to {out} ({rep['tries']} tries, {rep['sequences']} distinct action sequences)")
    for k in sorted(fams):
        print(f"  {k:45} made {rep['made'].get(k, 0):5} / quota {rep['quota'][k]}")
    if "--report" in flags or len(rows) < n:
        print("rejected:", json.dumps(rep["why"], indent=1))
        for fam, rs in rep["rejects"].items():
            for req, pr in rs:
                print(f"  [{fam}] {req[:110]}\n      -> {pr}")


if __name__ == "__main__":
    main(sys.argv[1:])
