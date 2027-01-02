"""requests.jsonl -> auto_gold.jsonl + review_queue/: a candidate in-house flow for every human request, no outside model.

    python training/golden/map_to_flows.py                        # $OOA_GOLDEN_DIR/requests.jsonl -> $OOA_GOLDEN_DIR
    python training/golden/map_to_flows.py --requests R.jsonl --out-dir W --pool-n 2500 --seed 26

Steps (design section 2, all rules):
  1. pool    (request, flow) pairs from the in-house generators: training/dataflow_families via gen_dataflow.generate
             (every family module, the drills included, disjoint format wording on) plus 2-3 part processes from
             compose_flows.run (train family pairs only, so eval/compose_requests' held-out pairs are never used).
             Every pool flow passed the generators' own checks. Cached in <out-dir>/pool/ by size, seed and a hash of
             the generator code.
  2. match   per request: candidates that share a BM25 action (retrieval.ActionIndex) or 2+ words, scored on the
             same format words, the same operation words (merge / join / concat ...), the same clause count, the
             request's BM25 actions among the flow's actions, word overlap and the dataflow family.
  3. adapt   the request's literal values go into the flow where the flow has a place for them: a path or file name
             becomes the default of the matching input variable (csv / workbook / pdf / folder ...), a URL the default
             of a url input, <EMAIL> the default of an email input, a quoted value a column / sheet arg the request
             leaves open; any other literal arg the request never gives is lifted to a declared input variable (the
             flow then asks for it instead of carrying another request's value).
  4. stitch  a multi-clause request whose best flow leaves clauses uncovered (ooa_format.uncovered_clauses) gets the
             best pool flow for each uncovered clause joined on (compose_flows.join_flows, up to 4 parts, in the
             request's clause order) when that covers more.
  5. route   checker-clean, every clause covered, format words served -> auto_gold.jsonl (verify_gold.py checks it
             again); anything else -> review_queue/requests.csv in gold_set.py's template format (id, request,
             flow_file, checked_by, notes, ask_about, + attribution columns), with the best draft as <id>.draft.json
             for the person who builds the flow in Studio.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
import golden_common as C  # noqa: E402
import gold_lib as L  # noqa: E402
import extract_requests as X  # noqa: E402

TOP_K = 8                 # candidates adapted and checked per request
BM25_K = 10               # BM25 actions of the request
MIN_SCORE = 1.0           # a best match below this is not a match
MAX_PARTS = 4
POOL_N = 2500
COMPOSED_SHARE = 0.25     # composed processes added to the pool, as a share of POOL_N
QUEUE_COLUMNS = ["id", "request", "flow_file", "checked_by", "notes", "ask_about", "src", "src_id", "url", "license",
                 "license_sa", "eval_only", "reasons", "draft_file", "candidate_source"]


# ------------------------------------------------------------------------------------------------------------ pool

def _code_hash():
    h = hashlib.sha1()
    files = sorted((TRAINING / "dataflow_families").glob("*.py")) + [TRAINING / "gen_dataflow.py",
                                                                     TRAINING / "compose_flows.py",
                                                                     TRAINING / "gen_targeted.py"]
    for p in files:
        if p.is_file():
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


class _NoGuard:
    """Pool requests are never written out (only their flows are used), so no test-leak filter is needed here."""
    dropped = 0

    def leaks(self, request):
        return False


def generate_pool(n, seed, catalog, schema, log=print):
    """(records, report): gen_dataflow families (all modules) + compose_flows processes; every record has kind flow."""
    import gen_dataflow as G
    import compose_flows as CF
    from gen_targeted import Checker
    old = os.environ.get("OOA_DISJOINT_FORMATS")
    os.environ["OOA_DISJOINT_FORMATS"] = "1"
    try:
        checker = Checker(str(catalog), str(schema))
        mods = {p.stem for p in (TRAINING / "dataflow_families").glob("*.py") if not p.stem.startswith("_")}
        fams = G.load_families(only=mods)
        rep = {}
        rows = G.generate(fams, n, random.Random(seed), checker, _NoGuard(), G.StrictCheck(checker.cat), report=rep)
    finally:
        if old is None:
            os.environ.pop("OOA_DISJOINT_FORMATS", None)
        else:
            os.environ["OOA_DISJOINT_FORMATS"] = old
    rows = [r for r in rows if r.get("kind") == "flow" and isinstance(r.get("flow"), dict)]
    comp = []
    try:
        comp = CF.run(rows, int(n * COMPOSED_SHARE), seed, "train", 3, CF.load_cat(str(catalog)), log=lambda *a: None)
    except Exception as e:                       # the composer is optional: the single-family pool still works
        log(f"[map] compose_flows skipped: {e}")
    log(f"[map] pool: {len(rows)} family flows from {len(fams)} families + {len(comp)} composed processes")
    return rows + comp, {"families": len(fams), "made": len(rows), "composed": len(comp)}


def load_pool(out_dir, n, seed, catalog, schema, log=print, regen=False):
    p = Path(out_dir) / "pool" / f"pool_{n}_{seed}_{_code_hash()}.jsonl"
    if p.is_file() and not regen:
        rows = C.read_jsonl(p)
        log(f"[map] pool from cache {p} ({len(rows)} flows)")
        return rows
    rows, _ = generate_pool(n, seed, catalog, schema, log=log)
    C.write_jsonl(p, rows)
    return rows


# ----------------------------------------------------------------------------------------------------- features

def module_of(rec):
    s = str(rec.get("source") or "")
    s = s.split(":", 1)[1] if ":" in s else s
    return [x.split(".")[0] for x in s.split("+")]


def _has_control(flow):
    import ooa_reward as R
    return any(st.get("action") in ("core/try", "core/delay") or st.get("retry") or
               (st.get("action") == "core/loop" and (st.get("args") or {}).get("iterator") == "times")
               for st in R.walk(flow.get("steps")))


class Pool:
    def __init__(self, records, index):
        import retrieval
        self.recs, self.index = records, index
        self.f = []
        self.by_act, self.by_tok = defaultdict(set), defaultdict(set)
        for i, r in enumerate(records):
            req = r["request"]
            must = L.must_of(r["flow"])
            toks = set(retrieval.tokens(req))
            self.f.append(dict(fw=set(X.format_words(req)), ops=set(X.op_words(req)),
                               cc=X.clauses(req)[1], acts=set(must), n=len(set(must)) or 1, toks=toks,
                               mods=set(module_of(r)), parts=len(str(r.get("source", "")).split("+")),
                               ctrl=_has_control(r["flow"])))
            for a in must:
                self.by_act[a].add(i)
            for t in toks:
                self.by_tok[t].add(i)

    def candidates(self, feats, k=TOP_K, exclude=()):
        cand = Counter()
        for a in feats["bm25"]:
            for i in self.by_act.get(a, ()):
                cand[i] += 2
        for t in feats["toks"]:
            for i in self.by_tok.get(t, ()):
                cand[i] += 1
        scored = []
        for i, c in cand.items():
            if c < 2 or i in exclude:
                continue
            scored.append((score(feats, self.f[i]), i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored[:k]


def features(text, index, families=None, fw=None, ops=None, cc=None):
    import retrieval
    return dict(text=text, fw=set(X.format_words(text) if fw is None else fw),
                ops=set(X.op_words(text) if ops is None else ops),
                cc=X.clauses(text)[1] if cc is None else cc,
                bm25=[e["id"] for e in index.search(text, BM25_K)], toks=set(retrieval.tokens(text)),
                fams=set(families or X.families(text)),
                ctrl=bool(L.RETRY_WORDS.search(text) or L.WAIT_WORDS.search(text)))


def score(q, p):
    """Higher is a better match: same format and operation words, same clause count, the request's BM25 actions in
    the flow, shared words, same dataflow family."""
    s = 2.0 * len(q["fw"] & p["fw"]) - 1.5 * len(p["fw"] - q["fw"]) - 1.0 * len(q["fw"] - p["fw"])
    s += 1.0 * len(q["ops"] & p["ops"]) - 0.75 * len(p["ops"] - q["ops"]) - 0.5 * len(q["ops"] - p["ops"])
    s -= 0.4 * abs(q["cc"] - p["cc"])
    top = set(q["bm25"][:5])
    s += 2.5 * len(set(q["bm25"]) & p["acts"]) / p["n"] + 1.0 * len(top & p["acts"]) / max(1, len(top))
    u = q["toks"] | p["toks"]
    s += 3.0 * (len(q["toks"] & p["toks"]) / len(u) if u else 0.0)
    s += 0.5 if q["fams"] & p["mods"] else 0.0
    if p.get("ctrl") and not q.get("ctrl"):         # a retry / wait template for a plain request: the audit's top fault
        s -= 3.0
    return round(s, 4)


# ------------------------------------------------------------------------------------------------------- adapt

EXT_VARS = {"csv": r"csv", "tsv": r"csv|tsv", "xlsx": r"workbook|xlsx|excel|sheet", "xls": r"workbook|xls|excel",
            "xlsm": r"workbook|excel", "pdf": r"pdf|invoice|statement|document", "docx": r"doc|word|letter",
            "doc": r"doc|word", "json": r"json", "xml": r"xml", "txt": r"txt|text|log", "zip": r"zip|archive",
            "png": r"image|png|picture|screenshot", "jpg": r"image|jpe?g|photo", "jpeg": r"image|jpe?g|photo",
            "pptx": r"pptx|presentation|slides"}


def _inputs(flow):
    return [v for v in flow.get("variables") or [] if isinstance(v, dict) and v.get("direction") in ("input", "in_out")
            and v.get("type") in ("String", "Any", None) and "default" not in v]


def _var_text(v):
    return f"{v.get('name', '')} {v.get('description', '')}".lower()


def substitute(flow, text, literals):
    """(flow, substitutions): the request's literal values put where the flow has a place for them; other literal args
    the request never gives lifted to declared inputs. Never adds or removes a step."""
    f = copy.deepcopy(flow)
    subs = []
    used = set()
    for lit in literals:
        if lit in used:
            continue
        low = lit.lower()
        target = None
        if low.startswith(("http://", "https://")):
            target = r"url|link|site|page|endpoint"
        elif lit == "<EMAIL>":
            target = r"e-?mail|recipient|address"
        else:
            m = re.search(r"\.([A-Za-z0-9]{2,4})$", lit.strip("\"'"))
            if m and m.group(1).lower() in EXT_VARS and not lit.startswith(("\"", "'", "“")):
                target = EXT_VARS[m.group(1).lower()]
            elif re.match(r"^(?:[A-Za-z]:\\|~?/|\.{1,2}/|\\\\)", lit):
                target = r"folder|directory|dir\b|path"
        if not target:
            continue
        for v in _inputs(f):
            if re.search(target, _var_text(v)):
                v["default"] = lit if lit != "<EMAIL>" else "<EMAIL>"
                subs.append({"var": v["name"], "value": lit, "kind": "input default"})
                used.add(lit)
                break
    quoted = [l.strip("\"'“”") for l in literals if l[:1] in "\"'“" and l not in used]
    quoted = [q for q in quoted if q and "<" not in q]
    import ooa_reward as R
    t = L.norm(text)
    tn = re.sub(r"[,]", "", text)
    open_cols = []
    for s in R.walk(f.get("steps")):
        for k, v in (s.get("args") or {}).items():
            if k in ("column", "sheet") and isinstance(v, str) and "$" not in v and L.norm(v) not in t:
                open_cols.append((s, k, v))
    if len({v for _, _, v in open_cols}) == 1 and len(quoted) == 1:
        for s, k, v in open_cols:
            s["args"][k] = quoted[0]
        subs.append({"arg": open_cols[0][1], "from": open_cols[0][2], "value": quoted[0], "kind": "quoted literal"})
    lifted = {}
    names = {v.get("name") for v in f.get("variables") or [] if isinstance(v, dict)}
    for s in R.walk(f.get("steps")):
        args = s.get("args") or {}
        for k, v in list(args.items()):
            if k not in L.LITERAL_KEYS or isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                if str(int(v)) in tn or (k == "count" and v <= 10):
                    continue
                typ = "Number"
            elif isinstance(v, str) and "$" not in v:
                if not L.norm(v) or L.norm(v.strip("*.")) in t or (k == "pattern" and re.fullmatch(r"\*(?:\.\*)?",
                                                                                               v.strip())):
                    continue
                typ = "String"
            else:
                continue
            key = (k, json.dumps(v))
            if key not in lifted:
                base = re.sub(r"[^a-z0-9_]", "_", f"{k}_value")
                name, n = base, 2
                while name in names:
                    name, n = f"{base}_{n}", n + 1
                names.add(name)
                f.setdefault("variables", []).append(
                    {"name": name, "type": typ, "direction": "input", "required": True,
                     "description": f"The {k.replace('_', ' ')} to use (the request does not say)."})
                lifted[key] = name
                subs.append({"arg": k, "from": v, "var": name, "kind": "lifted to input"})
            args[k] = "$" + lifted[key]
    return f, subs


# ------------------------------------------------------------------------------------------------------- map

def adapt_and_check(rec_flow, text, feats, literals, index, source_text):
    flow, subs = substitute(rec_flow, text, literals)
    probs = L.flow_problems(flow)
    unc = L.coverage_issues(text, flow, index) if not probs else []
    fmt = L.format_issues(text, sorted(feats["fw"]), flow)
    foreign = list(dict.fromkeys(L.foreign_words(text, flow, source_text) + L.foreign_words_lc(text, flow, source_text)))
    unasked = L.unasked_actions(text, flow, index) if not probs else []
    control = L.unasked_control(text, flow)
    fmt = fmt + L.unmentioned_formats(text, flow)
    verbs = L.verb_issues(text, flow, index) if not probs else []
    return dict(flow=flow, subs=subs, problems=probs, uncovered=unc, format=fmt, foreign=foreign, unasked=unasked,
                verbs=verbs, control=control)


def _rank(c):
    return (bool(c["problems"]), len(c["uncovered"]) + len(c["unasked"]) + len(c["verbs"]) + len(c["control"]),
            len(c["format"]), len(c["foreign"]), -c["score"])


def stitch(req, best, pool, index, clause_list):
    """Join the best pool flow of each uncovered clause onto best (compose_flows.join_flows), in clause order."""
    import compose_flows as CF
    unc = list(dict.fromkeys(best["uncovered"] + [c for c in best["verbs"] if c in clause_list]))
    if not unc or len(clause_list) < 2:
        return None
    parts = [(min([k for k, c in enumerate(clause_list) if c not in unc] or [0]), best["src_rec"])]
    used = {best["pool_i"]}
    for c in unc[:MAX_PARTS - 1]:
        cf = features(c, index)
        got = pool.candidates(cf, k=3, exclude=used)
        if not got or got[0][0] < MIN_SCORE:
            continue
        i = got[0][1]
        used.add(i)
        pos = clause_list.index(c) if c in clause_list else len(clause_list)
        parts.append((pos, pool.recs[i]))
    if len(parts) < 2:
        return None
    parts.sort(key=lambda x: x[0])
    flow = CF.join_flows([p["flow"] for _, p in parts])
    if flow is None:
        return None
    src_text = " ".join(p["request"] for _, p in parts)
    cand = adapt_and_check(flow, req["text"], best["feats"], req.get("literals") or [], index, src_text)
    cand.update(score=best["score"], pool_i=best["pool_i"], src_rec=best["src_rec"], feats=best["feats"],
                parts=[str(p.get("source")) for _, p in parts], source_text=src_text)
    return cand


def map_one(req, pool, index):
    text = req["text"]
    q = L.question_issues(text)
    if q:
        return None, q
    feats = features(text, index, req.get("families"), req.get("format_words"), req.get("op_words"),
                     req.get("clause_count"))
    got = pool.candidates(feats)
    if not got or got[0][0] < MIN_SCORE:
        return None, [f"no in-house flow matches (best score {got[0][0] if got else 0})"]
    cands = []
    for sc, i in got:
        if sc < MIN_SCORE:
            continue
        rec = pool.recs[i]
        c = adapt_and_check(rec["flow"], text, feats, req.get("literals") or [], index, rec["request"])
        c.update(score=sc, pool_i=i, src_rec=rec, feats=feats, parts=[str(rec.get("source"))],
                 source_text=rec["request"])
        cands.append(c)
    cands.sort(key=_rank)
    best = cands[0]
    if (best["uncovered"] or best["verbs"]) and not best["problems"]:
        st = stitch(req, best, pool, index, req.get("clauses") or [])
        if st is not None and _rank(st)[:3] < _rank(best)[:3]:
            best = st
    reasons = []
    if best["problems"]:
        reasons.append("checker: " + "; ".join(best["problems"][:3]))
    if best["uncovered"]:
        reasons.append("uncovered clauses: " + " | ".join(best["uncovered"][:4]))
    if best["verbs"]:
        reasons.append("no step does what these clauses say: " + " | ".join(best["verbs"][:4]))
    if best["unasked"]:
        reasons.append("actions the request does not ask for: " + ", ".join(best["unasked"][:4]))
    if best["control"]:
        reasons.append("steps the request does not ask for: " + ", ".join(best["control"][:4]))
    reasons += best["format"]
    if best["foreign"]:
        reasons.append("details of the generator's request: " + ", ".join(best["foreign"][:6]))
    return best, reasons


DB_SHAPE = ["ooa.database/connect", "ooa.database/query", "ooa.database/disconnect"]


def db_flow(req, extra, pool):
    """A database question (Spider / BIRD: the annotators' own SQL in extra.query) as a database query step: the pool's
    connect / query / disconnect flow with the question's SQL put in the query step, the result returned as an output
    table, and the generator's database type lifted to an input. None when the pool has no such flow."""
    sql = str((extra or {}).get("query") or "").strip()
    if not sql:
        return None
    if X.scrub(sql)[0] != sql:                  # the personal-data rule would rewrite the SQL (numbers, names
        return None                             # into <PHONE> / <NAME>): a changed query is never gold
    if L.sql_issues(req.get("text"), sql):      # the dataset's own slips (JOIN without ON, count for a list ...)
        return None
    base = next((r for r in pool.recs if L.must_of(r["flow"]) == DB_SHAPE), None) or \
        next((r for r in pool.recs if set(DB_SHAPE) <= set(L.must_of(r["flow"]))), None)
    if base is None:
        return None
    import ooa_reward as R
    f = copy.deepcopy(base["flow"])
    conn = next((st for st in R.walk(f["steps"]) if st.get("action") == "ooa.database/connect"), {})
    used = R.refs(conn.get("args") or {})
    f["variables"] = [v for v in f.get("variables") or [] if v.get("direction") == "input" and v.get("name") in used]
    f["variables"] += [{"name": "database_type", "type": "String", "direction": "input", "required": True,
                        "description": "The database type (the request does not say)."},
                       {"name": "result", "type": "Table", "direction": "output",
                        "description": "The rows that answer the question."}]
    steps = []
    for st in R.walk(f["steps"]):
        a = st.get("action")
        if a == "ooa.database/connect":
            st["args"]["database_type"] = "$database_type"
            steps.append(st)
        elif a == "ooa.database/query":
            steps.append({"id": st["id"], "action": a, "description": "Run the SQL that answers the question",
                          "args": {"sql": sql}, "out": {"table": "result"}})
        elif a == "ooa.database/disconnect":
            steps.append(st)
    f["steps"] = steps
    f["id"], f["name"] = "database_question", "Database question"
    f["description"] = "Answer a question from the database"
    if L.flow_problems(f):
        return None
    return {"flow": f, "subs": [{"arg": "sql", "value": sql, "kind": "source SQL"}], "score": 0.0,
            "parts": [str(base.get("source"))], "source_text": base["request"]}


def auto_row(req, best):
    keep = ("id", "text", "src", "src_id", "url", "license", "license_sa", "eval_only", "group", "split", "family",
            "format_words", "op_words", "clauses", "clause_count", "literals", "scrubbed", "dupes")
    row = {k: req.get(k) for k in keep}
    row.update(flow=best["flow"], candidate_source=best["parts"], candidate_request=best["source_text"],
               match_score=best["score"], substitutions=best["subs"], tier="auto", mode=best.get("mode", "match"))
    return row


def write_queue(folder, rows, log=print):
    """review_queue/requests.csv in gold_set.py's template format (its columns first, then attribution columns),
    READ_ME.txt and an example from gold_set.template, and <id>.draft.json drafts. Existing human edits are kept:
    a row already in the file (same id) is not written again."""
    import gold_set
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    csv_f = d / "requests.csv"
    old = []
    if csv_f.exists():
        with open(csv_f, encoding="utf-8-sig", newline="") as f:
            old = [r for r in csv.DictReader(f) if (r.get("id") or "") != "g001"]
    have = {r.get("id") for r in old}
    if not (d / "READ_ME.txt").exists():
        (d / "READ_ME.txt").write_text(gold_set.READ_ME + "\nThis queue: requests the rules could not give a checked "
                                       "flow. <id>.draft.json is the closest in-house draft (rename it to "
                                       "<id>.flow.json only after a person checked it in Studio).\n", encoding="utf-8")
    new = 0
    for r in rows:
        if r["id"] in have:
            continue
        draft = r.pop("_draft", None)
        if draft is not None:
            (d / f"{r['id']}.draft.json").write_text(json.dumps(draft, indent=1, ensure_ascii=False), encoding="utf-8")
            r["draft_file"] = f"{r['id']}.draft.json"
        old.append(r)
        have.add(r["id"])
        new += 1
    tmp = csv_f.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=QUEUE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in old:
            w.writerow({k: r.get(k, "") for k in QUEUE_COLUMNS})
    os.replace(tmp, csv_f)
    log(f"[queue] {new} new rows -> {csv_f} ({len(old)} in the queue)")
    return new


def queue_row(req, reasons, draft=None, candidate=None):
    return {"id": req["id"], "request": req["text"], "flow_file": "", "checked_by": "", "ask_about": "",
            "notes": "; ".join(reasons)[:500], "src": req.get("src"), "src_id": req.get("src_id"),
            "url": req.get("url"), "license": req.get("license"), "license_sa": req.get("license_sa"),
            "eval_only": req.get("eval_only"), "reasons": " || ".join(reasons)[:1000],
            "candidate_source": " + ".join(candidate or []), "_draft": draft}


def load_extras(clean):
    """{src:src_id: extra} from clean/<src>.jsonl (the source's own structured fields, e.g. Spider's SQL)."""
    out = {}
    for p in sorted(Path(clean).glob("*.jsonl")) if clean and Path(clean).is_dir() else []:
        for r in C.read_jsonl(p):
            if r.get("extra"):
                out[f"{r.get('src')}:{r.get('src_id')}"] = r["extra"]
    return out


def run(requests, out_dir, catalog, schema, pool_n=POOL_N, seed=26, limit=None, regen=False, clean=None, log=print):
    out_dir = Path(out_dir)
    extras = load_extras(clean if clean is not None else Path(requests).parent / "clean")
    L.configure(catalog, schema)
    index = L.load_index(catalog)
    reqs = C.read_jsonl(requests)
    if limit:
        reqs = reqs[:limit]
    pool = Pool(load_pool(out_dir, pool_n, seed, catalog, schema, log=log, regen=regen), index)
    auto, queue, why = [], [], Counter()
    no_auto = {sid for sid, sc in C.load_sources()["sources"].items() if sc.get("auto_gold") is False}
    for req in reqs:
        extra = extras.get(f"{req['src']}:{req['src_id']}") or {}
        if extra.get("query") and extra.get("db_id"):
            got = db_flow(req, extra, pool)
            if got is not None:
                got["mode"] = "db_question"
                auto.append(auto_row(req, got))
                why["db question"] += 1
            else:
                queue.append(queue_row(req, ["no database query flow in the pool"]))
            continue
        if req["src"] in no_auto:                 # a source whose rows are questions, CLI flags or doc headings:
            best, reasons = map_one(req, pool, index)   # its best match is only a draft for a person
            queue.append(queue_row(req, ["source never auto gold (sources.yaml auto_gold: false)"] + reasons,
                                   best["flow"] if best else None, best["parts"] if best else None))
            why["source never auto gold"] += 1
            continue
        best, reasons = map_one(req, pool, index)
        hint = [f"source label: {extra['intent']}"] if extra.get("intent") else []   # e.g. MASSIVE's intent
        if best is None:
            reasons = reasons + hint
            queue.append(queue_row(req, reasons))
            why["no match"] += 1
            continue
        if reasons:
            reasons = reasons + hint
            queue.append(queue_row(req, reasons, best["flow"], best["parts"]))
            for r in reasons:
                if not r.startswith("source label"):
                    why[r.split(":")[0].split(" '")[0][:40]] += 1
            continue
        auto.append(auto_row(req, best))
    C.write_jsonl(out_dir / "auto_gold.jsonl", auto)
    write_queue(out_dir / "review_queue", queue, log=log)
    rep = dict(requests=len(reqs), auto=len(auto), queued=len(queue), why=dict(why.most_common()),
               auto_per_source=dict(Counter(r["src"] for r in auto)),
               stitched=sum(len(r["candidate_source"]) > 1 for r in auto), pool=len(pool.recs))
    (out_dir / "map_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    log(f"[map] {len(auto)} auto / {len(queue)} to review of {len(reqs)} requests -> {out_dir / 'auto_gold.jsonl'}")
    return auto, queue, rep


def main(argv=None):
    cat, schema = L.default_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", default=str(C.work_dir() / "requests.jsonl"))
    ap.add_argument("--out-dir", default=str(C.work_dir()))
    ap.add_argument("--catalog", default=cat)
    ap.add_argument("--schema", default=schema)
    ap.add_argument("--pool-n", type=int, default=POOL_N)
    ap.add_argument("--seed", type=int, default=26)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--regen-pool", action="store_true")
    ap.add_argument("--clean", default=None, help="clean/ folder (source fields such as Spider's SQL); default: next "
                                                   "to --requests")
    a = ap.parse_args(argv)
    run(a.requests, a.out_dir, a.catalog, a.schema, a.pool_n, a.seed, a.limit, a.regen_pool, a.clean)
    return 0


if __name__ == "__main__":
    sys.exit(main())
