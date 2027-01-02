"""Job rows and split rows for the split serving path (no AI model): neutral records made only from generator records.

The model is right on most short requests and on almost no long ones, so the server answers a long request as its
jobs (serving/request_split.py cuts it, Router._split_run answers each job alone with the variables of the jobs before
it as 'existing', then joins the answers). Two things are trained here:

  jobs_records.jsonl   "flow" rows for one job of a longer request: {"kind": "flow", "request": job, "flow": the job's
                       own flow, "variables": [the variables of the jobs before it, as dicts, gathered as _split_run gathers them], "source",
                       "job", "of"}.
                       render_chat turns "variables" into the context's 'Variables:' line, as the server passes them.
      compose jobs     2-3 records of different families joined as compose_flows does (train-tier pairs only), the
                       joined request cut by request_split (it must give exactly the parts), and each job's flow
                       rebuilt in prefix order: join_flows(flows[:k]) handles part k with only the names of parts
                       1..k-1, so its new steps are exactly part k's steps as the full join renames them.
      data-link jobs   compose parts never pass data to each other, so the "read what the job before made" lesson comes
                       from single generator flows cut at a top-level step where the later steps read a variable the
                       earlier steps made. The job's request is ooa_format.chunk_request of the later steps' plan (the
                       wording decomposition rows already use), its variables what the earlier steps declare.
  split_records.jsonl  {"kind": "split", "request", "jobs", "source"}: the split task (ooa_format.jobs_user /
                       render_jobs_answer). Positives join 2-4 train-tier parts; about 70% with glue the rule splitter
                       does not cut (", and ", "; ", " aur " ...: the model is asked only for those), the rest with
                       compose's own sequence words. The part texts are kept while the request is built (never found
                       again afterwards: parts hold ", and" and "; " themselves). Negatives are single generator
                       requests, long ones with loops / conditions / 'then' inside one job included: jobs [request]. A request the rule
                       splitter itself cuts is never one: the server never asks the model about it.

Held-out data: family pairs are tiered on reword.base_family (a reworded part must not hide a test pair), every pair of
a training process has tier None, eval/compose_requests.jsonl processes (skip_key) and requests close to any eval
prompt (gen_targeted.LeakGuard) are dropped. The val files use processes with at least one "val" pair and no "test"
pair (never made for training); their negatives and data-link rows come from --val-records when given. The val
jobs file holds only jobs 2 and later (a job 1 is a training part on its own) and no row that is also in the train file.

Round 3 (stage 3b, recipe "4jobs"), off unless asked (with every count 0 the files are byte for byte as before):
  --n-wired N            wired_jobs_records.jsonl / wired_process_records.jsonl: G1 wired job rows
                         (compose_jobs(wire=True), wire_flows.py: a later job reads what an earlier job made)
  --n-grammar-split N    grammar_split_records.jsonl: G2 split rows of the new request grammar (request_grammar.py)
  --n-heldout-wired N    wired_heldout_jobs.jsonl: wired job rows of held-out (test) family pairs, eval only
  --n-heldout-processes N  wired_heldout_eval.jsonl: held-out wired processes at depth 2/3/4 as eval rows
link_job(gold=True) also gives a data-link row the "parts" / "glue_edges" gold the wired rows carry.

    python training/make_jobs_data.py RECORDS OUT_DIR --catalog CAT [--n-jobs 30000] [--n-split 30000] [--seed 3]
                                      [--val-records VAL_RECORDS] [--n-val-jobs 600] [--n-val-split 600]
                                      [--n-wired 0] [--n-grammar-split 0] [--n-heldout-wired 0]
                                      [--n-heldout-processes 0]
"""
import argparse, bisect, copy, json, os, random, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "serving"))
import compose_flows as C       # noqa: E402
import ooa_format as F          # noqa: E402
import request_split as RS      # noqa: E402
from reword import base_family  # noqa: E402

LINK_SHARE = 0.3                # share of job rows that carry a real data link (cut single flows)
THREE_SHARE = 0.4               # share of three-part composed processes (train)
PLAIN_SHARE = 0.7               # split positives joined with glue the rule splitter does not cut
NEG_SHARE = 0.35                # split rows that are one job
LONG_NEG = 0.6                  # negatives drawn from the long half of the requests (loops, conditions, 'then' inside)
SPLIT_SIZES = ((2, 0.5), (3, 0.35), (4, 0.15))
PER_SEQ = 40                    # at most this many composed processes with one action sequence
# glue inside one sentence: request_split cuts only after . ! ? ; followed by a sequence word, so none of these is cut
PLAIN_GLUE = [", and ", ", and also ", "; ", " aur ", ", then "]


# ------------------------------------------------------------------------------------------------------- inputs

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _well_formed(flow):
    """A flow the joins can work on: steps a non-empty list of dicts (any depth), variables a list of dicts with a text
    name. A hand-edited or foreign records file can hold anything; such a record is skipped, never a crash."""
    def steps_ok(steps):
        if not isinstance(steps, list):
            return False
        for st in steps:
            if not isinstance(st, dict):
                return False
            for k in ("steps", "body", "then", "else", "catch", "finally", "branches"):
                v = st.get(k)
                if isinstance(v, list) and v and isinstance(v[0], dict) and "action" in v[0] and not steps_ok(v):
                    return False
        return True
    vs = flow.get("variables", [])
    return (steps_ok(flow.get("steps")) and bool(flow.get("steps")) and isinstance(vs, list)
            and all(isinstance(v, dict) and isinstance(v.get("name"), str) and v["name"] for v in vs))


def usable(rec):
    """A generator flow record (a composed one is already a join and is not used as a part), well formed."""
    if not isinstance(rec, dict):
        return False
    src = str(rec.get("source") or "")
    return rec.get("kind", "flow") == "flow" and isinstance(rec.get("flow"), dict) \
        and isinstance(rec.get("request"), str) and rec["request"].strip() and _well_formed(rec["flow"]) \
        and base_family(rec) and not src.startswith("compose")


def by_family(records):
    """Families -> their records, each request short enough to be a part (compose_flows.MAX_PART)."""
    by = defaultdict(list)
    for r in records:
        if usable(r) and len(r["request"]) <= C.MAX_PART:
            by[base_family(r)].append(r)
    for rs in by.values():
        rs.sort(key=lambda r: len(r["request"]))       # stable: short_choice takes a shortest share
    return by


def short_choice(recs, lens, limit, rng):
    """A random record whose request fits in limit characters (recs sorted by request length, lens their lengths),
    else any one: a request of 3-4 parts must stay under MAX_REQUEST."""
    n = bisect.bisect_right(lens, limit)
    return recs[rng.randrange(n)] if n else rng.choice(recs)


def tier_ok(fams, split):
    """train: every pair of the process in no held-out tier; val: no test pair and at least one val pair (so the
    process is never made for training)."""
    tiers = {C.tier(a, b) for i, a in enumerate(fams) for b in fams[i + 1:]}
    if split == "train":
        return tiers == {None}
    return "test" not in tiers and "val" in tiers


def eval_skip_keys(paths):
    """skip_key of every row of the given files (eval/compose_requests.jsonl by default)."""
    keys = set()
    for p in paths:
        if p and os.path.exists(p):
            keys |= {C.skip_key(r) for r in read_jsonl(p)}
    return keys


class NoGuard:
    def leaks(self, request):
        return False


def leak_guard():
    """gen_targeted.LeakGuard (near-copies of eval prompts); none when the eval files are not there."""
    try:
        from gen_targeted import LeakGuard
        return LeakGuard()
    except Exception:
        return NoGuard()


# -------------------------------------------------------------------------------------------------- job flows

def job_flow(part_flow, variables, steps):
    """A job's own flow: the part's id / name / kind, the variables its steps use, its steps."""
    used = F._names_used(steps)
    head = {k: v for k, v in part_flow.items() if k not in ("variables", "steps")}
    return {**head, "variables": [copy.deepcopy(v) for v in variables if isinstance(v, dict) and v.get("name") in used],
            "steps": copy.deepcopy(steps)}


def prefix_jobs(flows):
    """[(job flow, variables of the jobs before it)] for a composed process, rebuilt in prefix order: job k's steps are
    join_flows(flows[:k])'s steps after those of flows[:k-1], i.e. exactly part k's steps in the full join. None when
    the parts cannot be joined (two open the same session).

    The variables given to job k are gathered the way Router._split_run gathers them: each earlier job's own flow
    variables, first one by a name wins. Not the prefix join's variables, which also hold a part's declared but unused
    variables: the server never passes those, so training on them would teach a context it never sees."""
    out, prev_steps, prev_vars = [], 0, []
    for k in range(1, len(flows) + 1):
        j = C.join_flows(flows[:k])
        if j is None:
            return None
        steps = j["steps"][prev_steps:]
        flow = job_flow(flows[k - 1], j.get("variables") or [], steps)
        out.append((flow, copy.deepcopy(prev_vars)))
        prev_steps = len(j["steps"])
        prev_vars = add_variables(prev_vars, flow["variables"])
    return out


def add_variables(have, new):
    """have plus the variables of new whose names it lacks (Router._split_run's own accumulation)."""
    names = {v.get("name") for v in have}
    return have + [copy.deepcopy(v) for v in new if isinstance(v, dict) and v.get("name") not in names]


def flow_problems(cat, request, flow, given=()):
    """The checker's and the generator's own data-flow problems of one job flow. given: names the job reads from the
    jobs before it, in scope from the start as they are when the server passes them (a check copy has them as inputs)."""
    text = json.dumps(flow, ensure_ascii=False)
    if len(text) > C.MAX_JSON:
        return ["flow too long"]
    p = C.R.problems(text)
    if p:
        return p
    chk = copy.deepcopy(flow)
    for v in chk.get("variables") or []:
        if v.get("name") in given:
            v["direction"] = "input"
    # StrictCheck wants a loop's list made by an earlier step of the same flow; a given variable was made by an earlier
    # job (whose full flow passed that check), so that one rule is waived for it
    waived = {f"loop goes over '{g}', which no earlier step produced" for g in given}
    return [x for x in C._strict(cat).problems(request, chk, C._NoBuilder()) if x not in waived]


def job_row(request, flow, variables, source, k, of):
    return {"kind": "flow", "request": request, "flow": flow, "variables": variables, "source": source,
            "job": k, "of": of}


def compose_jobs(parts, rng, cat, skip, guard, why, wire=False, **wire_kw):
    """The job rows of one composed process, or None (why counts the reason).

    wire=True (round 3 G1, wire_flows.py): the parts are WIRED instead of only joined: one input of each later part is
    rebound to a product of the part before (a glue step first when the types differ), its request refers back, and
    the whole process and every job pass the checker and StrictCheck. wire_kw: plan, seq, heldout, include_first,
    big (wire_flows.wire_process). The rows then carry "parts", "glue_edges" and "process_request"; the process
    record carries gold {"parts", "glue_edges"}. Off (the default) nothing changes."""
    if wire:
        import wire_flows as W
        include_first = wire_kw.pop("include_first", False)
        # round-4 switches (wire_flows.FIRST_SHARE / TWIN_SHARE): passed only when on, so no rng draw otherwise
        extra = {k: wire_kw.pop(k) for k in ("first_share", "twin_share") if k in wire_kw}
        got = W.wire_process(parts, rng, cat, why, guard=guard, skip=skip, **wire_kw)
        if got is None:
            return None
        rec, proc = got
        rows = W.job_rows(proc, rec, cat, why, include_first, rng=rng, **extra)
        return (rows, rec) if rows else None
    rec = C.compose(parts, rng, cat)
    if rec is None:
        why["compose rejected"] += 1
        return None
    fams = [base_family(r) for r in parts]
    if C.skip_key(dict(rec, source="compose:" + "+".join(fams))) in skip or C.skip_key(rec) in skip:
        why["eval process"] += 1
        return None
    if guard.leaks(rec["request"]):
        why["close to an eval prompt"] += 1
        return None
    jobs = RS.split_request(rec["request"])
    if len(jobs) != len(parts):
        why["rule splitter disagrees"] += 1
        return None
    built = prefix_jobs([r["flow"] for r in parts])
    if built is None or [s for f, _ in built for s in f["steps"]] != rec["flow"]["steps"]:
        why["prefix rebuild differs"] += 1
        return None
    rows, src = [], "jobs:" + "+".join(fams)
    for k, (job, (flow, before)) in enumerate(zip(jobs, built), 1):
        if not C.must_of(flow):
            why["job with no real action"] += 1
            return None
        if flow_problems(cat, job, flow):
            why["job flow problems"] += 1
            return None
        rows.append(job_row(job, flow, before, src, k, len(parts)))
    return rows, rec


def made_by(steps):
    """Names the steps write (out targets, core/set variables; a loop's own item is not visible after it)."""
    names = set()
    for s in C.flow_refine._walk(steps):
        if isinstance(s.get("out"), dict):
            names |= {v for v in s["out"].values() if isinstance(v, str)}
        args = s.get("args") if isinstance(s.get("args"), dict) else {}
        if s.get("action") == "core/set" and isinstance(args.get("variable"), str):
            names.add(args["variable"])
    return names


def read_by(steps):
    """Names the steps read ($name in args and conditions)."""
    names = set()
    for s in C.flow_refine._walk(steps):
        names |= set(C.R.refs(s.get("args") or {}))
        for br in s.get("elseIf") or []:
            names |= set(C.R.refs(br.get("condition")))
    return names


def link_cuts(flow):
    """Top-level cut points i where steps[i:] read a variable steps[:i] made (not an input), with a real action on
    each side."""
    top = [s for s in flow.get("steps") or [] if isinstance(s, dict)]
    inputs = {v.get("name") for v in flow.get("variables") or [] if isinstance(v, dict) and v.get("direction") == "input"}
    out = []
    for i in range(1, len(top)):
        head, tail = top[:i], top[i:]
        if not C.must_of({"steps": head}) or not C.must_of({"steps": tail}):
            continue
        if (made_by(head) & read_by(tail)) - inputs:
            out.append(i)
    return out


def link_job(rec, rng, cat, guard, why, gold=False):
    """One data-link job row from a single generator record, or None: the flow cut at a random linked top-level step;
    the job is the later steps, worded as chunk_request of their plan, with the earlier steps' variables given.
    gold=True (round 3): the row also carries "parts" (the job's real actions) and "glue_edges" (each read of a given
    variable: the earlier step that made it -> the step and arg that read it), as wired rows do; off, the row is as
    before."""
    flow = rec["flow"]
    top = [s for s in flow.get("steps") or [] if isinstance(s, dict)]
    if len(top) != len(flow.get("steps") or []):
        why["link: odd steps"] += 1
        return None
    cuts = link_cuts(flow)
    if not cuts:
        why["link: no linked cut"] += 1
        return None
    i = rng.choice(cuts)
    groups = F.plan_groups(F.plan_from_flow(flow, cat))
    if len(groups) != len(top):
        why["link: plan differs"] += 1
        return None
    request = F.chunk_request(groups[i:])
    variables = [v for v in flow.get("variables") or [] if isinstance(v, dict) and v.get("name")]
    before = job_flow(flow, variables, top[:i])["variables"]
    job = job_flow(flow, variables, top[i:])
    given = {v["name"] for v in before}
    if not (given & read_by(job["steps"])):
        why["link: nothing read"] += 1
        return None
    if flow_problems(cat, request, job, given):
        why["link: job flow problems"] += 1
        return None
    if guard.leaks(request):
        why["link: close to an eval prompt"] += 1
        return None
    row = job_row(request, job, before, "jobs_link:" + base_family(rec), 2, 2)
    if gold:
        row.update(link_gold(top[:i], job["steps"], given))
    return row


def link_gold(head, tail, given):
    """parts / glue_edges of a data-link job: the edges from the head's step that made a given variable to each tail
    step that reads it (the "reads given variable v" edges of reward_v4's wire term)."""
    made = {}
    for s in C.flow_refine._walk(head):
        for k, v in (s.get("out") or {}).items() if isinstance(s.get("out"), dict) else []:
            if isinstance(v, str):
                made[v] = {"job": 1, "id": s.get("id"), "action": s.get("action"), "key": k, "var": v}
    edges = []
    for s in C.flow_refine._walk(tail):
        for k, v in (s.get("args") or {}).items() if isinstance(s.get("args"), dict) else []:
            for name in sorted(set(C.R.refs(v)) & set(given) & set(made)):
                edges.append({"var": name, "from": made[name],
                              "to": {"job": 2, "id": s.get("id"), "action": s.get("action"), "key": k}, "glue": False})
    parts = [[a for a in C.must_of({"steps": tail}) if not a.startswith("core/")]]
    return {"parts": parts, "glue_edges": edges}


def row_key(row):
    """What makes two job rows the same training example: request, flow and given variables."""
    return json.dumps([row["request"], row["flow"], row["variables"]], ensure_ascii=False, sort_keys=True)


def make_jobs(records, n, rng, cat, split, skip, guard, link_records=None, exclude=frozenset()):
    """n job rows: about LINK_SHARE data-link rows (from link_records, the same records when None), the rest from
    composed processes of the split's tier. Returns (rows, stats).

    For val, job-1 rows are left out: a job 1 is one training part on its own (no earlier variables), drawn as job 1
    of training processes too, so it holds nothing out. Rows whose row_key is in exclude (the train file's rows) are
    dropped as well, so val loss never scores a memorised training row."""
    val = split != "train"
    by = by_family(records)
    fams = sorted(by)
    why, shapes, seen = Counter(), Counter(), set()
    links = [r for r in (records if link_records is None else link_records) if usable(r)]
    rng.shuffle(links)
    n_link = int(round(n * LINK_SHARE)) if links else 0
    link_rows = []
    for r in links:
        if len(link_rows) >= n_link:
            break
        row = link_job(r, rng, cat, guard, why)
        if row is not None and row_key(row) in exclude:
            why["link: same as a train row"] += 1
            continue
        if row is not None and row["request"] not in seen:
            seen.add(row["request"])
            link_rows.append(row)
    rows, tries, procs = [], 0, Counter()
    want = n - len(link_rows)
    while len(rows) < want and tries < max(1, want) * 40 and len(fams) >= 2:
        tries += 1
        k = 3 if split == "train" and rng.random() < THREE_SHARE else 2
        fs = rng.sample(fams, k)
        if not tier_ok(fs, split):
            why["held-out pair"] += 1
            continue
        parts = [rng.choice(by[f]) for f in fs]
        got = compose_jobs(parts, rng, cat, skip, guard, why)
        if got is None:
            continue
        new, rec = got
        if val:
            why["val: job 1 left out"] += sum(1 for r in new if r["job"] == 1)
            kept = [r for r in new if r["job"] > 1 and row_key(r) not in exclude]
            why["val: same as a train row"] += sum(1 for r in new if r["job"] > 1) - len(kept)
            if not kept:
                continue
            new = kept
        shape = tuple(C.must_of(rec["flow"]))
        if shapes[shape] >= PER_SEQ:
            why["sequence quota"] += 1
            continue
        if rec["request"] in seen:
            why["same request"] += 1
            continue
        shapes[shape] += 1
        seen.add(rec["request"])
        procs[k] += 1
        rows.extend(new)
    rows = rows[:want]
    stats = {"rows": len(rows) + len(link_rows), "compose_rows": len(rows), "link_rows": len(link_rows),
             "processes": dict(procs), "tries": tries, "skipped": dict(why.most_common())}
    return _interleave(rows, link_rows, rng), stats


def _interleave(a, b, rng):
    """Both lists in one, mixed by a seeded shuffle of whole processes (a process's jobs stay together, in order)."""
    groups, cur = [], []
    for r in a:
        if r["job"] == 1 and cur:
            groups.append(cur)
            cur = []
        cur.append(r)
    if cur:
        groups.append(cur)
    groups += [[r] for r in b]
    rng.shuffle(groups)
    return [r for g in groups for r in g]


# -------------------------------------------------------------------------------------------------- split rows

def part_text(rec, first):
    """A part's words for a joined request: the first keeps its opening, the others lose it (compose_flows.tail_request);
    no closing full stop or question mark, so glue inside a sentence reads on."""
    t = rec["request"].strip() if first else C.tail_request(rec["request"])
    return t.rstrip(" .?!")


def join_parts(texts, rng, plain):
    """(request, glue words used): plain glue (one sentence, the rule splitter does not cut it) or compose's sequence
    words (JOIN; JOIN3 before the last of 3+ parts)."""
    req, used = texts[0], []
    for k, t in enumerate(texts[1:], start=1):
        if plain:
            glue = rng.choice(PLAIN_GLUE)
        else:
            glue = rng.choice(C.JOIN3 if k == len(texts) - 1 and len(texts) > 2 else C.JOIN)
        used.append(glue.strip(" .,;") or glue.strip())
        req += glue + (t[0].upper() + t[1:] if glue.endswith(". ") else t)
    return req + ".", used


def split_positive(by, lens, fams, rng, split, guard, why):
    k = rng.choices([s for s, _ in SPLIT_SIZES], [w for _, w in SPLIT_SIZES])[0]
    fs = rng.sample(fams, k)
    if not tier_ok(fs, split):
        why["held-out pair"] += 1
        return None
    parts = [short_choice(by[f], lens[f], (C.MAX_REQUEST - 12 * k) // k, rng) for f in fs]
    texts = [part_text(r, i == 0) for i, r in enumerate(parts)]
    if any(len(t.split()) < RS.MIN_WORDS for t in texts):
        why["part too short"] += 1
        return None
    plain = rng.random() < PLAIN_SHARE
    req, glue = join_parts(texts, rng, plain)
    if len(req) > C.MAX_REQUEST:
        why["request too long"] += 1
        return None
    jobs = [RS._clean(t) for t in texts]
    cut = RS.split_request(req)
    if plain and len(cut) != 1:
        why["plain glue but the rule splitter cuts"] += 1
        return None
    if not plain and cut != jobs:
        why["sequence words but the rule splitter disagrees"] += 1
        return None
    if not F.jobs_faithful(req, jobs) or F.parse_jobs(F.render_jobs_answer(jobs)) != [" ".join(j.split()) for j in jobs]:
        why["not faithful"] += 1
        return None
    if guard.leaks(req):
        why["close to an eval prompt"] += 1
        return None
    return {"kind": "split", "request": req, "jobs": jobs, "source": "split:" + "+".join(fs),
            "glue": "plain" if plain else "sequence", "glue_words": glue}


def split_negatives(records, n, rng, guard, why):
    """n one-job rows from single generator requests, LONG_NEG of them from the longer half."""
    pool = [r for r in records if usable(r) and len(r["request"]) <= C.MAX_REQUEST]
    pool.sort(key=lambda r: len(r["request"]))
    long_pool, short_pool = pool[len(pool) // 2:], pool[:len(pool) // 2]
    rng.shuffle(long_pool)
    rng.shuffle(short_pool)
    out, seen = [], set()
    while len(out) < n and (long_pool or short_pool):
        src = long_pool if long_pool and (rng.random() < LONG_NEG or not short_pool) else short_pool
        r = src.pop()
        req = " ".join(r["request"].split())
        if req in seen:
            continue
        if len(RS.split_request(req)) > 1:
            # the server runs the rule splitter first and asks the model only when it finds one job, so a request the
            # rule cuts never reaches the model, and 'one job' on it would fight the sequence-word positives
            why["negative: rule splitter cuts it"] += 1
            continue
        if not F.jobs_faithful(req, [req]):
            why["negative: no content words"] += 1
            continue
        if guard.leaks(req):
            why["negative: close to an eval prompt"] += 1
            continue
        seen.add(req)
        out.append({"kind": "split", "request": req, "jobs": [req], "source": "split_one:" + base_family(r),
                    "glue": "one"})
    return out


def make_split(records, n, rng, split, guard, neg_records=None):
    """n split rows: NEG_SHARE one-job rows (from neg_records, the same records when None; none when neg_records is
    an empty list) and positives of the split's tier. Returns (rows, stats)."""
    why = Counter()
    neg_src = records if neg_records is None else neg_records
    negs = split_negatives(neg_src, int(round(n * NEG_SHARE)), rng, guard, why) if neg_src else []
    by = by_family(records)
    fams = sorted(by)
    lens = {f: [len(r["request"]) for r in rs] for f, rs in by.items()}
    pos, seen, tries = [], set(), 0
    want = n - len(negs)
    while len(pos) < want and tries < max(1, want) * 60 and len(fams) >= 4:
        tries += 1
        row = split_positive(by, lens, fams, rng, split, guard, why)
        if row is None:
            continue
        if row["request"] in seen:
            why["same request"] += 1
            continue
        seen.add(row["request"])
        pos.append(row)
    rows = pos + negs
    rng.shuffle(rows)
    glue = Counter(r["glue"] for r in pos)
    words = Counter(w for r in pos for w in r["glue_words"])
    stats = {"rows": len(rows), "positives": len(pos), "negatives": len(negs), "glue": dict(glue),
             "glue_words": dict(words.most_common()), "jobs": dict(Counter(len(r["jobs"]) for r in pos)),
             "tries": tries, "skipped": dict(why.most_common())}
    return rows, stats


# ------------------------------------------------------------------------------------------------------- running

def write_jsonl(path, rows):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def build(records, cat, out_dir, n_jobs, n_split, seed, val_records=None, n_val_jobs=600, n_val_split=600,
          skip=(), guard=None, log=print, n_wired=0, n_grammar_split=0, n_heldout_wired=0, n_heldout_processes=0,
          wired_opts=None):
    """All four files. Each part draws from its own seeded generator, so changing one count leaves the others as
    they were.

    Round 3 (3b, "4jobs"), each only when its count is above 0 (all 0: the files and report are byte for byte as
    before):
      n_wired              wired_jobs_records.jsonl + wired_process_records.jsonl (G1, wire_flows.make_wired_rows)
      n_grammar_split      grammar_split_records.jsonl (G2, request_grammar.make_grammar_split_rows)
      n_heldout_wired      wired_heldout_jobs.jsonl: job rows of held-out (test) family pairs, eval only
      n_heldout_processes  wired_heldout_eval.jsonl: whole wired processes at depth 2/3/4 as eval rows
      wired_opts           round 4: the training wired rows' switches (wire_flows.make_wired_rows keywords: depths,
                           first_share, twin_share, head_skip_sessions, in_loop_folders, train_big). None / {} (the
                           default): nothing is passed, the files are round 3's; set, they are also written into
                           jobs_report.json ("wired_opts"). The held-out sets never use them (eval stays comparable)."""
    guard = guard or NoGuard()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report, train_keys = {}, set()
    plan = [("jobs_records.jsonl", "jobs", "train", n_jobs), ("split_records.jsonl", "split", "train", n_split),
            ("jobs_val_records.jsonl", "jobs", "val", n_val_jobs),
            ("split_val_records.jsonl", "split", "val", n_val_split)]
    for i, (name, kind, split, n) in enumerate(plan):
        rng = random.Random(seed * 1000 + i)
        extra = None if split == "train" else (val_records or [])
        if kind == "jobs":
            rows, st = make_jobs(records, n, rng, cat, split, skip, guard, link_records=extra,
                                 exclude=train_keys if split != "train" else frozenset())
            if split == "train":
                train_keys = {row_key(r) for r in rows}
        else:
            rows, st = make_split(records, n, rng, split, guard, neg_records=extra)
        write_jsonl(out / name, rows)
        report[name] = st
        log(f"{name}: wrote {len(rows):,} rows  " + json.dumps({k: v for k, v in st.items() if k != "skipped"}))
        log(f"   skipped: {json.dumps(st['skipped'])}")
    if n_wired or n_heldout_wired or n_heldout_processes or n_grammar_split:
        report.update(build_round3(records, cat, out, seed, skip, guard, log, n_wired, n_grammar_split,
                                   n_heldout_wired, n_heldout_processes, wired_opts=wired_opts))
    with open(out / "jobs_report.json", "w", encoding="utf-8") as fo:
        json.dump(report, fo, indent=1)
    return report


def build_round3(records, cat, out, seed, skip, guard, log, n_wired, n_grammar_split, n_heldout_wired,
                 n_heldout_processes, wired_opts=None):
    """The G1 / G2 files (build's round-3 counts), each from its own seed. wired_opts: see build."""
    import wire_flows as W
    report = {}
    opts = {k: v for k, v in (wired_opts or {}).items() if v is not None}
    ix = W.index_records(records) if (n_wired or n_heldout_wired or n_heldout_processes) else None
    if opts:
        report["wired_opts"] = {k: ([list(x) for x in v] if k == "depths" else v) for k, v in opts.items()}
    if n_wired:
        rows, procs, st = W.make_wired_rows(records, n_wired, seed * 1000 + 11, cat, guard=guard, skip=skip, ix=ix,
                                            **opts)
        write_jsonl(out / "wired_jobs_records.jsonl", rows)
        write_jsonl(out / "wired_process_records.jsonl", procs)
        report["wired_jobs_records.jsonl"] = st
        log(f"wired_jobs_records.jsonl: wrote {len(rows):,} rows from {len(procs):,} processes  "
            + json.dumps({k: v for k, v in st.items() if k not in ("skipped", "links")}))
    if n_heldout_wired:
        rows, _, st = W.make_wired_rows(records, n_heldout_wired, seed * 1000 + 12, cat, heldout=True, guard=guard,
                                        skip=skip, ix=ix)
        write_jsonl(out / "wired_heldout_jobs.jsonl", rows)
        report["wired_heldout_jobs.jsonl"] = st
        log(f"wired_heldout_jobs.jsonl: wrote {len(rows):,} held-out rows")
    if n_heldout_processes:
        got, st = W.make_wired_processes(records, n_heldout_processes, seed * 1000 + 13, cat, heldout=True,
                                         guard=guard, skip=skip, ix=ix)
        write_jsonl(out / "wired_heldout_eval.jsonl", [W.as_eval_row(r) for r, _ in got])
        report["wired_heldout_eval.jsonl"] = dict(st, rows=len(got), depths=dict(Counter(len(r["jobs"]) for r, _ in got)))
        log(f"wired_heldout_eval.jsonl: wrote {len(got):,} eval processes")
    if n_grammar_split:
        import request_grammar as G2
        rows, st = G2.make_grammar_split_rows(n_grammar_split, seed * 1000 + 14, guard=guard)
        write_jsonl(out / "grammar_split_records.jsonl", rows)
        report["grammar_split_records.jsonl"] = st
        log(f"grammar_split_records.jsonl: wrote {len(rows):,} rows  "
            + json.dumps({k: v for k, v in st.items() if k != "skipped"}))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", help="generator records (kind flow, source dataflow:<module>.<family>)")
    ap.add_argument("out_dir")
    ap.add_argument("--catalog", default=str(HERE.parent / "data" / "catalog" / "catalog.jsonl"))
    ap.add_argument("--schema", default=os.environ.get("OOA_SCHEMA") or
                    str(HERE.parent / "platform" / "contracts" / "flow-schema" / "flow.v1.json"))
    ap.add_argument("--n-jobs", type=int, default=30000)
    ap.add_argument("--n-split", type=int, default=30000)
    ap.add_argument("--n-val-jobs", type=int, default=600)
    ap.add_argument("--n-val-split", type=int, default=600)
    ap.add_argument("--val-records", default=None,
                    help="held-out generator records (val_records.jsonl): the val files' negatives and data-link rows")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--skip-requests", nargs="*", default=[str(HERE.parent / "eval" / "compose_requests.jsonl")],
                    help="files of eval or probe processes never made again (skip_key)")
    ap.add_argument("--no-leak-guard", action="store_true", help="skip the eval-prompt leak check (tests only)")
    ap.add_argument("--n-wired", type=int, default=0, help="round 3 G1: wired job rows (wire_flows.py); 0: none")
    ap.add_argument("--n-grammar-split", type=int, default=0,
                    help="round 3 G2: split rows of the new request grammar (request_grammar.py); 0: none")
    ap.add_argument("--n-heldout-wired", type=int, default=0, help="eval: held-out wired job rows (test pairs)")
    ap.add_argument("--n-heldout-processes", type=int, default=0,
                    help="eval: held-out wired processes at depth 2/3/4 (eval rows)")
    # round 4 (notes/ROUND4_FIX_PLAN.md 4b): the training wired rows' switches; unset (the defaults) = round 3's rows
    ap.add_argument("--wired-depths", default=None, help="e.g. 2:0.5,3:0.35,4:0.15 (default: wire_flows.DEPTHS_TRAIN)")
    ap.add_argument("--wired-first-share", type=float, default=None, help="job 1 rows for this share of processes (0.3)")
    ap.add_argument("--wired-twin-share", type=float, default=None,
                    help="un-wired twin per wired row with this probability (1.0: 1:1 twins)")
    ap.add_argument("--wired-head-skip-sessions", action="store_true", default=None,
                    help="a mailbox flow (connect ... ) can be job B (wire_flows.HEAD_SKIP_SESSIONS)")
    ap.add_argument("--wired-in-loop-folders", action="store_true", default=None,
                    help="a folder filled inside a loop is a product (wire_flows.IN_LOOP_FOLDERS)")
    ap.add_argument("--wired-train-big", action="store_true", default=None,
                    help="depth >= 4 training rows use the eval length caps (wire_flows.TRAIN_DEPTH4_BIG)")
    a = ap.parse_args(argv)
    C.R.configure(a.catalog, a.schema)
    cat = C.load_cat(a.catalog)
    records = read_jsonl(a.records)
    val = read_jsonl(a.val_records) if a.val_records else None
    build(records, cat, a.out_dir, a.n_jobs, a.n_split, a.seed, val_records=val, n_val_jobs=a.n_val_jobs,
          n_val_split=a.n_val_split, skip=eval_skip_keys(a.skip_requests),
          guard=NoGuard() if a.no_leak_guard else leak_guard(), n_wired=a.n_wired, n_grammar_split=a.n_grammar_split,
          n_heldout_wired=a.n_heldout_wired, n_heldout_processes=a.n_heldout_processes,
          wired_opts=wired_opts_of(a))
    return 0


def wired_opts_of(a):
    """make_wired_rows keywords from the --wired-* flags that were given ({} when none was)."""
    import wire_flows as W
    opts = {"depths": W.parse_depths(a.wired_depths), "first_share": a.wired_first_share,
            "twin_share": a.wired_twin_share, "head_skip_sessions": a.wired_head_skip_sessions,
            "in_loop_folders": a.wired_in_loop_folders, "train_big": a.wired_train_big}
    return {k: v for k, v in opts.items() if v is not None}


if __name__ == "__main__":
    sys.exit(main())
