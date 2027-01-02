"""Round 4 SFT ("4one", recipe 5one; notes/ROUND4_FIX_PLAN.md 4b): the two NEW files of the plan's data table, made
only from the in-house generators (dataflow_families via gen_dataflow, compose_flows, make_jobs_data, the serving
splitter request_split), never from any outside model's text.

  splitjobs_train.jsonl (+ val_splitjobs.jsonl)   "one clause from the serving splitter, composed wording, 30% with
                       irrelevant earlier variables" (sft_setup.REFINE5_SPLITJOBS, 18% of the round).
                       Why: the server now answers a long request job by job in fast mode (Router._split_run), each job
                       given only the earlier variables vars_for_job picks (selective, plan 5.2). The 3jobs rows were
                       given EVERY earlier variable and the round-3 model then dropped a job's own read on independent
                       jobs; these rows show the job exactly as the server sends it, and in IRRELEVANT_SHARE of them
                       earlier variables the job does not use, so the model learns to leave them alone.
                       How: 2-4 train-tier generator records joined by compose_flows (make_jobs_data.compose_jobs: the
                       joined request must be cut by request_split.split_request into exactly the parts, every job's
                       flow is rebuilt in prefix order and passes ooa_reward + StrictCheck). One row per job, in the
                       make_jobs_data job-row format ({"kind": "flow", "request": job, "flow": its own flow,
                       "variables": [given], "source", "job", "of"}); "variables" is what the server would give
                       (ooa_server.vars_for_job over the earlier jobs' variables), plus, for IRRELEVANT_SHARE of the
                       rows, 1-MAX_IRRELEVANT earlier variables the job's flow never names (a job 1 borrows them from
                       another generator flow: an open agent's variables in Studio). The held-out file holds val-tier
                       processes only, jobs 2 and later, no row that is also a training row.
  bookkeep_train.jsonl bookkeeping drills (sft_setup.REFINE5_BOOKKEEP, 3%): flows that must pair connect / disconnect
                       (database, ftp, email ...), open or create / save / close (Excel, Word, PowerPoint), an empty
                       list started with core/set then list add_item / size, datatable to_records / from_records.
                       Why: composed answers drop the closing half of these pairs (plan 5.4 adds a repair for it at
                       serving; the model should not need it). Only gold flows that are already complete are kept:
                       repair.add_closers and repair.session_fix add nothing to them and ooa_reward finds no problem.
                       BOOK_COMPOSED_SHARE of them are 2-part composed processes (the pair inside a longer flow),
                       the rest single generator flows; the kinds are drawn by BOOK_KINDS weights.

Leaks: every prompt of the repo's eval/ sets and of the round-3 held-out eval dir (train_data/round3/4jobs/records/
eval) is excluded by the hash of its normalised text (beginner_score._norm), and so is every job the serving splitter
cuts from it; on top, gen_targeted.LeakGuard (beginner_score.LeakFilter: near-copies of the test prompts) and
compose_flows.skip_key (eval/compose_requests.jsonl processes) as make_jobs_data uses them. Family pairs in the held-out
tiers (compose_flows.tier) are never composed for training.

Records: --records FILE (generator records, kind flow, source dataflow:<module>.<family>; default the 2c2 records
train_data/dataflow_big/train_records.jsonl when it is there), else --gen-records of them made here with gen_dataflow
(seeded). Rows are rendered exactly as render_dataflow.py renders job rows (the sft_render folder's render_report
settings, catalog and SERVED examples file, no new requests in the example index, as make_round3_data does); a row that
does not fit the window is dropped, never cut into parts (a cut would break the pair a bookkeeping row is for).
Without an sft_render folder only the records are written (manifest "rendered": false).

Writes OUT/splitjobs_train.jsonl, OUT/val_splitjobs.jsonl, OUT/bookkeep_train.jsonl, their records in OUT/records/,
and OUT/manifest.json (counts, seed, options, skip reasons). --install copies the three row files into sft_render.
Each file draws from its own seeded generator: a seed gives the same files.

--chains N (a separate run; round 4 job RFT, notes/ROUND4_FIX_PLAN.md 4c, round3_run --round4-rft): only N train-tier
composed processes joined and held-out-checked as the split-job rows are, one row per process with its jobs as the
serving splitter cuts them and each job's gold flow and must list (make_chains), into OUT/records/jobrft_records.jsonl
and OUT/chains_manifest.json. Nothing is rendered: make_rft_data.py --chains samples the model on them job by job.

    python training/make_round4_data.py --out train_data/round4 [--seed 4] [--splitjobs 25000] [--bookkeep 6000]
        [--val-splitjobs 300] [--records FILE] [--gen-records 20000] [--sft-render DIR] [--plan-lite] [--install]
    python training/make_round4_data.py --out train_data/round4rft --chains 3000 [--seed 4] [--records FILE]
"""
import argparse
import copy
import hashlib
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RPA / "serving"))
sys.path.insert(1, str(RPA / "eval"))
import make_jobs_data as M      # noqa: E402  (compose_jobs, by_family, tier_ok, leak_guard, row_key)
import repair as RP             # noqa: E402
from reword import base_family  # noqa: E402

C, F, RS = M.C, M.F, M.RS

SPLITJOBS_N = 25000             # the plan: 18% of 82M tokens at about 600 tokens a row
BOOKKEEP_N = 6000               # 3% of the round
VAL_N = 300                     # held-out split-job rows (validation reads a few hundred)
GEN_RECORDS = 20000             # generator records made here when no --records file is there
IRRELEVANT_SHARE = 0.3          # rows given earlier variables the job never uses
MAX_IRRELEVANT = 4
PROCESS_SIZES = ((2, 0.45), (3, 0.4), (4, 0.15))    # jobs per composed process
PER_SEQ = 40                    # at most this many processes with one action sequence (as make_jobs_data)
BOOK_PER_SEQ = 20               # bookkeeping rows with one action sequence
BOOK_COMPOSED_SHARE = 0.35      # bookkeeping rows that are 2-part composed processes
BOOK_KINDS = (("connect", 0.3), ("office", 0.3), ("list", 0.2), ("records", 0.2))
HARD_GOLD_DROPOUT = 0.5         # plan 4b: gold dropout on composed rows and rows of HARD_ACTIONS+ actions
HARD_ACTIONS = 6                # (render_report's own value, 0.2, on every other row: Renderer.dropout_for)
COMPOSED_SOURCES = ("bookkeep:compose:",)
HELDOUT_DEFAULT = RPA / "train_data" / "round3" / "4jobs" / "records" / "eval"
CHAINS_FILE = "jobrft_records.jsonl"    # --chains: the job RFT's composed processes (make_rft_data.py --chains)
FILES = {"splitjobs": ("splitjobs_records.jsonl", "splitjobs_train.jsonl"),
         "val_splitjobs": ("val_splitjobs_records.jsonl", "val_splitjobs.jsonl"),
         "bookkeep": ("bookkeep_records.jsonl", "bookkeep_train.jsonl")}


# ------------------------------------------------------------------------------------------------------ leaks

def _norm(text):
    import beginner_score as BS
    return BS._norm(text)


def text_hash(text):
    return hashlib.sha1(_norm(text).encode("utf-8")).hexdigest()


class HeldOut:
    """Hashes of the normalised text of every held-out prompt: each prompt / request of the eval files, each item of a
    row's "jobs" list, and each job request_split cuts from a prompt (a split job must not be a clause of a test
    request either). hit(text) -> True for such a text."""

    FIELDS = ("prompt", "request")

    def __init__(self, dirs=(), files=()):
        self.hashes, self.files = set(), []
        paths = [Path(f) for f in files if f and Path(f).is_file()]
        for d in dirs:
            if d and Path(d).is_dir():
                paths += sorted(Path(d).glob("*.jsonl"))
        for p in paths:
            self.files.append(str(p))
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            self.add_row(json.loads(line))
                        except ValueError:
                            continue

    def add_row(self, row):
        if not isinstance(row, dict):
            return
        texts = [row.get(k) for k in self.FIELDS if isinstance(row.get(k), str)]
        texts += [j for j in row.get("jobs") or [] if isinstance(j, str)] if isinstance(row.get("jobs"), list) else []
        for t in texts:
            self.add(t)
            jobs = RS.split_request(t)
            if len(jobs) > 1:
                for j in jobs:
                    self.add(j)

    def add(self, text):
        if _norm(text):
            self.hashes.add(text_hash(text))

    def hit(self, text):
        return bool(_norm(text)) and text_hash(text) in self.hashes

    def __len__(self):
        return len(self.hashes)


# ------------------------------------------------------------------------------------------------------ inputs

def schema_default():
    if os.environ.get("OOA_SCHEMA"):
        return os.environ["OOA_SCHEMA"]
    if os.environ.get("OOA_PLATFORM"):
        return str(Path(os.environ["OOA_PLATFORM"]) / "contracts" / "flow-schema" / "flow.v1.json")
    return str(RPA / "platform" / "contracts" / "flow-schema" / "flow.v1.json")


def generate_records(n, seed, catalog, schema, log=print):
    """n generator records from every dataflow family (gen_dataflow.generate: StrictCheck, the checker, the grounding
    gate and the leak guard on each), from Random(seed)."""
    import gen_dataflow as G
    checker = G.Checker(catalog, schema)
    rep = {}
    t0 = time.time()
    rows = G.generate(G.load_families(), n, random.Random(seed), checker, G.LeakGuard(), G.StrictCheck(checker.cat),
                      report=rep)
    log(f"generated {len(rows):,} generator records in {time.time() - t0:.0f}s ({rep.get('sequences')} sequences)")
    return rows


# ------------------------------------------------------------------------------------------------- split jobs

def _vars_for_job(job, made):
    import ooa_server
    return ooa_server.vars_for_job(job, made)


def flow_names(flow):
    """Every name a job's flow declares or reads: an earlier variable with one of these names is not irrelevant."""
    return set(F._names_used(flow.get("steps") or [])) | {v.get("name") for v in flow.get("variables") or []
                                                          if isinstance(v, dict)}


def irrelevant_vars(flow, before, given, rng, pool):
    """1..MAX_IRRELEVANT variables the job's flow never names and that are not given already: from the earlier jobs'
    variables, else (a job 1, or none left) from another generator flow's variables (an open agent's variables)."""
    taken = flow_names(flow) | {v.get("name") for v in given}
    cand = [v for v in before if v.get("name") not in taken]
    for _ in range(4):
        if cand or not pool:
            break
        other = rng.choice(pool)["flow"]
        cand = [v for v in other.get("variables") or [] if isinstance(v, dict) and v.get("name")
                and v["name"] not in taken]
    if not cand:
        return []
    k = rng.randint(1, min(MAX_IRRELEVANT, len(cand)))
    pick = set(rng.sample(range(len(cand)), k))
    return [copy.deepcopy(v) for i, v in enumerate(cand) if i in pick]


def job_variables(row, rng, pool, irrelevant):
    """(variables given to the job, how many of them it never names): the server's choice (vars_for_job over the
    earlier jobs' variables), plus irrelevant ones when asked."""
    before = row["variables"]
    given = [copy.deepcopy(v) for v in _vars_for_job(row["request"], before)]
    if irrelevant:
        given += irrelevant_vars(row["flow"], before, given, rng, pool)
    names = flow_names(row["flow"])
    return given, sum(1 for v in given if v.get("name") not in names)


def make_splitjobs(records, n, rng, cat, split, skip, guard, held, exclude=frozenset(), exclude_requests=frozenset(),
                   render=None):
    """n split-job rows of the split's tier (train, or val: jobs 2 and later, no row of exclude / exclude_requests).
    render: Renderer (or None): a row is kept only when it renders within the window, its line in row["_line"].
    -> (rows, stats).

    IRRELEVANT_SHARE is the share of rows whose given variables hold one the job never names: the server's own choice
    already does for some (a pronoun in the job's first words gives it every earlier variable), the others get added
    ones while the running share is under IRRELEVANT_SHARE (half the time, so which rows get them stays random)."""
    val = split != "train"
    by = M.by_family(records)
    fams = sorted(by)
    lens = {f: [len(r["request"]) for r in by[f]] for f in fams}
    pool = [r for rs in by.values() for r in rs]
    why, shapes, seen_proc, seen_rows = Counter(), Counter(), set(), set()
    rows, procs, tries, given_n = [], Counter(), 0, Counter()
    irr = 0
    while len(rows) < n and tries < max(1, n) * 40 and len(fams) >= 2:
        tries += 1
        k = rng.choices([s for s, _ in PROCESS_SIZES], [w for _, w in PROCESS_SIZES])[0]
        fs = rng.sample(fams, min(k, len(fams)))
        if not M.tier_ok(fs, split):
            why["held-out pair"] += 1
            continue
        parts = [M.short_choice(by[f], lens[f], (C.MAX_REQUEST - 16 * k) // k, rng) for f in fs]
        got = M.compose_jobs(parts, rng, cat, skip, guard, why)
        if got is None:
            continue
        new, rec = got
        if held.hit(rec["request"]) or any(held.hit(r["request"]) for r in new):
            why["held-out prompt"] += 1
            continue
        if rec["request"] in seen_proc:
            why["same request"] += 1
            continue
        shape = tuple(C.must_of(rec["flow"]))
        if shapes[shape] >= PER_SEQ:
            why["sequence quota"] += 1
            continue
        out = []
        for r in new:
            if val and r["job"] == 1:
                why["val: job 1 left out"] += 1
                continue
            r = dict(r, source="splitjobs:" + r["source"].split(":", 1)[1])
            given, n_irr = job_variables(r, rng, pool, False)
            if not n_irr and irr < IRRELEVANT_SHARE * (len(rows) + len(out) + 1) and rng.random() < 0.5:
                given, n_irr = job_variables(r, rng, pool, True)
            r["variables"] = given
            key = M.row_key(r)
            if key in seen_rows or key in exclude or (val and r["request"] in exclude_requests):
                why["same as another row" if key in seen_rows else "val: same as a train row"] += 1
                continue
            seen_rows.add(key)
            r["irrelevant"] = n_irr
            if render is not None:
                r["_line"] = render(r)
                if r["_line"] is None:
                    why["does not fit the window"] += 1
                    continue
            irr += n_irr > 0
            out.append(r)
        if not out:
            continue
        shapes[shape] += 1
        seen_proc.add(rec["request"])
        procs[len(parts)] += 1
        for r in out:
            given_n[min(len(r["variables"]), 5)] += 1
        rows.extend(out)
    rows = rows[:n]
    stats = {"rows": len(rows), "processes": dict(sorted(procs.items())), "tries": tries,
             "with_irrelevant": sum(1 for r in rows if r["irrelevant"] > 0),
             "irrelevant_share": round(sum(1 for r in rows if r["irrelevant"] > 0) / max(1, len(rows)), 3),
             "jobs": dict(sorted(Counter(r["job"] for r in rows).items())),
             "given_variables": {str(k): v for k, v in sorted(given_n.items())}, "skipped": dict(why.most_common())}
    return rows, stats


# ------------------------------------------------------------------------------------- job RFT prompts (plan 4c)

def make_chains(records, n, rng, cat, skip, guard, held):
    """n train-tier composed processes for the round-4 job RFT (notes/ROUND4_FIX_PLAN.md 4c; make_rft_data.py
    --chains samples them): 2-4 generator records joined by compose_flows exactly as make_splitjobs joins them (the
    serving splitter must cut the joined request into exactly the parts, every job's gold rebuilt in prefix order and
    checked), none held out (HeldOut on the request and on every job), at most PER_SEQ per action sequence. A row:
    {"kind": "chain", "request", "jobs": [job texts in order], "flows": [each job's gold flow], "must": [each job's
    must list], "families": [each job's generator family], "source": "jobrft:<families>"}. The gold earlier variables
    are not kept: the sampler gives each job what the model's OWN earlier answers declared. -> (rows, stats)."""
    by = M.by_family(records)
    fams = sorted(by)
    lens = {f: [len(r["request"]) for r in by[f]] for f in fams}
    why, shapes, seen, procs = Counter(), Counter(), set(), Counter()
    rows, tries = [], 0
    while len(rows) < n and tries < max(1, n) * 40 and len(fams) >= 2:
        tries += 1
        k = rng.choices([s for s, _ in PROCESS_SIZES], [w for _, w in PROCESS_SIZES])[0]
        fs = rng.sample(fams, min(k, len(fams)))
        if not M.tier_ok(fs, "train"):
            why["held-out pair"] += 1
            continue
        parts = [M.short_choice(by[f], lens[f], (C.MAX_REQUEST - 16 * k) // k, rng) for f in fs]
        got = M.compose_jobs(parts, rng, cat, skip, guard, why)
        if got is None:
            continue
        new, rec = got
        if held.hit(rec["request"]) or any(held.hit(r["request"]) for r in new):
            why["held-out prompt"] += 1
            continue
        if rec["request"] in seen:
            why["same request"] += 1
            continue
        shape = tuple(C.must_of(rec["flow"]))
        if shapes[shape] >= PER_SEQ:
            why["sequence quota"] += 1
            continue
        shapes[shape] += 1
        seen.add(rec["request"])
        procs[len(new)] += 1
        rows.append({"kind": "chain", "request": rec["request"], "jobs": [r["request"] for r in new],
                     "flows": [r["flow"] for r in new], "must": [C.must_of(r["flow"]) for r in new],
                     "families": [base_family(p) for p in parts], "source": "jobrft:" + "+".join(base_family(p)
                                                                                               for p in parts)})
    stats = {"rows": len(rows), "processes": dict(sorted(procs.items())), "jobs": sum(len(r["jobs"]) for r in rows),
             "families": len({f for r in rows for f in r["families"]}), "tries": tries,
             "skipped": dict(why.most_common())}
    return rows, stats


def build_chains(records, cat, out, seed, n, skip=(), guard=None, held=None, log=print):
    """The job RFT prompts alone (--chains): OUT/records/jobrft_records.jsonl and OUT/chains_manifest.json, from their
    own seeded generator (seed x 1000 + 4: none of the other files' draws). -> manifest dict."""
    guard = guard or M.NoGuard()
    held = held or HeldOut()
    out = Path(out)
    (out / "records").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, st = make_chains(records, n, random.Random(seed * 1000 + 4), cat, skip, guard, held)
    write_lines(out / "records" / CHAINS_FILE, [json.dumps(r, ensure_ascii=False) + "\n" for r in rows])
    log(f"jobrft chains: {len(rows):,} processes  " + json.dumps({k: v for k, v in st.items() if k != "skipped"}))
    man = {"seed": seed, "asked": n, "file": f"records/{CHAINS_FILE}", "report": st, "input_records": len(records),
           "held_out_hashes": len(held), "held_out_files": held.files, "minutes": round((time.time() - t0) / 60, 1)}
    with open(out / "chains_manifest.json", "w", encoding="utf-8") as fo:
        json.dump(man, fo, indent=1)
    return man


# --------------------------------------------------------------------------------------------------- bookkeeping

def _actions(flow):
    return [s.get("action") for s in RP.walk(flow.get("steps") or []) if isinstance(s, dict)
            and isinstance(s.get("action"), str)]


def _empty_list_starts(flow):
    return {(s.get("args") or {}).get("variable") for s in RP.walk(flow.get("steps") or [])
            if isinstance(s, dict) and s.get("action") == "core/set" and isinstance(s.get("args"), dict)
            and s["args"].get("value") == []}


def book_kinds(flow):
    """The bookkeeping kinds a flow holds, in BOOK_KINDS order: "connect" (every <toolkit>/connect has its
    disconnect), "office" (Excel / Word / PowerPoint opened or created, and closed), "list" (an empty list started with
    core/set, then list add_item or size), "records" (datatable to_records / from_records). A connect without its
    disconnect or an open without its close gives no kind at all: the row would teach the wrong half."""
    acts = set(_actions(flow))
    kinds = []
    conns = {a.rsplit("/", 1)[0] for a in acts if a.endswith("/connect")}
    if conns:
        if any(t + "/disconnect" not in acts for t in conns):
            return []
        kinds.append("connect")
    office = [t for t, (opens, close) in RP.CLOSE_OPENS.items() if acts & opens]
    if office:
        if any(RP.CLOSE_OPENS[t][1] not in acts for t in office):
            return []
        kinds.append("office")
    if _empty_list_starts(flow) and acts & {"ooa.list/add_item", "ooa.list/size"}:
        kinds.append("list")
    if acts & {"ooa.datatable/to_records", "ooa.datatable/from_records"}:
        kinds.append("records")
    return kinds


def complete(flow, cat):
    """True when the gold is already whole: add_closers and session_fix add nothing, and the checker passes."""
    a, b = copy.deepcopy(flow), copy.deepcopy(flow)
    if RP.add_closers(a, cat) or RP.session_fix(b, cat):
        return False
    text = json.dumps(flow, ensure_ascii=False)
    return len(text) <= C.MAX_JSON and not C.R.problems(text)


def make_bookkeep(records, n, rng, cat, skip, guard, held, render=None):
    """n bookkeeping rows: BOOK_KINDS drawn by weight (a kind with no rows left gives its draws to the others), about
    BOOK_COMPOSED_SHARE composed with a train-tier partner. render: as make_splitjobs (a flow too long for the window
    is never cut into parts here: a part would lose the closing half of its pair). -> (rows, stats)."""
    why = Counter()
    by = M.by_family(records)
    fams = sorted(by)
    buckets = defaultdict(list)
    for r in records:
        if not M.usable(r):
            continue
        ks = book_kinds(r["flow"])
        if not ks:
            continue
        if not complete(r["flow"], cat):
            why["candidate: not complete"] += 1
            continue
        buckets[ks[0]].append(r)
    for b in buckets.values():
        rng.shuffle(b)
    names = [k for k, _ in BOOK_KINDS]
    weights = dict(BOOK_KINDS)
    rows, seen, per_seq, made, tries = [], set(), Counter(), Counter(), 0
    composed = 0
    while len(rows) < n and tries < max(1, n) * 30:
        tries += 1
        live = [k for k in names if buckets[k]]
        if not live:
            break
        kind = rng.choices(live, [weights[k] for k in live])[0]
        rec = rng.choice(buckets[kind])
        if rng.random() < BOOK_COMPOSED_SHARE and len(rec["request"]) <= C.MAX_PART and len(fams) >= 2:
            got = book_composed(rec, by, fams, rng, cat, skip, why)
            if got is None:
                continue
            row = got
        else:
            row = {"kind": "flow", "request": rec["request"], "flow": copy.deepcopy(rec["flow"]),
                   "source": "bookkeep:" + str(rec.get("source") or "")}
        if row["request"].lower() in seen:
            why["same request"] += 1
            if not row["source"].startswith("bookkeep:compose:"):
                buckets[kind].remove(rec)         # a single is used once
            continue
        # a composed row is checked job by job too (as make_splitjobs checks every job): a single held-out clause
        # inside a longer training request would still teach the answer to that clause of a test request
        if held.hit(row["request"]) or guard.leaks(row["request"]) or \
                any(held.hit(j) for j in RS.split_request(row["request"])):
            why["held-out or close to an eval prompt"] += 1
            continue
        seq = tuple(C.must_of(row["flow"]))
        if per_seq[seq] >= BOOK_PER_SEQ:
            why["sequence quota"] += 1
            continue
        if render is not None:
            row["_line"] = render(row)
            if row["_line"] is None:
                why["does not fit the window"] += 1
                if not row["source"].startswith("bookkeep:compose:"):
                    buckets[kind].remove(rec)
                continue
        per_seq[seq] += 1
        seen.add(row["request"].lower())
        row["bookkeeping"] = book_kinds(row["flow"])
        made[kind] += 1
        composed += row["source"].startswith("bookkeep:compose:")
        rows.append(row)
    stats = {"rows": len(rows), "composed": composed, "by_kind": dict(made),
             "candidates": {k: len(buckets[k]) for k in names},
             "kinds_held": dict(Counter(k for r in rows for k in r["bookkeeping"])), "tries": tries,
             "skipped": dict(why.most_common())}
    return rows, stats


def book_composed(rec, by, fams, rng, cat, skip, why):
    """rec joined with one train-tier part of another family (either order); None unless the joined flow still holds
    a complete bookkeeping pair."""
    fa = base_family(rec)
    fb = rng.choice(fams)
    if fb == fa or not M.tier_ok([fa, fb], "train"):
        why["composed: same family or held-out pair"] += 1
        return None
    other = rng.choice(by[fb])
    parts = [rec, other] if rng.random() < 0.5 else [other, rec]
    got = C.compose(parts, rng, cat)
    if got is None:
        why["composed: compose rejected"] += 1
        return None
    fs = [base_family(p) for p in parts]
    if C.skip_key(dict(got, source="compose:" + "+".join(fs))) in skip or C.skip_key(got) in skip:
        why["composed: eval process"] += 1
        return None
    if not book_kinds(got["flow"]) or not complete(got["flow"], cat):
        why["composed: pair not complete"] += 1
        return None
    return {"kind": "flow", "request": got["request"], "flow": got["flow"], "source": "bookkeep:compose:" + "+".join(fs)}


# -------------------------------------------------------------------------------------------------------- render

class Renderer:
    """One file's chat rows as render_dataflow.py renders them: the sft_render folder's settings (render_report.json),
    catalog and SERVED examples file, no new request in the example index (as make_round3_data renders job rows), the
    file's own Random(f"{seed}:{name}"). r(record) -> the row's jsonl line, or None when it is unusable or does not fit
    the window (row_fits; never cut into parts). counts: written / unusable / too_long."""

    def __init__(self, sft, name, plan_lite=False):
        import retrieval
        sft = Path(sft)
        rep = json.load(open(sft / "render_report.json", encoding="utf-8"))["settings"]
        entries = [json.loads(l) for l in open(sft / "catalog.jsonl", encoding="utf-8") if l.strip()]
        self.cat = {e["id"]: e for e in entries}
        self.index = retrieval.ActionIndex(entries)
        ex = sft / "examples.jsonl"
        base = [json.loads(l) for l in open(ex, encoding="utf-8") if l.strip()] if ex.exists() else []
        self.ex_index = F.ExampleIndex(base)
        self.opts = dict(answer_format=rep["answer_format"], gold_dropout=rep["gold_dropout"],
                         dropout_frac=tuple(rep["dropout_frac"]),
                         context_version=rep.get("context_version") or F.CONTEXT_V1)
        self.k, self.vr, self.mc, self.mt = rep["k"], rep["variables_rate"], rep["max_chars"], rep["max_tokens"]
        self.rng = random.Random(f"{rep['seed']}:{name}")
        self.lite = None
        if plan_lite:
            import sft_setup as T
            self.lite = T.plan_lite_row
        self.counts = Counter()

    def dropout_for(self, rec):
        """Gold dropout of one row (plan 4b): HARD_GOLD_DROPOUT on composed rows and on flows of HARD_ACTIONS or more
        actions, render_report's own value elsewhere. Serving misses needed actions more often on exactly those rows
        (ooa_format.GOLD_DROPOUT's note: 16% of 6+-action requests against 11% overall), so they are where the model
        must learn to write an action the context did not show."""
        hard = str(rec.get("source") or "").startswith(COMPOSED_SOURCES) or \
            len(F.actions_of(rec.get("flow") or {})) >= HARD_ACTIONS
        return HARD_GOLD_DROPOUT if hard else self.opts["gold_dropout"]

    def __call__(self, rec):
        rec = {k: v for k, v in rec.items() if not k.startswith("_")}
        opts = dict(self.opts, gold_dropout=self.dropout_for(rec))
        self.counts["hard_dropout"] += opts["gold_dropout"] != self.opts["gold_dropout"]
        row = F.render_chat(rec, self.cat, self.index, self.ex_index, self.rng, self.k, self.vr, self.mc, self.mt,
                            **opts)
        if row is None:
            self.counts["unusable"] += 1
            return None
        if not F.row_fits(row, self.mc, self.mt):
            self.counts["too_long"] += 1
            return None
        self.counts["written"] += 1
        line = json.dumps(row, ensure_ascii=False) + "\n"
        return self.lite(line) if self.lite else line

    def report(self):
        return dict(self.counts, context_version=self.opts["context_version"], max_tokens=self.mt,
                    gold_dropout=self.opts["gold_dropout"], hard_gold_dropout=HARD_GOLD_DROPOUT)


# ------------------------------------------------------------------------------------------------------- running

def write_lines(path, lines):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fo:
        fo.writelines(lines)
    os.replace(tmp, path)


def build(records, cat, out, seed, n_splitjobs=SPLITJOBS_N, n_bookkeep=BOOKKEEP_N, n_val=VAL_N, skip=(),
          guard=None, held=None, sft=None, plan_lite=False, log=print):
    """Every file into out: the records always, the rendered rows when sft has a render_report.json (then each count
    is of rows that fit the window). -> manifest dict."""
    guard = guard or M.NoGuard()
    held = held or HeldOut()
    out = Path(out)
    (out / "records").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rendered = bool(sft) and (Path(sft) / "render_report.json").exists()
    if not rendered:
        log(f"no render_report.json in {sft}: records only (render them with render_dataflow.py)")
    rnd = {name: Renderer(sft, train_file, plan_lite) if rendered else None
           for name, (_rec, train_file) in FILES.items()}
    rec_rows, report = {}, {}
    rows, st = make_splitjobs(records, n_splitjobs, random.Random(seed * 1000 + 1), cat, "train", skip, guard, held,
                              render=rnd["splitjobs"])
    rec_rows["splitjobs"], report["splitjobs"] = rows, st
    log(f"splitjobs: {len(rows):,} rows  " + json.dumps({k: v for k, v in st.items() if k != "skipped"}))
    keys, reqs = {M.row_key(r) for r in rows}, {r["request"] for r in rows}
    rows, st = make_splitjobs(records, n_val, random.Random(seed * 1000 + 2), cat, "val", skip, guard, held,
                              exclude=keys, exclude_requests=reqs, render=rnd["val_splitjobs"])
    rec_rows["val_splitjobs"], report["val_splitjobs"] = rows, st
    log(f"val_splitjobs: {len(rows):,} rows")
    rows, st = make_bookkeep(records, n_bookkeep, random.Random(seed * 1000 + 3), cat, skip, guard, held,
                             render=rnd["bookkeep"])
    rec_rows["bookkeep"], report["bookkeep"] = rows, st
    log(f"bookkeep: {len(rows):,} rows  " + json.dumps({k: v for k, v in st.items() if k != "skipped"}))
    counts = {}
    for name, (rec_file, train_file) in FILES.items():
        rs = rec_rows[name]
        write_lines(out / "records" / rec_file, [json.dumps({k: v for k, v in r.items() if k != "_line"},
                                                            ensure_ascii=False) + "\n" for r in rs])
        if rendered:
            write_lines(out / train_file, [r["_line"] for r in rs])
            counts[train_file] = dict(rnd[name].report(), rows=len(rs))
    man = {"seed": seed, "asked": {"splitjobs": n_splitjobs, "val_splitjobs": n_val, "bookkeep": n_bookkeep},
           "records": {FILES[k][0]: len(v) for k, v in rec_rows.items()}, "rendered": rendered,
           "rows": counts, "sft_render": str(sft) if sft else None, "plan_lite": plan_lite,
           "input_records": len(records), "held_out_hashes": len(held), "held_out_files": held.files,
           "irrelevant_share": IRRELEVANT_SHARE, "report": report, "minutes": round((time.time() - t0) / 60, 1)}
    with open(out / "manifest.json", "w", encoding="utf-8") as fo:
        json.dump(man, fo, indent=1)
    return man


def install(out, sft, log=print):
    """The row files copied into sft_render (where train_pc --recipe 5one reads them)."""
    for _rec, train_file in FILES.values():
        src = Path(out) / train_file
        if src.exists():
            shutil.copy2(src, Path(sft) / train_file)
            log(f"installed {train_file} -> {sft}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--splitjobs", type=int, default=SPLITJOBS_N)
    ap.add_argument("--bookkeep", type=int, default=BOOKKEEP_N)
    ap.add_argument("--val-splitjobs", type=int, default=VAL_N)
    ap.add_argument("--records", default=None, help="generator records (default: train_data/dataflow_big/"
                                                   "train_records.jsonl when there, else --gen-records made here)")
    ap.add_argument("--gen-records", type=int, default=GEN_RECORDS)
    ap.add_argument("--catalog", default=str(RPA / "data" / "catalog" / "catalog.jsonl"))
    ap.add_argument("--schema", default=schema_default())
    ap.add_argument("--sft-render", default=str(RPA / "train_data" / "sft_render"))
    ap.add_argument("--eval-dir", nargs="*", default=[str(RPA / "eval")], help="held-out prompt folders (*.jsonl)")
    ap.add_argument("--heldout-dir", nargs="*", default=[str(HELDOUT_DEFAULT)],
                    help="the round-3 held-out eval sets (*.jsonl)")
    ap.add_argument("--skip-requests", nargs="*", default=[str(RPA / "eval" / "compose_requests.jsonl")])
    ap.add_argument("--no-leak-guard", action="store_true", help="skip the fuzzy eval-prompt check (tests only)")
    ap.add_argument("--plan-lite", action="store_true", help="answers in plan-lite (sft_setup.plan_lite_row)")
    ap.add_argument("--install", action="store_true", help="copy the row files into --sft-render")
    ap.add_argument("--chains", type=int, default=0, help="only the job RFT prompts: this many train-tier composed "
                    "processes into OUT/records/jobrft_records.jsonl (round 4 plan 4c; no rows rendered)")
    a = ap.parse_args(argv)
    C.R.configure(a.catalog, a.schema)
    cat = C.load_cat(a.catalog)
    src = Path(a.records) if a.records else RPA / "train_data" / "dataflow_big" / "train_records.jsonl"
    if src.exists():
        records = M.read_jsonl(src)
        print(f"{len(records):,} generator records from {src}")
    elif a.records:
        raise SystemExit(f"no records file {src}")
    else:
        records = generate_records(a.gen_records, a.seed, a.catalog, a.schema)
    held = HeldOut(dirs=list(a.eval_dir) + list(a.heldout_dir))
    print(f"held-out prompts: {len(held):,} hashes from {len(held.files)} files")
    if a.chains > 0:
        man = build_chains(records, cat, a.out, a.seed, a.chains, skip=M.eval_skip_keys(a.skip_requests),
                           guard=M.NoGuard() if a.no_leak_guard else M.leak_guard(), held=held)
        print(json.dumps({"chains": man["report"]["rows"], "jobs": man["report"]["jobs"], "minutes": man["minutes"]}))
        return 0 if man["report"]["rows"] else 1
    man = build(records, cat, a.out, a.seed, a.splitjobs, a.bookkeep, a.val_splitjobs,
                skip=M.eval_skip_keys(a.skip_requests), guard=M.NoGuard() if a.no_leak_guard else M.leak_guard(),
                held=held, sft=a.sft_render, plan_lite=a.plan_lite)
    if a.install and man["rendered"]:
        install(a.out, a.sft_render)
    print(json.dumps({"records": man["records"], "rows": {k: v.get("rows") for k, v in man["rows"].items()},
                      "minutes": man["minutes"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
