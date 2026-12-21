"""State rows (round 3 stage 3b, data G3, kind "continue"; no AI model): teach the step path (serving Router._step_run)
to write a long request one block at a time.

A step prompt is the WHOLE request, then the state, then the normal context (serving/request_split.py builds the
state lines, here and in the server, so the two prompts are the same byte for byte):

  <request>
  ### Done so far:
  1. email/get_unread -> $mails
  2. loop $mails: (email/save_attachments -> $files)
  ### Live variables: $files(List), $mails(List)
  ### Context ...

and the answer is the next block's Plan + Flow (the job's flow, with the done blocks' variables given as the open
agent's variables, as Router._split_run gives them), or "All parts done." when nothing is left.

Processes cut into blocks (every block passes make_jobs_data.flow_problems with the earlier variables given, an
output a later block reads aside: block_problems):
  wired     wire_flows processes (G1: a later job reads what an earlier one made), depth 2/3/4: depth 3 and 4 appear
            only here and as job rows, never whole, so nothing is cut at the 2020-token cap
  composed  compose_flows joins of train-tier family pairs, cut at the job boundaries (make_jobs_data.prefix_jobs)
  linked    single generator / dataflow_big flows cut at data links (make_jobs_data.link_cuts: a later block reads
            what an earlier block made), into 2 or 3 blocks
Rows per process: one per prefix (0 .. n-1 blocks done, the target the next block), one stop row (every block done)
and one distractor row (a later block that is already written sits in the done list; the target is the first block
not written yet). The kept rows hold about STOP_SHARE stop rows and DISTRACTOR_SHARE distractor rows.

--from-samples FILE (DAgger style, about SAMPLE_SHARE of the continue rows when given): jsonl rows of the model's own
long answers for processes of state_processes.jsonl ({"request", "jobs": [{"flow", "before"}], ..., "answer"}). The
answer is cut at the longest prefix that aligns exactly with the gold's first k jobs (reward_v4.align: every step
aligned both ways and every gold edge kept); the done list is the model's own steps, the target the gold's job k+1
(its earlier variables renamed to the model's names). An answer with no aligned prefix gives the gold prefix row.

    python training/make_state_rows.py RECORDS OUT_DIR [--n 12000] [--seed 5] [--big-records FILE]
                                       [--from-samples FILE] [--catalog CAT] [--schema SCHEMA]
    python training/make_state_rows.py --render STATE_RECORDS SFT_RENDER OUT_DIR [--base-examples FILE]
writes OUT_DIR/state_records.jsonl (neutral records), state_processes.jsonl (the processes, to sample the model on)
and state_report.json; --render writes OUT_DIR/state_train.jsonl (chat rows, the settings of SFT_RENDER's
render_report.json, as render_dataflow.py renders the rest).
"""
import argparse, copy, json, os, random, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "serving"))
import compose_flows as C       # noqa: E402
import make_jobs_data as M      # noqa: E402
import request_split as RS      # noqa: E402
from reword import base_family  # noqa: E402

SOURCES = (("wired", 0.5), ("composed", 0.25), ("linked", 0.25))
WIRED_DEPTHS = ((2, 0.4), (3, 0.35), (4, 0.25))
STOP_SHARE = 0.15               # rows whose answer is the stop (round 4 passes --stop-share 0.35: 99 of 150 step
                                # runs in round 3 never said "All parts done"); the default keeps round 3's rows
DISTRACTOR_SHARE = 0.10         # rows with a later block already in the done list
SAMPLE_SHARE = 0.30             # continue rows cut from the model's own answers (when samples are given)
PER_SEQ = 30                    # processes per action sequence
MAX_REQUEST = 1100              # a depth-4 request is longer than a composed one (wire_flows.EVAL_MAX_REQUEST)


# ---------------------------------------------------------------------------------------------- processes

def block_problems(cat, request, flows, k):
    """make_jobs_data.flow_problems of block k of the blocks flows, the earlier blocks' variables given; an output no
    step of block k reads is not a problem when a later block reads it (a block cut before a data link)."""
    given = set()
    for f in flows[:k]:
        given |= {v["name"] for v in f.get("variables") or [] if isinstance(v, dict)}
    later = set()
    for f in flows[k + 1:]:
        later |= M.read_by(f.get("steps") or [])
    waived = {f"output '{n}' of " for n in later}
    return [p for p in M.flow_problems(cat, request, flows[k], given)
            if not any(p.startswith(w) and p.endswith(" is never used") for w in waived)]


def blocks_of(jobs):
    """[(job flow, before)] -> the process dict's "jobs" list."""
    return [{"flow": f, "before": copy.deepcopy(b)} for f, b in jobs]


def wired_process(rec, proc, cat, why):
    """A wire_flows process -> process dict (its blocks are its slices), or None."""
    jobs, given = [], []
    for k, (r, sl) in enumerate(zip(proc["parts"], proc["slices"]), 1):
        flow = M.job_flow(r["flow"], rec["flow"]["variables"], sl)
        if not C.must_of(flow):
            why["wired: block with no real action"] += 1
            return None
        jobs.append((flow, given))
        given = M.add_variables(given, flow["variables"])
    flows = [f for f, _ in jobs]
    if any(block_problems(cat, rec["request"], flows, k) for k in range(len(flows))):
        why["wired: block flow problems"] += 1
        return None
    W = _wire()
    gold = [W.job_gold(proc, k) for k in range(1, len(jobs) + 1)]
    return {"request": rec["request"], "source": "state:" + rec["source"], "jobs": blocks_of(jobs),
            "gold": [{"parts": p, "glue_edges": e} for p, e in gold]}


def composed_process(parts, rng, cat, skip, guard, why):
    rec = C.compose(parts, rng, cat)
    if rec is None:
        why["composed: compose rejected"] += 1
        return None
    if C.skip_key(rec) in skip:
        why["composed: eval process"] += 1
        return None
    if guard.leaks(rec["request"]):
        why["composed: close to an eval prompt"] += 1
        return None
    built = M.prefix_jobs([r["flow"] for r in parts])
    if built is None or [s for f, _ in built for s in f["steps"]] != rec["flow"]["steps"]:
        why["composed: prefix rebuild differs"] += 1
        return None
    flows = [f for f, _ in built]
    if any(not C.must_of(f) or block_problems(cat, rec["request"], flows, k) for k, f in enumerate(flows)):
        why["composed: block flow problems"] += 1
        return None
    return {"request": rec["request"], "source": "state:" + rec["source"], "jobs": blocks_of(built)}


def linked_process(rec, rng, cat, guard, why):
    """A single flow cut at 1-2 data links (make_jobs_data.link_cuts) into 2-3 blocks, or None."""
    flow = rec["flow"]
    top = flow.get("steps") or []
    if not all(isinstance(s, dict) for s in top):
        why["linked: odd steps"] += 1
        return None
    cuts = M.link_cuts(flow)
    if not cuts:
        why["linked: no linked cut"] += 1
        return None
    picked = sorted(rng.sample(cuts, min(len(cuts), rng.choice((1, 2)))))
    if guard.leaks(rec["request"]):
        why["linked: close to an eval prompt"] += 1
        return None
    variables = [v for v in flow.get("variables") or [] if isinstance(v, dict) and v.get("name")]
    bounds = [0] + picked + [len(top)]
    jobs, given = [], []
    for k in range(len(bounds) - 1):
        job = M.job_flow(flow, variables, top[bounds[k]:bounds[k + 1]])
        if not C.must_of(job):
            why["linked: block with no real action"] += 1
            return None
        jobs.append((job, given))
        given = M.add_variables(given, job["variables"])
    flows = [f for f, _ in jobs]
    if any(block_problems(cat, rec["request"], flows, k) for k in range(len(flows))):
        why["linked: block flow problems"] += 1
        return None
    return {"request": " ".join(rec["request"].split()), "source": "state:link:" + base_family(rec),
            "jobs": blocks_of(jobs)}


# ---------------------------------------------------------------------------------------------- rows

def state_row(proc, done_idx, target, rng=None, prefix="gold", done=None, before=None):
    """One "continue" record: the blocks done_idx (in that order) written, the target block next (None: the stop).
    done / before: the done blocks' steps and the variables (a sample prefix's own); default the gold's."""
    jobs = proc["jobs"]
    if done is None:
        done = [copy.deepcopy(jobs[i]["flow"]["steps"]) for i in done_idx]
    if before is None:
        before = []
        for i in done_idx:
            before = M.add_variables(before, jobs[i]["flow"]["variables"])
    row = {"kind": "continue", "request": proc["request"], "done": done, "variables": before,
           "source": proc["source"], "of": len(jobs), "prefix": prefix,
           "distractor": list(done_idx) != list(range(len(done_idx)))}
    if target is None:
        row.update(stop=True, answer=RS.STOP_ANSWER, job=len(jobs) + 1)
    else:
        row.update(stop=False, flow=copy.deepcopy(jobs[target]["flow"]), job=target + 1)
        if proc.get("gold"):
            row.update(copy.deepcopy(proc["gold"][target]))
    return row


def _depends(proc, m, lo):
    """Whether block m shares a variable with blocks lo..m-1 (reads what they made or wrote, or the same input): such
    a block cannot be written before them."""
    mine = set(RS.used_names(proc["jobs"][m]["flow"]["steps"]))
    return any(mine & set(RS.used_names(proc["jobs"][i]["flow"]["steps"])) for i in range(lo, m))


def distractor_row(proc, rng):
    """Blocks 0..k-1 and a later block m (one that shares no variable with blocks k..m-1) done; the target is block k."""
    n = len(proc["jobs"])
    opts = [(k, m) for k in range(n - 1) for m in range(k + 1, n) if not _depends(proc, m, k)]
    if not opts:
        return None
    k, m = rng.choice(opts)
    return state_row(proc, list(range(k)) + [m], k)


def process_rows(proc, rng):
    """(continue rows, stop row, distractor row or None) of one process."""
    n = len(proc["jobs"])
    cont = [state_row(proc, list(range(k)), k) for k in range(n)]
    return cont, state_row(proc, list(range(n)), None), distractor_row(proc, rng)


# ---------------------------------------------------------------------------------------------- model samples

def _rv(cat_path=None):
    try:
        import reward_v4 as RV
    except Exception:          # noqa: BLE001  (no reward_v4: gold prefixes only)
        return None
    if cat_path:
        RV.configure(cat_path)
    return RV


def _aligned(RV, answer_flow, gold_flow, given):
    """Whether the answer's steps and the gold's align exactly: every non-skip step matched both ways and every gold
    edge between them kept. Returns the gold -> answer map, or None."""
    g2a, A, G = RV.align(answer_flow, gold_flow, given)
    if any(j not in g2a for j in G.seq) or set(A.seq) - {g2a[j] for j in G.seq}:
        return None
    a_edges = A.edges
    for p, ok, c, k in G.edges:
        if p not in g2a or c not in g2a or (g2a[p], ok, g2a[c], k) not in a_edges:
            return None
    return g2a, A, G


def _gold_prefix(proc, k):
    steps, variables = [], []
    for j in proc["jobs"][:k]:
        steps += copy.deepcopy(j["flow"]["steps"])
        variables = M.add_variables(variables, j["flow"]["variables"])
    return {"variables": variables, "steps": steps}


def sample_row(proc, answer, cat, rv, why):
    """The DAgger row of one model answer: (row, k) with the answer cut at its longest prefix that aligns exactly with
    the gold's first k blocks; k == len(jobs): the whole answer aligned (a stop row). None when nothing aligns."""
    try:
        _, _, full, _ = rv.read_answer(answer, proc["request"])
    except Exception:          # noqa: BLE001
        full = None
    if not isinstance(full, dict) or not isinstance(full.get("steps"), list):
        why["sample: no flow"] += 1
        return None
    full = _plain_names(full)
    top = [s for s in full["steps"] if isinstance(s, dict)]
    n = len(proc["jobs"])
    for k in range(n, 0, -1):
        gold = _gold_prefix(proc, k)
        bounds = _gold_bounds(proc, k)
        for i in range(len(top), 0, -1):
            got = _aligned(rv, {"variables": full.get("variables") or [], "steps": top[:i]}, gold, ())
            if got is None:
                continue
            blocks = _cut_blocks(top[:i], got, bounds)
            if blocks is None:
                continue
            before = M.job_flow(full, full.get("variables") or [], top[:i])["variables"]
            if k == n:
                return state_row(proc, list(range(n)), None, prefix="sample", done=blocks, before=before), k
            target = _renamed(proc["jobs"][k]["flow"], got)
            flows = [{"variables": before, "steps": []}] + [j["flow"] for j in proc["jobs"][k + 1:]]
            if target is None or block_problems(cat, proc["request"], flows[:1] + [target] + flows[1:], 1):
                why["sample: target does not read the answer's names"] += 1
                continue
            sp = dict(proc, jobs=[dict(j) for j in proc["jobs"]])
            sp["jobs"][k] = {"flow": target, "before": before}
            return state_row(sp, list(range(k)), k, prefix="sample", done=blocks, before=before), k
    why["sample: no aligned prefix"] += 1
    return None


def _plain_names(flow):
    """$name$ references as $name (records write $name; the expander may write either)."""
    import re
    text = re.sub(r"\$([A-Za-z_]\w*)\$", r"$\1", json.dumps(flow, ensure_ascii=False))
    return json.loads(text)


def _gold_bounds(proc, k):
    """Walk-order index ranges of the gold's first k blocks in their concatenation."""
    import ooa_reward as R
    out, at = [], 0
    for j in proc["jobs"][:k]:
        n = len(R.walk_tree(j["flow"]["steps"]))
        out.append((at, at + n))
        at += n
    return out


def _cut_blocks(top, got, bounds):
    """The answer's top-level steps cut where the gold's blocks end (by the block of each aligned top-level step;
    an unaligned one, a log, stays with the block before it). None when the blocks would not be in order."""
    g2a, A, G = got
    a2g = {a: g for g, a in g2a.items()}
    tops = [n["i"] for n in A.nodes if n["parent"] is None]
    blocks, cur, block_of = [[] for _ in bounds], 0, None
    for pos, i in enumerate(tops):
        g = a2g.get(i)
        if g is None:
            inner = [a2g[n["i"]] for n in A.nodes if n["path"] and n["path"][0][0] == i and n["i"] in a2g]
            g = inner[0] if inner else None
        if g is not None:
            block_of = next(b for b, (lo, hi) in enumerate(bounds) if lo <= g < hi)
            if block_of < cur:
                return None
            cur = block_of
        blocks[cur].append(copy.deepcopy(top[pos]))
    return blocks if all(blocks) else None


def _renamed(flow, got):
    """The gold block with the earlier blocks' variables renamed to the names the answer gave them."""
    g2a, A, G = got
    ren = {}
    for g, a in g2a.items():
        gs, as_ = G.nodes[g]["step"], A.nodes[a]["step"]
        go, ao = gs.get("out"), as_.get("out")
        if isinstance(go, dict) and isinstance(ao, dict):
            for key, name in go.items():
                if isinstance(name, str) and isinstance(ao.get(key), str) and ao[key] != name:
                    ren[name] = ao[key]
        if gs.get("action") == "core/set":
            gn = (gs.get("args") or {}).get("variable")
            an = (as_.get("args") or {}).get("variable")
            if isinstance(gn, str) and isinstance(an, str) and gn != an:
                ren[gn] = an
    if len(set(ren.values())) != len(ren):
        return None
    out = copy.deepcopy(flow)
    tmp = {}
    for i, old in enumerate(sorted(ren)):                  # through temporary names: a swap stays a swap
        tmp[old] = f"zzstate{i}"
        out = C._rename(out, old, tmp[old])
        for v in out.get("variables") or []:
            if v.get("name") == old:
                v["name"] = tmp[old]
    for old, t in tmp.items():
        out = C._rename(out, t, ren[old])
        for v in out.get("variables") or []:
            if v.get("name") == t:
                v["name"] = ren[old]
    return out


def read_samples(path):
    rows = []
    for r in M.read_jsonl(path):
        ans = r.get("answer") or r.get("text") or r.get("output")
        if isinstance(ans, str) and isinstance(r.get("jobs"), list) and r.get("request"):
            rows.append((r, ans))
    return rows


# ---------------------------------------------------------------------------------------------- the driver

def _wire():
    import wire_flows as W
    return W


def make_processes(records, n, seed, cat, big_records=(), guard=None, skip=(), why=None, log=None):
    """About n processes from the three sources (SOURCES), each from its own seeded generator."""
    guard = guard or M.NoGuard()
    why = why if why is not None else Counter()
    out = []
    want = {s: int(round(n * w)) for s, w in SOURCES}
    if want["wired"]:
        W = _wire()
        rng = random.Random(seed * 100 + 1)
        ix = W.index_records(records)
        dr = W._Drawer(ix, rng, WIRED_DEPTHS, False)
        shapes, seen, tries, got = Counter(), set(), 0, 0
        while got < want["wired"] and tries < want["wired"] * 60:
            tries += 1
            parts, seq = dr.draw()
            if parts is None:
                why["wired: no chain"] += 1
                continue
            parts, plan = parts
            done = W.wire_process(parts, rng, cat, why, plan, seq, guard, skip, False, big=True)
            if done is None:
                continue
            rec, proc = done
            shape = tuple(C.must_of(rec["flow"]))
            if shapes[shape] >= PER_SEQ or rec["request"] in seen or len(rec["request"]) > MAX_REQUEST:
                why["wired: quota or same request"] += 1
                continue
            p = wired_process(rec, proc, cat, why)
            if p is None:
                continue
            shapes[shape] += 1
            seen.add(rec["request"])
            dr.kept(rec)
            out.append(p)
            got += 1
    if want["composed"]:
        rng = random.Random(seed * 100 + 2)
        by = M.by_family(records)
        fams = sorted(by)
        shapes, seen, tries, got = Counter(), set(), 0, 0
        while got < want["composed"] and tries < want["composed"] * 40 and len(fams) >= 2:
            tries += 1
            k = rng.choices((2, 3), (0.6, 0.4))[0]
            fs = rng.sample(fams, k)
            if not M.tier_ok(fs, "train"):
                why["composed: held-out pair"] += 1
                continue
            p = composed_process([rng.choice(by[f]) for f in fs], rng, cat, skip, guard, why)
            if p is None:
                continue
            shape = tuple(a for j in p["jobs"] for a in C.must_of(j["flow"]))
            if shapes[shape] >= PER_SEQ or p["request"] in seen:
                why["composed: quota or same request"] += 1
                continue
            shapes[shape] += 1
            seen.add(p["request"])
            out.append(p)
            got += 1
    if want["linked"]:
        rng = random.Random(seed * 100 + 3)
        pool = [r for r in list(records) + list(big_records or ()) if M.usable(r)]
        rng.shuffle(pool)
        got, seen = 0, set()
        for r in pool:
            if got >= want["linked"]:
                break
            if r["request"] in seen:
                continue
            p = linked_process(r, rng, cat, guard, why)
            if p is None:
                continue
            seen.add(r["request"])
            out.append(p)
            got += 1
    if log:
        log(f"processes: {len(out):,} " + json.dumps(dict(Counter(p['source'].split(':')[1] for p in out))))
    return out


def make_rows(processes, n, seed, samples=(), cat=None, cat_path=None, why=None, stop_share=None):
    """n state rows from the processes (and the model's samples): stop_share (STOP_SHARE) stop rows, DISTRACTOR_SHARE
    distractor rows, the rest continue rows, of which up to SAMPLE_SHARE cut from samples. Returns (rows, stats).
    When there are too few stop or distractor rows the gap is filled with continue rows, and stats say how many
    were short ("stop_short" / "distractor_short", only when above 0)."""
    stop_share = STOP_SHARE if stop_share is None else float(stop_share)
    why = why if why is not None else Counter()
    rng = random.Random(seed * 100 + 7)
    cont, stops, dis = [], [], []
    for p in processes:
        c, s, d = process_rows(p, rng)
        cont += c
        stops.append(s)
        if d is not None:
            dis.append(d)
    samp, samp_stop = [], []
    rv = _rv(cat_path) if samples else None
    if samples and rv is None:
        why["sample: reward_v4 not available, gold prefixes used"] += len(samples)
    for proc, ans in samples if rv is not None else ():
        got = sample_row(proc, ans, cat, rv, why)
        if got is not None:
            (samp_stop if got[0]["stop"] else samp).append(got[0])
    for x in (cont, stops, dis, samp, samp_stop):
        rng.shuffle(x)
    n_stop, n_dis = int(round(n * stop_share)), int(round(n * DISTRACTOR_SHARE))
    n_cont = n - n_stop - n_dis
    n_samp = min(len(samp), int(round(n_cont * SAMPLE_SHARE)))
    stop_rows = (samp_stop + stops)[:n_stop]
    dis_rows = dis[:n_dis]
    cont_rows = samp[:n_samp] + cont[:n_cont - n_samp]
    rows = stop_rows + dis_rows + cont_rows
    if len(rows) < n:                                    # too few of one kind: fill with continue rows
        rows += cont[n_cont - n_samp:][:n - len(rows)]
    rng.shuffle(rows)
    stats = {"rows": len(rows), "processes": len(processes), "stop": sum(r["stop"] for r in rows),
             "distractor": sum(r["distractor"] for r in rows), "sample": sum(r["prefix"] == "sample" for r in rows),
             "done_blocks": dict(Counter(len(r["done"]) for r in rows)),
             "depths": dict(Counter(r["of"] for r in rows)),
             "sources": dict(Counter(r["source"].split(":")[1] for r in rows)),
             "skipped": dict(why.most_common())}
    short = {"stop_short": max(0, n_stop - len(stop_rows)), "distractor_short": max(0, n_dis - len(dis_rows))}
    stats.update({k: v for k, v in short.items() if v})     # a shortfall is reported, not hidden in continue rows
    return rows, stats


def build(records, cat, out_dir, n, seed, big_records=(), samples_path=None, cat_path=None, guard=None, skip=(),
          log=print, stop_share=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    why = Counter()
    # a process gives about (depth + 2) rows, but the stop / distractor rows above their share are left out
    # (each process gives one stop row: a stop share above about 0.45 needs more processes than this)
    procs = make_processes(records, max(1, int(n / 2.2)), seed, cat, big_records, guard, skip, why, log)
    samples = read_samples(samples_path) if samples_path else []
    rows, st = make_rows(procs, n, seed, samples, cat, cat_path, why, stop_share=stop_share)
    M.write_jsonl(out / "state_records.jsonl", rows)
    M.write_jsonl(out / "state_processes.jsonl", procs)
    with open(out / "state_report.json", "w", encoding="utf-8") as fo:
        json.dump(st, fo, indent=1)
    log(f"state_records.jsonl: wrote {len(rows):,} rows  " + json.dumps({k: v for k, v in st.items() if k != "skipped"}))
    log(f"   skipped: {json.dumps(st['skipped'])}")
    return rows, procs, st


# ---------------------------------------------------------------------------------------------- render

def context_flow(rec):
    """The flow a state row's context is built for: the target block, or (a stop row) the last done block."""
    if not rec.get("stop") and isinstance(rec.get("flow"), dict):
        return rec["flow"]
    steps = rec["done"][-1] if rec.get("done") else []
    return {"kind": "TaskBot", "id": "state", "name": "state", "variables": copy.deepcopy(rec.get("variables") or []),
            "steps": copy.deepcopy(steps)}


def render_state(rec, cat, index, ex_index, rng, k, max_chars, max_tokens, answer_format="full", gold_dropout=0.0,
                 dropout_frac=None, context_version=None, context_chars=None):
    """A "continue" record -> {"messages": [user, assistant]} (None when it cannot be rendered or does not fit): the
    user turn ooa_format.render_chat builds for the request (with the done blocks' variables), the state block of
    request_split after the request (out of the same context budget, as Router.prompt with state does), the answer
    the target block's Plan + Flow or the stop."""
    import ooa_format as F
    flow = context_flow(rec)
    if not flow.get("steps"):
        return None
    block = RS.state_block(rec.get("done") or [], rec.get("variables") or [], rec.get("given") or ())
    full = context_chars if context_chars is not None else F.context_for(F.window_of(max_tokens))
    budget = RS.state_budget(full, block)
    opts = dict(answer_format=answer_format, gold_dropout=gold_dropout,
                context_version=context_version or F.CONTEXT_V1)
    if dropout_frac is not None:
        opts["dropout_frac"] = tuple(dropout_frac)
    seed = rng.random()
    for limit in (budget, budget // 2, 0):
        row = F.render_chat({"kind": "flow", "request": rec["request"], "flow": flow,
                             "variables": rec.get("variables") or []}, cat, index, ex_index, random.Random(seed), k,
                            0.0, max_chars, max_tokens, context_chars=limit, **opts)
        if row is None:
            return None
        user = RS.state_user(row["messages"][0]["content"], block)
        answer = RS.STOP_ANSWER if rec.get("stop") else row["messages"][1]["content"]
        out = {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]}
        if F.row_fits(out, max_chars, max_tokens):
            return out
    return None


def render_file(records_path, sft_render, out_dir, name="state_train.jsonl", base_examples=None):
    """Render state records with sft_render's settings (render_report.json, catalog.jsonl, examples.jsonl)."""
    import ooa_format as F
    import retrieval
    src = Path(sft_render)
    rep = json.load(open(src / "render_report.json", encoding="utf-8"))["settings"]
    entries = [json.loads(l) for l in open(src / "catalog.jsonl", encoding="utf-8") if l.strip()]
    cat = {e["id"]: e for e in entries}
    index = retrieval.ActionIndex(entries)
    ex_index = F.ExampleIndex([json.loads(l) for l in open(base_examples or src / "examples.jsonl", encoding="utf-8")
                               if l.strip()])
    rng = random.Random(f"{rep['seed']}:{name}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = Counter()
    with open(out / name, "w", encoding="utf-8") as fo:
        for rec in M.read_jsonl(records_path):
            row = render_state(rec, cat, index, ex_index, rng, rep["k"], rep["max_chars"], rep["max_tokens"],
                               rep["answer_format"], rep["gold_dropout"], rep.get("dropout_frac"),
                               rep.get("context_version") or F.CONTEXT_V1)
            if row is None:
                c["unusable or too long"] += 1
                continue
            c["written"] += 1
            c["stop"] += bool(rec.get("stop"))
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(dict(c)), "->", out / name)
    return dict(c)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", help="generator records, or with --render the state records")
    ap.add_argument("out_dir", nargs="+", help="OUT_DIR, or with --render: SFT_RENDER OUT_DIR")
    ap.add_argument("--render", action="store_true", help="render state records into chat rows")
    ap.add_argument("--base-examples", default=None, help="--render: example index (default SFT_RENDER/examples.jsonl)")
    ap.add_argument("--name", default="state_train.jsonl")
    ap.add_argument("--catalog", default=str(HERE.parent / "data" / "catalog" / "catalog.jsonl"))
    ap.add_argument("--schema", default=os.environ.get("OOA_SCHEMA") or
                    str(HERE.parent / "platform" / "contracts" / "flow-schema" / "flow.v1.json"))
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--big-records", default=None, help="dataflow_big records: more flows to cut at data links")
    ap.add_argument("--from-samples", default=None,
                    help="jsonl of the model's long answers for state_processes.jsonl rows (+ 'answer')")
    ap.add_argument("--skip-requests", nargs="*", default=[str(HERE.parent / "eval" / "compose_requests.jsonl")])
    ap.add_argument("--no-leak-guard", action="store_true", help="skip the eval-prompt leak check (tests only)")
    ap.add_argument("--stop-share", type=float, default=None,
                    help=f"share of stop rows (default STOP_SHARE {STOP_SHARE}; round 4: 0.35)")
    a = ap.parse_args(argv)
    if a.render:
        if len(a.out_dir) != 2:
            ap.error("--render takes STATE_RECORDS SFT_RENDER OUT_DIR")
        render_file(a.records, a.out_dir[0], a.out_dir[1], a.name, a.base_examples)
        return 0
    C.R.configure(a.catalog, a.schema)
    cat = C.load_cat(a.catalog)
    big = M.read_jsonl(a.big_records) if a.big_records else []
    build(M.read_jsonl(a.records), cat, a.out_dir[0], a.n, a.seed, big, a.from_samples, a.catalog,
          guard=M.NoGuard() if a.no_leak_guard else M.leak_guard(), skip=M.eval_skip_keys(a.skip_requests),
          stop_share=a.stop_share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
