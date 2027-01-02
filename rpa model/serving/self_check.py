"""Self-check and retry at answer time (notes/RECURSIVE_PLAN.md idea 2, step 4). Code only: no other model.

After an answer (a whole request's, or one job's of a split request) passes the checker, this pass looks for steps
that are valid but probably wrong, and asks the SAME local model to fix them:

  suspects   1. pair: a step whose action has a frozen same-app partner (the pair table) while the request says a cue
                word of the partner and none of its own, and the partner is nowhere in the flow
                ("new workbook" but ooa.excel/open)
             2. type: a step fed a List where it wants a Table (or the other way), reward_v4's StrictCheck edges
                (to_records fed a list of records); its partner, when the partner takes that type, is the suggestion
             3. uncovered: a request clause no step covers (ooa_format.uncovered_clauses), with the catalog's best
                action for it
  routes     prefix (first): the flow up to the suspect step is given as the answer's start with the partner action
             written in (each action is one token), and the model writes the rest; fix prompt (second): the usual
             self-correction prompt (Router.prompt previous= / problems=) with problem lines in gen_fix's wording
             ("missing: X", "not asked for: Y", "A.k gets a List from B")
  keep       a candidate replaces the answer only when it passes Router.verify AND its code score is strictly better
             on (uncovered clauses, suspects, repeats) without losing more than one real step or adding more than
             two (score(): the same key Router._best_sample sorts by when the switch is on)
  bounds     at most ROUNDS rounds, MAX_FIXES suspects per round and MAX_GENS generations per answer (all of one
             round in one batch); outside OOA_STEADY scoring also SECONDS per answer and the job's / request's own
             hard limits

The pair / cue table (PAIRS_FILE) is built by training/build_selfcheck_pairs.py from training-family answers only
(gen_fix.SWAPS, the model's own answers to training-family probes, the gold of training rows, the catalog) and frozen
before any scoring: its sha goes into round3_suite's stamps and the install gate, so a table changed after scores
were seen is never installed.

Switch: OOA_SELFCHECK=1 / 0 when set, else Policy.self_check_rounds > 0, else the installed pack's
render_report.json settings.selfcheck (written by round3_suite.py selfcheck-install when the install gate passed).
Off without a table. Every self-check generation is in the result's "attempts" (source "self_check") and the
result says what happened ("self_check": {"suspects", "fixed", "tries", "kept_route"})."""
import copy
import hashlib
import json
import os
import re
import time
from pathlib import Path

import ooa_format as F
import ooa_reward as R

PAIRS_FILE = "self_check_pairs.json"
ROUNDS = 2                 # rounds per answer (Policy.self_check_rounds > 0 sets it)
MAX_FIXES = 2              # suspects tried per round (earliest first)
MAX_GENS = 4               # generations per answer at most (OOA_SELFCHECK_MAX)
SECONDS = 10.0             # wall time per answer at most (OOA_SELFCHECK_SECONDS; never under OOA_STEADY)
MAX_STEPS_UP = 2           # a candidate may add at most this many real steps ...
MAX_STEPS_DOWN = 1         # ... and lose at most this many
SENTINEL = "@@SELF_CHECK@@"
HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------------------------------------- the switch
def env_switch():
    """True / False when OOA_SELFCHECK is 1 / 0, else None."""
    v = os.environ.get("OOA_SELFCHECK", "")
    return v == "1" if v in ("0", "1") else None


def is_on(policy, router=None):
    """Whether the self-check runs: OOA_SELFCHECK when set, else Policy.self_check_rounds > 0, else the installed
    pack's settings.selfcheck (Router.selfcheck_setting). Never without a loaded table."""
    if router is not None and getattr(router, "check_table", None) is None:
        return False
    env = env_switch()
    if env is not None:
        return env
    return int(getattr(policy, "self_check_rounds", 0) or 0) > 0 or bool(getattr(router, "selfcheck_setting", False))


def limits(policy):
    """(rounds, max generations, seconds per answer) from the policy and the environment."""
    rounds = int(getattr(policy, "self_check_rounds", 0) or 0) or ROUNDS
    try:
        gens = int(os.environ.get("OOA_SELFCHECK_MAX", "") or MAX_GENS)
    except ValueError:
        gens = MAX_GENS
    try:
        secs = float(os.environ.get("OOA_SELFCHECK_SECONDS", "") or SECONDS)
    except ValueError:
        secs = SECONDS
    return max(1, rounds), max(1, gens), max(0.0, secs)


# ------------------------------------------------------------------------------------------------- the table
def find_table(examples=None):
    """The table file: OOA_SELFCHECK_PAIRS, else PAIRS_FILE beside the example index (the installed pack's sft
    folder), else the repo's data/self_check_pairs.json; None when there is none."""
    env = os.environ.get("OOA_SELFCHECK_PAIRS", "")
    cands = [Path(env)] if env else []
    if examples:
        cands.append(Path(examples).resolve().parent / PAIRS_FILE)
    cands.append(HERE.parent / "data" / PAIRS_FILE)
    return next((p for p in cands if p.is_file()), None)


def table_sha(d):
    """The content hash of a table's pairs and cues (what is frozen)."""
    body = {"pairs": {k: sorted(v) for k, v in sorted((d.get("pairs") or {}).items())},
            "cues": {k: sorted(v) for k, v in sorted((d.get("cues") or {}).items())}}
    return hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def file_sha(path):
    """table_sha of a table file, or None when it cannot be read."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return table_sha(d) if isinstance(d, dict) else None


def load_table(path, catalog=None):
    """{"pairs": {action: [partners]}, "cues": {action: [words or phrases]}, "sha", "path"} or None. Pairs whose
    actions are not in the catalog (when given) are left out; an action's partners keep the table's order."""
    if path is None:
        return None
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or not isinstance(d.get("pairs"), dict):
        return None
    cat = set(catalog) if catalog is not None else None
    pairs = {}
    for a, bs in d["pairs"].items():
        if not isinstance(bs, list) or (cat is not None and a not in cat):
            continue
        keep = [b for b in bs if isinstance(b, str) and b != a and (cat is None or b in cat)]
        if keep:
            pairs[a] = keep
    cues = {a: [str(w).lower() for w in ws if str(w).strip()] for a, ws in (d.get("cues") or {}).items()
            if isinstance(ws, list)}
    return {"pairs": pairs, "cues": cues, "sha": table_sha(d), "path": str(path)}


def cue_hits(text, words):
    """The cue words / phrases of `words` found in text (whole words, case-insensitive; a phrase matches with any
    spacing)."""
    low = " " + " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower())) + " "
    return [w for w in words if " " + " ".join(re.findall(r"[a-z0-9]+", w)) + " " in low]


# ------------------------------------------------------------------------------------------------- suspects
def _steps(flow):
    """Every step dict in walk order with its action ordinal ((step, action, k: the k-th step with that action))."""
    seen, out = {}, []
    for s, _ in F.walk(flow.get("steps") if isinstance(flow, dict) else []):
        a = s.get("action") if isinstance(s.get("action"), str) else ""
        k = seen.get(a, 0)
        seen[a] = k + 1
        out.append((s, a, k))
    return out


def _type_mismatches(router, flow, existing):
    """[(consumer step dict, arg key, wanted type, given type, producer action)] from reward_v4's StrictCheck edges
    (List / Table fed the other kind)."""
    try:
        import reward_v4 as V4
        path = getattr(router, "catalog_path", None)
        if path and getattr(V4, "_self_check_catalog", None) != path:
            V4.configure(path)
            V4._self_check_catalog = path
        given = [v.get("name") for v in existing or [] if isinstance(v, dict)]
        G = V4.Graph(flow, given)
    except Exception:            # noqa: BLE001  (a flow reward_v4 cannot read gives no type flags)
        return []
    out = []
    for p, ok, c, k in G.mismatch:
        got = V4.out_type(G.act[p], ok)
        out.append((G.nodes[c]["step"], k, V4.in_type(G.act[c], k), got, G.act[p]))
    return out


def suspects(router, request, flow, table, existing=None, plan=None):
    """The suspect steps of a verified flow, earliest first: [{"kind": "pair" | "type" | "uncovered", "action",
    "k" (the k-th step with that action; None for uncovered), "pos" (walk position), "suggest" (an action or None),
    "why"}]."""
    if not isinstance(flow, dict) or not table:
        return []
    steps = _steps(flow)
    acts = {a for _, a, _ in steps}
    pairs, cues = table.get("pairs") or {}, table.get("cues") or {}
    out = []
    for pos, (s, a, k) in enumerate(steps):
        for b in pairs.get(a, ()):
            if b in acts:
                continue
            hit = cue_hits(request, cues.get(b, ()))
            if hit and not cue_hits(request, cues.get(a, ())):
                out.append({"kind": "pair", "action": a, "k": k, "pos": pos, "suggest": b,
                            "why": f"the request says {hit[0]!r} ({b}) but the step is {a}"})
                break
    ids = {id(s): (pos, a, k) for pos, (s, a, k) in enumerate(steps)}
    for step, key, want, got, src in _type_mismatches(router, flow, existing):
        pos, a, k = ids.get(id(step), (None, step.get("action"), None))
        if pos is None:
            continue
        sug = None
        for b in pairs.get(a, ()):
            ins = (router.cat.get(b) or {}).get("inputs") or []
            if b not in acts and any(i.get("type") == got for i in ins if isinstance(i, dict)):
                sug = b
                break
        if not any(x["pos"] == pos for x in out):
            out.append({"kind": "type", "action": a, "k": k, "pos": pos, "suggest": sug, "key": key, "src": src,
                        "got": got, "why": f"{a}.{key} gets a {got} from {src}"})
    for c in uncovered(router, request, flow, plan):
        top = next((e["id"] for e in router.index.search(c, 3) if e["id"] not in acts), None)
        out.append({"kind": "uncovered", "action": None, "k": None, "pos": len(steps), "suggest": top,
                    "why": f"no step does: {c}"})
    out.sort(key=lambda x: x["pos"])
    return out


def uncovered(router, request, flow, plan=None):
    try:
        return F.uncovered_clauses(request, flow, router.index, plan=plan)
    except Exception:            # noqa: BLE001
        return []


def repeats(flow):
    """Steps inside a run written again (reward_v4.duplicate_actions against no gold)."""
    try:
        import reward_v4 as V4
        n, _ = V4.duplicate_actions([a for a in F.actions_of(flow) if a and not a.startswith("core/")], [])
        return int(n) if isinstance(n, (int, float)) else len(n)
    except Exception:            # noqa: BLE001
        return 0


def real_count(flow):
    return sum(1 for a in F.actions_of(flow) if a and not str(a).startswith("core/"))


def score(router, request, flow, table, existing=None, plan=None, loops=0):
    """The code score of a verified flow (lower is better): (uncovered clauses, suspects, repeats + loop stops,
    real steps). Only checker-passing flows are scored."""
    sus = suspects(router, request, flow, table, existing, plan)
    unc = sum(1 for x in sus if x["kind"] == "uncovered")
    return (unc, len(sus) - unc, repeats(flow) + int(loops or 0), real_count(flow))


def better(new, old):
    """Strictly better on (uncovered, suspects, repeats), and the real step count moved at most MAX_STEPS_DOWN
    down / MAX_STEPS_UP up (fewer steps alone never wins: a dropped step would look like a fix)."""
    return tuple(new[:3]) < tuple(old[:3]) and old[3] - MAX_STEPS_DOWN <= new[3] <= old[3] + MAX_STEPS_UP


# ------------------------------------------------------------------------------------------------- routes
def _swap_plan(plan, a, b, k):
    """The plan lines with the k-th mention of action a (in a "(...)" or bare) written as b."""
    out, n = [], 0
    for line in plan or []:
        if a in line:
            if n == k:
                line = line.replace(a, b, 1)
            n += 1
        out.append(line)
    return out


def forced_prefix(router, request, flow, plan, sus):
    """The prefix route's answer start: the plan (the suspect's line naming the partner), then the compact flow up to
    the suspect step with the partner as its action, cut right after the action (the model writes its args and the
    rest). None when the step cannot be found or there is no partner."""
    b = sus.get("suggest")
    if not b or sus.get("k") is None or not sus.get("action"):
        return None
    cflow = F.compact_flow(copy.deepcopy(flow))
    hit = None
    for s, a, k in _steps(cflow):
        if a == sus["action"] and k == sus["k"]:
            hit = s
            break
    if hit is None:
        return None
    hit["action"] = SENTINEL
    text = F.compact(cflow)
    at = text.find(json.dumps(SENTINEL))
    if at < 0:
        return None
    lines = _swap_plan(plan, sus["action"], b, sus["k"])
    head = (F.think_prefix(request, lines) if router.supports_think() else F.answer_prefix(lines)) if lines \
        else F.FLOW_HEAD + "\n"
    return head + text[:at] + json.dumps(b)


def fix_problems(sus):
    """Problem lines for the fix-prompt route, in gen_fix / reward_v4 wording."""
    if sus["kind"] == "pair":
        return [f"missing: {sus['suggest']}", f"not asked for: {sus['action']}"]
    if sus["kind"] == "type":
        out = [f"{sus['action']}.{sus['key']} gets a {sus['got']} from {sus['src']}"]
        return out + ([f"missing: {sus['suggest']}"] if sus.get("suggest") else [])
    return [f"missing: {sus['suggest']}"] if sus.get("suggest") else []


# ------------------------------------------------------------------------------------------------- the loop
def run(router, request, flow, plan=None, existing=None, t0=None, hard=None):
    """Self-check one verified flow. -> (flow to keep, plan to keep, attempts [dicts], report dict). hard:
    time.time() after which no generation runs and a running one is cut (None: no wall-clock limit)."""
    table = getattr(router, "check_table", None)
    rounds, max_gens, secs = limits(router.policy)
    steady = os.environ.get("OOA_STEADY", "0") == "1"
    start = time.time()
    end = None if steady else min(x for x in (start + secs, hard) if x is not None)
    best_flow, best_plan = flow, list(plan or [])
    best = score(router, request, flow, table, existing, plan)
    first = suspects(router, request, flow, table, existing, plan)
    rep = {"suspects": [{k: x[k] for k in ("kind", "action", "suggest", "why")} for x in first], "fixed": 0,
           "tries": 0, "kept_route": None, "score": list(best), "table": table.get("sha") if table else None}
    tried, gens = [], 0
    sus = first
    force = bool(getattr(router.policy, "self_check_force", True))
    for rnd in range(rounds):
        if not sus or gens >= max_gens:
            break
        if end is not None and time.time() >= end:
            rep["stopped"] = "out of time"
            break
        items, meta = [], []
        for x in sus[:MAX_FIXES]:
            if gens + len(items) >= max_gens:
                break
            need = (x["suggest"],) if x.get("suggest") else ()       # the partner's inputs are in the context
            pre = forced_prefix(router, request, best_flow, best_plan, x) if force else None
            if pre is not None:
                base = router.prompt(request, existing=existing, required=need)
                items.append({"prompt": base, "attempt": 0, "max_tokens": router.policy.max_tokens, "prefix": pre,
                              "temperature": 0.0, "seed": 4100 + 31 * rnd + len(items)})
                meta.append((x, "prefix"))
            probs = fix_problems(x)
            if probs and gens + len(items) < max_gens:
                fixp = router.prompt(request, existing=existing, previous=best_flow, problems=probs, required=need)
                items.append({"prompt": fixp, "attempt": 1, "max_tokens": router.policy.max_tokens,
                              "temperature": 0.0, "seed": 4200 + 31 * rnd + len(items)})
                meta.append((x, "fix_prompt"))
        if not items:
            break
        t = time.time()
        try:
            outs = router.generate_many(items, hard=end)
        except Exception as e:   # noqa: BLE001  (a failed retry keeps the answer as it was)
            tried.append({"source": "self_check", "round": rnd, "ok": False, "problems": [f"failed: {e}"[:200]]})
            break
        gens += len(items)
        took = round(time.time() - t, 2)
        cands = []
        for (x, route), out in zip(meta, outs):
            text = out[0] if isinstance(out, tuple) else out
            stop = out[1] if isinstance(out, tuple) and len(out) > 1 else None
            ans = F.parse_answer(text)
            f2, info = (router.verify(ans["flow_text"], existing, ans["plan"], request) if ans["kind"] == "flow"
                        else (None, ["the answer is not a flow"]))
            entry = {"source": "self_check", "round": rnd, "route": route, "flag": x["kind"],
                     "suggest": x.get("suggest"), "ok": f2 is not None, "seconds": took,
                     "problems": list(info or [])[:3] if f2 is None else []}
            if isinstance(stop, str):
                entry["stop"] = stop
            tried.append(entry)
            if f2 is None:
                continue
            loop = 1 if isinstance(stop, str) and stop.startswith("loop") else 0
            sc = score(router, request, f2, table, existing, ans["plan"], loop)
            entry["score"] = list(sc)
            if better(sc, best):
                cands.append((sc, len(cands), f2, ans["plan"], route))
        if not cands:
            break
        sc, _, f2, p2, route = min(cands, key=lambda c: (c[0], c[1]))
        best, best_flow, best_plan = sc, f2, list(p2 or [])
        rep["fixed"] += 1
        rep["kept_route"] = route
        rep["score"] = list(sc)
        sus = suspects(router, request, best_flow, table, existing, best_plan)
    rep["tries"] = gens
    rep["seconds"] = round(time.time() - start, 2)
    return best_flow, best_plan, tried, rep


def best_key(router, request, cands, existing=None):
    """Router._best_sample's sort key with the switch on: score() of each verified sample (None: the switch is off or
    there is no table)."""
    table = getattr(router, "check_table", None)
    if not table or not is_on(router.policy, router):
        return None
    return [score(router, request, c["flow"], table, existing, c.get("plan")) for c in cands]
