"""Reinforcement learning with the platform checker as the reward, in the format the model is trained and served with
(plan-first answers with compact flows, retrieval context in the prompt). Used by Colab cell 9 (RL_V5) and the PC
notebook's MODE "rl" (training/local/rl_pc.py); tested on a CPU by test_rl_setup.py.

1. The prompt pool (build_pool): requests with a known-good answer that the last SFT never trained on and that are not
   test prompts. Fresh records come from the data generators with new seeds (gen_targeted: everyday tasks, gen_long:
   whole business processes, gen_clarify: vague requests whose right answer is a question + short clear ones,
   gen_flows: short catalog flows), and a share of the flow records are reworded the way beginners write
   (gen_beginner.beginner_versions: vague, business words, casual, typos, Hinglish, voice, story; same flow), and
   two records are joined into one request asking for both jobs (joined_records; the model's measured weak spot: it
   writes one of the two jobs). Dropped:
   a request already in the SFT data (exact match after normalising, against examples.jsonl and any other training
   file given), and any request too close to a test prompt (eval/*.jsonl and the generated eval sets of cell 6:
   eval/beginner_score.too_close(prompt, request)[0]). Each request's user turn is built by the caller's prompt
   function: the serving Router.prompt (ooa_format.context_actions + build_user with the example index of sft_render),
   so the model learns on exactly the prompts it gets in use.
   Round 3 (prepare(mix="tiers"), notes/ROUND_3_PLAN.md step 2): rows carry a tier in their gold (pick_tiers:
   depth-2 joins 45%, depth-3 joins / whole long processes 25%, short anchors 30%; REWORD_SHARE of each tier
   reworded by reword.py), about PLAIN_JOIN_SHARE of the joins have no sequence word, composed processes
   (composed_records: compose_flows records with gold parts) join the pool, and a held-out family pair
   (compose_flows.tier "test" / "val") is never joined. The leak check is the same. heldout_rows turns
   eval/composed_heldout.jsonl into the evaluation rows the patched chat_rl keeps its best checkpoint on.
2. The reward (reward): the answer is read like serving reads it (ooa_format.parse_answer(expand=True): a compact
   flow is expanded into the full flow) and the expanded flow is scored by the platform checker (ooa_reward.score).
   See REWARD_DOC.
3. The patch of nanochat scripts/chat_rl.py (pinned commit 92d63d4; patch_chat_rl): asserted anchors, our task, the
   attention window the SFT checkpoint trained with (trained_window, 4096), max new tokens = what the window has left,
   the end token trained when the model ended on its own, requests whose answers all score the same skipped (they
   carry no signal; requests every answer solves are not sampled again), fp16 loss scaling (T4), our evaluation
   (mean reward / valid / solved on the held-out RL rows), resumable checkpoints (model + optimizer every
   --save-every steps; a new SFT model starts a new RL run and the old one is kept aside).
   Round 3: --tier2-from (depth-3 rows from that step), per-tier evaluation (join, solved, actions written vs needed,
   second-half miss share), keep-best by held-out join with a short-set floor (--best-floor; chatrl_best/<tag>,
   rl_best.json; never by bpb) and the reward-hacking watch (--watch-every) in rl_log.jsonl.
4. reward_v4 (opt-in, notes/ROUND_4_PLAN.md B and E6): a pool built with reward_version="v4" stamps "v4" on every
   gold and keeps the gold flow, given variables and glue edges in it (gold_of(v4=True)); reward() then hands the
   answer to training/reward_v4.py (graph alignment, wiring, nesting, strict penalties; its duplicate runs start at
   DUP_MIN_RUN_V4 = 2 actions). A gold without the stamp keeps the old reward. The patched chat_rl gains
   --best-by (reward: keep-best by the held-out mean R, the v4 way; join: as round 3; auto: reward for a v4 pool),
   --kl-coef (a KL penalty to the frozen start model, per sampled token) and --adv-std (advantages divided by the
   group's reward std). All three are off by default, so an old run is unchanged.
"""
import json
import os
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ooa_format as F   # noqa: E402
import ooa_reward as R   # noqa: E402

REWARD_DOC = """Reward (0..1) for one sampled answer, from the platform checker on the EXPANDED flow (round 3 weights):
  flow prompt (the gold answer is a flow), answer is a flow:
    0.25 valid      the checker's rule parts (JSON, schema, actions exist, inputs / outputs, variables), weighted as
                    in ooa_reward.W without its sequence part, scaled to 0..1
    0.15 recall     gold actions present in order: longest common subsequence with the gold sequence / gold length
    0.15 join       the LOWEST recall over the request's parts (gold "parts": the real actions of each joined job; a
                    request with one part: the recall of its real actions), so one job written well and the other
                    dropped earns little; one alignment with the parts in order, an answer action serves one part
                    (join_recall; a "v1" row keeps the per-part recall of before)
    0.10 precision  the same subsequence / the answer's length (no padding with extra steps)
    0.05 loops      loop-count precision, capped at 1: 1 when the answer has no more core/loop steps than the gold,
                    else (gold loops + 1) / (answer loops + 1)
    0.05 plan       the plan names the gold actions in order (same measure on the plan's action ids)
    0.10 coverage   the plan is there and every catalog action it names is in the flow (ooa_format.plan_coverage;
                    serving parses the Plan and its "(id)" lines)
    0.05 ended      the model ended the answer itself (not cut at the token cap)
    0.10 solved     valid and the exact gold action sequence
    - up to 0.15 for duplicate segments: answer actions inside a run of 3+ actions written again later that the gold
                 does not repeat as often (log / set / comment / delay not counted); full at half the gold's length
    - up to 0.20 for repetition (the same plan line / step written again and again)
    - up to 0.10 for length past 2 x the gold answer + 128 tokens
  flow prompt, answer is a question or a chat reply: 0 (questions earn only on clarify prompts)
  clarify prompt (the gold answer is a question): a question 0.8 (+0.2 when it ended on its own, -0.3 when it is over
    300 characters); a flow or a reply 0 (a flow built on a guess is the failure the beginner set measures)
Clipped to 0..1. solved / valid / join are reported for evaluation, with the reward-hacking watch: real actions
written (actions) vs needed (gold_actions), and the gold actions missed in the first / second half of the gold
(miss_first / miss_second). Before round 3: valid 0.25, recall 0.25, precision 0.10, plan 0.10, coverage 0.10,
ended 0.10, solved 0.10, no join / loops / duplicate terms (W_FLOW_V1)."""

W_FLOW = {"valid": 0.25, "recall": 0.15, "join": 0.15, "precision": 0.10, "loops": 0.05, "plan": 0.05,
          "coverage": 0.10, "ended": 0.05, "solved": 0.10}
W_FLOW_V1 = {"valid": 0.25, "recall": 0.25, "precision": 0.10, "plan": 0.10, "coverage": 0.10, "ended": 0.10,
             "solved": 0.10}
REPEAT_PENALTY = 0.20
LENGTH_PENALTY = 0.10
DUP_PENALTY = 0.15             # duplicate segments: up to this much off
DUP_MIN_RUN = 3                # a repeated run of at least this many actions
DUP_FULL_SHARE = 0.5           # duplicated actions = this share of the gold's real actions: the full penalty
DUP_MAX_ACTIONS = 160          # longer answers are measured on their first 160 actions (cost)
DUP_MIN_RUN_V4 = 2             # reward_v4: a repeated run of 2 actions already counts (ROUND_4_PLAN B penalties)
REWARD_VERSIONS = ("v1", "v2", "v4")     # v1: before round 3; v2: round 3 weights (W_FLOW); v4: reward_v4.py
LOOP_ACTION = "core/loop"
NOT_COUNTED = ("core/log", "core/set", "core/comment", "core/delay")      # compose_flows.SKIP
QUESTION_MAX_CHARS = 300
_RULE_PARTS = [k for k in R.W if k != "match"]

_CAT = None          # {id: entry} for parse_answer / plan_coverage (set by configure)
_CAT_PATH = None     # its file (reward_v4 loads the same one)
_V4 = None           # reward_v4, once a v4 gold is scored


def configure(catalog_path=None, schema_path=None):
    """Load the catalog and the flow schema for the checker (ooa_reward) and the answer reader (ooa_format)."""
    global _CAT, _CAT_PATH, _V4
    catalog_path = catalog_path or os.environ["OOA_CATALOG"]
    schema_path = schema_path or os.environ["OOA_SCHEMA"]
    R.configure(catalog_path, schema_path)
    _CAT = {}
    with open(catalog_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                _CAT[e["id"]] = e
    _CAT_PATH, _V4 = catalog_path, None
    return _CAT


def lcs(a, b):
    """Length of the longest common subsequence of two sequences."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def lcs_matched(a, b):
    """Indices of b inside one longest common subsequence of a and b (which gold actions were written in order)."""
    if not a or not b:
        return set()
    n, m = len(a), len(b)
    t = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            t[i][j] = t[i + 1][j + 1] + 1 if a[i] == b[j] else max(t[i + 1][j], t[i][j + 1])
    i = j = 0
    out = set()
    while i < n and j < m:
        if a[i] == b[j]:
            out.add(j)
            i, j = i + 1, j + 1
        elif t[i + 1][j] >= t[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def real_actions(acts):
    """Actions a request needs, as eval rows' "must" and gold parts list them: core/* left out."""
    return [a for a in acts if isinstance(a, str) and not a.startswith("core/")]


def counted_actions(acts):
    """Actions the duplicate check looks at: everything but log / set / comment / delay."""
    return [a for a in acts if isinstance(a, str) and a not in NOT_COUNTED]


def _count_runs(seq, seg):
    """Non-overlapping occurrences of seg in seq."""
    n, k, i, c = len(seq), len(seg), 0, 0
    while i + k <= n:
        if tuple(seq[i:i + k]) == seg:
            c += 1
            i += k
        else:
            i += 1
    return c


def duplicate_actions(acts, gold_acts, min_run=DUP_MIN_RUN, cap=DUP_MAX_ACTIONS):
    """How many answer actions sit in a repeated segment: at each position the longest run of min_run+ actions that
    was already written before it (not overlapping); counted when the answer has that run more often than the gold
    (a gold that repeats a run itself, e.g. two similar jobs, allows it as often as it does)."""
    a = list(acts)[:cap]
    n = len(a)
    covered = set()
    for j in range(1, n):
        best = 0
        for i in range(j):
            if a[i] != a[j]:
                continue
            k = 0
            while j + k < n and i + k < j and a[i + k] == a[j + k]:
                k += 1
            best = max(best, k)
        if best >= min_run and not all(x in covered for x in range(j, j + best)):
            seg = tuple(a[j:j + best])
            if _count_runs(a, seg) > _count_runs(list(gold_acts), seg):
                covered.update(range(j, j + best))
    return len(covered)


def join_recall(acts, parts, one_to_one=True):
    """The lowest recall over the parts (each part: its real actions in order; empty parts are skipped), from ONE
    alignment of the answer with the parts written one after the other: an answer action counts for one part only
    and the parts must come in their order, so writing one of two similar jobs once, or the jobs swapped, earns
    little. one_to_one=False: each part on its own (an answer action may serve every part, any part order), the join
    of the pushed round 3 reward, kept for v1 pools."""
    parts = [list(p) for p in parts or () if p]
    if not parts:
        return None
    if not one_to_one:
        return min(lcs(acts, p) / len(p) for p in parts)
    hit = lcs_matched(list(acts), [x for p in parts for x in p])
    rec, start = [], 0
    for p in parts:
        rec.append(sum(1 for j in range(start, start + len(p)) if j in hit) / len(p))
        start += len(p)
    return min(rec)


def loop_precision(acts, gold_acts):
    """1 when the answer has no more core/loop steps than the gold, else (gold loops + 1) / (answer loops + 1)."""
    a, g = sum(x == LOOP_ACTION for x in acts), sum(x == LOOP_ACTION for x in gold_acts)
    return 1.0 if a <= g else (g + 1) / (a + 1)


def missed_halves(acts, gold_real):
    """(gold actions missed in the first half, in the second half) of the gold's real actions, by one alignment."""
    hit = lcs_matched(real_actions(acts), gold_real)
    half = len(gold_real) / 2.0
    first = sum(1 for j in range(len(gold_real)) if j not in hit and j < half)
    return first, len(gold_real) - len(hit) - first


_NUM = re.compile(r"^\s*(?:\d+[.)]\s*)?")


def repetition(units):
    """Share of repeated units (0 when fewer than 4): 1 - distinct / all."""
    units = [u for u in units if u]
    if len(units) < 4:
        return 0.0
    return 1.0 - len(set(units)) / len(units)


def _units(ans, flow):
    """What repetition is measured on: the plan lines (without their numbers) and the steps (without id and
    description); for an answer that is not a flow, its non-empty lines."""
    units = [_NUM.sub("", l).strip().lower() for l in ans.get("plan") or []]
    if isinstance(flow, dict):
        for s in R.walk(flow.get("steps")):
            units.append(F.compact({k: v for k, v in s.items() if k not in ("id", "description", "children", "else",
                                                                             "elseIf", "catch", "finally")}))
    if not units:
        units = [l.strip() for l in str(ans.get("text") or "").split("\n") if l.strip()]
    return units


def _penalties(ans, flow, tokens, gold_tokens):
    rep = repetition(_units(ans, flow))
    pen_rep = REPEAT_PENALTY * min(1.0, max(0.0, rep - 0.2) / 0.6)
    pen_len = 0.0
    if gold_tokens and tokens:
        cap = 2 * gold_tokens + 128
        if tokens > cap:
            pen_len = LENGTH_PENALTY * min(1.0, (tokens - cap) / cap)
    return pen_rep, pen_len, rep


def reward(gold, text, ended=True, tokens=0):
    """Score one sampled answer. gold: {"kind": "flow"|"question", "actions": [gold action sequence], "request": str,
    "tokens": tokens of the gold answer, optional "parts": [[real actions of each joined job]], optional "reward":
    "v1" for the weights before round 3, "v4" for reward_v4 (reward_v4_of)}. text: the model's answer (decoded,
    without the end token); ended: it ended on its own; tokens: how many tokens it wrote. Returns {"total", "kind" (of
    the answer), "valid", "solved", parts}."""
    if _CAT is None:
        configure()
    if gold.get("reward") == "v4":
        return reward_v4_of(gold, text, ended, tokens)
    ans = F.parse_answer(text, expand=True, catalog=_CAT, request=gold.get("request"))
    out = {"kind": ans["kind"], "valid": False, "solved": False, "ended": bool(ended)}
    if gold.get("kind") == "question":
        q = ans.get("question") or ""
        if ans["kind"] == "question" and q.strip():
            t = 0.8 + (0.2 if ended else 0.0) - (0.3 if len(q) > QUESTION_MAX_CHARS else 0.0)
            out.update(solved=bool(ended) and len(q) <= QUESTION_MAX_CHARS)
        else:
            t = 0.0
        out["total"] = round(max(0.0, min(1.0, t)), 4)
        return out
    if ans["kind"] != "flow":
        out["total"] = 0.0
        return out
    gold_acts = list(gold.get("actions") or [])
    flow = F.flow_object(ans.get("flow_text")) if ans.get("flow_text") else None
    sc = R.score(ans["flow_text"], gold_acts) if ans.get("flow_text") else {k: 0.0 for k in R.W}
    acts = R.actions_of(flow) if isinstance(flow, dict) else []
    plan_acts = F.plan_actions(ans.get("plan"))
    gold_real = real_actions(gold_acts)
    p = {"valid": sum(R.W[k] * sc.get(k, 0.0) for k in _RULE_PARTS) / sum(R.W[k] for k in _RULE_PARTS)}
    common = lcs(acts, gold_acts)
    p["recall"] = common / len(gold_acts) if gold_acts else 0.0
    p["precision"] = common / len(acts) if acts else 0.0
    parts = gold.get("parts") or ([gold_real] if gold_real else [])
    v1 = gold.get("reward") == "v1"                 # a pool made before round 3 keeps its old reward
    j = join_recall(acts, parts, one_to_one=not v1)
    p["join"] = p["recall"] if j is None else j
    p["loops"] = loop_precision(acts, gold_acts)
    p["plan"] = lcs(plan_acts, gold_acts) / len(gold_acts) if gold_acts else 0.0
    p["coverage"] = 1.0 if ans.get("plan") and isinstance(flow, dict) and not F.plan_coverage(
        ans["plan"], flow, _CAT) else 0.0
    p["ended"] = 1.0 if ended else 0.0
    p["solved"] = 1.0 if sc.get("solved") else 0.0
    pen_rep, pen_len, rep = _penalties(ans, flow, tokens, gold.get("tokens"))
    dup = duplicate_actions(counted_actions(acts), counted_actions(gold_acts))
    pen_dup = 0.0 if v1 or not dup else DUP_PENALTY * min(
        1.0, dup / max(DUP_MIN_RUN, DUP_FULL_SHARE * len(counted_actions(gold_acts))))
    weights = W_FLOW_V1 if v1 else W_FLOW
    total = sum(weights[k] * p[k] for k in weights) - pen_rep - pen_len - pen_dup
    m1, m2 = missed_halves(acts, gold_real)
    out.update({k: round(v, 4) for k, v in p.items()})
    out.update(valid=bool(sc.get("valid")), solved=bool(sc.get("solved")), repetition=round(rep, 3),
               duplicates=dup, penalty=round(pen_rep + pen_len + pen_dup, 4),
               actions=len(real_actions(acts)), gold_actions=len(gold_real), miss_first=m1, miss_second=m2,
               depth=len([x for x in parts if x]) or 1, total=round(max(0.0, min(1.0, total)), 4))
    return out


def _reward_v4():
    """training/reward_v4.py, on the catalog configure() loaded (imported only when a v4 gold is scored)."""
    global _V4
    if _V4 is None:
        import reward_v4 as V
        V.configure(_CAT_PATH)           # one catalog for both readers
        assert V.DUP_MIN_RUN == DUP_MIN_RUN_V4, (V.DUP_MIN_RUN, DUP_MIN_RUN_V4)
        _V4 = V
    return _V4


def _answer_real(text, gold):
    """The real actions of an answer as the old reward reads it (for the watch fields of a v4 score)."""
    try:
        ans = F.parse_answer(text, expand=False, catalog=_CAT, request=gold.get("request"))
        flow = F.flow_object(ans.get("flow_text")) if ans.get("flow_text") else None
        return real_actions(R.actions_of(flow)) if isinstance(flow, dict) else []
    except Exception:
        return []


def reward_v4_of(gold, text, ended=True, tokens=0):
    """reward_v4 of one answer (gold "reward": "v4"), with the fields the patched chat_rl reads: total, valid (V == 1),
    solved (V and exact), join (reward_v4's J), actions / gold_actions (real steps), miss_first / miss_second (by the
    old in-order alignment), duplicates, label and problems (the main failure, in plain words)."""
    V = _reward_v4()
    g = {k: v for k, v in gold.items() if k != "reward"}
    try:
        r = V.reward(g, text, ended=ended, tokens=tokens)
    except Exception as ex:                # an answer the reader cannot follow is a wrong answer, never a crash
        r = {"kind": "flow", "total": 0.0, "label": "no_flow", "problems": ["unreadable: " + str(ex)[:80]]}
    out = dict(r)
    out.update(kind=r.get("answer_kind", r.get("kind", "flow")), reward="v4", ended=bool(ended),
               valid=bool(r.get("valid", r.get("V", False))), solved=bool(r.get("solved", False)),
               total=round(float(r.get("total", 0.0)), 4))
    if gold.get("kind", "flow") == "flow" and gold.get("actions"):
        gold_real = real_actions(gold["actions"])
        acts = _answer_real(text, gold)
        m1, m2 = missed_halves(acts, gold_real)
        out.update(join=float(r.get("j", 0.0)), miss_first=m1, miss_second=m2,
                   actions=int(r.get("actions", len(acts))), gold_actions=int(r.get("gold_actions", len(gold_real))),
                   depth=len([x for x in gold.get("parts") or () if x]) or 1)
    return out


# ---------------------------------------------------------------------------------------------- the prompt pool
# Shares of the pool. Measured on the first 4096-window model (v4, 3 answers each at temperature 1): it solved 99% of
# the plain generator requests (targeted, long, beginner rewordings, short clarify flows) exactly, and all answers to
# such a request get the same reward, so they teach nothing (advantage 0). The pool therefore leans on what the model
# still gets wrong: two requests joined into one ("joined": longer, two jobs in one sentence), whole processes and
# vague requests that need a question; the chat_rl patch also skips requests whose answers all score the same.
POOL_SHARES = {"targeted": 0.12, "long": 0.18, "clarify_clear": 0.04, "synth": 0.03, "joined": 0.30}  # of n
BEGINNER_SHARE = 0.20          # flow records reworded the way beginners write (same flow), of n
QUESTION_SHARE = 0.13          # clarify prompts (the right answer is a question), of n
JOIN_WORDS = ["After that, ", "Then ", "Also ", "Once that is done, ", "And after that ", "Next, ", "phir "]
N_VAL = 40                     # held-out RL rows: the evaluation every --eval-every steps
# Round 3 pool ("tiers" mix, notes/ROUND_3_PLAN.md step 2): depth-2 joins lead, depth-3 joins and whole long processes
# come in later (the chat_rl patch's --tier2-from), and short single requests anchor what the model already does right
# (chat_rl has no KL term: nothing else holds the model near its start). The tier of a row is in its gold ("tier").
TIER_SHARES = {"depth2": 0.45, "depth3": 0.25, "short": 0.30}
REWORD_SHARE = 0.15            # of every tier: requests reworded by training/reword.py (Hinglish / casual, same flow)
PLAIN_JOIN_SHARE = 0.60        # joins written without a sequence word ("Then", "After that", ...): real requests
                               # rarely use them (request_split finds them in 0 of 24 complex requests)
PLAIN_JOINS = [". ", ". ", "; ", ", and "]
HELD_TIERS = ("test", "val")   # compose_flows.tier of family pairs never joined for RL (benchmark / held-out sets)
SEED = 1123                    # new seeds: the SFT data used gen_targeted 11, gen_long 23, gen_clarify 31, gen_flows 1/2


def norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(text).lower())).strip()


def eval_prompts(eval_dir=None, extra_files=()):
    """Every test prompt: eval/*.jsonl ("prompt") and extra files (Drive sft/eval*.jsonl of cell 6: "prompt")."""
    ev = eval_dir or os.path.join(os.path.dirname(HERE), "eval")
    files = [os.path.join(ev, n) for n in sorted(os.listdir(ev)) if n.endswith(".jsonl")] if os.path.isdir(ev) else []
    out = []
    for p in list(files) + [x for x in extra_files if x and os.path.exists(x)]:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(r, dict) and str(r.get("prompt") or "").strip():
                        out.append(str(r["prompt"]))
    return out


def training_requests(files):
    """Normalised requests of the training data: examples.jsonl ("request"), neutral records ("request") and chat rows
    (the user turn's request part)."""
    seen = set()
    for p in files:
        if not p or not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(r, dict):
                    continue
                if r.get("request"):
                    seen.add(norm(r["request"]))
                for m in r.get("messages") or []:
                    if isinstance(m, dict) and m.get("role") == "user":
                        seen.add(norm(F.split_user(m.get("content", ""))[0]))
    seen.discard("")
    return seen


class LeakCheck:
    """A request is out when it is in the training data or too close to a test prompt (beginner_score.too_close)."""

    def __init__(self, train_requests, prompts):
        ev = os.path.join(os.path.dirname(HERE), "eval")       # the repo; in Colab beginner_score.py is in /content/ooa
        if os.path.isdir(ev) and ev not in sys.path:
            sys.path.insert(0, ev)
        import beginner_score as B
        self.B, self.train, self.prompts = B, set(train_requests), list(dict.fromkeys(prompts))
        self.words = [B.words(p) for p in self.prompts]
        self.dropped = {"in_training": 0, "close_to_test": 0}

    def ok(self, request):
        if norm(request) in self.train:
            self.dropped["in_training"] += 1
            return False
        rw = self.B.words(request)
        for p, pw in zip(self.prompts, self.words):
            if not (pw & rw):
                continue
            if self.B.too_close(p, request)[0]:
                self.dropped["close_to_test"] += 1
                return False
        return True


def _read_records(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def generate_records(catalog_path, schema_path, work_dir, n, seed=SEED, platform=None, python=None, log=print):
    """Fresh neutral records from the generators with new seeds, about n flow records + n x QUESTION_SHARE clarify
    records: [{"kind": "flow"|"clarify", "request", "flow"|"question", "source"}]."""
    python = python or sys.executable
    os.makedirs(work_dir, exist_ok=True)
    need = {k: max(1, int(round(n * s * 1.6))) for k, s in POOL_SHARES.items()}    # 1.6: room for the leak filter
    need["targeted"] += need.pop("joined")             # the joined requests are made from targeted + long records
    n_vague = max(1, int(round(n * QUESTION_SHARE * 1.6)))
    jobs = [("targeted", ["gen_targeted.py", catalog_path, schema_path, "targeted.jsonl", str(need["targeted"]),
                          str(seed)]),
            ("long", ["gen_long.py", catalog_path, schema_path, "long.jsonl", str(need["long"] + need["targeted"] // 2),
                      str(seed + 1)]),
            ("clarify", ["gen_clarify.py", catalog_path, schema_path, "clarify.jsonl", str(n_vague),
                         str(need["clarify_clear"]), str(seed + 2)])]
    recs = []
    for name, cmd in jobs:
        out = os.path.join(work_dir, cmd[3])
        cmd = [python, os.path.join(HERE, cmd[0])] + cmd[1:3] + [out] + cmd[4:]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
        if r.returncode != 0:
            raise RuntimeError(f"{name} generator failed: {r.stderr[-800:]}")
        log(f"  {name}: {(r.stdout.strip().splitlines() or [''])[-1][:160]}")
        recs += _read_records(out)
    if platform and need["synth"] > 0:
        import gen_flows as G
        cat_list = list(_read_jsonl_list(catalog_path))
        for q, flow, _ in G.generate(cat_list, platform, need["synth"], seed + 3):
            recs.append({"kind": "flow", "request": q, "flow": flow, "source": "synth"})
        log(f"  synth: {need['synth']} short catalog flows")
    return recs


def _read_jsonl_list(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def beginner_records(records, n, seed=SEED):
    """n beginner-worded copies of flow records (one style each, the same flow)."""
    import gen_beginner as GB
    rng = random.Random(seed + 7)
    flows = [r for r in records if r.get("kind") == "flow" and isinstance(r.get("flow"), dict)
             and not str(r.get("source", "")).startswith(("synth", "beginner"))]
    rng.shuffle(flows)
    out = []
    for r in flows:
        if len(out) >= n:
            break
        try:
            vs = GB.beginner_versions(r["request"], rng, 1, flow=r["flow"], origin=str(r.get("source", "")))
        except Exception:
            vs = []
        for tags, text in vs:
            out.append({"kind": "flow", "request": text, "flow": r["flow"],
                        "source": "beginner:" + "+".join(tags) + ":" + str(r.get("source", ""))})
            if r.get("gold"):
                out[-1]["gold"] = r["gold"]
    return out


def _lower_first(t):
    return t[:1].lower() + t[1:] if t[:2] != t[:2].upper() else t


def _family(rec):
    """compose_flows.family of a record (its source after the first ":"), without a reword suffix."""
    src = str(rec.get("source") or "")
    if src.endswith(":reword"):
        src = src[:-len(":reword")]
    return src.split(":", 1)[1] if ":" in src else src


def held_out_pair(families):
    """True when any two of the families form a held-out pair (compose_flows.tier "test" or "val"): such a join is
    a benchmark / held-out process and never enters the RL pool."""
    import compose_flows as C
    fs = [f for f in families if f]
    return any(C.tier(x, y) in HELD_TIERS for i, x in enumerate(fs) for y in fs[i + 1:])


def joined_records(records, n, seed=SEED, plain_share=0.0):
    """n requests that ask for two jobs in one message: two flow records (not two long processes) joined as
    "<first>. After that, <second>", gold = the first flow's steps, then the second's (ooa_format.merge_flows; a
    variable name both use is renamed in the second, so the two jobs keep their own folders / files). Kept only when
    the joined flow passes the checker (ooa_reward.problems). Round 3: plain_share of them are joined without a
    sequence word (". ", "; ", ", and "; the second request's own opening dropped, compose_flows.tail_request);
    every record carries "gold": {"parts": [real actions of each job]}; a held-out family pair is never joined
    (held_out_pair). plain_share 0 draws exactly what it drew before round 3."""
    import compose_flows as C
    rng = random.Random(seed + 11)
    flows = [r for r in records if r.get("kind") == "flow" and isinstance(r.get("flow"), dict)
             and str(r.get("source", "")).split(":")[0] in ("targeted", "long", "clarify_counter")]
    out, tries = [], 0
    while len(out) < n and len(flows) >= 2 and tries < n * 6:
        tries += 1
        a, b = rng.sample(flows, 2)
        if str(a.get("source", "")).startswith("long") and str(b.get("source", "")).startswith("long"):
            continue
        fa, fb = a["flow"], b["flow"]
        names_a = {v.get("name") for v in fa.get("variables") or [] if isinstance(v, dict)}
        for v in list(fb.get("variables") or []):
            nm = v.get("name") if isinstance(v, dict) else None
            if nm in names_a:
                fb = F.rename_variable(fb, nm, nm + "_2")
        merged = F.merge_flows([fa, fb])
        ra, rb = " ".join(str(a["request"]).split()).rstrip(" .!"), " ".join(str(b["request"]).split())
        if plain_share > 0 and rng.random() < plain_share:
            glue, tail = rng.choice(PLAIN_JOINS), C.tail_request(rb)
            req = ra + glue + (tail[:1].upper() + tail[1:] if glue == ". " else tail) + "."
        else:
            req = ra + ". " + rng.choice(JOIN_WORDS) + _lower_first(rb)
        merged["description"] = req
        if R.problems(F.compact(merged)):
            continue
        if held_out_pair([_family(a), _family(b)]):
            continue
        out.append({"kind": "flow", "request": req, "flow": merged,
                    "source": "joined:" + str(a.get("source", "")).split(":")[0] + "+" + str(b.get("source", "")).split(":")[0],
                    "gold": {"parts": [real_actions(R.actions_of(fa)), real_actions(R.actions_of(fb))]}})
    return out


SEQ_WORDS = None


def _seq_join_re():
    """A join of compose_flows (". Then ", ". After that, ", ". Finally, " ...) inside a composed request."""
    global SEQ_WORDS
    if SEQ_WORDS is None:
        import compose_flows as C
        words = sorted({g[2:].strip() for g in C.JOIN + C.JOIN3}, key=len, reverse=True)
        SEQ_WORDS = re.compile(r"\. (?:" + "|".join(re.escape(w) for w in words) + r")\s+(\S)")
    return SEQ_WORDS


def plain_join(request):
    """A composed request with its sequence words dropped: ". Then email ..." -> ". Email ..."."""
    return _seq_join_re().sub(lambda m: ". " + m.group(1).upper(), request)


def has_sequence_word(request):
    """True when the request has a join serving's request_split would cut at (a sentence opening with Then / After
    that / Next, / Finally / phir ...)."""
    sd = os.path.join(os.path.dirname(HERE), "serving")
    if sd not in sys.path:
        sys.path.insert(0, sd)
    import request_split as RS
    return bool(RS._CUT.search(str(request)))


def parts_of_record(rec):
    """The real actions of each part of a joined / composed record: its "gold" parts (compose_flows, joined_records),
    else compose_flows' "parts" lengths (--long-last runs) cut out of the flow's actions; None when unknown or when the
    parts do not add up to the flow's real actions."""
    import compose_flows as C
    flow = rec.get("flow")
    if not isinstance(flow, dict):
        return None
    whole = real_actions(R.actions_of(flow))
    parts = (rec.get("gold") or {}).get("parts") if isinstance(rec.get("gold"), dict) else None
    if not parts and isinstance(rec.get("parts"), list) and all(isinstance(x, int) for x in rec["parts"]):
        must, parts, i = C.must_of(flow), [], 0
        if sum(rec["parts"]) != len(must):
            return None
        for k in rec["parts"]:
            parts.append(real_actions(must[i:i + k]))
            i += k
    if not parts or not all(isinstance(p, list) for p in parts):
        return None
    flat = [a for p in parts for a in p]
    return [list(p) for p in parts] if flat == whole or lcs(flat, whole) == len(flat) else None


def composed_records(paths, n=None, plain_share=PLAIN_JOIN_SHARE, seed=SEED, log=print):
    """Composed processes (compose_flows train-split records, e.g. train_data/round2e2/compose2e2_train records or
    Step 4's wired ones) for the RL pool: depth 2 or 3 from the source's families, gold parts from parts_of_record,
    plain_share of them without their sequence words (plain_join). Held-out family pairs (held_out_pair) are dropped
    here; the LeakCheck of build_pool drops requests in or close to the benchmark / held-out sets."""
    rng = random.Random(seed + 17)
    out, held, no_parts = [], 0, 0
    for p in paths or ():
        if not p or not os.path.exists(p):
            continue
        for r in _read_records(p):
            if r.get("kind", "flow") != "flow" or not isinstance(r.get("flow"), dict) or not r.get("request"):
                continue
            src = str(r.get("source") or "")
            fams = _family(r).split("+")
            if held_out_pair(fams):
                held += 1
                continue
            parts = parts_of_record(r)
            no_parts += parts is None
            req = r["request"]
            if plain_share > 0 and rng.random() < plain_share:
                req = plain_join(req)
            rec = {"kind": "flow", "request": req, "flow": r["flow"], "source": src or "compose:?"}
            rec["gold"] = {"parts": parts} if parts else {"depth": len(fams)}
            out.append(rec)
    rng.shuffle(out)
    if n is not None:
        out = out[:n]
    log(f"  composed: {len(out)} records ({held} of held-out family pairs dropped, {no_parts} without gold parts)")
    return out


def reworded_records(records, n, catalog_path, schema_path, seed=SEED, log=print):
    """n records reworded by training/reword.py (Hinglish / casual, the flow unchanged, its own checks and test-leak
    guard), each keeping its record's gold parts; their source ends in ":reword"."""
    import reword as RW
    if n <= 0:
        return []
    src = [r for r in records if r.get("kind") == "flow" and isinstance(r.get("flow"), dict)
           and not str(r.get("source", "")).endswith(":reword")]
    gold = {id(r["flow"]): r.get("gold") for r in src}
    out, rep_ = RW.run(src, n, seed + 23, 0.4, RW.Gate(catalog_path, schema_path), log=lambda *a: None)
    for r in out:
        if gold.get(id(r["flow"])):
            r["gold"] = gold[id(r["flow"])]
    log(f"  reworded: {len(out)} records ({rep_.get('made')})")
    return out


def gold_of(record, catalog, v4=False):
    """(gold dict, gold answer text) for a neutral record, or (None, None). The flow gets repair.session_fix first,
    like render_dataset, so the gold matches the flows the model was trained on. v4: the gold also keeps what
    reward_v4 reads (the flow, the given variables, glue edges; a question's words and missing slot) and is stamped
    "reward": "v4"."""
    if record.get("kind") == "clarify":
        q = " ".join(str(record.get("question") or "").split())
        if not q:
            return None, None
        gold = {"kind": "question", "actions": [], "request": record["request"], "tokens": F.approx_tokens(q) + 2,
                "source": record.get("source", ""), "tier": "short"}
        if v4:
            gold.update(question=q, reward="v4")
            if record.get("missing"):
                gold["missing"] = record["missing"]
        return gold, F.QUESTION_HEAD + " " + q
    flow = record.get("flow")
    if isinstance(flow, str):
        try:
            flow = json.loads(flow)
        except ValueError:
            return None, None
    if not isinstance(flow, dict) or not flow.get("steps"):
        return None, None
    try:
        import repair as RP
        flow = json.loads(json.dumps(flow))
        RP.session_fix(flow, catalog)
    except Exception:
        pass
    acts = R.actions_of(flow)
    if not acts:
        return None, None
    answer = F.render_flow_answer(flow, catalog, F.ANSWER_COMPACT)
    gold = {"kind": "flow", "actions": acts, "request": record["request"], "tokens": F.approx_tokens(answer),
            "source": record.get("source", "")}
    parts = parts_of_record(dict(record, flow=flow))     # after session_fix: the parts must still be in the flow
    if parts and len(parts) > 1:
        gold["parts"] = parts
    gold["depth"] = len(parts) if parts else int((record.get("gold") or {}).get("depth") or 1)
    gold["tier"] = tier_of(gold)
    if v4:
        g0 = record.get("gold") if isinstance(record.get("gold"), dict) else {}
        gold.update(flow=flow, reward="v4")
        if record.get("variables"):
            gold["variables"] = record["variables"]
        glue = record.get("glue_edges") or g0.get("glue_edges")
        if glue:
            gold["glue_edges"] = glue
    return gold, answer


def tier_of(gold):
    """The round 3 pool tier of a gold: "depth2" (two jobs joined), "depth3" (three or more, or one whole long
    process), "short" (one job, or a question)."""
    if gold.get("kind") == "question":
        return "short"
    depth = int(gold.get("depth") or len(gold.get("parts") or ()) or 1)
    src = str(gold.get("source", ""))
    if src.startswith("beginner:"):
        src = src.split(":", 2)[-1]
    if depth >= 3 or (depth == 1 and src.startswith("long")):
        return "depth3"
    return "depth2" if depth == 2 else "short"


def build_pool(records, prompt_fn, catalog, leak, n, n_val=N_VAL, window=F.LONG_WINDOW, min_new=256, seed=SEED,
               log=print, mix="legacy", reward_version=None):
    """(train rows, val rows, report). records: neutral records; prompt_fn(request) -> the user turn (the serving
    Router.prompt); leak: LeakCheck. A row is kept when its prompt plus its gold answer (+30%, + min_new spare) fits
    the window by ooa_format.approx_tokens. Row: {"messages": [user, assistant (gold answer)], "gold": {...}}.
    mix "legacy": the shares before round 3 (pick_shares); "tiers": round 3 (pick_tiers: TIER_SHARES with
    REWORD_SHARE reworded in each tier). reward_version: stamped on every row's gold ("reward"); "v1" scores with the
    reward before round 3, "v2" with the round 3 weights, "v4" with reward_v4 (the gold keeps its flow); None: "v2"
    for the tiers mix, "v1" for the legacy mix (a caller that does not opt in keeps the old reward)."""
    reward_version = reward_version or ("v2" if mix == "tiers" else "v1")
    assert reward_version in REWARD_VERSIONS, reward_version
    rng = random.Random(seed)
    seen, rows = set(), []
    stats = {"records": len(records), "no_gold": 0, "leak": 0, "duplicate": 0, "too_long": 0}
    order = list(records)
    rng.shuffle(order)
    for r in order:
        req = " ".join(str(r.get("request") or "").split())
        if not req:
            continue
        k = norm(req)
        if k in seen:
            stats["duplicate"] += 1
            continue
        seen.add(k)
        if not leak.ok(req):
            stats["leak"] += 1
            continue
        gold, answer = gold_of(r, catalog, v4=reward_version == "v4")
        if gold is None:
            stats["no_gold"] += 1
            continue
        user = prompt_fn(req)
        need = F.approx_tokens(user) + 8 + max(min_new, int(gold["tokens"] * 1.3) + 32)
        if need > window:
            stats["too_long"] += 1
            continue
        gold["reward"] = reward_version
        rows.append({"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
                     "gold": gold})
    keep = pick_tiers(rows, n + n_val) if mix == "tiers" else pick_shares(rows, n + n_val)
    rng.shuffle(keep)
    val, train = keep[:n_val], keep[n_val:]
    stats.update(train=len(train), val=len(val), questions=sum(x["gold"]["kind"] == "question" for x in keep),
                 leak_detail=dict(leak.dropped))
    by = {}
    for x in keep:
        g = source_group(x["gold"])
        by[g] = by.get(g, 0) + 1
    stats["sources"] = by
    if mix == "tiers":
        tiers, rw = {}, 0
        joins = [x for x in keep if x["gold"].get("tier") in ("depth2", "depth3") and x["gold"].get("depth", 1) > 1]
        for x in keep:
            tiers[x["gold"].get("tier")] = tiers.get(x["gold"].get("tier"), 0) + 1
            rw += is_reworded(x["gold"])
        stats.update(mix="tiers", tiers=tiers, reworded=rw,
                     joins_without_sequence_words=sum(not has_sequence_word(x["gold"]["request"]) for x in joins),
                     joins=len(joins))
    return train, val, stats


def is_reworded(gold):
    """A request reworded from another (reword.py's ":reword", or a beginner version)."""
    src = str(gold.get("source", ""))
    return src.endswith(":reword") or src.startswith("beginner:")


def _pick(groups, weights, total):
    """Up to total rows from groups ({key: rows}) in proportion to weights ({key: w}); a group with too few rows leaves
    its places to the others, in proportion to theirs."""
    taken = {g: 0 for g in groups}
    left = total
    while left > 0:
        open_ = [g for g in groups if taken[g] < len(groups[g])]
        if not open_:
            break
        w = {g: weights.get(g, 0.01) for g in open_}
        ws = sum(w.values())
        got = 0
        for g in open_:
            q = min(len(groups[g]) - taken[g], max(1, int(left * w[g] / ws)))
            q = min(q, left - got)
            taken[g] += q
            got += q
            if got >= left:
                break
        left -= got
    return [x for g in groups for x in groups[g][:taken[g]]]


def pick_tiers(rows, total, shares=None, reword_share=REWORD_SHARE):
    """Up to total rows in the round 3 tiers (TIER_SHARES by gold "tier"), reword_share of each tier reworded."""
    shares = shares or TIER_SHARES
    groups, weights = {}, {}
    for x in rows:
        t = x["gold"].get("tier") or tier_of(x["gold"])
        k = (t, is_reworded(x["gold"]))
        groups.setdefault(k, []).append(x)
        weights[k] = shares.get(t, 0.0) * (reword_share if k[1] else 1.0 - reword_share) or 0.001
    return _pick(groups, weights, total)


def source_group(gold):
    """The pool share a row counts toward: question, beginner, targeted, long, clarify_clear or synth."""
    if gold.get("kind") == "question":
        return "question"
    src = str(gold.get("source", ""))
    if src.startswith("beginner"):
        return "beginner"
    if src.startswith("clarify_counter"):
        return "clarify_clear"
    return src.split(":")[0] or "other"


def pick_shares(rows, total):
    """Up to total rows in the pool's shares (POOL_SHARES, BEGINNER_SHARE, QUESTION_SHARE; rows in their given order).
    A group with too few rows leaves its places to the others, in proportion to their shares."""
    shares = dict(POOL_SHARES, beginner=BEGINNER_SHARE, question=QUESTION_SHARE)
    groups = {}
    for x in rows:
        groups.setdefault(source_group(x["gold"]), []).append(x)
    return _pick(groups, {g: shares.get(g, 0.01) for g in groups}, total)


HELDOUT_SHORT_AREAS = ("short_heldout",)


def heldout_rows(rows, prompt_fn, catalog, window=F.LONG_WINDOW, min_new=256, log=print, reward_version="v2"):
    """(val rows, report) for RL's keep-best from held-out eval rows (eval/composed_heldout.jsonl, written by
    training/local/make_heldout.py: prompt, must, area, depth, gold {flow, parts}). A row with a gold flow gets
    gold_of's gold (its parts kept); a row with only "must" is scored on those actions. Tier: "short" for the short
    set (area short_heldout, or depth 1), else depth2 / depth3 by its parts. Rows that do not fit the window are left
    out. Rows keep their file order. reward_version: stamped on every gold ("v2": the round 3 reward; "v4": reward_v4,
    the gold keeps its flow; a row with only "must" is scored as a flat flow of those actions)."""
    assert reward_version in REWARD_VERSIONS, reward_version
    v4 = reward_version == "v4"
    out, stats = [], {"rows": len(rows), "no_gold": 0, "too_long": 0}
    for r in rows:
        req = " ".join(str(r.get("prompt") or r.get("request") or "").split())
        g0 = r.get("gold") if isinstance(r.get("gold"), dict) else {}
        flow = g0.get("flow") if isinstance(g0.get("flow"), dict) else r.get("flow")
        parts = [list(p) for p in g0.get("parts") or () if isinstance(p, list)] or None
        depth = int(r.get("depth") or (len(parts) if parts else 1))
        answer = ""
        gold = None
        if req and isinstance(flow, dict):
            gold, answer = gold_of({"kind": "flow", "request": req, "flow": flow, "source": r.get("source", ""),
                                    "variables": r.get("variables") or g0.get("variables"),
                                    "glue_edges": r.get("glue_edges") or g0.get("glue_edges"),
                                    "gold": {"parts": parts} if parts else {"depth": depth}}, catalog, v4=v4)
        elif req and r.get("must"):
            must = [a for a in r["must"] if isinstance(a, str)]
            gold = {"kind": "flow", "actions": must, "request": req, "tokens": 24 * len(must) + 40,
                    "source": r.get("source", ""), "depth": depth}
            if parts and len(parts) > 1 and [a for p in parts for a in p] == real_actions(must):
                gold["parts"] = parts
        if gold is None:
            stats["no_gold"] += 1
            continue
        gold["tier"] = "short" if r.get("area") in HELDOUT_SHORT_AREAS or depth <= 1 else \
            ("depth2" if depth == 2 else "depth3")
        gold["reward"] = reward_version             # ooa_rl_task reads an unstamped pre-tier row as v1
        user = prompt_fn(req)
        if F.approx_tokens(user) + 8 + max(min_new, int(gold["tokens"] * 1.3) + 32) > window:
            stats["too_long"] += 1
            continue
        out.append({"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
                    "gold": gold})
    tiers = {}
    for x in out:
        tiers[x["gold"]["tier"]] = tiers.get(x["gold"]["tier"], 0) + 1
    stats.update(kept=len(out), tiers=tiers)
    return out, stats


def write_rows(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def router_prompter(catalog_path, platform, examples_path, serving_dir=None):
    """The serving Router's prompt function (serving/ooa_server.Router.prompt) for this model pack: the same retrieval
    context, examples and context budget (render_report.json beside examples.jsonl) as in use."""
    sd = serving_dir or os.path.join(os.path.dirname(HERE), "serving")
    if sd not in sys.path:
        sys.path.insert(0, sd)
    import ooa_server as S
    router = S.Router(catalog_path, platform, S.Policy(allow_escalation=False), None, None, examples_path, "context")
    return router.prompt


def prepare(out_dir, catalog_path, schema_path, platform, examples_path, n, train_files=(), eval_files=(),
            seed=SEED, n_val=None, window=F.LONG_WINDOW, python=None, eval_dir=None, log=print, mix="legacy",
            composed_files=(), reward_version=None):
    """Everything cell 9 needs before training: fresh records -> joins / rewordings -> leak filter -> prompts ->
    out_dir/rl_train.jsonl + rl_val.jsonl + rl_pool_report.json. Returns the report.
    mix "legacy": joined requests with sequence words and beginner rewordings in the shares before round 3.
    mix "tiers" (round 3): joined requests (PLAIN_JOIN_SHARE without sequence words), composed processes from
    composed_files (compose_flows train-split records; held-out family pairs dropped), reword.py rewordings, picked in
    TIER_SHARES (pick_tiers). reward_version: see build_pool (None: "v2" for tiers, "v1" for legacy; "v4": reward_v4)."""
    cat = configure(catalog_path, schema_path)
    n_val = min(N_VAL, max(4, n // 10)) if n_val is None else n_val
    work = os.path.join(out_dir, "rl_records")
    log(f"generating fresh records (seed {seed}) ...")
    recs = generate_records(catalog_path, schema_path, work, n + n_val, seed, platform, python, log)
    total = n + n_val
    if mix == "tiers":
        recs += joined_records(recs, int(round(total * TIER_SHARES["depth2"] * 1.5)), seed,
                               plain_share=PLAIN_JOIN_SHARE)
        recs += composed_records(composed_files, int(round(total * (TIER_SHARES["depth2"] + TIER_SHARES["depth3"])
                                                                * 1.5)), seed=seed, log=log)
        recs += reworded_records(recs, int(round(total * REWORD_SHARE * 1.5)), catalog_path, schema_path, seed, log)
    else:
        recs += joined_records(recs, int(round(total * POOL_SHARES["joined"] * 1.5)), seed)
        recs += beginner_records(recs, int(round(total * BEGINNER_SHARE * 1.5)), seed)
    leak = LeakCheck(training_requests([examples_path] + list(train_files)), eval_prompts(eval_dir, eval_files))
    log(f"leak check: {len(leak.train)} training requests, {len(leak.prompts)} test prompts")
    prompt_fn = router_prompter(catalog_path, platform, examples_path)
    train, val, rep = build_pool(recs, prompt_fn, cat, leak, n, n_val, window, seed=seed, log=log, mix=mix,
                                 reward_version=reward_version)
    write_rows(os.path.join(out_dir, "rl_train.jsonl"), train)
    write_rows(os.path.join(out_dir, "rl_val.jsonl"), val)
    rep.update(seed=seed, examples=examples_path, window=window, composed_files=[str(x) for x in composed_files or ()])
    with open(os.path.join(out_dir, "rl_pool_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    return rep


# ---------------------------------------------------------------------------------------------- chat_rl.py patch
IMPORT_OLD = "from tasks.gsm8k import GSM8K"
IMPORT_NEW = "from tasks.ooa_rl import OOARL"
ARGS_ANCHOR = 'parser.add_argument("--save-every", type=int, default=60, help="save checkpoint every N steps")\n'
ARGS_NEW = ARGS_ANCHOR + '''# OOA: our task, the step budget, sampling in smaller batches than the samples, resume
parser.add_argument("--train-path", type=str, required=True, help="rl_train.jsonl (rl_setup.prepare)")
parser.add_argument("--val-path", type=str, required=True, help="rl_val.jsonl (rl_setup.prepare)")
parser.add_argument("--num-steps", type=int, default=0, help="optimizer steps (0: one pass over the requests)")
parser.add_argument("--sample-batch-size", type=int, default=0, help="answers sampled at once (0: all --num-samples)")
parser.add_argument("--min-new-tokens", type=int, default=256, help="skip a request when the window leaves fewer")
parser.add_argument("--eval-temperature", type=float, default=0.0, help="sampling temperature of the evaluation")
parser.add_argument("--keep-checkpoints", type=int, default=2, help="RL model files kept (the newest ones)")
parser.add_argument("--resume", type=int, default=1, help="1: continue the RL run of this SFT model when there is one")
parser.add_argument("--skip-same", type=int, default=1, help="1: a request whose answers all score the same teaches "
                    "nothing (advantage 0): sample the next one instead (requests all answers solve are not tried again)")
parser.add_argument("--max-skips", type=int, default=0, help="skips in a row before such a group is used anyway "
                    "(0: 3 x --examples-per-step), so a step's time stays bounded")
parser.add_argument("--tier2-from", type=int, default=0, help="round 3: depth-3 / long-process requests (gold tier "
                    "'depth3') are sampled only from this step on (0: from the start)")
parser.add_argument("--best-floor", type=int, default=-1, help="round 3 keep-best: the held-out short set may lose at "
                    "most this many solved requests against the start model (-1, the default: no keep-best, as "
                    "before round 3; rl_pc.py passes 2 for the round 3 profiles)")
parser.add_argument("--best-by", type=str, default="auto", choices=["auto", "join", "reward"], help="keep-best score: "
                    "join (round 3: the held-out join), reward (the held-out mean reward, reward_v4's way: never bpb, "
                    "never join), auto (reward when the held-out rows are scored with reward_v4, else join)")
parser.add_argument("--kl-coef", type=float, default=0.0, help="KL penalty to the frozen start (SFT) model per sampled "
                    "token (k3 estimate; 0: none, as before; ROUND_4_PLAN uses 0.02)")
parser.add_argument("--adv-std", type=int, default=0, help="1: advantages divided by the group's reward std "
                    "(0: reward minus the group mean only, as before)")
parser.add_argument("--watch-every", type=int, default=0, help="round 3: log actions per answer and the second-half "
                    "miss share of the sampled answers every N steps (0: --eval-every)")
'''
LOAD_OLD = ('model, tokenizer, meta = load_model("sft", device, phase="eval", model_tag=args.model_tag, '
            'step=args.model_step)\nengine = Engine(model, tokenizer) # for sampling rollouts\n')
LOAD_NEW = '''# OOA: start from the newest SFT model, or continue the RL run that started from it (resume)
import glob as _glob, json as _json, re as _re, shutil as _shutil, time as _time
from nanochat.checkpoint_manager import find_largest_model as _largest, find_last_step as _last_step
_sft_root = os.path.join(get_base_dir(), "chatsft_checkpoints")
_sft_tag = args.model_tag or _largest(_sft_root)
_sft_step = args.model_step if args.model_step is not None else _last_step(os.path.join(_sft_root, _sft_tag))
with open(os.path.join(_sft_root, _sft_tag, f"meta_{_sft_step:06d}.json"), encoding="utf-8") as _f:
    _sft_meta = _json.load(_f)
SFT_ID = {"tag": _sft_tag, "step": _sft_step, "val_bpb": _sft_meta.get("val_bpb")}
# OOA: what the start model learned that the pack must keep saying (train_pc.mark_split_task: a 3jobs model can split a
# request; eval_pc reads ooa_local.split_task when it scores and installs this RL result)
_OOA_CARRY = {_k: _v for _k, _v in (_sft_meta.get("ooa_local") or {}).items() if _k in ("split_task", "recipe")}
_rl_root = os.path.join(get_base_dir(), "chatrl_checkpoints")
_rl_dir = os.path.join(_rl_root, _sft_tag)
start_step, _resume_meta = 0, None
if args.resume and _glob.glob(os.path.join(_rl_dir, "model_*.pt")):
    _st = _last_step(_rl_dir)
    with open(os.path.join(_rl_dir, f"meta_{_st:06d}.json"), encoding="utf-8") as _f:
        _m = _json.load(_f)
    if _m.get("sft") == SFT_ID:
        _resume_meta, start_step = _m, _st + 1
    elif master_process:      # an RL run of another SFT model: keep it aside, start a new run
        _keep = _rl_root + "_before_" + _time.strftime("%Y%m%d_%H%M%S")
        _shutil.move(_rl_root, _keep)
        if os.path.isdir(os.path.join(get_base_dir(), "chatrl_best")):       # its best checkpoint goes with it
            _shutil.move(os.path.join(get_base_dir(), "chatrl_best"), _keep + "_best")
        print0(f"RL checkpoints of another SFT model moved to {_keep}")
if _resume_meta is not None:
    model, tokenizer, meta = load_model("rl", device, phase="eval", model_tag=_sft_tag, step=start_step - 1)
    print0(f"RL resumes after step {start_step - 1} (SFT {SFT_ID})")
else:
    model, tokenizer, meta = load_model("sft", device, phase="eval", model_tag=_sft_tag, step=_sft_step)
    print0(f"RL starts from the SFT model {SFT_ID}")
# OOA: sample and train with the attention window the SFT model trained with (its "trained_window", 4096), the
# window the model is served with. A checkpoint without it (SFT before the window fix) keeps its config's window.
WINDOW = int(meta.get("trained_window") or _sft_meta.get("trained_window") or model.config.sequence_len)


def _ooa_set_window(m):
    if m.config.sequence_len != WINDOW:
        m.config.sequence_len = WINDOW
        m.window_sizes = m._compute_window_sizes(m.config)
        if m.rotary_seq_len < WINDOW * 10:
            _hd = m.config.n_embd // m.config.n_head
            m.rotary_seq_len = WINDOW * 10
            m.cos, m.sin = m._precompute_rotary_embeddings(m.rotary_seq_len, _hd, device=m.cos.device)
    assert m.window_sizes[-1][0] == WINDOW, (m.window_sizes, WINDOW)


_ooa_set_window(model)
print0(f"RL attention window: {WINDOW} (window per layer {[w for w, _ in model.window_sizes]})")
engine = Engine(model, tokenizer) # for sampling rollouts
# OOA: --kl-coef: a frozen copy of the start (SFT) model is the KL anchor (forward only, no optimizer state)
REF_MODEL = None
if args.kl_coef > 0:
    REF_MODEL, _, _ = load_model("sft", device, phase="eval", model_tag=_sft_tag, step=_sft_step)
    _ooa_set_window(REF_MODEL)
    REF_MODEL.requires_grad_(False)
    print0(f"KL penalty {args.kl_coef} to the start model {SFT_ID}")
'''
TASKS_OLD = ('train_task = GSM8K(subset="main", split="train")\nval_task = GSM8K(subset="main", split="test")\n'
             'num_steps = (len(train_task) // args.examples_per_step) * args.num_epochs\n')
TASKS_NEW = '''train_task = OOARL(args.train_path)
val_task = OOARL(args.val_path)
num_steps = args.num_steps if args.num_steps > 0 else (len(train_task) // args.examples_per_step) * args.num_epochs
'''
BATCH_START = "@torch.no_grad()\ndef get_batch():\n"
BATCH_END = "# -----------------------------------------------------------------------------\n# Simple evaluation loop"
BATCH_NEW = '''RL_STATS = {"answers": 0, "ended": 0, "valid": 0, "solved": 0, "skipped_long": 0, "tokens": 0, "groups": 0,
            "no_signal": 0, "actions": 0, "gold_actions": 0, "miss_first": 0, "miss_second": 0, "join": 0.0,
            "flows": 0, "tier2_held": 0, "kl": 0.0}
WATCH = {k: 0 for k in ("answers", "flows", "actions", "gold_actions", "miss_first", "miss_second", "join", "solved",
                        "steps", "seconds")}
MASTERED = set()                  # requests every answer solved: not sampled again in this run
EVAL_TIERS = ("all", "depth2", "depth3", "short", "other")
EVAL_FIELDS = ("n", "reward", "valid", "solved", "ended", "join", "actions", "gold_actions", "miss_first", "miss_second")
BEST_DIR = os.path.join(get_base_dir(), "chatrl_best", _sft_tag)       # round 3: the best checkpoint by held-out join
BEST_STATE = os.path.join(_rl_dir, "rl_best.json")
VAL_V4 = any((r.get("gold") or {}).get("reward") == "v4" for r in getattr(val_task, "rows", []))
BEST_BY = args.best_by if args.best_by != "auto" else ("reward" if VAL_V4 else "join")


def ooa_prompt_tokens(conversation):
    """The prompt exactly as served (assistant/model_backend, Colab cell 8): bos, user turn, assistant start. Not
    tokenizer.render_for_completion: it cuts a conversation at 2048 tokens."""
    user = conversation["messages"][0]["content"]
    return ([tokenizer.get_bos_token_id(), tokenizer.encode_special("<|user_start|>")] + tokenizer.encode(user)
            + [tokenizer.encode_special("<|user_end|>"), tokenizer.encode_special("<|assistant_start|>")])


@torch.no_grad()
def get_batch(start=0):
    """Like nanochat's, plus: max new tokens = what the window leaves (requests leaving fewer than --min-new-tokens
    are skipped), sampling in batches of --sample-batch-size, the end token is trained when the answer ended on its
    own (generate_batch drops it), and the reward knows whether the answer ended and how long it was. start: the
    request to begin with (resume)."""
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    rank_indices = list(range(ddp_rank, len(train_task), ddp_world_size))
    pos = start // ddp_world_size
    skips = too_long = 0
    max_skips = args.max_skips or 3 * args.examples_per_step
    while True:
        example_idx = rank_indices[pos % len(rank_indices)]
        pos += 1
        if example_idx in MASTERED:
            if len(MASTERED) >= len(rank_indices):
                print0("every RL request is solved by all its answers: nothing left to learn from this pool")
                MASTERED.clear()
            continue
        conversation = train_task[example_idx]
        if args.tier2_from > 0 and step < args.tier2_from and (conversation.get("gold") or {}).get("tier") == "depth3":
            RL_STATS["tier2_held"] += 1           # round 3: tier 2 (depth 3 / long processes) is switched on later
            if RL_STATS["tier2_held"] <= 10 * len(rank_indices):
                continue
        tokens = ooa_prompt_tokens(conversation)
        prefix_length = len(tokens)
        max_new = min(args.max_new_tokens, WINDOW - prefix_length)
        if max_new < min(args.min_new_tokens, args.max_new_tokens):
            RL_STATS["skipped_long"] += 1
            too_long += 1
            assert too_long <= len(rank_indices), "every RL request is too long for the window"
            continue
        too_long = 0
        model.eval()
        generated_token_sequences, masks = [], []
        per = args.sample_batch_size or args.num_samples
        sampling_step = 0
        while len(generated_token_sequences) < args.num_samples:
            n = min(per, args.num_samples - len(generated_token_sequences))
            seed = hash((step, example_idx, sampling_step)) & 0x7FFFFFFF
            seqs, msk = engine.generate_batch(tokens, num_samples=n, max_tokens=max_new,
                                              temperature=args.temperature, top_k=args.top_k, seed=seed)
            generated_token_sequences.extend(seqs)
            masks.extend(msk)
            sampling_step += 1
        rewards = []
        for i, sample_tokens in enumerate(generated_token_sequences):
            generated_tokens = sample_tokens[prefix_length:]
            ended = len(generated_tokens) < max_new
            if ended:                     # learn to stop: the end token joins the trained tokens
                generated_token_sequences[i] = sample_tokens + [assistant_end]
                masks[i] = masks[i] + [1]
            info = train_task.score(conversation, tokenizer.decode(generated_tokens), ended=ended,
                                    tokens=len(generated_tokens))
            rewards.append(info["total"])
            RL_STATS["answers"] += 1
            RL_STATS["ended"] += int(ended)
            RL_STATS["valid"] += int(info.get("valid", False))
            RL_STATS["solved"] += int(info.get("solved", False))
            RL_STATS["tokens"] += len(generated_tokens)
            if "actions" in info:                 # a flow answer: the reward-hacking watch
                RL_STATS["flows"] += 1
                for _k in ("actions", "gold_actions", "miss_first", "miss_second", "join"):
                    RL_STATS[_k] += info.get(_k, 0)
        RL_STATS["groups"] += 1
        if args.skip_same and len(rewards) > 1 and max(rewards) - min(rewards) < 1e-6 and skips < max_skips:
            RL_STATS["no_signal"] += 1           # every answer scored the same: advantage 0, nothing to learn
            if min(rewards) >= 0.99:
                MASTERED.add(example_idx)
            skips += 1
            continue
        skips = 0
        max_length = max(len(seq) for seq in generated_token_sequences)
        padded_generated_token_sequences = [seq + [assistant_end] * (max_length - len(seq)) for seq in generated_token_sequences]
        padded_masks = [mask + [0] * (max_length - len(mask)) for mask in masks]
        ids = torch.tensor(padded_generated_token_sequences, dtype=torch.long, device=device)
        mask_ids = torch.tensor(padded_masks, dtype=torch.long, device=device)
        inputs = ids[:, :-1]
        targets = ids[:, 1:].clone()
        targets[mask_ids[:, 1:] == 0] = -1
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        advantages = rewards - rewards.mean()
        if args.adv_std and rewards.numel() > 1:   # OOA: --adv-std, in units of the group's reward spread
            advantages = advantages / (rewards.std() + 1e-4)
        yield generated_token_sequences, inputs, targets, rewards, advantages


@torch.no_grad()
def ooa_eval(max_examples):
    """Mean reward, valid, solved and ended on the held-out RL rows (one answer each, --eval-temperature), overall and
    per gold tier (depth2 / depth3 / short): join (lowest recall over a request's parts), solved count, actions written
    vs needed and the gold actions missed in the first / second half."""
    model.eval()
    n = min(max_examples, len(val_task))
    agg = torch.zeros(len(EVAL_TIERS), len(EVAL_FIELDS), device=device)
    for idx in range(ddp_rank, n, ddp_world_size):
        conversation = val_task[idx]
        tokens = ooa_prompt_tokens(conversation)
        max_new = min(args.max_new_tokens, WINDOW - len(tokens))
        if max_new < min(args.min_new_tokens, args.max_new_tokens):
            continue
        seqs, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=max_new, temperature=args.eval_temperature,
                                        top_k=args.top_k, seed=idx)
        gen = seqs[0][len(tokens):]
        info = val_task.score(conversation, tokenizer.decode(gen), ended=len(gen) < max_new, tokens=len(gen))
        tier = (conversation.get("gold") or {}).get("tier")
        row = torch.tensor([1.0, info["total"], float(info.get("valid", False)), float(info.get("solved", False)),
                            float(len(gen) < max_new), float(info.get("join", 0.0)), float(info.get("actions", 0)),
                            float(info.get("gold_actions", 0)), float(info.get("miss_first", 0)),
                            float(info.get("miss_second", 0))], device=device)
        agg[0] += row
        agg[EVAL_TIERS.index(tier) if tier in EVAL_TIERS else EVAL_TIERS.index("other")] += row
    if ddp:
        dist.all_reduce(agg, op=dist.ReduceOp.SUM)
    out = {}
    for ti, t in enumerate(EVAL_TIERS):
        v = dict(zip(EVAL_FIELDS, agg[ti].tolist()))
        k = max(1.0, v["n"])
        missed = v["miss_first"] + v["miss_second"]
        out[t] = {"n": int(v["n"]), "reward": v["reward"] / k, "valid": v["valid"] / k, "solved": v["solved"] / k,
                  "solved_n": int(round(v["solved"])), "ended": v["ended"] / k, "join": v["join"] / k,
                  "actions_per_answer": v["actions"] / k, "needed_per_answer": v["gold_actions"] / k,
                  "second_half_miss_share": v["miss_second"] / missed if missed else 0.0}
    a = out.pop("all")
    res = {"examples": a["n"], "reward": a["reward"], "valid": a["valid"], "solved": a["solved"], "ended": a["ended"],
           "join": a["join"], "actions_per_answer": a["actions_per_answer"],
           "needed_per_answer": a["needed_per_answer"], "second_half_miss_share": a["second_half_miss_share"],
           "tiers": {t: v for t, v in out.items() if v["n"]}}
    comp = [out[t] for t in ("depth2", "depth3") if out[t]["n"]]
    res["heldout_join"] = (sum(v["join"] * v["n"] for v in comp) / sum(v["n"] for v in comp)) if comp else None
    return res


def ooa_keep_best(step, ev):
    """Round 3 keep-best (master only): the model just evaluated is kept in chatrl_best/<tag> when its held-out join
    (mean join over the depth-2 / depth-3 rows; with none, the mean reward; --best-by reward, and a reward_v4 pool by
    default: the held-out mean reward) beats every earlier evaluation of this run,
    the start model's included, and the short set solved at most --best-floor fewer than the start model did. The
    start (the first evaluation, step 0) and the best so far are kept in rl_best.json beside the RL checkpoints, so a
    resumed run keeps them. Never by bpb."""
    if args.best_floor < 0:
        return None
    st = {}
    if os.path.exists(BEST_STATE):
        with open(BEST_STATE, encoding="utf-8") as _f:
            st = _json.load(_f)
    score = ev["heldout_join"] if BEST_BY == "join" and ev.get("heldout_join") is not None else ev["reward"]
    short = ev["tiers"].get("short") or {}
    now = {"step": step, "score": score, "short_solved": short.get("solved_n"), "short_n": short.get("n", 0),
           "depth2_join": (ev["tiers"].get("depth2") or {}).get("join"), "reward": ev["reward"]}
    if "start" not in st:
        st["start"] = now
        st["best"] = dict(now, saved=False)
    floor = None if st["start"]["short_solved"] is None else st["start"]["short_solved"] - args.best_floor
    floor_ok = floor is None or (now["short_solved"] or 0) >= floor
    if step > st["start"]["step"] and floor_ok and score > st["best"]["score"]:
        os.makedirs(BEST_DIR, exist_ok=True)
        for _p in _glob.glob(os.path.join(BEST_DIR, "model_*.pt")) + _glob.glob(os.path.join(BEST_DIR, "meta_*.json")):
            os.remove(_p)
        save_checkpoint(BEST_DIR, step, model.state_dict(), None, {
            "step": step, "model_config": model.config.__dict__, "trained_window": WINDOW, "sft": SFT_ID,
            "tokenizer_sha1": _sft_meta.get("tokenizer_sha1"), "user_config": user_config, "eval": ev,
            "updates": step, "kept_by": "heldout_join" if BEST_BY == "join" else "heldout_reward",
            "ooa_local": _OOA_CARRY})
        st["best"] = dict(now, saved=True)
        print0(f"Step {step} | best so far: held-out {BEST_BY} {score:.3f} (short solved {now['short_solved']}, floor {floor})"
               f" -> {BEST_DIR}")
    elif not floor_ok:
        print0(f"Step {step} | short set solved {now['short_solved']} is under the floor {floor}: not kept as best")
    st["last"] = dict(now, floor_ok=floor_ok)
    with open(BEST_STATE + ".tmp", "w", encoding="utf-8") as _f:
        _json.dump(st, _f, indent=1)
    os.replace(BEST_STATE + ".tmp", BEST_STATE)
    return st


'''
OPT_ANCHOR = '''for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]
'''
OPT_NEW = OPT_ANCHOR + '''# OOA: resume the optimizer state saved with the RL checkpoint (also its learning rates)
_opt_path = os.path.join(_rl_dir, f"optim_{start_step - 1:06d}_rank{ddp_rank:d}.pt")
if _resume_meta is not None and os.path.exists(_opt_path):
    optimizer.load_state_dict(torch.load(_opt_path, map_location=device))
    print0(f"optimizer state resumed from {_opt_path}")
elif _resume_meta is not None:
    print0("no optimizer state saved with the RL checkpoint: the optimizer starts fresh")
'''
ITER_OLD = "batch_iterator = get_batch()\nfor step in range(num_steps):\n"
ITER_NEW = '''batch_iterator = get_batch(start_step * args.examples_per_step)
RL_LOG = os.path.join(_rl_dir, "rl_log.jsonl")
_t_step = _time.time()
_last_eval = None
print0(f"RL steps {start_step}..{num_steps - 1} | {len(train_task)} train / {len(val_task)} val requests | "
       f"{args.examples_per_step} requests x {args.num_samples} answers per step | max new tokens {args.max_new_tokens}")
for step in range(start_step, num_steps):
'''
EVAL_START = "    # Evaluate the model once in a while and log to wandb\n    if step % args.eval_every == 0:\n"
EVAL_END = "    # Forward/Backward on rollouts over multiple examples in the dataset\n"
EVAL_NEW = '''    # OOA: evaluate on the held-out RL rows (mean reward, valid, solved, ended) once in a while
    if args.eval_every > 0 and (step % args.eval_every == 0 or step == num_steps - 1):
        _last_eval = ooa_eval(args.eval_examples)
        print0(f"Step {step} | eval on {_last_eval['examples']} held-out requests | reward {_last_eval['reward']:.3f} | "
               f"valid {_last_eval['valid']:.2f} | solved {_last_eval['solved']:.2f} | ended {_last_eval['ended']:.2f}")
        _hj = _last_eval.get("heldout_join")
        print0(f"Step {step} | held-out join {'-' if _hj is None else f'{_hj:.3f}'} | actions per answer "
               f"{_last_eval['actions_per_answer']:.1f} (needed {_last_eval['needed_per_answer']:.1f}) | second-half miss "
               f"share {_last_eval['second_half_miss_share']:.2f} | " + " | ".join(
                   f"{t}: n {v['n']} join {v['join']:.3f} solved {v['solved_n']}" for t, v in _last_eval["tiers"].items()))
        if master_process:
            os.makedirs(_rl_dir, exist_ok=True)
            _best = ooa_keep_best(step, _last_eval)
            with open(RL_LOG, "a", encoding="utf-8") as _f:
                _f.write(_json.dumps({"step": step, "eval": _last_eval, "best": (_best or {}).get("best"),
                                      "time": _time.strftime("%Y-%m-%d %H:%M:%S")}) + "\\n")
        wandb_run.log({"step": step, **{f"eval_{k}": v for k, v in _last_eval.items() if isinstance(v, (int, float))}})

'''
PASS_PRINT = ('            print0(f"Step {step}/{num_steps} | Example step {example_step} | Pass {pass_idx} | loss: '
              '{loss.item():.6f} | Average reward: {rewards.mean().item()}")\n')
STEP_PRINT = ('    print0(f"Step {step}/{num_steps} | Average reward: {mean_reward} | Average sequence length: '
              '{mean_sequence_length:.2f}")\n')
STEP_PRINT_NEW = '''    _a = max(1, RL_STATS["answers"])
    print0(f"Step {step}/{num_steps} | reward {mean_reward:.3f} | answers ended {RL_STATS['ended'] / _a:.2f} | "
           f"valid {RL_STATS['valid'] / _a:.2f} | solved {RL_STATS['solved'] / _a:.2f} | answer tokens "
           f"{RL_STATS['tokens'] / _a:.0f} | sequence {mean_sequence_length:.0f} | {_time.time() - _t_step:.0f} s"
           f" | requests tried {RL_STATS['groups']} (all answers equal: {RL_STATS['no_signal']}) | mastered {len(MASTERED)}"
           + (f" | skipped (prompt too long) {RL_STATS['skipped_long']}" if RL_STATS["skipped_long"] else "")
           + (f" | kl {RL_STATS['kl']:.4f}" if REF_MODEL is not None else ""))
    # round 3 reward-hacking watch: fewer actions written with no gain in recall, or misses moving to the second half
    _f_n = max(1, RL_STATS["flows"])
    if RL_STATS["flows"]:
        print0(f"Step {step}/{num_steps} | actions per answer {RL_STATS['actions'] / _f_n:.1f} (needed "
               f"{RL_STATS['gold_actions'] / _f_n:.1f}) | join {RL_STATS['join'] / _f_n:.3f} | second-half miss share "
               f"{RL_STATS['miss_second'] / max(1, RL_STATS['miss_first'] + RL_STATS['miss_second']):.2f}")
    for _k in ("answers", "flows", "actions", "gold_actions", "miss_first", "miss_second", "join", "solved"):
        WATCH[_k] += RL_STATS[_k]
    WATCH["steps"] += 1
    WATCH["seconds"] += _time.time() - _t_step
    _every = args.watch_every or args.eval_every or 25
    if (step + 1) % _every == 0 or step == num_steps - 1:
        _w_n = max(1, WATCH["flows"])
        _watch = {"steps": WATCH["steps"], "answers": WATCH["answers"], "flow_answers": WATCH["flows"],
                  "actions_per_answer": WATCH["actions"] / _w_n, "needed_per_answer": WATCH["gold_actions"] / _w_n,
                  "join": WATCH["join"] / _w_n, "solved": WATCH["solved"] / max(1, WATCH["answers"]),
                  "second_half_miss_share": WATCH["miss_second"] / max(1, WATCH["miss_first"] + WATCH["miss_second"]),
                  "seconds_per_step": WATCH["seconds"] / max(1, WATCH["steps"])}
        print0(f"Step {step} | watch over {WATCH['steps']} steps | " + " | ".join(
            f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in _watch.items()))
        if master_process:
            os.makedirs(_rl_dir, exist_ok=True)
            with open(RL_LOG, "a", encoding="utf-8") as _f:
                _f.write(_json.dumps({"step": step, "watch": _watch, "time": _time.strftime("%Y-%m-%d %H:%M:%S")}) + "\\n")
        for _k in WATCH:
            WATCH[_k] = 0
    _t_step = _time.time()
    for _k in RL_STATS:
        RL_STATS[_k] = 0
'''
SAVE_OLD = '''        save_checkpoint(
            checkpoint_dir,
            step,
            model.state_dict(),
            None, # note: we don't bother to save the optimizer state
            {
                "model_config": model_config_kwargs,
            }
        )
'''
SAVE_NEW = '''        save_checkpoint(
            checkpoint_dir,
            step,
            model.state_dict(),
            optimizer.state_dict(), # OOA: saved so an interrupted run continues (only the newest is kept)
            {
                "step": step,
                "model_config": model_config_kwargs,
                "trained_window": WINDOW, # OOA: the window RL trained with (the serving window check reads it)
                "sft": SFT_ID, # OOA: the SFT model this run started from (resume only continues the same one)
                "tokenizer_sha1": _sft_meta.get("tokenizer_sha1"), # OOA: the start model's tokenizer (the pack must carry it)
                "user_config": user_config,
                "rl_reward": mean_reward,
                "eval": _last_eval,
                "ooa_local": _OOA_CARRY, # OOA: the start model's split_task / recipe (eval_pc.model_splits)
            }
        )
        # keep the newest --keep-checkpoints model files and only the newest optimizer state
        for _pat, _keep_n in (("model_*.pt", args.keep_checkpoints), ("optim_*.pt", 1)):
            _old = sorted(_glob.glob(os.path.join(checkpoint_dir, _pat)))[:-max(1, _keep_n)]
            for _p in _old:
                os.remove(_p)
        with open(os.path.join(checkpoint_dir, "rl_log.jsonl"), "a", encoding="utf-8") as _f:
            _f.write(_json.dumps({"step": step, "saved": True, "reward": mean_reward}) + "\\n")
'''

BACKWARD_OLD = "            loss.backward()\n"
BACKWARD_NEW = ("            if scaler is not None: # OOA: fp16 (the T4) needs loss scaling, as chat_sft does\n"
                "                scaler.scale(loss).backward()\n"
                "            else:\n"
                "                loss.backward()\n")
STEP_OLD = "    optimizer.step()\n    model.zero_grad(set_to_none=True)\n"
STEP_NEW = '''    if scaler is not None:
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)
'''
SCALER = '''# OOA: GradScaler for fp16 training (the T4; bf16 / fp32 need none), as in chat_sft.py
from nanochat.common import COMPUTE_DTYPE as _COMPUTE_DTYPE
scaler = torch.amp.GradScaler() if _COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")
'''

LOSS_OLD = "            loss = -pg_obj\n"
LOSS_NEW = LOSS_OLD + '''            if REF_MODEL is not None: # OOA: --kl-coef, KL to the start model on the sampled tokens (k3)
                with torch.no_grad():
                    _ref_logp = -REF_MODEL(inputs, targets, loss_reduction='none').view_as(inputs)
                _valid = (targets >= 0).float()
                _d = ((_ref_logp - logp) * _valid).clamp(-20.0, 20.0)
                _kl = ((torch.exp(_d) - _d - 1.0) * _valid).sum() / (num_valid * num_passes * examples_per_rank)
                loss = loss + args.kl_coef * _kl
                RL_STATS["kl"] += _kl.item()
'''

ANCHORS = {"import": IMPORT_OLD, "args": ARGS_ANCHOR, "load": LOAD_OLD, "tasks": TASKS_OLD, "batch start": BATCH_START,
           "batch end": BATCH_END, "optimizer": OPT_ANCHOR, "loop": ITER_OLD, "eval start": EVAL_START,
           "eval end": EVAL_END, "pass print": PASS_PRINT, "step print": STEP_PRINT, "save": SAVE_OLD, "backward": BACKWARD_OLD,
           "optimizer step": STEP_OLD, "loss": LOSS_OLD}


def missing_anchors(s):
    """Names of the anchors the chat_rl.py text does not have (empty: the patch applies)."""
    return [k for k, a in ANCHORS.items() if s.count(a) != 1]


def patch_chat_rl(s):
    """chat_rl.py text (pinned nanochat 92d63d4) -> the OOA RL script. Raises AssertionError when an anchor is missing
    or not unique (nanochat changed upstream): the notebook must stop rather than run a half-patched RL."""
    s = s.replace("\r\n", "\n")
    miss = missing_anchors(s)
    assert not miss, "chat_rl.py changed upstream, cannot patch: " + ", ".join(miss)
    s = s.replace(IMPORT_OLD, IMPORT_NEW, 1)
    s = s.replace(ARGS_ANCHOR, ARGS_NEW, 1)
    s = s.replace(LOAD_OLD, LOAD_NEW, 1)
    s = s.replace(TASKS_OLD, TASKS_NEW, 1)
    a = s.index(BATCH_START)
    b = s.index(BATCH_END)
    s = s[:a] + BATCH_NEW + s[b:]
    s = s.replace(OPT_ANCHOR, OPT_NEW + SCALER, 1)
    s = s.replace(LOSS_OLD, LOSS_NEW, 1)
    s = s.replace(BACKWARD_OLD, BACKWARD_NEW, 1)
    s = s.replace(STEP_OLD, STEP_NEW, 1)
    s = s.replace(ITER_OLD, ITER_NEW, 1)
    a = s.index(EVAL_START)
    b = s.index(EVAL_END)
    s = s[:a] + EVAL_NEW + s[b:]
    s = s.replace(PASS_PRINT, "", 1)
    s = s.replace(STEP_PRINT, STEP_PRINT_NEW, 1)
    s = s.replace(SAVE_OLD, SAVE_NEW, 1)
    return s


def rl_args(train_path, val_path, steps, samples=8, examples_per_step=8, device_batch=2, sample_batch=0,
            max_new=1536, every=25, eval_examples=40, temperature=1.0, init_lr_frac=0.02, device_type="",
            tier2_from=0, best_floor=None, watch_every=0, best_by=None, kl_coef=0.0, adv_std=False):
    """The patched chat_rl's arguments, as a list (paths may hold spaces). --model-tag=d8: the SFT model is always kept
    in chatsft_checkpoints/d8 and the RL result goes to chatrl_checkpoints/d8, whatever the depth. init_lr_frac: RL moves a trained model, so
    it starts lower than nanochat's 0.05 (a 75M model drifts fast: its JSON breaks before the reward rises).
    Round 3 (added only when set): tier2_from (depth-3 rows from this step), best_floor (keep-best short-set floor;
    -1 off, also the patched chat_rl's default), watch_every (the reward-hacking watch's window). reward_v4 runs (added
    only when set): best_by ("reward": keep-best by the held-out mean R), kl_coef (KL to the start model), adv_std
    (advantages divided by the group std)."""
    out = [f"--train-path={train_path}", f"--val-path={val_path}", f"--num-steps={steps}", f"--num-samples={samples}",
           f"--examples-per-step={examples_per_step}", f"--device-batch-size={device_batch}",
           f"--sample-batch-size={sample_batch}", f"--max-new-tokens={max_new}", f"--temperature={temperature}",
           f"--eval-every={every}", f"--eval-examples={eval_examples}", f"--save-every={every}",
           f"--init-lr-frac={init_lr_frac}", "--model-tag=d8", "--run=dummy"]
    out += [f"--tier2-from={tier2_from}"] if tier2_from else []
    out += [f"--best-floor={best_floor}"] if best_floor is not None else []
    out += [f"--watch-every={watch_every}"] if watch_every else []
    out += [f"--best-by={best_by}"] if best_by else []
    out += [f"--kl-coef={kl_coef:g}"] if kl_coef else []
    out += ["--adv-std=1"] if adv_std else []
    return out + ([f"--device-type={device_type}"] if device_type else [])


def rl_command(train_path, val_path, steps, extra="", **kw):
    """The chat_rl command line for a shell (run from the nanochat folder); paths without spaces (Colab)."""
    return " ".join(["python -m scripts.chat_rl"] + rl_args(train_path, val_path, steps, **kw)) + (
        " " + extra if extra else "")


def t4_minutes_per_100_steps(examples_per_step=8, samples=8, answer_tokens=800, decode_ms=9.0, prompt_tokens=1000,
                             train_tokens_per_s=27000, eval_every=25, eval_examples=40, no_signal=0.4):
    """Rough T4 time for 100 RL steps (minutes). Sampling dominates: each request is decoded token by token until the
    longest of its answers ends (answer_tokens: that longest answer; the gold answers of the pool have a median of 250
    and a 90th percentile of 750 tokens, joined requests run longer), decode_ms per token for the whole batch (d8,
    batch 8, KV cache, Python-bound on a T4: an estimate, the CPU here measured about 22 ms at batch 3); no_signal: share of
    requests whose answers all score the same and are skipped (measured 0.67 on the v4 model with 3 answers on the hard
    share of the pool, joined / beginner / question requests; fewer with 8 answers:
    each costs its sampling but gives no step); training reads samples x (prompt + answer) tokens per request at the SFT
    speed (12000 steps x 32,768 tokens in about 4 h on a T4: about 27k tokens/s); the evaluation decodes eval_examples
    answers one by one every eval_every steps."""
    tried = examples_per_step / max(0.05, 1.0 - no_signal)
    sample_s = tried * answer_tokens * decode_ms / 1000
    train_s = examples_per_step * samples * (prompt_tokens + answer_tokens) / train_tokens_per_s
    eval_s = eval_examples * answer_tokens * 0.6 * decode_ms / 1000 / max(1, eval_every)
    return round(100 * (sample_s + train_s + eval_s) / 60)
