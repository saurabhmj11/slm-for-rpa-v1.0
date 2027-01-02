"""reward_v4: score a flow answer as a graph against its gold (notes/ROUND_4_PLAN.md section B; the round 3 kit's 3c
strict rejection sampling, 3d DPO labels and the fix-row labels use it). No outside model: code only.

Reading the answer
  - F.parse_answer(expand=True) with the gold's given variables as `known`; the expander's edit log is kept.
  - a, g: the answer's / gold's steps without core/log, set, comment and delay (SKIP), in walk order; core/loop,
    core/if and the other containers stay in as structure. "real" steps: a, g without any core/* step.
  - r (repairs): names read that no step makes and that are not given (the job's given variables, the gold's own
    inputs, or an input read where the aligned gold step also reads an input), whether the expander declared them or
    the answer listed them itself, plus the steps repair.session_fix would add.
  - alignment: LCS of a and g where an id matches itself or an id of its alternative list (eval rows' "must" lists,
    as eval_pc.recall_in_order reads them), ties broken by similarity of the steps' wiring (which action feeds each
    arg); then the steps the LCS left are matched one to one by id (an independent step written in another valid
    order is still aligned; the order term judges the order). SKIP steps are aligned on their own, only so edges
    through a core/set can be followed.

Terms (weights sum to 1)
  f1 .25      P = m/|a|, R = m/|g|
  wire .20    gold edges reproduced between aligned steps: (producer, out key) -> (consumer, arg key), loop items
              ("as") included, "reads given variable v" edges, plus gold "glue_edges"; no gold edge: R
  d .10       (reads made earlier / reads) x (outputs read / outputs) x (1 - type mismatches / edges), StrictCheck's
              rules on the answer as written (a loop item is in scope only inside its loop)
  struct .10  aligned steps whose container (through the aligned container) and branch match the gold's
  order .05   concordant share of aligned pairs the gold orders (a data path, a container and its body, or two steps
              of one session toolkit); 1 when none is ordered
  j .10       min over gold parts of (step recall + edge recall) / 2, glue edges as a part of their own; one part: f1
  exact .15   every step aligned both ways, wire, struct and order 1
  ended .05   the answer ended itself
  V = vars_ok and every read made earlier (or given) and no dead output and every needed given variable read;
  V == 0 caps the sum at 0.45.
Penalties: overrun .30 x clip((|a|/|g| - 1.1) / .6), dup .20 x duplicates (runs of 2+, real steps) / max(2, |g|/2),
loop .10 x min(1, |loops a - loops g|), repair .15 x min(1, r/|g|), length .05 past 1.5 x gold tokens + 64.
R = clip(sum - penalties, 0, 1).

Other prompt kinds (gold "kind")
  "continue" / "state" / "stop": the stop answer (STOP_TEXT) scores 1 when the gold is the stop ("stop": true or
      "answer" == STOP_TEXT), 0 otherwise; a block after full coverage scores 0; a block is scored as a flow.
  "question" / "clarify": 1.0 when the question names the gold's missing slot (ooa_format._QUESTION_SLOTS, the
      slot words of the clarify data), else 0.3; -0.3 when over 300 characters; a flow or reply scores 0.
      A question on a flow prompt scores 0.
  "split": 0.6 x job-count match + 0.4 x mean best-match token F1; -0.3 when a gold job is uncovered, -0.3 when a
      predicted job has under half of its content words in the request.
No gold (reward_ng, ranking inside one group only, never mixed with gold rewards): request_split clauses, each
matched one to one to a live step among its catalog top 6; R_ng = .4 d + .3 coverage + .2 V + .1 ended - dup -
repair.

Gold dict: {"kind", "flow" (dict or JSON text; or only "actions", then a flat flow is assumed), "request",
"variables" (given variables: dicts or names), "tokens", "parts", "glue_edges", "missing", "question", "jobs",
"stop"}. parts: [[action ids of each job]] (rl_setup / compose_flows / wire_flows gold parts; a glue step may be a
part of its own), [[step ids]], [counts of non-SKIP steps] or [{"steps": [step ids]}]. glue_edges: wire_flows' /
make_jobs_data's {"var", "from": {"id", "key", ...}, "to": {"id", "key", ...}} (a "from" step outside this flow:
the "reads given variable v" edge), or {"from": step id, "to": step id, "out"?, "arg"?}, or [from, to] /
[from, out, to, arg] lists.

reward(gold, text, ended, tokens) returns the term breakdown with "total", "label" (the main failure, used for DPO
rejected labels and fix rows) and "problems" (plain words: "steps 6-9 repeat steps 2-5", "job 2 (...) is missing").
"""
import copy
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ooa_format as F   # noqa: E402
import ooa_reward as R   # noqa: E402

W = {"f1": .25, "wire": .20, "d": .10, "struct": .10, "order": .05, "j": .10, "exact": .15, "ended": .05}
V_CAP = 0.45
SKIP = ("core/log", "core/set", "core/comment", "core/delay")
LOOP = "core/loop"
OVERRUN_W, OVERRUN_FROM, OVERRUN_SPAN = .30, 1.10, .60
DUP_W, DUP_MIN_RUN, DUP_FULL_SHARE, DUP_MAX_ACTIONS = .20, 2, .5, 160
LOOP_W = .10
REPAIR_W = .15
LENGTH_W, LENGTH_X, LENGTH_PLUS = .05, 1.5, 64
STOP_TEXT = "All parts done."
QUESTION_MAX_CHARS = 300
CLARIFY_HIT, CLARIFY_MISS, CLARIFY_LONG = 1.0, .3, .3
SPLIT_COUNT_W, SPLIT_F1_W, SPLIT_UNCOVERED, SPLIT_INVENTED = .6, .4, .3, .3
NG_W = {"d": .4, "coverage": .3, "v": .2, "ended": .1}
NG_TOP_K = 6
# the id alternatives of the eval rows ("must" entries that are lists, read by eval_pc.recall_in_order); the eval
# files add any newer ones when they are there
ALTERNATIVES = [("ooa.network/host_reachable", "ooa.network/ping"), ("ooa.file/print_files", "ooa.printer/print_file"),
                ("ooa.excel/close", "ooa.excel/save")]
LABELS = ("ok", "no_flow", "early_stop", "extra_block", "dup_block", "drop_job", "missing_steps", "unwired",
          "read_before_write", "dead_output", "type_mismatch", "nesting", "extra_steps", "loop_count", "order",
          "repair", "overrun", "length", "not_ended", "flow_on_clarify", "generic_question", "long_question",
          "split_unreadable", "split_count", "split_uncovered", "split_invented")

_CAT = None
_SESSION_KITS = set()
_ALT = None
_INDEX = None


def configure(catalog_path=None):
    """Load the catalog ({id: entry}); default OOA_CATALOG, else data/catalog/catalog.jsonl of this repo."""
    global _CAT, _SESSION_KITS
    path = catalog_path or os.environ.get("OOA_CATALOG") or os.path.join(HERE, "..", "data", "catalog", "catalog.jsonl")
    _CAT = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                _CAT[e["id"]] = e
    # toolkits whose steps work on one open session (an input named "session"): their steps keep their order
    _SESSION_KITS = {a.split("/")[0] for a, e in _CAT.items()
                     if any(i.get("name") == "session" for i in e.get("inputs") or [])}
    return _CAT


def _cat():
    if _CAT is None:
        configure()
    return _CAT


def alternatives():
    """{id: set of ids that may stand for it}: ALTERNATIVES plus the list entries of eval/*.jsonl "must"."""
    global _ALT
    if _ALT is not None:
        return _ALT
    groups = [set(g) for g in ALTERNATIVES]
    ev = os.path.join(HERE, "..", "eval")
    if os.path.isdir(ev):
        for name in sorted(os.listdir(ev)):
            if not name.endswith(".jsonl"):
                continue
            try:
                with open(os.path.join(ev, name), encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            for m in json.loads(line).get("must") or []:
                                if isinstance(m, list) and len(m) > 1:
                                    groups.append({x for x in m if isinstance(x, str)})
            except (OSError, ValueError):
                continue
    alt = defaultdict(set)
    for g in groups:
        for x in g:
            alt[x] |= g
    _ALT = dict(alt)
    return _ALT


def same_action(a, g):
    """True when answer action a stands for gold action g (equal, or g's alternative list holds it; g may itself be
    a list of alternatives, as an eval "must" entry)."""
    if isinstance(g, list):
        return any(same_action(a, x) for x in g)
    return a == g or a in alternatives().get(g, ())


# ---------------------------------------------------------------------------------------------- one flow as a graph
def _type(entry_list, key, default="Any"):
    return next((x.get("type") or default for x in entry_list or [] if x.get("name") == key), default)


def out_type(action, key):
    """StrictCheck.out_type: the catalog type of an output (Any when unknown)."""
    return _type((_cat().get(action) or {}).get("outputs"), key)


def in_type(action, key):
    """StrictCheck.in_type: the catalog type of an input (Any when unknown)."""
    return _type((_cat().get(action) or {}).get("inputs"), key)


def _whole(v):
    """The variable name when the whole field is one variable with no path ($x$, $x, ${x}), else None (StrictCheck
    types only such fields)."""
    n = F._var(v) if isinstance(v, str) else None
    return n if n and re.fullmatch(r"[A-Za-z_]\w*", n) else None


class Graph:
    """One flow's steps (ooa_reward.walk_tree), what each reads and from where, and what it makes.
    given: names the flow may read without making them (the job's given variables)."""

    def __init__(self, flow, given=()):
        flow = flow if isinstance(flow, dict) else {}
        self.flow = flow
        self.nodes = R.walk_tree(flow.get("steps"))
        self.act = [n["step"].get("action") if isinstance(n["step"].get("action"), str) else "" for n in self.nodes]
        self.seq = [i for i, a in enumerate(self.act) if a not in SKIP]
        self.skip = [i for i, a in enumerate(self.act) if a in SKIP]
        self.real = [i for i in self.seq if not self.act[i].startswith("core/")]
        self.loops = sum(1 for i in self.seq if self.act[i] == LOOP)
        given = set(given or ())
        self.given = given
        outs = flow.get(F.COMPACT_OUTPUTS)
        self.flow_outputs = {F._bare(x) for x in outs if isinstance(x, str)} if isinstance(outs, list) else set()
        self.flow_outputs |= {v.get("name") for v in flow.get("variables") or [] if isinstance(v, dict)
                              and v.get("direction") in ("output", "in_out")}
        self.declared_inputs = {v.get("name") for v in flow.get("variables") or [] if isinstance(v, dict)
                                and v.get("direction") in ("input", "in_out")}
        prod, items = defaultdict(list), {}
        self.outs = []                               # (step i, out key, name)
        for n in self.nodes:
            i, s = n["i"], n["step"]
            a = self.act[i]
            args = s.get("args") if isinstance(s.get("args"), dict) else {}
            if isinstance(s.get("out"), dict):
                for k, v in s["out"].items():
                    b = F._bare(v) if isinstance(v, str) else None
                    if b:
                        prod[b].append((i, k))
                        self.outs.append((i, k, b))
            if a == "core/set":
                b = F._bare(args.get("variable"))
                if b:
                    prod[b].append((i, "variable"))
            if a == LOOP:
                items[i] = {F._bare(args.get(k)): k for k in ("as", "index") if F._bare(args.get(k))}
            for c in s.get("catch") or []:
                if isinstance(c, dict) and F._bare(c.get("message_to")):
                    prod[F._bare(c["message_to"])].append((i, "message_to"))
        self.prod = prod
        self.made = set(prod) | {x for d in items.values() for x in d}
        # reads, resolved to their source
        self.reads = []          # (i, key, name, source) source: (p, out key) | ("given", name) | "rbw" | "input"
        for n in self.nodes:
            i, s = n["i"], n["step"]
            a = self.act[i]
            args = s.get("args") if isinstance(s.get("args"), dict) else {}
            got = []
            for k, v in args.items():
                if a == LOOP and k in ("as", "index"):
                    continue
                got += [(k, nm) for nm in F.reads_of(v)]
            for b in s.get("elseIf") or []:
                if isinstance(b, dict):
                    got += [("elseIf", nm) for nm in F.reads_of(b.get("condition"))]
            for k, nm in got:
                src = None
                for p, _ in reversed(n["path"]):
                    if p in items and nm in items[p]:
                        src = (p, items[p][nm])
                        break
                if src is None:
                    earlier = [x for x in prod.get(nm, ()) if x[0] < i]
                    if earlier:
                        src = earlier[-1]
                if src is None:
                    src = ("given", nm) if nm in given else "rbw" if nm in self.made else "input"
                self.reads.append((i, k, nm, src))
        self.edges = set()       # (producer i, out key, consumer i, arg key)
        self.given_reads = set()  # (consumer i, arg key, name)
        self.inputs = defaultdict(list)    # name -> [(i, key)] read with nothing making it
        self.rbw = []
        for i, k, nm, src in self.reads:
            if isinstance(src, tuple) and src[0] == "given":
                self.given_reads.add((i, k, nm))
            elif isinstance(src, tuple):
                self.edges.add((src[0], src[1], i, k))
            elif src == "input":
                self.inputs[nm].append((i, k))
            else:
                self.rbw.append((i, k, nm))
        read_names = {nm for _, _, nm, _ in self.reads}
        self.dead = [(i, k, b) for i, k, b in self.outs if b not in read_names and b not in self.flow_outputs]
        self.mismatch = []
        for p, ok, c, k in self.edges:
            v = (self.nodes[c]["step"].get("args") or {}).get(k)
            if not _whole(v):
                continue
            if self.act[c] == LOOP and k == "over":
                it = ((self.nodes[c]["step"].get("args") or {}).get("iterator"))
                want = "List" if it == "list" else "Table" if it == "table_rows" else None
            else:
                want = in_type(self.act[c], k)
            got = "Any" if self.act[p] in (LOOP, "core/set") or ok == "message_to" else out_type(self.act[p], ok)
            if want in ("List", "Table") and got not in (want, "Any"):
                self.mismatch.append((p, ok, c, k))

    def parent(self, i):
        """(container i, branch) of a step, (None, None) at the top."""
        return self.nodes[i]["parent"], self.nodes[i]["branch"]

    def sig(self, i):
        """What a step is wired from and set to: arg keys, out keys, the action feeding each arg, literal args."""
        if not hasattr(self, "_sig"):
            self._sig = {}
        if i not in self._sig:
            self._sig[i] = self._make_sig(i)
        return self._sig[i]

    def _make_sig(self, i):
        s = self.nodes[i]["step"]
        args = s.get("args") if isinstance(s.get("args"), dict) else {}
        out = {("k", k) for k in args} | {("o", k) for k in (s.get("out") or {} if isinstance(s.get("out"), dict)
                                                               else {})}
        for _, k, nm, src in self.reads_of_step(i):
            if isinstance(src, tuple):
                out.add(("r", k, "given:" + nm if src[0] == "given" else self.act[src[0]]))
            else:
                out.add(("r", k, src))
        for k, v in args.items():
            if not F.reads_of(v):
                out.add(("l", k, json.dumps(v, sort_keys=True, ensure_ascii=False)[:40]))
        return out

    def reads_of_step(self, i):
        if not hasattr(self, "_by_step"):
            self._by_step = defaultdict(list)
            for r in self.reads:
                self._by_step[r[0]].append(r)
        return self._by_step.get(i, [])


def _jacc(a, b):
    return len(a & b) / len(a | b) if a or b else 1.0


def _lcs_align(ai, gi, A, G):
    """One-to-one LCS of answer steps ai and gold steps gi (same_action), ties broken by wiring similarity; then the
    leftovers matched by id, most similar first. Returns {gold i: answer i}."""
    n, m = len(ai), len(gi)
    if not n or not m:
        return {}
    sa = [A.sig(i) for i in ai]
    sg = [G.sig(j) for j in gi]
    gact = [G.act[j] for j in gi]
    ok = [[same_action(A.act[ai[x]], gact[y]) for y in range(m)] for x in range(n)]
    sim = [[(_jacc(sa[x], sg[y]) if ok[x][y] else 0.0) for y in range(m)] for x in range(n)]
    big = 1000.0
    t = [[0.0] * (m + 1) for _ in range(n + 1)]
    for x in range(n - 1, -1, -1):
        row, nxt = t[x], t[x + 1]
        for y in range(m - 1, -1, -1):
            best = max(nxt[y], row[y + 1])
            if ok[x][y]:
                best = max(best, nxt[y + 1] + big + sim[x][y])
            row[y] = best
    out, x, y = {}, 0, 0
    while x < n and y < m:
        if ok[x][y] and abs(t[x][y] - (t[x + 1][y + 1] + big + sim[x][y])) < 1e-9:
            out[gi[y]] = ai[x]
            x, y = x + 1, y + 1
        elif t[x + 1][y] >= t[x][y + 1]:
            x += 1
        else:
            y += 1
    used_a = set(out.values())
    left = sorted(((sim[x][y], -abs(x - y), x, y) for x in range(n) for y in range(m)
                   if ok[x][y] and ai[x] not in used_a and gi[y] not in out), reverse=True)
    for _, _, x, y in left:
        if ai[x] not in used_a and gi[y] not in out:
            out[gi[y]] = ai[x]
            used_a.add(ai[x])
    return out


def _edge_hits(g2a, A, gedges):
    n = 0
    for p, ok, c, k in gedges:
        ac = g2a.get(c)
        if ac is None:
            continue
        if p is None:
            n += (ac, k, ok) in A.given_reads
        elif g2a.get(p) is not None and (g2a[p], ok, ac, k) in A.edges:
            n += 1
    return n


def _objective(g2a, A, G, gedges, pairs, seq):
    """How well an alignment keeps the gold's graph: edges kept, containers kept, gold-ordered pairs in order,
    neighbouring gold steps in order."""
    struct = 0
    for gi, ai in g2a.items():
        gp, gb = G.parent(gi)
        ap, ab = A.parent(ai)
        struct += (gp is None and ap is None) or (gp is not None and g2a.get(gp) == ap and gb == ab)
    conc = sum(1 for i, j in pairs if i in g2a and j in g2a and g2a[i] < g2a[j])
    near = sum(1 for i, j in zip(seq, seq[1:]) if i in g2a and j in g2a and g2a[i] < g2a[j])
    sim = sum(_jacc(A.sig(ai), G.sig(gi)) for gi, ai in g2a.items())
    return (_edge_hits(g2a, A, gedges), struct, conc, round(sim, 6), near)


def refine(g2a, A, G, gedges, pairs, rounds=4):
    """Ties broken by edges preserved: swap the answer partners of two gold steps of the same action (or move one to
    an unmatched answer step of that action) while that keeps more of the gold's edges, containers and order. The
    number of aligned steps never changes."""
    seq = [i for i in G.seq if i in g2a]
    best = _objective(g2a, A, G, gedges, pairs, seq)
    groups = defaultdict(list)
    for gi in g2a:
        groups[G.act[gi]].append(gi)
    free = defaultdict(list)
    used = set(g2a.values())
    for ai in A.seq + A.skip:
        if ai not in used:
            free[A.act[ai]].append(ai)
    for _ in range(rounds):
        better = False
        for act, gs in groups.items():
            if len(gs) < 2 and not free.get(act):
                continue
            for x in range(len(gs)):
                for y in range(x + 1, len(gs)):
                    i, j = gs[x], gs[y]
                    if not (same_action(A.act[g2a[j]], G.act[i]) and same_action(A.act[g2a[i]], G.act[j])):
                        continue
                    g2a[i], g2a[j] = g2a[j], g2a[i]
                    got = _objective(g2a, A, G, gedges, pairs, seq)
                    if got > best:
                        best, better = got, True
                    else:
                        g2a[i], g2a[j] = g2a[j], g2a[i]
                for f_i, ai in enumerate(list(free.get(act, ()))):
                    i = gs[x]
                    old = g2a[i]
                    g2a[i] = ai
                    got = _objective(g2a, A, G, gedges, pairs, seq)
                    if got > best:
                        best, better = got, True
                        free[act][f_i] = old
                    else:
                        g2a[i] = old
        if not better:
            break
    return g2a


def align_graphs(A, G, gold_edges=None, dag=None):
    """{gold step i: answer step i}: LCS of the non-SKIP steps (then leftovers by id), SKIP steps on their own, ties
    broken by edges preserved (refine)."""
    if gold_edges is None:
        gold_edges = set(G.edges) | {(None, nm, c, k) for c, k, nm in G.given_reads}
    if dag is None:
        dag = sorted((i, j) for i, j in _gold_order(G, G.edges) if G.act[i] not in SKIP and G.act[j] not in SKIP)
    g2a = _lcs_align(A.seq, G.seq, A, G)
    g2a.update(_lcs_align(A.skip, G.skip, A, G))
    return refine(g2a, A, G, gold_edges, dag)


def align(answer_flow, gold_flow, given=()):
    """(gold -> answer alignment, answer Graph, gold Graph) of two flows."""
    A, G = Graph(answer_flow, set(given)), Graph(gold_flow, set(given))
    return align_graphs(A, G), A, G


def duplicate_actions(acts, gold_acts, min_run=DUP_MIN_RUN, cap=DUP_MAX_ACTIONS):
    """rl_setup.duplicate_actions (copied here, so rl_setup can import this module): answer actions inside a run of
    min_run+ actions written again later, counted when the answer has the run more often than the gold.
    Also returns the runs found as (start, length, earlier start), positions in acts."""
    a = list(acts)[:cap]
    n = len(a)
    covered, runs = set(), []

    def count(seq, seg):
        k, i, c = len(seg), 0, 0
        while i + k <= len(seq):
            if tuple(seq[i:i + k]) == seg:
                c += 1
                i += k
            else:
                i += 1
        return c
    for j in range(1, n):
        best, at = 0, None
        for i in range(j):
            if a[i] != a[j]:
                continue
            k = 0
            while j + k < n and i + k < j and a[i + k] == a[j + k]:
                k += 1
            if k > best:
                best, at = k, i
        if best >= min_run and not all(x in covered for x in range(j, j + best)):
            seg = tuple(a[j:j + best])
            if count(a, seg) > count(list(gold_acts), seg):
                covered.update(range(j, j + best))
                runs.append((j, best, at))
    return len(covered), runs


# ---------------------------------------------------------------------------------------------- the gold
def _given_names(gold):
    out = []
    for key in ("variables", "given", "known"):
        for v in gold.get(key) or []:
            nm = v.get("name") if isinstance(v, dict) else v if isinstance(v, str) else None
            if nm and nm not in out:
                out.append(nm)
    return out


class Gold:
    """A gold prepared once (the flow after repair.session_fix, as rl_setup.gold_of trains it; its graph, parts,
    glue edges, rendered answer tokens). reward() takes a Gold or a gold dict."""

    def __init__(self, gold, fix_sessions=True):
        self.raw = gold
        self.kind = gold.get("kind") or "flow"
        self.request = gold.get("request") or ""
        self.given = _given_names(gold)
        self.known = [v if isinstance(v, dict) else {"name": v} for v in (gold.get("variables") or [])
                      if isinstance(v, (dict, str))] + [{"name": n} for n in gold.get("given") or [] if isinstance(n, str)]
        flow = gold.get("flow")
        if isinstance(flow, str):
            try:
                flow = json.loads(flow)
            except ValueError:
                flow = None
        if not isinstance(flow, dict) and gold.get("actions"):
            flow = {"steps": [{"id": f"s{k + 1}", "action": a, "args": {}} for k, a in enumerate(gold["actions"])
                              if isinstance(a, str)]}
        self.flow = None
        self.graph = None
        if isinstance(flow, dict) and flow.get("steps"):
            flow = copy.deepcopy(flow)
            if fix_sessions:
                try:
                    import repair as RP
                    RP.session_fix(flow, _cat())
                except Exception:
                    pass
            self.flow = flow
            self.graph = Graph(flow, self.given)
        self.tokens = gold.get("tokens")
        if not self.tokens and self.flow is not None:
            self.tokens = F.approx_tokens(F.render_flow_answer(self.flow, _cat(), F.ANSWER_COMPACT))
        self.parts = self._parts(gold.get("parts")) if self.graph else None
        self.glue = self._glue(gold.get("glue_edges")) if self.graph else []
        self.glue_steps = []
        if self.graph is not None and (self.glue or gold.get("glue_steps")):
            ids = self._ids()
            inparts = {i for p in self.parts or () for i in p}
            self.glue_steps = sorted({ids[x] for x in gold.get("glue_steps") or () if x in ids} |
                                     ({i for i in self.graph.seq if i not in inparts} if self.parts else set()))
        g = self.graph
        if g is not None:
            # gold inputs: what the request supplies (read, made by nothing); dead outputs the gold itself allows
            self.inputs = set(g.inputs) | g.declared_inputs
            self.ok_dead = {(i, k) for i, k, _ in g.dead}
            self.ok_mismatch = set(g.mismatch)
            self.dag = sorted((i, j) for i, j in _gold_order(g, g.edges) if g.act[i] not in SKIP
                              and g.act[j] not in SKIP)
            self.needed_given = {nm for _, _, nm in g.given_reads}

    def _ids(self):
        return {n["step"].get("id"): n["i"] for n in self.graph.nodes if isinstance(n["step"].get("id"), str)}

    def _parts(self, parts):
        """Gold parts as lists of gold step positions (non-SKIP steps; a container goes with its first real
        step's part), or None when they cannot be placed."""
        G = self.graph
        if not isinstance(parts, list) or len(parts) < 1:
            return None
        ids = self._ids()
        try:
            if all(isinstance(p, int) for p in parts):
                if sum(parts) != len(G.seq):
                    return None
                out, k = [], 0
                for c in parts:
                    out.append(G.seq[k:k + c])
                    k += c
                return out
            if all(isinstance(p, dict) for p in parts):
                parts = [p.get("steps") or p.get("actions") or [] for p in parts]
            if not all(isinstance(p, list) for p in parts):
                return None
            flat = [x for p in parts for x in p]
            if flat and all(isinstance(x, str) and x in ids for x in flat):
                return [[ids[x] for x in p if G.act[ids[x]] not in SKIP] for p in parts]
            # action ids of each part, in order: walk the gold's real steps
            owner, k, pos = {}, 0, [0] * len(parts)
            for i in G.real:
                while k < len(parts) - 1 and pos[k] >= len(parts[k]):
                    k += 1
                if pos[k] < len(parts[k]) and same_action(G.act[i], parts[k][pos[k]]):
                    pos[k] += 1
                elif k + 1 < len(parts) and pos[k + 1] < len(parts[k + 1]) and parts[k + 1] and \
                        same_action(G.act[i], parts[k + 1][0]) and pos[k] >= len(parts[k]) - 1:
                    k += 1
                    pos[k] += 1
                owner[i] = k
            if sum(pos) < 0.8 * len(flat):
                return None
            out = [[] for _ in parts]
            for i in G.seq:
                if i in owner:
                    out[owner[i]].append(i)
                else:           # a container: the part of its first real step inside (else the next real step)
                    nxt = [j for j in G.real if j > i]
                    if nxt:
                        out[owner[nxt[0]]].append(i)
            return [sorted(p) for p in out]
        except (TypeError, KeyError, IndexError):
            return None

    def _glue(self, glue):
        """Glue edges as (producer i, out key or None, consumer i, arg key or None); an edge whose producer is not in
        this flow (an earlier job's step, as wire_flows' job rows give them) is the "reads given variable v" edge
        (None, v, consumer i, arg key)."""
        out = []
        ids = self._ids() if glue else {}

        def end(x, key_names):
            if isinstance(x, dict):
                return x.get("id"), x.get("key"), x.get("var")
            return x, next((e_.get(k) for k in key_names if e_.get(k)), None), None
        for e_ in glue or []:
            if isinstance(e_, dict):
                pid, ok, pvar = end(e_.get("from"), ("out", "from_key"))
                cid, k, _ = end(e_.get("to"), ("arg", "to_key"))
                var = e_.get("var") or pvar
            elif isinstance(e_, (list, tuple)) and len(e_) == 2:
                pid, cid, ok, k, var = e_[0], e_[1], None, None, None
            elif isinstance(e_, (list, tuple)) and len(e_) == 4:
                pid, ok, cid, k, var = e_[0], e_[1], e_[2], e_[3], None
            else:
                continue
            p, c = ids.get(pid), ids.get(cid)
            if c is None:
                continue
            if p is None:
                if var and var in self.given:
                    hit = [x for x in self.graph.given_reads if x[0] == c and x[2] == var and (k is None or x[1] == k)]
                    out += [(None, var, x[0], x[1]) for x in hit]
                continue
            hit = [x for x in self.graph.edges if x[0] == p and x[2] == c and (ok is None or x[1] == ok)
                   and (k is None or x[3] == k)]
            if not hit and ok is not None:
                # the name p makes is written again before c reads it (an accumulator): the edge c really reads
                made = {b_ for i, kk, b_ in self.graph.outs if i == p and kk == ok}
                hit = [(src[0], src[1], i, kk) for i, kk, nm, src in self.graph.reads
                       if i == c and (k is None or kk == k) and nm in made and isinstance(src, tuple)
                       and src[0] != "given"]
            if not hit and ok is not None:
                # the producer writes to a name it is given (a file path input) that the consumer reads too:
                # a shared-read edge (producer, ("read", its arg key), consumer, arg key)
                pr = {nm for i, kk, nm, _ in self.graph.reads if i == p and kk == ok}
                cr = {nm for i, kk, nm, _ in self.graph.reads if i == c and (k is None or kk == k)}
                if pr & cr:
                    hit = [(p, ("read", ok), c, k)]
            out += hit or [(p, ok, c, k)]
        return list(dict.fromkeys(out))


def prepare(gold):
    return gold if isinstance(gold, Gold) else Gold(gold)


# ---------------------------------------------------------------------------------------------- answers
def is_stop(text):
    """Whether the WHOLE answer is the stop answer (case, spacing and closing marks aside), exactly as the server's
    request_split.is_stop reads it: "All parts done. Plan: ..." is not a stop there, so it is none here either."""
    t = " ".join(str(text or "").split("<|assistant_end|>")[0].split()).lower().rstrip(".! ")
    return t == STOP_TEXT.lower().rstrip(".")


def read_answer(text, request=None, known=()):
    """(parsed answer, raw flow dict as written or None, expanded flow dict or None, expander edits)."""
    edits = []
    ans = F.parse_answer(text, expand=True, catalog=_cat(), request=request, known=known, edits=edits)
    raw = F.flow_object(ans.get("compact_text") or ans.get("flow_text")) if ans.get("flow_text") else None
    full = F.flow_object(ans.get("flow_text")) if ans.get("flow_text") else None
    return ans, raw, full, edits


def vars_ok(flow, given=()):
    """ooa_reward.score's vars_ok on a (expanded) flow: unique step ids, every out a declared name, every read
    declared (or given: the job's variables, which the expander does not declare again)."""
    if not isinstance(flow, dict):
        return False
    steps = list(R.walk(flow.get("steps")))
    declared = {v.get("name") for v in flow.get("variables", []) if isinstance(v, dict)} | set(given)
    ids = [s.get("id") for s in steps]
    if len(ids) != len(set(ids)):
        return False
    for s in steps:
        args, out = s.get("args") or {}, s.get("out") or {}
        if not isinstance(args, dict) or not isinstance(out, dict):
            return False
        if R.refs(args) - declared:
            return False
        if any(not isinstance(v, str) or v not in declared for v in out.values()):
            return False
    return True


def session_fixes(flow):
    """How many steps repair.session_fix would add to the flow."""
    if not isinstance(flow, dict):
        return 0
    try:
        import repair as RP
        return len(RP.session_fix(copy.deepcopy(flow), _cat()))
    except Exception:
        return 0


def repair_names(A, edits, legit):
    """Names read that nothing makes and that are not legit inputs: declared by the expander (edit log), declared by
    the answer itself, or not declared at all."""
    names = {e["name"] for e in edits or () if e.get("edit") == "declare" and e.get("why") == "read"}
    names |= set(A.inputs) | (A.declared_inputs - A.made)
    return {n for n in names if n not in legit and n not in A.made}


def plain_inputs(A):
    """Without a gold: input names read only into plain-value args (text, path, number), which the request supplies,
    unless the name shares a word with a name a step makes ($file_list where a step made $files: a broken wire)."""
    made_words = {w for nm in A.made for w in _name_words(nm)}
    return {nm for nm, rs in A.inputs.items()
            if all(not (A.act[i] == LOOP and k == "over") and in_type(A.act[i], k) not in ("List", "Table", "Dictionary")
                   for i, k in rs) and not (_name_words(nm) & made_words)}


def repair_count(text, given=(), legit=None, request=None):
    """r for one answer: names read that are neither given nor made, plus session_fix's added steps. legit: the names
    that count as supplied inputs (e.g. the gold's inputs); None: plain_inputs (no gold)."""
    known = [{"name": n} for n in given]
    ans, raw, full, edits = read_answer(text, request, known)
    if raw is None:
        return 0
    A = Graph(raw, set(given))
    ok = set(given) | (plain_inputs(A) if legit is None else set(legit))
    return len(repair_names(A, edits, ok)) + session_fixes(full)


def _legit_inputs(A, G, gold, g2a):
    """Answer input names that stand for what the request or the job's given variables supply: a gold input or given
    name, or a name whose every read sits where the aligned gold step also reads an input."""
    legit = set(gold.given) | (gold.inputs if G is not None else set())
    if G is None:
        return legit
    a2g = {v: k for k, v in g2a.items()}
    gold_in = {(i, k) for nm, rs in G.inputs.items() for i, k in rs} | {(i, k) for i, k, _ in G.given_reads}
    for nm, rs in A.inputs.items():
        if all(a2g.get(i) is not None and (a2g[i], k) in gold_in for i, k in rs):
            legit.add(nm)
    return legit


def _d_term(A, legit, ok_dead_a, ok_mis_a=frozenset()):
    reads = len(A.reads)
    good = sum(1 for _, _, nm, src in A.reads if isinstance(src, tuple) or (src == "input" and nm in legit))
    outs = len(A.outs)
    dead = [x for x in A.dead if (x[0], x[1]) not in ok_dead_a]
    used = outs - len(dead)
    edges = len(A.edges)
    mis = [x for x in A.mismatch if x not in ok_mis_a]
    d = (good / reads if reads else 1.0) * (used / outs if outs else 1.0) * \
        (1.0 - len(mis) / edges if edges else 1.0)
    return d, reads - good, dead, mis


def _gold_order(G, edges):
    """Pairs (i, j) of gold steps the gold orders: a data path, a container before its body, two steps of one
    session toolkit."""
    nxt = defaultdict(set)
    for p, _, c, _ in edges:
        if p is not None and c is not None and p != c:
            nxt[p].add(c)
    for n in G.nodes:
        if n["parent"] is not None:
            nxt[n["parent"]].add(n["i"])
    kits = defaultdict(list)
    for i in G.seq:
        kit = G.act[i].split("/")[0]
        if kit in _SESSION_KITS:
            kits[kit].append(i)
    for xs in kits.values():
        for a, b in zip(xs, xs[1:]):
            nxt[a].add(b)
    pairs = set()
    for s in list(nxt):
        stack, seen = list(nxt[s]), set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            pairs.add((s, x))
            stack.extend(nxt.get(x, ()))
    return pairs


def _words(G, idx, limit=3):
    acts = [G.act[i].split("/")[-1].replace("_", " ") for i in idx if not G.act[i].startswith("core/")][:limit]
    return ", ".join(acts) or "its steps"


def score_flow(gold, text, ended=True, tokens=0):
    """reward_v4 of a flow answer against a flow gold: the term breakdown (see the module doc)."""
    gold = prepare(gold)
    G = gold.graph
    out = {"kind": "flow", "total": 0.0, "label": "no_flow", "problems": [], "V": 0, "r": 0,
           **{k: 0.0 for k in W}, "ended": 1.0 if ended else 0.0}
    ans, raw, full, edits = read_answer(text, gold.request, gold.known)
    out["answer_kind"] = ans["kind"]
    if ans["kind"] != "flow" or raw is None or G is None:
        if is_stop(text):
            out["label"] = "early_stop"
            out["problems"] = ["stopped while work is left"]
        elif ans["kind"] == "question":
            out["problems"] = ["asked a question on a request that can be built"]
        else:
            out["problems"] = ["no flow in the answer"]
        return out
    A = Graph(raw, set(gold.given))
    gold_edges = set(G.edges) | {(None, nm, c, k) for c, k, nm in G.given_reads}
    dag = gold.dag
    g2a = align_graphs(A, G, gold_edges, dag)
    a2g = {v: k for k, v in g2a.items()}
    seq_g = [i for i in G.seq if i in g2a]
    m = len(seq_g)
    na, ng = len(A.seq), len(G.seq)
    P = m / na if na else 0.0
    Rc = m / ng if ng else 0.0
    f1 = 2 * P * Rc / (P + Rc) if P + Rc else 0.0
    # edges
    glue = list(gold.glue)            # the join edges count again on their own: assembly is the bottleneck
    a_edges = A.edges
    a_given = A.given_reads

    def reproduced(e):
        p, ok, c, k = e
        if c not in g2a:
            return False
        if p is None:
            return (g2a[c], k, ok) in a_given
        if p not in g2a:
            return False
        if isinstance(ok, tuple):          # a shared-read glue edge: both aligned steps read one name
            pr = {nm for i, kk, nm, _ in A.reads_of_step(g2a[p]) if kk == ok[1]}
            return bool(pr & {nm for i, kk, nm, _ in A.reads_of_step(g2a[c]) if k is None or kk == k})
        if ok is None or k is None:
            return any(x[0] == g2a[p] and x[2] == g2a[c] for x in a_edges)
        return (g2a[p], ok, g2a[c], k) in a_edges
    all_edges = list(gold_edges) + glue
    hit = {e for e in all_edges if reproduced(e)}
    wire = sum(1 for e in all_edges if e in hit) / len(all_edges) if all_edges else Rc
    # D, V
    legit = _legit_inputs(A, G, gold, g2a)
    ok_dead_a = {(g2a[i], k) for i, k in gold.ok_dead if i in g2a}
    ok_mis_a = {(g2a[p], ok, g2a[c], k) for p, ok, c, k in gold.ok_mismatch if p in g2a and c in g2a}
    d, bad_reads, dead, mis = _d_term(A, legit, ok_dead_a, ok_mis_a)
    needed = gold.needed_given
    read_given = {nm for _, _, nm in A.given_reads}
    vok = vars_ok(full, gold.given)
    V = int(vok and bad_reads == 0 and not dead and needed <= read_given)
    # struct
    good_struct = 0
    for gi in seq_g:
        gp, gb = G.parent(gi)
        ap, ab = A.parent(g2a[gi])
        if (gp is None and ap is None) or (gp is not None and g2a.get(gp) == ap and gb == ab):
            good_struct += 1
    struct = good_struct / m if m else 0.0
    # order
    pairs = [(i, j) for i, j in dag if i in g2a and j in g2a]
    conc = sum(1 for i, j in pairs if g2a[i] < g2a[j])
    order = conc / len(pairs) if pairs else (1.0 if m else 0.0)
    # J
    jparts = []
    if gold.parts and len(gold.parts) > 1 or glue or (gold.parts and gold.glue):
        for k, part in enumerate(gold.parts or [list(G.seq)]):
            if not part:
                continue
            sr = sum(1 for i in part if i in g2a) / len(part)
            pe = [e for e in gold_edges if e[2] in part]
            er = sum(1 for e in pe if e in hit) / len(pe) if pe else sr
            jparts.append(((sr + er) / 2, k, sr))
        if gold.glue:
            # the glue part: its edges, and its own steps when the gold has any (in no job part)
            er = sum(1 for e in gold.glue if e in hit) / len(gold.glue)
            steps = gold.glue_steps
            sr = sum(1 for i in steps if i in g2a) / len(steps) if steps else er
            jparts.append(((sr + er) / 2, "glue", sr))
    J = min(x[0] for x in jparts) if jparts else f1
    exact = 1.0 if (m == na == ng and ng and wire >= 1.0 - 1e-9 and struct >= 1.0 - 1e-9
                    and order >= 1.0 - 1e-9) else 0.0
    terms = {"f1": f1, "wire": wire, "d": d, "struct": struct, "order": order, "j": J, "exact": exact,
             "ended": 1.0 if ended else 0.0}
    base = sum(W[k] * terms[k] for k in W)
    if not V:
        base = min(base, V_CAP)
    # penalties
    a_real = [A.act[i] for i in A.real]
    g_real = [G.act[i] for i in G.real]
    ga = len(g_real) or ng or 1
    over = OVERRUN_W * min(1.0, max(0.0, (len(a_real) / ga - OVERRUN_FROM) / OVERRUN_SPAN))
    dup_n, runs = duplicate_actions(a_real, g_real)
    if runs:      # a run counts only for the steps the gold has fewer of (unaligned): not a valid reorder
        inrun = {x for j, n, at in runs for x in list(range(j, j + n)) + list(range(at, at + n))}
        dup_n = sum(1 for x in inrun if x < len(A.real) and A.real[x] not in a2g)
        runs = runs if dup_n else []
    dup = DUP_W * min(1.0, dup_n / max(DUP_MIN_RUN, DUP_FULL_SHARE * len(g_real))) if dup_n else 0.0
    loop = LOOP_W * min(1.0, abs(A.loops - G.loops))
    rnames = repair_names(A, edits, legit)
    r = len(rnames) + session_fixes(full)
    rep = REPAIR_W * min(1.0, r / max(1, ng))
    length = LENGTH_W if tokens and gold.tokens and tokens > LENGTH_X * gold.tokens + LENGTH_PLUS else 0.0
    pens = {"overrun": over, "dup": dup, "loop": loop, "repair": rep, "length": length}
    total = max(0.0, min(1.0, base - sum(pens.values())))
    out.update({k: round(v, 4) for k, v in terms.items()})
    out.update({"pen_" + k: round(v, 4) for k, v in pens.items()})
    # diagnostics (plan D, reported only): the join edges reproduced, gold real steps of the flow's second half missed
    half = G.real[len(G.real) // 2:]
    out.update(glue_recall=round(sum(1 for e in glue if e in hit) / len(glue), 4) if glue else None,
               second_half_missing=sum(1 for i in half if i not in g2a))
    out.update(total=round(total, 4), base=round(base, 4), V=V, r=r, vars_ok=bool(vok), aligned=m,
               actions=len(a_real), gold_actions=len(g_real), loops=A.loops, gold_loops=G.loops, duplicates=dup_n,
               edges=len(all_edges), edges_hit=len(hit), valid=bool(V), solved=bool(V and exact == 1.0))
    # what went wrong, in plain words, and the main failure
    probs, labels = [], []
    pos = {i: k + 1 for k, i in enumerate(A.real)}
    if runs:
        j, n, at = runs[0]
        probs.append(f"steps {j + 1}-{j + n} repeat steps {at + 1}-{at + n}")
        labels.append("dup_block")
    for score_, k, sr in sorted(jparts, key=lambda x: x[0]):
        if k != "glue" and sr < 0.5:
            probs.append(f"job {k + 1} ({_words(G, gold.parts[k])}) is missing")
            labels.append("drop_job")
    miss = [G.act[i] for i in G.real if i not in g2a]
    if miss:
        probs.append("missing: " + ", ".join(miss[:4]))
        labels.append("missing_steps")
    lost = [e for e in all_edges if e not in hit and e[2] in g2a and (e[0] is None or e[0] in g2a)]
    if lost:
        p, ok, c, k = lost[0]
        if p is None:
            probs.append(f"{G.act[c]} never reads ${ok}")
        else:
            nm = next((x for i, kk, x, _ in G.reads if i == c and kk == k), "it")
            probs.append(f"{G.act[c]} never reads ${nm} (made by {G.act[p]})")
        labels.append("unwired")
    if bad_reads:
        bad = [nm for _, _, nm, src in A.reads if not isinstance(src, tuple) and not (src == "input" and nm in legit)]
        probs.append("reads " + ", ".join("$" + x for x in list(dict.fromkeys(bad))[:3]) + " before anything makes it")
        labels.append("read_before_write")
    if dead:
        probs.append(", ".join("$" + b for _, _, b in dead[:3]) + " made but never used")
        labels.append("dead_output")
    if mis:
        p, ok, c, k = mis[0]
        probs.append(f"{A.act[c]}.{k} gets a {out_type(A.act[p], ok)} from {A.act[p]}")
        labels.append("type_mismatch")
    for gi in seq_g:
        gp, gb = G.parent(gi)
        ap, ab = A.parent(g2a[gi])
        if not ((gp is None and ap is None) or (gp is not None and g2a.get(gp) == ap and gb == ab)):
            if gp is not None and ap is None:
                probs.append(f"{G.act[gi]} sits outside the {G.act[gp].split('/')[-1]}")
            elif gp is None:
                probs.append(f"{G.act[gi]} sits inside a {A.act[ap].split('/')[-1]}")
            else:
                probs.append(f"{G.act[gi]} sits in the wrong block")
            labels.append("nesting")
            break
    extra = [A.act[i] for i in A.real if i not in a2g]
    if extra and not runs:
        probs.append("not asked for: " + ", ".join(extra[:4]))
        labels.append("extra_steps")
    if A.loops != G.loops:
        probs.append(f"{A.loops} loops where {G.loops} are needed")
        labels.append("loop_count")
    if pairs and conc < len(pairs):
        i, j = next((i, j) for i, j in pairs if g2a[i] > g2a[j])
        probs.append(f"{G.act[j]} comes before {G.act[i]}")
        labels.append("order")
    if r:
        probs.append(f"{r} repair(s): " + ", ".join("$" + x for x in sorted(rnames)[:3]))
        labels.append("repair")
    if over:
        labels.append("overrun")
    if length:
        labels.append("length")
    if not ended:
        probs.append("the answer did not end")
        labels.append("not_ended")
    if not vok and "read_before_write" not in labels:
        labels.append("repair")
    out["problems"] = list(dict.fromkeys(probs))
    out["label"] = labels[0] if labels else "ok"
    out["positions"] = {"answer_real": [pos[i] for i in A.real]}
    return out


# ---------------------------------------------------------------------------------------------- other prompt kinds
def question_slots(question):
    q = re.sub(r"\([^)]*\)", " ", str(question or ""))
    return [s for rx, s in F._QUESTION_SLOTS if rx.search(q)]


def score_question(gold, text, ended=True):
    raw = gold.raw if isinstance(gold, Gold) else gold
    ans = F.parse_answer(text)
    out = {"kind": "question", "answer_kind": ans["kind"], "total": 0.0, "ended": 1.0 if ended else 0.0}
    if ans["kind"] != "question" or not (ans.get("question") or "").strip():
        out.update(label="flow_on_clarify", problems=["built a flow where a detail only the user knows is missing"])
        return out
    q = ans["question"]
    known = {s for _, s in F._QUESTION_SLOTS}
    want = [s for s in F.missing_slots({"missing": raw.get("missing"), "request": raw.get("request"),
                                         "question": raw.get("question")}) if s in known]
    want = want or question_slots(raw.get("question"))
    got = question_slots(q)
    if want:
        hit = bool(set(want) & set(got))
    elif raw.get("question"):          # a slot the words do not name (a safety confirmation): the gold's own words
        hit = _tok_f1(q, raw["question"]) >= 0.4
    else:
        hit = bool(got)
    t = CLARIFY_HIT if hit else CLARIFY_MISS
    long_ = len(q) > QUESTION_MAX_CHARS
    t -= CLARIFY_LONG if long_ else 0.0
    out.update(total=round(max(0.0, min(1.0, t)), 4), slot_hit=hit, slots=got,
               label="long_question" if long_ else "ok" if hit else "generic_question",
               problems=([] if hit else ["the question does not name the missing " + (", ".join(want) or "detail")])
               + (["the question is over 300 characters"] if long_ else []),
               solved=hit and not long_)
    return out


def _tok_f1(a, b):
    wa, wb = Counter(F._content_words(a)), Counter(F._content_words(b))
    common = sum((wa & wb).values())
    if not common:
        return 0.0
    p, r = common / sum(wa.values()), common / sum(wb.values())
    return 2 * p * r / (p + r)


def score_split(gold, text, ended=True):
    raw = gold.raw if isinstance(gold, Gold) else gold
    req = raw.get("request") or ""
    gjobs = [j for j in raw.get("jobs") or [] if str(j).strip()] or [req]
    pjobs = F.parse_jobs(text)
    out = {"kind": "split", "total": 0.0, "ended": 1.0 if ended else 0.0}
    if pjobs is None:
        out.update(label="split_unreadable", problems=["the split answer cannot be read"])
        return out
    pjobs = pjobs or [req]
    count = 1.0 if len(pjobs) == len(gjobs) else 0.0
    best = [max(_tok_f1(p, g) for p in pjobs) for g in gjobs]
    f1 = sum(best) / len(best)
    have = set(F._content_words(req))
    uncovered = any(b < 0.5 for b in best)
    invented = any((lambda w: not w or sum(1 for x in w if x in have) / len(w) < 0.5)(F._content_words(p))
                   for p in pjobs)
    t = SPLIT_COUNT_W * count + SPLIT_F1_W * f1 - (SPLIT_UNCOVERED if uncovered else 0) - \
        (SPLIT_INVENTED if invented else 0)
    label = "split_invented" if invented else "split_uncovered" if uncovered else "split_count" if not count else "ok"
    out.update(total=round(max(0.0, min(1.0, t)), 4), count=count, token_f1=round(f1, 4), uncovered=uncovered,
               invented=invented, label=label, solved=label == "ok" and f1 > 0.999,
               problems=[x for x, c in (("a job was invented", invented), ("a job is not covered", uncovered),
                                        (f"{len(pjobs)} jobs where {len(gjobs)} are needed", not count)) if c])
    return out


def score_state(gold, text, ended=True, tokens=0):
    gold = prepare(gold)
    raw = gold.raw
    stop_gold = bool(raw.get("stop")) or is_stop(raw.get("answer")) or gold.flow is None
    if is_stop(text):
        ok = stop_gold
        return {"kind": "state", "total": 1.0 if ok else 0.0, "label": "ok" if ok else "early_stop", "solved": ok,
                "problems": [] if ok else ["stopped while work is left"], "ended": 1.0 if ended else 0.0}
    if stop_gold:
        return {"kind": "state", "total": 0.0, "label": "extra_block", "solved": False,
                "problems": ["wrote another block after every part was done"], "ended": 1.0 if ended else 0.0}
    out = score_flow(gold, text, ended, tokens)
    out["kind"] = "state"
    return out


def reward(gold, text, ended=True, tokens=0):
    """reward_v4 of one sampled answer (see the module doc): a dict with "total" (0..1), the terms, the penalties,
    "label" (the main failure, LABELS) and "problems" (plain words)."""
    kind = (gold.kind if isinstance(gold, Gold) else gold.get("kind")) or "flow"
    if kind in ("question", "clarify"):
        return score_question(gold, text, ended)
    if kind == "split":
        return score_split(gold, text, ended)
    if kind in ("continue", "state", "stop"):
        return score_state(gold, text, ended, tokens)
    if F.parse_answer(text)["kind"] == "question":
        return {"kind": "flow", "answer_kind": "question", "total": 0.0, "label": "no_flow",
                "problems": ["asked a question on a request that can be built"], "ended": 1.0 if ended else 0.0}
    return score_flow(gold, text, ended, tokens)


breakdown = reward


def failure_label(gold, text, ended=True, tokens=0):
    """(label, problems) of one answer: the main failure (LABELS; "ok" when none) and the plain-word list."""
    r = reward(gold, text, ended, tokens)
    return r.get("label", "ok"), r.get("problems", [])


# ---------------------------------------------------------------------------------------------- no gold
def _index():
    global _INDEX
    if _INDEX is None:
        import retrieval
        _INDEX = retrieval.ActionIndex(list(_cat().values()))
    return _INDEX


_LITERAL = re.compile(r"https?://\S+|[\w.+-]+@[\w-]+\.[\w.]*\w|[A-Za-z]:[\\/][^\s,;]*[^\s,;.]|"
                      r"(?:[\w.$-]+[\\/])+[\w.$-]*\w|[\w-]+\.(?:csv|xlsx|xls|docx|pdf|txt|json|xml|zip|png|jpe?g|html?|log)\b",
                      re.I)


def request_clauses(request):
    """The clauses of a request: serving's request_split jobs, each cut by ooa_format.request_clauses into the
    clauses that name something to do."""
    sd = os.path.join(os.path.dirname(HERE), "serving")
    if sd not in sys.path:
        sys.path.insert(0, sd)
    import request_split as RS
    out = []
    for job in RS.split_request(request) or [request]:
        # paths, addresses, links and file names stay whole (request_clauses cuts at ':' and '.')
        kept = []

        def keep(m):
            kept.append(m.group(0))
            return f" lit{len(kept) - 1} "
        masked = _LITERAL.sub(keep, job)
        cl = [c for c in F.request_clauses(masked) if F.clause_has_action(c)]
        cl = cl or ([masked] if F.clause_has_action(masked) else [])
        out += [" ".join(re.sub(r"\blit(\d+)\b", lambda m: kept[int(m.group(1))], c).split()) for c in cl]
    return out


def _name_words(name):
    """The words of a variable name, plural s cut: 'file_list' -> {'file', 'list'}."""
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.split(r"_|(?<=[a-z])(?=[A-Z])", str(name))
            if len(w) > 1}


def _match(cands):
    """Maximum one-to-one matching; cands: list (per clause) of step positions. Returns the matched count."""
    owner = {}

    def go(c, seen):
        for s in cands[c]:
            if s in seen:
                continue
            seen.add(s)
            if s not in owner or go(owner[s], seen):
                owner[s] = c
                return True
        return False
    return sum(1 for c in range(len(cands)) if go(c, set()))


def reward_ng(request, text, known=(), ended=True, index=None):
    """R_ng for ranking answers to one request that has no gold (never mixed into advantages with gold rewards)."""
    known_names = [v.get("name") if isinstance(v, dict) else v for v in known or ()]
    known_list = [v if isinstance(v, dict) else {"name": v} for v in known or ()]
    ans, raw, full, edits = read_answer(text, request, known_list)
    out = {"kind": "flow", "total": 0.0, "d": 0.0, "coverage": 0.0, "V": 0, "ended": 1.0 if ended else 0.0}
    if ans["kind"] != "flow" or raw is None:
        return out
    A = Graph(raw, set(known_names))
    legit = set(known_names) | plain_inputs(A)
    d, bad, dead, _ = _d_term(A, legit, set())
    V = int(vars_ok(full, known_names) and not bad and not dead)
    clauses = request_clauses(request)
    dead_steps = {i for i, _, _ in dead}
    live = [i for i in A.real if i not in dead_steps]
    idx = index or _index()
    cands = []
    for c in clauses:
        top = {e["id"] for e in idx.search(c, NG_TOP_K)}
        cands.append([i for i in live if A.act[i] in top])
    cov = _match(cands) / len(clauses) if clauses else 1.0
    a_real = [A.act[i] for i in A.real]
    dup_n, _ = duplicate_actions(a_real, [])
    dup = DUP_W * min(1.0, dup_n / max(DUP_MIN_RUN, DUP_FULL_SHARE * len(a_real))) if dup_n else 0.0
    r = len(repair_names(A, edits, legit)) + session_fixes(full)
    rep = REPAIR_W * min(1.0, r / max(1, len(A.seq)))
    total = NG_W["d"] * d + NG_W["coverage"] * cov + NG_W["v"] * V + NG_W["ended"] * (1.0 if ended else 0.0) \
        - dup - rep
    out.update(total=round(max(0.0, min(1.0, total)), 4), d=round(d, 4), coverage=round(cov, 4), V=V, r=r,
               duplicates=dup_n, clauses=len(clauses))
    return out
