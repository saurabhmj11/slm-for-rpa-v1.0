"""Composed processes (no AI model): two or three checked generator flows from DIFFERENT families joined into one
long process, request and flow together, so training holds many more process shapes than the generator's own
~3,300 (the 2c2 results: the model fits those shapes and fails new combinations of known steps; see
notes/stage5_rpa_models_study.md).

    request : "<A>. Then <b>"            (b: B's request without its own "can you build a bot that ..." opening)
    flow    : A's steps, then B's steps  (B's variables renamed where they clash; an input both share by name, type and
                                          meaning is shared; step ids made unique)

Every composed flow passes the platform checker (ooa_reward.problems) and flow_refine leaves it unchanged. Pairs that
both open the same session (two email/connect ...) are skipped.

Held-out family PAIRS (tier(): 6% test, 6% validation, by a hash of the two family names) are never composed for
training: eval/compose_requests.jsonl is made only from test pairs, so its score measures composing parts the model
has never seen together; validation pairs pick the best training chunk without touching the test.

    python training/compose_flows.py RECORDS.jsonl OUT.jsonl --n 60000 [--seed 7] [--per-seq 40]
    python training/compose_flows.py RECORDS.jsonl eval/compose_requests.jsonl --split test --n 150 --seed 2026
    python training/compose_flows.py RECORDS.jsonl val_compose_records.jsonl --split val --n 300

Last-part emphasis (round 2e, --long-last SHARE): with probability SHARE the part with the most real actions is moved
to the end of the process (2 or 3 parts; the others keep their order), because 2d's model missed more actions in the
second half of long requests. Such runs also write "parts" (real actions per part, in order) on each record; with
SHARE 0 (the default) the output is exactly what it was before, byte for byte.

Gold parts (round 3): every composed record also carries "gold": {"parts": [[real actions of part 1], [part 2], ...]}
(gold_parts(): each part's actions in the order it was joined, core/* left out, so the lists add up to the record's
eval "must"). RL's join term (rl_setup.reward: the lowest recall over the parts) reads it. It is the last key of the
record and adds no random draw: with it removed the output is byte for byte what it was before. Eval rows (--split
test, --as-eval) stay as they were unless --eval-gold is given.
"""
import argparse, copy, hashlib, json, os, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ooa_reward as R          # noqa: E402
import flow_refine              # noqa: E402

TEST_SHARE = 0.06               # family pairs held out for the benchmark (eval/compose_requests.jsonl)
VAL_SHARE = 0.06                # other pairs held out for validation (picking the best training chunk)
MAX_JSON = 9000                 # characters of flow JSON (the answer must fit the model's window with its prompt)
MAX_REQUEST = 650               # characters of the composed request (set 3's long processes are 150-350)
MAX_PART = 320                  # a part's own request; longer ones are not composed
SKIP = {"core/log", "core/set", "core/comment", "core/delay"}
JOIN = [". Then ", ". After that, ", ". Once that is done, ", ". Next, ", ". When it's finished, ", ". Also, "]
JOIN3 = [". Finally, ", ". At the end, ", ". Last, "]
OPENING = re.compile(
    r"^(?:(?:hey|hi|hello|ok|okay|quick one|so|please|pls|team)\b[,:!.\-]*\s*)*"
    r"(?:(?:can|could|would|will) you\s+(?:please\s+)?)?"
    r"(?:(?:i|we)\s+(?:would like|'d like|need|want|have to)\s+(?:to\s+)?)?"
    r"(?:(?:build|create|make|set up|write|automate)\s+(?:me\s+|us\s+)?(?:an?\s+|the\s+)?"
    r"(?:automation|bot|flow|task|taskbot|process|job|workflow|script)\s*(?:that|to|which|for)?\s*)?"
    r"(?:(?:an?\s+)?(?:automation|bot|flow|taskbot|workflow)\s+(?:that|to|which)\s+)?", re.I)


def family(rec):
    s = str(rec.get("source") or "")
    return s.split(":", 1)[1] if ":" in s else s


def actions(flow):
    return [s.get("action") for s in flow_refine._walk(flow.get("steps")) if isinstance(s.get("action"), str)]


def must_of(flow):
    return [a for a in actions(flow) if a not in SKIP]


def pair_key(fa, fb):
    return "|".join(sorted((fa, fb)))


def tier(fa, fb):
    """"test" / "val" / None for a family pair, by hash: the same pairs on every machine, whatever the data."""
    h = int(hashlib.sha1(pair_key(fa, fb).encode()).hexdigest()[:8], 16) % 10000
    return "test" if h < TEST_SHARE * 10000 else "val" if h < (TEST_SHARE + VAL_SHARE) * 10000 else None


def tail_request(text):
    """B's request as the next sentence: its own opening ("hey, can you build a bot that ...") dropped."""
    t = OPENING.sub("", text.strip(), count=1).strip()
    if len(t) < 12:                    # the opening was the request: keep it whole
        t = text.strip()
    if t[:1].isupper() and not re.match(r"^[A-Z]{2,}|^[A-Z][a-z]*[A-Z]", t):   # keep SAP, PDF, OneDrive ...
        t = t[0].lower() + t[1:]
    return t.rstrip(" .")


BARE_NAME_KEYS = ("as", "variable", "message_to", "index")     # args that name a variable without "$"


def _rename(obj, old, new):
    """Variable old -> new everywhere: "$old" / "${old}" / "$old.field" in any text, and the bare names in "out"
    values and in the args that name a variable (loop "as", set "variable", catch "message_to", loop "index")."""
    pat = re.compile(r"(\$\{?)" + re.escape(old) + r"(?![A-Za-z0-9_])")
    obj = json.loads(pat.sub(lambda m: m.group(1) + new, json.dumps(obj, ensure_ascii=False)))

    def bare(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "out" and isinstance(v, dict):
                    for ok, ov in v.items():
                        if ov == old:
                            v[ok] = new
                elif k in BARE_NAME_KEYS and v == old:
                    o[k] = new
                else:
                    bare(v)
        elif isinstance(o, list):
            for x in o:
                bare(x)
    bare(obj.get("steps"))
    return obj


def _sessions(flow):
    return {a for a in actions(flow) if a.endswith("/connect")}


def join_flows(flows):
    """One flow from several: variables merged (same-name inputs of the same type shared, other clashes renamed),
    step ids made unique. None when two open the same session."""
    seen_sessions = set()
    for f in flows:
        s = _sessions(f)
        if s & seen_sessions:
            return None
        seen_sessions |= s
    out = copy.deepcopy(flows[0])
    names = {v["name"]: v for v in out.get("variables", []) if isinstance(v, dict)}
    ids = {s.get("id") for s in flow_refine._walk(out["steps"])}
    for k, f in enumerate(flows[1:], start=2):
        f = copy.deepcopy(f)
        for v in list(f.get("variables", [])):
            if not isinstance(v, dict) or v.get("name") not in names:
                continue
            mine = names[v["name"]]
            same = (v.get("description") or "").strip().lower() == (mine.get("description") or "").strip().lower()
            if v.get("direction") == "input" and mine.get("direction") == "input" and v.get("type") == mine.get("type") \
                    and same:
                f["variables"].remove(v)            # the same input (a folder, a recipient ...): asked once
                continue
            new = v["name"] + f"_{k}"
            while new in names:
                new += "_"
            f = _rename(f, v["name"], new)
            for w in f["variables"]:
                if w.get("name") == v["name"]:
                    w["name"] = new
        for s in flow_refine._walk(f["steps"]):
            sid = s.get("id")
            if sid in ids or sid is None:
                base, n = f"p{k}_{sid or 's'}", 2
                s["id"] = base
                while s["id"] in ids:
                    s["id"], n = f"{base}_{n}", n + 1
            ids.add(s["id"])
        for v in f.get("variables", []):
            names[v["name"]] = v
        out.setdefault("variables", []).extend(f.get("variables", []))
        out["steps"].extend(f["steps"])
    out["name"] = " and then ".join(str(f.get("name") or "") for f in flows)[:200]
    out["description"] = out["name"]
    out["id"] = re.sub(r"[^a-z0-9_]+", "_", out["name"].lower())[:64].strip("_") or "composed_process"   # schema: 1-64
    return out


class _NoBuilder:
    auto = ()
    ext = {}


_STRICT = {}


def _strict(cat):
    """gen_dataflow.StrictCheck (reads declared or made earlier, no dead outputs, loops over made lists ...)."""
    if id(cat) not in _STRICT:
        import gen_dataflow
        _STRICT[id(cat)] = gen_dataflow.StrictCheck(cat)
    return _STRICT[id(cat)]


def gold_parts(recs):
    """The real actions of each part, in the order the parts were joined (core/* left out, as eval rows' "must")."""
    return [[a for a in must_of(r["flow"]) if not a.startswith("core/")] for r in recs]


def part_len(rec):
    """A part's size for last-part emphasis: its real actions (log / set / comment / delay not counted)."""
    return len(must_of(rec["flow"]))


def longest_last(recs):
    """The parts with the longest one moved to the end, the others in their order (unchanged when it is already
    last, or when the longest is a tie that includes the last part)."""
    lens = [part_len(r) for r in recs]
    if lens[-1] == max(lens):
        return list(recs)
    i = lens.index(max(lens))
    return recs[:i] + recs[i + 1:] + [recs[i]]


def compose(recs, rng, cat):
    flow = join_flows([r["flow"] for r in recs])
    if flow is None:
        return None
    text = json.dumps(flow, ensure_ascii=False)
    if len(text) > MAX_JSON or R.problems(text):
        return None
    if flow_refine.refine(copy.deepcopy(flow), cat):
        return None
    req = recs[0]["request"].strip().rstrip(" .")
    for k, r in enumerate(recs[1:], start=1):
        glue = rng.choice(JOIN3 if k == len(recs) - 1 and len(recs) > 2 else JOIN)
        tail = tail_request(r["request"])
        req += glue + (tail[0].upper() + tail[1:] if glue.endswith(". ") else tail)
    if len(req) + 1 > MAX_REQUEST:
        return None
    if _strict(cat).problems(req + ".", flow, _NoBuilder()):      # the generator's own data-flow rules, on the join
        return None
    return {"kind": "flow", "request": req + ".", "flow": flow,
            "source": "compose:" + "+".join(family(r) for r in recs)}


def skip_key(row):
    """(families, real actions in order) of a composed record or of an eval row (prompt, must, source)."""
    acts = row.get("must") if isinstance(row.get("must"), list) else must_of(row.get("flow") or {})
    return (str(row.get("source") or ""), tuple(a for a in acts if isinstance(a, str) and not a.startswith("core/")))


def load_cat(path):
    cat = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            cat[e["id"]] = e
    return cat


CANDIDATES = 8                  # guided mode: candidate next families scored per draw
GUIDED_SHARE = 0.6              # share of processes drawn by the guide; the rest stay uniform (variety, no collapse)
TARGET_GAIN = 3.0               # how much a target weight raises a family's chance (weight 1 + gain x targets)
GRAPH_GAIN = 0.25               # a plausible new graph join counts this x p (the failure targets lead)


class Guide:
    """Round 2e: which families to compose, from the data engine's targets (data_engine.py) and the action graph.

    GUIDED_SHARE of the processes are guided, the rest drawn uniformly as before (the data must not collapse onto the
    targets). A guided family's weight is 1 + TARGET_GAIN x (its own target weight + the target weights of the
    actions its flows use): failed actions are drawn more often. The next family is the best of CANDIDATES weighted
    draws, scored by the joins it makes: for each (last real action of the flow so far, first real action of the next
    part) a failed pair from the targets counts its weight, and a graph edge counts GRAPH_GAIN x p when the pair is
    rare in the records (plausible, not yet seen together). No join score: the first candidate (the weighted draw).
    Without targets or graph every weight is 1 and the draw is the plain uniform one."""

    def __init__(self, by_fam, targets=None, graph=None):
        t = targets or {}
        self.t_act, self.t_pair, self.t_fam = t.get("actions", {}), t.get("pairs", {}), t.get("families", {})
        self.edges = {(a, b): p for a, nb in ((graph or {}).get("edges") or {}).items() for b, p, _n in nb}
        self.fams = sorted(by_fam)
        self.acts = {f: set(a for r in rs for a in must_of(r["flow"])) for f, rs in by_fam.items()}
        real = (lambda fl: [a for a in must_of(fl) if not a.startswith("core/")])   # as the probe's must lists
        self.firsts = {f: Counter((real(r["flow"]) or [None])[0] for r in rs) for f, rs in by_fam.items()}
        self.lasts = {f: Counter((real(r["flow"]) or [None])[-1] for r in rs) for f, rs in by_fam.items()}
        seen = Counter()
        for rs in by_fam.values():
            for r in rs:
                m = must_of(r["flow"])
                seen.update(zip(m, m[1:]))
        self.seen = seen
        self.w = [1.0 + TARGET_GAIN * (float(self.t_fam.get(f, 0)) + sum(float(self.t_act.get(a, 0))
                                                                          for a in self.acts[f]))
                  for f in self.fams]
        self.active = bool(self.t_act or self.t_pair or self.t_fam or self.edges)

    def draw(self, rng, k=1, exclude=()):
        out = []
        while len(out) < k:
            f = rng.choices(self.fams, weights=self.w)[0]
            if f not in out and f not in exclude:
                out.append(f)
        return out

    def join_score(self, prev_fam, nxt_fam):
        s = 0.0
        for a, ca in self.lasts.get(prev_fam, {}).most_common(3):
            for b, cb in self.firsts.get(nxt_fam, {}).most_common(3):
                if a is None or b is None:
                    continue
                s += float(self.t_pair.get(f"{a}|{b}", 0))
                p = self.edges.get((a, b))
                if p and self.seen[(a, b)] < 3:
                    s += GRAPH_GAIN * p
        return s

    def families(self, rng, k):
        if not self.active or rng.random() >= GUIDED_SHARE:
            return rng.sample(self.fams, k)
        fs = self.draw(rng)
        while len(fs) < k:
            cands = self.draw(rng, min(CANDIDATES, len(self.fams) - len(fs)), exclude=fs)
            fs.append(max(cands, key=lambda c: (self.join_score(fs[-1], c), -cands.index(c))))
        return fs


def run(records, n, seed, split, per_seq, cat, log=print, targets=None, graph=None, three_share=0.3, long_last=0.0):
    """split: "train" (pairs held out for neither), "val" or "test" (every pair of the process in that tier).
    targets / graph: round 2e's guided draw (Guide); three_share: share of three-part processes (train only).
    long_last: share of processes whose longest part is moved last (0: no extra random draw, the output as before);
    when above 0 every record carries "parts" (real actions per part, in order). Every record carries
    "gold": {"parts": [...]} (gold_parts) as its last key."""
    rng = random.Random(seed)
    by_fam = defaultdict(list)
    for r in records:
        if r.get("flow") is not None and family(r) and len(r.get("request") or "") <= MAX_PART:
            by_fam[family(r)].append(r)
    fams = sorted(by_fam)
    guide = Guide(by_fam, targets, graph)
    out, shapes, tries = [], Counter(), 0
    seen_req = set()
    while len(out) < n and tries < n * (60 if split == "train" else 600):
        tries += 1
        k = 2 if split != "train" or rng.random() < 1 - three_share else 3     # 0.3: the draw before 2e
        fs = guide.families(rng, k) if split == "train" else rng.sample(fams, k)
        tiers = {tier(fs[i], fs[j]) for i in range(k) for j in range(i + 1, k)}
        if tiers != {None if split == "train" else split}:     # never a pair of another split
            continue
        parts = [rng.choice(by_fam[f]) for f in fs]
        if long_last > 0 and rng.random() < long_last:       # the family set (and so its tier) is unchanged
            parts = longest_last(parts)
        rec = compose(parts, rng, cat)
        if rec is not None and long_last > 0:
            rec["parts"] = [part_len(r) for r in parts]
        if rec is not None:                  # no random draw: the rest of the output is unchanged
            rec["gold"] = {"parts": gold_parts(parts)}
        if rec is None or rec["request"] in seen_req:
            continue
        shape = tuple(must_of(rec["flow"]))
        if shapes[shape] >= per_seq:
            continue
        shapes[shape] += 1
        seen_req.add(rec["request"])
        out.append(rec)
    log(f"composed {len(out):,} {split} processes from {len(fams)} families "
        f"({len(shapes):,} different action sequences, {tries:,} tries"
        + (", guided by targets / graph" if guide.active and split == "train" else "") + ")")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--per-seq", type=int, default=40, help="at most this many processes with one action sequence")
    ap.add_argument("--split", choices=("train", "val", "test"), default="train",
                    help="test: the benchmark (eval row format); val: held-out records for validation")
    ap.add_argument("--catalog", default=str(HERE.parent / "data" / "catalog" / "catalog.jsonl"))
    ap.add_argument("--schema", default=os.environ.get("OOA_SCHEMA") or
                    str(HERE.parent / "platform" / "contracts" / "flow-schema" / "flow.v1.json"))
    ap.add_argument("--targets", default=None, help="round 2e: data_engine.py's targets.json (train split only)")
    ap.add_argument("--graph", default=None, help="round 2e: action_graph.json, to prefer plausible new joins")
    ap.add_argument("--three-share", type=float, default=0.3, help="share of three-part processes (train)")
    ap.add_argument("--long-last", type=float, default=0.0,
                    help="round 2e: share of processes whose part with the most actions is placed last (0: as before)")
    ap.add_argument("--as-eval", action="store_true",
                    help="write eval rows (prompt, must, source) whatever the split: round 2e's probe set")
    ap.add_argument("--eval-gold", action="store_true",
                    help="eval rows (--split test / --as-eval) also carry the record's gold parts (off: as before)")
    ap.add_argument("--skip-requests", default=None,
                    help="a JSONL of records whose requests must not be made again (a probe set made from training "
                         "pairs stays out of the data trained on)")
    a = ap.parse_args(argv)
    if not 0.0 <= a.long_last <= 1.0:
        ap.error("--long-last is a share between 0 and 1")
    R.configure(a.catalog, a.schema)
    recs = [json.loads(l) for l in open(a.records, encoding="utf-8") if l.strip()]
    load = (lambda p: json.loads(open(p, encoding="utf-8").read()) if p else None)
    skip = set()
    if a.skip_requests:          # the same parts joined with other words are the same process: key = parts + actions
        for l in open(a.skip_requests, encoding="utf-8"):
            if l.strip():
                skip.add(skip_key(json.loads(l)))
    extra = int(a.n * 0.3) + 10 if skip else 0
    out = run(recs, a.n + extra, a.seed, a.split, a.per_seq if a.split == "train" else 1, load_cat(a.catalog),
              targets=load(a.targets), graph=load(a.graph), three_share=a.three_share,
              long_last=a.long_last)
    out = [r for r in out if skip_key(r) not in skip][:a.n]
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fo:
        for r in out:
            row = ({"prompt": r["request"], "must": [x for x in must_of(r["flow"]) if not x.startswith("core/")],
                    "area": "composed", "source": r["source"]}
                   if a.split == "test" or a.as_eval else r)
            if row is not r and a.eval_gold and r.get("gold"):
                row["gold"] = r["gold"]
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
