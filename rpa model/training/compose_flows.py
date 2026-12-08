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


def load_cat(path):
    cat = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            cat[e["id"]] = e
    return cat


def run(records, n, seed, split, per_seq, cat, log=print):
    """split: "train" (pairs held out for neither), "val" or "test" (every pair of the process in that tier)."""
    rng = random.Random(seed)
    by_fam = defaultdict(list)
    for r in records:
        if r.get("flow") is not None and family(r) and len(r.get("request") or "") <= MAX_PART:
            by_fam[family(r)].append(r)
    fams = sorted(by_fam)
    out, shapes, tries = [], Counter(), 0
    seen_req = set()
    while len(out) < n and tries < n * (60 if split == "train" else 600):
        tries += 1
        k = 2 if split != "train" or rng.random() < 0.7 else 3
        fs = rng.sample(fams, k)
        tiers = {tier(fs[i], fs[j]) for i in range(k) for j in range(i + 1, k)}
        if tiers != {None if split == "train" else split}:     # never a pair of another split
            continue
        rec = compose([rng.choice(by_fam[f]) for f in fs], rng, cat)
        if rec is None or rec["request"] in seen_req:
            continue
        shape = tuple(must_of(rec["flow"]))
        if shapes[shape] >= per_seq:
            continue
        shapes[shape] += 1
        seen_req.add(rec["request"])
        out.append(rec)
    log(f"composed {len(out):,} {split} processes from {len(fams)} families "
        f"({len(shapes):,} different action sequences, {tries:,} tries)")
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
    a = ap.parse_args(argv)
    R.configure(a.catalog, a.schema)
    recs = [json.loads(l) for l in open(a.records, encoding="utf-8") if l.strip()]
    out = run(recs, a.n, a.seed, a.split, a.per_seq if a.split == "train" else 1, load_cat(a.catalog))
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fo:
        for r in out:
            row = ({"prompt": r["request"], "must": [x for x in must_of(r["flow"]) if not x.startswith("core/")],
                    "area": "composed", "source": r["source"]}
                   if a.split == "test" else r)
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
