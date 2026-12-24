"""Build eval/composed_heldout.jsonl: the held-out set RL picks its best checkpoint on (round 3, step 2), never
trained on and kept apart from the 150 benchmark requests (eval/compose_requests.jsonl).

    python training/local/make_heldout.py [--composed 128] [--short 64] [--depth3-share 0.375] [--seed 2027]

Two parts, both from generator records only (no AI model, no AI-written text):

  composed  --composed depth-2 / depth-3 processes (training/compose_flows.compose: the same join, checker and data-flow
            rules as the benchmark) from HELD-OUT family pairs (compose_flows.tier "val" or "test", --tiers): every pair
            of families inside a process is held out, so composition training never saw them together. Family pairs
            the benchmark uses are left out entirely, so this set and the benchmark share no pair.
  short     --short single requests from records held out of training (default dataflow_big/val_records.jsonl, the
            generator's own validation rows), spread over families: the short-set floor for RL.

Every row is checked like rl_setup's pool (rl_setup.LeakCheck): a request that is in the training data (train_data
records, rendered rows and examples files) or too close to ANY test prompt (every eval/*.jsonl except this output)
is dropped.

Row (eval_pc format plus gold):
    {"prompt", "must" (real actions in order, core/* left out), "area": "composed_heldout" | "short_heldout",
     "source", "depth" (parts), "tier", "gold": {"kind": "flow", "request", "flow", "actions" (every action),
     "must", "parts" (real actions of each part, in order; their concatenation is "must")}}
"parts" is taken from compose_flows' own record when it stores gold.parts, else computed here from the joined pieces.
Deterministic: the same records, catalog, schema, benchmark, training files and --seed give the same file."""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA_DEFAULT = TRAINING.parent
sys.path.insert(0, str(TRAINING))
import compose_flows as C      # noqa: E402
import ooa_reward as R         # noqa: E402
import rl_setup as RL          # noqa: E402

AREA_COMPOSED, AREA_SHORT = "composed_heldout", "short_heldout"
SHORT_MAX_ACTIONS = 8          # a short request: 1-8 real actions (the benchmark's composed rows need about 14)


def real(acts):
    """The actions a request needs, as eval rows list them: core/* (log, set, loops, ...) left out."""
    return [a for a in acts if isinstance(a, str) and not a.startswith("core/")]


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def bench_pairs(path):
    """The family pairs (pair_key) of the benchmark's composed requests ("source": "compose:a+b[+c]")."""
    out = set()
    if not path or not Path(path).exists():
        return out
    for r in read_jsonl(path):
        s = str(r.get("source") or "")
        fams = s.split(":", 1)[1].split("+") if s.startswith("compose:") else []
        for i in range(len(fams)):
            for j in range(i + 1, len(fams)):
                out.add(C.pair_key(fams[i], fams[j]))
    return out


def test_prompts(eval_dir, skip_names=()):
    """Every test prompt in eval/*.jsonl except the files named in skip_names (this output, when it exists)."""
    out = []
    d = Path(eval_dir)
    for p in sorted(d.glob("*.jsonl")) if d.is_dir() else []:
        if p.name in skip_names:
            continue
        out += [str(r["prompt"]) for r in read_jsonl(p) if isinstance(r, dict) and str(r.get("prompt") or "").strip()]
    return out


def default_train_files(rpa):
    """What the model was trained or prompted with: rendered rows and examples (train_data/sft_render/*.jsonl except
    catalogs) and the neutral records of every data step (train_data/*/records.jsonl, *_records.jsonl)."""
    td = Path(rpa) / "train_data"
    files = [p for p in sorted((td / "sft_render").glob("*.jsonl")) if "catalog" not in p.name]
    files += sorted(td.glob("*/records.jsonl")) + sorted(td.glob("*/*_records.jsonl"))
    return [str(p) for p in dict.fromkeys(files)]


def parts_of(rec, pieces):
    """Real actions of each part: compose_flows' own gold.parts / parts lists when it stores them, else from the pieces
    (the records joined, in order)."""
    for cand in ((rec.get("gold") or {}).get("parts"), rec.get("parts")):
        if isinstance(cand, list) and cand and all(isinstance(p, list) for p in cand):
            return [real(p) for p in cand]
    return [real(C.actions(p["flow"])) for p in pieces]


def gold_row(prompt, flow, parts, area, source, depth, tier):
    acts = C.actions(flow)
    must = real(acts)
    return {"prompt": prompt, "must": must, "area": area, "source": source, "depth": depth, "tier": tier,
            "gold": {"kind": "flow", "request": prompt, "flow": flow, "actions": acts, "must": must, "parts": parts}}


def held_out_graph(fams, tiers, banned):
    """(allowed pairs [(a, b)], neighbours {family: [families]}): pairs in one of tiers and not banned, sorted."""
    pairs = [(a, b) for i, a in enumerate(fams) for b in fams[i + 1:]
             if C.tier(a, b) in tiers and C.pair_key(a, b) not in banned]
    adj = defaultdict(list)
    for a, b in pairs:
        adj[a].append(b)
        adj[b].append(a)
    return pairs, {f: sorted(v) for f, v in adj.items()}


def composed_rows(records, n, depth3_share, seed, tiers, banned, cat, leak, log=print):
    """n composed processes (round(n x depth3_share) of depth 3) from held-out family pairs, each request new."""
    rng = random.Random(seed)
    by_fam = defaultdict(list)
    for r in records:
        if r.get("kind", "flow") == "flow" and isinstance(r.get("flow"), dict) and C.family(r) \
                and len(r.get("request") or "") <= C.MAX_PART:
            by_fam[C.family(r)].append(r)
    fams = sorted(by_fam)
    pairs, adj = held_out_graph(fams, tiers, banned)
    want = {3: int(round(n * depth3_share)), 2: n - int(round(n * depth3_share))}
    got = {2: [], 3: []}
    shapes, seen, tries = set(), set(), Counter()
    log(f"composed: {len(fams)} families, {len(pairs)} held-out pairs usable ({len(banned)} benchmark pairs left out)")
    for k in (2, 3):
        while len(got[k]) < want[k] and tries[k] < max(1, want[k]) * 600 and pairs:
            tries[k] += 1
            a, b = rng.choice(pairs)
            fs = [a, b]
            if k == 3:
                common = sorted(set(adj[a]) & set(adj[b]))
                if not common:
                    continue
                fs.append(rng.choice(common))
            fs = rng.sample(fs, k)
            pieces = [rng.choice(by_fam[f]) for f in fs]
            rec = C.compose(pieces, rng, cat)
            if rec is None or rec["request"] in seen:
                continue
            shape = tuple(C.must_of(rec["flow"]))
            if shape in shapes or not leak.ok(rec["request"]):
                continue
            parts = parts_of(rec, pieces)
            row = gold_row(rec["request"], rec["flow"], parts, AREA_COMPOSED, rec["source"], k,
                           "+".join(sorted({C.tier(fs[i], fs[j]) for i in range(k) for j in range(i + 1, k)})))
            if [x for p in parts for x in p] != row["must"]:          # the parts must add up to the whole
                row["gold"]["parts"] = [real(C.actions(p["flow"])) for p in pieces]
            shapes.add(shape)
            seen.add(rec["request"])
            got[k].append(row)
        log(f"  depth {k}: {len(got[k])} of {want[k]} ({tries[k]:,} tries)")
    return got[2] + got[3]


def short_rows(records, n, seed, leak, log=print):
    """n single requests (1-SHORT_MAX_ACTIONS real actions), taken in turn from each family (a seeded order)."""
    rng = random.Random(seed)
    by_fam = defaultdict(list)
    seen = set()
    for r in records:
        fl = r.get("flow")
        if r.get("kind", "flow") != "flow" or not isinstance(fl, dict) or not r.get("request"):
            continue
        if len(r["request"]) > C.MAX_PART or not 1 <= len(real(C.actions(fl))) <= SHORT_MAX_ACTIONS:
            continue
        if r["request"] in seen:
            continue
        seen.add(r["request"])
        by_fam[C.family(r) or "-"].append(r)
    fams = sorted(by_fam)
    rng.shuffle(fams)
    for f in fams:
        rng.shuffle(by_fam[f])
    out, k = [], 0
    while len(out) < n and any(by_fam[f] for f in fams):
        f = fams[k % len(fams)]
        k += 1
        if not by_fam[f]:
            continue
        r = by_fam[f].pop()
        if not leak.ok(r["request"]):
            continue
        out.append(gold_row(r["request"].strip(), r["flow"], [real(C.actions(r["flow"]))], AREA_SHORT,
                            str(r.get("source") or ""), 1, "heldout_record"))
    log(f"short: {len(out)} of {n} from {len(fams)} families")
    return out


def build(records, short_records, n_composed, n_short, depth3_share, seed, tiers, benchmark, train_files, eval_dir,
          cat, skip_names=(), log=print):
    """The rows (composed first, then short), and a report."""
    leak = RL.LeakCheck(RL.training_requests(train_files), test_prompts(eval_dir, skip_names))
    banned = bench_pairs(benchmark)
    comp = composed_rows(records, n_composed, depth3_share, seed, tiers, banned, cat, leak, log)
    short = short_rows(short_records, n_short, seed + 1, leak, log)
    rep = {"composed": len(comp), "short": len(short), "depth": dict(Counter(r["depth"] for r in comp + short)),
           "tier": dict(Counter(r["tier"] for r in comp)), "dropped": dict(leak.dropped),
           "benchmark_pairs_left_out": len(banned)}
    return comp + short, rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA_DEFAULT))
    ap.add_argument("--records", default="", help="generator records to compose from (default: the 2c2 records, "
                                                  "train_data/dataflow_big/train_records.jsonl, as the benchmark)")
    ap.add_argument("--short-records", default="", help="held-out records for the short rows (default: "
                                                        "train_data/dataflow_big/val_records.jsonl)")
    ap.add_argument("--composed", type=int, default=128)
    ap.add_argument("--short", type=int, default=64)
    ap.add_argument("--depth3-share", type=float, default=0.375, help="share of 3-part processes (0.375: 48 of 128)")
    ap.add_argument("--tiers", default="val,test", help="compose_flows tiers a family pair may come from")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--benchmark", default="", help="default eval/compose_requests.jsonl")
    ap.add_argument("--train-files", nargs="*", default=None, help="training files for the leak check "
                                                                    "(default: train_data/sft_render + records)")
    ap.add_argument("--catalog", default="")
    ap.add_argument("--schema", default=os.environ.get("OOA_SCHEMA", ""))
    ap.add_argument("--out", default="", help="default eval/composed_heldout.jsonl")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa)
    big = rpa / "train_data" / "dataflow_big"
    recs_f = Path(a.records) if a.records else big / "train_records.jsonl"
    short_f = Path(a.short_records) if a.short_records else big / "val_records.jsonl"
    cat_f = Path(a.catalog) if a.catalog else next((p for p in (rpa / "train_data" / "sft_render" / "catalog.jsonl",
                                                                 rpa / "data" / "catalog" / "catalog.jsonl")
                                                    if p.exists()), rpa / "data" / "catalog" / "catalog.jsonl")
    schema = Path(a.schema) if a.schema else rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json"
    out = Path(a.out) if a.out else rpa / "eval" / "composed_heldout.jsonl"
    bench = Path(a.benchmark) if a.benchmark else rpa / "eval" / "compose_requests.jsonl"
    for what, p in (("the records", recs_f), ("the held-out records", short_f), ("the catalog", cat_f),
                    ("the flow schema", schema), ("the benchmark", bench)):
        if not p.exists():
            raise SystemExit(f"not found: {what} ({p})")
    tiers = {t.strip() for t in a.tiers.split(",") if t.strip()}
    if not tiers or not tiers <= {"val", "test"}:
        ap.error("--tiers: val and/or test (training pairs are never held out)")
    if not 0.0 <= a.depth3_share <= 1.0:
        ap.error("--depth3-share is a share between 0 and 1")
    R.configure(str(cat_f), str(schema))
    cat = C.load_cat(str(cat_f))
    train_files = a.train_files if a.train_files is not None else default_train_files(rpa)
    print(f"leak check against {len(train_files)} training file(s)", flush=True)
    rows, rep = build(read_jsonl(recs_f), read_jsonl(short_f), a.composed, a.short, a.depth3_share, a.seed, tiers,
                      bench, train_files, rpa / "eval", cat, skip_names=(out.name,))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    print(f"wrote {len(rows)} rows to {out}: {json.dumps(rep)}")
    short_by = len(rows) < a.composed + a.short
    if short_by:
        print(f"WARNING: fewer rows than asked ({a.composed} composed + {a.short} short)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
