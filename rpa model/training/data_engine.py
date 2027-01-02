"""Data engine (round 2e): read where the installed model fails, and say what the next training data should hold.

    python training/data_engine.py SCORES.json [SCORES.json ...] --out targets.json [--graph data/action_graph.json]

SCORES.json: eval_pc.py's per-request results ({id: {"set", "right", "verified", "actions", ...}}) with the rows it
scored beside it (SCORES.rows.json: [[id, set, {"prompt", "must", "source"?}], ...], written by eval_pc run_scoring).

Use it on a PROBE set (make_round2e_data.py: new composed processes from TRAINING family pairs), never on the
benchmark (eval/*.jsonl): data aimed at the test requests would raise their score without the model getting better
(see notes/stage6_karpathy_recent_work.md, "Caution").

For every request the model got wrong it counts, from the must actions (in order) and the actions it wrote:
  (only answers that verified count for actions and pairs: an unverified one has no flow to read; it counts for
  families and as "unverified")
  actions   must actions missing from the answer
  pairs     consecutive must pairs (a, b) the answer does not hold in that order (a composing failure: both known,
            not joined); a pair whose first or second action is missing counts too
  families  the generator families of a composed probe request (its "source", "compose:famA+famB"), so the composer
            can draw those families more often
Weights: each count, smoothed (count + 1) / (requests + 2), so a target hit once is not weighted like one hit often.
targets.json: {"requests", "wrong", "actions": {id: w}, "pairs": {"a|b": w}, "families": {f: w}, "examples": [...]}
compose_flows.py --targets reads it."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

SKIP = {"core/log", "core/set", "core/comment", "core/delay"}


def concrete_must(must):
    """The must list as lists of alternatives (an eval row may hold [a, b] = either is right); empty entries dropped."""
    out = []
    for m in must or []:
        alts = [x for x in (m if isinstance(m, list) else [m]) if isinstance(x, str)]
        if alts:
            out.append(alts)
    return out


def failures(row, got):
    """(missing actions, failed pairs) of one answer. must entries are lists of alternatives."""
    must = concrete_must(row.get("must"))
    got = [a for a in got or [] if isinstance(a, str)]
    have = set(got)
    missing = [alts[0] for alts in must if not (set(alts) & have) and alts[0] not in SKIP]
    pos = {}
    for i, a in enumerate(got):
        pos.setdefault(a, []).append(i)
    bad = []
    for x, y in zip(must, must[1:]):
        xi = [i for a in x for i in pos.get(a, [])]
        yi = [i for a in y for i in pos.get(a, [])]
        if not xi or not yi or min(xi) >= max(yi):
            if x[0] not in SKIP and y[0] not in SKIP:
                bad.append((x[0], y[0]))
    return missing, bad


def families_of(row):
    src = str(row.get("source") or "")
    if not src.startswith("compose:"):
        return []
    return [f for f in src[len("compose:"):].split("+") if f]


def load(scores_path):
    scores = json.loads(Path(scores_path).read_text(encoding="utf-8"))
    rows_path = Path(scores_path).with_suffix(".rows.json")
    rows = {}
    if rows_path.exists():
        for rid, _label, row in json.loads(rows_path.read_text(encoding="utf-8")):
            rows[rid] = row
    return scores, rows


def build(paths, graph=None, top=300):
    actions, pairs, fams = Counter(), Counter(), Counter()
    n = wrong = unverified = 0
    examples = []
    for p in paths:
        scores, rows = load(p)
        for rid, res in scores.items():
            row = rows.get(rid)
            if not isinstance(res, dict) or row is None or not row.get("must"):
                continue
            n += 1
            if res.get("right"):
                continue
            wrong += 1
            fams.update(families_of(row))
            if not res.get("verified"):          # no valid flow: its actions say nothing about what was missed
                unverified += 1
                continue
            missing, bad = failures(row, res.get("actions"))
            actions.update(missing)
            pairs.update(f"{a}|{b}" for a, b in bad)
            if len(examples) < 20:
                examples.append({"prompt": str(row.get("prompt", ""))[:160], "missing": missing[:6],
                                 "pairs": [f"{a}|{b}" for a, b in bad[:4]]})
    edges = (graph or {}).get("edges", {})
    linked = {f"{a}|{b}" for a, nb in edges.items() for b, _p, _n in nb}

    def weights(c):
        return {k: round((v + 1) / (wrong + 2), 4) for k, v in c.most_common(top)}
    return {"requests": n, "wrong": wrong, "unverified": unverified, "actions": weights(actions), "pairs": weights(pairs),
            "families": weights(fams),
            "pairs_in_graph": round(sum(1 for k in pairs if k in linked) / len(pairs), 4) if pairs else None,
            "examples": examples}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scores", nargs="+", help="eval_pc per-request results (a .rows.json must sit beside each)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--graph", default=None, help="action_graph.json (reports how many failed pairs it links)")
    ap.add_argument("--top", type=int, default=300)
    a = ap.parse_args(argv)
    graph = json.loads(Path(a.graph).read_text(encoding="utf-8")) if a.graph else None
    t = build(a.scores, graph, a.top)
    Path(a.out).write_text(json.dumps(t, indent=1), encoding="utf-8")
    print(f"{t['requests']} requests, {t['wrong']} wrong | {len(t['actions'])} actions, {len(t['pairs'])} pairs, "
          f"{len(t['families'])} families to aim at -> {a.out}")
    for k in ("actions", "pairs", "families"):
        print(f"  top {k}: " + ", ".join(list(t[k])[:6]))
    return 0 if t["requests"] else 1


if __name__ == "__main__":
    sys.exit(main())
