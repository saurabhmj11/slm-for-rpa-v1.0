"""Fit ctx-v2's reranker (ooa_format.RERANK_WEIGHTS) on our own training requests: no outside model or data.

    python fit_rerank.py EXAMPLES.jsonl CATALOG.jsonl [--rows 4000] [--seed 1]

EXAMPLES.jsonl: a render's example index (request + the actions of its verified training flow; render_dataset.py
writes it, and it never holds an eval prompt: the render's test-leak filter drops those). For a sample of its rows,
stage 1 (ooa_format.rerank_pool) is run with the row itself left out of the votes and of the similar examples (as
render_chat does), every candidate gets its features, the row's own actions are the positives, and a logistic
regression (numpy, L2 0.01, Newton steps) gives the weights; long requests (more clauses) count more, since that is
where the context misses actions. Prints the weights as a dict to paste into ooa_format.RERANK_WEIGHTS and the recall
of the kept actions on a held-out part of the sample, fitted weights vs the current ones.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ooa_format as F      # noqa: E402
import retrieval            # noqa: E402


def samples(rows, cat, index, exi):
    """[(request, gold set, {action: features})] for the rows."""
    out = []
    for r in rows:
        req = r["request"]
        gold = {a for a in r.get("actions") or () if a in cat and not a.startswith("core/")}
        if not gold:
            continue
        ex = dict(exclude_request=req, exclude_sig=r.get("sig") or None)
        exs = F.similar_examples(req, exi, F.MAX_EXAMPLES, F.CONTEXT_V2, **ex)
        feats, per = F.rerank_pool(req, cat, index, exi, exs, (), **ex)
        out.append((req, gold, feats, per))
    return out


def kept_recall(data, weights, keep=F.RERANK_KEEP):
    hit = tot = 0
    for _, gold, feats, per in data:
        hit += len(gold & set(F.rerank_select(feats, per, keep, weights)))
        tot += len(gold)
    return hit / max(1, tot)


def fit(data, l2=0.01, iters=25):
    import numpy as np
    X, y, w = [], [], []
    for req, gold, feats, _ in data:
        n_cl = max(1, len(F.request_clauses(req)))
        for a, d in feats.items():
            X.append([1.0] + [d.get(k, 0.0) for k in F.RERANK_FEATURES])
            y.append(1.0 if a in gold else 0.0)
            w.append(float(n_cl))
    X, y, w = np.array(X), np.array(y), np.array(w)
    w = w / w.mean()
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        g = X.T @ (w * (p - y)) + l2 * np.r_[0, beta[1:]]
        H = (X * (w * p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(beta))
        beta -= np.linalg.solve(H, g)
    return {"bias": round(float(beta[0]), 2), **{k: round(float(b), 2) for k, b in zip(F.RERANK_FEATURES, beta[1:])}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("examples")
    ap.add_argument("catalog")
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-clauses", type=int, default=1, help="fit on requests of at least this many clauses")
    a = ap.parse_args(argv)
    ents = [json.loads(l) for l in open(a.catalog, encoding="utf-8") if l.strip()]
    cat = {e["id"]: e for e in ents}
    index = retrieval.ActionIndex(ents)
    exi = F.ExampleIndex.load(a.examples)
    rows = [r for r in exi.rows if len(F.request_clauses(r["request"])) >= a.min_clauses]
    random.Random(a.seed).shuffle(rows)
    rows = rows[:a.rows]
    cut = len(rows) * 3 // 4
    train, held = samples(rows[:cut], cat, index, exi), samples(rows[cut:], cat, index, exi)
    weights = fit(train)
    pool = sum(len(g & set(f)) for _, g, f, _ in held) / max(1, sum(len(g) for _, g, _, _ in held))
    print(f"{len(train)} train / {len(held)} held-out requests; stage-1 recall (held-out) {pool:.3f}")
    print(f"kept-{F.RERANK_KEEP} recall (held-out): current weights {kept_recall(held, F.RERANK_WEIGHTS):.3f}, "
          f"fitted {kept_recall(held, weights):.3f}")
    print("RERANK_WEIGHTS =", json.dumps(weights))
    return weights


if __name__ == "__main__":
    main()
