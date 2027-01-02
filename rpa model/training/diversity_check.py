"""How varied is the training data, and how much of each test set could the model answer from memory?

    python diversity_check.py --train FILE [FILE ...] [--test FILE ...] [--catalog CATALOG.jsonl] [--json OUT.json]

Training files: rendered chat rows ({"messages": [...]}, the answer read with ooa_format.parse_answer) or neutral
records ({"flow": {...}}, gen_*.py / --extra files). Test files: eval/*.jsonl rows with "must" (the actions a right
answer contains, in order; a list inside "must" is a set of alternatives, any one is right).

Why: the model fits the action sequences it has seen (launch-kit result: about 3,300 sequences; set 3 stuck at 1-3/24)
and does not compose new ones. Synthetic data can also collapse quietly: many rows, few real shapes. This counts both,
with the standard library only, so every new data round can be compared with the last.

Training side:
  flows, distinct action sequences, effective number of sequences (exp of the Shannon entropy of their counts: 3,000
  sequences where 10 hold most rows is far fewer "effective" ones), share of rows in the 10 most common sequences,
  distinct actions (and the catalog share, with --catalog), distinct action bigrams / trigrams (adjacent steps),
  distinct toolkit combinations and the share of flows that use 2+ toolkits, flow length buckets.
Test side (per file):
  seen_whole  the must actions appear in order inside one training flow (the model can answer from memory)
  novel       the rest: the model has to compose
  pair_seen   consecutive must pairs seen in that order within PAIR_SPAN steps of one training flow
  unseen_actions  must actions that no training flow uses
A test set the data covers "whole" measures memory, not composing; novel requests and unseen pairs are where the next
data round should go (the data engine)."""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ooa_format as F  # noqa: E402

PAIR_SPAN = 6          # a must pair counts as seen when the two actions are at most this many steps apart, in order
LENGTH_BUCKETS = ((1, 1), (2, 3), (4, 6), (7, 10), (11, 10 ** 9))


def bucket_name(lo, hi):
    return str(lo) if lo == hi else f"{lo}+" if hi >= 10 ** 9 else f"{lo}-{hi}"


def toolkit(action):
    """ooa.csv/read -> ooa.csv; core/loop -> core."""
    return str(action).split("/")[0]


def flow_of(row):
    """The flow dict of a training row (record or chat row), else None."""
    if isinstance(row.get("flow"), dict):
        return row["flow"]
    msgs = row.get("messages")
    if not isinstance(msgs, list):
        return None
    ans = next((m.get("content") for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "assistant"), None)
    if not isinstance(ans, str):
        return None
    parsed = F.parse_answer(ans)
    if parsed["kind"] != "flow" or not parsed["flow_text"]:
        return None
    try:
        flow = json.loads(parsed["flow_text"])
    except (ValueError, TypeError):
        return None
    return flow if isinstance(flow, dict) else None


def sequences(paths):
    """[(action tuple)] of every training flow with 1+ steps, and the count of rows read."""
    seqs, rows = [], 0
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rows += 1
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                flow = flow_of(row) if isinstance(row, dict) else None
                acts = tuple(a for a in F.actions_of(flow) if isinstance(a, str)) if flow else ()
                if acts:
                    seqs.append(acts)
    return seqs, rows


def ngrams(seq, n):
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}


def train_stats(seqs, catalog_ids=None):
    counts = Counter(seqs)
    n = len(seqs)
    ent = -sum(c / n * math.log(c / n) for c in counts.values()) if n else 0.0
    actions = Counter(a for s in seqs for a in s)
    bi, tri = set(), set()
    kits = Counter()
    multi = 0
    lengths = Counter()
    for s in seqs:
        bi |= ngrams(s, 2)
        tri |= ngrams(s, 3)
        ks = frozenset(toolkit(a) for a in s if not a.startswith("core/"))
        kits[ks] += 1
        multi += len(ks) >= 2
        for lo, hi in LENGTH_BUCKETS:
            if lo <= len(s) <= hi:
                lengths[bucket_name(lo, hi)] += 1
                break
    out = {
        "flows": n,
        "distinct_sequences": len(counts),
        "effective_sequences": round(math.exp(ent), 1) if n else 0,
        "top10_share": round(sum(c for _, c in counts.most_common(10)) / n, 4) if n else 0,
        "rows_per_sequence_max": max(counts.values()) if n else 0,
        "distinct_actions": len(actions),
        "distinct_bigrams": len(bi),
        "distinct_trigrams": len(tri),
        "distinct_toolkit_sets": len(kits),
        "multi_toolkit_share": round(multi / n, 4) if n else 0,
        "length_buckets": {bucket_name(lo, hi): lengths.get(bucket_name(lo, hi), 0) for lo, hi in LENGTH_BUCKETS},
    }
    if catalog_ids:
        out["catalog_actions"] = len(catalog_ids)
        out["catalog_share_used"] = round(len(set(actions) & catalog_ids) / len(catalog_ids), 4)
    return out


def is_subsequence(small, big):
    it = iter(big)
    return all(any(x == y for y in it) for x in small)


class TrainIndex:
    """Lookups over the training flows: which flows use an action, and which ordered pairs occur close together."""

    def __init__(self, seqs):
        self.seqs = list(dict.fromkeys(seqs))            # distinct sequences are enough for the test side
        self.by_action = defaultdict(set)
        self.pairs = set()
        for i, s in enumerate(self.seqs):
            for a in s:
                self.by_action[a].add(i)
            for j, a in enumerate(s):
                for b in s[j + 1:j + 1 + PAIR_SPAN]:
                    self.pairs.add((a, b))

    def contains_in_order(self, must):
        """Is must (alternatives already chosen) a subsequence of one training flow?"""
        if not must:
            return False
        cands = None
        for a in set(must):
            ids = self.by_action.get(a, set())
            cands = ids if cands is None else cands & ids
            if not cands:
                return False
        return any(is_subsequence(must, self.seqs[i]) for i in cands)


def must_options(must):
    """Every concrete must sequence (each set of alternatives expanded, at most 32): a test row counts as seen when any
    of them is."""
    out = [[]]
    for m in must:
        alts = [x for x in (m if isinstance(m, list) else [m]) if isinstance(x, str)]
        if not alts:
            continue
        out = [o + [a] for o in out for a in alts][:32]
    return [o for o in out if o]


def test_stats(index, path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if isinstance(r, dict) and r.get("must")]
    seen = pairs_total = pairs_seen = 0
    unseen_actions = Counter()
    novel = []
    for r in rows:
        opts = must_options(r["must"])
        if not opts:
            continue
        if any(index.contains_in_order(o) for o in opts):
            seen += 1
        else:
            novel.append(r.get("prompt", "")[:100])
        best = max(opts, key=lambda o: sum((a, b) in index.pairs for a, b in zip(o, o[1:])))
        for a, b in zip(best, best[1:]):
            pairs_total += 1
            pairs_seen += (a, b) in index.pairs
        for a in best:
            if a not in index.by_action:
                unseen_actions[a] += 1
    n = len(rows)
    return {
        "requests": n,
        "seen_whole": seen,
        "seen_whole_share": round(seen / n, 4) if n else 0,
        "novel": n - seen,
        "pair_seen_share": round(pairs_seen / pairs_total, 4) if pairs_total else None,
        "unseen_actions": dict(unseen_actions.most_common()),
        "novel_examples": novel[:5],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", nargs="+", required=True, help="training jsonl files (chat rows or flow records)")
    ap.add_argument("--test", nargs="*", default=[], help="eval jsonl files with must lists")
    ap.add_argument("--catalog", default=None, help="catalog.jsonl (adds the share of catalog actions used)")
    ap.add_argument("--json", default=None, help="write the report here too")
    a = ap.parse_args(argv)
    seqs, rows = sequences(a.train)
    cat = None
    if a.catalog:
        cat = {json.loads(l)["id"] for l in open(a.catalog, encoding="utf-8") if l.strip()}
    report = {"train_files": a.train, "rows_read": rows, "train": train_stats(seqs, cat), "test": {}}
    t = report["train"]
    print(f"training: {rows:,} rows, {t['flows']:,} flows")
    print(f"  distinct action sequences {t['distinct_sequences']:,} | effective {t['effective_sequences']:,} | "
          f"top 10 hold {t['top10_share']:.1%} of flows | most repeated {t['rows_per_sequence_max']:,} times")
    print(f"  distinct actions {t['distinct_actions']:,}"
          + (f" ({t['catalog_share_used']:.1%} of {t['catalog_actions']:,} in the catalog)" if cat else "")
          + f" | bigrams {t['distinct_bigrams']:,} | trigrams {t['distinct_trigrams']:,}")
    print(f"  toolkit combinations {t['distinct_toolkit_sets']:,} | flows using 2+ toolkits {t['multi_toolkit_share']:.1%}")
    print("  flow length (steps): " + " | ".join(f"{k}: {v:,}" for k, v in t["length_buckets"].items()))
    if a.test:
        index = TrainIndex(seqs)
        for p in a.test:
            s = test_stats(index, p)
            report["test"][str(p)] = s
            ps = "-" if s["pair_seen_share"] is None else f"{s['pair_seen_share']:.1%}"
            print(f"test {Path(p).name}: {s['requests']} requests | seen whole in training {s['seen_whole']} "
                  f"({s['seen_whole_share']:.1%}) | novel {s['novel']} | must pairs seen {ps}"
                  + (f" | actions never trained: {len(s['unseen_actions'])}" if s["unseen_actions"] else ""))
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("report:", a.json)
    return report


if __name__ == "__main__":
    main()
