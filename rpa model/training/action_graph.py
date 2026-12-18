"""Action graph: which actions go together in correct flows, learned from the flows themselves (no model, no training).

Nodes are action ids; an edge a -> b carries p(b | a) = (flows with both) / (flows with a). At serving time the graph
offers the strong neighbours of the actions the prompt already shows best (Router.prompt, after the companion
hints): a flow that reads a Google Sheet and loops over it usually needs datatable/to_records; one that lists mails
usually needs email/connect and email/mark. They are only offered (the prompt's action list): the model decides,
the checker checks. Off with OOA_GRAPH=0.

Build (any JSONL whose rows hold a "flow" object, or rendered rows with the flow after "Flow:"):
    python training/action_graph.py data/action_graph.json train_data/sft_render/*.jsonl ...

graph file: {"version": 1, "flows": N, "edges": {a: [[b, p, n_both], ...]}}"""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

MIN_FLOWS = 5          # an action seen in fewer flows gets no edges (too little evidence)
MIN_P = 0.3            # weakest edge kept in the file
TOP = 8                # edges kept per action
SKIP = {"core/log", "core/set", "core/comment", "core/delay"}     # everywhere: they say nothing about a neighbour


def _walk(steps):
    for s in steps if isinstance(steps, list) else []:
        if isinstance(s, dict):
            yield s
            for k in ("children", "else", "finally", "default"):
                if isinstance(s.get(k), list):
                    yield from _walk(s[k])
            for k in ("elseIf", "catch", "cases"):
                for b in s.get(k) if isinstance(s.get(k), list) else []:
                    if isinstance(b, dict):
                        yield from _walk(b.get("children"))


def _flow_of(row):
    f = row.get("flow")
    if isinstance(f, dict):
        return f
    for m in row.get("messages") or []:                      # rendered SFT rows: the answer's JSON after "Flow:"
        text = m.get("content") if isinstance(m, dict) else None
        if isinstance(text, str) and "Flow:" in text:
            j = text.split("Flow:", 1)[1].strip()
            try:
                f = json.loads(j[:j.rfind("}") + 1])
                return f if isinstance(f, dict) else None
            except ValueError:
                return None
    return None


def actions_of(flow):
    return {s.get("action") for s in _walk(flow.get("steps")) if isinstance(s.get("action"), str)} - SKIP


def build(flow_sets):
    n, both = Counter(), defaultdict(Counter)
    for acts in flow_sets:
        acts = sorted(acts)
        n.update(acts)
        for a in acts:
            for b in acts:
                if a != b:
                    both[a][b] += 1
    edges = {}
    for a, cnt in both.items():
        if n[a] < MIN_FLOWS:
            continue
        best = sorted(((b, round(c / n[a], 3), c) for b, c in cnt.items() if c / n[a] >= MIN_P),
                      key=lambda x: (-x[1], x[0]))[:TOP]
        if best:
            edges[a] = [list(x) for x in best]
    return {"version": 1, "flows": len(flow_sets) if hasattr(flow_sets, "__len__") else None, "edges": edges, "actions": len(n)}


def load(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def hints(shown, graph, cat=None, seeds=5, max_new=3, min_p=0.5, core_seed=False):
    """Neighbours of the first `seeds` shown actions (best first, core/* skipped as seeds) that the prompt does not show
    yet: score = sum of p over the seeds that point at them; only edges of at least min_p; at most max_new.
    Defaults measured on 600 held-out requests: required actions shown 67.7% -> 72.8%, about 2 hints per request."""
    if not graph:
        return []
    have = set(shown)
    edges = graph.get("edges", {})
    score = Counter()
    used = 0
    for a in shown:
        if used >= seeds:
            break
        if a.startswith("core/") and not core_seed:
            continue
        used += 1
        for b, p, _n in edges.get(a, []):
            if p >= min_p and b not in have and (cat is None or b in cat):
                score[b] += p
    return [b for b, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:max_new]]


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    out, files = argv[0], argv[1:]
    sets, rows = [], 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rows += 1
                try:
                    flow = _flow_of(json.loads(line))
                except ValueError:
                    continue
                if flow:
                    a = actions_of(flow)
                    if a:
                        sets.append(a)
    g = build(sets)
    g["flows"] = len(sets)
    Path(out).write_text(json.dumps(g, separators=(",", ":")), encoding="utf-8")
    print(f"action graph: {len(sets):,} flows from {rows:,} rows, {g['actions']:,} actions, "
          f"{sum(len(v) for v in g['edges'].values()):,} edges -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
