"""A small control-flow graph for the assistant's request loop: named nodes, labelled edges, a visit limit per node,
and a trace of every hop (node, the edge it took, seconds). No model and no I/O here: ooa_server.Router builds its
loop from it, so every request records the path it took (result "path", requests.jsonl), and the paths of many
requests show where they fail (path_stats).

    g = Graph("request", start="ask_first")
    g.node("ask_first", fn, {"asked": "finish", "pass": "route"})
    g.node("finish", fn2, {})                    # no edges: an end node; its return value is the graph's result
    result, trace = g.run(ctx)

A node is fn(ctx) -> (label, value): label picks the edge, value is kept as ctx.last (an end node's value is the
result). An edge to a missing label raises (a wiring bug never passes silently). Visits past max_visits raise too.
"""
import time
from collections import Counter


class GraphError(RuntimeError):
    pass


class Ctx(dict):
    """The state a graph's nodes share: a dict with attribute access (ctx.request, ctx["request"])."""
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None

    def __setattr__(self, k, v):
        self[k] = v


class Graph:
    def __init__(self, name, start, max_visits=8):
        self.name, self.start, self.max_visits = name, start, max_visits
        self.nodes, self.edges, self.limits = {}, {}, {}

    def node(self, name, fn, edges, max_visits=None):
        if name in self.nodes:
            raise GraphError(f"{self.name}: node {name!r} defined twice")
        self.nodes[name], self.edges[name] = fn, dict(edges)
        if max_visits:
            self.limits[name] = max_visits
        return self

    def check(self):
        """Every edge goes to a node; every node is reachable from the start. Returns self."""
        if self.start not in self.nodes:
            raise GraphError(f"{self.name}: start node {self.start!r} missing")
        for n, es in self.edges.items():
            for lab, to in es.items():
                if to not in self.nodes:
                    raise GraphError(f"{self.name}: edge {n} --{lab}--> {to!r}: no such node")
        seen, todo = set(), [self.start]
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo.extend(self.edges[n].values())
        lost = set(self.nodes) - seen
        if lost:
            raise GraphError(f"{self.name}: unreachable node(s) {sorted(lost)}")
        return self

    def run(self, ctx, trace=None):
        """Runs from the start node to an end node (one without edges). Returns (end value, trace); trace is a list of
        {"node", "edge", "seconds"} (also appended to the given list, so nested graphs can share one)."""
        trace = trace if trace is not None else []
        visits = Counter()
        n = self.start
        while True:
            visits[n] += 1
            if visits[n] > self.limits.get(n, self.max_visits):
                raise GraphError(f"{self.name}: node {n!r} visited more than {self.limits.get(n, self.max_visits)} times")
            t = time.time()
            out = self.nodes[n](ctx)
            label, value = out if isinstance(out, tuple) and len(out) == 2 else (None, out)
            hop = {"node": f"{self.name}.{n}", "seconds": round(time.time() - t, 3)}
            es = self.edges[n]
            if not es:                                 # an end node
                trace.append(hop)
                return value, trace
            if label not in es:
                raise GraphError(f"{self.name}: node {n!r} returned edge {label!r}; it has {sorted(es)}")
            hop["edge"] = label
            trace.append(hop)
            ctx.last = value
            n = es[label]

    def mermaid(self):
        """The graph as a Mermaid flowchart (docs, admin page)."""
        lines = ["flowchart TD"]
        for n, es in self.edges.items():
            if not es:
                lines.append(f"    {n}(({n}))")
            for lab, to in es.items():
                lines.append(f"    {n} -->|{lab}| {to}")
        return "\n".join(lines)


def path_of(trace):
    """A trace as one short string: "request.ask_first>pass > request.local>flow > request.finish_flow"."""
    return " > ".join(h["node"] + (">" + h["edge"] if h.get("edge") else "") for h in trace)


def path_stats(rows):
    """Where requests go and where they end, from result or log rows that carry "path" (a trace list) and
    "verified": per node, how often it ran, its total seconds, and its edges; per end node, how many requests ended
    there. The failures' last decision is the node to improve."""
    nodes, ends, fail_from = {}, Counter(), Counter()
    for r in rows:
        tr = r.get("path") or []
        if isinstance(tr, str):                        # a log row keeps path_of()'s string
            tr = [dict(zip(("node", "edge"), h.split(">", 1))) for h in tr.split(" > ") if h]
        for h in tr:
            s = nodes.setdefault(h["node"], {"runs": 0, "seconds": 0.0, "edges": Counter()})
            s["runs"] += 1
            s["seconds"] += h.get("seconds", 0)
            if h.get("edge"):
                s["edges"][h["edge"]] += 1
        if tr:
            ends[tr[-1]["node"]] += 1
            if not r.get("verified") and len(tr) > 1:
                last = tr[-2]
                fail_from[f"{last['node']}>{last.get('edge')}"] += 1
    return {"nodes": {k: {"runs": v["runs"], "seconds": round(v["seconds"], 2), "edges": dict(v["edges"])}
                      for k, v in nodes.items()},
            "ends": dict(ends), "failed_after": dict(fail_from.most_common())}


def main(argv=None):
    """python serving/flow_graph.py assistant_data/requests.jsonl : where requests went and where failures ended."""
    import json, sys
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(main.__doc__)
        return 2
    rows = [json.loads(l) for l in open(argv[0], encoding="utf-8") if l.strip()]
    st = path_stats(rows)
    print(f"{len(rows)} requests, {sum(1 for r in rows if r.get('verified'))} verified")
    print("\nended at:")
    for k, v in sorted(st["ends"].items(), key=lambda x: -x[1]):
        print(f"  {v:6d}  {k}")
    print("\nfailures, by the last decision before the end:")
    for k, v in st["failed_after"].items():
        print(f"  {v:6d}  {k}")
    print("\nnodes (runs, seconds, edges):")
    for k, v in st["nodes"].items():
        print(f"  {k}: {v['runs']} runs, {v['seconds']} s, {v['edges']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
