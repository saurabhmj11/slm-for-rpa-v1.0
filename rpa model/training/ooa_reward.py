"""Verifiable reward for OOA flows: the platform's own rules score the model's answer. No human, no LLM judge.

score(text, gold_actions=None, request=None, index=None) -> {"total": 0..1, "solved": bool, parts...}
Parts (weights): starts_obj .05 | json .20 | schema .15 | actions_exist .15 | args_ok .10 | vars_ok .10 | match .25
 - match compares the action sequence with the gold flow (partial credit by sequence similarity, so there is
   a gradient to climb even when the answer is not exact). Without gold, total is capped at .75, unless the request
   and a retrieval.ActionIndex are given: then match is request coverage (see coverage()), so a request with no
   known-good flow (a real user's, a failed one) can still be scored, ranked and trained on.
 - A flow with no steps scores 0 on everything after json: empty flows cannot win.
 - solved = every part passes and (if gold given) the action sequence matches exactly.
Needs env OOA_CATALOG (catalog.jsonl) and OOA_SCHEMA (flow.v1.json), or call configure().
"""
import difflib, json, os, re

_CAT = None
_SCHEMA = None
_SV = None   # schema validator, built once (jsonschema.validate() rebuilds it on every call: about 70 ms each)


def configure(catalog_path=None, schema_path=None):
    global _CAT, _SCHEMA, _SV
    catalog_path = catalog_path or os.environ["OOA_CATALOG"]
    schema_path = schema_path or os.environ["OOA_SCHEMA"]
    _CAT = {}
    for l in open(catalog_path, encoding="utf-8"):
        e = json.loads(l)
        _CAT[e["id"]] = e
    _SCHEMA = json.load(open(schema_path, encoding="utf-8"))
    import jsonschema
    _SV = jsonschema.validators.validator_for(_SCHEMA)(_SCHEMA)


def bodies(n):
    """The step lists inside one container step (flow.v1.json): children, else, finally, elseIf[].children,
    catch[].children, core/switch cases[].children and default, core/state_machine states[].entry and
    states[].transitions[].steps."""
    for k in ("children", "else", "finally", "elseIf", "catch", "cases", "default"):
        v = n.get(k)
        if k in ("elseIf", "catch", "cases"):        # lists of blocks, each with its own children
            for b in v if isinstance(v, list) else []:
                if isinstance(b, dict) and isinstance(b.get("children"), list):
                    yield b["children"]
        elif isinstance(v, list):
            yield v
    for st in n.get("states") if isinstance(n.get("states"), list) else []:
        if not isinstance(st, dict):
            continue
        if isinstance(st.get("entry"), list):
            yield st["entry"]
        for t in st.get("transitions") if isinstance(st.get("transitions"), list) else []:
            if isinstance(t, dict) and isinstance(t.get("steps"), list):
                yield t["steps"]


def walk(nodes):
    """Every step, depth first, including the steps inside containers (see bodies)."""
    for n in nodes if isinstance(nodes, list) else []:
        if isinstance(n, dict):
            yield n
            for b in bodies(n):
                yield from walk(b)


def named_bodies(n):
    """bodies(n) with the name of each body, in the same order: "children", "else", "finally", "elseIf:k",
    "catch:k", "cases:k", "default", "entry:k", "transition:k:j" (k, j: the block's position)."""
    for k in ("children", "else", "finally", "elseIf", "catch", "cases", "default"):
        v = n.get(k)
        if k in ("elseIf", "catch", "cases"):
            for i, b in enumerate(v if isinstance(v, list) else []):
                if isinstance(b, dict) and isinstance(b.get("children"), list):
                    yield f"{k}:{i}", b["children"]
        elif isinstance(v, list):
            yield k, v
    for i, st in enumerate(n.get("states") if isinstance(n.get("states"), list) else []):
        if not isinstance(st, dict):
            continue
        if isinstance(st.get("entry"), list):
            yield f"entry:{i}", st["entry"]
        for j, t in enumerate(st.get("transitions") if isinstance(st.get("transitions"), list) else []):
            if isinstance(t, dict) and isinstance(t.get("steps"), list):
                yield f"transition:{i}:{j}", t["steps"]


def walk_tree(nodes):
    """Every step in walk() order, without flattening the nesting away: a list of
    {"i": position in walk order, "step", "parent": i of the container step (None at the top), "branch": the body it
    sits in (named_bodies: "children", "else", "elseIf:0", ...; None at the top), "path": ((parent i, branch), ...)
    from the top down, "depth": len(path)}."""
    out = []

    def go(steps, path):
        for n in steps if isinstance(steps, list) else []:
            if not isinstance(n, dict):
                continue
            i = len(out)
            out.append({"i": i, "step": n, "parent": path[-1][0] if path else None,
                        "branch": path[-1][1] if path else None, "path": path, "depth": len(path)})
            for name, b in named_bodies(n):
                go(b, path + ((i, name),))
    go(nodes, ())
    return out


def actions_of(flow):
    return [s.get("action") for s in walk(flow.get("steps"))]


def gold_actions(flow_text):
    return actions_of(json.loads(flow_text))


# variable references in arg values (platform docs/llms.txt): "$a.b[0]" reference, "text ${name} ${len($xs)}"
# interpolation, {"expr": "$a * 2"} expression, {"literal": "$x"} escape (not a reference). sys / global are built in.
_REF_PLAIN = re.compile(r"\$(?!\{)([A-Za-z_]\w*)")
_REF_TEMPLATE = re.compile(r"\$\{\s*([A-Za-z_]\w*)(?![\w(])")
BUILTIN_ROOTS = {"sys", "global"}


def refs(value):
    """Root variable names an arg value reads, e.g. "${folder}/data.csv" -> {"folder"}, "$row.Name" -> {"row"}."""
    out = set()
    if isinstance(value, str):
        out.update(_REF_PLAIN.findall(value))
        out.update(_REF_TEMPLATE.findall(value))
    elif isinstance(value, dict):
        if set(value) == {"literal"}:
            return out
        for v in value.values():
            out |= refs(v)
    elif isinstance(value, list):
        for v in value:
            out |= refs(v)
    return out - BUILTIN_ROOTS


def clean(text):
    return text.split("<|assistant_end|>")[0].strip()


W = {"starts_obj": .05, "json": .20, "schema": .15, "actions_exist": .15, "args_ok": .10, "vars_ok": .10, "match": .25}


def coverage(request, flow, index):
    """Request coverage without a gold flow: (share 0..1 of the request's action clauses that a step covers,
    the uncovered clauses). Action clauses: ooa_format.request_clauses that name something to do
    (clause_has_action); covered: ooa_format.uncovered_clauses, the critic's strict test (catalog search, the
    clause's verb in an action name, 2+ shared words). A request with no action clause counts as covered (1.0)."""
    import ooa_format as F
    clauses = [c for c in F.request_clauses(request) if F.clause_has_action(c)]
    if not clauses:
        return 1.0, []
    if not actions_of(flow):
        return 0.0, clauses
    missed = [c for c in F.uncovered_clauses(request, flow, index) if c in clauses]
    return round(1.0 - len(missed) / len(clauses), 4), missed


def score(text, gold=None, request=None, index=None):
    if _CAT is None:
        configure()
    import jsonschema
    text = clean(text)
    cov = gold is None and request is not None and index is not None
    p = {k: 0.0 for k in W}
    p["starts_obj"] = 1.0 if text.startswith("{") else 0.0
    try:
        flow = json.loads(text)
        assert isinstance(flow, dict)
        p["json"] = 1.0
    except Exception:
        return _total(p, gold, cov)
    steps = list(walk(flow.get("steps")))
    if not steps:
        return _total(p, gold, cov)
    try:
        _SV.validate(flow)
        p["schema"] = 1.0
    except Exception:
        pass
    acts = [s.get("action") for s in steps]
    p["actions_exist"] = 1.0 if all(a in _CAT for a in acts) else 0.0
    ok = p["actions_exist"] == 1.0
    declared = {v.get("name") for v in flow.get("variables", []) if isinstance(v, dict)}
    ids = [s.get("id") for s in steps]
    vars_ok = len(ids) == len(set(ids))
    for s in steps:
        args, out = s.get("args") or {}, s.get("out") or {}
        if not isinstance(args, dict) or not isinstance(out, dict):
            ok = vars_ok = False
            continue
        e = _CAT.get(s.get("action"))
        if e and not s["action"].startswith("core/"):
            ins = {i["name"] for i in e["inputs"]}
            outs = {o["name"] for o in e["outputs"]}
            req = {i["name"] for i in e["inputs"] if i["required"]}
            if not (set(args) <= ins and set(out) <= outs and req <= set(args)):
                ok = False
        if refs(args) - declared:
            vars_ok = False
        for v in out.values():
            if not isinstance(v, str) or v not in declared:     # an output must name ONE declared variable
                vars_ok = False
    p["args_ok"] = 1.0 if ok else 0.0
    p["vars_ok"] = 1.0 if vars_ok else 0.0
    missed = None
    if gold is not None:
        p["match"] = difflib.SequenceMatcher(a=acts, b=gold).ratio()
    elif cov:
        p["match"], missed = coverage(request, flow, index)
    out = _total(p, gold, cov)
    if missed is not None:
        out["uncovered"] = missed
    return out


def _total(p, gold, cov=False):
    """cov: match is request coverage (score with request + index, no gold); solved then needs full coverage."""
    total = sum(W[k] * p[k] for k in W)
    valid = all(p[k] == 1.0 for k in ("json", "schema", "actions_exist", "args_ok", "vars_ok"))
    solved = valid and (p["match"] == 1.0 if gold is not None or cov else True)
    return {"total": round(total, 4), "solved": solved, "valid": valid, **p}


def problems(text, limit=8):
    """Plain-language list of what is wrong with an answer (empty list = valid). Used to tell a model how to fix a retry."""
    if _CAT is None:
        configure()
    text = clean(text)
    try:
        flow = json.loads(text)
        assert isinstance(flow, dict)
    except Exception:
        return ["The answer is not a single valid JSON object."]
    out = []
    for e in list(_SV.iter_errors(flow))[:3]:
        out.append("Schema: " + e.message[:140] + (" at " + "/".join(map(str, e.path)) if e.path else ""))
    steps = list(walk(flow.get("steps")))
    if not steps:
        out.append("The flow has no steps.")
    declared = {v.get("name") for v in flow.get("variables", []) if isinstance(v, dict)}
    ids = [s.get("id") for s in steps]
    if len(ids) != len(set(ids)):
        out.append("Step ids are not unique.")
    for s in steps:
        a = s.get("action")
        e = _CAT.get(a)
        if e is None:
            out.append(f"Unknown action {a!r}.")
            continue
        args, o = s.get("args") or {}, s.get("out") or {}
        if not a.startswith("core/"):
            ins = {i["name"] for i in e["inputs"]}
            outs = {x["name"] for x in e["outputs"]}
            req = {i["name"] for i in e["inputs"] if i["required"]}
            for k in args:
                if k not in ins:
                    out.append(f"{a} has no input {k!r}. Inputs: {', '.join(sorted(ins)) or '-'}.")
            for k in o:
                if k not in outs:
                    out.append(f"{a} has no output {k!r}. Outputs: {', '.join(sorted(outs)) or '-'}.")
            for k in sorted(req - set(args)):
                out.append(f"{a} is missing required input {k!r}.")
        for v in sorted(refs(args) - declared):
            out.append(f"Variable {v!r} is used but not declared in variables.")
        for k, v in o.items():
            if not isinstance(v, str):
                out.append(f"{a} output {k!r} must name one variable (a text name), not {type(v).__name__} {v!r}."[:200])
            elif v not in declared:
                out.append(f"Output variable {v!r} is not declared in variables.")
    return list(dict.fromkeys(out))[:limit]
