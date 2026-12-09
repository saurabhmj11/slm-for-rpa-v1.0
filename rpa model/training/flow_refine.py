"""Deterministic clean-up of a model's flow after the action-name repair: add the glue steps a flow cannot run without and
remove loops that do nothing useful. Every rule below holds in all of the generator's checked flows (measured on 2,907
of them: no rule changes any of them), so it only touches flows that break a rule the platform's own flows keep.

1. connect  : email / database / file-transfer steps that work on a session, with no connect step anywhere in the flow ->
              add the connect step (sign-in values become flow inputs) before the first top-level step that uses the session.
              email/send alone is left as it is (it can send with its own server settings).
2. records  : a core/loop with iterator "list" over a Table -> add datatable/to_records before it and loop over the
              records (the item's fields stay $item.column).
3. item     : a loop whose children never use its item: when they use exactly one input variable whose name looks like
              the item (invoice_file / invoice), or exactly one single-value input that only the loop's steps use, that
              variable is replaced by the item; otherwise the loop is left as it is (the request asked for a loop).
4. empty    : a core/loop or core/if with no steps inside (and no else) is removed.
5. nested   : a loop whose only step is another loop over the same list -> the inner loop is kept, the outer one goes.
6. repeats  : a block of 1-6 read / compute steps (PURE, with outputs, not reading what they write) followed by an
              exact copy (same actions, inputs, outputs, branches) -> the copy goes; it writes the same variables, so
              no reference loses its value. Clicks, key presses, sends, writes, moves, "next" and increments are never
              touched (doing them twice is different). Not for one part of a flow built in parts. Motivation: the 2d
              composed answers (8 Dec) wrote 19.1 actions for 13.9 needed, with whole segments repeated.

refine(flow, cat, notes=None) -> notes; changes flow in place."""
import json, re

SESSION_TOOLKITS = {
    "ooa.email": ("ooa.email/connect", [("imap_host", "imap_host", "String", "Incoming mail server."),
                                        ("user", "mail_user", "String", "Mailbox user name."),
                                        ("password", "mail_password", "Credential", "Mailbox password.")]),
    "ooa.database": ("ooa.database/connect", [("server", "db_server", "String", "Database server."),
                                              ("database", "db_name", "String", "Database name."),
                                              ("user", "db_user", "String", "Database user."),
                                              ("password", "db_password", "Credential", "Database password.")]),
    "ooa.file_transfer": ("ooa.file_transfer/connect", None),      # its sign-in inputs are read from the catalog
}
NO_SESSION_NEEDED = {"ooa.email/send"}
ITERATE_LIST = ("list", None, "")
CONTAINERS = ("core/loop", "core/if")


def _bodies(n):
    for k in ("children", "else", "finally", "default"):
        if isinstance(n.get(k), list):
            yield n[k]
    for k in ("elseIf", "catch", "cases"):
        for b in n.get(k) if isinstance(n.get(k), list) else []:
            if isinstance(b, dict) and isinstance(b.get("children"), list):
                yield b["children"]


def _walk(nodes):
    for n in nodes if isinstance(nodes, list) else []:
        if isinstance(n, dict):
            yield n
            for b in _bodies(n):
                yield from _walk(b)


def _uses(obj, name):
    """True when a value (args, children...) refers to variable name: $name, ${name}, $name.field, $name$."""
    text = json.dumps(obj, ensure_ascii=False)
    return re.search(r"\$\{?" + re.escape(name) + r"(?![A-Za-z0-9_])", text) is not None


def _root(ref):
    if not isinstance(ref, str):
        return None
    m = re.fullmatch(r"\s*\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?\$?\s*", ref)
    return m.group(1) if m else None


def _declare(flow, name, type_, direction="local", description=None):
    vs = flow.setdefault("variables", [])
    if any(isinstance(v, dict) and v.get("name") == name for v in vs):
        return
    v = {"name": name, "type": type_, "direction": direction}
    if direction == "input":
        v["required"] = True
        v["description"] = description or "Added by repair."
    vs.append(v)


def _free_name(flow, base):
    taken = {v.get("name") for v in flow.get("variables", []) if isinstance(v, dict)}
    name, k = base, 2
    while name in taken:
        name, k = f"{base}_{k}", k + 1
    return name


def _step_id(flow, base):
    ids = {s.get("id") for s in _walk(flow.get("steps"))}
    sid, k = base, 2
    while sid in ids:
        sid, k = f"{base}_{k}", k + 1
    return sid


def _types(flow, cat):
    """variable -> type: declared types, then the catalog type of each step output it receives."""
    t = {v.get("name"): v.get("type") for v in flow.get("variables", []) if isinstance(v, dict)}
    for s in _walk(flow.get("steps")):
        e = cat.get(s.get("action"))
        outs = {o["name"]: o.get("type") for o in (e or {}).get("outputs", [])}
        for k, var in (s.get("out") or {}).items() if isinstance(s.get("out"), dict) else []:
            if isinstance(var, str) and outs.get(k) == "Table":
                t[var] = "Table"
    return t


# ------------------------------------------------------------------ 1. connect
def _needs_session(a, cat):
    e = cat.get(a)
    if not e or a in NO_SESSION_NEEDED or a.endswith("/connect"):
        return False
    return any(i["name"] == "session" for i in e["inputs"])


def _connect_args(flow, tk, cat):
    op, spec = SESSION_TOOLKITS[tk]
    if spec is None:
        e = cat[op]
        spec = [(i["name"], "ft_" + i["name"], "Credential" if "Credential" in str(i.get("type")) else "String",
                 f"File transfer {i['name'].replace('_', ' ')}.") for i in e["inputs"] if i["required"]]
    args = {}
    for inp, var, typ, desc in spec:
        if inp not in {i["name"] for i in cat[op]["inputs"]}:
            continue
        _declare(flow, var, typ, "input", desc)
        args[inp] = "$" + var
    if tk == "ooa.database":
        args = {"database_type": "sqlserver", **args}
    return op, args


def _add_connects(flow, cat, notes):
    steps = flow.get("steps")
    if not isinstance(steps, list):
        return
    for tk, (op, _) in SESSION_TOOLKITS.items():
        if op not in cat or any(s.get("action") == op for s in _walk(steps)):
            continue
        done = False
        for k, top in enumerate(steps):
            if done or not isinstance(top, dict):
                continue
            for s in _walk([top]):
                a = s.get("action")
                if a == op:
                    done = True
                    break
                if isinstance(a, str) and a.startswith(tk + "/") and _needs_session(a, cat):
                    _, args = _connect_args(flow, tk, cat)
                    steps.insert(k, {"id": _step_id(flow, "connect_" + tk.split(".")[-1]), "action": op,
                                     "description": "Sign in first (" + tk.split(".")[-1].replace("_", " ") + ")",
                                     "args": args})
                    notes.append(f"added the missing {op} step (the {tk.split('.')[-1]} steps need a session)")
                    done = True
                    break


# ------------------------------------------------------------------ 2-5. loops
def _fix_lists(flow, nodes, cat, notes, types):
    if not isinstance(nodes, list):
        return
    k = 0
    while k < len(nodes):
        n = nodes[k]
        if not isinstance(n, dict):
            k += 1
            continue
        for b in _bodies(n):
            _fix_lists(flow, b, cat, notes, types)
        a = n.get("action")
        args = n.get("args") if isinstance(n.get("args"), dict) else {}
        # 4. empty container
        if a in CONTAINERS and not any(len(b) for b in _bodies(n)):
            notes.append(f"removed an empty {a} step")
            nodes.pop(k)
            continue
        if a != "core/loop" or args.get("iterator") not in ITERATE_LIST:
            k += 1
            continue
        over, item = args.get("over"), args.get("as")
        root = _root(over)
        # 5. nested loop over the same list
        kids = n.get("children") or []
        if len(kids) == 1 and isinstance(kids[0], dict) and kids[0].get("action") == "core/loop" \
                and _root((kids[0].get("args") or {}).get("over")) == root and root:
            notes.append("removed a loop that only held another loop over the same list")
            nodes[k] = kids[0]
            continue
        # 2. a list loop over a Table
        if root and types.get(root) == "Table" and "ooa.datatable/to_records" in cat:
            rec = _free_name(flow, root + "_records")
            _declare(flow, rec, "List")
            nodes.insert(k, {"id": _step_id(flow, "to_records"), "action": "ooa.datatable/to_records",
                             "description": "Turn the rows into records", "args": {"table": "$" + root},
                             "out": {"records": rec}})
            args["over"] = "$" + rec
            types[rec] = "List"
            notes.append(f"added datatable/to_records: the loop went over the table {root} as a list")
            k += 1
            continue
        # 3. the item is never used
        if isinstance(item, str) and item and kids and not _uses(kids, item) \
                and not (isinstance(args.get("index"), str) and _uses(kids, args["index"])):
            cand = _lookalike_input(flow, kids, item, root) or _only_loop_input(flow, n, kids)
            if cand:
                n["children"] = json.loads(re.sub(r"\$\{?" + re.escape(cand) + r"(?![A-Za-z0-9_])\}?",
                                                  lambda m: "$" + item, json.dumps(kids, ensure_ascii=False)))
                if not _uses(flow.get("steps"), cand):
                    flow["variables"] = [v for v in flow.get("variables", []) if not (isinstance(v, dict) and v.get("name") == cand)]
                notes.append(f"the loop's steps used {cand} instead of the loop item {item}: now they use {item}")
                k += 1
                continue
            # otherwise the loop is left as it is: removing it would drop a loop the request (and the plan) asked for
        k += 1


def _lookalike_input(flow, kids, item, root):
    """The one input variable the loop's steps use whose name shares a word with the item or the list."""
    words = set(re.split(r"_+", item.lower())) | set(re.split(r"_+", (root or "").lower().rstrip("s")))
    words -= {"", "the", "a", "each", "for"}
    hits = []
    for v in flow.get("variables", []):
        if not isinstance(v, dict) or v.get("direction") != "input" or not _uses(kids, v.get("name", "")):
            continue
        vw = set(re.split(r"_+", v["name"].lower()))
        if vw & words or any(w.rstrip("s") in vw for w in words):
            hits.append(v["name"])
    return hits[0] if len(hits) == 1 else None


def _only_loop_input(flow, loop, kids):
    """The one single-value input variable the loop's steps use that no step outside the loop uses: the value the
    steps should take from the loop item (a list or table input is not one)."""
    outside = json.dumps([s for s in flow.get("steps", []) if s is not loop], ensure_ascii=False)
    hits = [v["name"] for v in flow.get("variables", [])
            if isinstance(v, dict) and v.get("direction") == "input" and v.get("type") not in ("List", "Table", "Dictionary")
            and isinstance(v.get("name"), str) and _uses(kids, v["name"]) and not _outside_uses(outside, v["name"], loop)]
    return hits[0] if len(hits) == 1 else None


def _outside_uses(outside_text, name, loop):
    """name used by a step outside the loop, or in the loop's own args (its list)."""
    pat = r"\$\{?" + re.escape(name) + r"(?![A-Za-z0-9_])"
    return re.search(pat, outside_text) is not None or re.search(pat, json.dumps(loop.get("args", {}))) is not None


MAX_REPEAT = 6
# rule 6 removes only steps that read or compute (doing them twice gives the same result): an action whose name
# starts with one of these words, with outputs. Never clicks, key presses, sends, writes, moves, "next" or increments.
PURE = re.compile(r"^(?:read|get_|extract|filter|sort|remove_duplicates|remove_empty|dedup|parse|to_|from_|row_count|"
                  r"column_|count|size|length|find|search|query|list|select|lookup|match|contains|compare|difference|"
                  r"format|convert|split|join|trim|replace_in|now|today|describe|exists|is_|has_)")
DROP_KEYS = ("id", "description", "notes", "note")


def _sig(step):
    """Everything a step is, except its id and words for people: action, inputs, outputs, and each branch with its
    own key, condition and steps (an if's children and else are different places)."""
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in DROP_KEYS}
        if isinstance(o, list):
            return [strip(x) for x in o]
        return o
    return json.dumps(strip(step), sort_keys=True)


def _pure(step):
    """A read / compute step with outputs that does not read what it writes (n = n + 1 twice is not a repeat)."""
    a = str(step.get("action") or "")
    out = step.get("out") if isinstance(step.get("out"), dict) else {}
    if a.startswith("core/") or "/" not in a or not out or not PURE.match(a.split("/", 1)[1]):
        return False
    return not any(_uses(step.get("args", {}), v) for v in out.values() if isinstance(v, str))


def _drop_repeats(nodes, notes):
    """Rule 6, in every step list (top level and inside containers): a block of 1-MAX_REPEAT pure steps followed by
    an exact copy (same actions, inputs, outputs and branches) -> the copy goes. The copy writes the same variables
    as the block before it, so nothing that read them loses its value."""
    for n in nodes:
        if isinstance(n, dict):
            for b in _bodies(n):
                _drop_repeats(b, notes)
    i = 0
    while i < len(nodes):
        for k in range(min(MAX_REPEAT, (len(nodes) - i) // 2), 0, -1):
            first, second = nodes[i:i + k], nodes[i + k:i + 2 * k]
            if not all(isinstance(x, dict) and _pure(x) for x in first + second):
                continue
            if [_sig(x) for x in first] != [_sig(x) for x in second]:
                continue
            del nodes[i + k:i + 2 * k]
            notes.append(f"removed {k} step(s) written twice in a row ({', '.join(x.get('action', '?') for x in first)})")
            break
        else:
            i += 1


def refine(flow, cat, notes=None, connects=True):
    notes = [] if notes is None else notes
    if not isinstance(flow, dict) or not isinstance(flow.get("steps"), list):
        return notes
    if connects:            # rule 6 not for one part of a flow built in parts either: the merged flow gets it
        _drop_repeats(flow["steps"], notes)
    _fix_lists(flow, flow["steps"], cat, notes, _types(flow, cat))
    if connects:            # not for one part of a flow built in parts: the merged flow gets them
        _add_connects(flow, cat, notes)
    return notes
