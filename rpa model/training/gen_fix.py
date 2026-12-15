"""Self-correction training data: a valid flow, a corrupted copy of it (the kind of mistake a small model makes) and the
problems the server reports for the corrupted copy. The model learns to read "### Previous flow" + "### Problems" and
write the corrected flow.

Corruptions (one per record, sometimes two of the checker-visible ones together):
  drop_required    a required input is left out                      "... is missing required input ..."
  wrong_input      an input name is a plausible wrong one             "... has no input ..."
  wrong_output     an output name is a plausible wrong one            "... has no output ..."
  undeclared_var   a step reads a variable under a wrong name          (kept only when repair cannot declare it away)
  invented_action  an action id that does not exist (file/rename)     "Unknown action ..."
  swap_action      a nearby real action of the same toolkit (move -> delete, copy -> move; SWAP_PAIRS: the model's
                   own top same-app wrong picks, e.g. create_workbook <-> open, from_records <-> to_records)
  drop_last        the last real step is missing (zip ... and never emails)
  drop_loop        the per-item steps are not inside their loop
  drop_session     the open / create step or the save step around Excel / Word edits is missing
G4 kinds (round 3 stage 3b, off unless --g4 / --kinds asks): the long-request mistakes the checker cannot see, so
their problems are reward_v4's code diff against the gold first, then whatever the server reports:
  dup_block        2-4 steps written again right after themselves      "steps 4-5 repeat steps 2-3"
  drop_job         a whole later job (a gold part) is missing           "job 2 (...) is missing"
  unwire           a read of an earlier step's / job's variable becomes a new input   "... never reads $files"
A record's "parts" / "glue_edges" / "gold" (wire_flows / make_jobs_data job and process rows) tell drop_job where the
jobs are; its "variables" (the earlier jobs' variables of a job row) go into the fix row too.
The problems are exactly what serving/ooa_server.py reports for that answer: the previous flow is the raw answer; the
server repairs it (repair.repair), runs ooa_reward.problems, and adds "The plan names <action> but no step of the flow
uses it." for every action of the answer's plan (ooa_format.plan_from_flow of the correct flow) that the repaired flow
lacks. A corruption that repair fixes on its own leaves no problems, the server would not ask for a fix, and no
record is written for it.

Sources: chat rows whose assistant content is a flow (combos, tools, chains, scenarios), and neutral "flow" records
(gen_targeted.py / gen_long.py output, which have the loops, Excel / Word sessions and "... then email it" endings).
Every original flow is first checked (repair + ooa_reward.problems == []); requests close to a test request (difflib
ratio > 0.8) are dropped.

Writes NEUTRAL records: {"kind": "fix", "request", "previous", "problems", "flow", "source": "fix:<corruption>:<file>"}.
Usage: python gen_fix.py CATALOG.jsonl SCHEMA.json OUT.jsonl SRC.jsonl [SRC.jsonl ...] [--n 6000] [--seed 5]
                         [--g4 | --kinds dup_block,drop_job,unwire]
"""
import copy
import difflib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ooa_format as F                                   # noqa: E402
import ooa_reward as R                                   # noqa: E402
import repair as RP                                      # noqa: E402
from gen_targeted import Checker, LeakGuard, write_jsonl   # noqa: E402

IN_WRONG = {"path": ["file_path", "filepath", "file", "filename"], "folder": ["folder_path", "directory", "dir", "path"],
            "target": ["destination", "target_folder", "dest", "to_path"], "source": ["source_path", "src", "from", "file"],
            "to": ["recipient", "email", "to_address", "recipients"], "subject": ["title", "subject_line"],
            "text": ["content", "message", "value"], "table": ["data", "datatable", "rows", "input_table"],
            "url": ["link", "address", "website"], "column": ["column_name", "field", "col"], "id": ["email_id", "message_id", "mail_id"],
            "sql": ["query", "statement"], "value": ["val", "compare_to"], "files": ["file_list", "paths"],
            "pattern": ["filter", "file_pattern", "mask"], "body": ["message", "content", "text"], "attachments": ["attachment", "files"],
            "archive": ["zip_file", "zip_path", "path"], "selector": ["element", "css", "xpath"], "message": ["text", "msg"],
            "fields": ["field_list", "keys"], "operator": ["op", "condition"], "target_folder": ["folder", "save_to", "destination"],
            "spreadsheet_id": ["sheet_id", "spreadsheet"], "access_token": ["token", "auth_token"], "save_to": ["path", "destination"],
            "labels": ["categories", "classes"], "prompt": ["question", "text"], "channel": ["channel_name", "channel_id"],
            "records": ["rows", "list"], "delimiter": ["separator", "sep"], "new_name": ["name", "rename_to"]}
OUT_WRONG = {"table": ["data", "result", "rows", "datatable"], "text": ["content", "result", "output"],
             "files": ["file_list", "paths", "result"], "path": ["file_path", "output_path", "file"], "count": ["total", "num", "n"],
             "row_count": ["rows", "count"], "records": ["rows", "list"], "value": ["result", "cell_value"], "list": ["items", "values"],
             "total": ["sum", "result"], "email": ["message", "mail"], "fields": ["data", "values", "result"],
             "label": ["category", "class"], "result": ["output", "value"], "items": ["list", "parts"]}
VERB_WRONG = {"move": ["rename", "move_file"], "copy": ["copy_file", "duplicate"], "read": ["load", "read_file", "open"],
              "write": ["save", "write_file", "export"], "list": ["list_files", "get_files", "find"], "send": ["send_email", "send_mail"],
              "extract_text": ["read_text", "get_text", "read"], "get_all_cells": ["read_sheet", "get_data", "read"],
              "write_table": ["write", "write_data"], "open": ["open_file", "load"], "zip": ["compress", "create_zip"],
              "unzip": ["extract", "decompress"], "filter": ["filter_rows", "where"], "sort": ["sort_by", "order_by"],
              "merge": ["combine", "join_pdfs"], "save_attachments": ["download_attachments", "get_attachments"],
              "get_text": ["read_text", "text"], "extract_table": ["get_table", "scrape_table"], "type_text": ["type", "fill"],
              "row_count": ["count_rows", "count"], "sum_column": ["sum", "total"], "delete": ["remove", "delete_file"],
              "query": ["select", "run_query"], "create_record": ["create", "insert"], "post_message": ["send_message", "post"]}
SWAPS = {"ooa.file/move": ["ooa.file/delete", "ooa.file/copy"], "ooa.file/copy": ["ooa.file/move", "ooa.file/delete"],
         "ooa.file/zip": ["ooa.file/unzip", "ooa.file/copy"], "ooa.file/unzip": ["ooa.file/zip"],
         "ooa.pdf/extract_text": ["ooa.pdf/read_text_ocr", "ooa.pdf/page_count"], "ooa.pdf/read_text_ocr": ["ooa.pdf/extract_text"],
         "ooa.csv/read": ["ooa.csv/write"], "ooa.csv/write": ["ooa.csv/read"], "ooa.excel/get_all_cells": ["ooa.excel/write_table"],
         "ooa.excel/write_table": ["ooa.excel/get_all_cells"], "ooa.email/send": ["ooa.email/forward", "ooa.email/reply"],
         "ooa.email/forward": ["ooa.email/send", "ooa.email/move"], "ooa.email/move": ["ooa.email/delete"],
         "ooa.datatable/filter": ["ooa.datatable/sort", "ooa.datatable/remove_duplicates"], "ooa.datatable/sort": ["ooa.datatable/filter"],
         "ooa.browser/get_text": ["ooa.browser/type_text"], "ooa.browser/type_text": ["ooa.browser/get_text", "ooa.browser/click"],
         "ooa.word/replace_text": ["ooa.word/read_text"], "ooa.folder/create": ["ooa.folder/delete"],
         "ooa.file/write_text": ["ooa.file/read_text"], "ooa.file/read_text": ["ooa.file/write_text"]}
# the same-app wrong picks the round-3 model makes most (notes/RECURSIVE_PLAN.md step 0; the pairs show up in the
# training-family probe answers too, never mined from eval answers): both directions, so own-fix (G4) rows, the DPO
# short anchors (make_rft_data ANCHOR_KINDS swap_action) and the fix prompts all cover them. file/copy <-> file/move
# is in the table above.
SWAP_PAIRS = (("ooa.excel/create_workbook", "ooa.excel/open"), ("ooa.excel/write_table", "ooa.excel/open"),
              ("ooa.datatable/from_records", "ooa.datatable/to_records"),
              ("ooa.pdf/extract_tables", "ooa.pdf/extract_text"), ("ooa.file/copy", "ooa.file/move"))
for _a, _b in SWAP_PAIRS:
    for _x, _y in ((_a, _b), (_b, _a)):
        if _y not in SWAPS.setdefault(_x, []):
            SWAPS[_x].append(_y)
CLOSERS = {"ooa.excel/close", "ooa.word/close", "ooa.browser/close", "ooa.email/disconnect", "ooa.database/disconnect",
           "ooa.file_transfer/disconnect", "ooa.powerpoint/close"}
OPEN_SAVE = {"ooa.excel/open", "ooa.excel/create_workbook", "ooa.word/open", "ooa.word/create_document", "ooa.excel/save",
             "ooa.word/save", "ooa.excel/save_as", "ooa.word/save_as"}
def real_steps(flow, cat):
    """Non-core steps whose action is in the catalog (an earlier corruption may have invented one)."""
    return [s for s in R.walk(flow.get("steps")) if s.get("action") in cat and not s["action"].startswith("core/")]


def parent_list(nodes, target):
    """The step list that holds target (by identity) and its index."""
    for k, n in enumerate(nodes):
        if n is target:
            return nodes, k
        for b in R.bodies(n):
            got = parent_list(b, target)
            if got:
                return got
    return None


def wrong_name(name, table, valid, rng):
    cands = [c for c in table.get(name, []) if c not in valid]
    if not cands:
        cands = [c for c in (name + "_name", name + "_path", name + "_value", "input_" + name) if c not in valid]
    return rng.choice(cands)


# corruptions: each changes the flow copy in place and returns True, or None when it does not apply to this flow.

def c_drop_required(f, cat, rng):
    cand = [(s, i["name"]) for s in real_steps(f, cat) for i in cat[s["action"]]["inputs"]
            if i["required"] and i["name"] in (s.get("args") or {})]
    if not cand:
        return None
    s, k = rng.choice(cand)
    s["args"].pop(k)
    return True


def c_wrong_input(f, cat, rng):
    cand = [s for s in real_steps(f, cat) if s.get("args")]
    if not cand:
        return None
    s = rng.choice(cand)
    k = rng.choice(list(s["args"]))
    valid = {i["name"] for i in cat[s["action"]]["inputs"]}
    new = wrong_name(k, IN_WRONG, valid | set(s["args"]), rng)
    s["args"] = {(new if x == k else x): v for x, v in s["args"].items()}
    return True


def c_wrong_output(f, cat, rng):
    cand = [s for s in real_steps(f, cat) if s.get("out")]
    if not cand:
        return None
    s = rng.choice(cand)
    k = rng.choice(list(s["out"]))
    valid = {o["name"] for o in cat[s["action"]]["outputs"]}
    new = wrong_name(k, OUT_WRONG, valid | set(s["out"]), rng)
    s["out"] = {(new if x == k else x): v for x, v in s["out"].items()}
    return True


def c_undeclared(f, cat, rng):
    declared = {v["name"] for v in f.get("variables", [])}
    cand = [(s, k, r) for s in R.walk(f.get("steps")) for k, v in (s.get("args") or {}).items()
            if isinstance(v, str) for r in R.refs(v)]
    if not cand:
        return None
    s, k, r = rng.choice(cand)
    opts = [x for x in (r + "s", r + "_list", "my_" + r, r[:-1] if r.endswith("s") else r + "_1", r + "_value", "result", "data",
                        "input_" + r) if x not in declared and x != r]
    new = rng.choice(opts)
    v = s["args"][k]
    s["args"][k] = re.sub(r"\$\{\s*" + re.escape(r) + r"\b", "${" + new, re.sub(r"\$" + re.escape(r) + r"\b", "$" + new, v))
    return True if s["args"][k] != v else None


def c_invented(f, cat, rng):
    cand = [s for s in real_steps(f, cat) if s["action"].split("/")[1] in VERB_WRONG]
    if not cand:
        return None
    s = rng.choice(cand)
    tk, verb = s["action"].split("/")
    opts = [f"{tk}/{w}" for w in VERB_WRONG[verb] if f"{tk}/{w}" not in cat
            and not difflib.get_close_matches(f"{tk}/{w}", list(cat), n=1, cutoff=0.88)]
    if not opts:
        return None
    s["action"] = rng.choice(opts)
    return True


def c_swap(f, cat, rng):
    cand = [s for s in real_steps(f, cat) if s["action"] in SWAPS and any(x in cat for x in SWAPS[s["action"]])]
    if not cand:
        return None
    s = rng.choice(cand)
    s["action"] = rng.choice([x for x in SWAPS[s["action"]] if x in cat])
    s["description"] = cat[s["action"]]["description"].split(";")[0].rstrip(".")[:140]
    return True


def c_drop_last(f, cat, rng):
    top = f.get("steps") or []
    idx = [k for k, s in enumerate(top) if s.get("action") not in CLOSERS]
    if len(top) < 2 or not idx:
        return None
    k = idx[-1]
    if k == 0:
        return None
    top.pop(k)
    return True


def c_drop_loop(f, cat, rng):
    loops = [s for s in R.walk(f.get("steps")) if s.get("action") == "core/loop" and s.get("children")]
    if not loops:
        return None
    lp = rng.choice(loops)
    got = parent_list(f["steps"], lp)
    if not got:
        return None
    lst, k = got
    lst[k:k + 1] = lp["children"]
    return True


def c_drop_session(f, cat, rng):
    cand = [s for s in R.walk(f.get("steps")) if s.get("action") in OPEN_SAVE]
    if not cand:
        return None
    s = rng.choice(cand)
    lst, k = parent_list(f["steps"], s)
    lst.pop(k)
    return True


# G4 corruptions (round 3, stage 3b): the mistakes the model makes on long requests. The server's checker usually
# sees nothing wrong with them, so their problems are the code diff against the gold (reward_v4's plain words:
# "steps 6-9 repeat steps 2-5", "job 2 (...) is missing", "... never reads $files"). They take the gold record
# (parts / glue_edges / variables) as well; off unless asked (--g4 or --kinds).

def _real_acts(step):
    return [s["action"] for s in R.walk([step]) if isinstance(s.get("action"), str) and not s["action"].startswith("core/")]


def _new_ids(steps, used):
    """Fresh ids for a copied block (in place), never one already in the flow."""
    for s in R.walk(steps):
        if isinstance(s.get("id"), str):
            base, k = s["id"], 2
            while f"{base}_{k}" in used:
                k += 1
            s["id"] = f"{base}_{k}"
            used.add(s["id"])


def c_dup_block(f, cat, rng, gold=None):
    """A run of 2-4 steps written again right after itself (the loop a small model falls into on long flows)."""
    lists = [f["steps"]] + [b for s in R.walk(f.get("steps")) for b in R.bodies(s)]
    cand = []
    for lst in lists:
        for i in range(len(lst)):
            for n in (2, 3, 4):
                block = lst[i:i + n]
                if len(block) == n and sum(len(_real_acts(s)) for s in block) >= 2 \
                        and not any(s.get("action") in CLOSERS for s in block):
                    cand.append((lst, i, n))
    if not cand:
        return None
    lst, i, n = rng.choice(cand)
    block = copy.deepcopy(lst[i:i + n])
    _new_ids(block, {s.get("id") for s in R.walk(f.get("steps"))})
    lst[i + n:i + n] = block
    return True


def gold_parts(gold):
    """The gold's parts (real actions per job), from the record or its "gold"; None when it has fewer than 2."""
    if not isinstance(gold, dict):
        return None
    parts = gold.get("parts") or (gold.get("gold") or {}).get("parts")
    if not isinstance(parts, list) or len(parts) < 2 or not all(isinstance(p, list) for p in parts):
        return None
    return parts


def top_owners(steps, parts):
    """The part (index) of each top-level step: the gold's real actions in walk order, cut into parts; a step with no
    real action goes with the step before it (the first part when none). None when the flow does not follow parts."""
    flat = [(k, a) for k, p in enumerate(parts) for a in p if isinstance(a, str) and not a.startswith("core/")]
    owners, ptr, cur = [], 0, 0
    for s in steps:
        acts = _real_acts(s)
        if acts:
            if ptr >= len(flat) or flat[ptr][1] != acts[0]:
                return None
            cur = flat[ptr][0]
            ptr += len(acts)
        owners.append(cur)
    return owners if ptr == len(flat) else None


def c_drop_job(f, cat, rng, gold=None):
    """One whole job (a part of the gold, never the first) is missing: its top-level steps are gone."""
    parts = gold_parts(gold)
    if not parts:
        return None
    owners = top_owners(f.get("steps") or [], parts)
    if owners is None:
        return None
    ks = [k for k in range(1, len(parts)) if k in owners and sum(1 for o in owners if o != k)]
    if not ks:
        return None
    big = [k for k in ks if len(parts[k]) >= 2]
    k = (big or ks)[-1] if rng.random() < 0.5 else rng.choice(big or ks)      # the last job most often
    f["steps"] = [s for s, o in zip(f["steps"], owners) if o != k]
    return True


UNWIRE_SKIP = ("core/log", "core/comment", "core/set", "core/delay")


def c_unwire(f, cat, rng, gold=None):
    """A read of what an earlier step (or an earlier job: a given variable) made is replaced by a new input of the
    flow's own, so the join is lost: the flow asks the user for it instead of reading it."""
    made = {nm for s in R.walk(f.get("steps")) for nm in (s.get("out") or {}).values() if isinstance(nm, str)}
    given = {v.get("name") if isinstance(v, dict) else v for v in (gold or {}).get("variables") or []}
    glue_to = {(e.get("to") or {}).get("id") if isinstance(e.get("to"), dict) else e.get("to")
               for e in (gold or {}).get("glue_edges") or ((gold or {}).get("gold") or {}).get("glue_edges") or []
               if isinstance(e, dict)}
    loop_items = {s["args"]["as"] for s in R.walk(f.get("steps")) if s.get("action") == "core/loop"
                  and isinstance((s.get("args") or {}).get("as"), str)}
    cand = [(s, k, r) for s in R.walk(f.get("steps")) if s.get("action") not in UNWIRE_SKIP
            for k, v in (s.get("args") or {}).items() if isinstance(v, str) and k != "as"
            for r in sorted(R.refs(v)) if (r in made or r in given) and r not in loop_items]
    if not cand:
        return None
    pref = [c for c in cand if c[0].get("id") in glue_to or c[2] in given]
    s, k, r = rng.choice(pref or cand)
    declared = {v.get("name") for v in f.get("variables") or [] if isinstance(v, dict)}
    opts = [x for x in IN_WRONG.get(k, []) + [k, "input_" + r, r + "_path", "my_" + r]
            if x not in declared and x not in made and x not in given and x != r and re.match(r"^[A-Za-z_]\w*$", x)]
    if not opts:
        return None
    new = opts[0] if rng.random() < 0.5 else rng.choice(opts)
    v = s["args"][k]
    s["args"][k] = re.sub(r"\$\{\s*" + re.escape(r) + r"\b", "${" + new, re.sub(r"\$" + re.escape(r) + r"\b", "$" + new, v))
    if s["args"][k] == v:
        return None
    typ = next((x.get("type") for x in f.get("variables") or [] if isinstance(x, dict) and x.get("name") == r), None)
    f.setdefault("variables", []).append({"name": new, "type": typ or "String", "direction": "input", "required": True})
    return True


CORRUPT = {"drop_required": (c_drop_required, 14), "wrong_input": (c_wrong_input, 14), "wrong_output": (c_wrong_output, 8),
           "undeclared_var": (c_undeclared, 0), "invented_action": (c_invented, 10), "swap_action": (c_swap, 10),
           "drop_last": (c_drop_last, 16), "drop_loop": (c_drop_loop, 16), "drop_session": (c_drop_session, 12)}
# G4 kinds, their weights when drawn together with the others (--g4), and the problem words that must come out of
# the diff for the row to be kept (a corruption reward_v4 cannot name teaches nothing)
G4 = {"dup_block": (c_dup_block, 12), "drop_job": (c_drop_job, 12), "unwire": (c_unwire, 12)}
G4_WORDS = {"dup_block": "repeat steps", "drop_job": " is missing", "unwire": "never reads"}
# undeclared_var only goes with another corruption: repair declares a misnamed variable, so alone the server sees nothing
VISIBLE = ["drop_required", "wrong_input", "wrong_output", "undeclared_var", "invented_action"]


def server_problems(previous, flow, cat):
    """What serving/ooa_server.py reports for the raw answer `previous` whose plan is the correct flow's plan."""
    fixed, _ = RP.repair(previous, cat)
    probs = R.problems(json.dumps(fixed, separators=(",", ":"), ensure_ascii=False))
    probs += [f"The plan names {a} but no step of the flow uses it."
              for a in F.plan_coverage(F.plan_from_flow(flow, cat), fixed)]
    return probs


def corrupt(flow, kinds, cat, rng):
    f = copy.deepcopy(flow)
    for kind in kinds:
        if CORRUPT[kind][0](f, cat, rng) is None:
            return None, None
    if not f.get("steps") or f == flow:
        return None, None
    probs = server_problems(f, flow, cat)
    if not probs:                                  # repair fixes it, or nothing the server can see: no retry happens
        return None, None
    return f, probs


def v4_gold(rec, flow):
    """A reward_v4 gold for a source record: its flow, request, given variables, parts and glue edges."""
    g = rec.get("gold") if isinstance(rec.get("gold"), dict) else {}
    return {"kind": "flow", "flow": flow, "request": rec.get("request") or "", "variables": rec.get("variables") or [],
            "parts": rec.get("parts") or g.get("parts"), "glue_edges": rec.get("glue_edges") or g.get("glue_edges")}


def diff_problems(previous, gold, cat):
    """reward_v4's plain-word problems of the flow `previous` against the gold dict (the code diff), and its label."""
    import reward_v4 as V
    text = F.render_flow_answer(previous, cat, F.ANSWER_FULL)
    r = V.reward(gold, text)
    return list(r.get("problems") or []), r.get("label", "ok")


def fix_problems(previous, gold, cat, server=True):
    """The problems a G4 fix row shows: the diff's words first, then what the server itself reports (when the
    checker is configured)."""
    probs, label = diff_problems(previous, gold, cat)
    if server and R._SV is not None:
        try:
            probs += [p for p in server_problems(previous, gold["flow"], cat) if p not in probs]
        except Exception:
            pass
    return probs, label


def corrupt_g4(rec, flow, kind, cat, rng, server=True):
    """(corrupted flow, problems, label) for one G4 kind on a source record, or (None, None, None) when the kind does
    not apply or the diff does not name it."""
    gold = v4_gold(rec, flow)
    f = copy.deepcopy(flow)
    if G4[kind][0](f, cat, rng, gold) is None or not f.get("steps") or f == flow:
        return None, None, None
    probs, label = fix_problems(f, gold, cat, server)
    if not any(G4_WORDS[kind] in p for p in probs):
        return None, None, None
    return f, probs, label


def main():
    args = sys.argv[1:]
    n, seed = 6000, 5
    kinds_arg = None
    if "--g4" in args:                               # the G4 kinds drawn along with the others
        args.remove("--g4"); kinds_arg = list(CORRUPT) + list(G4)
    if "--kinds" in args:                            # only these kinds (comma separated)
        k = args.index("--kinds"); kinds_arg = args[k + 1].split(","); del args[k:k + 2]
        bad = [x for x in kinds_arg if x not in CORRUPT and x not in G4]
        if bad:
            raise SystemExit(f"unknown corruption kind(s): {bad}")
    if "--n" in args:
        k = args.index("--n"); n = int(args[k + 1]); del args[k:k + 2]
    if "--seed" in args:
        k = args.index("--seed"); seed = int(args[k + 1]); del args[k:k + 2]
    cat_path, schema, out, srcs = args[0], args[1], args[2], args[3:]
    rng = random.Random(seed)
    checker, guard = Checker(cat_path, schema), LeakGuard()
    cat = checker.cat
    pool, why = [], Counter()
    for p in srcs:
        name = Path(p).stem
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            row = json.loads(l)
            meta = {}
            if row.get("kind") == "flow":                  # a neutral record (gen_targeted.py / gen_long.py output)
                user, ans = row.get("request"), json.dumps(row.get("flow"))
                meta = {k: row[k] for k in ("request", "variables", "parts", "glue_edges", "gold") if row.get(k)}
            else:
                m = row.get("messages") or []
                user = next((x["content"] for x in m if x["role"] == "user"), None)
                ans = next((x["content"] for x in m if x["role"] == "assistant"), None)
            try:
                flow = json.loads(ans)
                assert isinstance(flow, dict) and flow.get("steps")
            except Exception:
                why["not a flow"] += 1
                continue
            if not user or guard.leaks(user):
                why["close to a test request"] += 1
                continue
            good = checker.check(flow)
            if good is None:
                why["source flow fails the checker"] += 1
                continue
            pool.append((user.strip(), good, name, meta))
    rng.shuffle(pool)
    table = dict(CORRUPT, **G4)
    names, weights = zip(*[(k, table[k][1]) for k in (kinds_arg or CORRUPT)])
    double = kinds_arg is None or set(VISIBLE) <= set(kinds_arg)
    rows, made, seen, used = [], Counter(), set(), Counter()
    tries = 0
    while len(rows) < n and tries < n * 30:
        tries += 1
        kinds = sorted(rng.sample(VISIBLE, 2)) if double and rng.random() < 0.12 else [rng.choices(names, weights)[0]]
        for _ in range(40):                        # find a flow this corruption applies to (loops and sessions are rarer)
            k = rng.randrange(len(pool))
            if used[k] >= 2:                       # at most two corrupted copies of one source flow
                continue
            req, flow, src, meta = pool[k]
            if kinds[0] in G4:
                prev, probs, _ = corrupt_g4(dict(meta, request=req), flow, kinds[0], cat, rng)
            else:
                prev, probs = corrupt(flow, kinds, cat, rng)
            if prev is not None:
                break
        else:
            why["corruption does not apply"] += 1
            continue
        key = json.dumps(prev, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        used[k] += 1
        label = "+".join(kinds)
        made[label] += 1
        row = {"kind": "fix", "request": req, "previous": prev, "problems": probs, "flow": flow,
               "source": f"fix:{label}:{src}"}
        if meta.get("variables"):                 # a job row: the earlier jobs' variables, as the server passes them
            row["variables"] = meta["variables"]
        rows.append(row)
    write_jsonl(out, rows)
    print(f"{len(rows)} records from {len(pool)} valid source flows | source checker pass {checker.ok}/{checker.n}"
          f" | kinds {dict(made.most_common())} | skipped {dict(why)}")


if __name__ == "__main__":
    main()
