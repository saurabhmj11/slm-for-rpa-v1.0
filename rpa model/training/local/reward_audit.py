"""The blocking reward audit of round 3 (notes/ROUND_4_PLAN.md B, C step 1): no GPU work until it passes.

(a) Code corruptions: every gold flow is rendered as the model would answer it (compact plan + flow) and broken one
    way at a time (CORRUPTIONS: a step dropped, the last job dropped, a block repeated, repeats split by logs, a
    repeated step with new args, distinct padding, an edge unwired, every name declared up front without its
    producer, a dead output, a step moved out of its loop, a consumer moved before its producer, a wrong action of
    the same toolkit, a loop unwrapped, a given variable not read). For each corruption the share of golds whose
    reward_v4 beats the broken answer must be at least --min-beat (0.98).
(b) With --answers (logged dev answers, one JSON per line: the gold as "gold" (a reward_v4 gold dict) or as record
    fields ("flow", "request", "parts", "variables", ...); the answer as "answer" / "text" / "output"; the whole-right
    label as "right" / "whole_right" / "correct"; optional "ended", "tokens", "must"): the AUC of reward_v4 against
    whole-right must be at least --min-auc (0.90) and beat the AUC of eval_pc.recall_in_order (must = the row's
    "must", else the gold's real actions).

Golds: --gold FILE (records with a flow; "parts" / "gold".parts, "glue_edges", "variables" are used when there) and/or
--records FILE (generator records: --n golds made here, a third single flows, a third two or three flows joined by
compose_flows.join_flows with their gold parts, a third job rows of such joins rebuilt by make_jobs_data.prefix_jobs,
with the earlier jobs' variables given). Pure CPU, no torch.

    python training/local/reward_audit.py --gold wired_records.jsonl --records records.jsonl --n 600 \\
        [--answers dev_answers.jsonl] [--out reward_audit.json]

Exit code 0 when every check passes, 1 when one fails, 2 when there is nothing to audit.
"""
import argparse
import copy
import json
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
for p in (TRAINING, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
import ooa_format as F    # noqa: E402
import ooa_reward as R    # noqa: E402
import reward_v4 as V     # noqa: E402

MIN_BEAT = 0.98
MIN_AUC = 0.90
MIN_CASES = 20            # a corruption that applies to fewer golds is reported but does not fail the audit


# ---------------------------------------------------------------------------------------------- corruptions
def _lists(flow):
    """Every step list of a flow (top level and every container body), with its steps."""
    out = [flow["steps"]]
    for s in R.walk(flow["steps"]):
        for b in R.bodies(s):
            out.append(b)
    return out


def _real(flow):
    return [s for s in R.walk(flow["steps"]) if not str(s.get("action", "")).startswith("core/")]


def _remove(flow, step):
    for lst in _lists(flow):
        for k, x in enumerate(lst):
            if x is step:
                del lst[k]
                return True
    return False


def _strip_ids(steps):
    for s in R.walk(steps):
        s.pop("id", None)
    return steps


def drop_step(flow, gold, rng):
    real = _real(flow)
    if len(real) < 2:
        return None
    _remove(flow, rng.choice(real))
    return flow


def drop_job(flow, gold, rng):
    parts = gold.parts
    if not parts or len(parts) < 2 or not parts[-1]:
        return None
    nodes = R.walk_tree(flow["steps"])
    last = set(parts[-1])
    doomed = [nodes[i]["step"] for i in sorted(last) if not any(p in last for p, _ in nodes[i]["path"])]
    for st in doomed:
        _remove(flow, st)
    return flow if _real(flow) else None


def _run(flow, rng, min_len=2):
    top = flow["steps"]
    starts = [k for k in range(len(top) - min_len + 1)
              if any(not str(s.get("action", "")).startswith("core/") for s in top[k:k + min_len])
              and all(s.get("action") not in V.SKIP for s in top[k:k + min_len])]
    if not starts:
        return None
    k = rng.choice(starts)
    n = min_len + (1 if k + min_len < len(top) and rng.random() < 0.4 else 0)
    return k, n


def dup_block(flow, gold, rng):
    got = _run(flow, rng)
    if got is None:
        return None
    k, n = got
    flow["steps"][k + n:k + n] = _strip_ids(copy.deepcopy(flow["steps"][k:k + n]))
    return flow


def dup_logs(flow, gold, rng):
    got = _run(flow, rng)
    if got is None:
        return None
    k, n = got
    flow["steps"][k + n:k + n] = [{"action": "core/log", "args": {"message": "next"}}] + \
        _strip_ids(copy.deepcopy(flow["steps"][k:k + n]))
    return flow


def _alter(args):
    for key, v in args.items():
        if isinstance(v, str) and "$" not in v:
            args[key] = v + "_2"
            return True
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            args[key] = v + 1
            return True
    return False


def dup_varied(flow, gold, rng):
    real = [s for s in flow["steps"] if not str(s.get("action", "")).startswith("core/")]
    if not real:
        return None
    st = rng.choice(real)
    new = _strip_ids([copy.deepcopy(st)])[0]
    if not _alter(new.setdefault("args", {})):
        return None
    k = flow["steps"].index(st)
    flow["steps"].insert(k + 1, new)
    return flow


PAD = [{"action": "ooa.file/write_text", "args": {"path": "C:\\Temp\\notes.txt", "text": "done"}},
       {"action": "ooa.file/exists", "args": {"path": "C:\\Temp\\flag.txt"}},
       {"action": "ooa.file/create_folder", "args": {"path": "C:\\Temp\\out"}},
       {"action": "ooa.file/write_text", "args": {"path": "C:\\Temp\\log.txt", "text": "ok"}}]


def pad_distinct(flow, gold, rng):
    have = set(R.actions_of(flow))
    pads = [p for p in PAD if p["action"] in V._cat() and p["action"] not in have]
    pads = list({p["action"]: p for p in pads}.values())
    if len(pads) < 2:
        return None
    for p in rng.sample(pads, 2):
        flow["steps"].insert(rng.randint(0, len(flow["steps"])), copy.deepcopy(p))
    return flow


def _rename_read(value, old, new):
    """value with its reads of variable old renamed to new."""
    if isinstance(value, str):
        import re
        return re.sub(r"\$(\{\s*)?" + re.escape(old) + r"(?![\w])", lambda m: "$" + (m.group(1) or "") + new, value)
    if isinstance(value, list):
        return [_rename_read(x, old, new) for x in value]
    if isinstance(value, dict):
        if set(value) == {"literal"}:
            return value
        return {k: _rename_read(x, old, new) for k, x in value.items()}
    return value


def _edge(flow, rng, producer_real=True, given=()):
    """A random (consumer step, arg key, variable name, producer step or None) read of the flow."""
    G = V.Graph(flow, set(given))
    cands = []
    for i, k, nm, src in G.reads:
        if k == "elseIf":
            continue
        if isinstance(src, tuple) and src[0] != "given":
            p = src[0]
            if producer_real and (G.act[p].startswith("core/") or src[1] in ("as", "index")):
                continue
            cands.append((G.nodes[i]["step"], k, nm, G.nodes[p]["step"]))
    return rng.choice(cands) if cands else None


def unwire(flow, gold, rng):
    e = _edge(flow, rng, given=gold.given)
    if e is None:
        return None
    c, k, nm, _ = e
    c["args"][k] = _rename_read(c["args"][k], nm, nm + "_list" if not nm.endswith("_list") else nm + "_2")
    return flow


def dead_output(flow, gold, rng):
    e = _edge(flow, rng, given=gold.given)
    if e is None:
        return None
    c, k, nm, _ = e
    c["args"][k] = "the " + nm.replace("_", " ")
    return flow


def upfront(flow, gold, rng):
    """The producer of a read dropped, and every name declared up front as an input (a full answer)."""
    e = _edge(flow, rng, given=gold.given)
    if e is None:
        return None
    _, _, nm, p = e
    if len(_real(flow)) < 2:
        return None
    _remove(flow, p)
    full = F.expand_flow(F.compact_flow(flow), V._cat(), gold.request, known=gold.known)
    for v in full["variables"]:
        v["direction"] = "input"
    return full, F.ANSWER_FULL


def out_of_loop(flow, gold, rng):
    """The first step of a loop body that is not a log / set / comment / delay (their place is not scored) moved to
    right after the loop."""
    loops = [(lst, k) for lst in _lists(flow) for k, s in enumerate(lst)
             if s.get("action") == "core/loop" and any(c.get("action") not in V.SKIP for c in s.get("children") or [])]
    if not loops:
        return None
    lst, k = rng.choice(loops)
    body = lst[k]["children"]
    child = body.pop(next(j for j, c in enumerate(body) if c.get("action") not in V.SKIP))
    if not lst[k]["children"]:
        lst[k]["children"] = [{"action": "core/log", "args": {"message": "item"}}]
    lst.insert(k + 1, child)
    return flow


def swap_dependent(flow, gold, rng):
    top = flow["steps"]
    G = V.Graph(flow, set(gold.given))
    pos = {id(s): k for k, s in enumerate(top)}
    top_of = {}
    for n in G.nodes:
        root = n["path"][0][0] if n["path"] else n["i"]
        top_of[n["i"]] = pos.get(id(G.nodes[root]["step"]))
    pairs = sorted({(top_of[p], top_of[c]) for p, _, c, _ in G.edges
                    if top_of.get(p) is not None and top_of.get(c) is not None and top_of[p] < top_of[c]})
    if not pairs:
        return None
    a, b = rng.choice(pairs)
    top[a], top[b] = top[b], top[a]
    return flow


def wrong_action(flow, gold, rng):
    cat = V._cat()
    real = _real(flow)
    rng.shuffle(real)
    for st in real:
        kit = st["action"].split("/")[0]
        keys = set((st.get("args") or {}))
        alts = V.alternatives().get(st["action"], set())
        others = [a for a, e in cat.items() if a.startswith(kit + "/") and a != st["action"] and a not in alts
                  and keys <= {i["name"] for i in e.get("inputs") or []}]
        if others:
            st["action"] = rng.choice(sorted(others))
            return flow
    return None


def drop_loop(flow, gold, rng):
    loops = [(lst, k) for lst in _lists(flow) for k, s in enumerate(lst)
             if s.get("action") == "core/loop" and s.get("children")]
    if not loops:
        return None
    lst, k = rng.choice(loops)
    lst[k:k + 1] = lst[k]["children"]
    return flow


def drop_given(flow, gold, rng):
    if not gold.given:
        return None
    G = V.Graph(flow, set(gold.given))
    reads = [(G.nodes[i]["step"], k, nm) for i, k, nm in G.given_reads if k != "elseIf"]
    if not reads:
        return None
    c, k, nm = rng.choice(reads)
    c["args"][k] = _rename_read(c["args"][k], nm, nm + "_new")
    return flow


CORRUPTIONS = {"drop_step": drop_step, "drop_job": drop_job, "dup_block": dup_block, "dup_logs": dup_logs,
               "dup_varied": dup_varied, "pad_distinct": pad_distinct, "unwire": unwire, "upfront": upfront,
               "dead_output": dead_output, "out_of_loop": out_of_loop, "swap_dependent": swap_dependent,
               "wrong_action": wrong_action, "drop_loop": drop_loop, "drop_given": drop_given}


def corrupt(name, gold, rng):
    """(answer text of the corrupted gold, or None when the corruption does not apply)."""
    got = CORRUPTIONS[name](copy.deepcopy(gold.flow), gold, rng)
    if got is None:
        return None
    flow, fmt = got if isinstance(got, tuple) else (got, F.ANSWER_COMPACT)
    if not flow.get("steps"):
        return None
    return F.render_flow_answer(flow, V._cat(), fmt)


# ---------------------------------------------------------------------------------------------- golds
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def gold_of_record(rec):
    """A reward_v4 gold dict from a record (generator, composed, job or wired row), or None."""
    if isinstance(rec.get("gold"), dict) and isinstance(rec["gold"].get("flow"), (dict, str)):
        return rec["gold"]
    flow = rec.get("flow")
    if isinstance(flow, str):
        try:
            flow = json.loads(flow)
        except ValueError:
            return None
    if rec.get("kind", "flow") != "flow" or not isinstance(flow, dict) or not flow.get("steps"):
        return None
    parts = rec.get("parts")
    if not (isinstance(parts, list) and parts and not all(isinstance(x, int) for x in parts)):
        parts = (rec.get("gold") or {}).get("parts") if isinstance(rec.get("gold"), dict) else None
    g = {"kind": "flow", "flow": flow, "request": rec.get("request") or "", "source": rec.get("source", "")}
    inner = rec.get("gold") if isinstance(rec.get("gold"), dict) else {}
    for k in ("variables", "glue_edges", "glue_steps", "tokens"):
        if rec.get(k) or inner.get(k):
            g[k] = rec.get(k) or inner[k]
    if parts:
        g["parts"] = parts
    return g


def made_golds(records, n, seed):
    """n golds from generator records: single flows, joins of 2-3 flows of different families (with gold parts) and
    job rows of such joins (job 2 or 3 of the prefix rebuild, the earlier jobs' variables given)."""
    import compose_flows as C
    import make_jobs_data as M
    rng = random.Random(seed)
    by = M.by_family(records)
    fams = sorted(by)
    out, tries = [], 0
    while len(out) < n and tries < n * 20 and fams:
        tries += 1
        kind = len(out) % 3
        if kind == 0 or len(fams) < 2:
            r = rng.choice(by[rng.choice(fams)])
            out.append({"kind": "flow", "flow": r["flow"], "request": r["request"], "source": r.get("source", "")})
            continue
        k = 3 if rng.random() < 0.4 and len(fams) >= 3 else 2
        recs = [rng.choice(by[f]) for f in rng.sample(fams, k)]
        flows = [r["flow"] for r in recs]
        joined = C.join_flows(flows)
        if joined is None:
            continue
        req = " Then ".join(r["request"].rstrip(". ") for r in recs) + "."
        if kind == 1:
            out.append({"kind": "flow", "flow": joined, "request": req, "parts": C.gold_parts(recs),
                        "source": "audit:join"})
            continue
        built = M.prefix_jobs(flows)
        if not built:
            continue
        j = rng.randrange(1, len(built))
        flow, given = built[j]
        if not flow.get("steps"):
            continue
        out.append({"kind": "flow", "flow": flow, "request": recs[j]["request"], "variables": given,
                    "source": "audit:job"})
    return out


# ---------------------------------------------------------------------------------------------- audit
def audit_corruptions(golds, seed=7, names=None, log=print):
    rng = random.Random(seed)
    names = names or list(CORRUPTIONS)
    stats = {k: Counter() for k in names}
    losses = defaultdict(list)
    gold_low = []
    for gd in golds:
        try:
            gold = V.Gold(gd)
        except Exception:                       # a malformed record: skipped, counted
            stats.setdefault("_bad_gold", Counter())["n"] += 1
            continue
        if gold.flow is None:
            continue
        gtext = F.render_flow_answer(gold.flow, V._cat(), F.ANSWER_COMPACT)
        gt = V.reward(gold, gtext)["total"]
        if gt < 0.95:
            gold_low.append({"source": gd.get("source"), "total": gt})
        for name in names:
            txt = corrupt(name, gold, rng)
            if txt is None:
                continue
            r = V.reward(gold, txt)
            stats[name]["n"] += 1
            if gt > r["total"] + 1e-9:
                stats[name]["beat"] += 1
            elif len(losses[name]) < 5:
                losses[name].append({"source": gd.get("source"), "gold": gt, "corrupt": r["total"],
                                     "label": r.get("label"), "problems": r.get("problems", [])[:3]})
            stats[name]["labels:" + str(r.get("label"))] += 1
            stats[name]["sum_drop"] += round(gt - r["total"], 4)
    out = {}
    for name in names:
        c = stats[name]
        n = c["n"]
        share = c["beat"] / n if n else None
        out[name] = {"n": n, "beat": c["beat"], "share": round(share, 4) if share is not None else None,
                     "mean_drop": round(c["sum_drop"] / n, 4) if n else None,
                     "labels": {k[7:]: v for k, v in c.most_common() if k.startswith("labels:")},
                     "losses": losses[name]}
        log(f"  {name:15s} n={n:5d}  gold beats it {share if share is not None else '-':>6}  "
            f"mean drop {out[name]['mean_drop']}")
    return out, gold_low


def auc(scores, labels):
    """Mann-Whitney AUC of scores against 0/1 labels (ties count half); None without both classes."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    rank = {}
    order = sorted(scores)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and order[j] == order[i]:
            j += 1
        rank[order[i]] = (i + j + 1) / 2.0          # mean rank of the tie, 1-based
        i = j
    rsum = sum(rank[s] for s in pos)
    return (rsum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def _label(row):
    for k in ("right", "whole_right", "correct", "solved"):
        if k in row:
            return bool(row[k])
    return None


def audit_answers(rows, log=print):
    from eval_pc import recall_in_order
    rs, recs, ys, skipped = [], [], [], 0
    for row in rows:
        gd = row.get("gold") if isinstance(row.get("gold"), dict) else gold_of_record(row)
        text = row.get("answer") or row.get("text") or row.get("output")
        y = _label(row)
        if gd is None or text is None or y is None:
            skipped += 1
            continue
        if not gd.get("request") and row.get("request"):
            gd = dict(gd, request=row["request"])
        r = V.reward(gd, text, ended=row.get("ended", True), tokens=row.get("tokens") or 0)["total"]
        g = V.Gold(gd)
        must = row.get("must") or ([g.graph.act[i] for i in g.graph.real] if g.graph else [])
        ans = F.parse_answer(text, expand=True, catalog=V._cat(), request=gd.get("request"))
        flow = F.flow_object(ans.get("flow_text")) if ans.get("flow_text") else None
        got = R.actions_of(flow) if isinstance(flow, dict) else []
        rs.append(r)
        recs.append(recall_in_order(must, got))
        ys.append(y)
    a_r, a_rec = auc(rs, ys), auc(recs, ys)
    log(f"  answers {len(ys)} (skipped {skipped}), whole-right {sum(ys)}: AUC reward_v4 {a_r}, "
        f"recall_in_order {a_rec}")
    return {"n": len(ys), "skipped": skipped, "right": sum(ys), "auc_reward_v4": a_r, "auc_recall_in_order": a_rec}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", action="append", default=[], help="records with gold flows (repeatable)")
    ap.add_argument("--records", default=None, help="generator records: --n golds are made from them")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--max-golds", type=int, default=3000, help="at most this many golds from --gold files")
    ap.add_argument("--answers", default=None, help="logged dev answers with gold and whole-right label")
    ap.add_argument("--catalog", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="only these corruptions")
    ap.add_argument("--min-beat", type=float, default=MIN_BEAT)
    ap.add_argument("--min-auc", type=float, default=MIN_AUC)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="reward_audit.json")
    a = ap.parse_args(argv)
    V.configure(a.catalog)
    golds = []
    for p in a.gold:
        rows = read_jsonl(p)
        random.Random(a.seed).shuffle(rows)
        got = [g for g in (gold_of_record(r) for r in rows) if g][:a.max_golds]
        print(f"golds from {p}: {len(got)}")
        golds += got
    if a.records:
        recs = read_jsonl(a.records)
        made = made_golds(recs, a.n, a.seed)
        print(f"golds made from {a.records}: {len(made)} (single / joined / job rows)")
        golds += made
    if not golds and not a.answers:
        print("nothing to audit: give --gold, --records or --answers")
        return 2
    report, fails = {"golds": len(golds), "min_beat": a.min_beat, "min_auc": a.min_auc}, []
    if golds:
        print("(a) gold vs single code corruptions:")
        corr, low = audit_corruptions(golds, a.seed, a.only)
        report["corruptions"], report["gold_below_0.95"] = corr, low[:20]
        report["gold_below_0.95_count"] = len(low)
        for name, c in corr.items():
            if c["n"] >= MIN_CASES and c["share"] < a.min_beat:
                fails.append(f"gold beats {name} in {c['share']:.3f} < {a.min_beat}")
    if a.answers:
        print("(b) AUC against whole-right on logged answers:")
        ans = audit_answers(read_jsonl(a.answers))
        report["answers"] = ans
        if ans["auc_reward_v4"] is None:
            fails.append("answers need both whole-right and wrong rows")
        else:
            if ans["auc_reward_v4"] < a.min_auc:
                fails.append(f"AUC {ans['auc_reward_v4']:.3f} < {a.min_auc}")
            if ans["auc_recall_in_order"] is not None and ans["auc_reward_v4"] <= ans["auc_recall_in_order"]:
                fails.append(f"AUC {ans['auc_reward_v4']:.3f} does not beat recall_in_order's "
                             f"{ans['auc_recall_in_order']:.3f}")
    report["fails"] = fails
    report["pass"] = not fails
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(("PASS" if not fails else "FAIL: " + "; ".join(fails)) + f"  (report: {a.out})")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
