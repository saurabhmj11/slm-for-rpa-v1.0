"""Per-kind validation: the stratified held-out rows render_dataset.py writes to val_kinds.jsonl, scored per task kind.

render_dataset.py (--val-per-kind, default VAL_PER_KIND) holds a few rows of every task kind out of the training
files BEFORE anything is rendered: flow, fix, clarify (asking a question), rewrite ("Clear request: ..."), part (a long
flow written as its parts), step_builder (the short per-step requests of serving/step_builder.py), think (the
thinking answer format) and reply (chat). They are never trained on (their files are not training files, their
requests are never examples, and every training row with the same request, or with the same answer of 3+ actions,
is dropped), and are rendered exactly like the training rows. Each row carries "ooa_val": {"kind", "file"}.

Used twice: SFT's validation loss reads them next to val.jsonl (sft_setup.tasks_block), and the eval report
(Colab cell 8, training/local/eval_pc.py) generates an answer for each row's prompt and scores it here per kind:
  - kind: the answer is of the gold answer's kind (flow / question / reply)
  - exact: a flow answer has exactly the gold flow's action sequence (flow kinds only)
  - form: the answer has the gold's form: thinking format for think rows, "Clear request:" for rewrite rows,
    a Plan for flow rows, a question for clarify rows
Standard library + ooa_format only.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ooa_format as F   # noqa: E402

VAL_FILE = "val_kinds.jsonl"
KINDS = ("flow", "fix", "clarify", "rewrite", "part", "step_builder", "think", "reply")


def load(path, per_kind=None):
    """val_kinds.jsonl -> its rows (the first per_kind of each kind when given), in KINDS order."""
    by = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by.setdefault((r.get("ooa_val") or {}).get("kind", "?"), []).append(r)
    order = list(KINDS) + sorted(k for k in by if k not in KINDS)
    return [r for k in order for r in by.get(k, [])[:per_kind]]


def prompt_of(row):
    """The prompt the model is given: the user turn (a system message first, merged as nanochat merges it)."""
    msgs = row["messages"]
    sys_ = [m["content"] for m in msgs if m.get("role") == "system"]
    user = next(m["content"] for m in msgs if m.get("role") == "user")
    return (sys_[0] + "\n\n" + user) if sys_ else user


def gold_of(row):
    return next(m["content"] for m in reversed(row["messages"]) if m.get("role") == "assistant")


def _actions(ans):
    obj = F.flow_object(ans.get("compact_text") or ans.get("flow_text") or "") if ans.get("flow_text") else None
    return F.actions_of(obj) if isinstance(obj, dict) else None


def score(row, text):
    """One row and the model's answer text -> {"kind", "kind_ok", "exact" (None: not a flow row), "form_ok"}."""
    kind = (row.get("ooa_val") or {}).get("kind", "?")
    g, p = F.parse_answer(gold_of(row)), F.parse_answer(text)
    res = {"kind": kind, "gold": g["kind"], "got": p["kind"], "kind_ok": g["kind"] == p["kind"], "exact": None}
    if g["kind"] == "flow":
        ga, pa = _actions(g), _actions(p)
        res["exact"] = bool(ga) and pa == ga
    if kind == "think":
        res["form_ok"] = bool(p.get("think"))
    elif kind == "rewrite" and g.get("clear"):
        res["form_ok"] = bool(p.get("clear"))
    elif g["kind"] == "flow":
        res["form_ok"] = bool(p["plan"]) == bool(g["plan"])
    else:
        res["form_ok"] = res["kind_ok"]
    return res


def summarize(results):
    """-> {kind: {"n", "kind_ok", "exact", "flow_rows", "form_ok"}} plus "all"."""
    out = {}
    for r in results:
        for k in (r["kind"], "all"):
            s = out.setdefault(k, {"n": 0, "kind_ok": 0, "exact": 0, "flow_rows": 0, "form_ok": 0})
            s["n"] += 1
            s["kind_ok"] += r["kind_ok"]
            s["form_ok"] += bool(r.get("form_ok"))
            if r["exact"] is not None:
                s["flow_rows"] += 1
                s["exact"] += r["exact"]
    return out


def report_text(summary):
    lines = [f"{'kind':<13}{'rows':>5}  {'right kind':>10}  {'exact actions':>13}  {'form':>6}"]
    for k in [k for k in KINDS if k in summary] + [k for k in summary if k not in KINDS and k != "all"] + ["all"]:
        s = summary.get(k)
        if not s:
            continue
        ex = f"{s['exact']}/{s['flow_rows']}" if s["flow_rows"] else "-"
        lines.append(f"{k:<13}{s['n']:>5}  {s['kind_ok']:>10}  {ex:>13}  {s['form_ok']:>6}")
    return "\n".join(lines)


def run(rows, generate, log=print):
    """generate(prompt) -> answer text, for every row; -> (results, summary). Prints a line per row and the table."""
    results = []
    for row in rows:
        r = score(row, generate(prompt_of(row)))
        results.append(r)
        log(("OK   " if r["kind_ok"] and r["exact"] is not False and r["form_ok"] else "MISS ")
            + f"{r['kind']:<12} gold {r['gold']:<8} got {r['got']:<8} exact {r['exact']} form {r['form_ok']}")
    summary = summarize(results)
    log("per-kind validation (val_kinds.jsonl, held out of training, BARE model):\n" + report_text(summary))
    return results, summary
