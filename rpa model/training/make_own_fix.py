"""G4 fix rows from the model's own failures (round 3 stage 3b / 3c; notes/ROUND_4_PLAN.md A G4; no outside model).

The model samples answers to job and state prompts (k=4); an answer that is not whole-right becomes a fix row: the
answer's flow as "### Previous flow", the problems a code diff against the gold finds (reward_v4's plain words:
"steps 6-9 repeat steps 2-5", "job 3 (mail the report) is missing", "move never reads $files", "delete sits outside
the loop"), and the gold flow as the answer. The rows are gen_fix.py's neutral fix records, so render_chat renders
them as every other fix row:
    {"kind": "fix", "request", "previous", "problems", "flow", "variables"?, "source": "own_fix:<label>:<src>", "label"}

Two sources:
  --samples FILE   the model's own sampled answers, one per line: {"prompt" (or "user": the rendered user turn, or the
                   bare request), "answer" (or "text"; or "answers": [...] for k of them), "gold", "ended"?, "source"?}.
                   gold: a reward_v4 gold dict ({"flow", "request"?, "variables"?, "parts"?, "glue_edges"?}) or the gold
                   flow itself. A sample is kept when its answer holds a flow, is not whole-right (reward_v4 label not
                   "ok") and the diff names at least one problem; at most --per-prompt rows per prompt, no repeated
                   previous flow.
  --golds FILE     before any samples exist: code corruptions of gold records (gen_fix.py's G4 kinds dup_block,
                   drop_job, unwire; neutral flow records, wired job / process rows), labelled the same way.

    python training/make_own_fix.py --samples SAMPLES.jsonl --out OUT.jsonl [--per-prompt 2]
    python training/make_own_fix.py --golds RECORDS.jsonl [RECORDS.jsonl ...] --out OUT.jsonl [--n 6000] [--seed 7]
    (either: [--catalog CAT] [--schema flow.v1.json]: with a schema the server's own problems are added after the
    diff's, as the server would report them)
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ooa_format as F    # noqa: E402
import reward_v4 as V     # noqa: E402
import gen_fix as GF      # noqa: E402

PER_PROMPT = 2                       # fix rows per prompt (k=4 samples: two distinct failures are plenty)
_VARS = re.compile(r"^Variables:\s*(.+)$", re.M)
_VAR = re.compile(r"([A-Za-z_]\w*)\s*\(([^)]*)\)")


def prompt_parts(prompt):
    """(request, variables [{"name", "type"}]) of a rendered user turn (or a bare request)."""
    request, variables = F.split_user(prompt)
    if not variables:
        m = _VARS.search(str(prompt))
        if m:
            variables = [{"name": n, "type": t.strip() or "Any"} for n, t in _VAR.findall(m.group(1))]
    else:
        variables = [{"name": n, "type": t} for n, t in variables]
    return request, variables


def as_gold(gold, request, variables):
    """A reward_v4 gold dict from a sample's gold (a dict with "flow", a flow, or its JSON text); None without a
    flow to train toward."""
    if isinstance(gold, str):
        try:
            gold = json.loads(gold)
        except ValueError:
            return None
    if not isinstance(gold, dict):
        return None
    if isinstance(gold.get("steps"), list):
        gold = {"flow": gold}
    flow = gold.get("flow")
    if isinstance(flow, str):
        try:
            flow = json.loads(flow)
        except ValueError:
            return None
    if not isinstance(flow, dict) or not flow.get("steps"):
        return None
    out = dict(gold, flow=flow)
    out["kind"] = "flow" if gold.get("kind") in (None, "flow", "continue", "state") else gold["kind"]
    out.setdefault("request", request)
    if not out.get("variables") and variables:
        out["variables"] = variables
    return out if out["kind"] == "flow" else None


def answers_of(row):
    if isinstance(row.get("answers"), list):
        return [a for a in row["answers"] if isinstance(a, str)]
    a = row.get("answer", row.get("text"))
    return [a] if isinstance(a, str) else []


def previous_of(text, gold):
    """The answer's flow as the server shows it again (expanded as it is served), or None when it holds none."""
    ans, raw, full, _ = V.read_answer(text, gold.get("request"), V.prepare(gold).known)
    if ans.get("kind") != "flow":
        return None
    flow = full if isinstance(full, dict) and full.get("steps") else raw
    return flow if isinstance(flow, dict) and flow.get("steps") else None


def server_on():
    return GF.R._SV is not None


def fix_row(request, previous, problems, gold, label, source):
    row = {"kind": "fix", "request": request, "previous": previous, "problems": problems, "flow": gold["flow"],
           "source": source, "label": label}
    if gold.get("variables"):
        row["variables"] = gold["variables"]
    return row


def from_samples(rows, cat, per_prompt=PER_PROMPT, why=None):
    """Fix rows from sampled answers (see the module doc); why counts what was skipped."""
    why = why if why is not None else Counter()
    out, per, seen = [], Counter(), set()
    for row in rows:
        prompt = row.get("prompt") or row.get("user") or ""
        request, variables = prompt_parts(prompt)
        gold = as_gold(row.get("gold"), request or row.get("request") or "", variables)
        if gold is None:
            why["no gold flow"] += 1
            continue
        request = request or gold.get("request")
        if not request:
            why["no request"] += 1
            continue
        for text in answers_of(row):
            if per[prompt] >= per_prompt:
                why["prompt has enough rows"] += 1
                break
            r = V.reward(gold, text, ended=row.get("ended", True) is not False)
            if r.get("label") == "ok":
                why["whole-right"] += 1
                continue
            previous = previous_of(text, gold)
            if previous is None:
                why["no flow in the answer"] += 1
                continue
            probs = list(r.get("problems") or [])
            if server_on():
                try:
                    probs += [p for p in GF.server_problems(previous, gold["flow"], cat) if p not in probs]
                except Exception:
                    pass
            if not probs:
                why["the diff names nothing"] += 1
                continue
            key = (prompt, json.dumps(previous, sort_keys=True))
            if key in seen:
                why["same failure again"] += 1
                continue
            seen.add(key)
            per[prompt] += 1
            src = row.get("source") or ""
            out.append(fix_row(request, previous, probs, gold, r.get("label"), f"own_fix:{r.get('label')}:{src}"))
    return out


def from_golds(records, cat, n, seed, kinds=tuple(GF.G4), why=None):
    """Fix rows from code corruptions of gold records (gen_fix's G4 kinds), when no samples exist yet."""
    why = why if why is not None else Counter()
    rng = random.Random(seed)
    pool = [r for r in records if r.get("kind", "flow") == "flow" and isinstance(r.get("flow"), dict)
            and r["flow"].get("steps") and r.get("request")]
    if len(records) > len(pool):
        why["records without a flow"] += len(records) - len(pool)
    out, seen, used = [], set(), Counter()
    tries = 0
    while pool and len(out) < n and tries < n * 30:
        tries += 1
        kind = rng.choice(list(kinds))
        for _ in range(40):
            k = rng.randrange(len(pool))
            if used[k] >= 2:
                continue
            rec = pool[k]
            prev, probs, label = GF.corrupt_g4(rec, rec["flow"], kind, cat, rng, server=server_on())
            if prev is not None:
                break
        else:
            why[f"{kind} does not apply"] += 1
            continue
        key = json.dumps(prev, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        used[k] += 1
        out.append(fix_row(rec["request"], prev, probs, GF.v4_gold(rec, rec["flow"]), label,
                           f"own_fix_code:{kind}:{rec.get('source', '')}"))
    return out


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue                       # a line cut off by a crash
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", nargs="*", default=[])
    ap.add_argument("--golds", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--catalog", default="")
    ap.add_argument("--schema", default="", help="the platform's flow.v1.json: adds the server's own problems")
    ap.add_argument("--per-prompt", type=int, default=PER_PROMPT)
    ap.add_argument("--n", type=int, default=6000, help="rows from --golds")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    if not a.samples and not a.golds:
        ap.error("give --samples or --golds")
    cat = V.configure(a.catalog or None)
    if a.schema:
        GF.R.configure(a.catalog or str(HERE.parent / "data" / "catalog" / "catalog.jsonl"), a.schema)
    why, rows = Counter(), []
    if a.samples:
        rows += from_samples([r for p in a.samples for r in read_jsonl(p)], cat, a.per_prompt, why)
    if a.golds:
        rows += from_golds([r for p in a.golds for r in read_jsonl(p)], cat, max(0, a.n), a.seed, why=why)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(tmp).replace(a.out)
    labels = Counter(r["label"] for r in rows)
    print(f"{len(rows)} fix rows -> {a.out} | labels {dict(labels.most_common())} | skipped {dict(why.most_common())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
