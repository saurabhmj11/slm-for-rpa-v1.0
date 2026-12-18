"""The retry idea's cheap probes (notes/RECURSIVE_PLAN.md idea 2, "cheapest probes first"), no GPU: how well would the
serving self-check (serving/self_check.py) find and fix the saved answers' defects?

    python training/local/selfcheck_offline.py --scores FILE [FILE ...] [--eval-dir DIR] [--table FILE]
                                               [--catalog CAT] [--ultra NUMBERS --ultra-ref NUMBERS] [--out FILE]

--scores   eval_pc per-request scores ({id: {"set", "right", "verified", "actions", ...}}): stage 3a's
           round3_results/eval_round3/new_model.json (and new_model_#2.json), or a round3_suite folder's s289.json /
           wired_composed.json. Each file is one run; the report has each run and their pooled / mean numbers.
--eval-dir make_round3_data's held-out sets (for wired_composed:<i> ids); the 289 set's rows are always read from
           rpa/eval (eval_pc.sample_rows: the ids are positions in those files).
--table    the self-check's pair / cue table. Default: the one the server would load (OOA_SELFCHECK_PAIRS, else
           data/self_check_pairs.json); without one, a probe table is built by training/build_selfcheck_pairs.py
           (its default training-family records and samples, gen_fix.SWAPS, catalog cue words) beside --out as
           probe_pairs.json. It is never written to data/: the frozen table is built once, before any scoring (the
           plan's leak rule), and this probe does not choose it.

Each verified answer is turned into a flow of its actions (no arguments), so the probe sees what suspects() sees from
the request and the actions: pair flags (cue words) and uncovered clauses; type flags need arguments and are not
counted here (a lower bound). Measured:
  flags     every suspect of every verified answer: "precision" = the flag points at a real defect (pair: the step's
            action is written more often than the gold needs it; uncovered: the gold has an action the answer lacks),
            "suggest_precision" = its suggested action is one the gold needs and the answer lacks, "on_right" = flags
            raised on answers that were right (false alarms the keep rule must absorb);
  recall    wrong-pick defects (an extra action a, a missing gold action b, (a, b) a table pair) flagged at a with b
            suggested; missing gold actions some flag suggests;
  ceiling   the fixes applied in code, as the server would try them (earliest suspects first, MAX_FIXES per round,
            ROUNDS rounds), with the regenerated answer assumed to be exactly the suggested change (an uncovered
            clause's action put where the gold has it): "oracle_flips" = wrong answers that become right when the gold
            picks which candidate to keep (the best case), "code_keep_flips" / "code_keep_breaks" = right / wrong
            flips when the self-check's own keep rule (self_check.better on its code score) decides, as served.
Gate (the plan's offline kill): kill when flag precision < KILL_PRECISION (0.6) or the composed oracle ceiling (mean
over runs) < KILL_CEILING (+8); else "go" (build and score the install gate). It never blocks the round 3 run.
--ultra / --ultra-ref: round3_suite numbers.json of the composed set with --eval-mode ultra and in auto (the
config-only probe: jobs forced to ultra); the report adds the composed gain ("ultra"). A missing file is reported as
not scored.
Writes --out (default local_run/round3/probes/retry_probe.json). Exit 0 when the report is written, 2 when no
answers could be read. No AI model writes anything here: code and the saved answers only."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA = TRAINING.parent
for _p in (str(TRAINING), str(HERE), str(RPA / "serving"), str(RPA / "eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import retrieval                    # noqa: E402
import self_check as SC             # noqa: E402
import beginner_score as B          # noqa: E402

COMPOSED, WIRED = "composed", "wired_composed"
KILL_PRECISION = 0.6
KILL_CEILING = 8
WIRED_EVAL = "wired_composed_eval.jsonl"      # make_round3_data's held-out wired-composed requests
DEFAULT_OUT = RPA / "local_run" / "round3" / "probes" / "retry_probe.json"
PROBE_TABLE = "probe_pairs.json"


# --------------------------------------------------------------------------------------------------- inputs
def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(p):
    try:
        return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
    except OSError:
        return []


def eval_rows(rpa, eval_dir=None):
    """{id: row} of the 289 set (eval_pc.sample_rows) and, with eval_dir, the wired-composed requests."""
    import eval_pc as E
    out = {rid: row for rid, _label, row in E.sample_rows(Path(rpa) / "eval", 0)}
    if eval_dir:
        for i, r in enumerate(read_jsonl(Path(eval_dir) / WIRED_EVAL)):
            out[f"{WIRED}:{i}"] = r
    return out


def request_of(row):
    return str(row.get("prompt") or row.get("request") or "")


def load_catalog(path):
    entries = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    return {e["id"]: e for e in entries}, entries


def probe_router(entries):
    """What suspects() / score() read of a Router: the catalog, the action index; no catalog path, so no type
    flags (the answers keep no arguments)."""
    return SimpleNamespace(cat={e["id"]: e for e in entries}, index=retrieval.ActionIndex(entries), catalog_path=None)


def get_table(path, cat, out_dir, rpa=RPA, catalog=None):
    """(table, source): the given / served table, else a probe table built by build_selfcheck_pairs (training-family
    records and samples, gen_fix.SWAPS, catalog cues) into out_dir, never into data/."""
    src = Path(path) if path else SC.find_table(None)
    if src and Path(src).is_file():
        t = SC.load_table(src, cat)
        if t:
            return t, str(src)
    import build_selfcheck_pairs as BP
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / PROBE_TABLE
    argv = ["--rpa", str(rpa), "--out", str(f), "--force"] + (["--catalog", str(catalog)] if catalog else [])
    BP.main(argv)
    return SC.load_table(f, cat), f"probe table built from training-family data (not the frozen one): {f}"


# --------------------------------------------------------------------------------------------------- gold
def accepts(entry, a):
    return a in entry if isinstance(entry, list) else entry == a


def need_count(must, a):
    return sum(1 for e in must or [] if accepts(e, a))


def missing_of(must, got):
    """Gold entries the answer lacks (by count): [action ids], a list entry counted under its first id unless the
    answer has one of its ids."""
    have = Counter(got)
    out = []
    for e in must or []:
        ids = e if isinstance(e, list) else [e]
        hit = next((x for x in ids if have[x] > 0), None)
        if hit is not None:
            have[hit] -= 1
        else:
            out.append(ids[0])
    return out


def is_right(row, acts):
    if "kind" in row:
        return bool(B.score(row, "flow", True, acts)["right"])
    return B.in_order(row.get("must") or [], acts)


def recall(must, acts):
    """Longest common subsequence / needed (a list entry accepts any of its ids)."""
    must = list(must or [])
    if not must:
        return 1.0
    prev = [0] * (len(acts) + 1)
    for e in must:
        cur = [0] * (len(acts) + 1)
        for j, a in enumerate(acts, 1):
            cur[j] = prev[j - 1] + 1 if accepts(e, a) else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1] / len(must)


# --------------------------------------------------------------------------------------------------- flags
def as_flow(acts):
    return {"steps": [{"action": a} for a in acts]}


def suspects_of(router, request, acts, table):
    return SC.suspects(router, request, as_flow(acts), table)


def flag_truth(flag, row, acts):
    """(points at a real defect, its suggestion is a needed missing action)."""
    must = row.get("must") or []
    miss = missing_of(must, acts)
    sug = flag.get("suggest")
    sug_ok = bool(sug) and sug in miss
    if flag["kind"] == "uncovered":
        return bool(miss), sug_ok
    a = flag.get("action")
    return bool(a) and acts.count(a) > need_count(must, a), sug_ok


def candidates(flag, acts, must=None):
    """Answers the fix of one flag could give: the k-th step's action replaced by the suggestion; an uncovered clause's
    action inserted (with must: where it makes the most of the gold, else at the end)."""
    sug = flag.get("suggest")
    if not sug:
        return []
    if flag["kind"] != "uncovered":
        k, n = flag.get("k") or 0, -1
        for i, a in enumerate(acts):
            if a == flag.get("action"):
                n += 1
                if n == k:
                    return [acts[:i] + [sug] + acts[i + 1:]]
        return []
    opts = [acts[:i] + [sug] + acts[i:] for i in range(len(acts) + 1)]
    if must is None:
        return [opts[-1]]
    return [max(opts, key=lambda c: recall(must, c))]


def code_key(router, request, acts, table):
    return SC.score(router, request, as_flow(acts), table)


def fix_run(router, row, acts, table, oracle):
    """The served loop on the actions: ROUNDS rounds, MAX_FIXES suspects with a suggestion each, the regenerated
    answer = the suggested change. oracle: keep the candidate that raises the gold recall most (best case); else the
    self-check's keep rule (strictly better code score). -> the final actions."""
    request, must = request_of(row), row.get("must") or []
    cur = list(acts)
    for _ in range(SC.ROUNDS):
        sus = [s for s in suspects_of(router, request, cur, table) if s.get("suggest")][:SC.MAX_FIXES]
        cands = [c for s in sus for c in candidates(s, cur, must)]
        if not cands:
            break
        if oracle:
            best = max(cands, key=lambda c: recall(must, c))
            if recall(must, best) <= recall(must, cur):
                break
        else:
            old = code_key(router, request, cur, table)
            keep = [(code_key(router, request, c, table), c) for c in cands]
            keep = [(k, c) for k, c in keep if SC.better(k, old)]
            if not keep:
                break
            best = min(keep, key=lambda kc: kc[0])[1]
        cur = best
        if oracle and is_right(row, cur):
            break
    return cur


def bucket(label):
    return label if label in (COMPOSED, WIRED) else "short"


def probe_run(router, rows, scores, table):
    """One scores file -> its counts."""
    flags = Counter()
    by_kind = {k: Counter() for k in ("pair", "uncovered", "type")}
    rec = Counter()
    per = {b: Counter() for b in (COMPOSED, WIRED, "short")}
    examples = []
    for rid, s in scores.items():
        row = rows.get(rid)
        if not isinstance(s, dict) or row is None or not s.get("verified"):
            continue
        acts = [a for a in s.get("actions") or [] if isinstance(a, str)]
        b = per[bucket(s.get("set"))]
        right = bool(s.get("right"))
        b["verified"] += 1
        b["right"] += right
        request, must = request_of(row), row.get("must") or []
        sus = suspects_of(router, request, acts, table)
        for f in sus:
            real, sug = flag_truth(f, row, acts)
            flags["total"] += 1
            flags["true"] += real
            flags["suggest_true"] += sug
            flags["with_suggestion"] += bool(f.get("suggest"))
            flags["on_right"] += right
            k = by_kind.setdefault(f["kind"], Counter())
            k["total"] += 1
            k["true"] += real
            k["suggest_true"] += sug
            b["flags"] += 1
        if not right:
            miss = missing_of(must, acts)
            extra = [a for a in dict.fromkeys(acts) if acts.count(a) > need_count(must, a)]
            pairs = table.get("pairs") or {}
            for a in extra:
                for m in miss:
                    if m in pairs.get(a, ()):
                        rec["pair_defects"] += 1
                        if any(f.get("action") == a and f.get("suggest") == m for f in sus):
                            rec["pair_flagged"] += 1
                        break
            rec["missing"] += len(miss)
            rec["missing_suggested"] += sum(1 for m in set(miss) if any(f.get("suggest") == m for f in sus))
            b["wrong"] += 1
            best = fix_run(router, row, acts, table, oracle=True)
            if best != acts and is_right(row, best):
                b["oracle_flips"] += 1
                if len(examples) < 12:
                    examples.append({"id": rid, "flags": [f["why"] for f in sus][:4]})
            if sus and is_right(row, fix_run(router, row, acts, table, oracle=False)):
                b["code_keep_flips"] += 1
        elif sus and not is_right(row, fix_run(router, row, acts, table, oracle=False)):
            b["code_keep_breaks"] += 1
    return {"flags": dict(flags), "by_kind": {k: dict(v) for k, v in by_kind.items()}, "recall": dict(rec),
            "sets": {k: dict(v) for k, v in per.items()}, "flipped_examples": examples}


def ratio(a, b):
    return round(a / b, 4) if b else None


def pooled(runs):
    """The runs' counts added up, with the rates and the per-run means of the flips."""
    flags, rec = Counter(), Counter()
    for r in runs:
        flags.update(r["flags"])
        rec.update(r["recall"])
    sets = {}
    for b in (COMPOSED, WIRED, "short"):
        tot = Counter()
        for r in runs:
            tot.update(r["sets"].get(b) or {})
        n = len(runs) or 1
        sets[b] = {k: round(v / n, 2) for k, v in tot.items()}
    out = {"flags": dict(flags), "precision": ratio(flags["true"], flags["total"]),
           "suggest_precision": ratio(flags["suggest_true"], flags["total"]),
           "on_right_share": ratio(flags["on_right"], flags["total"]),
           "pair_recall": ratio(rec["pair_flagged"], rec["pair_defects"]),
           "missing_recall": ratio(rec["missing_suggested"], rec["missing"]), "recall_counts": dict(rec),
           "sets_mean_per_run": sets}
    return out


def verdict(summary):
    """The plan's offline kill: flag precision < KILL_PRECISION or the composed oracle ceiling < KILL_CEILING."""
    why = []
    prec = summary.get("precision")
    comp = (summary.get("sets_mean_per_run") or {}).get(COMPOSED) or {}
    ceil = comp.get("oracle_flips", 0)
    if not summary["flags"].get("total"):
        return {"verdict": "kill", "why": ["no flags at all on the saved answers"], "composed_ceiling": ceil}
    if prec is None or prec < KILL_PRECISION:
        why.append(f"flag precision {prec} < {KILL_PRECISION}")
    if not comp.get("verified"):
        why.append("no verified composed answers in the scores")
    elif ceil < KILL_CEILING:
        why.append(f"composed oracle ceiling +{ceil} < +{KILL_CEILING}")
    return {"verdict": "kill" if why else "go", "why": why or ["precision and ceiling pass: score the install gate"],
            "composed_ceiling": ceil, "precision": prec}


def ultra_gain(ultra, ref):
    """The config-only probe: composed right with jobs forced to ultra against the same set in auto."""
    u, r = read_json(ultra) if ultra else None, read_json(ref) if ref else None
    if not isinstance(u, dict) or not isinstance(r, dict):
        miss = [str(p) for p, d in ((ultra, u), (ref, r)) if not isinstance(d, dict)]
        return {"status": "not scored", "missing": miss}
    out = {"status": "scored", "ultra": {k: u.get(k) for k in ("composed_split", "composed_n", "composed_p90_seconds",
                                                               "actions_per_needed", "eval_mode")},
           "ref": {k: r.get(k) for k in ("composed_split", "composed_n", "composed_p90_seconds", "actions_per_needed",
                                         "eval_mode")}}
    if u.get("composed_n") and u.get("composed_n") == r.get("composed_n"):
        out["composed_gain"] = int(u.get("composed_split") or 0) - int(r.get("composed_split") or 0)
    else:
        out["note"] = "the two runs scored different composed sets: no gain computed"
    return out


# --------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA))
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--eval-dir", default=None)
    ap.add_argument("--table", default=None)
    ap.add_argument("--catalog", default="", help="default: rpa/sft/catalog.jsonl, else data/catalog/catalog.jsonl")
    ap.add_argument("--ultra", default=None, help="round3_suite numbers.json: composed with --eval-mode ultra")
    ap.add_argument("--ultra-ref", default=None, help="round3_suite numbers.json: the same composed set in auto")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    rpa = Path(a.rpa).resolve()
    out = Path(a.out)
    cat_f = Path(a.catalog) if a.catalog else next(
        (p for p in (rpa / "sft" / "catalog.jsonl", rpa / "data" / "catalog" / "catalog.jsonl") if p.exists()), None)
    if cat_f is None or not cat_f.exists():
        print(f"NO CATALOG ({a.catalog or 'rpa/sft/catalog.jsonl'})")
        return 2
    cat, entries = load_catalog(cat_f)
    table, source = get_table(a.table, cat, out.parent, rpa, cat_f)
    if not table:
        print("NO PAIR TABLE could be read or built")
        return 2
    router = probe_router(entries)
    rows = eval_rows(rpa, a.eval_dir)
    runs, names = [], []
    for f in a.scores:
        sc = read_json(f)
        if not isinstance(sc, dict) or not sc:
            print(f"   {f}: no scores (skipped)")
            continue
        runs.append(probe_run(router, rows, sc, table))
        names.append(str(f))
    if not runs:
        print("NO ANSWERS: none of --scores could be read")
        return 2
    summary = pooled(runs)
    rep = {"table": source, "table_sha": table.get("sha"), "pairs": sum(len(v) for v in table["pairs"].values()),
           "scores": names, "runs": runs, "summary": summary, "gate": verdict(summary),
           "ultra": ultra_gain(a.ultra, a.ultra_ref),
           "limits": {"rounds": SC.ROUNDS, "max_fixes": SC.MAX_FIXES, "type_flags": "not counted (no arguments)"}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    comp = summary["sets_mean_per_run"].get(COMPOSED) or {}
    print(f"retry offline probe: {summary['flags'].get('total', 0)} flags, precision {summary['precision']}, "
          f"suggestion precision {summary['suggest_precision']}, pair recall {summary['pair_recall']}, missing "
          f"recall {summary['missing_recall']}; composed (mean per run): oracle +{comp.get('oracle_flips', 0)}, "
          f"code keep +{comp.get('code_keep_flips', 0)} / -{comp.get('code_keep_breaks', 0)}")
    u = rep["ultra"]
    if u.get("composed_gain") is not None:
        print(f"jobs forced to ultra: composed {u['ref']['composed_split']} -> {u['ultra']['composed_split']} "
              f"({u['composed_gain']:+d})")
    print(f"OFFLINE GATE: {rep['gate']['verdict']} ({'; '.join(rep['gate']['why'])}) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
