"""The cheat test (oracle check): where do long requests go wrong, finding the actions or putting them together?

    python training/local/oracle_check.py [--sets "set 3,composed"] [--conditions app,app_gold,fast,fast_gold]
                                          [--minutes 60] [--limit 0]

The installed model answers the long test requests under four conditions, scored as eval_pc scores them (right = a
verified flow with every needed action in order; recall = share of the needed actions found in order):
  app        the app's own way (auto mode: plan, step builder, critic ...)
  app_gold   the same, but every needed action is put in the prompt's action list (the "cheat": perfect retrieval)
  fast       the model's single answer only (no step builder, parts or critic)
  fast_gold  the single answer with every needed action in the prompt
It also measures, for the app's prompt, the share of needed actions that retrieval puts there (retrieval recall), and
compares the length of the long requests (needed actions) with the training flows' lengths.

How to read it:
  app_gold much better than app   -> retrieval is the bottleneck: train an action finder (research item 1)
  app_gold about the same as app  -> the model has the actions and still does not assemble them: work on composing
                                     (RL with partial credit, copy-and-edit exemplars, a bigger model)
  fast better than app            -> the pipeline (step builder / critic / parts) hurts: fix the pipeline
  long requests longer than nearly all training flows -> length is part of the failure
Whole answers (OOA_SPLIT=0), steady (no wall-clock limits) and resumable: answers go to local_run/oracle/<condition>.json as they finish.
These are TEST requests: nothing here is ever used for training."""
import argparse
import json
import os
import statistics as stats
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
CONDITIONS = ("app", "app_gold", "fast", "fast_gold")


def must_ids(row):
    """The needed actions, alternatives cut to the first (the ids put in the prompt)."""
    return [m if isinstance(m, str) else m[0] for m in row.get("must") or [] if m]


def gold_prompt(orig):
    """A prompt function that also offers every needed action of the request being answered (state["gold"], set
    before each request): its parts, step-builder and critic prompts get them too. The oracle is 'every needed action
    is available', so the result shows what perfect retrieval would give."""
    state = {"gold": []}

    def prompt(request, existing=None, previous=None, problems=None, required=(), similar=True):
        return orig(request, existing, previous, problems, list(required) + list(state["gold"]), similar)
    return prompt, state


def in_prompt_share(text, ids):
    """Share of ids that appear as WHOLE ids in text (ooa.workload/add_item is not found in ...add_items)."""
    import re
    return sum(1 for a in ids if re.search(re.escape(a) + r"(?![\w/])", text)) / len(ids) if ids else 1.0


def lengths(rpa):
    """(test needed-action counts, training flow action counts) for the length check."""
    import flow_refine as FR
    out = []
    for f in (rpa / "train_data" / "dataflow_big" / "train_records.jsonl", rpa / "train_data" / "compose" / "records.jsonl"):
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i % 10 == 0 and line.strip():          # a 10% sample is plenty for percentiles
                    fl = json.loads(line).get("flow")
                    if isinstance(fl, dict):
                        out.append(sum(1 for s in FR._walk(fl.get("steps")) if not str(s.get("action", "")).startswith("core/")))
    return out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def flow_actions(flow):
    """The actions of the router's flow, which comes back as JSON text (sometimes as a dict); unreadable -> []."""
    import ooa_reward as RW
    try:
        if isinstance(flow, str):
            flow = json.loads(flow)
        return RW.actions_of(flow) if isinstance(flow, dict) else []
    except Exception:
        return []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(HERE.parent.parent))
    ap.add_argument("--sets", default="set 3,composed", help="test sets (eval_pc labels), comma separated")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--minutes", type=float, default=60, help="at most this long per condition")
    ap.add_argument("--limit", type=int, default=0, help="requests per set (0: all)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    rpa = Path(a.rpa)
    for p in (rpa / "training", rpa / "serving", rpa / "assistant", rpa / "eval"):
        sys.path.insert(0, str(p))
    os.environ["OOA_STEADY"] = "1"                       # the same answers on every run (no wall-clock limits)
    os.environ["OOA_SPLIT"] = "0"     # whole answers: the conditions measure one answer per request (job by job is on in
                                      # the app since 11 Dec; its effect is score_split.py's test), and a split would
                                      # put the whole request's gold actions into every job's prompt
    import torch
    import eval_pc as E
    import ooa_server as S
    import ooa_reward as RW
    from model_backend import NanochatLocal
    torch.set_num_threads(a.threads or os.cpu_count() or 4)
    want = {s.strip() for s in a.sets.split(",") if s.strip()}
    conds = [c.strip() for c in a.conditions.split(",") if c.strip() in CONDITIONS]
    rows = [r for r in E.sample_rows(rpa / "eval", 0) if r[1] in want]
    if a.limit:
        per = {}
        rows = [r for r in rows if per.setdefault(r[1], []).append(r) or len(per[r[1]]) <= a.limit]
    work = rpa / "local_run" / "oracle"
    work.mkdir(parents=True, exist_ok=True)
    root, cat, ex, fmt = E.current_pack(rpa)
    stamp = json.dumps([E.file_id(p) for p in sorted((Path(root) / "chatsft_checkpoints" / "d8").glob("model_*.pt"))]
                       + [E.file_id(cat), E.file_id(ex) if ex else "-", "split 0",
                          E.content_id(rpa / "serving" / "ooa_server.py")])   # other serving code: start over
    sf = work / "stamp.json"
    if not sf.exists() or sf.read_text(encoding="utf-8") != stamp:        # another model: start over
        for c in CONDITIONS:
            (work / f"{c}.json").unlink(missing_ok=True)
        sf.write_text(stamp, encoding="utf-8")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    local = NanochatLocal(root, str(rpa / "nanochat"), source="sft", device=dev, catalog=str(cat))
    router = S.Router(str(cat), str(rpa / "platform"), S.Policy(allow_escalation=False, local_retries=2), local, None,
                      str(ex) if ex else None, fmt)
    plain_prompt = router.prompt
    print(f"oracle check: {len(rows)} requests ({', '.join(sorted(want))}), conditions {', '.join(conds)}, "
          f"model step {local.info.get('step')} on {dev}", flush=True)

    # retrieval recall: the needed actions the app's own prompt offers
    shares = {}
    for rid, label, row in rows:
        shares.setdefault(label, []).append(in_prompt_share(plain_prompt(row["prompt"]), must_ids(row)))

    results = {}
    for cond in conds:
        out_f = work / f"{cond}.json"
        res = E._read_scores(out_f)                       # a file cut off by a crash reads as empty, not an error
        gp, gstate = gold_prompt(plain_prompt)
        router.prompt = gp if cond.endswith("_gold") else plain_prompt
        mode = "fast" if cond.startswith("fast") else "auto"
        end = time.time() + a.minutes * 60
        for rid, label, row in rows:
            if rid in res:
                continue
            if time.time() > end:
                print(f"  {cond}: time limit reached", flush=True)
                break
            t0 = time.time()
            gstate["gold"] = must_ids(row)
            try:
                r = router.run(row["prompt"], mode=mode)
            except Exception as ex_:
                r = {"verified": False, "error": str(ex_)[:200]}
            got = flow_actions(r.get("flow")) if r.get("verified") else []
            res[rid] = {"set": label, "right": bool(r.get("verified")) and _in_order(row["must"], got),
                        "verified": bool(r.get("verified")), "recall": round(E.recall_in_order(row["must"], got), 3),
                        "stops": [str(t.get("stop")) for t in r.get("attempts") or [] if isinstance(t, dict) and t.get("stop")],
                        "seconds": round(time.time() - t0, 1)}
            tmp = out_f.with_suffix(".tmp")
            tmp.write_text(json.dumps(res), encoding="utf-8")
            os.replace(tmp, out_f)
            print(f"  {cond:9s} {'OK   ' if res[rid]['right'] else ('VALID' if r.get('verified') else 'FAIL ')} "
                  f"{res[rid]['seconds']:>6}s {label:8s} {row['prompt'][:60]}", flush=True)
        results[cond] = res
    router.prompt = plain_prompt

    ids = [r[0] for r in rows if all(r[0] in results[c] for c in conds)]
    print(f"\n== oracle check on the {len(ids)} requests every condition finished")
    report = {"requests": len(ids), "sets": {}}
    for label in sorted(want):
        sid = [r[0] for r in rows if r[1] == label and r[0] in ids]
        if not sid:
            continue
        line = {"retrieval_recall": round(stats.mean(shares.get(label) or [0]), 3)}
        for c in conds:
            line[c] = {"right": sum(results[c][i]["right"] for i in sid), "of": len(sid),
                       "recall": round(stats.mean(results[c][i]["recall"] for i in sid), 3)}
        report["sets"][label] = line
        print(f"  {label}: retrieval puts {line['retrieval_recall']:.0%} of the needed actions in the prompt")
        for c in conds:
            cut, loop = E.stop_counts(results[c], sid)
            line[c].update(cut=cut, loop=loop)
            print(f"    {c:9s} {line[c]['right']:3d}/{line[c]['of']:<3d} right | {line[c]['recall']:.0%} of needed actions"
                  f" | {cut} cut at the token budget, {loop} stopped as a loop")
    test_len = [len(must_ids(row)) for _, label, row in rows]
    train_len = lengths(rpa)
    if train_len:
        over = sum(1 for x in train_len if x >= pct(test_len, 0.5)) / len(train_len)
        report["length"] = {"test_median": pct(test_len, 0.5), "test_p90": pct(test_len, 0.9),
                            "train_median": pct(train_len, 0.5), "train_p90": pct(train_len, 0.9),
                            "train_p99": pct(train_len, 0.99), "train_share_at_least_test_median": round(over, 3)}
        L = report["length"]
        print(f"  length (needed actions): test median {L['test_median']}, p90 {L['test_p90']} | training median "
              f"{L['train_median']}, p90 {L['train_p90']}, p99 {L['train_p99']} | {over:.1%} of training flows are at "
              f"least as long as the median test request")
    (work / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("report:", work / "report.json")
    return 0


def _in_order(must, got):
    import beginner_score as B
    return B.in_order(must, got)


if __name__ == "__main__":
    sys.exit(main())
