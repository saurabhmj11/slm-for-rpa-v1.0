"""T2 (round 3, step 1b): does the model write composed processes it TRAINED on, or fail those too?

    python training/local/score_trainfit.py [--root DIR] [--n 150] [--minutes 120] [--mode fast]

The model answers two groups of composed requests in fast mode (one answer: no step builder, parts or critic), with
steady scoring (OOA_STEADY: no wall-clock limits, fixed seeds) and whole answers (OOA_SPLIT=0):
  trained   --n composed processes the model was trained on: records of the composition data steps
            (train_data/compose, round2e, round2e2 records.jsonl, --trained-records) whose request is also in the
            rendered training rows (train_data/sft_render/compose*_train.jsonl, --rendered), --depth parts like the
            benchmark, one per action sequence, picked with --seed
  heldout   the 150 benchmark requests (eval/compose_requests.jsonl: family pairs never composed in training)
Scored as eval_pc scores (right = a verified flow with every needed action in order); also exact (the flow's real
actions, core/* left out, are exactly the needed ones), recall in order over the whole flow and over its first and
second half, and actions written per action needed.

How to read it (notes/ROUND_3_PLAN.md, routing rule):
  trained exact < 20%                    errors pile up even on known processes: RL (step 2), if T1 is high too
  trained exact >= 50%, held-out ~1%     the model does not generalise to new joins: wired-composition data first
Score the checkpoint whose training data the --trained-records / --rendered files are: a model trained without
composed rows (2c2) has no trained group, only rows of seen family pairs.

Reuses eval_pc (current_pack, run_scoring: one model load for both groups, the answers in --out/trainfit.json; a stop
continues there). Writes trainfit.json, trained_rows.jsonl and summary.json in --out (default local_run/trainfit)."""
import argparse
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import eval_pc as E               # noqa: E402

GROUPS = ("trained", "heldout")
TRAINED_STEPS = ("compose", "round2e", "round2e2")     # train_data folders of the composition data steps


def norm(text):
    import rl_setup as RL
    return RL.norm(text)


def real(acts):
    return [a for a in acts or [] if isinstance(a, str) and not a.startswith("core/")]


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def depth_of(rec):
    s = str(rec.get("source") or "")
    return len(s.split(":", 1)[1].split("+")) if s.startswith("compose:") else 0


def default_trained_files(rpa):
    td = Path(rpa) / "train_data"
    recs = [td / d / "records.jsonl" for d in TRAINED_STEPS if (td / d / "records.jsonl").exists()]
    rendered = sorted((td / "sft_render").glob("compose*_train.jsonl"))
    return recs, rendered


def trained_rows(record_files, rendered_files, n, seed, depth=2):
    """[(id, "trained", eval row)]: n composed records whose request is in the rendered training rows (every record when
    rendered_files is empty), depth parts (0: any), one per action sequence, a seeded pick in file order."""
    import rl_setup as RL
    in_training = RL.training_requests([str(p) for p in rendered_files]) if rendered_files else None
    cands, shapes = [], set()
    for f in record_files:
        for r in read_jsonl(f):
            if not isinstance(r.get("flow"), dict) or not r.get("request"):
                continue
            if depth and depth_of(r) != depth:
                continue
            if in_training is not None and norm(r["request"]) not in in_training:
                continue
            must = real(flow_actions(r["flow"]))
            if not must or tuple(must) in shapes:
                continue
            shapes.add(tuple(must))
            cands.append({"prompt": r["request"], "must": must, "area": "composed_trained",
                          "source": str(r.get("source") or "")})
    pick = sorted(random.Random(seed).sample(range(len(cands)), min(n, len(cands))))
    return [(f"trained:{k}", "trained", cands[i]) for k, i in enumerate(pick)]


def flow_actions(flow):
    import flow_refine as FR
    return [s.get("action") for s in FR._walk(flow.get("steps")) if isinstance(s.get("action"), str)]


def heldout_rows(path, n=150):
    """[(id, "heldout", row)]: the benchmark's composed requests, n spread evenly (ids: positions in the file)."""
    rows = read_jsonl(path)
    k = min(n, len(rows)) if n > 0 else len(rows)
    idx = sorted({int(i * len(rows) / k) for i in range(k)}) if k else []
    return [(f"heldout:{i}", "heldout", rows[i]) for i in idx]


def interleave(a, b):
    """a and b taken in turn, so a time stop leaves both groups about equally scored."""
    out = []
    for k in range(max(len(a), len(b))):
        out += [x[k] for x in (a, b) if k < len(x)]
    return out


def halves(need, got):
    """(recall in order of the first half of the needed actions, of the second half) against the whole flow."""
    h = len(need) // 2
    if h == 0:
        return E.recall_in_order(need, got), E.recall_in_order(need, got)
    return E.recall_in_order(need[:h], got), E.recall_in_order(need[h:], got)


def group_summary(res, rows):
    """Numbers for one group from the scored results (res: {id: eval_pc result}) of rows [(id, label, row)]."""
    done = [(i, row) for i, _l, row in rows if i in res]
    n = len(done)
    if not n:
        return {"n": 0}
    right = sum(1 for i, _ in done if res[i]["right"])
    ver = sum(1 for i, _ in done if res[i]["verified"])
    exact = sum(1 for i, row in done if res[i]["verified"] and real(res[i].get("actions")) == real(row["must"]))
    rec, first, second, ratio = [], [], [], []
    for i, row in done:
        need, got = real(row["must"]), real(res[i].get("actions"))
        rec.append(E.recall_in_order(need, got))
        f, s = halves(need, got)
        first.append(f)
        second.append(s)
        ratio.append(len(got) / len(need) if need else 0.0)
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1)
    cut, loop = E.stop_counts(res, [i for i, _ in done])
    return {"n": n, "right": right, "verified": ver, "exact": exact, "exact_pct": round(100 * exact / n, 1),
            "recall_pct": pct(rec), "recall_first_half_pct": pct(first), "recall_second_half_pct": pct(second),
            "written_per_needed": round(sum(ratio) / n, 2), "cut": cut, "loop": loop}


def verdict(s):
    """The plan's routing reading of the two groups (T1 decides the rest)."""
    t, h = s.get("trained", {}), s.get("heldout", {})
    if not t.get("n") or not h.get("n"):
        return "not enough scored rows to read"
    if t["exact_pct"] < 20:
        return "trained exact < 20%: errors pile up even on known processes -> RL (step 2) if T1 action accuracy >= 99%"
    if t["exact_pct"] >= 50 and h["exact_pct"] <= 2:
        return "trained exact >= 50%, held-out about 1%: no generalisation -> wired-composition data first (step 4)"
    return "between the plan's thresholds: read with T1 and 1c"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(HERE.parent.parent))
    ap.add_argument("--platform", default="")
    ap.add_argument("--root", default="", help="model root with chatsft_checkpoints/d8 + tokenizer (default: the "
                                               "installed model, nanochat_base); e.g. an old_model_<date> folder")
    ap.add_argument("--catalog", default="", help="default: what the assistant uses now (eval_pc.current_pack)")
    ap.add_argument("--examples", default="", help="default: as --catalog; 'none' for plain prompts")
    ap.add_argument("--trained-records", nargs="*", default=None,
                    help="composed records trained on (default: train_data/compose, round2e, round2e2 records.jsonl)")
    ap.add_argument("--rendered", nargs="*", default=None,
                    help="rendered training rows a record must be in (default: sft_render/compose*_train.jsonl; "
                         "pass none to take every record)")
    ap.add_argument("--heldout", default="", help="default eval/compose_requests.jsonl")
    ap.add_argument("--n", type=int, default=150, help="rows per group")
    ap.add_argument("--depth", type=int, default=2, help="parts per trained process (2 like the benchmark; 0: any)")
    ap.add_argument("--seed", type=int, default=2026, help="which trained rows are picked")
    ap.add_argument("--mode", default="fast", help="answer mode (OOA_EVAL_MODE): fast = one answer")
    ap.add_argument("--seed-offset", default="0", help="OOA_SEED_OFFSET (another steady run)")
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa).resolve()
    platform = Path(a.platform) if a.platform else rpa / "platform"
    out = Path(a.out) if a.out else rpa / "local_run" / "trainfit"
    out.mkdir(parents=True, exist_ok=True)
    root, cat, ex, fmt = E.current_pack(rpa)
    root = Path(a.root) if a.root else root
    cat = Path(a.catalog) if a.catalog else cat
    if a.examples:
        ex = None if a.examples == "none" else Path(a.examples)
        fmt = "plain" if ex is None else "context"
    step = E.newest(root / "chatsft_checkpoints" / "d8")
    if step is None:
        raise SystemExit(f"no model in {root / 'chatsft_checkpoints' / 'd8'}")
    recs, rendered = default_trained_files(rpa)
    recs = [Path(p) for p in a.trained_records] if a.trained_records is not None else recs
    if a.rendered is not None:
        rendered = [] if a.rendered == ["none"] else [Path(p) for p in a.rendered]
    missing = [str(p) for p in list(recs) + list(rendered) if not Path(p).exists()]
    if not recs or missing:
        raise SystemExit("composed training records not found: " + (", ".join(missing) or "none in train_data"))
    held_f = Path(a.heldout) if a.heldout else rpa / "eval" / "compose_requests.jsonl"
    trained = trained_rows(recs, rendered, a.n, a.seed, a.depth)
    held = heldout_rows(held_f, a.n)
    with open(out / "trained_rows.jsonl", "w", encoding="utf-8") as fo:
        for i, _l, r in trained:
            fo.write(json.dumps(dict(r, id=i), ensure_ascii=False) + "\n")
    print(f"== model step {step} ({root}): {len(trained)} trained + {len(held)} held-out composed requests, "
          f"mode {a.mode}, steady", flush=True)
    if len(trained) < a.n:
        print(f"  only {len(trained)} trained rows found (of {a.n} asked)", flush=True)
    os.environ.update(OOA_STEADY="1", OOA_EVAL_MODE=a.mode, OOA_SPLIT="0", OOA_SEED_OFFSET=str(a.seed_offset))
    rows = interleave(trained, held)
    res = E.run_scoring(rpa, "trainfit", root, cat, ex, fmt, rows, a.minutes, a.retries, platform,
                        out / "trainfit.json", a.threads)
    summary = {"step": step, "root": str(root), "mode": a.mode, "seed_offset": a.seed_offset,
               "groups": {"trained": group_summary(res, trained), "heldout": group_summary(res, held)}}
    summary["reading"] = verdict(summary["groups"])
    print("\n== results")
    for g in GROUPS:
        s = summary["groups"][g]
        if not s.get("n"):
            print(f"  {g:8s}: nothing scored")
            continue
        print(f"  {g:8s}: {s['exact']}/{s['n']} exact ({s['exact_pct']}%), {s['right']} right, {s['verified']} verified"
              f" | recall in order {s['recall_pct']}% (first half {s['recall_first_half_pct']}%, second half "
              f"{s['recall_second_half_pct']}%) | written/needed {s['written_per_needed']} | cut {s['cut']}, loop {s['loop']}")
    print("  reading:", summary["reading"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
