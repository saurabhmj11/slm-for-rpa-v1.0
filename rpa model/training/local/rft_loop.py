"""The loop idea's code parts (notes/RECURSIVE_PLAN.md idea 1, round 3 stage 3c2), CPU only, no model:

    python training/local/rft_loop.py stats --work DIR [--catalog CAT] --out FILE
    python training/local/rft_loop.py probe-set --records FILE ... [--exclude FILE ...] [--eval-dir DIR] [--n 500]
                                                [--seed 9301] --out FILE

stats      a round's samples (make_rft_data's work folder: requests.jsonl, samples.jsonl, report.json) read again:
           pass@1 / pass@k overall and per bucket (1, 2, 3+ parts; job rows, state rows), hard kept rows, distinct
           real action sequences of the kept answers, and the confusion-hit rate: of the prompts where some failed
           answer picked a wrong action a (counted: one more a than the gold has) whose gen_fix.SWAPS partner b the
           gold needs more of, how many had another answer with enough b (the right pick was in the k samples; a fix the next round can keep). Flat keys for round3_gate's
           "loop" and "3c-iter" stages: pass_gap_pts, pass_gap_multi_pts, pass_gap_state_pts, hard_kept,
           confusion_hit_rate, distinct_sequences.
probe-set  the loop's fixed probe prompts: --n training-family records (the round's own record files), none of them
           sampled by an earlier round (--exclude: its requests.jsonl), none close to a test prompt (rl_setup
           LeakCheck against rpa/eval and every request of --eval-dir, the held-out wired jobs / wired-composed /
           split_noseq sets), none from a process whose request is in --eval-dir. They are sampled (k = 8) by each
           round's model only to decide go / stop, never kept or trained on; every round's prompts exclude them.
Exit 0 when written; 2 when there is nothing to read."""
import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA = TRAINING.parent
for _p in (str(HERE), str(TRAINING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import make_rft_data as M          # noqa: E402

BUCKETS = ("parts1", "parts2", "parts3", "job", "state")


def is_state(rec):
    return rec.get("kind") == "continue" or "done" in rec


def buckets_of(rec):
    return [f"parts{M.n_parts(rec)}", "state" if is_state(rec) else "job"]


def _pct(a, n):
    return round(100.0 * a / n, 2) if n else None


def confusion(seqs, gold, swaps):
    """(confused, hit) for one prompt: some failed answer has a wrong pick a (more times than the gold has it, so a
    gold that already holds a once still counts a second a) whose SWAPS partner b the answer has fewer times than
    the gold; hit: some answer of the prompt has b as many times as the gold needs. Counts, not sets, like
    selfcheck_offline's extra-action test (excel/open + excel/write_table, from_records -> to_records chains)."""
    from collections import Counter
    g = Counter(gold or ())
    picks = {}
    for seq, ok in seqs:
        if ok or seq is None:
            continue
        have = Counter(seq)
        for x, n in have.items():
            if n <= g.get(x, 0):
                continue
            for y in swaps.get(x, ()):
                if g.get(y, 0) > have.get(y, 0):
                    picks[y] = g[y]
    if not picks:
        return False, False
    return True, any(seq is not None and any(Counter(seq).get(y, 0) >= n for y, n in picks.items())
                     for seq, _ok in seqs)


def round_stats(recs, samples, seq_fn, swaps):
    """The numbers of one round (see the module doc). seq_fn(sample, text) -> (answer's real actions or None,
    gold's real actions)."""
    tot = {"all": [0, 0, 0]}
    for b in BUCKETS:
        tot[b] = [0, 0, 0]                    # prompts, pass@1, pass@k
    kept_seqs, confused, hits, hard = set(), 0, 0, 0
    for s in samples:
        i, v4s, texts = s.get("i"), s.get("v4"), s.get("texts")
        if not (isinstance(i, int) and 0 <= i < len(recs) and v4s and texts):
            continue
        oks = [M.strict_ok(v) for v in v4s]
        names = ["all"] + buckets_of(recs[i])
        for b in names:
            tot[b][0] += 1
            tot[b][1] += oks[0]
            tot[b][2] += any(oks)
        if any(oks) and not all(oks):
            hard += 1
        if any(oks):
            best, _n = M.keep_strict(v4s, texts, s.get("tokens"))
            if best is not None and s.get("gold_v4"):
                seq, _g = seq_fn(s, texts[best])
                kept_seqs.add(tuple(seq or ()))
        if not all(oks) and s.get("gold_v4"):
            pairs = [(seq_fn(s, t), ok) for t, ok in zip(texts, oks)]
            gold = next((g for (_a, g), _ok in pairs if g), None)
            c, h = confusion([(a, ok) for (a, _g), ok in pairs], gold, swaps)
            confused += c
            hits += h
    out = {"prompts": tot["all"][0], "buckets": {}}
    for b, (n, p1, pk) in tot.items():
        out["buckets"][b] = {"prompts": n, "pass_at_1_pct": _pct(p1, n), "pass_at_k_pct": _pct(pk, n)}
    gap = lambda *bs: _gap([tot[b] for b in bs])           # noqa: E731
    out.update(pass1_pct=_pct(tot["all"][1], tot["all"][0]), passk_pct=_pct(tot["all"][2], tot["all"][0]),
               pass_gap_pts=gap("all"), pass_gap_multi_pts=gap("parts2", "parts3"), pass_gap_state_pts=gap("state"),
               hard_prompts=hard, distinct_sequences=len(kept_seqs), confused_prompts=confused,
               confusion_hits=hits, confusion_hit_rate=round(hits / confused, 4) if confused else None)
    return out


def _gap(parts):
    n = sum(p[0] for p in parts)
    return round(100.0 * (sum(p[2] for p in parts) - sum(p[1] for p in parts)) / n, 2) if n else None


def swaps_table():
    import gen_fix as G
    return {a: list(bs) for a, bs in G.SWAPS.items()}


def catalog_of(rpa, work, catalog=None):
    if catalog:
        return str(catalog)
    try:
        rec = json.loads((Path(work) / "samples_pack.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rec = None
    if isinstance(rec, dict) and rec.get("catalog") and Path(rec["catalog"]).exists():
        return str(rec["catalog"])
    return str(Path(rpa) / "train_data" / "sft_render" / "catalog.jsonl")


def stats_main(a):
    rpa = Path(a.rpa).resolve()
    work = Path(a.work) if Path(a.work).is_absolute() else rpa / a.work
    recs = M.read_rows(work / "requests.jsonl")
    samples = [s for s in M.read_rows(work / "samples.jsonl") if s.get("texts")]
    if not recs or not samples:
        print(f"NO SAMPLES in {work}")
        return 2
    for p in (rpa / "training", rpa / "serving", rpa / "assistant"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import rl_setup as RL
    RL.configure(catalog_of(rpa, work, a.catalog), str(rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json"))
    RL._reward_v4()
    for s in samples:
        M.rescore(s, "strict")
    cache = {}

    def seq_fn(s, text):
        k = (s.get("i"), text)
        if k not in cache:
            cache[k] = M.real_sequence(s["gold_v4"], text)
        return cache[k]
    st = round_stats(recs, samples, seq_fn, swaps_table())
    try:
        rep = json.loads((work / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rep = {}
    st["hard_kept"] = rep.get("hard_kept") if isinstance(rep.get("hard_kept"), int) else st["hard_prompts"]
    st["work"] = str(work)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(st, indent=1), encoding="utf-8")
    print(f"loop stats {work}: {st['prompts']} prompts, pass@1 {st['pass1_pct']}%, pass@k {st['passk_pct']}% (gap "
          f"{st['pass_gap_pts']}; 2+ parts {st['pass_gap_multi_pts']}, state {st['pass_gap_state_pts']}), hard kept "
          f"{st['hard_kept']}, confusion hits {st['confusion_hits']}/{st['confused_prompts']}, distinct kept "
          f"sequences {st['distinct_sequences']} -> {out}")
    return 0


def eval_requests(eval_dir):
    out = []
    d = Path(eval_dir) if eval_dir else None
    for f in sorted(d.glob("*.jsonl")) if d and d.is_dir() else []:
        for r in M.read_rows(f):
            for k in ("request", "process_request"):
                if str(r.get(k) or "").strip():
                    out.append(str(r[k]))
    return out


def probe_set_main(a):
    rpa = Path(a.rpa).resolve()
    if (Path(a.out)).exists() and not a.force:          # fixed once made: every round is judged on the same prompts
        print(f"probe set already made: {a.out}")
        return 0
    for p in (rpa / "training", rpa / "serving"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import rl_setup as RL
    held = eval_requests(a.eval_dir)
    leak = RL.LeakCheck([], RL.eval_prompts(str(rpa / "eval")) + held)
    held_proc = {" ".join(h.split()).lower() for h in held}
    exclude = set()
    for f in a.exclude or ():
        exclude |= {M._prompt_key(r) for r in M.read_rows(f) if r.get("request")}
    pool, seen = [], set()
    for f in a.records:
        for r in M.read_rows(f):
            if not str(r.get("request") or "").strip():
                continue
            if not (isinstance(r.get("flow"), dict) and r["flow"].get("steps")) and not r.get("stop"):
                continue
            k = M._prompt_key(r)
            proc = " ".join(str(r.get("process_request") or "").split()).lower()
            if k in seen or k in exclude or (proc and proc in held_proc):
                continue
            seen.add(k)
            pool.append(r)
    random.Random(a.seed).shuffle(pool)
    out, ok = [], {}
    for r in pool:
        if len(out) >= a.n:
            break
        if r["request"] not in ok:
            ok[r["request"]] = leak.ok(r["request"])
        if ok[r["request"]]:
            out.append(r)
    if not out:
        print("NO PROBE PROMPTS could be picked")
        return 2
    M.MB.write_jsonl(Path(a.out), out)
    meta = {"n": len(out), "seed": a.seed, "records": [str(f) for f in a.records], "excluded": len(exclude),
            "eval_requests": len(held), "leak_checked": len(ok), "leak_dropped": sum(1 for v in ok.values() if not v),
            "state_rows": sum(1 for r in out if is_state(r)),
            "parts": {b: sum(1 for r in out if M.n_parts(r) == b) for b in (1, 2, 3)}}
    Path(str(a.out) + ".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"probe set: {len(out)} prompts ({meta['state_rows']} state rows; {meta['leak_dropped']} test-close "
          f"dropped, {len(exclude)} sampled earlier excluded) -> {a.out}")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stats")
    p.add_argument("--work", required=True)
    p.add_argument("--catalog", default="")
    p.add_argument("--out", required=True)
    p = sub.add_parser("probe-set")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--eval-dir", default="")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=9301)
    p.add_argument("--force", action="store_true")
    p.add_argument("--out", required=True)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    return stats_main(a) if a.cmd == "stats" else probe_set_main(a)


if __name__ == "__main__":
    sys.exit(main())
