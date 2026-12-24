"""Round 3 step 1d, "R0": can group-baseline RL learn anything here? (notes/ROUND_3_PLAN.md)

    python training/local/rl_probe.py [--n-depth2 100 --n-depth3 100 --n-short 100] [--k 8] [--temperature 1.0]
                                      [--minutes 180] [--heldout eval/composed_heldout.jsonl] [--pool FILE ...]
                                      [--records FILE ...] [--root DIR] [--device cuda|cpu] [--out local_run/rl_probe]

The installed model (or --root) writes --k answers to each probe request at --temperature, with the same sampling call
as make_rft_data.py (NanochatLocal.generate_batch, the app's own prompt from rl_setup.router_prompter). Every answer is
scored with the round 3 reward (rl_setup.reward: join term over the gold parts, duplicate-segment penalty, loop
precision). The serving pick rule (Router._best_sample: the verified sample with the fewest uncovered request clauses,
then self-consistency, then the earliest) is applied offline to the same answers.

Requests, per tier (depth2 / depth3 / short; flows only, never a question):
  1. eval/composed_heldout.jsonl (make_heldout.py: 80 depth-2, 48 depth-3, 64 short), in file order;
  2. then the RL pool rows (--pool; default local_run/rl/pool/rl_train.jsonl and rl_val.jsonl when rl_pc.py built them);
  3. then neutral records (--records, e.g. a compose_flows train-split file; held-out family pairs are dropped).
Benchmark requests never enter: every candidate goes through rl_setup.LeakCheck against eval/*.jsonl (except the
held-out file itself).

Report (rl_probe.json): per tier and overall pass@1 (mean share of solved answers, and answer 0 alone), pass@k, the
spread of reward inside each group (std quantiles, share of groups with std > 0.05), best-of-k recall minus mean
recall (points), oracle@k (any answer solved) vs picked@k (the pick rule's answer solved). "verdict" applies the plan's
kill rule: kill RL when fewer than 40% of depth-2 groups have reward std > 0.05, or best-of-k recall minus mean recall
is under 5 points (on --best-mean-on, default all probed requests).

Resumable: every request's answers are appended to --out/samples.jsonl as they finish (keyed by request and a stamp
of model, k, temperature, max-new and reward weights); a stopped run continues, rows of another stamp are ignored.
--minutes stops sampling (what is done is reported, "complete": false)."""
import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
RPA_DEFAULT = TRAINING.parent
for p in (HERE, TRAINING):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from make_rft_data import read_rows, _ends_with_newline      # noqa: E402  (crash-safe JSONL reading / appending)

TIERS = ("depth2", "depth3", "short")
STD_MIN = 0.05            # a group "has spread" when its reward std is above this
STD_SHARE_MIN = 0.40      # kill when fewer than this share of depth-2 groups have spread
BEST_MEAN_MIN = 5.0       # kill when best-of-k recall minus mean recall is under this many points
MIN_GROUPS = 20           # fewer scored depth-2 groups than this: no verdict
VERIFIER_GATE = 8 / 289   # plan step 5: build a verifier only if oracle@k - picked@k is at least 8 of 289
HELDOUT_NAME = "composed_heldout.jsonl"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def row_key(tier, request):
    import rl_setup as RL
    return hashlib.sha1(f"{tier}|{RL.norm(request)}".encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------------------------------- picking requests
def candidates(heldout_rows, pool_rows, records, catalog, seed):
    """[(tier, origin, gold, prompt or None)] in pick order: held-out rows in file order, then the pool rows, then the
    records (each shuffled with seed). Questions and rows without a gold are left out."""
    import rl_setup as RL
    rng = random.Random(seed)
    out = []
    for i, r in enumerate(heldout_rows):
        g = r.get("gold") or {}
        if g.get("kind") == "flow":
            out.append((g.get("tier") or RL.tier_of(g), f"heldout:{i}", g, r["messages"][0]["content"]))
    pool = [r for r in pool_rows if isinstance(r.get("gold"), dict) and r["gold"].get("kind") == "flow"]
    rng.shuffle(pool)
    for i, r in enumerate(pool):
        g = {k: v for k, v in r["gold"].items() if k != "reward"}      # always the NEW reward, never a pool's "v1"
        out.append((g.get("tier") or RL.tier_of(g), "pool", g, None))
    recs = list(records)
    rng.shuffle(recs)
    for r in recs:
        src = str(r.get("source") or "")
        if src.startswith("compose:") and RL.held_out_pair(RL._family(r).split("+")):
            continue
        g, _ = RL.gold_of(r, catalog)
        if g is not None and g.get("kind") == "flow":
            out.append((g.get("tier") or RL.tier_of(g), "record", g, None))
    return out


def select(cands, want, prompt_fn, leak, window=None, log=log):
    """{tier: [row]} with up to want[tier] rows each. Row: {key, tier, origin, request, prompt, gold}. A request seen
    before, close to a benchmark prompt (leak.ok) or too long for the window is skipped."""
    import ooa_format as F
    window = window or F.LONG_WINDOW
    out = {t: [] for t in want}
    seen, drop = set(), {"duplicate": 0, "leak": 0, "too_long": 0, "other_tier": 0}
    import rl_setup as RL
    for tier, origin, gold, prompt in cands:
        if tier not in out:
            drop["other_tier"] += 1
            continue
        if len(out[tier]) >= want[tier]:
            continue
        req = " ".join(str(gold.get("request") or "").split())
        k = RL.norm(req)
        if not req or k in seen:
            drop["duplicate"] += 1
            continue
        seen.add(k)
        if not leak.ok(req):
            drop["leak"] += 1
            continue
        user = prompt if prompt is not None else prompt_fn(req)
        if F.approx_tokens(user) + 8 + max(256, int((gold.get("tokens") or 0) * 1.3) + 32) > window:
            drop["too_long"] += 1
            continue
        out[tier].append({"key": row_key(tier, req), "tier": tier, "origin": origin, "request": req, "prompt": user,
                          "gold": gold})
        if all(len(out[t]) >= want[t] for t in want):
            break
    for t in want:
        if len(out[t]) < want[t]:
            log(f"   only {len(out[t])} {t} requests found (of {want[t]} asked)")
    return out, drop


# ---------------------------------------------------------------------------------------- sampling and the pick rule
def make_picker(router):
    """pick(request, texts) -> (index the serving pick rule keeps or None, [indices that verify]), as
    Router._team_answer does with one batch: questions skipped, each answer verified (Router.verify), then
    Router._best_sample over the verified ones."""
    import ooa_format as F

    def pick(request, texts):
        good = []
        for k, t in enumerate(texts):
            try:
                ans = F.parse_answer(t)
                if ans["kind"] == "question":
                    continue
                flow, info = router.verify(ans["flow_text"] if ans["kind"] == "flow" else t, None, ans["plan"],
                                           request, ans.get("facts"))
            except Exception:
                continue
            if flow is not None:
                good.append({"k": k, "flow": flow, "notes": info, "plan": ans["plan"], "clear": ans.get("clear")})
        if not good:
            return None, []
        return router._best_sample(request, good)["k"], [g["k"] for g in good]
    return pick


def score_answers(gold, texts, stats):
    import rl_setup as RL
    out = []
    for t, st in zip(texts, stats):
        st = st or {}
        try:
            sc = RL.reward(gold, t, ended=str(st.get("stop", "end")) == "end", tokens=st.get("tokens") or 0)
        except Exception as ex:      # an answer the checker cannot read is a wrong answer, never a stop
            sc = {"kind": "error", "valid": False, "solved": False, "recall": 0.0, "join": 0.0, "total": 0.0,
                  "error": str(ex)[:120]}
        out.append(sc)
    return out


def sample_seed(seed, key, j):
    """A sampling seed fixed by the request (not its position), so a resumed or re-picked run samples the same."""
    h = int(hashlib.sha1(str(key).encode("utf-8")).hexdigest()[:8], 16)
    return seed * 1000 + h % 100000 * 17 + j


def run_probe(rows, sampler, pick, samples_f, stamp, k, temperature, seed, minutes, max_new=None, log=log):
    """Answers for every row not yet in samples_f (same stamp); stops after minutes. Returns the rows' results
    ({key: sample row}) of this stamp, done before or now."""
    done = {r["key"]: r for r in read_rows(samples_f) if r.get("stamp") == stamp and "scores" in r}
    todo = [r for r in rows if r["key"] not in done]
    if todo:
        log(f"   {len(todo)} requests to answer ({len(done)} done before), {k} answers each at temperature "
            f"{temperature:g}, at most {minutes:g} min")
    t0 = time.time()
    end = t0 + minutes * 60
    samples_f = Path(samples_f)
    samples_f.parent.mkdir(parents=True, exist_ok=True)
    cut = samples_f.exists() and not _ends_with_newline(samples_f)
    with open(samples_f, "a", encoding="utf-8") as fo:
        if cut:
            fo.write("\n")
        for n, r in enumerate(todo):
            if time.time() > end:
                log("   time limit reached: the answers so far are reported")
                break
            items = [{"prompt": r["prompt"], "attempt": 0, "temperature": temperature,
                      "seed": sample_seed(seed, r["key"], j)} for j in range(k)]
            if max_new:
                for it in items:
                    it["max_tokens"] = max_new
            texts = sampler.generate_batch(items)
            stats = getattr(sampler, "last_batch_stats", None) or [{}] * len(texts)
            scores = score_answers(r["gold"], texts, stats)
            picked, verified = pick(r["request"], texts)
            rec = {"key": r["key"], "stamp": stamp, "tier": r["tier"], "origin": r["origin"], "request": r["request"],
                   "gold": r["gold"]["actions"], "parts": r["gold"].get("parts"), "scores": scores, "pick": picked,
                   "verified": verified, "stops": [str((s or {}).get("stop", "")) for s in stats], "texts": texts}
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            done[r["key"]] = rec
            if (n + 1) % 10 == 0:
                log(f"   {n + 1}/{len(todo)} requests ({(time.time() - t0) / 60:.1f} min)")
    return done


# --------------------------------------------------------------------------------------------------------- report
def quantiles(xs):
    if not xs:
        return {}
    s = sorted(xs)
    q = lambda p: round(s[min(len(s) - 1, int(p * len(s)))], 4)
    return {"p10": q(0.10), "p25": q(0.25), "p50": q(0.50), "p75": q(0.75), "p90": q(0.90), "max": round(s[-1], 4)}


def group_numbers(recs):
    """Numbers over sample rows of one group of requests."""
    n = len(recs)
    if not n:
        return {"n": 0}
    stds, bmm_rec, bmm_rew, mean_rec, mean_join, p1, first, anyk, picked, verified_any, pick_rec = \
        [], [], [], [], [], [], 0, 0, 0, 0, []
    for r in recs:
        sc = r["scores"]
        tot = [float(s.get("total") or 0.0) for s in sc]
        rec = [float(s.get("recall") or 0.0) for s in sc]
        sol = [bool(s.get("solved")) for s in sc]
        stds.append(statistics.pstdev(tot) if len(tot) > 1 else 0.0)
        bmm_rec.append(max(rec) - sum(rec) / len(rec))
        bmm_rew.append(max(tot) - sum(tot) / len(tot))
        mean_rec.append(sum(rec) / len(rec))
        mean_join.append(sum(float(s.get("join") or 0.0) for s in sc) / len(sc))
        p1.append(sum(sol) / len(sol))
        first += sol[0]
        anyk += any(sol)
        verified_any += bool(r.get("verified"))
        if r.get("pick") is not None:
            picked += sol[r["pick"]]
            pick_rec.append(rec[r["pick"]])
        else:
            pick_rec.append(0.0)
    k = max(len(r["scores"]) for r in recs)
    pct = lambda x: round(100 * x, 2)
    return {"n": n, "k": k,
            "pass_at_1": round(sum(p1) / n, 4), "pass_at_1_first_answer": round(first / n, 4),
            "pass_at_k": round(anyk / n, 4),
            "reward_std": quantiles(stds), "reward_std_mean": round(sum(stds) / n, 4),
            "share_std_above": round(sum(s > STD_MIN for s in stds) / n, 4),
            "best_minus_mean_recall_pts": pct(sum(bmm_rec) / n),
            "best_minus_mean_reward": round(sum(bmm_rew) / n, 4),
            "mean_recall_pct": pct(sum(mean_rec) / n), "mean_join_pct": pct(sum(mean_join) / n),
            "picked_recall_pct": pct(sum(pick_rec) / n),
            "oracle_at_k": anyk, "picked_at_k": picked, "oracle_minus_picked": anyk - picked,
            "oracle_minus_picked_rate": round((anyk - picked) / n, 4),
            "oracle_minus_picked_per_289": round(289 * (anyk - picked) / n, 1),
            "any_verified": verified_any}


def verdict(groups, best_mean_on="all"):
    """The plan's kill rule on the R0 numbers: {"verdict": go|kill|unknown, "why": [...], numbers}."""
    d2 = groups.get("depth2", {})
    bm = groups.get(best_mean_on, {})
    out = {"rule": f"kill RL if fewer than {STD_SHARE_MIN:.0%} of depth-2 groups have reward std > {STD_MIN} or "
                   f"best-of-k recall minus mean recall ({best_mean_on}) < {BEST_MEAN_MIN:g} points",
           "depth2_groups": d2.get("n", 0), "depth2_share_std_above": d2.get("share_std_above"),
           "best_minus_mean_on": best_mean_on, "best_minus_mean_recall_pts": bm.get("best_minus_mean_recall_pts")}
    if d2.get("n", 0) < MIN_GROUPS or not bm.get("n"):
        out.update(verdict="unknown", why=[f"only {d2.get('n', 0)} depth-2 groups scored (need {MIN_GROUPS})"])
        return out
    why = []
    if d2["share_std_above"] < STD_SHARE_MIN:
        why.append(f"{d2['share_std_above']:.0%} of depth-2 groups have reward std > {STD_MIN} (< {STD_SHARE_MIN:.0%})")
    if bm["best_minus_mean_recall_pts"] < BEST_MEAN_MIN:
        why.append(f"best-of-{bm['k']} recall minus mean recall {bm['best_minus_mean_recall_pts']:.1f} points "
                   f"(< {BEST_MEAN_MIN:g})")
    if why:
        out.update(verdict="kill", why=why)
    else:
        out.update(verdict="go", why=[f"{d2['share_std_above']:.0%} of depth-2 groups have spread and best-of-k "
                                      f"recall is {bm['best_minus_mean_recall_pts']:.1f} points over the mean"])
    return out


def report(rows, done, best_mean_on="all"):
    """rl_probe.json body from the selected rows and their sample rows."""
    got = [done[r["key"]] for r in rows if r["key"] in done]
    groups = {t: group_numbers([g for g in got if g["tier"] == t]) for t in TIERS}
    groups["composed"] = group_numbers([g for g in got if g["tier"] in ("depth2", "depth3")])
    groups["all"] = group_numbers(got)
    out = {"requests": len(rows), "answered": len(got), "complete": len(got) == len(rows), "groups": groups}
    out.update(verdict(groups, best_mean_on))
    a = groups["all"]
    if a.get("n"):
        out["verifier_gate"] = {"oracle_minus_picked_rate": a["oracle_minus_picked_rate"],
                                "threshold_rate": round(VERIFIER_GATE, 4),
                                "build_verifier": a["oracle_minus_picked_rate"] >= VERIFIER_GATE}
    if not out["complete"]:
        out["why"] = list(out.get("why") or []) + [f"partial run: {len(got)} of {len(rows)} requests answered"]
    return out


def print_report(rep):
    cols = ("n", "pass_at_1", "pass_at_k", "share_std_above", "best_minus_mean_recall_pts", "mean_recall_pct",
            "oracle_at_k", "picked_at_k")
    print(f"{'group':9s} " + " ".join(f"{c[:14]:>14s}" for c in cols))
    for g in TIERS + ("composed", "all"):
        s = rep["groups"].get(g) or {}
        if not s.get("n"):
            print(f"{g:9s} (none)")
            continue
        print(f"{g:9s} " + " ".join(f"{s[c]:>14}" for c in cols))
    print(f"verdict: {rep['verdict'].upper()} | " + "; ".join(rep.get("why") or []))
    if rep.get("verifier_gate"):
        v = rep["verifier_gate"]
        print(f"oracle@k - picked@k: {v['oracle_minus_picked_rate']:.1%} of requests "
              f"({'>=' if v['build_verifier'] else '<'} 8 of 289: {'build' if v['build_verifier'] else 'no'} verifier)")


# ----------------------------------------------------------------------------------------------------------- main
def load_sampler(root, rpa, catalog, device):
    """The model as make_rft_data loads it (NanochatLocal, guards on)."""
    import torch
    from model_backend import NanochatLocal
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    local = NanochatLocal(str(root), str(Path(rpa) / "nanochat"), source="sft", device=dev, catalog=str(catalog))
    log(f"   model step {local.info.get('step')} on {dev}")
    return local


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA_DEFAULT))
    ap.add_argument("--platform", default="")
    ap.add_argument("--root", default="", help="model root with chatsft_checkpoints/d8 (default: the installed model)")
    ap.add_argument("--catalog", default="", help="default: what the assistant uses now (eval_pc.current_pack)")
    ap.add_argument("--examples", default="", help="default: as --catalog; 'none' for no examples")
    ap.add_argument("--heldout", default="", help=f"default eval/{HELDOUT_NAME}; 'none' to skip")
    ap.add_argument("--pool", nargs="*", default=None, help="RL pool rows with gold (default local_run/rl/pool/"
                                                            "rl_train.jsonl + rl_val.jsonl when there)")
    ap.add_argument("--records", nargs="*", default=(), help="neutral records to fill the tiers last")
    ap.add_argument("--n-depth2", type=int, default=100)
    ap.add_argument("--n-depth3", type=int, default=100)
    ap.add_argument("--n-short", type=int, default=100)
    ap.add_argument("--k", type=int, default=8, help="answers per request")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=0, help="token cap per answer (0: the backend's own, as RFT)")
    ap.add_argument("--minutes", type=float, default=180)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--device", default=None)
    ap.add_argument("--best-mean-on", default="all", choices=("all", "depth2", "composed"),
                    help="requests the best-minus-mean kill rule reads (the std rule always reads depth 2)")
    ap.add_argument("--out", default="", help="default local_run/rl_probe")
    a = ap.parse_args(argv)
    t0 = time.time()
    rpa = Path(a.rpa).resolve()
    for p in (rpa / "training", rpa / "serving", rpa / "assistant", rpa / "training" / "local"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import eval_pc as E
    import rl_setup as RL
    platform = Path(a.platform) if a.platform else rpa / "platform"
    out = Path(a.out) if a.out else rpa / "local_run" / "rl_probe"
    out.mkdir(parents=True, exist_ok=True)
    root, cat, ex, _fmt = E.current_pack(rpa)
    root = Path(a.root) if a.root else Path(root)
    cat = Path(a.catalog) if a.catalog else cat
    if a.examples:
        ex = None if a.examples == "none" else Path(a.examples)
    schema = platform / "contracts" / "flow-schema" / "flow.v1.json"
    if not schema.exists():
        raise SystemExit(f"missing {schema}: the platform files")
    catalog = RL.configure(str(cat), str(schema))
    prompt_fn = RL.router_prompter(str(cat), str(platform), str(ex) if ex else None, str(rpa / "serving"))
    router = prompt_fn.__self__                           # the same Router: its prompt and its pick rule

    held_f = None if a.heldout == "none" else (Path(a.heldout) if a.heldout else rpa / "eval" / HELDOUT_NAME)
    held_rows = []
    if held_f is not None and held_f.exists():
        held_rows, hrep = RL.heldout_rows(RL._read_records(str(held_f)), prompt_fn, catalog, log=lambda *x: None)
        log(f"[1/3] held-out rows: {hrep['kept']} of {hrep['rows']} ({hrep['tiers']}) from {held_f}")
    elif held_f is not None:
        log(f"[1/3] no held-out rows ({held_f}: training/local/make_heldout.py writes them)")
    pool_files = a.pool if a.pool is not None else [str(p) for p in (rpa / "local_run" / "rl" / "pool" / "rl_train.jsonl",
                                                                       rpa / "local_run" / "rl" / "pool" / "rl_val.jsonl")
                                                    if p.exists()]
    pool_rows = [r for f in pool_files for r in read_rows(f)]
    records = [r for f in a.records for r in read_rows(f)]
    log(f"   {len(pool_rows)} pool rows from {len(pool_files)} files, {len(records)} records")
    skip = {held_f.resolve()} if held_f is not None and held_f.exists() else set()
    ev = rpa / "eval"
    prompts = []
    for f in sorted(ev.glob("*.jsonl")) if ev.is_dir() else ():     # the benchmark (the held-out file itself not)
        if f.resolve() not in skip:
            prompts += [str(r["prompt"]) for r in read_rows(f) if isinstance(r, dict) and r.get("prompt")]
    leak = RL.LeakCheck([], prompts)
    want = {"depth2": a.n_depth2, "depth3": a.n_depth3, "short": a.n_short}
    sel, drop = select(candidates(held_rows, pool_rows, records, catalog, a.seed), want, prompt_fn, leak)
    rows = [r for t in TIERS for r in sel[t]]
    log("   probe: " + ", ".join(f"{len(sel[t])} {t}" for t in TIERS) + f" | skipped {drop}")
    (out / "requests.jsonl").write_text("".join(json.dumps({k: r[k] for k in ("key", "tier", "origin", "request")},
                                                           ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if not rows:
        raise SystemExit("no probe requests: build eval/composed_heldout.jsonl (make_heldout.py) or pass --pool")

    stamp = hashlib.sha1(json.dumps([E.file_id(p) for p in sorted((root / "chatsft_checkpoints" / "d8")
                                                                  .glob("model_*.pt"))]
                                    + [a.k, a.temperature, a.max_new, a.seed, RL.W_FLOW, RL.DUP_PENALTY]).encode()
                         ).hexdigest()[:16]
    samples_f = out / "samples.jsonl"
    results = {r["key"]: r for r in read_rows(samples_f) if r.get("stamp") == stamp and "scores" in r}
    if any(r["key"] not in results for r in rows):
        log("[2/3] sampling")
        sampler = load_sampler(root, rpa, cat, a.device)
        results = run_probe(rows, sampler, make_picker(router), samples_f, stamp, a.k, a.temperature, a.seed,
                            a.minutes, a.max_new or None)
    log("[3/3] report")
    rep = report(rows, results, a.best_mean_on)
    rep.update(model=str(root), step=E.newest(root / "chatsft_checkpoints" / "d8"), stamp=stamp, k=a.k,
               temperature=a.temperature, max_new=a.max_new or None, seed=a.seed, heldout=str(held_f) if held_f else None,
               pool=pool_files, records=list(a.records), skipped=drop, minutes=round((time.time() - t0) / 60, 1),
               time=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = out / "rl_probe.json.tmp"
    tmp.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    tmp.replace(out / "rl_probe.json")
    print_report(rep)
    log(f"-> {out / 'rl_probe.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
