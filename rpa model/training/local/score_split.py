"""Score the INSTALLED model on the long requests answered whole and answered job by job (serving/request_split.py):

    whole   as the app answers now
    split   a request that names its jobs one after another ("... . Then ...") answered job by job, the answers joined

Only requests the splitter cuts into 2+ jobs are scored (the others are answered the same way in both runs). Only the
OOA_SPLIT switch changes between the runs, with steady scoring (no time limits), so the difference is what splitting
adds. Nothing is installed: when split wins, the app is switched on in serving/policy (split_request).

    python training/local/score_split.py [--limit 0] [--minutes 120]

Writes whole.json, split.json and summary.json in --out (default local_run/eval_split); a stop continues there.

Oracle mode (round 3 step 0, notes/ROUND_4_PLAN.md A): how much of the split path's loss is the splitter's fault.

    python training/local/score_split.py --oracle [--limit 0] [--minutes 120]

    split   the composed requests answered as the server cuts them (rule splitter, else the model splitter)
    oracle  the same requests cut at their GOLD job boundaries (the join words compose_flows put between the parts,
            or a row's own "jobs") and fed to Router._split_run the same way (request_split.split_request answers
            the gold jobs for these requests; nothing else changes)
Every composed request with a known gold split is scored, cut by the rules or not. summary.json (in --out, default
local_run/eval_split_oracle) holds both runs, oracle minus model split and, scaled to 150 requests, the plan's rule:
8 or more means splitter errors dominate, so "splitter_error_dominates" is true and "recommend_mix" gives the
data maker the shares to use (G2 split rows 18%, G1 wired job rows 24%; null: keep the recipe's shares).
recommended_mix(path) reads it back."""
import argparse, json, os, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "serving"))
sys.path.insert(1, str(HERE.parent))
import eval_pc as E               # noqa: E402
import request_split as RS        # noqa: E402

CONFIGS = {"whole": "0", "split": "1"}
ORACLE_CONFIGS = ("split", "oracle")
ORACLE_PER = 150                  # the plan's rule is stated per 150 composed requests ...
ORACLE_GAP = 8                    # ... oracle minus model split at least this: splitter errors dominate
ORACLE_MIN_REQUESTS = 50          # fewer scored requests than this: too few to decide (no recommendation)
ORACLE_MIX = {"G2": 0.18, "G1": 0.24}       # the shares the plan sets when splitter errors dominate
_SET_SPLIT = re.compile(r"^(?:compose|wired):(.+)$")


def long_rows(eval_dir, limit=0):
    """The test requests the splitter cuts into 2+ jobs ([(id, set, row)]), at most limit (0: all), sets mixed."""
    rows = [r for r in E.sample_rows(eval_dir, 0) if len(RS.split_request(r[2]["prompt"])) >= 2]
    if limit and len(rows) > limit:
        rows = [rows[int(i * len(rows) / limit)] for i in range(limit)]
    return rows


# ---------------------------------------------------------------------------------------------- oracle split
def _joins():
    import compose_flows as C     # the join words compose put between the parts of a composed request
    return C.JOIN + C.JOIN3


def n_parts(row):
    """How many parts an eval row was composed of (its "depth", else the families in its source), 0 when unknown."""
    if isinstance(row.get("depth"), int):
        return row["depth"]
    m = _SET_SPLIT.match(str(row.get("source") or ""))
    return m.group(1).count("+") + 1 if m else 0


def oracle_jobs(row, joins=None):
    """The gold job split of an eval row: its own "jobs" (or gold "jobs"), else the request cut at the join words
    compose_flows put between its parts, when exactly parts - 1 of them are found; None when it is not known."""
    gold = row.get("gold") if isinstance(row.get("gold"), dict) else {}
    jobs = row.get("jobs") or gold.get("jobs")
    if isinstance(jobs, list) and len(jobs) >= 2 and all(isinstance(j, str) and j.strip() for j in jobs):
        return [RS._clean(j) for j in jobs]
    n = n_parts(row)
    text = " ".join(str(row.get("prompt") or "").split())
    if n < 2 or not text:
        return None
    hits = sorted({(m.start(), m.end()) for g in (joins or _joins()) for m in re.finditer(re.escape(g), text)})
    if len(hits) != n - 1 or any(b > c for (_, b), (c, _) in zip(hits, hits[1:])):
        return None
    pieces, start = [], 0
    for a, b in hits:
        pieces.append(text[start:a])
        start = b
    pieces.append(text[start:])
    jobs = [RS._clean(p) for p in pieces]
    return jobs if all(len(j.split()) >= RS.MIN_WORDS for j in jobs) else None


def oracle_rows(eval_dir, limit=0):
    """[(id, set, row)] of the test requests with a known gold split (cut by the rules or not) and {prompt: jobs}."""
    joins = _joins()
    rows, table = [], {}
    for r in E.sample_rows(eval_dir, 0):
        jobs = oracle_jobs(r[2], joins)
        if jobs:
            rows.append(r)
            table[r[2]["prompt"]] = jobs
    if limit and len(rows) > limit:
        rows = [rows[int(i * len(rows) / limit)] for i in range(limit)]
        table = {r[2]["prompt"]: table[r[2]["prompt"]] for r in rows}
    return rows, table


def _key(text):
    return " ".join(str(text or "").split())


def install_oracle(jobs_by_request):
    """request_split.split_request answers the gold jobs for these requests (every other request as before), so
    Router._split_run is fed the gold split. Returns the original function."""
    orig = getattr(RS.split_request, "original", RS.split_request)
    table = {_key(k): list(v) for k, v in jobs_by_request.items()}

    def split_request(request):
        got = table.get(_key(request))
        return list(got) if got else orig(request)
    split_request.original = orig
    RS.split_request = split_request
    return orig


def oracle_verdict(model_right, oracle_right, n):
    """The plan's rule on the oracle run: oracle minus model split, scaled to ORACLE_PER requests, at least
    ORACLE_GAP means splitter errors dominate: recommend_mix then holds the shares the data maker uses."""
    gap = oracle_right - model_right
    per = gap * ORACLE_PER / n if n else 0.0
    enough = n >= ORACLE_MIN_REQUESTS
    dom = bool(enough and per >= ORACLE_GAP - 1e-9)
    return {"requests": n, "model_split_right": model_right, "oracle_right": oracle_right, "oracle_minus_model": gap,
            "oracle_minus_model_per_150": round(per, 2), "rule": f"oracle - model >= {ORACLE_GAP} of {ORACLE_PER}",
            "enough_requests": enough, "splitter_error_dominates": dom,
            "recommend_mix": dict(ORACLE_MIX) if dom else None}


def recommended_mix(path):
    """The shares an oracle summary.json recommends ({"G2": .18, "G1": .24}), or None (keep the recipe's shares,
    or no oracle run)."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return dict(d["recommend_mix"]) if d.get("splitter_error_dominates") and d.get("recommend_mix") else None


def run_oracle_scoring(rpa, name, root, cat, ex, fmt, rows, minutes, retries, platform, out, threads, jobs_f):
    """eval_pc.run_scoring with the gold split installed in the scoring process (oracle-score below)."""
    rows_f = Path(out).with_suffix(".rows.json")
    rows_f.write_text(json.dumps(rows), encoding="utf-8")
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "oracle-score", "--jobs", str(jobs_f),
           "--rpa", str(rpa), "--name", name, "--model-root", str(root), "--catalog", str(cat),
           "--examples", str(ex or ""), "--format", fmt, "--rows", str(rows_f), "--minutes", str(minutes),
           "--retries", str(retries), "--platform", str(platform), "--out", str(out), "--threads", str(threads)]
    r = subprocess.run(cmd, env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"))
    res = E._read_scores(out)
    if r.returncode != 0:
        raise E.ScoringStopped(name, r.returncode, len(res))
    return res


def oracle_score_main(argv):
    """The scoring process of the oracle run: eval_pc's scorer with the gold split installed."""
    k = argv.index("--jobs")
    jobs_f = argv[k + 1]
    rest = argv[1:k] + argv[k + 2:]
    install_oracle(json.loads(Path(jobs_f).read_text(encoding="utf-8")))
    return E.main(["score"] + rest)


def oracle_main(a, rpa, platform, out):
    root, cat, ex, fmt = E.current_pack(rpa)
    step = E.newest(root / "chatsft_checkpoints" / "d8")
    if step is None:
        raise SystemExit(f"no installed model in {root / 'chatsft_checkpoints' / 'd8'}")
    rows, table = oracle_rows(rpa / "eval", a.limit)
    if not rows:
        raise SystemExit("no test request with a known gold split")
    ids = [r[0] for r in rows]
    jobs_f = out / "oracle_jobs.json"
    jobs_f.write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"== installed model step {step}: {len(rows)} requests with a known gold split", flush=True)
    os.environ["OOA_STEADY"] = "1"
    os.environ["OOA_SPLIT"] = "1"                 # both runs answer job by job; only who cuts the request changes
    res = {}
    print(f"\n== SPLIT (the server's own splitter, {len(rows)} requests)", flush=True)
    res["split"] = E.run_scoring(rpa, "split model", root, cat, ex, fmt, rows, a.minutes, a.retries, platform,
                                 out / "split.json", a.threads)
    print(f"\n== ORACLE (the gold split fed to Router._split_run, {len(rows)} requests)", flush=True)
    res["oracle"] = run_oracle_scoring(rpa, "split oracle", root, cat, ex, fmt, rows, a.minutes, a.retries, platform,
                                       out / "oracle.json", a.threads, jobs_f)
    both = [i for i in ids if all(i in res[n] for n in ORACLE_CONFIGS)]
    gold_n = {r[0]: len(table[r[2]["prompt"]]) for r in rows}
    summary = {"step": step, "mode": "oracle", "requests": len(both), "configs": {}}
    print(f"\n== results on the {len(both)} requests both runs finished")
    for name in ORACLE_CONFIGS:
        r, v, text = E.summarize(res[name], both)
        used = sum(1 for i in both if res[name][i].get("split"))
        cut, loop = E.stop_counts(res[name], both)
        summary["configs"][name] = {"right": r, "verified": v, "by_set": text, "answered_in_jobs": used,
                                    "cut": cut, "loop": loop}
        print(f"  {name:6s}: {r}/{len(both)} right, {v} verified, {used} answered job by job | {text}")
    split_off = [i for i in both if res["split"][i].get("split") != gold_n[i]]
    gained = [i for i in both if res["oracle"][i]["right"] and not res["split"][i]["right"]]
    lost = [i for i in both if res["split"][i]["right"] and not res["oracle"][i]["right"]]
    verdict = oracle_verdict(summary["configs"]["split"]["right"], summary["configs"]["oracle"]["right"], len(both))
    summary.update(verdict, gained=gained, lost=lost, split_job_count_off=len(split_off))
    print(f"  right only with the gold split: {len(gained)}   right only with the model's split: {len(lost)}"
          f"   model split with another job count than the gold: {len(split_off)}")
    print(f"  oracle - model split: {verdict['oracle_minus_model']:+d} ({verdict['oracle_minus_model_per_150']:+g} "
          f"per {ORACLE_PER}; rule {verdict['rule']})")
    if verdict["splitter_error_dominates"]:
        print(f"  RECOMMEND: splitter errors dominate: G2 split rows {ORACLE_MIX['G2']:.0%}, "
              f"G1 wired job rows {ORACLE_MIX['G1']:.0%} (recommend_mix in summary.json)")
    elif not verdict["enough_requests"]:
        print(f"  too few requests to decide (under {ORACLE_MIN_REQUESTS}): keep the recipe's shares")
    else:
        print("  splitter errors do not dominate: keep the recipe's shares")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "oracle-score":
        return oracle_score_main(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(HERE.parent.parent))
    ap.add_argument("--platform", default="")
    ap.add_argument("--limit", type=int, default=0, help="at most this many requests (0: all that split)")
    ap.add_argument("--minutes", type=float, default=120, help="at most this long per run")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--split-only", action="store_true",
                    help="score only the job-by-job run (the code check: the whole answers are known already)")
    ap.add_argument("--oracle", action="store_true",
                    help="model split vs the gold split on the requests whose gold split is known (round 3 step 0)")
    a = ap.parse_args(argv)
    rpa = Path(a.rpa).resolve()
    platform = Path(a.platform) if a.platform else rpa / "platform"
    out = Path(a.out) if a.out else rpa / "local_run" / ("eval_split_oracle" if a.oracle else "eval_split")
    out.mkdir(parents=True, exist_ok=True)
    if a.oracle:
        return oracle_main(a, rpa, platform, out)
    root, cat, ex, fmt = E.current_pack(rpa)
    step = E.newest(root / "chatsft_checkpoints" / "d8")
    if step is None:
        raise SystemExit(f"no installed model in {root / 'chatsft_checkpoints' / 'd8'}")
    rows = long_rows(rpa / "eval", a.limit)
    ids = [r[0] for r in rows]
    print(f"== installed model step {step}: {len(rows)} long requests that split into jobs", flush=True)
    os.environ["OOA_STEADY"] = "1"                 # no wall-clock limits: the same model gives the same answers
    res = {}
    configs = {"split": CONFIGS["split"]} if a.split_only else CONFIGS
    for name, switch in configs.items():
        print(f"\n== {name.upper()} ({len(rows)} requests)", flush=True)
        os.environ["OOA_SPLIT"] = switch
        res[name] = E.run_scoring(rpa, f"split {name}", root, cat, ex, fmt, rows, a.minutes, a.retries, platform,
                                  out / f"{name}.json", a.threads)
    both = [i for i in ids if all(i in res[n] for n in configs)]
    summary = {"step": step, "requests": len(both), "configs": {}}
    print(f"\n== results on the {len(both)} requests both runs finished")
    for name in configs:
        r, v, text = E.summarize(res[name], both)
        used = sum(1 for i in both if res[name][i].get("split"))
        cut, loop = E.stop_counts(res[name], both)
        summary["configs"][name] = {"right": r, "verified": v, "by_set": text, "answered_in_jobs": used,
                                    "cut": cut, "loop": loop}
        print(f"  {name:5s}: {r}/{len(both)} right, {v} verified | {text}"
              + (f"\n         {used} answered job by job (the rest fell back to whole)" if name == "split" else ""))
    secs = sorted(float(res["split"][i].get("seconds") or 0) for i in both)
    if secs and secs[-1] > 0:
        summary["split_median_s"] = round(secs[len(secs) // 2], 1)
        summary["split_p90_s"] = round(secs[min(len(secs) - 1, int(len(secs) * 0.9))], 1)
    if "whole" in res:
        gained = [i for i in both if res["split"][i]["right"] and not res["whole"][i]["right"]]
        lost = [i for i in both if res["whole"][i]["right"] and not res["split"][i]["right"]]
        summary.update(gained=gained, lost=lost)
        print(f"  right only when split: {len(gained)}   right only when whole: {len(lost)}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
