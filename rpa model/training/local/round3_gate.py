"""Round 3 step 1 gate: read the step-1 diagnostics and print the plan's ROUTING RULE decision (notes/ROUND_3_PLAN.md).

    python training/local/round3_gate.py [--t1 local_run/action_tf_probe.json] [--t1-model LABEL] [--t1-set heldout]
                                         [--t2 local_run/trainfit/summary.json] [--forensics local_run/forensics.json]
                                         [--rl-probe local_run/rl_probe/rl_probe.json]
                                         [--split local_run/eval_split/summary.json] [--out local_run/round3_gate.json]

Inputs (each optional; a missing one is named in "missing"):
  T1  action_tf_probe.py: teacher-forced top-1 action accuracy, first and second half of the flow (--t1-model: the
      label of the checkpoint to read, default the first one in the file; --t1-set: heldout or trained)
  T2  score_trainfit.py summary.json: fast-mode exact match on trained vs held-out composed rows
  1c  replay_forensics.py: copied runs, glue misses at joins vs inside parts (supporting numbers only)
  1d  rl_probe.py (R0): the RL kill rule verdict, and oracle@k - picked@k for the step-5 verifier gate
  1e  score_split.py summary.json: what answering job by job adds (the serving-side ceiling)

Routing rule (checked in this order):
  capacity_stop  T1 action accuracy < 98% in a half, or a clear second-half drop (first - second >= --drop, default
                 1 point): stop RL, report to the owner (next lever: an own larger teacher, a later round)
  data_first     T2 trained exact >= 50% and held-out exact <= 2% (about 1%): wired-composition data first (step 4),
                 then RL on top of it (still subject to R0)
  rl             T2 trained exact < 20% and T1 >= 99% in both halves: RL (step 2), when R0 says go
  rl_killed      the RL row matched but R0 says kill: no RL; report to the owner with the numbers
  rl_pending_r0  the RL row matched, R0 not run (or unknown): run rl_probe.py first
  undecided      between the thresholds (T1 98-99%, or T2 trained exact 20-50%): read the numbers by hand
  incomplete     T1 or T2 missing: the rule cannot be read
Writes --out (round3_gate.json): lever, decision, why, numbers, signals, missing, inputs."""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA_DEFAULT = HERE.parent.parent

T1_FINE = 0.99            # teacher-forced action accuracy in both halves: errors pile up only when free-running
T1_CAPACITY = 0.98        # below this in a half: capacity signal
T1_DROP = 0.01            # first half minus second half at least this: a clear second-half drop
T2_RL_MAX = 20.0          # trained-row exact under this (%): errors pile up
T2_DATA_MIN = 50.0        # trained-row exact at least this (%) ...
T2_HELDOUT_MAX = 2.0      # ... and held-out exact at most this (%, "about 1%"): no generalisation
GLUE_GAP = 0.10           # glue miss rate at joins this much over inside parts: a data (wiring) signal

DECISIONS = {
    "capacity_stop": "Stop RL. Report to the owner: capacity signal; the next lever is an own larger teacher distilled "
                     "into the 72M model (a later round).",
    "data_first": "Wired-composition data first (step 4), then RL on top of it.",
    "rl": "RL (step 2): reward changes, pool and the R1 mini run.",
    "rl_killed": "The routing rule points to RL but R0 kills it: no RL. Report to the owner with these numbers.",
    "rl_pending_r0": "The routing rule points to RL: run rl_probe.py (R0) before step 2.",
    "undecided": "Between the plan's thresholds: no rule matches; read the numbers by hand.",
    "incomplete": "T1 or T2 is missing: run action_tf_probe.py and score_trainfit.py first.",
}


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def t1_numbers(d, model=None, which="heldout"):
    """First / second half action accuracy (and var) of one model and set from action_tf_probe JSON."""
    models = d.get("models") or []
    if not models:
        return None
    m = next((x for x in models if x.get("label") == model), None) if model else models[0]
    if m is None:
        raise SystemExit(f"T1: no model labelled {model!r} (have: {[x.get('label') for x in models]})")
    s = (m.get("sets") or {}).get(which) or {}
    act, var = s.get("action") or {}, s.get("var") or {}
    if not (act.get("first") or {}).get("n") or not (act.get("second") or {}).get("n"):
        return None
    return {"t1_model": m.get("label"), "t1_step": m.get("step"), "t1_set": which,
            "t1_action_first": act["first"]["acc"], "t1_action_second": act["second"]["acc"],
            "t1_action_n": act["first"]["n"] + act["second"]["n"],
            "t1_var_first": (var.get("first") or {}).get("acc"), "t1_var_second": (var.get("second") or {}).get("acc")}


def t2_numbers(d):
    g = d.get("groups") or {}
    t, h = g.get("trained") or {}, g.get("heldout") or {}
    if not t.get("n") or not h.get("n"):
        return None
    out = {"t2_step": d.get("step"), "t2_trained_n": t["n"], "t2_heldout_n": h["n"],
           "t2_trained_exact_pct": t["exact_pct"], "t2_heldout_exact_pct": h["exact_pct"]}
    for name, s in (("trained", t), ("heldout", h)):
        for k in ("recall_pct", "recall_first_half_pct", "recall_second_half_pct", "written_per_needed"):
            if k in s:
                out[f"t2_{name}_{k}"] = s[k]
    return out


def forensics_numbers(d):
    """Per run: the composed set's shares (else all rows'), the numbers 1c reports."""
    keys = ("extra_in_any_copy", "missed_in_any_copy", "miss_rate_first_half", "miss_rate_second_half",
            "miss_rate_at_join", "miss_rate_inside", "glue_miss_rate_at_join", "glue_miss_rate_inside")
    runs = {}
    for label, r in (d.get("runs") or {}).items():
        s = ((r.get("by_set") or {}).get("composed") or r.get("all") or {})
        sh = s.get("shares") or {}
        if not s.get("rows"):
            continue
        runs[label] = dict({k: sh.get(k) for k in keys}, rows=s.get("rows"),
                           set="composed" if (r.get("by_set") or {}).get("composed") else "all")
    return {"runs": runs}


def split_numbers(d):
    c = d.get("configs") or {}
    w, s = c.get("whole") or {}, c.get("split") or {}
    if "right" not in w or "right" not in s:
        return None
    return {"split_requests": d.get("requests"), "split_whole_right": w["right"], "split_split_right": s["right"],
            "split_gain": s["right"] - w["right"], "split_gained": len(d.get("gained") or ()),
            "split_lost": len(d.get("lost") or ())}


def rl_numbers(d):
    g = d.get("groups") or {}
    d2, a = g.get("depth2") or {}, g.get("all") or {}
    return {"rl_probe_verdict": d.get("verdict", "unknown"), "rl_probe_why": d.get("why"),
            "rl_probe_complete": d.get("complete"),
            "r0_depth2_share_std_above": d2.get("share_std_above"),
            "r0_best_minus_mean_recall_pts": d.get("best_minus_mean_recall_pts", a.get("best_minus_mean_recall_pts")),
            "r0_pass_at_1": a.get("pass_at_1"), "r0_pass_at_k": a.get("pass_at_k"),
            "r0_depth2_pass_at_1": d2.get("pass_at_1"), "r0_depth2_pass_at_k": d2.get("pass_at_k"),
            "r0_oracle_minus_picked_rate": a.get("oracle_minus_picked_rate")}


def decide(t1, t2, rl, drop=T1_DROP):
    """(lever, why list) by the plan's routing rule."""
    if t1 is None or t2 is None:
        return "incomplete", [f"{n} missing" for n, x in (("T1", t1), ("T2", t2)) if x is None]
    f, s = t1["t1_action_first"], t1["t1_action_second"]
    tr, he = t2["t2_trained_exact_pct"], t2["t2_heldout_exact_pct"]
    why = []
    if min(f, s) < T1_CAPACITY:
        why.append(f"T1 action accuracy {min(f, s):.2%} < {T1_CAPACITY:.0%} in a half ({t1['t1_model']}, "
                   f"{t1['t1_set']} rows)")
    if f - s >= drop:
        why.append(f"T1 second half drops {100 * (f - s):.1f} points ({f:.2%} -> {s:.2%})")
    if why:
        return "capacity_stop", why
    if tr >= T2_DATA_MIN and he <= T2_HELDOUT_MAX:
        why = [f"T2 trained exact {tr:g}% >= {T2_DATA_MIN:g}% and held-out {he:g}% <= {T2_HELDOUT_MAX:g}%: "
               "the model does not generalise"]
        if rl and rl.get("rl_probe_verdict") == "kill":
            why.append("R0 says kill: no RL on top until a new R0 on the step-4 model says go")
        return "data_first", why
    if tr < T2_RL_MAX and min(f, s) >= T1_FINE:
        why = [f"T2 trained exact {tr:g}% < {T2_RL_MAX:g}% and T1 action accuracy >= {T1_FINE:.0%} in both halves "
               f"({f:.2%} / {s:.2%}): errors pile up"]
        if rl is None or rl.get("rl_probe_verdict") not in ("go", "kill"):
            return "rl_pending_r0", why + ["R0 (rl_probe) not run or no verdict"]
        if rl["rl_probe_verdict"] == "kill":
            return "rl_killed", why + ["R0 kill: " + "; ".join(rl.get("rl_probe_why") or [])]
        return "rl", why + ["R0 go: " + "; ".join(rl.get("rl_probe_why") or [])]
    why = []
    if T1_CAPACITY <= min(f, s) < T1_FINE:
        why.append(f"T1 action accuracy {min(f, s):.2%} is between {T1_CAPACITY:.0%} and {T1_FINE:.0%}")
    if T2_RL_MAX <= tr < T2_DATA_MIN or (tr >= T2_DATA_MIN and he > T2_HELDOUT_MAX):
        why.append(f"T2 trained exact {tr:g}%, held-out {he:g}%: neither < {T2_RL_MAX:g}% nor (>= {T2_DATA_MIN:g}% "
                   f"with held-out <= {T2_HELDOUT_MAX:g}%)")
    return "undecided", why or ["no rule matched"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpa", default=str(RPA_DEFAULT))
    ap.add_argument("--t1", default="")
    ap.add_argument("--t1-model", default=None, help="label in the T1 JSON (default: its first model)")
    ap.add_argument("--t1-set", default="heldout", choices=("heldout", "trained"))
    ap.add_argument("--t2", default="")
    ap.add_argument("--forensics", default="")
    ap.add_argument("--rl-probe", default="")
    ap.add_argument("--split", default="")
    ap.add_argument("--drop", type=float, default=T1_DROP, help="a clear T1 second-half drop (fraction, 0.01 = 1 point)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    run = Path(a.rpa) / "local_run"
    paths = {"t1": Path(a.t1) if a.t1 else run / "action_tf_probe.json",
             "t2": Path(a.t2) if a.t2 else run / "trainfit" / "summary.json",
             "forensics": Path(a.forensics) if a.forensics else run / "forensics.json",
             "rl_probe": Path(a.rl_probe) if a.rl_probe else run / "rl_probe" / "rl_probe.json",
             "split": Path(a.split) if a.split else run / "eval_split" / "summary.json"}
    raw = {k: read_json(p) for k, p in paths.items()}
    t1 = t1_numbers(raw["t1"], a.t1_model, a.t1_set) if raw["t1"] else None
    t2 = t2_numbers(raw["t2"]) if raw["t2"] else None
    rl = rl_numbers(raw["rl_probe"]) if raw["rl_probe"] else None
    sp = split_numbers(raw["split"]) if raw["split"] else None
    fx = forensics_numbers(raw["forensics"]) if raw["forensics"] else None
    missing = [k for k, v in (("t1", t1), ("t2", t2), ("rl_probe", rl), ("split", sp), ("forensics", fx)) if v is None]
    lever, why = decide(t1, t2, rl, a.drop)
    numbers = {}
    for part in (t1, t2, rl, sp):
        numbers.update(part or {})
    signals = {}
    if fx and fx["runs"]:
        gaps = [r["glue_miss_rate_at_join"] - r["glue_miss_rate_inside"] for r in fx["runs"].values()
                if r.get("glue_miss_rate_at_join") is not None and r.get("glue_miss_rate_inside") is not None]
        if gaps:
            signals["glue_misses_at_joins"] = max(gaps) >= GLUE_GAP
            signals["glue_join_minus_inside"] = round(max(gaps), 3)
    if t2 and "t2_trained_recall_first_half_pct" in t2:
        signals["t2_trained_second_half_recall_gap_pts"] = round(t2["t2_trained_recall_first_half_pct"]
                                                                 - t2["t2_trained_recall_second_half_pct"], 1)
    rep = {"lever": lever, "decision": DECISIONS[lever], "why": why, "numbers": numbers, "signals": signals,
           "forensics": fx, "missing": missing, "inputs": {k: str(p) for k, p in paths.items()},
           "thresholds": {"t1_fine": T1_FINE, "t1_capacity": T1_CAPACITY, "t1_drop": a.drop, "t2_rl_max": T2_RL_MAX,
                          "t2_data_min": T2_DATA_MIN, "t2_heldout_max": T2_HELDOUT_MAX},
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if raw["rl_probe"] and isinstance(raw["rl_probe"].get("verifier_gate"), dict):
        rep["build_verifier"] = bool(raw["rl_probe"]["verifier_gate"].get("build_verifier"))
    out = Path(a.out) if a.out else run / "round3_gate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")

    print("== round 3 gate (notes/ROUND_3_PLAN.md routing rule)")
    if t1:
        print(f"  T1 {t1['t1_model']} ({t1['t1_set']}): action {t1['t1_action_first']:.2%} first half, "
              f"{t1['t1_action_second']:.2%} second half (n {t1['t1_action_n']})")
    if t2:
        print(f"  T2: trained exact {t2['t2_trained_exact_pct']}% of {t2['t2_trained_n']}, held-out "
              f"{t2['t2_heldout_exact_pct']}% of {t2['t2_heldout_n']}")
    if rl:
        print(f"  R0: {rl['rl_probe_verdict']} | depth-2 groups with spread {rl['r0_depth2_share_std_above']}, "
              f"best-mean recall {rl['r0_best_minus_mean_recall_pts']} points, pass@1 {rl['r0_pass_at_1']}, "
              f"pass@k {rl['r0_pass_at_k']}")
    if sp:
        print(f"  split: {sp['split_whole_right']} -> {sp['split_split_right']} right of {sp['split_requests']} "
              f"({sp['split_gain']:+d})")
    for label, r in (fx or {}).get("runs", {}).items():
        print(f"  1c {label} ({r['set']}, {r['rows']} rows): glue missed at joins {r.get('glue_miss_rate_at_join')} vs "
              f"inside {r.get('glue_miss_rate_inside')}, extras in copied runs {r.get('extra_in_any_copy')}")
    if "build_verifier" in rep:
        print(f"  step 5 verifier: {'build' if rep['build_verifier'] else 'not needed'} (oracle@k - picked@k)")
    if missing:
        print("  missing:", ", ".join(missing))
    print(f"\nDECISION [{lever}]: {DECISIONS[lever]}")
    for w in why:
        print("  -", w)
    print(f"-> {out}")
    return 0 if lever != "incomplete" else 1


if __name__ == "__main__":
    sys.exit(main())
