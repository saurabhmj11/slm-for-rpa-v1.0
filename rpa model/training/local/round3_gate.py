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
Writes --out (round3_gate.json): lever, decision, why, numbers, signals, missing, inputs.

Stage gates (notes/ROUND_4_PLAN.md D, the round-4 plan run as round 3 stages 3a-3d):

    python training/local/round3_gate.py stage NAME --new FILE [FILE ...] [--ref FILE ...] [--set K=V ...]
                                         [--ref-set K=V ...] [--out FILE]

  start  which model 3b starts from: --new the 3jobs model's numbers, --ref 2e2's. The 3jobs model when it is at
         least as good on the 289 set and on composed-split, else 2e2 (--new-path / --ref-path are echoed as "start_path")
  probe  --ref the start model, --new the probe run without plan-lite, --lite the probe run with plan-lite: wired-job
         exact must rise by at least 8 points (else kill G1); plan-lite is kept only if the 289 set drops by 2 or less
  3b     go: composed (best of split and step path, per 150) >= 30, 289 >= 80, loops <= 7; kill: composed <= 23 or
         289 <= 77 (revert to the control); between: one more epoch (--extra-epoch-done: undecided, the control stays)
  step   the step path: kill state rows when it is 3 or more below split mode, or stops early on over 10%
  3c     keep: composed +5 over 3b (--ref), loops <= 3b + 2, actions/needed <= 1.15, 289 at most 2 below 3b; a loop rise
         over 50% kills. Also says whether 3d (DPO) is worth running: loops or overrun persist
  3d     kill (revert to 3c, --ref): held-out pair accuracy < 65% (dpo_pc's dpo_report.json), composed gain < 5, loops
         rising, or short solved down by more than 2 of 64
  selfcheck  the serving self-check's install gate (notes/RECURSIVE_PLAN.md idea 2) on the final checkpoint: --ref the
         self-check off, --new on (round3_suite.py selfcheck: 2 steady seeds each, OOA_SPLIT=1; use --runs). on (install,
         round3_suite.py selfcheck-install): composed +6 or more per 150, 289 right and verified each down by 1 or less,
         loops at most the off level, actions/needed <= 1.25, p90 time up by 20 s or less, wired-composed no worse;
         kill: composed gain under +3 or 289 down by 3 or more; between: off (keep it off, re-test after 3d)
  loop   whether 3c runs one more round (notes/RECURSIVE_PLAN.md idea 1, stage 3c2): --new 3c-1's numbers and
         rft_loop.py stats of its samples (+ its probe report.json), --ref 3b's numbers (+ 3b's probe report.json).
         stop when 3c-1 lost more than 2 on the 289 set, or the 0-GPU gates fail: pass@8 - pass@1 under 10 points
         (under 5 on 2+ part or on state rows), fewer than 1,500 hard kept rows, confusion-hit rate under 30%. With
         both probe reports: go when 3c-1's probe pass@1 beats 3b's by 3 points or more, else stop; without them:
         probe (the 0-GPU gates passed: sample the probe set with both models, then read this gate again)
  3c-iter  one more 3c round (--new it_n's numbers, stats and probe report; --prev the round before; --ref 3b):
         revert (the round before stays best) when 289 is more than 2 below 3b or loops rose over 50%; stop (the
         round before stays) when the probe gain is under 2 points, hard kept rows under 300 or a check fails;
         continue (this round is best, another may follow) when the probe gain is 3 or more, wired-job exact not
         down, 289 >= 3b - 2, loops <= 3b + 2, actions/needed 0.90-1.15 and distinct kept sequences >= 85% of the
         round before; keep (this round is best, no more rounds) with a gain of 2 to 3 and every check passed
  cpu    (round 4) --new the real-limits run (round3_suite.py score --real-limits), --ref the same pack's steady run,
         --new-answers / --ref-answers their s289.json: pass when the short median is <= 3 s, p90 <= 8 s and the paired
         289 in-order recall is not worse (lower bound above -0.01); else fail
  null   the noise rule alone: within +-3 of the reference on the 289 set and on composed is a null result (3b and 3c
         report it too); --ref missing: the plan's base (83 of 289, composed 20 with split)

Numbers files (merged in order, --set last): a flat JSON of the keys below (or under "scores"), a score_split.py
summary.json (configs whole / split / step / oracle -> composed_*, requests -> composed_n) or dpo_pc's report.
  s289, composed_split, composed_step, composed_oracle, composed_whole, composed_n, loops, actions_per_needed,
  short_solved, step_early_stop_rate, wired_job_exact_pct, heldout_pair_accuracy
--runs: the --new / --ref files are repeat runs of the same sets (eval_pc --repeat 2: installed_model.json and
installed_model_#2.json); each number is their mean, the per-run numbers are kept in "runs" (start uses it).
--split-test FILE (start): the split test's summary.json on the installed model, reported only.
Writes --out (default local_run/round3_gate_<stage>.json): stage, lever, decision, why, new, ref, null_result.

Round 4 (notes/ROUND4_FIX_PLAN.md 6; every default keeps the round-3 decisions):
  --new-answers / --ref-answers FILE ...  eval_pc per-request answers (one file per seed run): "paired" in the report,
         paired_delta (2000-sample paired bootstrap of in-order recall) and exact McNemar on right, composed and all
  --paired / OOA_GATE_PAIRED=1  3b is decided on them against the start model: go when the composed recall CI lower
         bound is above +0.02 and the 289 set's above -0.01, kill when the composed upper bound is below +0.01, else
         null (the control stays); null reads the CIs (null when both hold 0)
  OOA_GATE_COMPOSED=best|split|step  the composed number: best of both paths (default) or the shipped path alone
  OOA_GATE_STEP_FALLBACK=1  step: incomplete (fix serving first) when the step path fell back on over half the requests

    python training/local/round3_gate.py before [--backup DIR] [--state local_run/refine3jobs/state.json] [--out FILE]

Where the model installed before round 3 (2e2) is now (find_before): the kit's backup (d8_backup_before_round3) or
nanochat_base/old_model_<time> (where 3a's install moved it), the one holding the 3jobs run's start step.
Writes {"model", "sft", "step", "source", "why"}; exit 1 when it is nowhere."""
import argparse
import json
import math
import os
import random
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


# ---------------------------------------------------------------------------------------------- stage gates (plan D)
PER = 150                      # composed numbers are compared per 150 requests
BASE_289 = 83                  # the plan's base when there is no reference (2e2)
BASE_COMPOSED = 20             # composed right with split, of 150
NULL_BAND = 3                  # within this of the reference on 289 and composed: a null result
PROBE_G1_RISE = 8.0            # wired-job exact must rise by this many points
PROBE_LITE_DROP = 2            # plan-lite kept only if the 289 set drops by at most this
GO_COMPOSED, GO_289, GO_LOOPS = 30, 80, 7
KILL_COMPOSED, KILL_289 = 23, 77
STEP_BELOW = 3                 # the step path this far below split mode: kill state rows
STEP_EARLY = 0.10              # ... or stopping early on more than this share of requests
KEEP_GAIN, KEEP_LOOPS_UP, KEEP_APN, KEEP_289_DROP, KEEP_LOOP_RISE = 5, 2, 1.15, 2, 0.5
DPO_LOOPS, DPO_APN = 3, 1.10   # 3d is worth running when loops or overrun persist after 3c
DPO_MIN_ACC, DPO_GAIN, DPO_SHORT_DROP = 0.65, 5, 2
SC_GAIN, SC_KILL_GAIN = 6, 3   # self-check: composed gain per 150 to install / under which it is killed
SC_289_DROP, SC_KILL_289 = 1, 3   # 289 right / verified may drop by this much; this much down kills
SC_APN, SC_P90_UP = 1.25, 20.0    # actions per needed at most; p90 seconds up by at most this
# the loop (notes/RECURSIVE_PLAN.md idea 1): 0-GPU gates on 3c-1's own samples, the probe, each extra round
LOOP_GAP, LOOP_GAP_PART, LOOP_HARD, LOOP_HIT = 10.0, 5.0, 1500, 0.30
LOOP_PROBE_GAIN, LOOP_PROBE_STOP, LOOP_MIN_KEPT = 3.0, 2.0, 300
LOOP_289_DROP, LOOP_LOOPS_UP, LOOP_LOOP_RISE = 2, 2, 0.5
LOOP_APN_LO, LOOP_APN_HI, LOOP_DISTINCT = 0.90, 1.15, 0.85
STAGES = ("start", "probe", "3b", "step", "3c", "3d", "null", "selfcheck", "loop", "3c-iter", "cpu")

# ---- round 4 switches (notes/ROUND4_FIX_PLAN.md 6). Every default keeps the round-3 gate decisions as they were.
# OOA_GATE_PAIRED=1 (or stage --paired): the round-4 paired mode. 3b and null are decided on paired_delta (a paired
# bootstrap over the per-request answers of the same requests and seeds, --new-answers / --ref-answers) instead of the
# one-seed count bars above; round3_run.py then also scores the start model as 3b's reference and always runs the
# second seed before a gate decides. Default off: the count bars decide, as in round 3.
PAIRED_ENV = "OOA_GATE_PAIRED"
PAIRED_BOOT, PAIRED_SEED = 2000, 0          # bootstrap samples; random.Random seed (the same CI on every machine)
P3B_GO_COMPOSED = 0.02                       # paired 3b go: composed in-order recall CI lower bound above this ...
P3B_289_NONINF = -0.01                       # ... and the 289 set's lower bound above this (non-inferior)
P3B_KILL_COMPOSED = 0.01                     # paired 3b kill: composed upper bound below this
# OOA_GATE_COMPOSED: the composed number every gate reads. best (default, round 3): the max of split mode and the
# step path, which is biased upward (the max of two noisy numbers) and is not what the app serves; split / step:
# only that path (the one the install ships)
COMPOSED_PATHS = ("best", "split", "step")
COMPOSED_PATH = os.environ.get("OOA_GATE_COMPOSED", "best")
# OOA_GATE_STEP_FALLBACK=1: the step gate says incomplete (fix serving first) instead of judging the state rows when
# the step path did not answer more than this share of the composed requests. Default off (round 3: judged anyway)
STEP_FALLBACK = os.environ.get("OOA_GATE_STEP_FALLBACK", "0") == "1"
STEP_FALLBACK_MAX = 0.5
# the cpu stage (round3_suite.py score --real-limits against the same pack's steady run): the laptop app's latency
CPU_MEDIAN, CPU_P90 = 3.0, 8.0               # short requests: median and p90 seconds at most
CPU_NONINF = -0.01                           # paired in-order recall lower bound (real limits - steady) above this

KEYS = ("s289", "composed_split", "composed_step", "composed_oracle", "composed_whole", "composed_n", "loops",
        "actions_per_needed", "short_solved", "step_early_stop_rate", "wired_job_exact_pct", "heldout_pair_accuracy",
        "s289_verified", "p90_seconds", "median_seconds", "wired_composed_right", "wired_composed_n",
        "pass_gap_pts", "pass_gap_multi_pts", "pass_gap_state_pts", "hard_kept", "confusion_hit_rate",
        "distinct_sequences", "probe_pass1_pct", "step_fallbacks", "short_median_seconds", "short_p90_seconds")
ALIASES = {"289": "s289", "right_289": "s289", "score_289": "s289", "composed": "composed_split",
           "split_right": "composed_split", "step_right": "composed_step", "oracle_right": "composed_oracle",
           "composed_requests": "composed_n", "apn": "actions_per_needed", "actions_needed": "actions_per_needed",
           "wired_exact_pct": "wired_job_exact_pct", "pair_accuracy": "heldout_pair_accuracy"}

STAGE_DECISIONS = {
    ("start", "3jobs"): "Start 3b from the 3jobs model (at least as good as 2e2 on 289 and composed-split).",
    ("start", "2e2"): "Start 3b from 2e2 (the 3jobs model is worse on 289 or composed-split, or was not scored).",
    ("probe", "go"): "Probe passed: keep G1 (wired job rows).",
    ("probe", "kill_g1"): "Kill G1: wired-job exact did not rise enough in the probe.",
    ("3b", "go"): "3b go: continue with 3c (strict rejection sampling).",
    ("3b", "kill"): "3b kill: revert to the control (3a / the start model).",
    ("3b", "one_more_epoch"): "3b between the bars: train one more epoch, then run this gate again with "
                              "--extra-epoch-done.",
    ("3b", "undecided"): "3b still between the bars after the extra epoch: no go; the control stays. Read the numbers "
                         "by hand.",
    ("step", "keep"): "Keep the state rows (the step path holds up).",
    ("step", "kill"): "Kill the state rows: the step path is below split mode or stops early too often.",
    ("3c", "keep"): "3c keep: the strict-RFT model replaces 3b.",
    ("3c", "kill"): "3c kill: revert to 3b.",
    ("3d", "keep"): "3d keep: the DPO model replaces 3c.",
    ("3d", "kill"): "3d kill: revert to 3c.",
    ("null", "null"): "Null result: do not run another SFT variant on the same data line.",
    ("selfcheck", "on"): "Self-check passed its install gate: install it (round3_suite.py selfcheck-install writes "
                         "settings.selfcheck true).",
    ("selfcheck", "off"): "Self-check between the bars (+3 to +6 composed): keep it off by default; re-test after 3d.",
    ("selfcheck", "kill"): "Kill the self-check: composed gain under +3 or the 289 set down by 3 or more; it stays off.",
    ("loop", "go"): "Loop: run one more 3c round (3c2).",
    ("loop", "probe"): "The 0-GPU loop gates passed: sample the probe set with 3b and 3c-1, then read this gate again.",
    ("loop", "stop"): "No more 3c rounds: 3c-1 stands (3d on its pairs).",
    ("3c-iter", "continue"): "This round is the best so far; another round may follow (within the round limit).",
    ("3c-iter", "keep"): "This round is the best; no more rounds.",
    ("3c-iter", "stop"): "No clear gain: the round before stays best; no more rounds.",
    ("3c-iter", "revert"): "Worse than the round before (289 or loops): the round before stays best; no more rounds.",
    ("null", "signal"): "Outside the noise band: a real difference (re-run a promising checkpoint with 2 seeds).",
    ("3b", "null"): "3b inside the paired noise band (round-4 paired gate): no go; the control stays. Read the paired "
                    "deltas by hand before training more on this data line.",
    ("step", "incomplete"): "The step path fell back on most composed requests: fix serving first, then gate the "
                            "state rows.",
    ("cpu", "pass"): "CPU gate passed: the real-limits run is fast enough and no worse than the steady run.",
    ("cpu", "fail"): "CPU gate failed: too slow under real limits, or worse than the steady run.",
}


def _num(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return v
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def scores_of(d):
    """The gate's numbers from one JSON object (flat keys, "scores", a score_split summary or a dpo_pc report)."""
    out = {}
    if not isinstance(d, dict):
        return out
    for src in (d, d.get("scores") if isinstance(d.get("scores"), dict) else {}):
        for k, v in src.items():
            key = ALIASES.get(k, k)
            if key in KEYS and _num(v) is not None:
                out[key] = _num(v)
    conf = d.get("configs")
    if isinstance(conf, dict):                                    # score_split.py summary.json
        for name in ("whole", "split", "step", "oracle"):
            c = conf.get(name)
            if isinstance(c, dict) and _num(c.get("right")) is not None:
                out[f"composed_{name}"] = _num(c["right"])
        st = conf.get("step") if isinstance(conf.get("step"), dict) else {}
        if _num(st.get("early_stop_rate")) is not None:
            out["step_early_stop_rate"] = _num(st["early_stop_rate"])
        elif _num(st.get("stopped_early")) is not None and _num(d.get("requests")):
            out["step_early_stop_rate"] = _num(st["stopped_early"]) / _num(d["requests"])
        if _num(d.get("requests")):
            out["composed_n"] = _num(d["requests"])
    ho = d.get("heldout")
    if isinstance(ho, dict) and _num(ho.get("pair_accuracy")) is not None:   # dpo_pc report
        out["heldout_pair_accuracy"] = _num(ho["pair_accuracy"])
    return out


def merge_scores(files=(), sets=()):
    """Numbers from files (in order), then K=V overrides; (numbers, files that could not be read)."""
    out, bad = {}, []
    for f in files or ():
        d = read_json(f)
        if d is None:
            bad.append(str(f))
            continue
        out.update(scores_of(d))
    for kv in sets or ():
        k, _, v = str(kv).partition("=")
        key = ALIASES.get(k.strip(), k.strip())
        if key not in KEYS or _num(v) is None:
            raise SystemExit(f"--set {kv!r}: want KEY=NUMBER with KEY one of {', '.join(KEYS)}")
        out[key] = _num(v)
    return out, bad


def mean_scores(files=(), sets=()):
    """Numbers of repeat runs of the same sets (eval_pc --repeat: eval_round3's installed_model.json and
    installed_model_#2.json): each file read alone, every key the mean over the files that have it, then K=V
    overrides. -> (numbers, per-run numbers, files that could not be read)."""
    runs, bad = [], []
    for f in files or ():
        d = read_json(f)
        if d is None:
            bad.append(str(f))
            continue
        runs.append(scores_of(d))
    out = {}
    for k in KEYS:
        vals = [r[k] for r in runs if r.get(k) is not None]
        if vals:
            out[k] = round(sum(vals) / len(vals), 3)
    extra, _ = merge_scores((), sets)
    out.update(extra)
    return out, runs, bad


def per150(s, key):
    """A composed count scaled to 150 requests (as is when composed_n is unknown)."""
    v = s.get(key)
    if v is None:
        return None
    n = s.get("composed_n")
    return v * PER / n if n else v


def composed_best(s, path=None):
    """The composed number per 150 (None when it is not there). path (default COMPOSED_PATH, OOA_GATE_COMPOSED):
    best = the max of split mode and the step path (round 3), split / step = that path alone."""
    path = path or COMPOSED_PATH
    if path not in COMPOSED_PATHS:
        raise SystemExit(f"OOA_GATE_COMPOSED={path!r}: want one of {', '.join(COMPOSED_PATHS)}")
    if path != "best":
        return per150(s, f"composed_{path}")
    vals = [x for x in (per150(s, "composed_split"), per150(s, "composed_step")) if x is not None]
    return max(vals) if vals else None


def null_result(new, ref=None, band=NULL_BAND):
    """(null, why): within +-band of the reference (else the plan's base) on 289 and on composed."""
    ref = ref or {}
    r289 = ref.get("s289", BASE_289)
    rc = composed_best(ref) if composed_best(ref) is not None else BASE_COMPOSED
    n289, nc = new.get("s289"), composed_best(new)
    if n289 is None or nc is None:
        return None, ["289 or composed missing: the noise rule cannot be read"]
    d289, dc = n289 - r289, nc - rc
    null = abs(d289) <= band and abs(dc) <= band
    base = "" if ref.get("s289") is not None else f" (ref: plan base constants {BASE_289} / {BASE_COMPOSED})"
    return null, [f"289 {n289:g} vs {r289:g} ({d289:+g}), composed {nc:g} vs {rc:g} ({dc:+g}) per {PER}{base}: "
                  + (f"both within +-{band}: null result" if null else f"outside +-{band}")]


# ---------------------------------------------------------------------------------------------- paired comparison
def _runs(res):
    """Per-request answers as a list of runs ({id: answer}), one per seed: a dict is one run."""
    if res is None:
        return []
    return [r for r in ([res] if isinstance(res, dict) else list(res)) if isinstance(r, dict)]


def _val(rec, key):
    v = rec.get(key) if isinstance(rec, dict) else None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    return float(v) if isinstance(v, (int, float)) else None


def _paired_ids(new_runs, ref_runs, set_label, key):
    """Ids answered on both sides (in the first run's order), in set_label (None / "all": every set), that have key
    on at least one side (rows without gold, recall None everywhere, are left out)."""
    def ids_of(runs):
        out = {}
        for r in runs:
            for i, rec in r.items():
                if isinstance(rec, dict):
                    out.setdefault(i, rec)
        return out
    a, b = ids_of(new_runs), ids_of(ref_runs)
    out = []
    for i, rec in a.items():
        if i not in b:
            continue
        if set_label not in (None, "all") and rec.get("set") != set_label:
            continue
        if all(_val(r.get(i), key) is None for r in new_runs + ref_runs if i in r):
            continue
        out.append(i)
    return out


def _seed_mean(runs, i, key):
    """The mean of key over the runs that answered id i (None counts as 0: a crash or an empty answer)."""
    vals = [(_val(r[i], key) or 0.0) for r in runs if i in r]
    return sum(vals) / len(vals) if vals else 0.0


def paired_delta(new_res, ref_res, set_label=None, key="recall", n_boot=PAIRED_BOOT, seed=PAIRED_SEED):
    """Paired bootstrap of the mean per-request difference new - ref (round 4). new_res / ref_res: eval_pc per-request
    answers ({id: {"set", "right", "recall", ...}}), or a list of them (one per seed: each id's value is its mean over
    the seeds). Ids common to both, in set_label (None / "all": every set); key None counts as 0. n_boot resamples of
    the ids with random.Random(seed). -> {"set", "key", "n", "mean", "lo", "hi", "new_mean", "ref_mean", "n_boot"}
    (lo / hi: the 2.5 / 97.5 percentiles; None when no id is common)."""
    nr, rr = _runs(new_res), _runs(ref_res)
    ids = _paired_ids(nr, rr, set_label, key)
    out = {"set": set_label or "all", "key": key, "n": len(ids), "n_boot": n_boot, "seed": seed}
    if not ids:
        return dict(out, mean=None, lo=None, hi=None, new_mean=None, ref_mean=None)
    nv = [_seed_mean(nr, i, key) for i in ids]
    rv = [_seed_mean(rr, i, key) for i in ids]
    d = [x - y for x, y in zip(nv, rv)]
    n = len(d)
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(d, k=n)) / n for _ in range(max(1, int(n_boot))))
    lo = boots[int(math.floor(0.025 * (len(boots) - 1)))]
    hi = boots[int(math.ceil(0.975 * (len(boots) - 1)))]
    return dict(out, mean=round(sum(d) / n, 4), lo=round(lo, 4), hi=round(hi, 4), new_mean=round(sum(nv) / n, 4),
                ref_mean=round(sum(rv) / n, 4))


def mcnemar(new_res, ref_res, set_label=None, key="right"):
    """Exact McNemar test on a yes/no key (default right), paired by request id: the unit is the request, never a
    (request, seed) pair (a request scored under two seeds is one pair, not two: counting seed runs as pairs doubles
    the discordant counts and makes p far too small). With one run per side this is the textbook McNemar test; with
    several, each request's value is its mean over the seed runs that answered it (None counts as 0, as in
    paired_delta) and the request is discordant when the two means differ (the exact sign test on the per-request
    differences, ties dropped). b: requests where new is higher, c: where ref is higher; p: the two-sided exact
    binomial p of min(b, c) in b + c at 1/2 (math.comb), at most 1. -> {"set", "key", "pairs" (requests paired),
    "b", "c", "p", "runs": [{"b", "c"}, ...] (run k against run k, reported only)}."""
    nr, rr = _runs(new_res), _runs(ref_res)
    ids = _paired_ids(nr, rr, set_label, key)
    b = c = 0
    for i in ids:
        x, y = _seed_mean(nr, i, key), _seed_mean(rr, i, key)
        b += x > y
        c += y > x
    m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, j) for j in range(min(b, c) + 1)) / 2 ** m)
    runs = []
    for k in range(min(len(nr), len(rr))):           # per seed run, for reading by hand (not the test)
        rb = rc = 0
        for i in ids:
            if i in nr[k] and i in rr[k]:
                x, y = bool(_val(nr[k][i], key)), bool(_val(rr[k][i], key))
                rb += x and not y
                rc += y and not x
        runs.append({"b": rb, "c": rc})
    return {"set": set_label or "all", "key": key, "pairs": len(ids), "b": b, "c": c, "p": round(p, 6),
            "runs": runs}


def read_answers(files):
    """eval_pc per-request answer files (one per seed run). -> (runs, files that could not be read)."""
    runs, bad = [], []
    for f in files or ():
        d = read_json(f)
        if isinstance(d, dict):
            runs.append({k: v for k, v in d.items() if isinstance(v, dict)})
        else:
            bad.append(str(f))
    return runs, bad


def paired_report(new_runs, ref_runs, n_boot=PAIRED_BOOT, seed=PAIRED_SEED):
    """The paired numbers the round-4 gates read: in-order recall deltas (paired_delta) and McNemar on right, for the
    composed set and for the whole 289 set ("all")."""
    return {name: {"recall": paired_delta(new_runs, ref_runs, label, "recall", n_boot, seed),
                   "right": mcnemar(new_runs, ref_runs, label, "right")}
            for name, label in (("composed", COMPOSED_SET), ("all", None))}


COMPOSED_SET = "composed"          # eval_pc's label of the composed set (round3_suite.COMPOSED)


def _ci(d):
    return f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] over {d['n']} requests"


def _ci_has(d):
    return d.get("n") and d.get("lo") is not None


def gate_3b_paired(paired):
    """(lever, why): round-4 3b on paired deltas against the start model. go: composed recall lower bound above
    P3B_GO_COMPOSED and the 289 set's above P3B_289_NONINF; kill: composed upper bound below P3B_KILL_COMPOSED;
    else null (inside the noise: no go, the control stays)."""
    c, a = (paired or {}).get("composed", {}).get("recall") or {}, (paired or {}).get("all", {}).get("recall") or {}
    if not (_ci_has(c) and _ci_has(a)):
        return "incomplete", ["paired answers missing (--new-answers / --ref-answers): the paired 3b gate cannot be read"]
    why = [f"paired composed in-order recall {_ci(c)}; 289 set {_ci(a)}"]
    for name in ("composed", "all"):
        m = paired[name].get("right") or {}
        if m.get("pairs"):
            why.append(f"McNemar right ({name}, by request): {m['b']} better for new, {m['c']} better for start, "
                       f"p {m['p']:.3g}")
    if c["lo"] > P3B_GO_COMPOSED and a["lo"] > P3B_289_NONINF:
        return "go", why + [f"composed lower bound > {P3B_GO_COMPOSED:+g} and 289 lower bound > {P3B_289_NONINF:+g}"]
    if c["hi"] < P3B_KILL_COMPOSED:
        return "kill", why + [f"composed upper bound < {P3B_KILL_COMPOSED:+g}"]
    return "null", why + ["inside the paired noise band"]


def paired_null(paired):
    """(null, why): the paired noise rule: null when the composed and 289 recall CIs both hold 0."""
    c, a = (paired or {}).get("composed", {}).get("recall") or {}, (paired or {}).get("all", {}).get("recall") or {}
    if not (_ci_has(c) and _ci_has(a)):
        return None, ["paired answers missing: the paired noise rule cannot be read"]
    null = c["lo"] <= 0 <= c["hi"] and a["lo"] <= 0 <= a["hi"]
    return null, [f"paired: composed {_ci(c)}, 289 {_ci(a)}: "
                  + ("both CIs hold 0: null result" if null else "a CI excludes 0")]


def gate_cpu(new, ref, paired=None):
    """(lever, why): the CPU gate. new: the real-limits run (round3_suite score --real-limits), ref: the same pack's
    steady run. pass: short median <= CPU_MEDIAN s, short p90 <= CPU_P90 s (all requests when the short numbers are
    not there) and the paired in-order recall of the 289 set (real - steady) not below CPU_NONINF."""
    med = new.get("short_median_seconds", new.get("median_seconds"))
    p90 = new.get("short_p90_seconds", new.get("p90_seconds"))
    a = (paired or {}).get("all", {}).get("recall") or {}
    miss = (["median / p90 seconds"] if med is None or p90 is None else []) + \
        ([] if _ci_has(a) else ["paired answers (--new-answers real limits, --ref-answers steady)"])
    if miss:
        return "incomplete", [f"missing: {', '.join(miss)}"]
    why, fails = [f"median {med:g} s (at most {CPU_MEDIAN:g}), p90 {p90:g} s (at most {CPU_P90:g})",
                  f"paired 289 in-order recall, real limits - steady: {_ci(a)} (lower bound above {CPU_NONINF:+g})"], []
    if med > CPU_MEDIAN:
        fails.append("median")
    if p90 > CPU_P90:
        fails.append("p90")
    if a["lo"] <= CPU_NONINF:
        fails.append("quality under real limits")
    if fails:
        return "fail", why + ["failed: " + ", ".join(fails)]
    return "pass", why


def _missing(s, keys):
    return [k for k in keys if s.get(k) is None]


def gate_start(cand, base):
    """3b's start: the 3jobs model (cand) when it is at least as good as 2e2 (base) on 289 and composed-split."""
    miss = _missing(cand, ("s289", "composed_split"))
    if miss:
        return "2e2", [f"3jobs numbers missing ({', '.join(miss)}): start from 2e2"]
    bmiss = _missing(base, ("s289", "composed_split"))
    if bmiss:
        return "2e2", [f"2e2 numbers missing ({', '.join(bmiss)}): cannot show 3jobs is as good; start from 2e2"]
    c_s, b_s = per150(cand, "composed_split"), per150(base, "composed_split")
    why = [f"289: 3jobs {cand['s289']:g} vs 2e2 {base['s289']:g}; composed-split per {PER}: 3jobs {c_s:g} vs "
           f"2e2 {b_s:g}"]
    if cand["s289"] >= base["s289"] and c_s >= b_s:
        return "3jobs", why
    return "2e2", why


def gate_probe(ref, plain, lite=None):
    """(lever, why, extra): G1 kept when wired-job exact rose by PROBE_G1_RISE points; plan-lite kept when the 289 set
    of the plan-lite run is at most PROBE_LITE_DROP below the run without it."""
    why, extra = [], {}
    runs = [r for r in (plain, lite) if r and r.get("wired_job_exact_pct") is not None]
    if ref.get("wired_job_exact_pct") is None or not runs:
        return "incomplete", ["wired_job_exact_pct missing for the start model or the probe runs"], extra
    best = max(r["wired_job_exact_pct"] for r in runs)
    rise = best - ref["wired_job_exact_pct"]
    lever = "go" if rise >= PROBE_G1_RISE else "kill_g1"
    why.append(f"wired-job exact {ref['wired_job_exact_pct']:g}% -> {best:g}% ({rise:+.1f} points; needs "
               f"+{PROBE_G1_RISE:g})")
    if lite and lite.get("s289") is not None and plain and plain.get("s289") is not None:
        drop = plain["s289"] - lite["s289"]
        extra["plan_lite"] = drop <= PROBE_LITE_DROP
        why.append(f"plan-lite 289 {lite['s289']:g} vs {plain['s289']:g} without ({-drop:+g}): "
                   + ("keep plan-lite" if extra["plan_lite"] else "keep plan descriptions"))
    else:
        extra["plan_lite"] = False
        why.append("plan-lite run or its 289 score missing: keep plan descriptions")
    return lever, why, extra


def gate_3b(new, extra_epoch_done=False):
    """go / kill / one_more_epoch (undecided after the extra epoch)."""
    miss = _missing(new, ("s289", "loops"))
    comp = composed_best(new)
    if miss or comp is None:
        return "incomplete", [f"missing: {', '.join(miss + ([] if comp is not None else ['composed']))}"]
    s, loops = new["s289"], new["loops"]
    path = "best of split and step path" if COMPOSED_PATH == "best" else f"{COMPOSED_PATH} path"
    nums = f"composed {comp:g} per {PER} ({path}), 289 {s:g}, loops {loops:g}"
    if comp <= KILL_COMPOSED or s <= KILL_289:
        return "kill", [nums + f": composed <= {KILL_COMPOSED} or 289 <= {KILL_289}"]
    if comp >= GO_COMPOSED and s >= GO_289 and loops <= GO_LOOPS:
        return "go", [nums + f": composed >= {GO_COMPOSED}, 289 >= {GO_289}, loops <= {GO_LOOPS}"]
    why = [nums + ": between the go and kill bars"]
    return ("undecided" if extra_epoch_done else "one_more_epoch"), why


def gate_step(new):
    """keep / kill the state rows by the step path against split mode."""
    st, sp = per150(new, "composed_step"), per150(new, "composed_split")
    if st is None or sp is None:
        return "incomplete", ["composed_step or composed_split missing"]
    why, kill = [f"step path {st:g} vs split {sp:g} per {PER}"], False
    fb = new.get("step_fallbacks")
    if fb is not None:
        share = fb / (new.get("composed_n") or PER)
        why.append(f"the step path fell back on {share:.0%} of the composed requests")
        if STEP_FALLBACK and share > STEP_FALLBACK_MAX:   # OOA_GATE_STEP_FALLBACK=1: a serving failure, not the rows
            return "incomplete", why + [f"over {STEP_FALLBACK_MAX:.0%}: the score measures serving, fix serving first"]
    if sp - st >= STEP_BELOW:
        why.append(f"step path {sp - st:g} below split (kill at {STEP_BELOW})")
        kill = True
    early = new.get("step_early_stop_rate")
    if early is not None:
        why.append(f"stops early on {early:.1%} (kill over {STEP_EARLY:.0%})")
        kill = kill or early > STEP_EARLY
    else:
        why.append("early-stop rate not given")
    return ("kill" if kill else "keep"), why


def gate_3c(new, ref):
    """(lever, why, extra): 3c keep against 3b (ref); extra["run_3d"]: loops or overrun persist."""
    need = ("s289", "loops", "actions_per_needed")
    miss = _missing(new, need) + [f"3b {k}" for k in _missing(ref, ("s289", "loops"))]
    cn, cr = composed_best(new), composed_best(ref)
    if miss or cn is None or cr is None:
        return "incomplete", [f"missing: {', '.join(miss + (['composed'] if cn is None or cr is None else []))}"], {}
    why, fails = [], []
    gain = cn - cr
    why.append(f"composed {cr:g} -> {cn:g} per {PER} ({gain:+g}; needs +{KEEP_GAIN})")
    if gain < KEEP_GAIN:
        fails.append("composed gain")
    why.append(f"loops {ref['loops']:g} -> {new['loops']:g} (at most +{KEEP_LOOPS_UP})")
    if new["loops"] > ref["loops"] + KEEP_LOOPS_UP:
        fails.append("loops")
    if ref["loops"] > 0 and (new["loops"] - ref["loops"]) / ref["loops"] > KEEP_LOOP_RISE:
        why.append(f"loops rose {100 * (new['loops'] - ref['loops']) / ref['loops']:.0f}% (> {KEEP_LOOP_RISE:.0%}): "
                   "automatic kill")
        fails.append("loop rise")
    why.append(f"actions/needed {new['actions_per_needed']:g} (at most {KEEP_APN})")
    if new["actions_per_needed"] > KEEP_APN:
        fails.append("actions/needed")
    why.append(f"289 {ref['s289']:g} -> {new['s289']:g} (at most {KEEP_289_DROP} down)")
    if ref["s289"] - new["s289"] > KEEP_289_DROP:
        fails.append("289")
    extra = {"run_3d": bool(new["loops"] > DPO_LOOPS or new["actions_per_needed"] > DPO_APN)}
    why.append(f"3d (DPO): {'worth running' if extra['run_3d'] else 'not needed'} (loops > {DPO_LOOPS} or "
               f"actions/needed > {DPO_APN})")
    if fails:
        why.append("failed: " + ", ".join(fails))
    return ("kill" if fails else "keep"), why, extra


def gate_3d(new, ref):
    """3d kill against 3c (ref): held-out pair accuracy, composed gain, loops, short solved."""
    miss = _missing(new, ("heldout_pair_accuracy", "loops", "short_solved"))
    miss += [f"3c {k}" for k in _missing(ref, ("loops", "short_solved"))]
    cn, cr = composed_best(new), composed_best(ref)
    if miss or cn is None or cr is None:
        return "incomplete", [f"missing: {', '.join(miss + (['composed'] if cn is None or cr is None else []))}"]
    why, fails = [], []
    acc = new["heldout_pair_accuracy"]
    acc = acc / 100 if acc > 1 else acc
    why.append(f"held-out pair accuracy {acc:.1%} (kill below {DPO_MIN_ACC:.0%})")
    if acc < DPO_MIN_ACC:
        fails.append("pair accuracy")
    why.append(f"composed {cr:g} -> {cn:g} per {PER} ({cn - cr:+g}; kill below +{DPO_GAIN})")
    if cn - cr < DPO_GAIN:
        fails.append("composed gain")
    why.append(f"loops {ref['loops']:g} -> {new['loops']:g}")
    if new["loops"] > ref["loops"]:
        fails.append("loops rising")
    why.append(f"short solved {ref['short_solved']:g} -> {new['short_solved']:g} (kill below -{DPO_SHORT_DROP})")
    if ref["short_solved"] - new["short_solved"] > DPO_SHORT_DROP:
        fails.append("short solved")
    if fails:
        why.append("failed: " + ", ".join(fails))
    return ("kill" if fails else "keep"), why


def gate_selfcheck(new, ref):
    """(lever, why): the self-check install gate, --new the self-check on, --ref off (the same checkpoint)."""
    need = ("s289", "composed_split")
    miss = [f"on {k}" for k in _missing(new, need)] + [f"off {k}" for k in _missing(ref, need)]
    if miss:
        return "incomplete", [f"missing: {', '.join(miss)}"]
    why, fails = [], []
    gain = per150(new, "composed_split") - per150(ref, "composed_split")
    d289 = ref["s289"] - new["s289"]
    why.append(f"composed {per150(ref, 'composed_split'):g} -> {per150(new, 'composed_split'):g} per {PER} "
               f"({gain:+g}; install at +{SC_GAIN}, kill under +{SC_KILL_GAIN})")
    why.append(f"289 right {ref['s289']:g} -> {new['s289']:g} (at most {SC_289_DROP} down; {SC_KILL_289} down kills)")
    if d289 >= SC_KILL_289 or gain < SC_KILL_GAIN:
        return "kill", why + ["failed: " + ("289 drop" if d289 >= SC_KILL_289 else "composed gain")]
    if gain < SC_GAIN:
        fails.append("composed gain")
    if d289 > SC_289_DROP:
        fails.append("289 right")
    if new.get("s289_verified") is not None and ref.get("s289_verified") is not None:
        why.append(f"289 verified {ref['s289_verified']:g} -> {new['s289_verified']:g} (at most {SC_289_DROP} down)")
        if ref["s289_verified"] - new["s289_verified"] > SC_289_DROP:
            fails.append("289 verified")
    else:
        fails.append("289 verified missing")
    if new.get("loops") is not None and ref.get("loops") is not None:
        why.append(f"loops {ref['loops']:g} -> {new['loops']:g} (at most the off level)")
        if new["loops"] > ref["loops"]:
            fails.append("loops")
    if new.get("actions_per_needed") is not None:
        why.append(f"actions/needed {new['actions_per_needed']:g} (at most {SC_APN})")
        if new["actions_per_needed"] > SC_APN:
            fails.append("actions/needed")
    if new.get("p90_seconds") is not None and ref.get("p90_seconds") is not None:
        up = new["p90_seconds"] - ref["p90_seconds"]
        why.append(f"p90 time {ref['p90_seconds']:g} -> {new['p90_seconds']:g} s ({up:+.1f}; at most +{SC_P90_UP:g})")
        if up > SC_P90_UP:
            fails.append("p90 time")
    else:
        fails.append("p90 time missing")
    if new.get("wired_composed_right") is not None and ref.get("wired_composed_right") is not None:
        why.append(f"wired-composed {ref['wired_composed_right']:g} -> {new['wired_composed_right']:g} (no worse)")
        if new["wired_composed_right"] < ref["wired_composed_right"]:
            fails.append("wired-composed")
    if fails:
        why.append("not installed: " + ", ".join(fails))
        return "off", why
    return "on", why


def gate_loop(new, ref):
    """(lever, why): one more 3c round? new: 3c-1's numbers + rft_loop stats (+ probe report), ref: 3b's (+ probe)."""
    miss = _missing(new, ("pass_gap_pts", "hard_kept"))
    if miss:
        return "incomplete", [f"missing: {', '.join(miss)} (rft_loop.py stats of 3c-1's samples)"]
    why, fails = [], []
    if new.get("s289") is not None and ref.get("s289") is not None:
        why.append(f"289: 3b {ref['s289']:g} -> 3c-1 {new['s289']:g} (no loop when more than {LOOP_289_DROP} down)")
        if ref["s289"] - new["s289"] > LOOP_289_DROP:
            return "stop", why + ["3c-1 lost on the 289 set: do not loop"]
    why.append(f"pass@k - pass@1 {new['pass_gap_pts']:g} points (needs {LOOP_GAP:g})")
    if new["pass_gap_pts"] < LOOP_GAP:
        fails.append("pass gap")
    for k, name in (("pass_gap_multi_pts", "2+ part rows"), ("pass_gap_state_pts", "state rows")):
        if new.get(k) is None:
            why.append(f"{name}: no such prompts sampled (not judged)")
            continue
        why.append(f"{name}: gap {new[k]:g} points (needs {LOOP_GAP_PART:g})")
        if new[k] < LOOP_GAP_PART:
            fails.append(f"{name} gap")
    why.append(f"hard kept rows {new['hard_kept']:g} (needs {LOOP_HARD})")
    if new["hard_kept"] < LOOP_HARD:
        fails.append("hard kept rows")
    hit = new.get("confusion_hit_rate")
    why.append(f"confusion-hit rate {'not measured' if hit is None else f'{hit:.0%}'} (needs {LOOP_HIT:.0%})")
    if hit is None or hit < LOOP_HIT:
        fails.append("confusion hits")
    if fails:
        return "stop", why + ["0-GPU gates failed: " + ", ".join(fails)]
    if new.get("probe_pass1_pct") is None or ref.get("probe_pass1_pct") is None:
        return "probe", why + ["0-GPU gates passed; the probe (500 prompts, k = 8) decides"]
    gain = new["probe_pass1_pct"] - ref["probe_pass1_pct"]
    why.append(f"probe pass@1 3b {ref['probe_pass1_pct']:g}% -> 3c-1 {new['probe_pass1_pct']:g}% ({gain:+.1f}; needs "
               f"+{LOOP_PROBE_GAIN:g})")
    return ("go" if gain >= LOOP_PROBE_GAIN else "stop"), why


def gate_3c_iter(new, prev, ref):
    """(lever, why): an extra 3c round (new) against the round before (prev) and 3b (ref)."""
    miss = [f"new {k}" for k in _missing(new, ("probe_pass1_pct", "s289", "loops", "actions_per_needed", "hard_kept"))]
    miss += [f"prev {k}" for k in _missing(prev, ("probe_pass1_pct",))] + [f"3b {k}" for k in _missing(ref, ("s289", "loops"))]
    if miss:
        return "incomplete", [f"missing: {', '.join(miss)}"]
    why, fails = [], []
    why.append(f"289 {new['s289']:g} vs 3b {ref['s289']:g} (at most {LOOP_289_DROP} below)")
    if ref["s289"] - new["s289"] > LOOP_289_DROP:
        return "revert", why + ["289 more than 2 below 3b"]
    pl = prev.get("loops")
    if pl:
        rise = (new["loops"] - pl) / pl
        why.append(f"loops {pl:g} -> {new['loops']:g} ({rise:+.0%}; revert over +{LOOP_LOOP_RISE:.0%})")
        if rise > LOOP_LOOP_RISE:
            return "revert", why + ["loops rose more than 50%"]
    gain = new["probe_pass1_pct"] - prev["probe_pass1_pct"]
    why.append(f"probe pass@1 {prev['probe_pass1_pct']:g}% -> {new['probe_pass1_pct']:g}% ({gain:+.1f}; continue at "
               f"+{LOOP_PROBE_GAIN:g}, stop under +{LOOP_PROBE_STOP:g})")
    why.append(f"hard kept rows {new['hard_kept']:g} (stop under {LOOP_MIN_KEPT})")
    if gain < LOOP_PROBE_STOP or new["hard_kept"] < LOOP_MIN_KEPT:
        return "stop", why + ["no clear gain: the round before stays best"]
    if new.get("wired_job_exact_pct") is not None and prev.get("wired_job_exact_pct") is not None:
        why.append(f"wired-job exact {prev['wired_job_exact_pct']:g}% -> {new['wired_job_exact_pct']:g}% (not down)")
        if new["wired_job_exact_pct"] < prev["wired_job_exact_pct"]:
            fails.append("wired-job exact")
    why.append(f"loops {new['loops']:g} vs 3b {ref['loops']:g} (at most +{LOOP_LOOPS_UP})")
    if new["loops"] > ref["loops"] + LOOP_LOOPS_UP:
        fails.append("loops")
    apn = new["actions_per_needed"]
    why.append(f"actions/needed {apn:g} ({LOOP_APN_LO}-{LOOP_APN_HI})")
    if not LOOP_APN_LO <= apn <= LOOP_APN_HI:
        fails.append("actions/needed")
    if new.get("distinct_sequences") is not None and prev.get("distinct_sequences"):
        why.append(f"distinct kept sequences {prev['distinct_sequences']:g} -> {new['distinct_sequences']:g} (at least "
                   f"{LOOP_DISTINCT:.0%})")
        if new["distinct_sequences"] < LOOP_DISTINCT * prev["distinct_sequences"]:
            fails.append("diversity")
    if fails:
        return "stop", why + ["failed: " + ", ".join(fails) + ": the round before stays best"]
    return ("continue" if gain >= LOOP_PROBE_GAIN else "keep"), why


def stage_decide(stage, new, ref=None, lite=None, extra_epoch_done=False, prev=None, paired=None, paired_mode=False):
    """(lever, why, extra) of one stage gate. paired: paired_report of the per-request answers (None: not given).
    paired_mode (OOA_GATE_PAIRED=1 / --paired, round 4): 3b and null are decided on it; the other stages keep their
    count rules (the paired numbers are reported beside them)."""
    ref = ref or {}
    if stage == "cpu":
        lever, why = gate_cpu(new, ref, paired)
        return lever, why, {}
    if paired_mode and stage in ("3b", "null"):
        null, nwhy = paired_null(paired)
        if stage == "null":
            return ("incomplete" if null is None else "null" if null else "signal"), nwhy, {"null_result": null}
        lever, why = gate_3b_paired(paired)
        return lever, why + nwhy, {"null_result": null, "paired_mode": True}
    if stage == "start":
        lever, why = gate_start(new, ref)
        return lever, why, {}
    if stage == "probe":
        return gate_probe(ref, new, lite)
    if stage == "3b":
        lever, why = gate_3b(new, extra_epoch_done)
    elif stage == "step":
        lever, why = gate_step(new)
        return lever, why, {}
    elif stage == "3c":
        lever, why, extra = gate_3c(new, ref)
        null, nwhy = null_result(new, ref)
        return lever, why + nwhy, dict(extra, null_result=null)
    elif stage == "3d":
        lever, why = gate_3d(new, ref)
        return lever, why, {}
    elif stage == "selfcheck":
        lever, why = gate_selfcheck(new, ref)
        return lever, why, {}
    elif stage == "loop":
        lever, why = gate_loop(new, ref)
        return lever, why, {}
    elif stage == "3c-iter":
        lever, why = gate_3c_iter(new, prev or {}, ref)
        return lever, why, {}
    elif stage == "null":
        null, why = null_result(new, ref)
        return ("incomplete" if null is None else "null" if null else "signal"), why, {"null_result": null}
    else:
        raise ValueError(f"unknown stage {stage!r}")
    null, nwhy = null_result(new, ref)          # 3b
    return lever, why + nwhy, {"null_result": null}


def stage_main(argv):
    ap = argparse.ArgumentParser(prog="round3_gate.py stage", description="the plan D stage gates")
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--rpa", default=str(RPA_DEFAULT))
    ap.add_argument("--new", nargs="*", default=[], help="numbers of the model judged (JSON files, merged in order)")
    ap.add_argument("--ref", nargs="*", default=[], help="numbers of the reference model (start: 2e2's)")
    ap.add_argument("--lite", nargs="*", default=[], help="probe: the plan-lite run's numbers")
    ap.add_argument("--prev", nargs="*", default=[], help="3c-iter: the round before's numbers, stats, probe report")
    ap.add_argument("--set", nargs="*", default=[], help="KEY=NUMBER for the judged model (after the files)")
    ap.add_argument("--ref-set", nargs="*", default=[])
    ap.add_argument("--lite-set", nargs="*", default=[])
    ap.add_argument("--new-path", default="", help="start: the 3jobs model folder (echoed as start_path)")
    ap.add_argument("--ref-path", default="", help="start: the 2e2 model folder")
    ap.add_argument("--extra-epoch-done", action="store_true", help="3b: the extra epoch was trained already")
    ap.add_argument("--runs", action="store_true", help="--new / --ref files are repeat runs of the same sets (eval_pc "
                                                        "--repeat 2): each key is their mean (start)")
    ap.add_argument("--split-test", default="", help="start: the split test's summary.json on the installed model "
                                                     "(reported, not decided on: only one model has it)")
    ap.add_argument("--new-answers", nargs="*", default=[], help="eval_pc per-request answer files of the judged "
                    "model (one per seed run, e.g. suite/s289.json and suite_seed2/s289.json): the paired numbers")
    ap.add_argument("--ref-answers", nargs="*", default=[], help="the reference's answer files (the same requests and "
                                                                "seeds, in the same order)")
    ap.add_argument("--paired", action="store_true", help=f"round-4 paired mode ({PAIRED_ENV}=1): 3b and null decided "
                                                          "on paired deltas of the answers (default: the count bars)")
    ap.add_argument("--boot", type=int, default=PAIRED_BOOT, help="paired bootstrap samples")
    ap.add_argument("--boot-seed", type=int, default=PAIRED_SEED)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    paired_mode = a.paired or os.environ.get(PAIRED_ENV, "0") == "1"
    runs = {}
    if a.runs:
        new, runs["new"], bad_n = mean_scores(a.new, a.set)
        ref, runs["ref"], bad_r = mean_scores(a.ref, a.ref_set)
    else:
        new, bad_n = merge_scores(a.new, a.set)
        ref, bad_r = merge_scores(a.ref, a.ref_set)
    lite, bad_l = merge_scores(a.lite, a.lite_set)
    prev, bad_p = merge_scores(a.prev)
    bad_l = bad_l + bad_p
    paired, bad_a = None, []
    if a.new_answers or a.ref_answers:
        na, bad_na = read_answers(a.new_answers)
        ra, bad_ra = read_answers(a.ref_answers)
        bad_a = bad_na + bad_ra
        if na and ra:
            paired = paired_report(na, ra, a.boot, a.boot_seed)
    lever, why, extra = stage_decide(a.stage, new, ref, lite or None, a.extra_epoch_done, prev, paired, paired_mode)
    rep = {"stage": a.stage, "lever": lever,
           "decision": STAGE_DECISIONS.get((a.stage, lever), "Numbers missing: the gate cannot be read."),
           "why": why, "new": new, "ref": ref, "unreadable": bad_n + bad_r + bad_l + bad_a,
           "inputs": {"new": a.new, "ref": a.ref, "lite": a.lite}, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if paired is not None:             # only with answer files given: a round-3 call writes the same report as before
        rep["paired"] = paired
        rep["inputs"].update(new_answers=a.new_answers, ref_answers=a.ref_answers)
    if COMPOSED_PATH != "best":
        rep["composed_path"] = COMPOSED_PATH
    if a.lite or a.lite_set:
        rep["lite"] = lite
    if a.prev:
        rep["prev"] = prev
        rep["inputs"]["prev"] = a.prev
    rep.update(extra)
    if runs:
        rep["runs"] = runs
        why = why + [f"{len(runs['new'])} run(s) of the judged model, {len(runs['ref'])} of the reference, averaged; "
                     "per run: " + "; ".join(
                         f"run {i + 1}: 289 {n.get('s289', '?')} vs {r.get('s289', '?')}, composed-split "
                         f"{n.get('composed_split', '?')} vs {r.get('composed_split', '?')}"
                         for i, (n, r) in enumerate(zip(runs["new"], runs["ref"])))]
        rep["why"] = why
    if a.split_test:
        sp = read_json(a.split_test)
        if isinstance(sp, dict):
            got = scores_of(sp)
            rep["split_test"] = dict(got, step=sp.get("step"))
            why = why + [f"split test on the installed model (step {sp.get('step')}): whole "
                         f"{got.get('composed_whole', '?')} vs split {got.get('composed_split', '?')} of "
                         f"{got.get('composed_n', '?')} (reported only)"]
            rep["why"] = why
        else:
            rep["unreadable"].append(str(a.split_test))
    if a.stage == "selfcheck":         # the frozen pair table the "on" runs were scored with (selfcheck-install checks it)
        shas = {(read_json(f) or {}).get("selfcheck_table") for f in a.new} - {None}
        rep["table"] = shas.pop() if len(shas) == 1 else None
        if len(shas) > 0:
            lever = rep["lever"] = "incomplete"
            rep["decision"] = "The self-check runs used different pair tables."
            why = rep["why"] = rep["why"] + ["the --new runs were scored with different pair tables"]
    if a.stage == "start":
        rep["start_path"] = (a.new_path if lever == "3jobs" else a.ref_path) or None
    out = Path(a.out) if a.out else Path(a.rpa) / "local_run" / f"round3_gate_{a.stage}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"== round 3 stage gate {a.stage} (notes/ROUND_4_PLAN.md D)")
    if rep["unreadable"]:
        print("  unreadable:", ", ".join(rep["unreadable"]))
    print(f"\nDECISION [{lever}]: {rep['decision']}")
    for w in why:
        print("  -", w)
    print(f"-> {out}")
    return 1 if lever == "incomplete" else 0


# ---------------------------------------------------------------------------------------------- the model before round 3
def _steps(d):
    """Steps of model_<N>.pt files with their meta_<N>.json in folder d (sorted)."""
    d = Path(d)
    out = []
    for f in d.glob("model_*.pt") if d.is_dir() else []:
        n = f.stem[len("model_"):]
        if n.isdigit() and (d / f"meta_{n}.json").exists():
            out.append(int(n))
    return sorted(out)


def find_before(rpa, backup=None, state=None):
    """Where the model installed before round 3 (2e2) is now: {"model", "sft", "step", "source", "why"} or None.
    The start step of the 3jobs run (local_run/refine3jobs/state.json "start_step") names it. Looked for in order:
      backup     the kit's copy made before 3a (d8_backup_before_round3, whole when backup_done.txt is in it; its
                 catalog / examples in backup/sft)
      old_model  nanochat_base/old_model_<time>, where eval_pc's install moved it when 3a installed the 3jobs model
                 (eval_round3.txt: "the previous model ... are kept in ..."; catalog / examples beside it), newest first
      installed  the installed model itself, while 3a installed nothing (its step is still the start step)
    A backup whose step is not the start step (a backup made after the 3jobs install) is used only when nothing else
    has that step."""
    rpa = Path(rpa)
    st = read_json(state) if state else None
    st = st if isinstance(st, dict) else {}
    want = st.get("start_step")
    want = int(want) if isinstance(want, (int, float)) or (isinstance(want, str) and want.isdigit()) else None
    why, cands = [], []
    if backup:
        b = Path(backup)
        if (b / "backup_done.txt").exists() and _steps(b):
            sft = b / "sft"
            cands.append({"model": str(b), "sft": str(sft) if (sft / "catalog.jsonl").exists() else None,
                          "step": _steps(b)[-1], "source": "backup"})
        elif b.exists():
            why.append(f"{b}: no whole backup (backup_done.txt or a model missing)")
    olds = sorted((rpa / "nanochat_base").glob("old_model_*"), key=lambda p: p.name, reverse=True)
    for d in olds:
        if _steps(d):
            cands.append({"model": str(d), "sft": str(d) if (d / "catalog.jsonl").exists() else None,
                          "step": _steps(d)[-1], "source": "old_model"})
    d8 = rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
    if _steps(d8):
        sft = rpa / "sft"
        cands.append({"model": str(d8), "sft": str(sft) if (sft / "catalog.jsonl").exists() else None,
                      "step": _steps(d8)[-1], "source": "installed"})
    if want is not None:
        for c in cands:
            if c["step"] == want:
                return dict(c, start_step=want, why=why + [f"the 3jobs run started from step {want}: {c['source']} "
                                                            f"{c['model']} holds it"])
        why.append(f"no model of step {want} (the 3jobs run's start) in " + ", ".join(c["model"] for c in cands))
    for c in cands:
        if c["source"] == "backup":
            return dict(c, start_step=want, why=why + ["the kit's backup made before round 3 (its step could not be "
                                                       "checked against the 3jobs run)"])
    return None


def before_main(argv):
    ap = argparse.ArgumentParser(prog="round3_gate.py before", description="where the model before round 3 (2e2) is "
                                 "now: the kit's backup or nanochat_base/old_model_<time> (find_before)")
    ap.add_argument("--rpa", default=str(RPA_DEFAULT))
    ap.add_argument("--backup", default="", help="the kit's backup folder (d8_backup_before_round3)")
    ap.add_argument("--state", default="", help="the 3jobs run's state.json (local_run/refine3jobs/state.json)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    got = find_before(a.rpa, a.backup or None, a.state or None)
    rep = got or {"model": None, "why": ["the model before round 3 was not found"]}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"the model before round 3: {rep.get('model')} (step {rep.get('step')}, {rep.get('source')})")
    for w in rep["why"]:
        print("  -", w)
    return 0 if got else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "stage":
        return stage_main(argv[1:])
    if argv and argv[0] == "before":
        return before_main(argv[1:])
    return routing_main(argv)


def routing_main(argv=None):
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
