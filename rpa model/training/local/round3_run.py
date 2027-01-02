"""Round 3 on Linux (Kaggle, Colab, a Linux PC): the same stages, stamps and folders as launch/RUN_ROUND3.ps1, in
Python, so a run can move between the Windows PC and a GPU notebook in either direction.

    python round3_run.py --root ROOT [--hours H] [--redo STAGE] [--until STAGE] [--no-install] [--restart]
                         [--allow-cpu] [--dtype auto|float32|bfloat16|float16] [--workers N] [...]
    python round3_run.py --root ROOT --round4 [--hours H] [--round4-install] [...]
    python round3_run.py --root ROOT --round4-rft [--hours H] [--round4-rft-minutes M] [...]

ROOT is the folder that holds "rpa model" (the v7 folder). As on the PC: round3_results (logs, reports, redo marks)
and d8_backup_before_round3 sit next to it (--out / --backup to put them elsewhere), and the stages' own folders are
"rpa model/local_run/round3/<stage>" with stage_done.json stamps chained by "after" (3a, audit, probe, 3b, 3c, 3d,
final). A stage that stopped writes no stamp; running the same line again continues where it stopped.

--round4 runs round 4's "4one" step instead of the round-3 stages (notes/ROUND4_FIX_PLAN.md 4b and 7; Run.round4):
the 4jobs files made again in their round-4 form (make_round3_data --round4) and training/make_round4_data.py's rows
(copied into sft_render), in the answer format round 3 chose, train_pc --recipe 5one from the installed model, the
suite on the new model and the installed model's 289 set (two seeds each, self-check off), then the install rule (289
mean >= 108 and the paired composed recall CI lower bound above 0). A pass is installed only with --round4-install (the
gold set and the CPU median are the PC's to check). Its folder is local_run/round3/round4, its report
round3_results/round4/report.json.

--round4-rft (after a finished --round4, or with it in one line; notes/ROUND4_FIX_PLAN.md 4c, 4d; Run.round4_rft): the
job RFT on the 4one model: make_round4_data --chains (about 3,000 train-tier composed requests cut by the serving
splitter), make_rft_data --chains (the 4one model answers them job by job, each job given its own earlier answers'
variables, k 8 at T 0.7; kept when the checker passes and the must list is in-order exact; easy rows and each family
capped), train_pc --recipe 5rft from 4one (1,200 steps at lr 0.03), the suite (two seeds, self-check off) and round 4's
rule against 4one; only when it passes, RPO (dpo_pc, beta 0.1, NLL 0.2, 600 steps) on kept-or-gold vs the model's own
failed answers, gated the same way against the RFT model. Nothing is installed. Folder local_run/round3/round4rft,
report round3_results/round4/rft_report.json (with the GPU-hour estimate per step).

Time budget (--hours H, for a 12 h notebook session): before every step the runner estimates whether it fits
(per-step estimates, refined by the times it measured, local_run/round3/timings.json). When it does not, it stops
cleanly with exit code 3: "stopped for the time budget at <stage/step>; run again to continue". Steps that can
continue later get a cap instead: training stops between two saved chunks (never inside one), DPO right after a
resume checkpoint, the eval suite / split test / 3a scoring get --minutes caps (their answers are kept; eval_pc and
score_split exit 0 at their limit, so a capped run counts only when every request was answered, and a capped 3a
scoring never installs: the decision runs on all answers once they are in), and the 3c
sampling (make_rft_data --minutes) is split over sessions (the minutes already spent are counted in
local_run/round3/3c/rft_progress.json). Exit codes: 0 done (or stopped by --until), 1 stopped (see the message),
3 the time budget.

Two GPUs (Kaggle's T4 x2; --gpus auto|N, default auto): auto uses every GPU that runs a small computation, at most 2
(a check in a child process); the run then sets OOA_GPUS=N for its steps, so train_pc trains each chunk on N GPUs
(torch.distributed.run) and eval_pc / round3_suite / score_split score with one process per GPU. One GPU found (or
--gpus 1, a CPU, Windows): OOA_GPUS is not set and every step runs exactly as on the PC. train_pc and the scorers fall
back to one GPU by themselves when several fail (a training run that went back to one GPU, train_pc state
"gpus_fallback", is then budgeted at one GPU's chunk time: train_gpus). With N GPUs a step that uses them all (training chunks, eval_pc /
split / suite scoring) is estimated at its one-GPU time / GPU_SPEEDUP until it was measured on N GPUs; timings.json
keeps such times under "<step>@<N>gpus" (with "gpus": N), so one-GPU and N-GPU times never mix.

Precision: a GPU without bfloat16 (P100, T4) gets OOA_DTYPE / NANOCHAT_DTYPE = float32 (v7 overflows in float16);
--dtype sets it by hand. A GPU below capability 7.5 (P100) trains with train_pc --no-compile. A SIGTERM (the
notebook's hard time limit) ends the running step too and stops with exit code 3. Without a GPU the run stops unless --allow-cpu (the PC kit's -CpuOnly).
Nothing here imports torch at module level, and no model, dataset or package is downloaded: the code comes from the
kit (the folder that holds this file's "rpa model", copied into ROOT first as the PC kit does) and missing Python
modules stop the run with a clear message (--wheels DIR installs them from wheel files without internet)."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path

STAGES = ["3a", "audit", "probes", "probe", "3b", "3c", "3c2", "3d", "selfcheck", "final"]
# a stage's stamp names the stamp of the stage before it, except where this says otherwise: the probes (diagnostics,
# never blocking) are a side branch after audit, so probe (and everything after it) never waits for or redoes them
STAMP_AFTER = {"probe": "audit"}
KILLED = -1000                     # a child the runner stopped at a safe point for the time budget
SEED2_SETS = ["289", "step", "oracle", "wired_composed"]
SEED2_OFFSET = 100000
# OOA_GATE_PAIRED=1 (round 4, notes/ROUND4_FIX_PLAN.md 6; default off: the round-3 order and gates as they were):
# 3b scores the start model's 289 set too (two seeds) and is gated on paired deltas against it (round3_gate.py
# --paired); every judged stage runs its second seed BEFORE its gate decides (a one-seed kill, one more epoch or
# undecided is never final), and its gate gets both seeds' per-request answers for the paired report
PAIRED_ENV = "OOA_GATE_PAIRED"
PAIRED_REF_SETS = ["289"]          # the start model's sets in paired 3b (the gate reads the 289 set's answers)


def gate_paired(env=None):
    return (os.environ if env is None else env).get(PAIRED_ENV, "0") == "1"


def answers_beside(numbers):
    """The 289 set's per-request answers (round3_suite's s289.json) beside each suite numbers.json path given."""
    return [str(Path(n).parent / "s289.json") for n in numbers if n]
SUITE_CAPPED_SETS = 5              # the suite's sets that take --minutes (289, step, oracle, wired composed, mine)
STATE_MINUTES = 45                 # make_rft_data --state-minutes (default), on top of --minutes
NEEDED_MODULES = ("torch", "tiktoken", "jsonschema")
BUSY = ("train_pc", "eval_pc", "score_layers", "score_split", "make_big_dataflow", "make_compose_data",
        "make_round2e_data", "make_round3_data", "make_jobs_data", "make_rft_data", "make_state_rows", "make_own_fix",
        "wire_flows", "request_grammar", "render_dataflow", "reward_audit", "round3_suite", "dpo_pc", "oracle_check",
        "bench_int8", "rl_pc", "rl_probe", "action_tf_probe", "score_trainfit", "round3_gate", "replay_forensics",
        "make_heldout", "assistant.app")
# minutes per step before anything was measured (a P100 / T4 in float32; measured times replace them)
EST = {"backup": 5, "kit": 2, "data3a": 120, "check": 3, "train_chunk": 90, "eval3a": 300, "split": 240,
       "oracle": 240, "audit": 10, "before": 2, "pack": 3, "numbers": 1, "gate": 2, "data4": 45, "suite_min": 20,
       "rft_min": 10, "answers": 5, "audit_b": 10, "dpo": 120, "dpo_resume": 30, "best": 2, "install": 3,
       # the recursive plan (notes/RECURSIVE_PLAN.md): probes (G0 logit lens, jobs-forced-to-ultra composed, the
       # retry offline probe), the 3c2 loop (stats, probe set, a 500-prompt k=8 probe per model), the self-check
       "g0": 30, "retry": 3, "loop_stats": 10, "probe_set": 3, "rft_probe": 225, "pairs": 10,
       # --round4: training/make_round4_data.py (split-job rows, bookkeeping drills; its own generators, CPU) and
       # the 4jobs data step in its round-4 form (make_round3_data --stage 4jobs --round4)
       "data_r4": 60, "data4r4": 45,
       # --round4-rft: the job RFT's composed processes (make_round4_data.py --chains; its generators, CPU)
       "data_chain": 20}
# the loop's probe: prompts sampled (k = 8) by each round's model; minutes at most per run. The plan's ~1.5 GPU h on a
# 4060 is ~3.75 h on a T4 (EST rft_probe 225). A probe is only used whole (every prompt answered: the go / stop
# numbers compare the same 500 prompts); a cut one resumes from its samples on the next run.
PROBE_N, PROBE_MINUTES, PROBE_LEAST = 500, 300, 20
LOOP_SETS = ("289", "wired_jobs", "step")    # an extra 3c round's own suite (the best round gets the whole suite)
LOOP_SEED = 2026                   # make_rft_data --seed of 3c-1; round n samples with LOOP_SEED + n - 1
LOOP_CURRICULUM = {2: "1:0.5,2:0.5", 3: "1:0.4,2:0.4,3:0.2"}   # the plan's easy-to-hard prompt mix per round
MAX_EXTRA_ROUNDS = 2
L = "training/local/"
CLEAN_ENV = ("OOA_INT8", "OOA_SEED_OFFSET", "OOA_SPLIT", "OOA_STEP", "OOA_GPUS")   # OOA_GPUS: set by setup()
GPU_SPEEDUP = 1.7                  # assumed speed-up of a step on 2+ GPUs until it was measured on them
AUTO_GPUS = 2                      # --gpus auto: at most this many
GPU_CHECK_MARK = "OOA_GPU_CHECK "


def parallel_step(key):
    """Steps that use every GPU (OOA_GPUS): training chunks and the eval_pc.run_scoring scorings (3a's eval_pc,
    the split test, the eval suite). The oracle diagnostic (score_split --oracle) scores on one GPU."""
    k = str(key)
    return k == "train_chunk" or k.startswith("train_chunk:") or k in ("eval3a", "split", "suite")


def gpu_key(key, gpus):
    """timings.json key of a step's measured time: the key itself on one GPU, "<key>@<n>gpus" on n."""
    return key if gpus <= 1 or not parallel_step(key) else f"{key}@{gpus}gpus"


class Stop(Exception):
    code = 1


class BudgetStop(Stop):
    code = 3

    def __init__(self, where):
        super().__init__(f"stopped for the time budget at {where}; run again to continue")
        self.where = where


def log(msg=""):
    print(msg, flush=True)


def now_s():
    return time.strftime("%Y-%m-%dT%H:%M:%S")          # as PowerShell's Get-Date -Format s


def ps(v):
    """A value as PowerShell's "$(...)" prints it (stamps compare such strings)."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


# --------------------------------------------------------------------------------------------- files
def read_json(p):
    p = Path(p)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError):
        return None


def write_json(p, obj):
    """Atomic: a temp file in the same folder, then a rename (a stamp is either the old one or the new one)."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(obj, indent=2))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_text(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, p)


def read_text(p):
    p = Path(p)
    return p.read_text(encoding="utf-8-sig").strip() if p.exists() else ""


def copy_files(src, dst, patterns=("*.json", "*.txt"), recurse=False, skip_dirs=(), skip_files=()):
    """robocopy src dst patterns [/S /XD /XF]: files only, nothing deleted."""
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        return 0
    n = 0
    for f in (src.rglob("*") if recurse else src.glob("*")):
        if not f.is_file() or any(d in skip_dirs for d in f.relative_to(src).parts[:-1]):
            continue
        if not any(f.match(p) for p in patterns) or any(f.match(x) for x in skip_files):
            continue
        t = dst / f.relative_to(src)
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
        n += 1
    return n


def mirror(src, dst, skip=("__pycache__", ".pytest_cache")):
    """Every file of src into dst whose size or time differs (robocopy /E); nothing in dst is deleted."""
    src, dst = Path(src), Path(dst)
    n = 0
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in skip]
        for f in files:
            s = Path(root) / f
            d = dst / s.relative_to(src)
            st = s.stat()
            if d.exists() and d.stat().st_size == st.st_size and int(d.stat().st_mtime) == int(st.st_mtime):
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
            n += 1
    return n


def installed_step(d8):
    steps = [int(m.group(1)) for f in Path(d8).glob("model_*.pt") if (m := re.match(r"model_(\d+)$", f.stem))]
    return max(steps) if steps else None


def local_path(rpa, p):
    """A path from a stamp or a state file, here: as it is when it exists; a path another machine wrote (a Windows
    path on Linux or the other way) is taken from its "rpa model" part (else from local_run / train_data on)."""
    if p in (None, ""):
        return None
    s = str(p)
    win = re.match(r"^[A-Za-z]:[\\/]", s) is not None
    q = Path(s.replace("\\", "/")) if (os.sep == "/" and not win) else Path(s)
    if not q.is_absolute() and not win:
        q = Path(rpa) / q
    if q.exists() and not (win and os.sep == "/"):
        return q
    parts = [x for x in re.split(r"[\\/]+", s) if x]
    if "rpa model" in parts:
        i = len(parts) - 1 - parts[::-1].index("rpa model")
        return Path(rpa).joinpath(*parts[i + 1:])
    for mk in ("local_run", "train_data", "nanochat_base"):
        if mk in parts:
            return Path(rpa).joinpath(*parts[parts.index(mk):])
    return q


# --------------------------------------------------------------------------------- the stage plan (pure)
# Each returns the argv RUN_ROUND3.ps1 passes to $Py for that step (scripts and paths with "/"; paths as given).
def argv_data3a(workers):
    return [L + "make_round3_data.py", "--workers", str(workers)]


def argv_train3a(allow_cpu, no_compile=False):
    a = [L + "train_pc.py", "--mode", "refine", "--recipe", "3jobs", "--start-from", "pc", "--data",
         "train_data/sft_render"]
    return a + (["--allow-cpu"] if allow_cpu else []) + (["--no-compile"] if no_compile else [])


def argv_eval3a(state, minutes, workers, margin, no_install):
    a = [L + "eval_pc.py", "--run-state", state, "--per-set", "0", "--minutes", str(minutes), "--threads",
         str(max(2, workers)), "--steady", "--repeat", "2", "--margin", str(margin)]
    return a + ([] if no_install else ["--install"])


def argv_split(minutes, workers, out, oracle=False):
    return [L + "score_split.py"] + (["--oracle"] if oracle else []) + \
        ["--minutes", str(minutes), "--threads", str(max(2, workers)), "--out", out]


# the code a served answer depends on: the server, the splitter, repair, and round3_suite.ANSWER_CODE (decoding,
# format, reward, step builder); kept in step with that list by test_round3_run
SERVING_CODE = ("serving/ooa_server.py", "serving/request_split.py", "training/repair.py",
                "serving/step_builder.py", "serving/flow_graph.py", "training/ooa_format.py", "training/ooa_reward.py",
                "assistant/constrained.py", "assistant/model_backend.py", "assistant/quantize.py")


def serving_code_id(rpa):
    """A short id of the serving code (the files a code update changes answers with)."""
    h = hashlib.sha1()
    for rel in SERVING_CODE:
        f = Path(rpa) / rel
        h.update(rel.encode() + b"\0" + (f.read_bytes() if f.exists() else b"-"))
    return h.hexdigest()[:12]


def argv_audit_a(catalog, out, jobs=None):
    a = [L + "reward_audit.py", "--records", "train_data/dataflow_big/train_records.jsonl", "--n", "600",
         "--catalog", catalog, "--out", out]
    return a + (["--gold", jobs] if jobs else [])


def argv_before(backup, state, out):
    return [L + "round3_gate.py", "before", "--backup", backup, "--state", state, "--out", out]


def argv_pack(model, pack, data, sft_from="", tok=""):
    a = [L + "round3_suite.py", "pack", "--model", model, "--out", pack, "--data", data]
    return a + (["--sft-from", sft_from] if sft_from else []) + (["--tokenizer", tok] if tok else [])


def argv_numbers(scores, out):
    return [L + "round3_suite.py", "numbers", "--scores", scores, "--out", out]


def argv_gate(stage, out, args):
    return [L + "round3_gate.py", "stage", stage, "--out", out] + list(args)


def argv_data4(workers, lite=False, no_g1=False, samples=None, state_samples=None, plan_lite_first=False,
               round4=False):
    """make_round3_data --stage 4jobs. plan_lite_first: the probe's plan-lite call (--plan-lite before --workers).
    round4: the rows recipe 5one's shares assume (make_round3_data --round4: wired twins, job 1 rows, depth 4, 35%
    stop rows); off, the command is round 3's as it was."""
    if plan_lite_first:
        return [L + "make_round3_data.py", "--stage", "4jobs", "--plan-lite", "--workers", str(workers)]
    a = [L + "make_round3_data.py", "--stage", "4jobs", "--workers", str(workers)]
    if samples:
        a += ["--samples", samples]
    a += ["--plan-lite"] if lite else []
    a += ["--no-g1"] if no_g1 else []
    a += ["--state-samples", state_samples] if state_samples else []
    a += ["--round4"] if round4 else []
    return a


def argv_suite(pack, out, minutes, workers, eval_dir=None, mine=None, only=(), seed=0, selfcheck=None):
    a = [L + "round3_suite.py", "score", "--pack", pack, "--out", out, "--minutes", ps(minutes), "--threads",
         str(max(2, workers))]
    a += ["--eval-dir", eval_dir] if eval_dir else []
    a += ["--my-requests", mine] if mine else []
    a += ["--only"] + list(only) if only else []
    a += ["--seed-offset", str(seed)] if seed else []
    a += ["--selfcheck", selfcheck] if selfcheck else []
    return a


def argv_train_stage(recipe, start_root, extra=(), allow_cpu=False, no_compile=False):
    a = [L + "train_pc.py", "--mode", "refine", "--recipe", recipe, "--start", start_root, "--data",
         "train_data/sft_render"] + list(extra)
    return a + (["--allow-cpu"] if allow_cpu else []) + (["--no-compile"] if no_compile else [])


# --round4 (notes/ROUND4_FIX_PLAN.md 4b and 7): the "4one" SFT run, recipe 5one, from the installed model, then the
# plan's install rule. Its folder is local_run/round3/round4 (not a STAGES entry: it never joins the round-3 chain, so
# --redo / --until and the PC kit's stamps are untouched); its report round3_results/round4/report.json.
R4 = "round4"
R4_RECIPE = "5one"
R4_MIN_289 = 108                   # install rule: the 289 set's mean over the two seeds at least this
R4_DATA_DIR = "train_data/round4"
# the 4jobs data step's sft_render files that recipe 5one reads (wired_jobs, grammar_split, state, own_fix): round 4
# always makes them again once, in their round-4 form (argv_data4 round4=True: 5one's shares assume wired twins, job 1
# rows, depth 4, 35% stop rows and own_fix from the model's real failures; round 3's files are the rows the plan
# blames), with its own timing key and stamp (local_run/round3/round4/data4.json)
R4_BACKUP = "round4_backup"        # sft_render/<this>/: a file a round-4 file of the same name replaced, moved once
R4_RFT = "train_data/rft"          # 3c's sampling folder: failures.jsonl (own_fix), state_samples.jsonl (state rows)
# the suites run with the serving self-check off on both sides: the reference pack carries the installed
# render_report (settings.selfcheck may be on) and the 4one pack sft_render's, so leaving it to each pack would score
# the two models in different serving set-ups
R4_SELFCHECK = "off"


def argv_data_round4(lite=False):
    """The round-4 data step (its own generators only); its *_train.jsonl rows go into sft_render (round4_rows).
    lite: plan-lite answers, as the 4jobs files of this round are (one answer format in one round)."""
    return ["training/make_round4_data.py", "--out", R4_DATA_DIR] + (["--plan-lite"] if lite else [])


def round4_decision(new_nums, ref_nums, paired=None, least=R4_MIN_289):
    """The plan's install rule for the 4one model (notes/ROUND4_FIX_PLAN.md 7), as far as a notebook can measure it:
    the 289 set's mean over the two seed runs at least `least`, and the paired composed in-order recall delta against
    the installed model (round3_gate.paired_delta over both seeds' per-request answers) with its CI lower bound above
    0. A mean of 0 or a lower bound below 0 is a model that is not shown better, and the installed model stays;
    without a paired result nothing passes (the mean composed numbers are reported only: 2 runs of 150 requests sit
    well inside the noise). The gold set and the CPU median are not measured here, so a pass is still the PC's to
    install (Run.round4). new_nums / ref_nums: the numbers.json dicts of the seed runs. -> {"install", "why", ...}"""
    def mean(runs, key):
        v = [r.get(key) for r in runs if isinstance(r, dict) and isinstance(r.get(key), (int, float))]
        return round(sum(v) / len(v), 2) if v and len(v) == len(runs) else None
    s289, ref289 = mean(new_nums, "s289"), mean(ref_nums, "s289")
    comp, ref_comp = mean(new_nums, "composed_split"), mean(ref_nums, "composed_split")
    out = {"s289_runs": [r.get("s289") if isinstance(r, dict) else None for r in new_nums], "s289_mean": s289,
           "ref_s289_runs": [r.get("s289") if isinstance(r, dict) else None for r in ref_nums],
           "ref_s289_mean": ref289, "composed_mean": comp, "ref_composed_mean": ref_comp, "least_289": least,
           "paired_composed_recall": paired}
    ok289 = s289 is not None and s289 >= least
    if paired and paired.get("n") and paired.get("lo") is not None:
        how, okc = "paired composed in-order recall CI lower bound > 0", paired["lo"] > 0
        bad = f"composed not shown better than the installed model (paired delta {paired.get('mean')}, CI " \
              f"[{paired.get('lo')}, {paired.get('hi')}] over {paired.get('n')} requests)"
    else:
        how, okc = "paired composed answers missing", False
        bad = "no paired composed result (per-request answers missing): the install rule cannot be read"
    out.update(composed_rule=how, composed_ok=okc, s289_ok=ok289, install=bool(ok289 and okc))
    why = [] if ok289 else [f"289 mean {s289} below {least}"]
    why += [] if okc else [bad]
    out["why"] = "; ".join(why) or "289 and composed pass"
    return out


R4_BEGINNER_SET = "beginner"       # the 289 set's everyday-wording requests (eval/beginner_requests.jsonl)
R4_BEGINNER_SLACK = 0.0            # the new model's mean of them may not fall below the reference's by more than this


def beginner_mean(runs, set_name=R4_BEGINNER_SET):
    """Mean over the runs of the requests of one set answered right (per-request answer dicts, s289.json), or None
    when no run holds that set."""
    counts = []
    for r in runs or ():
        rows = [v for v in r.values() if isinstance(v, dict) and v.get("set") == set_name]
        if rows:
            counts.append(sum(1 for v in rows if v.get("right")))
    return round(sum(counts) / len(counts), 2) if counts else None


def beginner_rule(dec, new_runs, ref_runs, slack=R4_BEGINNER_SLACK):
    """The round-4 RFT / RPO install rule's short-request guard: the beginner set (short everyday wording) may not
    drop against the reference. 4one gained 17.5 long requests but lost 3.5 of these (56.5 -> 53.0), dropping the
    one action a short request needs; a model that trades them away is no install candidate. Missing answers: the
    rule cannot be read, so it does not pass. -> dec with beginner_* keys, install and why updated."""
    dec = dict(dec or {})
    new_b, ref_b = beginner_mean(new_runs), beginner_mean(ref_runs)
    ok = new_b is not None and ref_b is not None and new_b >= ref_b - slack
    dec.update(beginner_mean=new_b, ref_beginner_mean=ref_b, beginner_ok=ok)
    if not ok:
        dec["install"] = False
        why = (f"beginner set {new_b} below the reference's {ref_b}" if new_b is not None and ref_b is not None
               else "beginner set answers missing")
        prev = dec.get("why")
        dec["why"] = why if not prev or prev == "289 and composed pass" else f"{prev}; {why}"
    return dec


def load_paired_delta():
    """round3_gate.paired_delta from the gate file beside this runner (the kit's own), or None when that file has no
    such function or cannot be loaded (an older kit: the decision then reads the mean composed numbers)."""
    f = Path(__file__).resolve().parent / "round3_gate.py"
    try:
        spec = importlib.util.spec_from_file_location("_round4_gate", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception:                                  # noqa: BLE001 (any failure: the fallback rule)
        return None
    fn = getattr(mod, "paired_delta", None)
    return fn if callable(fn) else None


def answer_runs(files):
    """eval_pc per-request answer files -> [{id: answer}] (unreadable files left out)."""
    runs = []
    for f in files:
        d = read_json(f)
        if isinstance(d, dict):
            runs.append({k: v for k, v in d.items() if isinstance(v, dict)})
    return runs


def round4_rows(src, sft):
    """The round-4 data step's training files (src/*_train.jsonl) into sft_render, where train_pc --recipe 5one
    reads them (as make_round3_data --stage 4jobs writes its files there). Only *_train.jsonl: sft_setup.file_stats
    trains on those names, so a records or held-out file never becomes training rows by sitting in sft_render. A
    file of the same name already there that this step did not put there (no <name>.ours mark) is moved to
    sft_render/round4_backup/ first, once. -> [names copied] (a file already equal to its source is left as it is)."""
    src, sft = Path(src), Path(sft)
    done = []
    for f in sorted(src.glob("*_train.jsonl")) if src.is_dir() else []:
        dst = sft / f.name
        if dst.exists() and dst.stat().st_size == f.stat().st_size and dst.read_bytes() == f.read_bytes():
            continue
        bk = sft / R4_BACKUP / f.name
        if dst.exists() and not bk.exists() and not (sft / R4_BACKUP / (f.name + ".ours")).exists():
            bk.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(bk))
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(f, tmp)
        os.replace(tmp, dst)
        (sft / R4_BACKUP).mkdir(parents=True, exist_ok=True)
        write_text(sft / R4_BACKUP / (f.name + ".ours"), now_s())    # later copies replace it, never back it up
        done.append(f.name)
    return done


# --planlite-test (Run.planlite_test): did plan-lite answers cost round 4 its score? Two short 5one runs from the
# installed model (round 4's pack_ref), the round-4 data once with plan-lite on and once off, each scored once on the
# 289 set. Its own folder local_run/round3/planlite and stamp; report round3_results/planlite/report.json. Nothing is
# installed and round 4's stamp, data.json, report, packs and suites are only read.
PL = "planlite"
PL_ARMS = (("lite", True), ("full", False))
PL_STEPS, PL_CHUNKS = 500, 2
PL_SEED = 4500001                  # one data seed for both arms (train_pc --seed)
PL_MARGIN = 15                     # full-500 must beat lite-500 by at least this many of the 289 (and in fast mode)
PL_SCORE_MIN = 45                  # one 289 scoring on two T4s before it was measured here
# sft_render files the data step writes itself: plan-lite on writes every plan in them as ids; other
# files are base files (some rows kept in the old format, the originals in planfull_backup/) or other formats
PL_ROUND_FILES = ("wired_jobs_train.jsonl", "state_train.jsonl", "grammar_split_train.jsonl", "own_fix_train.jsonl",
                  "pairdrill_train.jsonl", "splitjobs_train.jsonl", "bookkeep_train.jsonl",
                  "val_wired_jobs.jsonl", "val_split_noseq.jsonl")     # held out: every 4jobs data step rewrites them
PL_SAMPLED_FILES = ("rft_train.jsonl", "jobrft_train.jsonl")     # a model's own answers: no data step rewrites them
PL_CHECK_ROWS = 400                # rows read per file by the format check
_PL_PLAN = re.compile(r"(?:^|\n)Plan:\n(.*?)\nFlow:\n(.*)", re.S)
_PL_LINE = re.compile(r"1\. [\w.\-]+(?:/[\w.\-]+)?(?: \w+)?(?:$|: .*| > 2\. .*)")


def plan_counts(path, rows=PL_CHECK_ROWS):
    """(assistant answers with a plan, of those plan-lite) in the first `rows` rows of a rendered file. Only answers
    plan-lite would rewrite count (sft_setup.plan_lite_answer: a Flow with steps), so a stop row's does not."""
    n = lite = 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= rows:
                break
            try:
                msgs = json.loads(line)["messages"]
            except (ValueError, KeyError, TypeError):
                continue
            for m in msgs:
                got = _PL_PLAN.search(str(m.get("content"))) if m.get("role") == "assistant" else None
                try:
                    steps = got and json.loads(got.group(2)).get("steps")
                except (ValueError, AttributeError):
                    continue
                if steps:
                    n += 1
                    lite += bool(_PL_LINE.fullmatch(got.group(1).strip()))
    return n, lite


def planlite_data_problems(sft, lite):
    """Why sft_render does not hold the data of the arm being trained (plan-lite on / off); [] when it does."""
    sft = Path(sft)
    out = []
    if bool((read_json(sft / "mix_4jobs.json") or {}).get("plan_lite")) != lite:
        out.append(f"mix_4jobs.json does not say plan_lite {lite}")
    base = read_json(sft / "planfull_backup" / "stamp.json") or {}
    seen = 0
    for f in sorted(sft.glob("*.jsonl")):     # synth_pattern.jsonl is a base file too
        if f.name in PL_SAMPLED_FILES:
            continue
        n, got = plan_counts(f)
        if not n:
            continue
        if not lite and got > 0.02 * n:
            out.append(f"{f.name}: {got} of {n} plans are still plan-lite")
        elif lite and f.name in PL_ROUND_FILES:
            seen += 1
            if got < 0.95 * n:
                out.append(f"{f.name}: only {got} of {n} plans are plan-lite")
        elif lite and f.name in base and got < 0.4 * n:
            out.append(f"{f.name}: only {got} of {n} plans are plan-lite (a base file)")
    if lite and not seen:
        out.append("no round file with a plan-lite plan")
    return out


def planlite_unrestorable(sft):
    """Base files in plan-lite now that plan-lite off could not bring back (no matching backup)."""
    sft = Path(sft)
    stamps = read_json(sft / "planfull_backup" / "stamp.json") or {}
    out = []
    for f in sorted(sft.glob("*.jsonl")):     # synth_pattern.jsonl is a base file too
        # jobs_train is written afresh from its shards by every 4jobs data step
        if f.name in PL_ROUND_FILES + PL_SAMPLED_FILES + ("jobs_train.jsonl",):
            continue
        n, got = plan_counts(f)
        if got <= 0.02 * n:
            continue
        h = hashlib.sha1(f.read_bytes()).hexdigest()[:16]
        if (stamps.get(f.name) or {}).get("out") != h or not (sft / "planfull_backup" / f.name).exists():
            out.append(f.name)
    return out


def mode_scores(answers):
    """{"s289", "n", "fast", "smart", "ultra"} of one 289 scoring's answers file (s289.json), by the mode each request
    ran in (each mode: [right, requests]); None without the file."""
    d = read_json(answers)
    if not isinstance(d, dict):
        return None
    rows = [v for v in d.values() if isinstance(v, dict)]
    out = {"s289": sum(bool(r.get("right")) for r in rows), "n": len(rows)}
    for m in ("fast", "smart", "ultra"):
        got = [r for r in rows if r.get("mode") == m]
        out[m] = [sum(bool(r.get("right")) for r in got), len(got)]
    return out


def planlite_verdict(lite, full):
    ahead = bool(lite and full and full["s289"] - lite["s289"] >= PL_MARGIN and full["fast"][0] > lite["fast"][0])
    return "full format better" if ahead else "plan format not shown to be the cause"


# --round4-rft (notes/ROUND4_FIX_PLAN.md 4c, 4d; Run.round4_rft): the job RFT on top of the 4one model --round4
# trained, then RPO only when the RFT model passed. Its folder local_run/round3/round4rft (its stamp names round 4's:
# a new 4one starts it over), its report round3_results/round4/rft_report.json. Nothing is installed: a pass is
# reported for the PC, as round 4's is without --round4-install.
R4RFT = "round4rft"
R4RFT_RECIPE = "5rft"
R4RFT_DATA_DIR = "train_data/round4rft"            # make_round4_data.py --chains -> records/jobrft_records.jsonl
R4RFT_WORK = "train_data/round4rft/rft"            # make_rft_data.py --chains --work (samples, report, pairs)
R4RFT_PROCESSES = 3000                             # the plan: about 3,000 train-tier composed requests
R4RFT_K, R4RFT_T = 8, 0.7
R4RFT_PAIRS = 5000                                 # RPO pairs at most (600 steps of 8 read about 4,800)
R4RFT_MINUTES = 300                                # sampling minutes in all (split over sessions; --round4-rft-minutes)
R4RFT_KEPT = "jobrft_train.jsonl"                  # the kept rows' file and its planned token share in recipe 5rft
R4RFT_KEPT_SHARE = 0.40                            # (sft_setup.refine5rft_shares); the report gives the share reached
RPO_BETA, RPO_NLL, RPO_STEPS = 0.1, 0.2, 600
# GPU-hour estimate per step (the report's "estimate"): a job prompt answered 8 times takes about JOB_PROMPT_S
# seconds on one T4 (the loop probe's 225 min for 500 whole composed prompts of ~2.7 jobs: ~27 s a prompt, a job
# about a third), training minutes per step from 5one's chunk (500 steps) time, a suite run SUITE_RUN_MIN minutes
# until measured (eval_pc scores on both GPUs)
JOB_PROMPT_S = 10.0
JOBS_PER_PROCESS = 2.7                             # make_round4_data.PROCESS_SIZES: 2 x .45 + 3 x .4 + 4 x .15
R4_CHUNK_STEPS = 500                               # recipe 5one's chunk (2500 steps in 5)
SUITE_RUN_MIN = 150


def argv_chains(n, out=R4RFT_DATA_DIR):
    return ["training/make_round4_data.py", "--out", out, "--chains", str(n)]


def argv_job_rft(pack, records, n, minutes, work=R4RFT_WORK, pairs=R4RFT_PAIRS, lite=False):
    """make_rft_data --chains on the 4one pack (round3_suite run: the pack is the model, as 3c samples 3b). lite: the
    4one data was plan-lite (round 4's report plan_lite), so a gold chosen answer is written in plan-lite too."""
    return [L + "round3_suite.py", "run", "--pack", pack, "--", L + "make_rft_data.py", "--chains", records, "--n",
            str(n), "--k", str(R4RFT_K), "--temperature", str(R4RFT_T), "--rule", "strict", "--minutes", ps(minutes),
            "--work", work, "--pairs", str(pairs)] + (["--plan-lite"] if lite else [])


def kept_share(state):
    """The kept rows' share of a 5rft run's planned tokens (train_pc state.json token_shares), or None."""
    v = ((state or {}).get("token_shares") or {}).get(R4RFT_KEPT) if isinstance(state, dict) else None
    return v if isinstance(v, (int, float)) else None


def rpo_extra():
    return ["--beta", str(RPO_BETA), "--nll", str(RPO_NLL), "--steps", str(RPO_STEPS)]


def rft_estimate(budget, processes, sample_minutes, suite_minutes=None, gpus=2):
    """GPU hours per step of --round4-rft on `gpus` T4s, from the timing constants (EST) and what timings.json
    measured. Sampling runs on one GPU (make_rft_data); it is capped at sample_minutes, so both the capped and the
    whole-request-list figures are given. -> {step: hours, ..., "total": hours, "notes": [...]}"""
    g = max(1, int(gpus))
    one = budget.measured(gpu_key("train_chunk:5one", g)) if g > 1 else budget.measured("train_chunk:5one")
    chunk = one if one is not None else budget.est1("train_chunk") / (GPU_SPEEDUP if g > 1 else 1.0)
    per_step = chunk / R4_CHUNK_STEPS
    suite = budget.measured(gpu_key("suite", g)) or suite_minutes or SUITE_RUN_MIN
    full_sample = processes * JOBS_PER_PROCESS * JOB_PROMPT_S / 60
    sample = min(full_sample, float(sample_minutes))
    dpo = budget.est1("dpo") + EST["pack"]
    h = {"chains_data_cpu": round(EST["data_chain"] / 60, 2), "sampling": round(sample / 60, 2),
         "sampling_whole_list": round(full_sample / 60, 2), "rft_train_1200_steps": round(per_step * 1200 / 60, 2),
         "rft_suite_2_seeds": round(2 * suite / 60, 2), "rpo_600_steps": round(dpo / 60, 2),
         "rpo_suite_2_seeds": round(2 * suite / 60, 2)}
    h["total_rft_only"] = round(h["chains_data_cpu"] + h["sampling"] + h["rft_train_1200_steps"] +
                                h["rft_suite_2_seeds"], 2)
    h["total_with_rpo"] = round(h["total_rft_only"] + h["rpo_600_steps"] + h["rpo_suite_2_seeds"], 2)
    h["notes"] = [f"{g} T4 GPU(s); sampling on one GPU at about {JOB_PROMPT_S:g} s per job prompt (k={R4RFT_K}), "
                  f"{JOBS_PER_PROCESS} jobs a process, capped at {sample_minutes} min",
                  f"training {per_step * 60:.1f} s a step ({'measured' if one is not None else 'EST'} 5one chunk of "
                  f"{R4_CHUNK_STEPS} steps)", f"a suite run {suite:g} min, the 4one reference reused from round 4",
                  "hours are session hours on the notebook clock (Kaggle counts the whole session)"]
    return h


def needs_no_compile(has_gpu, cap):
    """torch.compile (Triton) needs compute capability 7.5 here (train_pc's own check): a P100 (6.0) trains
    without it. The PC kit never needs it (Windows trains without torch.compile anyway)."""
    return bool(has_gpu and cap is not None and tuple(cap) < (7, 5))


def scoring_left(d):
    """Requests of the scoring runs in d that have no answer yet: eval_pc writes <name>.rows.json (the requests)
    beside <name>.json (the answers, by request id). None when d holds no such run. eval_pc and score_split exit 0
    when their --minutes run out, so this is how a capped run is told from a finished one."""
    d, n, seen = Path(d), 0, False
    for rf in sorted(d.glob("*.rows.json")) if d.is_dir() else []:
        rows = read_json(rf)
        if not isinstance(rows, list):
            continue
        seen = True
        got = read_json(rf.with_name(rf.name[:-len(".rows.json")] + ".json"))
        got = got if isinstance(got, dict) else {}
        n += sum(1 for r in rows if not isinstance(r, list) or not r or str(r[0]) not in got)
    return n if seen else None


def argv_rft(pack, r4, n, minutes):
    return [L + "round3_suite.py", "run", "--pack", pack, "--", L + "make_rft_data.py", "--prompts",
            f"{r4}/wired_jobs_records.jsonl", f"{r4}/state_records.jsonl", "--n", str(n), "--k", "8", "--rule",
            "strict", "--minutes", ps(minutes), "--pairs", "5000", "--state-processes",
            f"{r4}/state/state_processes.jsonl"]


def argv_rft_round(pack, r4, n, minutes, work, seed, exclude, easy, curriculum, carry):
    """An extra 3c round (stage 3c2): argv_rft into its own work folder, fresh prompts, the probe set and the easy
    prompts of the rounds before left out, the round's curriculum, at most 3 kept rows per sequence, the earlier
    rounds' kept rows carried."""
    a = argv_rft(pack, r4, n, minutes) + ["--work", work, "--seed", str(seed), "--exclude"] + list(exclude) + \
        ["--exclude-easy"] + list(easy)
    return a + (["--curriculum", curriculum] if curriculum else []) + ["--seq-cap", "3", "--carry"] + list(carry)


def argv_rft_probe(pack, probe, work, minutes=PROBE_MINUTES):
    return [L + "round3_suite.py", "run", "--pack", pack, "--", L + "make_rft_data.py", "--prompts", probe, "--n",
            str(PROBE_N), "--k", "8", "--rule", "strict", "--minutes", ps(minutes), "--work", work, "--probe"]


def argv_loop_stats(work, out):
    return [L + "rft_loop.py", "stats", "--work", work, "--out", out]


def argv_probe_set(r4, exclude, eval_dir, out):
    a = [L + "rft_loop.py", "probe-set", "--records", f"{r4}/wired_jobs_records.jsonl", f"{r4}/state_records.jsonl",
         "--exclude", exclude, "--n", str(PROBE_N), "--out", out]
    return a + (["--eval-dir", eval_dir] if eval_dir else [])


def argv_g0(out):
    return [L + "loop_probe.py", "--model", "installed", "--rows", "300", "--out", out]


def argv_ultra(pack, out, minutes, workers):
    return [L + "round3_suite.py", "score", "--pack", pack, "--out", out, "--minutes", ps(minutes), "--threads",
            str(max(2, workers)), "--only", "composed", "--eval-mode", "ultra"]


def argv_retry_probe(scores, out, ultra=None, ultra_ref=None):
    a = [L + "selfcheck_offline.py", "--scores"] + list(scores) + ["--out", out]
    return a + (["--ultra", ultra, "--ultra-ref", ultra_ref] if ultra and ultra_ref else [])


def argv_pairs(out, samples=None):
    return ["training/build_selfcheck_pairs.py", "--out", out] + (["--samples", samples] if samples else [])


def argv_selfcheck(pack, out, minutes, workers, eval_dir=None, off_from=None):
    a = [L + "round3_suite.py", "selfcheck", "--pack", pack, "--out", out, "--seeds", "2", "--minutes", ps(minutes),
         "--threads", str(max(2, workers))]
    return a + (["--eval-dir", eval_dir] if eval_dir else []) + (["--off-from", off_from] if off_from else [])


def argv_selfcheck_install(gate, pack):
    return [L + "round3_suite.py", "selfcheck-install", "--gate", gate, "--pack", pack]


def argv_answers(samples, out):
    return [L + "round3_suite.py", "answers", "--samples", samples, "--out", out]


def argv_audit_b(answers, catalog, out):
    return [L + "reward_audit.py", "--answers", answers, "--catalog", catalog, "--out", out]


def argv_dpo(model_root, pairs, work, restart):
    return [L + "dpo_pc.py", "--model", model_root, "--pairs", pairs, "--work", work] + \
        (["--restart"] if restart else [])


def argv_best(gates, out):
    return [L + "round3_suite.py", "best", "--gate"] + list(gates) + ["--out", out]


def argv_install(pack, step_on):
    return [L + "round3_suite.py", "install", "--pack", pack] + (["--step-on"] if step_on else [])


# ------------------------------------------------------------------------------------------- time budget
class Budget:
    """--hours: the session's end. need() stops before a step that does not fit; record() keeps measured minutes
    (timings.json, a running mean) so the next estimate of that step is the PC's or the notebook's own."""

    def __init__(self, hours, reserve, path, clock=time.time, gpus=1):
        self.clock = clock
        self.gpus = int(gpus)
        self.end = clock() + float(hours) * 3600 if hours else None
        self.reserve = float(reserve)
        self.path = Path(path)
        self.t = read_json(self.path) or {}

    @property
    def on(self):
        return self.end is not None

    def room(self):
        """Minutes left for work (the reserve kept back); a large number without a budget."""
        return 1e9 if self.end is None else (self.end - self.clock()) / 60 - self.reserve

    def measured(self, key):
        t = self.t.get(key)
        if isinstance(t, dict) and isinstance(t.get("minutes"), (int, float)):
            return float(t["minutes"])
        return None

    def est1(self, key, default=None):
        """The one-GPU estimate: measured on one GPU, else default, else EST."""
        m = self.measured(key)
        return m if m is not None else float(EST.get(key, 5) if default is None else default)

    def est(self, key, default=None, gpus=None):
        """Minutes a step is expected to take here. On several GPUs a step that uses them (parallel_step): its time
        measured on as many GPUs, else the one-GPU estimate / GPU_SPEEDUP. gpus: the GPUs the step will really use
        (default: the run's; 1 for training chunks after train_pc went back to one GPU)."""
        g = self.gpus if gpus is None else int(gpus)
        if g > 1 and parallel_step(key):
            m = self.measured(gpu_key(key, g))
            return m if m is not None else self.est1(key, default) / GPU_SPEEDUP
        return self.est1(key, default)

    def need(self, where, minutes):
        if self.end is not None and self.room() < minutes:
            raise BudgetStop(where)

    def record(self, key, minutes, gpus=None):
        """gpus: the GPUs the step ran on (default: the run's); a parallel step's time on several GPUs is kept apart
        (gpu_key, with "gpus")."""
        g = self.gpus if gpus is None else int(gpus)
        key = gpu_key(key, g)
        t = self.t.get(key) if isinstance(self.t.get(key), dict) else {}
        n = min(int(t.get("n") or 0), 4)
        m = float(t.get("minutes") or 0)
        self.t[key] = {"minutes": round((m * n + float(minutes)) / (n + 1), 2), "n": n + 1,
                       "last": round(float(minutes), 2), "time": now_s()}
        if key.endswith("gpus"):
            self.t[key]["gpus"] = g
        try:
            write_json(self.path, self.t)
        except OSError:
            pass


def train_gpus(gpus, run_dir, argv=()):
    """The GPUs train_pc's next chunk will use: the run's, except 1 when the run's state (run_dir/state.json) says it
    went back to one GPU (train_pc state "gpus_fallback": it stays on one GPU, in later sessions too). A --restart
    starts a fresh state (no fallback)."""
    if int(gpus) <= 1 or "--restart" in list(argv):
        return int(gpus)
    st = read_json(Path(run_dir) / "state.json")
    return 1 if isinstance(st, dict) and st.get("gpus_fallback") else int(gpus)


class Watch:
    """What the runner watches in a running step: output lines and a tick every few seconds. Either returns True
    when the step is at a safe point and must stop (the time budget)."""

    def on_line(self, line):
        return False

    def on_tick(self):
        return False


class TrainWatch(Watch):
    """train_pc: measured chunk times (kept under the GPUs the chunk trained on: its header ends with " on N GPUs"
    when several); a stop only in the pause between two saved chunks (OOA_CHUNK_PAUSE), when the next chunk, on the
    GPUs the last one used (one after train_pc went back to one GPU: it stays there), would not fit.
    world: the GPUs expected before the first chunk header (train(): the run's, 1 after a fallback)."""

    def __init__(self, budget, key, world=None):
        self.b, self.key = budget, key
        self.world = budget.gpus if world is None else int(world)

    def on_line(self, line):
        h = re.match(r"\s*== chunk \d+/\d+:", line)
        if h:
            w = re.search(r" on (\d+) GPUs\s*$", line)
            self.world = int(w.group(1)) if w else 1
        m = re.search(r"chunk \d+ saved \((\d+) min\)", line)
        if m:
            self.b.record(self.key, max(1.0, float(m.group(1))), gpus=self.world)
        if "cooling down" in line and "before the next chunk" in line:
            return self.b.on and self.b.room() < self.b.est(self.key, EST["train_chunk"], gpus=self.world) + EST["pack"]
        return False


class DpoWatch(Watch):
    """dpo_pc: a stop only right after its resume checkpoint was written (resume/state.json changed)."""

    def __init__(self, budget, work):
        self.b, self.f = budget, Path(work) / "resume" / "state.json"
        self.seen = self._mtime()

    def _mtime(self):
        try:
            return self.f.stat().st_mtime
        except OSError:
            return None

    def on_tick(self):
        m = self._mtime()
        fresh = m is not None and m != self.seen
        self.seen = m
        return fresh and self.b.on and self.b.room() < EST["dpo_resume"]


RUNNING = []                       # the step running now (real_exec), ended with the runner on a SIGTERM


def on_sigterm(signum=None, frame=None):
    """A SIGTERM (the notebook's hard time limit, or a stopped cell): the running step's process group is ended
    first (each step runs in its own session, so it would outlive the runner), then the run stops as for the time
    budget (the report is packed; running again continues)."""
    for pr in list(RUNNING):
        _end(pr)
    raise BudgetStop("the hard time limit (the run was stopped from outside)")


def real_exec(cmd, env, cwd, log_path, watch):
    """Run cmd with its output shown and appended to log_path. -> exit code, or KILLED when watch asked for a stop
    (the child's process group is ended; it was at a safe point)."""
    fo = open(log_path, "a", encoding="utf-8") if log_path else None
    kw = {"start_new_session": True} if os.name == "posix" else {}
    pr = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", **kw)
    stop = threading.Event()

    def reader():
        for line in pr.stdout:
            print(line, end="", flush=True)
            if fo:
                fo.write(line)
                fo.flush()
            if watch and watch.on_line(line):
                stop.set()

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    RUNNING.append(pr)
    try:
        while pr.poll() is None:
            if stop.wait(3) or (watch and watch.on_tick()):
                stop.set()
                _end(pr)
                return KILLED
        th.join(10)
        return pr.returncode
    finally:
        if pr in RUNNING:
            RUNNING.remove(pr)
        if fo:
            fo.close()


def descendants(pid):
    """Processes started below pid (Linux /proc; [] elsewhere). torch.distributed.run starts each GPU's process in a
    session of its own, so ending a step's process group alone could leave them running."""
    kids = {}
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text(encoding="utf-8", errors="replace")
            ppid = int(stat[stat.rindex(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d.name))
    out, todo = [], list(kids.get(pid, []))
    while todo:
        q = todo.pop(0)
        if q not in out:
            out.append(q)
            todo += kids.get(q, [])
    return out


def _end(pr):
    """End a step: SIGTERM to its process group (SIGKILL after 60 s), then SIGKILL to whatever of its process tree
    (taken first: ranks / scoring workers in sessions of their own) still runs."""
    import signal
    tree = descendants(pr.pid) if os.name == "posix" else []
    try:
        _end_group(pr, signal)
    finally:
        for q in tree:
            try:
                os.kill(q, signal.SIGKILL)
            except OSError:
                pass


def _end_group(pr, signal):
    try:
        if os.name == "posix":
            os.killpg(pr.pid, signal.SIGTERM)
        else:
            pr.terminate()
        pr.wait(60)
    except Exception:
        try:
            if os.name == "posix":
                os.killpg(pr.pid, signal.SIGKILL)
            else:
                pr.kill()
        except Exception:
            pass


# ------------------------------------------------------------------------------------------- environment
def gpu_info():
    """(has_gpu, name, capability) without importing torch at module level; nvidia-smi when torch is missing."""
    try:
        import torch
        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0), tuple(torch.cuda.get_device_capability(0))
        return False, "", None
    except ImportError:
        pass
    if shutil.which("nvidia-smi"):
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                           text=True)
        name = r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else ""
        return bool(name), name, None
    return False, "", None


GPU_CHECK = r"""
import json
out = {"count": 0, "ok": [], "bad": {}}
try:
    import torch
    out["count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for i in range(out["count"]):
        try:
            x = torch.arange(64, dtype=torch.float32, device="cuda:%d" % i)
            float((x @ x).item())
            out["ok"].append(i)
        except Exception as e:
            out["bad"][str(i)] = "%s: %s" % (type(e).__name__, (str(e).strip().splitlines() or [""])[0][:160])
except Exception as e:
    out["error"] = "%s: %s" % (type(e).__name__, str(e)[:160])
print("OOA_GPU_CHECK " + json.dumps(out), flush=True)
"""


def parse_gpu_check(text):
    """The GPU check's result ({"count", "ok": [working indices], "bad": {index: error}}) from its output, or None."""
    for line in reversed((text or "").splitlines()):
        if line.startswith(GPU_CHECK_MARK):
            try:
                r = json.loads(line[len(GPU_CHECK_MARK):])
            except ValueError:
                return None
            return r if isinstance(r, dict) and isinstance(r.get("ok"), list) else None
    return None


def check_gpus(py=None, timeout=180):
    """The CUDA GPUs here and which of them run a small computation. One GPU or none (torch here, in this process,
    where gpu_info already imported it): no child process. Several: each is tried in a child process (this one keeps
    no CUDA memory on them). -> the result dict, or None when the check could not run."""
    try:
        import torch
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n < 2:
            return {"count": n, "ok": list(range(n)), "bad": {}}
    except Exception:                                  # noqa: BLE001  (the child process tells)
        pass
    try:
        r = subprocess.run([py or sys.executable, "-c", GPU_CHECK], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_gpu_check(r.stdout)


def gpus_arg(v):
    v = str(v).strip().lower()
    if v == "auto":
        return v
    try:
        n = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"auto or a number of GPUs, not {v!r}")
    if n < 1:
        raise argparse.ArgumentTypeError(f"at least 1, not {n}")
    return n


def plan_gpus(flag, has_gpu, check, windows=(os.name == "nt")):
    """--gpus -> (GPUs the run's steps use, why only one). auto: every GPU that works, at most AUTO_GPUS; N: at most
    N of them. One when asked for one, without a GPU, on Windows (training needs NCCL), or when the check finds fewer
    than 2 working GPUs (or cannot run)."""
    want = AUTO_GPUS if flag in (None, "auto") else int(flag)
    if want <= 1:
        return 1, "--gpus 1"
    if not has_gpu:
        return 1, "no GPU"
    if windows:
        return 1, "Windows: one GPU"
    r = check()
    if not r:
        return 1, "the GPU check could not run"
    ok = [i for i in r.get("ok") or [] if isinstance(i, int)]
    if len(ok) < 2:
        bad = "; ".join(f"GPU {k}: {v}" for k, v in sorted((r.get("bad") or {}).items()))
        why = f"{int(r.get('count') or 0)} GPU(s) here, {len(ok)} working" + (f" ({bad})" if bad else "")
        return 1, why + (f"; {r['error']}" if r.get("error") else "")
    if ok != list(range(len(ok))):          # the steps use the first GPUs (CUDA order): a gap means a broken one first
        return 1, f"GPU(s) {sorted(set(range(int(r.get('count') or 0))) - set(ok))} do not work: one GPU"
    return min(want, len(ok)), ""


def pick_dtype(flag, has_gpu, cap):
    """--dtype: the value given; auto: float32 on a GPU without bfloat16 (compute capability below 8.0), else the
    tools' own choice (None)."""
    if flag and flag != "auto":
        return flag
    if has_gpu and cap is not None and tuple(cap) < (8, 0):
        return "float32"
    return None


def missing_modules(rpa, find=importlib.util.find_spec):
    """Python modules the run needs that this Python lacks: NEEDED_MODULES and the third-party modules the v7
    nanochat files import at their top level."""
    import ast
    need = set(NEEDED_MODULES)
    nano = Path(rpa) / "nanochat" / "nanochat"
    std = set(getattr(sys, "stdlib_module_names", ()))
    for f in ("gpt.py", "tokenizer.py", "common.py", "engine.py", "checkpoint_manager.py"):
        p = nano / f
        if not p.exists():
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level else []
            for n in names:
                top = n.split(".")[0]
                if top not in std and top != "nanochat" and not (nano / f"{top}.py").exists():
                    need.add(top)
    out = []
    for m in sorted(need):
        try:
            if find(m) is None:
                out.append(m)
        except (ImportError, ValueError):
            out.append(m)
    return out


def free_bytes(p):
    return shutil.disk_usage(p).free


def busy_processes():
    """Other python processes running a round-3 tool (Linux /proc); the PC kit's one-job-at-a-time check."""
    pat = re.compile(r"(?:%s)\.py" % "|".join(re.escape(b) for b in BUSY))
    me, out = os.getpid(), []
    proc = Path("/proc")
    if not proc.is_dir():
        return out
    for d in proc.iterdir():
        if not d.name.isdigit() or int(d.name) == me:
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "python" in cmd and pat.search(cmd):
            out.append(f"{d.name}: {cmd[:160]}")
    return out


# --------------------------------------------------------------------------------------------- the runner
class Run:
    """RUN_ROUND3.ps1's stage logic. exec_fn(cmd, env, cwd, log_path, watch) runs one python step (tests stub it)."""

    def __init__(self, a, exec_fn=real_exec, clock=time.time, gpu=None, here=None, gpu_check=None):
        self.a = a
        self.exec_fn = exec_fn
        self.root = Path(a.root).resolve()
        self.rpa = self.root / "rpa model"
        self.out = Path(a.out).resolve() if a.out else self.root.parent / "round3_results"
        self.backup = Path(a.backup).resolve() if a.backup else self.root.parent / "d8_backup_before_round3"
        self.here = Path(here).resolve() if here else (Path(a.kit).resolve() if a.kit else
                                                       Path(__file__).resolve().parents[3])
        self.d8 = self.rpa / "nanochat_base" / "chatsft_checkpoints" / "d8"
        self.sft = self.rpa / "train_data" / "sft_render"
        self.r3 = self.rpa / "local_run" / "round3"
        self.eval_dir = self.rpa / "train_data" / "round3" / "4jobs" / "records" / "eval"
        self.tok = self.rpa / "nanochat_base" / "tokenizer"
        self.run3 = self.rpa / "local_run" / "refine3jobs"
        self.state = self.run3 / "state.json"
        self.py = a.python or sys.executable
        self.budget = Budget(a.hours, a.reserve_minutes, self.r3 / "timings.json", clock)
        self.gpu = gpu
        self.gpu_check = gpu_check or (lambda: check_gpus(self.py))
        self.gpus = 1
        self.has_gpu = False
        self.env = {}
        if a.my_requests:
            self.mine = Path(a.my_requests)
        else:
            self.mine = next((p for p in (self.here / "my_requests.jsonl", self.root.parent / "my_requests.jsonl")
                              if p.exists()), None)
        self.mark = "done_noinstall.txt" if a.no_install else "done.txt"
        self.no_compile = False

    # ---- paths
    def rel(self, p):
        """A path for an argv or a stamp: relative to "rpa model" with "/" when it is inside it (every tool runs
        there; the PC kit reads such a stamp from its own "rpa model" too), else absolute."""
        p = Path(p)
        if not p.is_absolute():
            return p.as_posix()
        try:
            return p.resolve().relative_to(self.rpa.resolve()).as_posix()
        except ValueError:
            return str(p)

    def at(self, p):
        """A stamp's or a tool's path as a Path here (relative: inside "rpa model"; another machine's: mapped)."""
        return local_path(self.rpa, p)

    # ---- stamps (local_run/round3/<stage>/stage_done.json {id, after})
    def stage_dir(self, s):
        return self.r3 / s

    def stamp_file(self, s):
        return self.stage_dir(s) / "stage_done.json"

    def prev_id(self, s):
        i = STAGES.index(s)
        if i <= 0:
            return "start"
        p = read_json(self.stamp_file(STAMP_AFTER.get(s, STAGES[i - 1])))
        return ps(p.get("id")) if p else ""

    def stage_done(self, s):
        st = read_json(self.stamp_file(s))
        prev = self.prev_id(s)
        if st and prev and ps(st.get("after")) == prev:
            return st
        return None

    def enter_stage(self, s):
        d = self.stage_dir(s)
        e = read_json(d / "entered.json")
        prev = self.prev_id(s)
        if not e or ps(e.get("after")) != prev:
            shutil.rmtree(d, ignore_errors=True)
            write_json(d / "entered.json", {"after": prev, "time": now_s()})

    def mark_done(self, s, info):
        h = {"id": str(uuid.uuid4()), "after": self.prev_id(s), "stage": s, "time": now_s()}
        h.update(info)
        write_json(self.stamp_file(s), h)
        rm = self.out / f"redo_{s}.txt"
        if rm.exists() and read_text(rm) == "pending":
            write_text(rm, h["id"])
        log(f"stage {s} done: {info.get('lever') or 'ok'}")
        return read_json(self.stamp_file(s))

    def stage_wanted(self, s):
        if not self.a.until:
            return True
        return STAGES.index(s) <= STAGES.index(self.a.until)

    # ---- running steps
    def call_env(self, extra=None):
        e = {k: v for k, v in os.environ.items() if k not in CLEAN_ENV}     # as the ps1's Remove-Item Env:
        e.update(self.env)
        for k, v in (extra or {}).items():
            if v is None:
                e.pop(k, None)
            else:
                e[k] = v
        return e

    def py_run(self, log_name, argv, env=None, watch=None, key=None):
        """$Py argv in "rpa model" (Run-Py: output appended to round3_results/log_name; log_name None: shown only).
        key: the measured minutes are kept under it (finished steps only)."""
        t0 = self.budget.clock()
        lp = self.out / log_name if log_name else None
        rc = self.exec_fn([self.py] + list(argv), self.call_env(env), self.rpa, lp, watch)
        if key and rc == 0:
            self.budget.record(key, (self.budget.clock() - t0) / 60)
        return rc

    def need(self, where, key, default=None):
        self.budget.need(where, self.budget.est(key, default))

    def cool(self, s):
        if self.a.cool and self.has_gpu:
            log(f"cooling down {s} s ...")
            time.sleep(s)

    def step(self, msg):
        log(f"\n=== {msg} ===")

    def save_eval(self, name):
        copy_files(self.rpa / "local_run" / "eval", self.out / name, patterns=("*.json",))

    def pack_id(self, pack):
        i = read_json(self.at(pack) / "pack.json")
        return f"{ps(i.get('model_id'))}|{ps(i.get('time'))}" if i else ""

    def capped(self, full, parts=1, least=None):
        """--minutes for a step that continues later: the full value, or what the budget leaves (per part).
        -> (minutes, capped). Stops for the budget when not even `least` minutes are left."""
        if not self.budget.on:
            return full, False
        room = self.budget.room() / max(1, parts)
        least = EST["suite_min"] if least is None else least
        if room < least:
            return None, True
        if room >= full:
            return full, False
        return int(room), True

    def suite(self, s, pack, d, only=(), seed=0, selfcheck=None):
        """The eval suite of one pack (Suite in the ps1). selfcheck: round3_suite --selfcheck on / off (None: the
        pack's own setting, as before). -> its numbers.json (relative path)."""
        d = self.at(d)
        nums, tie = d / "numbers.json", d / "numbers_pack.json"
        pid = self.pack_id(pack)
        sets = ",".join(only) + (f"|seed {seed}" if seed else "") + (f"|selfcheck {selfcheck}" if selfcheck else "")
        t = read_json(tie)
        if nums.exists() and t and pid and ps(t.get("id")) == pid and ps(t.get("sets")) == sets:
            return self.rel(nums)
        if nums.exists():
            log(f"the {s} scores belong to another model: scoring again")
        k = len(only) if only else SUITE_CAPPED_SETS
        minutes, capped = self.capped(self.a.suite_minutes, parts=k, least=EST["suite_min"] / k)
        if minutes is None:
            raise BudgetStop(f"{s}/suite")
        self.cool(60)
        argv = argv_suite(self.rel(pack), self.rel(d), minutes, self.a.workers,
                          self.rel(self.eval_dir) if self.eval_dir.exists() else None,
                          str(self.mine) if self.mine else None, only, seed, selfcheck)
        rc = self.py_run(f"suite_{s}.txt", argv, key=None if capped else "suite")
        if rc == 4 and capped:
            raise BudgetStop(f"{s}/suite")
        if rc == 4:
            raise Stop(f"the {s} scoring did not finish (time limit). Run this script again to continue it.")
        if rc != 0 or not nums.exists():
            raise Stop(f"the {s} scoring stopped (exit {rc}). Run this script again to continue it.")
        write_json(tie, {"id": pid, "pack": self.rel(pack), "sets": sets, "time": now_s()})
        return self.rel(nums)

    def seed2(self, s, pack, d, why=None, selfcheck=None):
        why = why or ("the second seed before its gate decides (paired mode)" if gate_paired() else
                      "the model passed its gate")
        self.step(f"{s}: {why}; scoring it again with other seeds (the gate is read on the mean of both runs)")
        return self.suite(f"{s}_seed2", pack, d, SEED2_SETS, SEED2_OFFSET, selfcheck)

    def make_pack(self, model, pack, sft_from="", tok=""):
        self.need("pack", "pack")
        rc = self.py_run(None, argv_pack(self.rel(model), self.rel(pack), self.rel(self.sft),
                                         self.rel(sft_from) if sft_from else "", self.rel(tok) if tok else ""))
        if rc != 0:
            raise Stop(f"could not make the pack {pack} (see above)")

    def train(self, where, log_name, argv, run_dir, recipe, chunks=None, key=None, share=1.0):
        """One train_pc run (its check came before). Under a budget it starts only when a chunk fits, and stops
        in the pause after a saved chunk when the next one would not fit. -> exit code."""
        world = train_gpus(self.budget.gpus, run_dir, argv)
        est = self.budget.est(f"train_chunk:{recipe}", self.budget.est1("train_chunk"), gpus=world)
        if key is None:
            key = f"train_chunk:{recipe}"
        elif self.budget.measured(gpu_key(key, world)) is None:      # a shorter chunk than the recipe's own
            est *= share
        else:
            est = self.budget.est(key, gpus=world)
        self.budget.need(where, est + EST["pack"])
        env = {}
        if self.budget.on and not float(self.env.get("OOA_CHUNK_PAUSE") or 0):
            env["OOA_CHUNK_PAUSE"] = "15"              # the pause between chunks is the safe point to stop
        rc = self.py_run(log_name, argv, env=env, watch=TrainWatch(self.budget, key, world))
        if rc == KILLED:
            raise BudgetStop(where)
        return rc

    def train_stage(self, s, name, recipe, start_root, extra=(), tag="", key=None, share=1.0):
        d = self.stage_dir(s) / name
        done = read_json(d / "trained.json")
        if done:
            if done.get("pack"):                       # written by the PC kit: its own absolute path
                done["pack"] = self.rel(self.at(done["pack"]))
            return done
        d.mkdir(parents=True, exist_ok=True)
        run_dir = self.rpa / "local_run" / (f"refine{recipe}" + (f"-{tag}" if tag else ""))
        extra = list(extra) + (["--run-tag", tag] if tag else [])
        a = argv_train_stage(recipe, start_root, extra, allow_cpu=not self.has_gpu, no_compile=self.no_compile)
        self.need(f"{s}/{name} check", "check")
        if self.py_run(None, a + ["--check"]) != 0:
            raise Stop(f"the {s} check did not end with READY (see the lines marked ! above)")
        started = d / "started.json"
        run_st = read_json(run_dir / "state.json")
        began = ps(run_st.get("started")) if run_st and run_st.get("started") else ""
        s0 = read_json(started)
        if not s0:
            write_json(started, {"time": now_s(), "old_run": began})
            s0 = read_json(started)
        if not run_st or began == ps(s0.get("old_run")):
            a = a + ["--restart"]
        self.cool(120)
        rc = self.train(f"{s}/{name} (recipe {recipe})", f"train_{s}_{name}.txt", a, run_dir, recipe, key=key,
                        share=share)
        for f in ("state.json", "train.log"):
            if (run_dir / f).exists():
                self.out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(run_dir / f, self.out / f"{s}_{name}_{f}")
        if rc == 3:
            log(f"No chunk beat the start model on validation: {s} {name} has no result.")
            write_json(d / "trained.json", {"no_result": True})
            return read_json(d / "trained.json")
        if rc != 0:
            raise Stop(f"{s} training stopped (exit {rc}). Run this script again to continue.")
        st = read_json(run_dir / "state.json")
        if not st or not st.get("result"):
            raise Stop(f"{s} training ended without a result in {run_dir}/state.json")
        self.make_pack(self.at(st["result"]), d / "pack")
        write_json(d / "trained.json", {"no_result": False, "pack": self.rel(d / "pack"), "model": st["result"]})
        return read_json(d / "trained.json")

    def paired_args(self, new_numbers, ref_numbers):
        """Paired mode: the per-request answer files beside the judged and reference numbers (those that exist)."""
        na = [f for f in answers_beside(new_numbers) if self.at(f).exists()]
        ra = [f for f in answers_beside(ref_numbers) if self.at(f).exists()]
        return (["--new-answers"] + na + ["--ref-answers"] + ra) if na and ra else []

    def gate(self, stage, out, args, soft=False):
        self.need(f"{stage} gate", "gate")
        self.py_run("gates.txt", argv_gate(stage, self.rel(out), args))
        g = read_json(out)
        if not soft and (not g or g.get("lever") == "incomplete"):
            raise Stop(f"the {stage} gate could not be read (numbers missing, see above)")
        return g or {"lever": "incomplete"}

    def pack_results(self):
        self.step("packing the report")
        o = self.out
        o.mkdir(parents=True, exist_ok=True)
        hist = self.rpa / "nanochat_base" / "topup_history.jsonl"
        if hist.exists():
            shutil.copy2(hist, o / "install_history.jsonl")
        w = self.rpa / "train_data" / "round3"
        for f in ("manifest.json", "records_opts.json", "render_stamp.json", "jobs_data.log", "4jobs/manifest.json"):
            if (w / f).exists():
                shutil.copy2(w / f, o / ("round3_" + f.replace("/", "_")))
        for src, name in ((self.rpa / "train_data" / "rft" / "report.json", "rft_report.json"),
                          (self.rpa / "sft" / "render_report.json", "installed_render_report.json")):
            if src.exists():
                shutil.copy2(src, o / name)
        copy_files(self.r3, o / "stages", patterns=("*.json", "*.jsonl", "*.txt"), recurse=True,
                   skip_dirs=("nanochat_base", "sft", "out", "resume"), skip_files=("answers.jsonl", "*.rows.json"))
        z = o.parent / f"{o.name}.zip"
        tmp = z.with_name(z.name + ".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(o.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(o).as_posix())
        os.replace(tmp, z)
        log(f"Send this small file back:  {z}")

    # ---- setup: checks, GPU, backup, kit, environment
    def setup(self):
        a, rpa, kit = self.a, self.rpa, self.here / "rpa model"
        self.step("3a 1/7 checking the folder")
        need = {"the v7 folder": rpa, "the installed model": self.d8,
                "the tokenizer": self.tok / "tokenizer.pkl",
                "nanochat": rpa / "nanochat" / "nanochat" / "gpt.py",
                "the flow rules": rpa / "platform" / "contracts" / "flow-schema" / "flow.v1.json",
                "the catalog": self.sft / "catalog.jsonl", "the examples file": self.sft / "examples.jsonl",
                "the render settings": self.sft / "render_report.json",
                "the 2c2 data (launch kit)": rpa / "train_data" / "dataflow_big" / "train_records.jsonl"}
        for what, rel in (("the kit", "training/local/make_round3_data.py"),
                          ("the kit's jobs generator", "training/make_jobs_data.py"),
                          ("the kit's request splitter", "serving/request_split.py"),
                          ("the kit's split test", "training/local/score_split.py"),
                          ("the kit's eval suite", "training/local/round3_suite.py"),
                          ("the kit's gates", "training/local/round3_gate.py"),
                          ("the kit's reward audit", "training/local/reward_audit.py"),
                          ("the kit's reward", "training/reward_v4.py"),
                          ("the kit's wired jobs", "training/wire_flows.py"),
                          ("the kit's state rows", "training/make_state_rows.py"),
                          ("the kit's DPO", "training/local/dpo_pc.py")):
            need[what] = kit / rel
        gone = [f"  {k}: {v}" for k, v in need.items() if not Path(v).exists()]
        if gone:
            raise Stop("not found:\n" + "\n".join(gone) + '\nIf the v7 folder is somewhere else, run again with '
                       '--root "<folder that holds rpa model>" (and --kit "<folder that holds the kit\'s rpa model>")')
        if installed_step(self.d8) is None:
            raise Stop(f"no model_*.pt in {self.d8}")
        has, name, cap = self.gpu if self.gpu is not None else gpu_info()
        self.has_gpu = bool(has)
        if not self.has_gpu and not a.allow_cpu:
            raise Stop("no GPU found. On Kaggle: Settings > Accelerator > GPU (P100 or T4 x2); on Colab: Runtime > "
                       "Change runtime type > T4 GPU. Without a GPU: run again with --allow-cpu (training then "
                       "takes about 1-3 days on the CPU).")
        dtype = pick_dtype(a.dtype, self.has_gpu, cap)
        self.no_compile = needs_no_compile(self.has_gpu, cap)
        if self.no_compile:
            log(f"torch.compile: off (GPU capability {cap[0]}.{cap[1]} is below 7.5; train_pc --no-compile)")
        log(f"GPU: {name} (capability {cap})" if self.has_gpu else
            f"CPU only ({os.cpu_count()} CPU threads): data about 1-2 h, training about 1-3 DAYS, scoring 6-10 h.")
        log(f"precision: {dtype or 'the tools choose (bfloat16 on this GPU, float32 on a CPU)'}")
        self.gpus, why = plan_gpus(getattr(a, "gpus", "auto"), self.has_gpu, self.gpu_check)
        self.budget.gpus = self.gpus
        if self.gpus > 1:
            log(f"GPUs: {self.gpus} (training and scoring use {'both' if self.gpus == 2 else 'all of them'}; "
                f"OOA_GPUS={self.gpus}; estimates of not yet measured steps on them: one-GPU time / {GPU_SPEEDUP})")
        elif self.has_gpu:
            log(f"GPUs: 1 ({why})")
        log(f"folder: {rpa}")
        log(f"your own requests (my_requests.jsonl, scored only, never trained on): {self.mine or 'none'}")
        if self.budget.on:
            log(f"time budget: {a.hours} h ({a.reserve_minutes:.0f} min kept back); measured step times: "
                f"{self.budget.path}")
        busy = busy_processes()
        if busy:
            raise Stop("training, scoring or a data step is still running (one job at a time):\n  " +
                       "\n  ".join(busy))
        free = free_bytes(rpa)
        if not a.skip_train and free < 8 * 1024 ** 3 and not (self.r3 / "probe").exists():
            raise Stop(f"only {free / 1024 ** 3:.1f} GB free there: the round-3 data, training runs and checkpoints "
                       "need about 8 GB (or add --skip-train)")
        self.out.mkdir(parents=True, exist_ok=True)
        with open(self.out / "system_info.txt", "a", encoding="utf-8") as f:
            f.write(f"== {now_s()} (round3_run.py, {sys.platform})\n")
            f.write(f"GPU: {name} capability {cap}\n" if self.has_gpu else f"no GPU: CPU only ({os.cpu_count()})\n")
            f.write(f"dtype: {dtype or 'auto'}; hours: {a.hours}\n")
            if self.gpus > 1:
                f.write(f"GPUs: {self.gpus}\n")
        self.env = {"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "OOA_REFINE": "1", "OOA_HINTS": "1",
                    "OOA_GRAPH": "1", "OOA_EVAL_MODE": "auto", "OOA_STEADY": "1",
                    "OOA_CHUNK_PAUSE": "120" if (a.cool and self.has_gpu) else "0"}
        if self.gpus > 1:
            self.env["OOA_GPUS"] = str(self.gpus)      # train_pc --gpus auto and eval_pc.run_scoring read it
        if dtype:
            self.env["OOA_DTYPE"] = dtype
            self.env["NANOCHAT_DTYPE"] = dtype

    def restore_3a_state(self):
        """A notebook given round3_results but not local_run/refine3jobs: the 3a run's state.json from the packed
        copy (round3_results/round3_state.json), with the marks eval_pc set on the PC (finished / installed) taken
        from the install history when it installed that very run. Only when state.json is missing."""
        src = self.out / "round3_state.json"
        if self.state.exists() or not src.exists():
            return False
        st = read_json(src)
        if not st:
            return False
        for h in (self.out / "install_history.jsonl", self.rpa / "nanochat_base" / "topup_history.jsonl"):
            if not h.exists() or st.get("finished"):
                continue
            for line in h.read_text(encoding="utf-8").splitlines()[::-1]:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("new") and rec.get("new") == st.get("result") and rec.get("installed") and \
                        re.search(r"model_0*%s\.pt$" % st.get("install_step"), str(rec["installed"]).replace("\\", "/")):
                    st["finished"], st["installed"] = rec.get("time"), rec["installed"]
                    break
        write_json(self.state, st)
        log(f"3a's training run state restored from {src}" + (" (finished, installed)" if st.get("installed") else ""))
        return True

    def backup_and_kit(self):
        self.restore_3a_state()
        st0 = read_json(self.state) or {}
        cur = installed_step(self.d8)
        self.after3a = bool(st0.get("installed") and st0.get("start_step") is not None and
                            ps(cur) != ps(st0.get("start_step")))
        self.own3a = bool(st0.get("finished") and st0.get("installed") and st0.get("install_step") is not None and
                          ps(cur) == ps(st0.get("install_step")))
        self.st0 = st0
        done = self.backup / "backup_done.txt"
        if not done.exists() and self.after3a:
            log(f"the installed model (step {cur}) is 3a's 3jobs model: no backup of it as the model before round 3 "
                f"(that one, step {st0.get('start_step')}, is kept in nanochat_base/old_model_<time>)")
        elif not done.exists():
            self.need("3a/backup", "backup")
            mirror(self.d8, self.backup, skip=())
            sft_now = self.rpa / "sft"
            if sft_now.exists():
                for f in ("catalog.jsonl", "examples.jsonl", "render_report.json"):
                    if (sft_now / f).exists():
                        (self.backup / "sft").mkdir(parents=True, exist_ok=True)
                        shutil.copy2(sft_now / f, self.backup / "sft" / f)
            write_text(done, "ok")
        log(f"backup of the installed model: {self.backup}")
        log(f"installed model now: step {cur} (3a starts from the model installed when its training begins)")
        self.step("3a 2/7 adding the kit's files")
        kit = self.here / "rpa model"
        if kit.resolve() == self.rpa.resolve():
            log("the kit is this folder's own code: nothing to copy")
        else:
            log(f"{mirror(kit, self.rpa)} file(s) copied from {kit}")

    def old_kit_stamps(self):
        """A run whose 3d (or final) was stamped by the kit before 3c2 (or selfcheck) existed: its stamp names 3c's
        (3d's) id. The new stage is stamped skipped in between and the later stamp re-chained to it, so the finished
        DPO / final is not done again (the ps1 does the same)."""
        for new, before, later in (("3c2", "3c", "3d"), ("selfcheck", "3d", "final")):
            b, n, lt = (read_json(self.stamp_file(x)) for x in (before, new, later))
            if not (b and lt and not n and b.get("id") and ps(lt.get("after")) == ps(b.get("id"))):
                continue
            h = {"id": str(uuid.uuid4()), "after": ps(b.get("id")), "stage": new, "time": now_s(), "lever": "skipped",
                 "why": f"{later} was done by the kit before this stage existed"}
            if new == "3c2":
                h["best_it"] = 1
            write_json(self.stamp_file(new), h)
            lt["after"] = h["id"]
            write_json(self.stamp_file(later), lt)
            log(f"stage {new}: stamped skipped ({h['why']})")

    def redo(self):
        r = self.a.redo
        if not r:
            return
        rm = self.out / f"redo_{r}.txt"
        m = read_text(rm)
        cur = read_json(self.stamp_file(r))
        if m == "pending":
            log(f"--redo {r}: continuing the redo that started earlier")
        elif cur and m == ps(cur.get("id")):
            log(f"--redo {r}: already redone ({cur.get('time')}); to redo it once more delete {rm}")
        else:
            log(f"--redo {r}: stage {r} and the stages after it run again")
            if r == "3a":
                if self.own3a:
                    log(f"3a's 3jobs model is installed (step {installed_step(self.d8)}): its scores against the "
                        "model before round 3 (eval_round3) are kept; the split test and the oracle diagnostic run "
                        "again")
                else:
                    for m2 in ("done.txt", "done_noinstall.txt"):
                        (self.out / "eval_round3" / m2).unlink(missing_ok=True)
                for d in ("eval_split_round3", "eval_split_oracle"):
                    shutil.rmtree(self.rpa / "local_run" / d, ignore_errors=True)
                for f in ("split_test", "oracle_split"):     # their copies would count the test as done
                    (self.out / f / "summary.json").unlink(missing_ok=True)
            shutil.rmtree(self.stage_dir(r), ignore_errors=True)
            write_text(rm, "pending")

    # ---- 3a: the 3jobs control
    def stage_3a(self):
        a = self.a
        st = read_json(self.state)
        no_result = False
        restart_mark = self.out / "round3_restarted.txt"
        restarted = bool(st and st.get("finished") and st.get("started") and restart_mark.exists() and
                         read_text(restart_mark) == ps(st.get("started")))
        if a.restart and not restarted and self.own3a:
            raise Stop(f"--restart: 3a's 3jobs model is installed (step {installed_step(self.d8)}); a new 3jobs run "
                       f"would start from it, not from the model before round 3 (step {self.st0.get('start_step')}),"
                       " and its scores would replace that model's. Run without --restart (the probe already "
                       "chooses between the 3jobs model and the model before round 3).")
        if a.restart and not restarted and self.stamp_file("3a").exists():
            self.stamp_file("3a").unlink()
        done3a = self.stage_done("3a")
        ok3a = True
        split_sum = self.rpa / "local_run" / "eval_split_round3" / "summary.json"
        split_sum_out = self.out / "split_test" / "summary.json"
        legacy = False
        if not done3a and not a.skip_train and not a.restart and st and st.get("finished") and \
                (st.get("result") or st.get("no_result")):
            scored = (self.out / "eval_round3" / "done.txt").exists() or \
                (self.out / "eval_round3" / "done_noinstall.txt").exists() or bool(st.get("no_result"))
            sp = read_json(split_sum) or read_json(split_sum_out)
            split_ok = a.skip_split_test or bool(sp and ps(sp.get("step")) == ps(installed_step(self.d8)))
            if scored and split_ok:
                legacy = True
                no_result = bool(st.get("no_result"))
                log(f"\n3a was run by an earlier kit: the 3jobs run finished ({st.get('finished')}), was scored and "
                    f"the split test is done (installed model step {installed_step(self.d8)}): not trained or scored "
                    "again")
        if done3a and not a.skip_train:
            log(f"\n3a already done ({done3a.get('time')}): the 3jobs run, its scores, the split test and the oracle "
                "diagnostic")
        else:
            if legacy:
                log("3a 3/7-5/7: the data, the 3jobs training and its double scoring are the earlier kit's (kept as "
                    "they are)")
            elif not a.skip_train:
                if st and not a.restart:
                    log("3a 3/7 data: the training run already started: its data is kept as it is")
                else:
                    self.cool(60)
                    self.step("3a 3/7 making the round-3 data: job rows and split rows (about 1-2 hours of CPU work)")
                    self.need("3a/data", "data3a")
                    if self.py_run("data_round3.txt", argv_data3a(a.workers), key="data3a") != 0:
                        raise Stop("the data step stopped (see above). Run this script again to continue it.")
                man = self.rpa / "train_data" / "round3" / "manifest.json"
                if man.exists():
                    shutil.copy2(man, self.out / "round3_manifest.json")
                self.cool(120)
                targs = argv_train3a(not self.has_gpu, self.no_compile)
                self.step("3a 4/7 checking the training plan")
                self.need("3a/check", "check")
                if self.py_run(None, targs + ["--check"]) != 0:
                    raise Stop("the check did not end with READY (see the lines marked ! above)")
                train3 = not (st and st.get("finished") and (not a.restart or restarted))
                if not train3:
                    if st.get("no_result"):
                        no_result = True
                    log(f"the round-3 run --restart made already finished ({st.get('finished')}); to train another "
                        f"one delete {restart_mark}" if a.restart else
                        f"the round-3 run already finished ({st.get('finished')}); to train a new one add --restart")
                else:
                    cur = installed_step(self.d8)
                    stale = bool(st and not st.get("finished") and st.get("start_step") is not None and
                                 int(st["start_step"]) != cur)
                    if stale:
                        log(f"the round-3 run in progress started from step {st['start_step']}; the installed model "
                            f"is step {cur}: starting it again from it")
                    if stale or (a.restart and st and st.get("finished")):
                        targs = targs + ["--restart"]
                        for m in ("done.txt", "done_noinstall.txt"):
                            (self.out / "eval_round3" / m).unlink(missing_ok=True)
                    self.step(f"3a 4/7 training recipe 3jobs from step {cur} (2,000 steps in 4 chunks)")
                    rc = self.train("3a/train (recipe 3jobs)", "train_round3.txt", targs, self.run3, "3jobs")
                    for f in ("state.json", "train.log"):
                        if (self.run3 / f).exists():
                            shutil.copy2(self.run3 / f, self.out / f"round3_{f}")
                    if rc == 3:
                        log("\nNo chunk beat the start model on validation: nothing to score.")
                        no_result = True
                    elif rc != 0:
                        raise Stop(f"training stopped (exit {rc}). Run this script again to continue.")
                    if a.restart and self.state.exists():
                        began = (read_json(self.state) or {}).get("started")
                        if began:
                            write_text(restart_mark, ps(began))
                if not no_result:
                    if not (self.out / "eval_round3" / self.mark).exists() or train3:
                        self.cool(120)
                        self.step("3a 5/7 scoring the new model against the installed model, job by job, steady, "
                                  "2 runs of 289 requests")
                        minutes, capped = self.capped(600, parts=4, least=EST["suite_min"] / 4)
                        if minutes is None:
                            raise BudgetStop("3a/scoring")
                        # capped: scored without --install (a decision on the requests answered in time would
                        # install on a part of the test); eval_pc caches every answer, so the deciding run comes next
                        rc = self.py_run("eval_round3.txt", argv_eval3a(self.rel(self.state), minutes, a.workers,
                                                                        a.margin, a.no_install or capped),
                                         env={"OOA_SPLIT": "1"}, key=None if capped else "eval3a")
                        self.save_eval("eval_round3")
                        if rc == 0 and capped:
                            left = scoring_left(self.rpa / "local_run" / "eval")
                            if left:
                                log(f"3a scoring: {left} answer(s) still to write (cut by the time budget; the "
                                    "answers so far are cached)")
                                raise BudgetStop("3a/scoring")
                            if not a.no_install:
                                self.step("3a 5/7 every answer is in: the decision (and the install) on all of them")
                                rc = self.py_run("eval_round3.txt", argv_eval3a(self.rel(self.state), 600, a.workers,
                                                                                a.margin, a.no_install),
                                                 env={"OOA_SPLIT": "1"})
                                self.save_eval("eval_round3")
                        if rc == 0:
                            write_text(self.out / "eval_round3" / self.mark, "ok")
                        elif capped:
                            raise BudgetStop("3a/scoring")
                        else:
                            ok3a = False
                            log(f"scoring stopped (exit {rc}): run this script again to redo it; the log is still "
                                "packed")
                    else:
                        log(f"3a 5/7 scores already in {self.out / 'eval_round3'}")
            else:
                log("\nskipped the data, training and scoring (--skip-train)")
            ok3a = self.split_test(split_sum, split_sum_out) and ok3a
            if not a.skip_train:
                ok3a = self.oracle_test() and ok3a
            if not a.skip_train and ok3a:
                done3a = self.mark_done("3a", {"no_result": no_result, "installed_step": installed_step(self.d8),
                                               "earlier_kit": legacy})
        if a.skip_train:
            self.pack_results()
            log("\nDONE (--skip-train: no later stage).")
            return False
        if not done3a:
            self.pack_results()
            raise Stop("3a did not finish (see the lines above). Run this script again to continue it.")
        return True

    def code_check(self):
        """--code-check: score the installed model with the serving code as it is now (a code update), no training:
        the long requests job by job (score_split --split-only) and the 289 set once. About 2-3 h on two T4s.
        Compared with the earlier code's numbers (the split test, 3a's scores). Each code version has its own folder,
        so a later session continues it and a new code update starts fresh."""
        a = self.a
        cid = serving_code_id(self.rpa)
        cur = installed_step(self.d8)
        C = self.r3 / "code_check" / f"{cur}_{cid}"
        C.mkdir(parents=True, exist_ok=True)
        res_dir = self.out / "code_check"
        self.step(f"code check: the installed model (step {cur}) with the serving code now (id {cid}); no training")
        d = C / "split"
        if not (d / "summary.json").exists():
            minutes, capped = self.capped(a.split_minutes, parts=2, least=10)
            if minutes is None:
                raise BudgetStop("code check/long requests")
            self.step(f"code check 1/2: the long requests job by job (up to {minutes} min)")
            rc = self.py_run("code_check.txt", argv_split(minutes, a.workers, self.rel(d)) + ["--split-only"],
                             env={"OOA_EVAL_MODE": None, "OOA_SPLIT": None})
            if rc == 0 and capped and scoring_left(d):
                (d / "summary.json").unlink(missing_ok=True)
                copy_files(d, res_dir / "split")
                raise BudgetStop("code check/long requests")
            if rc != 0:
                raise Stop(f"the code check's long requests stopped (exit {rc}). Run again to continue.")
        copy_files(d, res_dir / "split")
        pk = self.r3 / "probes" / "pack_installed"
        if not (pk / "pack.json").exists():
            self.make_pack(self.d8, pk, self.rpa / "sft", "")
        self.step("code check 2/2: the 289 set (long ones job by job)")
        nums = self.suite("code_check", pk, C / "suite", ["289"])
        copy_files(C / "suite", res_dir / "suite", patterns=("*.json",))
        new_sp = read_json(d / "summary.json") or {}
        old_sp = read_json(self.out / "split_test" / "summary.json") or {}
        new_n = read_json(self.at(nums)) or {}
        rep = {"installed_step": cur, "code_id": cid, "time": now_s(),
               "long_split_now": ((new_sp.get("configs") or {}).get("split") or {}).get("right"),
               "long_split_before": ((old_sp.get("configs") or {}).get("split") or {}).get("right"),
               "long_requests": new_sp.get("requests"),
               "long_median_s": new_sp.get("split_median_s"), "long_p90_s": new_sp.get("split_p90_s"),
               "suite_289_now": new_n, "before_289": "110.5 (115 / 106), from 3a's two runs"}
        write_json(res_dir / "report.json", rep)
        log(f"\ncode check: long requests job by job {rep['long_split_now']} of {rep['long_requests']} "
            f"(before: {rep['long_split_before']}), median {rep['long_median_s']} s, slowest 10% {rep['long_p90_s']} s")
        log(f"code check: the 289 set's numbers are in {res_dir / 'suite' / 'numbers.json'} (before: 110.5)")
        self.pack_results()
        log("\nDONE (--code-check: nothing trained or installed).")
        return 0

    def split_test(self, split_sum, split_sum_out):
        """3a 6/7: the split test on the model installed now (a finished test of this very model is kept)."""
        a = self.a
        sp = read_json(split_sum) or read_json(split_sum_out)
        cur = installed_step(self.d8)
        if a.skip_split_test:
            log("\nskipped the split test (--skip-split-test)")
            return True
        if sp and ps(sp.get("step")) == ps(cur):
            c = sp.get("configs") or {}
            log(f"3a 6/7 the split test on the installed model (step {cur}) is done: whole "
                f"{(c.get('whole') or {}).get('right')}, job by job {(c.get('split') or {}).get('right')} of "
                f"{sp.get('requests')}")
            if split_sum.exists():
                copy_files(split_sum.parent, self.out / "split_test")
            return True
        d = split_sum.parent
        stamp = d / "installed_step.txt"
        if stamp.exists() and read_text(stamp) != ps(cur):
            log("the split test answers belong to another installed model: starting the test again")
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        write_text(stamp, ps(cur))
        self.cool(60)
        minutes, capped = self.capped(a.split_minutes, parts=2, least=10)
        if minutes is None:
            raise BudgetStop("3a/split test")
        self.step(f"3a 6/7 the split test on the installed model (step {cur}): long requests whole, then job by job "
                  f"(up to {minutes} min each)")
        rc = self.py_run("split_test.txt", argv_split(minutes, a.workers, self.rel(d)),
                         env={"OOA_EVAL_MODE": None, "OOA_SPLIT": None}, key=None if capped else "split")
        cut = rc == 0 and capped and bool(scoring_left(d))     # score_split exits 0 when --minutes run out
        if cut:
            (d / "summary.json").unlink(missing_ok=True)       # a summary of the requests answered in time only
            (self.out / "split_test" / "summary.json").unlink(missing_ok=True)
        copy_files(d, self.out / "split_test")
        if cut:
            log(f"the split test: {scoring_left(d)} answer(s) still to write (cut by the time budget)")
            raise BudgetStop("3a/split test")
        if rc != 0 and capped:
            raise BudgetStop("3a/split test")
        if rc != 0:
            log(f"the split test stopped (exit {rc}): run this script again to continue it")
            return False
        return True

    def oracle_test(self):
        """3a 6b/7: the oracle-split diagnostic on the installed model (once per installed model)."""
        a = self.a
        d = self.rpa / "local_run" / "eval_split_oracle"
        stamp = d / "installed_step.txt"
        cur = installed_step(self.d8)
        ok = True
        if stamp.exists() and read_text(stamp) != ps(cur):
            shutil.rmtree(d, ignore_errors=True)
        if not (d / "summary.json").exists():
            d.mkdir(parents=True, exist_ok=True)
            write_text(stamp, ps(cur))
            self.cool(60)
            minutes, capped = self.capped(a.split_minutes, parts=2, least=10)
            if minutes is None:
                raise BudgetStop("3a/oracle diagnostic")
            self.step(f"3a 6b/7 the oracle-split diagnostic on the installed model (step {cur}): model split vs "
                      f"the gold split (up to {minutes} min each)")
            rc = self.py_run("oracle_split.txt", argv_split(minutes, a.workers, self.rel(d), oracle=True),
                             env={"OOA_EVAL_MODE": None}, key=None if capped else "oracle")
            if rc == 0 and capped and scoring_left(d):     # cut by --minutes (exit 0): its recommend_mix would be
                (d / "summary.json").unlink(missing_ok=True)   # read off a part of the requests
                (self.out / "oracle_split" / "summary.json").unlink(missing_ok=True)
                copy_files(d, self.out / "oracle_split")
                log(f"the oracle diagnostic: {scoring_left(d)} answer(s) still to write (cut by the time budget)")
                raise BudgetStop("3a/oracle diagnostic")
            if rc != 0:
                (d / "summary.json").unlink(missing_ok=True)
                copy_files(d, self.out / "oracle_split")
                if capped:
                    raise BudgetStop("3a/oracle diagnostic")
                ok = False
                log(f"the oracle diagnostic stopped (exit {rc}): run this script again to continue it")
        copy_files(d, self.out / "oracle_split")
        return ok

    # ---- audit
    def stage_audit(self):
        if not self.stage_wanted("audit") or self.stage_done("audit"):
            return
        self.enter_stage("audit")
        self.step("audit: reward_v4 against single code corruptions (CPU, minutes; blocking for every later GPU "
                  "step)")
        self.need("audit/reward audit (a)", "audit")
        jobs = self.rpa / "train_data" / "round3" / "records" / "jobs_records.jsonl"
        rc = self.py_run("reward_audit.txt", argv_audit_a(self.rel(self.sft / "catalog.jsonl"),
                                                          self.rel(self.stage_dir("audit") / "reward_audit_a.json"),
                                                          self.rel(jobs) if jobs.exists() else None), key="audit")
        if rc != 0:
            self.pack_results()
            raise Stop(f"the reward audit (a) did not pass (exit {rc}): no GPU stage runs. Send round3_results.zip.")
        self.mark_done("audit", {"lever": "pass"})

    # ---- probes (notes/RECURSIVE_PLAN.md step 1: the cheap probes on the model installed after 3a; never blocking)
    def stage_probes(self):
        if not self.stage_wanted("probes") or self.stage_done("probes"):
            return
        a = self.a
        self.enter_stage("probes")
        P = self.stage_dir("probes")
        steps_f = P / "steps.json"
        steps = read_json(steps_f) or {}
        # the installed model's own answers of 3a's double scoring: the 3jobs model's when 3a installed it
        which = "new_model" if self.own3a else "installed_model"
        scores = [self.out / "eval_round3" / f"{which}{x}.json" for x in ("", "_#2")]
        scores = [str(f) for f in scores if f.exists()]
        if "g0" not in steps:
            self.step("probes 1/3 G0: the logit lens and layers 6-11 run twice on 300 held-out composed rows "
                      "(diagnostic only; no training)")
            self.need("probes/G0", "g0")
            rc = self.py_run("probes.txt", argv_g0(self.rel(P / "g0_loop_probe.json")), key="g0")
            steps["g0"] = rc
            write_json(steps_f, steps)
        if a.skip_ultra:
            steps.setdefault("ultra", "skipped")
        if "ultra" not in steps:
            self.step("probes 2/3 the composed set with every job forced to ultra (critic + best of 4), the model "
                      "installed now")
            pk = P / "pack_installed"
            if not (pk / "pack.json").exists():
                self.make_pack(self.d8, pk, self.rpa / "sft", "")
            if scores:
                self.py_run(None, argv_numbers(scores[0], self.rel(P / "ref_numbers.json")))
            minutes, capped = self.capped(a.suite_minutes)
            if minutes is None:
                raise BudgetStop("probes/ultra")
            self.cool(60)
            rc = self.py_run("probes.txt", argv_ultra(self.rel(pk), self.rel(P / "ultra"), minutes, a.workers))
            if rc == 4 and capped:
                raise BudgetStop("probes/ultra")
            steps["ultra"] = rc
            write_json(steps_f, steps)
        if "retry" not in steps:
            self.step("probes 3/3 the retry offline probe: the serving self-check's flags on the saved answers (CPU)")
            ultra = P / "ultra" / "numbers.json"
            ref = P / "ref_numbers.json"
            if scores:
                self.need("probes/retry", "retry")
                rc = self.py_run("probes.txt", argv_retry_probe(scores, self.rel(P / "retry_probe.json"),
                                                                self.rel(ultra) if ultra.exists() else None,
                                                                self.rel(ref) if ref.exists() else None), key="retry")
            else:
                log("no saved answers of 3a's scoring (round3_results/eval_round3): the retry probe is not run")
                rc = "no answers"
            steps["retry"] = rc
            write_json(steps_f, steps)
        copy_files(P, self.out / "probes", patterns=("*.json",))
        copy_files(P / "ultra", self.out / "probes" / "ultra", patterns=("numbers*.json",))
        retry = (read_json(P / "retry_probe.json") or {}).get("gate") or {}
        g0 = (read_json(P / "g0_loop_probe.json") or {}).get("g0") or {}
        ug = ((read_json(P / "retry_probe.json") or {}).get("ultra") or {}).get("composed_gain")
        log(f"probes: retry offline {retry.get('verdict') or 'not run'}, G0 {g0.get('verdict') or 'not run'} (only "
            f"\"go\" may schedule a looped-layer trial), jobs forced to ultra: "
            f"{'not scored' if ug is None else f'{ug:+d} composed'}")
        self.mark_done("probes", {"lever": "done", "retry": ps(retry.get("verdict")), "g0": ps(g0.get("verdict")),
                                  "ultra_gain": ps(ug)})

    # ---- probe
    def stage_probe(self):
        if not self.stage_wanted("probe") or self.stage_done("probe"):
            return
        a = self.a
        self.enter_stage("probe")
        P = self.stage_dir("probe")
        self.step("probe 1/5 the start model (3jobs or the model before round 3)")
        bf = P / "before.json"
        self.need("probe/before", "before")
        rc = self.py_run(None, argv_before(str(self.backup), self.rel(self.state), self.rel(bf)))
        before = read_json(bf)
        if rc != 0 or not before or not before.get("model"):
            raise Stop(f"the model before round 3 was found neither in {self.backup} nor in "
                       "nanochat_base/old_model_* (see above)")
        ref = P / "pack_before"
        self.make_pack(self.at(before["model"]), ref, self.at(before["sft"]) if before.get("sft") else "", self.tok)
        ga = ["--runs", "--ref-path", self.rel(ref)]
        ref_n, new_n = [], []
        for suffix, k in (("", "1"), ("_#2", "2")):
            old_j = self.out / "eval_round3" / f"installed_model{suffix}.json"
            new_j = self.out / "eval_round3" / f"new_model{suffix}.json"
            if old_j.exists():
                nf = P / f"numbers_before_{k}.json"
                if self.py_run(None, argv_numbers(str(old_j), self.rel(nf))) == 0:
                    ref_n.append(self.rel(nf))
            if new_j.exists():
                nf = P / f"numbers_3jobs_{k}.json"
                if self.py_run(None, argv_numbers(str(new_j), self.rel(nf))) == 0:
                    new_n.append(self.rel(nf))
        if ref_n:
            ga += ["--ref"] + ref_n
        st3 = read_json(self.state)
        m3, sft3 = None, ""
        if st3 and not st3.get("no_result"):
            res = self.at(st3.get("result")) if st3.get("result") else None
            if res is not None and res.exists():
                m3 = res
            elif st3.get("installed") and ps(installed_step(self.d8)) == ps(st3.get("install_step")):
                m3, sft3 = self.d8, self.rpa / "sft"
        if new_n and m3:
            self.make_pack(m3, P / "pack_3jobs", sft3, "")
            ga += ["--new"] + new_n + ["--new-path", self.rel(P / "pack_3jobs")]
        for f in (self.rpa / "local_run" / "eval_split_round3" / "summary.json",
                  self.out / "split_test" / "summary.json"):
            sp = read_json(f)
            if sp and st3 and ps(sp.get("step")) == ps(st3.get("install_step")):
                ga += ["--split-test", self.rel(f)]
                break
        sg = self.gate("start", P / "start_gate.json", ga)
        start_pack = ps(sg.get("start_path")) if sg.get("start_path") else self.rel(ref)
        log(f"3b starts from: {sg.get('lever')} ({start_pack})")
        if not (P / "plain" / "trained.json").exists():
            self.step("probe 2/5 the 4jobs data without plan-lite (wired job, state, grammar split and fix rows)")
            self.cool(60)
            self.need("probe/4jobs data", "data4")
            if self.py_run("data_4jobs.txt", argv_data4(a.workers), key="data4") != 0:
                raise Stop("the 4jobs data step stopped (see above). Run this script again to continue it.")
        self.step("probe 3/5 the start model on the held-out wired job rows")
        n_start = self.suite("probe_start", start_pack, P / "start_suite", ["wired_jobs"])
        self.step("probe 4/5 20% of the 4jobs data once, without plan-lite, then its scores")
        tp = self.train_stage("probe", "plain", "4jobsprobe", f"{start_pack}/nanochat_base")
        n_plain = self.suite("probe_plain", tp.get("pack"), P / "plain" / "suite", ["289", "wired_jobs"])
        self.step("probe 5/5 the same with plan-lite (plan lines as ids only), then its scores")
        if not (P / "lite" / "trained.json").exists():
            self.need("probe/4jobs data (plan-lite)", "data4")
            if self.py_run("data_4jobs.txt", argv_data4(a.workers, plan_lite_first=True), key="data4") != 0:
                raise Stop("the 4jobs data step (plan-lite) stopped (see above). Run this script again to continue it.")
        tl = self.train_stage("probe", "lite", "4jobsprobe", f"{start_pack}/nanochat_base")
        n_lite = self.suite("probe_lite", tl.get("pack"), P / "lite" / "suite", ["289", "wired_jobs"])
        g = self.gate("probe", P / "gate.json", ["--ref", n_start, "--new", n_plain, "--lite", n_lite])
        self.mark_done("probe", {"lever": ps(g.get("lever")), "plan_lite": bool(g.get("plan_lite")),
                                 "start": ps(sg.get("lever")), "start_pack": start_pack})

    # ---- 3b: recipe 4jobs
    def stage_3b(self, probe):
        if not (probe and self.stage_wanted("3b") and not self.stage_done("3b")):
            return
        a = self.a
        self.enter_stage("3b")
        B = self.stage_dir("3b")
        no_g1 = probe.get("lever") == "kill_g1"
        if probe.get("lever") not in ("go", "kill_g1"):
            self.mark_done("3b", {"lever": "skipped", "why": f"the probe gate said {ps(probe.get('lever'))}"})
            return
        lite = bool(probe.get("plan_lite"))
        if not (B / "train" / "trained.json").exists():
            self.step(f"3b 1/4 the 4jobs data ({'plan-lite' if lite else 'plan descriptions'}"
                      f"{'; G1 killed by the probe: no wired job rows' if no_g1 else ''})")
            self.need("3b/4jobs data", "data4")
            if self.py_run("data_4jobs.txt", argv_data4(a.workers, lite=lite, no_g1=no_g1), key="data4") != 0:
                raise Stop("the 4jobs data step stopped (see above). Run this script again to continue it.")
        start_pack = self.rel(self.at(probe.get("start_pack")))
        self.step(f"3b 2/4 training recipe 4jobs from {probe.get('start')} (about 2 epochs)")
        t = self.train_stage("3b", "train", "4jobs", f"{start_pack}/nanochat_base")
        if t.get("no_result"):
            self.mark_done("3b", {"lever": "no_result", "why": "no chunk beat the start model on validation"})
            return
        self.step("3b 3/4 the eval suite on the 3b model (289, composed split / step / oracle, held-out wired, split, "
                  "your requests)")
        n = self.suite("3b", t["pack"], B / "train" / "suite")
        if gate_paired():                # round 4: both seeds of 3b and of the start model first, one paired gate
            n2 = self.seed2("3b", t["pack"], B / "train" / "suite_seed2")
            r1 = self.suite("3b_ref", start_pack, B / "ref" / "suite", PAIRED_REF_SETS)
            r2 = self.suite("3b_ref_seed2", start_pack, B / "ref" / "suite_seed2", PAIRED_REF_SETS, SEED2_OFFSET)
            g = self.gate("3b", B / "gate.json", ["--runs", "--new", n, n2, "--ref", r1, r2, "--paired",
                                                  "--new-answers"] + answers_beside([n, n2]) +
                          ["--ref-answers"] + answers_beside([r1, r2]))
            self.step("3b 4/4 the step-path gate")
            gs = self.gate("step", B / "gate_step.json", ["--runs", "--new", n, n2], soft=True)
            self.mark_done("3b", {"lever": ps(g.get("lever")), "pack": t["pack"], "gate": self.rel(B / "gate.json"),
                                  "numbers": n, "numbers2": n2, "step": ps(gs.get("lever")),
                                  "g1": probe.get("lever") == "go", "paired": True})
            return
        g = self.gate("3b", B / "gate.json", ["--new", n])
        n2 = ""
        if g.get("lever") == "go":
            n2 = self.seed2("3b", t["pack"], B / "train" / "suite_seed2")
            g = self.gate("3b", B / "gate.json", ["--runs", "--new", n, n2])
        pack, gf = t["pack"], B / "gate.json"
        if g.get("lever") == "one_more_epoch":
            self.step("3b 3b/4 between the go and kill bars: one more epoch, then its scores")
            t2 = self.train_stage("3b", "extra", "4jobs", f"{t['pack']}/nanochat_base", ["--steps", "2150", "--chunks",
                                                                                         "3"])
            if t2.get("no_result"):
                g = {"lever": "undecided"}
            else:
                n = self.suite("3b_extra", t2["pack"], B / "extra" / "suite")
                gf = B / "gate_extra.json"
                g = self.gate("3b", gf, ["--new", n, "--extra-epoch-done"])
                n2 = ""
                if g.get("lever") == "go":
                    n2 = self.seed2("3b_extra", t2["pack"], B / "extra" / "suite_seed2")
                    g = self.gate("3b", gf, ["--runs", "--new", n, n2, "--extra-epoch-done"])
                pack = t2["pack"]
        self.step("3b 4/4 the step-path gate")
        gs = self.gate("step", B / "gate_step.json", ["--runs", "--new", n] + ([n2] if n2 else []), soft=True)
        self.mark_done("3b", {"lever": ps(g.get("lever")), "pack": pack, "gate": self.rel(gf), "numbers": n,
                              "numbers2": n2, "step": ps(gs.get("lever")), "g1": probe.get("lever") == "go"})

    def rft_sample(self, s, D, work, argv_fn, log_name, title, title_b, full=None, reserve=STATE_MINUTES, audit=True):
        """make_rft_data on one model (3c, or an extra 3c round): sampling split over sessions under a budget
        (D/rft_progress.json counts the minutes spent on the answers still there), then reward audit (b) on the
        answers. full: the sampling minutes in all (default --rft-minutes); reserve: minutes kept back for
        make_rft_data's own extra time (the state answers); audit False: no reward audit (b) (audit_b None).
        -> D/sampled.json {rc, audit_b} (written once both are done)."""
        a = self.a
        full = a.rft_minutes if full is None else full
        sampled = read_json(D / "sampled.json")
        if sampled:
            return sampled
        prog_f = D / "rft_progress.json"
        prog = read_json(prog_f) or {}
        samples_stamp = work / "samples_stamp.json"
        stamp0 = read_text(samples_stamp)
        # minutes spent count only for the answers still there (another model or other requests start over)
        spent = float(prog.get("spent") or 0)
        if prog.get("stamp") and (prog["stamp"] != stamp0 or not (work / "samples.jsonl").exists()):
            spent = 0.0
        left = max(0, full - spent)
        self.step(title)
        minutes, capped = left, False
        if self.budget.on:
            room = self.budget.room() - reserve - (EST["answers"] + EST["audit_b"] if audit else 0)
            if room < EST["rft_min"]:
                raise BudgetStop(f"{s}/sampling")
            if room < left:
                minutes, capped = int(room), True
        began = time.time()
        self.cool(60)
        rc = self.py_run(log_name, argv_fn(minutes))
        if capped:                         # sampling continues next time (samples.jsonl is appended to)
            stamp1 = read_text(samples_stamp)
            write_json(prog_f, {"spent": (0.0 if stamp0 and stamp1 != stamp0 else spent) + minutes, "stamp": stamp1,
                                "time": now_s()})
            raise BudgetStop(f"{s}/sampling")
        rep = work / "report.json"
        fresh = rep.exists() and rep.stat().st_mtime > began - 1
        if rc != 0 and not fresh:
            raise Stop(f"the sampling step stopped (exit {rc}). Run this script again to continue it.")
        if not audit:
            write_json(D / "sampled.json", {"rc": rc, "audit_b": None})
            return read_json(D / "sampled.json")
        self.step(title_b)
        ans = D / "answers.jsonl"
        self.py_run(None, argv_answers(self.rel(work / "samples.jsonl"), self.rel(ans)))
        rc_b = self.py_run("reward_audit.txt", argv_audit_b(self.rel(ans), self.rel(self.sft / "catalog.jsonl"),
                                                            self.rel(D / "reward_audit_b.json")))
        write_json(D / "sampled.json", {"rc": rc, "audit_b": rc_b == 0})
        return read_json(D / "sampled.json")

    # ---- 3c: strict rejection sampling
    def stage_3c(self, probe, s3b):
        if not (s3b and self.stage_wanted("3c") and not self.stage_done("3c")):
            return
        a = self.a
        self.enter_stage("3c")
        C = self.stage_dir("3c")
        if s3b.get("lever") != "go":
            self.mark_done("3c", {"lever": "skipped", "why": f"3b did not pass its gate ({ps(s3b.get('lever'))})"})
            return
        pack3b = self.rel(self.at(s3b.get("pack")))
        r4 = self.rpa / "train_data" / "round3" / "4jobs" / "records"
        rft = self.rpa / "train_data" / "rft"
        sampled = self.rft_sample("3c", C, rft, lambda m: argv_rft(pack3b, self.rel(r4), a.rft_prompts, m),
                                  "rft_3c.txt",
                                  f"3c 1/5 the 3b model writes 8 answers to each of {a.rft_prompts} job and state "
                                  f"prompts (at most {a.rft_minutes} min; strict keep, DPO pairs)",
                                  "3c 2/5 reward audit (b): reward_v4 against whole-right on these answers (blocking "
                                  "for 3d)")
        rc = int(sampled.get("rc") or 0)
        audit_b = bool(sampled.get("audit_b"))
        if rc != 0:
            self.mark_done("3c", {"lever": "no_result", "why": "strict keep kept no answer", "audit_b": audit_b})
            return
        if not (C / "train" / "trained.json").exists():
            self.step("3c 3/5 own-fix rows from the failed answers, state rows from the model's own long answers")
            ss = rft / "state_samples.jsonl"
            self.need("3c/own-fix data", "data4")
            argv = argv_data4(a.workers, lite=bool(probe and probe.get("plan_lite")),
                              no_g1=bool(probe and probe.get("lever") == "kill_g1"),
                              samples=self.rel(rft / "failures.jsonl"),
                              state_samples=self.rel(ss) if ss.exists() else None)
            if self.py_run("data_4jobs.txt", argv, key="data4") != 0:
                raise Stop("the own-fix data step stopped (see above). Run this script again to continue it.")
        self.step("3c 4/5 retraining: kept answers, own-fix rows, 4jobs replay, one epoch (recipe 4rft)")
        t = self.train_stage("3c", "train", "4rft", f"{pack3b}/nanochat_base")
        if t.get("no_result"):
            self.mark_done("3c", {"lever": "no_result", "why": "no chunk beat the 3b model on validation",
                                  "audit_b": audit_b})
            return
        self.step("3c 5/5 the eval suite on the 3c model, then the 3c gate")
        n = self.suite("3c", t["pack"], C / "train" / "suite")
        refs = [self.rel(self.at(s3b["numbers"]))] + ([self.rel(self.at(s3b["numbers2"]))] if s3b.get("numbers2")
                                                      else [])
        if gate_paired():                # round 4: the second seed before the gate decides, paired report beside
            n2 = self.seed2("3c", t["pack"], C / "train" / "suite_seed2")
            g = self.gate("3c", C / "gate.json", ["--runs", "--new", n, n2, "--ref"] + refs + self.paired_args([n, n2],
                                                                                                         refs))
        else:
            g = self.gate("3c", C / "gate.json", ["--runs", "--new", n, "--ref"] + refs)
            n2 = ""
        if g.get("lever") == "keep" and not n2:
            n2 = self.seed2("3c", t["pack"], C / "train" / "suite_seed2")
            g = self.gate("3c", C / "gate.json", ["--runs", "--new", n, n2, "--ref"] + refs)
        self.mark_done("3c", {"lever": ps(g.get("lever")), "pack": t["pack"], "gate": self.rel(C / "gate.json"),
                              "numbers": n, "numbers2": n2, "run_3d": bool(g.get("run_3d")), "audit_b": audit_b})

    # ---- 3c2: the loop (notes/RECURSIVE_PLAN.md idea 1): at most --rft-iters more 3c rounds, only on its gates
    def loop_probe(self, name, pack, d):
        """The loop's probe: pack samples the fixed probe set (k = 8, scored only). -> its report.json (relative).
        Only a whole probe counts (report complete: every prompt answered); a cut one resumes on the next run."""
        rep = d / "report.json"
        done = read_json(d / "probe_done.json")
        if done and rep.exists() and ps(done.get("pack")) == self.pack_id(pack):
            return self.rel(rep)
        self.step(f"3c2: the {name} model samples the {PROBE_N} probe prompts (8 answers each; scored, never kept)")
        minutes, capped = self.capped(PROBE_MINUTES, least=PROBE_LEAST)
        if minutes is None:
            raise BudgetStop(f"3c2/probe {name}")
        self.cool(60)
        rc = self.py_run("loop_3c2.txt", argv_rft_probe(self.rel(pack), self.rel(self.stage_dir("3c2") /
                                                                                  "probe_records.jsonl"),
                                                       self.rel(d), minutes), key=None if capped else "rft_probe")
        r = read_json(rep) or {}
        if rc == 4 or (rc == 0 and r.get("complete") is False):
            if capped:
                raise BudgetStop(f"3c2/probe {name}")
            raise Stop(f"the {name} probe did not answer all {PROBE_N} prompts in {PROBE_MINUTES} min. Run this "
                       f"script again to continue it (its answers so far are kept).")
        if rc != 0 or not rep.exists():
            raise Stop(f"the {name} probe sampling stopped (exit {rc}). Run this script again to continue it.")
        write_json(d / "probe_done.json", {"pack": self.pack_id(pack), "time": now_s()})
        return self.rel(rep)

    def loop_stats(self, work, out):
        if not out.exists():
            self.need("3c2/stats", "loop_stats")
            rc = self.py_run("loop_3c2.txt", argv_loop_stats(self.rel(work), self.rel(out)), key="loop_stats")
            if rc != 0 or not out.exists():
                raise Stop(f"rft_loop.py stats of {self.rel(work)} stopped (exit {rc}). Run this script again to "
                           f"continue it.")
        return self.rel(out)

    def stage_3c2(self, probe, s3b, s3c):
        if not (s3c and self.stage_wanted("3c2") and not self.stage_done("3c2")):
            return
        a = self.a
        self.enter_stage("3c2")
        C2 = self.stage_dir("3c2")
        why = None
        if not s3c.get("numbers"):
            why = f"3c has no model ({ps(s3c.get('lever'))})"
        elif a.rft_iters < 1:
            why = "--rft-iters 0"
        if why:
            self.mark_done("3c2", {"lever": "skipped", "why": why, "best_it": 1})
            return
        r4 = self.rpa / "train_data" / "round3" / "4jobs" / "records"
        rft1 = self.rpa / "train_data" / "rft"
        pack3b = self.rel(self.at(s3b.get("pack")))
        ref3b = [self.rel(self.at(s3b["numbers"]))]
        self.step("3c2 the loop's 0-GPU gates on 3c-1's own samples (pass@8 - pass@1, hard kept rows, confusion hits)")
        st1 = self.loop_stats(rft1, C2 / "stats_it1.json")
        new1 = [self.rel(self.at(s3c["numbers"])), st1]
        g = self.gate("loop", C2 / "gate_loop.json", ["--new"] + new1 + ["--ref"] + ref3b)
        p1 = ""
        if g.get("lever") == "probe":
            pf = C2 / "probe_records.jsonl"
            if not pf.exists():
                self.need("3c2/probe set", "probe_set")
                if self.py_run("loop_3c2.txt", argv_probe_set(self.rel(r4), self.rel(rft1 / "requests.jsonl"),
                                                              self.rel(self.eval_dir) if self.eval_dir.exists() else None,
                                                              self.rel(pf))) != 0 or not pf.exists():
                    raise Stop("the loop's probe set could not be made (see above)")
            p3b = self.loop_probe("3b", s3b["pack"], C2 / "probe_3b")
            p1 = self.loop_probe("3c-1", s3c["pack"], C2 / "probe_it1")
            g = self.gate("loop", C2 / "gate_loop.json", ["--new"] + new1 + [p1] + ["--ref"] + ref3b + [p3b])
        if g.get("lever") != "go":
            self.mark_done("3c2", {"lever": "stop", "why": f"loop gate: {ps(g.get('lever'))}", "best_it": 1})
            return
        carry1 = C2 / "carry_it1.jsonl"          # 3c-1's kept rows (sft_render's copy is the next round's output)
        if not carry1.exists() and (self.sft / "rft_train.jsonl").exists():
            shutil.copy2(self.sft / "rft_train.jsonl", carry1)
        best = {"it": 1, "pack": s3c["pack"], "prev": new1 + [p1], "work": rft1}
        carry, easy, lever = [self.rel(carry1)] if carry1.exists() else [], [self.rel(rft1)], "continue"
        for n in range(2, 2 + min(a.rft_iters, MAX_EXTRA_ROUNDS)):
            if lever != "continue":
                break
            D, work = C2 / f"it{n}", rft1 / f"it{n}"
            prev_pack = self.rel(self.at(best["pack"]))
            argv_fn = (lambda m, n=n, work=work, prev_pack=prev_pack, easy=list(easy), carry=list(carry):
                       argv_rft_round(prev_pack, self.rel(r4), a.rft_prompts, m, self.rel(work), LOOP_SEED + n - 1,
                                      [self.rel(C2 / "probe_records.jsonl")], easy, LOOP_CURRICULUM.get(n), carry))
            sampled = self.rft_sample("3c2", D, work, argv_fn, "loop_3c2.txt",
                                      f"3c2 round {n} 1/6: the best model so far (round {best['it']}) writes 8 answers "
                                      f"to {a.rft_prompts} fresh prompts (probe set and easy prompts left out)",
                                      f"3c2 round {n} 2/6: reward audit (b) on its answers")
            if int(sampled.get("rc") or 0) != 0:
                lever = "stop"
                log(f"3c2 round {n}: strict keep kept no answer: the round before stays best")
                break
            if not (D / "trained.json").exists():
                self.step(f"3c2 round {n} 3/6: own-fix rows from its failed answers (the 4jobs data again)")
                ss = work / "state_samples.jsonl"
                self.need("3c2/own-fix data", "data4")
                argv = argv_data4(a.workers, lite=bool(probe and probe.get("plan_lite")),
                                  no_g1=bool(probe and probe.get("lever") == "kill_g1"),
                                  samples=self.rel(work / "failures.jsonl"),
                                  state_samples=self.rel(ss) if ss.exists() else None)
                if self.py_run("data_4jobs.txt", argv, key="data4") != 0:
                    raise Stop("the own-fix data step stopped (see above). Run this script again to continue it.")
            self.step(f"3c2 round {n} 4/6: retraining from 3b on the kept rows of every round (recipe 4rft)")
            t = self.train_stage("3c2", f"it{n}", "4rft", f"{pack3b}/nanochat_base")
            if t.get("no_result"):
                lever = "stop"
                log(f"3c2 round {n}: no chunk beat the 3b model on validation: the round before stays best")
                break
            self.step(f"3c2 round {n} 5/6: its own suite ({', '.join(LOOP_SETS)}), loop stats and probe")
            nums = self.suite(f"3c2_it{n}", t["pack"], C2 / f"it{n}" / "suite", list(LOOP_SETS))
            st = self.loop_stats(work, D / "stats.json")
            pr = self.loop_probe(f"round {n}", t["pack"], C2 / f"probe_it{n}")
            self.step(f"3c2 round {n} 6/6: the round gate (continue / keep / stop / revert)")
            gi = self.gate("3c-iter", D / "gate_iter.json", ["--new", nums, st, pr, "--prev"] + best["prev"] +
                           ["--ref"] + ref3b)
            lever = ps(gi.get("lever"))
            if lever in ("continue", "keep"):
                best = {"it": n, "pack": t["pack"], "prev": [nums, st, pr], "work": work}
            easy.append(self.rel(work))
            carry.append(self.rel(work / "rft_train.jsonl"))
        if best["it"] == 1:
            self.mark_done("3c2", {"lever": "stop", "why": f"no extra round beat 3c-1 (last round: {lever})",
                                   "best_it": 1})
            return
        it = best["it"]
        self.step(f"3c2: round {it} is the best; the whole eval suite on it, then the 3c gate against 3b")
        sd = C2 / f"it{it}" / "suite"
        n = self.suite(f"3c2_it{it}_full", best["pack"], sd)
        refs = [self.rel(self.at(s3b["numbers"]))] + ([self.rel(self.at(s3b["numbers2"]))] if s3b.get("numbers2")
                                                      else [])
        gf = C2 / "gate.json"
        if gate_paired():                # round 4: the second seed before the gate decides
            n2 = self.seed2(f"3c2_it{it}", best["pack"], C2 / f"it{it}" / "suite_seed2")
            g = self.gate("3c", gf, ["--runs", "--new", n, n2, "--ref"] + refs + self.paired_args([n, n2], refs))
        else:
            g = self.gate("3c", gf, ["--runs", "--new", n, "--ref"] + refs)
            n2 = ""
        if g.get("lever") == "keep" and not n2:
            n2 = self.seed2(f"3c2_it{it}", best["pack"], C2 / f"it{it}" / "suite_seed2")
            g = self.gate("3c", gf, ["--runs", "--new", n, n2, "--ref"] + refs)
        sampled = read_json(C2 / f"it{it}" / "sampled.json") or {}
        self.mark_done("3c2", {"lever": ps(g.get("lever")), "pack": best["pack"], "gate": self.rel(gf), "numbers": n,
                               "numbers2": n2, "run_3d": bool(g.get("run_3d")), "audit_b": bool(sampled.get("audit_b")),
                               "best_it": it, "pairs": self.rel(best["work"] / "dpo_pairs.jsonl")})

    # ---- 3d: DPO
    def stage_3d(self, s3b, s3c, s3c2=None):
        if not (s3c2 and self.stage_wanted("3d") and not self.stage_done("3d")):
            return
        self.enter_stage("3d")
        D = self.stage_dir("3d")
        # the best 3c round: an extra round (3c2) that the loop kept, else 3c-1; DPO runs on that round's pairs
        loop = bool(s3c2.get("pairs") and int(s3c2.get("best_it") or 1) >= 2)
        sc = s3c2 if loop else s3c
        pairs = self.at(s3c2["pairs"]) if loop else self.rpa / "train_data" / "rft" / "dpo_pairs.jsonl"
        why = None
        if not sc.get("numbers"):
            why = f"3c has no model ({ps(sc.get('lever'))})"
        elif not sc.get("run_3d"):
            why = "loops and overrun do not persist after 3c"
        elif not sc.get("audit_b"):
            why = "reward audit (b) did not pass"
        if why:
            self.mark_done("3d", {"lever": "skipped", "why": why})
            return
        base = sc if sc.get("lever") == "keep" else s3c if s3c.get("lever") == "keep" else s3b
        bname = ("3c2" if loop else "3c") if sc.get("lever") == "keep" else "3c" if s3c.get("lever") == "keep" \
            else "3b"
        self.step(f"3d 1/2 DPO from the {bname} model on the pairs of 3c round {s3c2.get('best_it') if loop else 1}")
        work = D / "dpo"
        started = D / "started.json"
        restart = not started.exists()
        has_resume = (work / "resume" / "state.json").exists()
        self.budget.need("3d/DPO", EST["dpo_resume"] if has_resume else self.budget.est("dpo"))
        if restart:
            write_json(started, {"time": now_s()})
        argv = argv_dpo(f"{self.rel(self.at(base['pack']))}/nanochat_base", self.rel(pairs), self.rel(work), restart)
        self.cool(120)
        rc = self.py_run("dpo_3d.txt", argv, watch=DpoWatch(self.budget, work),
                         key=None if has_resume else "dpo")
        if rc == KILLED:
            raise BudgetStop("3d/DPO")
        if rc != 0:
            raise Stop(f"DPO stopped (exit {rc}). Run this script again to continue it.")
        self.make_pack(work / "out" / "chatsft_checkpoints" / "d8", D / "pack", "", work / "out" / "tokenizer")
        self.step("3d 2/2 the eval suite on the 3d model, then the 3d gate")
        n = self.suite("3d", D / "pack", D / "suite")
        refs = [self.rel(self.at(base["numbers"]))] + ([self.rel(self.at(base["numbers2"]))]
                                                      if base.get("numbers2") else [])
        dr = self.rel(work / "dpo_report.json")
        if gate_paired():                # round 4: the second seed before the gate decides
            n2 = self.seed2("3d", D / "pack", D / "suite_seed2")
            g = self.gate("3d", D / "gate.json", ["--runs", "--new", n, n2, dr, "--ref"] + refs +
                          self.paired_args([n, n2], refs))
        else:
            g = self.gate("3d", D / "gate.json", ["--runs", "--new", n, dr, "--ref"] + refs)
            n2 = ""
        if g.get("lever") == "keep" and not n2:
            n2 = self.seed2("3d", D / "pack", D / "suite_seed2")
            g = self.gate("3d", D / "gate.json", ["--runs", "--new", n, n2, dr, "--ref"] + refs)
        self.mark_done("3d", {"lever": ps(g.get("lever")), "pack": self.rel(D / "pack"),
                              "gate": self.rel(D / "gate.json"), "numbers": n, "numbers2": n2})

    # ---- the pick (selfcheck and final)
    def best_pick(self, out):
        """round3_suite best over the stages that passed their gate (3b, 3c, 3c2, 3d). -> best.json or None."""
        gates = []
        for s in ("3b", "3c", "3c2", "3d"):
            x = self.stage_done(s)
            if x and x.get("pack") and x.get("gate"):
                gates.append(f"{s}={self.rel(self.at(x['gate']))}={self.rel(self.at(x['pack']))}")
        if not gates:
            return None
        self.need("best", "best")
        self.py_run(None, argv_best(gates, self.rel(out)))
        return read_json(out)

    # ---- selfcheck (notes/RECURSIVE_PLAN.md idea 2): the serving self-check's install gate on the final checkpoint
    def stage_selfcheck(self, s3d):
        if not (s3d and self.stage_wanted("selfcheck") and not self.stage_done("selfcheck")):
            return
        a = self.a
        self.enter_stage("selfcheck")
        S = self.stage_dir("selfcheck")
        if a.skip_selfcheck:
            self.mark_done("selfcheck", {"lever": "skipped", "why": "--skip-selfcheck"})
            return
        if ps((read_json(self.stamp_file("probes")) or {}).get("retry")) == "kill" and not a.force_selfcheck:
            log("selfcheck skipped: the retry offline probe said kill (its best case gains nothing on composed); "
                "--force-selfcheck runs it all the same")
            self.mark_done("selfcheck", {"lever": "skipped", "why": "retry offline probe: kill"})
            return
        self.step("selfcheck 1/4 the checkpoint final installs (the best that passed its gate, else the model "
                  "installed now)")
        pick = self.best_pick(S / "best.json")
        if pick and pick.get("pack"):
            pack, name = self.at(pick["pack"]), ps(pick.get("pick"))
        else:
            pack, name = S / "pack_installed", "installed"
            if not (pack / "pack.json").exists():
                self.make_pack(self.d8, pack, self.rpa / "sft", "")
        table = S / "self_check_pairs.json"
        if not table.exists():
            self.step("selfcheck 2/4 the frozen pair / cue table, from training-family data and the 3c samples only "
                      "(made once, before any self-check scoring)")
            s3c2 = self.stage_done("3c2") or {}
            work = self.at(s3c2["pairs"]).parent if s3c2.get("pairs") and int(s3c2.get("best_it") or 1) >= 2 \
                else self.rpa / "train_data" / "rft"
            smp = work / "samples.jsonl"
            self.need("selfcheck/pairs", "pairs")
            rc = self.py_run("selfcheck.txt", argv_pairs(self.rel(table), self.rel(smp) if smp.exists() else None),
                             key="pairs")
            if rc != 0 or not table.exists():
                self.mark_done("selfcheck", {"lever": "no_table", "why": f"the pair table was not made (exit {rc})",
                                             "pack": self.rel(pack), "pick": name})
                return
        env = {"OOA_SELFCHECK_PAIRS": str(table.resolve())}
        self.step(f"selfcheck 3/4 the self-check off and on, 2 seeds each, on {name} (289 and wired-composed sets, "
                  "job by job)")
        # round3_suite selfcheck: off and on, 2 seeds, each scoring its sets with --minutes per set (289, and
        # wired-composed with an eval folder): every capped set is one part of what the budget leaves
        k = 2 * 2 * (2 if self.eval_dir.exists() else 1)
        minutes, capped = self.capped(a.suite_minutes, parts=k, least=EST["suite_min"] / k)
        if minutes is None:
            raise BudgetStop("selfcheck/scoring")
        off_from = pack.parent / "suite"
        self.cool(60)
        runs = S / "runs"
        rc = self.py_run("selfcheck.txt", argv_selfcheck(self.rel(pack), self.rel(runs), minutes, a.workers,
                                                         self.rel(self.eval_dir) if self.eval_dir.exists() else None,
                                                         self.rel(off_from) if off_from.is_dir() else None), env=env)
        if rc == 4 and capped:
            raise BudgetStop("selfcheck/scoring")
        if rc == 4:
            raise Stop("the self-check scoring did not finish (time limit). Run this script again to continue it.")
        if rc == 2:
            self.mark_done("selfcheck", {"lever": "no_table", "why": "round3_suite found no pair table",
                                         "pack": self.rel(pack), "pick": name})
            return
        if rc != 0:
            raise Stop(f"the self-check scoring stopped (exit {rc}). Run this script again to continue it.")
        self.step("selfcheck 4/4 the install gate (composed +6, 289 down 1 at most, p90 time up 20 s at most)")
        rn = lambda sw, k: self.rel(runs / f"{sw}_s{k}" / "numbers.json")        # noqa: E731
        g = self.gate("selfcheck", S / "gate.json", ["--runs", "--ref", rn("off", 0), rn("off", 1), "--new",
                                                     rn("on", 0), rn("on", 1)], soft=True)
        self.mark_done("selfcheck", {"lever": ps(g.get("lever")), "pack": self.rel(pack), "pick": name,
                                     "gate": self.rel(S / "gate.json"), "table": self.rel(table)})

    # ---- final
    def stage_final(self, s3b, ssc):
        if not (ssc and self.stage_wanted("final") and not self.stage_done("final")):
            return
        self.enter_stage("final")
        self.step("final: the best checkpoint that passed its gate")
        pick = self.best_pick(self.stage_dir("final") / "best.json")
        installed = "none"
        if pick and pick.get("pack"):
            pk = self.at(pick["pack"])
            step_on = bool(s3b and s3b.get("step") == "keep" and (read_json(pk / "pack.json") or {}).get("step_task"))
            if self.a.no_install:
                log(f"best: {pick.get('pick')} (not installed: --no-install; run again without it to install it)")
            else:
                self.need("final/install", "install")
                if self.py_run(None, argv_install(self.rel(pk), step_on)) != 0:
                    raise Stop(f"installing {pick.get('pick')} failed (see above)")
                installed = ps(pick.get("pick"))
        else:
            log("no 3b-3d stage passed its gate: the model installed by 3a (or before) stays")
        # the self-check: on only when its gate passed on this very checkpoint (selfcheck-install writes the setting
        # the server reads, settings.selfcheck, and copies the frozen table beside the installed model)
        sc = "off"
        same = bool(ssc.get("pack")) and ((installed != "none" and ps(ssc.get("pick")) == installed) or
                                          (installed == "none" and ps(ssc.get("pick")) == "installed"))
        if ssc.get("lever") == "on" and same and not self.a.no_install:
            self.need("final/selfcheck", "install")
            rc = self.py_run(None, argv_selfcheck_install(self.rel(self.at(ssc["gate"])), self.rel(self.at(ssc["pack"]))),
                             env={"OOA_SELFCHECK_PAIRS": str(self.at(ssc["table"]).resolve())})
            sc = "on" if rc == 0 and ((read_json(self.rpa / "sft" / "render_report.json") or {}).get("settings") or
                                      {}).get("selfcheck") is True else "off"
        log(f"self-check at answer time: {sc} (its gate: {ps(ssc.get('lever'))})")
        if not (self.a.no_install and pick and pick.get("pack")):
            self.mark_done("final", {"lever": installed, "pick": ps(pick.get("pick")) if pick else "", "selfcheck": sc})

    # ---- --round4: the "4one" SFT run and the plan's install rule (notes/ROUND4_FIX_PLAN.md 4b and 7)
    def round4_plan_lite(self):
        """The answer format of this round's rows: round 3's probe decision (its stamp's plan_lite) when the probe
        ran, else what the last 4jobs data step wrote (sft_render/mix_4jobs.json "plan_lite"). The 4jobs files and the
        round-4 rows are then made in that one format, so a 5one round never mixes plan-lite and full plan lines."""
        probe = read_json(self.stamp_file("probe"))
        if isinstance(probe, dict) and "plan_lite" in probe:
            return bool(probe.get("plan_lite"))
        return bool((read_json(self.sft / "mix_4jobs.json") or {}).get("plan_lite"))

    def round4(self):
        """data -> train 5one from the installed model -> the suite on the new model (2 seeds) and the installed
        model's 289 set (2 seeds, the paired reference), all with the self-check off -> the install rule -> report.
        Every step is kept (the data stamps, train_stage's trained.json, the suite's numbers tied to their pack, the
        stamp), so a run stopped for the budget continues and a finished one does nothing again. The reference pack is
        made from the model installed when round 4 began, before anything here can install: the comparison stays
        against that model. A model that passes is installed only with --round4-install: the gold set and the CPU
        short median of the plan's install rule are not measured here, so by default a pass ends as "passed, install
        on the PC" (a later run with --round4-install installs it from the kept results)."""
        a = self.a
        R = self.stage_dir(R4)
        res = self.out / R4
        done = read_json(R / "stage_done.json")
        want_install = bool(a.round4_install and not a.no_install)
        if done and not (want_install and done.get("passed") and not done.get("installed")):
            log(f"\nround 4 already done ({done.get('time')}): {done.get('decision')} ({done.get('why')}); "
                f"report: {res / 'report.json'}")
            self.pack_results()
            return 0
        R.mkdir(parents=True, exist_ok=True)
        ref = R / "pack_ref"
        if not (ref / "pack.json").exists():
            cur = installed_step(self.d8)
            self.step(f"round 4 1/5 the installed model (step {cur}): the start of 4one and the paired reference")
            self.make_pack(self.d8, ref, self.rpa / "sft", "")
            write_json(R / "start.json", {"installed_step": cur, "time": now_s()})
        start = read_json(R / "start.json") or {}
        if not read_json(R / "data.json"):
            lite = self.round4_plan_lite()
            self.step("round 4 2/5 the data: the 4jobs files in their round-4 form (wired twins, job 1 rows, depth 4, "
                      "35% stop rows, own_fix from real failures), then the round-4 rows "
                      f"(plan-lite {'on' if lite else 'off'})")
            d4 = read_json(R / "data4.json") or {}
            if not d4 or bool(d4.get("plan_lite")) != lite:
                rft = self.rpa / R4_RFT
                fails, ss = rft / "failures.jsonl", rft / "state_samples.jsonl"
                if not fails.exists():
                    log(f"no {R4_RFT}/failures.jsonl (3c did not sample): own_fix rows are code corruptions again")
                self.cool(60)
                self.need("round4/4jobs data", "data4r4", EST["data4"])
                argv = argv_data4(a.workers, lite=lite, samples=self.rel(fails) if fails.exists() else None,
                                  state_samples=self.rel(ss) if ss.exists() else None, round4=True)
                if self.py_run("data_4jobs.txt", argv, key="data4r4") != 0:
                    raise Stop("the 4jobs data step (round-4 form) stopped (see above). Run this script again to "
                               "continue it.")
                d4 = {"plan_lite": lite, "samples": fails.exists(), "state_samples": ss.exists(), "time": now_s()}
                write_json(R / "data4.json", d4)
            r4 = argv_data_round4(lite)
            made = []
            if (self.rpa / r4[0]).exists():
                self.need("round4/data", "data_r4")
                if self.py_run("data_round4.txt", r4, key="data_r4") != 0:
                    raise Stop("the round-4 data step stopped (see above). Run this script again to continue it.")
                made = round4_rows(self.rpa / R4_DATA_DIR, self.sft)
                log(f"round-4 rows in sft_render: {', '.join(made) or 'none new'}")
            else:
                log(f"{r4[0]} is not in the kit: the round-4 files (split-job rows, bookkeeping drills) are absent; "
                    "recipe 5one gives their share to the other files")
            write_json(R / "data.json", {"round4_script": (self.rpa / r4[0]).exists(), "copied": made,
                                         "plan_lite": lite, "data4": d4, "time": now_s()})
        self.step(f"round 4 3/5 training recipe {R4_RECIPE} from the installed model (step "
                  f"{start.get('installed_step')})")
        t = self.train_stage(R4, "train", R4_RECIPE, f"{self.rel(ref)}/nanochat_base")
        rep = {"time": now_s(), "recipe": R4_RECIPE, "start_step": start.get("installed_step"),
               "ref_pack": self.rel(ref), "plan_lite": (read_json(R / "data.json") or {}).get("plan_lite")}
        if t.get("no_result"):
            dec = {"install": False, "why": "no chunk beat the start model on validation"}
        else:
            sc = R4_SELFCHECK
            self.step(f"round 4 4/5 the eval suite on the 4one model (two seeds) and the installed model's 289 set "
                      f"(two seeds, the paired reference), the self-check {sc} on both")
            n1 = self.suite("round4", t["pack"], R / "train" / "suite", selfcheck=sc)
            n2 = self.seed2("round4", t["pack"], R / "train" / "suite_seed2",
                            why="the second seed (the install rule reads the mean of both runs)", selfcheck=sc)
            r1 = self.suite("round4_ref", ref, R / "ref" / "suite", PAIRED_REF_SETS, selfcheck=sc)
            r2 = self.suite("round4_ref_seed2", ref, R / "ref" / "suite_seed2", PAIRED_REF_SETS, SEED2_OFFSET,
                            selfcheck=sc)
            self.step(f"round 4 5/5 the install rule: 289 mean of 2 runs >= {R4_MIN_289}, paired composed recall CI "
                      "lower bound above 0 against the installed model")
            self.need("round4/gate", "gate")
            paired, fn = None, load_paired_delta()
            new_a = answer_runs([self.at(f) for f in answers_beside([n1, n2])])
            ref_a = answer_runs([self.at(f) for f in answers_beside([r1, r2])])
            if fn and new_a and ref_a:
                try:
                    paired = fn(new_a, ref_a, "composed", "recall")
                except Exception as e:                    # noqa: BLE001 (no paired result: nothing installs)
                    log(f"(the paired composed delta failed: {e}; without it the install rule does not pass)")
            dec = round4_decision([read_json(self.at(n1)), read_json(self.at(n2))],
                                  [read_json(self.at(r1)), read_json(self.at(r2))], paired)
            rep.update(pack=t["pack"], model=t.get("model"), numbers=[n1, n2], ref_numbers=[r1, r2],
                       new=[read_json(self.at(n1)), read_json(self.at(n2))],
                       ref=[read_json(self.at(r1)), read_json(self.at(r2))], selfcheck_scored=sc,
                       not_measured="the gold set, the CPU short median and the step path (the 289 and composed sets "
                                    "are scored with the step path off): the PC checks them before installing")
        rep.update(dec)
        installed = False
        cur_rr = read_json(self.rpa / "sft" / "render_report.json") or {}
        if dec.get("install") and not want_install:
            log(f"4one passed the install rule ({dec['why']}); not installed: the gold set and the CPU short median "
                "are not measured here. Install it on the PC after checking them (or run again with "
                "--round4-install to install it here)")
        elif dec.get("install"):
            pk = self.at(t["pack"])
            # the step path: off. No step gate ran on 4one (its sets were scored with the step path off), so the
            # installed model's step setting is not carried over to a model it was never measured on
            self.need("round4/install", "install")
            if self.py_run(None, argv_install(self.rel(pk), False)) != 0:
                raise Stop("installing the 4one model failed (see above)")
            installed = True
            rep["step_on"] = False
            # round3_suite install writes settings.selfcheck false: a self-check the old model had passed its gate
            # for is off now (its gate ran on that model, not on 4one); said here, never turned back on blindly
            if (cur_rr.get("settings") or {}).get("selfcheck") is True:
                rep["selfcheck_dropped"] = True
                log("NOTE: the model installed before had the serving self-check on; it is off for 4one (no "
                    "self-check gate ran on it). Run the selfcheck stage's gate on 4one before turning it on again")
        else:
            log(f"4one is not installed ({dec.get('why')}): the installed model stays")
        rep["installed"] = installed
        rep["decision"] = "installed" if installed else ("passed, install on the PC" if dec.get("install")
                                                         else "kept the installed model")
        write_json(res / "report.json", rep)
        write_json(R / "report.json", rep)
        log(f"\nround 4: {rep['decision']} ({rep.get('why')}); 289 mean {rep.get('s289_mean')} (installed "
            f"{rep.get('ref_s289_mean')}), composed mean {rep.get('composed_mean')} (installed "
            f"{rep.get('ref_composed_mean')}); report: {res / 'report.json'}")
        write_json(R / "stage_done.json", {"id": str(uuid.uuid4()), "stage": R4, "time": now_s(),
                                           "decision": rep["decision"], "why": rep.get("why"),
                                           "passed": bool(dec.get("install")), "installed": installed})
        self.pack_results()
        log("\nDONE (--round4).")
        return 0

    # ---- --planlite-test: is plan-lite why round 4 lost?
    def planlite_data(self, arm, lite):
        """The round-4 data with plan-lite on or off in sft_render, checked file by file (kept when it is there)."""
        d = self.stage_dir(PL) / arm
        d.mkdir(parents=True, exist_ok=True)
        if (d / "data.json").exists() and not planlite_data_problems(self.sft, lite):
            return
        rft = self.rpa / R4_RFT
        fails, ss = rft / "failures.jsonl", rft / "state_samples.jsonl"
        self.cool(60)
        self.budget.need(f"{PL}/{arm} 4jobs data", self.budget.est("planlite_data4", self.budget.est1("data4r4")))
        argv = argv_data4(self.a.workers, lite=lite, samples=self.rel(fails) if fails.exists() else None,
                          state_samples=self.rel(ss) if ss.exists() else None, round4=True)
        if self.py_run("data_4jobs.txt", argv, key="planlite_data4") != 0:
            raise Stop("the 4jobs data step stopped (see above). Run this script again to continue it.")
        out = f"train_data/{PL}/{arm}"                 # never train_data/round4: round 4's own data stays
        r4 = argv_data_round4(lite)
        r4[r4.index("--out") + 1] = out
        made = []
        if (self.rpa / r4[0]).exists():
            self.need(f"{PL}/{arm} round-4 data", "data_r4")
            if self.py_run("data_round4.txt", r4, key="data_r4") != 0:
                raise Stop("the round-4 data step stopped (see above). Run this script again to continue it.")
            made = round4_rows(self.rpa / out, self.sft)
            shutil.rmtree(self.rpa / out, ignore_errors=True)
        problems = planlite_data_problems(self.sft, lite)
        if problems:
            raise Stop(f"sft_render does not hold the {arm} data (plan-lite {'on' if lite else 'off'}), nothing is "
                       "trained on it:\n  " + "\n  ".join(problems))
        write_json(d / "data.json", {"plan_lite": lite, "copied": made, "time": now_s()})

    def planlite_score(self, name, pack, d):
        """One 289 scoring (the self-check off, as round 4 scores). -> its mode_scores."""
        d = self.stage_dir(PL) / d
        fresh = not (d / "s289.json").exists()
        if not (d / "numbers.json").exists():
            self.budget.need(f"{PL}/{name} score", self.budget.est("planlite_289", PL_SCORE_MIN))
        t0 = self.budget.clock()
        self.suite(f"{PL}_{name}", pack, d, PAIRED_REF_SETS, selfcheck=R4_SELFCHECK)
        if fresh:
            self.budget.record("planlite_289", (self.budget.clock() - t0) / 60)
        got = mode_scores(d / "s289.json")
        if not got:
            raise Stop(f"the {name} scoring left no answers ({self.rel(d)}/s289.json)")
        return got

    def planlite_test(self):
        """(0) the 4one model (when its pack is there) on the 289 set with the app code as it is now; (1, 2) for
        plan-lite on, then off: the round-4 data in that format, 500 steps of recipe 5one from the installed model
        (round 4's pack_ref; the same seed and settings, a run folder of its own), a pack, the 289 set once; (3) the
        report and verdict. Every step is kept, so a run stopped for the budget continues. Nothing is installed."""
        R, res, R4d = self.stage_dir(PL), self.out / PL, self.stage_dir(R4)
        done = read_json(R / "stage_done.json")
        if done:
            log(f"\nplan-lite test already done ({done.get('time')}): {done.get('verdict')}; report: "
                f"{res / 'report.json'}")
            self.pack_results()
            return 0
        ref = R4d / "pack_ref"
        if not (ref / "pack.json").exists():
            raise Stop(f"--planlite-test starts from round 4's copy of the installed model ({self.rel(ref)}): it is "
                       "not there. Run --round4 first (on the saved state of that run).")
        if not all((R / arm / "trained.json").exists() for arm, _lite in PL_ARMS):
            bad = planlite_unrestorable(self.sft)
            if bad:
                raise Stop("plan-lite off could not bring these base files back as rendered (no matching backup in "
                           f"sft_render/planfull_backup): {', '.join(bad)}. Nothing was changed.")
        R.mkdir(parents=True, exist_ok=True)
        rows = {}
        inst = mode_scores(R4d / "ref" / "suite" / "s289.json")
        if inst:
            rows["installed"] = inst
        four = R4d / "train" / "pack"
        if (four / "pack.json").exists():
            self.step("plan-lite test 0/3 the 4one model on the 289 set, with the app code as it is now")
            rows["4one"] = self.planlite_score("4one", four, "4one/suite")
        else:
            log(f"no {self.rel(four)}: the 4one model is not scored again")
        for n, (arm, lite) in enumerate(PL_ARMS, 1):
            self.step(f"plan-lite test {n}/3 plan-lite {'on' if lite else 'off'}: data, {PL_STEPS} steps, the 289 set")
            d = R / arm
            if not (d / "trained.json").exists():
                self.planlite_data(arm, lite)
            t = self.train_stage(PL, arm, R4_RECIPE, f"{self.rel(ref)}/nanochat_base",
                                 extra=["--steps", str(PL_STEPS), "--chunks", str(PL_CHUNKS), "--warmup-chunks", "1",
                                        "--seed", str(PL_SEED)],
                                 tag=f"{PL}-{arm}", key=f"train_chunk:{PL}",
                                 share=PL_STEPS / PL_CHUNKS / R4_CHUNK_STEPS)
            if t.get("no_result"):
                raise Stop(f"the {arm} training has no result (see its log)")
            rows[f"{arm}-{PL_STEPS}"] = self.planlite_score(arm, self.at(t["pack"]), f"{arm}/suite")
        lite, full = rows[f"lite-{PL_STEPS}"], rows[f"full-{PL_STEPS}"]
        verdict = planlite_verdict(lite, full)
        r4rep = read_json(R4d / "report.json") or {}
        rep = {"time": now_s(), "recipe": R4_RECIPE, "steps": PL_STEPS, "chunks": PL_CHUNKS, "seed": PL_SEED,
               "scores": rows, "installed_round4_runs": r4rep.get("ref_s289_runs"),
               "4one_round4_runs": r4rep.get("s289_runs"), "full_minus_lite": full["s289"] - lite["s289"],
               "full_minus_lite_fast": full["fast"][0] - lite["fast"][0], "least_margin": PL_MARGIN,
               "verdict": verdict, "installed": False}
        write_json(res / "report.json", rep)
        write_json(R / "report.json", rep)
        log(f"\n{'model':<12}{'289':>5}{'fast':>9}{'smart':>9}{'ultra':>9}")
        for name, r in rows.items():
            log(f"{name:<12}{r['s289']:>5}" + "".join(f"{r[m][0]}/{r[m][1]}".rjust(9) for m in
                                                      ("fast", "smart", "ultra")))
        if "installed" not in rows:
            log("(no round-4 scores of the installed model here)")
        log(f"verdict: {verdict} (full - lite: {rep['full_minus_lite']:+d} of 289, fast "
            f"{rep['full_minus_lite_fast']:+d}); report: {res / 'report.json'}")
        write_json(R / "stage_done.json", {"id": str(uuid.uuid4()), "stage": PL, "time": now_s(), "verdict": verdict})
        self.pack_results()
        log("\nDONE (--planlite-test).")
        return 0

    # ---- --round4-rft: the job RFT and RPO on the 4one model (notes/ROUND4_FIX_PLAN.md 4c, 4d)
    def paired_decision(self, new, ref, where):
        """round4_decision on two suite runs each (numbers.json paths) with the paired composed in-order recall delta
        of their per-request answers (s289.json beside them), as Run.round4 reads its rule."""
        self.need(f"{where}/gate", "gate")
        paired, fn = None, load_paired_delta()
        new_a = answer_runs([self.at(f) for f in answers_beside(new)])
        ref_a = answer_runs([self.at(f) for f in answers_beside(ref)])
        if fn and new_a and ref_a:
            try:
                paired = fn(new_a, ref_a, "composed", "recall")
            except Exception as e:                    # noqa: BLE001 (no paired result: the rule does not pass)
                log(f"(the paired composed delta failed: {e}; without it the rule does not pass)")
        dec = round4_decision([read_json(self.at(n)) for n in new], [read_json(self.at(n)) for n in ref], paired)
        return beginner_rule(dec, new_a, ref_a)

    def two_seeds(self, name, pack, d):
        """The suite on pack, seed 1 (every set) and seed 2 (SEED2_SETS), the self-check off as round 4 scores."""
        sc = R4_SELFCHECK
        n1 = self.suite(name, pack, d / "suite", selfcheck=sc)
        n2 = self.seed2(name, pack, d / "suite_seed2", why="the second seed (the rule reads the mean of both runs)",
                        selfcheck=sc)
        return [n1, n2]

    def round4_rft(self):
        """The job RFT (plan 4c) and, only when its model passes, RPO (4d), on the 4one model a finished --round4
        trained (its pack local_run/round3/round4/train/pack; its suite runs there are the paired reference):
        chains data -> the 4one model answers about 3,000 composed requests job by job (each job given its own earlier
        answers' variables), k = 8 at T 0.7, kept when the checker passes and in-order exact -> recipe 5rft from 4one
        -> the suite (2 seeds, self-check off) -> the rule against 4one (289 mean >= 108, paired composed recall CI
        lower bound > 0, the beginner set's mean not lower: beginner_rule) -> RPO (beta 0.1, NLL 0.2, 600 steps, dpo_pc) on the kept-or-gold vs own-failure pairs, from
        the RFT model -> the same rule against the RFT model -> report. Every step is kept (data.json, sampled.json,
        train_stage's trained.json, the suites tied to their packs, rpo.json, the stamp), so a run stopped for the
        budget continues and a finished one does nothing again; a new 4one (round 4's stamp id) starts it over.
        Nothing is installed: a pass is reported for the PC (the gold set and the CPU median are measured there)."""
        a = self.a
        R = self.stage_dir(R4RFT)
        res = self.out / R4
        r4 = read_json(self.stage_dir(R4) / "stage_done.json")
        r4rep = read_json(self.stage_dir(R4) / "report.json") or {}
        r4t = read_json(self.stage_dir(R4) / "train" / "trained.json") or {}
        if r4 and r4t.get("no_result"):            # a finished round 4 with no 4one model: nothing to start from
            return self.round4_rft_skipped(R, res, ps(r4.get("id")))
        if not (r4 and r4t.get("pack") and not r4t.get("no_result") and r4rep.get("numbers")):
            raise Stop("--round4-rft needs a finished --round4 with a trained 4one model and its scores "
                       f"({self.rel(self.stage_dir(R4))}/stage_done.json, train/trained.json and report.json numbers). "
                       "Run --round4 first (or both: --round4 --round4-rft).")
        after = ps(r4.get("id"))
        done = read_json(R / "stage_done.json")
        if done and ps(done.get("after")) == after:
            log(f"\nround 4 RFT already done ({done.get('time')}): {done.get('decision')} ({done.get('why')}); "
                f"report: {res / 'rft_report.json'}")
            self.pack_results()
            return 0
        e = read_json(R / "entered.json")
        if not e or ps(e.get("after")) != after:          # another 4one (or a first run): start over
            shutil.rmtree(R, ignore_errors=True)
            write_json(R / "entered.json", {"after": after, "time": now_s()})
        pack4 = self.rel(self.at(r4t["pack"]))
        ref = [self.rel(self.at(n)) for n in r4rep["numbers"]]
        # round 4's own rule against the installed model: when 4one did not pass it, a model that beats 4one is not
        # shown better than the installed one, so it is also judged against the installed model's round-4 runs
        r4_passed = bool(r4rep.get("install"))
        inst_ref = [self.rel(self.at(n)) for n in r4rep.get("ref_numbers") or [] if n]
        lite = bool(r4rep.get("plan_lite"))
        est = rft_estimate(self.budget, a.round4_rft_processes, a.round4_rft_minutes, gpus=max(2, self.budget.gpus))
        rep = {"time": now_s(), "start": "4one", "start_pack": pack4, "round4_stamp": after, "ref_numbers": ref,
               "recipe": R4RFT_RECIPE, "processes": a.round4_rft_processes, "k": R4RFT_K, "temperature": R4RFT_T,
               "estimate_gpu_hours_2xT4": est,
               "ultra_rows": "none: no cheap path to verified ultra outputs (about 13 calls, 24.5 s per composed "
                             "request on a T4); their 15% share went to the kept rows (sft_setup.REFINE5RFT_ULTRA)"}
        log(f"\nround 4 RFT: about {est['total_rft_only']} h on 2 T4s without RPO, {est['total_with_rpo']} h with it "
            f"(sampling capped at {a.round4_rft_minutes} min; the whole list would take "
            f"{est['sampling_whole_list']} h)")
        records = f"{R4RFT_DATA_DIR}/records/jobrft_records.jsonl"
        if not read_json(R / "data.json"):
            self.step(f"round 4 RFT 1/6 the job RFT prompts: {a.round4_rft_processes} train-tier composed requests cut "
                      "by the serving splitter (make_round4_data --chains; held-out prompts and their jobs left out)")
            argv = argv_chains(a.round4_rft_processes)
            if not (self.rpa / argv[0]).exists():
                raise Stop(f"{argv[0]} is not in the kit: the job RFT has no prompts")
            self.need("round4rft/data", "data_chain")
            if self.py_run("data_round4rft.txt", argv, key="data_chain") != 0 or not (self.rpa / records).exists():
                raise Stop("the job RFT data step stopped (see above). Run this script again to continue it.")
            write_json(R / "data.json", {"records": records, "time": now_s()})
        work = self.rpa / R4RFT_WORK
        sampled = self.rft_sample(
            R4RFT, R, work, lambda m: argv_job_rft(pack4, records, a.round4_rft_processes, m, lite=lite),
            "rft_round4.txt",
            f"round 4 RFT 2/6 the 4one model answers {a.round4_rft_processes} composed requests job by job (k "
            f"{R4RFT_K}, T {R4RFT_T}; job B given job A's own answer; at most {a.round4_rft_minutes} min in all)",
            "", full=a.round4_rft_minutes, reserve=0, audit=False)
        srep = read_json(work / "report.json") or {}
        rep["sampling"] = {k: srep.get(k) for k in ("processes", "jobs", "kept", "yield_pct", "pass_at_1", "pass_at_k",
                                                    "easy_dropped", "family_dropped", "families", "labels", "by_job",
                                                    "stopped", "dpo", "minutes")}
        dec_rft = dec_rpo = None
        if int(sampled.get("rc") or 0) != 0:
            dec_rft = {"install": False, "why": "the job RFT kept no answer"}
        else:
            self.step(f"round 4 RFT 3/6 training recipe {R4RFT_RECIPE} from the 4one model (1,200 steps at lr 0.03: "
                      "kept job answers 40%, 5one replay 60%)")
            t = self.train_stage(R4RFT, "train", R4RFT_RECIPE, f"{pack4}/nanochat_base")
            got = kept_share(read_json(self.rpa / "local_run" / f"refine{R4RFT_RECIPE}" / "state.json")
                             or read_json(self.out / f"{R4RFT}_train_state.json"))
            rep["kept_share"] = {"planned": R4RFT_KEPT_SHARE, "reached": got}
            if got is not None and got < R4RFT_KEPT_SHARE - 0.02:
                rep["kept_share"]["note"] = (f"the kept rows are {got:.1%} of the round's tokens, not "
                                             f"{R4RFT_KEPT_SHARE:.0%}: too few kept answers for the share even at "
                                             "4 reads each; the replay took the rest")
                log(f"NOTE: {rep['kept_share']['note']}")
            if t.get("no_result"):
                dec_rft = {"install": False, "why": "no chunk beat the 4one model on validation"}
            else:
                self.step("round 4 RFT 4/6 the eval suite on the RFT model (two seeds, self-check off); the 4one "
                          "model's round-4 runs are the paired reference")
                n = self.two_seeds("round4rft", t["pack"], R / "train")
                self.step(f"round 4 RFT 5/6 the rule against 4one: 289 mean of 2 runs >= {R4_MIN_289}, paired "
                          "composed recall CI lower bound above 0, beginner set not lower")
                dec_rft = self.paired_decision(n, ref, "round4rft")
                rep["rft"] = dict(dec_rft, pack=t["pack"], model=t.get("model"), numbers=n,
                                  new=[read_json(self.at(x)) for x in n])
                if dec_rft.get("install") and not r4_passed:
                    rep["rft_vs_installed"] = self.vs_installed(n, inst_ref, "round4rft/installed")
                if dec_rft.get("install"):
                    dec_rpo = self.round4_rpo(R, t, n, work)
                    rep["rpo"] = dec_rpo
                    if dec_rpo.get("install") and not r4_passed:
                        rep["rpo_vs_installed"] = self.vs_installed(dec_rpo.get("numbers") or [], inst_ref,
                                                                    "round4rft/RPO installed")
                else:
                    log(f"the RFT model did not pass ({dec_rft.get('why')}): no RPO (plan 4d runs only on a gain)")
        rep.setdefault("rft", dec_rft)
        rft_ok, rpo_ok = bool(dec_rft.get("install")), bool(dec_rpo and dec_rpo.get("install"))
        # an install candidate passed the rule against 4one AND (4one passed round 4's rule against the installed
        # model, or it passed that rule itself against the installed model's round-4 runs)
        rft_cand = rft_ok and (r4_passed or bool((rep.get("rft_vs_installed") or {}).get("install")))
        rpo_cand = rpo_ok and (r4_passed or bool((rep.get("rpo_vs_installed") or {}).get("install")))
        rep["round4_passed"] = r4_passed
        rep["pick"] = "rpo" if rpo_cand else "rft" if rft_cand else "4one"
        best = "RPO" if rpo_ok else "RFT" if rft_ok else None
        rep["decision"] = ("RPO passed, install on the PC" if rpo_cand else
                           "RFT passed, install on the PC" if rft_cand else
                           f"{best} better than 4one; not an install candidate" if best else "kept the 4one model")
        rep["why"] = (f"RFT: {dec_rft.get('why')}" + (f"; RPO: {dec_rpo.get('why')}" if dec_rpo else
                                                       "; RPO not run" if not rft_ok else ""))
        if best and not r4_passed:
            vi = rep.get("rpo_vs_installed" if rpo_ok else "rft_vs_installed") or {}
            rep["why"] += (f"; 4one did not pass round 4's rule, so against the installed model: "
                           f"{best} {vi.get('why') or 'not judged'}")
            if rpo_ok and not rpo_cand and rft_cand:
                rep["why"] += f"; RFT against the installed model: {(rep.get('rft_vs_installed') or {}).get('why')}"
        rep["pick_pack"] = (dec_rpo.get("pack") if rpo_cand else (rep.get("rft") or {}).get("pack") if rft_cand
                            else pack4)
        rep["installed"] = False
        rep["not_measured"] = ("the gold set, the CPU short median and the step path: the PC checks them before "
                               "installing the picked pack")
        write_json(res / "rft_report.json", rep)
        write_json(R / "report.json", rep)
        log(f"\nround 4 RFT: {rep['decision']} ({rep['why']}); report: {res / 'rft_report.json'}")
        write_json(R / "stage_done.json", {"id": str(uuid.uuid4()), "stage": R4RFT, "after": after, "time": now_s(),
                                           "decision": rep["decision"], "why": rep["why"], "pick": rep["pick"],
                                           "rft_passed": rft_ok, "rpo_passed": rpo_ok,
                                           "install_candidate": bool(rft_cand or rpo_cand)})
        self.pack_results()
        log("\nDONE (--round4-rft).")
        return 0

    def vs_installed(self, numbers, inst_ref, where):
        """Round 4's rule for a model that beat 4one when 4one itself did not pass against the installed model: the
        same paired_decision against the installed model's round-4 suite runs (its ref_numbers, the 289 set's two
        seeds, whose per-request answers round 4's own paired delta read)."""
        if not numbers or not inst_ref:
            return {"install": False, "why": "no installed-model runs in round 4's report: not judged against it"}
        return self.paired_decision(numbers, inst_ref, where)

    def round4_rft_skipped(self, R, res, after):
        """A finished round 4 whose 4one training had no result: the RFT has no model to start from. Ended (its
        stamp names this round 4), so a --round4 --round4-rft session finishes instead of stopping every run."""
        done = read_json(R / "stage_done.json")
        if not (done and ps(done.get("after")) == after):
            shutil.rmtree(R, ignore_errors=True)
            rep = {"time": now_s(), "round4_stamp": after, "pick": "none", "installed": False,
                   "decision": "skipped: 4one has no model",
                   "why": "round 4's 4one training had no result (no chunk beat the start model on validation)"}
            write_json(res / "rft_report.json", rep)
            write_json(R / "report.json", rep)
            write_json(R / "stage_done.json", {"id": str(uuid.uuid4()), "stage": R4RFT, "after": after,
                                               "time": now_s(), "decision": rep["decision"], "why": rep["why"],
                                               "pick": "none", "rft_passed": False, "rpo_passed": False,
                                               "install_candidate": False})
            done = read_json(R / "stage_done.json")
        log(f"\nround 4 RFT: {done.get('decision')} ({done.get('why')}); report: {res / 'rft_report.json'}")
        self.pack_results()
        return 0

    def round4_rpo(self, R, t, rft_numbers, work):
        """Plan 4d on the RFT model that passed: dpo_pc (beta 0.1, NLL 0.2, 600 steps; resumable, stopped for the
        budget only right after a resume checkpoint) on the job RFT's pairs, its pack, the suite (2 seeds) and the
        same rule against the RFT model. -> its decision dict (kept in R/rpo.json once made)."""
        P = R / "rpo"
        got = read_json(P / "rpo.json")
        if got:
            return got
        pairs = work / "dpo_pairs.jsonl"
        if not pairs.exists() or not pairs.stat().st_size:
            write_json(P / "rpo.json", {"install": False, "why": "no RPO pairs (no labelled own failure)"})
            return read_json(P / "rpo.json")
        self.step(f"round 4 RFT 6/6 RPO from the RFT model (beta {RPO_BETA}, NLL {RPO_NLL}, {RPO_STEPS} steps): kept "
                  "or gold answers over the model's own dropped-clause, format-swap and missing-glue answers")
        dwork = P / "dpo"
        if not (P / "pack" / "pack.json").exists():
            started = P / "started.json"
            restart = not started.exists()
            has_resume = (dwork / "resume" / "state.json").exists()
            self.budget.need("round4rft/RPO", EST["dpo_resume"] if has_resume else self.budget.est("dpo"))
            if restart:
                write_json(started, {"time": now_s()})
            argv = argv_dpo(f"{self.rel(self.at(t['pack']))}/nanochat_base", self.rel(pairs), self.rel(dwork),
                            restart) + rpo_extra()
            self.cool(120)
            rc = self.py_run("dpo_round4rft.txt", argv, watch=DpoWatch(self.budget, dwork),
                             key=None if has_resume else "dpo")
            if rc == KILLED:
                raise BudgetStop("round4rft/RPO")
            if rc != 0:
                raise Stop(f"RPO stopped (exit {rc}). Run this script again to continue it.")
            self.make_pack(dwork / "out" / "chatsft_checkpoints" / "d8", P / "pack", "", dwork / "out" / "tokenizer")
        n = self.two_seeds("round4rpo", P / "pack", P)
        dec = self.paired_decision(n, rft_numbers, "round4rft/RPO")
        dec.update(pack=self.rel(P / "pack"), numbers=n, new=[read_json(self.at(x)) for x in n],
                   dpo_report=read_json(dwork / "dpo_report.json"))
        write_json(P / "rpo.json", dec)
        return read_json(P / "rpo.json")

    # ---- the whole run
    def run(self):
        self.setup()
        self.backup_and_kit()
        self.old_kit_stamps()
        if self.a.planlite_test:
            if self.a.round4 or self.a.round4_rft or self.a.code_check or self.a.redo:
                raise Stop("--planlite-test is a run of its own: give it without --round4, --round4-rft, --code-check "
                           "or --redo")
            return self.planlite_test()
        self.redo()
        if self.a.code_check and (self.a.round4 or self.a.round4_rft):
            raise Stop("--code-check and --round4 are two separate runs: give one of them")
        if self.a.code_check:
            return self.code_check()
        if self.a.round4 or self.a.round4_rft:
            rc = self.round4() if self.a.round4 else 0
            return self.round4_rft() if self.a.round4_rft and rc == 0 else rc
        if not self.stage_3a():
            return 0
        self.stage_audit()
        self.stage_probes()
        self.stage_probe()
        probe = self.stage_done("probe")
        self.stage_3b(probe)
        s3b = self.stage_done("3b")
        self.stage_3c(probe, s3b)
        s3c = self.stage_done("3c")
        self.stage_3c2(probe, s3b, s3c)
        s3c2 = self.stage_done("3c2")
        self.stage_3d(s3b, s3c, s3c2)
        s3d = self.stage_done("3d")
        self.stage_selfcheck(s3d)
        ssc = self.stage_done("selfcheck")
        self.stage_final(s3b, ssc)
        self.pack_results()
        if self.a.until and self.a.until != "final":
            log(f"\nstopped after stage {self.a.until} (--until). Run without --until to continue.")
        else:
            log("\nDONE.")
        self.summary()
        return 0

    def summary(self):
        for s in STAGES:
            x = self.stage_done(s)
            log(f"  {s:<9} " + (f"done ({x.get('lever') or 'ok'})" if x else "not done"))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help='the folder that holds "rpa model" (the v7 folder)')
    ap.add_argument("--out", default="", help="round3_results (default: next to --root)")
    ap.add_argument("--backup", default="", help="d8_backup_before_round3 (default: next to --root)")
    ap.add_argument("--kit", default="", help='the folder that holds the kit\'s "rpa model" (default: the one this '
                    'file is in); its files are copied into ROOT first')
    ap.add_argument("--python", default="", help="the Python for the steps (default: this one)")
    ap.add_argument("--my-requests", default="", help="my_requests.jsonl (default: next to the kit or ROOT)")
    ap.add_argument("--skip-train", action="store_true", help="3a: only the split test and the report")
    ap.add_argument("--no-install", action="store_true", help="score only: never install a model")
    ap.add_argument("--restart", action="store_true", help="throw a finished 3a run away and train a new one")
    ap.add_argument("--redo", default="", choices=[""] + STAGES, help="redo this stage and the ones after it (once)")
    ap.add_argument("--until", default="", choices=[""] + STAGES, help="stop after this stage")
    ap.add_argument("--skip-split-test", action="store_true")
    ap.add_argument("--code-check", action="store_true", help="score only: the installed model with the serving code "
                    "now (long requests job by job, then the 289 set once); about 2-3 h on two T4s, nothing trained")
    ap.add_argument("--round4", action="store_true", help="round 4 (notes/ROUND4_FIX_PLAN.md 4b, 7) instead of the "
                    "round-3 stages: the round-4 data, recipe 5one from the installed model, the suite (2 seeds) and "
                    "the install rule; about 25 GPU h on two T4s; report in round3_results/round4/report.json")
    ap.add_argument("--round4-install", action="store_true", help="--round4: install the 4one model here when it "
                    "passes the rule (default: a pass is left for the PC, which checks the gold set and the CPU "
                    "median first); with a finished round 4 that passed, installs it without scoring again")
    ap.add_argument("--round4-rft", action="store_true", help="after a finished --round4 (or with it): the job RFT on "
                    "the 4one model (notes/ROUND4_FIX_PLAN.md 4c; recipe 5rft) and, only when it passes the rule "
                    "against 4one, RPO (4d); report in round3_results/round4/rft_report.json; nothing is installed")
    ap.add_argument("--planlite-test", action="store_true", help="after round 4, instead of the stages: recipe 5one "
                    "for 500 steps with plan-lite on and off, each scored once on the 289 set (and the 4one model once "
                    "more); nothing is installed; report in round3_results/planlite/report.json")
    ap.add_argument("--round4-rft-processes", type=int, default=R4RFT_PROCESSES, help="--round4-rft: composed "
                    "requests the 4one model answers job by job")
    ap.add_argument("--round4-rft-minutes", type=int, default=R4RFT_MINUTES, help="--round4-rft: sampling minutes in "
                    "all (split over sessions; what is answered by then is used)")
    ap.add_argument("--split-minutes", type=int, default=120)
    ap.add_argument("--margin", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2, help="CPU processes for the data steps and scoring")
    ap.add_argument("--suite-minutes", type=int, default=600)
    ap.add_argument("--rft-prompts", type=int, default=6000)
    ap.add_argument("--rft-minutes", type=int, default=180)
    ap.add_argument("--rft-iters", type=int, default=1, help="3c2: extra 3c rounds at most (each only on its gates; "
                    f"0: none, at most {MAX_EXTRA_ROUNDS})")
    ap.add_argument("--skip-ultra", action="store_true", help="probes: not the jobs-forced-to-ultra composed scoring")
    ap.add_argument("--skip-selfcheck", action="store_true", help="no self-check install gate (it stays off)")
    ap.add_argument("--force-selfcheck", action="store_true", help="run the self-check install gate even when the "
                    "probes stage's retry offline probe said kill (normally skipped then)")
    ap.add_argument("--allow-cpu", "--cpu-only", dest="allow_cpu", action="store_true",
                    help="no GPU: everything on the CPU (train_pc --allow-cpu)")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"],
                    help="OOA_DTYPE / NANOCHAT_DTYPE for the steps (auto: float32 on a GPU without bfloat16)")
    ap.add_argument("--hours", type=float, default=None, help="time budget of this session (exit 3 when it ends)")
    ap.add_argument("--reserve-minutes", type=float, default=10, help="kept back from --hours (packing, saving)")
    ap.add_argument("--gpus", default="auto", type=gpus_arg,
                    help="GPUs the steps use: auto (every working GPU, at most 2) or N; one: exactly as on the PC")
    ap.add_argument("--cool", action="store_true", help="the PC kit's safe-mode cool-down pauses (off here)")
    ap.add_argument("--wheels", default="", help="a folder of wheel files: missing modules are installed from it "
                    "(pip --no-index)")
    return ap



# rustbpe is imported by nanochat/tokenizer.py but used only to TRAIN a new tokenizer, which round 3 never does (the
# tokenizer is in the kit; inference uses tiktoken). When no wheel can be installed (no internet, or the kit's wheels
# are for another Python), a stand-in module lets the import work and fails clearly if anything ever trains one.
RUSTBPE_STUB = ("\"\"\"Stand-in for rustbpe (round 3 never trains a tokenizer; inference uses tiktoken).\"\"\"\n\n\n"
                "class Tokenizer:\n"
                "    def __init__(self, *a, **k):\n"
                "        raise RuntimeError('rustbpe stand-in: training a tokenizer needs the real rustbpe package')\n")


def stub_rustbpe():
    """Write the rustbpe stand-in into this Python's site-packages. -> True when written."""
    import sysconfig
    for key in ("purelib", "platlib"):
        d = sysconfig.get_paths().get(key)
        try:
            if d and os.path.isdir(d) and not os.path.exists(os.path.join(d, "rustbpe")):
                with open(os.path.join(d, "rustbpe.py"), "w", encoding="utf-8") as f:
                    f.write(RUSTBPE_STUB)
                importlib.invalidate_caches()
                return True
        except OSError:
            continue
    return False


def ensure_modules(rpa, wheels, py=None):
    gone = missing_modules(rpa)
    if gone and wheels:
        log(f"installing {', '.join(gone)} from {wheels} (no internet needed)")
        subprocess.run([py or sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(wheels)] + gone)
        importlib.invalidate_caches()
        gone = missing_modules(rpa)
    if "rustbpe" in gone and stub_rustbpe():
        log("rustbpe could not be installed: using a stand-in (only needed to train a tokenizer; round 3 never does)")
        gone = missing_modules(rpa)
    if gone:
        raise Stop("Python modules missing: " + ", ".join(gone) + ". Put their wheel files (.whl) in the kit dataset "
                   "and run again with --wheels <that folder>, or turn the notebook's internet on and pip install "
                   "them.")


def main(argv=None, exec_fn=real_exec, clock=time.time, gpu=None, here=None, check_modules=True, gpu_check=None):
    a = build_parser().parse_args(argv)
    if exec_fn is real_exec and os.name == "posix" and threading.current_thread() is threading.main_thread():
        import signal
        signal.signal(signal.SIGTERM, on_sigterm)
    r = None
    try:
        r = Run(a, exec_fn=exec_fn, clock=clock, gpu=gpu, here=here, gpu_check=gpu_check)
        if check_modules:
            ensure_modules(r.rpa, a.wheels, a.python or None)
        return r.run()
    except BudgetStop as e:
        try:
            if r is not None:
                r.pack_results()
        except Exception as e2:                       # the stop message matters more than the zip
            log(f"(packing the report failed: {e2})")
        log(f"\nSTOPPED: {e}")
        return e.code
    except Stop as e:
        log(f"\nSTOPPED: {e}")
        return e.code


if __name__ == "__main__":
    sys.exit(main())
