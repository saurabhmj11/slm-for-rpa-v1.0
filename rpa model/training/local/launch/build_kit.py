"""Build a laptop kit: its script + read-me + the code files the laptop's v7 folder needs, under "rpa model/" (the
script copies them over the v7 folder; the laptop keeps its own model, data and catalog).

    python training/local/launch/build_kit.py OUT_DIR            round2d_kit.zip (RUN_LAUNCH.ps1, READ_ME_FIRST.txt)
    python training/local/launch/build_kit.py OUT_DIR --round 2e round2e_kit.zip (RUN_ROUND2E.ps1, READ_ME_2E.txt)
    python training/local/launch/build_kit.py OUT_DIR --round 2e2 round2e2_kit.zip (RUN_ROUND2E2.ps1, READ_ME_2E2.txt)
    python training/local/launch/build_kit.py OUT_DIR --round split split_kit.zip (RUN_SPLIT.ps1, READ_ME_SPLIT.txt)
    python training/local/launch/build_kit.py OUT_DIR --round speed  speed_kit.zip (RUN_SPEED.ps1, READ_ME_SPEED.txt)
    python training/local/launch/build_kit.py OUT_DIR --round round3 round3_kit.zip (RUN_ROUND3.ps1, READ_ME_ROUND3.txt;
                                                                 Kaggle: PACK_FOR_KAGGLE.ps1, READ_ME_KAGGLE.txt,
                                                                 round3_kaggle.ipynb)
    python training/local/launch/build_kit.py OUT_DIR --round round4lap round4lap_kit.zip (RUN_LAPTOP4.ps1,
                                                                 READ_ME_LAPTOP4.txt, SETUP_PC.ps1)

Only code, the action graph and the composed test requests go in: no model, no training data, no catalog, no tests' fixtures, no caches."""
import sys, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RPA = HERE.parent.parent.parent
CODE = [("serving", "*.py"), ("assistant", "*.py"),
        ("assistant/static", "*"), ("training", "*.py"), ("training/dataflow_families", "*.py"),
        ("training/local", "*.py"), ("training/pretrain", "*.py"), ("eval", "*.py")]
FILES = ["data/action_graph.json", "eval/compose_requests.jsonl"]
SKIP = ("__pycache__",)


def files():
    seen = set()
    for d, pat in CODE:
        for p in sorted((RPA / d).glob(pat)):
            if p.is_file() and not any(s in p.parts for s in SKIP) and p not in seen:
                seen.add(p)
                yield p
    for f in FILES:
        p = RPA / f
        if not p.exists():
            raise SystemExit(f"missing {p}: build it first (python training/action_graph.py ...)")
        yield p


def crlf(b):
    return b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


KITS = {"2d": ("round2d_kit", ("RUN_LAUNCH.ps1", "READ_ME_FIRST.txt")),
        "2e": ("round2e_kit", ("RUN_ROUND2E.ps1", "READ_ME_2E.txt")),
        "rft": ("rft_kit", ("RUN_RFT.ps1", "READ_ME_RFT.txt")),
        "oracle": ("oracle_kit", ("RUN_ORACLE.ps1", "READ_ME_ORACLE.txt")),
        "all": ("all_kit", ("RUN_ALL.ps1", "READ_ME_ALL.txt")),
        "2e2": ("round2e2_kit", ("RUN_ROUND2E2.ps1", "READ_ME_2E2.txt")),
        "split": ("split_kit", ("RUN_SPLIT.ps1", "READ_ME_SPLIT.txt")),
        # round 3 on the PC, or on Kaggle (PACK_FOR_KAGGLE.ps1 packs the v7 folder; the notebook runs round3_run.py)
        "round3": ("round3_kit", ("RUN_ROUND3.ps1", "READ_ME_ROUND3.txt", "SETUP_PC.ps1", "PACK_FOR_KAGGLE.ps1",
                                  "READ_ME_KAGGLE.txt", "round3_kaggle.ipynb")),
        # CPU speed test: baseline / threads / int8 / lookup / all, same-answer share, optional 289 score
        "speed": ("speed_kit", ("RUN_SPEED.ps1", "READ_ME_SPEED.txt")),
        # round 4 on the laptop: serving old vs new, weight merges, CPU speed (laptop_round4.py); nothing trained
        "round4lap": ("round4lap_kit", ("RUN_LAPTOP4.ps1", "READ_ME_LAPTOP4.txt", "SETUP_PC.ps1"))}
# modules a kit's data step runs: a kit without them would fail hours into the run
NEEDS = {"all": ["training/local/model_check.py", "training/local/make_rft_data.py", "training/rl_setup.py", "training/local/oracle_check.py",
                 "training/dataflow_families/glue_drills.py", "training/dataflow_families/nearmiss_drills.py",
                 "training/reword.py", "training/compose_flows.py", "training/local/make_round2e_data.py",
                 "training/gen_fix.py", "training/render_dataflow.py", "training/diversity_check.py",
                 "training/data_engine.py", "eval/compose_requests.jsonl"],
         "2e2": ["training/dataflow_families/glue_drills.py", "training/dataflow_families/nearmiss_drills.py",
                 "training/reword.py", "training/compose_flows.py", "training/local/make_round2e_data.py",
                 "training/gen_dataflow.py", "training/gen_fix.py", "training/render_dataflow.py",
                 "training/diversity_check.py", "training/data_engine.py"],
         "oracle": ["training/local/oracle_check.py", "training/local/eval_pc.py", "serving/ooa_server.py",
                    "assistant/model_backend.py", "eval/beginner_score.py", "eval/compose_requests.jsonl"],
         "split": ["training/local/score_split.py", "serving/request_split.py", "training/local/eval_pc.py",
                   "serving/ooa_server.py", "assistant/model_backend.py", "eval/beginner_score.py",
                   "eval/compose_requests.jsonl"],
         # round 3: the jobs data, its render, the recipe, the split flag at install and the split test (3a), then the
         # round-4 plan built in: reward audit, 4jobs data (G1-G4), stage packs and eval suite, gates, strict keep,
         # own-fix rows, DPO (test_round3_kit.py checks every module the kit script reaches is in the kit)
         "round3": ["training/make_jobs_data.py", "training/local/make_round3_data.py", "training/render_dataflow.py",
                    "training/ooa_format.py", "training/sft_setup.py", "training/local/train_pc.py",
                    "training/local/eval_pc.py", "training/local/score_split.py", "serving/request_split.py",
                    "serving/ooa_server.py", "assistant/model_backend.py", "eval/beginner_score.py",
                    "eval/compose_requests.jsonl",
                    "training/reward_v4.py", "training/ooa_reward.py", "training/local/reward_audit.py",
                    "training/wire_flows.py", "training/request_grammar.py", "training/reword.py",
                    "training/make_state_rows.py", "training/make_own_fix.py", "training/gen_fix.py",
                    "training/compose_flows.py", "training/rl_setup.py", "training/local/make_rft_data.py",
                    "training/local/dpo_pc.py", "training/local/round3_gate.py", "training/local/round3_suite.py",
                    "training/local/make_big_dataflow.py", "training/dataflow_families/glue_drills.py",
                    "training/local/round3_run.py",
                    "training/local/kaggle_round3.py", "training/local/pack_for_kaggle.py",
                    # the recursive plan (notes/RECURSIVE_PLAN.md): second-job pair drills (4jobs data), the probes
                    # stage (retry offline probe, its probe pair table, the G0 logit lens and the action probe)
                    "training/pair2_drills.py", "training/local/selfcheck_offline.py",
                    "training/build_selfcheck_pairs.py", "training/local/loop_probe.py",
                    "training/local/action_tf_probe.py", "training/retrieval.py",
                    # the loop (stage 3c2: loop stats, the probe set) and the self-check (stage selfcheck, final)
                    "training/local/rft_loop.py", "serving/self_check.py",
                    # two GPUs (Kaggle T4 x2): train_pc's chunk launcher / optimizer choice, the scorers' sharding
                    "training/sft_chunks.py", "training/local/gpu_shards.py"],
         "speed": ["training/local/bench_speed.py", "training/local/eval_pc.py", "training/local/gpu_shards.py",
                   "serving/ooa_server.py", "serving/request_split.py", "serving/step_builder.py",
                   "assistant/model_backend.py", "assistant/constrained.py", "assistant/quantize.py",
                   "eval/beginner_score.py", "eval/compose_requests.jsonl"],
         "round4lap": ["training/local/laptop_round4.py", "training/local/merge_weights.py",
                       "training/local/round3_suite.py", "training/local/round3_gate.py", "training/local/eval_pc.py",
                       "training/local/gpu_shards.py", "training/local/bench_speed.py",
                       "training/local/kaggle_round3.py", "training/local/pack_for_kaggle.py", "training/repair.py",
                       "training/flow_refine.py", "serving/ooa_server.py", "serving/request_split.py",
                       "assistant/model_backend.py", "assistant/constrained.py", "assistant/quantize.py",
                       "eval/beginner_score.py", "eval/compose_requests.jsonl"],
         "rft": ["training/local/make_rft_data.py", "training/rl_setup.py", "training/local/eval_pc.py",
                 "assistant/model_backend.py", "serving/ooa_server.py", "eval/beginner_score.py"]}


def main(argv):
    argv = list(argv)
    rnd = "2d"
    if "--round" in argv:
        k = argv.index("--round")
        if k + 1 >= len(argv) or argv[k + 1] not in KITS:
            raise SystemExit(f"--round needs one of: {', '.join(KITS)}")
        rnd = argv[k + 1]
        del argv[k:k + 2]
    name, docs = KITS[rnd]
    out = Path(argv[0] if argv else ".").resolve()
    out.mkdir(parents=True, exist_ok=True)
    z = out / f"{name}.zip"
    n = 0
    put = {p.relative_to(RPA).as_posix() for p in files()}
    missing = [f for f in NEEDS.get(rnd, []) if f not in put]
    if missing:
        raise SystemExit(f"the {rnd} kit needs: {', '.join(missing)}")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for doc in docs:                                              # Windows line endings for PowerShell / Notepad
            b = (HERE / doc).read_bytes()
            zf.writestr(f"{name}/{doc}", b if doc.endswith(".ipynb") else crlf(b))
        for p in files():
            zf.write(p, f"{name}/rpa model/{p.relative_to(RPA).as_posix()}")
            n += 1
    print(f"{z} ({z.stat().st_size / 1e6:.1f} MB, {n} code files)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
