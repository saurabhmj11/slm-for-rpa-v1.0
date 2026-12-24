# Round 4 plan: whole-flow skill and speed

Status: proposal (2026-12-18). Inputs: round 3 stage 3b results (round3_results_2), a verified audit of the 131 failed composed requests, four checked research lenses (data, serving and speed, weights and recipe, evaluation), and three candidate plans judged against each other. Note: notes/ROUND_4_PLAN.md is the plan round 3 ran; this file is the next round.

**How the three candidates scored** (1-10, higher is better; for cost and risk, higher means cheaper or safer)

| Plan | Composed gain | Latency toward 3 s CPU | Cost | Risk | Evidence | Kept from it |
|---|---|---|---|---|---|---|
| 1. Data and weights first | 7 | 5 | 5 | 5 | 7 | Data rebuild, loss weights, generation-based chunk selector |
| 2. Serving first | 6 | 8 | 9 | 8 | 8 | Order of work, fast split jobs, repair pass, paired gates |
| 3. Self-improvement loop | 8 (long run) | 6 | 4 | 4 | 6 | Job-level RFT using the model's own job-A output |

Plan 2 has the best order: measure, fix cheap serving faults, then train. Plan 1 has the right data. Plan 3 adds the right training unit, but its weekly loop should only start after one round shows it pays.

## 1. What went wrong in round 3

- **The mix trained the wrong task.** In 3b, wired rows took 33.8% of tokens and state rows 21.8% (kaggle_run_log.txt:1858-1859). The whole composed-flow files were held at 0.01 views (sft_setup.py:946-959, `REFINE4_REPLAY = 0.01` at :959). Wired rows have job B read job A's data. The composed benchmark has two independent jobs (make_jobs_data.py:15-16). Wired job exact went from 0% to 62%, but composed went from 20.5 to 19 of 150.
- **Wired rows taught job B to skip its own read.** A head link deletes B's opening csv/read, excel open/close or file/list (wire_flows.py:219-245, :421-438). 456 of 724 links are head links. Serving hands every earlier variable to each job (ooa_server.py:1584), so on independent requests B drops its read: csv/read is missed in 17 of 40 cases per arm.
- **Per-job skill on composed wording is low.** With the gold split given, 3b gets 18/149, about 0.35 per job. So splitting is not the bottleneck. The 62% wired score uses gold upstream variables and same-generator rows (make_rft_data.py:621-631), so errors never compound there.
- **Errors come from free generation, not fit.** Teacher-forced top-1 is 0.996 (log:335), but free-running in-order recall is about 0.71. Validation bpb (0.0224 to 0.0149) measures template fit.
- **Miss types (131 failures):** dropped clause 48, wrong format word 44, missing bookkeeping glue 25, over-built 8, scorer strictness 6. email/disconnect appears 0 times in 720 wired rows (email/send appears 754 times).
- **The step path was killed for the wrong reason.** 99 of 150 runs built 2 blocks and failed at block 3, because the model did not say "All parts done." At ooa_server.py:1659-1660 a failed block returns `fail()` and throws away the blocks already built. Stop rows are only 15% of state rows.
- **The gates could not see any of this.** Bootstrap CI for 19/150 is [11, 27]. The count bars `GO_COMPOSED, KILL_COMPOSED = 30, 23` (round3_gate.py:227-228) sit inside that noise. The 289 bars (77/80) are far below 102, so they guard nothing. 3b is 8.5 points under the installed 3jobs model on 289 (110.5), and no gate flagged it.

## 2. Why the model lags

- 149 of 150 composed requests run in ultra mode: median 13 calls, 24.5 s, p90 49.2 s on a T4 GPU. A CPU is several times slower.
- **Mode stacking.** After the rule split, each job is re-routed with the request's mode (ooa_server.py:1584). `choose_mode` sends 5+ clauses or 60+ words to ultra (:224, :243). Ultra runs best-of-4, the understander, plan-in-parts, fixer rounds, the step builder and the critic.
- **Ultra stages lose actions.** Parts are rebuilt only from plan lines (ooa_format.py:1428-1449), so unplanned glue is lost. The step builder prompts from one sentence (step_builder.py:1022) and wins ties (:1246-1255). The critic appends clauses after the flow (ooa_server.py:1442-1444).
- **Fast decoding is off.** Batched deadline calls skip prompt-lookup (ooa_server.py:1026). Lookup is off by default and conflicts with int8 (assistant/constrained.py:284, :301-302).
- **Answers are long.** About 1k tokens per job of full flow JSON. Complex requests took 16 s median on a 4-core CPU (docs/ROUND2_QUALITY.md:17).
- **CPU quality is unmeasured.** All scores use OOA_STEADY with no time limits (round3_suite.py:531). On CPU, `SPLIT_SHARE = 0.75` and `MIN_JOB_SECONDS = 8.0` (ooa_server.py:267-268) will cut jobs.

## 3. What is missing

- **Data:** independent-job rows in serving shape and composed wording; contrastive twins where B keeps its own read; job-1 rows (`FIRST_SHARE = 0.0`, wire_flows.py:54); depth 4 (`DEPTHS_TRAIN` is 2 and 3 only, :52); bookkeeping glue; real own failures (own_fix is 6000 corrupted rows and 0 own, manifest:104-105).
- **Objective:** a sequence-level signal from the model's own samples. RFT rows (177) were read 0 times. The loss is also uniform over tokens (chat_sft.py:285-290).
- **Evaluation:** paired tests, per-job and intent-level scoring, a hand-typed gold set (eval/gold_requests.jsonl does not exist), a CPU gate, and a plan-token probe. The current probe scores only flow JSON after "Flow:" (action_tf_probe.py:18-21), where every action id is already copied from the plan.

## 4. The fix: weights

**4a. Merge first (evaluation only).** 2e2, 3jobs@20000 and 3b share the step-18000 parent. Score uniform and weighted averages of {2e2, 3jobs, 3b final}, plus 3b chunks 4-6. Keep a merge only if paired 289 is at least 108 and composed recall is not worse than 3jobs. The best merge seeds SFT.

**4b. SFT run "4one".** It starts from the best merge.
- 2,500 steps × 32,768 tokens (82M tokens, about 1.1 passes, about 4.4 GPU h).
- Peak lr multiplier 0.05 (3jobs at 0.04 had the best 289 score). Linear warmup over 150 steps, linear decay to 0. Window 4096. Save the optimizer state.
- Loss weights in `patch_chat_sft` (sft_setup.py:669), using `loss_reduction` (gpt.py:459): w=3 on plan-line action ids and on the token after each plan line (the plan-end decision), w=2 on glue actions, w=1 elsewhere. Compute `(ce*w).sum()/w.sum()`. Gain is uncertain, because high-loss tokens already dominate the gradient.
- Gold dropout depends on the row: 0.5 on composed rows and rows with 6+ actions, 0.2 elsewhere. Keep the 0.2 default (ooa_format.py:2597); the reasons for it are at :2588-2594.
- Keep `keep_best=False` (test_recipe_4jobs.py:175). Add a selector that greedily decodes 100 val-tier composed requests per chunk in fast mode and scores in-order recall plus exact.
- Write an explicit REFINE5 table like `REFINE3_ROUNDS` (sft_setup.py:934) so no file falls into the 1% replay. Hash-exclude the 100 held-out pairs.

| Data (token share) | Share | Change |
|---|---|---|
| Whole composed flows: compose2e2, compose, dataflow_big, glue2e | 20% | up from about 3% |
| Split-job rows (new): one clause from the serving splitter, composed wording, 30% with irrelevant earlier variables | 18% | new |
| Base singles | 18% | |
| wired_jobs + 1:1 twins (B keeps its read), `FIRST_SHARE` 0.3, depth 4 at 15% | 15% | down from 34% |
| 3jobs replay (jobs/split rows) | 8% | protects short skill |
| pairdrill + nearmiss2e (csv/xlsx/json, pdf text vs tables, merge vs join) | 5% | up from 1.6% |
| decomposition + long_train | 4% | |
| own_fix from real 3b failures | 4% | replaces corrupted rows |
| Bookkeeping drills (connect/disconnect, open/save/close, list add/size, to/from_records) | 3% | new |
| State rows, 35% of them stop rows | 3% | down from 22% |
| Other replay | 2% | |

Also widen the format phrase banks to 10+ wordings with no overlap between actions (dataflow_families/tables.py:280-307).

**4c. Job-level RFT (week 2).** Cut about 3,000 train-tier composed requests with the serving splitter. Give job B the model's own job-A output, not the gold variables. Sample k=8 at T=0.7. Keep only answers the checker passes that are also in-order exact. Cap easy rows (`cap_easy`, make_rft_data.py:395) and each family at 2%. Expect a 30-45% yield. Then run 1,200 steps at lr 0.03: 25% kept rows, 15% verified ultra outputs rewritten as single fast calls, 60% replay of the 4b mix.

**4d. RPO (only if RFT gains).** β 0.1, NLL 0.2, 600 steps. Chosen: gold or kept samples. Rejected: the model's own dropped-clause, format-swap and missing-glue outputs.

Everything uses own weights and own outputs. No architecture change: no row exceeded the window (log:145), and the size stays at 16x576.

## 5. The fix: answer path and speed

1. **Split jobs run in fast mode.** `_split_run` (ooa_server.py:1551) runs each job with `mode='fast'`, plus at most one retry. The retry fires on a checker failure or on `uncovered_clauses` (ooa_format.py:2948), with "missing: <clause>" passed as a problem. Parts, the step builder, the critic and the plan-only single pass are off for split jobs. Ultra runs only when the split result fails to verify. Measure first with `round3_suite --eval-mode fast` (round3_suite.py:83).
2. **Pass variables selectively.** Pass earlier variables to a job only when its text refers back to them ("them", "that file", the variable's noun). Otherwise pass none. Watch wired_composed_right (13/150) for breakage.
3. **Keep partial step builds.** At ooa_server.py:1659-1660, end with the verified blocks so far instead of calling `fail()`. Then re-measure the step path before deciding on the state rows.
4. **Deterministic repair after `expand_flow`** (ooa_format.py:1053), rule-based and logged as edits. Pair connect with disconnect, open with save/close, and list init with add_item/size. Restore B's own read when its source is named. Swap a writer when the job text has exactly one format word that the chosen action contradicts.
5. **Speed.** Route single-row deadline calls through the lookup path. Benchmark lookup only, int8 only, and both together, with bench_decode.py and bench_int8.py, and check that s289 holds in each setting. A compact answer format (plan + action + args, with descriptions filled in by code), streaming and a prefix KV cache are round-5 work. A 3 s median on composed requests probably needs them.

## 6. The fix: evaluation and gates

- Greedy decoding with a fixed seed, plus a second seed. Re-score 3b and 3jobs as paired baselines.
- Add `paired_delta()` to round3_gate.py: a 2000-sample paired bootstrap on per-request in-order recall, plus McNemar on intent-right. It replaces the count bars (:227-228), the 289 bars (:222, :227-228) and the max in `composed_best` (:375).
- **GO:** CI lower bound above +0.02. **KILL:** upper bound below +0.01. Anything else is null.
- Score in tiers: intent-right, glue-right, whole-right, per-job right, and edit cost (usable if 2 edits or fewer). Generators write `must_intent` and `must_glue`. With glue removed from the gold lists, 3b already scores 26/150.
- Grow the held-out composed set to 300 requests, from held-out pairs only. Build gold_requests.jsonl with gold_set.py: 60-100 hand-typed requests, never trained on.
- Gate short_solved separately as a paired non-regression in the shipped mode.
- A step run counts as incomplete when more than 50% of its runs are fallbacks.
- **CPU gate:** bench_speed.py without OOA_STEADY, with real limits, physical-core threads and warm-up excluded, on 30 short and 30 composed requests. Short median must be 3 s or less, p90 8 s or less.
- Extend action_tf_probe to score plan-line ids, the plan-end token and format words. If plan-id accuracy is below 90% on trained pairs, capacity is the problem.

## 7. Order of work, GPU budget, and expected results

| # | Work | GPU h | Composed /150 (now 19, CI 11-27) | 289 (now 102) | Composed latency |
|---|---|---|---|---|---|
| 0 | Gates, tiers, 300 set, gold set, probe | 3 | baseline re-measured | | |
| 1 | Fast split jobs, selective variables, keep partial steps | 2 | 18-26 | ±3 | 13 → 2-4 calls; about 4-7 s GPU |
| 2 | Repair pass (CPU) | 0 | +4-8 | | |
| 3 | Merge | 4 | +0-4 | 106-112 | |
| 4 | "4one" SFT + chunk selector | 6 | 30-38 | ≥108 | |
| 5 | Job RFT + distill (+ RPO if gated in) | 12 | 34-44; intent-right 45-60% | 108-115 | 1-2 calls |
| | Contingency and CPU benchmarks | 3 | | | |

Total is about 30 GPU h over two weeks. Short fast mode should go from 48/61 to 50-54/61, with a CPU short median of about 2-3 s, which still has to be measured. Composed on CPU will likely stay above 3 s until the compact format ships. Every number here is an estimate with ±4 noise; the step-0 gates make them testable.

**Install rule:** paired composed recall CI above 0 against 3jobs@20000, 289 at least 108 (mean of 2 runs), gold set not worse, and CPU short median 3 s or less.

## 8. Risks and what would change the plan

- **Generator overfit.** If the gold set drops while generator sets rise, stop training and fix the prompts.
- **Fast mode loses ultra's recoveries.** The ultra fallback on a verify failure keeps the ceiling. If fast is worse on the 300 set, keep ultra for composed requests and move straight to distillation.
- **The repair pass over-builds.** Every edit is logged. Gate on edit cost.
- **Selective variables break truly wired requests.** Revert if wired_composed_right falls.
- **RFT yield below 15%.** Relax the filter to intent-right plus the repair pass, or skip RFT.
- **Loss weights destabilize training.** Drop to w=2 if chunk loss spikes.
- **The probe shows plan-id accuracy below 90%.** Then the 1.43B-token pretrain caps the model. Plan a longer pretrain rather than more SFT.
- **The step path beats split after its stop fix.** Then keep a 5% state slice and prefer it, since it avoids ultra.
- **Kaggle preemption.** Resume from per-chunk checkpoints with the optimizer state saved.
