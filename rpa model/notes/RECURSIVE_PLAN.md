# Recursive plan: what to add after round 3

Three "recursive" ideas for the v7 shape C model (71.6M params). They are (1) **loop**: run 3c rejection sampling for more rounds, (2) **retry**: the model checks its own answer and fixes it when it is served, and (3) **reason**: run some layers twice. Every idea follows the house rule: no outside model weights and no outside-model outputs. All data comes from code, or from our own model with every row checked by code. This is a plan only. No repo file was changed.

Baseline (round 3a, 3jobs model): 289 set 115/106. Composed 150: 15-19 right. Of the 131 failures, 471 missing steps are inside jobs and 143 are glue steps. The top errors are same-app wrong picks. Actions per needed is 1.15. Split mode raises needed-action recall from 0.53 to 0.68.

## Summary

| # | Idea | What it does | Cost (4060 / Kaggle T4) | Expected gain | When |
|---|------|--------------|-------------------------|---------------|------|
| 0 | Add missing pairs to `gen_fix.SWAPS` | Adds fix rows and DPO anchor pairs for the top wrong picks | ~0 GPU h (one dict edit plus tests) | Feeds ideas 1-3. Not measurable alone | Now, before 3c-1 |
| 1 | Free probes (retry offline, ultra-per-job config, G0 logit lens) | Measures whether the failures can be fixed, and how | 0 GPU h offline; ~2-4 h scoring for the ultra config; G0 ~0.5 GPU h or ~2 h CPU | Decision data only | Now, on the 3a model |
| 2 | Finish round 3 (3b, 3c-1, 3d) | Already planned | As in ROUND_3_PLAN / ROUND_4_PLAN | As planned | Next |
| 3 | **Loop**: 3c run 1 more round (2nd only if it pays) | Expert iteration with strict code checks | ~4.5 GPU h a round (4060) / ~8-10 GPU h (T4) | Over 3c-1: composed +2 to +6, wired_jobs exact +3 to +8 pts, 289 0 to +3. A null result is plausible | After 3c-1, only if the 0-GPU gates pass |
| 4 | **Retry**: self-check at serving time | Flags suspect steps by code and fixes them by forced-action regeneration | No training. Scoring ~4-5 h (4060) / ~8-10 h (T4). Latency: median +3-8 s | Composed +2 to +8, 289 0 to +4 (risk of -1 to -3) | Build and probe now. Install gate on the final round 3 checkpoint |
| 5 | **Reason**: looped layers | Runs layers 6-11 twice (22 virtual layers) | G0 only: ~0.5 GPU h. Full trial: ~3 GPU h on the 4060 plus 3-4 h CPU scoring; serving ~1.4x slower | 0 to +3 composed, 0 to +4 on 289. Low prior | G0 only. Train nothing unless G0 passes clearly |

## Recommended order and why

1. **Now (0 GPU h, or inference only):**
   - Add the same-app pairs to `SWAPS` (step 0).
   - Run the retry offline probe and the ultra-per-job config scoring.
   - Run the G0 logit-lens diagnostic on `val_compose.jsonl`.
   - These cost almost nothing. They tell us whether the failures are single fixable defects or confident wrong picks, and that decides how much 4 and 5 are worth.
2. **Round 3 as planned:** 3b, then 3c-1, then 3d. Do not add anything that competes with it for GPU hours.
3. **Loop, at most 1 extra round,** and only if the 0-GPU gates on 3c-1's own samples pass. If it runs, re-run 3d on the best round's pairs. Allow a second extra round only if the first round's probe gain is 3 points or more.
4. **Retry install gate** on the final checkpoint. It adds no training and has a switch (`OOA_SELFCHECK`). Stacking it last keeps the training gains and the serving gains apart on the noisy 150 set.
5. **Looped layers:** stop at G0 unless 40% or more of wrong action tokens have the gold at rank 2 with a margin under 1 nat.

Why this order:
- **Error type:** the 471 in-job omissions and the same-app wrong picks are what 3c, 3d and retry attack. Extra depth per token does not make the model write a step it skipped.
- **Cost:** steps 0-1 cost under 1 GPU h. The loop competes with 3d for Kaggle hours, so it comes after 3c-1 has shown the gap is there.
- **Attribution:** ±5 on 150 is about 1 SD. Changing one thing at a time is the only way to know what helped.

---

## Step 0: fill the `SWAPS` gap (prerequisite)

**What.** `training/gen_fix.py` `SWAPS` (around line 78) has no pairs for four of the top five confusions:
- `excel/create_workbook <-> excel/open`
- `excel/write_table <-> excel/open` (today only `<-> get_all_cells`)
- `datatable/from_records <-> datatable/to_records`
- `pdf/extract_tables <-> pdf/extract_text`

`file/copy <-> file/move` is already there.

**Why.** `swap_action` drives three things: the own-fix (G4) rows, the DPO anchor pairs (`swap_action` is in `ANCHOR_KINDS` in `make_rft_data.py`), and the fix prompts the retry idea relies on. Without these pairs, the model never sees a fix row for the errors it makes most.

**Changes.** Add the four pairs to `SWAPS` in both directions. Add one test in the gen_fix tests that each new swap gives a valid flow that fails the checker or the coverage check. Rebuild the fix data before 3b/3c-1 runs if 3b has not started; otherwise it is used from 3c-1 on.

**Pair source rule.** These pairs come from training-family probe answers, not from eval answers. The four pairs above appear in the training-family confusions as well. For any later pair, mine it with `mine_confusions.py` (see the retry section) on training-family probes only.

**Gate.** None of its own. It is measured through 3c-1/3d.

**Risk.** Very small. Swapped rows teach the "wrong" direction only as a negative or fix row, which is already how the existing pairs work.

---

## Idea 1: loop (iterated 3c, expert iteration)

**What.** After 3c-1, run 3c again. The best model so far writes k=8 answers per prompt. `make_rft_data.py --rule strict` keeps only answers that are whole-right by code (V==1, exact==1, |a|<=|g|, same loop count, no duplicates, ended), and the shortest one per prompt becomes a row. Failed answers become own-fix (G4) rows. The prompt mix moves from easy to hard: job rows, then 2-part state rows, then 3-part rows. Prompts the model already gets right on all k samples are dropped. Retraining always starts from the 3b checkpoint (that is already what the code does) and uses all kept rows so far. This is ReST-EM / STaR style, with our own model and a code checker only.

**Why it fits.**
- Most misses are inside jobs (471 against 143), and job rows are exactly what 3c samples.
- The same-app wrong picks get fixed when the right action appears in at least one of 8 samples.
- The 66 "both jobs wrong" and 42 "only the 2nd job wrong" requests are state-row prompts, and `--state-processes` already samples those.
- Strict keep never rewards padding, so actions per needed should go down from 1.15.

**Where it does not fit.**
- A long request answered whole is about 10-13% right, so pass@8 is near 0 there. The loop helps through split mode and `_step_run`, not whole answers.
- Two-job success is about p_job² × glue. Glue is not near 1 (143 missing glue steps), so job exact 0.55 -> 0.62 moves 2-job requests from about 0.30 to about **0.34**, not 0.38.
- Pairs the model never gets right need fix rows, which is why step 0 comes first.

**Changes (later; nothing edited now).**
- `training/local/make_rft_data.py`:
  - `--work DIR`: a folder per round (`train_data/rft/it{n}`). Today one fixed folder means round 2 overwrites round 1.
  - `--seed-offset`: fresh prompts each round.
  - `--exclude FILE`: prompt keys (`_prompt_key`) that passed all k samples last round.
  - `--curriculum "1:0.6,2:0.3,3:0.1"`: prompt shares by part count. it1 = 1 part, it2 = 1-2 parts, it3 adds 3 parts and the depth-2 wired composed rows.
  - `--mine FILE`: put twice the share on prompts whose gold has an action from last round's confusion list.
  - `--seq-cap 3`: at most 3 kept rows per real action sequence.
  - `--carry FILE`: merge earlier rounds' kept rows. For the same prompt the newest wins. Cap 12k in total.
  - `--probe FILE --probe-n 500`: sampled with k=8 and scored, never kept.
  - `report.json`: today it has `pass_at_1`/`pass_at_k` overall only. Add both per bucket (parts, job/state), the number of distinct kept sequences, and a "confusion hit" rate (how often a failed prompt had some sample with the right action where the wrong one was picked).
- `training/local/round3_run.py` `stage_3c` (line ~1356) and `training/local/launch/RUN_ROUND3.ps1` (keep the two in step):
  - Loop steps 1/5-4/5 over `--rft-iters` (default **1 extra**), with folders `local_run/round3/3c/it{n}/`, each with its own `sampled.json`/`trained.json` stamps, so `BudgetStop` can resume in the middle of a round.
  - Sample from the previous round's pack. Retrain from `{pack3b}/nanochat_base` (unchanged).
  - Rounds before the last run a cheaper suite: `only=("289","wired_jobs","step")`. The best round gets the full suite plus `seed2`, then the unchanged `gate_3c` against 3b.
  - `mark_done("3c")` records `best_it`. 3d uses that round's `dpo_pairs.jsonl`. `pack_results` copies each round's `report.json`.
- `training/local/round3_gate.py`: a new stage `3c-iter` (`--new it_n --prev it_{n-1} --ref 3b`) that returns continue, stop or revert.
- `training/sft_setup.py` / `train_pc.py`: `4rft` keeps its 40/20/40 shares. Cap one epoch at 600 steps, since the carried rows grow.
- Tests: a new `training/local/test_rft_loop.py` (exclude, curriculum, seq-cap, carry merge, stop rule), plus cases in `test_round3_run.py` and `test_round3_gate_full.py`.

**Probe set rule (fixed per critique).** The 500 probe prompts must be drawn from generator families or pairs that are **not** the wired_jobs held-out scoring pairs, and not `split_noseq` or the 60 hand-typed requests. Otherwise the go/stop choice slowly tunes the run to the eval family. Store the probe list in the work folder and run `LeakCheck` on it.

**Cost per extra round** (estimate; the runner's Budget/EST records real minutes from 3c-1):
- 4060: sampling ~180 min, state samples ~45, audit (b) ~10, own-fix data on CPU ~40, retrain ~60-75, partial suite ~20. That is about 5.5 h wall time, of which ~4.5 GPU h. Add ~30 min for seed2 on the best round.
- Kaggle T4 (float32, ~2.5x slower to sample): n=3000 prompts. About 8-10 GPU h a round, a third of a week's 30 h. So plan **one** extra round. It delays 3d by a few days, not a week.

**Expected gain over 3c-1 (not over 3b).** Composed 150 +2 to +6, wired_jobs exact +3 to +8 points, 289 0 to +3. This is inside the ±5 noise on 150, so the decision uses the 500-prompt probe (about ±2 points). A null result is plausible. One round can gain at most about pass@k − pass@1 on the prompt mix, and that gap shrinks every round.

**Cheapest probe first (0 GPU h).** A CPU script reads 3c-1's `train_data/rft/samples.jsonl` and `report.json` and reports pass@1 against pass@8 per bucket, plus the confusion-hit rate. Run the loop only if all of these hold:
- pass@8 − pass@1 >= 10 points overall and >= 5 on 2+ part and state rows;
- >= 1,500 hard kept rows;
- confusion-hit rate >= 30%.

Second probe (~1.5 GPU h): the 3c-1 model samples the 500 probe prompts. Its pass@1 must beat 3b's by >= 3 points.

**Gates for each round (`3c-iter`).**
- **Continue:** all of these hold:
  - probe pass@1 >= +3 over the round before;
  - wired_jobs exact not down;
  - 289 >= 3b − 2;
  - loops <= 3b + 2;
  - actions per needed between 0.90 and 1.15;
  - distinct kept sequences >= 85% of the round before.
- **Stop (keep best):** probe gain < 2, or hard kept rows < `MIN_KEPT` (300), or the round limit is reached.
- **Revert to the round before:** 289 more than 2 below 3b, or loops up more than 50%.
- **Final:** the unchanged `gate_3c` (composed +5 over 3b, with seed2) on the best round. If it fails, 3b stands.

**Risks.**
- Collapse into a few sequences. Guards: seq-cap, 25% easy cap (`EASY_SHARE`), 40% replay of the 4jobs mix, temperature fixed at 0.8, retrain from 3b, and the diversity stop.
- Answers that are too short: stop if actions per needed < 0.90.
- Overfitting to the generator's wording: the held-out pairs, `split_noseq` and the 60 hand-typed requests are never sampled from.
- It uses Kaggle hours that 3d needs: one round only by default.

**Fit after round 3.** It needs 3b "go" and a finished 3c-1 (with report.json, samples.jsonl and audit b). If 3c-1 fails because 289 dropped, do not loop. If 3c-1 fails only on composed noise but the probe criteria hold, one extra round is allowed. 3d (DPO) then runs on the best round's pairs. GRPO stays out. reward_v4 and strict keep are used as they are.

---

## Idea 2: retry (self-check and fix at answer time)

**What.** After each job's flow passes the checker, a new code pass (`serving/self_check.py`) looks for steps that are valid but probably wrong. It flags three kinds:
1. **Confusion-pair step with a cue word for the partner.** Example: the clause says "new workbook" but the step is `excel/open`.
2. **Type mismatch.** The input or output types run the wrong way, using `reward_v4.in_type`/`out_type`. Example: `to_records` fed a list of records.
3. **Uncovered clause.** A clause that `ooa_format.uncovered_clauses` finds no step for, with the catalog's top-k actions for that clause.

Each flag is fixed by one of two routes:
- **Prefix route (build first):** the flow up to the suspect step is given as `prefix`, the partner action is forced (each action is one token), and the model writes the rest. This route needs no learned fix skill.
- **Fix-prompt route (second):** the existing `Router.prompt(previous=..., problems=...)`, with problem lines in `gen_fix` wording.

There are up to 2 rounds. A candidate is kept only if it passes `verify` **and** has a strictly better code score. The score compares, in order: checker ok, fewer uncovered clauses, fewer suspects, fewer repeats (`reward_v4.duplicate_actions`) and loops, then fewer steps. The same score replaces `SB.coverage` as the sort key in `Router._best_sample`.

**Why it fits.**
- The top five same-app wrong picks are 46 errors, and cue words plus types can find them without gold.
- Inside `_split_run` each job runs in auto mode (`one.run(job, mode=mode)`), so most jobs get `smart` (`critic=False, best_of=1`). The critic and best-of-4 run only in ultra, so per-job checking is mostly unused today.
- It fits weakly with the 143 glue misses and with failures that have many defects.

**Changes (later).**
- `serving/self_check.py` (new): `suspects(router, request, flow)`, `score(router, request, flow)`, and the pair table in `serving/self_check_pairs.json`. The table starts from `gen_fix.SWAPS` (after step 0) plus pairs that `training/local/mine_confusions.py` (new) mines from the model's own answers to the training-family composed probe (`make_round2e_data` step 1).
- `serving/ooa_server.py`:
  - `Policy` fields `self_check_rounds` (default 0), `self_check_force`, `job_best_of`.
  - `_self_check()` runs after each verified job in `_split_run`, after each block in `_step_run`, and on whole answers.
  - `_best_sample` uses `self_check.score`. Attempts are tagged `self_check`.
  - Time comes from `split_budget`/`MIN_JOB_SECONDS`. Switch: `OOA_SELFCHECK`.
- `assistant/constrained.py`: a one-slot ban set in `TokenLock.allowed`, for the prefix route.
- `training/local/eval_pc.py`: the cache key includes `self_check.py`, the pairs file and `OOA_SELFCHECK`.
- `training/local/score_selfcheck.py` (new, like `score_refiner.py`): off/on on the same requests, plus `round3_suite numbers`.
- `training/local/selfcheck_offline.py` (new): the offline probe.
- Tests: `serving/test_self_check.py`, registered in `local_check.py`.

**Hard leak rule.** The cue words and pairs were first noticed in the eval failure analysis. The cue list and pair table must be frozen from training-family mining only, and committed **before** any scoring on 289/150/round3_suite. Do not change them after looking at scores.

**Cost.** No training.
- Offline probe: 0 GPU h.
- Scoring 289 + 150 with self-check off and on, 2 seeds: ~4-5 h on the 4060, ~8-10 h on the T4. The round3_suite sets add 1-3 h.
- Latency: median +3-8 s on a ~17 s 2-job request, p90 about +15 s. On CPU/int8, keep only the single retry (no best-of-4).

**Expected gain (corrected).** Composed **+2 to +8**, 289 0 to +4, with a risk of -1 to -3 from false flags. Two reasons it is lower than first claimed:
- 471 in-job misses over 131 failures is about 3.6 per failure, so few failures have only 1-2 defects.
- The fix-prompt route was never trained on these pairs (the SWAPS gap). It gets better only after step 0 feeds 3c/3d.

**Cheapest probes first.**
1. **Config only, no new code:** score composed with jobs forced to ultra (critic + best_of=4). This is free information about how much gain needs no code.
2. **Offline (0 GPU h, about a day of code):** run `selfcheck_offline.py` on the saved 3a answers (round3_suite answers and the eval per-request json). Measure (a) the flag precision and recall of `suspects()` against gold, and (b) the oracle ceiling: apply each flag's suggested action in code, rescore with `ooa_reward`/`reward_v4`, and count how many failures flip.

**Gates.**
- **Offline kill:** flag precision < 0.6, or oracle ceiling < +8 on composed.
- **Install gate** (mean of 2 seeds, `OOA_SPLIT=1`). All of these must hold:
  - composed >= +6;
  - 289 right and verified each drop by 1 or less;
  - round3_suite job and split sets no worse;
  - loops <= the 3a level;
  - actions per needed <= 1.25;
  - p90 time <= +20 s on the 4060.
- **Kill:** composed < +3, or any 289 drop of 3 or more.
- Between +3 and +6: keep it off by default, re-test after 3d.

**Risks.**
- False flags: a cue word in an unrelated clause flags a right step. Guarded by the strict-improvement rule.
- Gaming the code score with padding: capped by the actions-per-needed limit.
- The fix prompt breaking other steps: the prefix route limits this.
- CPU latency.
- Gains that are specific to composed requests: real requests split less often.

**Fit after round 3.** Build and probe it now on 3a. Make the install decision on the final round 3 checkpoint (3c or 3d), which may already fix some wrong picks. Later, code-verified self-check fixes on **training-family** probes (never eval requests) can become own-fix or RFT rows for a future 3c round. That is our own model's output checked by code, so it is within the rules.

---

## Idea 3: reason (looped layers / recursive depth)

**What.** Run physical layers 6-11 twice per token, so the model has 22 virtual layers with the same 71.6M params. Options: one small LoRA per pass, and a random number of passes in training. `GPTv7` already has per-layer `resid_lambdas`/`x0_lambdas` (model.py:109-110), which mix the embedding back in at each pass. So looping could start from an existing checkpoint plus a fine-tune.

**Why it mostly does not fit (low prior).**
- The main error is omission (471 in-job steps, 1.15 actions per needed). That is a coverage and stop problem, not a per-token compute problem.
- Split mode lifts recall from 0.53 to 0.68 with the same weights, so the bottleneck is attention over long prompts. Looping does not fix that.
- Same-app wrong picks look like a frequency prior. Swap rows (step 0), DPO and self-check are cheaper cures.
- Published retrofits needed continued pretraining on billions of tokens. We have SFT-scale data and ~30 GPU h a week.
- The one plausible case: the gold action is ranked 2nd by a small margin and is decided only in the last layers.

**Changes (only if G0 passes).**
- `training/v7/config.py`:
  - fields `loop_start`, `loop_end`, `n_loops` (default 0, so old checkpoints load unchanged) and `loop_lora_rank`;
  - `virtual_layers()`;
  - `param_counts`, `flops_per_token` and `window_sizes()` aware of virtual depth.
- `training/v7/model.py`:
  - `forward`, `_trunk`, `decode_step` and `prefill_from` iterate over virtual layers;
  - `resid_lambdas`/`x0_lambdas` sized to n_virtual (copies of the physical values);
  - `ve_table(i)` and **`has_ve(i, n_layer)`** use the physical index;
  - the **MTP block** (indexed at `n_layer`) keeps its physical index;
  - backout at the virtual midpoint;
  - KV cache indexed by virtual layer;
  - the loader expands old 16-entry scalars.
- `assistant/constrained.py`: every `m.n_layer` use (lines ~281, 367, 396, 458, 506, 525) and the repeated backout at `n_layer//2` switch to the virtual count. Drift between the two decode paths is a real risk, so add a parity test.
- `training/local/train_pc.py`: a `--loop a:b:n` option.
- `training/local/loop_probe.py` (new). It needs a top-2/margin output, because `action_tf_probe.py` returns argmax only (line ~203).
- `training/v7/test_v7.py`: full forward, KV forward and `decode_step` agree with looping on, and looping off is bit-identical to today.

**Cost.**
- G0: ~0.5 GPU h or ~2 h CPU.
- If it goes further: probe fine-tune ~1.5 h on the 4060 (~5 h on a T4), plus an equal-steps control at the same cost, plus 3-4 h of CPU scoring per model.
- Serving gets ~1.4x slower. The KV cache grows from ~12 to ~16.5 KB per token (fine on 8 GB).

**Expected gain.** 0 to +3 composed, 0 to +4 on 289. Part of any gain may come from the extra fine-tune alone, which is why the control run is needed.

**Probe G0 (diagnostic, worth running on its own).** Use a logit lens on 300 teacher-forced held-out composed rows (`val_compose.jsonl`). At each action token, record:
- the gold rank and the top-1/top-2 margin at the final layer;
- the first layer from which the gold stays top-1 (apply `norm` plus the tied head to each layer's residual);
- the same numbers for the five same-app pairs.

Then, still with no training: run layers 6-11 twice at inference and record the drop in teacher-forced top-1.

G0 is useful even if looping is killed. If most wrong picks are rank 2 with a margin under 1 nat, that supports DPO and the self-check prefix route.

**Gates.**
- **G0:** go only if >= 40% of wrong action tokens have the gold at rank 2 with margin < 1 nat, **and** the gold settles in the last 4 layers or never. Otherwise kill.
- **G1:** loop fine-tune against the equal-steps control, both from the round 3 winner. Go only on >= +3 points teacher-forced top-1 at actions, with no loss on the trained set.
- **G2:** `round3_suite.py score`. All of these must hold:
  - composed >= +6 over the control;
  - 289 drops by 2 or less from 115/106;
  - held-out reward_v4 mean R not down;
  - p90 serving latency <= 1.5x.
  - Otherwise kill and keep the switch off.

**Risks.** Looping moves layer inputs off the trained distribution, which can hurt the short-request (289) gains. Without random-depth training from the start there is no test-time depth extrapolation. It needs two decode paths to change, and it uses GPU hours that 3c/3d need.

**Fit after round 3.** Run G0 now on 3a (diagnostic only), and again on the round 3 winner if you want. Any loop training waits until `round3_suite.py best` has picked a checkpoint. If `_step_run` is installed, measure on top of it.

---

## What the owner needs to do

1. **Approve step 0:** let a coding session add the four pairs to `training/gen_fix.py` `SWAPS`, with a test, before 3b/3c-1 data is built.
2. **Let a coding session build** `selfcheck_offline.py` and the G0 mode of `loop_probe.py` (both CPU or under 1 GPU h). Run the "jobs forced to ultra" composed scoring on the 4060 (~2-4 h).
3. **Run round 3 as planned** (3b, 3c-1, 3d). Keep `samples.jsonl`, `report.json` and audit (b) from 3c-1, because the loop gates read them.
4. **Decide on the loop** from the 0-GPU numbers on 3c-1 (the gap, hard kept rows, confusion-hit rate). If go, budget ~4.5 GPU h on the 4060 or ~8-10 h of Kaggle for one extra round, then re-run 3d.
5. **Freeze the self-check pair and cue table** from training-family mining before any scoring, then run the install gate (2 seeds, ~5 h) on the final checkpoint.
6. **Read the G0 result.** Unless it passes clearly, do not schedule any looped-layer training.
7. Keep escalation off and no outside models, as now. Every idea here uses only code-made data and our own model's code-checked output.
