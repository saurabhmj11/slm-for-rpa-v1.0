# ROUND 3 PLAN: RL on joined requests, gated by cheap diagnostics

Base proposal: rl-and-verifier, which had the highest judge total (68, against 64 for curriculum-and-data, 62 for format-first and 55 for capacity-and-objective). It adds the judges' best ideas from the other three.

## 1. What we learned

| Finding | Number | Meaning |
|---|---|---|
| Six refine rounds | all 83 ± 3 of 289 | More refine rounds on reweighted data have stopped paying. |
| Short vs long requests | about 90% vs about 1% right | Errors pile up over 10-15 steps. |
| Composed training | recall fell from 56% to 47-50% | Composed data, as it is built now, hurts. |
| Cheat test (every needed action given in the prompt) | composed 0 → 1/25 right | The problem is putting the steps together, not finding the actions. |
| Actions written vs needed | 19.1 vs 13.9 | The model repeats segments. |
| Second half of a request | 510 vs 399 misses | The model loses track partway through. |
| Validation bpb (bits per byte on held-out rows) | 0.0378 → 0.0147 with no score change | bpb is useless for choosing checkpoints. |
| RFT (training on the model's own fully correct answers) | not better | It saw only easy, already-solved rows and never got a "this is wrong" signal. |
| Scoring noise | ±4 of 289 | Only a gain of +8 or more is clearly real. |
| compose_flows.join_flows | inserts no glue | In training, part B never uses part A's output. |

## 2. Hypothesis

The model knows the parts. It fails when it writes a long answer on its own because nothing in training ever pushed down a bad answer. RFT kept only fully correct answers. Group-baseline RL is different: each answer is scored against the average of its group. A better answer (8 of 10 actions) is pushed up and a worse one (5 of 10, repeated segments, a dropped second job) is pushed down. This kit already exists (rl_setup, the patched chat_rl, rl_pc.py) and has never been run on v7.

Weak points:
- RL on models of about 70M parameters often fails.
- The supporting results come from larger models.

So day 0 must be able to kill this idea, and it must also tell us which lever to fund instead.

## 3. Steps in order

### Step 0: housekeeping (owner, 10 min)
- Confirm the installed checkpoint is step 18000 or step 22000. Everything below compares against it.
- Start the 100-request real gold set with gold_set.py. It is used for evaluation only and never trained on, and it runs in parallel with everything else. Every current benchmark set is generated, and the composed set uses the generator's own wording.

### Step 1: diagnostics that can kill the main idea (laptop, about 1 day, $0)
Claude builds the scripts and the owner runs them.

**1a. T1, teacher-forced action accuracy (about 15 min).** Give the model the gold prefix and measure how often its top guess is right:
- at action tokens and at `$var$` tokens;
- in the first half and the second half of the flow;
- on 300 composed rows it trained on and 300 held-out composed rows;
- for the 2c2 and 2d checkpoints.

Also check whether T1 tracks the 289 scores already on record (2c2, 2d, 2e, 2e2rft) better than bpb does.

**1b. T2, free-running on trained vs held-out rows (about 2 h).** Fast mode, steady seeds. Measure exact match and recall-in-order (the share of needed actions written in the right order) on 150 composed rows the model trained on and on the 150 held-out composed requests.

**1c. Replay and glue forensics (CPU, about 2 h).** Use the existing 2c2 and 2d answers in eval/new.json.
- Share of extra or missed steps that sit inside copied runs of 4 or more actions.
- Glue misses at the joins between parts vs inside parts.

**1d. rl_probe, R0 (about 3 h).** 100 depth-2, 100 depth-3 and 100 short requests, 8 samples each at temperature 1.0. Report:
- pass@1 and pass@8;
- the spread of reward inside each group;
- best-of-8 minus the mean;
- oracle@8 minus picked@8.

**1e. score_split.py (about 1.5 h).** Run with OOA_SPLIT on and off. It needs no training and sets the ceiling for serving-side splitting.

**Routing rule:**

| Result | Lever |
|---|---|
| T2 trained-row exact < 20% and T1 action accuracy ≥ 99% in both halves (errors pile up) | RL (Step 2) |
| T2 trained-row exact ≥ 50% and held-out about 1% (the model does not generalise) | Wired-composition data first (Step 4), then RL on top of it |
| T1 action accuracy < 98%, or a clear second-half drop (capacity signal) | Stop RL. Report to the owner. The next lever is an own larger teacher distilled into 72M (a later round). |

**Kill RL if** any of these holds:
- fewer than 40% of depth-2 groups have reward spread (std) above 0.05;
- best-of-8 recall minus mean recall is under 5 points.

### Step 2: reward changes, pool and mini RL (laptop, 1-2 days, $0)
Claude builds and the owner runs.

**Reward** (rl_setup.py):
- **Join term, weight 0.15:** the lowest recall over the request's parts. Writing one job well and dropping the other then earns little.
- **Duplicate penalty, up to 0.15:** for any run of 3 or more actions repeated that the gold flow does not repeat.
- **Loop-count precision, capped.**
- Take the weight from "plan" (0.10 → 0.05) and "ended" (0.10 → 0.05).
- Keep "solved", "valid" and plan coverage, because serving parses the Plan and its "(id)" lines.

**Pool:**
- Tier 1: depth 2, 45%.
- Tier 2: depth 3 or one long process, 25%, switched on later.
- Short anchors, 30%, against forgetting (chat_rl has no KL term, so nothing else holds the model near its start).
- 15% reworded (Hinglish or casual).
- About 60% of joins without sequence words.
- Prefer wired joins once Step 4 data exists.

**R1:** 60 RL steps on the laptop, 8 requests × 8 answers each. Measure seconds per step.

**Kill if** held-out depth-2 join recall rises by less than 3 points, or short-set solved drops by more than 2 of 64.

### Step 3: main RL (rented H100, about $2.5-3/h, 2-3 days)
Claude prepares the kit and the owner runs it.
- **Parity check first:** score the installed model on the rented box. Stop if it is more than 6 of 289 off the laptop.
- **Time the first 50 steps.** Stop if a step costs much more than the R1 estimate.
- **R2:** 500 steps, 16 × 8 per step, lr frac 0.02, tier 2 from step 250, resumable every 25 steps. About 6-8 h, about $20-25.
- Keep the best checkpoint by held-out join reward, with short-set solved as a floor. Never by bpb.
- Every 25 steps, watch actions per answer and the second-half miss share. A drop in actions written with no gain in recall is reward hacking.
- **R3:** a second seed of R2, or R2 at lr frac 0.01 if short sets drift. About $20-25.

### Step 4: data fix, only if 1b/1c point to data, or to feed RL (laptop CPU 4-6 h, then a fresh SFT, about $15-25)
- **Wired compositions:** part B uses part A's output, with glue inserted (to_records, from_records, list/add_item, list/size, file/get_name). At least 50% of composed rows are wired.
- At most 40 rows per action sequence (was 250). Drop synth_train (30k poorly wired random chains).
- Fresh SFT from base_v7 with two cheap switches:
  - **document mask:** packed rows cannot see each other;
  - **action-weighted loss:** weight 4 on action tokens and on the first token of each `$var$` reference.
- Then cooldown branches (short low-lr runs from one checkpoint, to compare data mixes cheaply) before the full run.

**Kill if** the branch's composed recall-in-order is not at least 3 points above the old mix, or if sets 1+2 drop by more than 2.

### Step 5: verifier and best-of-N (laptop, 2-3 h, gated)
Build it only if oracle@8 minus picked@8 is at least 8 of 289. It is a small scorer, trained on our own samples labelled by gold, that replaces coverage-only picking in Router._best_sample.

**Budget:** about $60-80 rented in total, with a reserve for one rerun.

## 4. Pass rule (to install)
- Steady scoring, run twice on all 289. The candidate must beat the installed model by at least 8 in both runs (about twice the ±4 noise).
- Two training seeds must both clear +4.
- Score every candidate with split serving on and off. If split already fixes composed, the gain must show on set 3 and the complex set.

**Guards (must not drop):**
- sets 1+2: within −1;
- beginner: within −2 of 80;
- verified: not lower;
- safety: 30/30;
- set 3: recall at least 58% and at least 1/24 right.

**Targets:**
- composed recall-in-order at least 62% and at least 5/150 right;
- actions written over actions needed at most 1.15;
- loops per run at most 10;
- the second-half miss gap narrows.

Treat any gain that shows only on composed requests as unproven until the real gold set confirms it.

## 5. What we will NOT do, and why
- **Another plain refine:** six rounds stalled at 83 ± 3.
- **Plain concatenated composed data:** it lowered recall every time.
- **146M/290M models now:**
  - The evidence points away from capacity: teacher-forced loss is near zero and short requests are about 90% right.
  - Median latency is already 6 s against the 3 s gate.
  - A new pretrain would reopen the FineWeb-Edu question (it was filtered by a Llama-based classifier), which the owner must rule on first.
- **Full DSL-S format rewrite this round:** it has the most upside but costs the most. It needs about 700 new lines plus a new serving decoder. Its clause tags are unreliable on real requests (split finds sequence words in 0/24 complex and 3/24 of set 3). Only its offline token count is cheap enough to run now, as an optional add-on to Step 1.
- **MTP, NoPE, FP8, Canon layers:** shown negative at this size, or they would confound the comparison.
- **Choosing checkpoints by bpb:** it does not predict score.
- **Outside weights or outside model outputs:** the own-model rule.

## 6. Build list for Claude (Steps 1-2)

| File | New or change | Size | Purpose |
|---|---|---|---|
| `training/local/action_tf_probe.py` | new | about 120 lines | T1: action and `$var$` top-1 accuracy by flow half, trained vs held-out |
| `training/local/score_trainfit.py` | new | copy of the score_split harness | T2: fast-mode exact match and recall, trained vs held-out composed rows |
| `training/local/replay_forensics.py` | new | CPU only | 1c: copied 4+ action runs, glue misses at joins vs inside parts, from eval/new.json |
| `training/local/rl_probe.py` | new | about 120 lines | 1d: reuses make_rft_data sampling; pass@k, group reward spread, oracle@k vs picked@k |
| `training/compose_flows.py` | change | | store `gold.parts` (action list per part) on each composed row |
| `training/rl_setup.py` | change | | REWARD_DOC: join term, duplicate-segment penalty, loop precision, new weights; build_pool: tiers, 30% anchors, rewording, join-word mix, leak checks kept |
| `training/local/rl_pc.py` | change | | `--profile rented` (device batch 8-16, max_new 1,792); `--val composed_heldout.jsonl` (128 depth-2/3 + 64 short); keep-best by held-out join reward with a short-set floor |
| `eval/composed_heldout.jsonl` builder | new | | held-out rows, separate from the 150 benchmark requests and from training pairs |

Claude also spot-checks 10 rows by hand for each new probe before the owner trusts its numbers.
