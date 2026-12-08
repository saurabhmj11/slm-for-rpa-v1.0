# Round 2e plan (9 Dec 2026): from the 2d results to a model that composes long processes

Installed: 2c2 (step 22000). Rules: own model only, one job at a time on the laptop, every change scored before install.

## 1. What 2d taught us

| Finding | Evidence | Consequence for 2e |
|---|---|---|
| More composed data did not raise the score | 2d vs 2c2: 83 vs 83 of 289, 14 wins / 14 losses | Not "more of the same": target the measured failures |
| Validation bpb does not predict the score | 2d validation 0.0378 -> 0.0147, score flat | Judge chunks and rounds by the assistant's score, not bpb |
| The benchmark is noisy | same 2c2 model, 140 identical requests, 21 answers flipped (15%); the kit's code also changed between those two runs, so part of it is not noise. Seeds were already fixed: the noise comes from the wall-clock limits of smart / ultra | Steady scoring (no wall-clock limits), two runs with other seeds, a margin |
| Long answers are too long and repeat | composed: 13.9 actions needed, 19.1 written; segments written twice | Check the pipeline (step builder / critic merging) first |
| The end of a request is lost more | missed actions: 399 in the first half, 510 in the second | Train and check the LAST parts of a request |
| Near-miss actions | extract_text for extract_tables, csv/write for write_to_file, query for execute | Contrast drills between look-alike actions |
| Glue steps are missed | most missed: list/add_item, list/size, datatable/from_records, to_records, file/get_name, excel/close | Glue drills: "what connects step A to step B" |
| Set 3 recall rose with 2d | 58% -> 69% of needed actions (1 -> 3 of 24 fully right) | 2d learned something; the strict "all actions" score hides it |

## 2. Goal and pass rule

- Composed + set 3: recall in order up by 10+ points and fully right up; sets 1, 2 and beginner not down by more than
  2 each.
- Total right: +10 or more of 289, in BOTH of two scoring runs (fixed seeds). Otherwise it is noise and nothing is
  installed.

## 3. Steps in order

### Step 0. Diagnose (laptop, about 30 min, no training)
Score 2d and 2c2 in fast mode (single answer, no step builder or critic):
`$env:OOA_EVAL_MODE="fast"; .venv\Scripts\python.exe training\local\eval_pc.py --run-state local_run\refine2d\state.json --per-set 0 --minutes 240`
- 2d clearly better in fast mode -> the pipeline hides the gain: do step 2 first, then re-score 2d in auto mode.
- 2d still ties -> composing must be taught differently: steps 3-4 carry 2e.

### Step 1. Trustworthy scoring (DONE 9 Dec)
- `eval_pc.py --steady`: no wall-clock limits while scoring (OOA_STEADY), so a busy CPU no longer changes answers.
- `--repeat 2`: every model scored twice, the second time with other seeds (OOA_SEED_OFFSET); better only when it
  wins both runs. `--margin 10`: at least 10 more right in every run. Each run cached apart; history records both.
- Recall in order per set was already in the summary line.

### Step 2. Pipeline fixes (DONE 9 Dec, except the re-score)
- flow_refine rule 6: a block of 1-6 steps written twice in a row with the same actions and inputs is removed when
  nothing reads an output only the copy makes. Changes none of the 2,940 checked repo flows.
- Near-miss guard (companion_hints): offers pdf/extract_tables when the request names a table in a PDF,
  database/bulk_insert for a bulk insert / load into a table, excel/close when an Excel session is opened; each 100%
  precision on the training flows. Rules for write_to_file, database/execute, list/add_item and file/get_name were
  tried and dropped (0-16% precision).
- Shorter flow on a coverage tie: NOT done; the measured rule (every tie to the step-built flow: 93 vs 89 gold
  actions on set 3) stays until the steady re-score says otherwise.
- Re-score 2c2 and 2d with the fixes: `--steady --repeat 2` (laptop).

### Step 3. Data for 2e (laptop CPU, about 2-3 h; `make_round2e_data.py` + new parts)
Built already (pushed, tested, review-fixed):
- Probe of 400 new composed processes from TRAINING family pairs -> the installed model answers -> data engine
  targets (missed actions, broken pairs, failing families; verified answers only).
- 40k processes composed toward the targets and plausible new graph joins (60% guided, 40% uniform).
- 8k missing-step fix drills (a too-long drill is dropped, never turned into a plain flow).
To build:
- **Glue drills** (about 10k): short two-part requests whose join needs a glue step (to_records before a list
  loop, list/add_item + list/size for "collect and count", from_records before writing a table, file/get_name for
  "move to a folder named after", excel/close after edits).
- **Near-miss contrast drills** (about 6k): pairs of requests that differ in one word and need the two look-alike
  actions (extract_text / extract_tables, csv/write / datatable/write_to_file, database/query / execute / bulk_insert).
- **Last-part emphasis**: in composed rows, the longer part goes last half the time, so the model practises
  finishing long requests.
- **Hinglish and casual wording** (about 8k): the same flows with mixed Hindi-English and casual phrasing
  ("orders.csv me jinka Status Cancelled hai ..."), from templates, no AI-written text.
- Diversity check on the result (`diversity_check.py`): distinct sequences up, no collapse onto the targets.

### Step 4. Train 2e (laptop GPU, about 2-2.5 h)
`train_pc.py --mode refine --recipe 2e` from the installed model. Mix: targeted composed 25%, glue 10%, near-miss
8%, fix drills 8%, Hinglish 6%, 2d composed 10%, data-flow 10%, the rest replay. Best chunk by validation, then the
real decision by step 5.

### Step 5. Score and decide (laptop, 2 x 1-3 h)
Auto mode, all 289, two seed sets, against the installed model. Install only by the pass rule in section 2.

### Step 6. Speed (any time the laptop is free)
- `bench_int8.py` (built): speed and same-answer share; `--score --per-set 25`; keep int8 only if the score holds.
- Then prefix cache for retries / parts / critic, and copy (prompt-lookup) decoding: to build.

### Step 7. Real data (the team, in parallel)
50-100 real requests now, 300 for the gold test set, each with a checked flow. Scores on these decide the MVP, not
the generated sets.

## 4. Who does what

| Step | Claude (code, here) | Owner (laptop) |
|---|---|---|
| 0 | - | Fast-mode scoring, send the log |
| 1-2 | Build, test, push | Re-score (two runs) |
| 3 | Build glue, near-miss, last-part, Hinglish parts | Run the data step |
| 4-5 | Recipe, scoring rule | Train, score, send results |
| 6 | Prefix cache, copy decoding | Run the benchmark |
| 7 | Gold-set template and checker | Collect real requests |
