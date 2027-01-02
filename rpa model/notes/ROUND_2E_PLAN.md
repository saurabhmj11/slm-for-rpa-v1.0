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
Built for round 2e2 (9 Dec; tested, in `round2e2_kit.zip`; run with `make_round2e_data.py --round 2e2`):
- **Glue drills** (10k): `training/dataflow_families/glue_drills.py`, 5 families (records_loop, collect_count,
  records_table, name_into, excel_edit). Each join needs to_records, list/add_item + list/size, from_records,
  file/get_name or excel/close. Test: `test_glue_drills.py`.
- **Near-miss contrast drills** (6k): `training/dataflow_families/nearmiss_drills.py`. Both sides come from one
  template and differ in the decisive word: extract_text / extract_tables, csv/write / write_to_file json,
  query / execute, execute / bulk_insert. Test: `test_nearmiss_drills.py`.
- **Last-part emphasis**: `compose_flows.py --long-last 0.15` (the 2e2 default). Without it about 42% of rows
  already end with their longest part; 0.15 makes that about half, as planned (0.5 gives about 71%). With 0 the output is byte-identical to before.
- **Hinglish and casual wording** (8k): `training/reword.py` rewords the 2c2 training records. The flow stays the
  same; about 22% of rows are Hinglish (only requests of 200 characters or less: longer
  rule-made Hinglish reads badly), the rest casual. Each row is checked for literals, meaning words, strict
  data flow, the checker and grounding. Test: `test_reword.py`.
- Data step: `make_round2e_data.py --round 2e2` works in its own folder `train_data/round2e2`, with a new probe of
  the installed model. The glue and near-miss drills come from parallel gen_dataflow parts, capped at 40 rows per
  action sequence. It writes `compose2e2`, `fix2e2`, `glue2e`, `nearmiss2e` and `reword2e` `_train.jsonl`, plus
  `examples.2e2.jsonl`. `--round 2e` (the default) still makes exactly the 2e data.
- Diversity check: the laptop kit runs `diversity_check.py` after the data step. On the dry run, the new files raised
  the number of distinct sequences from 2,954 (2d sample) to 6,872, and the top 10 sequences hold 2.2% of rows.

### Step 4. Train 2e (laptop GPU, about 2-2.5 h)
`train_pc.py --mode refine --recipe 2e2` from the installed model (built: `sft_setup.REFINE2E2_SHARES`, kit
`RUN_ROUND2E2.ps1`). Mix: targeted composed 25%, glue 10%, near-miss 8%, fix drills 8%, Hinglish 6%, 2d composed
10%, data-flow 10%. The other 23%: 2e's own files if the 2e kit ran (3%), the weak areas of earlier rounds and a
replay. Run: 3,000 steps, 6 chunks, lr 0.08, the best chunk kept. Best chunk by validation, then the real decision
by step 5.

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
