> **Built into round 3 (12 Dec).** The owner put this whole plan into round 3: one kit, one run on the PC
> (`training/local/launch/RUN_ROUND3.ps1`, `READ_ME_ROUND3.txt`, `build_kit.py --round round3`). Where this plan says
> "round 4", the code says round 3. Stages: **3a** = the existing 3jobs SFT control (+ its double scoring, the split
> test and the oracle-split diagnostic, C0); **audit** = reward_audit part (a) (C1, blocking); **probe** = the start
> gate and C2 (recipe `4jobsprobe`, with and without plan-lite); **3b** = SFT 4a, recipe `4jobs` (C3); **3c** = strict
> rejection sampling 4b (C4, reward_audit part (b) on its samples, blocking for 3d); **3d** = DPO 4c (C5, only if loops
> or overrun persist); **final** = install the best passing checkpoint. GRPO (4d, C6) is not in the kit. The gates of D
> are `training/local/round3_gate.py stage ...` (not a round4_gate.py); the suite of D runs on each stage's own
> checkpoint through `training/local/round3_suite.py`. The recipe keeps the name "4jobs".

ROUND 4 FINAL PLAN: train the job-by-job path and the step-by-step path, and score flows as graphs
(Base: pragmatic-laptop, with ideas added from process-curriculum and dense-structural. Paths are relative to "/home/user/slm-for-rpa-v1.0/rpa model/". All data is made by code or is the model's own output checked by code. No outside model or AI-made text is used.)

## A) New training-data approach

**Step 0, before any new data (about 3 h total):**
- Run the ready round-3 kit (3jobs) as the control. Round 4 is judged against 3jobs, not 2e2.
- Add an oracle mode to local/score_split.py: feed the gold job split into Router._split_run.
  - If oracle split minus model split is 8 or more of 150, splitter error dominates: raise G2 to 18% and lower G1 to 24%.
  - Otherwise keep the shares below.

**G1. Wired job rows** (extend make_jobs_data.py's link_job and compose_jobs; do not write a separate generator)
- New file training/wire_flows.py indexes the outputs of dataflow_families by type, using StrictCheck.out_type and in_type.
- It rebinds one input of job B to job A's variable. If the types differ, it inserts a glue step from glue_drills.
- A hand-kept allow-list (about 40 producer-consumer pairs) prevents odd pairs.
- Every row must pass StrictCheck (no dead outputs, read-after-write) and Checker.
- Each row stores `parts` and `glue_edges`. This is the wired gold the reward needs.
- Request side: B refers back ("those files", "the table from before"). 60% of rows have no sequence word. Includes 3-job chains.
- Caps: 40 rows per action sequence and 25 per sentence skeleton. The skeleton key is the request with literals masked by reword.py.
- Example job row:
  `Save the attachments from unread mails to D:\in.` / `Variables: files (List, from job 1)` / `### Context ...` => `Plan: 1. loop files: file/copy` + `Flow: {...reads $files...}`

**G2. Splitter rows with new grammar** (new training/request_grammar.py)
- Clause forms: nested clauses ("after saving each attachment, ..."), purpose clauses, list forms, back-references, no joiners, and long Hinglish (the 200-character limit is lifted).
- Job texts must read like a person wrote them. This replaces the chunk_request plan wording.
- 30% are single-job requests, so the splitter learns not to over-split.
- Example: `har unread mail ka attachment D:\in me save karo aur un files ko zip karke boss ko bhejo` => `Jobs: 1. save unread mail attachments to D:\in 2. zip those files and mail the zip to boss`

**G3. State rows (kind "continue")** (new training/make_state_rows.py)
- Cut G1, composed and dataflow_big golds at job boundaries (prefix_jobs) and data links (link_cuts).
- Example:
  `<request>` / `### Done so far: 1. mail/get_unread -> $mails 2. loop $mails: mail/save_attachments -> $files` / `### Live variables: $files(List)` / `### Context ...` => the next job's Plan+Flow, or `All parts done.`
- 15% are stop rows and 10% are distractor rows (a block that is already written sits in the done list; the target is the next new block).
- 30% of prefixes come from the model's own sampled long answers, cut at the longest prefix that aligns correctly with the gold. The continuation comes from the gold (DAgger style).
- Depth 3 and 4 appear only as state or job rows, so nothing is cut at the 2020-token cap.
- Served by a new Router._step_run, which loops until the model writes the stop answer. This also covers requests with no sequence word.

**G4. Fix rows from the model's own failures** (gen_fix.py format)
- Sample k=4 on job and state prompts. Label failures from a code diff against the gold, for example: "steps 6-9 repeat steps 2-5", "job 3 (mail the report) is missing", "never reads $files", "delete sits outside the loop".
- Add the code corruptions dup_block, drop_job and unwire to gen_fix.py.
- Row: previous flow + problems => gold.

**Format A/B (plan-lite):** plan lines become ids only ("1. excel/open > 2. loop files: file/copy").
- Gated by a probe: if the 289 set drops more than 2, keep plan descriptions.
- Either way, 35% of base rows stay in the old format.

**Mixture, recipe "4jobs"** (about 75k rows, rendered in the serving ctx version through make_round3_data's refresh):

| Part | Share |
|---|---|
| G1 job rows | 28% |
| G3 state rows | 15% |
| G2 split rows | 10% |
| G4 fix rows | 8% |
| REFINE3_BASE short singles (synth_train removed) | 32% |
| 3jobs job rows | 4% |
| replay | 3% |

## B) New reward function: reward_v4 (training/reward_v4.py, called from rl_setup.reward when reward=="v4")

**Reading the answer**
- Parse with F.parse_answer(expand=True), but log every edit the expander makes.
- r = names declared that were neither given nor made, plus steps session_fix would change.
- a and g = the real actions of the answer and the gold (core/log, set, comment and delay removed). core/loop and core/if count as structure.
- Alignment: LCS with eval_pc id-alternative lists as matches, one-to-one, ties broken by edges preserved.

**Terms (weights sum to 1.0)**

| Term | Weight | How it is computed | Why |
|---|---|---|---|
| F1 | 0.25 | P = m/\|a\|, R = m/\|g\| | Recall with a cost for padding |
| wire | 0.20 | Share of gold edges reproduced between aligned steps (producer out key -> consumer arg key, including glue_edges and "reads given var v") | Assembly is the bottleneck |
| D | 0.10 | (reads made earlier / reads) × (outputs consumed / outputs) × (1 − type mismatches / edges), checked by StrictCheck on the raw answer | The expander declares missing names silently, so broken wiring costs nothing today |
| struct | 0.10 | Share of aligned steps whose parent container (through the aligned parent) matches the gold; needs a non-flattening walk | Nesting is currently lost |
| order | 0.05 | Concordant share over aligned pairs that the gold DAG orders (a data-flow path or the same session) | Valid alternative orders are not punished |
| J | 0.10 | min over gold parts of ½(step recall + edge recall), with glue as its own part; for one part, J = F1 | A dropped or unwired job cannot hide behind the others |
| exact | 0.15 | a == g, wire == 1 and struct == 1 (core steps ignored) | The whole-right target |
| ended | 0.05 | The answer ended itself | |

**Total**

    base = Σ weights × terms
    if V == 0: base = min(base, 0.45)     # V = vars_ok + read-after-write + no dead outputs + every needed given var is read
    R = clip(base − overrun − dup − loop − repair − length, 0, 1)

**Penalties**
- overrun = 0.30·clip((|a|/|g| − 1.10)/0.60, 0, 1)
- dup = 0.20·duplicate_actions(a, min_run=2), on real actions only
- loop = 0.10·min(1, |L_a − L_g|), symmetric
- repair = 0.15·min(1, r/|g|)
- length = 0.05 past 1.5× the gold's tokens + 64

**Removed:** plan, coverage, core-padded recall and the solved bonus.

**Other prompt types**
- Stop and state rows: "All parts done." scores 1 when the state covers the request and 0 otherwise. An extra block after full coverage scores 0.
- Clarify prompts: 1.0 if the question names the missing slot (slot keyword set from gen_clarify), otherwise 0.3; −0.3 if over 300 characters. A question on a flow prompt scores 0.
- Split rows: 0.6·job-count match + 0.4·mean best-match token F1. −0.3 if a gold job is uncovered, and −0.3 if any predicted job has under 50% of its content words in the request (guards against invented jobs).

**No-gold mode (ranking only)**
- Clauses come from request_split. Each clause is matched one-to-one to a live step in its catalog top-6. Plan-text matching is dropped.
- R_ng = 0.4D + 0.3·coverage + 0.2V + 0.1·ended − penalties.
- Used only to rank answers inside a group. Never mixed into advantages with gold rewards.

**Proof tests**
- tests/test_reward_v4.py: the gold scores at least 0.95. Each of these scores at least 0.3 below the gold:
  - padding with distinct steps
  - repeats broken up by logs
  - runs of 2 repeated
  - varied args on repeated steps
  - a plan without ids
  - wiring that only repair fixes
  - every name declared up front
  - a dead output
  - a step outside its loop
  - a missing last job
  - an unwired join
  - a generic clarify question
  - early stop when work is left
- An equal-quality alternative order of independent steps scores at least 0.95.
- training/local/reward_audit.py is blocking. It must show:
  - the gold beats each single code corruption in at least 98% of cases;
  - AUC against whole-right on logged dev answers is at least 0.90;
  - the AUC beats recall_in_order's.

## C) Training procedure (RTX 4060 8 GB)

0. **Control (about 3 h):** run the 3jobs kit and the oracle-split diagnostic. Round 4 starts from the 3jobs checkpoint if it is at least as good as 2e2 on 289 and composed-split; otherwise from 2e2. Reuse its job and split rows and refresh step.
1. **Reward build and audit (CPU, 1-2 days of coding):** no GPU work until reward_audit passes.
2. **Probe (about 30 min):** 20% of the 4jobs data for 1 epoch, run once with plan-lite and once without.
3. **SFT 4a (about 2.5 h):** about 40 min of CPU data generation, then 2 epochs at the round-2 learning rate (about 140M tokens at about 38k tok/s, about 1.1-1.5 h).
4. **Strict rejection sampling 4b (about 3-4 h):** this replaces make_rft_data's superset rule.
   - Sample k=8 on 6k job and state prompts. Budget 2-3 h; the earlier 1.2 h estimate is optimistic.
   - Keep an answer only if V == 1, exact == 1, |a| ≤ |g|, L_a == L_g, dup == 0 and it ended. Among kept answers, take the shortest.
   - Cap easy prompts at 25%.
   - If too few are kept, fall back to an equal real sequence. Never fall back to a superset test.
   - Failed samples become G4 rows.
   - Retrain: kept 40%, fix 20%, 4jobs replay 40%, 1 epoch.
5. **DPO 4c (about 1.5 h, only if loops or overrun persist):**
   - Chosen: a kept answer or the gold. Rejected: same prompt, R lower by at least 0.25 with a labelled failure.
   - Reference log-probs are precomputed offline, so only the policy sits in GPU memory.
   - Loss: DPO with β=0.1 + 0.2·NLL on chosen. 30% of each batch is short-anchor pairs (gold vs one corruption).
   - 5k pairs, 1 epoch, lr 5e-6.
6. **GRPO 4d (optional):** only if gates 4a-4c pass and R0 passes with v4.
   - Prompts: job and state rows plus 30% short anchors.
   - KL 0.02 to the SFT model; advantages divided by the group std.
   - 100 steps locally (about 1.2 h). Rent a GPU for 300+ steps only if the R1 checks pass at step 100.

## D) Measurement and kill rules

**Suite** (about 30 min per checkpoint):
- 289 set (base 83)
- composed 150 with split, with _step_run, and with oracle split (base 20 with split)
- 300 held-out wired job rows from unseen family pairs
- 150 held-out wired-composed requests at depth 2/3/4 with unseen frames
- 200 split rows with no sequence word
- About 60 requests hand-typed by the user. Eval only, never trained on. This is the only test that is not generator-made.

Reported for each set: whole-right, mean R, wire, glue recall, actions/needed, loops, second-half misses, stop-row rate.

**Gates**
- **Probe:** wired-job exact must rise by at least 8 points, or kill G1. Plan-lite is kept only if 289 drops by 2 or less.
- **4a go:** composed (best of split and _step_run) ≥ 30/150, 289 ≥ 80 and loops ≤ 7.
- **4a kill:** composed ≤ 23 or 289 ≤ 77, then revert to the control. Anything in between: one more epoch, then decide.
- **_step_run:** kill state rows if _step_run is below split mode by 3 or more, or if it stops early on more than 10% of requests.
- **4b keep:** composed +5 over 4a, loops ≤ 4a + 2, actions/needed ≤ 1.15, and 289 at most 2 below 4a. A loop rise over 50% is an automatic kill.
- **4c kill:** held-out pair accuracy below 65%, composed gain below 5, loops rising, or short solved dropping more than 2/64. On a kill, revert to 4b.
- **4d:** the R0 kill as today. R1 go = held-out wired exact +3 and 289 down at most 2. The hacking warning becomes a stop: actions/needed below 0.9 or above 1.15.

**Noise and selection**
- A result within ±3 of 83/289 and of composed is a null result. Do not run another SFT variant on the same data line.
- Re-run any promising checkpoint with 2 seeds; ±5 at n=150 is about 1 SD.
- Keep-best uses the held-out mean v4 R with the short-set floor. Never bpb, never join recall.

## E) Build list (in order)

1. local/score_split.py: oracle mode. Test: tests/test_score_split_oracle.py (gold split gives an exact gold flow).
2. ooa_reward.py: walk_tree, a non-flattening walk with container paths. Test: tests/test_walk_tree.py.
3. ooa_format.parse_answer: return the repair edit log. Test: tests/test_repair_count.py (a fully declared answer has r = 0; an answer with undeclared reads has r > 0).
4. training/reward_v4.py: alignment, edges, D, struct, order, J, penalties, no-gold mode, clarify and split scoring. Tests: tests/test_reward_v4.py (pinned hacks), tests/test_reward_v4_align.py (near-miss ids, 30 hand cases).
5. training/local/reward_audit.py: the blocking audit.
6. rl_setup.py: reward=="v4" hook, DUP_MIN_RUN set to 2 for v4, keep-best by mean R, KL and std options in patch_chat_rl. Test: tests/test_rl_setup_v4.py.
7. training/wire_flows.py: extends make_jobs_data link_job and compose_jobs, plus the allow-list. Test: tests/test_wire_flows.py (StrictCheck passes, glue_edges are non-empty, held-out pairs are absent, skeleton cap holds).
8. training/request_grammar.py and reword.py (Hinglish limit lifted). Test: tests/test_request_grammar.py (no sequence word in at least 60% of rows, literals survive).
9. training/make_state_rows.py and serving Router._step_run (about 60 lines in serving/request_split.py and ooa_server.py). Tests: tests/test_state_rows.py, and tests/test_render_parity.py (training and serving prompts are byte-equal at the same ctx version).
10. gen_fix.py: dup_block, drop_job and unwire. training/make_own_fix.py: diff labels. Test: tests/test_own_fix.py.
11. sft_setup.py: recipe "4jobs" plus a plan-lite flag in render_flow_answer. Test: tests/test_recipe_4jobs.py (shares, no synth_train).
12. local/make_rft_data.py: the strict keep rule (failures go to G4). Test: tests/test_keep_strict.py (a padded answer that contains the gold is rejected).
13. training/local/dpo_pc.py: offline reference log-probs plus RPO loss. Test: tests/test_dpo_loss.py.
14. training/local/round4_gate.py: copies round3_gate's decide pattern with the gates in D. Test: tests/test_round4_gate.py.
