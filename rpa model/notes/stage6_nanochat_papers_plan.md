# nanochat and papers: what to borrow next (study of 8 Dec 2026)

## 1. Summary

Most of what nanochat and the papers offer is already in the project. That includes the compose/swap/segment generators (GECA, SUBS at step size, CSL), the catalog lock (TOOLDEC), the plan and step builder, and the WSD-shaped LR schedule. The new pieces split into three groups.

**Things that change how the model uses what is already in its prompt.** Short read-only progress notes are injected in the middle of the answer, using the same mechanism as nanochat's forced-token tool loop. Per-clause study pairs are trained with noisy context.

**Data that targets coverage rather than row count.** Composition is sampled by how many contexts each action has appeared in. Sub-flows are swapped in place inside loop and if bodies.

**Cheap training switches nanochat leaves off.** These are Muon cautious weight decay in SFT, a document mask for packed rows, loss on the request tokens, and cooldown branches from one checkpoint.

The ServiceNow perfect-retrieval test gave only +1.3 for the SLM, and in our own runs 36 of 54 missing actions were already in the prompt. Both say the bottleneck is the model, not retrieval. Several items depend on numbers we have not measured yet: plan-line misses, oracle@N and per-action context counts. Those measurements come first. They cost no training and decide whether items 2-5 are worth their laptop hours. Everything below borrows methods only. It uses no outside weights and no outside model outputs.

## 2. nanochat: what we do not use yet

All file references are nanochat @92d63d4 unless marked as project files.

| Feature | File | What it gives us | Cost | Verdict |
|---|---|---|---|---|
| Forced-token deque with mask-0 injected results | `nanochat/engine.py` RowState.forced_tokens (l.164), Engine.generate (l.239-264); `nanochat/tokenizer.py` render_conversation l.209-215 (python_output mask 0) | A way to put short read-only notes (steps done, steps left) inside the answer. Our serving runs its own loop (`assistant/constrained.py` generate l.262 / generate_batch l.480), not Engine.generate, so we copy the pattern and do not get it for free. No training row has python_output parts today. | ~150-250 lines (hook in constrained.py, pause the catalog lock while forced tokens go in, renderer emits notes). No extra VRAM. Answers ~10-20% longer. One SFT run. | **Do now** (version 1: the decoder injects at each step close) |
| Muon cautious weight decay in SFT | `scripts/chat_sft.py` l.131-132 (wd=0.0); `nanochat/optim.py` l.178-180; `scripts/base_train.py` l.64, 302-304, 385-386, 522-527 | Our SFT has Muon WD 0 because it inherits that from nanochat. The AdamW groups keep fixed small WD (0.001-0.05). Turning Muon WD on is a cheap test for "memorize first, compose later". | ~10-15 lines in sft_setup.patch_chat_sft (arg + per-step write). Needs a long flat-LR stretch because warmdown to 0 also turns WD off. Runs 1-3x the length of 2d. | **Do now** (as an experiment) |
| WSD-style branching from one checkpoint | `scripts/chat_sft.py` get_lr_multiplier; project `training/sft_chunks.py` lr_for_span, OOA_STEP_OFFSET | The schedule shape is already used. Not yet used: start several 400-800-step cooldowns from the end-of-flat checkpoint (2d: chunk_003, step 2000), each with a different data mix. | No new code. Copy chunk_003 before chunk_005 is saved, because train_pc deletes chunk_{k-2}. ~17-33 min per branch. | **Do now** |
| Per-token loss (`loss_reduction='none'`) | `nanochat/gpt.py` forward | Lets us weight the request tokens (0.2 or 1.0) and normalize by the sum of weights. | ~20-40 lines in LOADER_NEW (project `sft_setup.py` l.208). | **Later** (A/B arm) |
| SDPA path with an explicit mask | `nanochat/flash_attention.py` _sdpa_attention l.77-110; `gpt.py` _compute_window_sizes | 6 of 8 d8 layers already use a dense causal+window mask at T=4096. ANDing in a per-conversation mask stops packed rows from seeing each other. | ~30-60 lines (doc ids from BOS in the loader, plumbing through forward). ~16 MB per micro-batch. Small slowdown on the 2 L layers only. | **Later** (cheap A/B, small expected gain) |
| Smear gate + KVCache.prev_embedding | `gpt.py` l.184-186, 475-492; `engine.py` l.103-137 | Weak built-in relative of Canon layers. It is the baseline, and its cache state is the template if we ever add Canon. | n/a | **Later** (only with Canon) |
| FP8 training | `nanochat/fp8.py`; `base_train.py` l.47-48, 167-192; dev/LOG.md | Nothing for us. nanochat found it slower at d12. It is ~4x slower without torch.compile, and train_pc runs with compile off on Windows. | n/a | **Skip** |

## 3. Papers

### Composition (new combinations of known steps)

| Paper | Finding | How we use it | Laptop cost | Verdict |
|---|---|---|---|---|
| Coverage Principle / "Characterizing Pattern Matching and Its Limits on Compositional Task Structures" (Chang et al., 2025-26, arXiv 2505.20278 v3) | How many training contexts show a fragment's equivalence predicts whether an instance succeeds. Path ambiguity is a barrier, and chain-of-thought does not remove it. | Count distinct neighbour/slot/block contexts per action (our proxy, not the paper's measure). Check whether the 36 in-prompt misses have low counts. If they do, sample round 2e inversely to context count, restricted to pairs the action graph allows. Make plan wording one-to-one with the step structure. | CPU only, ~100-250 lines | **Do now** (measure first) |
| Type Diversity Enables Transformers to Generalise Compositionally (Moisio, Creutz, Kurimo, 2026, arXiv 2609.13144) | In varied COGS/SLOG data, type diversity predicts generalisation for both structural and lexical tests. | Supports spreading the generator over more distinct block/slot types, not more rows of the same ones. | Part of the item above | **Do now** (as support) |
| Composition Equivalence and Module Coverage (Pruthi et al., NeurIPS 2026 E&D, arXiv 2611.13498) | Direct models generalise mostly through equivalences. Accuracy falls as module-coverage shift grows. Benchmarks with equivalences overstate generalisation. | Build a held-out split whose action pairs and block placements never occur in training. Check whether our short-request 92-98% is helped by checker-equivalent sequences. | Eval split, hours | **Do now** |
| Human-like systematic generalization through meta-learning, MLC (Lake & Baroni, Nature 2023) | A 1.4M-param model trained on episodes whose mapping is re-randomized each time reaches <1% error on SCAN/COGS lexical splits. It has 100% error on the length and novel-structure splits. | Per-clause study pairs (similar short request + outline, ~160 chars each, within the 4800-char budget). Vary variables, literals and apps so copying is needed. Add copy-query rows. Include distractor pairs that the target ignores (48% of v4's wrong plan actions were copied from bad examples). Composed targets must cover long-set lengths. | ~200+ lines of rendering, one SFT run | **Do now** (in round 2e) |
| Can Models Learn Skill Composition from Examples? (Zhao et al., NeurIPS 2024, arXiv 2409.19808) | Training on 2-3-skill text improved 4-5-skill composition and held-out skills (7B/13B, free text). | Add a k=3/4/5 eval split to compose_flows.py with two variants: train-tier pairs only, and at least one test-tier pair. Raise MAX_REQUEST/MAX_JSON for this split only, and check the 4096 fit. | Hours, no training | **Do now** |
| SUBS (Yang, Zhang, Yang, NAACL 2022, arXiv 2205.01538); SpanSub/L2S2 (Li, Wei, Lian, ACL 2023, arXiv 2306.02840) | Swapping aligned text span + subtree helps: large gains on SCAN/COGS, small on GeoQuery (+1.2% for L2S2). | In-place swap of a loop/if/try body between rows, with its clause, from generators that emit per-clause metadata (gen_long, compose_flows). Filter with ooa_reward.problems + StrictCheck + flow_refine and keep held-out tiers. Oversample swaps that bring in actions the checkpoint misses. | ~0.5-1 day of code, CPU minutes | **Later** (after 2d shows whether misses are mid-flow or at joins) |
| GECA (Andreas, ACL 2020, arXiv 1904.09545); CSL (Qiu et al., NAACL 2022, arXiv 2112.07610) | Recombination augmentation. CSL samples from an induced grammar, and its gains rest on a pretrained seq2seq model. | Already done as compose_flows (2d), app_swap and gen_long. These papers add citations only. | none | **Already used** |

### Long requests

| Paper | Finding | How we use it | Laptop cost | Verdict |
|---|---|---|---|---|
| Position Coupling (Cho et al., NeurIPS 2024, arXiv 2405.20671); Arithmetic Transformers Can Length-Generalize in Both Operand Length and Count (Cho, Cha, Bhojanapalli, Yun, ICLR 2025, arXiv 2410.15787); Abacus (McLeish et al., 2024, arXiv 2405.17399) | Giving related tokens the same position ID gives 6-7x length generalization on arithmetic. All results are on one-to-one synthetic alignments. | Plan lines are already numbered, steps are s1..sN and plan_coverage exists. New and cheap: emit `"id":"sK"` in the compact JSON, with K equal to the plan line number. First count how many misses are "in the plan, dropped from the JSON"; if few, skip. A step-index embedding is >1 day of work (forward, KV decode, optimizer assert, checkpoint load, random offset). | Half a day + re-render + 1 SFT run | **Later** (gated on the plan-vs-JSON count) |
| The Impact of Positional Encoding on Length Generalization (Kazemnejad et al., NeurIPS 2023, arXiv 2305.19466) | NoPE extrapolates best on from-scratch synthetic tasks. Scratchpad format matters, and no format is best everywhere. | Our failure is composition at seen lengths, so NoPE (which needs a re-pretrain) is out. Keep only a plan-format ablation: terse vs indexed vs no plan. | 2-3 short SFT runs | **Later** (low priority) |

### Structured output

| Paper | Finding | How we use it | Laptop cost | Verdict |
|---|---|---|---|---|
| Coder-Reviewer Reranking (Zhang et al., ICML 2023, arXiv 2211.16490) | Reranking by p(program\|instr)·p(instr\|program) gives up to +17% absolute over coder-only. The reviewer is the same LM prompted in reverse. | In ooa_server/step_builder, replace "first verified" with the best sum of length-normalized forward + reverse log-prob among verified samples. Reverse rows (flow->request) go into the same SFT run. Gates: oracle@N on the long/missing cases, and a contrastive check that dropping one action lowers log p(req\|flow) on >80% of pairs. | ~100 lines + 10-20% more rows; scoring <1 s | **Later** (only if oracle@N is clearly above 3/24) |
| Toolformer (Schick et al., 2023, arXiv 2302.04761); Scratchpads (Nye et al., 2021, arXiv 2112.00114) | Inline tool results; model-written intermediate steps with loss on them. | Toolformer is the precedent for mask-0 notes (section 2, row 1). Scratchpads support model-written progress, which is the riskier version 2. | see section 2 | **Do now** (v1) / **Later** (v2) |
| Grammar-Aligned Decoding (Park et al., NeurIPS 2024, arXiv 2405.21047); TOOLDEC (Zhang et al., 2023, arXiv 2310.07075) | Local masking can distort the distribution. FSM-constrained tool calls remove syntax errors. | TOOLDEC is already our catalog lock. GAD distortion is ~0 for a single-token action slot. Useful extra: log the masked probability mass at each action slot (extends n_changed) as a retry or tiebreak signal. | ~20-30 lines | **Later** (low) |
| Fine-Tune an SLM or Prompt an LLM? Low-Code Workflows (Marquez Ayala et al., KDD 2025 workshop, arXiv 2505.24189) | Perfect retrieval adds +1.3 for the SLM and ≤~4 for any model ("most errors are model errors"), with an already fine-tuned retriever. The SLM was best on implied steps (65.1 vs 57.6-58.5) thanks to labelled implied steps. | Spend effort on how the model uses its context, not on retrieval. Generator rule: always write the look-up/read step before loops and branches, even when unstated. Score "missing earlier step" as its own error type. | Generator rule, hours | **Do now** |
| FlowMind (ICAIF 2023, arXiv 2404.13050); AutoFlow (2024, arXiv 2407.12821) | Prompting and RL that rely on large outside models. | Nothing beyond the API grounding we already have. | none | **Skip** |

### Small-model training

| Paper | Finding | How we use it | Laptop cost | Verdict |
|---|---|---|---|---|
| Grokking (Power et al., 2022, arXiv 2201.02177); Grokked Transformers are Implicit Reasoners (Wang et al., NeurIPS 2024, arXiv 2405.15071) | WD helped generalization most. Composition is learned via grokking, at a speed set by the inferred/atomic ratio, but it still fails out of distribution. Grokking took 10-100x+ the steps needed to fit. | Muon WD 0.1 / 0.28 in SFT with a long constant-LR stretch. Pick checkpoints on held-out composed shapes, not val bpb. Budget 3-5x before calling it negative. It will not help actions that never co-occur in composed rows, so check that first. | ~10-15 lines; runs of 1-5x 2d | **Do now** (experiment) |
| Scaling Laws and Compute-Optimal Training Beyond Fixed Durations (Hägele et al., NeurIPS 2024, arXiv 2405.18392) | Constant LR + a 10-20% cooldown matches cosine, and cooldowns can branch from any point. SWA/EMA helps but does not replace a cooldown. Not tested for SFT data mixes. | Branch cooldowns from 2d's step-2000 checkpoint to compare data mixes, always with a 2d-mix control branch. Confirm the winner with one full run. | ~17-33 min per branch | **Do now** |
| Analysing the Impact of Sequence Composition on LM Pre-Training (Zhao et al., ACL 2024, arXiv 2402.13991) | Intra-document causal masking helps in pretraining. Applying it to SFT is our extrapolation. | Document mask for packed SFT rows (PACKING=0.9, neighbours chosen by length only). Optional arm: restart RoPE per conversation. Expect a small gain; it is not a composition fix. | ~30-60 lines, 1 A/B run | **Later** |
| Instruction Tuning With Loss Over Instructions (Shi et al., NeurIPS 2024, arXiv 2405.14394) | Loss on the instruction helps mostly with long instructions, short outputs and few examples; it reduces overfitting. (The 0.1-0.3 weight idea is from arXiv 2401.13586, not checked.) | A/B with request weight 0 / 0.2 / 1.0, normalized. Our row count is probably above the paper's low-data regime, so treat it as a regularizer test. | ~20-40 lines, 1 run per arm | **Later** |
| Early Weight Averaging (Sanyal et al., 2023, arXiv 2306.03241); When, Where and Why to Average Weights? (Ajroldi et al., ICML 2025, arXiv 2502.06761) | LAWA/EMA speed up training a lot, but the gain is ~0 once LR is annealed to 0. | Average only flat-phase chunk checkpoints as a probe for stopping earlier. Do not average the warmdown chunks. No evidence for a composition gain. | Offline script, minutes | **Later** (cheap probe) |
| Physics of LMs Part 4.1 (Allen-Zhu, NeurIPS 2025, arXiv 2512.17351); Part 4.2 (arXiv 2611.24963) | Canon layers (short causal depthwise conv) add reasoning depth in synthetic playgrounds under 100M params. At 1.3B/100B tokens the architecture gains "all but disappear", and latent two-hop stays unsolved. | d8 vs d8+Canon A/B after the data fixes, with smear as the baseline. Zero-init lets us warm-start from the current d8. | ~80-150 lines + re-pretrain ~0.6 day + SFT | **Later** |
| Scaling Data-Constrained LMs (Muennighoff et al., NeurIPS 2023, arXiv 2305.16264) | Pretraining repetition up to ~4 epochs is nearly as good as fresh data; value fades toward ~16. | Only for a future re-pretrain: repeat our corpus rather than grow the model. It does not apply to SFT shape repetition. | none | **Skip for now** |

## 4. Plan

All changes are scored on the 289-request benchmark in auto mode, against the installed model. We report set 3 (24 long), the composed set, beginner and short sets, needed-action recall, and the "missing but in prompt" count, and we use a sign test on gained/lost requests (2c2 vs v7 was 54 vs 50, p = 0.39, so single runs are noisy). Laptop hours assume ~2.5 s per 32k-token step, so a 4000-step 2d-sized run is ~3-4 h, plus one 289 scoring run each.

1. **Measure before building (gates).** Score the 2d checkpoint and record four things:
   - (a) of the 36 in-prompt misses, how many are also missing from the plan line (the cap for plan-only notes and index ids);
   - (b) oracle@N on the 24 long and the missing-action cases, N=8-16;
   - (c) per-action training context counts for the missed actions;
   - (d) the new k=3/4/5 compose split and the held-out module-coverage split.

   Expected effect: none on the score. It tells us which of items 2-5 can work. Laptop: ~1 h of 2d scoring + N-sample runs on the long set (~1-2 h). The rest is CPU.
2. **Mid-answer progress notes (mask-0, version 1).**
   - Add a forced-token hook in constrained.generate/generate_batch at each step close, and pause the catalog lock while it runs.
   - Build the "left:" note from prompt hints + action graph + the step builder's per-clause hits, with the plan line as only one input.
   - Training notes are built the same way, with noise and dropped items.

   Expected effect: fewer in-prompt actions dropped in long flows. Target: set 3 up from 3/24 and the in-prompt miss count down from 36. Short sets must stay at 92-98%. Measure on the 289 with a sign test vs 2d. Laptop: one SFT run (~3-4 h) + scoring.
3. **Round 2e data: coverage-weighted composition + per-clause study pairs.**
   - Sample new compositions inversely to the per-action context count, within graph-allowed pairs.
   - Always include the implied look-up/read step before loops and branches.
   - Add MLC-style per-clause outline pairs with varied variables/apps, copy rows and distractor pairs.
   - Cover the k=4-5 lengths.

   Expected effect: higher recall on held-out combinations and on k=4/5. Fewer "missing earlier step" errors. Measure on the 289 (composed and set 3 up, nothing else down) plus the held-out coverage split. Laptop: data on CPU; first pick the mix with 2-3 cooldown branches from 2d's step-2000 checkpoint (~0.5 h each incl. control), then one full run (~3-4 h).
4. **Cheap training switches, tested as cooldown branches, then one full run.**
   - Muon cautious WD (0.1 / 0.28) with a longer flat LR.
   - Document mask for packed rows.
   - Request loss at weight 0.2.

   WD and the mask are weak tests in a short cooldown, so the WD arm gets its own long run (2-3x 2d) with checkpoints chosen on held-out composed shapes. Expected effect: small, possibly zero. Measure on the 289 composed/set 3 vs a control branch on the same data. Laptop: ~2 h of branches + one long WD run (~8-12 h).
5. **Reverse-likelihood reranking, only if gate 1(b) passes.** Add flow->request rows to the next run. Among verified samples, pick the best forward + reverse log-prob, with critic coverage as a tie-breaker. First run the contrastive check (dropping an action lowers log p(req|flow) on >80% of pairs). Expected effect: gains only up to oracle@N. Measure on the 289 in the best-of-N (ultra) path and report median time per request. Laptop: +10-20% rows in a run already planned (~0.5 h extra) + ~1 h scoring.

## 5. Skip and why

- **FP8 training.** nanochat found it slower at d12, and our model is narrower. It is ~4x slower without torch.compile, which is off on Windows. We are not short of memory at batch 1.
- **NoPE / re-pretraining for position encoding.** It addresses extrapolation past training lengths. Our failure is composition at lengths we already train on, and it would need a full re-pretrain.
- **ASAp / grammar-aligned resampling.** Distortion is ~0 on single-token action slots, and it needs many samples per prompt. Keep only the masked-mass log.
- **More recombination by concatenation (GECA/CSL style).** Already done in compose_flows, app_swap and gen_long.
- **Averaging the last warmdown checkpoints.** It gives ~0 on an LR annealed to 0, and there is no evidence for a composition gain.
- **Per-shape "4 exposures" cap citing Muennighoff et al.** That paper is about pretraining token repetition, not SFT shapes. Any cap is our own hypothesis.
- **FlowMind / AutoFlow and RL with a judge model.** Both depend on large outside models. Stage5 already rules out RL at 72M.
- **Learned adversarial span sampler (L2S2).** Use our own validation misses to oversample swaps instead.
- **Step-index embedding (position-coupling proper) and Canon layers.** Not now. Each needs more than a day of model/engine changes or a re-pretrain, and the evidence for a composition gain is indirect. Revisit after items 1-4.
