# Karpathy's recent work and what we take from it (8 Dec 2026)

| Date | Work | What it is | Link | Use for us |
|---|---|---|---|---|
| 2026-10-31 | HackerTube | Blog post. He had Claude Code build a site of videos recommended in Hacker News comments. He wrote no code himself. | https://karpathy.bearblog.dev/hacker-tube/ | low |
| 2026-08-01 to 09-07 | nanochat `experiment_refactor` branch (unmerged, last commit 07620a2) | His newest nanochat work: a functional gpt.py, a flat-tape MuonAdamW, one run.sh, packed shards, a "thin SFT", and fixes for small or CPU runs | https://github.com/karpathy/nanochat/tree/experiment_refactor | low |
| 2026-07-03 | nanochat master up to 92d63d4 | Cleanup and optimizer commits: MuonEq/Muon+, a unified optimizer, dtype fixes, HF and the report module removed. 2ce972a fixes token_bytes and makes bpb read about 0.05% higher | https://github.com/karpathy/nanochat/commits/master | low |
| 2026-05-19 | Joins Anthropic's pre-training team | News article (TechCrunch). He says he plans to return to education work "in time" | https://techcrunch.com/2026/05/19/openai-co-founder-andrej-karpathy-joins-anthropics-pre-training-team/ | low |
| 2026-04-30 | Sequoia Ascent 2026 summary | Talk summary on his blog, written by AI and cleaned up. Covers jagged capability and doing RL in domains you can check | https://karpathy.bearblog.dev/sequoia-ascent-2026/ | low |
| 2026-04-04 | LLM Wiki | Gist: an agent maintains a markdown wiki with an index.md and an append-only log.md | https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f | low |
| 2026-03-09 / 03-14 | Leaderboard runs 5-6 (autoresearch rounds 1-2) | Time to GPT-2 fell from 2.02 h to 1.80 h, then to 1.65 h. Changes found at d12 carried over to d24. Smear and backout became helpful | https://github.com/karpathy/nanochat/blob/master/dev/LEADERBOARD.md | low |
| 2026-03 | autoresearch + program.md | An agent repeatedly edits train.py under a fixed budget and keeps a change only if the metric improves. Includes advice for small GPUs | https://github.com/karpathy/autoresearch | medium |
| 2026-02-12 | microgpt | Blog post: a 200-line GPT with no dependencies, about 4k params | https://karpathy.github.io/2026/02/12/microgpt/ | low |
| 2026-01-31 | "Beating GPT-2 for <<$100" (Discussion #481) | Lists what helped and what did not. Best tokens:params ratio is about 10. Warns that "small-scale tuning doesn't transfer" | https://github.com/karpathy/nanochat/discussions/481 | medium |
| 2026-01-07 | nanochat miniseries v1 (Discussion #420) | Depth sweep d10 to d20. Fitted compute-optimal tokens:params is about 8 | https://github.com/karpathy/nanochat | medium |
| 2026-01-03 | rustbpe (maintenance update) | Rust code for training BPE tokenizers. nanochat already uses it | https://github.com/karpathy/rustbpe | low |
| 2025-12-19 | 2025 LLM Year in Review | Essay: RLVR as a main training stage, and "benchmaxxing" | https://karpathy.bearblog.dev/year-in-review-2025/ | low |
| 2025-11-29 | The space of minds | Essay: a model's abilities follow the objective it was optimized on | https://karpathy.bearblog.dev/the-space-of-minds/ | low |
| 2025-11-17 | Verifiability | Essay: tasks are easy to automate when attempts can be reset, made cheaply and scored by a program | https://karpathy.bearblog.dev/verifiability/ | low |
| 2025-11 | llm-council | Unmaintained app where several hosted LLMs answer and rank each other | https://github.com/karpathy/llm-council | low |
| 2025-10-24 | Counting r in strawberry, and adding abilities (Discussion #164) | A synthetic task generator with many templates, short drill tasks mixed in, and a "data engine" loop. RL is listed as future work | https://github.com/karpathy/nanochat/discussions/164 | high |
| 2025-10-17 | Dwarkesh podcast: "AGI is still a decade away" | Interview. Covers the "cognitive core" versus memorization, synthetic data quietly collapsing, and judges that can be gamed | https://www.dwarkesh.com/p/andrej-karpathy | medium |
| 2025-10-01 | Animals vs Ghosts | Essay replying to Sutton: pretraining as "crappy evolution" | https://karpathy.bearblog.dev/animals-vs-ghosts/ | low |
| 2025-06-17 | Software Is Changing (Again), YC keynote | Talk: Software 3.0, the autonomy slider, keeping AI "on a leash" | https://www.youtube.com/watch?v=LCEmiRjPEtQ | low |

## What we take

1. **Build a compositional generator, after #164.** Generate new step combinations and lengths from our own templates, hold out whole combinations for eval, and mix in short drills such as "phrase → one action + params" and "plan → JSON for step k". Then add a data-engine pass that produces more of the combinations the model fails. Also measure diversity across the whole dataset: count distinct shapes, step bigram/trigram coverage, and train/test shape overlap (Dwarkesh collapse warning). *Effect:* this goes straight at the memorization of about 3,300 shapes and the 3/24 long-request score. *Laptop cost:* data generation is CPU only, plus one SFT retrain of a few hours.
2. **Bucket the autoresearch scoreboard.** Add short, long and novel-combination buckets to ooa_eval_frozen.py and rebuild frozen/ once. Change loop.py so a change is kept only if the long and novel buckets do not drop. Log torch.cuda.max_memory_allocated and count anything over about 7.5 GB, or an OOM, as a crash. *Effect:* the loop stops rewarding further memorization. *Cost:* a small code edit, no extra GPU time.
3. **Point the loop at the settings most likely to drive memorization.** Lower flow_repeat (now 15x), vary the data mix, try WINDOW_PATTERN "L", and add a flag that turns smear and backout off (smear strengthens bigram features). Keep the budget in tokens, not wall-clock time, and confirm any win with one full-length run, the way Karpathy checked d12 wins on d24. *Effect:* probably small to moderate, and the buckets above will measure it. *Cost:* many short runs on the 4060, run overnight.
4. **Check how many tokens the base model was pretrained on.** At a tokens:params ratio of 8 to 10, a 71.6M model wants about 570M to 720M tokens. If our base got far less, it is undertrained. A d4/d6/d8 sweep is only worth running if each model is scored on the novel-combination split. *Effect:* tells us whether the problem is capacity or data. *Cost:* checking is free. Extending pretraining takes a few days on the 4060.
5. **Write a reward check that needs no gold flow.** Today ooa_reward caps the score at 0.75 without a gold flow. Add a check that the flow covers every step the request asks for, so RL, self-improvement rounds and best-of-N selection at inference can work on any new request. Do this only after pass@k on novel combinations is above 0. *Effect:* lets RL and self-improvement train on the long requests the model fails. RL only sharpens answers the model already produces sometimes. *Cost:* a moderate code change. RL on a d8 fits in 8 GB.

## Not for us

- **Ruled out by the own-model rule:** ClimbMix (probably contains LLM-generated text), llm-council outputs, and any outside LLM used to filter or label data (as in HackerTube and jobs).
- **Gives nothing to adopt:**
  - jobs (a BLS job-market treemap) has nothing for training.
  - Multi-token prediction needs +13 GB and showed no gain.
  - Retraining the tokenizer would break the v6 base, and v7 already gives each action its own token.
  - The master optimizer commits give only marginal loss gains.
- **Caution:** do not compare bpb across code from before and after 2ce972a. Never tune the generators, the RL prompt pool or the reward against the 24 long-request test prompts.
- **Essays and talks** (Year in Review, Verifiability, Space of Minds, Animals vs Ghosts, Sequoia, YC keynote) and the Anthropic news are background reading only.

## Update (8 Dec 2026, second pass): nanochat `experiment_refactor` details and what they mean for v7

Sources read: commits 437943b (Sep 7, "one run.sh, packed shards, a thin SFT, a hard prune"), 61ac81c (Jul 4, smear
gate deleted), c833469 (Aug 2, explorations), `dev/LOG.md` on that branch, Discussions #481 and #164. No Karpathy post
on nanochat after Sep 7; his Nov posts (HackerTube, TristanTube, a US Civilization map built with Claude) are not
about training. karpathy.bearblog.dev could not be reached from this session.

| Finding (his numbers) | v7 today | Action |
|---|---|---|
| Value embeddings: alternating layers best; "any reduction (low-rank, sharing, projections) hurt" (#481) | ONE shared VE table (`ve_mode="shared"`) to cut tables from 67% to 21% | Test `ve_mode=per_layer` (shape B's per-layer variant is 78.5M) in round 2 on flow accuracy; his result is at GPT-2 scale, ours is a 72M model where the tables were the cost |
| Smear gate deleted: worth ~1.4% compute at d24, 2.6% at d12, fading with scale (61ac81c) | smear kept | At 72M (smaller than d12) smear still helps: keep |
| Backout: no improvement, +2 GB (#481) | kept | Low priority ablation |
| Tokens:params ~10 compute-optimal, 12 slight overtrain; README fast run uses 8 | 20 (1.43B tokens) | Not undertrained; 10B-token pretraining is not the next lever |
| SFT: warmdown ratio 0.5 best; init-lr-frac 0.8; warm-started optimizer "slightly better"; more epochs on the small skill sets (MMLU 1->3, GSM8K 2->4) (LOG 2026-02-16) | Same schedule (`train_pc.py`: 0.8, warmdown over the second half, optimizer loaded) | Already matched. Epochs: give the hard, small sets (long / composed flows) more views, not the big easy ones |
| "Format primer": small models "do not do multiple choice without the primer" (README) | - | Same idea as #164's SimpleSpelling: short drill rows for the hard format (one step's JSON, plan line -> action) |
| #164: template variety for prompts, explicit delimiters for hard tokens, an easier auxiliary task so the loss lands on the hard part, simulated mistakes with recovery, a data engine for failures | gen_fix has mistakes + recovery; composition generator in 2d | Build drills + data engine next |
| Negative at his scale: MTP (+13 GB, no gain), softcap on relu², per-head Muon, attention / smear gates, learnable RMSNorm | MTP and gates off in plain v7 | Nothing to add |
