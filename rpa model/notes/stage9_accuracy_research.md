# What else could raise long-flow accuracy (research, 9 Dec 2026)

A research agent searched 2024-2026 work; only github.com pages could be opened from this session (arxiv and
huggingface were blocked), so most numbers below come from search snippets and must be checked against the papers
before anyone relies on them. Most evidence is from 1B-13B models or synthetic tasks; for a 72M model every effect is
an extrapolation.

Already measured here, relevant to the ranking: graph + hints put 72.8% of needed actions into the prompt (600
held-out requests); on set 3, 36 of 54 missing actions WERE in the prompt (7 Dec). So both retrieval (about a quarter
never offered) and assembly (offered but not used) lose actions.

| # | Technique (not done yet) | Evidence (snippet unless "opened") | Cost | Plan |
|---|---|---|---|---|
| 0 | Oracle ablation: score long requests with (a) the gold action set in the prompt, (b) gold clause split, (c) gold plan; check flow length vs the longest SFT row | Diagnostic | < 1 h CPU | **First** |
| 1 | Own trained action retriever / per-clause action predictor (72M trunk + head, hard negatives from look-alike drills), unioned with BM25 | TinyAgent Tool RAG: tool recall 0.998 vs 0.949 (README opened); ServiceNow NL->JSON workflows trained a domain retriever | 1-3 h GPU | First, if 0(a) shows a big jump |
| 3 | Diversity, not volume: real human requests; sub-tree recombination (SUBS); cap per template; always mix atomic + composed | Type diversity -> composition (2026); easy+hard mix necessary (COLT 2025); WorkflowLLM seeded with real shortcuts (opened) | Human time + 2-4 h SFT | First (gold set + pilot) |
| 4 | RL with gold-backed partial credit (action F1, inputs, checker, exact bonus) on composed requests | RL on depth-2 compositions generalises, RFT does not (ICLR 2026); SmolLM-135M tool calls 21% -> 37% exact with GRPO (repo opened, 100 examples); TinyZero 0.5B fails on sparse reasoning (opened) | 4-12 h GPU; needs v7 wired into chat_rl | After the RFT result |
| 5 | Learned verifier / reranker from own samples, then best-of-16-32 | V-STaR +4-17% (7-13B) | 1-3 h | Only if pass@16 >> pass@1 (the RFT kit reports pass@8) |
| 2 | Retrieve whole similar flows per sub-process; train copy-and-edit with anonymised action ids (CASPER) | Seq2seq 140M-1B evidence | 2-4 h + longer prompts | Later |
| 6 | Step-level beam search pruned by the checker + a step scorer | Math evidence only | 2-4 h + latency | Later |
| 10 | RFT as a length curriculum (n parts -> n+1), strict filtering | Self-improvement 10 -> 100 digit addition (ICML 2025) | 1-2 h / round | Extends the RFT kit |
| 9 | Full JSON grammar decoding | Validity 79-93% -> 100% for 0.6-4B, little task gain | 1-2 days code | Later |
| 7 | Own ~300M teacher, distil to 72M (on-policy) | On-policy distillation (Thinking Machines 2025) | 2-3 days pretrain + SFT | After 1-4 show a 72M ceiling |
| 8 | Canon layers + quarter RoPE at the next re-pretrain | Physics of LMs 4.1 / 4.2 (code opened) | ~10-15 h re-pretrain | At the next pretrain |
| 11-13 | Position coupling, action masking (Hammer), looped depth | Synthetic-task or conflicting evidence | - | Skip / experiment only |
| - | Multi-token prediction | Negligible or worse below ~1.3B | - | Skip |
