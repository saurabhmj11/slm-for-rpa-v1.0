# Kimi K3 (MoonshotAI) and what we take from it (8 Dec 2026)

Sources: https://github.com/MoonshotAI/Kimi-K3 (README, LICENSE) and its tech report `k3_tech_report.pdf`
(sections 2-4 read). Kimi K3 is a 2.8T-parameter MoE (104B active, 93 layers, 896 experts, 1M context). Its weights
need about 1.4 TB even at 4 bits, and the own-model rule rules out using its weights or its outputs as training
data, so only techniques are considered. Licence: modified MIT (attribution; extra terms above US$20M revenue or
100M MAU).

| K3 technique (report section) | What it is | For our 72M model | Priority |
|---|---|---|---|
| Quantization-aware training from SFT onward (4.1.4) | The model trains with the low-precision weights it will be served with, so quantizing costs no accuracy | Fine-tune with int8 (fake-quant) for the last chunks, then serve int8 on CPU | High (speed plan step 4) |
| Knowledge-graph-guided task synthesis (4.2.2) | Sample RELATED graph nodes jointly to make new, diverse tasks | Same idea with our action graph: sample linked actions to compose new, plausible processes the data lacks | High (data round 2e) |
| Verifiable agentic environments + RL (4.1.2, 4.2.3) | Rewards from checkable outcomes | Our checker + the new coverage score; start with expert iteration (keep best-of-N answers that pass), not full RL | Medium |
| Output budget control (4.1.2) | Reward -1 when an answer is longer than tau x the usual length | Penalise endless / over-long flows in any reward-based round | Medium |
| MTP layer fine-tuned into an EAGLE-3 draft, LK loss (4.1.4) | Self-speculative decoding: a one-layer draft predicts several tokens, the model checks them | Our `mtp_depth` option; train in round 3 and use it as the draft for faster CPU decoding | Medium (round 3) |
| Block Attention Residuals (2.2) | Each layer takes a learned, softmax-weighted mix of earlier layers' outputs instead of a plain sum; about N=8 blocks recovers most of the gain | 16 layers: full AttnRes is cheap (one vector per layer). Ablate in round 3 on flow accuracy | Medium (round 3 ablation) |
| SiTU-GLU (2.3.2) | SwiGLU with tanh soft caps (beta 4 gate, 25 up) to stop activation outliers | Fewer outliers help int8. But nanochat tried a softcap on relu² (cap 100): slightly worse. Test only with QAT | Low |
| Per-head Muon (2.5) | Orthogonalise each attention head's update separately | nanochat: neutral at d12-d16, costs compute at d20+. Skip | Skip |
| KDA linear attention, Gated MLA, LatentMoE, 1M context, vision | Long-context and huge-scale tools | Our prompts are about 1-4k tokens and the model is dense and small | Skip |
| Multi-teacher on-policy distillation (4.1.3) | Students learn from teacher models | Only from our own bigger models (rule); later, if we train one | Later |
| Generative reward model / rubric judge (4.1.2) | An LLM judges answers | Needs an outside LLM: ruled out | Skip |
