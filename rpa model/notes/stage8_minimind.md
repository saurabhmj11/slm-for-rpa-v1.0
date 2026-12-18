# MiniMind (jingyaogong/minimind) and what we take from it (9 Dec 2026)

Source: the repository's Chinese and English READMEs (parts read through a summary; numbers from those parts are
second-hand). Code Apache-2.0; its datasets mix sources, some CC-BY-NC, and much of its SFT / tool-call data is
written by larger models (R1-Distill, Step-3.5-Flash, qwen3-4b tool calls): ruled out by the own-model rule.

| MiniMind | Ours | Take |
|---|---|---|
| minimind-3: 64M, 8 layers x 768, 8q/4kv, SwiGLU, RMSNorm, RoPE theta 1e6 + YaRN, 6,400 vocab | 72M, 16 x 576, 9q/3kv, ReLU², 19,456 vocab with 1,533 action tokens | Same size class. They cite MobileLLM for deep-narrow but stayed shallow for speed; our choice already follows MobileLLM |
| General chat; knowledge benchmarks at chance (C-Eval 24.9, ARC 28.5) | One narrow task | Confirms: a 60-70M model does not learn facts; a narrow, checkable task is the right use |
| Agentic RL (GRPO / CISPO) with rewards for answer, tool validity, format, unfinished penalty: 12 -> 17 of 20 tool-call tasks | Checker + coverage score (8 Dec) + endless-output limit | The same reward shape fits us: a best-of-N / expert-iteration round first, GRPO later (step 3 of the plan after 2e) |
| Hand-written LoRA, merged back | Full refine runs | Per-client LoRA adapters: a client's own processes trained in minutes on top of the base, the base unchanged. A product idea for client projects |
| "Exam" LoRA trained on benchmark-adjacent data lifted the scores | Probe from training pairs only | Same lesson as ours: never train near the test set |
| CPU serving through llama.cpp (GGUF, Q8_0) or MNN (4-bit) | PyTorch on CPU; int8 switch (8 Dec) | A llama.cpp port would need our action tokenizer and v7 parts (value embeddings, smear) handled: later, after the int8 benchmark |
| Thinking switch (thinking_ratio mixes empty and full reasoning) | Thinking answers exist (render --think) | Nothing new |
| Do not retrain the tokenizer | v7 kept the v6 tokenizer and added action tokens | Already so |
