# How the big chat models are built, next to our model (and what it means for set 3)

Reference links (from "Deep Dive into LLMs like ChatGPT"):
ChatGPT https://chatgpt.com/ · FineWeb (pretraining data) https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1 ·
Tiktokenizer https://tiktokenizer.vercel.app/ · 3D transformer visualizer https://bbycroft.net/llm ·
llm.c GPT-2 reproduction https://github.com/karpathy/llm.c/discussions/677 · Llama 3 paper https://arxiv.org/abs/2407.21783 ·
Hyperbolic (base-model inference) https://app.hyperbolic.xyz/ · InstructGPT (SFT) https://arxiv.org/abs/2203.02155 ·
HuggingFace inference playground · DeepSeek-R1 https://arxiv.org/abs/2501.12948 · Together AI playground
https://api.together.xyz/playground · AlphaGo paper (Nature 2016) · AlphaGo move 37 https://www.youtube.com/watch?v=HT-UZkiOLv8 ·
LM Arena https://lmarena.ai/ · AI News https://buttondown.com/ainews · LM Studio https://lmstudio.ai/

Our rule for all of it: own model only (no outside weights, no outside model's answers as teacher data or fallback).

## Stage by stage

| Stage | Big models (GPT-4 class, Llama 3, DeepSeek-R1) | Ours (v7 / 2c2) | Gap that matters |
|---|---|---|---|
| Pretraining data | FineWeb: ~15T tokens of filtered web text; Llama 3: 15.6T tokens | 1.43B tokens | 10,000x less world knowledge; expected for a laptop model |
| Size vs data | Llama 3 405B trains far past the ~20 tokens/param "Chinchilla" point | 71.6M params x 20 = 1.43B: exactly Chinchilla-sized | Our pretraining is well balanced for its size; more pretraining is not the cheap lever |
| Tokenizer | ~100k-200k BPE tokens (see Tiktokenizer) | nanochat BPE + action ids as tokens | Fine; action tokens keep names exact |
| Network | Same transformer recipe, 100x-10,000x bigger | Same recipe (nanochat d8) | Small models compose less from "knowledge" |
| SFT | InstructGPT: ~13k prompts written by people, every one different; a 1.3B tuned model beat 175B GPT-3 | 150,000 rows from only 3,295 different action sequences | **Our SFT has many rows but few shapes: the model memorizes shapes** |
| Thinking | "Models need tokens to think": a fixed amount of compute per token, so work is spread over many tokens (R1 writes long reasoning) | Plan first, then the flow; long plans built in parts | The plan line is written from a memorized shape, so a wrong plan breaks the flow |
| Tools | Models call tools (code, search) for what they are bad at | Checker, repair, refiner, hints, graph, catalog lock | Good: our "tools" are deterministic and in-house |
| RL | DeepSeek-R1: RL with rule-checked rewards (correct answer + format) taught reasoning; AlphaGo: imitation tops out at human level, RL found move 37 | `rl_pc.py` / `rl_setup.py` exist: checker + gold-action reward | **Our verifiable reward is exactly the R1 setting.** Its prompts must be NEW combinations, or RL just polishes the same shapes |
| Distillation | R1: distilling a big reasoner into 1.5B-70B models beat RL on the small models | Not allowed (own model only) | Our substitute: the rule-based generator as the "teacher" |
| Evaluation | LM Arena: thousands of human votes | 84 requests | 84 items: one standard deviation is about 4.5 right answers |
| Inference | LM Studio / quantized local models | Laptop, 2 s median | Speed is not our problem |

## What this says about set 3 (long processes: 3 of 24 right)

Measured on the 2c2 results:
- short requests (sets 1-2): 92-98% of the needed actions are in the flow; set 3: 62%, though the model writes enough steps (7.3 vs 6.7 needed)
- 36 of the 54 missing actions WERE in the prompt; most are common in training (core/loop 20,624 flows, file/list 9,147)
- training flows are long too (median 9 steps), so length is not it
- validation fell 0.73 -> 0.023 while set 3 moved 2 -> 3: the model fits the 3,295 shapes, not new combinations

The big-model lessons that apply:
1. **Diversity of SFT beats volume** (InstructGPT): make many more different shapes (chain random clause templates), not more rows of the same ones.
2. **Give it tokens to think, in small pieces**: build a long request clause by clause (each clause is a short request, where it is 92-98% right), with the rules joining the pieces.
3. **RL with a verifiable reward** (R1, AlphaGo): we already have the reward (checker + gold actions in order). Run it on fresh combinations so it learns to compose.
4. **Read scores with their noise**: 2c2 vs v7 is 54 vs 50, 8 gained and 4 lost: a sign test gives p = 0.39, so not yet proven. Use more test requests (or repeated runs) before calling a win.
