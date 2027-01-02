# Small Language Models for RPA: early experiments

Small models trained from scratch as groundwork for an assistant that writes
automation flows from plain requests. Everything here is a **proof of
pipeline**: custom tokenizer → synthetic data → architecture → training →
inference, run on a CPU. None of these models is ready for real use.

## What is in this repo

| Folder | What it is |
|---|---|
| root (`model.py`, `train.py`, ...) | "Praman Brain Mini": a tiny agent model. The first version is described below; the current one covers finance news |
| `slm logistics/` | The same idea for logistics, plus a recurrent-memory model for long conversations |
| `rpa model/` | The RPA work: learning notes, project plan, and BPE tokenizers trained on automation flows |
| `inhouse-model/` | Scripts and a plan for fine-tuning Qwen2.5-7B. Not run yet |

[PROJECT_SCAN_REPORT.md](PROJECT_SCAN_REPORT.md) lists the known problems in more detail.

## First version: the agent loop

A GPT-style transformer of about 100K parameters, trained to **route** a query
to the right agent, write a **tool call**, and give a final **answer**. It had
three toy skills: weather, arithmetic and fact search.

After 3,000 iterations (about 6.5 minutes on CPU), train/val loss had dropped
from 6.15 to 0.14. Sample outputs:

```
PROMPT:  what is the weather in nagpur ?
OUTPUT:  <thought> user wants weather info <route> weather_agent
         <tool_call> {"tool":"get_weather","args":{"city":"nagpur"}}
         <observation> 27 celsius cloudy
         <action> the weather in nagpur is 27 degrees celsius and cloudy

PROMPT:  what is 9 plus 6 ?
OUTPUT:  <route> math_agent
         <tool_call> {"tool":"calculator","args":{"expr":"9+6"}}
         <observation> 13
         <action> the sum is 13          <- wrong: 9 + 6 = 15
```

**What it learned:** in these samples, the route and the tool-call format are right.

**What it did not learn:** arithmetic. No tool was ever run. The model wrote the
`<observation>` line itself, so both the weather and the sum are made up. In a
real system, generation must stop after the tool call and the real tool's
output must be inserted.

> Correction: an earlier version of this README marked the arithmetic answer as
> correct. It is not.

The data generator, tokenizer and checkpoint of this version are no longer in the repo.

## Current version: finance news

The root code now covers three news skills (sentiment, market impact, stock
signal) on synthetic data. Event meanings are fixed rules, not market data, so
the output is **not financial advice**.

The saved checkpoints have 18,496 parameters: a LLaMA-style decoder (RMSNorm,
RoPE, SwiGLU) with one block reused four times.

Result of `python evaluate.py` (1,000 generated test cases, `dpo_model_v2.pt`):

| Measure | Score |
|---|---|
| Right agent chosen | 100% |
| Right first word of the observation | about 50% |

So routing works, but the model has not learned what the events mean: 11 of
the 20 event types are positive, so always guessing "positive" would do about
as well. Free-running samples from `infer.py` also mix up company names. The
test cases come from the same generator as the training data, so even the
routing score says nothing about new wording.

## Files (root)

| File | Purpose |
|---|---|
| `tokenizer.py` | Word-level tokenizer with a small fixed vocabulary |
| `data_gen.py` | Generator for the synthetic news examples |
| `model.py` | The transformer |
| `train.py` | Training loop with checkpoint and resume; writes `best_model_v2.pt` |
| `self_improve.py` | Simplified DPO step that prefers valid JSON tool calls; writes `dpo_model_v2.pt` |
| `infer.py` | Runs sample prompts on `dpo_model_v2.pt` |
| `evaluate.py` | The evaluation above |
| `debug_infer.py` | Outdated: it loads `best_model.pt`, which is no longer here |

## Run it

Needs Python with PyTorch. A CPU is enough.

```bash
pip install torch
python infer.py      # sample outputs
python evaluate.py   # the scores above, a few minutes
python train.py      # train again
```

## Next

- run real tools instead of letting the model write their results
- test on paraphrased questions and names that are not in the training data
- use a subword tokenizer and far more varied data
- compare every trained model against an existing open model as the baseline
