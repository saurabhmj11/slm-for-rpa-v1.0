# What UiPath and other platforms do, and what we borrow (study of 7 Dec 2026)

Rule for us: own model only. We borrow ideas, methods and designs, never outside weights, datasets made by outside
models (Orca, phi-1 data, xLAM-60k, Hammer's 7.5k, WizardLM, Alpaca) or outside models' answers.

## 1. Do we need to pretrain a 3B model? No.

| Size | Tokens (20/param) | On the RTX 4060 laptop (measured 11.9 TFLOP/s) | Training memory (8 GB card) |
|---|---|---|---|
| 72M (v7) | 1.4B | 0.6 days | ~1 GB |
| 300M | 6B | ~10 days | ~5 GB |
| 1B | 20B | ~4 months | ~16 GB (does not fit) |
| 3B | 60B | ~2.9 years | ~48 GB (does not fit) |

Fine-tuning an existing 3B model would use outside weights (not allowed). Nobody in this study pretrains a big model
for text-to-workflow: they either call frontier models or fine-tune open 1-13B ones.

## 2. UiPath (latest: FUSION 2026, 23 Sep 2026)

- **No own text-to-workflow model.** Autopilot in Studio (Studio STS 2026.0.195+, 2026.10 LTS) is an agentic loop over
  general frontier LLMs that the customer picks through UiPath's LLM gateway (Claude 4.5-5.5, Gemini 2.5-3.8,
  GPT-5.4-6.2, Kimi). Its own small models are narrow: path-mini (selectors / healing; size not published), document
  models (DocPath / CommPath), Helix extractors. Screen Agent ran on Claude Opus 4.5 (No. 1 on OSWorld-Verified,
  14 Jan 2026). Automation Suite allows self-hosted models (5 May 2026).
- **Correctness comes from tooling around the model** (UiPath/skills repo, `uipath-rpa/SKILL.md`):
  - catalog lookup before writing any activity: `uip rpa activities find --query <verb>` returns the real ClassName
    and a default template; names are never invented from display names
  - validate -> fix one thing -> validate again, then build, **capped at 5 tries per file**
  - "pattern cards": 14 common activities and 9 hand-checked sub-flow patterns
  - placeholders ("TODO Indicate") instead of made-up steps
- **Planner first** (`uipath-planner`): a behavioural "genome" of the process in plain words with **no activity names,
  no variables, no paths**, then a builder grounds each step in the catalog.
- **Evaluation**: ~1,734 task files with success criteria; UI-CUBE benchmark (humans 97.9% simple, 61.2% complex: long
  processes are hard for everyone).
- FUSION 2026 also: Maestro (long-running orchestration vs fast small tasks), Process Atlas (83 expert processes),
  coding agents GA, Delegate (record a task, build the automation from the recording).
  Sources: uipath.com/blog/product-and-updates/biggest-product-announcements-fusion-2026,
  docs.uipath.com/autopilot (Studio Desktop), github.com/UiPath/skills.

## 3. Other platforms

| Platform | Model | What to note |
|---|---|---|
| ServiceNow | Own: StarCoderBase 1-15.5B -> Mistral-Nemo 12B -> **Apriel 13B** (Now LLM v2.0, Sep 2025) | NAACL 2024: fine-tuned 110M retriever over steps/tables (recall 0.74 vs 0.43 off the shelf) cut invented steps from 14-16% to 2-7%. Outline first, then each step's inputs one at a time, with a non-AI orchestrator. Weakest areas: control-flow structure and implied dependency steps (our set-3 failure). Data mattered more than base model. |
| Salesforce xLAM-2 | 1B-70B, fine-tuned open models | Multi-turn synthetic data checked in stages (format -> execution -> meaning: APIGen) |
| WorkflowLlama | Llama-3.1-8B on 106,763 workflows over 1,503 APIs | Same size of catalog as ours; plan + comments in the target helped |
| Power Automate | Copilot in the designer ends 30 Nov 2026 (MC1540258) | Moving to coding agents over MCP |
| n8n, Make, Zapier, Workato | External LLMs | n8n: 17 rule checks + 5 judged checks; Make: Plan mode asks and gets approval before building; Workato: outline for review first |
| Automation Anywhere | Claims own "process models" (no size or benchmark published) | Unverified |

## 4. Techniques we can borrow (method only)

| Technique | Evidence | For our 72M model |
|---|---|---|
| Compositional generator with enforced diversity (TinyStories, Physics of LM; Faith and Fate shows transformers do "subgraph matching" and fail as composition grows) | Strong | **Do now**: new shapes, held-out shape combinations as the test |
| Evol-Instruct-style operators (add a step / an if / a loop, chain two requests, swap an app), dedup by flow shape | Good | **Do now**, as rules in our generator |
| Plan in plain words, then ground each step (UiPath genome, ReWOO, LLMCompiler, ServiceNow outline->inputs) | Strong | We have plan + step builder; make the score use it (it did not: fixed) |
| Catalog retrieval + exact names (Gorilla, ToolLLM, ServiceNow retriever, UiPath `activities find`) | Strong | Have it (BM25, hints, graph, catalog lock); a trained retriever is a later step |
| Verifier + best-of-N (Cobbe: a verifier ~ a 30x bigger model) | Strong | Have the checker; add request coverage to the pick |
| Bounded validate-and-repair loop (UiPath: 5 tries) | Product practice | Have it (retries, repair, refiner) |
| Grammar-constrained decoding (XGrammar-2, Jan 2026, for tool calls) | Strong | Have the catalog lock; a full flow grammar is possible |
| RL / self-training (DeepSeek-R1, STaR, TinyZero) | **Fails on tiny models**: TinyZero "Qwen2.5-0.5B base fails to learn reasoning"; STaR "GPT-2 was not able to bootstrap" | **Not now** at 72M |
| Multi-token prediction | Helps big models (13B: +12% HumanEval) | Low priority |
| Deep-and-thin small models (MobileLLM) | Good | For a later 300M model: 24-30 layers at width 512-576 |

## 5. What this means for us

1. Keep the 72M model; no 3B pretraining.
2. Fix composition with data: a compositional generator (many new shapes, held-out shape combinations to test).
3. Lean on the plan + step builder + checker loop, as UiPath and ServiceNow do; score exactly what users get (auto).
4. Skip RL at this size.
5. A deep-and-thin ~300M model is the realistic later upgrade (~10 days on the laptop) if the 72M model hits its limit.
