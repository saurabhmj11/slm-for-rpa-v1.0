# Golden dataset design (human-written only)

This is a design only. No pipeline script exists yet and I deleted no samples. The design aims at the three round-3 failure types in `notes/ROUND4_FIX_PLAN.md`: a whole sub-task dropped (48 of 131 failures), the wrong format word (44) and missing bookkeeping steps (25).

Every row keeps the current `{prompt, must}` format (as in `eval/plain_requests*.jsonl` and `training/gold_set.py`) and adds these fields: `must_intent`, `must_glue`, `flow`, `probe` (wording | format | dropclause | glue), `tier` (auto | human), `src`, `src_id`, `url`, `author`, `license`.

## 1. Sources

SA means share-alike (CC BY-SA). Those rows are flagged throughout.

| Source | License | Why it counts as human-written | Use | Rows kept |
|---|---|---|---|---|
| OSWorld, with SheetCopilot, NL2Bash, GAIA, Mind2Web and empty-source rows dropped | Apache-2.0 | Rewrites of forum posts and author-written tasks | **Eval only**: long multi-step requests, format and merge wording | ~170 |
| Stack Exchange: superuser (HFTB mirror) + SO API (uipath, power-automate, openpyxl, pdfplumber, excel+vba) | CC BY-SA, **SA** | Created and last edited before 2022-11-30 | Wording eval (titles) and paraphrase bank | 1,500 |
| MASSIVE en-US email_* and calendar_* | CC-BY-4.0 | SLURP crowd utterances | Informal email wording: its test split for eval, its train split for training | ~1,100 |
| Spider (question and query fields only) | CC-BY-SA-4.0, **SA** | Written by Yale annotators, 2018 | Database step inside composed training flows | 3,000 |
| BIRD 2025 archive, SQLite only | CC-BY-SA-4.0, **SA** | Crowd and expert written | **Eval only**: database slot filling | 500 |
| WebArena intents, 1-2 per template | Apache-2.0 | Templates written by the authors | **Eval only**: browser and REST slots | 300 |
| CoNaLa curated + ODEX English | MIT / CC-BY-SA, **SA** | Stack Overflow titles plus annotator paraphrases | Paraphrase pairs | 250 |
| tldr-pages, pinned to a pre-2023 commit | CC-BY-4.0 | Community pull requests since 2014 | Short file, zip and HTTP verbs | 300 |
| PnP Power Automate samples | MIT | Named authors, 2018-2021 | Structure patterns: try-catch, retry loop, initialize variable | 19 |
| Logic Apps templates, AI ones dropped | MIT | Official Microsoft gallery | Structure patterns: email, SQL, HTTP, scope | 23 |
| MS Learn logic-apps articles without an `ai-usage` tag | CC-BY-4.0 | Reviewers named in front matter | Hand-made contrast sets (join vs select vs CSV table) | 20 |
| Node-RED cookbook | Apache-2.0 | Recipes written by maintainers | Contrasts: parse vs generate CSV, join vs split, retry | 39 |
| API-Bank, `test-data/` only | MIT | Human-annotated split | REST slot eval | 100 |

- **Bulk and author lookup only:** the archive.org Stack Exchange dump and mikex86/stackoverflow-posts.
- **Not used:** common-pile (no date field, so AI-era posts can't be removed) and WorkArena (templated wording).
- **Delete before use:** the scratchpad folder a local scratch folder also holds samples from AI-made or GPL sources: `mind2web`, `sheetcopilot`, `nl2bash`, `nl2sh_alfa`, `toolbench`, `zie619_n8n_workflows`, `spreadsheetbench`, `assistantbench`. Delete them so they can't enter the pipeline.

## 2. Gold flows without any outside model

1. **Read the request with rules.** A word list picks out format words, verbs and literal values (paths, columns, emails). `request_grammar` splits the request into clauses, and `retrieval.ActionIndex` (BM25) lists candidate actions.
2. **Match a family.** Generate a pool of (request, flow) pairs from `dataflow_families` and `compose_flows`. Take the nearest pool flow with the same format words and the same clause count. Swap in the human request's literal values and stitch the jobs together with `compose_flows.join_flows`.
3. **Check the flow.** Run:
   - `ooa_reward.problems`;
   - `repair.session_fix`, which may only add steps;
   - the bookkeeping pairs: connect/disconnect, open/save/close, list init/add;
   - `ooa_format.uncovered_clauses`.

   Every clause must map to at least one action.
4. **Route it.**
   - **All checks pass:** tier `auto`. A person spot-checks 20%. If more than 5% of the checked rows in a batch are wrong, the whole batch goes to review.
   - **Any check fails:** the row goes to `review_queue/requests.csv`, in the `gold_set.py template` format, and a person builds the flow in Studio. Our own model may write the draft, because the rule allows its own outputs. No Claude or other outside model writes requests or flows. Any rewording is done by people or by the `reword.py` rules.

A person checks every eval row.

## 3. Splits that prevent leakage

- **Group split** by source item: Stack Exchange question id, OSWorld task id, WebArena template, Spider and BIRD `db_id`, and MASSIVE's official split.
- **Eval-only sources** never reach training: OSWorld, WebArena, BIRD, API-Bank, and the MASSIVE test split.
- **Leak filter:** add `golden_eval*.jsonl` and `compose_requests*.jsonl` to `beginner_score.EVAL_SETS`. `compose_requests` is not in that list today, so nothing currently stops training rows from copying it.
- **Similarity checks:** keep the existing difflib 0.8 check and add an 8-gram overlap check.
- **Paraphrase bank:** short phrases only, none taken from eval-source rows.
- **REFINE5 table:** hash-exclude every eval prompt.

## 4. Target sizes

**Eval: 650 rows, every one checked by a person.**

| Probe | Rows | Made from |
|---|---|---|
| Wording | 250 | Stack Exchange 100, MASSIVE 80, OSWorld 70 |
| Format twins | 120 | csv vs xlsx vs json, PDF text vs tables, merge vs join vs concat |
| Dropped sub-task | 180 | OSWorld long requests 100; 3-5-clause chains from Stack Exchange, PnP and Logic Apps 80 |
| Bookkeeping | 100 | |

Score with paired tiers: intent right, bookkeeping right, whole flow right, per job right.

**Training: about 8,000 rows plus a paraphrase bank.**
- About 4,500 single jobs in human wording, with `auto` flows.
- About 3,000 multi-step rows: `request_grammar` joins 2-4 human single-job wordings, up to 4 jobs deep.
- **Paraphrase bank:** about 5,000 phrases, at least 10 per action, with no phrase shared between actions. It feeds the phrase lists at `dataflow_families/tables.py:280-307`.

## 5. Pipeline scripts (`training/golden/`)

| Script | Input | Output |
|---|---|---|
| `sources.yaml` | — | URL, pinned revision, license and filters per source |
| `fetch_sources.py` | `sources.yaml` | `raw/<src>/`, `provenance.jsonl` (sha256, revision, license, date) |
| `filter_human.py` | `raw/` | `clean/<src>.jsonl` with `{text, src_id, url, author, license, created, edited}` |
| `extract_requests.py` | `clean/` | `requests.jsonl`: personal data and credentials scrubbed, deduplicated, tagged with family, format words and clause count |
| `map_to_flows.py` | `requests.jsonl`, action catalog | `auto_gold.jsonl`, `review_queue/` |
| `verify_gold.py` | `auto_gold.jsonl`, `gold_inbox` | `verified.jsonl` plus reject reasons; derives `must`, `must_intent`, `must_glue` |
| `split.py` | `verified.jsonl` | `eval/golden_eval_{wording,format,dropclause,glue}.jsonl`, `data/golden/train.jsonl`, `train_sa.jsonl`, `paraphrase_bank.json`, `leak_report.txt` |
| `build_attribution.py` | all kept rows | `ATTRIBUTION.md`, `attribution.jsonl` |
| `test_golden.py` | — | Tests for the filters, the leak check and the verifier |

`filter_human.py` applies these rules per source:
- **Stack Exchange:** keep posts created and last edited before 2022-11-30.
- **OSWorld:** drop rows whose source starts with SheetCopilot, NL2Bash, GAIA or Mind2Web, and rows with an empty source.
- **BIRD:** keep only the SQLite questions from the 2025 archive.
- **API-Bank:** keep only `test-data/`.
- **CoNaLa:** keep only the curated split.
- **MS Learn:** drop articles tagged `ai-usage`.
- **Logic Apps:** drop the AI and RAG templates.
- **tldr-pages:** use the pinned pre-2023 commit.

## 6. Attribution

- **`data/golden/ATTRIBUTION.md`** has one entry per source:
  - name, URL, license and version;
  - copyright line: Amazon, Microsoft, tldr-pages contributors, OpenJS/Node-RED;
  - what we changed: "request truncated or reworded; flow added".
- **`attribution.jsonl`** has one line per row: link to the item, author name and profile link, license, and what we changed.
- **Share-alike rows** (Stack Exchange, Spider, BIRD, CoNaLa, ODEX):
  - They go only in `train_sa.jsonl`, plus eval rows marked `license_sa`, so all of them can be dropped in one step if legal review rules against share-alike data.
  - Any dataset we release that is derived from them must be CC BY-SA 4.0.
- **Missing authors:** the saved Stack Exchange samples have no author fields. Re-pull them with `owner.display_name` and `owner.link` before use.

