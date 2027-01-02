# Human-written prompts

Made by `training/golden/export_prompts.py` from a `run_all.py` run. Open with gzip.

| File | Rows | What it is |
|---|---:|---|
| human_prompts.jsonl.gz | 17,820 | every human-written request; `flow` says whether it has a matched flow |
| train_full.jsonl.gz | 6,474 | the training rows with their flows (all single database questions) |
| train_more.jsonl.gz | 5,000 | more training rows (WikiSQL), all single database questions |

`train_more.jsonl.gz` (5,000 rows, same columns as train_full) is made separately by
`training/golden/export_more.py`: WikiSQL train questions (BSD-3-Clause, not share-alike) with the dataset's own query
as SQL with quoted names, run against its table. No question in it is in the two files above. Rows about named people
were left out by header and word rules, which cannot catch every name. No person has checked these rows.

`flow`: train 6,474, eval_candidate 559, none 10,787.

**Only rows with a flow are golden.** A `flow: none` row is a prompt with no answer: do not train or score on it as
gold. No person has checked the eval candidates. 48 requests were left out by the personal-data patterns;
a pattern scan cannot catch every name.

Licences differ per row (`license`, `license_sa`, `url`; the linked page names the author; sources and terms in
`../ATTRIBUTION.md`). Share-alike rows (`license_sa`) must be released as CC BY-SA 4.0. `eval_only` rows are never
for training.
