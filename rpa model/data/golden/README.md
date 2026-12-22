# Golden data (human-written requests)

Built by `training/golden/run_all.py` (online fetch of pinned open sources). Sources and licenses: ATTRIBUTION.md.
Flows come from in-house templates and rules; no outside model wrote any request or flow.

| File | Rows | Sources |
|---|---|---|
| train.jsonl (not share-alike) | 0 | none passed the rules |
| train_sa.jsonl (CC BY-SA) | 4000 of 6500 (capped for repo size) | spider 4000 |
| prompts/train_more.jsonl.gz (not share-alike) | 5000 | wikisql 5000; made by export_more.py, see prompts/README.md |
| eval_candidates/ | 559: glue 100, format 3, reserve 456 | bird_mini_dev 482, spider 77 |
| review_queue/requests.csv | 2500 of 10732 (capped sample) | api_bank 86, bird_mini_dev 18, conala 315, hftb_superuser 315, logicapps_templates 24, massive_en 315, mslearn_logicapps 87, nodered_cookbook 49, odex 86, osworld 174, pnp_powerautomate 16, spider 305, stackexchange_api 315, tldr_pages 315, webarena 80 |
| paraphrase_bank.json | 362 phrases, 118 actions | see its sources block |

Auto-gold audit (30 random auto rows of 7136): `must` matches the request in 30/30; the source's SQL answers the
question in 29/30. All auto rows are one kind, a single database question (connect, query, disconnect), so this
precision says nothing about other tasks and these rows add little variety. Every other request went to review.

No person has checked any eval candidate: treat them as candidates, not as a test set. There are no wording or
dropclause eval rows. Author names are not stored; the item link in attribution.jsonl names the author.

prompts/train_more.jsonl.gz: all 5000 rows passed verify_gold at the auto tier and each query returned rows from its
own table when built. No person has checked them and the audit above does not cover them.
