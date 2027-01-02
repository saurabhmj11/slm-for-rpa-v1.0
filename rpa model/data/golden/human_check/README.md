# Please check these office tasks

sheet.csv has 71 requests written by real people. **8 of them have a draft** (numbered steps in the "steps" column,
followed by what the bot will ask you for). The other 63 say NO DRAFT: the computer could not make one it trusts, so
your notes on what should happen are what is needed.

1. Open sheet.csv in Excel.
2. Read one request.
3. If the row shows numbered steps, read "check this" first. If the steps do exactly what the request says, type yes in "verdict" and leave "fix"
   empty. If the request is unclear or is not an office task, type skip. Otherwise type fix.
4. For fix, write in "fix" the steps in your own plain words, for example what to open, what to change and where to
   save it.
5. Save the file (keep the CSV type) and send it back. Do not change the "id" column.

## For the person who imports the answers

    python training/golden/import_checked.py

- Only "yes" rows with a draft are imported. "fix" and "skip" rows are listed in checked/not_imported.csv; a "fix"
  note is not a flow, so a person still has to build that flow.
- checked/checked.jsonl and checked/checked_sa.jsonl (share-alike) may be used for training.
  checked/checked_eval.jsonl is for evaluation only and must never be trained on.
- flows.jsonl holds the source, link and licence of every request. A draft with candidate_source "office_template"
  was written by AI-written template code (training/golden/office_templates.py); it counts only after a person's yes.
  A template drafts only when the whole request has the wording it was reviewed for (REVIEWED in that file).
- A step marked "(added: needed for step N)" is not worded in the request: it opens, finds or reads what step N uses.
  Only template drafts may have such steps (recorded in allowed_steps); automatic gold never does.
- Rebuild with training/golden/build_human_check.py (it will not overwrite a sheet that has marks).
  --templates-only re-drafts from flows.jsonl when the downloaded requests file is not there.
