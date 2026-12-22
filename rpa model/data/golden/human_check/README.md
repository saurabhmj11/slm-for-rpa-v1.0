# Please check these office tasks

sheet.csv has 71 requests written by real people. **None of them has a draft yet:** the computer could not make one
it trusts, so the "steps" column says NO DRAFT. Your notes on what should happen are what is needed.

1. Open sheet.csv in Excel.
2. Read one request.
3. In "verdict" type skip if the request is unclear or is not an office task. Otherwise type fix.
4. For fix, write in "fix" the steps in your own plain words, for example what to open, what to change and where to
   save it. If a row ever shows numbered steps and they are all correct, type yes and leave "fix" empty.
5. Save the file (keep the CSV type) and send it back. Do not change the "id" column.

## For the person who imports the answers

    python training/golden/import_checked.py

- Only "yes" rows with a draft are imported. "fix" and "skip" rows are listed in checked/not_imported.csv; a "fix"
  note is not a flow, so a person still has to build that flow.
- checked/checked.jsonl and checked/checked_sa.jsonl (share-alike) may be used for training.
  checked/checked_eval.jsonl is for evaluation only and must never be trained on.
- flows.jsonl holds the source, link and licence of every request.
- Rebuild with training/golden/build_human_check.py (it will not overwrite a sheet that has marks).
