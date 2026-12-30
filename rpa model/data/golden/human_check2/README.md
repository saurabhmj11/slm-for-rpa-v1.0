# Second sheet: please check these office tasks

This is a separate sheet from ../human_check. sheet.csv has 33 requests written by real people, most of them with
several steps. **None has a draft**: every row says NO DRAFT, because the computer could not make one it trusts. Your
notes on what should happen are what is needed.

1. Open sheet.csv in Excel.
2. Read one request.
3. Do not type yes: there are no steps to approve. If the request is unclear or is not an office task, type skip in
   "verdict". Otherwise type fix.
4. For fix, write in "fix" the steps in your own plain words, for example what to open, what to change and where to
   save it.
5. Save the file (keep the CSV type) and send it back. Do not change the "id" column.

## For the person who imports the answers

    python training/golden/import_checked.py --folder data/golden/human_check2

- The rules are the same as for the first sheet (see ../human_check/README.md). Results go to checked/ in this folder.
- flows.jsonl holds the source, link and licence of every request.
- Rebuild with training/golden/build_human_check.py --batch 2 (picks: training/golden/human_check2_picks.txt).
