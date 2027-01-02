Round 2e2 kit on the laptop (RTX 4060): one command, about 8-13 hours in all (start it in the evening)
=====================================================================================================

Run this AFTER the 2d kit (it needs the 2d data). The 2e kit is NOT needed: this kit works whether or not it ran.
If the 2e kit ran and installed its model, 2e2 starts from that model; otherwise from the model installed now.
One job at a time: the script stops if training, scoring, a data step or the assistant is running in another window.

Why: 2d scored the same as 2c2. Its long answers missed the "glue" steps that join two parts (collect and count,
rows to a list, a table from records, a file's name, closing Excel), picked look-alike actions (PDF text for a PDF
table, CSV for JSON, a database read for a change) and lost the end of long requests. 2e2 adds data for exactly that:
  - glue drills (10,000): short two-part requests whose join needs a glue step
  - near-miss drills (6,000): requests that differ in one word and need the two look-alike actions
  - long part last: about half of the composed processes end with their longest part (about 4 in 10 before)
  - Hinglish and casual wording (8,000): the same checked flows asked in mixed Hindi-English or casual words
Everything is made from templates and passes the platform checker; no AI-written text.

What it does
  B. 2d against the installed model, steady, twice. SKIPPED when the 2e kit already finished this step (its
     round2e_results\eval_2d_steady\done.txt); -Rescore runs it anyway.
  C. Round 2e2 data (folder train_data\round2e2, its own; the 2e data is not touched): 400 new composed processes the
     installed model answers (none from the test requests); the data engine reads its mistakes; 40,000 processes
     composed toward them (about half end with the longest part); 8,000 "missing step" fix drills; the glue,
     near-miss and reworded rows above; a variety report. Then a gentle 3,000-step refine of the installed model
     (recipe 2e2, 6 chunks, the best chunk kept). Mix: targeted composed 25%, glue 10%, near-miss 8%, fix drills 8%,
     Hinglish / casual 6%, 2d composed 10%, data-flow 10%, the rest earlier data.
  D. 2e2 against the installed model, steady, twice. Installed only when it wins BOTH runs by -Margin (default 5)
     or more right answers.
  E. Packs logs, scores, per-request answers and the data reports into round2e2_results.zip (a few MB, no model).

Time: B 0 (or 3-5 hours), data about 3-5 hours, training about 2-2.5 hours, D about 3-5 hours.
Disk: about 4 GB free.
Backup: the installed model is copied to d8_backup_before_2e2 next to the v7 folder before anything runs (a copy
that was cut off is finished on the next run; backup_done.txt in it marks a whole copy); an
install also keeps the old model in nanochat_base\old_model_<date>.

Safe mode is on, as in the 2e kit (GPU clock cap when run as Administrator, cool-down pauses, temperature log).
-FullSpeed turns it off.

Steps
1. Unzip round2e2_kit.zip anywhere (for example on the Desktop).
2. Close the assistant if it is running. Plug in the charger. Set Windows to never sleep while plugged in.
3. Open PowerShell AS ADMINISTRATOR, go to the unzipped folder
   (cd "$env:USERPROFILE\Desktop\round2e2_kit" if it is on the Desktop) and run:

   powershell -ExecutionPolicy Bypass -File .\RUN_ROUND2E2.ps1

4. Stopped (window closed, sleep, power cut)? Run the same line again: finished steps are skipped.
5. At the end, upload round2e2_results.zip (next to the v7 folder) to Claude.

Options
  -SkipRescore   never run B
  -Rescore       run B even when the 2e kit already ran
  -SkipTrain     only B and the report
  -NoInstall     score only, never install
  -Margin 10     need 10 more right answers in both runs (default 5)
  -Restart       train a new 2e2 even when one finished (once: after a stop, the same line continues that new run)
  -Workers 4     more CPU processes for the data step (faster, hotter; default 2)
  -Kit "<folder that holds rpa model>"   when the v7 folder is not in Documents\v7_kit\v7_laptop_kit
