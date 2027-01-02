Round 2e kit on the laptop (RTX 4060): one command, about 9-14 hours in all (start it in the evening)
=====================================================================================================

Run this AFTER the 2d kit (it needs the 2d data). One job at a time: the script stops if training, scoring, a data
step or the assistant is running in another window.

Why: 2d trained on 60,000 composed processes but scored the same as 2c2 (83 vs 83 of 289). The long answers were
too long, repeated whole parts and picked look-alike actions, and the scores moved between runs because the time
limits cut attempts differently on a busy CPU. This kit uses the fixes made on 9 Dec:
  - steady scoring: no time limits while scoring, two runs with other seeds; a model is installed only when it wins
    BOTH runs by -Margin (default 5) or more right answers
  - pipeline fixes: a block of steps written twice in a row is removed; the right look-alike action is offered
    (PDF tables, bulk insert, closing Excel)
  - round 2e data aimed at what the installed model gets wrong

What it does
  B. 2d against the installed model (2c2) again, with the fixes, steady, twice. Installed only by the rule above.
  C. Round 2e data: 400 new composed processes the installed model answers (none from the test requests); the data
     engine reads its mistakes; 40,000 processes composed toward them; 8,000 "missing step" fix drills; a variety
     report. Then a gentle 3,000-step refine of the installed model (6 chunks, the best chunk kept).
  D. 2e against the installed model, steady, twice. Installed only by the rule above.
  E. Packs logs, scores, per-request answers and the data reports into round2e_results.zip (a few MB, no model).

Time: B about 3-5 hours, data about 2-4 hours, training about 2-2.5 hours, D about 3-5 hours.
Disk: about 3 GB free.
Backup: the installed model is copied to d8_backup_before_2e next to the v7 folder before anything runs; an
install also keeps the old model in nanochat_base\old_model_<date>.

Safe mode is on, as in the 2d kit (GPU clock cap when run as Administrator, cool-down pauses, temperature log).
-FullSpeed turns it off.

Steps
1. Unzip round2e_kit.zip anywhere (for example on the Desktop).
2. Close the assistant if it is running. Plug in the charger. Set Windows to never sleep while plugged in.
3. Open PowerShell AS ADMINISTRATOR, go to the unzipped folder
   (cd "$env:USERPROFILE\Desktop\round2e_kit" if it is on the Desktop) and run:

   powershell -ExecutionPolicy Bypass -File .\RUN_ROUND2E.ps1

4. Stopped (window closed, sleep, power cut)? Run the same line again: finished steps are skipped.
5. At the end, upload round2e_results.zip (next to the v7 folder) to Claude.

Options
  -SkipRescore   skip B (do not score 2d again)
  -SkipTrain     only B and the report
  -NoInstall     score only, never install
  -Margin 10     need 10 more right answers in both runs (default 5)
  -Restart       train a new 2e even when one finished
  -Kit "<folder that holds rpa model>"   when the v7 folder is not in Documents\v7_kit\v7_laptop_kit
