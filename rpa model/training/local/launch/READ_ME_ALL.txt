ALL-IN-ONE kit on the laptop (RTX 4060): one command, about 12-18 hours (start it in the evening)
=================================================================================================

Replaces running the self-training kit, the 2e2 kit and the cheat-test kit one by one. Everything runs in order,
with ONE training at the end of the data steps. Each part keeps its own folder:
  train_data\rft             the self-training answers
  train_data\round2e2        the 2e2 data
  local_run\refine2e2rft     the training run
  local_run\oracle           the cheat test
  all_results (next to the v7 folder)   logs, scores and reports to upload
If the self-training kit or the 2e2 kit already ran part of the way, their finished parts are reused (same folders).
One job at a time: stop any other kit before starting this one.

Steps it runs
  A.  Model check (a few minutes): the window, long-position decoding checked against a full forward pass, the
      tokens the name lock must accept, and whether the loop guard cuts correct answers (model_check.txt).
  B.  2d re-scored: skipped when the 2e kit already did it.
  C1. Self-training: the installed model writes 8 answers to each of 800 requests; the platform checker keeps the best
      CORRECT answer of each (up to 4 hours, -SampleMinutes).
  C2. 2e2 data: probe, data engine, composed processes toward the failures (longest part last in half), missing-step,
      glue and look-alike drills, Hinglish / casual rewordings (about 3-5 hours).
  C3. ONE training on both (3,000 steps, about 2-2.5 hours; recipe 2e2rft: the 2e2 mix, plus the self-training
      answers read up to 4 times each, which makes about 4-8% of the round for 400-800 kept answers; best chunk kept).
  D.  The new model against the installed one: steady scoring, 289 requests, twice. Installed only when it wins BOTH
      runs by 5 or more right answers (-Margin).
  F.  The cheat test on the model installed at the end: 25 requests per long set, 4 ways (about 1-2 hours;
      -OracleLimit 0 for all 174, -SkipOracle to skip).
  E.  Packs all_results.zip (a few MB, no model).
Backup: the installed model is copied to d8_backup_before_all first. Safe mode is on (as in the other kits).

Run
1. Unzip all_kit.zip (for example on the Desktop). Close the assistant. Charger in, no sleep.
2. PowerShell AS ADMINISTRATOR:
   cd "$env:USERPROFILE\Desktop\all_kit"
   powershell -ExecutionPolicy Bypass -File .\RUN_ALL.ps1
3. Stopped? Run the same line again: finished steps are skipped.
4. Upload all_results.zip to Claude.

Options: -Requests 400 -SampleMinutes 120 (faster self-training) | -SkipOracle | -OracleLimit 0 | -Margin 10 |
         -NoInstall | -Restart | -Workers 4 | -FullSpeed | -Kit "<folder that holds rpa model>"
