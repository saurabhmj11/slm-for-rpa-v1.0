Self-training kit (reward training, the safe kind) on the laptop (RTX 4060): one command, about 6-10 hours
==========================================================================================================

Why: rounds 2d and 2e added generated data and the score did not move (83-86 of 289). This round does something
different: the model learns from its OWN answers that the platform checker proves correct.

What it does
  C. The installed model writes 8 answers to each of 800 requests (70% long composed processes, none close to a test
     request). The checker scores every answer; the best CORRECT answer of each request is kept (valid flow, every
     needed action in order). Requests where the model is sometimes right teach the most; easy ones are capped.
     Then a gentle 1,500-step refine on those answers (each read up to 4 times: about 8-15% of the round), mixed with
     the usual data so nothing is forgotten (6 chunks, the best chunk kept).
  D. The new model against the installed one: steady scoring, 289 requests, twice. Installed only when it wins BOTH
     runs by 5 or more right answers (-Margin).
  E. Packs logs, scores and the sampling report into rft_results.zip (a few MB, no model).

It also reports how often the model gets a long request right with 1 answer and with 8 answers: if 8 answers
are right much more often than 1, best-of-N at answer time and this training both have room to help.

Time: answers up to 4 hours (-SampleMinutes), training about 1-1.5 hours, scoring about 3-5 hours.
Backup: the installed model is copied to d8_backup_before_rft first.

Steps
1. Unzip rft_kit.zip (for example on the Desktop). Close the assistant. Charger in, no sleep.
2. PowerShell AS ADMINISTRATOR:
   cd "$env:USERPROFILE\Desktop\rft_kit"
   powershell -ExecutionPolicy Bypass -File .\RUN_RFT.ps1
3. Stopped? Run the same line again: finished steps are skipped.
4. Upload rft_results.zip (next to the v7 folder) to Claude.

Options: -Requests 400 (fewer, faster) | -SampleMinutes 120 | -Margin 10 | -NoInstall | -Restart | -FullSpeed
