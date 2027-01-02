Round 2b on the laptop (RTX 4060): about 2 hours in all
=======================================================

Why 2b: round 2 made v7 worse (48 -> 41 of 84). Its learning rate (0.35) was too high for a model that had already
finished fine-tuning, small files were read 5-6 times, and it kept the LAST chunk even though validation was best
at the very start. 2b fixes that:

  - learning rate 0.08 (was 0.35), warmed up over the first 2 chunks
  - 800 steps in 8 chunks of 100 (was 2,500 in 10 of 250)
  - no training file read more than 2 times (was up to 5.6)
  - 30% of every step replays all the old data, so v7's skills are not forgotten
  - validation after every chunk on 128 rows (was 8), including ~200 held-out data-flow rows
  - the chunk with the BEST validation is kept; if no chunk beats v7, it says so and stops (nothing to test)
  - its own folder (local_run\refine2b): the round-2 run is not touched
  - scored with the SAME examples file as v7, so only the training changes (round 2 changed both)
  - the eval's per-request answers are saved, and everything is packed into one small zip to upload

Steps
1. Unzip round2b_laptop.zip anywhere (for example on the Desktop).
2. Close the assistant if it is running. Plug in the charger.
3. Open PowerShell in the unzipped round2b_laptop folder (Shift + right-click > Open PowerShell window here) and run:

   powershell -ExecutionPolicy Bypass -File .\RUN_ROUND2B.ps1

   v7 folder somewhere else?  add  -Kit "D:\path\v7_laptop_kit"   (the folder that holds "rpa model")
   Stopped part way?          run the same line again: it continues from the last saved chunk.
   Also score with round 2's bigger examples file (1 more hour)?  add  -ExamplesAB
   Already finished and want a fresh 2b run?                      add  -Restart

4. While it trains, watch the line "validation bpb after chunk N": it should go DOWN from the start (about 0.08).
5. At the end it prints the path of round2b_results.zip (a few MB, no model inside). Upload that zip here.
   Nothing is installed: the assistant keeps using v7 until we have checked the scores.
