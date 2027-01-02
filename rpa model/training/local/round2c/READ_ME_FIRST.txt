Round 2c on the laptop (RTX 4060): 1.5 lakh examples, about 8-9 hours in all (best overnight)
==========================================================================================

Run it AFTER round 2b and the refiner score have finished (one job at a time; the script checks this).

What it does
  1. Makes 1,50,000 NEW data-flow training examples on the laptop with the rule-based generator (no AI model is used;
     every example passes the flow checks). About 600 are held out to test on, never trained on.
     Honest note: every request is worded differently, but they come from about 3,000-4,000 different flow shapes
     (at most 250 examples share one shape). So this teaches the model many more ways people ASK for flows; it does
     not add new kinds of process.
  2. Makes the examples file the assistant shows with each request 1,50,000 rows (v7's 69,494 + 80,506 new ones).
  3. Trains v7 gently on them: 9,000 steps (18 chunks of 500), learning rate 0.08 (round 2 used 0.35), 21% of every
     step replays v7's old data so nothing is forgotten, no file read more than 2 times. Validation after every chunk;
     the BEST chunk is kept. If no chunk beats v7, it says so and stops.
  4. Scores the new model (with the new examples file) against v7 (with its own) on the same 84 requests. Both are
     scored with the flow refiner (it is in this kit too, the same code as refiner_score.zip).
  5. Packs logs, scores and per-request answers into round2c_results.zip (a few MB, no model).
  Nothing is installed: the assistant keeps using v7 until we have checked the scores.

Time: data about 20-60 minutes (uses all CPU cores but one), training about 6-7 hours, scoring about 1-2 hours.
Disk: about 4 GB free needed (the new training file is about 1 GB).

Steps
1. Unzip round2c_laptop.zip anywhere (for example on the Desktop).
2. Close the assistant if it is running. Plug in the charger. Set Windows to never sleep while plugged in.
3. Open PowerShell in the unzipped round2c_laptop folder (Shift + right-click > Open PowerShell window here) and run:

   powershell -ExecutionPolicy Bypass -File .\RUN_ROUND2C.ps1

   v7 folder somewhere else?  add  -Kit "D:\path\v7_laptop_kit"   (the folder that holds "rpa model")
   Stopped part way?          run the same line again: data and training continue where they stopped.
   Also score the new model with v7's own examples file (1 more hour)?  add  -ExamplesAB
   Already finished and want a fresh run?                                add  -Restart

4. While it trains, watch "validation bpb after chunk N": it should go DOWN from the start value.
5. At the end, upload the round2c_results.zip it prints.
