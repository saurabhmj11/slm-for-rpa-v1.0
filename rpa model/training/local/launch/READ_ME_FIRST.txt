Launch kit on the laptop (RTX 4060): one command, about 8-10 hours in all (best overnight)
=======================================================================================

This REPLACES the old round2c_laptop.zip (do not run that one: it was made before the app swaps, the action hints,
the action graph and the refiner fixes). One job at a time: the script stops if training, scoring or the assistant is
running in another window.

What it does (nothing is installed: the assistant keeps using v7 until we have checked the scores)
  A. Integration check (2-5 min): starts the assistant the platform calls, waits for the model, checks the token
     guard and the version route, sends 3 real requests the way the platform does (/v1/chat/completions), checks
     every reply carries the machine-readable result, prints the time per request, stops it.
  B. v7 with the new assistant layers ON (flow refiner + action hints + action graph) and OFF, on the same 84 test
     requests, with the time per request and model calls per request (about 1 hour each).
     -AllLayers also scores each layer on its own (2 more hours).
  C. Round 2c2: 1,50,000 new data-flow examples made by the rule-based generator (no AI model), 40% of them the same
     process in another app (Outlook / Gmail / Teams / Slack / Google Sheets); a gentle 6,000-step refine of v7
     (12 chunks, the best chunk kept; if none beats v7 it says so and stops); then its score against v7, both with
     the layers on.
  D. Packs logs, scores, timings and per-request answers into launch_results.zip (a few MB, no model).

Time: A 5 min, B about 2 hours, data 20-60 min, training about 4-5 hours, scoring about 1-2 hours.
Disk: about 4 GB free. An old round-2c data folder (made without app swaps) is moved aside to
train_data\dataflow_big_noswap (you can delete it afterwards).

Steps
1. Unzip launch_kit.zip anywhere (for example on the Desktop).
2. Close the assistant if it is running. Plug in the charger. Set Windows to never sleep while plugged in.
3. Open PowerShell in the unzipped launch_kit folder (Shift + right-click > Open PowerShell window here) and run:

   powershell -ExecutionPolicy Bypass -File .\RUN_LAUNCH.ps1

   v7 folder somewhere else?       add  -Kit "D:\path\v7_laptop_kit"   (the folder that holds "rpa model")
   Stopped part way?               run the same line again: finished steps are skipped
   Only check + layer scores?      add  -SkipTrain      (about 2 hours)
   Skip the layer scores?          add  -SkipLayers
   Train a new 2c2 run?            add  -Restart

4. While it trains, watch "validation bpb after chunk N": it should go DOWN from the start value.
5. At the end, upload the launch_results.zip it prints.
