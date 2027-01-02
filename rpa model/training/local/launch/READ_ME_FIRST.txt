Round 2d kit on the laptop (RTX 4060): one command, about 6-9 hours in all (best overnight)
=========================================================================================

Run this AFTER the launch kit (it needs that kit's 2c2 data and 2c2 model). One job at a time: the script stops if
training, scoring or the assistant is running in another window.

Why: the model knows its ~3,300 process shapes but fails new combinations of steps it knows (long requests: 3 of 24
right). Round 2d trains on processes made by joining two or three checked processes into one, so it sees many more
shapes. The score now also runs the app's own mode (plan + step builder), which earlier scores never used.

What it does
  A. Integration check (2-5 min): starts the assistant the platform calls, checks it, sends 3 real requests, stops it.
  B. 2c2 against v7 on the FULL benchmark: 289 requests (sets 1-3, all 80 beginner requests, 150 composed long
     processes made from step combinations held out of all training). The better model is INSTALLED (the old one is
     kept in nanochat_base\old_model_<date>; v7 is also backed up beside the kit folder).
  C. Round 2d: 60,000 composed processes (no AI model; every one passes the platform checker), then a gentle
     4,000-step refine of the installed model (8 chunks, the best chunk kept; if none beats the start it says so).
  D. 2d against the installed model on the same 289 requests; installed only if better.
  E. Packs logs, scores and per-request answers into round2d_results.zip (a few MB, no model).

Time: A 5 min, B about 1-3 hours, data 30-90 min, training about 3 hours, D about 1-3 hours.
Disk: about 3 GB free.

Safe mode (on by default; the laptop crashed with 0x116, the graphics driver timing out under load)
  - caps the GPU clock at 1500 MHz when PowerShell runs as Administrator (removed again at the end; a restart
    also removes it), 2-minute cool-downs between heavy steps and between training chunks, 2 CPU processes
  - writes a GPU temperature log every 15 s (gpu_temps_*.csv) and the last crashes + driver version
    (system_info.txt) into the results: after a crash, the log shows whether heat was the cause
  - before running, once: install the latest NVIDIA Studio driver (Custom > Clean installation), then in an
    Administrator PowerShell:  reg add "HKLM\System\CurrentControlSet\Control\GraphicsDrivers" /v TdrDelay /t REG_DWORD /d 60 /f
    and restart. Close Steam, browsers and games.
  -FullSpeed turns safe mode off.

Steps
1. Unzip round2d_kit.zip anywhere (for example on the Desktop).
2. Close the assistant if it is running. Plug in the charger. Set Windows to never sleep while plugged in.
3. Open PowerShell AS ADMINISTRATOR (Start > type PowerShell > Run as administrator), go to the unzipped folder
   (cd "$env:USERPROFILE\Desktop\round2d_kit" if it is on the Desktop) and run:

   powershell -ExecutionPolicy Bypass -File .\RUN_LAUNCH.ps1

   v7 folder somewhere else?       add  -Kit "D:\path\v7_laptop_kit"   (the folder that holds "rpa model")
   Stopped part way?               run the same line again: finished steps are skipped
   Only the check + full score?    add  -SkipTrain      (about 2-3 hours)
   Score but never install?        add  -NoInstall
   Train a new 2d run?             add  -Restart
   Still crashes?                  add  -Workers 1      (one CPU process; default 2)

4. While it trains, watch "validation bpb after chunk N": it should go DOWN from the start value.
5. At the end, restart the assistant and upload the round2d_results.zip it prints.
