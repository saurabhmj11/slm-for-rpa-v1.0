Round 4 laptop test: are the new serving fixes and merged models better, and how fast is the CPU?
================================================================================================
Nothing is trained or installed. Needs this laptop's v7 folder (with its .venv) and an NVIDIA GPU of 6 GB or more.

Steps
1. Close the assistant and anything heavy. Keep the laptop plugged in.
2. Unzip round4lap_kit.zip (for example in Documents).
3. PowerShell:
   cd "$env:USERPROFILE\Documents\round4lap_kit\round4lap_kit"
   powershell -ExecutionPolicy Bypass -File .\RUN_LAPTOP4.ps1
4. When it ends, send back laptop4_results.zip (next to the v7 folder). It holds numbers and answers, no model.

The stages
  check  GPU, disk, which models are on this laptop (steps 18000, 20000, 22300)
  ab     the installed model on the 289 test requests: old serving against new
  merge  averages of our own models, scored the same way (never installed)
  cpu    seconds per request on the CPU (goal: median 3 s or less)
  pack   makes the results zip

If it stops (time budget, restart, battery): run the same line again; it continues.

Options
  -Limit 3                      a quick try first (a few minutes to half an hour)
  -Hours 4                      stop after 4 hours; run again later
  -CpuOnly                      no GPU stages
  -KaggleWork "D:\round3_work"  the downloaded Kaggle output, when check says the 3b model is missing
  -Kit "D:\v7\v7_laptop_kit"    when the v7 folder is somewhere else

If check says "GPU: none found" but the laptop has an NVIDIA GPU:
   powershell -ExecutionPolicy Bypass -File .\SETUP_PC.ps1 -Gpu
