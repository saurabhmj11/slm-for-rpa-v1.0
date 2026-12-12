Round 3 kit on the laptop (RTX 4060): one command, about 8-14 hours in all (6-10 with -SkipSplitTest; start it in the evening)
==========================================================================================================================

Run this AFTER the 2e2 kit or the all-in-one kit (it needs their code and the 2c2 data of the launch kit).
One job at a time: the script stops if training, scoring, a data step or the assistant is running in another window.

Why: short requests are about 90% right, long requests with several parts about 1%. The split test (11 Dec) showed
that answering long requests job by job, with no training at all, already takes the composed set from 1 to 20 of 150
right (20 gained, 1 lost); the assistant now does that by default. The assistant can now answer a
long request job by job: it cuts the request where a new sentence starts with "then", "after that", "next", ...,
answers each job alone (with what the earlier jobs made passed in as variables) and joins the answers. The model was
never trained on such job requests, and it cannot cut a long request that has no such words. Round 3 trains both:
  - job rows (12,000): one job of a longer request, with ALL the earlier jobs' variables shown, exactly as the
    assistant asks it
  - split rows (12,000): a long request -> its jobs in order ("Jobs: 1. ... 2. ..."), or "Jobs: one"
  - a real replay of the original training mix (44%), so short requests are not forgotten (earlier rounds lost set-1
    points), and a little of the earlier rounds' data (17.5%)
Everything is made by code from the checked processes of earlier rounds; no AI-written text.

What it does
  1. Checks the folder, the GPU, that nothing else runs, free disk; copies the installed model (and its catalog,
     examples and render settings) to d8_backup_before_round3 next to the v7 folder.
  2. Copies the kit's code into the v7 folder.
  3. Makes the round-3 data (folder train_data\round3): the job and split records, rendered like the rest of the
     training data with the examples file the model is served with. Prints the context version it rendered with.
     When that is ctx-v2 it also renders the earlier rounds' files again (composed, 2e, 2e2 drills, reword,
     dataflow_big and their validation files) from their records: until 11 Dec they were rendered in the older ctx-v1
     layout, so the model trained on a different action list than the assistant shows it. The old files are kept in
     train_data\sft_render\ctxv1_backup. (This adds up to about an hour.)
  4. Trains recipe 3jobs: 2,000 steps from the installed model in 4 chunks, a gentle learning rate, the chunk with the
     best validation kept (validation includes held-out job and split rows). Mix: job rows 25%, split rows 8%, the
     original mix 44%, earlier rounds 17.5%, the rest 5.5%.
  5. Scores the new model against the installed one, steady, twice; BOTH answer long requests job by job; only the
     new model may also cut a request itself. Installed only when it wins BOTH runs by -Margin (default 5) or more
     right answers. A model of this recipe is installed with "split": true in sft\render_report.json; that is how
     the assistant knows it can ask the model to cut a request. Models of other recipes never get it.
  6. The split test on the model installed at that point: the long requests whole, then job by job.
  7. Packs logs, scores, per-request answers and the data report into round3_results.zip (a few MB, no model).

Time: data about 1-2 hours (+ up to 1 hour to render the earlier rounds' files again), training about 1.5-2 hours,
scoring about 3-5 hours, split test up to 4 hours.
Disk: about 3 GB free.
Backup: d8_backup_before_round3 (backup_done.txt in it marks a whole copy); an install also keeps the old model, its
catalog, examples and render settings in nanochat_base\old_model_<date>.

Safe mode is on (GPU clock cap when run as Administrator, cool-down pauses, temperature log). -FullSpeed turns it off.

Steps
1. Unzip round3_kit.zip anywhere (for example on the Desktop).
2. Close the assistant if it is running. Plug in the charger. Set Windows to never sleep while plugged in.
3. Open PowerShell AS ADMINISTRATOR, go to the unzipped folder
   (cd "$env:USERPROFILE\Desktop\round3_kit" if it is on the Desktop) and run:

   powershell -ExecutionPolicy Bypass -File .\RUN_ROUND3.ps1

4. Stopped (window closed, sleep, power cut)? Run the same line again: finished steps are skipped.
5. At the end, upload round3_results.zip (next to the v7 folder) to Claude.

Another PC, or a PC without a GPU
  The model and the data are only in the v7 folder (they are not in the kit or on GitHub). Copy the whole folder
  C:\Users\<you>\Documents\v7_kit\v7_laptop_kit from the laptop to the same place on the PC (a USB disk is fine;
  at least nanochat_base, train_data\dataflow_big, train_data\sft_render, nanochat and platform inside "rpa model").
  1. Install Python 3.10 or newer from python.org (tick "Add python.exe to PATH").
  2. PowerShell in the unzipped kit folder:
       powershell -ExecutionPolicy Bypass -File .\SETUP_PC.ps1
     (makes rpa model\.venv with PyTorch for the CPU, or for the GPU when the PC has an NVIDIA one)
  3. Then:
       powershell -ExecutionPolicy Bypass -File .\RUN_ROUND3.ps1 -CpuOnly      (no GPU)
       powershell -ExecutionPolicy Bypass -File .\RUN_ROUND3.ps1               (NVIDIA GPU)
  Without a GPU: data about 1-2 hours, training about 1-3 DAYS (4 chunks; a stop keeps the finished chunks), scoring
  about 6-10 hours. Keep the PC plugged in and set Windows to never sleep. Add -SkipSplitTest to save up to 4 hours.

Options
  -SkipTrain        only the split test and the report
  -NoInstall        score only, never install
  -SkipSplitTest    no step 6 (saves up to 4 hours; step 5 already scores both models job by job)
  -SplitMinutes 60  at most this long per split-test run (default 120)
  -Margin 10        need 10 more right answers in both runs (default 5)
  -Restart          train a new round-3 model even when one finished (once: after a stop, the same line continues
                    that new run)
  -Workers 4        more CPU processes for the data step (faster, hotter; default 2)
  -Kit "<folder that holds rpa model>"   when the v7 folder is not in Documents\v7_kit\v7_laptop_kit
