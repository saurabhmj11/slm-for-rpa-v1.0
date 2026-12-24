Round 3 on Kaggle (free GPU notebooks) instead of the PC
=========================================================

What this does: the rest of round 3 (audit, probes, probe, 3b, 3c, 3c2, 3d, selfcheck, final) runs on a free Kaggle
GPU, from where your PC
stopped (stage 3a is done on the PC; Kaggle carries on from it). It is the same run as RUN_ROUND3.ps1, with the same
stamps and folders, so it can also come back to the PC later. Nothing is downloaded on Kaggle: the code, the models,
the data and the Python wheels all come from what you upload.

Speed and how long it takes: Kaggle's T4 / P100 GPUs have no bfloat16 and the v7 model overflows in float16, so
everything runs in float32 there: roughly 2-3 times slower than the PC's RTX 4060 for training, and the scoring has
only 4 CPU cores. On the PC the stages after 3a take about 35-70 hours; on Kaggle plan for about 9-16 sessions of up
to 12 hours. Kaggle gives about 30 GPU hours a WEEK, so that is about 4-6 weeks: run 2-3 sessions a week, then wait
for the weekly reset; the run always continues where it stopped.
The newer stages: probes (diagnostics, about 1 h, plus about 8 h for the jobs-forced-to-ultra scoring), 3c2 (when
3c's own answers pass the code gates: a 500-prompt probe of the 3b and the 3c model, about 3.5-4 h each, a cut probe
continues next session; then at most 2 more 3c rounds, about 8-10 h each plus its own probe, only when the gates say
go) and selfcheck (the self-check scored off and on, 2 seeds, about 8-10 h; final turns it on only when it passed;
round3_model.zip then carries the setting and its table even when no new model was installed). To save GPU hours, set in cell 1
EXTRA = "--skip-ultra" (no ultra scoring), and/or add "--rft-iters 0" (no extra 3c rounds) or "--skip-selfcheck".

Two GPUs: choose GPU T4 x2 (step 4). Kaggle counts the session's hours, not the GPUs, so the second T4 is free speed:
training and scoring both use both GPUs (about 1.7 times faster than one T4, a guess until it is measured). Cell 1
says "2 GPU(s); the run uses both", and the run log says "GPUs: 2 (training and scoring use both ...)". If a log
line says it fell back to one GPU (for example "GPUs: 1 (...)", or "trained again on ONE GPU"), there is nothing to
do: the run carries on, on one GPU, and nothing is lost. A run can move between the PC (one GPU) and Kaggle (two)
at any time, either way.

NEW CODE WITHOUT A NEW UPLOAD (ooa_code.zip). When a newer kit comes and your big dataset is already on Kaggle, do
not upload it again. Upload only ooa_code.zip (about 2 MB; made by: python training/local/pack_for_kaggle.py
--code-only), as a second small dataset:
  a. kaggle.com > Create > New Dataset: drag ooa_code.zip in, name it ooa-code, Private, Create. (Next time: open
     that dataset > New Version, drag the newer zip in.)
  b. In the notebook: Add Input > Your Datasets > ooa-code, beside the big dataset (and the last session's Output).
  c. File > Import Notebook: the newer round3_kaggle.ipynb (it loads the helper from ooa-code), then Save & Run All.
Cell 1 says "code update: ..." and cell 2 "... code files laid over the kit". The model, data and saved state are
unchanged; only the code is newer.

You need: this kit folder (unzipped round3_kit.zip), the v7 folder on the PC, about 10 GB free disk beside it, and
internet on the PC for the upload.

1. Kaggle account
   Go to kaggle.com and sign up (free). Then verify your phone number once (your profile > Settings > Phone
   verification): Kaggle offers GPUs only to phone-verified accounts, and without a GPU the notebook stops at
   cell 1 ("NO GPU"). The notebook itself needs no internet (it may stay off).

2. Pack the files on the PC
   Stop RUN_ROUND3 first if it is running. Open PowerShell in this kit folder and run:

   powershell -ExecutionPolicy Bypass -File .\PACK_FOR_KAGGLE.ps1

   (If your v7 folder is not Documents\v7_kit\v7_laptop_kit, add -Kit "<folder that holds rpa model>".)
   It writes kaggle_upload.zip beside the v7 folder and prints its size (usually about 3-8 GB: the installed model,
   the model from before round 3, the training data round 3 reads, the code and the round-3 state). It takes only
   what round 3 needs: no .venv, no other old models, no caches. If it says the wheels could not be downloaded, the
   PC had no internet: see "If the notebook says a module is missing" below.

3. Upload it as a PRIVATE dataset
   kaggle.com > Create (+) > New Dataset. Drag kaggle_upload.zip into the window. Title: round3-kit (any name).
   Keep it Private. Click Create and wait until the upload and processing are done (can take a while for GB).

4. Make the notebook
   kaggle.com > Create (+) > New Notebook. Then File > Import Notebook > choose round3_kaggle.ipynb from this kit
   folder > Import.
   Right panel (Session options):
     - Accelerator: GPU T4 x2 (or GPU P100; if cell 1 says the P100 "DOES NOT RUN" with Kaggle's PyTorch,
       take GPU T4 x2). GPU T4 x2 is the best choice: the run uses both GPUs (see "Two GPUs" below).
     - Internet: may stay off
   Right panel > Add Input (+) > Your Datasets > round3-kit > Add.

5. Run it as a committed version (only then the results are kept)
   First, every session: look how many GPU hours you have left this week (Kaggle shows "GPU ... hours" used of
   about 30 next to the Accelerator setting, or under your profile > Settings). In cell 1 set
   GPU_HOURS_LEFT = <hours left>   for example GPU_HOURS_LEFT = 18.5
   The run then stops and saves before those hours run out. (If they run out first, Kaggle stops the session
   before it saves, and that session's work is lost.) Below about 1.5 hours left: wait for the weekly reset.
   Top right: Save Version > "Save & Run All (Commit)" > Save.
   You can close the browser; it runs on Kaggle. Open the notebook's page later and look at the version: it runs up
   to about 11.5 hours, then saves itself.

6. When the version has finished: open it (the notebook page > the version > Output / Logs). The last lines say:
   - "ROUND 3 IS FINISHED": go to step 7.
   - "NOT FINISHED: RUN AGAIN": do this:
       a. Open the notebook (Edit).
       b. Right panel > Add Input (+) > Your Work > Notebooks > this notebook > Add. (The second time and after:
          the notebook is already an input; make sure it points to its NEWEST version - Kaggle shows a
          "new version available" button next to it; click it.)
          Keep the round3-kit dataset as an input too.
       c. Set GPU_HOURS_LEFT in cell 1 to the hours now left this week (see step 5).
       d. Save Version > Save & Run All (Commit) again.
     Each session continues where the last one stopped (finished stages are never redone).
   - "THE RUN STOPPED WITH AN ERROR": its progress is saved. Run again once as above; if it stops at the same place,
     download round3_results.zip from the Output tab (if there) or round3_work/kaggle_run_log_tail.txt and send it.

7. Results
   On the finished version: Output tab > download round3_results.zip and send it back (it holds the scores, gates and
   logs; no model). If a model was installed, round3_model.zip is there too.

Bringing the model back to the PC (only when round3_model.zip is there and you want to use it on the PC now)
   1. Close the assistant. In the v7 folder, rename "rpa model\nanochat_base\chatsft_checkpoints\d8" to
      "d8_before_kaggle" (your old model stays there).
   2. Unzip round3_model.zip into the v7 folder (the folder that holds "rpa model"), so it fills
      "rpa model\nanochat_base\chatsft_checkpoints\d8" and "rpa model\sft". Allow it to replace files.
   3. Restart the assistant (start_assistant.bat).
   Or simply send round3_results.zip and wait for the next kit.

If the notebook says a module is missing (the PC could not download the wheels)
   On a PC with internet, run PACK_FOR_KAGGLE.ps1 again and upload the new zip as a new version of the dataset
   (dataset page > New Version). Or verify your phone on Kaggle, turn Internet on in the notebook's right panel,
   and run again: the notebook then installs it from the internet.

PLAN-LITE TEST (after round 4): did the short plan format cost round 4 its score?
   In cell 3 of the notebook set EXTRA = "--planlite-test". Inputs: the round3-kit dataset, the newest code zip
   dataset, and the round-4 run's newest Output (its saved state), as for any next session.
   What it does: scores the round-4 model once more on the 289 set with the app code of the code zip; then trains
   500 steps from the installed model twice, once with plan-lite data and once with full plans (same settings), and
   scores each once on the 289 set. Nothing is installed and round 4's files are not changed.
   Time: about 5 to 6 GPU hours on T4 x2 (an estimate, not measured); one session should be enough. "NOT FINISHED: RUN
   AGAIN" works as above, with the same EXTRA.
   Result: the last lines of the log, and planlite/report.json in round3_results.zip. "full format better" means
   the full-plan model got at least 15 more of the 289 and more in fast mode; else "plan format not shown to be the
   cause" (500 steps is a small test).
   Afterwards the saved training data (sft_render) is the full-plan one.

Good to know
   - Every cell can be run again; a session that already restored keeps its progress.
   - The Output of each version holds only round3_work (the state for the next session: work_state.json, a few
     part_*.r3tar files (tar archives of about 2 GB), and kaggle_run_log_tail.txt, the end of the run log) and the zips.
   - If a step runs longer than its estimate, the run is stopped at the end of the session's hours (HARD TIME
     LIMIT in the log) so the save cell still runs; that step continues in the next session.
   - Kaggle's limits: a session stops after 12 hours; about 30 GPU hours a week; the Output must stay under about
     20 GB (the notebook keeps it under 18.5 GB).
   - To move the run back to the PC: download round3_work from the newest version's Output, then on the PC (in the
     kit folder):  python "rpa model\training\local\kaggle_round3.py" unpack --work <the round3_work folder>
     --kit <the folder that holds rpa model>   and run RUN_ROUND3.ps1 (the folders and stamps are the same as on
     the PC; a training run, the 3c sampling and DPO continue where Kaggle stopped).
