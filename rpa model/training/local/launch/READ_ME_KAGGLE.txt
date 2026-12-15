Round 3 on Kaggle (free GPU notebooks) instead of the PC
=========================================================

What this does: the rest of round 3 (audit, probe, 3b, 3c, 3d, final) runs on a free Kaggle GPU, from where your PC
stopped (stage 3a is done on the PC; Kaggle carries on from it). It is the same run as RUN_ROUND3.ps1, with the same
stamps and folders, so it can also come back to the PC later. Nothing is downloaded on Kaggle: the code, the models,
the data and the Python wheels all come from what you upload.

Speed: Kaggle's P100 / T4 GPUs have no bfloat16 and the v7 model overflows in float16, so everything runs in float32
there. That is slower than the PC's RTX 4060 (roughly 2-3 times for training). Expect about 2-4 sessions of up to
12 hours each. Kaggle gives about 30 GPU hours a week; if the run needs more, it waits for next week's hours and
continues where it stopped.

You need: this kit folder (unzipped round3_kit.zip), the v7 folder on the PC, about 10 GB free disk beside it, and
internet on the PC for the upload.

1. Kaggle account
   Go to kaggle.com and sign up (free). Phone verification is NOT needed for this notebook (it uses no internet).
   Kaggle asks for it only if you want a GPU and it says your account needs it: then do it once
   (Settings > Phone verification).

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
     - Accelerator: GPU P100 (or GPU T4 x2 if P100 is not offered)
     - Internet: may stay off
   Right panel > Add Input (+) > Your Datasets > round3-kit > Add.

5. Run it as a committed version (only then the results are kept)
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
       c. Save Version > Save & Run All (Commit) again.
     Each session continues where the last one stopped (finished stages are never redone).
   - "THE RUN STOPPED WITH AN ERROR": its progress is saved. Run again once as above; if it stops at the same place,
     download round3_results.zip from the Output tab (if there) and send it.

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

Good to know
   - Every cell can be run again; a session that already restored keeps its progress.
   - The Output of each version holds only round3_work (the state for the next session; a few GB) and the zips.
   - Kaggle's limits: a session stops after 12 hours; about 30 GPU hours a week; the Output must stay under about
     20 GB (the notebook keeps it under 18.5 GB).
   - To move the run back to the PC: download round3_work from the newest version's Output and ask for the
     PC steps (the folders and stamps are the same as on the PC).
