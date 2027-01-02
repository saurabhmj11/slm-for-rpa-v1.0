Round 3 kit on the PC (RTX 4060 8 GB): one command runs everything, stage by stage (start it in the evening)
==========================================================================================================

Run this AFTER the 2e2 kit or the all-in-one kit (it needs their code and the 2c2 data of the launch kit).
One job at a time: the script stops if training, scoring, a data step or the assistant is running in another window.

Why: short requests are about 90% right, long requests with several parts about 1%. Answering long requests job by
job already helps (composed set 1 -> 20 of 150 right with no training). Round 3 now holds the whole round-4 plan
(notes/ROUND_4_PLAN.md) in one kit: first the 3jobs model as the control, then wired job rows, state rows, new split
grammar and the model's own fix rows (recipe 4jobs), a strict self-training pass, and DPO only if it is needed.
Every model is judged by code (the checker and reward_v4), never by another AI. Nothing an AI wrote is trained on.

Stages (each one is stamped when it ends; a stage that stops or fails is never taken as done)
  3a      the 3jobs control, as before: data, training, double scoring against the installed model (installed only
          when it wins both runs by -Margin), the split test, then the oracle-split diagnostic.
          About 8-14 hours (6-10 with -SkipSplitTest).
          Already ran 3a with the earlier round-3 kit (3jobs trained, scored twice, split test done)? Then 3a is
          recognised as done: nothing is trained or scored again, only the oracle-split diagnostic runs (up to
          2 x -SplitMinutes), then the script goes on to audit.
  audit   the reward check (CPU, a few minutes). If it fails the script stops before any more GPU work: send the zip.
  probes  cheap checks on the model installed now (notes/RECURSIVE_PLAN.md step 1), reports in round3_results\probes;
          they never stop the run and the stages after them never wait for them: G0 (how close the right action
          was where the model picked a wrong one; about 30 min), the composed set with every job in ultra mode
          (about 2-4 hours; -SkipUltra leaves it out) and the self-check's offline probe (CPU, minutes).
  probe   picks the start model (3jobs if it is at least as good as the model you had before round 3 on the 289
          set AND on the composed set answered job by job, both runs of 3a averaged; else the model before round 3,
          found in d8_backup_before_round3 or nanochat_base\old_model_<date>), makes the 4jobs data
          (about 40 min of CPU the first time), then trains 20% of it once without and once with plan-lite (about
          30 min of training) and scores both. The gate decides whether wired jobs help and whether plan-lite stays.
          When wired jobs do not help, only they are left out: 3b still trains the split, state and fix rows.
          Scoring adds about 2-4 hours.
  3b      recipe 4jobs, about 2 epochs from the start model (about 2.5 hours), then the eval suite (about 3-5 hours):
          the 289 set, the composed set by split / step path / gold split, 300 held-out wired job rows, 150 held-out
          wired-composed requests, 200 split rows with no sequence word, and your own requests (see below). The gate
          says go, kill, or one more epoch (then about 1.2 hours more and the suite again). A model that passes a
          gate (3b, 3c, 3d) is scored once more with other seeds (about 2-4 hours) and the gate is read again on
          the mean of both runs, so one lucky run does not decide.
  3c      only after a 3b "go": the 3b model writes 8 answers to 6,000 job and state prompts, the reward check part
          (b) runs on those answers, the strictly right answers are kept, the failed ones become fix rows; the model
          also answers 3,000 long requests whole, and about 30% of the state rows are cut from those answers. Then
          it is retrained for one epoch: kept answers 40%, fix rows 20%, 4jobs replay 40% (recipe 4rft; about 3-4
          hours in all), then the eval suite and the 3c gate.
  3c2     one more 3c round, only when 3c's own answers show room for it (checked by code, no GPU) and the 3c model
          beats 3b on 500 fixed probe prompts (about 1.5 hours of sampling per model; only a whole probe counts): fresh prompts, retrained from 3b on the
          kept answers of every round, then its gate (about 4-6 hours a round). -RftIters 0: never; -RftIters 2: a
          second extra round, only when the first gained 3 probe points. The best round gets the full suite.
  3d      only if loops or overlong answers persist after the best 3c round and reward check (b) passed: DPO on
          that round's pairs (about 1.5 hours), the eval suite and the 3d gate.
  selfcheck  the assistant's self-check (it checks its own answer by code and fixes a suspect step) on the model
          final installs: off and on, 2 seeds each (about 4-5 hours). It is turned on only when it gains 6 or more
          composed requests without losing on the 289 set or slowing answers by over 20 s. -SkipSelfCheck: off.
          (Answers built block by block by the step path are not self-checked.)
  final   the best model that passed its gate is installed with "split": true ("step" only when the step-path gate
          passed; "selfcheck" only when the selfcheck gate passed on it). A stage the gate killed is never installed. If none passed, the model from 3a (or before) stays.
          With -NoInstall the pick is only shown and final is not stamped: run again without -NoInstall to install.
          Then round3_results.zip is packed.
In all: about 2-3.5 days if every stage runs (probes, 3c2 and selfcheck add up to about 1 day). You can stop any
time and continue later.

Steps
1. Unzip round3_kit.zip anywhere (for example on the Desktop).
2. Close the assistant if it is running. Plug in the charger. Set Windows to never sleep while plugged in.
3. Optional: your own test requests. Make a file my_requests.jsonl next to RUN_ROUND3.ps1 with about 60 requests
   you typed yourself, the way you would ask the assistant, one per line, either as plain text or as
   {"request": "..."}. They are only scored (no right answer is needed: the report says how many gave a checked
   flow), never trained on. This is the only test not made by code.
4. Open PowerShell AS ADMINISTRATOR, go to the unzipped folder
   (cd "$env:USERPROFILE\Desktop\round3_kit" if it is on the Desktop) and run:

   powershell -ExecutionPolicy Bypass -File .\RUN_ROUND3.ps1

5. Stopped (window closed, sleep, power cut)? Run the same line again: finished stages and steps are skipped and a
   stopped training or scoring continues where it stopped.
6. At the end (or when the script stops at a gate and says so), send round3_results.zip (next to the v7 folder).
   It holds logs, gate decisions, scores and per-request answers; no model.

Disk: about 8 GB free (data, training runs and a copy of every stage's model).
Backup: d8_backup_before_round3 (backup_done.txt in it marks a whole copy); every install also keeps the old model,
its catalog, examples and render settings in nanochat_base\old_model_<date>.
Safe mode is on (GPU clock cap when run as Administrator, cool-down pauses, temperature log). -FullSpeed turns it off.
One GPU is used (-Gpus N with a second NVIDIA GPU splits only the scoring over them; Windows trains on one GPU).
Kaggle's GPU T4 x2 uses both GPUs for training and scoring (READ_ME_KAGGLE.txt).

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
  Without a GPU every stage runs on the CPU (training with --allow-cpu, DPO, sampling and scoring in float32); keep
  the PC plugged in and set Windows to never sleep. Rough times on an 8-core CPU:
    3a      data 1-2 hours, training 1-3 DAYS (4 chunks; a stop keeps the finished chunks), scoring 6-10 hours
            (add -SkipSplitTest to save up to 4 hours)
    probe   4jobs data about 1 hour, two short trainings about 8-12 hours each, scoring about 6-10 hours
    3b      training about 4-6 DAYS, the eval suite about 10-15 hours (-SuiteMinutes caps a set; it continues later)
    3c      sampling stops after -RftMinutes (use -RftPrompts 1000; the CPU writes far fewer answers per hour), plus
            45 minutes of long answers, retraining about 1-2 days, the suite again
    3d      DPO about 1-2 days
  On a CPU-only PC, -Until probe (or 3b) and running the rest on a GPU PC later is usually the better plan.

Options
  -Until 3a         stop after this stage (3a, audit, probes, probe, 3b, 3c, 3c2, 3d, selfcheck, final); run again
                    without it to go on
  -Redo 3b          run this stage again and every stage after it (once: running the same line again continues;
                    to redo it once more, delete round3_results\redo_3b.txt)
  -Restart          train a new 3jobs model in 3a even when one finished (once); the later stages follow it.
                    Refused when 3a's 3jobs model is already installed (it would train from it). -Redo 3a then
                    keeps 3a's scores (the only scores of the model before round 3) and redoes the split tests only.
  -NoInstall        score only, never install
  -SkipTrain        3a only: the split test and the report (no training, no later stage)
  -SkipSplitTest    3a: no split test (saves up to 4 hours)
  -SplitMinutes 60  split test and oracle diagnostic: at most this long per run (default 120)
  -Margin 10        3a: need 10 more right answers in both scoring runs (default 5)
  -SuiteMinutes 600 eval suite: at most this long per set; a set cut by it is continued on the next run
  -RftPrompts 6000  3c: prompts sampled (8 answers each)
  -RftMinutes 180   3c: sampling stops after this long (what is done is used)
  -RftIters 1       3c2: extra 3c rounds at most (0: none, 2 at most; each only when its gate passes)
  -SkipUltra        probes: leave out the composed set in ultra mode (saves 2-4 hours)
  -SkipSelfCheck    no self-check gate (saves 4-5 hours; the self-check stays off)
  -Workers 4        more CPU processes for the data steps and scoring (faster, hotter; default 2)
  -Kit "<folder that holds rpa model>"   when the v7 folder is not in Documents\v7_kit\v7_laptop_kit
