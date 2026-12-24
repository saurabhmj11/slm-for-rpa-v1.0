# Plan from 8 Dec 2026 (all current requirements)

Rules: own model only (no outside weights, no AI-written data, escalation off); one job at a time on the laptop;
every change is scored on the 289-request benchmark (auto mode) before it is installed.

| Step | What | Who / where | Time | Done when |
|---|---|---|---|---|
| 0 | Round 2d kit finishes; send `round2d_results.zip`. Run `training/diversity_check.py` on `train_data\sft_render` | Owner, laptop | 6-10 h (running) | Zip and diversity output sent |
| 1 | Read 2d results: 2c2 and 2d vs v7 on 289 requests (set 3, composed, beginner), sign test; keep the installed best | Claude | 1 h | Installed model decided, handoff updated |
| 2 | Speed without retraining: CPU threads, prompt-lookup (copy) decoding, answer cache; tests that answers are unchanged | Claude builds, owner measures | 1 day + 1 h laptop | Same 289 score, median time per request lower |
| 3 | Data round 2e: drills / format primer (plan line -> one action, one step's JSON), data engine (coverage score finds failures, generate more of those), graph-guided new combinations, Hinglish templates, more views of long / composed rows | Claude builds data (CPU), owner trains (refine, about 3-4 h) and scores | 2-3 days | 2e beats the installed model on 289, set 3 / composed up, nothing else down |
| 4 | int8 quantization test: speed and 289 score; keep only if the score holds | Claude builds, owner measures | half a day | Decision recorded |
| 5 | MVP readiness: deployment fixes (compose tag vs build version, model-server service file and threads, requirements), clean install on a fresh machine, start the gold test set (300 real requests with checked flows) | Claude (fixes), owner's team (gold set) | 1 week | Clean install passes; first 100 gold requests |
| 6 | MVP gate: set 1+2 >= 90%, beginner >= 65%, verified flows >= 90%, median <= 3 s on CPU, review-before-run in the UI | Owner + Claude | - | Go / no-go |
| 7 | Pilot: 5-10 users, 2-4 weeks, Accept / Edit / Reject on; weekly `ingest_feedback.py` | Owner | 2-4 weeks | 500+ feedback rows |
| 8 | Round 3 on a rented GPU: retrain with pilot gold data; test per-layer value embeddings (Karpathy: sharing hurt); recipe seed 1 and the MTP head (also enables self-speculative decoding) | Claude kit, RunPod | 1-2 days, about $60-120 | Better model on 289 + gold set |
| 9 | Later: longer pretraining only if step 8 shows a capacity limit; real UiPath projects for the converter; GPU startup programs | Owner + Claude | - | - |
