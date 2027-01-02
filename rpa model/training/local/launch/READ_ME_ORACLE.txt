Cheat test (oracle check): where do long requests go wrong? About 2-5 hours, nothing is trained or installed.
=============================================================================================================
Run it AFTER the self-training kit has finished (one job at a time). It scores whichever model is installed.

The installed model answers the 174 long test requests (set 3 and the composed set) four ways:
  app        as the app does
  app_gold   as the app does, but every needed action is put in the prompt (the cheat: perfect action search)
  fast       the model's single answer only
  fast_gold  the single answer with every needed action in the prompt
It also reports how many needed actions the normal action search finds, and whether long requests are longer
than the flows the model was trained on.

Steps
1. Unzip oracle_kit.zip (for example on the Desktop). Close the assistant.
2. PowerShell:
   cd "$env:USERPROFILE\Desktop\oracle_kit"
   powershell -ExecutionPolicy Bypass -File .\RUN_ORACLE.ps1
3. Upload oracle_results.zip (next to the v7 folder) to Claude.
Faster try: add -Limit 25 (25 requests per set) or -Minutes 45.
