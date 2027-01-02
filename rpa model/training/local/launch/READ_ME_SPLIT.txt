Split test: are long requests better answered job by job? About 2-4 hours, nothing is trained or installed.
=======================================================================================================
Run it AFTER the cheat test has finished (one job at a time). It scores whichever model is installed.

The installed model answers the long test requests that name their jobs one after another
("Read the csv and ... . Then email ... . Finally ...") twice:
  whole   as the app answers now
  split   each job answered alone (its own action search), the variables of the jobs before it passed on,
          the answers joined into one flow and checked
A request is only answered job by job when every job gets a checked answer; otherwise it is answered whole.

Steps
1. Unzip split_kit.zip (for example in Documents). Close the assistant.
2. PowerShell:
   cd "$env:USERPROFILE\Documents\split_kit\split_kit"
   powershell -ExecutionPolicy Bypass -File .\RUN_SPLIT.ps1
3. Upload split_results.zip (next to the v7 folder) to Claude.
Faster try: add -Limit 60 (60 requests).
