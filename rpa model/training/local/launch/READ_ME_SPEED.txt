Speed test: how fast does the model answer on this PC's CPU? About 1.5 hours, nothing is trained or installed.
==========================================================================================================
The goal for the first release is a median of 3 seconds or less per request on the CPU (today about 10-17 s).
This test measures the installed model in 5 ways, each in a fresh process, on the same 34 test requests:
  baseline              as the app runs today
  threads               one thread per CPU core
  int8                  8-bit weights (smaller, usually faster; answers may change a little)
  lookup                lookup decoding (copies likely tokens from the request, the model checks them)
  int8+lookup+threads   all three
For each: median and slowest-10% seconds per request, tokens per second, and how many answers are exactly the
same as baseline's. A switch is only worth keeping when its answers stay the same (or its score is not lower).

Steps
1. Close the assistant and anything heavy (browser videos, games): the timings need the CPU to themselves.
2. Unzip speed_kit.zip (for example in Documents).
3. PowerShell:
   cd "$env:USERPROFILE\Documents\speed_kit\speed_kit"
   powershell -ExecutionPolicy Bypass -File .\RUN_SPEED.ps1
4. Send back speed_results.zip (next to the v7 folder).

Options
  -Score          also score baseline and int8+lookup+threads on all 289 test requests (several hours more)
  -PerSet 3       a quicker try (19 requests)
  -Kit "D:\v7\v7_laptop_kit"   when the v7 folder is somewhere else
