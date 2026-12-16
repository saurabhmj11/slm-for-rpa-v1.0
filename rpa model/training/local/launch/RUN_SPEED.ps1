# Speed test on this PC: how fast the installed model answers on the CPU, and which speed switches keep the same
#   answers. No training, nothing installed or changed. Configurations (each in a fresh process): baseline (today),
#   threads, int8, lookup decoding, int8+lookup+threads. MVP goal: a median of 3 s or less per request.
# Run:  powershell -ExecutionPolicy Bypass -File .\RUN_SPEED.ps1            (about 1.5 hours)
#       add -Score to also score baseline and int8+lookup+threads on all 289 test requests (several hours more)
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),   # the folder that holds "rpa model"
    [int]$PerSet = 6,            # requests from each test set (5 sets), plus 4 long two-job requests
    [int]$Minutes = 90,          # the speed part, all configurations together
    [int]$Threads = 0,           # threads of the "threads" configurations (0: this PC's physical cores)
    [int]$LookupK = 8,
    [switch]$Score,              # also the 289 score of baseline and int8+lookup+threads
    [int]$ScoreMinutes = 150     # per scored configuration
)
$ErrorActionPreference = "Continue"
if (Test-Path -LiteralPath $Kit) { $Kit = (Resolve-Path -LiteralPath $Kit).ProviderPath.TrimEnd('\') }
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Rpa = Join-Path $Kit "rpa model"
$Py = Join-Path $Rpa ".venv\Scripts\python.exe"
$Out = Join-Path (Split-Path -Parent $Kit) "speed_results"
function Stop-Run([string]$msg) { Write-Host "`nSTOPPED: $msg" -ForegroundColor Red; exit 1 }
foreach ($p in @($Rpa, $Py, (Join-Path $Rpa "nanochat_base\chatsft_checkpoints\d8"), (Join-Path $Rpa "platform\contracts\flow-schema\flow.v1.json"))) {
    if (-not (Test-Path -LiteralPath $p)) { Stop-Run "not found: $p  (add -Kit `"<folder that holds rpa model>`")" }
}
if (-not (Get-ChildItem -LiteralPath (Join-Path $Rpa "nanochat_base\chatsft_checkpoints\d8") -Filter "model_*.pt" -ErrorAction SilentlyContinue)) {
    Stop-Run "no installed model (model_*.pt) in nanochat_base\chatsft_checkpoints\d8"
}
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "train_pc\.py|eval_pc\.py|score_split\.py|round3_run\.py|round3_suite\.py|oracle_check\.py|bench_int8\.py|bench_speed\.py|assistant.app\.py" }
if ($busy) { Stop-Run "training, scoring, another test or the assistant is still running. Close it first: the timings must have the CPU to themselves." }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Write-Host "`n=== 1/3 adding the kit's files ===" -ForegroundColor Cyan
robocopy (Join-Path $Here "rpa model") $Rpa /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Stop-Run "copying the kit failed (robocopy $LASTEXITCODE)" }
Set-Location -LiteralPath $Rpa
$env:PYTHONUTF8 = "1"; $env:PYTHONUNBUFFERED = "1"
$env:OOA_REFINE = "1"; $env:OOA_HINTS = "1"; $env:OOA_GRAPH = "1"
# every OOA_* setting that changes answers is cleared (bench_speed.py also sets each configuration's switches itself)
Remove-Item Env:OOA_INT8, Env:OOA_INT8_HEAD, Env:OOA_LOOKUP, Env:OOA_LOOKUP_K, Env:OOA_THREADS, Env:OOA_SEED_OFFSET, Env:OOA_EVAL_MODE, Env:OOA_SPLIT, Env:OOA_STEADY, Env:OOA_STEP, Env:OOA_SELFCHECK, Env:OOA_SELFCHECK_PAIRS, Env:OOA_GPUS, Env:OOA_CACHE_FILE -ErrorAction SilentlyContinue
$args_ = @("training\local\bench_speed.py", "--per-set", $PerSet, "--minutes", $Minutes, "--threads", $Threads,
           "--lookup-k", $LookupK, "--device", "cpu", "--out", (Join-Path $Rpa "local_run\speed"))
if ($Score) { $args_ += @("--score", "--score-minutes", $ScoreMinutes) }
Write-Host "`n=== 2/3 the speed test: 5 configurations, up to $Minutes min$(if ($Score) { ' + the score' }) ===" -ForegroundColor Cyan
& $Py @args_ 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "speed_log.txt") -Append
if ($LASTEXITCODE -ne 0) { Write-Host "the test stopped (exit $LASTEXITCODE): see speed_log.txt" -ForegroundColor Yellow }
Write-Host "`n=== 3/3 packing the report ===" -ForegroundColor Cyan
$W = Join-Path $Rpa "local_run\speed"
if (Test-Path -LiteralPath $W) { robocopy $W $Out *.json *.jsonl *.txt /NFL /NDL /NJH /NJS /NP | Out-Null }
$Zip = "$Out.zip"
if (Test-Path -LiteralPath $Zip) { Remove-Item -LiteralPath $Zip -Force }
try { Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $Zip -ErrorAction Stop }
catch { Write-Host "packing failed: zip the folder $Out by hand" -ForegroundColor Yellow }
$T = Join-Path $Out "speed_results.txt"
if (Test-Path -LiteralPath $T) { Write-Host ""; Get-Content -LiteralPath $T }
Write-Host "`nDONE. Send back this small file:  $Zip" -ForegroundColor Green
