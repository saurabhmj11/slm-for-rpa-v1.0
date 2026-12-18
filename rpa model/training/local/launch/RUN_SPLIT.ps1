# Split test on the laptop: long requests answered whole (as now) and job by job. No training, nothing installed.
#   The installed model answers the long test requests that name their jobs one after another ("... . Then ...")
#   twice: whole, and split into jobs (each job answered alone, the answers joined).
# Run:  powershell -ExecutionPolicy Bypass -File .\RUN_SPLIT.ps1
# Stopped? Run the same line again: answers already made are kept.
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),   # the folder that holds "rpa model"
    [int]$Minutes = 120,         # at most this long per run (2 runs)
    [int]$Limit = 0,             # requests (0: all that split, about 153)
    [int]$Threads = 4
)
$ErrorActionPreference = "Continue"
if (Test-Path -LiteralPath $Kit) { $Kit = (Resolve-Path -LiteralPath $Kit).ProviderPath.TrimEnd('\') }
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Rpa = Join-Path $Kit "rpa model"
$Py = Join-Path $Rpa ".venv\Scripts\python.exe"
$Out = Join-Path (Split-Path -Parent $Kit) "split_results"
function Stop-Run([string]$msg) { Write-Host "`nSTOPPED: $msg" -ForegroundColor Red; exit 1 }
foreach ($p in @($Rpa, $Py, (Join-Path $Rpa "nanochat_base\chatsft_checkpoints\d8"), (Join-Path $Rpa "platform\contracts\flow-schema\flow.v1.json"))) {
    if (-not (Test-Path -LiteralPath $p)) { Stop-Run "not found: $p  (add -Kit `"<folder that holds rpa model>`")" }
}
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "train_pc\.py|eval_pc\.py|score_split\.py|make_round2e_data\.py|make_rft_data\.py|oracle_check\.py|bench_int8\.py|assistant.app\.py" }
if ($busy) { Stop-Run "training, scoring, the cheat test or the assistant is still running in another window. Let it finish first (one job at a time)." }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Write-Host "`n=== 1/3 adding the kit's files ===" -ForegroundColor Cyan
robocopy (Join-Path $Here "rpa model") $Rpa /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Stop-Run "copying the kit failed (robocopy $LASTEXITCODE)" }
Set-Location -LiteralPath $Rpa
$env:PYTHONUTF8 = "1"; $env:PYTHONUNBUFFERED = "1"
$env:OOA_REFINE = "1"; $env:OOA_HINTS = "1"; $env:OOA_GRAPH = "1"
Remove-Item Env:OOA_INT8, Env:OOA_SEED_OFFSET, Env:OOA_EVAL_MODE, Env:OOA_SPLIT -ErrorAction SilentlyContinue
Write-Host "`n=== 2/3 the split test: whole, then job by job, up to $Minutes min each ===" -ForegroundColor Cyan
& $Py training\local\score_split.py --minutes $Minutes --limit $Limit --threads $Threads 2>&1 |
    ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "split.txt") -Append
if ($LASTEXITCODE -ne 0) { Write-Host "the test stopped (exit $LASTEXITCODE): run this script again to continue" -ForegroundColor Yellow }
Write-Host "`n=== 3/3 packing the report ===" -ForegroundColor Cyan
$W = Join-Path $Rpa "local_run\eval_split"
if (Test-Path -LiteralPath $W) { robocopy $W $Out *.json /NFL /NDL /NJH /NJS /NP | Out-Null }
$Zip = "$Out.zip"
if (Test-Path -LiteralPath $Zip) { Remove-Item -LiteralPath $Zip -Force }
try { Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $Zip -ErrorAction Stop }
catch { Write-Host "packing failed: zip the folder $Out by hand" -ForegroundColor Yellow }
Write-Host "`nDONE. Upload this small file to Claude:  $Zip" -ForegroundColor Green
