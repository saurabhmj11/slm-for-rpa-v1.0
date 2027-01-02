# Round 4 on this laptop: measure the serving fixes (old against new), weight merges of our own models, and the CPU
#   speed. No training, nothing installed or changed (only the kit's code files are copied over the v7 folder).
# Run:  powershell -ExecutionPolicy Bypass -File .\RUN_LAPTOP4.ps1          (run the same line again to continue)
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),   # the folder that holds "rpa model"
    [double]$Hours = 10,         # time budget of this run, all stages
    [string]$Stages = "check,ab,merge,cpu,pack",
    [int]$Seeds = 2,
    [int]$Limit = 0,             # quick try: this many short and composed requests only
    [string]$Redo = "",          # a stage to do again
    [string]$KaggleWork = "",    # a downloaded round3_work folder (when the 3b model is missing)
    [string]$Search = "",        # another folder that holds models (a v7 copy)
    [switch]$CpuOnly             # skip the GPU stages
)
$ErrorActionPreference = "Continue"
if (Test-Path -LiteralPath $Kit) { $Kit = (Resolve-Path -LiteralPath $Kit).ProviderPath.TrimEnd('\') }
if ($KaggleWork -and (Test-Path -LiteralPath $KaggleWork)) { $KaggleWork = (Resolve-Path -LiteralPath $KaggleWork).ProviderPath.TrimEnd('\') }
if ($Search -and (Test-Path -LiteralPath $Search)) { $Search = (Resolve-Path -LiteralPath $Search).ProviderPath.TrimEnd('\') }
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Rpa = Join-Path $Kit "rpa model"
$Py = Join-Path $Rpa ".venv\Scripts\python.exe"
function Stop-Run([string]$msg) { Write-Host "`nSTOPPED: $msg" -ForegroundColor Red; exit 1 }
foreach ($p in @($Rpa, $Py, (Join-Path $Rpa "nanochat_base\chatsft_checkpoints\d8"), (Join-Path $Rpa "platform\contracts\flow-schema\flow.v1.json"))) {
    if (-not (Test-Path -LiteralPath $p)) { Stop-Run "not found: $p  (add -Kit `"<folder that holds rpa model>`")" }
}
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "train_pc\.py|eval_pc\.py|score_split\.py|round3_run\.py|round3_suite\.py|oracle_check\.py|bench_int8\.py|bench_speed\.py|laptop_round4\.py|assistant.app\.py" }
if ($busy) { Stop-Run "training, scoring, another test or the assistant is still running. Close it first." }
Write-Host "`n=== adding the kit's files ===" -ForegroundColor Cyan
robocopy (Join-Path $Here "rpa model") $Rpa /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Stop-Run "copying the kit failed (robocopy $LASTEXITCODE)" }
Set-Location -LiteralPath $Rpa
$env:PYTHONUTF8 = "1"; $env:PYTHONUNBUFFERED = "1"
$env:OOA_REFINE = "1"; $env:OOA_HINTS = "1"; $env:OOA_GRAPH = "1"
# keep the PC awake while this runs (the setting is given back when the script ends)
try {
    Add-Type -Name Power -Namespace Win32 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
    [Win32.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
} catch { Write-Host "note: set Windows not to sleep while this runs" -ForegroundColor Yellow }
$args_ = @("training\local\laptop_round4.py", "--hours", $Hours, "--stages", $Stages, "--seeds", $Seeds, "--limit", $Limit)
if ($Redo) { $args_ += @("--redo", $Redo) }
if ($KaggleWork) { $args_ += @("--kaggle-work", $KaggleWork) }
if ($Search) { $args_ += @("--search", $Search) }
if ($CpuOnly) { $args_ += "--cpu-only" }
& $Py @args_
$Code = $LASTEXITCODE
try { [Win32.Power]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null } catch { }
$Run = "round4lap"
if ($Limit -gt 0) { $Run = "round4lap_smoke" }
$Zip = Join-Path $Rpa "local_run\$Run\laptop4_results.zip"
$Send = Join-Path (Split-Path -Parent $Kit) "laptop4_results.zip"
if (Test-Path -LiteralPath $Zip) { Copy-Item -LiteralPath $Zip -Destination $Send -Force }
if ($Code -eq 3) { Write-Host "`nThe time budget ended. Run the same line again to continue." -ForegroundColor Yellow }
elseif ($Code -ne 0) { Write-Host "`nSomething stopped (exit $Code). Send back the zip anyway." -ForegroundColor Yellow }
else { Write-Host "`nDONE." -ForegroundColor Green }
if (Test-Path -LiteralPath $Send) { Write-Host "Send back this small file:  $Send" -ForegroundColor Green }
exit $Code
