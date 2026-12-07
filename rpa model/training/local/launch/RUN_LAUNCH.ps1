# Launch kit on the laptop (RTX 4060): one command, one job at a time, every step resumable. Nothing is installed.
#   A. integration check: the assistant endpoint the platform calls (start, ready, token guard, 3 real requests, stop)
#   B. v7 with the new assistant layers on and off (flow refiner, action hints, action graph): score + time per request
#   C. round 2c2: 1.5 lakh new data-flow rows, 40% of them the same process in another app (Outlook, Gmail, Teams,
#      Slack, Google Sheets), a gentle 6,000-step refine of v7 (best chunk kept), its score against v7
#   D. a small results zip to upload (logs, scores, per-request answers; no model)
# Run:  powershell -ExecutionPolicy Bypass -File .\RUN_LAUNCH.ps1
# Stopped (closed window, sleep, power)? Run the same line again: finished steps are skipped.
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),   # the folder that holds "rpa model"
    [switch]$SkipLayers,         # skip B (the layer scores, about 2 hours)
    [switch]$AllLayers,          # B also scores each layer on its own (refiner only, + hints): about 2 more hours
    [switch]$SkipTrain,          # only A, B and D
    [switch]$Restart             # throw a finished 2c2 run away and train a new one
)
$ErrorActionPreference = "Continue"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Rpa = Join-Path $Kit "rpa model"
$Py = Join-Path $Rpa ".venv\Scripts\python.exe"
$D8 = Join-Path $Rpa "nanochat_base\chatsft_checkpoints\d8"
$Sft = Join-Path $Rpa "train_data\sft_render"
$Out = Join-Path (Split-Path -Parent $Kit) "launch_results"

function Stop-Run([string]$msg) { Write-Host "`nSTOPPED: $msg" -ForegroundColor Red; exit 1 }
function Write-Step([string]$msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }

# 1. what must already be on the laptop (from the v7 run)
Write-Step "1/9 checking the laptop folder"
$need = [ordered]@{
    "the v7 folder"          = $Rpa
    "Python (.venv)"         = $Py
    "the v7 model"           = (Join-Path $D8 "model_012000.pt")
    "the tokenizer"          = (Join-Path $Rpa "nanochat_base\tokenizer\tokenizer.pkl")
    "nanochat"               = (Join-Path $Rpa "nanochat\nanochat\gpt.py")
    "the rendered data"      = (Join-Path $Sft "val.jsonl")
    "the flow rules"         = (Join-Path $Rpa "platform\contracts\flow-schema\flow.v1.json")
    "the catalog"            = (Join-Path $Sft "catalog.jsonl")
    "the render settings"    = (Join-Path $Sft "render_report.json")
    "the kit (next to this)" = (Join-Path $Here "rpa model\training\local\score_layers.py")
    "the action graph"       = (Join-Path $Here "rpa model\data\action_graph.json")
}
$missing = @($need.GetEnumerator() | Where-Object { -not (Test-Path -LiteralPath $_.Value) } |
             ForEach-Object { "  $($_.Key): $($_.Value)" })
if ($missing.Count) {
    Stop-Run ("not found:`n" + ($missing -join "`n") +
              "`nIf the v7 folder is somewhere else, run: powershell -ExecutionPolicy Bypass -File .\RUN_LAUNCH.ps1 -Kit `"<folder that holds rpa model>`"" +
              "`nTo find it:  Get-ChildItem C:\Users -Recurse -Directory -Filter 'rpa model' -ErrorAction SilentlyContinue | Select-Object FullName")
}
$gpu = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null
if (-not $gpu) { Stop-Run "no NVIDIA GPU found (nvidia-smi). Plug in the charger and check the driver." }
Write-Host "GPU: $gpu"
Write-Host "folder: $Rpa"
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "train_pc\.py|eval_pc\.py|score_refiner\.py|score_layers\.py|make_big_dataflow\.py|assistant.app\.py" }
if ($busy) { Stop-Run "training, scoring, a data step or the assistant is still running in another window. Close it first (one job at a time)." }
$free = (Get-PSDrive -Name (Split-Path -Qualifier $Rpa).TrimEnd(":")).Free
if (-not $SkipTrain -and $free -lt 4GB -and -not (Test-Path -LiteralPath (Join-Path $Rpa "train_data\dataflow_big\manifest.json"))) {
    Stop-Run ("only {0:N1} GB free on that drive: the 2c2 data needs about 4 GB (or add -SkipTrain)" -f ($free / 1GB))
}
New-Item -ItemType Directory -Force -Path $Out | Out-Null

# 2. back up the installed v7 model once
Write-Step "2/9 backing up the v7 model"
$Backup = Join-Path (Split-Path -Parent $Kit) "d8_step12000_backup"
if (Test-Path -LiteralPath (Join-Path $Backup "model_012000.pt")) {
    Write-Host "backup already there: $Backup"
} else {
    robocopy $D8 $Backup /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Stop-Run "backup failed (robocopy $LASTEXITCODE)" }
    Write-Host "backed up to $Backup"
}

# 3. the new code into the v7 folder: refiner (fixed), action hints, action graph, faster serving, the 2c2 recipe
Write-Step "3/9 adding the kit's files"
robocopy (Join-Path $Here "rpa model") $Rpa /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Stop-Run "copying the kit failed (robocopy $LASTEXITCODE)" }
Set-Location -LiteralPath $Rpa
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:OOA_REFINE = "1"; $env:OOA_HINTS = "1"; $env:OOA_GRAPH = "1"

# 4. A: the endpoint the platform calls, with v7 (about 2-5 minutes)
Write-Step "4/9 A: integration check of the assistant endpoint (v7)"
& $Py training\local\integration_check.py --out (Join-Path $Out "integration_check.json") 2>&1 |
    ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "integration_check.txt")
if ($LASTEXITCODE -ne 0) { Write-Host "integration check FAILED: the log is packed for us; the rest still runs" -ForegroundColor Yellow }

# 5. B: v7 with the layers on and off (about 1 hour per run)
if (-not $SkipLayers) {
    $cfg = if ($AllLayers) { "on,off,refine,hints" } else { "on,off" }
    Write-Step "5/9 B: scoring v7 with the assistant layers ($cfg; about 1 hour each)"
    & $Py training\local\score_layers.py --configs $cfg --per-set 25 --minutes 240 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "layers.txt") -Append
    if ($LASTEXITCODE -ne 0) { Write-Host "layer scoring stopped (exit $LASTEXITCODE): run this script again to continue it" -ForegroundColor Yellow }
    $Ld = Join-Path $Rpa "local_run\eval_layers"
    if (Test-Path -LiteralPath $Ld) { robocopy $Ld (Join-Path $Out "eval_layers") *.json /NFL /NDL /NJH /NJS /NP | Out-Null }
} else { Write-Host "skipped B (-SkipLayers)" }
$env:OOA_REFINE = "1"; $env:OOA_HINTS = "1"; $env:OOA_GRAPH = "1"

$RunDir = Join-Path $Rpa "local_run\refine2c2"
$NoResult = $false
if (-not $SkipTrain) {
    # 6. C: the data. A data folder made before the app swaps (old round-2c kit) is moved aside, not deleted.
    Write-Step "6/9 C: making the 2c2 data (about 20-60 minutes the first time; uses all CPU cores but one)"
    $Big = Join-Path $Rpa "train_data\dataflow_big"
    $Man = Join-Path $Big "manifest.json"
    if (Test-Path -LiteralPath $Man) {
        $m = Get-Content -LiteralPath $Man -Raw | ConvertFrom-Json
        if (-not $m.plan -or $null -eq $m.plan.swap) {
            $Old = Join-Path $Rpa "train_data\dataflow_big_noswap"
            if (Test-Path -LiteralPath $Old) { Remove-Item -LiteralPath $Old -Recurse -Force }
            Move-Item -LiteralPath $Big -Destination $Old
            Write-Host "the old round-2c data (no app swaps) was moved to $Old (delete it later to free space)"
        }
    }
    & $Py training\local\make_big_dataflow.py --total 150000 --examples-total 150000 --swap 0.4 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "data_2c2.txt") -Append
    if ($LASTEXITCODE -ne 0) { Stop-Run "the data step stopped (see above). Run this script again to continue it." }

    # the 2c2 model is scored with the 150,000-row examples file it trains with; v7 keeps its own (sft\examples.jsonl)
    $Ex = Join-Path $Sft "examples.jsonl"
    $BigEx = Join-Path $Sft "examples.big.jsonl"
    $R2Ex = Join-Path $Sft "examples.dataflow.jsonl"
    if (-not (Test-Path -LiteralPath $R2Ex) -and (Test-Path -LiteralPath $Ex) -and
        (Get-Item -LiteralPath $Ex).Length -ne (Get-Item -LiteralPath $BigEx).Length) {
        Copy-Item -LiteralPath $Ex -Destination $R2Ex -Force
    }
    Copy-Item -LiteralPath $BigEx -Destination $Ex -Force

    $TrainArgs = @("training\local\train_pc.py", "--mode", "refine", "--recipe", "2c2", "--start-from", "pc",
                   "--data", "train_data\sft_render")
    Write-Step "7/9 C: checking the training plan"
    & $Py @TrainArgs --check
    if ($LASTEXITCODE -ne 0) { Stop-Run "the check did not end with READY (see the lines marked ! above)" }

    $State = Join-Path $RunDir "state.json"
    $st = $null
    if (Test-Path -LiteralPath $State) { $st = Get-Content -LiteralPath $State -Raw | ConvertFrom-Json }
    $Train = -not ($st -and $st.finished -and -not $Restart)
    if (-not $Train) {
        if ($st.no_result) { $NoResult = $true }
        Write-Host "the 2c2 run already finished ($($st.finished)); to train a new one add -Restart" -ForegroundColor Yellow
    } else {
        if ($Restart) { $TrainArgs += "--restart" }
        Write-Step "7/9 C: training 2c2 (6,000 steps, about 4-5 hours; charger in, lid open)"
        Write-Host "Watch: 'validation bpb after chunk N' should go DOWN from the start value."
        & $Py @TrainArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "train_2c2.txt") -Append
        $rc = $LASTEXITCODE
        foreach ($f in "state.json", "train.log") {
            $p = Join-Path $RunDir $f
            if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out "2c2_$f") -Force }
        }
        if ($rc -eq 3) { Write-Host "`nNo chunk beat v7 on validation: nothing to score. v7 stays installed." -ForegroundColor Yellow; $NoResult = $true }
        elseif ($rc -ne 0) { Stop-Run "training stopped (exit $rc). Run this script again to continue." }
    }

    # 8. the 2c2 model against v7, both with all layers on
    if (-not $NoResult) {
        if (-not (Test-Path -LiteralPath (Join-Path $Out "eval_2c2\new.json")) -or $Train) {
            Write-Step "8/9 C: scoring 2c2 against v7 (about 1-2 hours)"
            & $Py training\local\eval_pc.py --run-state local_run\refine2c2\state.json --per-set 25 --minutes 240 2>&1 |
                ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "eval_2c2.txt")
            if ($LASTEXITCODE -ne 0) { Write-Host "scoring stopped (exit $LASTEXITCODE): the log is still packed" -ForegroundColor Yellow }
            $EvalDir = Join-Path $Rpa "local_run\eval"
            if (Test-Path -LiteralPath $EvalDir) { robocopy $EvalDir (Join-Path $Out "eval_2c2") *.json /NFL /NDL /NJH /NJS /NP | Out-Null }
        } else { Write-Host "2c2 scores already in $Out\eval_2c2" }
    }
    $DMan = Join-Path $Rpa "train_data\dataflow_big\manifest.json"
    if (Test-Path -LiteralPath $DMan) { Copy-Item -LiteralPath $DMan -Destination (Join-Path $Out "data_manifest.json") -Force }
} else { Write-Host "`nskipped C (-SkipTrain)" }

# 9. D: the small report to upload
Write-Step "9/9 packing the report"
$Zip = "$Out.zip"
if (Test-Path -LiteralPath $Zip) { Remove-Item -LiteralPath $Zip -Force }
Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $Zip
Write-Host "`nDONE." -ForegroundColor Green
Write-Host "Upload this small file to Claude:  $Zip"
$best = Join-Path $RunDir "best"
if (-not $SkipTrain -and -not $NoResult -and (Test-Path -LiteralPath $best)) { Write-Host "The 2c2 model (not installed) is in:  $best" }
