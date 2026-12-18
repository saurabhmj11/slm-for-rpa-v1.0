# Round 2c on the laptop (RTX 4060): 1.5 lakh new data-flow training rows + a 150,000-row examples file, made here by
# the rule-based generator (no AI model), then a gentle 9,000-step refine of v7 with the best chunk kept, scores and a
# small report zip to upload. Nothing is installed: the assistant keeps using v7.
# Run:  powershell -ExecutionPolicy Bypass -File .\RUN_ROUND2C.ps1
# Stopped (closed window, sleep, power)? Run the same line again: every step continues where it stopped.
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),   # the folder that holds "rpa model"
    [switch]$SkipEval,
    [switch]$ExamplesAB,         # also score the new model with v7's own examples file (about 1 more hour)
    [switch]$Restart             # throw the finished 2c run away and train a new one
)
$ErrorActionPreference = "Continue"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Rpa = Join-Path $Kit "rpa model"
$Py = Join-Path $Rpa ".venv\Scripts\python.exe"
$D8 = Join-Path $Rpa "nanochat_base\chatsft_checkpoints\d8"
$Sft = Join-Path $Rpa "train_data\sft_render"

function Stop-Run([string]$msg) { Write-Host "`nSTOPPED: $msg" -ForegroundColor Red; exit 1 }
function Write-Step([string]$msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }

# 1. what must already be on the laptop (from the v7 run and round 2)
Write-Step "1/8 checking the laptop folder"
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
    "the kit (next to this)" = (Join-Path $Here "rpa model\training\local\make_big_dataflow.py")
}
$missing = @($need.GetEnumerator() | Where-Object { -not (Test-Path -LiteralPath $_.Value) } |
             ForEach-Object { "  $($_.Key): $($_.Value)" })
if ($missing.Count) {
    Stop-Run ("not found:`n" + ($missing -join "`n") +
              "`nIf the v7 folder is somewhere else, run: powershell -ExecutionPolicy Bypass -File .\RUN_ROUND2C.ps1 -Kit `"<folder that holds rpa model>`"" +
              "`nTo find it:  Get-ChildItem C:\Users -Recurse -Directory -Filter 'rpa model' -ErrorAction SilentlyContinue | Select-Object FullName")
}
$gpu = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null
if (-not $gpu) { Stop-Run "no NVIDIA GPU found (nvidia-smi). Plug in the charger and check the driver." }
Write-Host "GPU: $gpu"
Write-Host "folder: $Rpa"
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "train_pc\.py|eval_pc\.py|score_refiner\.py|make_big_dataflow\.py" }
if ($busy) { Stop-Run "training, scoring or a data step is still running in another window. Let it finish first (one job at a time)." }
$free = (Get-PSDrive -Name (Split-Path -Qualifier $Rpa).TrimEnd(":")).Free
if ($free -lt 4GB -and -not (Test-Path -LiteralPath (Join-Path $Sft "dataflow_big_train.jsonl"))) { Stop-Run ("only {0:N1} GB free on that drive: round 2c needs about 4 GB" -f ($free / 1GB)) }

# 2. back up the installed v7 model once
Write-Step "2/8 backing up the v7 model"
$Backup = Join-Path (Split-Path -Parent $Kit) "d8_step12000_backup"
if (Test-Path -LiteralPath (Join-Path $Backup "model_012000.pt")) {
    Write-Host "backup already there: $Backup"
} else {
    robocopy $D8 $Backup /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Stop-Run "backup failed (robocopy $LASTEXITCODE)" }
    Write-Host "backed up to $Backup"
}

# 3. the round-2c code into the v7 folder (the round-2 and 2b runs in local_run are not touched). It includes the flow
# refiner (training\repair.py + flow_refine.py, as in refiner_score.zip): v7 and the 2c model are both scored with it.
Write-Step "3/8 adding the round-2c files"
robocopy (Join-Path $Here "rpa model") $Rpa /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Stop-Run "copying the kit failed (robocopy $LASTEXITCODE)" }
Set-Location -LiteralPath $Rpa
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"

# 4. the data: 1.5 lakh rows + the 150,000-row examples file (about 20-60 minutes the first time; resumable)
Write-Step "4/8 making the data (about 20-60 minutes: generate, check, render; uses all CPU cores but one)"
& $Py training\local\make_big_dataflow.py --total 150000 --examples-total 150000
if ($LASTEXITCODE -ne 0) { Stop-Run "the data step stopped (see above). Run this script again to continue it." }

# The new model is scored with the 150,000-row examples file it was trained with (examples.big.jsonl). Round 2's file
# in examples.jsonl is kept as examples.dataflow.jsonl; v7 keeps its own (sft\examples.jsonl) for its score.
$Ex = Join-Path $Sft "examples.jsonl"
$BigEx = Join-Path $Sft "examples.big.jsonl"
$R2Ex = Join-Path $Sft "examples.dataflow.jsonl"
$V7Ex = Join-Path $Rpa "sft\examples.jsonl"
if (-not (Test-Path -LiteralPath $R2Ex) -and (Test-Path -LiteralPath $Ex) -and
    (Get-Item -LiteralPath $Ex).Length -ne (Get-Item -LiteralPath $BigEx).Length) {
    Copy-Item -LiteralPath $Ex -Destination $R2Ex -Force
}
Copy-Item -LiteralPath $BigEx -Destination $Ex -Force
$n = [Linq.Enumerable]::Count([IO.File]::ReadLines($Ex))
Write-Host "examples.jsonl = the new examples file ($n rows)"

$TrainArgs = @("training\local\train_pc.py", "--mode", "refine", "--recipe", "2c", "--start-from", "pc",
               "--data", "train_data\sft_render")

# 5. the plan (trains nothing)
Write-Step "5/8 checking the plan"
& $Py @TrainArgs --check
if ($LASTEXITCODE -ne 0) { Stop-Run "the check did not end with READY (see the lines marked ! above)" }

# 6. train: 9,000 steps in 18 chunks of 500; validation after every chunk; the best chunk is kept
$RunDir = Join-Path $Rpa "local_run\refine2c"
$State = Join-Path $RunDir "state.json"
$Out = Join-Path (Split-Path -Parent $Kit) "round2c_results"
$st = $null
if (Test-Path -LiteralPath $State) { $st = Get-Content -LiteralPath $State -Raw | ConvertFrom-Json }
$Train = $true
$NoResult = $false
if ($st -and $st.finished -and -not $Restart) {
    $Train = $false
    if ($st.no_result) {
        $NoResult = $true
        Write-Host "`nThe last 2c run gave no result (no chunk beat v7). To train a new one: add -Restart" -ForegroundColor Yellow
    } else {
        Write-Host "`nThe 2c run is already trained and scored ($($st.finished)): not training again. To train a new one: add -Restart" -ForegroundColor Yellow
    }
}
if ($Train) {
    if ($Restart) {
        $TrainArgs += "--restart"
        if (Test-Path -LiteralPath $Out) { Remove-Item -LiteralPath $Out -Recurse -Force }
    }
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    Write-Step "6/8 training (9,000 steps, about 7 hours; keep the charger in and the lid open; overnight is best)"
    Write-Host "Watch: 'validation bpb after chunk N' should go DOWN from the start value (about 0.08)."
    & $Py @TrainArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "train_round2c.txt") -Append
    $rc = $LASTEXITCODE
    foreach ($f in "state.json", "train.log") {
        $p = Join-Path $RunDir $f
        if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination $Out -Force }
    }
    if ($rc -eq 3) {
        Write-Host "`nNo chunk beat v7 on validation: nothing to test. v7 stays installed." -ForegroundColor Yellow
        $NoResult = $true
    } elseif ($rc -ne 0) {
        Stop-Run "training stopped (exit $rc). Run this script again to continue."
    }
}
New-Item -ItemType Directory -Force -Path $Out | Out-Null

# 7. scores (nothing is installed); the eval's per-request answers are saved next to the scores
$EvalDir = Join-Path $Rpa "local_run\eval"
$EvalOk = $false
if (-not $SkipEval -and -not $NoResult) {
    if ($Train -or -not (Test-Path -LiteralPath (Join-Path $Out "eval\new.json"))) {
        Write-Step "7/8 scoring the round-2c model against v7 (about 1 hour)"
        & $Py training\local\eval_pc.py --run-state local_run\refine2c\state.json --per-set 25 --minutes 240 2>&1 |
            ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "eval_round2c.txt")
        $erc = $LASTEXITCODE
        if (Test-Path -LiteralPath $EvalDir) {
            robocopy $EvalDir (Join-Path $Out "eval") *.json /NFL /NDL /NJH /NJS /NP | Out-Null
        }
        if ($erc -eq 0) { $EvalOk = $true }
        else { Write-Host "scoring stopped (exit $erc): the log is still packed below" -ForegroundColor Yellow }
    } else {
        Write-Host "scores already in $Out\eval"
        $EvalOk = $true
    }
    if ($ExamplesAB -and $EvalOk) {
        if (Test-Path -LiteralPath $V7Ex) {
            Write-Step "extra: scoring the round-2c model again with v7's own examples file (about 1 hour)"
            Copy-Item -LiteralPath $V7Ex -Destination $Ex -Force
            try {
                & $Py training\local\eval_pc.py --run-state local_run\refine2c\state.json --per-set 25 --minutes 240 2>&1 |
                    ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "eval_round2c_v7_examples.txt")
                if ($LASTEXITCODE -ne 0) { Write-Host "second scoring stopped (exit $LASTEXITCODE)" -ForegroundColor Yellow }
                if (Test-Path -LiteralPath $EvalDir) {
                    robocopy $EvalDir (Join-Path $Out "eval_v7_examples") *.json /NFL /NDL /NJH /NJS /NP | Out-Null
                }
            } finally {
                Copy-Item -LiteralPath $BigEx -Destination $Ex -Force
            }
        } else {
            Write-Host "no sft\examples.jsonl: skipped the second score" -ForegroundColor Yellow
        }
    }
}

# 8. the small report to upload (logs, scores, per-request answers, the data summary; no model)
Write-Step "8/8 packing the report"
$Man = Join-Path $Rpa "train_data\dataflow_big\manifest.json"
if (Test-Path -LiteralPath $Man) { Copy-Item -LiteralPath $Man -Destination (Join-Path $Out "data_manifest.json") -Force }
$Zip = "$Out.zip"
if (Test-Path -LiteralPath $Zip) { Remove-Item -LiteralPath $Zip -Force }
Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $Zip
Write-Host "`nDONE." -ForegroundColor Green
Write-Host "Upload this small file to Claude:  $Zip"
$best = Join-Path $RunDir "best"
if (-not $NoResult -and (Test-Path -LiteralPath $best)) { Write-Host "The round-2c model (not installed) is in:  $best" }
