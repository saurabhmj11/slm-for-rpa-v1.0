# Round 2b refine of the v7 model on the laptop (RTX 4060): gentle settings, the best chunk kept, scores + a small
# report zip to upload. Nothing is installed: the assistant keeps using v7.
# Run:  powershell -ExecutionPolicy Bypass -File .\RUN_ROUND2B.ps1
# Stopped (closed window, sleep, power)? Run the same line again: training continues from the last saved chunk.
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),   # the folder that holds "rpa model"
    [switch]$SkipEval,
    [switch]$ExamplesAB,         # also score the new model with round 2's bigger examples file (about 1 more hour)
    [switch]$Restart             # throw the finished 2b run away and train a new one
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
Write-Step "1/7 checking the laptop folder"
$need = [ordered]@{
    "the v7 folder"          = $Rpa
    "Python (.venv)"         = $Py
    "the v7 model"           = (Join-Path $D8 "model_012000.pt")
    "the tokenizer"          = (Join-Path $Rpa "nanochat_base\tokenizer\tokenizer.pkl")
    "nanochat"               = (Join-Path $Rpa "nanochat\nanochat\gpt.py")
    "the rendered data"      = (Join-Path $Sft "val.jsonl")
    "the flow rules"         = (Join-Path $Rpa "platform\contracts\flow-schema\flow.v1.json")
    "the kit (next to this)" = (Join-Path $Here "rpa model\training\local\train_pc.py")
}
$missing = @($need.GetEnumerator() | Where-Object { -not (Test-Path -LiteralPath $_.Value) } |
             ForEach-Object { "  $($_.Key): $($_.Value)" })
if ($missing.Count) {
    Stop-Run ("not found:`n" + ($missing -join "`n") +
              "`nIf the v7 folder is somewhere else, run: powershell -ExecutionPolicy Bypass -File .\RUN_ROUND2B.ps1 -Kit `"<folder that holds rpa model>`"" +
              "`nTo find it:  Get-ChildItem C:\Users -Recurse -Directory -Filter 'rpa model' -ErrorAction SilentlyContinue | Select-Object FullName")
}
$gpu = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null
if (-not $gpu) { Stop-Run "no NVIDIA GPU found (nvidia-smi). Plug in the charger and check the driver." }
Write-Host "GPU: $gpu"
Write-Host "folder: $Rpa"

# 2. back up the installed v7 model once
Write-Step "2/7 backing up the v7 model"
$Backup = Join-Path (Split-Path -Parent $Kit) "d8_step12000_backup"
if (Test-Path -LiteralPath (Join-Path $Backup "model_012000.pt")) {
    Write-Host "backup already there: $Backup"
} else {
    robocopy $D8 $Backup /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Stop-Run "backup failed (robocopy $LASTEXITCODE)" }
    Write-Host "backed up to $Backup"
}

# 3. the round-2b code and the data-flow rows into the v7 folder (round 2's run in local_run\refine is not touched)
Write-Step "3/7 adding the round-2b files"
robocopy (Join-Path $Here "rpa model") $Rpa /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Stop-Run "copying the kit failed (robocopy $LASTEXITCODE)" }
Set-Location -LiteralPath $Rpa
# One change at a time: v7 is scored with the original examples file (the one it was installed with), so the 2b
# model is too. Round 2 put a bigger one (+7,110 data-flow examples) in examples.jsonl: it is kept as
# examples.dataflow.jsonl for the -ExamplesAB score, and examples.jsonl is always the original from here on (also
# after a stop in the middle of the -ExamplesAB score).
$Ex = Join-Path $Sft "examples.jsonl"
$Orig = Join-Path $Rpa "sft\examples.jsonl"                      # exactly what the installed v7 is scored with
if (-not (Test-Path -LiteralPath $Orig)) { $Orig = Join-Path $Sft ".examples_colab.orig" }
$Big = Join-Path $Sft "examples.dataflow.jsonl"
if (Test-Path -LiteralPath $Orig) {
    if (-not (Test-Path -LiteralPath $Big) -and (Get-Item -LiteralPath $Ex).Length -ne (Get-Item -LiteralPath $Orig).Length) {
        Copy-Item -LiteralPath $Ex -Destination $Big -Force
        Write-Host "kept round 2's examples file as $Big"
    }
    Copy-Item -LiteralPath $Orig -Destination $Ex -Force
    Write-Host "examples.jsonl = $Orig (as v7 uses)"
} else {
    Write-Host "no sft\examples.jsonl or .examples_colab.orig: the new model is scored with examples.jsonl as it is" -ForegroundColor Yellow
}
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"

# 4. hold out about 200 data-flow rows for validation (same split every time)
Write-Step "4/7 holding out validation rows"
& $Py training\local\prep_round2b.py train_data\sft_render
if ($LASTEXITCODE -ne 0) { Stop-Run "the data step failed (see above)" }

$TrainArgs = @("training\local\train_pc.py", "--mode", "refine", "--recipe", "2b", "--start-from", "pc",
               "--data", "train_data\sft_render")

# 5. the plan (trains nothing)
Write-Step "5/7 checking the plan"
& $Py @TrainArgs --check
if ($LASTEXITCODE -ne 0) { Stop-Run "the check did not end with READY (see the lines marked ! above)" }

# 6. train: 800 steps in 8 chunks; validation after every chunk; the best chunk is kept
$RunDir = Join-Path $Rpa "local_run\refine2b"
$State = Join-Path $RunDir "state.json"
$Out = Join-Path (Split-Path -Parent $Kit) "round2b_results"
$st = $null
if (Test-Path -LiteralPath $State) { $st = Get-Content -LiteralPath $State -Raw | ConvertFrom-Json }
$Train = $true
$NoResult = $false
if ($st -and $st.finished -and -not $Restart) {
    $Train = $false
    if ($st.no_result) {
        $NoResult = $true
        Write-Host "`nThe last 2b run gave no result (no chunk beat v7). To train a new one: add -Restart" -ForegroundColor Yellow
    } else {
        Write-Host "`nThe 2b run is already trained and scored ($($st.finished)): not training again. To train a new one: add -Restart" -ForegroundColor Yellow
    }
}
if ($Train) {
    if ($Restart) {
        $TrainArgs += "--restart"
        if (Test-Path -LiteralPath $Out) { Remove-Item -LiteralPath $Out -Recurse -Force }
    }
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    Write-Step "6/7 training (800 steps, about 45-60 minutes; keep the charger in and the lid open)"
    Write-Host "Watch: 'validation bpb after chunk N' should go DOWN from the start value (about 0.08)."
    & $Py @TrainArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "train_round2b.txt") -Append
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
        Write-Step "7/7 scoring the round-2b model against v7 (about 1 hour)"
        & $Py training\local\eval_pc.py --run-state local_run\refine2b\state.json --per-set 25 --minutes 240 2>&1 |
            ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "eval_round2b.txt")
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
        if ((Test-Path -LiteralPath $Big) -and (Test-Path -LiteralPath $Orig)) {
            Write-Step "extra: scoring again with round 2's bigger examples file (about 1 hour)"
            Copy-Item -LiteralPath $Big -Destination $Ex -Force
            try {
                & $Py training\local\eval_pc.py --run-state local_run\refine2b\state.json --per-set 25 --minutes 240 2>&1 |
                    ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "eval_round2b_big_examples.txt")
                if ($LASTEXITCODE -ne 0) { Write-Host "bigger-examples scoring stopped (exit $LASTEXITCODE)" -ForegroundColor Yellow }
                if (Test-Path -LiteralPath $EvalDir) {
                    robocopy $EvalDir (Join-Path $Out "eval_big_examples") *.json /NFL /NDL /NJH /NJS /NP | Out-Null
                }
            } finally {
                Copy-Item -LiteralPath $Orig -Destination $Ex -Force
            }
        } else {
            Write-Host "no examples.dataflow.jsonl in $Sft : skipped the bigger-examples score" -ForegroundColor Yellow
        }
    }
}

# the small report to upload (logs, scores, per-request answers; no model)
$Zip = "$Out.zip"
if (Test-Path -LiteralPath $Zip) { Remove-Item -LiteralPath $Zip -Force }
Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $Zip
Write-Host "`nDONE." -ForegroundColor Green
Write-Host "Upload this small file to Claude:  $Zip"
$best = Join-Path $RunDir "best"
if (-not $NoResult -and (Test-Path -LiteralPath $best)) { Write-Host "The round-2b model (not installed) is in:  $best" }
