# Round 2e kit on the laptop (RTX 4060): one command, one job at a time, every step resumable.
#   B. 2d against the installed model with the 9 Dec pipeline fixes, STEADY scoring (no wall-clock limits), twice with
#      other seeds; installed only when it wins both runs by -Margin or more
#   C. round 2e data: a probe of new composed processes the installed model answers, the data engine's targets,
#      processes composed toward them, missing-step drills; then a 3,000-step refine (recipe 2e, best chunk kept)
#   D. 2e against the installed model, the same steady double scoring; installed only by the same rule
#   E. a small results zip to upload (logs, scores, per-request answers, data reports; no model)
# Run:  powershell -ExecutionPolicy Bypass -File .\RUN_ROUND2E.ps1
# Stopped (closed window, sleep, power)? Run the same line again: finished steps are skipped.
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),   # the folder that holds "rpa model"
    [switch]$SkipRescore,        # skip B (do not re-score 2d)
    [switch]$SkipTrain,          # only B and E
    [switch]$NoInstall,          # score only: never install a model
    [switch]$Restart,            # throw a finished 2e run away and train a new one
    [int]$Margin = 5,            # more right answers (of 289) needed in EVERY scoring run to install
    [int]$Workers = 2,           # CPU processes for the data step and scoring (more is faster but hotter)
    [switch]$FullSpeed           # turn safe mode off (safe mode: GPU clock cap, cool-down pauses, temperature log)
)
$ErrorActionPreference = "Continue"
if (Test-Path -LiteralPath $Kit) { $Kit = (Resolve-Path -LiteralPath $Kit).ProviderPath.TrimEnd('\') }
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Rpa = Join-Path $Kit "rpa model"
$Py = Join-Path $Rpa ".venv\Scripts\python.exe"
$D8 = Join-Path $Rpa "nanochat_base\chatsft_checkpoints\d8"
$Sft = Join-Path $Rpa "train_data\sft_render"
$Out = Join-Path (Split-Path -Parent $Kit) "round2e_results"
$Minutes = "600"

$script:Locked = $false
$script:TempLog = $null
function End-Safe {
    if ($script:TempLog) { Stop-Process -Id $script:TempLog.Id -Force -ErrorAction SilentlyContinue; $script:TempLog = $null }
    if ($script:Locked) { & nvidia-smi -rgc 2>&1 | Out-Null; $script:Locked = $false; Write-Host "GPU clock cap removed" }
}
function Stop-Run([string]$msg) { End-Safe; Write-Host "`nSTOPPED: $msg" -ForegroundColor Red; exit 1 }
function Cool([int]$s) { if (-not $FullSpeed) { Write-Host "cooling down $s s ..."; Start-Sleep -Seconds $s } }
function Write-Step([string]$msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Save-Eval([string]$name) {
    $EvalDir = Join-Path $Rpa "local_run\eval"
    if (Test-Path -LiteralPath $EvalDir) { robocopy $EvalDir (Join-Path $Out $name) *.json /NFL /NDL /NJH /NJS /NP | Out-Null }
}

# 1. what must already be on the laptop (from the v7 run, the launch kit and the 2d kit)
Write-Step "1/7 checking the laptop folder"
$need = [ordered]@{
    "the v7 folder"              = $Rpa
    "Python (.venv)"             = $Py
    "the installed model"        = $D8
    "the tokenizer"              = (Join-Path $Rpa "nanochat_base\tokenizer\tokenizer.pkl")
    "nanochat"                   = (Join-Path $Rpa "nanochat\nanochat\gpt.py")
    "the flow rules"             = (Join-Path $Rpa "platform\contracts\flow-schema\flow.v1.json")
    "the catalog"                = (Join-Path $Sft "catalog.jsonl")
    "the render settings"        = (Join-Path $Sft "render_report.json")
    "the 2c2 data (launch kit)"  = (Join-Path $Rpa "train_data\dataflow_big\train_records.jsonl")
    "the 2d data (2d kit)"       = (Join-Path $Rpa "train_data\compose\records.jsonl")
    "the 2d examples file"       = (Join-Path $Sft "examples.compose.jsonl")
    "the kit (next to this)"     = (Join-Path $Here "rpa model\training\local\make_round2e_data.py")
}
$missing = @($need.GetEnumerator() | Where-Object { -not (Test-Path -LiteralPath $_.Value) } |
             ForEach-Object { "  $($_.Key): $($_.Value)" })
if ($missing.Count) {
    Stop-Run ("not found:`n" + ($missing -join "`n") +
              "`nIf the v7 folder is somewhere else, run: powershell -ExecutionPolicy Bypass -File .\RUN_ROUND2E.ps1 -Kit `"<folder that holds rpa model>`"" +
              "`nThe 2d items come from the 2d kit (round2d_kit.zip): run that one first.")
}
if (-not (Get-ChildItem -LiteralPath $D8 -Filter "model_*.pt" -ErrorAction SilentlyContinue)) { Stop-Run "no model_*.pt in $D8" }
$gpu = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null
if (-not $gpu) { Stop-Run "no NVIDIA GPU found (nvidia-smi). Plug in the charger and check the driver." }
Write-Host "GPU: $gpu"
Write-Host "folder: $Rpa"
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "train_pc\.py|eval_pc\.py|score_layers\.py|make_big_dataflow\.py|make_compose_data\.py|make_round2e_data\.py|bench_int8\.py|assistant.app\.py" }
if ($busy) { Stop-Run "training, scoring, a data step or the assistant is still running in another window. Close it first (one job at a time)." }
$free = (Get-PSDrive -Name (Split-Path -Qualifier $Rpa).TrimEnd(":")).Free
if (-not $SkipTrain -and $free -lt 3GB -and -not (Test-Path -LiteralPath (Join-Path $Rpa "train_data\round2e\manifest.json"))) {
    Stop-Run ("only {0:N1} GB free on that drive: the 2e data needs about 3 GB (or add -SkipTrain)" -f ($free / 1GB))
}
New-Item -ItemType Directory -Force -Path $Out | Out-Null

# what the last crashes were, the driver, the GPU timeout setting (packed for us)
$Info = Join-Path $Out "system_info.txt"
"== $(Get-Date -Format s)" | Out-File -LiteralPath $Info -Append -Encoding utf8
& nvidia-smi --query-gpu=name,driver_version,temperature.gpu,power.limit --format=csv 2>&1 | Out-File -LiteralPath $Info -Append -Encoding utf8
Get-CimInstance Win32_PnPSignedDriver -ErrorAction SilentlyContinue | Where-Object { $_.DeviceName -like "*NVIDIA*" } |
    Select-Object DeviceName, DriverVersion, DriverDate | Format-List | Out-File -LiteralPath $Info -Append -Encoding utf8
$tdr = (Get-ItemProperty "HKLM:\System\CurrentControlSet\Control\GraphicsDrivers" -Name TdrDelay -ErrorAction SilentlyContinue).TdrDelay
"TdrDelay: $(if ($tdr) { $tdr } else { 'not set (Windows default 2 s)' })" | Out-File -LiteralPath $Info -Append -Encoding utf8
Get-WinEvent -FilterHashtable @{LogName = 'System'; Id = 1001, 41} -MaxEvents 10 -ErrorAction SilentlyContinue |
    Format-List TimeCreated, Id, Message | Out-File -LiteralPath $Info -Append -Encoding utf8
if (-not $tdr) { Write-Host "note: TdrDelay is not set: long GPU work can trip the 2-second driver timeout (crash 0x116)" -ForegroundColor Yellow }

# safe mode: GPU clock cap (needs an Administrator window), a temperature log every 15 s that survives a crash,
# cool-down pauses between heavy steps and between training chunks
# a logger or clock cap left by a run that was closed or crashed: removed first
Get-CimInstance Win32_Process -Filter "Name='nvidia-smi.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -like "*gpu_temps_*" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
         [Security.Principal.WindowsBuiltInRole]::Administrator)
if ($admin) { & nvidia-smi -rgc 2>&1 | Out-Null }
if (-not $FullSpeed) {
    if ($admin) {
        $r = & nvidia-smi -lgc 300,1500 2>&1
        if ($LASTEXITCODE -eq 0) { $script:Locked = $true; Write-Host "safe mode: GPU clock capped at 1500 MHz" }
        else { Write-Host "safe mode: this GPU does not allow a clock cap ($r)" -ForegroundColor Yellow }
    } else {
        Write-Host "safe mode: open PowerShell as Administrator to also cap the GPU clock (more stable)" -ForegroundColor Yellow
    }
    $TLog = Join-Path $Out ("gpu_temps_{0}.csv" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
    $script:TempLog = Start-Process -FilePath "nvidia-smi" -WindowStyle Hidden -PassThru -ArgumentList @(
        "--query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,memory.used,utilization.gpu",
        "--format=csv", "-l", "15", "-f", "`"$TLog`"")
    $env:OOA_CHUNK_PAUSE = "120"
    Write-Host "safe mode: temperature log $TLog; 2-minute cool-downs (turn off with -FullSpeed)"
} else { $env:OOA_CHUNK_PAUSE = "0" }
$Backup = Join-Path (Split-Path -Parent $Kit) "d8_backup_before_2e"       # the model installed now (2c2), kept as it is
if (-not (Test-Path -LiteralPath $Backup)) {
    robocopy $D8 $Backup /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Stop-Run "backup failed (robocopy $LASTEXITCODE)" }
}
Write-Host "backup of the installed model: $Backup"

try {      # Ctrl+C or an early stop still removes the clock cap and stops the temperature log (finally, at the end)
# 2. the new code into the v7 folder
Write-Step "2/7 adding the kit's files"
robocopy (Join-Path $Here "rpa model") $Rpa /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Stop-Run "copying the kit failed (robocopy $LASTEXITCODE)" }
Set-Location -LiteralPath $Rpa
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:OOA_REFINE = "1"; $env:OOA_HINTS = "1"; $env:OOA_GRAPH = "1"
$env:OOA_EVAL_MODE = "auto"          # score exactly what the app does (plan + step builder on long requests)
Remove-Item Env:OOA_INT8 -ErrorAction SilentlyContinue
Remove-Item Env:OOA_SEED_OFFSET -ErrorAction SilentlyContinue
$env:OOA_STEADY = "1"                # every scoring in this kit (also the 2e probe) without wall-clock limits
# steady double scoring: no wall-clock limits, two runs with other seeds, a margin in both
function Eval-Args([string]$state) {
    $a = @("training\local\eval_pc.py", "--run-state", $state, "--per-set", "0", "--minutes", $Minutes,
           "--threads", "$([Math]::Max(2, $Workers))", "--steady", "--repeat", "2", "--margin", "$Margin")
    if (-not $NoInstall) { $a += "--install" }
    return ,$a
}
$Mark = if ($NoInstall) { "done_noinstall.txt" } else { "done.txt" }     # a score-only run never stands for an install

# 3. B: 2d with the pipeline fixes, steady, twice
$State2d = Join-Path $Rpa "local_run\refine2d\state.json"
$DoneB = Join-Path $Out "eval_2d_steady\$Mark"
if ($SkipRescore) { Write-Host "3/7 B: skipped (-SkipRescore)" }
elseif (-not (Test-Path -LiteralPath $State2d)) { Write-Host "3/7 B: no 2d run on this laptop: skipped" -ForegroundColor Yellow }
elseif (Test-Path -LiteralPath $DoneB) { Write-Host "3/7 B: already scored ($DoneB)" }
else {
    $s2d = Get-Content -LiteralPath $State2d -Raw | ConvertFrom-Json
    if (-not $s2d.result) { Write-Host "3/7 B: the 2d run has no model: skipped" -ForegroundColor Yellow }
    else {
        Cool 60
        Write-Step "3/7 B: 2d against the installed model, steady scoring, 2 runs of 289 requests (about 3-5 hours)"
        Copy-Item -LiteralPath (Join-Path $Sft "examples.compose.jsonl") -Destination (Join-Path $Sft "examples.jsonl") -Force
        $EvalArgs = Eval-Args "local_run\refine2d\state.json"
        & $Py @EvalArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "eval_2d_steady.txt")
        $rc = $LASTEXITCODE
        Save-Eval "eval_2d_steady"
        if ($rc -eq 0) { New-Item -ItemType Directory -Force -Path (Split-Path -Parent $DoneB) | Out-Null; "ok" | Set-Content -LiteralPath $DoneB }
        elseif (-not $SkipTrain -and -not $NoInstall) {
            Stop-Run "scoring 2d stopped (exit $rc): 2e must start from the model this step leaves installed. Run this script again."
        } else { Write-Host "scoring stopped (exit $rc): run this script again to redo it" -ForegroundColor Yellow }
    }
}

$RunDir = Join-Path $Rpa "local_run\refine2e"
$NoResult = $false
if (-not $SkipTrain) {
    # 4. C: the 2e data (the probe is answered by the model installed NOW, after B)
    Cool 60
    Write-Step "4/7 C: making the 2e data (probe answers up to 2 hours, then about 1-2 hours of CPU work)"
    & $Py training\local\make_round2e_data.py --workers $Workers --threads "$([Math]::Max(2, $Workers))" 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "data_2e.txt") -Append
    if ($LASTEXITCODE -ne 0) { Stop-Run "the data step stopped (see above). Run this script again to continue it." }
    $Tests = @("eval\plain_requests_3.jsonl", "eval\compose_requests.jsonl", "eval\beginner_requests.jsonl")
    $Train = @(Get-ChildItem -LiteralPath $Sft -Filter "*_train.jsonl" | ForEach-Object { $_.FullName })
    & $Py training\diversity_check.py --train @Train --test @Tests --catalog (Join-Path $Sft "catalog.jsonl") `
        --json (Join-Path $Out "diversity_2e.json") 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "diversity_2e.txt")
    # the 2e model trains and is scored with the examples file the data step made
    Copy-Item -LiteralPath (Join-Path $Sft "examples.2e.jsonl") -Destination (Join-Path $Sft "examples.jsonl") -Force

    Cool 120
    $TrainArgs = @("training\local\train_pc.py", "--mode", "refine", "--recipe", "2e", "--start-from", "pc",
                   "--data", "train_data\sft_render")
    Write-Step "5/7 C: checking the training plan"
    & $Py @TrainArgs --check
    if ($LASTEXITCODE -ne 0) { Stop-Run "the check did not end with READY (see the lines marked ! above)" }
    $State = Join-Path $RunDir "state.json"
    $st = $null
    if (Test-Path -LiteralPath $State) { $st = Get-Content -LiteralPath $State -Raw | ConvertFrom-Json }
    $Train2e = -not ($st -and $st.finished -and -not $Restart)
    if (-not $Train2e) {
        if ($st.no_result) { $NoResult = $true }
        Write-Host "the 2e run already finished ($($st.finished)); to train a new one add -Restart" -ForegroundColor Yellow
    } else {
        $cur = (Get-ChildItem -LiteralPath $D8 -Filter "model_*.pt" | ForEach-Object { [int]($_.BaseName -replace "model_", "") } |
                Measure-Object -Maximum).Maximum
        $stale = $st -and -not $st.finished -and ($null -ne $st.start_step) -and ([int]$st.start_step -ne $cur)
        if ($stale) { Write-Host "the 2e run in progress started from step $($st.start_step); the installed model is step $cur`: starting 2e again from it" -ForegroundColor Yellow }
        if ($stale -or ($Restart -and $st -and $st.finished)) { $TrainArgs += "--restart" }
        Write-Step "5/7 C: training 2e (3,000 steps, about 2-2.5 hours; charger in, lid open)"
        Write-Host "Watch: 'validation bpb after chunk N' should go DOWN from the start value."
        & $Py @TrainArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "train_2e.txt") -Append
        $rc = $LASTEXITCODE
        foreach ($f in "state.json", "train.log") {
            $p = Join-Path $RunDir $f
            if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out "2e_$f") -Force }
        }
        if ($rc -eq 3) { Write-Host "`nNo chunk beat the start model on validation: nothing to score." -ForegroundColor Yellow; $NoResult = $true }
        elseif ($rc -ne 0) { Stop-Run "training stopped (exit $rc). Run this script again to continue." }
    }

    # 6. D: 2e against the installed model, steady, twice
    if (-not $NoResult) {
        if (-not (Test-Path -LiteralPath (Join-Path $Out "eval_2e\$Mark")) -or $Train2e) {
            Cool 120
            Write-Step "6/7 D: scoring 2e against the installed model, steady, 2 runs of 289 requests (about 3-5 hours)"
            $EvalArgs = Eval-Args "local_run\refine2e\state.json"
            & $Py @EvalArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "eval_2e.txt")
            $rc = $LASTEXITCODE
            Save-Eval "eval_2e"
            if ($rc -eq 0) { New-Item -ItemType Directory -Force -Path (Join-Path $Out "eval_2e") | Out-Null
                             "ok" | Set-Content -LiteralPath (Join-Path $Out "eval_2e\$Mark") }
            else { Write-Host "scoring stopped (exit $rc): the log is still packed" -ForegroundColor Yellow }
        } else { Write-Host "2e scores already in $Out\eval_2e" }
    }
    $W = Join-Path $Rpa "train_data\round2e"
    foreach ($f in "manifest.json", "targets.json", "probe_scores.json", "probe_scores.rows.json", "probe.log", "fix.log") {
        $p = Join-Path $W $f
        if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out "round2e_$f") -Force }
    }
} else { Write-Host "`nskipped C and D (-SkipTrain)" }

# 7. E: the small report to upload
End-Safe
Write-Step "7/7 packing the report"
$Hist = Join-Path $Rpa "nanochat_base\topup_history.jsonl"
if (Test-Path -LiteralPath $Hist) { Copy-Item -LiteralPath $Hist -Destination (Join-Path $Out "install_history.jsonl") -Force }
$Zip = "$Out.zip"
if (Test-Path -LiteralPath $Zip) { Remove-Item -LiteralPath $Zip -Force }
try { Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $Zip -ErrorAction Stop }
catch { Write-Host "packing failed: $($_.Exception.Message). Zip the folder $Out by hand (right-click > Send to > Compressed folder)." -ForegroundColor Yellow }
Write-Host "`nDONE." -ForegroundColor Green
Write-Host "Upload this small file to Claude:  $Zip"
Write-Host "Restart the assistant (start_assistant.bat) so it uses the installed model."
} finally { End-Safe }
