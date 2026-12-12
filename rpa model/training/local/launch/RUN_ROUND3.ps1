# Round 3 kit on the laptop (RTX 4060): long requests answered job by job. One command, one job at a time, every
# step resumable. Each part keeps its own folder: train_data\round3 (the data), local_run\refine3jobs (the training
# run), local_run\eval_split_round3 (the split test), round3_results (logs and scores to upload).
#   1. checks          the v7 folder, the GPU, nothing else running, free disk, a backup of the installed model
#   2. kit             the kit's code into the v7 folder
#   3. data            job rows (one job of a long request, with the earlier jobs' variables) and split-task rows
#                      (make_round3_data.py; skipped while a training run is in progress: its data stays as it is)
#   4. training        recipe 3jobs: 2,000 steps from the installed model, 4 chunks, gentle lr, best chunk kept
#                      (only when the run has not finished; -Restart trains a new one)
#   5. scoring         the new model against the installed one, steady, twice, BOTH job by job (OOA_SPLIT=1; only
#                      the new model can also split a request itself); installed only when it wins both runs by -Margin
#   6. split test      the model installed now: long requests whole and job by job (score_split.py)
#   7. report          round3_results.zip to upload (logs, scores, per-request answers, data report; no model)
# Run:  powershell -ExecutionPolicy Bypass -File .\RUN_ROUND3.ps1
# Stopped (closed window, sleep, power)? Run the same line again: finished steps are skipped.
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),   # the folder that holds "rpa model"
    [switch]$SkipTrain,          # only the split test and the report
    [switch]$NoInstall,          # score only: never install a model
    [switch]$Restart,            # throw a finished round-3 run away and train a new one
    [switch]$SkipSplitTest,      # do not run step 6
    [int]$SplitMinutes = 120,    # split test: at most this long per run (2 runs)
    [int]$Margin = 5,            # more right answers (of 289) needed in EVERY scoring run to install
    [int]$Workers = 2,           # CPU processes for the data step and scoring (more is faster but hotter)
    [switch]$FullSpeed,          # turn safe mode off (safe mode: GPU clock cap, cool-down pauses, temperature log)
    [switch]$CpuOnly             # a PC without an NVIDIA GPU: everything on the CPU (training takes 1-3 days, not 2 h)
)
$ErrorActionPreference = "Continue"
if (Test-Path -LiteralPath $Kit) { $Kit = (Resolve-Path -LiteralPath $Kit).ProviderPath.TrimEnd('\') }
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Rpa = Join-Path $Kit "rpa model"
$Py = Join-Path $Rpa ".venv\Scripts\python.exe"
$D8 = Join-Path $Rpa "nanochat_base\chatsft_checkpoints\d8"
$Sft = Join-Path $Rpa "train_data\sft_render"
$Out = Join-Path (Split-Path -Parent $Kit) "round3_results"
$Minutes = "600"

$script:Locked = $false
$script:TempLog = $null
function End-Safe {
    if ($script:TempLog) { Stop-Process -Id $script:TempLog.Id -Force -ErrorAction SilentlyContinue; $script:TempLog = $null }
    if ($script:Locked) { & nvidia-smi -rgc 2>&1 | Out-Null; $script:Locked = $false; Write-Host "GPU clock cap removed" }
}
function Stop-Run([string]$msg) { End-Safe; Write-Host "`nSTOPPED: $msg" -ForegroundColor Red; exit 1 }
function Cool([int]$s) { if (-not $FullSpeed -and $script:HasGpu) { Write-Host "cooling down $s s ..."; Start-Sleep -Seconds $s } }
function Write-Step([string]$msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Save-Eval([string]$name) {
    $EvalDir = Join-Path $Rpa "local_run\eval"
    if (Test-Path -LiteralPath $EvalDir) { robocopy $EvalDir (Join-Path $Out $name) *.json /NFL /NDL /NJH /NJS /NP | Out-Null }
}
function Installed-Step {
    (Get-ChildItem -LiteralPath $D8 -Filter "model_*.pt" | ForEach-Object { [int]($_.BaseName -replace "model_", "") } |
     Measure-Object -Maximum).Maximum
}

# 1. what must already be on the laptop (from the v7 run, the launch kit and the 2e2 or all-in-one kit)
Write-Step "1/7 checking the laptop folder"
$need = [ordered]@{
    "the v7 folder"              = $Rpa
    "Python (.venv)"             = $Py
    "the installed model"        = $D8
    "the tokenizer"              = (Join-Path $Rpa "nanochat_base\tokenizer\tokenizer.pkl")
    "nanochat"                   = (Join-Path $Rpa "nanochat\nanochat\gpt.py")
    "the flow rules"             = (Join-Path $Rpa "platform\contracts\flow-schema\flow.v1.json")
    "the catalog"                = (Join-Path $Sft "catalog.jsonl")
    "the examples file"          = (Join-Path $Sft "examples.jsonl")
    "the render settings"        = (Join-Path $Sft "render_report.json")
    "the 2c2 data (launch kit)"  = (Join-Path $Rpa "train_data\dataflow_big\train_records.jsonl")
    "the kit (next to this)"     = (Join-Path $Here "rpa model\training\local\make_round3_data.py")
    "the kit's jobs generator"   = (Join-Path $Here "rpa model\training\make_jobs_data.py")
    "the kit's request splitter" = (Join-Path $Here "rpa model\serving\request_split.py")
    "the kit's split test"       = (Join-Path $Here "rpa model\training\local\score_split.py")
}
$missing = @($need.GetEnumerator() | Where-Object { -not (Test-Path -LiteralPath $_.Value) } |
             ForEach-Object { "  $($_.Key): $($_.Value)" })
if ($missing.Count) {
    Stop-Run ("not found:`n" + ($missing -join "`n") +
              "`nIf the v7 folder is somewhere else, run: powershell -ExecutionPolicy Bypass -File .\RUN_ROUND3.ps1 -Kit `"<folder that holds rpa model>`"")
}
if (-not (Get-ChildItem -LiteralPath $D8 -Filter "model_*.pt" -ErrorAction SilentlyContinue)) { Stop-Run "no model_*.pt in $D8" }
$gpu = $null
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { $gpu = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null }
$script:HasGpu = [bool]$gpu
if (-not $script:HasGpu -and -not $CpuOnly) {
    Stop-Run ("no NVIDIA GPU found (nvidia-smi). On a laptop: plug in the charger and check the driver. On a PC " +
              "without a GPU: run again with -CpuOnly (training then takes about 1-3 days on the CPU).")
}
if ($script:HasGpu) { Write-Host "GPU: $gpu" }
else {
    $Cpu = [Environment]::ProcessorCount
    Write-Host "CPU only ($Cpu CPU threads): data about 1-2 h, training about 1-3 DAYS, scoring about 6-10 h." -ForegroundColor Yellow
    Write-Host "Keep the PC on and awake; a stop continues where it was (finished chunks are kept)." -ForegroundColor Yellow
}
Write-Host "folder: $Rpa"
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "train_pc\.py|eval_pc\.py|score_layers\.py|score_split\.py|make_big_dataflow\.py|make_compose_data\.py|make_round2e_data\.py|make_round3_data\.py|make_jobs_data\.py|make_rft_data\.py|oracle_check\.py|bench_int8\.py|rl_pc\.py|rl_probe\.py|action_tf_probe\.py|score_trainfit\.py|round3_gate\.py|replay_forensics\.py|make_heldout\.py|assistant.app\.py" }
if ($busy) { Stop-Run "training, scoring, a data step or the assistant is still running in another window. Close it first (one job at a time)." }
$free = (Get-PSDrive -Name (Split-Path -Qualifier $Rpa).TrimEnd(":")).Free
if (-not $SkipTrain -and $free -lt 3GB -and -not (Test-Path -LiteralPath (Join-Path $Rpa "train_data\round3\manifest.json"))) {
    Stop-Run ("only {0:N1} GB free on that drive: the round-3 data and training need about 3 GB (or add -SkipTrain)" -f ($free / 1GB))
}
New-Item -ItemType Directory -Force -Path $Out | Out-Null

# what the last crashes were, the driver, the GPU timeout setting (packed for us)
$Info = Join-Path $Out "system_info.txt"
"== $(Get-Date -Format s)" | Out-File -LiteralPath $Info -Append -Encoding utf8
if ($script:HasGpu) { & nvidia-smi --query-gpu=name,driver_version,temperature.gpu,power.limit --format=csv 2>&1 | Out-File -LiteralPath $Info -Append -Encoding utf8 }
else { "no GPU: CPU only ($([Environment]::ProcessorCount) threads)" | Out-File -LiteralPath $Info -Append -Encoding utf8 }
$tdr = (Get-ItemProperty "HKLM:\System\CurrentControlSet\Control\GraphicsDrivers" -Name TdrDelay -ErrorAction SilentlyContinue).TdrDelay
"TdrDelay: $(if ($tdr) { $tdr } else { 'not set (Windows default 2 s)' })" | Out-File -LiteralPath $Info -Append -Encoding utf8
Get-WinEvent -FilterHashtable @{LogName = 'System'; Id = 1001, 41} -MaxEvents 10 -ErrorAction SilentlyContinue |
    Format-List TimeCreated, Id, Message | Out-File -LiteralPath $Info -Append -Encoding utf8
if ($script:HasGpu -and -not $tdr) { Write-Host "note: TdrDelay is not set: long GPU work can trip the 2-second driver timeout (crash 0x116)" -ForegroundColor Yellow }

# safe mode: GPU clock cap (needs an Administrator window), a temperature log every 15 s that survives a crash,
# cool-down pauses between heavy steps and between training chunks; a logger or clock cap left by a run that was
# closed or crashed is removed first
Get-CimInstance Win32_Process -Filter "Name='nvidia-smi.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -like "*gpu_temps_*" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
         [Security.Principal.WindowsBuiltInRole]::Administrator)
if ($admin -and $script:HasGpu) { & nvidia-smi -rgc 2>&1 | Out-Null }
if (-not $script:HasGpu) {
    $env:OOA_CHUNK_PAUSE = "0"                    # no GPU to cool down; the CPU keeps a thread free for Windows
} elseif (-not $FullSpeed) {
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

try {      # Ctrl+C or an early stop still removes the clock cap and stops the temperature log (finally, at the end)
# the model installed now, kept as it is; a copy that was cut off (no backup_done.txt) is finished on the next run,
# which always happens before this kit installs anything
$Backup = Join-Path (Split-Path -Parent $Kit) "d8_backup_before_round3"
$BackupDone = Join-Path $Backup "backup_done.txt"
if (-not (Test-Path -LiteralPath $BackupDone)) {
    robocopy $D8 $Backup /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Stop-Run "backup failed (robocopy $LASTEXITCODE)" }
    $SftNow = Join-Path $Rpa "sft"           # the installed pack's catalog / examples / render settings too
    if (Test-Path -LiteralPath $SftNow) { robocopy $SftNow (Join-Path $Backup "sft") catalog.jsonl examples.jsonl render_report.json /NFL /NDL /NJH /NJS /NP | Out-Null }
    "ok" | Set-Content -LiteralPath $BackupDone
}
Write-Host "backup of the installed model: $Backup"
Write-Host "installed model now: step $(Installed-Step) (round 3 starts from the model installed when its training begins)"

# 2. the new code into the v7 folder
Write-Step "2/7 adding the kit's files"
robocopy (Join-Path $Here "rpa model") $Rpa /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Stop-Run "copying the kit failed (robocopy $LASTEXITCODE)" }
Set-Location -LiteralPath $Rpa
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:OOA_REFINE = "1"; $env:OOA_HINTS = "1"; $env:OOA_GRAPH = "1"
$env:OOA_EVAL_MODE = "auto"          # score exactly what the app does (plan + step builder on long requests)
Remove-Item Env:OOA_INT8, Env:OOA_SEED_OFFSET, Env:OOA_SPLIT -ErrorAction SilentlyContinue
$env:OOA_STEADY = "1"                # every scoring in this kit without wall-clock limits
# steady double scoring: no wall-clock limits, two runs with other seeds, a margin in both
function Eval-Args([string]$state) {
    $a = @("training\local\eval_pc.py", "--run-state", $state, "--per-set", "0", "--minutes", $Minutes,
           "--threads", "$([Math]::Max(2, $Workers))", "--steady", "--repeat", "2", "--margin", "$Margin")
    if (-not $NoInstall) { $a += "--install" }
    return ,$a
}
$Mark = if ($NoInstall) { "done_noinstall.txt" } else { "done.txt" }     # a score-only run never stands for an install

$RunDir = Join-Path $Rpa "local_run\refine3jobs"
$State = Join-Path $RunDir "state.json"
$NoResult = $false
if (-not $SkipTrain) {
    $st = $null
    if (Test-Path -LiteralPath $State) { $st = Get-Content -LiteralPath $State -Raw | ConvertFrom-Json }

    # 3. the data (folder train_data\round3). Once a training run exists its data stays as it is (a rerun after step 5
    #    must not touch what the run trained on); with no run yet, or -Restart, it is made or checked first (finished
    #    steps are skipped)
    if ($st -and -not $Restart) {
        Write-Host "3/7 data: the training run already started: its data is kept as it is"
    } else {
        Cool 60
        Write-Step "3/7 making the round-3 data: job rows and split rows (about 1-2 hours of CPU work)"
        & $Py training\local\make_round3_data.py --workers $Workers 2>&1 | ForEach-Object { "$_" } |
            Tee-Object -FilePath (Join-Path $Out "data_round3.txt") -Append
        if ($LASTEXITCODE -ne 0) { Stop-Run "the data step stopped (see above). Run this script again to continue it." }
    }
    $p = Join-Path $Rpa "train_data\round3\manifest.json"
    if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out "round3_manifest.json") -Force }

    # 4. the training (recipe 3jobs), only when this round's run has not finished
    Cool 120
    $TrainArgs = @("training\local\train_pc.py", "--mode", "refine", "--recipe", "3jobs", "--start-from", "pc",
                   "--data", "train_data\sft_render")
    if (-not $script:HasGpu) { $TrainArgs += "--allow-cpu" }      # -CpuOnly: train_pc refuses the CPU unless told
    Write-Step "4/7 checking the training plan"
    & $Py @TrainArgs --check
    if ($LASTEXITCODE -ne 0) { Stop-Run "the check did not end with READY (see the lines marked ! above)" }
    # -Restart throws away a finished run once: the run it made is noted by its start time (round3_restarted.txt; its
    # 'finished' is only set later, by step 5), so running the same line again continues instead of training another
    $RestartMark = Join-Path $Out "round3_restarted.txt"
    $Restarted = $st -and $st.finished -and $st.started -and (Test-Path -LiteralPath $RestartMark) -and
                 ((Get-Content -LiteralPath $RestartMark -Raw).Trim() -eq "$($st.started)")
    $Train3 = -not ($st -and $st.finished -and (-not $Restart -or $Restarted))
    if (-not $Train3) {
        if ($st.no_result) { $NoResult = $true }
        if ($Restart) { Write-Host "the round-3 run -Restart made already finished ($($st.finished)); to train another one delete $RestartMark" -ForegroundColor Yellow }
        else { Write-Host "the round-3 run already finished ($($st.finished)); to train a new one add -Restart" -ForegroundColor Yellow }
    } else {
        $cur = Installed-Step
        $stale = $st -and -not $st.finished -and ($null -ne $st.start_step) -and ([int]$st.start_step -ne $cur)
        if ($stale) { Write-Host "the round-3 run in progress started from step $($st.start_step); the installed model is step $cur`: starting it again from it" -ForegroundColor Yellow }
        if ($stale -or ($Restart -and $st -and $st.finished)) {
            $TrainArgs += "--restart"
            foreach ($m in "done.txt", "done_noinstall.txt") {     # the old run's scores do not stand for the new run
                Remove-Item -LiteralPath (Join-Path $Out "eval_round3\$m") -ErrorAction SilentlyContinue
            }
        }
        $TrainTime = if ($script:HasGpu) { "about 1.5-2 hours; charger in, lid open" } else { "on the CPU: about 1-3 DAYS; keep the PC on and awake" }
        Write-Step "4/7 training recipe 3jobs from step $cur (2,000 steps in 4 chunks, $TrainTime)"
        Write-Host "Watch: 'validation bpb after chunk N' should go DOWN from the start value."
        & $Py @TrainArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "train_round3.txt") -Append
        $rc = $LASTEXITCODE
        foreach ($f in "state.json", "train.log") {
            $p = Join-Path $RunDir $f
            if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out "round3_$f") -Force }
        }
        if ($rc -eq 3) { Write-Host "`nNo chunk beat the start model on validation: nothing to score." -ForegroundColor Yellow; $NoResult = $true }
        elseif ($rc -ne 0) { Stop-Run "training stopped (exit $rc). Run this script again to continue." }
        if ($Restart -and (Test-Path -LiteralPath $State)) {
            $began = (Get-Content -LiteralPath $State -Raw | ConvertFrom-Json).started
            if ($began) { "$began" | Set-Content -LiteralPath $RestartMark }
        }
    }

    # 5. the new model against the installed one, steady, twice, both answering long requests job by job
    if (-not $NoResult) {
        if (-not (Test-Path -LiteralPath (Join-Path $Out "eval_round3\$Mark")) -or $Train3) {
            Cool 120
            Write-Step "5/7 scoring the new model against the installed model, job by job, steady, 2 runs of 289 requests (about 3-5 hours)"
            $env:OOA_SPLIT = "1"         # both models: long requests job by job; only the new one may split by itself
            $EvalArgs = Eval-Args "local_run\refine3jobs\state.json"
            & $Py @EvalArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "eval_round3.txt")
            $rc = $LASTEXITCODE
            Remove-Item Env:OOA_SPLIT -ErrorAction SilentlyContinue
            Save-Eval "eval_round3"
            if ($rc -eq 0) { New-Item -ItemType Directory -Force -Path (Join-Path $Out "eval_round3") | Out-Null
                             "ok" | Set-Content -LiteralPath (Join-Path $Out "eval_round3\$Mark") }
            else { Write-Host "scoring stopped (exit $rc): run this script again to redo it; the log is still packed" -ForegroundColor Yellow }
        } else { Write-Host "5/7 scores already in $Out\eval_round3" }
    }
} else { Write-Host "`nskipped the data, training and scoring (-SkipTrain)" }

# 6. the split test on the model installed NOW (its own folder; answers of another installed model are thrown away)
if (-not $SkipSplitTest) {
    $SplitDir = Join-Path $Rpa "local_run\eval_split_round3"
    $SplitStamp = Join-Path $SplitDir "installed_step.txt"
    $cur = Installed-Step
    if ((Test-Path -LiteralPath $SplitStamp) -and ((Get-Content -LiteralPath $SplitStamp -Raw).Trim() -ne "$cur")) {
        Write-Host "the split test answers belong to another installed model: starting the test again" -ForegroundColor Yellow
        Remove-Item -LiteralPath $SplitDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    New-Item -ItemType Directory -Force -Path $SplitDir | Out-Null
    "$cur" | Set-Content -LiteralPath $SplitStamp
    Cool 60
    Write-Step "6/7 the split test on the installed model (step $cur): long requests whole, then job by job (up to $SplitMinutes min each)"
    Remove-Item Env:OOA_EVAL_MODE, Env:OOA_SPLIT -ErrorAction SilentlyContinue     # as RUN_SPLIT: score_split sets OOA_SPLIT per run
    & $Py training\local\score_split.py --minutes $SplitMinutes --threads "$([Math]::Max(2, $Workers))" --out $SplitDir 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "split_test.txt") -Append
    if ($LASTEXITCODE -ne 0) { Write-Host "the split test stopped (exit $LASTEXITCODE): run this script again to continue it" -ForegroundColor Yellow }
    robocopy $SplitDir (Join-Path $Out "split_test") *.json *.txt /NFL /NDL /NJH /NJS /NP | Out-Null
} else { Write-Host "`nskipped the split test (-SkipSplitTest)" }

# 7. the small report to upload
End-Safe
Write-Step "7/7 packing the report"
$Hist = Join-Path $Rpa "nanochat_base\topup_history.jsonl"
if (Test-Path -LiteralPath $Hist) { Copy-Item -LiteralPath $Hist -Destination (Join-Path $Out "install_history.jsonl") -Force }
$W = Join-Path $Rpa "train_data\round3"
foreach ($f in "manifest.json", "records_opts.json", "render_stamp.json", "jobs_data.log") {
    $p = Join-Path $W $f
    if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out "round3_$f") -Force }
}
$p = Join-Path $Rpa "sft\render_report.json"          # the installed pack's settings (split on or off)
if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out "installed_render_report.json") -Force }
$Zip = "$Out.zip"
if (Test-Path -LiteralPath $Zip) { Remove-Item -LiteralPath $Zip -Force }
try { Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $Zip -ErrorAction Stop }
catch { Write-Host "packing failed: $($_.Exception.Message). Zip the folder $Out by hand (right-click > Send to > Compressed folder)." -ForegroundColor Yellow }
Write-Host "`nDONE." -ForegroundColor Green
Write-Host "Upload this small file to Claude:  $Zip"
Write-Host "Restart the assistant (start_assistant.bat) so it uses the installed model."
} finally { End-Safe }
