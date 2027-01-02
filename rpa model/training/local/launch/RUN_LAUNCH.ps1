# Round 2d kit on the laptop (RTX 4060): one command, one job at a time, every step resumable.
#   A. integration check: the assistant endpoint the platform calls (start, ready, token guard, 3 real requests, stop)
#   B. 2c2 against v7 on the FULL benchmark (289 requests: sets 1-3, all 80 beginner requests, 150 composed long
#      processes) in the app's own mode (auto: plan + step builder), all layers on; the better one is INSTALLED
#   C. round 2d: composed long processes (two or three checked processes joined into one; no AI model), a gentle
#      4,000-step refine of the installed model (best chunk kept on held-out composed processes)
#   D. 2d against the installed model on the same 289 requests; installed only if better
#   E. a small results zip to upload (logs, scores, per-request answers; no model)
# Run:  powershell -ExecutionPolicy Bypass -File .\RUN_LAUNCH.ps1
# Stopped (closed window, sleep, power)? Run the same line again: finished steps are skipped.
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),   # the folder that holds "rpa model"
    [switch]$SkipTrain,          # only A, B and E
    [switch]$NoInstall,          # score only: never install a model
    [switch]$Restart,            # throw a finished 2d run away and train a new one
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
$Out = Join-Path (Split-Path -Parent $Kit) "round2d_results"
$Minutes = "360"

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

# 1. what must already be on the laptop (from the v7 run and the launch kit's 2c2 run)
Write-Step "1/8 checking the laptop folder"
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
    "the 2c2 examples file"      = (Join-Path $Sft "examples.big.jsonl")
    "the 2c2 run (launch kit)"   = (Join-Path $Rpa "local_run\refine2c2\state.json")
    "the kit (next to this)"     = (Join-Path $Here "rpa model\training\local\make_compose_data.py")
    "the composed test requests" = (Join-Path $Here "rpa model\eval\compose_requests.jsonl")
}
$missing = @($need.GetEnumerator() | Where-Object { -not (Test-Path -LiteralPath $_.Value) } |
             ForEach-Object { "  $($_.Key): $($_.Value)" })
if ($missing.Count) {
    Stop-Run ("not found:`n" + ($missing -join "`n") +
              "`nIf the v7 folder is somewhere else, run: powershell -ExecutionPolicy Bypass -File .\RUN_LAUNCH.ps1 -Kit `"<folder that holds rpa model>`"" +
              "`nThe 2c2 items come from the launch kit (launch_kit.zip): run that one first.")
}
if (-not (Get-ChildItem -LiteralPath $D8 -Filter "model_*.pt" -ErrorAction SilentlyContinue)) { Stop-Run "no model_*.pt in $D8" }
$gpu = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null
if (-not $gpu) { Stop-Run "no NVIDIA GPU found (nvidia-smi). Plug in the charger and check the driver." }
Write-Host "GPU: $gpu"
Write-Host "folder: $Rpa"
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "train_pc\.py|eval_pc\.py|score_layers\.py|make_big_dataflow\.py|make_compose_data\.py|assistant.app\.py" }
if ($busy) { Stop-Run "training, scoring, a data step or the assistant is still running in another window. Close it first (one job at a time)." }
$free = (Get-PSDrive -Name (Split-Path -Qualifier $Rpa).TrimEnd(":")).Free
if (-not $SkipTrain -and $free -lt 3GB -and -not (Test-Path -LiteralPath (Join-Path $Rpa "train_data\compose\manifest.json"))) {
    Stop-Run ("only {0:N1} GB free on that drive: the 2d data needs about 3 GB (or add -SkipTrain)" -f ($free / 1GB))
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
$Backup = Join-Path (Split-Path -Parent $Kit) "d8_step12000_backup"
if (-not (Test-Path -LiteralPath (Join-Path $Backup "model_012000.pt"))) {
    $Backup = Join-Path (Split-Path -Parent $Kit) "d8_backup_before_2d"
    if (-not (Test-Path -LiteralPath $Backup)) {
        robocopy $D8 $Backup /E /NFL /NDL /NJH /NJS /NP | Out-Null
        if ($LASTEXITCODE -ge 8) { Stop-Run "backup failed (robocopy $LASTEXITCODE)" }
    }
}
Write-Host "v7 backup: $Backup"

try {      # Ctrl+C or an early stop still removes the clock cap and stops the temperature log (finally, at the end)
# 2. the new code into the v7 folder
Write-Step "2/8 adding the kit's files"
robocopy (Join-Path $Here "rpa model") $Rpa /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Stop-Run "copying the kit failed (robocopy $LASTEXITCODE)" }
Set-Location -LiteralPath $Rpa
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:OOA_REFINE = "1"; $env:OOA_HINTS = "1"; $env:OOA_GRAPH = "1"
$env:OOA_EVAL_MODE = "auto"          # score exactly what the app does (plan + step builder on long requests)
# every flag goes in one argument list (as for training): Windows PowerShell 5.1 mangles a flag splatted on its own
function Eval-Args([string]$state) {
    $a = @("training\local\eval_pc.py", "--run-state", $state, "--per-set", "0", "--minutes", $Minutes,
           "--threads", "$([Math]::Max(2, $Workers))")
    if (-not $NoInstall) { $a += "--install" }
    return ,$a
}

# 3. A: the endpoint the platform calls (about 2-5 minutes)
Write-Step "3/8 A: integration check of the assistant endpoint"
& $Py training\local\integration_check.py --out (Join-Path $Out "integration_check.json") 2>&1 |
    ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "integration_check.txt")
if ($LASTEXITCODE -ne 0) { Write-Host "integration check FAILED: the log is packed for us; the rest still runs" -ForegroundColor Yellow }

# 4. B: 2c2 against v7 on the full benchmark; the better one is installed
$Mark = if ($NoInstall) { "done_noinstall.txt" } else { "done.txt" }     # a score-only run never stands for an install
$Done2c2 = Join-Path $Out "eval_2c2_full\$Mark"
$s2 = Get-Content -LiteralPath (Join-Path $Rpa "local_run\refine2c2\state.json") -Raw | ConvertFrom-Json
if (-not $s2.no_result -and -not $s2.result) {
    Stop-Run "the launch kit's 2c2 run is not finished (no model yet): run the launch kit (launch_kit.zip) again to finish it first"
}
if ($s2.no_result) {
    Write-Host "4/8 B: the launch kit's 2c2 run has no model (no chunk beat v7): nothing to score; v7 stays" -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Done2c2) | Out-Null
    "no 2c2 model" | Set-Content -LiteralPath $Done2c2
}
Cool 60
if (-not (Test-Path -LiteralPath $Done2c2)) {
    Write-Step "4/8 B: 2c2 against the installed model on all 289 test requests, auto mode (about 1-3 hours)"
    Copy-Item -LiteralPath (Join-Path $Sft "examples.big.jsonl") -Destination (Join-Path $Sft "examples.jsonl") -Force
    $EvalArgs = Eval-Args "local_run\refine2c2\state.json"
    & $Py @EvalArgs 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "eval_2c2_full.txt")
    $rc = $LASTEXITCODE
    Save-Eval "eval_2c2_full"
    if ($rc -eq 0) { New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Done2c2) | Out-Null; "ok" | Set-Content -LiteralPath $Done2c2 }
    elseif (-not $SkipTrain -and -not $NoInstall) {
        Stop-Run "scoring 2c2 stopped (exit $rc): 2d must start from the model this step installs. Run this script again."
    } else { Write-Host "scoring stopped (exit $rc): run this script again to redo it" -ForegroundColor Yellow }
} else { Write-Host "4/8 B: already scored ($Done2c2)" }

$RunDir = Join-Path $Rpa "local_run\refine2d"
$NoResult = $false
if (-not $SkipTrain) {
    # 5. C: the composed data (from the 2c2 records; validation and test family pairs are never trained on)
    Write-Step "5/8 C: making the 2d data (60,000 composed processes; about 30-90 minutes with $Workers CPU processes)"
    & $Py training\local\make_compose_data.py --workers $Workers 2>&1 | ForEach-Object { "$_" } |
        Tee-Object -FilePath (Join-Path $Out "data_2d.txt") -Append
    if ($LASTEXITCODE -ne 0) { Stop-Run "the data step stopped (see above). Run this script again to continue it." }
    # the 2d model trains and is scored with 2c2's examples + 20,000 composed requests
    Copy-Item -LiteralPath (Join-Path $Sft "examples.compose.jsonl") -Destination (Join-Path $Sft "examples.jsonl") -Force

    Cool 120
    $TrainArgs = @("training\local\train_pc.py", "--mode", "refine", "--recipe", "2d", "--start-from", "pc",
                   "--data", "train_data\sft_render")
    Write-Step "6/8 C: checking the training plan"
    & $Py @TrainArgs --check
    if ($LASTEXITCODE -ne 0) { Stop-Run "the check did not end with READY (see the lines marked ! above)" }

    $State = Join-Path $RunDir "state.json"
    $st = $null
    if (Test-Path -LiteralPath $State) { $st = Get-Content -LiteralPath $State -Raw | ConvertFrom-Json }
    $Train = -not ($st -and $st.finished -and -not $Restart)
    if (-not $Train) {
        if ($st.no_result) { $NoResult = $true }
        Write-Host "the 2d run already finished ($($st.finished)); to train a new one add -Restart" -ForegroundColor Yellow
    } else {
        # a run in progress that started from another model than the one installed now (B installed 2c2 after it
        # began) starts over from the installed one; -Restart only throws away a FINISHED run, so a rerun resumes
        $cur = (Get-ChildItem -LiteralPath $D8 -Filter "model_*.pt" | ForEach-Object { [int]($_.BaseName -replace "model_", "") } |
                Measure-Object -Maximum).Maximum
        $stale = $st -and -not $st.finished -and ($null -ne $st.start_step) -and ([int]$st.start_step -ne $cur)
        if ($stale) { Write-Host "the 2d run in progress started from step $($st.start_step); the installed model is step $cur`: starting 2d again from it" -ForegroundColor Yellow }
        if ($stale -or ($Restart -and $st -and $st.finished)) { $TrainArgs += "--restart" }
        Write-Step "6/8 C: training 2d (4,000 steps, about 3 hours; charger in, lid open)"
        Write-Host "Watch: 'validation bpb after chunk N' should go DOWN from the start value."
        & $Py @TrainArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "train_2d.txt") -Append
        $rc = $LASTEXITCODE
        foreach ($f in "state.json", "train.log") {
            $p = Join-Path $RunDir $f
            if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out "2d_$f") -Force }
        }
        if ($rc -eq 3) { Write-Host "`nNo chunk beat the start model on validation: nothing to score." -ForegroundColor Yellow; $NoResult = $true }
        elseif ($rc -ne 0) { Stop-Run "training stopped (exit $rc). Run this script again to continue." }
    }

    # 7. D: 2d against the installed model
    if (-not $NoResult) {
        if (-not (Test-Path -LiteralPath (Join-Path $Out "eval_2d\$Mark")) -or $Train) {
            Cool 120
            Write-Step "7/8 D: scoring 2d against the installed model on all 289 test requests (about 1-3 hours)"
            $EvalArgs = Eval-Args "local_run\refine2d\state.json"
            & $Py @EvalArgs 2>&1 |
                ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "eval_2d.txt")
            $rc = $LASTEXITCODE
            Save-Eval "eval_2d"
            if ($rc -eq 0) { New-Item -ItemType Directory -Force -Path (Join-Path $Out "eval_2d") | Out-Null
                             "ok" | Set-Content -LiteralPath (Join-Path $Out "eval_2d\$Mark") }
            else { Write-Host "scoring stopped (exit $rc): the log is still packed" -ForegroundColor Yellow }
        } else { Write-Host "2d scores already in $Out\eval_2d" }
    }
    $CMan = Join-Path $Rpa "train_data\compose\manifest.json"
    if (Test-Path -LiteralPath $CMan) { Copy-Item -LiteralPath $CMan -Destination (Join-Path $Out "compose_manifest.json") -Force }
} else { Write-Host "`nskipped C and D (-SkipTrain)" }

# 8. E: the small report to upload
End-Safe
Write-Step "8/8 packing the report"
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
