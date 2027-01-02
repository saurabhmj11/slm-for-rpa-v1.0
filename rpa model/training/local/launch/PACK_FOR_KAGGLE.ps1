# Pack what round 3 needs from the v7 folder for Kaggle (free GPU notebooks): makes kaggle_upload.zip (or a folder)
# beside the v7 folder, to upload as a private Kaggle dataset. The work is done by
# "rpa model\training\local\pack_for_kaggle.py" of this kit; this script only finds Python and calls it.
# Steps after it: READ_ME_KAGGLE.txt.
# Run:  powershell -ExecutionPolicy Bypass -File .\PACK_FOR_KAGGLE.ps1 [-Kit "<folder that holds rpa model>"] [-Folder]
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),   # the folder that holds "rpa model"
    [string]$Out = "",           # default: kaggle_upload.zip (or the folder kaggle_upload) beside the v7 folder
    [switch]$Folder,             # a folder instead of one zip file
    [switch]$NoWheels,           # do not download the Linux wheels (no internet on this PC)
    [switch]$FullSft,            # also pack synth_train.jsonl (only a redo of stage 3a reads it)
    [switch]$DryRun              # only show what would go in and how big it is
)
$ErrorActionPreference = "Continue"
function Stop-Run([string]$msg) { Write-Host "`nSTOPPED: $msg" -ForegroundColor Red; exit 1 }
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Rpa = Join-Path $Kit "rpa model"
$Packer = Join-Path $Here "rpa model\training\local\pack_for_kaggle.py"
if (-not (Test-Path -LiteralPath $Rpa)) {
    Stop-Run "not found: $Rpa`nIf the v7 folder is somewhere else, run: powershell -ExecutionPolicy Bypass -File .\PACK_FOR_KAGGLE.ps1 -Kit `"<folder that holds rpa model>`""
}
if (-not (Test-Path -LiteralPath $Packer)) { Stop-Run "not found: $Packer (unzip the whole round3_kit.zip and run this from its folder)" }
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "train_pc\.py|eval_pc\.py|round3_suite\.py|make_round3_data\.py|make_rft_data\.py|dpo_pc\.py|score_split\.py" }
if ($busy) { Stop-Run "RUN_ROUND3 (training, scoring or a data step) is still running: let it stop first, so the packed state is whole." }

# Python: the v7 folder's own, else the one on PATH (only the standard library is needed; pip for the wheels)
$Py = $null
$Venv = Join-Path $Rpa ".venv\Scripts\python.exe"
if (Test-Path -LiteralPath $Venv) { $Py = @($Venv) }
else {
    foreach ($c in @(@("py", "-3"), @("python"))) {
        if (Get-Command $c[0] -ErrorAction SilentlyContinue) {
            $v = & $c[0] @($c[1..9] | Where-Object { $_ }) -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
            if ($v -and [version]$v -ge [version]"3.8") { $Py = @($c | Where-Object { $_ }); break }
        }
    }
}
if (-not $Py) { Stop-Run "Python not found (neither $Venv nor py / python on PATH)" }

$a = @($Packer, "--kit", $Kit, "--code", (Join-Path $Here "rpa model"))
if ($Out) { $a += @("--out", $Out) }
if (-not $Folder) { $a += "--zip" }
if ($NoWheels) { $a += "--no-wheels" }
if ($FullSft) { $a += "--full-sft" }
if ($DryRun) { $a += "--dry-run" }
$env:PYTHONUTF8 = "1"
& $Py[0] @($Py[1..9] | Where-Object { $_ }) @a
if ($LASTEXITCODE -ne 0) { Stop-Run "packing stopped (see above)" }
if (-not $DryRun) {
    Write-Host "`nThe notebook to import on Kaggle: $(Join-Path $Here 'round3_kaggle.ipynb')" -ForegroundColor Green
    Write-Host "Follow READ_ME_KAGGLE.txt from step 3." -ForegroundColor Green
}
