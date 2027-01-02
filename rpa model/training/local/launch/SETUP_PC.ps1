# Set up Python for the v7 folder on a PC that does not have it yet (another PC, a PC without a GPU). Run once, then
# RUN_ROUND3.ps1. Needs Python 3.10 or newer from python.org (tick "Add python.exe to PATH" when installing).
# Run:  powershell -ExecutionPolicy Bypass -File .\SETUP_PC.ps1 [-Kit "<folder that holds rpa model>"]
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),
    [switch]$Gpu                 # install PyTorch for an NVIDIA GPU (default: found by nvidia-smi; else the CPU build)
)
$ErrorActionPreference = "Stop"
$Rpa = Join-Path $Kit "rpa model"
function Stop-Run([string]$msg) { Write-Host "`nSTOPPED: $msg" -ForegroundColor Red; exit 1 }
if (-not (Test-Path -LiteralPath $Rpa)) { Stop-Run "not found: $Rpa  (copy the v7 folder here first, or add -Kit `"<folder that holds rpa model>`")" }
$Base = $null
foreach ($c in @(@("py", "-3"), @("python"))) {
    if (Get-Command $c[0] -ErrorAction SilentlyContinue) {
        $v = & $c[0] @($c[1..9] | Where-Object { $_ }) -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($v -and [version]$v -ge [version]"3.10") { $Base = $c; break }
    }
}
if (-not $Base) { Stop-Run "Python 3.10 or newer not found. Install it from python.org (tick 'Add python.exe to PATH'), then run this again." }
$Py = Join-Path $Rpa ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Py)) {
    Write-Host "creating $Rpa\.venv ..."
    & $Base[0] @($Base[1..9] | Where-Object { $_ }) -m venv (Join-Path $Rpa ".venv")
    if (-not (Test-Path -LiteralPath $Py)) { Stop-Run "could not create the .venv" }
}
$HasGpu = $Gpu -or [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$Index = if ($HasGpu) { "https://download.pytorch.org/whl/cu121" } else { "https://download.pytorch.org/whl/cpu" }
Write-Host ("installing PyTorch for the " + $(if ($HasGpu) { "NVIDIA GPU" } else { "CPU" }) + " (a few minutes) ...")
& $Py -m pip install --upgrade pip | Out-Null
& $Py -m pip install torch --index-url $Index
if ($LASTEXITCODE -ne 0) { Stop-Run "installing PyTorch failed (see above)" }
& $Py -m pip install numpy tiktoken regex jsonschema psutil openpyxl
if ($LASTEXITCODE -ne 0) { Stop-Run "installing the packages failed (see above)" }
$PyProject = Join-Path $Rpa "nanochat\pyproject.toml"
if (Test-Path -LiteralPath $PyProject) {         # nanochat's own packages, except torch (installed above)
    $deps = & $Py -c "import tomllib,sys; d=tomllib.load(open(sys.argv[1],'rb')).get('project',{}).get('dependencies',[]); print('\n'.join(x for x in d if not x.replace(' ','').lower().startswith('torch')))" $PyProject
    foreach ($d in ($deps -split "`n" | Where-Object { $_.Trim() })) {
        & $Py -m pip install $d.Trim()
        if ($LASTEXITCODE -ne 0) { Write-Host "note: could not install $d (training may still work)" -ForegroundColor Yellow }
    }
}
& $Py -c "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.is_available())"
Write-Host "`nREADY. Now run RUN_ROUND3.ps1$(if (-not $HasGpu) { ' -CpuOnly' })" -ForegroundColor Green
