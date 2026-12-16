# Round 3 kit on the PC (RTX 4060 8 GB): long requests answered job by job, then the round-4 plan built into round 3
# (notes/ROUND_4_PLAN.md). One command, one job at a time, every stage stamped and resumable. Stages:
#   3a     the 3jobs control as before: checks, kit, data (make_round3_data.py), recipe 3jobs training, double
#          scoring against the installed model (installed only when it wins both runs), the split test, and the
#          oracle-split diagnostic (score_split.py --oracle: how much is the splitter's fault)
#   audit  reward_audit.py part (a): the gold must beat every single code corruption (blocking: no GPU work after
#          it when it fails)
#   probes (notes/RECURSIVE_PLAN.md step 1; a side branch after audit, never blocking: probe and the later stages do
#          not wait for it) on the model installed now: G0 logit lens (loop_probe.py), the composed set with every job
#          forced to ultra (-SkipUltra leaves it out), the retry offline probe (selfcheck_offline.py); reports in
#          round3_results\probes
#   probe  which model 3b starts from (round3_gate start: 3jobs when it held up, else the model before round 3), the
#          4jobs data, 20% of it once with and once without plan-lite (recipe 4jobsprobe); the gate keeps or kills G1
#          and picks plan-lite or not
#   3b     recipe 4jobs (about 2 epochs; G1 killed: without the wired job rows, G2-G4 kept) from the start model, the
#          eval suite (a passing model scored again with other seeds, the gate read on the mean), the 3b gate (go /
#          kill / one more epoch) and the step-path gate
#   3c     (3b go) k=8 samples on 6k job and state prompts, reward_audit part (b) on them (blocking for 3d), strict
#          keep, own-fix rows from the failures, retrain, eval suite, 3c gate
#   3c2    the loop (RECURSIVE_PLAN idea 1): 0-GPU gates on 3c-1's own samples (rft_loop.py stats, round3_gate loop),
#          a 500-prompt probe (k = 8, scored only, disjoint from the scoring sets), then at most -RftIters more 3c
#          rounds (default 1; a second only when the first gained 3 probe points), each retrained from 3b on every
#          round's kept rows and judged by round3_gate 3c-iter; the best round gets the whole suite and the 3c gate
#   3d     (only when loops or overrun persist after the best 3c round and audit (b) passed) DPO (dpo_pc.py) on that
#          round's pairs, eval suite, 3d gate
#   selfcheck  the serving self-check's install gate (RECURSIVE_PLAN idea 2) on the checkpoint final installs: the
#          frozen pair table (build_selfcheck_pairs.py, training-family data only), the self-check off and on, 2 seeds
#          (round3_suite.py selfcheck), round3_gate selfcheck (-SkipSelfCheck leaves it out: it stays off)
#   final  the best checkpoint that passed its gate installed with "split": true ("step" only when the step gate
#          passed), the self-check turned on only when its gate passed on that checkpoint (selfcheck-install writes
#          settings.selfcheck), round3_results.zip packed. A killed stage is never installed.
# Every eval runs on the checkpoint its stage made (round3_suite.py packs), never on what happens to be installed.
# A PC where an earlier kit already ran 3a (its 3jobs run finished and scored: local_run\refine3jobs\state.json
# "finished", round3_results\eval_round3\done.txt, the split test's summary.json) has 3a recognised as done: nothing
# is trained or scored again; only the oracle-split diagnostic runs (once), then audit.
# Run:  powershell -ExecutionPolicy Bypass -File .\RUN_ROUND3.ps1
# Stopped (closed window, sleep, power)? Run the same line again: finished stages and steps are skipped.
param(
    [string]$Kit = (Join-Path $env:USERPROFILE "Documents\v7_kit\v7_laptop_kit"),   # the folder that holds "rpa model"
    [switch]$SkipTrain,          # 3a: only the split test and the report (no later stage)
    [switch]$NoInstall,          # score only: never install a model
    [switch]$Restart,            # throw a finished 3a run away and train a new one (later stages follow it)
    [string]$Redo = "",          # redo this stage and the ones after it (once): 3a, audit, probes, probe, 3b, 3c, 3c2, 3d, selfcheck, final
    [string]$Until = "",         # stop after this stage (same names)
    [switch]$SkipSplitTest,      # 3a: do not run the split test
    [int]$SplitMinutes = 120,    # split test and oracle diagnostic: at most this long per run
    [int]$Margin = 5,            # 3a: more right answers (of 289) needed in EVERY scoring run to install
    [int]$Workers = 2,           # CPU processes for the data steps and scoring (more is faster but hotter)
    [int]$SuiteMinutes = 600,    # eval suite: at most this long per set (a set cut by it is run again)
    [int]$RftPrompts = 6000,     # 3c: job and state prompts sampled (k = 8 answers each)
    [int]$RftMinutes = 180,      # 3c: sampling stops after this long (what is done is used)
    [int]$RftIters = 1,          # 3c2: more 3c rounds at most, each only when its gate passes (0: none, at most 2)
    [switch]$SkipUltra,          # probes: leave out the composed set with every job forced to ultra (hours of scoring)
    [switch]$SkipSelfCheck,      # no self-check install gate (the self-check stays off)
    [switch]$ForceSelfCheck,     # run the self-check install gate even when the probes stage's retry probe said kill
    [switch]$FullSpeed,          # turn safe mode off (safe mode: GPU clock cap, cool-down pauses, temperature log)
    [switch]$CpuOnly,            # a PC without an NVIDIA GPU: everything on the CPU (training takes 1-3 days, not 2 h)
    [int]$Gpus = 1               # 2+: the scoring runs one process per GPU (training stays on one GPU: Windows has no NCCL)
)
$ErrorActionPreference = "Continue"
$Stages = @("3a", "audit", "probes", "probe", "3b", "3c", "3c2", "3d", "selfcheck", "final")
$StampAfter = @{ "probe" = "audit" }     # the probes are a side branch: probe's stamp names audit's, as before
foreach ($s in @($Redo, $Until)) {
    if ($s -and $Stages -notcontains $s) { Write-Host "unknown stage '$s': one of $($Stages -join ', ')" -ForegroundColor Red; exit 1 }
}
if (Test-Path -LiteralPath $Kit) { $Kit = (Resolve-Path -LiteralPath $Kit).ProviderPath.TrimEnd('\') }
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Rpa = Join-Path $Kit "rpa model"
$Py = Join-Path $Rpa ".venv\Scripts\python.exe"
$D8 = Join-Path $Rpa "nanochat_base\chatsft_checkpoints\d8"
$Sft = Join-Path $Rpa "train_data\sft_render"
$Out = Join-Path (Split-Path -Parent $Kit) "round3_results"
$R3 = Join-Path $Rpa "local_run\round3"                   # the stages' own folders (stamps, packs, scores, gates)
$EvalDir = Join-Path $Rpa "train_data\round3\4jobs\records\eval"
$Tok = Join-Path $Rpa "nanochat_base\tokenizer"
$Mine = @((Join-Path $Here "my_requests.jsonl"), (Join-Path (Split-Path -Parent $Kit) "my_requests.jsonl")) |
        Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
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
    $EvalDir0 = Join-Path $Rpa "local_run\eval"
    if (Test-Path -LiteralPath $EvalDir0) { robocopy $EvalDir0 (Join-Path $Out $name) *.json /NFL /NDL /NJH /NJS /NP | Out-Null }
}
function Installed-Step {
    (Get-ChildItem -LiteralPath $D8 -Filter "model_*.pt" | ForEach-Object { [int]($_.BaseName -replace "model_", "") } |
     Measure-Object -Maximum).Maximum
}

# ---- stage stamps: local_run\round3\<stage>\stage_done.json {id, after}. A stage is done only when its stamp names
# the stamp of the stage before it, so redoing a stage redoes the ones after it; a stage that stopped or failed
# writes no stamp, so nothing partial is ever taken as done.
function Read-Json([string]$p) {
    if (-not (Test-Path -LiteralPath $p)) { return $null }
    try { return (Get-Content -LiteralPath $p -Raw | ConvertFrom-Json) } catch { return $null }
}
function Write-Json([string]$p, $obj) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $p) | Out-Null
    [IO.File]::WriteAllText($p, ($obj | ConvertTo-Json -Depth 8))          # UTF-8 without a BOM (Python reads it)
}
function Stage-Dir([string]$s) { Join-Path $R3 $s }
function Stamp-File([string]$s) { Join-Path (Stage-Dir $s) "stage_done.json" }
function Prev-Id([string]$s) {
    $i = [array]::IndexOf($Stages, $s)
    if ($i -le 0) { return "start" }
    $before = if ($StampAfter.ContainsKey($s)) { $StampAfter[$s] } else { $Stages[$i - 1] }
    $p = Read-Json (Stamp-File $before)
    if ($p) { return "$($p.id)" } else { return "" }
}
function Stage-Done([string]$s) {
    $st = Read-Json (Stamp-File $s)
    $prev = Prev-Id $s
    if ($st -and $prev -and "$($st.after)" -eq $prev) { return $st }
    return $null
}
function Enter-Stage([string]$s) {
    # a stage's folder belongs to the stamp before it: anything left from another one (an earlier redo) goes
    $d = Stage-Dir $s
    $e = Read-Json (Join-Path $d "entered.json")
    $prev = Prev-Id $s
    if (-not $e -or "$($e.after)" -ne $prev) {
        if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force -ErrorAction SilentlyContinue }
        Write-Json (Join-Path $d "entered.json") @{ after = $prev; time = (Get-Date -Format s) }
    }
}
function Mark-Done([string]$s, [hashtable]$info) {
    $h = @{ id = [guid]::NewGuid().ToString(); after = (Prev-Id $s); stage = $s; time = (Get-Date -Format s) }
    foreach ($k in $info.Keys) { $h[$k] = $info[$k] }
    Write-Json (Stamp-File $s) $h
    $rm = Join-Path $Out "redo_$s.txt"
    if ((Test-Path -LiteralPath $rm) -and ((Get-Content -LiteralPath $rm -Raw).Trim() -eq "pending")) { "$($h.id)" | Set-Content -LiteralPath $rm }
    Write-Host "stage $s done: $(if ($info.lever) { $info.lever } else { 'ok' })" -ForegroundColor Green
    return (Read-Json (Stamp-File $s))
}
function Stage-Wanted([string]$s) {   # -Until: the stages after it wait for another run
    if (-not $Until) { return $true }
    return ([array]::IndexOf($Stages, $s) -le [array]::IndexOf($Stages, $Until))
}
function Run-Py([string]$log, [string[]]$a) {
    # $script:Out: a caller's own $out (Gate, Loop-Stats) must never stand for the results folder
    & $Py @a 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $script:Out $log) -Append | Out-Host
    return $LASTEXITCODE
}
function Pack-Id([string]$pack) {
    # which model a pack holds now: pack.json's model file id and the time it was made (a model made again at the
    # same place, e.g. a DPO run trained again, is another pack)
    $i = Read-Json (Join-Path $pack "pack.json")
    if ($i) { return "$($i.model_id)|$($i.time)" }
    return ""
}
function Suite([string]$s, [string]$pack, [string]$dir, [string[]]$only, [int]$seed = 0) {
    # the eval suite of one pack (round3_suite.py score); numbers.json is written only when every set finished and
    # is used again only while numbers_pack.json says it belongs to the pack as it is now (and the same sets)
    $nums = Join-Path $dir "numbers.json"
    $tie = Join-Path $dir "numbers_pack.json"
    $id = Pack-Id $pack
    $sets = ($only -join ",") + $(if ($seed) { "|seed $seed" } else { "" })
    $t = Read-Json $tie
    if ((Test-Path -LiteralPath $nums) -and $t -and $id -and "$($t.id)" -eq $id -and "$($t.sets)" -eq $sets) { return $nums }
    if (Test-Path -LiteralPath $nums) { Write-Host "the $s scores belong to another model: scoring again" -ForegroundColor Yellow }
    Cool 60
    $a = @("training\local\round3_suite.py", "score", "--pack", $pack, "--out", $dir, "--minutes", "$SuiteMinutes",
           "--threads", "$([Math]::Max(2, $Workers))")
    if (Test-Path -LiteralPath $EvalDir) { $a += @("--eval-dir", $EvalDir) }
    if ($Mine) { $a += @("--my-requests", $Mine) }
    if ($only) { $a += @("--only") + $only }
    if ($seed) { $a += @("--seed-offset", "$seed") }
    $rc = Run-Py "suite_$s.txt" $a
    if ($rc -eq 4) { Stop-Run "the $s scoring did not finish (time limit). Run this script again to continue it." }
    if ($rc -ne 0 -or -not (Test-Path -LiteralPath $nums)) { Stop-Run "the $s scoring stopped (exit $rc). Run this script again to continue it." }
    Write-Json $tie @{ id = $id; pack = $pack; sets = $sets; time = (Get-Date -Format s) }
    return $nums
}
function Seed2([string]$s, [string]$pack, [string]$dir) {
    # plan D "re-run any promising checkpoint with 2 seeds": a pack that passed its gate is scored again, steady, with
    # other sampling seeds (the sampled sets; the greedy held-out rows would give the same answers), and its gate is
    # read again on the mean of both runs (round3_gate --runs) -> the second run's numbers.json
    Write-Step "$s`: the model passed its gate; scoring it again with other seeds (the gate is read on the mean of both runs)"
    return (Suite "$s`_seed2" $pack $dir @("289", "step", "oracle", "wired_composed") 100000)
}
function Make-Pack([string]$model, [string]$pack, [string]$sftFrom, [string]$tok) {
    $a = @("training\local\round3_suite.py", "pack", "--model", $model, "--out", $pack, "--data", $Sft)
    if ($sftFrom) { $a += @("--sft-from", $sftFrom) }
    if ($tok) { $a += @("--tokenizer", $tok) }
    & $Py @a | Out-Host                    # (inside a function: its output must not become the return value)
    if ($LASTEXITCODE -ne 0) { Stop-Run "could not make the pack $pack (see above)" }
}
function Train-Stage([string]$s, [string]$name, [string]$recipe, [string]$startRoot, [string[]]$extra) {
    # train_pc.py recipe from a pack root; the result becomes the pack <stage>\<name>\pack before the run folder can
    # be reused. trained.json marks it (or no_result: no chunk beat the start). -> trained.json content
    $d = Join-Path (Stage-Dir $s) $name
    $done = Read-Json (Join-Path $d "trained.json")
    if ($done) { return $done }
    New-Item -ItemType Directory -Force -Path $d | Out-Null
    $runDir = Join-Path $Rpa "local_run\refine$recipe"
    $a = @("training\local\train_pc.py", "--mode", "refine", "--recipe", $recipe, "--start", $startRoot, "--data",
           "train_data\sft_render") + $extra
    if (-not $script:HasGpu) { $a += "--allow-cpu" }      # -CpuOnly: train_pc refuses the CPU unless told
    & $Py @a --check | Out-Host
    if ($LASTEXITCODE -ne 0) { Stop-Run "the $s check did not end with READY (see the lines marked ! above)" }
    # --restart until train_pc has begun this run: started.json keeps the start time of the run that was in the run
    # folder before (two trainings share one folder: probe plain / lite, 3b train / extra); while the folder's
    # state.json still has that time (cut during the cool-down or before train_pc threw the old run away), the old
    # run must never be continued as this one
    $started = Join-Path $d "started.json"
    $runSt = Read-Json (Join-Path $runDir "state.json")
    $runBegan = if ($runSt -and $runSt.started) { "$($runSt.started)" } else { "" }
    $s0 = Read-Json $started
    if (-not $s0) { Write-Json $started @{ time = (Get-Date -Format s); old_run = $runBegan }; $s0 = Read-Json $started }
    if (-not $runSt -or $runBegan -eq "$($s0.old_run)") { $a += "--restart" }
    Cool 120
    $rc = Run-Py "train_$s`_$name.txt" $a
    foreach ($f in "state.json", "train.log") {
        $p = Join-Path $runDir $f
        if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out "$s`_$name`_$f") -Force }
    }
    if ($rc -eq 3) {
        Write-Host "No chunk beat the start model on validation: $s $name has no result." -ForegroundColor Yellow
        Write-Json (Join-Path $d "trained.json") @{ no_result = $true }
        return (Read-Json (Join-Path $d "trained.json"))
    }
    if ($rc -ne 0) { Stop-Run "$s training stopped (exit $rc). Run this script again to continue." }
    $st = Read-Json (Join-Path $runDir "state.json")
    if (-not $st -or -not $st.result) { Stop-Run "$s training ended without a result in $runDir\state.json" }
    Make-Pack "$($st.result)" (Join-Path $d "pack") "" ""
    Write-Json (Join-Path $d "trained.json") @{ no_result = $false; pack = (Join-Path $d "pack"); model = "$($st.result)" }
    return (Read-Json (Join-Path $d "trained.json"))
}
function Gate([string]$stage, [string]$out, [string[]]$a, [switch]$Soft) {
    # round3_gate.py stage; a gate that cannot be read stops the run (-Soft: returned as it is, lever "incomplete")
    $all = @("training\local\round3_gate.py", "stage", $stage, "--out", $out) + $a
    $rc = Run-Py "gates.txt" $all
    $g = Read-Json $out
    if (-not $Soft -and (-not $g -or $g.lever -eq "incomplete")) { Stop-Run "the $stage gate could not be read (numbers missing, see above)" }
    if (-not $g) { $g = @{ lever = "incomplete" } }
    return $g
}
function Pack-Results {
    End-Safe
    Write-Step "packing the report"
    $Hist = Join-Path $Rpa "nanochat_base\topup_history.jsonl"
    if (Test-Path -LiteralPath $Hist) { Copy-Item -LiteralPath $Hist -Destination (Join-Path $Out "install_history.jsonl") -Force }
    $W = Join-Path $Rpa "train_data\round3"
    foreach ($f in "manifest.json", "records_opts.json", "render_stamp.json", "jobs_data.log", "4jobs\manifest.json") {
        $p = Join-Path $W $f
        if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out ("round3_" + ($f -replace "\\", "_"))) -Force }
    }
    $p = Join-Path $Rpa "train_data\rft\report.json"
    if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out "rft_report.json") -Force }
    $p = Join-Path $Rpa "sft\render_report.json"          # the installed pack's settings (split / step on or off)
    if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $Out "installed_render_report.json") -Force }
    if (Test-Path -LiteralPath $R3) {                      # stamps, gates, numbers, per-request scores; no model
        robocopy $R3 (Join-Path $Out "stages") *.json *.jsonl *.txt /S /XD nanochat_base sft out resume /XF answers.jsonl *.rows.json /NFL /NDL /NJH /NJS /NP | Out-Null
    }
    $Zip = "$Out.zip"
    if (Test-Path -LiteralPath $Zip) { Remove-Item -LiteralPath $Zip -Force }
    try { Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $Zip -ErrorAction Stop }
    catch { Write-Host "packing failed: $($_.Exception.Message). Zip the folder $Out by hand (right-click > Send to > Compressed folder)." -ForegroundColor Yellow }
    Write-Host "Send this small file back:  $Zip"
}
function Stop-Pack([string]$msg) { Pack-Results; Stop-Run $msg }
function To-Hash($o) { $h = @{}; if ($o) { foreach ($q in $o.PSObject.Properties) { $h[$q.Name] = $q.Value } }; return $h }
function Best-Pick([string]$out) {
    # round3_suite.py best over the stages that passed their gate (3b, 3c, 3c2, 3d) -> best.json, or $null
    $ga = @()
    foreach ($s in "3b", "3c", "3c2", "3d") {
        $x = Stage-Done $s
        if ($x -and $x.pack -and $x.gate) { $ga += "$s=$($x.gate)=$($x.pack)" }
    }
    if (-not $ga.Count) { return $null }
    & $Py training\local\round3_suite.py best --gate @ga --out $out | Out-Host
    return (Read-Json $out)
}
function Rft-Sample([string]$dir, [string]$work, [string[]]$a, [string]$title, [string]$titleB) {
    # make_rft_data on one model (an extra 3c round), then reward audit (b) on its answers -> sampled.json {rc, audit_b}
    $sampled = Read-Json (Join-Path $dir "sampled.json")
    if ($sampled) { return $sampled }
    Write-Step $title
    $began = Get-Date
    Cool 60
    $rc = Run-Py "loop_3c2.txt" $a
    $rep = Join-Path $work "report.json"
    $fresh = (Test-Path -LiteralPath $rep) -and ((Get-Item -LiteralPath $rep).LastWriteTime -gt $began)
    if ($rc -ne 0 -and -not $fresh) { Stop-Run "the sampling step stopped (exit $rc). Run this script again to continue it." }
    Write-Step $titleB
    $ans = Join-Path $dir "answers.jsonl"
    & $Py training\local\round3_suite.py answers --samples (Join-Path $work "samples.jsonl") --out $ans | Out-Host
    $rcB = Run-Py "reward_audit.txt" @("training\local\reward_audit.py", "--answers", $ans, "--catalog",
                                       (Join-Path $Sft "catalog.jsonl"), "--out", (Join-Path $dir "reward_audit_b.json"))
    Write-Json (Join-Path $dir "sampled.json") @{ rc = $rc; audit_b = ($rcB -eq 0) }
    return (Read-Json (Join-Path $dir "sampled.json"))
}
function Loop-Stats([string]$work, [string]$out) {
    # rft_loop.py stats: pass@1 / pass@k per bucket, hard kept rows, confusion hits, distinct kept sequences
    if (-not (Test-Path -LiteralPath $out)) {
        $rc = Run-Py "loop_3c2.txt" @("training\local\rft_loop.py", "stats", "--work", $work, "--out", $out)
        if ($rc -ne 0 -or -not (Test-Path -LiteralPath $out)) { Stop-Run "rft_loop.py stats of $work stopped (exit $rc). Run this script again to continue it." }
    }
    return $out
}
function Loop-Probe([string]$name, [string]$pack, [string]$dir) {
    # the loop's probe: the pack samples the fixed probe set (k = 8, scored only, never kept) -> its report.json
    $rep = Join-Path $dir "report.json"
    $done = Read-Json (Join-Path $dir "probe_done.json")
    if ($done -and (Test-Path -LiteralPath $rep) -and "$($done.pack)" -eq (Pack-Id $pack)) { return $rep }
    Write-Step "3c2: the $name model samples the 500 probe prompts (8 answers each; scored, never kept)"
    Cool 60
    $rc = Run-Py "loop_3c2.txt" @("training\local\round3_suite.py", "run", "--pack", $pack, "--",
                                  "training\local\make_rft_data.py", "--prompts", (Join-Path (Stage-Dir "3c2") "probe_records.jsonl"),
                                  "--n", "500", "--k", "8", "--rule", "strict", "--minutes", "300", "--work", $dir, "--probe")
    # only a whole probe counts (every prompt answered: the go / stop numbers compare the same 500 prompts)
    $r = Read-Json $rep
    if ($rc -eq 4 -or ($rc -eq 0 -and $r -and $r.complete -eq $false)) { Stop-Run "the $name probe did not answer all 500 prompts in 300 min. Run this script again to continue it (its answers so far are kept)." }
    if ($rc -ne 0 -or -not (Test-Path -LiteralPath $rep)) { Stop-Run "the $name probe sampling stopped (exit $rc). Run this script again to continue it." }
    Write-Json (Join-Path $dir "probe_done.json") @{ pack = (Pack-Id $pack); time = (Get-Date -Format s) }
    return $rep
}

# 1. what must already be on the PC (from the v7 run, the launch kit and the 2e2 or all-in-one kit)
Write-Step "3a 1/7 checking the PC folder"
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
    "the kit's eval suite"       = (Join-Path $Here "rpa model\training\local\round3_suite.py")
    "the kit's gates"            = (Join-Path $Here "rpa model\training\local\round3_gate.py")
    "the kit's reward audit"     = (Join-Path $Here "rpa model\training\local\reward_audit.py")
    "the kit's reward"           = (Join-Path $Here "rpa model\training\reward_v4.py")
    "the kit's wired jobs"       = (Join-Path $Here "rpa model\training\wire_flows.py")
    "the kit's state rows"       = (Join-Path $Here "rpa model\training\make_state_rows.py")
    "the kit's DPO"              = (Join-Path $Here "rpa model\training\local\dpo_pc.py")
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
Write-Host "your own requests (my_requests.jsonl, scored only, never trained on): $(if ($Mine) { $Mine } else { 'none' })"
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "train_pc\.py|eval_pc\.py|score_layers\.py|score_split\.py|make_big_dataflow\.py|make_compose_data\.py|make_round2e_data\.py|make_round3_data\.py|make_jobs_data\.py|make_rft_data\.py|make_state_rows\.py|make_own_fix\.py|wire_flows\.py|request_grammar\.py|render_dataflow\.py|reward_audit\.py|round3_suite\.py|dpo_pc\.py|oracle_check\.py|bench_int8\.py|rl_pc\.py|rl_probe\.py|action_tf_probe\.py|score_trainfit\.py|round3_gate\.py|replay_forensics\.py|make_heldout\.py|assistant.app\.py" }
if ($busy) { Stop-Run "training, scoring, a data step or the assistant is still running in another window. Close it first (one job at a time)." }
$free = (Get-PSDrive -Name (Split-Path -Qualifier $Rpa).TrimEnd(":")).Free
if (-not $SkipTrain -and $free -lt 8GB -and -not (Test-Path -LiteralPath (Join-Path $R3 "probe"))) {
    Stop-Run ("only {0:N1} GB free on that drive: the round-3 data, training runs and checkpoints need about 8 GB (or add -SkipTrain)" -f ($free / 1GB))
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
# which always happens before this kit installs anything. It is also the "model before round 3" (2e2) of the start gate.
$Backup = Join-Path (Split-Path -Parent $Kit) "d8_backup_before_round3"
$BackupDone = Join-Path $Backup "backup_done.txt"
$St0 = Read-Json (Join-Path $Rpa "local_run\refine3jobs\state.json")
# 3a already installed its 3jobs model (an earlier kit): the installed model is round 3's own, never "the model before
# round 3"; that one is in nanochat_base\old_model_<time> (the install moved it there), which the probe finds
$After3a = $St0 -and $St0.installed -and ($null -ne $St0.start_step) -and ("$(Installed-Step)" -ne "$($St0.start_step)")
# 3a's own 3jobs model is the one installed now (its run finished, was scored and installed: install_step = the
# installed step). Its scores (eval_round3) are then the only scores of the model before round 3: never redone, as
# scoring again would compare the 3jobs model with itself; and -Restart would train from the 3jobs model
$Own3a = [bool]($St0 -and $St0.finished -and $St0.installed -and ($null -ne $St0.install_step) -and
                ("$(Installed-Step)" -eq "$($St0.install_step)"))
if (-not (Test-Path -LiteralPath $BackupDone) -and $After3a) {
    Write-Host "the installed model (step $(Installed-Step)) is 3a's 3jobs model: no backup of it as the model before round 3 (that one, step $($St0.start_step), is kept in nanochat_base\old_model_<time>)" -ForegroundColor Yellow
} elseif (-not (Test-Path -LiteralPath $BackupDone)) {
    robocopy $D8 $Backup /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Stop-Run "backup failed (robocopy $LASTEXITCODE)" }
    $SftNow = Join-Path $Rpa "sft"           # the installed pack's catalog / examples / render settings too
    if (Test-Path -LiteralPath $SftNow) { robocopy $SftNow (Join-Path $Backup "sft") catalog.jsonl examples.jsonl render_report.json /NFL /NDL /NJH /NJS /NP | Out-Null }
    "ok" | Set-Content -LiteralPath $BackupDone
}
Write-Host "backup of the installed model: $Backup"
Write-Host "installed model now: step $(Installed-Step) (3a starts from the model installed when its training begins)"

# 2. the new code into the v7 folder
Write-Step "3a 2/7 adding the kit's files"
robocopy (Join-Path $Here "rpa model") $Rpa /E /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Stop-Run "copying the kit failed (robocopy $LASTEXITCODE)" }
Set-Location -LiteralPath $Rpa
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:OOA_REFINE = "1"; $env:OOA_HINTS = "1"; $env:OOA_GRAPH = "1"
$env:OOA_EVAL_MODE = "auto"          # score exactly what the app does (plan + step builder on long requests)
Remove-Item Env:OOA_INT8, Env:OOA_SEED_OFFSET, Env:OOA_SPLIT, Env:OOA_STEP -ErrorAction SilentlyContinue
$env:OOA_STEADY = "1"                # every scoring in this kit without wall-clock limits
# -Gpus N: OOA_GPUS for the steps (eval_pc / round3_suite / score_split split the scoring over the GPUs); 1: as before
if ($Gpus -gt 1 -and $script:HasGpu) { $env:OOA_GPUS = "$Gpus" } else { Remove-Item Env:OOA_GPUS -ErrorAction SilentlyContinue }
# steady double scoring: no wall-clock limits, two runs with other seeds, a margin in both
function Eval-Args([string]$state) {
    $a = @("training\local\eval_pc.py", "--run-state", $state, "--per-set", "0", "--minutes", $Minutes,
           "--threads", "$([Math]::Max(2, $Workers))", "--steady", "--repeat", "2", "--margin", "$Margin")
    if (-not $NoInstall) { $a += "--install" }
    return ,$a
}
$Mark = if ($NoInstall) { "done_noinstall.txt" } else { "done.txt" }     # a score-only run never stands for an install

# a run whose 3d (or final) was stamped by the kit before 3c2 (or selfcheck) existed: the new stage is stamped skipped
# in between and the later stamp re-chained to it, so the finished DPO / final is not done again (round3_run.py too)
foreach ($t in @(@("3c2", "3c", "3d"), @("selfcheck", "3d", "final"))) {
    $nw, $bf, $lt = $t[0], $t[1], $t[2]
    $b = Read-Json (Stamp-File $bf); $n = Read-Json (Stamp-File $nw); $l = Read-Json (Stamp-File $lt)
    if ($b -and $l -and -not $n -and "$($b.id)" -and "$($l.after)" -eq "$($b.id)") {
        $h = @{ id = [guid]::NewGuid().ToString(); after = "$($b.id)"; stage = $nw; time = (Get-Date -Format s); lever = "skipped"; why = "$lt was done by the kit before this stage existed" }
        if ($nw -eq "3c2") { $h.best_it = 1 }
        Write-Json (Stamp-File $nw) $h
        $l.after = $h.id
        Write-Json (Stamp-File $lt) $l
        Write-Host "stage $nw`: stamped skipped ($($h.why))" -ForegroundColor Yellow
    }
}

# -Redo STAGE: that stage's stamp and folder go once (redo_<stage>.txt holds "pending", then the new stamp's id, so
# running the same line again continues instead of redoing it again; delete that file to redo it once more)
if ($Redo) {
    $rm = Join-Path $Out "redo_$Redo.txt"
    $m = if (Test-Path -LiteralPath $rm) { (Get-Content -LiteralPath $rm -Raw).Trim() } else { "" }
    $cur = Read-Json (Stamp-File $Redo)
    if ($m -eq "pending") { Write-Host "-Redo $Redo`: continuing the redo that started earlier" }
    elseif ($cur -and $m -eq "$($cur.id)") { Write-Host "-Redo $Redo`: already redone ($($cur.time)); to redo it once more delete $rm" -ForegroundColor Yellow }
    else {
        Write-Host "-Redo $Redo`: stage $Redo and the stages after it run again" -ForegroundColor Yellow
        if ($Redo -eq "3a") {
            if ($Own3a) {
                Write-Host "3a's 3jobs model is installed (step $(Installed-Step)): its scores against the model before round 3 (eval_round3) are kept; the split test and the oracle diagnostic run again" -ForegroundColor Yellow
            } else {
                foreach ($m2 in "done.txt", "done_noinstall.txt") { Remove-Item -LiteralPath (Join-Path $Out "eval_round3\$m2") -ErrorAction SilentlyContinue }
            }
            foreach ($d in "local_run\eval_split_round3", "local_run\eval_split_oracle") {
                Remove-Item -LiteralPath (Join-Path $Rpa $d) -Recurse -Force -ErrorAction SilentlyContinue
            }
            # their copies in $Out would count the split test as done (same step)
            foreach ($f in "split_test\summary.json", "oracle_split\summary.json") {
                Remove-Item -LiteralPath (Join-Path $Out $f) -ErrorAction SilentlyContinue
            }
        }
        Remove-Item -LiteralPath (Stage-Dir $Redo) -Recurse -Force -ErrorAction SilentlyContinue
        "pending" | Set-Content -LiteralPath $rm
    }
}

# ================================================================================================ 3a: the 3jobs control
$RunDir = Join-Path $Rpa "local_run\refine3jobs"
$State = Join-Path $RunDir "state.json"
$NoResult = $false
$st = Read-Json $State
$RestartMark = Join-Path $Out "round3_restarted.txt"
$Restarted = $st -and $st.finished -and $st.started -and (Test-Path -LiteralPath $RestartMark) -and
             ((Get-Content -LiteralPath $RestartMark -Raw).Trim() -eq "$($st.started)")
if ($Restart -and -not $Restarted -and $Own3a) {
    Stop-Run ("-Restart: 3a's 3jobs model is installed (step $(Installed-Step)); a new 3jobs run would start from it, not " +
              "from the model before round 3 (step $($St0.start_step)), and its scores would replace that model's. " +
              "Run without -Restart (the probe already chooses between the 3jobs model and the model before round 3).")
}
if ($Restart -and -not $Restarted -and (Test-Path -LiteralPath (Stamp-File "3a"))) {
    Remove-Item -LiteralPath (Stamp-File "3a") -Force        # a new 3a run: every later stage follows it
}
$Done3a = Stage-Done "3a"
$Ok3a = $true
# 3a run by an earlier kit (no stamp of this kit): its 3jobs run finished and was scored (eval_pc marks state.json
# "finished" and wrote eval_round3\done.txt), and the split test has its summary for the model installed now. Then
# nothing is trained or scored again: only the oracle-split diagnostic (new in 3a) runs, once, then 3a is stamped.
$SplitSum = Join-Path $Rpa "local_run\eval_split_round3\summary.json"
$SplitSumOut = Join-Path $Out "split_test\summary.json"
$Legacy3a = $false
if (-not $Done3a -and -not $SkipTrain -and -not $Restart -and $st -and $st.finished -and ($st.result -or $st.no_result)) {
    $scored = (Test-Path -LiteralPath (Join-Path $Out "eval_round3\done.txt")) -or
              (Test-Path -LiteralPath (Join-Path $Out "eval_round3\done_noinstall.txt")) -or [bool]$st.no_result
    $sp = $null
    foreach ($f in $SplitSum, $SplitSumOut) { if (-not $sp) { $sp = Read-Json $f } }
    $splitOk = $SkipSplitTest -or ($sp -and "$($sp.step)" -eq "$(Installed-Step)")
    if ($scored -and $splitOk) {
        $Legacy3a = $true
        $NoResult = [bool]$st.no_result
        Write-Host "`n3a was run by an earlier kit: the 3jobs run finished ($($st.finished)), was scored and the split test is done (installed model step $(Installed-Step)): not trained or scored again" -ForegroundColor Green
    }
}
if ($Done3a -and -not $SkipTrain) {
    Write-Host "`n3a already done ($($Done3a.time)): the 3jobs run, its scores, the split test and the oracle diagnostic"
} else {
if ($Legacy3a) {
    Write-Host "3a 3/7-5/7: the data, the 3jobs training and its double scoring are the earlier kit's (kept as they are)"
} elseif (-not $SkipTrain) {
    # 3. the data (folder train_data\round3). Once a training run exists its data stays as it is (a rerun after step 5
    #    must not touch what the run trained on); with no run yet, or -Restart, it is made or checked first (finished
    #    steps are skipped)
    if ($st -and -not $Restart) {
        Write-Host "3a 3/7 data: the training run already started: its data is kept as it is"
    } else {
        Cool 60
        Write-Step "3a 3/7 making the round-3 data: job rows and split rows (about 1-2 hours of CPU work)"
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
    Write-Step "3a 4/7 checking the training plan"
    & $Py @TrainArgs --check
    if ($LASTEXITCODE -ne 0) { Stop-Run "the check did not end with READY (see the lines marked ! above)" }
    # -Restart throws away a finished run once: the run it made is noted by its start time (round3_restarted.txt; its
    # 'finished' is only set later, by step 5), so running the same line again continues instead of training another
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
        Write-Step "3a 4/7 training recipe 3jobs from step $cur (2,000 steps in 4 chunks, $TrainTime)"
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
            $began = (Read-Json $State).started
            if ($began) { "$began" | Set-Content -LiteralPath $RestartMark }
        }
    }

    # 5. the new model against the installed one, steady, twice, both answering long requests job by job
    if (-not $NoResult) {
        if (-not (Test-Path -LiteralPath (Join-Path $Out "eval_round3\$Mark")) -or $Train3) {
            Cool 120
            Write-Step "3a 5/7 scoring the new model against the installed model, job by job, steady, 2 runs of 289 requests (about 3-5 hours)"
            $env:OOA_SPLIT = "1"         # both models: long requests job by job; only the new one may split by itself
            $EvalArgs = Eval-Args "local_run\refine3jobs\state.json"
            & $Py @EvalArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "eval_round3.txt")
            $rc = $LASTEXITCODE
            Remove-Item Env:OOA_SPLIT -ErrorAction SilentlyContinue
            Save-Eval "eval_round3"
            if ($rc -eq 0) { New-Item -ItemType Directory -Force -Path (Join-Path $Out "eval_round3") | Out-Null
                             "ok" | Set-Content -LiteralPath (Join-Path $Out "eval_round3\$Mark") }
            else { $Ok3a = $false; Write-Host "scoring stopped (exit $rc): run this script again to redo it; the log is still packed" -ForegroundColor Yellow }
        } else { Write-Host "3a 5/7 scores already in $Out\eval_round3" }
    }
} else { Write-Host "`nskipped the data, training and scoring (-SkipTrain)" }

# 6. the split test on the model installed NOW (its own folder; answers of another installed model are thrown away;
#    a finished test of this very model is not run again)
$SpNow = Read-Json $SplitSum
if (-not $SpNow) { $SpNow = Read-Json $SplitSumOut }       # only the copy in round3_results is left
if (-not $SkipSplitTest -and $SpNow -and "$($SpNow.step)" -eq "$(Installed-Step)") {
    Write-Host "3a 6/7 the split test on the installed model (step $(Installed-Step)) is done: whole $($SpNow.configs.whole.right), job by job $($SpNow.configs.split.right) of $($SpNow.requests)"
    if (Test-Path -LiteralPath $SplitSum) { robocopy (Split-Path -Parent $SplitSum) (Join-Path $Out "split_test") *.json *.txt /NFL /NDL /NJH /NJS /NP | Out-Null }
} elseif (-not $SkipSplitTest) {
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
    Write-Step "3a 6/7 the split test on the installed model (step $cur): long requests whole, then job by job (up to $SplitMinutes min each)"
    Remove-Item Env:OOA_EVAL_MODE, Env:OOA_SPLIT -ErrorAction SilentlyContinue     # as RUN_SPLIT: score_split sets OOA_SPLIT per run
    & $Py training\local\score_split.py --minutes $SplitMinutes --threads "$([Math]::Max(2, $Workers))" --out $SplitDir 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "split_test.txt") -Append
    if ($LASTEXITCODE -ne 0) { $Ok3a = $false; Write-Host "the split test stopped (exit $LASTEXITCODE): run this script again to continue it" -ForegroundColor Yellow }
    robocopy $SplitDir (Join-Path $Out "split_test") *.json *.txt /NFL /NDL /NJH /NJS /NP | Out-Null
    $env:OOA_EVAL_MODE = "auto"
} else { Write-Host "`nskipped the split test (-SkipSplitTest)" }

# 6b. the oracle-split diagnostic on the model installed now: the gold split fed to the job-by-job path. Its
#     summary.json (local_run\eval_split_oracle) moves the 4jobs data's G1 / G2 shares when splitter errors dominate
if (-not $SkipTrain) {
    $OrDir = Join-Path $Rpa "local_run\eval_split_oracle"
    $OrStamp = Join-Path $OrDir "installed_step.txt"
    $cur = Installed-Step
    if ((Test-Path -LiteralPath $OrStamp) -and ((Get-Content -LiteralPath $OrStamp -Raw).Trim() -ne "$cur")) {
        Remove-Item -LiteralPath $OrDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    if (-not (Test-Path -LiteralPath (Join-Path $OrDir "summary.json"))) {
        New-Item -ItemType Directory -Force -Path $OrDir | Out-Null
        "$cur" | Set-Content -LiteralPath $OrStamp
        Cool 60
        Write-Step "3a 6b/7 the oracle-split diagnostic on the installed model (step $cur): model split vs the gold split (up to $SplitMinutes min each)"
        Remove-Item Env:OOA_EVAL_MODE -ErrorAction SilentlyContinue
        & $Py training\local\score_split.py --oracle --minutes $SplitMinutes --threads "$([Math]::Max(2, $Workers))" --out $OrDir 2>&1 |
            ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $Out "oracle_split.txt") -Append
        if ($LASTEXITCODE -ne 0) { $Ok3a = $false; Remove-Item -LiteralPath (Join-Path $OrDir "summary.json") -ErrorAction SilentlyContinue
                                   Write-Host "the oracle diagnostic stopped (exit $LASTEXITCODE): run this script again to continue it" -ForegroundColor Yellow }
        $env:OOA_EVAL_MODE = "auto"
    }
    robocopy $OrDir (Join-Path $Out "oracle_split") *.json *.txt /NFL /NDL /NJH /NJS /NP | Out-Null
}
if (-not $SkipTrain -and $Ok3a) { $Done3a = Mark-Done "3a" @{ no_result = $NoResult; installed_step = (Installed-Step); earlier_kit = $Legacy3a } }
}
if ($SkipTrain) { Pack-Results; Write-Host "`nDONE (-SkipTrain: no later stage)." -ForegroundColor Green; return }
if (-not $Done3a) { Stop-Pack "3a did not finish (see the yellow lines above). Run this script again to continue it." }

# ================================================================================================ audit: reward_audit (a)
if ((Stage-Wanted "audit") -and -not (Stage-Done "audit")) {
    Enter-Stage "audit"
    Write-Step "audit: reward_v4 against single code corruptions (CPU, minutes; blocking for every later GPU step)"
    $a = @("training\local\reward_audit.py", "--records", "train_data\dataflow_big\train_records.jsonl", "--n", "600",
           "--catalog", (Join-Path $Sft "catalog.jsonl"), "--out", (Join-Path (Stage-Dir "audit") "reward_audit_a.json"))
    $jobs = Join-Path $Rpa "train_data\round3\records\jobs_records.jsonl"
    if (Test-Path -LiteralPath $jobs) { $a += @("--gold", $jobs) }
    $rc = Run-Py "reward_audit.txt" $a
    if ($rc -ne 0) { Stop-Pack "the reward audit (a) did not pass (exit $rc): no GPU stage runs. Send round3_results.zip." }
    $null = Mark-Done "audit" @{ lever = "pass" }
}

# ================================================================================================ probes (side branch)
# notes/RECURSIVE_PLAN.md step 1, on the model installed now (3a's 3jobs model when 3a installed it). Each step runs
# once (steps.json keeps its exit code); a step that fails is reported, never blocking
if ((Stage-Wanted "probes") -and -not (Stage-Done "probes")) {
    Enter-Stage "probes"
    $Pr = Stage-Dir "probes"
    $StepsF = Join-Path $Pr "steps.json"
    $steps = To-Hash (Read-Json $StepsF)
    $which = if ($Own3a) { "new_model" } else { "installed_model" }      # the installed model's answers of 3a's scoring
    $Scores = @(@("", "_#2") | ForEach-Object { Join-Path $Out "eval_round3\$which$_.json" } | Where-Object { Test-Path -LiteralPath $_ })
    if (-not $steps.ContainsKey("g0")) {
        Write-Step "probes 1/3 G0: the logit lens and layers 6-11 run twice on 300 held-out composed rows (diagnostic only; no training)"
        $rc = Run-Py "probes.txt" @("training\local\loop_probe.py", "--model", "installed", "--rows", "300", "--out",
                                    (Join-Path $Pr "g0_loop_probe.json"))
        $steps["g0"] = $rc; Write-Json $StepsF $steps
    }
    if ($SkipUltra -and -not $steps.ContainsKey("ultra")) { $steps["ultra"] = "skipped" }
    if (-not $steps.ContainsKey("ultra")) {
        Write-Step "probes 2/3 the composed set with every job forced to ultra (critic + best of 4), the model installed now"
        $pk = Join-Path $Pr "pack_installed"
        if (-not (Test-Path -LiteralPath (Join-Path $pk "pack.json"))) { Make-Pack $D8 $pk (Join-Path $Rpa "sft") "" }
        if ($Scores.Count) {
            $Ref0 = $Scores[0]
            & $Py training\local\round3_suite.py numbers --scores $Ref0 --out (Join-Path $Pr "ref_numbers.json") | Out-Host
        }
        Cool 60
        $rc = Run-Py "probes.txt" @("training\local\round3_suite.py", "score", "--pack", $pk, "--out", (Join-Path $Pr "ultra"),
                                    "--minutes", "$SuiteMinutes", "--threads", "$([Math]::Max(2, $Workers))", "--only", "composed",
                                    "--eval-mode", "ultra")
        $steps["ultra"] = $rc; Write-Json $StepsF $steps
    }
    if (-not $steps.ContainsKey("retry")) {
        Write-Step "probes 3/3 the retry offline probe: the serving self-check's flags on the saved answers (CPU)"
        $UltraN = Join-Path $Pr "ultra\numbers.json"
        $UltraRef = Join-Path $Pr "ref_numbers.json"
        if ($Scores.Count) {
            $Ref0 = $Scores[0]
            $a = @("training\local\selfcheck_offline.py", "--scores", $Ref0)
            if ($Scores.Count -gt 1) { $Run2 = $Scores[1]; $a += $Run2 }          # 3a's second scoring run
            $a += @("--out", (Join-Path $Pr "retry_probe.json"))
            if ((Test-Path -LiteralPath $UltraN) -and (Test-Path -LiteralPath $UltraRef)) { $a += @("--ultra", $UltraN, "--ultra-ref", $UltraRef) }
            $rc = Run-Py "probes.txt" $a
        } else {
            Write-Host "no saved answers of 3a's scoring (round3_results\eval_round3): the retry probe is not run" -ForegroundColor Yellow
            $rc = "no answers"
        }
        $steps["retry"] = $rc; Write-Json $StepsF $steps
    }
    robocopy $Pr (Join-Path $Out "probes") *.json /NFL /NDL /NJH /NJS /NP | Out-Null
    if (Test-Path -LiteralPath (Join-Path $Pr "ultra")) { robocopy (Join-Path $Pr "ultra") (Join-Path $Out "probes\ultra") numbers*.json /NFL /NDL /NJH /NJS /NP | Out-Null }
    $Rp = Read-Json (Join-Path $Pr "retry_probe.json")
    $G0r = Read-Json (Join-Path $Pr "g0_loop_probe.json")
    $rv = if ($Rp -and $Rp.gate) { "$($Rp.gate.verdict)" } else { "" }
    $gv = if ($G0r -and $G0r.g0) { "$($G0r.g0.verdict)" } else { "" }
    $ug = if ($Rp -and $Rp.ultra) { "$($Rp.ultra.composed_gain)" } else { "" }
    Write-Host "probes: retry offline $(if ($rv) { $rv } else { 'not run' }), G0 $(if ($gv) { $gv } else { 'not run' }) (only `"go`" may schedule a looped-layer trial), jobs forced to ultra: $(if ($ug) { $ug + ' composed' } else { 'not scored' })"
    $null = Mark-Done "probes" @{ lever = "done"; retry = $rv; g0 = $gv; ultra_gain = $ug }
}

# ================================================================================================ probe
$StartPack = $null
if ((Stage-Wanted "probe") -and -not (Stage-Done "probe")) {
    Enter-Stage "probe"
    $P = Stage-Dir "probe"
    # which model 3b starts from: the 3jobs model when it is at least as good as the model before round 3 on the 289
    # set and on composed-split (3a's scores), else that model (the backup)
    Write-Step "probe 1/5 the start model (3jobs or the model before round 3)"
    # the model before round 3: the kit's backup (d8_backup_before_round3) or nanochat_base\old_model_<time> (where
    # 3a's install moved it), the one that holds the 3jobs run's start step
    $bf = Join-Path $P "before.json"
    & $Py training\local\round3_gate.py before --backup $Backup --state $State --out $bf | Out-Host
    $before = Read-Json $bf
    if ($LASTEXITCODE -ne 0 -or -not $before -or -not $before.model) {
        Stop-Run "the model before round 3 was found neither in $Backup nor in nanochat_base\old_model_* (see above)"
    }
    $ref = Join-Path $P "pack_before"
    Make-Pack "$($before.model)" $ref "$(if ($before.sft) { $before.sft } else { '' })" $Tok
    $ga = @("--runs", "--ref-path", $ref)
    # 3a's double scoring: run 1 (installed_model.json / new_model.json) and run 2 (the _#2 copies); the gate takes
    # the mean of the runs for both models
    $refN = @(); $newN = @()
    foreach ($r in @(@("", "1"), @("_#2", "2"))) {
        $OldJ = Join-Path $Out "eval_round3\installed_model$($r[0]).json"
        $NewJ = Join-Path $Out "eval_round3\new_model$($r[0]).json"
        if (Test-Path -LiteralPath $OldJ) {
            & $Py training\local\round3_suite.py numbers --scores $OldJ --out (Join-Path $P "numbers_before_$($r[1]).json") | Out-Host
            if ($LASTEXITCODE -eq 0) { $refN += (Join-Path $P "numbers_before_$($r[1]).json") }
        }
        if (Test-Path -LiteralPath $NewJ) {
            & $Py training\local\round3_suite.py numbers --scores $NewJ --out (Join-Path $P "numbers_3jobs_$($r[1]).json") | Out-Host
            if ($LASTEXITCODE -eq 0) { $newN += (Join-Path $P "numbers_3jobs_$($r[1]).json") }
        }
    }
    if ($refN.Count) { $ga += @("--ref") + $refN }
    # the 3jobs model: its run's best chunk, else the installed model when 3a installed it (same step)
    $st3 = Read-Json $State
    $m3 = $null; $sft3 = ""
    if ($st3 -and -not $st3.no_result) {
        if ($st3.result -and (Test-Path -LiteralPath "$($st3.result)")) { $m3 = "$($st3.result)" }
        elseif ($st3.installed -and "$(Installed-Step)" -eq "$($st3.install_step)") { $m3 = $D8; $sft3 = (Join-Path $Rpa "sft") }
    }
    if ($newN.Count -and $m3) {
        Make-Pack $m3 (Join-Path $P "pack_3jobs") $sft3 ""
        $ga += @("--new") + $newN + @("--new-path", (Join-Path $P "pack_3jobs"))
    }
    foreach ($f in $SplitSum, $SplitSumOut) {
        $sp = Read-Json $f
        if ($sp -and $st3 -and "$($sp.step)" -eq "$($st3.install_step)") { $ga += @("--split-test", $f); break }
    }
    $sg = Gate "start" (Join-Path $P "start_gate.json") $ga
    $StartPack = if ($sg.start_path) { "$($sg.start_path)" } else { $ref }
    Write-Host "3b starts from: $($sg.lever) ($StartPack)"

    # each data variant is put in place only while the run it feeds has not finished (plan-lite changes files in place)
    if (-not (Test-Path -LiteralPath (Join-Path $P "plain\trained.json"))) {
        Write-Step "probe 2/5 the 4jobs data without plan-lite (wired job, state, grammar split and fix rows; about 40 min of CPU work the first time)"
        Cool 60
        $rc = Run-Py "data_4jobs.txt" @("training\local\make_round3_data.py", "--stage", "4jobs", "--workers", "$Workers")
        if ($rc -ne 0) { Stop-Run "the 4jobs data step stopped (see above). Run this script again to continue it." }
    }
    Write-Step "probe 3/5 the start model on the held-out wired job rows"
    $nStart = Suite "probe_start" $StartPack (Join-Path $P "start_suite") @("wired_jobs")
    Write-Step "probe 4/5 20% of the 4jobs data once, without plan-lite (about 15 min), then its scores"
    $tp = Train-Stage "probe" "plain" "4jobsprobe" "$StartPack\nanochat_base" @()
    $nPlain = Suite "probe_plain" "$($tp.pack)" (Join-Path $P "plain\suite") @("289", "wired_jobs")
    Write-Step "probe 5/5 the same with plan-lite (plan lines as ids only), then its scores"
    if (-not (Test-Path -LiteralPath (Join-Path $P "lite\trained.json"))) {
        $rc = Run-Py "data_4jobs.txt" @("training\local\make_round3_data.py", "--stage", "4jobs", "--plan-lite", "--workers", "$Workers")
        if ($rc -ne 0) { Stop-Run "the 4jobs data step (plan-lite) stopped (see above). Run this script again to continue it." }
    }
    $tl = Train-Stage "probe" "lite" "4jobsprobe" "$StartPack\nanochat_base" @()
    $nLite = Suite "probe_lite" "$($tl.pack)" (Join-Path $P "lite\suite") @("289", "wired_jobs")
    $g = Gate "probe" (Join-Path $P "gate.json") @("--ref", $nStart, "--new", $nPlain, "--lite", $nLite)
    $null = Mark-Done "probe" @{ lever = "$($g.lever)"; plan_lite = [bool]$g.plan_lite; start = "$($sg.lever)"; start_pack = $StartPack }
}
$Probe = Stage-Done "probe"

# ================================================================================================ 3b: recipe 4jobs
if ($Probe -and (Stage-Wanted "3b") -and -not (Stage-Done "3b")) {
    Enter-Stage "3b"
    $B = Stage-Dir "3b"
    # plan D: a probe that kills G1 drops only the wired job rows (make_round3_data --no-g1: G1 share 0); the G2 split
    # grammar, G3 state and G4 fix rows are still trained in 3b (and 3c)
    $NoG1 = @(); if ($Probe.lever -eq "kill_g1") { $NoG1 = @("--no-g1") }
    if ($Probe.lever -ne "go" -and $Probe.lever -ne "kill_g1") {
        $null = Mark-Done "3b" @{ lever = "skipped"; why = "the probe gate said $($Probe.lever)" }
    } else {
        $lite = @(); if ($Probe.plan_lite) { $lite = @("--plan-lite") }
        if (-not (Test-Path -LiteralPath (Join-Path $B "train\trained.json"))) {
            Write-Step "3b 1/4 the 4jobs data ($(if ($Probe.plan_lite) { 'plan-lite' } else { 'plan descriptions' })$(if ($NoG1.Count) { '; G1 killed by the probe: no wired job rows' }))"
            $rc = Run-Py "data_4jobs.txt" (@("training\local\make_round3_data.py", "--stage", "4jobs", "--workers", "$Workers") + $lite + $NoG1)
            if ($rc -ne 0) { Stop-Run "the 4jobs data step stopped (see above). Run this script again to continue it." }
        }
        Write-Step "3b 2/4 training recipe 4jobs from $($Probe.start) (about 2 epochs, about 2.5 hours; charger in, lid open)"
        $t = Train-Stage "3b" "train" "4jobs" "$($Probe.start_pack)\nanochat_base" @()
        if ($t.no_result) {
            $null = Mark-Done "3b" @{ lever = "no_result"; why = "no chunk beat the start model on validation" }
        } else {
            Write-Step "3b 3/4 the eval suite on the 3b model (289, composed split / step / oracle, held-out wired, split, your requests)"
            $n = Suite "3b" "$($t.pack)" (Join-Path $B "train\suite") @()
            $g = Gate "3b" (Join-Path $B "gate.json") @("--new", $n)
            $n2 = ""
            if ($g.lever -eq "go") {
                $n2 = Seed2 "3b" "$($t.pack)" (Join-Path $B "train\suite_seed2")
                $g = Gate "3b" (Join-Path $B "gate.json") @("--runs", "--new", $n, $n2)
            }
            $pack = "$($t.pack)"; $gf = Join-Path $B "gate.json"
            if ($g.lever -eq "one_more_epoch") {
                Write-Step "3b 3b/4 between the go and kill bars: one more epoch (about 1.2 hours), then its scores"
                $t2 = Train-Stage "3b" "extra" "4jobs" "$($t.pack)\nanochat_base" @("--steps", "2150", "--chunks", "3")
                if ($t2.no_result) {
                    $g = @{ lever = "undecided" }
                } else {
                    $n = Suite "3b_extra" "$($t2.pack)" (Join-Path $B "extra\suite") @()
                    $gf = Join-Path $B "gate_extra.json"
                    $g = Gate "3b" $gf @("--new", $n, "--extra-epoch-done")
                    $n2 = ""
                    if ($g.lever -eq "go") {
                        $n2 = Seed2 "3b_extra" "$($t2.pack)" (Join-Path $B "extra\suite_seed2")
                        $g = Gate "3b" $gf @("--runs", "--new", $n, $n2, "--extra-epoch-done")
                    }
                    $pack = "$($t2.pack)"
                }
            }
            Write-Step "3b 4/4 the step-path gate"
            $gsa = @("--runs", "--new", $n); if ($n2) { $gsa += $n2 }
            $gs = Gate "step" (Join-Path $B "gate_step.json") $gsa -Soft     # incomplete: step stays off
            $null = Mark-Done "3b" @{ lever = "$($g.lever)"; pack = $pack; gate = $gf; numbers = $n; numbers2 = $n2;
                                      step = "$($gs.lever)"; g1 = ($Probe.lever -eq "go") }
        }
    }
}
$S3b = Stage-Done "3b"

# ================================================================================================ 3c: strict rejection sampling
if ($S3b -and (Stage-Wanted "3c") -and -not (Stage-Done "3c")) {
    Enter-Stage "3c"
    $C = Stage-Dir "3c"
    if ($S3b.lever -ne "go") {
        $null = Mark-Done "3c" @{ lever = "skipped"; why = "3b did not pass its gate ($($S3b.lever))" }
    } else {
        $R4 = Join-Path $Rpa "train_data\round3\4jobs\records"
        $sampled = Read-Json (Join-Path $C "sampled.json")
        if (-not $sampled) {
            Write-Step "3c 1/5 the 3b model writes 8 answers to each of $RftPrompts job and state prompts (at most $RftMinutes min; strict keep, DPO pairs)"
            $began = Get-Date
            Cool 60
            # + one whole answer to each of 3000 state processes (their long requests): about 30% of the 3c state rows'
            #   prefixes are cut from them (plan G3, make_state_rows --from-samples)
            $rc = Run-Py "rft_3c.txt" @("training\local\round3_suite.py", "run", "--pack", "$($S3b.pack)", "--",
                                        "training\local\make_rft_data.py", "--prompts", (Join-Path $R4 "wired_jobs_records.jsonl"),
                                        (Join-Path $R4 "state_records.jsonl"), "--n", "$RftPrompts", "--k", "8", "--rule", "strict",
                                        "--minutes", "$RftMinutes", "--pairs", "5000",
                                        "--state-processes", (Join-Path $R4 "state\state_processes.jsonl"))
            $rep = Join-Path $Rpa "train_data\rft\report.json"
            $fresh = (Test-Path -LiteralPath $rep) -and ((Get-Item -LiteralPath $rep).LastWriteTime -gt $began)
            if ($rc -ne 0 -and -not $fresh) { Stop-Run "the sampling step stopped (exit $rc). Run this script again to continue it." }
            Write-Step "3c 2/5 reward audit (b): reward_v4 against whole-right on these answers (blocking for 3d)"
            $ans = Join-Path $C "answers.jsonl"
            & $Py training\local\round3_suite.py answers --samples (Join-Path $Rpa "train_data\rft\samples.jsonl") --out $ans | Out-Host
            $rcB = Run-Py "reward_audit.txt" @("training\local\reward_audit.py", "--answers", $ans, "--catalog",
                                               (Join-Path $Sft "catalog.jsonl"), "--out", (Join-Path $C "reward_audit_b.json"))
            Write-Json (Join-Path $C "sampled.json") @{ rc = $rc; audit_b = ($rcB -eq 0) }
            $sampled = Read-Json (Join-Path $C "sampled.json")
        }
        $rc = [int]$sampled.rc
        $auditB = [bool]$sampled.audit_b
        if ($rc -ne 0) {
            $null = Mark-Done "3c" @{ lever = "no_result"; why = "strict keep kept no answer"; audit_b = $auditB }
        } else {
            if (-not (Test-Path -LiteralPath (Join-Path $C "train\trained.json"))) {
                Write-Step "3c 3/5 own-fix rows from the failed answers, state rows from the model's own long answers (the 4jobs data again with them; CPU)"
                $lite = @(); if ($Probe.plan_lite) { $lite = @("--plan-lite") }
                if ($Probe.lever -eq "kill_g1") { $lite += "--no-g1" }       # G1 stays killed in the 4rft replay
                $ss = Join-Path $Rpa "train_data\rft\state_samples.jsonl"
                if (Test-Path -LiteralPath $ss) { $lite += @("--state-samples", $ss) }
                $rc = Run-Py "data_4jobs.txt" (@("training\local\make_round3_data.py", "--stage", "4jobs", "--workers", "$Workers",
                                                  "--samples", (Join-Path $Rpa "train_data\rft\failures.jsonl")) + $lite)
                if ($rc -ne 0) { Stop-Run "the own-fix data step stopped (see above). Run this script again to continue it." }
            }
            Write-Step "3c 4/5 retraining: kept answers 40%, own-fix rows 20%, 4jobs replay 40%, one epoch (recipe 4rft, about 1 hour)"
            $t = Train-Stage "3c" "train" "4rft" "$($S3b.pack)\nanochat_base" @()
            if ($t.no_result) {
                $null = Mark-Done "3c" @{ lever = "no_result"; why = "no chunk beat the 3b model on validation"; audit_b = $auditB }
            } else {
                Write-Step "3c 5/5 the eval suite on the 3c model, then the 3c gate"
                $n = Suite "3c" "$($t.pack)" (Join-Path $C "train\suite") @()
                $refs = @("$($S3b.numbers)"); if ($S3b.numbers2) { $refs += "$($S3b.numbers2)" }   # 3b's runs, averaged
                $gca = @("--runs", "--new", $n, "--ref") + $refs
                $g = Gate "3c" (Join-Path $C "gate.json") $gca
                $n2 = ""
                if ($g.lever -eq "keep") {
                    $n2 = Seed2 "3c" "$($t.pack)" (Join-Path $C "train\suite_seed2")
                    $gca = @("--runs", "--new", $n, $n2, "--ref") + $refs
                    $g = Gate "3c" (Join-Path $C "gate.json") $gca
                }
                $null = Mark-Done "3c" @{ lever = "$($g.lever)"; pack = "$($t.pack)"; gate = (Join-Path $C "gate.json");
                                          numbers = $n; numbers2 = $n2; run_3d = [bool]$g.run_3d; audit_b = $auditB }
            }
        }
    }
}
$S3c = Stage-Done "3c"

# ================================================================================================ 3c2: the loop (more 3c rounds)
# notes/RECURSIVE_PLAN.md idea 1: only when 3c-1's own samples show room (0-GPU gates) and the 3c-1 model beats 3b on
# a fixed 500-prompt probe; then at most -RftIters more rounds (each judged by round3_gate 3c-iter against the round
# before: continue / keep / stop / revert); the best round gets the whole suite and the 3c gate against 3b
if ($S3c -and (Stage-Wanted "3c2") -and -not (Stage-Done "3c2")) {
    Enter-Stage "3c2"
    $C2 = Stage-Dir "3c2"
    $why = $null
    if (-not $S3c.numbers) { $why = "3c has no model ($($S3c.lever))" }
    elseif ($RftIters -lt 1) { $why = "-RftIters 0" }
    if ($why) {
        $null = Mark-Done "3c2" @{ lever = "skipped"; why = $why; best_it = 1 }
    } else {
        $R4 = Join-Path $Rpa "train_data\round3\4jobs\records"
        $Rft1 = Join-Path $Rpa "train_data\rft"
        $ref3b = @("$($S3b.numbers)")
        Write-Step "3c2 the loop's 0-GPU gates on 3c-1's own samples (pass@8 - pass@1, hard kept rows, confusion hits)"
        $st1 = Loop-Stats $Rft1 (Join-Path $C2 "stats_it1.json")
        $new1 = @("$($S3c.numbers)", $st1)
        $gla = @("--new") + $new1 + @("--ref") + $ref3b
        $g = Gate "loop" (Join-Path $C2 "gate_loop.json") $gla
        $p1 = ""
        if ($g.lever -eq "probe") {
            $pf = Join-Path $C2 "probe_records.jsonl"
            if (-not (Test-Path -LiteralPath $pf)) {
                $a = @("training\local\rft_loop.py", "probe-set", "--records", (Join-Path $R4 "wired_jobs_records.jsonl"),
                       (Join-Path $R4 "state_records.jsonl"), "--exclude", (Join-Path $Rft1 "requests.jsonl"), "--n", "500", "--out", $pf)
                if (Test-Path -LiteralPath $EvalDir) { $a += @("--eval-dir", $EvalDir) }
                $rc = Run-Py "loop_3c2.txt" $a
                if ($rc -ne 0 -or -not (Test-Path -LiteralPath $pf)) { Stop-Run "the loop's probe set could not be made (see above)" }
            }
            $p3b = Loop-Probe "3b" "$($S3b.pack)" (Join-Path $C2 "probe_3b")
            $p1 = Loop-Probe "3c-1" "$($S3c.pack)" (Join-Path $C2 "probe_it1")
            $gla = @("--new") + $new1 + @($p1, "--ref") + $ref3b + @($p3b)
            $g = Gate "loop" (Join-Path $C2 "gate_loop.json") $gla
        }
        if ($g.lever -ne "go") {
            $null = Mark-Done "3c2" @{ lever = "stop"; why = "loop gate: $($g.lever)"; best_it = 1 }
        } else {
            $carry1 = Join-Path $C2 "carry_it1.jsonl"         # 3c-1's kept rows (sft_render's copy is the next round's output)
            $RftTrain = Join-Path $Sft "rft_train.jsonl"
            if (-not (Test-Path -LiteralPath $carry1) -and (Test-Path -LiteralPath $RftTrain)) { Copy-Item -LiteralPath $RftTrain -Destination $carry1 }
            $best = @{ it = 1; pack = "$($S3c.pack)"; prev = (@($new1) + @($p1)); work = $Rft1 }
            $carry = @(); if (Test-Path -LiteralPath $carry1) { $carry += $carry1 }
            $easy = @($Rft1)
            $lever = "continue"
            $LoopCurr = @{ 2 = "1:0.5,2:0.5"; 3 = "1:0.4,2:0.4,3:0.2" }     # the plan's easy-to-hard prompt mix
            for ($n = 2; $n -lt (2 + [Math]::Min($RftIters, 2)); $n++) {
                if ($lever -ne "continue") { break }
                $Dit = Join-Path $C2 "it$n"
                $work = Join-Path $Rft1 "it$n"
                $ra = @("training\local\round3_suite.py", "run", "--pack", "$($best.pack)", "--", "training\local\make_rft_data.py",
                        "--prompts", (Join-Path $R4 "wired_jobs_records.jsonl"), (Join-Path $R4 "state_records.jsonl"), "--n", "$RftPrompts",
                        "--k", "8", "--rule", "strict", "--minutes", "$RftMinutes", "--pairs", "5000", "--state-processes",
                        (Join-Path $R4 "state\state_processes.jsonl"), "--work", $work, "--seed", "$(2025 + $n)", "--exclude",
                        (Join-Path $C2 "probe_records.jsonl"), "--exclude-easy") + $easy
                $curr = $LoopCurr[$n]
                if ($curr) { $ra += @("--curriculum", $curr) }
                $ra += @("--seq-cap", "3", "--carry") + $carry
                $sampled = Rft-Sample $Dit $work $ra "3c2 round $n 1/6: the best model so far (round $($best.it)) writes 8 answers to $RftPrompts fresh prompts (probe set and easy prompts left out)" "3c2 round $n 2/6: reward audit (b) on its answers"
                if ([int]$sampled.rc -ne 0) { $lever = "stop"; Write-Host "3c2 round $n`: strict keep kept no answer: the round before stays best" -ForegroundColor Yellow; break }
                if (-not (Test-Path -LiteralPath (Join-Path $Dit "trained.json"))) {
                    Write-Step "3c2 round $n 3/6: own-fix rows from its failed answers (the 4jobs data again; CPU)"
                    $lite = @(); if ($Probe.plan_lite) { $lite = @("--plan-lite") }
                    if ($Probe.lever -eq "kill_g1") { $lite += "--no-g1" }
                    $ss = Join-Path $work "state_samples.jsonl"
                    if (Test-Path -LiteralPath $ss) { $lite += @("--state-samples", $ss) }
                    $rc = Run-Py "data_4jobs.txt" (@("training\local\make_round3_data.py", "--stage", "4jobs", "--workers", "$Workers",
                                                      "--samples", (Join-Path $work "failures.jsonl")) + $lite)
                    if ($rc -ne 0) { Stop-Run "the own-fix data step stopped (see above). Run this script again to continue it." }
                }
                Write-Step "3c2 round $n 4/6: retraining from 3b on the kept rows of every round (recipe 4rft)"
                $t = Train-Stage "3c2" "it$n" "4rft" "$($S3b.pack)\nanochat_base" @()
                if ($t.no_result) { $lever = "stop"; Write-Host "3c2 round $n`: no chunk beat the 3b model on validation: the round before stays best" -ForegroundColor Yellow; break }
                Write-Step "3c2 round $n 5/6: its own suite (289, wired_jobs, step), loop stats and probe"
                $nums = Suite "3c2_it$n" "$($t.pack)" (Join-Path $Dit "suite") @("289", "wired_jobs", "step")
                $stN = Loop-Stats $work (Join-Path $Dit "stats.json")
                $prN = Loop-Probe "round $n" "$($t.pack)" (Join-Path $C2 "probe_it$n")
                Write-Step "3c2 round $n 6/6: the round gate (continue / keep / stop / revert)"
                $prevN = $best.prev
                $gia = @("--new", $nums, $stN, $prN, "--prev") + $prevN + @("--ref") + $ref3b
                $gi = Gate "3c-iter" (Join-Path $Dit "gate_iter.json") $gia
                $lever = "$($gi.lever)"
                if ($lever -eq "continue" -or $lever -eq "keep") { $best = @{ it = $n; pack = "$($t.pack)"; prev = @($nums, $stN, $prN); work = $work } }
                $easy += $work
                $carry += (Join-Path $work "rft_train.jsonl")
            }
            if ($best.it -eq 1) {
                $null = Mark-Done "3c2" @{ lever = "stop"; why = "no extra round beat 3c-1 (last round: $lever)"; best_it = 1 }
            } else {
                $it = $best.it
                $bp = "$($best.pack)"
                Write-Step "3c2: round $it is the best; the whole eval suite on it, then the 3c gate against 3b"
                $n = Suite "3c2_it$it`_full" $bp (Join-Path $C2 "it$it\suite") @()
                $refs = @("$($S3b.numbers)"); if ($S3b.numbers2) { $refs += "$($S3b.numbers2)" }
                $gca = @("--runs", "--new", $n, "--ref") + $refs
                $g = Gate "3c" (Join-Path $C2 "gate.json") $gca
                $n2 = ""
                if ($g.lever -eq "keep") {
                    $n2 = Seed2 "3c2_it$it" $bp (Join-Path $C2 "it$it\suite_seed2")
                    $gca = @("--runs", "--new", $n, $n2, "--ref") + $refs
                    $g = Gate "3c" (Join-Path $C2 "gate.json") $gca
                }
                $sampledB = Read-Json (Join-Path $C2 "it$it\sampled.json")
                $null = Mark-Done "3c2" @{ lever = "$($g.lever)"; pack = $bp; gate = (Join-Path $C2 "gate.json"); numbers = $n;
                                           numbers2 = $n2; run_3d = [bool]$g.run_3d; audit_b = [bool]$sampledB.audit_b; best_it = $it;
                                           pairs = (Join-Path "$($best.work)" "dpo_pairs.jsonl") }
            }
        }
    }
}
$S3c2 = Stage-Done "3c2"

# ================================================================================================ 3d: DPO (only if needed)
if ($S3c2 -and (Stage-Wanted "3d") -and -not (Stage-Done "3d")) {
    Enter-Stage "3d"
    $Dd = Stage-Dir "3d"
    # the best 3c round: an extra round (3c2) that the loop kept, else 3c-1; DPO runs on that round's pairs
    $Loop = [bool]($S3c2.pairs -and ([int]$S3c2.best_it -ge 2))
    $Sbest = if ($Loop) { $S3c2 } else { $S3c }
    $Pairs = if ($Loop) { "$($S3c2.pairs)" } else { Join-Path $Rpa "train_data\rft\dpo_pairs.jsonl" }
    $why = $null
    if (-not $Sbest.numbers) { $why = "3c has no model ($($Sbest.lever))" }
    elseif (-not $Sbest.run_3d) { $why = "loops and overrun do not persist after 3c" }
    elseif (-not $Sbest.audit_b) { $why = "reward audit (b) did not pass" }
    if ($why) {
        $null = Mark-Done "3d" @{ lever = "skipped"; why = $why }
    } else {
        # a killed round reverts: the best round when it passed its 3c gate, else 3c-1 when it did, else 3b
        $base = if ($Sbest.lever -eq "keep") { $Sbest } elseif ($S3c.lever -eq "keep") { $S3c } else { $S3b }
        $bname = if ($Sbest.lever -eq "keep") { if ($Loop) { "3c2" } else { "3c" } } elseif ($S3c.lever -eq "keep") { "3c" } else { "3b" }
        Write-Step "3d 1/2 DPO from the $bname model on the pairs of 3c round $(if ($Loop) { $S3c2.best_it } else { 1 }) (about 1.5 hours)"
        $work = Join-Path $Dd "dpo"
        $a = @("training\local\dpo_pc.py", "--model", "$($base.pack)\nanochat_base", "--pairs", $Pairs, "--work", $work)
        $started = Join-Path $Dd "started.json"
        if (-not (Test-Path -LiteralPath $started)) { $a += "--restart"; Write-Json $started @{ time = (Get-Date -Format s) } }
        Cool 120
        $rc = Run-Py "dpo_3d.txt" $a
        if ($rc -ne 0) { Stop-Run "DPO stopped (exit $rc). Run this script again to continue it." }
        $model = Join-Path $work "out\chatsft_checkpoints\d8"
        Make-Pack $model (Join-Path $Dd "pack") "" (Join-Path $work "out\tokenizer")
        Write-Step "3d 2/2 the eval suite on the 3d model, then the 3d gate"
        $n = Suite "3d" (Join-Path $Dd "pack") (Join-Path $Dd "suite") @()
        $refs = @("$($base.numbers)"); if ($base.numbers2) { $refs += "$($base.numbers2)" }
        $dr = Join-Path $work "dpo_report.json"
        $gda = @("--runs", "--new", $n, $dr, "--ref") + $refs
        $g = Gate "3d" (Join-Path $Dd "gate.json") $gda
        $n2 = ""
        if ($g.lever -eq "keep") {
            $n2 = Seed2 "3d" (Join-Path $Dd "pack") (Join-Path $Dd "suite_seed2")
            $gda = @("--runs", "--new", $n, $n2, $dr, "--ref") + $refs
            $g = Gate "3d" (Join-Path $Dd "gate.json") $gda
        }
        $null = Mark-Done "3d" @{ lever = "$($g.lever)"; pack = (Join-Path $Dd "pack"); gate = (Join-Path $Dd "gate.json");
                                  numbers = $n; numbers2 = $n2 }
    }
}
$S3d = Stage-Done "3d"

# ================================================================================================ selfcheck: the install gate
# notes/RECURSIVE_PLAN.md idea 2 on the checkpoint final installs (the best that passed its gate, else the model
# installed now): the frozen pair / cue table first (training-family data and the best 3c round's samples only, made
# once before any self-check scoring), then 289 + wired-composed with the self-check off and on, 2 seeds, and its gate
if ($S3d -and (Stage-Wanted "selfcheck") -and -not (Stage-Done "selfcheck")) {
    Enter-Stage "selfcheck"
    $ScDir = Stage-Dir "selfcheck"
    $ProbesStamp = Read-Json (Stamp-File "probes")
    if ($SkipSelfCheck) {
        $null = Mark-Done "selfcheck" @{ lever = "skipped"; why = "-SkipSelfCheck" }
    } elseif ($ProbesStamp -and "$($ProbesStamp.retry)" -eq "kill" -and -not $ForceSelfCheck) {
        Write-Host "selfcheck skipped: the retry offline probe said kill (its best case gains nothing on composed); -ForceSelfCheck runs it all the same"
        $null = Mark-Done "selfcheck" @{ lever = "skipped"; why = "retry offline probe: kill" }
    } else {
        Write-Step "selfcheck 1/4 the checkpoint final installs (the best that passed its gate, else the model installed now)"
        $pick = Best-Pick (Join-Path $ScDir "best.json")
        if ($pick -and $pick.pack) { $ScPack = "$($pick.pack)"; $ScName = "$($pick.pick)" }
        else {
            $ScPack = Join-Path $ScDir "pack_installed"; $ScName = "installed"
            if (-not (Test-Path -LiteralPath (Join-Path $ScPack "pack.json"))) { Make-Pack $D8 $ScPack (Join-Path $Rpa "sft") "" }
        }
        $Table = Join-Path $ScDir "self_check_pairs.json"
        $made = $true
        if (-not (Test-Path -LiteralPath $Table)) {
            Write-Step "selfcheck 2/4 the frozen pair / cue table, from training-family data and the 3c samples only"
            $W = if ($S3c2 -and $S3c2.pairs -and ([int]$S3c2.best_it -ge 2)) { Split-Path -Parent "$($S3c2.pairs)" } else { Join-Path $Rpa "train_data\rft" }
            $smp = Join-Path $W "samples.jsonl"
            $a = @("training\build_selfcheck_pairs.py", "--out", $Table)
            if (Test-Path -LiteralPath $smp) { $a += @("--samples", $smp) }
            $rc = Run-Py "selfcheck.txt" $a
            if ($rc -ne 0 -or -not (Test-Path -LiteralPath $Table)) {
                $made = $false
                $null = Mark-Done "selfcheck" @{ lever = "no_table"; why = "the pair table was not made (exit $rc)"; pack = $ScPack; pick = $ScName }
            }
        }
        if ($made) {
            Write-Step "selfcheck 3/4 the self-check off and on, 2 seeds each, on $ScName (289 and wired-composed sets, job by job)"
            $env:OOA_SELFCHECK_PAIRS = $Table
            Cool 60
            $Runs = Join-Path $ScDir "runs"
            $a = @("training\local\round3_suite.py", "selfcheck", "--pack", $ScPack, "--out", $Runs, "--seeds", "2", "--minutes",
                   "$SuiteMinutes", "--threads", "$([Math]::Max(2, $Workers))")
            if (Test-Path -LiteralPath $EvalDir) { $a += @("--eval-dir", $EvalDir) }
            $OffFrom = Join-Path (Split-Path -Parent $ScPack) "suite"
            if (Test-Path -LiteralPath $OffFrom) { $a += @("--off-from", $OffFrom) }
            $rc = Run-Py "selfcheck.txt" $a
            Remove-Item Env:OOA_SELFCHECK_PAIRS -ErrorAction SilentlyContinue
            if ($rc -eq 4) { Stop-Run "the self-check scoring did not finish (time limit). Run this script again to continue it." }
            if ($rc -eq 2) {
                $null = Mark-Done "selfcheck" @{ lever = "no_table"; why = "round3_suite found no pair table"; pack = $ScPack; pick = $ScName }
            } elseif ($rc -ne 0) {
                Stop-Run "the self-check scoring stopped (exit $rc). Run this script again to continue it."
            } else {
                Write-Step "selfcheck 4/4 the install gate (composed +6, 289 down 1 at most, p90 time up 20 s at most)"
                $sca = @("--runs", "--ref", (Join-Path $Runs "off_s0\numbers.json"), (Join-Path $Runs "off_s1\numbers.json"), "--new",
                         (Join-Path $Runs "on_s0\numbers.json"), (Join-Path $Runs "on_s1\numbers.json"))
                $g = Gate "selfcheck" (Join-Path $ScDir "gate.json") $sca -Soft
                $null = Mark-Done "selfcheck" @{ lever = "$($g.lever)"; pack = $ScPack; pick = $ScName; gate = (Join-Path $ScDir "gate.json"); table = $Table }
            }
        }
    }
}
$Ssc = Stage-Done "selfcheck"

# ================================================================================================ final: install the best
if ($Ssc -and (Stage-Wanted "final") -and -not (Stage-Done "final")) {
    Enter-Stage "final"
    Write-Step "final: the best checkpoint that passed its gate"
    $pick = Best-Pick (Join-Path (Stage-Dir "final") "best.json")
    $installed = "none"
    if ($pick -and $pick.pack) {
        $stepOn = ($S3b.step -eq "keep") -and [bool](Read-Json (Join-Path "$($pick.pack)" "pack.json")).step_task
        if ($NoInstall) {
            Write-Host "best: $($pick.pick) (not installed: -NoInstall; run again without -NoInstall to install it)" -ForegroundColor Yellow
        } else {
            $a = @("training\local\round3_suite.py", "install", "--pack", "$($pick.pack)")
            if ($stepOn) { $a += "--step-on" }
            & $Py @a | Out-Host
            if ($LASTEXITCODE -ne 0) { Stop-Run "installing $($pick.pick) failed (see above)" }
            $installed = "$($pick.pick)"
        }
    } else { Write-Host "no 3b-3d stage passed its gate: the model installed by 3a (or before) stays" -ForegroundColor Yellow }
    # the self-check: on only when its gate passed on this very checkpoint (selfcheck-install writes the setting the
    # server reads, settings.selfcheck, and copies the frozen table beside the installed model)
    $scOn = "off"
    $same = [bool]$Ssc.pack -and ((($installed -ne "none") -and ("$($Ssc.pick)" -eq $installed)) -or
                                  (($installed -eq "none") -and ("$($Ssc.pick)" -eq "installed")))
    if ($Ssc.lever -eq "on" -and $same -and -not $NoInstall) {
        $env:OOA_SELFCHECK_PAIRS = "$($Ssc.table)"
        & $Py training\local\round3_suite.py selfcheck-install --gate "$($Ssc.gate)" --pack "$($Ssc.pack)" | Out-Host
        $rcS = $LASTEXITCODE
        Remove-Item Env:OOA_SELFCHECK_PAIRS -ErrorAction SilentlyContinue
        $rr = Read-Json (Join-Path $Rpa "sft\render_report.json")
        if ($rcS -eq 0 -and $rr -and $rr.settings -and ($rr.settings.selfcheck -eq $true)) { $scOn = "on" }
    }
    Write-Host "self-check at answer time: $scOn (its gate: $($Ssc.lever))"
    # -NoInstall: no stamp, so a later run without it installs the pick (score-only never stands for an install)
    if (-not ($NoInstall -and $pick -and $pick.pack)) {
        $null = Mark-Done "final" @{ lever = $installed; pick = $(if ($pick) { "$($pick.pick)" } else { "" }); selfcheck = $scOn }
    }
}

Pack-Results
if ($Until -and $Until -ne "final") { Write-Host "`nstopped after stage $Until (-Until). Run without -Until to continue." -ForegroundColor Yellow }
else { Write-Host "`nDONE." -ForegroundColor Green }
foreach ($s in $Stages) {
    $x = Stage-Done $s
    Write-Host ("  {0,-9} {1}" -f $s, $(if ($x) { "done ($(if ($x.lever) { $x.lever } else { 'ok' }))" } else { "not done" }))
}
Write-Host "Restart the assistant (start_assistant.bat) so it uses the installed model."
} finally { End-Safe }
