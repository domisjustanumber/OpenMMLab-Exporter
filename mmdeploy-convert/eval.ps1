param(
    [ValidateSet("rtmdet_nano","rtmdet_tiny","rtmdet_s","rtmdet_m",
                 "rtmdet_l","rtmdet_x","rtmw-m","rtmw-l-256","rtmw-x-256",
                 "rtmw-l","rtmw-x-384")]
    [string[]]$Models,

    [ValidateSet("fp32","fp16","int8")]
    [string[]]$Quant = @("int8"),

    [string]$Version = "",
    [string]$BatchSize = "1",
    [float]$Threshold = 1.0,
    [float]$ApDelta = 0.02,

    [switch]$Full,
    [switch]$SkipPth,
    [switch]$Force
)

$PROJECT_DIR = $PSScriptRoot
$DOCKER_IMAGE = "mmdeploy-custom"
$GPU_DEVICE = "cuda:0"
$HOST_PROJECT = $PROJECT_DIR
$HOST_OUTPUT = Join-Path $PROJECT_DIR "output"

. (Join-Path $PSScriptRoot "docker-tz.ps1")
$DockerTzArgs = Get-DockerRunTimezoneArgs
$DockerTz = Get-DockerTimezone

$verSuffix = if ($Version) { "_$Version" } else { "" }

$modelMap = Get-Content "$PROJECT_DIR\models.json" | ConvertFrom-Json

if (-not $Models) { $Models = $modelMap | ForEach-Object { $_.name } }

$modelLookup = @{}
foreach ($m in $modelMap) { $modelLookup[$m.name] = $m }

# ============================================================================
# PHASE 0 — Collect & validate ALL required files
# ============================================================================
$errors = @()

# Quick prereqs (always needed)
$compAnn = "data\comparison_samples\annotations.json"
if (-not (Test-Path (Join-Path $PROJECT_DIR $compAnn))) {
    $errors += "Comparison annotations missing: $compAnn"
}
if ((Get-ChildItem (Join-Path $PROJECT_DIR "data\comparison_samples\*.jpg") -ErrorAction SilentlyContinue).Count -eq 0) {
    $errors += "Comparison samples has no images — run select_comparison_samples.ps1"
}

# Full prereqs (only if -Full)
if ($Full) {
    if ((Get-ChildItem (Join-Path $PROJECT_DIR "data\coco\val2017\*.jpg") -ErrorAction SilentlyContinue).Count -eq 0) {
        $errors += "COCO val2017 has no images"
    }
    $fullAnns = @(
        @{p="data\coco\annotations\coco_wholebody_val_v1.0.json"; d="COCO-WholeBody annotations"},
        @{p="data\coco\person_detection_results\COCO_val2017_detections_AP_H_56_person.json"; d="Person detection bbox file"}
    )
    foreach ($a in $fullAnns) {
        if (-not (Test-Path (Join-Path $PROJECT_DIR $a.p))) {
            $errors += "$($a.d) not found at $($a.p)"
        }
    }
}

# Per-model×quant engine + checkpoint files
foreach ($name in $Models) {
    if (-not $modelLookup.ContainsKey($name)) {
        $errors += "Unknown model '$name'"
        continue
    }
    $m = $modelLookup[$name]
    foreach ($q in $Quant) {
        $enginePath = Join-Path $HOST_OUTPUT "$($m.out)_$q$verSuffix\$($m.out)_$q$verSuffix.engine"
        if (-not (Test-Path -LiteralPath $enginePath)) {
            $errors += "Engine not found: $enginePath"
        }
        if (-not $SkipPth) {
            $pthPath = Join-Path $PROJECT_DIR "pth\$($m.pth)"
            if (-not (Test-Path -LiteralPath $pthPath)) {
                $errors += "Checkpoint not found: $pthPath"
            }
        }
    }
}

if ($errors.Count -gt 0) {
    Write-Host "ERROR: $($errors.Count) prerequisite(s) missing:"
    $errors | ForEach-Object { Write-Host "  - $_" }
    exit 1
}

Write-Host "=== Model Evaluation ==="
Write-Host "Container timezone: $DockerTz"
Write-Host "Models: $($Models -join ', ')"
Write-Host "Quant:  $($Quant -join ', ')"
Write-Host "Phase 1: Quick (200 images)"
if ($Full) { Write-Host "Phase 2: Full (5000 images)" }
Write-Host ""

$exitCode = 0
$quickFails = @()
$fullFails = @()

# ============================================================================
# PHASE 1 — Quick mode (always)
# ============================================================================
foreach ($name in $Models) {
    $m = $modelLookup[$name]
    $isPose = $m.shape -match 'pose'
    foreach ($q in $Quant) {
        $outName = "$($m.out)_$q$verSuffix"
        $workDir = "/data/output/$outName"
        $enginePath = "$workDir/$outName.engine"
        $modelCfg = "/data/model_cfgs/$($m.model)"
        $checkpoint = "/data/pth/$($m.pth)"

        Write-Host "QK: $name [$q] -> $outName"

        if (-not $SkipPth) {
            $dockerArgs = @(
                "run", "--gpus", "all", "--rm"
            ) + $DockerTzArgs + @(
                "-v", "${HOST_PROJECT}:/data",
                "-w", "/data",
                $DOCKER_IMAGE,
                "python3", "/data/run_eval.py",
                "--mode", "quick-pth",
                "--model-cfg", $modelCfg,
                "--checkpoint", $checkpoint,
                "--work-dir", $workDir,
                "--quant", $q,
                "--batch-size", $BatchSize,
                "--device", $GPU_DEVICE
            )
            if ($Force) { $dockerArgs += "--force" }
            & docker $dockerArgs
            if ($LASTEXITCODE -ne 0) {
                $quickFails += "$name [$q] quick-pth"
                $exitCode = 1
                if (-not $Full) { continue }
            }
        }

        $dockerArgs = @(
            "run", "--gpus", "all", "--rm"
        ) + $DockerTzArgs + @(
            "-v", "${HOST_PROJECT}:/data",
            "-w", "/data",
            $DOCKER_IMAGE,
            "python3", "/data/run_eval.py",
            "--mode", "quick-engine",
            "--model-cfg", $modelCfg,
            "--engine", $enginePath,
            "--work-dir", $workDir,
            "--quant", $q,
            "--device", $GPU_DEVICE
        )
        if ($Force) { $dockerArgs += "--force" }
        & docker $dockerArgs
        if ($LASTEXITCODE -ne 0) {
            $quickFails += "$name [$q] quick-engine"
            $exitCode = 1
            if (-not $Full) { continue }
        }

        if (-not $SkipPth) {
            $qpth  = "$workDir/quick_pth.json"
            $qeng  = "$workDir/quick_engine.json"
            $perfP = "$workDir/perf_quick_pth.json"
            $perfE = "$workDir/perf_quick_engine.json"

            & docker @(
                @("run", "--rm") + $DockerTzArgs + @(
                "-v", "${HOST_PROJECT}:/data",
                "-w", "/data",
                $DOCKER_IMAGE,
                "python3", "/data/diff_metrics.py",
                "--mode", "quick",
                "--pth", $qpth,
                "--engine", $qeng,
                "--perf-pth", $perfP,
                "--perf-engine", $perfE,
                "--threshold", $Threshold,
                "--report-dir", $workDir,
                "--report-name", "report_quick.json",
                "--model-name", "$name [$q]"
            ))
            if ($LASTEXITCODE -ne 0) {
                $quickFails += "$name [$q] quick compare"
                $exitCode = 1
            }
        }
    }
}

# ============================================================================
# PHASE 2 — Full mode (only if -Full)
# ============================================================================
if ($Full) {
    foreach ($name in $Models) {
        $m = $modelLookup[$name]
        foreach ($q in $Quant) {
            $outName = "$($m.out)_$q$verSuffix"
            $workDir = "/data/output/$outName"
            $enginePath = "$workDir/$outName.engine"
            $shapeCfg = "/data/deploy_cfgs/$($m.shape)"
            $modelCfg = "/data/model_cfgs/$($m.model)"
            $checkpoint = "/data/pth/$($m.pth)"
            $pthPkl = "$workDir/pth_results.pkl"
            $enginePkl = "$workDir/engine_results.pkl"
            $perfPth = "$workDir/perf_full_pth.json"
            $perfEng = "$workDir/perf_full_engine.json"

            Write-Host "FULL: $name [$q] -> $outName"

            if (-not $SkipPth) {
                $dockerArgs = @(
                    "run", "--gpus", "all", "--rm"
                ) + $DockerTzArgs + @(
                    "-v", "${HOST_PROJECT}:/data",
                    "-w", "/data",
                    $DOCKER_IMAGE,
                    "python3", "/data/run_eval.py",
                    "--mode", "full-pth",
                    "--model-cfg", $modelCfg,
                    "--shape-config", $shapeCfg,
                    "--checkpoint", $checkpoint,
                    "--work-dir", $workDir,
                    "--quant", $q,
                    "--batch-size", $BatchSize,
                    "--device", $GPU_DEVICE
                )
                if ($Force) { $dockerArgs += "--force" }
                & docker $dockerArgs
                if ($LASTEXITCODE -ne 0) {
                    $fullFails += "$name [$q] full-pth"
                    $exitCode = 1
                    continue
                }
            }

            $dockerArgs = @(
                "run", "--gpus", "all", "--rm"
            ) + $DockerTzArgs + @(
                "-v", "${HOST_PROJECT}:/data",
                "-w", "/data",
                $DOCKER_IMAGE,
                "python3", "/data/run_eval.py",
                "--mode", "full-engine",
                "--model-cfg", $modelCfg,
                "--shape-config", $shapeCfg,
                "--engine", $enginePath,
                "--work-dir", $workDir,
                "--quant", $q,
                "--batch-size", $BatchSize,
                "--device", $GPU_DEVICE
            )
            if ($Force) { $dockerArgs += "--force" }
            & docker $dockerArgs
            if ($LASTEXITCODE -ne 0) {
                $fullFails += "$name [$q] full-engine"
                $exitCode = 1
                continue
            }

            if (-not $SkipPth) {
                & docker @(
                    @("run", "--rm") + $DockerTzArgs + @(
                    "-v", "${HOST_PROJECT}:/data",
                    "-w", "/data",
                    $DOCKER_IMAGE,
                    "python3", "/data/diff_metrics.py",
                    "--mode", "full",
                    "--pth", $pthPkl,
                    "--engine", $enginePkl,
                    "--perf-pth", $perfPth,
                    "--perf-engine", $perfEng,
                    "--threshold", $Threshold,
                    "--ap-delta", $ApDelta,
                "--report-dir", $workDir,
                "--report-name", "report_full.json",
                "--model-name", "$name [$q]"
                ))
                if ($LASTEXITCODE -ne 0) {
                    $fullFails += "$name [$q] full compare"
                    $exitCode = 1
                }
            }
        }
    }
}

# ============================================================================
# Report
# ============================================================================
if ($quickFails.Count -gt 0) {
    Write-Host "`nQuick failures:"
    $quickFails | ForEach-Object { Write-Host "  FAIL: $_" }
} else {
    Write-Host "`nQuick: all passed"
}

if ($Full) {
    if ($fullFails.Count -gt 0) {
        Write-Host "`nFull failures:"
        $fullFails | ForEach-Object { Write-Host "  FAIL: $_" }
    } else {
        Write-Host "`nFull: all passed"
    }
}

exit $exitCode
