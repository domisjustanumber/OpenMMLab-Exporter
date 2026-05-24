# Full RTMDet/RTMW model export pipeline
# Builds Docker image, converts all models, runs full eval + reference ONNX eval
# Output: logs to full_run.log, engines to mmdeploy-convert/output/

param(
    [string]$ImageName = "mmlabs-model-exporter",
    [string[]]$Quant = @("fp32", "fp16"),
    [string]$LogFile = "full_run.log",
    [switch]$BuildOnly,
    [switch]$SkipBuild
)

$ProjectRoot = $PSScriptRoot
$OutputDir = Join-Path $ProjectRoot "mmdeploy-convert\output"
$LogPath = Join-Path $ProjectRoot $LogFile

# Start log
$timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
@"
========================================
RTMDet/RTMW Full Pipeline
Start: $timestamp
Quant: $($Quant -join ', ')
========================================
"@ | Out-File $LogPath

function Write-Log {
    param([string]$Message)
    $ts = Get-Date -Format "HH:mm:ss"
    "$ts  $Message" | Tee-Object -FilePath $LogPath -Append
}

# ---- Build Docker image ----
if (-not $SkipBuild) {
    Write-Log "Building Docker image: $ImageName"
    $dockerfile = Join-Path $ProjectRoot "mmdeploy-convert\Dockerfile"
    $buildLog = Join-Path $env:TEMP "docker_build.log"

    docker build -t $ImageName (Join-Path $ProjectRoot "mmdeploy-convert") *>&1 | Tee-Object -FilePath $buildLog
    if ($LASTEXITCODE -ne 0) {
        Write-Log "ERROR: Docker build failed (exit $LASTEXITCODE). See $buildLog"
        exit $LASTEXITCODE
    }
    Write-Log "Docker build complete"
}

if ($BuildOnly) {
    Write-Log "Build-only mode — exiting"
    exit 0
}

# ---- Run full pipeline ----
Write-Log "Starting full pipeline: calib -> convert -> eval -> reference ONNX"
Write-Log "Output directory: $OutputDir"
Write-Log ""

$runArgs = @(
    "run", "--gpus", "all", "--rm",
    "-v", "${OutputDir}:/data/output"
)

# Merge output + log
$fullCmd = "docker $($runArgs -join ' ') $ImageName all --quant $($Quant -join ' ') --full-eval --reference-onnx --continue-on-error"
Write-Log "Command: $fullCmd"

& docker @runArgs $ImageName all --quant $Quant --full-eval --reference-onnx --continue-on-error *>&1 | ForEach-Object {
    $_ | Tee-Object -FilePath $LogPath -Append
}
$exitCode = $LASTEXITCODE

# ---- Summary ----
$endStamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
$elapsed = (Get-Date) - (Get-Date $timestamp)
Write-Log ""
Write-Log "========================================"
Write-Log "Pipeline complete: $endStamp"
Write-Log "Elapsed: $($elapsed.Hours)h $($elapsed.Minutes)m $($elapsed.Seconds)s"
Write-Log "Exit code: $exitCode"
Write-Log "Output: $OutputDir"
Write-Log "Log: $LogPath"
Write-Log "========================================"

exit $exitCode
