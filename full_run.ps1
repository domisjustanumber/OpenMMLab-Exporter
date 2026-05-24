# Full RTMDet/RTMW model export pipeline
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

$timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
"========================================" | Out-File $LogPath
"RTMDet/RTMW Full Pipeline" | Out-File $LogPath -Append
"Start: $timestamp" | Out-File $LogPath -Append
"Quant: $($Quant -join ', ')" | Out-File $LogPath -Append
"========================================" | Out-File $LogPath -Append

function Write-Log {
    param([string]$Message)
    $ts = Get-Date -Format "HH:mm:ss"
    "$ts  $Message" | Tee-Object -FilePath $LogPath -Append
}

if (-not $SkipBuild) {
    Write-Log "Building Docker image: $ImageName"
    docker build -t $ImageName "$ProjectRoot\mmdeploy-convert" *>&1 | Tee-Object -FilePath "$env:TEMP\docker_build.log"
    if ($LASTEXITCODE -ne 0) {
        Write-Log "ERROR: Docker build failed (exit $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
    Write-Log "Docker build complete"
}

if ($BuildOnly) {
    Write-Log "Build-only mode - exiting"
    exit 0
}

Write-Log "Starting pipeline: convert + full eval + reference ONNX"
Write-Log "Output: $OutputDir"
Write-Log ""

$runArgs = @("run", "--gpus", "all", "--rm", "-v", "${OutputDir}:/data/output")
Write-Log "Command: docker $($runArgs -join ' ') $ImageName all --quant $($Quant -join ' ') --full-eval --reference-onnx --continue-on-error"

& docker @runArgs $ImageName all --quant $Quant --full-eval --reference-onnx --continue-on-error *>&1 | ForEach-Object {
    $_ | Tee-Object -FilePath $LogPath -Append
}
$exitCode = $LASTEXITCODE

$endStamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
$elapsed = (Get-Date) - (Get-Date $timestamp)
Write-Log ""
Write-Log "Pipeline complete: $endStamp"
Write-Log "Elapsed: $($elapsed.Hours)h $($elapsed.Minutes)m $($elapsed.Seconds)s"
Write-Log "Exit code: $exitCode"
Write-Log "Output: $OutputDir"
Write-Log "Log: $LogPath"

exit $exitCode
