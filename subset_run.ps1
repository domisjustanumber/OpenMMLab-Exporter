# Subset run: rtmdet_nano + rtmw-m — fp32/fp16 convert + quick eval + summary
param(
    [string]$ImageName = "mmlabs-model-exporter:latest",
    [string]$LogFile = "subset_run.log",
    [switch]$SkipConvert
)

$ProjectRoot = $PSScriptRoot
$ConvertDir = Join-Path $ProjectRoot "mmdeploy-convert"
$OutputDir = Join-Path $ProjectRoot "output"
$RefOnnxDir = Join-Path $ConvertDir "reference_onnx"
$LogPath = Join-Path $ProjectRoot $LogFile
. (Join-Path $ConvertDir "docker-tz.ps1")
$DockerTz = Get-DockerTimezone
$Models = @("rtmdet_nano", "rtmw-m")
$Quants = @("fp32", "fp16")

function Write-Log {
    param([string]$Message)
    $ts = Get-Date -Format "HH:mm:ss"
    "$ts  $Message" | Tee-Object -FilePath $LogPath -Append
}

$runArgs = @(
    "run", "--gpus", "all", "--rm",
    "-e", "TZ=$DockerTz",
    "-v", "${OutputDir}:/data/output",
    "-v", "${RefOnnxDir}:/data/reference_onnx"
)

"========================================" | Out-File $LogPath
"Subset: $($Models -join ', ') | $($Quants -join ', ') | quick eval" | Out-File $LogPath -Append
"Start: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File $LogPath -Append
"========================================" | Out-File $LogPath -Append

if (-not $SkipConvert) {
    Write-Log "Phase 1: convert (fp32/fp16)"
    $convertCmd = @($runArgs) + $ImageName, "--dev-output-dir", "/data/output",
        "convert", "--model", $Models, "--quant", $Quants, "--force"
    & docker @convertCmd *>&1 | ForEach-Object { $_ | Tee-Object -FilePath $LogPath -Append }
    if ($LASTEXITCODE -ne 0) {
        Write-Log "WARN: convert exited $LASTEXITCODE (continuing to eval)"
    }
} else {
    Write-Log "Skipping convert (-SkipConvert)"
}

Write-Log "Phase 2: eval (quick pth/engine stats)"
$evalCmd = @($runArgs) + $ImageName, "--dev-output-dir", "/data/output",
    "eval", "--model", $Models, "--quant", $Quants, "--force"
& docker @evalCmd *>&1 | ForEach-Object { $_ | Tee-Object -FilePath $LogPath -Append }
Write-Log "Phase 3: host report JSON/HTML + summary (uses latest mmdeploy-convert scripts)"
Push-Location $ConvertDir
python reference_onnx_report.py --work-dir (Join-Path $OutputDir "reference_onnx/rtmdet_nano_320-8xb32_coco-person") --model-name rtmdet_nano 2>&1 | Tee-Object -FilePath $LogPath -Append
python reference_onnx_report.py --work-dir (Join-Path $OutputDir "reference_onnx/rtmw-m_256x192") --model-name rtmw-m 2>&1 | Tee-Object -FilePath $LogPath -Append
foreach ($job in @(
    @{dir="rtmdet_nano_320_fp32_b1"; name="rtmdet_nano [fp32]"},
    @{dir="rtmdet_nano_320_fp16_b1"; name="rtmdet_nano [fp16]"},
    @{dir="rtmw-m_256x192_fp32_b1"; name="rtmw-m [fp32]"},
    @{dir="rtmw-m_256x192_fp16_b1"; name="rtmw-m [fp16]"}
)) {
    $wd = Join-Path $OutputDir $job.dir
    if (-not (Test-Path (Join-Path $wd "quick_pth.json"))) { continue }
    python diff_metrics.py --mode quick `
        --pth (Join-Path $wd "quick_pth.json") `
        --engine (Join-Path $wd "quick_engine.json") `
        --perf-pth (Join-Path $wd "perf_quick_pth.json") `
        --perf-engine (Join-Path $wd "perf_quick_engine.json") `
        --threshold 1.0 --report-dir $wd --report-name report_quick.json `
        --model-name $job.name 2>&1 | Tee-Object -FilePath $LogPath -Append
}
python summary.py --output-dir $OutputDir 2>&1 | Tee-Object -FilePath $LogPath -Append
Pop-Location

Write-Log "Done. Log: $LogPath"
Write-Log "Summary: latest output/summary_*.html"
