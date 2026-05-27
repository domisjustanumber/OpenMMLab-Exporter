param(
    [string]$SampleImage = "/data/data/coco/val2017/000000000139.jpg",
    [string]$Version = "",
    [string]$BatchSize = "1",
    [switch]$UseComparisonSamples
)

$PROJECT_DIR = $PSScriptRoot
$DOCKER_IMAGE = "mmdeploy-custom"
$GPU_DEVICE = "cuda:0"

$HOST_PROJECT = $PROJECT_DIR
$HOST_CALIB_CACHE = Join-Path $PROJECT_DIR "calib_cache"

. (Join-Path $PSScriptRoot "docker-tz.ps1")
$DockerTzArgs = Get-DockerRunTimezoneArgs

$verSuffix = if ($Version) { "_$Version" } else { "" }

New-Item -ItemType Directory -Path $HOST_CALIB_CACHE -Force | Out-Null

if ($UseComparisonSamples) {
    $cmpAnn = Join-Path $PROJECT_DIR "data\comparison_samples\annotations.json"
    if (-not (Test-Path $cmpAnn)) {
        Write-Host "ERROR: Comparison samples not found — run select_comparison_samples.ps1 first"
        exit 1
    }
}

$models = Get-Content "$PROJECT_DIR\models.json" | ConvertFrom-Json

Write-Host "=== INT8 Calibration Data Generator ==="
if ($UseComparisonSamples) {
    Write-Host "Using data/comparison_samples/ (200 images)"
} else {
    Write-Host "Using full val_dataloader from data/coco/val2017/"
}
Write-Host ""

foreach ($m in $models) {
    $shapeCfg = "/data/deploy_cfgs/$($m.shape)"
    $modelCfg = "/data/model_cfgs/$($m.model)"
    $checkpoint = "/data/pth/$($m.pth)"
    $outDir = "$($m.out)_int8$verSuffix"
    $workDir = "/data/output/$outDir"
    $cacheName = "$($m.out)_int8$verSuffix"

    Write-Host "`n========================================"
    Write-Host "Generating calib for $($m.name) -> $outDir"
    Write-Host "========================================"

    $dockerArgs = @(
        "run", "--gpus", "all", "--rm"
    ) + $DockerTzArgs + @(
        "-v", "${HOST_PROJECT}:/data",
        "-w", "/data",
        $DOCKER_IMAGE,
        "python3", "/data/generate_calib.py",
        "--shape-config", $shapeCfg,
        "--model-cfg", $modelCfg,
        "--checkpoint", $checkpoint,
        "--sample-img", $SampleImage,
        "--work-dir", $workDir,
        "--device", $GPU_DEVICE,
        "--log-level", "INFO",
        "--batch-size", $BatchSize,
        "--cache-name", $cacheName
    )
    if ($UseComparisonSamples) {
        $dockerArgs += "--use-comparison-samples"
    }

    & docker $dockerArgs

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Calibration generation failed for $($m.name)"
        exit $LASTEXITCODE
    }
}

Write-Host "`n=== Done ==="
Write-Host "Calibration files saved to calib_cache/"
Write-Host "Now run: .\convert.ps1 -Quant int8   to build INT8 engines"
