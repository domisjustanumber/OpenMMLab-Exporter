param(
    [ValidateSet("fp32","fp16","int8")]
    [string[]]$Quant = @("fp32"),
    [string]$BatchSize = "1",
    [string]$SampleImage = "/data/data/coco/val2017/000000000139.jpg",
    [string]$Version = "",
    [switch]$Eval,
    [switch]$FullEval,
    [float]$EvalThreshold = 1.0,
    [float]$EvalApDelta = 0.02
)

$PROJECT_DIR = $PSScriptRoot
$DOCKER_IMAGE = "mmdeploy-custom"
$GPU_DEVICE = "cuda:0"

$HOST_PROJECT = $PROJECT_DIR
$HOST_OUTPUT = Join-Path $PROJECT_DIR "output"
$HOST_CALIB_CACHE = Join-Path $PROJECT_DIR "calib_cache"

. (Join-Path $PSScriptRoot "docker-tz.ps1")
$DockerTz = Get-DockerTimezone

$verSuffix = if ($Version) { "_$Version" } else { "" }

New-Item -ItemType Directory -Path $HOST_OUTPUT -Force | Out-Null
New-Item -ItemType Directory -Path $HOST_CALIB_CACHE -Force | Out-Null

$models = Get-Content "$PROJECT_DIR\models.json" | ConvertFrom-Json

foreach ($m in $models) {
    foreach ($q in $Quant) {
        $outName = "$($m.out)_$q$verSuffix"
        $shapeCfg = "/data/deploy_cfgs/$($m.shape)"
        $modelCfg = "/data/model_cfgs/$($m.model)"
        $checkpoint = "/data/pth/$($m.pth)"
        $outDir = "/data/output/$outName"

        Write-Host "`n========================================"
        Write-Host "$($m.name) [$q] -> $outName"
        Write-Host "========================================"

        $outHostDir = Join-Path $HOST_OUTPUT $outName
        New-Item -ItemType Directory -Path $outHostDir -Force | Out-Null

        if ($q -eq "int8") {
            $calibModelName = "$($m.out)_int8$verSuffix"
            $cachedCalib = Join-Path $HOST_CALIB_CACHE $calibModelName "calib_data.h5"
            $targetCalib = Join-Path $outHostDir "calib_data.h5"
            if (Test-Path -LiteralPath $cachedCalib) {
                Copy-Item -LiteralPath $cachedCalib -Destination $targetCalib -Force
                Write-Host "  Using cached calib: $cachedCalib"
            } else {
                Write-Host "ERROR: No cached calib found at $cachedCalib"
                Write-Host "Run generate_calib.ps1 first to generate calibration data."
                exit 1
            }
        }

        docker run --gpus all --rm `
            -e "TZ=$DockerTz" `
            -v "${HOST_PROJECT}:/data" `
            -w /data `
            $DOCKER_IMAGE `
            python3 /data/run_deploy.py `
            --quant $q `
            --batch-size $BatchSize `
            --shape-config $shapeCfg `
            --model-cfg $modelCfg `
            --checkpoint $checkpoint `
            --sample-img $SampleImage `
            --work-dir $outDir `
            --device $GPU_DEVICE `
            --log-level INFO
    }
}

if ($Eval) {
    $modelNames = $models | ForEach-Object { $_.name }
    Write-Host "`n=== Running post-conversion evaluation ==="

    $quickArgs = @("-Models") + $modelNames + @("-Quant") + $Quant + @("-Threshold", $EvalThreshold)
    if ($Version) { $quickArgs += @("-Version", $Version) }
    & "$PROJECT_DIR\eval.ps1" @quickArgs

    if ($FullEval) {
        $fullArgs = @("-Models") + $modelNames + @("-Quant") + $Quant + @("-Full", "-Threshold", $EvalThreshold, "-ApDelta", $EvalApDelta)
        if ($Version) { $fullArgs += @("-Version", $Version) }
        & "$PROJECT_DIR\eval.ps1" @fullArgs
    }
}
