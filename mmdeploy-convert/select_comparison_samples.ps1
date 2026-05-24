$PROJECT_DIR = $PSScriptRoot

Write-Host "=== Comparison Sample Selector ==="
Write-Host "Selects 200 stratified images from data/coco/val2017/"
Write-Host ""

python3 "$PROJECT_DIR\select_comparison_samples.py"

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Sample selection failed"
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Done. Samples in data/comparison_samples/"
