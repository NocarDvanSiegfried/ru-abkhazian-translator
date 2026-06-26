# Local smoke (no Docker): NLLB solution on example input
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path "weights/model.safetensors")) {
    Write-Error "weights/ missing. Run: python scripts/export_nllb_weights.py"
}

New-Item -ItemType Directory -Force -Path out | Out-Null
python solution.py `
    --backend nllb `
    --input data/example-input.pickle `
    --output out/output.json `
    --limit 5

python scripts/validate_output.py `
    --input data/example-input.pickle `
    --output out/output.json

Write-Host "Local smoke OK"
