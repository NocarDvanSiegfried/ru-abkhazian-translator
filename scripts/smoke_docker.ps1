# Docker smoke test (Windows PowerShell)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path "weights/model.safetensors")) {
    Write-Error "weights/ not found. Run: python scripts/export_nllb_weights.py"
}

docker build -t ru-abkhazian-translator:latest .
New-Item -ItemType Directory -Force -Path out | Out-Null
if (Test-Path out/docker-smoke.json) { Remove-Item out/docker-smoke.json -Force }

$gpuArgs = @()
if ($env:DOCKER_SMOKE_GPU -eq "1") {
    $gpuArgs = @("--gpus", "all")
}

docker run --rm @gpuArgs `
    -v "${Root}/data/example-input.pickle:/workspace/input.pickle" `
    -v "${Root}/out:/workspace/out" `
    ru-abkhazian-translator --backend nllb --limit 5 --output /workspace/out/docker-smoke.json

python scripts/validate_output.py `
    --input data/example-input.pickle `
    --output out/docker-smoke.json

Write-Host "Docker smoke OK"
