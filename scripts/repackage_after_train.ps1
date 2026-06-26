# Re-export weights and rebuild submission.zip after GPU fine-tune
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

python scripts/export_nllb_weights.py
python scripts/preflight_submission.py
python scripts/package_submission.py
Write-Host "submission.zip ready for contest.yandex.ru"
