# Full NLLB fine-tune on GPU (L4/A100). Run from repo root after prepare-parallel.
# Requires: pip install -r requirements-train.txt

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot/..

python -c "import torch; assert torch.cuda.is_available(), 'CUDA required for full fine-tune'"

python scripts/train_nllb.py `
  --epochs 3 `
  --batch-size 8 `
  --skip-eval `
  --export-weights

Write-Host "Done. Run: make eval-nllb-dev && make package"
