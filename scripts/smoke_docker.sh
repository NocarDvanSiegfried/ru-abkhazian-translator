#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -f weights/model.safetensors ]]; then
  echo "weights/ not found. Run: python download_weights.py" >&2
  exit 1
fi

docker build -t ru-abkhazian-translator .
mkdir -p out
: > out/output.json

docker run --rm --gpus all \
  -v "$ROOT/data/example-input.pickle:/workspace/input.pickle" \
  -v "$ROOT/out/output.json:/workspace/output.json" \
  ru-abkhazian-translator --limit 1 --no-refine

cat out/output.json
