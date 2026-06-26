"""Detect contest weights backend from config.json."""

from __future__ import annotations

import json
from pathlib import Path

BACKEND_NLLB = "nllb"
BACKEND_GEMMA = "gemma"


def read_model_config(weights_dir: Path) -> dict:
    config_path = weights_dir / "config.json"
    if not config_path.is_file():
        return {}
    with config_path.open(encoding="utf-8") as file:
        return json.load(file)


def detect_backend(weights_dir: Path) -> str:
    marker = weights_dir / "model_backend.json"
    if marker.is_file():
        with marker.open(encoding="utf-8") as file:
            payload = json.load(file)
        backend = str(payload.get("backend", "")).lower()
        if backend in {BACKEND_NLLB, BACKEND_GEMMA}:
            return backend

    config = read_model_config(weights_dir)
    model_type = str(config.get("model_type", "")).lower()
    architectures = [str(name).lower() for name in config.get("architectures", [])]

    nllb_markers = ("m2m_100", "nllb", "mbart")
    if any(marker in model_type for marker in nllb_markers):
        return BACKEND_NLLB
    if any(any(marker in arch for marker in nllb_markers) for arch in architectures):
        return BACKEND_NLLB

    return BACKEND_GEMMA
