"""Contest zip packaging rules (flat layout, size limits, weight files)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

REQUIRED_TOP_LEVEL = frozenset({"Dockerfile", "solution.py", "weights"})

# Gemma contest template files.
GEMMA_REQUIRED_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "model.safetensors",
)

# NLLB fine-tuned export (sentencepiece + safetensors).
NLLB_REQUIRED_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
)

INCLUDE_FILES = ("Dockerfile", "solution.py")
INCLUDE_DIRS = ("src", "weights")

EXCLUDE_PATH_PARTS = (".cache", "__pycache__", ".git", ".playwright-mcp", "__MACOSX")

MAX_SUBMISSION_BYTES = 20 * 1024**3
LARGE_WEIGHTS_BYTES = 9_800_000_000
NLLB_EXPECTED_MAX_BYTES = 3_500_000_000


def should_exclude_pack_path(relative_path: str) -> bool:
    normalized = relative_path.replace("\\", "/")
    parts = normalized.split("/")
    return any(part in EXCLUDE_PATH_PARTS for part in parts)


def collect_pack_files(root: Path) -> list[tuple[Path, str]]:
    collected: list[tuple[Path, str]] = []

    for name in INCLUDE_FILES:
        path = root / name
        if path.is_file():
            archive_name = path.relative_to(root).as_posix()
            if not should_exclude_pack_path(archive_name):
                collected.append((path, archive_name))

    for dir_name in INCLUDE_DIRS:
        base = root / dir_name
        if not base.exists():
            continue
        for child in sorted(base.rglob("*")):
            if not child.is_file():
                continue
            archive_name = child.relative_to(root).as_posix()
            if should_exclude_pack_path(archive_name):
                continue
            collected.append((child, archive_name))

    return collected


NLLB_EXPORT_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
)


def export_nllb_weights_dir(source: Path, destination: Path, *, marker_extra: dict | None = None) -> None:
    """Copy only inference-ready NLLB files (no optimizer/checkpoint subdirs)."""
    from src.io_utils import remove_tree_or_junction

    destination.mkdir(parents=True, exist_ok=True)
    for child in destination.iterdir():
        remove_tree_or_junction(child)

    for name in NLLB_EXPORT_FILES:
        src = source / name
        if src.is_file():
            shutil.copy2(src, destination / name)

    for pattern in ("*.spm", "sentencepiece.bpe.model"):
        for src in source.glob(pattern):
            if src.is_file():
                shutil.copy2(src, destination / src.name)

    marker = {"backend": "nllb", "source": str(source.resolve())}
    if marker_extra:
        marker.update(marker_extra)
    with (destination / "model_backend.json").open("w", encoding="utf-8") as file:
        json.dump(marker, file, ensure_ascii=False, indent=2)


def detect_weights_backend(weights_dir: Path) -> str:
    marker = weights_dir / "model_backend.json"
    if marker.is_file():
        with marker.open(encoding="utf-8") as file:
            payload = json.load(file)
        return str(payload.get("backend", "unknown"))

    config_path = weights_dir / "config.json"
    if not config_path.is_file():
        return "unknown"
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    model_type = str(config.get("model_type", "")).lower()
    if "m2m" in model_type:
        return "nllb"
    if (weights_dir / "processor_config.json").is_file():
        return "gemma"
    return "unknown"


def validate_weights_files(weights_dir: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not weights_dir.is_dir():
        return [f"weights/ directory not found: {weights_dir}"], warnings

    backend = detect_weights_backend(weights_dir)
    required = NLLB_REQUIRED_FILES if backend == "nllb" else GEMMA_REQUIRED_FILES

    for name in required:
        path = weights_dir / name
        if not path.is_file():
            errors.append(f"Missing required weight file: weights/{name}")

    model_path = weights_dir / "model.safetensors"
    if model_path.is_file() and model_path.stat().st_size < 500_000_000 and backend == "nllb":
        errors.append("weights/model.safetensors looks too small for NLLB (< 500 MB)")
    if model_path.is_file() and model_path.stat().st_size < 1_000_000_000 and backend == "gemma":
        errors.append("weights/model.safetensors looks too small for Gemma (< 1 GB)")
    if model_path.is_file() and model_path.stat().st_size > LARGE_WEIGHTS_BYTES:
        warnings.append(
            "weights/model.safetensors > 9.8 GB — verify docker image stays under 20 GB"
        )
    if backend == "nllb" and model_path.is_file():
        size = model_path.stat().st_size
        if size > NLLB_EXPECTED_MAX_BYTES:
            warnings.append(f"NLLB weights unusually large: {size / 1e9:.2f} GB")

    spm_candidates = list(weights_dir.glob("*.spm")) + list(weights_dir.glob("sentencepiece*"))
    if backend == "nllb" and not spm_candidates:
        warnings.append("No sentencepiece model file in weights/ (tokenizer.json may still work)")

    return errors, warnings


def validate_zip_entry_names(entry_names: list[str]) -> list[str]:
    errors: list[str] = []
    if not entry_names:
        return ["Zip archive is empty"]

    normalized = [name.replace("\\", "/") for name in entry_names]
    top_levels = {name.split("/")[0] for name in normalized}

    missing = sorted(REQUIRED_TOP_LEVEL - top_levels)
    if missing:
        errors.append(f"Missing required top-level entries: {', '.join(missing)}")

    segments = [name.split("/") for name in normalized if name.endswith("Dockerfile")]
    for parts in segments:
        if len(parts) >= 3 and parts[0] == parts[1]:
            errors.append(
                "Double folder wrapper detected (e.g. my-solution/my-solution/...). "
                "Re-pack the contents of the inner folder, not the folder itself."
            )
            break

    return errors


def format_bytes(num_bytes: int) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{num_bytes} B"
