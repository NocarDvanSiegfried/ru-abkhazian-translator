import json
import os
import pickle
import shutil
from pathlib import Path
from typing import Any


def remove_tree_or_junction(path: Path) -> None:
    """Remove a directory tree or Windows junction/symlink without touching the target."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_file() or path.is_symlink():
        path.unlink(missing_ok=True)
        return
    if os.name == "nt" and hasattr(os.path, "isjunction") and os.path.isjunction(path):
        path.unlink()
        return
    try:
        shutil.rmtree(path)
    except OSError:
        path.unlink(missing_ok=True)


def load_input_items(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as file:
        payload = pickle.load(file)
    if not isinstance(payload, list):
        raise ValueError(f"Expected list in {path}, got {type(payload).__name__}")
    return payload


def write_output_items(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(items, file, ensure_ascii=False)


def validate_input_items(items: list[dict[str, Any]]) -> None:
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Item {index} must be a dict")
        if "rid" not in item or "src" not in item:
            raise ValueError(f"Item {index} must contain 'rid' and 'src'")
        if not isinstance(item["rid"], int):
            raise ValueError(f"Item {index} field 'rid' must be int")
        if not isinstance(item["src"], str):
            raise ValueError(f"Item {index} field 'src' must be str")


def validate_output_items(
    output_items: list[dict[str, Any]],
    input_items: list[dict[str, Any]],
) -> None:
    input_rids = {item["rid"] for item in input_items}
    output_rids = {item["rid"] for item in output_items}
    if input_rids != output_rids:
        missing = sorted(input_rids - output_rids)
        extra = sorted(output_rids - input_rids)
        raise ValueError(f"rid mismatch. missing={missing}, extra={extra}")
    for index, item in enumerate(output_items):
        if not isinstance(item.get("translation"), str):
            raise ValueError(f"Output item {index} must contain string 'translation'")
