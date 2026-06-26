#!/usr/bin/env python3
"""Pre-submit checklist: weights, tests, output schema, zip layout."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.submission_pack import (
    MAX_SUBMISSION_BYTES,
    collect_pack_files,
    format_bytes,
    validate_weights_files,
    validate_zip_entry_names,
)

ENTRYPOINT_PATTERN = re.compile(r'ENTRYPOINT\s+\["python3",\s*"solution\.py"\]')
YANDEX_BASE_PATTERN = re.compile(r"FROM\s+cr\.yandex/.+/pytorch/pytorch:")
COPY_ALL_PATTERN = re.compile(r"^\s*COPY\s+\.\s+\.", re.MULTILINE)
IMAGE_NAMES = ("ru-abkhazian-translator:latest", "ru-abkhazian-translator")


def check_dockerfile(root: Path) -> bool:
    print("\n=== Dockerfile ===")
    dockerfile_path = root / "Dockerfile"
    if not dockerfile_path.is_file():
        print("FAIL: Dockerfile not found")
        return False
    content = dockerfile_path.read_text(encoding="utf-8")
    ok = True
    if not YANDEX_BASE_PATTERN.search(content):
        print("FAIL: must use cr.yandex/.../pytorch/pytorch base")
        ok = False
    if "nvidia/cuda:" in content:
        print("FAIL: nvidia/cuda base not allowed on contest")
        ok = False
    if not COPY_ALL_PATTERN.search(content):
        print("FAIL: Dockerfile must use COPY . .")
        ok = False
    if re.search(r"apt-get\s+install\b[^#\n]*\bbuild-essential\b", content):
        print("FAIL: build-essential increases image size")
        ok = False
    if not ENTRYPOINT_PATTERN.search(content):
        print('FAIL: ENTRYPOINT must be ["python3", "solution.py"]')
        ok = False
    if "transformers==5.5.0" not in content:
        print("FAIL: pin transformers==5.5.0")
        ok = False
    if "sentencepiece" not in content:
        print("WARN: sentencepiece not in Dockerfile (required for NLLB)")
    marker = root / "weights" / "model_backend.json"
    if marker.is_file():
        import json

        backend = json.loads(marker.read_text(encoding="utf-8")).get("backend", "unknown")
        print(f"OK: weights backend marker = {backend}")
    if ok:
        print("OK: Dockerfile matches contest template")
    return ok


def run_command(label: str, command: list[str], cwd: Path) -> bool:
    print(f"\n=== {label} ===")
    result = subprocess.run(command, cwd=cwd, check=False)
    if result.returncode != 0:
        print(f"FAILED: {label}", file=sys.stderr)
        return False
    print(f"OK: {label}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=_ROOT)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    failed = False

    print("=== Weights ===")
    weight_errors, weight_warnings = validate_weights_files(root / "weights")
    for warning in weight_warnings:
        print(f"WARN: {warning}")
    if weight_errors:
        for error in weight_errors:
            print(f"FAIL: {error}")
        failed = True
    else:
        model_size = (root / "weights" / "model.safetensors").stat().st_size
        print(f"OK: weights/ ({format_bytes(model_size)} model.safetensors)")

    print("\n=== Package layout (dry) ===")
    files = collect_pack_files(root)
    entry_names = [name for _, name in files]
    layout_errors = validate_zip_entry_names(entry_names)
    if layout_errors:
        for error in layout_errors:
            print(f"FAIL: {error}")
        failed = True
    else:
        total = sum(path.stat().st_size for path, _ in files)
        print(f"OK: {len(files)} files, {format_bytes(total)} uncompressed")

    if not args.skip_tests:
        if not run_command(
            "Unit tests",
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            root,
        ):
            failed = True

    input_path = root / "data" / "example-input.pickle"
    output_path = root / "out" / "output.json"
    if input_path.exists() and output_path.exists():
        if not run_command(
            "Output JSON validation",
            [
                sys.executable,
                "scripts/validate_output.py",
                "--input",
                str(input_path),
                "--output",
                str(output_path),
            ],
            root,
        ):
            failed = True
    else:
        print("\n=== Output JSON ===")
        print("SKIP: run solution locally or docker smoke first")

    if not run_command(
        "package_submission.py --dry-run",
        [sys.executable, "scripts/package_submission.py", "--dry-run"],
        root,
    ):
        failed = True

    if not check_dockerfile(root):
        failed = True

    inspect = None
    for image_name in IMAGE_NAMES:
        inspect = subprocess.run(
            ["docker", "image", "inspect", image_name, "--format", "{{.Size}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if inspect.returncode == 0:
            break
    if inspect is not None and inspect.returncode == 0 and inspect.stdout.strip().isdigit():
        size_bytes = int(inspect.stdout.strip())
        print(f"\n=== Docker image ===\nSize: {format_bytes(size_bytes)}")
        if size_bytes >= MAX_SUBMISSION_BYTES:
            print("WARN: image >= 20 GB")
            failed = True

    print("\n" + "=" * 50)
    if failed:
        print("PREFLIGHT FAILED")
        return 1
    print("PREFLIGHT PASSED")
    print("  python scripts/package_submission.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
