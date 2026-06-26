#!/usr/bin/env python3
"""Build submission.zip with flat layout (Dockerfile, solution.py, weights/)."""

from __future__ import annotations

import argparse
import sys
import zipfile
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Build contest submission.zip")
    parser.add_argument("--root", type=Path, default=_ROOT)
    parser.add_argument("--output", type=Path, default=Path("submission.zip"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()

    weight_errors, weight_warnings = validate_weights_files(root / "weights")
    for warning in weight_warnings:
        print(f"WARNING: {warning}")
    if weight_errors:
        for error in weight_errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    files = collect_pack_files(root)
    if not files:
        print("ERROR: No files to package.", file=sys.stderr)
        return 1

    entry_names = [archive_name for _, archive_name in files]
    layout_errors = validate_zip_entry_names(entry_names)
    if layout_errors:
        for error in layout_errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    total_bytes = sum(path.stat().st_size for path, _ in files)
    print(f"Files to pack: {len(files)}")
    print(f"Uncompressed total: {format_bytes(total_bytes)}")
    if total_bytes > MAX_SUBMISSION_BYTES:
        print(
            f"WARNING: Uncompressed size exceeds {format_bytes(MAX_SUBMISSION_BYTES)}",
            file=sys.stderr,
        )

    if args.dry_run:
        print("\nTop-level entries:")
        for name in sorted({name.split("/")[0] for name in entry_names}):
            print(f"  - {name}")
        print("\nDry run OK — layout valid.")
        return 0

    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, archive_name in files:
            archive.write(path, archive_name)

    zip_size = args.output.stat().st_size
    print(f"\nCreated {args.output.resolve()}")
    print(f"Zip size: {format_bytes(zip_size)}")
    if zip_size > MAX_SUBMISSION_BYTES:
        print(
            f"ERROR: Zip exceeds contest limit ({format_bytes(MAX_SUBMISSION_BYTES)}).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
