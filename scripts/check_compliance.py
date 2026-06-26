#!/usr/bin/env python3
"""Print compliance matrix for zadanie.md and plan.md."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
DOC = _ROOT / "data" / "COMPLIANCE.md"


def _configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def main() -> None:
    _configure_stdout()
    if DOC.is_file():
        print(DOC.read_text(encoding="utf-8"))
    else:
        print("Missing data/COMPLIANCE.md")

    result = subprocess.run(
        [sys.executable, "-m", "unittest", "tests.test_zadanie_compliance", "-v"],
        cwd=_ROOT,
        check=False,
    )
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
