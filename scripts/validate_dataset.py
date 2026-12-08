"""Validate one or more JSONL dataset files.

Usage:
    python scripts/validate_dataset.py data/samples/sample_train.jsonl
Flags:
    --final   also require reviewed: true + source_ref and enforce dataset-level
              distribution checks as errors (use for train/val files only)
Exit code 0 = all files valid, 1 = validation errors, 2 = unreadable file.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from studymate.data import validate_file  # noqa: E402


def main(argv: list[str]) -> int:
    final = "--final" in argv
    argv = [a for a in argv if a != "--final"]
    if not argv:
        print(__doc__)
        return 2
    exit_code = 0
    for arg in argv:
        try:
            report = validate_file(arg, final=final)
        except (OSError, ValueError) as exc:
            print(f"{arg}: {exc}")
            return 2
        print(f"{arg}: {report.summary()}")
        for line in report.errors:
            print(f"  ERROR   {line}")
        for line in report.warnings:
            print(f"  WARNING {line}")
        if not report.ok:
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
