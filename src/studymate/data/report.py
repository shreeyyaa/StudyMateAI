"""Distribution summary for a set of records, compared with the approved plan grid."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from .schema import (
    DIFFICULTIES,
    LANGUAGES,
    MODES,
    PLAN_PER_LANGUAGE,
    TASK_TYPES,
)
from .validation import is_grounded


def summarize(records: Iterable[dict]) -> dict:
    """Counts by language, task, mode, difficulty, exam style, subject, grounding, answers."""
    records = list(records)
    return {
        "total": len(records),
        "language": Counter(r["language"] for r in records),
        "task_type": Counter(r["task_type"] for r in records),
        "mode": Counter(r["mode"] for r in records),
        "difficulty": Counter(r["difficulty"] for r in records),
        "exam_style": Counter(r["exam_style"] for r in records),
        "subject": Counter(r["id"].split("-")[2] for r in records),
        "language_task_mode": Counter(
            (r["language"], r["task_type"], r["mode"]) for r in records
        ),
        "grounded": sum(
            is_grounded(r) for r in records if r["task_type"] in ("qa", "mcq", "explain")
        ),
        "reviewed": sum(r.get("reviewed") is True for r in records),
    }


def grid_gaps(records: Iterable[dict]) -> list[tuple[str, str, str, int, int]]:
    """Cells of the 300-example plan grid: (language, task, mode, have, target)."""
    cells = summarize(records)["language_task_mode"]
    return [
        (lang, task, mode, cells.get((lang, task, mode), 0), PLAN_PER_LANGUAGE[task][mode])
        for lang in LANGUAGES
        for task in TASK_TYPES
        for mode in MODES
    ]


__all__ = ["summarize", "grid_gaps", "DIFFICULTIES"]
