"""Print the language / task / mode distribution of a JSONL dataset file.

Usage:
    python scripts/dataset_report.py data/raw/pilot_batch_01.jsonl
    python scripts/dataset_report.py data/raw/pilot_batch_01.jsonl --grid   # vs. 300-example plan
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from studymate.data import load_jsonl  # noqa: E402
from studymate.data.report import grid_gaps, summarize  # noqa: E402
from studymate.data.schema import DIFFICULTIES, LANGUAGES, MODES, TASK_TYPES  # noqa: E402


def _row(label: str, counter, keys) -> str:
    return f"{label:<12}" + "".join(f"{k}={counter.get(k, 0):<4}" for k in keys)


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    records = load_jsonl(args[0])
    s = summarize(records)
    print(f"Total records : {s['total']}   reviewed: {s['reviewed']}")
    print(_row("Language", s["language"], LANGUAGES))
    print(_row("Task", s["task_type"], TASK_TYPES))
    print(_row("Mode", s["mode"], MODES))
    print(_row("Difficulty", s["difficulty"], DIFFICULTIES))
    print("Exam style   " + ", ".join(f"{k}={v}" for k, v in sorted(s["exam_style"].items())))
    print("Subject      " + ", ".join(f"{k}={v}" for k, v in sorted(s["subject"].items())))
    print(f"Grounded     {s['grounded']} of qa/mcq/explain records have a passage")
    print("\nLanguage x task x mode (study/competitive):")
    cells = s["language_task_mode"]
    header = "lang  " + "".join(f"{t:<14}" for t in TASK_TYPES)
    print(header)
    for lang in LANGUAGES:
        row = f"{lang:<6}"
        for task in TASK_TYPES:
            row += f"{cells.get((lang, task, 'study'), 0)}/{cells.get((lang, task, 'competitive'), 0)}".ljust(14)
        print(row)
    if "--grid" in argv:
        print("\nGap to the 300-example plan (have/target):")
        for lang, task, mode, have, target in grid_gaps(records):
            print(f"  {lang} {task:<9} {mode:<12} {have}/{target}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
