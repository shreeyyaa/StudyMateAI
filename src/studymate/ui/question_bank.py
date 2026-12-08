"""Draft MCQ bank and mock-test logic for the Competitive Exams preview.

Questions are read (read-only) from the project's dataset files. All of them are `reviewed: false` drafts: the UI
labels them as draft/unreviewed and uses them only to demonstrate the mock-test interface and scoring.
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCES = [ROOT / "data" / "processed" / "train.jsonl", ROOT / "data" / "processed" / "val.jsonl"]
FALLBACK_SOURCES = [ROOT / "data" / "samples" / "sample_train.jsonl"]

LETTERS = ("A", "B", "C", "D")
SUBJECTS = {"polity": "Polity", "history": "History", "geography": "Geography", "economy": "Economy",
            "science": "Science", "environment": "Environment"}
EXAMS = {"UPSC Prelims": "UPSC", "MPSC Rajyaseva": "MPSC", "SSC CGL": "SSC CGL", "Banking": "Banking", "RRB": "RRB"}
LANGUAGES = {"en": "English", "hi": "Hindi", "mr": "Marathi"}

_OPTION_RE = re.compile(r"^([A-D])\)\s*(\S.*)$", re.M)
_QUESTION_RE = re.compile(r"^Question:\s*(.+?)(?=^[A-D]\))", re.M | re.S)
_CORRECT_RE = re.compile(r"^Correct Answer:\s*([A-D])\s*$", re.M)
_EXPLAIN_RE = re.compile(r"^Explanation:\s*(.+)\Z", re.M | re.S)


@dataclass(frozen=True)
class MCQ:
    id: str
    language: str
    subject: str          # key of SUBJECTS (from the record id), or "other"
    difficulty: str
    exam_style: str
    question: str
    options: tuple        # ((letter, text), ...)
    answer: str
    explanation: str
    reviewed: bool
    passage: str = ""     # source passage for passage-based questions ("According to the passage…")


def parse_mcq(record: dict) -> MCQ | None:
    """Parse a dataset record into an MCQ; returns None if it is not a well-formed 4-option MCQ."""
    if record.get("task_type") != "mcq":
        return None
    out = record.get("output", "")
    q, corr, expl = _QUESTION_RE.search(out), _CORRECT_RE.findall(out), _EXPLAIN_RE.search(out)
    opts = _OPTION_RE.findall(out)
    if not q or len(corr) != 1 or [o[0] for o in opts] != list(LETTERS):
        return None
    parts = record.get("id", "").split("-")
    subject = parts[2] if len(parts) >= 4 and parts[2] in SUBJECTS else "other"
    inp = (record.get("input") or "").strip()
    passage = inp[len("Passage:"):].strip() if inp.startswith("Passage:") else ""
    return MCQ(id=record["id"], language=record.get("language", "en"), subject=subject,
               difficulty=record.get("difficulty", ""), exam_style=record.get("exam_style", ""),
               question=q.group(1).strip(), options=tuple((l, t.strip()) for l, t in opts), answer=corr[0],
               explanation=expl.group(1).strip() if expl else "", reviewed=record.get("reviewed") is True,
               passage=passage)


def load_bank(paths: list[Path] | None = None) -> list[MCQ]:
    """Load MCQs from the dataset (read-only). Falls back to the 5 synthetic samples if the dataset is absent."""
    if paths is None:
        paths = [p for p in DEFAULT_SOURCES if p.is_file()] or [p for p in FALLBACK_SOURCES if p.is_file()]
    bank = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip() and (m := parse_mcq(json.loads(line))):
                    bank.append(m)
    return bank


def filter_bank(bank: list[MCQ], exam: str = "all", language: str = "all", subject: str = "all",
                difficulty: str = "all") -> list[MCQ]:
    return [m for m in bank
            if exam in ("all", m.exam_style) and language in ("all", m.language)
            and subject in ("all", m.subject) and difficulty in ("all", m.difficulty)]


def select(bank: list[MCQ], n: int, seed: int | None = None, **filters) -> list[MCQ]:
    pool = filter_bank(bank, **filters)
    random.Random(seed).shuffle(pool)
    return pool[:n]


# ---------------------------------------------------------------- mock test state (plain dict, kept in gr.State)

def new_test(questions: list[MCQ], seconds_per_question: int = 60, title: str = "Practice Test",
             now: float | None = None) -> dict:
    return dict(title=title, qs=[asdict(q) for q in questions], answers={}, marked=[], visited=[0], cur=0,
                start=time.time() if now is None else now, limit=seconds_per_question * len(questions),
                done=False, result=None)


def goto(test: dict, idx: int) -> dict:
    test["cur"] = max(0, min(len(test["qs"]) - 1, idx))
    if test["cur"] not in test["visited"]:
        test["visited"].append(test["cur"])
    return test


def answer(test: dict, letter: str | None) -> dict:
    if letter in LETTERS:
        test["answers"][test["cur"]] = letter
    return test


def toggle_mark(test: dict) -> dict:
    cur = test["cur"]
    test["marked"] = [i for i in test["marked"] if i != cur] if cur in test["marked"] else test["marked"] + [cur]
    return test


def remaining(test: dict, now: float | None = None) -> int:
    now = time.time() if now is None else now
    return max(0, int(round(test["limit"] - (now - test["start"]))))


def status(test: dict, i: int) -> str:
    """answered | marked | answered-marked | visited | unvisited"""
    a, m = i in test["answers"], i in test["marked"]
    if a and m:
        return "answered-marked"
    if m:
        return "marked"
    if a:
        return "answered"
    return "visited" if i in test["visited"] else "unvisited"


def score(test: dict) -> dict:
    rows, correct, wrong = [], 0, 0
    for i, q in enumerate(test["qs"]):
        given = test["answers"].get(i)
        ok = given == q["answer"]
        correct += ok
        wrong += given is not None and not ok
        rows.append(dict(index=i, given=given, correct=ok, answer=q["answer"]))
    total = len(test["qs"])
    return dict(total=total, correct=correct, wrong=wrong, unanswered=total - correct - wrong,
                pct=round(100 * correct / total, 1) if total else 0.0, rows=rows)


def finish(test: dict, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    if not test["done"]:
        test["done"] = True
        test["result"] = dict(score(test), seconds=int(min(test["limit"], now - test["start"])),
                              timed_out=remaining(test, now) == 0)
    return test
