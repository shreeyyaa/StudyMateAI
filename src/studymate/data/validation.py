"""Validation for instruction-response JSONL training records."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .schema import (
    ANSWER_LETTER_RANGE,
    BANNED_OPTION_PHRASES,
    COMPETITIVE_EXAM_STYLES,
    DIFFICULTIES,
    LANGUAGES,
    MAX_DEVANAGARI_RATIO_EN,
    MAX_RECORD_CHARS,
    MIN_DEVANAGARI_RATIO,
    MIN_GROUNDED_SHARE,
    MIN_RECORDS_FOR_GROUNDING_CHECK,
    MIN_RECORDS_FOR_SUBJECT_CHECK,
    MODE_LABELS,
    MODES,
    NON_EMPTY_FIELDS,
    OPTION_LETTERS,
    OPTIONAL_FIELDS,
    PASSAGE_MAX_WORDS,
    PASSAGE_MIN_WORDS,
    PLACEHOLDER_PATTERNS,
    REQUIRED_FIELDS,
    STUDY_EXAM_STYLE,
    SUBJECT_SHARE_CAP,
    TASK_TYPES,
)

_ID_RE = re.compile(r"^[a-z]{2}-[a-z]+-[a-z0-9_]+-\d{4}$")
_QUESTION_RE = re.compile(r"^Question:\s*\S", re.MULTILINE)
_ANSWER_RE = re.compile(r"^Answer:\s*\S", re.MULTILINE)
_OPTION_RE = re.compile(r"^([A-Z])\)\s*(\S.*)$", re.MULTILINE)
_CORRECT_RE = re.compile(r"^Correct Answer:\s*(\S.*?)\s*$", re.MULTILINE)
_EXPLANATION_RE = re.compile(r"^Explanation:\s*\S", re.MULTILINE)
_DIFFICULTY_LINE_RE = re.compile(r"^Difficulty:\s*(\S+)\s*$", re.MULTILINE)
_REASON_RE = re.compile(r"^Reason:\s*\S", re.MULTILINE)
_ANY_MARKER_RE = re.compile(
    r"^(Question|Answer|Correct Answer|Difficulty|Reason|[A-D]\))", re.MULTILINE
)
_INPUT_QA_RE = re.compile(r"\A(Passage|Topic):\s*\S")
_PASSAGE_RE = re.compile(r"^Passage:\s*(.+?)(?=^Question:|\Z)", re.MULTILINE | re.DOTALL)
_QUESTION_STEM_RE = re.compile(
    r"^Question:\s*(.+?)(?=^(?:[A-D]\)|Answer:|Correct Answer:|Explanation:)|\Z)",
    re.MULTILINE | re.DOTALL,
)


@dataclass
class ValidationReport:
    """Result of validating a collection of records."""

    total: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        status = "OK" if self.ok else "FAILED"
        return (
            f"{status}: {self.total} records, "
            f"{len(self.errors)} errors, {len(self.warnings)} warnings"
        )


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _devanagari_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    deva = sum(1 for c in letters if "ऀ" <= c <= "ॿ")
    return deva / len(letters)


def _normalize(text: str) -> str:
    """Lowercase and keep letters, digits and combining marks only."""
    return "".join(
        c for c in text.lower() if c.isalnum() or unicodedata.category(c).startswith("M")
    )


def question_text(record: dict) -> str:
    """The question stem of a record (from output for qa/mcq, input otherwise)."""
    source = record["output"] if record["task_type"] in ("qa", "mcq") else record["input"]
    match = _QUESTION_STEM_RE.search(source)
    return match.group(1).strip() if match else ""


def passage_text(record: dict) -> str | None:
    """Return the grounding passage of a record, or None if it has none."""
    match = _PASSAGE_RE.search(record["input"])
    return match.group(1).strip() if match else None


def is_grounded(record: dict) -> bool:
    return passage_text(record) is not None


# --------------------------------------------------------------------------
# per-task output/input checks
# --------------------------------------------------------------------------


def _validate_mcq_output(output: str) -> list[str]:
    errs: list[str] = []
    if not _QUESTION_RE.search(output):
        errs.append("mcq output missing 'Question:' line")
    options = _OPTION_RE.findall(output)
    letters = [letter for letter, _ in options]
    if letters != list(OPTION_LETTERS):
        errs.append(f"mcq must have exactly options A-D in order, found {letters}")
    else:
        texts = [t.strip() for _, t in options]
        if len(set(texts)) != len(texts):
            errs.append("mcq options must be distinct")
        for text in texts:
            low = text.lower()
            if any(p in low for p in BANNED_OPTION_PHRASES):
                errs.append(f"mcq option '{text}' is an 'all/none of the above' style option")
    correct = _CORRECT_RE.findall(output)
    if len(correct) != 1:
        errs.append("mcq output needs exactly one 'Correct Answer: <letter>' line")
    elif correct[0] not in OPTION_LETTERS:
        errs.append(f"mcq correct answer '{correct[0]}' is not one of A-D")
    if not _EXPLANATION_RE.search(output):
        errs.append("mcq output missing 'Explanation:' line")
    return errs


def _validate_qa_output(output: str) -> list[str]:
    errs: list[str] = []
    if not _QUESTION_RE.search(output):
        errs.append("qa output missing 'Question:' line")
    if not _ANSWER_RE.search(output):
        errs.append("qa output missing 'Answer:' line")
    return errs


def _validate_explain(record: dict) -> list[str]:
    errs: list[str] = []
    output, inp = record["output"], record["input"]
    if not output.startswith("Explanation:") or not _EXPLANATION_RE.match(output):
        errs.append("explain output must start with 'Explanation:'")
    if _ANY_MARKER_RE.search(output):
        errs.append("explain output must contain only the 'Explanation:' block")
    if not _QUESTION_RE.search(inp):
        errs.append("explain input missing 'Question:' line")
    if not _CORRECT_RE.search(inp):
        errs.append("explain input missing 'Correct Answer:' line")
    return errs


def _validate_classify(record: dict) -> list[str]:
    errs: list[str] = []
    output, inp = record["output"], record["input"]
    labels = _DIFFICULTY_LINE_RE.findall(output)
    if len(labels) != 1:
        errs.append("classify output needs exactly one 'Difficulty: <label>' line")
    else:
        if labels[0] not in DIFFICULTIES:
            errs.append(f"classify label '{labels[0]}' must be one of {DIFFICULTIES}")
        elif labels[0] != record["difficulty"]:
            errs.append(
                f"classify label '{labels[0]}' differs from difficulty '{record['difficulty']}'"
            )
    if not _REASON_RE.search(output):
        errs.append("classify output missing 'Reason:' line")
    if not output.startswith("Difficulty:"):
        errs.append("classify output must start with 'Difficulty:'")
    if not _QUESTION_RE.search(inp):
        errs.append("classify input missing 'Question:' line")
    if _CORRECT_RE.search(inp):
        errs.append("classify input must not contain the answer key")
    return errs


# --------------------------------------------------------------------------
# record-level validation
# --------------------------------------------------------------------------


def validate_record(record: Any, final: bool = False) -> list[str]:
    """Return a list of error strings for one record (empty list = valid).

    With final=True the record must also be human-reviewed and carry a source_ref.
    """
    if not isinstance(record, dict):
        return [f"record must be a JSON object, got {type(record).__name__}"]

    errors: list[str] = []

    for name, expected in REQUIRED_FIELDS.items():
        if name not in record:
            errors.append(f"missing required field '{name}'")
        elif not isinstance(record[name], expected):
            errors.append(f"field '{name}' must be {expected.__name__}")
    for name, expected in OPTIONAL_FIELDS.items():
        if name in record and not isinstance(record[name], expected):
            errors.append(f"field '{name}' must be {expected.__name__}")
    unknown = set(record) - set(REQUIRED_FIELDS) - set(OPTIONAL_FIELDS)
    if unknown:
        errors.append(f"unknown fields: {sorted(unknown)}")
    if errors:
        return errors  # structural problems; skip semantic checks

    for name in NON_EMPTY_FIELDS:
        if not record[name].strip():
            errors.append(f"field '{name}' must not be empty")

    if not _ID_RE.match(record["id"]):
        errors.append(f"id '{record['id']}' must look like '<lang>-<task>-<subject>-0001'")
    if record["language"] not in LANGUAGES:
        errors.append(f"language must be one of {LANGUAGES}")
    if record["task_type"] not in TASK_TYPES:
        errors.append(f"task_type must be one of {TASK_TYPES}")
    if record["difficulty"] not in DIFFICULTIES:
        errors.append(f"difficulty must be one of {DIFFICULTIES}")
    if record["mode"] not in MODES:
        errors.append(f"mode must be one of {MODES}")
    if errors:
        return errors

    lang, task, mode = record["language"], record["task_type"], record["mode"]

    if not record["id"].startswith(f"{lang}-{task}-"):
        errors.append("id prefix must match '<language>-<task_type>-'")

    # mode <-> exam_style
    if mode == "study" and record["exam_style"] != STUDY_EXAM_STYLE:
        errors.append(f"study mode requires exam_style '{STUDY_EXAM_STYLE}'")
    if mode == "competitive" and record["exam_style"] not in COMPETITIVE_EXAM_STYLES:
        errors.append(f"competitive mode exam_style must be one of {COMPETITIVE_EXAM_STYLES}")

    # the instruction must name the mode in the record's language
    if MODE_LABELS[lang][mode] not in record["instruction"]:
        errors.append(f"instruction must mention the mode '{MODE_LABELS[lang][mode]}'")

    # task-specific format
    output, inp = record["output"], record["input"]
    if task == "mcq":
        errors.extend(_validate_mcq_output(output))
    elif task == "qa":
        errors.extend(_validate_qa_output(output))
    elif task == "explain":
        errors.extend(_validate_explain(record))
    else:
        errors.extend(_validate_classify(record))
    if task in ("qa", "mcq") and not _INPUT_QA_RE.match(inp):
        errors.append("qa/mcq input must start with 'Passage:' or 'Topic:'")

    # grounding passage length
    passage = passage_text(record)
    if passage is not None:
        words = len(passage.split())
        if not PASSAGE_MIN_WORDS <= words <= PASSAGE_MAX_WORDS:
            errors.append(
                f"passage has {words} words (expected {PASSAGE_MIN_WORDS}-{PASSAGE_MAX_WORDS})"
            )

    # script sanity
    ratio = _devanagari_ratio(output)
    if lang in ("hi", "mr") and ratio < MIN_DEVANAGARI_RATIO:
        errors.append(
            f"{lang} output is only {ratio:.0%} Devanagari (expected >= {MIN_DEVANAGARI_RATIO:.0%})"
        )
    if lang == "en" and ratio > MAX_DEVANAGARI_RATIO_EN:
        errors.append(f"en output contains {ratio:.0%} Devanagari text")

    # hygiene
    if len(inp) + len(output) > MAX_RECORD_CHARS:
        errors.append(f"input+output is {len(inp) + len(output)} chars (max {MAX_RECORD_CHARS})")
    blob = f"{record['instruction']} {inp} {output}".lower()
    for pat in PLACEHOLDER_PATTERNS:
        if pat in blob:
            errors.append(f"placeholder text '{pat}' found")

    if final:
        if record.get("reviewed") is not True:
            errors.append("final dataset requires reviewed: true")
        if not str(record.get("source_ref", "")).strip():
            errors.append("final dataset requires a source_ref")
    elif record.get("reviewed") is True and not str(record.get("source_ref", "")).strip():
        errors.append("reviewed records must carry a source_ref")

    return errors


# --------------------------------------------------------------------------
# collection-level validation
# --------------------------------------------------------------------------


def dataset_issues(records: list[dict]) -> list[str]:
    """Cross-record distribution checks over already-valid records."""
    issues: list[str] = []
    for lang in LANGUAGES:
        subset = [r for r in records if r["language"] == lang]
        if len(subset) >= MIN_RECORDS_FOR_SUBJECT_CHECK:
            subjects = Counter(r["id"].split("-")[2] for r in subset)
            for subject, count in subjects.items():
                if count / len(subset) > SUBJECT_SHARE_CAP:
                    issues.append(
                        f"[{lang}] subject '{subject}' is {count}/{len(subset)} records "
                        f"(cap {SUBJECT_SHARE_CAP:.0%})"
                    )
        grounded_pool = [r for r in subset if r["task_type"] in ("qa", "mcq", "explain")]
        if len(grounded_pool) >= MIN_RECORDS_FOR_GROUNDING_CHECK:
            share = sum(is_grounded(r) for r in grounded_pool) / len(grounded_pool)
            if share < MIN_GROUNDED_SHARE:
                issues.append(
                    f"[{lang}] only {share:.0%} of qa/mcq/explain records are grounded "
                    f"(need >= {MIN_GROUNDED_SHARE:.0%})"
                )
    mcqs = [r for r in records if r["task_type"] == "mcq"]
    if mcqs:
        n = len(mcqs)
        lo, hi = ANSWER_LETTER_RANGE
        min_count = math.floor(round(lo * n, 9))
        max_count = math.ceil(round(hi * n, 9))
        letters = Counter(m.group(1) for r in mcqs if (m := _CORRECT_RE.search(r["output"])))
        for letter in OPTION_LETTERS:
            count = letters.get(letter, 0)
            if not min_count <= count <= max_count:
                issues.append(
                    f"MCQ correct answer '{letter}' used {count}/{n} times "
                    f"(allowed {min_count}-{max_count} for {n} MCQs)"
                )
    return issues


def validate_records(records: Iterable[Any], final: bool = False) -> ValidationReport:
    """Validate records one by one plus cross-record checks.

    Dataset-level distribution issues are warnings while drafting and errors
    when final=True.
    """
    report = ValidationReport()
    seen_ids: dict[str, int] = {}
    seen_questions: dict[str, int] = {}
    valid_records: list[dict] = []

    for index, record in enumerate(records, start=1):
        report.total += 1
        label = record.get("id", f"#{index}") if isinstance(record, dict) else f"#{index}"
        errs = validate_record(record, final=final)
        for err in errs:
            report.errors.append(f"[{label}] {err}")

        if isinstance(record, dict) and isinstance(record.get("id"), str):
            if record["id"] in seen_ids:
                report.errors.append(
                    f"[{label}] duplicate id (first seen at record {seen_ids[record['id']]})"
                )
            else:
                seen_ids[record["id"]] = index
        if not errs:
            valid_records.append(record)
            key = _normalize(question_text(record))
            if key:
                if key in seen_questions:
                    report.errors.append(
                        f"[{label}] duplicate question (same as record {seen_questions[key]})"
                    )
                else:
                    seen_questions[key] = index

    for issue in dataset_issues(valid_records):
        (report.errors if final else report.warnings).append(f"[dataset] {issue}")
    return report


def load_jsonl(path: str | Path) -> list[Any]:
    """Load a UTF-8 JSONL file. Raises ValueError with the line number on bad JSON."""
    records: list[Any] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
    return records


def validate_file(path: str | Path, final: bool = False) -> ValidationReport:
    return validate_records(load_jsonl(path), final=final)
