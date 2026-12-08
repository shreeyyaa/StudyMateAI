"""Format checks for generated outputs, reusing the dataset validator's rules. Outputs are never modified."""

from __future__ import annotations

from studymate.data.schema import MAX_DEVANAGARI_RATIO_EN, MIN_DEVANAGARI_RATIO
from studymate.data.validation import (
    _ANY_MARKER_RE,
    _EXPLANATION_RE,
    _devanagari_ratio,
    _validate_mcq_output,
    _validate_qa_output,
)


def check_output(task: str, language: str, text: str, finished: bool = True) -> list[str]:
    """Return a list of format issues (empty = all checks passed)."""
    if not text.strip():
        return ["the model returned an empty output"]
    issues = []
    if not finished:
        issues.append("generation stopped at the token limit; the output may be cut off")
    if "<think>" in text or "</think>" in text:
        issues.append("output contains a thinking block")
    if task == "qa":
        issues += _validate_qa_output(text)
    elif task == "mcq":
        issues += _validate_mcq_output(text)
    elif task == "explain":
        if not (text.startswith("Explanation:") and _EXPLANATION_RE.match(text)):
            issues.append("explanation must start with 'Explanation:'")
        if _ANY_MARKER_RE.search(text):
            issues.append("explanation contains extra blocks (Question/Answer/options)")
    ratio = _devanagari_ratio(text)
    if language in ("hi", "mr") and ratio < MIN_DEVANAGARI_RATIO:
        issues.append(f"{language} output is only {ratio:.0%} Devanagari (expected >= {MIN_DEVANAGARI_RATIO:.0%})")
    if language == "en" and ratio > MAX_DEVANAGARI_RATIO_EN:
        issues.append(f"English output contains {ratio:.0%} Devanagari text")
    return issues
