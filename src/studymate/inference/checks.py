"""Format checks for generated outputs, reusing the dataset validator's rules. Outputs are never modified."""

from __future__ import annotations

import re
from collections import Counter

from studymate.data.schema import MAX_DEVANAGARI_RATIO_EN, MIN_DEVANAGARI_RATIO
from studymate.data.validation import (
    _ANY_MARKER_RE,
    _EXPLANATION_RE,
    _devanagari_ratio,
    _validate_mcq_output,
    _validate_qa_output,
)


# Function words that separate Hindi from Marathi (both are Devanagari, so the script ratio cannot tell them apart).
# On the 160 reference hi/mr outputs these markers classify 157 correctly, 3 are ties and none are wrong.
_HI_WORDS = frozenset("है हैं और में था थे यह का की के को".split())
_MR_WORDS = frozenset("आहे आणि आहेत होते मध्ये च्या ची चा त्या ला".split())


def wrong_devanagari_language(language: str, text: str) -> bool:
    words = re.findall(r"[\u0900-\u097F]+", text)
    hi, mr = sum(w in _HI_WORDS for w in words), sum(w in _MR_WORDS for w in words)
    own, other = (hi, mr) if language == "hi" else (mr, hi)
    return other >= 2 and other >= 2 * max(own, 1)


def _repeats(text: str) -> bool:
    """A degenerate loop: the same substantial line three or more times."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 15]
    return bool(lines) and Counter(lines).most_common(1)[0][1] >= 3


_OPT_RE = re.compile(r"^([A-D])\)\s*(\S.*)$", re.M)
SIMILAR_OPTIONS = 0.75         # the 45 Study Mode reference MCQs peak at 0.57 (word-level Jaccard)


def _tokens(t: str) -> set[str]:
    return set(re.findall(r"[\w\u0900-\u097F]+", t.lower()))


def _words(t: str) -> set[str]:
    return {w for w in _tokens(t) if not w.isdigit()}


def similar_options(text: str) -> list[tuple[str, str, float]]:
    """Pairs of MCQ options sharing >= SIMILAR_OPTIONS of their words (Jaccard), e.g. identical or one word apart."""
    # Digits are ignored: ordering/numeric options ("2, 4, 1, 3" vs "4, 2, 1, 3") legitimately share all tokens, so
    # at least 3 distinct words are required before similarity means anything.
    opts = [(k, _words(v)) for k, v in _OPT_RE.findall(text)]
    out = []
    for i, (a, ta) in enumerate(opts):
        for b, tb in opts[i + 1:]:
            union = ta | tb
            if len(union) >= 3 and len(ta & tb) / len(union) >= SIMILAR_OPTIONS:
                out.append((a, b, round(len(ta & tb) / len(union), 2)))
    return out


def _correct_option_ungrounded(text: str, source: str) -> bool:
    """True if the option marked correct shares no word stem (first 4 letters) with the source passage."""
    m = re.search(r"^Correct Answer:\s*([A-D])\s*$", text, re.M)
    opts = dict(_OPT_RE.findall(text))
    if not m or m.group(1) not in opts:
        return False
    stems = {w[:4] for w in re.findall(r"[\w\u0900-\u097F]+", source.lower())}
    words = [w for w in re.findall(r"[\w\u0900-\u097F]+", opts[m.group(1)].lower())]
    return bool(words) and not any(w[:4] in stems for w in words)


def check_output(task: str, language: str, text: str, finished: bool = True, source: str = "") -> list[str]:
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
        for a, b, r in similar_options(text):
            issues.append(f"options {a} and {b} are nearly identical (similarity {r:.0%}); distractors must differ")
        if source and _correct_option_ungrounded(text, source):
            issues.append("the option marked correct shares no words with the source passage; verify the answer key")
    elif task == "explain":
        if not (text.startswith("Explanation:") and _EXPLANATION_RE.match(text)):
            issues.append("explanation must start with 'Explanation:'")
        if _ANY_MARKER_RE.search(text):
            issues.append("explanation contains extra blocks (Question/Answer/options)")
    if _repeats(text):
        issues.append("output repeats the same line several times")
    if task in ("qa", "mcq") and len(re.findall(r"^Question:", text, re.M)) > 1:
        issues.append("output contains more than one Question (one was requested)")
    if language in ("hi", "mr") and wrong_devanagari_language(language, text):
        issues.append(f"output looks like {'Marathi' if language == 'hi' else 'Hindi'}, not "
                      f"{'Hindi' if language == 'hi' else 'Marathi'}")
    ratio = _devanagari_ratio(text)
    if language in ("hi", "mr") and ratio < MIN_DEVANAGARI_RATIO:
        issues.append(f"{language} output is only {ratio:.0%} Devanagari (expected >= {MIN_DEVANAGARI_RATIO:.0%})")
    if language == "en" and ratio > MAX_DEVANAGARI_RATIO_EN:
        issues.append(f"English output contains {ratio:.0%} Devanagari text")
    return issues
