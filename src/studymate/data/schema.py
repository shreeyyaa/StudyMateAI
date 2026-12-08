"""Dataset schema constants for instruction-response training records.

One JSONL line = one record. See docs/architecture.md (sections 4 and 9).

Output format contract. Structural markers are ALWAYS English so they are
machine-parseable; the content after each marker is in the record's language.

  qa:        Question: <text>
             Answer: <text>

  mcq:       Question: <text>
             A) <option>
             B) <option>
             C) <option>
             D) <option>
             Correct Answer: <A|B|C|D>
             Explanation: <text>

  explain:   Explanation: <text>
             (input holds "Question:" and "Correct Answer:", optional "Passage:")

  classify:  Difficulty: <easy|medium|hard>     (label value always English)
             Reason: <text>
             (input holds "Question:", no answer key)

Input contract: qa/mcq inputs start with "Passage: <text>" (grounded, RAG-style)
or "Topic: <text>". explain/classify inputs start with an optional
"Passage: <text>" line followed by the "Question:" block.
"""

LANGUAGES = ("en", "hi", "mr")
TASK_TYPES = ("qa", "mcq", "explain", "classify")
DIFFICULTIES = ("easy", "medium", "hard")
MODES = ("study", "competitive")

STUDY_EXAM_STYLE = "General Study"
COMPETITIVE_EXAM_STYLES = (
    "UPSC Prelims",
    "SSC CGL",
    "Banking",
    "MPSC Rajyaseva",
    "RRB",
)

# The instruction must name the mode, written in the record's language, so the
# same model can switch behaviour at inference time.
MODE_LABELS = {
    "en": {"study": "Study Mode", "competitive": "Competitive Exam Mode"},
    "hi": {"study": "अध्ययन मोड", "competitive": "प्रतियोगी परीक्षा मोड"},
    "mr": {"study": "अभ्यास मोड", "competitive": "स्पर्धा परीक्षा मोड"},
}

# field name -> expected python type
REQUIRED_FIELDS = {
    "id": str,  # unique, "<lang>-<task>-<subject>-NNNN", e.g. "hi-mcq-geography-0001"
    "language": str,  # en | hi | mr
    "task_type": str,  # qa | mcq | explain | classify
    "mode": str,  # study | competitive
    "difficulty": str,  # easy | medium | hard (for classify: the gold label)
    "exam_style": str,  # "General Study" (study) or one of COMPETITIVE_EXAM_STYLES
    "subject": str,
    "topic": str,
    "instruction": str,  # written in the record's language, names the mode
    "input": str,  # see input contract above
    "output": str,  # target response, see format contract above
    "source": str,  # provenance: synthetic_sample | synthetic_draft | curated ...
}

OPTIONAL_FIELDS = {
    "reviewed": bool,  # True only after a human fact-check; never set automatically
    "source_ref": str,  # reference used to verify the facts; required when reviewed
    "group_id": str,  # ties records sharing a passage/fact/translation (same split)
    "notes": str,
}

# All required fields must be non-empty strings.
NON_EMPTY_FIELDS = tuple(REQUIRED_FIELDS)

OPTION_LETTERS = ("A", "B", "C", "D")

# Minimum share of Devanagari letters (among alphabetic chars) in the output
# for Hindi/Marathi records. Markers like "Question:" are ASCII, so keep low.
MIN_DEVANAGARI_RATIO = 0.4
# Maximum share of Devanagari letters allowed for English records.
MAX_DEVANAGARI_RATIO_EN = 0.05

# Length cap (characters of input + output): proxy for the 1024-token limit.
MAX_RECORD_CHARS = 2000
# Grounding passage length in words.
PASSAGE_MIN_WORDS = 60
PASSAGE_MAX_WORDS = 150

# Options that make an MCQ ambiguous or lazy.
BANNED_OPTION_PHRASES = (
    "all of the above",
    "none of the above",
    "उपरोक्त सभी",
    "उपर्युक्त सभी",
    "उपरोक्त में से कोई नहीं",
    "इनमें से कोई नहीं",
    "वरीलपैकी सर्व",
    "वरीलपैकी एकही नाही",
    "यापैकी एकही नाही",
)
PLACEHOLDER_PATTERNS = ("todo", "tbd", "???", "lorem", "xxx", "placeholder")

# Dataset-level (cross-record) thresholds.
SUBJECT_SHARE_CAP = 0.25  # per language
MIN_GROUNDED_SHARE = 0.50  # of qa/mcq/explain per language
# Share of each correct-answer letter. Applied at ANY dataset size, in counts:
# floor(0.20*n) <= count <= ceil(0.30*n). Bounds are rounded outward because a
# strict percentage is impossible for small n (9 MCQs: best split 3/2/2/2 = 33%).
ANSWER_LETTER_RANGE = (0.20, 0.30)
# Subject-cap and grounding checks only apply once there is enough data to judge.
MIN_RECORDS_FOR_SUBJECT_CHECK = 8  # per language
MIN_RECORDS_FOR_GROUNDING_CHECK = 8  # per language, qa/mcq/explain only

# Approved full-dataset plan (300 examples): records per language, per task
# and mode. Each language gets 100, each mode 150.
PLAN_PER_LANGUAGE = {
    "qa": {"study": 15, "competitive": 15},
    "mcq": {"study": 15, "competitive": 15},
    "explain": {"study": 10, "competitive": 10},
    "classify": {"study": 10, "competitive": 10},
}
PLAN_VALIDATION_PER_LANGUAGE = {"qa": 5, "mcq": 5, "explain": 3, "classify": 3}
