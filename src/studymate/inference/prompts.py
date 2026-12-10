"""Training-compatible prompt builder for Study Mode requests.

The fine-tuned model saw: user message = instruction + "\\n\\n" + input, where
- qa/mcq:   input "Passage: <text>"  with a "using only the given passage" instruction
- explain:  input "[Passage: …]\\nQuestion: …[\\nA) … D) …]\\nCorrect Answer: …"
Instruction wording below follows the dataset's own Study Mode phrasing for each language/task.
The app offers General Study only (the training data also contain competitive-mode records; they are not used here).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from studymate.data.schema import MIN_DEVANAGARI_RATIO
from studymate.data.validation import _devanagari_ratio

WORD_LIMIT = 300            # only the first 300 words of the material are used (no RAG yet)
STUDY_MIN_WORDS = 30        # Study Mode expects a passage
EXPLAIN_MAX_WORDS = 400

EXPLAIN_HELP = ("Explanation needs an MCQ: a 'Question:' line, options A)–D) and a 'Correct Answer:' line "
                "(optionally preceded by a 'Passage:' line).")

DIFF = {
    "en": {"easy": "easy", "medium": "medium", "hard": "hard"},
    "hi": {"easy": "सरल", "medium": "मध्यम स्तर का", "hard": "कठिन स्तर का"},
    # Marathi training phrasing: "एक सोपा प्रश्न" but "मध्यम काठिण्य पातळीचा प्रश्न" (no "एक" before the level)
    "mr": {"easy": "एक सोपा", "medium": "मध्यम काठिण्य पातळीचा", "hard": "कठीण पातळीचा"},
}

TEMPLATES = {
    "en": {
        ("qa", "study"): "In Study Mode, using only the given passage, write one {d} question with a complete answer.",
        ("mcq", "study"): "In Study Mode, using only the given passage, write one {d} MCQ with four options, "
                          "the correct answer and an explanation.",
        ("explain", "study_passage"): "In Study Mode, using the passage provided, explain why the given answer is correct.",
        ("explain", "study"): "In Study Mode, explain why the given answer is correct.",
    },
    "hi": {
        ("qa", "study"): "अध्ययन मोड में, केवल दिए गए गद्यांश के आधार पर एक {d} प्रश्न और उसका पूर्ण उत्तर लिखिए।",
        ("mcq", "study"): "अध्ययन मोड में, केवल दिए गए गद्यांश के आधार पर एक {d} बहुविकल्पीय प्रश्न बनाइए, जिसमें चार "
                          "विकल्प, सही उत्तर और व्याख्या हो।",
        ("explain", "study_passage"): "अध्ययन मोड में, दिए गए गद्यांश की सहायता से समझाइए कि दिया गया उत्तर सही क्यों है।",
        ("explain", "study"): "अध्ययन मोड में, समझाइए कि दिया गया उत्तर सही क्यों है।",
    },
    "mr": {
        ("qa", "study"): "अभ्यास मोडमध्ये, फक्त दिलेल्या उताऱ्याच्या आधारे {d} प्रश्न आणि त्याचे संपूर्ण उत्तर लिहा.",
        ("mcq", "study"): "अभ्यास मोडमध्ये, फक्त दिलेल्या उताऱ्याच्या आधारे {d} बहुपर्यायी प्रश्न तयार करा. त्यात चार "
                          "पर्याय, अचूक उत्तर आणि स्पष्टीकरण द्या.",
        ("explain", "study_passage"): "अभ्यास मोडमध्ये, दिलेल्या उताऱ्याच्या मदतीने दिलेले उत्तर बरोबर का आहे ते स्पष्ट करा.",
        ("explain", "study"): "अभ्यास मोडमध्ये, दिलेले उत्तर बरोबर का आहे ते स्पष्ट करा.",
    },
}

# A second phrasing of the MCQ instruction, also taken verbatim from the training data. Used for one retry when the
# first MCQ fails the structure checks (decoding is greedy, so repeating the same prompt would give the same output).
MCQ_ALT = {
    "en": "In Study Mode, prepare one {d} multiple-choice question from the passage, with four options (A-D), "
          "the correct answer and a short explanation.",
    "hi": "अध्ययन मोड में, गद्यांश पर आधारित एक {d} बहुविकल्पीय प्रश्न तैयार कीजिए। चार विकल्प (A-D), सही उत्तर और "
          "संक्षिप्त व्याख्या दीजिए।",
    "mr": "अभ्यास मोडमध्ये, उताऱ्यावर आधारित {d} बहुपर्यायी प्रश्न लिहा. चार पर्याय (A-D), अचूक उत्तर आणि "
          "थोडक्यात स्पष्टीकरण द्या.",
}

_LABEL_RE = re.compile(r"^\s*Passage\s*:\s*", re.I)
_Q_RE = re.compile(r"^Question:\s*\S", re.M)
_CA_RE = re.compile(r"^Correct Answer:\s*\S", re.M)
_P_RE = re.compile(r"^Passage:\s*\S", re.M)


def explain_input(mcq: str, passage: str = "") -> str:
    """MCQ text for the Explanation task, preceded by a 'Passage:' line taken from the study material when given.

    The passage is shortened so the whole input stays within EXPLAIN_MAX_WORDS (and WORD_LIMIT)."""
    mcq = (mcq or "").strip()
    passage = _LABEL_RE.sub("", (passage or "").strip())
    if not passage or _P_RE.search(mcq):
        return mcq
    room = min(WORD_LIMIT, EXPLAIN_MAX_WORDS - len(mcq.split()))
    words = passage.split()[:max(room, 0)]
    return ("Passage: " + " ".join(words) + "\n" + mcq) if words else mcq


class PromptError(ValueError):
    """Input that the trained prompt format cannot represent; the message is shown to the user."""


@dataclass
class BuiltPrompt:
    instruction: str
    input: str
    words_total: int
    words_used: int
    truncated: bool

    @property
    def user_text(self) -> str:
        """Exactly how training built the user message."""
        return self.instruction + ("\n\n" + self.input if self.input else "")


def build_prompt(text: str, language: str, task: str, difficulty: str, variant: int = 0) -> BuiltPrompt:
    if language not in TEMPLATES:
        raise PromptError(f"Unsupported language '{language}'.")
    if task not in ("qa", "mcq", "explain"):
        raise PromptError("Only Q&A, MCQ and Explanation are supported by the fine-tuned model.")
    if difficulty not in DIFF[language]:
        raise PromptError(f"Unsupported difficulty '{difficulty}'.")
    text = (text or "").strip()
    if not text:
        raise PromptError("Add study material first: paste text or upload a TXT file.")
    t = TEMPLATES[language]
    ratio = _devanagari_ratio(text)
    if language == "en" and ratio > 0.4:
        raise PromptError(f"The text is mostly Devanagari ({ratio:.0%}) but the language is set to English. "
                          "Switch the language to HI or MR (top right) so the model answers in the same language.")
    if language in ("hi", "mr") and ratio < MIN_DEVANAGARI_RATIO:
        name = "Hindi" if language == "hi" else "Marathi"
        raise PromptError(f"The language is set to {name} but the text is only {ratio:.0%} Devanagari. "
                          "Switch the language to EN, or provide the passage in the selected language.")

    if task == "explain":
        body = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        if not (_Q_RE.search(body) and _CA_RE.search(body)):
            raise PromptError(EXPLAIN_HELP)
        n = len(body.split())
        if n > EXPLAIN_MAX_WORDS:
            raise PromptError(f"The MCQ text is too long ({n} words; limit {EXPLAIN_MAX_WORDS}).")
        instr = t[("explain", "study_passage" if _P_RE.search(body) else "study")]
        return BuiltPrompt(instr, body, n, n, False)

    words = _LABEL_RE.sub("", text).split()
    n = len(words)
    if n < STUDY_MIN_WORDS:
        raise PromptError(f"Study Mode needs a passage of at least {STUDY_MIN_WORDS} words.")
    used = words[:WORD_LIMIT]
    d = DIFF[language][difficulty]
    template = MCQ_ALT[language] if (task == "mcq" and variant == 1) else t[(task, "study")]
    return BuiltPrompt(template.format(d=d), "Passage: " + " ".join(used), n, len(used), n > WORD_LIMIT)
