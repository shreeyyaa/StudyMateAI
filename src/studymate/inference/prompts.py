"""Training-compatible prompt builder for Study Mode requests.

The fine-tuned model saw: user message = instruction + "\\n\\n" + input, where
- qa/mcq, Study Mode:        input "Passage: <text>"  with a "using only the given passage" instruction
- qa/mcq, Competitive Mode:  input "Topic: <short topic>" with the exam named in the instruction
- explain:                   input "[Passage: …]\\nQuestion: …[\\nA) … D) …]\\nCorrect Answer: …"
Instruction wording below follows the dataset's own phrasing for each language/task/mode.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

WORD_LIMIT = 300            # only the first 300 words of the material are used (no RAG yet)
TOPIC_MAX_WORDS = 15        # Competitive Exam Mode expects a short topic
STUDY_MIN_WORDS = 30        # Study Mode expects a passage
EXPLAIN_MAX_WORDS = 400
DEFAULT_EXAM = {"en": "UPSC Prelims", "hi": "UPSC Prelims", "mr": "MPSC Rajyaseva"}

EXPLAIN_HELP = ("Explanation needs an MCQ: a 'Question:' line, options A)–D) and a 'Correct Answer:' line "
                "(optionally preceded by a 'Passage:' line).")

DIFF = {
    "en": {"easy": "easy", "medium": "medium", "hard": "hard"},
    "hi": {"easy": "सरल", "medium": "मध्यम स्तर का", "hard": "कठिन स्तर का"},
    "mr": {"easy": "सोपा", "medium": "मध्यम काठिण्य पातळीचा", "hard": "कठीण पातळीचा"},
}

TEMPLATES = {
    "en": {
        ("qa", "study"): "In Study Mode, using only the given passage, write one {d} question with a complete answer.",
        ("mcq", "study"): "In Study Mode, using only the given passage, write one {d} MCQ with four options, "
                          "the correct answer and an explanation.",
        ("qa", "competitive"): "In Competitive Exam Mode ({exam}), generate one {d} exam-style question on the given "
                               "topic with a complete answer.",
        ("mcq", "competitive"): "In Competitive Exam Mode ({exam}), generate one {d} MCQ on the given topic with four "
                                "options, the correct answer and an explanation.",
        ("explain", "study_passage"): "In Study Mode, using the passage provided, explain why the given answer is correct.",
        ("explain", "study"): "In Study Mode, explain why the given answer is correct.",
        ("explain", "competitive"): "In Competitive Exam Mode ({exam}), write a concise explanation of the correct "
                                    "answer for the question below.",
    },
    "hi": {
        ("qa", "study"): "अध्ययन मोड में, केवल दिए गए गद्यांश के आधार पर एक {d} प्रश्न और उसका पूर्ण उत्तर लिखिए।",
        ("mcq", "study"): "अध्ययन मोड में, केवल दिए गए गद्यांश के आधार पर एक {d} बहुविकल्पीय प्रश्न बनाइए, जिसमें चार "
                          "विकल्प, सही उत्तर और व्याख्या हो।",
        ("qa", "competitive"): "प्रतियोगी परीक्षा मोड ({exam}) में, दिए गए विषय पर एक {d} परीक्षा-शैली का प्रश्न और उसका "
                               "पूर्ण उत्तर बनाइए।",
        ("mcq", "competitive"): "प्रतियोगी परीक्षा मोड ({exam}) में, दिए गए विषय पर एक {d} बहुविकल्पीय प्रश्न बनाइए, जिसमें "
                                "चार विकल्प, सही उत्तर और व्याख्या हो।",
        ("explain", "study_passage"): "अध्ययन मोड में, दिए गए गद्यांश की सहायता से समझाइए कि दिया गया उत्तर सही क्यों है।",
        ("explain", "study"): "अध्ययन मोड में, समझाइए कि दिया गया उत्तर सही क्यों है।",
        ("explain", "competitive"): "प्रतियोगी परीक्षा मोड ({exam}) में, नीचे दिए गए प्रश्न के सही उत्तर की संक्षिप्त "
                                    "व्याख्या लिखिए।",
    },
    "mr": {
        ("qa", "study"): "अभ्यास मोडमध्ये, फक्त दिलेल्या उताऱ्याच्या आधारे एक {d} प्रश्न आणि त्याचे संपूर्ण उत्तर लिहा.",
        ("mcq", "study"): "अभ्यास मोडमध्ये, फक्त दिलेल्या उताऱ्याच्या आधारे एक {d} बहुपर्यायी प्रश्न तयार करा. त्यात चार "
                          "पर्याय, अचूक उत्तर आणि स्पष्टीकरण द्या.",
        ("qa", "competitive"): "स्पर्धा परीक्षा मोडमध्ये ({exam}), दिलेल्या विषयावर {d} परीक्षा-शैलीतील प्रश्न आणि त्याचे "
                               "संपूर्ण उत्तर तयार करा.",
        ("mcq", "competitive"): "स्पर्धा परीक्षा मोडमध्ये ({exam}), दिलेल्या विषयावर {d} बहुपर्यायी प्रश्न तयार करा. त्यात "
                                "चार पर्याय, अचूक उत्तर आणि स्पष्टीकरण द्या.",
        ("explain", "study_passage"): "अभ्यास मोडमध्ये, दिलेल्या उताऱ्याच्या मदतीने दिलेले उत्तर बरोबर का आहे ते स्पष्ट करा.",
        ("explain", "study"): "अभ्यास मोडमध्ये, दिलेले उत्तर बरोबर का आहे ते स्पष्ट करा.",
        ("explain", "competitive"): "स्पर्धा परीक्षा मोडमध्ये ({exam}), खालील प्रश्नाच्या अचूक उत्तराचे संक्षिप्त "
                                    "स्पष्टीकरण लिहा.",
    },
}

_LABEL_RE = re.compile(r"^\s*(Passage|Topic)\s*:\s*", re.I)
_Q_RE = re.compile(r"^Question:\s*\S", re.M)
_CA_RE = re.compile(r"^Correct Answer:\s*\S", re.M)
_P_RE = re.compile(r"^Passage:\s*\S", re.M)


class PromptError(ValueError):
    """Input that the trained prompt format cannot represent; the message is shown to the user."""


@dataclass
class BuiltPrompt:
    instruction: str
    input: str
    words_total: int
    words_used: int
    truncated: bool
    exam: str | None

    @property
    def user_text(self) -> str:
        """Exactly how training built the user message."""
        return self.instruction + ("\n\n" + self.input if self.input else "")


def build_prompt(text: str, language: str, task: str, difficulty: str, mode: str) -> BuiltPrompt:
    if language not in TEMPLATES:
        raise PromptError(f"Unsupported language '{language}'.")
    if task not in ("qa", "mcq", "explain"):
        raise PromptError("Only Q&A, MCQ and Explanation are supported by the fine-tuned model.")
    if difficulty not in DIFF[language]:
        raise PromptError(f"Unsupported difficulty '{difficulty}'.")
    text = (text or "").strip()
    if not text:
        raise PromptError("Add study material first: paste text or upload a TXT file.")
    exam = DEFAULT_EXAM[language] if mode == "competitive" else None
    t = TEMPLATES[language]

    if task == "explain":
        body = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        if not (_Q_RE.search(body) and _CA_RE.search(body)):
            raise PromptError(EXPLAIN_HELP)
        n = len(body.split())
        if n > EXPLAIN_MAX_WORDS:
            raise PromptError(f"The MCQ text is too long ({n} words; limit {EXPLAIN_MAX_WORDS}).")
        if mode == "competitive":
            instr = t[("explain", "competitive")].format(exam=exam)
        else:
            instr = t[("explain", "study_passage" if _P_RE.search(body) else "study")]
        return BuiltPrompt(instr, body, n, n, False, exam)

    words = _LABEL_RE.sub("", text).split()
    n = len(words)
    d = DIFF[language][difficulty]
    if mode == "competitive":
        if n > TOPIC_MAX_WORDS:
            raise PromptError(f"Competitive Exam Mode works from a short topic (up to {TOPIC_MAX_WORDS} words), "
                              "e.g. 'Viceroys of British India'. For a passage, use Study Mode.")
        return BuiltPrompt(t[(task, "competitive")].format(d=d, exam=exam), "Topic: " + " ".join(words), n, n, False, exam)
    if n < STUDY_MIN_WORDS:
        raise PromptError(f"Study Mode needs a passage of at least {STUDY_MIN_WORDS} words. "
                          "For a short topic, use Competitive Exam Mode.")
    used = words[:WORD_LIMIT]
    return BuiltPrompt(t[(task, "study")].format(d=d), "Passage: " + " ".join(used), n, len(used), n > WORD_LIMIT, None)
