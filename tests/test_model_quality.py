"""Behaviour tests for the model pipeline that need no GPU: prompt fidelity to the training data, output checks on
the reference outputs and on typical failure modes, and remote-response validation.
Real model quality (relevance, correctness, language) can only be measured on the GPU: see the Kaggle smoke test."""

import json
import re
from pathlib import Path

import httpx
import pytest

from studymate.inference import checks, remote
from studymate.inference.prompts import TEMPLATES, PromptError, build_prompt
from studymate.ui import backend

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"
# data/processed is not committed (gitignored); tests that need the reference data skip cleanly without it.
ROWS = [json.loads(line) for f in ("train.jsonl", "val.jsonl") if (DATA / f).is_file()
        for line in (DATA / f).read_text(encoding="utf-8").splitlines() if line.strip()]
needs_data = pytest.mark.skipif(not (DATA / "train.jsonl").is_file() or not (DATA / "val.jsonl").is_file(),
                                reason="data/processed/train.jsonl and val.jsonl not present")
TASKS = [r for r in ROWS if r["task_type"] in ("qa", "mcq", "explain")]
PASSAGE = " ".join(f"fact{i}" for i in range(80))
EN_PASSAGE = ("Photosynthesis is the process by which green plants prepare their own food. Leaves contain chlorophyll, "
              "which captures sunlight. Using this energy, plants combine carbon dioxide from the air with water from "
              "the soil to make glucose, and they release oxygen into the air as a by-product of the process.")


@needs_data
def test_reference_outputs_pass_the_checks():
    """Ground truth: every reference output must pass the checker, so a failure on live output is a real issue."""
    bad = [(r["id"], checks.check_output(r["task_type"], r["language"], r["output"])) for r in TASKS]
    assert [b for b in bad if b[1]] == []


@needs_data
def test_hindi_marathi_markers_never_misclassify_reference_outputs():
    for r in TASKS:
        if r["language"] in ("hi", "mr"):
            assert not checks.wrong_devanagari_language(r["language"], r["output"]), r["id"]
    # recall: swapped-language output is caught for most reference outputs (short ones may carry no marker word)
    for lang, other in (("hi", "mr"), ("mr", "hi")):
        outs = [r["output"] for r in TASKS if r["language"] == lang]
        caught = sum(checks.wrong_devanagari_language(other, o) for o in outs)
        assert caught / len(outs) >= 0.7, (lang, caught, len(outs))


HI = " ".join(["प्रकाश संश्लेषण वह प्रक्रिया है जिसमें हरे पौधे अपना भोजन बनाते हैं।"] * 4)
MR = " ".join(["प्रकाशसंश्लेषण ही अशी प्रक्रिया आहे ज्यात हिरवी झाडे स्वतःचे अन्न तयार करतात."] * 4)
PASSAGES = {"en": PASSAGE, "hi": HI, "mr": MR}


@needs_data
@pytest.mark.parametrize("lang", ["en", "hi", "mr"])
@pytest.mark.parametrize("task", ["qa", "mcq"])
@pytest.mark.parametrize("diff", ["easy", "medium"])
def test_prompt_instruction_is_verbatim_from_training(lang, task, diff):
    """Every Study Mode instruction (easy/medium) must occur verbatim in the training data for that language/task/
    difficulty. Regression: Marathi medium used to insert "एक", a wording the model never saw."""
    seen = {r["instruction"] for r in TASKS if r["language"] == lang and r["task_type"] == task and r["mode"] == "study"
            and r["difficulty"] == diff}
    p = build_prompt(PASSAGES[lang], lang, task, diff)
    assert p.instruction in seen, p.instruction
    assert p.user_text == p.instruction + "\n\n" + "Passage: " + " ".join(PASSAGES[lang].split()[:300])


@pytest.mark.parametrize("lang", ["en", "hi", "mr"])
@needs_data
def test_alternate_mcq_phrasing_is_also_verbatim_from_training(lang):
    for diff in ("easy", "medium"):
        seen = {r["instruction"] for r in TASKS if r["language"] == lang and r["task_type"] == "mcq"
                and r["mode"] == "study" and r["difficulty"] == diff}
        alt = build_prompt(PASSAGES[lang], lang, "mcq", diff, variant=1).instruction
        assert alt in seen and alt != build_prompt(PASSAGES[lang], lang, "mcq", diff).instruction


@needs_data
def test_study_hard_has_no_training_examples():
    """Documented limitation: the training data has no Study Mode 'hard' records (only competitive ones)."""
    assert not [r for r in TASKS if r["mode"] == "study" and r["difficulty"] == "hard"]


# ---- language selection (regression: Marathi text with the default EN language gave "English output 85% Devanagari")
def test_marathi_text_with_english_selected_is_refused_with_a_reason():
    with pytest.raises(PromptError, match="mostly Devanagari.*Switch the language to HI or MR"):
        build_prompt(MR, "en", "mcq", "easy")
    res = backend.generate(backend.GenerationRequest(MR, "x", "en", "mcq", "easy"))
    assert not res.ok and res.status == "invalid_input" and "HI or MR" in res.message


def test_english_text_with_marathi_or_hindi_selected_is_refused():
    for lang in ("mr", "hi"):
        with pytest.raises(PromptError, match="only 0% Devanagari"):
            build_prompt(PASSAGE, lang, "qa", "easy")


def test_hindi_source_with_marathi_selected_is_warned_not_hidden(monkeypatch):
    class Stub:
        def generate(self, text):
            return dict(text="Question: कौन सा?\nAnswer: हरे पौधे।", new_tokens=4, seconds=0.1, finished=True)

    monkeypatch.setattr(backend, "model_available", lambda: (True, "ready"))
    monkeypatch.setattr(backend.model_mod.StudyMateModel, "get", classmethod(lambda cls, d: Stub()))
    hindi_long = " ".join(["यह एक पाठ है और यह हिंदी में है जो पौधों के बारे में बताता है।"] * 5)
    res = backend.generate(backend.GenerationRequest(hindi_long, "x", "mr", "qa", "easy"))
    assert res.ok and any("looks like Hindi" in w for w in res.warnings)


# ---- MCQ option quality (regression: four nearly identical options were accepted)
MARATHI_NEAR_DUP = ("Question: लोकसभेचे सभासद कोण निवडतात?\n"
                    "A) भारतातील नागरिक थेट मतदानाने लोकसभेचे सभासद निवडतात नेहमी\nB) भारतातील नागरिक थेट मतदानाने लोकसभेचे सभासद निवडतात क्वचित\nC) भारतातील नागरिक थेट मतदानाने लोकसभेचे सभासद निवडतात कधीकधी\nD) भारतातील नागरिक थेट मतदानाने लोकसभेचे सभासद निवडतात फक्त\n"
                    "Correct Answer: A\nExplanation: नागरिक थेट मतदान करतात.")
GOOD_MCQ = ("Question: Which gas do plants release?\nA) Nitrogen\nB) Oxygen\nC) Argon\nD) Helium\n"
            "Correct Answer: B\nExplanation: Plants release oxygen.")


def test_near_identical_options_are_flagged_not_accepted():
    issues = checks.check_output("mcq", "mr", MARATHI_NEAR_DUP)
    assert any("nearly identical" in i for i in issues), issues
    assert len(checks.similar_options(MARATHI_NEAR_DUP)) >= 3
    assert not any("nearly identical" in i for i in checks.check_output("mcq", "en", GOOD_MCQ))


def test_exact_duplicate_options_still_flagged():
    dup = GOOD_MCQ.replace("B) Oxygen", "A) Nitrogen".replace("A)", "B)"))
    assert any("distinct" in i for i in checks.check_output("mcq", "en", dup))


def test_exactly_one_correct_answer_required():
    two = GOOD_MCQ.replace("Explanation:", "Correct Answer: C\nExplanation:")
    assert any("exactly one 'Correct Answer" in i for i in checks.check_output("mcq", "en", two))
    none = GOOD_MCQ.replace("Correct Answer: B\n", "")
    assert any("exactly one 'Correct Answer" in i for i in checks.check_output("mcq", "en", none))


def test_correct_option_unrelated_to_source_is_flagged():
    src = "Plants release oxygen during photosynthesis in their leaves."
    assert not any("shares no words" in i for i in checks.check_output("mcq", "en", GOOD_MCQ, source=src))
    wrong = GOOD_MCQ.replace("Correct Answer: B", "Correct Answer: C")
    assert any("shares no words" in i for i in checks.check_output("mcq", "en", wrong, source=src))


@needs_data
def test_study_reference_mcqs_pass_option_checks_with_their_passage():
    n = 0
    for r in ROWS:
        if r["task_type"] == "mcq" and r["mode"] == "study":
            n += 1
            assert checks.check_output("mcq", r["language"], r["output"], source=r["input"]) == [], r["id"]
    assert n == 45


def test_mcq_is_retried_once_with_second_phrasing_and_better_result_kept(monkeypatch):
    calls = []

    class Stub:
        def generate(self, text):
            calls.append(text)
            bad = len(calls) == 1
            return dict(text=MARATHI_NEAR_DUP if bad else GOOD_MCQ, new_tokens=9, seconds=0.1, finished=True)

    monkeypatch.setattr(backend, "model_available", lambda: (True, "ready"))
    monkeypatch.setattr(backend.model_mod.StudyMateModel, "get", classmethod(lambda cls, d: Stub()))
    res = backend.generate(backend.GenerationRequest(EN_PASSAGE, "x", "en", "mcq", "easy"))
    assert len(calls) == 2 and calls[0].split("\n\n")[0] != calls[1].split("\n\n")[0]
    assert res.text == GOOD_MCQ and res.meta["retried"] is True


def test_retry_that_is_not_better_keeps_first_output_and_its_warnings(monkeypatch):
    class Stub:
        def generate(self, text):
            return dict(text=MARATHI_NEAR_DUP, new_tokens=9, seconds=0.1, finished=True)

    monkeypatch.setattr(backend, "model_available", lambda: (True, "ready"))
    monkeypatch.setattr(backend.model_mod.StudyMateModel, "get", classmethod(lambda cls, d: Stub()))
    res = backend.generate(backend.GenerationRequest(MR, "x", "mr", "mcq", "easy"))
    assert res.ok and res.text == MARATHI_NEAR_DUP and res.meta["retry_kept_first"] is True
    assert any("nearly identical" in w for w in res.warnings)        # still shown, never hidden


def test_good_mcq_and_other_tasks_are_not_retried(monkeypatch):
    calls = []

    class Stub:
        def generate(self, text):
            calls.append(1)
            return dict(text=GOOD_MCQ if "MCQ" in text or "multiple" in text else "Question: q?\nAnswer: a.",
                        new_tokens=9, seconds=0.1, finished=True)

    monkeypatch.setattr(backend, "model_available", lambda: (True, "ready"))
    monkeypatch.setattr(backend.model_mod.StudyMateModel, "get", classmethod(lambda cls, d: Stub()))
    backend.generate(backend.GenerationRequest(EN_PASSAGE, "x", "en", "mcq", "easy"))
    backend.generate(backend.GenerationRequest(EN_PASSAGE, "x", "en", "qa", "easy"))
    assert len(calls) == 2


def test_uploaded_document_text_reaches_the_model(monkeypatch):
    """The text sent to the model contains the user's document (first WORD_LIMIT words), not a placeholder."""
    seen = {}

    class Stub:
        def generate(self, text):
            seen["text"] = text
            return dict(text="Question: q?\nAnswer: a.", new_tokens=5, seconds=0.1, finished=True)

    monkeypatch.setattr(backend, "model_available", lambda: (True, "ready"))
    monkeypatch.setattr(backend.model_mod.StudyMateModel, "get", classmethod(lambda cls, d: Stub()))
    doc = "Photosynthesis " + " ".join(f"w{i}" for i in range(400))
    res = backend.generate(backend.GenerationRequest(doc, "doc.txt", "en", "qa", "hard"))
    assert res.ok and "Photosynthesis" in seen["text"] and "w298" in seen["text"] and "w299" not in seen["text"]
    assert res.prompt.truncated and res.prompt.words_used == backend.WORD_LIMIT


@pytest.mark.parametrize("task,lang,text,expect", [
    ("qa", "en", "", "empty"),
    ("qa", "en", "Question: a?\nAnswer: b.\nQuestion: c?\nAnswer: d.", "more than one Question"),
    ("qa", "en", "Question: what is it exactly?\n" + "Answer: the same long line here\n" * 4, "repeats"),
    ("mcq", "en", "Question: q?\nA) x\nB) y\nC) z\nCorrect Answer: B\nExplanation: because.", "A-D"),
    ("mcq", "en", "Question: q?\nA) x\nB) y\nC) z\nD) w\nCorrect Answer: E\nExplanation: e.", "not one of A-D"),
    ("mcq", "en", "Question: q?\nA) x\nB) x\nC) z\nD) w\nCorrect Answer: B\nExplanation: e.", "distinct"),
    ("explain", "en", "Question: q?\nA) x", "must start with 'Explanation:'"),
    ("qa", "en", "<think>hmm</think>Question: q?\nAnswer: a.", "thinking"),
    ("qa", "hi", "Question: what?\nAnswer: this", "Devanagari"),
    ("qa", "en", "प्रश्न: यह क्या है\nउत्तर: यह एक परीक्षा है और यह अच्छा है", "Devanagari"),
])
def test_checker_flags_malformed_output(task, lang, text, expect):
    assert any(expect in i for i in checks.check_output(task, lang, text)), checks.check_output(task, lang, text)


def test_checker_flags_hindi_when_marathi_requested_and_truncation():
    hindi = "Question: यह क्या है और कहाँ है?\nAnswer: यह एक नगर है और यह नदी के किनारे है। वहाँ लोग रहते हैं।"
    assert any("looks like Hindi" in i for i in checks.check_output("qa", "mr", hindi))
    assert any("token limit" in i for i in checks.check_output("qa", "en", "Question: a?\nAnswer: b.", finished=False))


@pytest.mark.parametrize("payload", [[1, 2], "text", 7, ["connected"]])
def test_remote_rejects_non_object_json(monkeypatch, payload):
    monkeypatch.setenv(remote.URL_ENV, "https://x.example")
    monkeypatch.setattr(httpx, "request", lambda m, u, **kw: httpx.Response(200, json=payload, request=httpx.Request(m, u)))
    with pytest.raises(remote.RemoteError):
        remote.status()
    res = backend.generate(backend.GenerationRequest(PASSAGE, "x", "en", "qa", "easy"))
    assert not res.ok and res.status == "not_connected" and "No output was generated" in res.message


def test_remote_never_leaks_token_in_errors(monkeypatch):
    monkeypatch.setenv(remote.URL_ENV, "https://x.example")
    monkeypatch.setenv(remote.TOKEN_ENV, "tok-SECRET-123")
    for code in (401, 500, 524):
        monkeypatch.setattr(httpx, "request", lambda m, u, c=code, **kw: httpx.Response(c, text="x", request=httpx.Request(m, u)))
        with pytest.raises(remote.RemoteError) as e:
            remote.generate(PASSAGE, "en", "qa", "easy")
        assert "tok-SECRET-123" not in str(e.value)
