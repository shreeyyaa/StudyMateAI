"""Prompt builder, output checks and backend wiring for the fine-tuned model. No model is loaded (torch-free)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from studymate.inference import model as model_mod
from studymate.inference.checks import check_output
from studymate.inference.prompts import (
    EXPLAIN_HELP,
    TEMPLATES,
    WORD_LIMIT,
    PromptError,
    build_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "train.jsonl"
PASSAGE = ("Photosynthesis is the process by which green plants prepare their own food. Leaves contain chlorophyll, "
           "which captures sunlight. Using this energy, plants combine carbon dioxide from the air with water from "
           "the soil to make glucose, and they release oxygen into the air as a by-product of the process.")
MCQ = "Question: Which gas do plants release?\nA) Nitrogen\nB) Oxygen\nC) Argon\nD) Helium\nCorrect Answer: B"


def _train_records():
    if not TRAIN.is_file():
        pytest.skip("data/processed/train.jsonl not present")
    return [json.loads(line) for line in TRAIN.open(encoding="utf-8") if line.strip()]


@pytest.mark.parametrize("lang", ["en", "hi", "mr"])
@pytest.mark.parametrize("task", ["qa", "mcq"])
@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_study_prompt_matches_training_layout(lang, task, difficulty):
    p = build_prompt(PASSAGE, lang, task, difficulty, "study")
    assert p.input.startswith("Passage: ") and not p.truncated and p.exam is None
    assert p.user_text == p.instruction + "\n\n" + p.input
    assert "{" not in p.instruction


@pytest.mark.parametrize("lang,exam", [("en", "UPSC Prelims"), ("hi", "UPSC Prelims"), ("mr", "MPSC Rajyaseva")])
def test_competitive_prompt_uses_topic_and_exam(lang, exam):
    p = build_prompt("Viceroys of British India", lang, "mcq", "medium", "competitive")
    assert p.input == "Topic: Viceroys of British India" and f"({exam})" in p.instruction and p.exam == exam
    with pytest.raises(PromptError, match="short topic"):
        build_prompt(PASSAGE, lang, "qa", "hard", "competitive")


def test_truncates_to_word_limit():
    long_text = " ".join(f"w{i}" for i in range(WORD_LIMIT + 120))
    p = build_prompt(long_text, "en", "qa", "easy", "study")
    assert p.truncated and p.words_total == WORD_LIMIT + 120 and p.words_used == WORD_LIMIT
    assert p.input.split()[-1] == f"w{WORD_LIMIT - 1}"


def test_study_mode_rejects_too_short_and_empty():
    with pytest.raises(PromptError, match="at least"):
        build_prompt("Photosynthesis", "en", "qa", "easy", "study")
    with pytest.raises(PromptError, match="Add study material"):
        build_prompt("   ", "hi", "mcq", "easy", "study")
    with pytest.raises(PromptError):
        build_prompt(PASSAGE, "en", "notes", "easy", "study")


def test_explain_requires_mcq_with_correct_answer():
    with pytest.raises(PromptError) as e:
        build_prompt(PASSAGE, "en", "explain", "easy", "study")
    assert str(e.value) == EXPLAIN_HELP
    p = build_prompt(MCQ, "en", "explain", "easy", "study")
    assert p.input == MCQ and p.instruction == TEMPLATES["en"][("explain", "study")]
    with_passage = build_prompt("Passage: " + PASSAGE + "\n" + MCQ, "hi", "explain", "easy", "study")
    assert with_passage.instruction == TEMPLATES["hi"][("explain", "study_passage")]
    comp = build_prompt(MCQ, "mr", "explain", "hard", "competitive")
    assert "(MPSC Rajyaseva)" in comp.instruction


def test_instructions_follow_training_phrasing():
    """Most built instructions appear verbatim in the training data (exact wording the model learned)."""
    rows = _train_records()
    seen = {r["instruction"] for r in rows}
    hits = total = 0
    for r in rows:
        if r["task_type"] not in ("qa", "mcq") or r["exam_style"] not in ("General Study", "UPSC Prelims", "MPSC Rajyaseva"):
            continue
        if r["mode"] == "competitive" and r["exam_style"] != {"en": "UPSC Prelims", "hi": "UPSC Prelims",
                                                              "mr": "MPSC Rajyaseva"}[r["language"]]:
            continue
        text = "Viceroys of British India" if r["mode"] == "competitive" else PASSAGE
        total += 1
        hits += build_prompt(text, r["language"], r["task_type"], r["difficulty"], r["mode"]).instruction in seen
    assert total and hits / total >= 0.5, (hits, total)


def test_checks_pass_on_training_references_and_flag_problems():
    rows = _train_records()
    for r in rows:
        if r["task_type"] in ("qa", "mcq", "explain"):
            assert check_output(r["task_type"], r["language"], r["output"]) == [], r["id"]
    mcq = next(r for r in rows if r["task_type"] == "mcq" and r["language"] == "en")["output"]
    assert any("A-D" in i for i in check_output("mcq", "en", mcq.replace("D) ", "E) ")))
    assert check_output("qa", "hi", "Question: What?\nAnswer: English only.")       # wrong script
    assert any("token limit" in i for i in check_output("qa", "en", "Question: a\nAnswer: b", finished=False))
    assert check_output("explain", "en", "Question: x\nExplanation: y")              # must start with Explanation:
    assert check_output("qa", "en", "  ") == ["the model returned an empty output"]


def test_model_disabled_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv(model_mod.ENABLE_ENV, raising=False)
    ok, why = model_mod.availability(tmp_path)
    assert not ok and "disabled" in why
    monkeypatch.setenv(model_mod.ENABLE_ENV, "1")
    ok, why = model_mod.availability(tmp_path)
    assert not ok and "missing" in why


def test_backend_returns_model_text_unmodified(monkeypatch):
    pytest.importorskip("gradio")
    from studymate.ui import backend

    raw = "Question: Which gas is released?\nAnswer: Oxygen is released.  "

    class FakeModel:
        def generate(self, user_text):
            assert "\n\nPassage: " in user_text
            return dict(text=raw, prompt_tokens=120, new_tokens=20, seconds=1.0, finished=True)

    monkeypatch.setattr(backend, "model_available", lambda: (True, "ready"))
    monkeypatch.setattr(model_mod.StudyMateModel, "get", classmethod(lambda cls, d: FakeModel()))
    res = backend.generate(backend.GenerationRequest(PASSAGE, "x", "en", "qa", "easy", "study"))
    assert res.ok and res.text == raw and res.warnings == []
    bad = backend.generate(backend.GenerationRequest(PASSAGE, "x", "hi", "qa", "easy", "study"))
    assert bad.ok and bad.text == raw and bad.warnings                               # flagged, not altered
