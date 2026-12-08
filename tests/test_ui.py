"""Tests for the StudyMate AI UI: question bank, mock-test scoring, backend stubs and app construction.

No model is loaded and no server is launched. Skipped when Gradio is not installed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

from studymate.ui import backend  # noqa: E402
from studymate.ui import components as c  # noqa: E402
from studymate.ui import question_bank as qb  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "sample_train.jsonl"

MCQ_RECORD = {
    "id": "en-mcq-science-9999", "language": "en", "task_type": "mcq", "difficulty": "easy",
    "exam_style": "SSC CGL", "reviewed": False,
    "output": "Question: Which planet is called the Red Planet?\nA) Venus\nB) Mars\nC) Jupiter\nD) Mercury\n"
              "Correct Answer: B\nExplanation: Iron oxide on its surface makes Mars look red.",
}


def test_parse_mcq_valid_and_invalid():
    m = qb.parse_mcq(MCQ_RECORD)
    assert m and m.answer == "B" and m.subject == "science" and m.reviewed is False
    assert [l for l, _ in m.options] == ["A", "B", "C", "D"] and m.question.startswith("Which planet")
    assert m.passage == ""
    assert qb.parse_mcq({**MCQ_RECORD, "input": "Passage: Mars has iron oxide dust."}).passage == "Mars has iron oxide dust."
    assert qb.parse_mcq({**MCQ_RECORD, "task_type": "qa"}) is None
    assert qb.parse_mcq({**MCQ_RECORD, "output": MCQ_RECORD["output"].replace("D) Mercury\n", "")}) is None
    assert qb.parse_mcq({**MCQ_RECORD, "output": MCQ_RECORD["output"].replace("Answer: B", "Answer: E")}) is None


def test_bank_loads_and_is_all_draft():
    bank = qb.load_bank()
    assert bank, "no MCQs loaded"
    assert all(len(m.options) == 4 and m.answer in qb.LETTERS for m in bank)
    assert not any(m.reviewed for m in bank), "UI labels every question as draft; a reviewed one needs a label change"
    assert qb.load_bank([SAMPLE]), "fallback sample file has no MCQs"


def test_filter_and_select_are_deterministic():
    bank = qb.load_bank()
    en = qb.filter_bank(bank, language="en")
    assert en and all(m.language == "en" for m in en)
    a = qb.select(bank, 5, seed=1, language="en")
    b = qb.select(bank, 5, seed=1, language="en")
    assert [m.id for m in a] == [m.id for m in b] and len(a) == min(5, len(en))
    assert qb.select(bank, 5, exam="No Such Exam") == []


def test_mock_test_flow_and_scoring():
    q = qb.parse_mcq(MCQ_RECORD)
    test = qb.new_test([q, q, q], seconds_per_question=60, now=1000.0)
    assert qb.remaining(test, now=1030.0) == 150
    qb.answer(test, "B")                       # q1 correct
    qb.goto(test, 1); qb.answer(test, "A")     # q2 wrong
    qb.toggle_mark(test)
    assert qb.status(test, 1) == "answered-marked" and qb.status(test, 2) == "unvisited"
    qb.toggle_mark(test)
    assert qb.status(test, 1) == "answered"
    qb.goto(test, 99)
    assert test["cur"] == 2 and qb.status(test, 2) == "visited"
    qb.answer(test, "Z")                       # invalid letters are ignored
    qb.finish(test, now=1100.0)
    r = test["result"]
    assert (r["correct"], r["wrong"], r["unanswered"], r["total"]) == (1, 1, 1, 3)
    assert r["pct"] == 33.3 and r["seconds"] == 100 and not r["timed_out"]
    qb.finish(test, now=5000.0)                # finishing twice keeps the first result
    assert test["result"]["seconds"] == 100


def test_timeout_is_reported():
    test = qb.new_test([qb.parse_mcq(MCQ_RECORD)], seconds_per_question=10, now=0.0)
    qb.finish(test, now=50.0)
    assert test["result"]["timed_out"] and test["result"]["seconds"] == 10


PASSAGE = ("Photosynthesis is the process by which green plants prepare their own food. Leaves contain chlorophyll, "
           "which captures sunlight. Using this energy, plants combine carbon dioxide from the air with water from "
           "the soil to make glucose, and they release oxygen into the air as a by-product of the process.")


def test_backend_is_not_connected(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDYMATE_ENABLE_MODEL", raising=False)
    req = backend.GenerationRequest(PASSAGE, "x", "en", "mcq", "easy", "study")
    res = backend.generate(req)
    assert not res.ok and res.status == "not_connected" and res.text == ""
    assert backend.generate(backend.GenerationRequest("short", "x", "en", "mcq", "easy", "study")).status == "invalid_input"
    notes = backend.generate(backend.GenerationRequest("text", "x", "en", "notes", "easy", "study"))
    assert notes.status == "coming_soon" and "not a fine-tuned" in notes.message
    txt = tmp_path / "a.txt"
    txt.write_text("प्रकाश संश्लेषण", encoding="utf-8")
    assert backend.read_document(str(txt))[0] == "प्रकाश संश्लेषण"
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    text, msg = backend.read_document(str(pdf))
    assert text is None and "not connected" in msg
    status = backend.model_status()
    assert status["inference_connected"] is False and status["rag_connected"] is False


def test_html_escapes_untrusted_text():
    assert "<script>" not in c.table(["h"], [["<script>alert(1)</script>"]])
    assert "&lt;b&gt;" in c.pill("<b>")


def test_study_mode_generate_never_fakes_output(monkeypatch):
    monkeypatch.delenv("STUDYMATE_ENABLE_MODEL", raising=False)
    from studymate.ui.pages import study_mode
    html = study_mode.on_generate(None, PASSAGE, "en", "mcq", "easy", "study")
    assert "Model not connected" in html and "format only" in html and "Generated output" not in html
    assert "Correct Answer:" in study_mode.on_generate(None, PASSAGE, "en", "explain", "easy", "study")
    assert "Add study material" in study_mode.on_generate(None, "", "en", "qa", "easy", "study")
    assert "coming soon" in study_mode.on_generate(None, "text", "en", "notes", "easy", "study")


def test_app_builds_without_launching():
    from studymate.ui.app import KEYS, build_app
    from studymate.ui.theme import load_css, make_theme
    demo = build_app()
    assert isinstance(demo, gr.Blocks) and len(KEYS) == 7
    assert "#sidebar" in load_css() and make_theme() is not None
