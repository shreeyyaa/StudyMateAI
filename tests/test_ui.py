"""Tests for the StudyMate AI UI: backend, Study Mode with library documents, My Library rendering, app construction.

No model is loaded and no server is launched. Skipped when Gradio is not installed.
"""

from __future__ import annotations

import pytest

gr = pytest.importorskip("gradio")

from studymate.inference.prompts import EXPLAIN_MAX_WORDS, build_prompt, explain_input  # noqa: E402
from studymate.ui import backend  # noqa: E402
from studymate.ui import components as c  # noqa: E402

MCQ = "Question: Which gas do plants release?\nA) Nitrogen\nB) Oxygen\nC) Argon\nD) Helium\nCorrect Answer: B"


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDYMATE_LIBRARY_DIR", str(tmp_path / "library"))
    monkeypatch.delenv("STUDYMATE_ENABLE_MODEL", raising=False)
    return backend.library()


def test_backend_is_not_connected(lib, tmp_path, passage, sample_files):
    res = backend.generate(backend.GenerationRequest(passage, "x", "en", "mcq", "easy"))
    assert not res.ok and res.status == "not_connected" and res.text == ""
    assert backend.generate(backend.GenerationRequest("short", "x", "en", "mcq", "easy")).status == "invalid_input"
    assert backend.read_document(str(sample_files["pdf"]))[0].startswith("Photosynthesis")
    text, msg = backend.read_document(str(sample_files["blank_pdf"]))
    assert text is None and "No extractable text" in msg
    status = backend.model_status()
    assert status["inference_connected"] is False and status["library_dir"] == str(tmp_path / "library")


def test_html_escapes_untrusted_text():
    assert "<script>" not in c.table(["h"], [["<script>alert(1)</script>"]])
    assert "&lt;b&gt;" in c.pill("<b>")


def test_explain_input_adds_document_passage(passage):
    assert explain_input(MCQ) == MCQ
    with_passage = explain_input(MCQ, passage)
    assert with_passage.startswith("Passage: Photosynthesis") and with_passage.endswith(MCQ)
    long = explain_input(MCQ, " ".join(["word"] * 2000))
    assert len(long.split()) <= EXPLAIN_MAX_WORDS
    mr_body = "Passage: " + " ".join(["शब्द"] * 40) + "\nQuestion: प्रश्न काय आहे?\nA) अ\nB) ब\nC) क\nD) ड\nCorrect Answer: B"
    p = build_prompt(mr_body, "mr", "explain", "easy")
    assert "उताऱ्याच्या" in p.instruction                       # the training "with passage" Marathi wording
    assert explain_input("Passage: given\n" + MCQ, passage) == "Passage: given\n" + MCQ


def test_study_mode_uses_library_documents(lib, sample_files):
    from studymate.ui.pages import study_mode as sm
    good = lib.add(sample_files["pdf"], "Science")
    blank = lib.add(sample_files["blank_pdf"], "Science")
    assert [v for _, v in sm.doc_choices()] == [good.id]               # unusable documents are not offered
    for lang in ("en", "hi", "mr"):
        for task in ("qa", "mcq"):
            out = sm.on_generate("library", good.id, "", "", lang, task, "medium")
            if lang == "en":
                assert "Model not connected" in out and good.name in out and "Generated output" not in out
            else:   # the sample document is English: Hindi/Marathi output for it is refused, with the reason shown
                assert "language is set to" in out and "Generated output" not in out
    out = sm.on_generate("library", good.id, "", MCQ, "en", "explain", "easy")
    assert "Model not connected" in out
    assert "Add the MCQ" in sm.on_generate("library", good.id, "", "", "en", "explain", "easy")
    assert "no usable text" in sm.on_generate("library", blank.id, "", "", "en", "qa", "easy")
    assert "Select a document" in sm.on_generate("library", None, "", "", "en", "qa", "easy")
    assert "Add study material" in sm.on_generate("paste", None, "", "", "en", "qa", "easy")
    assert "at least 30 words" in sm.on_generate("paste", None, "too short", "", "en", "qa", "easy")


def test_library_page_rendering(lib, sample_files):
    from studymate.ui.pages import library as lp
    assert "library is empty" in lp.list_html()
    a = lib.add(sample_files["pdf"], "Science")
    lib.add(sample_files["docx"], "Languages")
    lib.add(sample_files["blank_pdf"], "Science")
    html = lp.list_html()
    assert html.index("Languages") < html.index("Science")           # grouped by subject, sorted
    assert "photosynthesis.pdf" in html and "No text" in html and "PDF" in html and "DOCX" in html
    assert "photosynthesis.pdf" not in lp.list_html("marathi") and "No documents match" in lp.list_html("zzz")
    assert "Languages" not in lp.list_html("", "Science")
    assert lp.subject_filter_choices() == [lp.ALL, "Languages", "Science"]
    details = lp.details_html(a.id)
    assert "Text extracted" in details and "chlorophyll" in details


def test_app_builds_without_launching(lib):
    from studymate.ui.app import KEYS, build_app, launch_kwargs
    from studymate.ui.theme import load_css, make_theme
    demo = build_app()
    assert isinstance(demo, gr.Blocks) and KEYS == ["study", "library"]
    assert "#composer" in load_css() and make_theme() is not None
    assert launch_kwargs()["allowed_paths"] == [str(lib.root)]
