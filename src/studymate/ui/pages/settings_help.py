"""Settings (session defaults + model status) and Help & Support."""

from __future__ import annotations

import gradio as gr

from studymate.ui import backend
from studymate.ui import components as c
from studymate.ui.pages import DIFFICULTY_CHOICES, LANG_CHOICES, MODE_CHOICES, html


def status_html() -> str:
    s = backend.model_status()

    def row(k, v):
        return f'<div class="status-row"><span class="k">{c.esc(k)}</span>{v}</div>'

    smoke = s["smoke_test"]
    if smoke is None:
        smoke_v = c.pill("Not yet reported", "slate", "clock")
    elif smoke.get("status") == "completed" and smoke.get("summary"):
        sm = smoke["summary"]
        smoke_v = c.pill(f'{sm.get("format_checks_passed")}/{sm.get("tests")} format checks passed', "blue", "check")
    else:
        smoke_v = c.pill(f'Status: {smoke.get("status")}', "amber", "alert")
    return (row("Base model", c.pill(s["base_model"], "violet", "cpu"))
            + row("LoRA adapter (outputs/studymate_adapter)",
                  c.pill(f'Found · {s["adapter_mb"]} MB', "green", "check") if s["adapter_found"]
                  else c.pill("Not found", "rose", "x"))
            + row("Model inference (Study Mode)", c.pill("Connected · GPU", "green", "check") if s["inference_connected"]
                  else c.pill("Not connected", "slate", "minus"))
            + row("RAG (PDF/DOCX ingestion, retrieval)", c.pill("Not connected", "slate", "minus"))
            + row("Kaggle inference smoke test", smoke_v)
            + row("Training data", c.pill("Draft · reviewed: false", "rose", "alert")))


def build_settings() -> dict:
    html(c.page_header("Settings", "Defaults for this session and the status of the AI backend."))
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes=["card"]):
            html(c.section_head("Study defaults", "settings"))
            language = gr.Radio(LANG_CHOICES, value="en", label="Default language")
            difficulty = gr.Radio(DIFFICULTY_CHOICES, value="medium", label="Default difficulty")
            mode = gr.Radio(MODE_CHOICES, value="study", label="Default mode")
            apply = gr.Button("Apply to Study Mode", variant="primary")
            saved = html()
        with gr.Column(scale=6, elem_classes=["card"]):
            html(c.section_head("AI backend status", "cpu"))
            html(status_html())
            html(c.notice("info", "Where does the model run?",
                          "The 4-bit model runs only on a GPU host (the Kaggle UI notebook). On this laptop, which has "
                          "no NVIDIA GPU, generation stays disconnected. PDF/DOCX processing arrives with the RAG step."))
    return {"language": language, "difficulty": difficulty, "mode": mode, "apply": apply, "saved": saved}


FAQ = [
    ("What can StudyMate AI do?",
     "It is being built to generate Q&A, four-option MCQs and explanations in English, Hindi and Marathi from your "
     "own study material, in Study Mode or Competitive Exam Mode."),
    ("Why does Generate say “not connected”?",
     "The fine-tuned Qwen3-1.7B + LoRA model is trained, but it is not yet connected to this interface. "
     "No answers are invented in the meantime."),
    ("Are the mock-test questions verified?",
     "No. They are draft dataset questions (reviewed: false), shown only to demonstrate the test interface and "
     "scoring. Do not rely on them for exam preparation yet."),
    ("Which files can I upload?",
     "PDF, DOCX and TXT. TXT is read locally today; PDF and DOCX processing arrives with the RAG step."),
    ("Is my data stored?",
     "No. Uploads, answers and test results live only in your current browser session and are not saved."),
]


def build_help() -> dict:
    html(c.page_header("Help & Support", "How StudyMate AI works, and answers to common questions."))
    steps = [("upload", "violet", "1. Add material", "Upload PDF, DOCX or TXT, or paste text."),
             ("settings", "blue", "2. Choose options", "Language, task, difficulty and mode."),
             ("sparkles", "amber", "3. Generate", "Questions and explanations from your material."),
             ("trophy", "green", "4. Practise", "Timed mock tests with scoring and review.")]
    html('<div class="steps">' + "".join(
        f'<div class="step">{c.icon_badge(i, t, 46)}<b>{c.esc(h)}</b><span>{c.esc(b)}</span></div>'
        for i, t, h, b in steps) + "</div>")
    with gr.Row(equal_height=False):
        with gr.Column(scale=7, elem_classes=["card"]):
            html(c.section_head("Frequently asked questions", "help"))
            for q, a in FAQ:
                with gr.Accordion(q, open=False):
                    gr.Markdown(a)
        with gr.Column(scale=4, elem_classes=["card"]):
            html(c.section_head("Current limitations", "alert", "amber"))
            html(c.notice("warn", "Preview build",
                             "Dashboard, Library and Results show sample data. Model generation, Revision Notes and "
                             "PDF/DOCX processing are not connected. Mock-test questions are draft and unreviewed. "
                             "Hindi and Marathi content still needs fluent-speaker review."))
            html(c.notice("info", "Need help?",
                             "Contact the project maintainer with a screenshot and the steps you took."))
    return {}
