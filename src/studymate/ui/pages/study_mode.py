"""Study Mode: material input, options, Generate, and an output area.

Generation runs through studymate.ui.backend: the fine-tuned model on a GPU host, "not connected" elsewhere.
Generated text is shown exactly as returned, labelled Draft – For Evaluation Only, with format-check warnings."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from studymate.inference.prompts import DEFAULT_EXAM, STUDY_MIN_WORDS, TOPIC_MAX_WORDS, WORD_LIMIT
from studymate.ui import backend
from studymate.ui import components as c
from studymate.ui.pages import DIFFICULTY_CHOICES, LANG_CHOICES, MODE_CHOICES, html

TASK_CHOICES = [("Q&A", "qa"), ("MCQ", "mcq"), ("Explanation", "explain"), ("Revision Notes · coming soon", "notes")]
LANG_NAMES = {v: k for k, v in LANG_CHOICES}
FORMATS = {
    "qa": "Question: …\nAnswer: …",
    "mcq": "Question: …\nA) …\nB) …\nC) …\nD) …\nCorrect Answer: <A-D>\nExplanation: …",
    "explain": "Explanation of why the correct option is right and the others are wrong, in the selected language.",
}


INPUT_HELP = (
    f"<b>Q&amp;A / MCQ:</b> Study Mode uses a passage (at least {STUDY_MIN_WORDS} words); only the first "
    f"<b>{WORD_LIMIT} words</b> are used. Competitive Exam Mode uses a short topic (up to {TOPIC_MAX_WORDS} words).<br>"
    "<b>Explanation:</b> paste an MCQ with a <code>Question:</code> line, options A)–D) and a "
    "<code>Correct Answer:</code> line.<br><b>Files:</b> TXT only. PDF and DOCX are not connected yet (RAG step).")


def empty_output() -> str:
    ok, _ = backend.model_available()
    status = c.pill("Fine-tuned model connected", "green", "cpu") if ok else c.not_connected_pill()
    return (f'<div class="out-empty">{c.icon_badge("sparkles", "violet", 64)}<h4>Your generated content will appear here</h4>'
            '<div>Add study material, choose language, task and difficulty, then press <b>Generate</b>.</div>'
            f'<div style="margin-top:6px">{status}</div></div>')


def on_generate(file_path, pasted, language, task, difficulty, mode) -> str:
    pasted = (pasted or "").strip()
    doc_text, doc_msg, name = None, "", ""
    if file_path:
        name = Path(file_path).name
        doc_text, doc_msg = backend.read_document(file_path)
    text = pasted or (doc_text or "").strip()
    if not file_path and not pasted:
        return c.notice("warn", "Add study material first", "Paste text or upload a TXT file.")

    req = backend.GenerationRequest(source_text=text, source_name=name or "Pasted text", language=language,
                                    task=task, difficulty=difficulty, mode=mode)
    res = backend.generate(req)

    words = len(text.split())
    chips = [c.pill(LANG_NAMES.get(language, language), "violet", "globe"),
             c.pill(backend.TASK_LABELS[task], "blue", "list"),
             c.pill(difficulty.title(), "amber", "target"),
             c.pill("Study Mode" if mode == "study" else f"Competitive Exam Mode · {DEFAULT_EXAM[language]}", "slate", "cap"),
             c.pill(f"{words:,} words" if text else "text not extracted", "green" if text else "slate", "file")]
    parts = [c.section_head("Request summary", "list", "violet"), f'<div class="req-grid">{"".join(chips)}</div>']
    if file_path:
        kind = "info" if doc_text is not None else "warn"
        parts.append(c.notice(kind, f"File: {name}", c.esc(doc_msg)
                              + (" Pasted text is used as the source." if pasted and doc_text is None else "")))
    if res.prompt is not None and res.prompt.truncated:
        parts.append(c.notice("warn", f"Only the first {WORD_LIMIT} words were used",
                              f"Your text has {res.prompt.words_total:,} words; the model received the first "
                              f"{res.prompt.words_used}. Retrieval over full documents arrives with the RAG step."))

    if res.status == "coming_soon":
        parts.append(c.notice("soon", "Revision Notes · coming soon", c.esc(res.message)))
    elif res.status == "invalid_input":
        parts.append(c.notice("warn", "Input not supported for this task", c.esc(res.message)))
    elif res.status == "error":
        parts.append(c.notice("error", "Generation failed", c.esc(res.message) + " No output was generated."))
    elif res.status == "not_connected":
        parts.append(c.notice("info", "Model not connected", c.esc(res.message)))
        parts.append(f'<div class="muted">Expected output format once connected (format only, not generated content):</div>'
                     f'<div class="format-box">{c.esc(FORMATS[task])}</div>')
    else:
        tokens, secs = res.meta.get("new_tokens", 0), res.meta.get("seconds", 0)
        head = c.pill(backend.DRAFT_LABEL, "rose", "alert") + c.pill(f"{tokens} tokens · {secs}s", "slate", "clock")
        parts.append(c.section_head("Generated output", "sparkles", "violet", head))
        if res.warnings:
            items = "".join(f"<li>{c.esc(w)}</li>" for w in res.warnings)
            parts.append(c.notice("warn", "Format check: issues found",
                                  f"The output is shown exactly as generated.<ul style='margin:6px 0 0 18px'>{items}</ul>"))
        else:
            parts.append(c.notice("success", "Format check passed",
                                  "Structure and script look right. This does not check factual correctness."))
        parts.append(f'<div class="gen-output">{c.esc(res.text)}</div>')
        parts.append(c.notice("warn", backend.DRAFT_LABEL,
                              "Generated by a model fine-tuned on unreviewed draft data. Verify facts and answer keys "
                              "before use; Hindi and Marathi need fluent-speaker review."))
    if text:
        preview = text[:700] + ("…" if len(text) > 700 else "")
        parts.append(f'<div class="muted">Source preview</div><div class="src-preview">{c.esc(preview)}</div>')
    return f'<div class="stack">{"".join(parts)}</div>'


def build() -> dict:
    connected, _ = backend.model_available()
    html(c.page_header("Study Mode", "Upload material or paste text, choose your options and generate practice content.",
                       (c.pill("Fine-tuned model connected", "green", "cpu") + c.pill(backend.DRAFT_LABEL, "rose", "alert"))
                       if connected else c.not_connected_pill("Generation not connected")))
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes=["card"]):
            html(c.section_head("1 · Study material", "upload"))
            file = gr.File(label="Upload TXT (PDF/DOCX not connected yet)", file_types=[".pdf", ".docx", ".txt"],
                           file_count="single", height=130)
            pasted = gr.Textbox(label="…or paste text", lines=6, max_lines=14,
                                placeholder="Paste a passage from your notes or textbook…")
            html(c.section_head("2 · Options", "settings"))
            language = gr.Radio(LANG_CHOICES, value="en", label="Language")
            task = gr.Radio(TASK_CHOICES, value="mcq", label="Task")
            difficulty = gr.Radio(DIFFICULTY_CHOICES, value="medium", label="Difficulty")
            mode = gr.Radio(MODE_CHOICES, value="study", label="Mode")
            html(c.notice("info", "How to give input", INPUT_HELP))
            with gr.Row():
                clear = gr.Button("Clear", variant="secondary", scale=1)
                generate = gr.Button("Generate", variant="primary", elem_id="generate-btn", scale=2)
        with gr.Column(scale=6, elem_classes=["card", "output-card"]):
            html(c.section_head("Output", "sparkles"))
            output = html(empty_output())

    generate.click(on_generate, [file, pasted, language, task, difficulty, mode], [output])
    clear.click(lambda: (None, "", empty_output()), outputs=[file, pasted, output])
    return {"language": language, "difficulty": difficulty, "mode": mode}
