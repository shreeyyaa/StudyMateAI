"""Study Mode: pick a My Library document (or paste text), choose language/task/difficulty, Generate.

Generation runs through studymate.ui.backend: the fine-tuned model on a GPU host, "not connected" elsewhere.
Generated text is shown exactly as returned, labelled Draft – For Evaluation Only, with format-check warnings."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from studymate.inference.prompts import STUDY_MIN_WORDS, WORD_LIMIT, explain_input
from studymate.library import LibraryError
from studymate.library.store import SUBJECTS
from studymate.ui import backend
from studymate.ui import components as c
from studymate.ui.pages import DIFFICULTY_CHOICES, LANG_CHOICES, html

TASK_CHOICES = [("Q&A", "qa"), ("MCQ", "mcq"), ("Explanation", "explain")]
LANG_NAMES = {v: k for k, v in LANG_CHOICES}
FORMATS = {
    "qa": "Question: …\nAnswer: …",
    "mcq": "Question: …\nA) …\nB) …\nC) …\nD) …\nCorrect Answer: <A-D>\nExplanation: …",
    "explain": "Explanation of why the correct option is right and the others are wrong, in the selected language.",
}

INPUT_HELP = (
    f"<b>Q&amp;A / MCQ:</b> the document or pasted passage must have at least {STUDY_MIN_WORDS} words; only the first "
    f"<b>{WORD_LIMIT} words</b> are sent to the model.<br>"
    "<b>Explanation:</b> paste an MCQ with a <code>Question:</code> line, options A)–D) and a "
    "<code>Correct Answer:</code> line. The selected document (or pasted text), if any, is added as its passage.<br>"
    "<b>Documents:</b> upload PDF, DOCX or TXT in <b>My Library</b>; only documents with extracted text are listed here.")


def doc_choices() -> list[tuple[str, str]]:
    docs = [d for d in backend.library().documents() if d.usable]
    docs.sort(key=lambda d: (d.subject.lower(), d.name.lower()))
    return [(f"{d.subject} · {d.name} ({d.words:,} words{', check text' if d.warning else ''})", d.id) for d in docs]


def picker_choices() -> list[tuple[str, str]]:
    """Dropdown choices; the first entry ("My Library", "") doubles as the empty state."""
    return [("My Library", "")] + doc_choices()


def doc_info(doc_id: str | None) -> str:
    doc = backend.library().get(doc_id)
    if not doc:
        if not doc_choices():
            return c.notice("info", "No documents yet", "Upload PDF, DOCX or TXT notes in <b>My Library</b>, then select one here.")
        return ""
    used = min(doc.words, WORD_LIMIT)
    warn = c.notice("warn", "Check the extracted text", c.esc(doc.warning)) if doc.warning else ""
    return warn + (f'<div class="req-grid">{c.pill(doc.ext.upper(), "violet", "file")}{c.pill(doc.subject, "blue", "book")}'
            f'{c.pill(f"{doc.words:,} words", "green", "list")}{c.pill(f"first {used} words used", "slate", "info")}</div>')


def empty_output() -> str:
    state = backend.connection_status()["state"]
    if state == "connected":
        status = c.pill("Fine-tuned model connected", "green", "cpu")
    elif state == "disconnected":
        status = c.pill("Model disconnected", "rose", "cpu")
    else:
        status = c.not_connected_pill()
    return (f'<div class="out-empty">{status}'
            '<span>Type or paste study text, or pick a My Library document, choose Q&amp;A, MCQ or Explanation, '
            'then press the arrow.</span></div>')


def on_generate(source, doc_id, pasted, mcq, language, task, difficulty) -> str:
    if source == "library":
        lib = backend.library()
        doc = lib.get(doc_id)
        if not doc:
            return c.notice("warn", "Select a document", "Choose a document from My Library, or switch to “Paste text”.")
        if not doc.usable:
            return c.notice("warn", f"{doc.name}: no usable text", c.esc(doc.message))
        text, name = lib.text(doc.id).strip(), doc.name
    else:
        text, name = (pasted or "").strip(), "Pasted text"

    if task == "explain":
        if not (mcq or "").strip():
            return c.notice("warn", "Add the MCQ to explain",
                            "Paste the question, options A)–D) and the <code>Correct Answer:</code> line.")
        source_text = explain_input(mcq, text)
    else:
        if not text:
            return c.notice("warn", "Add study material first", "Select a My Library document or paste text.")
        source_text = text

    res = backend.generate(backend.GenerationRequest(source_text=source_text, source_name=name, language=language,
                                                     task=task, difficulty=difficulty))
    words = len(text.split())
    chips = [c.pill(LANG_NAMES.get(language, language), "violet", "globe"),
             c.pill(backend.TASK_LABELS[task], "blue", "list"),
             c.pill(difficulty.title(), "amber", "target"),
             c.pill(name, "slate", "file"),
             c.pill(f"{words:,} words", "green", "list") if text else ""]
    parts = [c.section_head("Request summary", "list", "violet"), f'<div class="req-grid">{"".join(chips)}</div>']
    passage_used = len(source_text.split()) - len((mcq or "").split()) - 1   # words after "Passage:"
    if task == "explain" and text and source_text != (mcq or "").strip() and passage_used < words:
        parts.append(c.notice("info", "Passage shortened",
                              "Only the start of the source text is added as the passage for the explanation."))
    if res.prompt is not None and res.prompt.truncated:
        parts.append(c.notice("warn", f"Only the first {WORD_LIMIT} words were used",
                              f"The source has {res.prompt.words_total:,} words; the model received the first "
                              f"{res.prompt.words_used}. Retrieval over full documents arrives with the RAG step."))

    if res.status == "invalid_input":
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


def submit(doc_id, pasted, mcq, language, task, difficulty) -> str:
    """Typed/pasted text wins; otherwise the selected My Library document is used."""
    source = "paste" if (pasted or "").strip() else "library"
    return on_generate(source, doc_id, pasted, mcq, language, task, difficulty)


def build(language: gr.Dropdown) -> dict:
    """`language` is the top-bar language selector (EN / HI / MR); it is the language input for generation."""
    html('<div class="hero"><div class="hero-sub">Welcome to</div><h1>StudyMate AI</h1></div>')
    with gr.Row(elem_id="composer", equal_height=True):
        pasted = gr.Textbox(show_label=False, container=False, lines=1, max_lines=8, scale=1, elem_id="prompt",
                            placeholder="Ask StudyMate AI anything or upload files...")
        attach = gr.UploadButton("", file_types=[".pdf", ".docx", ".txt"], file_count="single", scale=0,
                                 min_width=44, elem_id="attach-btn", variant="secondary")
        send = gr.Button("", variant="primary", scale=0, min_width=48, elem_id="send-btn")
    with gr.Row(elem_id="chips", equal_height=True):
        chip_upload = gr.Button("Upload Study Material", elem_id="chip-upload", variant="secondary")
        task = gr.Radio(TASK_CHOICES, value="mcq", show_label=False, container=False, elem_id="task-chips")
    mcq = gr.Textbox(label="MCQ to explain", lines=5, visible=False, elem_id="mcq-box",
                     placeholder="Question: …\nA) …\nB) …\nC) …\nD) …\nCorrect Answer: B")
    with gr.Row(elem_id="pickers", equal_height=True):
        doc = gr.Dropdown(picker_choices(), value="", show_label=False, container=False, scale=0, min_width=240,
                          elem_id="study-doc", filterable=False)
        difficulty = gr.Dropdown(DIFFICULTY_CHOICES, value="medium", show_label=False, container=False, scale=0,
                                 min_width=130, elem_id="difficulty")
        clear = gr.Button("Clear", variant="secondary", elem_id="clear-btn", scale=0, min_width=70)
    info = html(doc_info(None))
    output = html(empty_output(), elem_id="study-output")
    with gr.Accordion("How input works", open=False, elem_id="input-help"):
        html(c.notice("info", "How to give input", INPUT_HELP))

    task.change(lambda t: gr.update(visible=t == "explain"), task, mcq)
    doc.change(doc_info, doc, info)

    def refresh_docs(current):
        value = current if current in [v for _, v in doc_choices()] else ""
        return gr.update(choices=picker_choices(), value=value), doc_info(value)

    def on_attach(path):
        """Paperclip: add the file to My Library and select it for Study Mode."""
        if not path:
            return gr.update(), doc_info(None), ""
        path = path if isinstance(path, str) else getattr(path, "name", str(path))
        try:
            d = backend.library().add(path, SUBJECTS[0], name=Path(path).name)
        except LibraryError as e:
            return gr.update(), doc_info(None), c.notice("warn", "Could not add the file", c.esc(str(e)))
        if not d.usable:
            return (gr.update(choices=picker_choices()), doc_info(None),
                    c.notice("warn", f"{d.name}: no usable text", c.esc(d.message)))
        msg = c.notice("success", f"{d.name} added to My Library", c.esc(d.message))
        return gr.update(choices=picker_choices(), value=d.id), doc_info(d.id), msg

    inputs = [doc, pasted, mcq, language, task, difficulty]
    send.click(submit, inputs, output)
    pasted.submit(submit, inputs, output)
    attach.upload(on_attach, attach, [doc, info, output])
    clear.click(lambda: ("", "", "", empty_output()), outputs=[pasted, mcq, doc, output])
    return {"language": language, "doc": doc, "info": info, "pasted": pasted, "refresh": refresh_docs,
            "upload_chip": chip_upload, "output": output}
