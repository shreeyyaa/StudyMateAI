"""My Library: documents, saved questions and revision notes, with search and filters (sample data)."""

from __future__ import annotations

import gradio as gr

from studymate.ui import components as c
from studymate.ui.pages import html
from studymate.ui import sample_data as sd

SUBJECTS = ["All subjects", "Polity", "History", "Geography", "Economy", "Science", "Environment"]
LANGS = ["All languages", "English", "Hindi", "Marathi"]
KIND_TONE = {"PDF": "rose", "DOCX": "blue", "TXT": "slate", "MCQ": "violet", "Q&A": "green"}


def _match(item: dict, query: str, subject: str, language: str, fields: tuple) -> bool:
    q = (query or "").strip().lower()
    return ((not q or any(q in str(item.get(f, "")).lower() for f in fields))
            and subject in ("All subjects", item["subject"]) and language in ("All languages", item["language"]))


def _empty(what: str) -> str:
    return f'<div class="empty">No {what} match your search.</div>'


def documents_html(query, subject, language) -> str:
    items = [d for d in sd.LIBRARY_DOCUMENTS if _match(d, query, subject, language, ("name", "subject"))]
    if not items:
        return _empty("documents")
    cards = "".join(
        f'<div class="item">{c.icon_badge("file", KIND_TONE[d["kind"]], 46)}<div><div class="item-title">{c.esc(d["name"])}</div>'
        f'<div class="item-meta"><span class="chip">{d["kind"]}</span><span class="chip">{c.esc(d["subject"])}</span>'
        f'<span class="chip">{c.esc(d["language"])}</span></div>'
        f'<div class="item-sub">{c.esc(d["size"])} · added {c.esc(d["added"])}</div></div></div>' for d in items)
    return f'<div class="item-list">{cards}</div>'


def questions_html(query, subject, language) -> str:
    items = [q for q in sd.SAVED_QUESTIONS if _match(q, query, subject, language, ("text", "subject"))]
    rows = [[q["text"], ("html", c.pill(q["kind"], KIND_TONE[q["kind"]])), q["subject"], q["language"], q["difficulty"]]
            for q in items]
    return c.table(["Question", "Type", "Subject", "Language", "Difficulty"], rows, "No saved questions match your search.")


def notes_html(query, subject, language) -> str:
    items = [n for n in sd.REVISION_NOTES if _match(n, query, subject, language, ("title", "subject"))]
    head = c.notice("soon", "Revision Notes · coming soon",
                    "Note generation is not connected and is not a fine-tuned model capability. Cards below are placeholders.")
    if not items:
        return head + _empty("revision notes")
    cards = "".join(
        f'<div class="item">{c.icon_badge("notes", "violet", 46)}<div><div class="item-title">{c.esc(n["title"])}</div>'
        f'<div class="item-meta"><span class="chip">{c.esc(n["subject"])}</span><span class="chip">{c.esc(n["language"])}</span></div>'
        f'<div class="item-sub">{c.esc(n["summary"])} · updated {c.esc(n["updated"])}</div></div></div>' for n in items)
    return f'<div class="stack">{head}<div class="item-list">{cards}</div></div>'


def build() -> dict:
    html(c.page_header("My Library", "Your uploaded documents, saved questions and revision notes.", c.sample_pill()))
    with gr.Column(elem_classes=["card"]):
        with gr.Row():
            query = gr.Textbox(placeholder="Search documents, questions and notes…", show_label=False, scale=3)
            subject = gr.Dropdown(SUBJECTS, value="All subjects", show_label=False, scale=1)
            language = gr.Dropdown(LANGS, value="All languages", show_label=False, scale=1)
        with gr.Tabs():
            with gr.Tab(f"Documents ({len(sd.LIBRARY_DOCUMENTS)})"):
                docs = html(documents_html("", "All subjects", "All languages"))
            with gr.Tab(f"Saved Questions ({len(sd.SAVED_QUESTIONS)})"):
                qs = html(questions_html("", "All subjects", "All languages"))
            with gr.Tab(f"Revision Notes ({len(sd.REVISION_NOTES)})"):
                notes = html(notes_html("", "All subjects", "All languages"))

    def refresh(q, s, l):
        return documents_html(q, s, l), questions_html(q, s, l), notes_html(q, s, l)

    for comp in (query, subject, language):
        comp.change(refresh, [query, subject, language], [docs, qs, notes])
    return {}
