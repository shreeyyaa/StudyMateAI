"""My Library: upload, organise by subject, search, view, download and delete PDF/DOCX/TXT study notes.

Files are stored on disk by studymate.library (see backend.library()). Text is extracted on upload; documents with
extracted text can be selected in Study Mode."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from studymate.library import LibraryError
from studymate.library.store import MAX_FILE_BYTES, SUBJECTS
from studymate.ui import backend
from studymate.ui import components as c
from studymate.ui.pages import html

ALL = "All subjects"
TYPE_TONE = {"pdf": "rose", "docx": "blue", "txt": "slate"}
PREVIEW_CHARS = 1500


def _size(n: int) -> str:
    return f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / (1024 * 1024):.1f} MB"


def _text_pill(d) -> str:
    if d.usable and d.warning:
        return c.pill(f"{d.words:,} words · check text", "amber", "alert")
    if d.usable:
        return c.pill(f"{d.words:,} words", "green", "check")
    return c.pill("No text" if d.status == "empty" else "Unreadable", "rose", "alert")


# ---------------------------------------------------------------- rendering

def list_html(query: str = "", subject: str = ALL) -> str:
    lib = backend.library()
    docs = lib.documents(query, "all" if subject in (ALL, None) else subject)
    if not docs:
        empty = ("No documents match your search." if lib.documents() else
                 "Your library is empty. Upload PDF, DOCX or TXT notes to get started.")
        return f'<div class="empty">{c.esc(empty)}</div>'
    groups: dict[str, list] = {}
    for d in docs:
        groups.setdefault(d.subject, []).append(d)
    out = []
    for subj in sorted(groups, key=str.lower):
        rows = [[d.name, ("html", c.pill(d.ext.upper(), TYPE_TONE.get(d.ext, "slate"), "file")),
                 d.uploaded_label, _size(d.size), ("html", _text_pill(d))] for d in groups[subj]]
        out.append(f'<div class="subject-group"><div class="subject-head">{c.icon("folder", 18)}'
                   f'<b>{c.esc(subj)}</b><span class="chip">{len(rows)}</span></div>'
                   f'{c.table(["File name", "Type", "Uploaded", "Size", "Text"], rows)}</div>')
    return f'<div class="stack">{"".join(out)}</div>'


def select_choices() -> list[tuple[str, str]]:
    docs = sorted(backend.library().documents(), key=lambda d: (d.subject.lower(), d.name.lower()))
    return [(f"{d.subject} · {d.name}", d.id) for d in docs]


def subject_filter_choices() -> list[str]:
    return [ALL] + backend.library().subjects()


def details_html(doc_id: str | None) -> str:
    lib = backend.library()
    d = lib.get(doc_id)
    if not d:
        return '<div class="empty">Select a document to view it.</div>'
    meta = (f'<div class="req-grid">{c.pill(d.ext.upper(), TYPE_TONE.get(d.ext, "slate"), "file")}'
            f'{c.pill(d.subject, "violet", "folder")}{c.pill(_size(d.size), "slate")}'
            f'{c.pill("Uploaded " + d.uploaded_label, "slate", "clock")}{_text_pill(d)}</div>')
    kind = "success" if d.usable and not d.warning else "warn"
    note = c.notice(kind, "Text extraction", c.esc(d.message)
                    + (" " + c.esc(d.warning) if d.warning else "")
                    + ("" if d.usable else " This document cannot be used in Study Mode."))
    text = lib.text(d.id)
    preview = ""
    if text:
        more = f"… ({len(text) - PREVIEW_CHARS:,} more characters)" if len(text) > PREVIEW_CHARS else ""
        preview = (f'<div class="muted">Extracted text (what Study Mode uses)</div>'
                   f'<div class="src-preview">{c.esc(text[:PREVIEW_CHARS])}{c.esc(more)}</div>')
    return f'<div class="stack"><div class="item-title" style="font-size:17px">{c.esc(d.name)}</div>{meta}{note}{preview}</div>'


# ---------------------------------------------------------------- page

def build(study: dict) -> dict:
    """`study` is Study Mode's component dict: its document picker is refreshed when the library changes."""
    html('<div class="hero hero-small"><h1>My Library</h1>'
         '<div class="hero-sub">Upload, organise and reuse your study notes (PDF, DOCX, TXT).</div></div>')
    with gr.Row(equal_height=True, elem_id="lib-top"):
        with gr.Column(scale=4, elem_classes=["card"], elem_id="lib-upload"):
            html(c.section_head("Upload documents", "upload"))
            files = gr.File(label=f"PDF, DOCX or TXT · up to {MAX_FILE_BYTES // (1024 * 1024)} MB each",
                            file_types=[".pdf", ".docx", ".txt"], file_count="multiple", height=150)
            subject = gr.Dropdown(SUBJECTS, value=SUBJECTS[0], allow_custom_value=True, label="Subject",
                                  info="Pick one or type a new subject.")
            add = gr.Button("Add to Library", variant="primary", elem_id="add-docs")
            upload_msg = html()
        with gr.Column(scale=7, elem_classes=["card"], elem_id="lib-docs"):
            html(c.section_head("Documents", "folder"))
            with gr.Row():
                query = gr.Textbox(placeholder="Search by file name or subject…", show_label=False, scale=3,
                                   elem_id="lib-search")
                subj_filter = gr.Dropdown(subject_filter_choices(), value=ALL, show_label=False, scale=1)
            listing = html(list_html())

    with gr.Column(elem_classes=["card"], elem_id="lib-view"):
        html(c.section_head("View document", "file"))
        ch = select_choices()
        select = gr.Dropdown(ch, value=ch[0][1] if ch else None, label="Document", elem_id="lib-select")
        details = html(details_html(ch[0][1] if ch else None))
        first = backend.library().file_path(ch[0][1]) if ch else None
        with gr.Row(elem_id="lib-actions"):
            use = gr.Button("Use in Study Mode", variant="primary", elem_id="use-in-study")
            download = gr.DownloadButton("Download", value=str(first) if first else None, variant="secondary",
                                         interactive=bool(first), elem_id="download-doc")
            delete = gr.Button("Delete", variant="secondary", elem_id="delete-doc")
        with gr.Row(visible=False) as confirm_row:
            confirm = gr.Button("Delete permanently", variant="stop", elem_id="confirm-delete")
            cancel = gr.Button("Cancel", variant="secondary")
        action_msg = html()

    # ---- helpers
    def view(doc_id):
        p = backend.library().file_path(doc_id) if doc_id else None
        return details_html(doc_id), gr.DownloadButton(value=str(p) if p else None, interactive=bool(p))

    def everything(q, s, selected=None):
        """Refresh list, filters, selector, viewer and Study Mode's picker after a change."""
        subjects = subject_filter_choices()
        s = s if s in subjects else ALL
        ch = select_choices()
        ids = [v for _, v in ch]
        selected = selected if selected in ids else (ids[0] if ids else None)
        study_doc, study_info = study["refresh"](None)
        return [list_html(q, s), gr.update(choices=subjects, value=s), gr.update(choices=ch, value=selected),
                *view(selected), study_doc, study_info]

    refresh_outputs = [listing, subj_filter, select, details, download, study["doc"], study["info"]]

    # ---- events
    for comp in (query, subj_filter):
        comp.change(list_html, [query, subj_filter], listing)
    select.change(view, select, [details, download])

    def on_add(paths, subj, q, s):
        if not paths:
            return [c.notice("warn", "Choose files first", "Select one or more PDF, DOCX or TXT files."), None,
                    *everything(q, s)]
        lib, ok, problems, last = backend.library(), [], [], None
        for p in paths:
            path = p if isinstance(p, str) else getattr(p, "name", str(p))
            try:
                d = lib.add(path, subj, name=Path(path).name)
                last = d.id
                line = f"{c.esc(d.name)}: {c.esc(d.message)}" + (f" {c.esc(d.warning)}" if d.warning else "")
                (ok if d.usable and not d.warning else problems).append(line)
            except LibraryError as e:
                problems.append(c.esc(str(e)))
        msg = ""
        if ok:
            msg += c.notice("success", f"Added {len(ok)} document{'s' if len(ok) != 1 else ''}", "<br>".join(ok))
        if problems:
            msg += c.notice("warn", "Needs attention", "<br>".join(problems))
        return [msg, None, *everything(q, s, last)]

    add.click(on_add, [files, subject, query, subj_filter], [upload_msg, files] + refresh_outputs)

    delete.click(lambda d: (gr.update(visible=bool(d)), "" if d else c.notice("warn", "Nothing selected", "")),
                 select, [confirm_row, action_msg])
    cancel.click(lambda: (gr.update(visible=False), ""), outputs=[confirm_row, action_msg])

    def on_delete(doc_id, q, s):
        try:
            d = backend.library().delete(doc_id)
            msg = c.notice("success", "Deleted", f"{c.esc(d.name)} was removed from the library.")
        except LibraryError as e:
            msg = c.notice("warn", "Could not delete", c.esc(str(e)))
        return [gr.update(visible=False), msg, *everything(q, s)]

    confirm.click(on_delete, [select, query, subj_filter], [confirm_row, action_msg] + refresh_outputs)

    def reload(q="", s=ALL):
        """Re-read the library without touching Study Mode's picker (used when the section is opened)."""
        return everything(q, s)[:-2]

    return {"use": use, "select": select, "action_msg": action_msg,
            "load": lambda: everything("", ALL), "load_outputs": refresh_outputs,
            "reload": reload, "reload_outputs": refresh_outputs[:-2], "reload_inputs": [query, subj_filter]}
