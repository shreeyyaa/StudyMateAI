"""StudyMate AI - Gradio app shell: dark chat-style UI with two sections (Study Mode, My Library).

Run:  python scripts/run_ui.py      (http://127.0.0.1:7860)
Deep link to a section with ?view=<key>: ?view=study or ?view=library.
"""

from __future__ import annotations

import argparse

import gradio as gr

from studymate import __version__
from studymate.ui import backend
from studymate.ui import components as c
from studymate.ui import theme
from studymate.ui.pages import html, library, study_mode

PAGES = [("study", "Study Mode"), ("library", "My Library")]
KEYS = [k for k, _ in PAGES]

TOP_LANG_CHOICES = [("EN", "en"), ("HI", "hi"), ("MR", "mr")]   # full names are in the Study Mode output summary
SPARKLE = f'<div class="sparkle">{c.icon("sparkles", 56, "#6b6f8f", 1.2)}</div>'


def footer() -> str:
    state = {"connected": "connected · draft, for evaluation only",
             "disconnected": "model server disconnected",
             "not_configured": "model not connected on this machine"}[backend.connection_status()["state"]]
    return (f'<div class="app-footer"><div><b>StudyMate AI</b> v{__version__}<span class="sep">|</span>'
            f'Powered by Qwen3-1.7B + LoRA <span class="muted">({state})</span></div>'
            '<div>Made with <span style="color:#e11d48">❤</span> for Learners</div></div>')


def build_app() -> gr.Blocks:
    with gr.Blocks(title="StudyMate AI - AI Study Assistant", fill_width=True) as demo:
        html('<div class="bg-glow"></div>')
        with gr.Row(elem_id="topbar", equal_height=True):
            with gr.Row(elem_id="nav-pill"):
                nav = {k: gr.Button(label, elem_id=f"nav-{k}", scale=0, min_width=130,
                                    elem_classes=["nav", "active"] if k == KEYS[0] else ["nav"])
                       for k, label in PAGES}
            with gr.Row(elem_id="top-right"):
                top_lang = gr.Dropdown(TOP_LANG_CHOICES, value="en", show_label=False, container=False,
                                       elem_id="lang-select", scale=0, min_width=84,
                                       info=None, filterable=False)
                html('<div class="avatar" title="Student"><span class="a">S</span></div>',
                     elem_id="avatar-box", scale=0, min_width=44)

        pages = {}
        with gr.Column(visible=True, elem_classes=["page"], elem_id="page-study") as pages["study"]:
            study = study_mode.build(top_lang)
        with gr.Column(visible=False, elem_classes=["page"], elem_id="page-library") as pages["library"]:
            lib = library.build(study)
        html(SPARKLE)
        footer_box = html(footer())

        # ---- navigation
        nav_outputs = [pages[k] for k in KEYS] + [nav[k] for k in KEYS]

        def show(target: str) -> list:
            target = target if target in KEYS else KEYS[0]
            return ([gr.update(visible=k == target) for k in KEYS]
                    + [gr.update(elem_classes=["nav", "active"] if k == target else ["nav"]) for k in KEYS])

        study_picker = [study["doc"], study["info"]]
        nav["study"].click(lambda d: show("study") + list(study["refresh"](d)), study["doc"], nav_outputs + study_picker)
        # Library lists are re-read when the section is opened (the paperclip in Study Mode can add files).
        for opener in (nav["library"], study["upload_chip"]):
            opener.click(lambda q, s: show("library") + lib["reload"](q, s), lib["reload_inputs"],
                         nav_outputs + lib["reload_outputs"])

        def use_in_study(doc_id):
            d = backend.library().get(doc_id)
            if not d or not d.usable:
                why = "Select a document first." if not d else f"{c.esc(d.name)} has no usable text. {c.esc(d.message)}"
                return show("library") + [gr.update(), gr.update(), gr.update(), c.notice("warn", "Cannot use this document", why)]
            ch = study_mode.picker_choices()
            return show("study") + [gr.update(choices=ch, value=d.id), study_mode.doc_info(d.id), "", ""]

        lib["use"].click(use_in_study, lib["select"], nav_outputs + study_picker + [study["pasted"], lib["action_msg"]])

        def on_load(request: gr.Request):
            # "view", not "page": Gradio reserves ?page= for its own multipage routing.
            # Library lists and pickers are re-read on every page load (they change on disk between visits).
            view = request.query_params.get("view", KEYS[0]) if request else KEYS[0]
            backend.connection_status(force=True)      # fresh probe of the model server on every page load
            return show(view) + lib["load"]() + [footer(), study_mode.empty_output()]

        demo.load(on_load, outputs=nav_outputs + lib["load_outputs"] + [footer_box, study["output"]])
    return demo


def launch_kwargs() -> dict:
    """Theme/CSS/JS plus access to the library folder (for document and backup downloads)."""
    return dict(theme=theme.make_theme(), css=theme.load_css(), js=theme.FORCE_DARK_JS, show_error=True,
                allowed_paths=[str(backend.library().root)])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the StudyMate AI UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args(argv)
    build_app().launch(server_name=args.host, server_port=args.port, **launch_kwargs())


if __name__ == "__main__":
    main()
