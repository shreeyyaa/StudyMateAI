"""StudyMate AI - Gradio app shell: sidebar navigation, top bar, pages and footer.

Run:  python scripts/run_ui.py      (http://127.0.0.1:7860)
Deep link to a page with ?view=<key>, e.g. ?view=competitive.
"""

from __future__ import annotations

import argparse

import gradio as gr

from studymate import __version__
from studymate.ui import components as c
from studymate.ui import theme
from studymate.ui.pages import LANG_CHOICES, html, analytics, competitive, dashboard, library, settings_help, study_mode

PAGES = [("dashboard", "Dashboard"), ("study", "Study Mode"), ("competitive", "Competitive Exams"),
         ("library", "My Library"), ("results", "Results & Analytics"), ("settings", "Settings"),
         ("help", "Help & Support")]
KEYS = [k for k, _ in PAGES]

BRAND = (f'<div class="brand"><span class="brand-logo">{c.icon("cap", 34, "#ffffff", 1.8)}</span>'
         '<h1>StudyMate AI</h1><p>Learn • Practice • Excel</p></div>')
GOAL = (f'<div class="goal-card"><span class="goal-ico">{c.icon("trophy", 44, "#ffd166", 1.8)}</span>'
        '<h4>Your Goal<br>Our Mission</h4><p>Crack exams with<br>confidence!</p></div>')
def footer() -> str:
    from studymate.ui.backend import model_available
    state = "connected · draft, for evaluation only" if model_available()[0] else "model not connected on this machine"
    return (f'<div class="app-footer"><div><b>StudyMate AI</b> v{__version__}<span class="sep">|</span>'
            f'Powered by Qwen3-1.7B + LoRA <span class="muted">({state})</span></div>'
            '<div>Made with <span style="color:#e11d48">❤</span> for Learners</div></div>')


def build_app() -> gr.Blocks:
    with gr.Blocks(title="StudyMate AI - AI Exam Preparation Assistant", fill_width=True) as demo:
        with gr.Row(elem_id="shell", equal_height=False):
            with gr.Column(elem_id="sidebar", scale=0, min_width=256):
                html(BRAND)
                nav = {k: gr.Button(label, elem_id=f"nav-{k}", elem_classes=["nav", "active"] if k == "dashboard" else ["nav"])
                       for k, label in PAGES}
                html(GOAL)

            with gr.Column(elem_id="main", scale=1):
                with gr.Row(elem_id="topbar", equal_height=True):
                    html(f'<div class="top-brand">{c.icon("cap", 24, "#6d4aff")}StudyMate AI</div>',
                         elem_classes=["topbar-spacer"], scale=1)
                    top_lang = gr.Dropdown(LANG_CHOICES, value="en", show_label=False, elem_id="lang-select",
                                           scale=0, min_width=170)
                    html('<div class="avatar"><span class="a">S</span><span class="name">Student</span></div>',
                         elem_id="avatar-box", scale=0, min_width=130)

                pages, ctx = {}, {}
                builders = {"dashboard": dashboard.build, "study": study_mode.build, "competitive": competitive.build,
                            "library": library.build, "results": analytics.build,
                            "settings": settings_help.build_settings, "help": settings_help.build_help}
                for key in KEYS:
                    with gr.Column(visible=key == "dashboard", elem_classes=["page"]) as col:
                        ctx[key] = builders[key]()
                    pages[key] = col
                html(footer())

        # ---- navigation
        nav_outputs = [pages[k] for k in KEYS] + [nav[k] for k in KEYS]

        def show(target: str) -> list:
            target = target if target in KEYS else "dashboard"
            return ([gr.update(visible=k == target) for k in KEYS]
                    + [gr.update(elem_classes=["nav", "active"] if k == target else ["nav"]) for k in KEYS])

        def goto(target: str):
            return lambda: show(target)

        for key, btn in nav.items():
            btn.click(goto(key), outputs=nav_outputs)
        for btn, target in ctx["dashboard"]["links"]:
            btn.click(goto(target), outputs=nav_outputs)

        def on_load(request: gr.Request):
            # "view", not "page": Gradio reserves ?page= for its own multipage routing.
            return show(request.query_params.get("view", "dashboard") if request else "dashboard")

        demo.load(on_load, outputs=nav_outputs)

        # ---- shared defaults
        study, settings = ctx["study"], ctx["settings"]
        top_lang.change(lambda l: (l, l), top_lang, [study["language"], ctx["competitive"]["language"]])

        def apply_defaults(l, d, m):
            return l, d, m, l, c.notice("success", "Applied", "Study Mode defaults updated for this session (not saved to disk).")

        settings["apply"].click(apply_defaults, [settings["language"], settings["difficulty"], settings["mode"]],
                                [study["language"], study["difficulty"], study["mode"], top_lang, settings["saved"]])
    return demo


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the StudyMate AI UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args(argv)
    build_app().launch(server_name=args.host, server_port=args.port, theme=theme.make_theme(), css=theme.load_css(),
                       js=theme.FORCE_LIGHT_JS, show_error=True)


if __name__ == "__main__":
    main()
