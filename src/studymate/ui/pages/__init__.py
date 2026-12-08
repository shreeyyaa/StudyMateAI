"""UI pages. Each module exposes build(), which renders the page inside the current Blocks context and returns
the components that app.py needs for cross-page wiring (navigation links, shared defaults)."""

import gradio as gr


def html(value: str = "", **kwargs) -> gr.HTML:
    """Borderless, padding-free HTML block (the cards provide their own styling)."""
    return gr.HTML(value, padding=False, container=False, **kwargs)


LANG_CHOICES =[("English", "en"), ("हिंदी · Hindi", "hi"), ("मराठी · Marathi", "mr")]
DIFFICULTY_CHOICES = [("Easy", "easy"), ("Medium", "medium"), ("Hard", "hard")]
MODE_CHOICES = [("Study Mode", "study"), ("Competitive Exam Mode", "competitive")]
