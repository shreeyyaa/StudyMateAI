"""Gradio theme, CSS and the small JS hook for the StudyMate AI UI."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from studymate.ui.components import icon_uri

CSS_PATH = Path(__file__).parent / "assets" / "styles.css"

# Icons for buttons (Gradio buttons cannot hold HTML): CSS id -> (icon name, colour).
BUTTON_ICONS = {
    "send-btn": ("arrow", "#ffffff"),
    "attach-btn": ("clip", "#b4b8c8"),
    "chip-upload": ("upload", "#c9cbd6"),
}

# Dark mode only: the design is a dark charcoal chat UI. Adds Gradio's `dark` class without a page reload.
FORCE_DARK_JS = """
() => {
  document.body.classList.add('dark');
  document.documentElement.style.colorScheme = 'dark';
}
"""

_DARK = {
    "body_background_fill": "#202023",
    "body_text_color": "#e8e9ef",
    "block_background_fill": "#26262a",
    "block_border_color": "rgba(255,255,255,.08)",
    "block_label_text_color": "#a6a9ba",
    "block_title_text_color": "#e8e9ef",
    "input_background_fill": "#2c2c30",
    "input_border_color": "rgba(255,255,255,.10)",
    "input_border_color_focus": "#8b6cff",
    "button_primary_background_fill": "linear-gradient(135deg, #7c5cff 0%, #4f46e5 100%)",
    "button_primary_background_fill_hover": "linear-gradient(135deg, #8b6cff 0%, #5b52f0 100%)",
    "button_primary_text_color": "#ffffff",
    "button_primary_border_color": "transparent",
    "button_secondary_background_fill": "#2a2a2e",
    "button_secondary_background_fill_hover": "#24252d",
    "button_secondary_border_color": "rgba(255,255,255,.12)",
    "button_secondary_text_color": "#d5d7e2",
    "checkbox_label_background_fill": "#2a2a2e",
    "checkbox_label_background_fill_selected": "rgba(139,108,255,.20)",
    "checkbox_label_border_color": "rgba(255,255,255,.10)",
    "checkbox_label_border_color_selected": "#8b6cff",
    "checkbox_label_text_color_selected": "#e6dfff",
    "checkbox_background_color_selected": "#7c5cff",
}


def make_theme() -> gr.themes.Base:
    values = {k: v for k, v in _DARK.items()}
    values.update({f"{k}_dark": v for k, v in _DARK.items()})
    return gr.themes.Base(
        primary_hue=gr.themes.colors.violet,
        secondary_hue=gr.themes.colors.indigo,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg,
        font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "system-ui", "sans-serif"],
    ).set(block_border_width="1px", block_radius="16px", block_shadow="none", input_radius="12px",
          button_large_radius="14px", button_small_radius="12px", slider_color="#8b6cff", **values)


def icon_css() -> str:
    """Icons for Gradio buttons (which cannot contain HTML) via CSS data URIs."""
    rules = []
    for key, (name, colour) in BUTTON_ICONS.items():
        rules.append(f"#{key}::before{{background-image:{icon_uri(name, colour)}}}")
    return "\n".join(rules)


def load_css() -> str:
    return CSS_PATH.read_text(encoding="utf-8") + "\n/* generated icons */\n" + icon_css()
