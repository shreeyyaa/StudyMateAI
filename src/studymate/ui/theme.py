"""Gradio theme, CSS and the small JS hook for the StudyMate AI UI."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from studymate.ui.components import TONES, icon_uri

CSS_PATH = Path(__file__).parent / "assets" / "styles.css"

NAV_ICONS = {"dashboard": "home", "study": "book", "competitive": "trophy", "library": "folder",
             "results": "chart", "settings": "settings", "help": "help"}
TILE_ICONS = {"tile-upload": ("upload", "violet"), "tile-generate": ("chat", "blue"),
              "tile-explain": ("bulb", "amber"), "tile-notes": ("notes", "violet")}
QUICK_ICONS = {"qa-mock": ("trophy", "amber"), "qa-results": ("chart", "blue"),
               "qa-progress": ("trend", "blue"), "qa-topics": ("book", "blue")}

# Light theme only: the design is specified for a white background.
FORCE_LIGHT_JS = """
() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.toString());
  }
}
"""


def make_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.violet,
        secondary_hue=gr.themes.colors.indigo,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg,
        font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#f6f7fb",
        body_text_color="#1a1d3a",
        block_background_fill="#ffffff",
        block_border_color="#eceef6",
        block_border_width="1px",
        block_radius="14px",
        block_shadow="none",
        block_label_text_color="#4b5075",
        block_title_text_color="#1a1d3a",
        input_background_fill="#ffffff",
        input_border_color="#e3e6f0",
        input_border_color_focus="#8b6cff",
        input_radius="10px",
        button_large_radius="12px",
        button_small_radius="10px",
        button_primary_background_fill="linear-gradient(135deg, #7c5cff 0%, #4f46e5 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #6d4aff 0%, #4338ca 100%)",
        button_primary_text_color="#ffffff",
        button_primary_border_color="transparent",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_hover="#f3f0ff",
        button_secondary_border_color="#e3e6f0",
        button_secondary_text_color="#3b3f63",
        checkbox_label_background_fill="#ffffff",
        checkbox_label_background_fill_selected="#f1edff",
        checkbox_label_border_color="#e3e6f0",
        checkbox_label_border_color_selected="#8b6cff",
        checkbox_label_text_color_selected="#4c2fd8",
        checkbox_background_color_selected="#6d4aff",
        slider_color="#6d4aff",
    )


def icon_css() -> str:
    """Icons for Gradio buttons (which cannot contain HTML) via CSS data URIs."""
    rules = []
    for key, name in NAV_ICONS.items():
        rules.append(f"#nav-{key}::before{{background-image:{icon_uri(name, '#aab0e6')}}}")
        rules.append(f"#nav-{key}.active::before{{background-image:{icon_uri(name, '#ffffff')}}}")
    for eid, (name, tone) in TILE_ICONS.items():
        fg, bg = TONES[tone]
        rules.append(f"#{eid}::before{{background:{bg} {icon_uri(name, fg)} center/26px no-repeat}}")
    rules.append(f"#tile-upload::before{{background:#efeaff {icon_uri('upload', '#6d4aff')} center/26px no-repeat}}")
    for eid, (name, tone) in QUICK_ICONS.items():
        rules.append(f"#{eid}::before{{background-image:{icon_uri(name, TONES[tone][0])}}}")
    rules.append(f".qa-row::after{{background-image:{icon_uri('chevron', '#6b7194')}}}")
    return "\n".join(rules)


def load_css() -> str:
    return CSS_PATH.read_text(encoding="utf-8") + "\n/* generated icons */\n" + icon_css()
