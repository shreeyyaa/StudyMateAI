"""Dashboard: welcome banner, stats, Start Learning, Quick Access, progress and recent activity (sample data)."""

from __future__ import annotations

import gradio as gr

from studymate.ui import components as c
from studymate.ui.pages import html
from studymate.ui import sample_data as sd


def build() -> dict:
    """Returns {"links": [(button, target_page), ...]}."""
    links = []
    html(c.banner("Welcome to StudyMate AI", "Your AI study partner for exams & competitive success",
                     c.sample_pill()))
    html(c.stat_cards(sd.DASHBOARD_STATS))

    with gr.Row(equal_height=True):
        with gr.Column(scale=7, elem_classes=["card"]):
            html(c.section_head("Start Learning", "sparkles"))
            with gr.Row(elem_id="start-tiles"):
                tiles = [
                    ("tile-upload", "Upload Study Material\nPDF, DOCX, TXT", ["tile", "tile-primary"]),
                    ("tile-generate", "Generate Questions\nQA / MCQ", ["tile"]),
                    ("tile-explain", "Get Explanation", ["tile"]),
                    ("tile-notes", "Create Revision Notes\nComing soon", ["tile"]),
                ]
                for eid, label, cls in tiles:
                    links.append((gr.Button(label, elem_id=eid, elem_classes=cls, min_width=0), "study"))
        with gr.Column(scale=4, elem_classes=["card"]):
            html(c.section_head("Quick Access", "zap", "amber"))
            with gr.Column(elem_classes=["quick-list"]):
                for eid, label, target in [("qa-mock", "Take a Mock Test", "competitive"),
                                           ("qa-results", "View My Results", "results"),
                                           ("qa-progress", "Track Progress", "results"),
                                           ("qa-topics", "Browse Topics", "library")]:
                    links.append((gr.Button(label, elem_id=eid, elem_classes=["qa-row"]), target))

    with gr.Row(equal_height=True):
        with gr.Column(scale=7, elem_classes=["card"]):
            html(c.section_head("Your Progress", "chart", "violet", c.sample_pill()))
            html(c.progress_panel(sd.PROGRESS))
        with gr.Column(scale=4, elem_classes=["card"]):
            html(c.section_head("Recent Activity", "clock", "violet", c.sample_pill()))
            html(c.activity(sd.RECENT_ACTIVITY))
    return {"links": links}
