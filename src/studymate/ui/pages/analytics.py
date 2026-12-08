"""Results & Analytics: test history, scores, subject performance, weak topics, progress (sample data)."""

from __future__ import annotations

import gradio as gr

from studymate.ui import components as c
from studymate.ui.pages import html
from studymate.ui import sample_data as sd

EXAMS = ["All exams", "UPSC", "MPSC", "SSC CGL", "Banking", "RRB"]


def history_html(exam: str) -> str:
    rows = []
    for t in sd.TEST_HISTORY:
        if exam not in ("All exams", t["exam"]):
            continue
        tone = "green" if t["accuracy"] >= 80 else "violet" if t["accuracy"] >= 70 else "amber"
        rows.append([t["date"], t["exam"], t["subject"], t["score"], ("html", c.pill(f'{t["accuracy"]}%', tone)), t["time"]])
    return c.table(["Date", "Exam", "Subject", "Score", "Accuracy", "Time"], rows, "No tests for this exam yet.")


def weak_html() -> str:
    return "".join(
        f'<div class="weak">{c.icon_badge("alert", "rose", 38)}<div class="weak-body"><strong>{c.esc(topic)}</strong>'
        f'<span>{c.esc(subject)}</span></div>{c.pill(f"{acc}%", "rose")}</div>' for subject, topic, acc in sd.WEAK_TOPICS)


def build() -> dict:
    html(c.page_header("Results & Analytics", "Track your scores, accuracy and progress over time.", c.sample_pill()))
    html(c.stat_cards(sd.RESULT_STATS))
    with gr.Row(equal_height=True):
        with gr.Column(scale=7, elem_classes=["card"]):
            html(c.section_head("Accuracy Trend", "trend", "blue", c.pill("Last 8 weeks", "slate")))
            html(c.line_chart(*sd.WEEKLY_ACCURACY))
        with gr.Column(scale=4, elem_classes=["card"]):
            html(c.section_head("Subject-wise Performance", "chart", "violet"))
            html(c.hbars(sd.SUBJECT_PERFORMANCE))
    with gr.Row(equal_height=True):
        with gr.Column(scale=7, elem_classes=["card"]):
            with gr.Row(equal_height=True):
                html(c.section_head("Test History", "clock", "violet"))
                exam = gr.Dropdown(EXAMS, value="All exams", show_label=False, scale=0, min_width=170)
            history = html(history_html("All exams"))
        with gr.Column(scale=4, elem_classes=["card"]):
            html(c.section_head("Weak Topics", "target", "rose"))
            html(weak_html())
            html(c.notice("info", "Tip", "Practise weak topics in Competitive Exams with the subject filter."))
    exam.change(history_html, exam, history)
    return {}
