"""Competitive Exams: exam picker, filters and a working mock-test interface.

Questions are draft, unreviewed dataset MCQs (reviewed: false), used only to demonstrate the interface and
scoring. Results are kept in the browser session only and are not saved.
"""

from __future__ import annotations

import gradio as gr

from studymate.ui import components as c
from studymate.ui import question_bank as qb
from studymate.ui.pages import LANG_CHOICES, html

N_MAX = 10
SECONDS_PER_QUESTION = 60
EXAM_CHOICES = [("All exams", "all"), ("UPSC", "UPSC Prelims"), ("MPSC", "MPSC Rajyaseva"),
                ("SSC CGL", "SSC CGL"), ("Banking", "Banking"), ("RRB", "RRB")]
EXAM_LABEL = dict((v, k) for k, v in EXAM_CHOICES)
SUBJECT_CHOICES = [("All subjects", "all")] + [(v, k) for k, v in qb.SUBJECTS.items()]
LEVEL_CHOICES = [("All levels", "all"), ("Easy", "easy"), ("Medium", "medium"), ("Hard", "hard")]
LANG_SHORT = {"en": "English", "hi": "Hindi", "mr": "Marathi"}

DRAFT_NOTE = ("Questions come from the project's draft training dataset (<b>reviewed: false</b>). They have not been "
              "verified by a subject expert or fluent speaker and are shown only to demonstrate the mock-test "
              "interface and scoring. Scores are not saved.")


# ---------------------------------------------------------------- rendering

def availability(bank, exam, language, subject, difficulty) -> str:
    n = len(qb.filter_bank(bank, exam=exam, language=language, subject=subject, difficulty=difficulty))
    if n == 0:
        return c.notice("warn", "No questions match these filters",
                        "Try “All exams”, “All subjects” or “All levels”.")
    return c.notice("info", f"{n} draft question{'s' if n != 1 else ''} available",
                    f"A test uses up to {N_MAX} of them, with {SECONDS_PER_QUESTION} seconds per question.")


def timer_html(test) -> str:
    if not test:
        return ""
    left = qb.remaining(test)
    return (f'<div class="timer{" low" if left < 60 else ""}">{c.icon("clock", 20)}'
            f'{left // 60:02d}:{left % 60:02d}</div>')


def head_html(test) -> str:
    n = len(test["qs"])
    return (f'<div class="test-title"><h2>{c.esc(test["title"])}</h2>'
            f'<p>Question {test["cur"] + 1} of {n} · {SECONDS_PER_QUESTION}s per question · {c.draft_pill()}</p></div>')


def question_html(test) -> str:
    q = test["qs"][test["cur"]]
    meta = [c.pill(qb.SUBJECTS.get(q["subject"], "General"), "violet", "book"),
            c.pill(q["difficulty"].title(), "amber", "target"),
            c.pill(q["exam_style"] or "General", "blue", "trophy"),
            c.pill(LANG_SHORT.get(q["language"], q["language"]), "slate", "globe"),
            c.draft_pill()]
    passage = f'<div class="passage"><b>Read the passage</b>{c.esc(q["passage"])}</div>' if q.get("passage") else ""
    return (f'<div class="q-meta">{"".join(meta)}</div>{passage}<div class="q-num">Question {test["cur"] + 1}</div>'
            f'<div class="q-text">{c.esc(q["question"])}</div>')


def stats_html(test) -> str:
    n = len(test["qs"])
    answered = len(test["answers"])
    marked = len(test["marked"])
    legend = ('<div class="legend"><span><i style="background:#dcfce7"></i>Answered</span>'
              '<span><i style="background:#fff1f2"></i>Not answered</span>'
              '<span><i style="background:#fef3c7"></i>Marked for review</span>'
              '<span><i style="background:#ede9fe"></i>Answered + marked</span>'
              '<span><i style="background:#fff"></i>Not visited</span></div>')
    return (f'{legend}<div class="test-stats"><div><b>{answered}</b><span>Answered</span></div>'
            f'<div><b>{marked}</b><span>Marked</span></div><div><b>{n - answered}</b><span>Remaining</span></div></div>')


def result_html(test) -> str:
    r = test["result"]
    mins, secs = divmod(r["seconds"], 60)
    reviews = []
    for row, q in zip(r["rows"], test["qs"]):
        cls = "ok" if row["correct"] else "skip" if row["given"] is None else "bad"
        badge = (c.pill("Correct", "green", "check") if row["correct"] else
                 c.pill("Not answered", "slate", "minus") if row["given"] is None else c.pill("Incorrect", "rose", "x"))
        opts = []
        for letter, text in q["options"]:
            k = "right" if letter == q["answer"] else "wrong" if letter == row["given"] else ""
            opts.append(f'<div class="{k}">{letter}) {c.esc(text)}</div>')
        reviews.append(
            f'<div class="review {cls}"><div class="q-meta" style="margin:0">{badge}'
            f'{c.pill(qb.SUBJECTS.get(q["subject"], "General"), "violet")}{c.draft_pill()}</div>'
            f'<div class="review-q">{row["index"] + 1}. {c.esc(q["question"])}</div>'
            f'<div class="review-opts">{"".join(opts)}</div>'
            f'<div class="review-expl"><b>Answer key: {q["answer"]}</b> (draft, unreviewed) · {c.esc(q["explanation"])}</div></div>')
    timeout = c.notice("warn", "Time is up", "The test was submitted automatically.") if r["timed_out"] else ""
    return (f'<div class="card stack" style="padding:22px">{c.section_head("Test Result", "trophy", "amber", c.draft_pill())}'
            f'{timeout}<div class="result-top">{c.ring(r["pct"], 150, 14, "Score")}<div class="result-nums">'
            f'<div><b>{r["correct"]}/{r["total"]}</b><span>Correct</span></div>'
            f'<div><b>{r["wrong"]}</b><span>Incorrect</span></div>'
            f'<div><b>{r["unanswered"]}</b><span>Not answered</span></div>'
            f'<div><b>{mins}m {secs:02d}s</b><span>Time taken</span></div></div></div>'
            f'{c.notice("warn", "Practice preview only", DRAFT_NOTE)}</div>'
            f'<div class="stack" style="margin-top:18px">{"".join(reviews)}</div>')


# ---------------------------------------------------------------- page

def build() -> dict:
    bank = qb.load_bank()
    html(c.page_header("Competitive Exams", "Practise exam-style MCQs with a timed mock test.", c.draft_pill()))
    test_state = gr.State(None)
    timer = gr.Timer(1.0, active=False)

    with gr.Column(visible=True, elem_classes=["card"]) as setup:
        html(c.section_head("Choose your exam", "trophy", "amber"))
        exam = gr.Radio(EXAM_CHOICES, value="all", show_label=False, elem_classes=["exam-cards"])
        with gr.Row():
            language = gr.Dropdown(LANG_CHOICES, value="en", label="Language")
            subject = gr.Dropdown(SUBJECT_CHOICES, value="all", label="Subject")
            difficulty = gr.Dropdown(LEVEL_CHOICES, value="all", label="Difficulty")
            count = gr.Slider(3, N_MAX, value=N_MAX, step=1, label="Number of questions")
        avail = html(availability(bank, "all", "en", "all", "all"))
        start = gr.Button("Start Practice Test", variant="primary", elem_id="start-test")
        html(c.notice("warn", "Draft, unreviewed questions", DRAFT_NOTE))

    with gr.Column(visible=False) as test_panel:
        with gr.Row(elem_classes=["test-head"], equal_height=True):
            head = html(scale=1)
            clock = html(scale=0, min_width=130, elem_id="test-clock")
            submit = gr.Button("Submit Test", variant="primary", scale=0, min_width=150)
        with gr.Row(equal_height=False):
            with gr.Column(scale=7, elem_classes=["card"]):
                q_html = html()
                options = gr.Radio(choices=[], label="Choose one answer", elem_classes=["options"])
                with gr.Row():
                    prev_btn = gr.Button("‹ Previous", variant="secondary")
                    mark_btn = gr.Button("Mark for Review", variant="secondary", elem_id="mark-btn")
                    next_btn = gr.Button("Save & Next ›", variant="primary")
            with gr.Column(scale=3, elem_classes=["card"]):
                html(c.section_head("Question Palette", "list"))
                with gr.Row(elem_classes=["palette"]):
                    palette = [gr.Button(str(i + 1), elem_classes=["pal"], visible=False, min_width=0)
                               for i in range(N_MAX)]
                stats = html()

    with gr.Column(visible=False) as result_panel:
        result = html()
        again = gr.Button("Start a New Test", variant="primary")

    # ---- view helpers
    view_outputs = [head, clock, q_html, options, mark_btn, stats, *palette]

    def view(test):
        cur = test["cur"]
        pal = []
        for i in range(N_MAX):
            if i < len(test["qs"]):
                cls = ["pal", qb.status(test, i)] + (["current"] if i == cur else [])
                pal.append(gr.update(visible=True, elem_classes=cls))
            else:
                pal.append(gr.update(visible=False))
        q = test["qs"][cur]
        is_marked = cur in test["marked"]
        return [head_html(test), timer_html(test), question_html(test),
                gr.update(choices=[(f"{l})  {t}", l) for l, t in q["options"]], value=test["answers"].get(cur)),
                gr.update(value="Unmark Review" if is_marked else "Mark for Review",
                          elem_classes=["is-marked"] if is_marked else []),
                stats_html(test), *pal]

    def show_result(test):
        return [test, gr.update(visible=False), gr.update(visible=True), gr.Timer(active=False), result_html(test)]

    # ---- events
    filters = [exam, language, subject, difficulty]
    for comp in filters:
        comp.change(lambda e, l, s, d: availability(bank, e, l, s, d), filters, avail)

    def on_start(e, l, s, d, n):
        qs = qb.select(bank, int(n), exam=e, language=l, subject=s, difficulty=d)
        if not qs:
            return [None, gr.update(), gr.update(), gr.update(), gr.Timer(active=False),
                    availability(bank, e, l, s, d)] + [gr.update()] * len(view_outputs)
        title = f"{EXAM_LABEL.get(e, 'Mixed')} Practice Test" if e != "all" else "Mixed Practice Test"
        test = qb.new_test(qs, SECONDS_PER_QUESTION, title=title)
        return [test, gr.update(visible=False), gr.update(visible=True), gr.update(visible=False),
                gr.Timer(active=True), gr.update()] + view(test)

    start.click(on_start, filters + [count],
                [test_state, setup, test_panel, result_panel, timer, avail] + view_outputs)

    def on_answer(test, letter):
        if not test or test["done"]:
            return [test] + [gr.update()] * len(view_outputs)
        return [qb.answer(test, letter)] + view(test)

    options.input(on_answer, [test_state, options], [test_state] + view_outputs)

    def nav(delta):
        def f(test):
            if not test or test["done"]:
                return [test] + [gr.update()] * len(view_outputs)
            return [qb.goto(test, test["cur"] + delta)] + view(test)
        return f

    prev_btn.click(nav(-1), [test_state], [test_state] + view_outputs)
    next_btn.click(nav(+1), [test_state], [test_state] + view_outputs)

    def jump(i):
        def f(test):
            if not test or test["done"]:
                return [test] + [gr.update()] * len(view_outputs)
            return [qb.goto(test, i)] + view(test)
        return f

    for i, b in enumerate(palette):
        b.click(jump(i), [test_state], [test_state] + view_outputs)

    def on_mark(test):
        if not test or test["done"]:
            return [test] + [gr.update()] * len(view_outputs)
        return [qb.toggle_mark(test)] + view(test)

    mark_btn.click(on_mark, [test_state], [test_state] + view_outputs)

    end_outputs = [test_state, test_panel, result_panel, timer, result]

    def on_submit(test):
        if not test:
            return [None, gr.update(), gr.update(), gr.Timer(active=False), gr.update()]
        return show_result(qb.finish(test))

    submit.click(on_submit, [test_state], end_outputs)

    def on_tick(test):
        if not test or test["done"]:
            return [test, gr.update(), gr.update(), gr.Timer(active=False), gr.update(), gr.update()]
        if qb.remaining(test) <= 0:
            return show_result(qb.finish(test)) + [""]
        return [test, gr.update(), gr.update(), gr.update(), gr.update(), timer_html(test)]

    timer.tick(on_tick, [test_state], end_outputs + [clock])

    again.click(lambda: [None, gr.update(visible=True), gr.update(visible=False), gr.update(visible=False),
                         gr.Timer(active=False)],
                outputs=[test_state, setup, test_panel, result_panel, timer])
    return {"language": language}
