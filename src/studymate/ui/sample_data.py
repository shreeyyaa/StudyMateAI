"""Preview-only sample data for the UI.

Nothing in this module is real user data, real test results or model output. Every page that shows it carries a
"Sample data · preview" label. Replace these with real sources when progress tracking and storage exist.
"""

DASHBOARD_STATS = [
    dict(icon="book", tone="violet", label="Total Topics", value="24", delta="+2 this week"),
    dict(icon="check", tone="green", label="Practice Questions", value="1,250", delta="+120 this week"),
    dict(icon="trophy", tone="amber", label="Mock Tests", value="12", delta="+1 this week"),
    dict(icon="trend", tone="blue", label="Accuracy", value="87%", delta="+5% this month"),
]

PROGRESS = dict(
    overall=78,
    rows=[("Study Mode", "85%", "#3b82f6"), ("Mock Tests", "72%", "#f59e0b"), ("Weak Topics", "2", "#6d4aff")],
    weeks=["W1", "W2", "W3", "W4"],
    weekly=[42, 55, 64, 78],
)

RECENT_ACTIVITY = [
    ("check", "green", "Completed: Polity MCQ Test", "2 hours ago"),
    ("book", "violet", "Studied: Indian History", "4 hours ago"),
    ("star", "amber", "Scored 85% in Mock Test", "1 day ago"),
    ("upload", "blue", "Uploaded: Geography notes.pdf", "2 days ago"),
]

LIBRARY_DOCUMENTS = [
    dict(name="Indian Polity - Fundamental Rights.pdf", kind="PDF", size="1.8 MB", subject="Polity", language="English", added="05 Dec 2026"),
    dict(name="Class 8 Science - Light and Sound.docx", kind="DOCX", size="640 KB", subject="Science", language="English", added="04 Dec 2026"),
    dict(name="भारत का भूगोल - नदियाँ.pdf", kind="PDF", size="2.3 MB", subject="Geography", language="Hindi", added="03 Dec 2026"),
    dict(name="महाराष्ट्राचा इतिहास - टिपणे.txt", kind="TXT", size="48 KB", subject="History", language="Marathi", added="02 Dec 2026"),
    dict(name="Economy - Budget basics.txt", kind="TXT", size="32 KB", subject="Economy", language="English", added="30 Nov 2026"),
    dict(name="पर्यावरण - पारिस्थितिकी तंत्र.docx", kind="DOCX", size="910 KB", subject="Environment", language="Hindi", added="28 Nov 2026"),
]

SAVED_QUESTIONS = [
    dict(text="Which gas do green plants release during photosynthesis?", kind="MCQ", subject="Science", language="English", difficulty="Easy"),
    dict(text="Explain the difference between Fundamental Rights and Directive Principles.", kind="Q&A", subject="Polity", language="English", difficulty="Medium"),
    dict(text="गंगा नदी का उद्गम स्थल कौन सा है?", kind="MCQ", subject="Geography", language="Hindi", difficulty="Easy"),
    dict(text="What is meant by fiscal deficit?", kind="Q&A", subject="Economy", language="English", difficulty="Medium"),
    dict(text="शिवाजी महाराजांच्या अष्टप्रधान मंडळाची माहिती लिहा.", kind="Q&A", subject="History", language="Marathi", difficulty="Hard"),
    dict(text="Which of these is a renewable source of energy?", kind="MCQ", subject="Environment", language="English", difficulty="Easy"),
]

REVISION_NOTES = [
    dict(title="Monsoon and Indian climate", subject="Geography", language="English", updated="04 Dec 2026",
         summary="Placeholder note card. Revision-note generation is not connected yet."),
    dict(title="Parliament: structure and functions", subject="Polity", language="English", updated="01 Dec 2026",
         summary="Placeholder note card. Revision-note generation is not connected yet."),
    dict(title="प्रकाश संश्लेषण - मुख्य बिंदु", subject="Science", language="Hindi", updated="29 Nov 2026",
         summary="Placeholder note card. Revision-note generation is not connected yet."),
    dict(title="महागाई आणि चलनविषयक धोरण", subject="Economy", language="Marathi", updated="27 Nov 2026",
         summary="Placeholder note card. Revision-note generation is not connected yet."),
]

TEST_HISTORY = [
    dict(date="07 Dec 2026", exam="SSC CGL", subject="Polity", score="17/20", accuracy=85, time="18 min"),
    dict(date="05 Dec 2026", exam="UPSC", subject="History", score="15/20", accuracy=75, time="24 min"),
    dict(date="03 Dec 2026", exam="Banking", subject="Economy", score="12/20", accuracy=60, time="21 min"),
    dict(date="01 Dec 2026", exam="MPSC", subject="Geography", score="14/20", accuracy=70, time="22 min"),
    dict(date="28 Nov 2026", exam="RRB", subject="Science", score="13/20", accuracy=65, time="19 min"),
    dict(date="25 Nov 2026", exam="SSC CGL", subject="Environment", score="16/20", accuracy=80, time="17 min"),
]

RESULT_STATS = [
    dict(icon="trophy", tone="violet", label="Tests Taken", value="12", delta="+3 this month"),
    dict(icon="target", tone="green", label="Average Score", value="78%", delta="+6% this month"),
    dict(icon="star", tone="amber", label="Best Score", value="92%", delta="SSC CGL · Polity"),
    dict(icon="check", tone="blue", label="Questions Answered", value="240", delta="+60 this month"),
]

SUBJECT_PERFORMANCE = [("Polity", 88), ("History", 81), ("Environment", 77), ("Geography", 74),
                       ("Science", 69), ("Economy", 63)]

WEAK_TOPICS = [
    ("Economy", "Monetary policy tools", 58),
    ("Science", "Electricity and circuits", 61),
    ("Geography", "Indian river systems", 64),
]

WEEKLY_ACCURACY = (["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8"], [62, 66, 65, 71, 74, 78, 82, 87])
