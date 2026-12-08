"""Basic tests for dataset schema, validation, sample data and config template."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from studymate.data import load_jsonl, validate_file, validate_record, validate_records

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "samples" / "sample_train.jsonl"


@pytest.fixture()
def records():
    return load_jsonl(SAMPLE)


@pytest.fixture()
def mcq(records):
    return next(r for r in records if r["task_type"] == "mcq" and r["language"] == "en")


# --- sample file -----------------------------------------------------------


def test_sample_file_is_valid():
    report = validate_file(SAMPLE)
    assert report.ok, report.errors
    assert report.total == 5


def test_sample_covers_languages_and_tasks(records):
    assert {r["language"] for r in records} == {"en", "hi", "mr"}
    assert {r["task_type"] for r in records} == {"qa", "mcq"}
    assert {r["difficulty"] for r in records} == {"easy", "medium", "hard"}


def test_sample_ids_unique(records):
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids))


# --- record-level rules ----------------------------------------------------


def test_valid_record_has_no_errors(mcq):
    assert validate_record(mcq) == []


def test_non_object_record_rejected():
    assert validate_record(["not", "a", "dict"])


@pytest.mark.parametrize("field", ["id", "language", "task_type", "difficulty", "output"])
def test_missing_required_field(mcq, field):
    bad = copy.deepcopy(mcq)
    del bad[field]
    assert any(field in e for e in validate_record(bad))


def test_unknown_field_rejected(mcq):
    bad = {**mcq, "extra": 1}
    assert any("unknown" in e for e in validate_record(bad))


@pytest.mark.parametrize(
    "field,value",
    [("language", "fr"), ("task_type", "essay"), ("difficulty", "extreme")],
)
def test_invalid_enum_value(mcq, field, value):
    bad = {**mcq, field: value}
    assert validate_record(bad)


def test_empty_output_rejected(mcq):
    assert validate_record({**mcq, "output": "   "})


# --- MCQ format ------------------------------------------------------------


def test_mcq_needs_four_options(mcq):
    bad = {**mcq, "output": mcq["output"].replace("\nD) Article 21", "")}
    assert any("A-D" in e for e in validate_record(bad))


def test_mcq_correct_answer_must_be_a_to_d(mcq):
    bad = {**mcq, "output": mcq["output"].replace("Correct Answer: C", "Correct Answer: E")}
    assert any("not one of A-D" in e for e in validate_record(bad))


def test_mcq_missing_correct_answer(mcq):
    bad = {**mcq, "output": mcq["output"].replace("Correct Answer: C\n", "")}
    assert any("Correct Answer" in e for e in validate_record(bad))


def test_mcq_missing_explanation(mcq):
    out = mcq["output"].split("Explanation:")[0]
    assert any("Explanation" in e for e in validate_record({**mcq, "output": out}))


def test_mcq_duplicate_options_rejected(mcq):
    bad = {**mcq, "output": mcq["output"].replace("B) Article 15", "B) Article 14")}
    assert any("distinct" in e for e in validate_record(bad))


def test_qa_requires_answer_line(records):
    qa = next(r for r in records if r["task_type"] == "qa")
    bad = {**qa, "output": qa["output"].split("Answer:")[0]}
    assert any("Answer" in e for e in validate_record(bad))


# --- language checks -------------------------------------------------------


def test_hindi_record_with_english_output_rejected(records):
    hi = next(r for r in records if r["language"] == "hi")
    bad = {**hi, "output": hi["output"].replace("जयपुर", "Jaipur")}
    # still mostly Devanagari -> valid; fully English output must fail
    english_only = (
        "Question: Which city is the Pink City?\nA) Jaipur\nB) Jodhpur\n"
        "C) Udaipur\nD) Bikaner\nCorrect Answer: A\nExplanation: Jaipur."
    )
    assert validate_record(bad) == []
    assert any("Devanagari" in e for e in validate_record({**hi, "output": english_only}))


def test_english_record_with_devanagari_output_rejected(mcq, records):
    hi = next(r for r in records if r["language"] == "hi" and r["task_type"] == "mcq")
    assert any("Devanagari" in e for e in validate_record({**mcq, "output": hi["output"]}))


def test_id_prefix_must_match_language(mcq):
    assert validate_record({**mcq, "id": "hi-mcq-polity-0001"})


# --- collection-level rules ------------------------------------------------


def test_duplicate_ids_flagged(records):
    report = validate_records([records[0], records[0]])
    assert not report.ok
    assert any("duplicate id" in e for e in report.errors)


def test_invalid_jsonl_reports_line_number(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"id": "x"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r":2:"):
        load_jsonl(p)


def test_blank_lines_ignored(tmp_path, records):
    p = tmp_path / "ok.jsonl"
    p.write_text(
        json.dumps(records[0], ensure_ascii=False) + "\n\n", encoding="utf-8"
    )
    assert validate_file(p).ok


# --- config template + preflight script -----------------------------------


def test_qlora_config_template_is_sane():
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((ROOT / "configs" / "qlora_config.yaml").read_text(encoding="utf-8"))
    assert cfg["model"]["name_or_path"] == "Qwen/Qwen3-1.7B"
    assert cfg["quantization"]["load_in_4bit"] is True
    assert cfg["quantization"]["bnb_4bit_compute_dtype"] == "float16"  # T4 has no bf16
    assert cfg["training"]["fp16"] is True and cfg["training"]["bf16"] is False
    assert cfg["lora"]["r"] > 0


def test_preflight_runs_without_gpu():
    spec = importlib.util.spec_from_file_location(
        "kaggle_gpu_preflight", ROOT / "scripts" / "kaggle_gpu_preflight.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    report = mod.collect()
    assert {"python", "torch", "nvidia_smi", "gpu_ready", "warnings"} <= report.keys()
    assert isinstance(report["gpu_ready"], bool)


# ===========================================================================
# Step 2: four task types, mode field, new rules, pilot batch
# ===========================================================================

from studymate.data import grid_gaps, summarize  # noqa: E402

PILOT = ROOT / "data" / "raw" / "pilot_batch_01.jsonl"
BATCH_02 = ROOT / "data" / "raw" / "batch_02.jsonl"


def _passage(words: int = 70) -> str:
    return " ".join(f"word{i}" for i in range(words))


@pytest.fixture()
def explain_rec():
    return {
        "id": "en-explain-science-0001", "language": "en", "task_type": "explain",
        "mode": "study", "difficulty": "easy", "exam_style": "General Study",
        "subject": "General Science", "topic": "Atmosphere",
        "instruction": "In Study Mode, explain why the given answer is correct.",
        "input": "Question: Which gas is most abundant in the atmosphere?\nCorrect Answer: Nitrogen",
        "output": "Explanation: Nitrogen makes up about 78 per cent of dry air.",
        "source": "synthetic_draft", "reviewed": False,
    }


@pytest.fixture()
def classify_rec():
    return {
        "id": "en-classify-history-0001", "language": "en", "task_type": "classify",
        "mode": "competitive", "difficulty": "easy", "exam_style": "SSC CGL",
        "subject": "History", "topic": "Freedom struggle",
        "instruction": "In Competitive Exam Mode (SSC CGL), classify the difficulty of the question.",
        "input": "Question: Who was the first Prime Minister of independent India?",
        "output": "Difficulty: easy\nReason: It asks for one widely known fact.",
        "source": "synthetic_draft", "reviewed": False,
    }


def test_new_valid_records(explain_rec, classify_rec):
    assert validate_record(explain_rec) == []
    assert validate_record(classify_rec) == []


def test_task_types_and_modes_supported():
    from studymate.data import MODES, TASK_TYPES

    assert TASK_TYPES == ("qa", "mcq", "explain", "classify")
    assert MODES == ("study", "competitive")


def test_mode_is_required(mcq):
    bad = {k: v for k, v in mcq.items() if k != "mode"}
    assert any("mode" in e for e in validate_record(bad))


def test_invalid_mode_rejected(mcq):
    assert validate_record({**mcq, "mode": "exam"})


def test_study_mode_requires_general_study_style(explain_rec):
    assert any("General Study" in e for e in validate_record({**explain_rec, "exam_style": "UPSC Prelims"}))


def test_competitive_mode_requires_known_exam_style(classify_rec):
    assert any("exam_style" in e for e in validate_record({**classify_rec, "exam_style": "General Study"}))
    assert any("exam_style" in e for e in validate_record({**classify_rec, "exam_style": "CAT"}))


@pytest.mark.parametrize("style", ["UPSC Prelims", "SSC CGL", "Banking", "MPSC Rajyaseva", "RRB"])
def test_all_approved_exam_styles_accepted(classify_rec, style):
    assert validate_record({**classify_rec, "exam_style": style}) == []


def test_instruction_must_name_the_mode(explain_rec):
    bad = {**explain_rec, "instruction": "Explain why the given answer is correct."}
    assert any("mention the mode" in e for e in validate_record(bad))


def test_instruction_mode_label_is_language_specific(records):
    hi = next(r for r in records if r["language"] == "hi")
    wrong = {**hi, "instruction": "In Competitive Exam Mode, make a question."}
    assert any("मोड" in e for e in validate_record(wrong))


# --- explain ---------------------------------------------------------------


def test_explain_output_must_start_with_marker(explain_rec):
    assert validate_record({**explain_rec, "output": "Nitrogen is most abundant."})


def test_explain_output_rejects_extra_markers(explain_rec):
    bad = {**explain_rec, "output": explain_rec["output"] + "\nAnswer: Nitrogen"}
    assert any("only the 'Explanation:'" in e for e in validate_record(bad))


def test_explain_input_needs_question_and_answer(explain_rec):
    assert any("Correct Answer" in e for e in validate_record({**explain_rec, "input": "Question: Which gas?"}))
    assert any("Question" in e for e in validate_record({**explain_rec, "input": "Correct Answer: Nitrogen"}))


# --- classify --------------------------------------------------------------


def test_classify_label_must_match_difficulty(classify_rec):
    bad = {**classify_rec, "output": classify_rec["output"].replace("easy", "hard", 1)}
    assert any("differs" in e for e in validate_record(bad))


def test_classify_label_must_be_valid(classify_rec):
    bad = {**classify_rec, "output": classify_rec["output"].replace("Difficulty: easy", "Difficulty: simple")}
    assert any("must be one of" in e for e in validate_record(bad))


def test_classify_needs_reason(classify_rec):
    assert any("Reason" in e for e in validate_record({**classify_rec, "output": "Difficulty: easy"}))


def test_classify_input_must_not_leak_answer(classify_rec):
    bad = {**classify_rec, "input": classify_rec["input"] + "\nCorrect Answer: Nehru"}
    assert any("answer key" in e for e in validate_record(bad))


# --- shared format rules ---------------------------------------------------


def test_qa_mcq_input_needs_topic_or_passage_marker(mcq):
    assert any("Passage:" in e for e in validate_record({**mcq, "input": "Fundamental Rights"}))


def test_passage_length_is_enforced(mcq):
    short = {**mcq, "input": f"Passage: {_passage(10)}"}
    long_ = {**mcq, "input": f"Passage: {_passage(400)}"}
    ok = {**mcq, "input": f"Passage: {_passage(80)}"}
    assert any("passage has 10 words" in e for e in validate_record(short))
    assert any("passage has 400 words" in e for e in validate_record(long_))
    assert validate_record(ok) == []


def test_all_of_the_above_option_rejected(mcq):
    bad = {**mcq, "output": mcq["output"].replace("D) Article 21", "D) All of the above")}
    assert any("all/none of the above" in e for e in validate_record(bad))


def test_placeholder_text_rejected(explain_rec):
    bad = {**explain_rec, "output": "Explanation: TODO write this."}
    assert any("placeholder" in e for e in validate_record(bad))


def test_length_cap(explain_rec):
    bad = {**explain_rec, "output": "Explanation: " + "a " * 1100}
    assert any("max 2000" in e for e in validate_record(bad))


def test_reviewed_requires_source_ref(explain_rec):
    bad = {**explain_rec, "reviewed": True}
    assert any("source_ref" in e for e in validate_record(bad))
    assert validate_record({**bad, "source_ref": "NCERT Class 7 Geography"}) == []


def test_final_mode_requires_review_and_reference(explain_rec):
    errs = validate_record(explain_rec, final=True)
    assert any("reviewed: true" in e for e in errs)
    assert any("source_ref" in e for e in errs)
    good = {**explain_rec, "reviewed": True, "source_ref": "NCERT"}
    assert validate_record(good, final=True) == []


def test_unknown_field_still_rejected(explain_rec):
    assert any("unknown" in e for e in validate_record({**explain_rec, "level": 1}))


# --- collection-level rules ------------------------------------------------


def test_duplicate_question_text_flagged(explain_rec):
    twin = {**explain_rec, "id": "en-explain-science-0002"}
    report = validate_records([explain_rec, twin])
    assert any("duplicate question" in e for e in report.errors)


def test_duplicate_question_ignores_case_and_punctuation(explain_rec):
    twin = {
        **explain_rec,
        "id": "en-explain-science-0002",
        "input": "Question:  WHICH gas is most abundant in the atmosphere??\nCorrect Answer: Nitrogen",
    }
    assert any("duplicate question" in e for e in validate_records([explain_rec, twin]).errors)


def test_subject_cap_warns_in_draft_and_errors_in_final(classify_rec):
    recs = []
    for i in range(8):
        recs.append({
            **classify_rec,
            "id": f"en-classify-history-{i + 1:04d}",
            "input": f"Question: Who won battle number {i}?",
            "reviewed": True,
            "source_ref": "x",
        })
    draft = validate_records(recs)
    assert draft.ok and any("subject 'history'" in w for w in draft.warnings)
    final = validate_records(recs, final=True)
    assert any("subject 'history'" in e for e in final.errors)


def test_summarize_and_grid(records):
    s = summarize(records)
    assert s["total"] == 5 and s["mode"]["competitive"] == 5
    gaps = grid_gaps(records)
    assert len(gaps) == 3 * 4 * 2  # language x task x mode
    assert sum(target for *_, target in gaps) == 300


# --- pilot batch (drafts live in git-ignored data/raw) ----------------------


@pytest.mark.skipif(not PILOT.exists(), reason="pilot batch not present")
def test_pilot_batch_valid_and_balanced():
    recs = load_jsonl(PILOT)
    report = validate_records(recs)
    assert report.ok, report.errors
    s = summarize(recs)
    assert s["total"] == 30
    assert dict(s["language"]) == {"en": 10, "hi": 10, "mr": 10}
    assert dict(s["task_type"]) == {"qa": 9, "mcq": 9, "explain": 6, "classify": 6}
    assert dict(s["mode"]) == {"study": 15, "competitive": 15}
    # Approved after content review (8 relabels): 12/14/4. The remaining 270
    # records must supply easy 88 / medium 86 / hard 96 to reach 100 each.
    assert dict(s["difficulty"]) == {"easy": 12, "medium": 14, "hard": 4}


@pytest.mark.skipif(not PILOT.exists(), reason="pilot batch not present")
def test_pilot_records_never_auto_reviewed():
    for r in load_jsonl(PILOT):
        assert r["reviewed"] is False
        assert r["source_ref"].strip()


# --- regression: MCQ answer-letter balance must run on small datasets ------


def _mcq_set(mcq, letters: str):
    """Valid MCQ records (unique questions) whose correct answers follow `letters`."""
    recs = []
    for i, letter in enumerate(letters):
        out = mcq["output"].replace("Correct Answer: C", f"Correct Answer: {letter}")
        out = out.replace("Which Article", f"Question number {i}: which Article", 1)
        recs.append({**mcq, "id": f"en-mcq-polity-{i + 1:04d}", "output": out})
    return recs


def test_answer_balance_is_checked_below_twenty_mcqs(mcq):
    """Regression: the check used to be skipped entirely for fewer than 20 MCQs."""
    recs = _mcq_set(mcq, "AAAAAAAAA")  # 9 MCQs, every answer 'A'
    report = validate_records(recs)
    assert report.ok  # records themselves are valid; this is a dataset-level warning
    assert any("correct answer 'A' used 9/9" in w for w in report.warnings)
    assert any("correct answer 'B' used 0/9" in w for w in report.warnings)
    final = validate_records([{**r, "reviewed": True, "source_ref": "x"} for r in recs], final=True)
    assert any("correct answer 'A'" in e for e in final.errors)


def test_answer_balance_flags_four_of_nine(mcq):
    report = validate_records(_mcq_set(mcq, "AAAABBCCD"))
    assert any("'A' used 4/9" in w for w in report.warnings)


def test_best_possible_split_of_nine_passes(mcq):
    """3/2/2/2 is the most balanced split of 9 MCQs (33% max) and must not warn."""
    report = validate_records(_mcq_set(mcq, "AABBCCDDD"))
    assert not [w for w in report.warnings if "correct answer" in w]


def test_answer_balance_bounds_scale_with_size(mcq):
    # 20 MCQs: allowed 4-6 per letter. 7 'A' is too many, 5/5/5/5 passes.
    bad = validate_records(_mcq_set(mcq, "A" * 7 + "B" * 5 + "C" * 4 + "D" * 4))
    assert any("'A' used 7/20" in w and "allowed 4-6" in w for w in bad.warnings)
    good = validate_records(_mcq_set(mcq, "ABCD" * 5))
    assert not [w for w in good.warnings if "correct answer" in w]


# --- Batch 1 of the remaining 270 (data/raw/batch_02.jsonl) -----------------


@pytest.mark.skipif(not BATCH_02.exists(), reason="batch_02 not present")
def test_batch_02_valid_and_on_target():
    recs = load_jsonl(BATCH_02)
    report = validate_records(recs)
    assert report.ok, report.errors
    assert not report.warnings, report.warnings
    s = summarize(recs)
    assert s["total"] == 90
    assert dict(s["language"]) == {"en": 30, "hi": 30, "mr": 30}
    assert dict(s["task_type"]) == {"qa": 27, "mcq": 27, "explain": 18, "classify": 18}
    assert dict(s["mode"]) == {"study": 45, "competitive": 45}
    # after the approved content review: six Hard items relabelled Medium
    assert dict(s["difficulty"]) == {"easy": 29, "medium": 35, "hard": 26}


@pytest.mark.skipif(not BATCH_02.exists(), reason="batch_02 not present")
def test_batch_02_never_auto_reviewed_and_grouped():
    for r in load_jsonl(BATCH_02):
        assert r["reviewed"] is False
        assert r["source_ref"].strip()
        assert r["group_id"].startswith("g-")


@pytest.mark.skipif(not (PILOT.exists() and BATCH_02.exists()), reason="data files not present")
def test_pilot_and_batch_02_combined_have_no_duplicates():
    combined = load_jsonl(PILOT) + load_jsonl(BATCH_02)
    report = validate_records(combined)  # duplicate ids / question text are errors
    assert report.ok, report.errors
    assert len({r["id"] for r in combined}) == 120
