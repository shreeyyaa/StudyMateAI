# StudyMate AI

**AI Exam Preparation Assistant**

A multilingual (English, Hindi, Marathi) exam-preparation assistant that generates competitive-exam-style questions from
your own study material. It is built around **our own fine-tuned model**, not just a RAG wrapper on a pretrained one.

- **Base model:** `Qwen/Qwen3-1.7B`
- **Fine-tuning:** QLoRA supervised fine-tuning on Kaggle (NVIDIA T4)
- **Dataset:** 300 curated instruction-response examples (target; plan in docs/architecture.md section 9)
- **Grounding:** RAG over uploaded PDF / DOCX / TXT or pasted text
- **Modes:** Study Mode and Competitive Exam Mode
- **Input:** PDF, DOCX, TXT or pasted text
- **UI:** Gradio

The fine-tuned model learns: Q&A generation, four-option MCQs, correct answer + explanation, easy/medium/hard difficulty,
competitive-exam formatting, and multilingual responses. See [docs/architecture.md](docs/architecture.md).

## Status

| Step | Scope | State |
|---|---|---|
| 1 | Scaffold, schema, sample data, QLoRA config template, GPU preflight, tests | **done** |
| 2 | Dataset plan approved; schema + validator extended to 4 tasks and modes; 30-example pilot drafted | **pilot awaiting review** |
| 3+ | Dataset curation, training notebook, evaluation, RAG, Gradio UI | not started |

No model has been downloaded and no training has been run yet.

## Layout

```
configs/      QLoRA config template
data/         samples/ (committed), raw/ + processed/ (git-ignored)
docs/         architecture.md
notebooks/    Kaggle notebook (later)
scripts/      kaggle_gpu_preflight.py, validate_dataset.py
src/studymate/ data/ training/ rag/ inference/ ui/
tests/        pytest suite
```

## Local setup (Windows, CPU only)

```powershell
cd C:\AI_Development\StudyMate AI
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
```

The local environment never needs CUDA, bitsandbytes or a model download. Training dependencies are in
`requirements-train.txt` and are installed on Kaggle only.

## Run the UI (preview)

```powershell
.venv\Scripts\python scripts\run_ui.py     # http://127.0.0.1:7860  (deep link: ?view=competitive)
```

Premium dashboard with Dashboard, Study Mode, Competitive Exams (timed mock test), My Library, Results & Analytics,
Settings and Help. Model generation, Revision Notes and PDF/DOCX processing are **not connected** yet; Dashboard,
Library and Results show labelled sample data; mock-test questions are draft dataset MCQs (`reviewed: false`).

## Useful commands

```powershell
python scripts\validate_dataset.py data\samples\sample_train.jsonl   # validate a dataset file
python scripts\dataset_report.py data\raw\pilot_batch_01.jsonl --grid   # language/task/mode distribution
python scripts\kaggle_gpu_preflight.py                               # GPU/CUDA/VRAM report (run on Kaggle)
python scripts\kaggle_gpu_preflight.py --require-gpu                 # exit 1 if no usable GPU
```

## Dataset format

JSONL, one record per line, with `id, language, task_type, difficulty, exam_style, subject, topic, instruction, input,
output, source` (+ optional `reviewed`, `notes`). Outputs follow a fixed `Question: / A) B) C) D) / Correct Answer: /
Explanation:` (MCQ) or `Question: / Answer:` (Q&A) layout. Full contract in [docs/architecture.md](docs/architecture.md);
examples in [data/samples/sample_train.jsonl](data/samples/sample_train.jsonl).

The 5 sample records are synthetic illustrations for schema testing (`reviewed: false`); they are not the training set.
