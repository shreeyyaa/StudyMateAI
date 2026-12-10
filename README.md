# StudyMate AI

**AI Study Assistant**

A multilingual (English, Hindi, Marathi) study assistant that generates Q&A, MCQs and explanations from your own study
material. It is built around **our own fine-tuned model**, not just a RAG wrapper on a pretrained one.

- **Base model:** `Qwen/Qwen3-1.7B`
- **Fine-tuning:** QLoRA supervised fine-tuning on Kaggle (NVIDIA T4)
- **Dataset:** 300 curated instruction-response examples (target; plan in docs/architecture.md section 9)
- **App sections:** **Study Mode** (Q&A, MCQ, Explanation) and **My Library** (PDF / DOCX / TXT notes)
- **Mode:** General Study only
- **Source material:** a My Library document or pasted text (first 300 words; RAG over full documents is planned)
- **App:** Gradio UI (the only interface) · My Library file storage · optional model server on the Kaggle GPU (FastAPI)

The fine-tuned model learns: Q&A generation, four-option MCQs, correct answer + explanation, easy/medium/hard difficulty,
and multilingual responses. The training data also contain competitive-exam-style records, but the application exposes
only General Study. See [docs/architecture.md](docs/architecture.md).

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
scripts/      run_ui.py (the app), run_api.py (model server / API), kaggle_gpu_preflight.py, validate_dataset.py
src/studymate/ ui/ (Gradio app) library/ inference/ api/ (FastAPI model server) data/ training/ rag/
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

## Architecture

```
 Browser ── Gradio UI (src/studymate/ui, your laptop, http://127.0.0.1:7860)
              ├─ My Library: files + extracted text + JSON index in library/ (disk)
              └─ Study Mode ──HTTPS + token──▶ model server on Kaggle T4   (optional)
                                               (FastAPI, role "model", Qwen3-1.7B + LoRA,
                                                via Cloudflare quick tunnel)
```

All study logic stays in Python: text extraction (`studymate.library`), prompts (`studymate.inference.prompts`),
format checks and the model (`studymate.inference`). The laptop never runs the model. FastAPI is kept only as the
model server that runs on Kaggle.

## Run the app locally

```powershell
cd C:\AI_Development\StudyMateAI
.venv\Scripts\pip install -r requirements.txt      # once
.venv\Scripts\python scripts\run_ui.py             # open http://127.0.0.1:7860
```

Deep links: `?view=study` and `?view=library`. Options: `--host`, `--port`.

Settings (environment variables, all optional):

| Variable | Default | Meaning |
|---|---|---|
| `STUDYMATE_LIBRARY_DIR` | `<project>/library` | where uploaded files and extracted text are stored |
| `STUDYMATE_REMOTE_URL` / `STUDYMATE_REMOTE_TOKEN` | unset | Kaggle model server URL and access token (see below) |

## Connect the Kaggle GPU model

**Adapter release:** the trained adapter is published as
[`model-v1.0.0`](https://github.com/shreeyyaa/StudyMateAI/releases/tag/model-v1.0.0) (asset
`studymate-qlora-adapter.zip`, 66,649,176 bytes, sha256 `252e7a7d446ae3aa6904b2c073c7ba36a20b9a0f7768ea57c20a981e37400a09`).
Its files are byte-identical to `outputs/studymate_adapter/` (Qwen3-1.7B base, LoRA r=16, alpha 32). The Kaggle
notebooks accept either that file name or `studymate_adapter.zip`.

1. Upload `outputs/studymate_code.zip` (rebuild it any time with `python scripts/build_code_zip.py`; it packs
   `src/studymate`, the run scripts, requirements and the local dataset files, no weights) and the adapter zip as Kaggle notebook
   inputs, and open `outputs/studymate_model_server_kaggle.ipynb` (Accelerator **GPU T4**, Internet **On**).
2. Run all cells. The notebook loads the model, runs one real readiness generation, starts the model server
   (`STUDYMATE_ROLE=model`, token-protected, only `/api/model/status` and `/api/model/generate`), opens a Cloudflare
   quick tunnel and prints three PowerShell lines.
3. On the laptop, stop `run_ui.py` if it is running, paste the three lines (they set `STUDYMATE_REMOTE_URL` and
   `STUDYMATE_REMOTE_TOKEN` and start the UI), and open http://127.0.0.1:7860. The status line under the composer
   turns green: "connected on Kaggle GPU (remote)".

Each Study Mode request sends only the request text (passage or MCQ, up to the limits below), language, task and
difficulty to Kaggle. Documents, the library and history stay on the laptop. The tunnel URL and token are valid only
while the Kaggle session runs; Cloudflare quick tunnels end requests after about 100 seconds (shown as a clear error).
Without a connected model server the app answers **Model not connected** and never invents output.

## Using the app

- **Study Mode**: type or paste text into the large input (or pick a document with **My Library ▾**, or attach a file
  with the paperclip, which saves it to My Library), choose a task chip (Q&A, MCQ, Explanation), the language (top
  right: EN / HI / MR) and difficulty, then press →. Typed text wins over a selected document. The model receives the
  first 300 words of the source. For Explanation, paste the MCQ (with a `Correct Answer:` line) into the extra box; the
  typed text or selected document is added as its passage. Results are labelled **Draft – For Evaluation Only**, with
  format-check warnings. **Upload Study Material** opens My Library.
- **My Library**: upload PDF, DOCX and TXT files (up to 20 MB each, drag and drop) with a subject; search by file name
  or subject, filter by subject, view the extracted text, download the original, delete (with confirmation), use a
  document in Study Mode,. Documents are grouped by subject and listed with file
  name, type, upload date, size and word count.

### Document support (what actually works)

| Type | Extraction | Notes |
|---|---|---|
| TXT | yes | UTF-8 / UTF-16; English, Hindi and Marathi kept intact |
| DOCX | yes (`python-docx`) | paragraphs and tables; Hindi and Marathi kept intact |
| PDF, English | yes (`pypdf`) | needs a text layer; scanned/image-only PDFs give no text (no OCR) and cannot be used |
| PDF, Hindi / Marathi | **unreliable** | tested PDFs lost conjuncts and misplaced vowel signs (e.g. "प्रक्रिया" became "प्रिया"). Such documents are flagged "check text"; use DOCX or TXT for Hindi/Marathi notes |

### Library storage

Files are stored in a dedicated library folder: `library/` in the project (git-ignored), or `$STUDYMATE_LIBRARY_DIR`:
`files/<id>/<name>` (the original), `text/<id>.txt` (extracted text) and `index.json` (metadata). Nothing is uploaded
anywhere else. The My Library page has no backup/restore panel; copy the folder to move a library. On Kaggle the library
lives in `/kaggle/working` and is lost when the session stops.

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
