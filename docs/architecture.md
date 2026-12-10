# StudyMate AI - Architecture

_AI Study Assistant_

StudyMate AI generates study questions (Q&A and MCQ) and explanations in English, Hindi and Marathi.
It combines **a model we fine-tune ourselves** with **document-grounded retrieval (RAG)**. The fine-tune teaches the
*skill and format*; RAG supplies the *facts* from the user's own material.

| Concern | Handled by |
|---|---|
| Question/MCQ format, difficulty, language | Fine-tuned LoRA adapter |
| Facts, syllabus content | RAG over the uploaded PDF/DOCX/TXT/pasted text |

## Modes

The application has two sections:

- **Study Mode**: Q&A, MCQ and Explanation generated from the user's own material, with fuller explanations and no
  exam branding, in English, Hindi or Marathi. The source is a My Library document or pasted text.
- **My Library**: on-disk storage of PDF/DOCX/TXT notes (`src/studymate/library/`), organised by subject, with search,
  view, download, delete and backup/restore ZIP. Text is extracted on upload (`pypdf`, `python-docx`); documents without
  usable text cannot be selected in Study Mode, and Hindi/Marathi PDFs are flagged because their extraction is
  unreliable (see README, "Document support").

Competitive Exam functionality (exam selection, exam-specific prompts, mock tests) has been removed from the application.
The training dataset and the trained adapter are unchanged: they still contain competitive-mode records
(`mode = competitive`, named `exam_style`), so the dataset sections below (4 and 9) still describe both modes. At
inference the app only builds Study Mode prompts.

## Application architecture (current)

Gradio is the only user-facing UI (dark chat-style design, two sections: Study Mode and My Library).

```
 Browser ── Gradio UI (src/studymate/ui, scripts/run_ui.py, http://127.0.0.1:7860)
              ├─ studymate.library: files + extracted text on disk, JSON index (library/)
              └─ studymate.ui.backend.generate()
                   ├─ local CUDA GPU + adapter, if present
                   ├─ else HTTPS + bearer token ─▶ FastAPI, role "model" on Kaggle T4
                   │    (Qwen3-1.7B 4-bit + LoRA), exposed by a Cloudflare quick tunnel
                   │    (studymate.inference.remote; STUDYMATE_REMOTE_URL / STUDYMATE_REMOTE_TOKEN)
                   └─ else "not connected" (no output is invented)
```

- **UI (`src/studymate/ui/`)**: `app.py` (top pill navigation, language selector, page switching), `pages/study_mode.py`
  (welcome hero, composer with paperclip + send, task chips, My Library / difficulty pickers, output),
  `pages/library.py` (upload, grouped list, viewer, backup/restore), `theme.py` + `assets/styles.css` (dark theme).
- **FastAPI (`src/studymate/api/`)**: kept because the Kaggle GPU model server is this FastAPI app in role `model`
  (token required: `/api/model/status`, `/api/model/generate`; never forwards requests, never exposes the library,
  refuses to start without a token of at least 16 characters). The role `app` JSON API (MongoDB/JSON storage) is optional
  and not used by the Gradio UI.
- **Remote generation**: the UI sends `source_text, language, task, difficulty`; the model server builds the same
  prompt and runs the adapter; the UI re-runs the format checks locally. Prompt building and the 300-word limit are
  computed on both sides from the same code.

## 1. Components

```
                    TRAINING (Kaggle T4, offline)                    INFERENCE (original plan; see above for the current app)
 ┌────────────────────────────────────────────────────┐      ┌────────────────────────────────────────────┐
 │ curated JSONL (300 ex.)                            │      │  Gradio UI                                 │
 │   │  validate (src/studymate/data)                  │      │   │ upload PDF/DOCX/TXT or paste text      │
 │   ▼                                                │      │   ▼                                        │
 │ split train/val ─► chat-template formatting        │      │  ingest → chunk → embed → vector index     │
 │   │   (Qwen3, thinking OFF, loss on response only) │      │   │                                        │
 │   ▼                                                │      │   ▼  top-k chunks for the request          │
 │ Qwen3-1.7B base ─ 4-bit NF4 ─ + LoRA adapters      │      │  prompt builder (same template as training)│
 │   │  SFT (TRL SFTTrainer, fp16, grad ckpt)         │      │   │  instruction + context + lang/difficulty│
 │   ▼                                                │      │   ▼                                        │
 │ adapter weights (tens of MB) ──────────────────────┼─────►│  Qwen3-1.7B base + LoRA adapter            │
 │ eval report, training logs                         │      │   │ generate                               │
 └────────────────────────────────────────────────────┘      │   ▼                                        │
                                                             │  output parser/validator → UI render       │
                                                             └────────────────────────────────────────────┘
```

## 2. Repository layout

| Path | Purpose |
|---|---|
| `src/studymate/data/` | Schema constants, record/file validation (implemented in Step 1) |
| `src/studymate/training/` | Formatting, QLoRA SFT runner, evaluation (later step) |
| `src/studymate/library/` | My Library: document store (`store.py`) and PDF/DOCX/TXT text extraction (`extract.py`) |
| `src/studymate/rag/` | Chunking, embeddings, retrieval over library documents (later step) |
| `src/studymate/inference/` | Model + adapter loading, prompt builder, output parser (later step) |
| `src/studymate/api/` | FastAPI: model server on the Kaggle GPU (role `model`); optional JSON API (role `app`) |
| `src/studymate/ui/` | The Gradio app (the only UI) and `backend.py` (generation entry point, also used by the API) |
| `configs/qlora_config.yaml` | QLoRA hyperparameter template |
| `data/samples/` | Committed sample records; `data/raw`, `data/processed` are git-ignored |
| `scripts/` | `kaggle_gpu_preflight.py`, `validate_dataset.py` |
| `tests/` | pytest suite |
| `notebooks/` | Kaggle training notebook (later step) |

## 3. Training architecture

**Base model:** `Qwen/Qwen3-1.7B`. Multilingual, small enough for a T4, and its ~1.7B size keeps local CPU inference feasible.
Hindi/Marathi quality of the base model is the main risk; it is measured during evaluation (section 6) before committing further.

**Method:** supervised fine-tuning with QLoRA.
- Base weights frozen and quantized to 4-bit NF4 (double quantization).
- LoRA adapters (r=16, alpha=32, dropout 0.05) on all attention and MLP projections.
- **fp16, not bf16**: the T4 (compute capability 7.5) has no bf16 support.
- Gradient checkpointing + paged 8-bit AdamW to fit 16 GB VRAM; effective batch size 16 via gradient accumulation.
- Loss computed on the assistant response only.
- Qwen3 "thinking" mode is disabled in the chat template so outputs are direct answers, never `<think>` blocks.

**Dataset:** target 300 curated examples across 4 tasks, 3 languages and 2 modes. See section 9 for the plan (proposed, pending approval).
Every record is machine-validated (section 4) and human-reviewed (`reviewed: true`) before entering `train.jsonl`.
Hold out ~10% as a validation set, stratified by language and task type.

**Artifacts:** only the LoRA adapter is saved/exported. The base model is downloaded from the Hub at load time.

## 4. Dataset schema

> Implemented in `src/studymate/data/schema.py` and `validation.py` (Step 1 base + Step 2 additions: `mode`, `explain`/`classify` tasks, optional `group_id`/`source_ref`). Rules and plan: section 9.

One JSON object per line (UTF-8, `ensure_ascii=False`):

| Field | Type | Notes |
|---|---|---|
| `id` | str | unique; `<lang>-<task>-<subject>-NNNN`, prefix must match language and task |
| `language` | str | `en` \| `hi` \| `mr` |
| `task_type` | str | `qa` \| `mcq` \| `explain` \| `classify` |
| `mode` | str | `study` \| `competitive` |
| `difficulty` | str | `easy` \| `medium` \| `hard` (for `classify`: the gold label) |
| `exam_style` | str | `General Study` (study mode) or `UPSC Prelims`, `SSC CGL`, `Banking`, `MPSC Rajyaseva`, `RRB` |
| `subject`, `topic` | str | |
| `instruction` | str | written in the record's language; must name the mode (e.g. `Study Mode`, `अध्ययन मोड`, `अभ्यास मोड`) |
| `input` | str | `Topic: ...` or `Passage: ...` (mimics RAG context); explain/classify hold the `Question:` block |
| `output` | str | target response, see format contract |
| `source` | str | provenance, e.g. `synthetic_sample`, `curated` |
| `reviewed` | bool | optional; human verification flag, never set automatically |
| `source_ref` | str | optional; reference used to verify facts, required once `reviewed: true` |
| `group_id` | str | optional; keeps related records in the same split |
| `notes` | str | optional |

**Output format contract.** Markers are always English so they can be parsed; the content is in the record's language.

```
qa:   Question: ...            mcq:  Question: ...
      Answer: ...                    A) ...  B) ...  C) ...  D) ...
                                     Correct Answer: <A-D>
                                     Explanation: ...
```

The validator enforces: required fields and types, enum values, id/language/task consistency, exactly four distinct options A-D,
exactly one valid correct-answer line, explanation present, script sanity (hi/mr outputs mostly Devanagari, en outputs not), unique ids.

**Training-time rendering.** Each record becomes a chat: `user` = `instruction` + (`input` if non-empty), `assistant` = `output`.
Because `input` holds a passage for grounded examples, the model learns to answer *from supplied context*, which is exactly how RAG
will call it at inference time.

## 5. Inference architecture

1. **Ingest:** implemented in My Library: PDF (`pypdf`), DOCX (`python-docx`), TXT, or pasted text, normalized to plain text. Until retrieval exists, Study Mode sends the first 300 words.
2. **Chunk:** ~300-500 token overlapping chunks, with source/page metadata.
3. **Embed + index:** a small multilingual embedding model on CPU, with an in-memory vector index (no server).
4. **Retrieve:** top-k chunks for the user's topic/request.
5. **Prompt:** the same chat template as training; Study Mode instruction states language, difficulty and task type; retrieved chunks go in `input`.
6. **Generate:** Qwen3-1.7B + LoRA adapter (CPU-friendly locally; 4-bit/GPU optional).
7. **Parse + validate:** reuse the dataset output-format checks. If the output is malformed (e.g. wrong option count), retry once, then show the raw text with a warning.
8. **UI (Gradio):** document or pasted text, language, difficulty, task type; shows the output exactly as generated with format-check warnings and the draft label (see "Application architecture").

Study material is required: Q&A and MCQ need a passage of at least 30 words; topic-only generation is not offered.

## 6. Evaluation (planned)

- Format adherence rate on held-out prompts (parser pass rate), per language.
- Base vs. fine-tuned comparison on the same prompts (the fine-tune must measurably beat the prompted base model).
- Answer-key correctness spot-check by human review on a sample.
- Language fidelity (responds in the requested language).
- Grounding: questions answerable from the passage given.

## 7. Environments

| | Local Windows | Kaggle |
|---|---|---|
| Python | 3.12, venv in `.venv` | Kaggle image |
| Hardware | CPU only | NVIDIA T4 16 GB |
| Packages | `requirements.txt` (light) | `requirements-train.txt` |
| Used for | dataset work, validation, tests, RAG/UI dev | QLoRA training |

`scripts/kaggle_gpu_preflight.py` runs first on Kaggle to confirm GPU, CUDA build, VRAM, bf16 support and training package versions.

## 8. Risks

- **Hindi/Marathi quality** of a 1.7B model; mitigated by evaluation early and a native-speaker review of the data.
- **Factual errors in synthetic data**: every training record needs human verification of the answer key (`reviewed`).
- **300 examples is small**: enough to learn format/style, not to add knowledge. This is why facts come from RAG.
- **T4 memory limits**: fall back to smaller batch / shorter `max_seq_length` if the preflight reports less VRAM than expected.

## 9. Dataset plan (Step 2: APPROVED)

Goal: a small, reliable dataset that teaches **format, language, difficulty and mode**, not new knowledge (facts come from RAG).
Status: schema and validator implemented; pilot batch of 30 drafted and content-reviewed by an automated check (`data/raw/pilot_batch_01.jsonl`); Batch 1 of the remaining 270 drafted (`data/raw/batch_02.jsonl`, 90 records, every record has a `group_id`); all records `reviewed: false`; Batches 2 and 3 (180 records) not yet generated.

### 9.1 Distribution (300 examples)

Balanced grid: 3 languages x 4 tasks x 2 modes. Each language gets 100 examples, each mode 150.

| Task (`task_type`) | Total | per language | per language x mode (Study / Competitive) |
|---|---|---|---|
| Question-Answer generation (`qa`) | 90 | 30 | 15 / 15 |
| MCQ generation (`mcq`) | 90 | 30 | 15 / 15 |
| Explanation generation (`explain`) | 60 | 20 | 10 / 10 |
| Difficulty classification (`classify`) | 60 | 20 | 10 / 10 |
| **Total** | **300** | **100** | **50 / 50** |

- **Difficulty:** `qa`/`mcq`/`explain`: easy/medium/hard split evenly (5/5/5 in a 15-cell; 3/4/3 in a 10-cell, never off by more than 1).
  `classify`: labels balanced overall (20 easy / 20 medium / 20 hard), roughly 7/7/6 per language.
- **Difficulty target after the pilot content review (approved):** the full 300 still aims for 100 easy / 100 medium / 100 hard.
  The reviewed 30-record pilot is easy 12 / medium 14 / hard 4 (8 labels corrected to match the real reasoning required),
  so the remaining 270 must contain **easy 88 / medium 86 / hard 96**. Hard items must be genuinely hard (multi-step,
  exceptions, UPSC-style statements), not relabelled recall questions.
- **Difficulty target after the Batch 1 content review (approved):** the content-reviewed (automated review) Batch 1 (`batch_02.jsonl`, 90 records)
  is easy 29 / medium 35 / hard 26 (6 Hard labels corrected to Medium), so the remaining 180 records across
  Batches 2 and 3 must contain **easy 59 / medium 51 / hard 70**. This keeps the 270-record target above
  (easy 88 / medium 86 / hard 96) and the final 300 at 100 easy / 100 medium / 100 hard.
- **Mode:** Study Mode = friendly, concept-focused, fuller explanations, `exam_style = "General Study"`.
  Competitive Exam Mode = named exam style (UPSC Prelims, SSC CGL, Banking, MPSC Rajyaseva, RRB), concise exam-like wording.
  The mode is stated in the instruction text so the same model can switch at inference.
- **Grounding:** at least 50% of `qa`/`mcq`/`explain` records per language carry a short passage (60-150 words) in `input`
  (mimics RAG); Study Mode leans grounded, Competitive Mode may be topic-only. Passages are written or summarized by us,
  never pasted from copyrighted material. Grounded answers must be derivable from the passage alone.
- **Subjects (factual, stable):** Indian Polity, History, Geography, Economy (basics), General Science, Environment.
  No subject above 25% of a language's records. Marathi includes Maharashtra-specific topics (MPSC context).
  Excluded: current affairs, rankings/statistics that change, contested or political-opinion topics, numeric aptitude (needs a separate solver check).

### 9.2 Schema changes (one shared schema for all four tasks)

| Change | Detail |
|---|---|
| new required field `mode` | `study` \| `competitive` |
| `task_type` enum | `qa`, `mcq`, `explain`, `classify` (was `qa`, `mcq`) |
| new optional `group_id` | ties records sharing a passage, fact or translation so they stay in the same split |
| new optional `source_ref` | where the fact was verified, e.g. "NCERT Class 8 Civics Ch.2", "Constitution of India Art. 17"; required when `reviewed: true` |
| rule | `mode = competitive` requires a named `exam_style`; `mode = study` requires `exam_style = "General Study"` |
| ids | unchanged pattern `<lang>-<task>-<subject>-NNNN` (e.g. `mr-classify-history-0007`) |

The 5 Step 1 samples need `mode` added (all five are competitive-style); at least one Study Mode sample per language will be added when the validator is updated.

### 9.3 Output formats (English markers, content in the record's language)

`qa` and `mcq` are unchanged from section 4. New tasks:

```
explain  (input = a question [+ options] and its correct answer)
  Explanation: <why the answer is correct; Study: 3-5 sentences, Competitive: 2-3 sentences + why distractors are wrong>

classify (input = a question [+ options])
  Difficulty: <easy|medium|hard>        <- label value always English, for parsing
  Reason: <1-2 sentences in the record's language>
```

For `classify`, the record's `difficulty` field is the gold label and must equal the `Difficulty:` line.
Instructions are written in the record's language, with at least 3 phrasings per task and language to avoid memorizing one template.

### 9.4 Quality rules

**Automated (extend `studymate.data.validation`; errors block training):**
1. All Step 1 checks: required fields, enums, id/language/task consistency, exact marker structure, 4 distinct options A-D, one valid answer, script check (hi/mr mostly Devanagari, en not).
2. Task-specific format for `explain` and `classify`; `classify` label equals `difficulty` field.
3. `mode`/`exam_style` consistency (9.2).
4. No "all/none of the above" options; no empty or placeholder text (TODO, ???, lorem).
5. Length cap: input + output at most 2000 characters (proxy for the 1024-token limit; Devanagari tokenizes heavily). Exact token check happens once the tokenizer is available (tokenizer only, still no model download).
6. Duplicates: unique ids; no repeated normalized question text anywhere in the dataset.
7. Dataset-level report (warnings during drafting, errors for the final files): counts versus the 9.1 grid, MCQ answer letters balanced (checked at every dataset size, in counts: floor(20% of n) to ceil(30% of n) per letter, rounded outward because a strict percentage is impossible for small n; for 9 MCQs the best split 3/2/2/2 passes), difficulty balance, subject cap, grounded share.
8. Final files only: every record has `reviewed: true` and a `source_ref`.

**Human review (the part that guarantees reliability):**
- Every record is fact-checked against its `source_ref` before `reviewed` is set to true; unverifiable facts are dropped, not guessed.
- MCQ: exactly one defensible answer, plausible distractors, explanation consistent with the key.
- Hindi/Marathi records are read by a fluent speaker: natural wording, correct script, no machine-translation artifacts.
- Difficulty labels follow a one-line rubric: easy = direct recall of a basic fact; medium = recall plus a distinction or a simple link between facts; hard = multi-step reasoning, exceptions or fine distinctions.
- Drafting may use an LLM, but its output is treated as unverified until reviewed; only `reviewed: true` rows reach `train.jsonl`/`val.jsonl`.

### 9.5 Train/validation split

Simple 84/16 split, fixed seed, done by a script (not by hand):

| | Train | Validation |
|---|---|---|
| `qa` | 75 | 15 |
| `mcq` | 75 | 15 |
| `explain` | 51 | 9 |
| `classify` | 51 | 9 |
| **Total** | **252** | **48** |

- Stratified by language x task (validation gets 5/5/3/3 per language), with mode and difficulty balanced as far as possible.
- Split by `group_id`: records sharing a passage, fact or translation never straddle the split (prevents leakage).
- Validation never enters training; a check asserts zero overlap in ids, group ids and question text.
- No separate test set: with 300 examples that is too costly. Final judgement uses a small hand-written list of fresh prompts per language and mode (about 5 each), kept outside the dataset.

### 9.6 Build workflow and files

1. Update schema/validator and add Study Mode samples (small code change, after approval).
2. **Pilot batch of 30** (10 per language, mixed tasks and modes): draft, review, validate; fix the process before scaling.
3. Three batches of about 90: draft, human review, validate. Keep each batch small enough to review in one sitting.
4. Merge, run the full validator and distribution report, then split.

Files: `data/raw/batch_NN.jsonl` (drafts, git-ignored) -> `data/processed/train.jsonl` + `data/processed/val.jsonl` (these paths match `configs/qlora_config.yaml`).
New small scripts later: `scripts/dataset_report.py` (distribution check) and `scripts/split_dataset.py`.

### 9.7 Approved decisions

- 300 examples: 100 en / 100 hi / 100 mr; 90 qa, 90 mcq, 60 explain, 60 classify; Study and Competitive modes equal (150 each).
- Exam styles: UPSC Prelims, SSC CGL, Banking, MPSC Rajyaseva, RRB.
- Split: 252 train / 48 validation; no separate test set for now.
- Generated examples start as `reviewed: false` and are never marked reviewed automatically; only a human sets it after fact-checking against a reliable reference.
- Passages are 60-150 words (enforced by the validator). Hindi/Marathi words are longer, so Marathi passages need extra care to reach the minimum.

### 9.8 Tooling

- `python scripts/validate_dataset.py <file>` validates records (`--final` additionally requires `reviewed: true` + `source_ref` and turns distribution warnings into errors; use it on the final train/val files).
- `python scripts/dataset_report.py <file> [--grid]` prints the language/task/mode distribution and the gap to the plan grid.
