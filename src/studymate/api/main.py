"""StudyMate AI - FastAPI backend: model server for the Kaggle GPU (the Gradio UI is the only user-facing interface).

Roles (STUDYMATE_ROLE):
  app    Study Mode + My Library JSON API (optional; not used by the Gradio UI).
         Generation: local GPU if available, else the remote model server (STUDYMATE_REMOTE_URL), else
         "not connected" - never a placeholder answer.
  model  Only GET /api/model/status and POST /api/model/generate, protected by STUDYMATE_API_TOKEN.
         Runs on the Kaggle GPU with the fine-tuned model and is exposed through a tunnel.
"""

from __future__ import annotations

import os
import secrets
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from studymate import __version__
from studymate.api.config import Settings
from studymate.api.storage import Storage, open_storage
from studymate.inference.prompts import STUDY_MIN_WORDS, WORD_LIMIT, explain_input
from studymate.library import LibraryError
from studymate.library.store import MAX_FILE_BYTES, SUBJECTS
from studymate.ui import backend

ROOT = Path(__file__).resolve().parents[3]
PREVIEW_CHARS = 6000
LANGUAGES = [{"value": "en", "label": "English", "short": "EN"},
             {"value": "hi", "label": "हिंदी (Hindi)", "short": "HI"},
             {"value": "mr", "label": "मराठी (Marathi)", "short": "MR"}]
TASKS = [{"value": "qa", "label": "Q&A"}, {"value": "mcq", "label": "MCQ"},
         {"value": "explain", "label": "Explanation"}]
DIFFICULTIES = [{"value": v, "label": v.title()} for v in ("easy", "medium", "hard")]

Lang = Literal["en", "hi", "mr"]
Task = Literal["qa", "mcq", "explain"]
Difficulty = Literal["easy", "medium", "hard"]


class GenerateIn(BaseModel):
    source: Literal["library", "paste"] = "library"
    doc_id: str | None = None
    text: str = Field("", max_length=200_000)
    mcq: str = Field("", max_length=20_000)
    language: Lang = "en"
    task: Task = "mcq"
    difficulty: Difficulty = "medium"


class ModelGenerateIn(BaseModel):
    source_text: str = Field(..., max_length=200_000)
    language: Lang
    task: Task
    difficulty: Difficulty


def on_kaggle(storage: Storage | None) -> bool:
    root = str(storage.library.root) if storage else ""
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or root.startswith("/kaggle/")


def doc_json(d) -> dict:
    return {**asdict(d), "usable": d.usable}


def _bad(msg: str, code: int = 400):
    raise HTTPException(status_code=code, detail=msg)


def create_app(settings: Settings | None = None, storage: Storage | None = None) -> FastAPI:
    settings = settings or Settings()
    settings.validate()
    app = FastAPI(title="StudyMate AI API", version=__version__, docs_url="/api/docs", redoc_url=None,
                  openapi_url="/api/openapi.json")
    if settings.role == "model":
        _model_routes(app, settings)
        return app

    storage = storage or open_storage(settings.db, settings.mongodb_uri, settings.mongodb_db)
    app.state.storage = storage
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"],
                           allow_headers=["*"])
    lib, history = storage.library, storage.history

    # ---------------------------------------------------------------- status
    @app.get("/api/health")
    def health():
        return dict(status="ok", role="app", version=__version__,
                    database=dict(kind=storage.kind, detail=storage.detail),
                    library_dir=str(lib.root), on_kaggle=on_kaggle(storage),
                    generation=backend.generation_status())

    @app.get("/api/meta")
    def meta():
        return dict(languages=LANGUAGES, tasks=TASKS, difficulties=DIFFICULTIES, subjects=SUBJECTS,
                    file_types=[".pdf", ".docx", ".txt"], max_file_mb=MAX_FILE_BYTES // (1024 * 1024),
                    word_limit=WORD_LIMIT, min_words=STUDY_MIN_WORDS, draft_label=backend.DRAFT_LABEL)

    # ---------------------------------------------------------------- My Library
    @app.get("/api/documents")
    def documents(q: str = "", subject: str = "all"):
        return dict(documents=[doc_json(d) for d in lib.documents(q, subject or "all")], subjects=lib.subjects())

    @app.post("/api/documents")
    def upload(files: list[UploadFile] = File(...), subject: str = Form("General")):
        added, problems = [], []
        with tempfile.TemporaryDirectory(prefix="studymate_upload_") as tmp:
            for i, up in enumerate(files):
                name = Path((up.filename or "document").replace("\\", "/")).name
                path = Path(tmp) / f"{i}{Path(name).suffix.lower()}"
                size = 0
                with path.open("wb") as out:
                    while chunk := up.file.read(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_FILE_BYTES:
                            break
                        out.write(chunk)
                if size > MAX_FILE_BYTES:
                    problems.append(dict(name=name, error=f"{name}: larger than {MAX_FILE_BYTES // 2**20} MB."))
                    continue
                try:
                    added.append(doc_json(lib.add(path, subject, name=name)))
                except LibraryError as e:
                    problems.append(dict(name=name, error=str(e)))
        return dict(added=added, problems=problems)

    @app.get("/api/documents/{doc_id}")
    def document(doc_id: str):
        d = lib.get(doc_id) or _bad("Document not found.", 404)
        text = lib.text(d.id)
        return dict(document=doc_json(d), text=text[:PREVIEW_CHARS], text_chars=len(text),
                    words_used=min(d.words, WORD_LIMIT))

    @app.get("/api/documents/{doc_id}/file")
    def download(doc_id: str):
        d = lib.get(doc_id) or _bad("Document not found.", 404)
        path = lib.file_path(d.id) or _bad("The stored file is missing.", 404)
        return FileResponse(path, filename=d.name)

    @app.delete("/api/documents/{doc_id}")
    def delete(doc_id: str):
        try:
            return dict(deleted=doc_json(lib.delete(doc_id)))
        except LibraryError as e:
            _bad(str(e), 404)

    @app.get("/api/backup")
    def backup():
        if not lib.documents():
            _bad("The library is empty: nothing to back up.")
        tmp = Path(tempfile.mkdtemp(prefix="studymate_backup_"))
        out = lib.export_zip(tmp)
        return FileResponse(out, filename=out.name, media_type="application/zip",
                            background=BackgroundTask(shutil.rmtree, tmp, ignore_errors=True))

    @app.post("/api/restore")
    def restore(file: UploadFile = File(...)):
        with tempfile.TemporaryDirectory(prefix="studymate_restore_") as tmp:
            path = Path(tmp) / "backup.zip"
            with path.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            try:
                return dict(added=lib.import_zip(path))
            except LibraryError as e:
                _bad(str(e))

    # ---------------------------------------------------------------- Study Mode
    @app.post("/api/generate")
    def generate(body: GenerateIn):
        if body.source == "library":
            d = lib.get(body.doc_id)
            if not d:
                _bad("Select a document from My Library, or paste text.")
            if not d.usable:
                _bad(f"{d.name} has no usable text. {d.message}")
            text, name, doc_id = lib.text(d.id).strip(), d.name, d.id
        else:
            text, name, doc_id = body.text.strip(), "Pasted text", None
        mcq = body.mcq.strip()
        if body.task == "explain":
            if not mcq:
                _bad("Paste the MCQ to explain: the Question: line, options A)–D) and the Correct Answer: line.")
            source_text = explain_input(mcq, text)
        else:
            if not text:
                _bad("Add study material first: select a My Library document or paste text.")
            source_text = text

        res = backend.generate(backend.GenerationRequest(source_text=source_text, source_name=name,
                                                         language=body.language, task=body.task,
                                                         difficulty=body.difficulty))
        words = len(text.split())
        passage_used = len(source_text.split()) - len(mcq.split()) - 1
        p = res.prompt
        record = dict(
            request=dict(source=body.source, doc_id=doc_id, source_name=name, language=body.language,
                         task=body.task, difficulty=body.difficulty, words=words,
                         input_preview=(mcq if body.task == "explain" else text)[:400]),
            result=dict(status=res.status, message=res.message, text=res.text, warnings=res.warnings,
                        meta=res.meta, draft_label=backend.DRAFT_LABEL if res.ok else "",
                        truncated=bool(p and p.truncated), words_used=p.words_used if p else 0,
                        words_total=p.words_total if p else 0,
                        passage_shortened=bool(body.task == "explain" and text and source_text != mcq
                                               and passage_used < words)))
        return history.add(record)

    @app.get("/api/history")
    def get_history(limit: int = Query(50, ge=1, le=200)):
        return dict(items=history.list(limit))

    @app.delete("/api/history")
    def clear_history():
        return dict(cleared=history.clear())

    return app


def _model_routes(app: FastAPI, settings: Settings) -> None:
    def require_token(authorization: str = Header("")):
        token = authorization.removeprefix("Bearer ").strip()
        if not secrets.compare_digest(token.encode(), settings.api_token.encode()):
            raise HTTPException(status_code=401, detail="Invalid or missing access token.")

    @app.get("/api/health")
    def health():
        return dict(status="ok", role="model", version=__version__)

    @app.get("/api/model/status", dependencies=[Depends(require_token)])
    def model_status():
        ok, why = backend.model_available()
        loaded = backend.model_mod.StudyMateModel._instance
        return dict(connected=ok, detail="ready" if ok else why, base_model=backend.BASE_MODEL,
                    info=loaded.info if loaded else {})

    @app.post("/api/model/generate", dependencies=[Depends(require_token)])
    def model_generate(body: ModelGenerateIn):
        res = backend.generate(backend.GenerationRequest(source_text=body.source_text, source_name="remote",
                                                         language=body.language, task=body.task,
                                                         difficulty=body.difficulty), allow_remote=False)
        return dict(status=res.status, message=res.message, text=res.text, meta=res.meta)
