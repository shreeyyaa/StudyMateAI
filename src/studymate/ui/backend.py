"""Single integration point between the UI and the model / RAG backend.

The UI only calls `generate()`, `library()`, `read_document()`, `model_available()` and `model_status()`.
- Generation uses the fine-tuned Qwen3-1.7B + LoRA adapter (studymate.inference) when STUDYMATE_ENABLE_MODEL=1
  and a CUDA GPU is present (Kaggle). Otherwise, if STUDYMATE_REMOTE_URL is set, the request is sent to the model
  server on the Kaggle GPU (studymate.inference.remote). With neither, it reports "not connected".
- Outputs are returned exactly as generated; format checks only add warnings.
- Documents live in My Library (studymate.library): PDF/DOCX/TXT text is extracted on upload. Retrieval (RAG) over
  full documents is not connected yet; the model receives the first WORD_LIMIT words.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from studymate.inference import model as model_mod
from studymate.inference import remote
from studymate.inference import checks as checks_mod
from studymate.inference.checks import check_output
from studymate.inference.prompts import WORD_LIMIT, BuiltPrompt, PromptError, build_prompt
from studymate.library import Library, extract_text

ROOT = Path(__file__).resolve().parents[3]
ADAPTER_DIR = Path(os.environ.get("STUDYMATE_ADAPTER_DIR", ROOT / "outputs" / "studymate_adapter"))
SMOKE_REPORT = ROOT / "outputs" / "inference_smoke_report.json"
BASE_MODEL = model_mod.BASE_MODEL

TASK_LABELS = {"qa": "Q&A", "mcq": "MCQ", "explain": "Explanation", "notes": "Revision Notes"}
FINE_TUNED_TASKS = {"qa", "mcq", "explain"}          # trained tasks (also "classify", not exposed in Study Mode)
DRAFT_LABEL = "Draft – For Evaluation Only"


@dataclass
class GenerationRequest:
    source_text: str
    source_name: str
    language: str        # en | hi | mr
    task: str            # qa | mcq | explain | notes
    difficulty: str      # easy | medium | hard


@dataclass
class GenerationResult:
    ok: bool
    status: str          # "ok" | "not_connected" | "coming_soon" | "invalid_input" | "error"
    message: str
    text: str = ""
    warnings: list = field(default_factory=list)      # format-check issues (output is never modified)
    prompt: BuiltPrompt | None = None
    meta: dict = field(default_factory=dict)


def model_available() -> tuple[bool, str]:
    return model_mod.availability(ADAPTER_DIR)


def warmup() -> dict:
    """Load the model once (call from the GPU notebook before launching the UI)."""
    ok, why = model_available()
    if not ok:
        raise RuntimeError(why)
    return model_mod.StudyMateModel.get(ADAPTER_DIR).info


def generate(req: GenerationRequest, allow_remote: bool = True) -> GenerationResult:
    """allow_remote=False on the model server itself: it must never forward a request onward."""
    if req.task == "notes":
        return GenerationResult(False, "coming_soon",
                                "Revision Notes are coming soon. They are not a fine-tuned capability of the model.")
    try:
        prompt = build_prompt(req.source_text, req.language, req.task, req.difficulty)
    except PromptError as e:
        return GenerationResult(False, "invalid_input", str(e))
    ok, why = model_available()
    if not ok and not (allow_remote and remote.configured()):
        return GenerationResult(False, "not_connected",
                                f"Model generation is not connected here. {why} No output was generated.", prompt=prompt)

    def produce(pr: BuiltPrompt):
        """(out, meta) from the local GPU or the remote server, or a failed GenerationResult."""
        if ok:
            try:
                out = model_mod.StudyMateModel.get(ADAPTER_DIR).generate(pr.user_text)
            except Exception as e:  # surfaced to the user; nothing is generated in its place
                return GenerationResult(False, "error", f"Generation failed: {e}", prompt=pr)
            return out, {k: v for k, v in out.items() if k != "text"}
        try:
            out = remote.generate(req.source_text, req.language, req.task, req.difficulty)
        except remote.RemoteError as e:
            return GenerationResult(False, "not_connected", f"{e} No output was generated.", prompt=pr)
        if out.get("status") != "ok":
            return GenerationResult(False, out.get("status") or "error", out.get("message") or "Generation failed.",
                                    prompt=pr)
        return out, dict(out.get("meta") or {}, host="remote")

    def issues_of(out: dict, meta: dict) -> list:
        src = req.source_text if req.task in ("qa", "mcq") else ""
        return check_output(req.task, req.language, str(out.get("text", "")), bool(meta.get("finished", True)), src)

    first = produce(prompt)
    if isinstance(first, GenerationResult):
        return first
    out, meta = first
    warnings = issues_of(out, meta)
    if ok and req.task == "mcq" and warnings:
        # Runs where the model runs (local GPU or the Kaggle server itself, never in the remote client).
        # One retry with a second trained phrasing of the instruction (greedy decoding: same prompt = same output).
        # The better of the two (fewer issues) is kept; whatever issues remain are still shown.
        second = produce(build_prompt(req.source_text, req.language, req.task, req.difficulty, variant=1))
        if not isinstance(second, GenerationResult):
            w2 = issues_of(*second)
            if len(w2) < len(warnings):
                (out, meta), warnings = second, w2
                meta = dict(meta, retried=True)
            else:
                meta = dict(meta, retried=True, retry_kept_first=True)
    text = str(out.get("text", ""))
    if req.language in ("hi", "mr") and checks_mod.wrong_devanagari_language(req.language, req.source_text):
        warnings = warnings + [f"the source text looks like {'Marathi' if req.language == 'hi' else 'Hindi'}, "
                               f"but the language is set to {'Hindi' if req.language == 'hi' else 'Marathi'}"]
    return GenerationResult(True, "ok", "Generated by the fine-tuned model.", text=text, warnings=warnings,
                            prompt=prompt, meta=meta)


def generation_status() -> dict:
    """Where generation runs: {"mode": local_gpu | remote | off, "connected": bool, "detail": str}."""
    ok, why = model_available()
    if ok:
        return dict(mode="local_gpu", connected=True, detail="Fine-tuned model on this machine's GPU.")
    if remote.configured():
        try:
            st = remote.status()
        except remote.RemoteError as e:
            return dict(mode="remote", connected=False, detail=str(e), url=remote.base_url())
        connected = bool(st.get("connected"))
        return dict(mode="remote", connected=connected, url=remote.base_url(),
                    detail=("Fine-tuned model on the remote GPU server." if connected
                            else st.get("detail") or "The remote server has no model loaded."))
    return dict(mode="off", connected=False, detail=why)


_STATUS_TTL = 10.0
_status_cache: tuple[float, dict] | None = None


def connection_status(force: bool = False) -> dict:
    """What the UI shows. state: connected | disconnected | not_configured (+ mode, detail).

    connected      - local GPU model loaded, or the remote server answered /api/model/status with connected=true
    disconnected   - a remote URL is set but the server is unreachable, rejected the token, or has no model
    not_configured - no local GPU model and no STUDYMATE_REMOTE_URL
    The remote probe is cached for a few seconds so page renders do not hammer the tunnel.
    """
    global _status_cache
    now = time.monotonic()
    if not force and _status_cache and now - _status_cache[0] < _STATUS_TTL:
        return _status_cache[1]
    st = generation_status()
    state = "connected" if st["connected"] else ("disconnected" if st["mode"] == "remote" else "not_configured")
    st = dict(st, state=state)
    st.pop("url", None)          # never needed by the UI; the token is never part of this dict
    _status_cache = (now, st)
    return st


def library() -> Library:
    """The document library (root from $STUDYMATE_LIBRARY_DIR, default <project>/library)."""
    return Library()


def read_document(path: str | None) -> tuple[str | None, str]:
    """Return (text, message) for a PDF, DOCX or TXT file; text is None when nothing could be extracted."""
    if not path:
        return None, "No file uploaded."
    res = extract_text(path)
    return (res.text if res.status == "ok" else None), res.message


def model_status() -> dict:
    files = {f.name: f.stat().st_size for f in ADAPTER_DIR.glob("*")} if ADAPTER_DIR.is_dir() else {}
    smoke = None
    if SMOKE_REPORT.is_file():
        try:
            rep = json.loads(SMOKE_REPORT.read_text(encoding="utf-8"))
            smoke = dict(status=rep.get("status"), summary=rep.get("summary"))
        except (OSError, ValueError):
            smoke = dict(status="unreadable", summary=None)
    connected, _ = model_available()
    return dict(
        base_model=BASE_MODEL,
        adapter_found="adapter_model.safetensors" in files and "adapter_config.json" in files,
        adapter_mb=round(files.get("adapter_model.safetensors", 0) / 1e6, 1),
        inference_connected=connected,
        rag_connected=False,
        library_dir=str(library().root),
        smoke_test=smoke,
        word_limit=WORD_LIMIT,
    )
