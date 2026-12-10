"""Client for a remote StudyMate model server (the FastAPI app running on the Kaggle GPU in "model" role).

Configured with:
    STUDYMATE_REMOTE_URL     public URL of the Kaggle server, e.g. https://<name>.trycloudflare.com
    STUDYMATE_REMOTE_TOKEN   the access token printed by the Kaggle notebook

Only the request fields (source text, language, task, difficulty) are sent; the remote server builds the prompt
and runs the fine-tuned model. Nothing is generated locally.
"""

from __future__ import annotations

import os

URL_ENV = "STUDYMATE_REMOTE_URL"
TOKEN_ENV = "STUDYMATE_REMOTE_TOKEN"
TIMEOUT_SECONDS = 300          # one T4 generation (up to 768 new tokens) can take a minute or two


class RemoteError(RuntimeError):
    """The remote model server could not be reached or refused the request."""


def configured() -> bool:
    return bool(os.environ.get(URL_ENV, "").strip())


def base_url() -> str:
    return os.environ.get(URL_ENV, "").strip().rstrip("/")


def _headers() -> dict:
    token = os.environ.get(TOKEN_ENV, "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _call(method: str, path: str, timeout: float, **kw) -> dict:
    import httpx

    try:
        r = httpx.request(method, base_url() + path, headers=_headers(), timeout=timeout, **kw)
    except httpx.HTTPError as e:
        raise RemoteError(f"Could not reach the model server at {base_url()} ({type(e).__name__}).") from e
    if r.status_code == 401:
        raise RemoteError("The model server rejected the access token (check STUDYMATE_REMOTE_TOKEN).")
    if r.status_code == 524:
        raise RemoteError("The model server took longer than the tunnel's ~100-second limit (HTTP 524). "
                          "Try a shorter passage or try again.")
    if r.status_code >= 400:
        raise RemoteError(f"The model server returned HTTP {r.status_code}.")
    try:
        data = r.json()
    except ValueError as e:
        raise RemoteError("The model server sent an invalid response.") from e
    if not isinstance(data, dict):          # e.g. a proxy answering 200 with a JSON list or string
        raise RemoteError("The model server sent an invalid response.")
    return data


def status(timeout: float = 5) -> dict:
    """{"connected": bool, ...} from the remote server's /api/model/status."""
    return _call("GET", "/api/model/status", timeout)


def generate(source_text: str, language: str, task: str, difficulty: str) -> dict:
    """Returns {"status", "message", "text", "meta"} exactly as produced on the remote GPU."""
    return _call("POST", "/api/model/generate", TIMEOUT_SECONDS,
                 json=dict(source_text=source_text, language=language, task=task, difficulty=difficulty))
