"""The UI's model-connection status must reflect the real model server (local GPU or remote Kaggle server)."""

import httpx
import pytest

from studymate.inference import remote
from studymate.ui import app, backend
from studymate.ui.pages import study_mode

SECRET = "s3cret-token-value"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(backend, "model_available", lambda: (False, "no GPU here"))
    monkeypatch.delenv(remote.URL_ENV, raising=False)
    monkeypatch.delenv(remote.TOKEN_ENV, raising=False)
    backend._status_cache = None
    yield
    backend._status_cache = None


def _server(monkeypatch, handler):
    monkeypatch.setenv(remote.URL_ENV, "https://example.pinggy.link/")
    monkeypatch.setenv(remote.TOKEN_ENV, SECRET)
    monkeypatch.setattr(httpx, "request", lambda m, u, **kw: _mock(handler, m, u, **kw))


def _mock(handler, method, url, **kw):
    kw.pop("timeout", None)
    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        return c.request(method, url, **kw)


def test_not_configured():
    st = backend.connection_status(force=True)
    assert st["state"] == "not_configured"
    assert "not connected" in app.footer() and "Model not connected" in study_mode.empty_output()


def test_connected_when_remote_server_reports_model(monkeypatch):
    seen = {}

    def handler(req):
        seen["auth"], seen["path"] = req.headers.get("authorization"), req.url.path
        return httpx.Response(200, json=dict(connected=True, detail="ready"))

    _server(monkeypatch, handler)
    st = backend.connection_status(force=True)
    assert st["state"] == "connected" and st["mode"] == "remote"
    assert seen["path"] == "/api/model/status" and seen["auth"] == f"Bearer {SECRET}"
    assert "connected · draft" in app.footer()
    assert "Fine-tuned model connected" in study_mode.empty_output()
    assert "Model not connected" not in study_mode.empty_output()


@pytest.mark.parametrize("make", [
    lambda req: (_ for _ in ()).throw(httpx.ConnectError("down")),       # unreachable
    lambda req: httpx.Response(401, json={}),                            # bad token
    lambda req: httpx.Response(502, text="bad gateway"),                 # tunnel up, server dead
    lambda req: httpx.Response(200, json=dict(connected=False, detail="adapter missing")),   # up, no model
])
def test_disconnected_only_on_real_failure(monkeypatch, make):
    _server(monkeypatch, make)
    st = backend.connection_status(force=True)
    assert st["state"] == "disconnected"
    assert "Model disconnected" in study_mode.empty_output()
    assert "disconnected" in app.footer()
    assert SECRET not in repr(st) + app.footer() + study_mode.empty_output()


def test_status_is_cached_then_refreshed(monkeypatch):
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(200, json=dict(connected=True))

    _server(monkeypatch, handler)
    backend.connection_status(force=True)
    backend.connection_status()
    assert len(calls) == 1
    backend.connection_status(force=True)
    assert len(calls) == 2


def test_local_gpu_is_connected(monkeypatch):
    monkeypatch.setattr(backend, "model_available", lambda: (True, "ready"))
    assert backend.connection_status(force=True)["state"] == "connected"
