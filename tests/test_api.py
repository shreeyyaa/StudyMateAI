"""FastAPI backend: My Library and Study Mode endpoints (JSON and MongoDB storage), and the Kaggle model-server path.

No model runs here. The remote-path test replaces the GPU model with a stub *inside the test only*, to check that
requests and results travel unchanged between the local API and the model server."""

from __future__ import annotations

import io
import uuid
import zipfile

import httpx
import pytest
from fastapi.testclient import TestClient

from studymate.api.config import Settings
from studymate.api.main import create_app
from studymate.api.storage import open_storage
from studymate.inference import remote
from studymate.ui import backend

TOKEN = "test-token-0123456789abcdef"


@pytest.fixture(autouse=True)
def _no_model(monkeypatch):
    for env in ("STUDYMATE_ENABLE_MODEL", remote.URL_ENV, remote.TOKEN_ENV):
        monkeypatch.delenv(env, raising=False)


def _client(storage) -> TestClient:
    return TestClient(create_app(Settings(role="app", db=storage.kind), storage=storage))


@pytest.fixture
def client(tmp_path):
    return _client(open_storage("json", library_root=tmp_path / "lib"))


def _upload(client, files, subject="Science"):
    parts = [("files", (p.name, p.read_bytes())) for p in files]
    r = client.post("/api/documents", files=parts, data={"subject": subject})
    assert r.status_code == 200, r.text
    return r.json()


def _library_flow(client, sample_files):
    """Upload -> list/search/filter -> view -> download -> backup -> delete -> restore."""
    up = _upload(client, [sample_files["pdf"], sample_files["docx"], sample_files["txt"]])
    assert [d["name"] for d in up["added"]] == ["photosynthesis.pdf", "मराठी नोट्स.docx", "notes.txt"]
    assert all(d["usable"] and d["status"] == "ok" for d in up["added"]) and up["problems"] == []
    _upload(client, [sample_files["blank_pdf"]], subject="History")

    docs = client.get("/api/documents").json()
    assert len(docs["documents"]) == 4 and docs["subjects"] == ["History", "Science"]
    assert [d["name"] for d in client.get("/api/documents", params={"q": "मराठी"}).json()["documents"]] == [
        "मराठी नोट्स.docx"]
    hist = client.get("/api/documents", params={"subject": "History"}).json()["documents"]
    assert len(hist) == 1 and hist[0]["usable"] is False and hist[0]["status"] == "empty"

    docx_id = up["added"][1]["id"]
    view = client.get(f"/api/documents/{docx_id}").json()
    assert "प्रकाशसंश्लेषण" in view["text"] and "Chlorophyll | Green pigment" in view["text"]
    dl = client.get(f"/api/documents/{docx_id}/file")
    assert dl.status_code == 200 and dl.content == sample_files["docx"].read_bytes()

    backup = client.get("/api/backup")
    assert backup.status_code == 200 and backup.headers["content-type"] == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(backup.content)).namelist()
    assert "index.json" in names and f"files/{docx_id}/मराठी नोट्स.docx" in names

    assert client.delete(f"/api/documents/{docx_id}").json()["deleted"]["id"] == docx_id
    assert client.get(f"/api/documents/{docx_id}").status_code == 404
    assert client.delete(f"/api/documents/{docx_id}").status_code == 404
    restored = client.post("/api/restore", files={"file": ("b.zip", backup.content)}).json()
    assert restored == {"added": 1}
    assert client.get(f"/api/documents/{docx_id}/file").content == sample_files["docx"].read_bytes()
    return up["added"]


def test_health_and_meta(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["database"]["kind"] == "json"
    assert h["generation"] == {"mode": "off", "connected": False, "detail": h["generation"]["detail"]}
    m = client.get("/api/meta").json()
    assert [l["value"] for l in m["languages"]] == ["en", "hi", "mr"]
    assert [t["value"] for t in m["tasks"]] == ["qa", "mcq", "explain"]
    assert m["file_types"] == [".pdf", ".docx", ".txt"] and m["word_limit"] == 300


def test_library_flow_json(client, sample_files):
    _library_flow(client, sample_files)


def test_upload_rejections(client, tmp_path):
    bad = tmp_path / "slides.pptx"
    bad.write_bytes(b"x")
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    r = _upload(client, [bad, empty])
    assert r["added"] == [] and len(r["problems"]) == 2
    assert "unsupported file type" in r["problems"][0]["error"] and "empty" in r["problems"][1]["error"]
    assert client.get("/api/backup").status_code == 400                     # empty library
    assert client.post("/api/restore", files={"file": ("x.zip", b"not a zip")}).status_code == 400
    assert client.get("/api/documents/../../etc/file").status_code == 404


@pytest.mark.parametrize("lang", ["en", "hi", "mr"])
@pytest.mark.parametrize("task", ["qa", "mcq", "explain"])
def test_generate_not_connected_is_honest(client, sample_files, lang, task):
    doc = _upload(client, [sample_files["txt"]])["added"][0]
    mcq = "Question: What do leaves contain?\nA) Chlorophyll\nB) Salt\nC) Sand\nD) Iron\nCorrect Answer: A"
    native = {"hi": " ".join(["प्रकाश संश्लेषण वह प्रक्रिया है जिसमें हरे पौधे अपना भोजन बनाते हैं।"] * 4),
              "mr": " ".join(["प्रकाशसंश्लेषण ही अशी प्रक्रिया आहे ज्यात हिरवी झाडे स्वतःचे अन्न तयार करतात."] * 4)}
    if lang == "en":
        body = dict(source="library", doc_id=doc["id"])
    else:       # the sample document is English; Hindi/Marathi need text in that language (see test_model_quality)
        body = dict(source="paste", text=native[lang])
    r = client.post("/api/generate", json=dict(language=lang, task=task, difficulty="easy",
                                               mcq=mcq if task == "explain" else "", **body))
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert res["status"] == "not_connected" and res["text"] == "" and res["draft_label"] == ""
    assert "No output was generated" in res["message"]
    req = r.json()["request"]
    assert req["source_name"] == ("notes.txt" if lang == "en" else "Pasted text")
    assert req["language"] == lang and req["task"] == task


def test_generate_validation_and_history(client, sample_files, passage):
    assert client.post("/api/generate", json=dict(source="library", doc_id=None)).status_code == 400
    assert client.post("/api/generate", json=dict(source="paste", text="  ")).status_code == 400
    assert client.post("/api/generate", json=dict(source="paste", text=passage, task="explain")).status_code == 400
    assert client.post("/api/generate", json=dict(source="paste", text=passage, task="notes")).status_code == 422
    assert client.post("/api/generate", json=dict(source="paste", text=passage, language="fr")).status_code == 422
    blank = _upload(client, [sample_files["blank_pdf"]])["added"][0]
    r = client.post("/api/generate", json=dict(source="library", doc_id=blank["id"]))
    assert r.status_code == 400 and "no usable text" in r.json()["detail"]

    long_text = " ".join([passage] * 10)
    rec = client.post("/api/generate", json=dict(source="paste", text=long_text, task="qa")).json()
    assert rec["result"]["truncated"] and rec["result"]["words_used"] == 300
    assert rec["result"]["words_total"] == len(long_text.split())
    short = client.post("/api/generate", json=dict(source="paste", text="too short", task="mcq")).json()
    assert short["result"]["status"] == "invalid_input"

    items = client.get("/api/history").json()["items"]
    assert [i["id"] for i in items] == [rec["id"], short["id"]]            # oldest first
    assert client.delete("/api/history").json() == {"cleared": 2}
    assert client.get("/api/history").json()["items"] == []


# ---------------------------------------------------------------- MongoDB (local server)

@pytest.fixture
def mongo_storage(tmp_path):
    pymongo = pytest.importorskip("pymongo")
    name = f"studymate_test_{uuid.uuid4().hex[:8]}"
    try:
        storage = open_storage("mongodb", "mongodb://127.0.0.1:27017", name, library_root=tmp_path / "lib")
    except RuntimeError as e:
        pytest.skip(str(e))
    yield storage
    pymongo.MongoClient("mongodb://127.0.0.1:27017").drop_database(name)


def test_library_flow_mongodb(mongo_storage, sample_files, passage):
    client = _client(mongo_storage)
    assert client.get("/api/health").json()["database"]["kind"] == "mongodb"
    added = _library_flow(client, sample_files)
    col = mongo_storage.library.index.col
    assert col.count_documents({}) == 4 and col.find_one({"_id": added[0]["id"]})["name"] == "photosynthesis.pdf"
    assert not (mongo_storage.library.root / "index.json").exists()          # metadata lives in MongoDB
    client.post("/api/generate", json=dict(source="paste", text=passage))
    items = client.get("/api/history").json()["items"]
    assert len(items) == 1 and items[0]["result"]["status"] == "not_connected"
    assert client.delete("/api/history").json() == {"cleared": 1}


def test_mongodb_imports_existing_json_index(tmp_path, sample_files):
    pymongo = pytest.importorskip("pymongo")
    root = tmp_path / "lib"
    doc = open_storage("json", library_root=root).library.add(sample_files["txt"], "Science")
    name = f"studymate_test_{uuid.uuid4().hex[:8]}"
    try:
        storage = open_storage("mongodb", "mongodb://127.0.0.1:27017", name, library_root=root)
    except RuntimeError as e:
        pytest.skip(str(e))
    try:
        assert [d.id for d in storage.library.documents()] == [doc.id]
    finally:
        pymongo.MongoClient("mongodb://127.0.0.1:27017").drop_database(name)


def test_unreachable_mongodb_fails_clearly(tmp_path):
    pytest.importorskip("pymongo")
    with pytest.raises(RuntimeError, match="STUDYMATE_DB=json"):
        open_storage("mongodb", "mongodb://127.0.0.1:1/?serverSelectionTimeoutMS=300", "x", library_root=tmp_path)


# ---------------------------------------------------------------- Kaggle model server (remote path)

class _StubModel:
    """Test double for the GPU model: echoes which prompt it received. Never used outside tests."""
    info = {"gpu": "stub"}

    def generate(self, user_text):
        return dict(text="Question: stub?\nAnswer: stub.", prompt_tokens=len(user_text.split()), new_tokens=7,
                    seconds=0.1, finished=True)


def test_model_role_requires_token():
    with pytest.raises(ValueError, match="STUDYMATE_API_TOKEN"):
        create_app(Settings(role="model", api_token=""))
    server = TestClient(create_app(Settings(role="model", api_token=TOKEN)))
    assert server.get("/api/health").json()["role"] == "model"
    assert server.get("/api/model/status").status_code == 401
    assert server.get("/api/model/status", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert server.get("/api/documents").status_code == 404                  # no library on the model server
    st = server.get("/api/model/status", headers={"Authorization": f"Bearer {TOKEN}"}).json()
    assert st["connected"] is False                                           # no GPU here


def test_local_app_uses_remote_model_server(client, monkeypatch, passage):
    server = TestClient(create_app(Settings(role="model", api_token=TOKEN)))
    base = "https://example-tunnel.trycloudflare.com"

    def route(method, url, headers=None, timeout=None, **kw):            # httpx -> in-process model server
        assert url.startswith(base)
        return server.request(method, url[len(base):], headers=headers, **kw)

    monkeypatch.setattr(httpx, "request", route)
    monkeypatch.setenv(remote.URL_ENV, base)

    monkeypatch.setenv(remote.TOKEN_ENV, "wrong-token")
    gen = client.get("/api/health").json()["generation"]
    assert gen["mode"] == "remote" and not gen["connected"] and "rejected the access token" in gen["detail"]
    res = client.post("/api/generate", json=dict(source="paste", text=passage, task="qa")).json()["result"]
    assert res["status"] == "not_connected" and res["text"] == ""

    monkeypatch.setenv(remote.TOKEN_ENV, TOKEN)
    res = client.post("/api/generate", json=dict(source="paste", text=passage, task="qa")).json()["result"]
    assert res["status"] == "not_connected" and "disabled" in res["message"]   # server has no GPU model

    # Both apps share one Python process here, so "has a GPU model" is switched on only while the request is
    # being handled by the model server (i.e. inside the remote call): the local app itself has no GPU.
    in_remote = []
    real_available, real_generate = backend.model_available, remote.generate

    def remote_generate(*a):
        in_remote.append(1)
        try:
            return real_generate(*a)
        finally:
            in_remote.clear()

    monkeypatch.setattr(remote, "generate", remote_generate)
    monkeypatch.setattr(backend, "model_available", lambda: (True, "ready") if in_remote else real_available())
    monkeypatch.setattr(backend.model_mod.StudyMateModel, "get", classmethod(lambda cls, d: _StubModel()))
    rec = client.post("/api/generate", json=dict(source="paste", text=" ".join(["प्रकाशसंश्लेषण ही अशी प्रक्रिया आहे ज्यात हिरवी झाडे स्वतःचे अन्न तयार करतात."] * 4), language="mr", task="qa")).json()
    res = rec["result"]
    assert res["status"] == "ok" and res["text"] == "Question: stub?\nAnswer: stub."
    assert res["meta"]["host"] == "remote" and res["draft_label"] == backend.DRAFT_LABEL
    assert res["warnings"]                       # stub text is English: the Marathi script check flags it


def test_model_server_generate_direct(monkeypatch, passage):
    server = TestClient(create_app(Settings(role="model", api_token=TOKEN)))
    monkeypatch.setattr(backend, "model_available", lambda: (True, "ready"))
    monkeypatch.setattr(backend.model_mod.StudyMateModel, "get", classmethod(lambda cls, d: _StubModel()))
    auth = {"Authorization": f"Bearer {TOKEN}"}
    out = server.post("/api/model/generate", headers=auth,
                      json=dict(source_text=passage, language="en", task="qa", difficulty="easy")).json()
    assert out == {"status": "ok", "message": "Generated by the fine-tuned model.",
                   "text": "Question: stub?\nAnswer: stub.",
                   "meta": {"prompt_tokens": out["meta"]["prompt_tokens"], "new_tokens": 7, "seconds": 0.1,
                            "finished": True}}
    bad = server.post("/api/model/generate", headers=auth,
                      json=dict(source_text="short", language="en", task="qa", difficulty="easy")).json()
    assert bad["status"] == "invalid_input" and bad["text"] == ""
