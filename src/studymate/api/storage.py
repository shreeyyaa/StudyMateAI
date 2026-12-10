"""Database layer: MongoDB (default) or JSON files, for library metadata and Study Mode history.

Uploaded files and their extracted text always stay in the library folder on disk ($STUDYMATE_LIBRARY_DIR);
the database holds the document records (`documents` collection) and generation history (`generations`).
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from studymate.library import JsonIndex, Library, MongoIndex
from studymate.library.store import default_root

HISTORY_KEEP = 200          # JSON history keeps the newest records only
_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JsonHistory:
    def __init__(self, root: Path):
        self.path = Path(root) / "history.json"

    def _load(self) -> list[dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else []
        except (OSError, ValueError):
            return []

    def add(self, record: dict) -> dict:
        rec = {"id": uuid.uuid4().hex, "created_at": _now(), **record}
        with _lock:
            items = (self._load() + [rec])[-HISTORY_KEEP:]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)
        return rec

    def list(self, limit: int = 50) -> list[dict]:
        with _lock:
            return self._load()[-limit:]

    def clear(self) -> int:
        with _lock:
            n = len(self._load())
            self.path.unlink(missing_ok=True)
        return n


class MongoHistory:
    def __init__(self, collection):
        self.col = collection

    def add(self, record: dict) -> dict:
        rec = {"id": uuid.uuid4().hex, "created_at": _now(), **record}
        self.col.insert_one({"_id": rec["id"], **rec})
        return rec

    def list(self, limit: int = 50) -> list[dict]:
        newest = list(self.col.find({}, {"_id": 0}).sort([("created_at", -1), ("_id", -1)]).limit(limit))
        return newest[::-1]

    def clear(self) -> int:
        return self.col.delete_many({}).deleted_count


@dataclass
class Storage:
    kind: str               # mongodb | json
    detail: str
    library: Library
    history: JsonHistory | MongoHistory


def open_storage(db: str = "mongodb", mongodb_uri: str = "mongodb://127.0.0.1:27017",
                 mongodb_db: str = "studymate", library_root: str | Path | None = None) -> Storage:
    root = Path(library_root) if library_root else default_root()
    if db == "json":
        return Storage("json", f"JSON files in {root}", Library(root), JsonHistory(root))

    from pymongo import MongoClient
    from pymongo.errors import PyMongoError

    client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=3000, tz_aware=False)
    try:
        client.admin.command("ping")
    except PyMongoError as e:
        raise RuntimeError(f"MongoDB is not reachable at {mongodb_uri} ({type(e).__name__}). Start MongoDB, set "
                           "STUDYMATE_MONGODB_URI, or run with STUDYMATE_DB=json.") from e
    database = client[mongodb_db]
    database["generations"].create_index("created_at")
    index = MongoIndex(database["documents"])
    # one-time import of an existing index.json library (e.g. created by the earlier Gradio UI)
    if database["documents"].estimated_document_count() == 0:
        for doc in JsonIndex(root).all().values():
            index.put(doc)
    detail = f"MongoDB database '{mongodb_db}'"
    return Storage("mongodb", detail, Library(root, index), MongoHistory(database["generations"]))
