"""On-disk document library.

Layout under the library root (default: <project>/library, or $STUDYMATE_LIBRARY_DIR):
    index.json                    metadata for every document (JsonIndex; with MongoIndex it lives in MongoDB)
    files/<id>/<original name>    the uploaded file, unchanged
    text/<id>.txt                 extracted plain text (what Study Mode sends to the model)

On Kaggle the root is /kaggle/working/studymate_library, which exists only for the running session:
use export_zip() / import_zip() to back the library up and restore it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import unicodedata
import uuid
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from studymate.library.extract import ALLOWED_EXTENSIONS, extract_text

ROOT_ENV = "STUDYMATE_LIBRARY_DIR"
MAX_FILE_BYTES = 20 * 1024 * 1024
DEFAULT_SUBJECT = "General"
SUBJECTS = ["General", "Science", "History", "Geography", "Polity", "Economy", "Environment", "Mathematics",
            "Languages"]
_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_lock = threading.RLock()


class LibraryError(ValueError):
    """A user-facing problem with a library operation."""


def default_root() -> Path:
    env = os.environ.get(ROOT_ENV)
    return Path(env) if env else Path(__file__).resolve().parents[3] / "library"


def safe_name(name: str) -> str:
    base = Path(name.replace("\\", "/")).name.strip()
    # keep letters, digits and combining marks (Devanagari vowel signs/virama are marks, not \w)
    base = "".join(ch if ch.isalnum() or ch in "-_. ()" or unicodedata.category(ch).startswith("M") else "_"
                   for ch in base).strip(". ") or "document"
    stem, ext = os.path.splitext(base)
    return stem[:100] + ext.lower()


def clean_subject(subject: str | None) -> str:
    s = re.sub(r"\s+", " ", (subject or "").strip())[:40]
    return s or DEFAULT_SUBJECT


@dataclass
class Document:
    id: str
    name: str
    ext: str            # pdf | docx | txt
    subject: str
    size: int
    uploaded_at: str    # ISO 8601, UTC
    status: str         # ok | empty | error  (text extraction)
    message: str
    words: int
    pages: int | None = None
    warning: str = ""   # extracted text may be damaged (see extract.PDF_DEVANAGARI_WARNING)

    @property
    def usable(self) -> bool:
        return self.status == "ok" and self.words > 0

    @property
    def uploaded_label(self) -> str:
        try:
            return datetime.fromisoformat(self.uploaded_at).astimezone().strftime("%d %b %Y, %H:%M")
        except ValueError:
            return self.uploaded_at


def _to_doc(raw: dict) -> Document | None:
    if not isinstance(raw, dict) or not _ID_RE.match(str(raw.get("id", ""))):
        return None
    fields = set(Document.__dataclass_fields__)
    return Document(**{k: v for k, v in raw.items() if k in fields})


class JsonIndex:
    """Document metadata in <root>/index.json (default; used on Kaggle and by the tests)."""
    kind = "json"

    def __init__(self, root: Path):
        self.path = Path(root) / "index.json"

    def all(self) -> dict[str, Document]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {d.id: d for d in map(_to_doc, raw.get("documents", [])) if d}

    def _save(self, docs: dict[str, Document]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "documents": [asdict(d) for d in docs.values()]},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def get(self, doc_id: str) -> Document | None:
        return self.all().get(doc_id)

    def put(self, doc: Document) -> None:
        docs = self.all()
        docs[doc.id] = doc
        self._save(docs)

    def remove(self, doc_id: str) -> Document | None:
        docs = self.all()
        doc = docs.pop(doc_id, None)
        if doc:
            self._save(docs)
        return doc


class MongoIndex:
    """Document metadata in a MongoDB collection (one record per document, _id = document id).
    The files and extracted text stay in the library folder on disk."""
    kind = "mongodb"

    def __init__(self, collection):
        self.col = collection

    def all(self) -> dict[str, Document]:
        return {d.id: d for d in map(_to_doc, self.col.find({}, {"_id": 0})) if d}

    def get(self, doc_id: str) -> Document | None:
        raw = self.col.find_one({"_id": doc_id}, {"_id": 0})
        return _to_doc(raw) if raw else None

    def put(self, doc: Document) -> None:
        self.col.replace_one({"_id": doc.id}, {"_id": doc.id, **asdict(doc)}, upsert=True)

    def remove(self, doc_id: str) -> Document | None:
        raw = self.col.find_one_and_delete({"_id": doc_id}, projection={"_id": 0})
        return _to_doc(raw) if raw else None


class Library:
    def __init__(self, root: str | Path | None = None, index: JsonIndex | MongoIndex | None = None):
        self.root = Path(root) if root else default_root()
        self.index = index or JsonIndex(self.root)

    # ---------------------------------------------------------------- queries
    def documents(self, query: str = "", subject: str = "all") -> list[Document]:
        q = (query or "").strip().lower()
        with _lock:
            docs = list(self.index.all().values())
        docs = [d for d in docs if (subject in ("all", "", None) or d.subject == subject)
                and (not q or q in d.name.lower() or q in d.subject.lower())]
        return sorted(docs, key=lambda d: d.uploaded_at, reverse=True)

    def subjects(self) -> list[str]:
        return sorted({d.subject for d in self.documents()})

    def get(self, doc_id: str | None) -> Document | None:
        if not doc_id or not _ID_RE.match(doc_id):
            return None
        with _lock:
            return self.index.get(doc_id)

    def file_path(self, doc_id: str) -> Path | None:
        doc = self.get(doc_id)
        if not doc:
            return None
        p = self.root / "files" / doc.id / doc.name
        return p if p.is_file() else None

    def text(self, doc_id: str) -> str:
        doc = self.get(doc_id)
        p = self.root / "text" / f"{doc_id}.txt"
        return p.read_text(encoding="utf-8") if doc and p.is_file() else ""

    # ---------------------------------------------------------------- changes
    def add(self, src: str | Path, subject: str | None = None, name: str | None = None) -> Document:
        src = Path(src)
        filename = safe_name(name or src.name)
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise LibraryError(f"{filename}: unsupported file type. Use PDF, DOCX or TXT.")
        size = src.stat().st_size
        if size > MAX_FILE_BYTES:
            raise LibraryError(f"{filename}: larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
        if size == 0:
            raise LibraryError(f"{filename}: the file is empty.")
        doc_id = uuid.uuid4().hex[:12]
        dest = self.root / "files" / doc_id / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        res = extract_text(dest)
        (self.root / "text").mkdir(parents=True, exist_ok=True)
        (self.root / "text" / f"{doc_id}.txt").write_text(res.text, encoding="utf-8")
        doc = Document(id=doc_id, name=filename, ext=ext[1:], subject=clean_subject(subject), size=size,
                       uploaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       status=res.status, message=res.message, words=res.words, pages=res.pages,
                       warning=res.warning)
        with _lock:
            self.index.put(doc)
        return doc

    def delete(self, doc_id: str) -> Document:
        if not doc_id or not _ID_RE.match(doc_id):
            raise LibraryError("Document not found.")
        with _lock:
            doc = self.index.remove(doc_id)
            if not doc:
                raise LibraryError("Document not found.")
        shutil.rmtree(self.root / "files" / doc_id, ignore_errors=True)
        (self.root / "text" / f"{doc_id}.txt").unlink(missing_ok=True)
        return doc

    # ---------------------------------------------------------------- backup / restore
    def export_zip(self, dest_dir: str | Path) -> Path:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / f"studymate_library_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
        with _lock, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            # the backup always carries index.json, whichever index (file or MongoDB) is in use
            docs = sorted(self.index.all().values(), key=lambda d: d.uploaded_at)
            z.writestr("index.json", json.dumps({"version": 1, "documents": [asdict(d) for d in docs]},
                                                ensure_ascii=False, indent=1))
            for sub in ("files", "text"):
                for p in sorted((self.root / sub).rglob("*")) if (self.root / sub).is_dir() else []:
                    if p.is_file():
                        z.write(p, p.relative_to(self.root).as_posix())
        return out

    def import_zip(self, zip_path: str | Path) -> int:
        """Restore documents from a backup ZIP. Existing documents are kept; returns the number added."""
        try:
            z = zipfile.ZipFile(zip_path)
        except zipfile.BadZipFile as e:
            raise LibraryError("This is not a valid ZIP file.") from e
        with z:
            try:
                incoming = json.loads(z.read("index.json").decode("utf-8")).get("documents", [])
            except (KeyError, ValueError) as e:
                raise LibraryError("This ZIP is not a StudyMate library backup (index.json missing).") from e
            names = set(z.namelist())
            added = 0
            with _lock:
                existing = set(self.index.all())
                for raw in incoming:
                    doc = _to_doc(raw)
                    if not doc or doc.id in existing:
                        continue
                    doc.name = safe_name(doc.name)
                    member = f"files/{doc.id}/{doc.name}"
                    if member not in names or Path(doc.name).suffix.lower() not in ALLOWED_EXTENSIONS:
                        continue
                    dest = self.root / "files" / doc.id / doc.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read(member))
                    tmember = f"text/{doc.id}.txt"
                    (self.root / "text").mkdir(parents=True, exist_ok=True)
                    if tmember in names:
                        (self.root / "text" / f"{doc.id}.txt").write_bytes(z.read(tmember))
                    else:
                        res = extract_text(dest)
                        (self.root / "text" / f"{doc.id}.txt").write_text(res.text, encoding="utf-8")
                        doc.status, doc.message, doc.words, doc.pages, doc.warning = (res.status, res.message, res.words,
                                                                            res.pages, res.warning)
                    self.index.put(doc)
                    existing.add(doc.id)
                    added += 1
        return added
