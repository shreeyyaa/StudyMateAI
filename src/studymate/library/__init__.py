"""My Library: on-disk document storage and text extraction for PDF, DOCX and TXT study notes."""

from studymate.library.extract import ALLOWED_EXTENSIONS, ExtractionResult, extract_text
from studymate.library.store import Document, JsonIndex, Library, LibraryError, MongoIndex, default_root

__all__ = ["ALLOWED_EXTENSIONS", "Document", "ExtractionResult", "JsonIndex", "Library", "LibraryError",
           "MongoIndex", "default_root", "extract_text"]
