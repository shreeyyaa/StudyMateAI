"""Plain-text extraction from TXT, PDF (pypdf) and DOCX (python-docx).

Extraction is reported honestly: a PDF with no text layer (scanned pages) yields no text; there is no OCR.
Hindi/Marathi (Devanagari) PDFs: tested with browser-generated PDFs (Nirmala UI, Mangal fonts), pypdf drops
conjuncts and misplaces vowel signs (e.g. "प्रक्रिया" -> "प्रिया", "जिसके" -> "िजसके"). Such documents are kept but
flagged with a warning; DOCX and TXT keep Devanagari text intact and are recommended for Hindi/Marathi notes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LETTER = re.compile(r"[^\W\d_]")
# A Devanagari dependent vowel sign / virama must follow a consonant (or nukta/another sign). One that starts a word,
# or follows a space or an independent vowel, is a broken sequence typical of PDF extraction.
_BROKEN_DEVANAGARI = re.compile(r"(?:^|(?<=[\s\u0904-\u0914\u0960\u0961]))[\u093E-\u094D\u0962\u0963]", re.M)
PDF_DEVANAGARI_WARNING = ("Hindi/Marathi text extracted from PDFs is often damaged (missing conjuncts, misplaced vowel "
                          "signs). Check the preview; for Hindi/Marathi notes, upload DOCX or TXT instead.")


@dataclass
class ExtractionResult:
    text: str
    status: str        # "ok" | "empty" | "error"
    message: str
    pages: int | None = None
    warning: str = ""  # text was extracted but may be damaged (Devanagari PDFs)

    @property
    def words(self) -> int:
        return len(self.text.split())


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def _txt(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _pdf(path: Path) -> tuple[str, int]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as e:  # noqa: BLE001
            raise ValueError("the PDF is password-protected") from e
    pages = [(p.extract_text() or "") for p in reader.pages]
    return "\n\n".join(pages), len(pages)


def _docx(path: Path) -> str:
    import docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for table in d.tables:
        for row in table.rows:
            cells = []
            for cell in row.cells:
                if cell.text and (not cells or cells[-1] != cell.text):   # merged cells repeat their text
                    cells.append(cell.text)
            parts.append(" | ".join(cells))
    return "\n".join(parts)


def extract_text(path: str | Path) -> ExtractionResult:
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return ExtractionResult("", "error", f"Unsupported file type '{ext}'. Use PDF, DOCX or TXT.")
    pages = None
    try:
        if ext == ".txt":
            text = _txt(p)
        elif ext == ".pdf":
            text, pages = _pdf(p)
        else:
            text = _docx(p)
    except Exception as e:  # noqa: BLE001 - reported to the user; nothing is invented in its place
        return ExtractionResult("", "error", f"Could not read this {ext[1:].upper()} file: {e}")
    text = _clean(text)
    if not _LETTER.search(text):
        why = (" It may be a scanned/image-only PDF; OCR is not supported." if ext == ".pdf" else "")
        return ExtractionResult("", "empty", f"No extractable text was found.{why}", pages)
    msg = f"Text extracted: {len(text.split()):,} words" + (f" from {pages} page{'s' if pages != 1 else ''}" if pages else "") + "."
    warning = ""
    if ext == ".pdf" and _DEVANAGARI.search(text):
        broken = len(_BROKEN_DEVANAGARI.findall(text))
        warning = PDF_DEVANAGARI_WARNING + (f" {broken} broken character sequence{'s' if broken != 1 else ''} "
                                            "detected." if broken else "")
    return ExtractionResult(text, "ok", msg, pages, warning)
