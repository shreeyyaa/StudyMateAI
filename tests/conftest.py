"""Shared fixtures: small real PDF / DOCX / TXT files for library and extraction tests."""

from __future__ import annotations

from pathlib import Path

import pytest

PASSAGE = ("Photosynthesis is the process by which green plants prepare their own food. Leaves contain chlorophyll, "
           "which captures sunlight. Using this energy, plants combine carbon dioxide from the air with water from "
           "the soil to make glucose, and they release oxygen into the air as a by-product of the process.")


def write_pdf(path: Path, lines: list[str]) -> Path:
    """Minimal valid one-page PDF with a Helvetica text layer (ASCII text)."""
    ops = ["BT", "/F1 11 Tf", "14 TL", "50 780 Td"]
    for line in lines:
        ops.append("(" + line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ") Tj T*")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path


def write_blank_pdf(path: Path) -> Path:
    """A page with no text layer (like a scanned page)."""
    return write_pdf(path, [])


def write_docx(path: Path, paragraphs: list[str], table: list[list[str]] | None = None) -> Path:
    docx = pytest.importorskip("docx")
    d = docx.Document()
    for p in paragraphs:
        d.add_paragraph(p)
    if table:
        t = d.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for col, val in enumerate(row):
                t.cell(r, col).text = val
    d.save(str(path))
    return path


@pytest.fixture
def passage() -> str:
    return PASSAGE


@pytest.fixture
def sample_files(tmp_path) -> dict[str, Path]:
    words = PASSAGE.split()
    lines = [" ".join(words[i:i + 10]) for i in range(0, len(words), 10)]
    src = tmp_path / "src"
    src.mkdir()
    txt = src / "notes.txt"
    txt.write_text("प्रकाश संश्लेषण वह प्रक्रिया है जिसके द्वारा हरे पौधे अपना भोजन बनाते हैं।\n" + PASSAGE, encoding="utf-8")
    return {
        "pdf": write_pdf(src / "photosynthesis.pdf", lines),
        "blank_pdf": write_blank_pdf(src / "scanned.pdf"),
        "docx": write_docx(src / "मराठी नोट्स.docx", ["प्रकाशसंश्लेषण ही हिरव्या वनस्पतींची अन्न तयार करण्याची प्रक्रिया आहे.", PASSAGE],
                           [["Term", "Meaning"], ["Chlorophyll", "Green pigment"]]),
        "txt": txt,
    }
