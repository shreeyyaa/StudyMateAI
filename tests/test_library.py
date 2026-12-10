"""My Library storage and PDF/DOCX/TXT text extraction (real files, no UI)."""

from __future__ import annotations

import json
import zipfile

import pytest

from studymate.library import Library, LibraryError, extract_text
from studymate.library.store import safe_name


def test_extracts_pdf_docx_txt(sample_files, passage):
    pdf = extract_text(sample_files["pdf"])
    assert pdf.status == "ok" and pdf.pages == 1 and "chlorophyll" in pdf.text and pdf.words == len(passage.split())
    docx = extract_text(sample_files["docx"])
    assert docx.status == "ok" and "प्रकाशसंश्लेषण" in docx.text and "Chlorophyll | Green pigment" in docx.text
    txt = extract_text(sample_files["txt"])
    assert txt.status == "ok" and txt.text.startswith("प्रकाश संश्लेषण") and passage.split()[-1] in txt.text


def test_extraction_reports_failures_honestly(sample_files, tmp_path):
    blank = extract_text(sample_files["blank_pdf"])
    assert blank.status == "empty" and blank.text == "" and "OCR" in blank.message
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4 not really a pdf")
    assert extract_text(broken).status == "error"
    fake_docx = tmp_path / "fake.docx"
    fake_docx.write_text("plain text pretending to be docx")
    assert extract_text(fake_docx).status == "error"
    assert extract_text(tmp_path / "x.exe").status == "error"


def test_devanagari_pdf_text_is_flagged(sample_files, monkeypatch):
    from studymate.library import extract as ex
    monkeypatch.setattr(ex, "_pdf", lambda p: ("प्रकाश संेषण वह प्रिया है िजसके ारा हरे पौधे अपना भोजन बनाते हैं", 1))
    r = extract_text(sample_files["pdf"])
    assert r.status == "ok" and "DOCX or TXT" in r.warning and "2 broken character sequences" in r.warning
    assert extract_text(sample_files["docx"]).warning == ""          # DOCX Devanagari is not flagged
    assert ex._BROKEN_DEVANAGARI.findall("प्रकाश संश्लेषण की प्रक्रिया जिसके द्वारा") == []   # correct text: no false hits


def test_add_list_search_view_delete(tmp_path, sample_files):
    lib = Library(tmp_path / "lib")
    assert lib.documents() == []
    a = lib.add(sample_files["pdf"], "Science")
    b = lib.add(sample_files["docx"], "  Languages ")
    c = lib.add(sample_files["blank_pdf"], "")
    assert (a.ext, a.subject, a.usable) == ("pdf", "Science", True)
    assert b.subject == "Languages" and b.name == "मराठी नोट्स.docx" and b.usable
    assert c.subject == "General" and not c.usable and c.status == "empty"
    assert len(lib.documents()) == 3 and lib.subjects() == ["General", "Languages", "Science"]
    assert [d.id for d in lib.documents(subject="Science")] == [a.id]
    assert [d.id for d in lib.documents("photo")] == [a.id]            # search by file name
    assert {d.id for d in lib.documents("lang")} == {b.id}             # search by subject
    assert lib.file_path(a.id).read_bytes() == sample_files["pdf"].read_bytes()   # stored unchanged
    assert "chlorophyll" in lib.text(a.id)
    assert a.uploaded_label and Library(tmp_path / "lib").get(a.id) == a           # persisted in index.json
    lib.delete(a.id)
    assert lib.get(a.id) is None and not (tmp_path / "lib" / "files" / a.id).exists()
    with pytest.raises(LibraryError):
        lib.delete(a.id)


def test_rejects_bad_uploads(tmp_path):
    lib = Library(tmp_path / "lib")
    exe = tmp_path / "virus.exe"
    exe.write_bytes(b"MZ")
    with pytest.raises(LibraryError, match="unsupported"):
        lib.add(exe)
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    with pytest.raises(LibraryError, match="empty"):
        lib.add(empty)
    assert lib.get("../../etc") is None and lib.documents() == []


def test_safe_names():
    assert safe_name("../../evil.PDF") == "evil.pdf"
    assert safe_name("C:\\Users\\x\\notes<1>.txt") == "notes_1_.txt"
    assert safe_name("मराठी नोट्स.docx") == "मराठी नोट्स.docx"


def test_backup_and_restore(tmp_path, sample_files):
    src = Library(tmp_path / "a")
    d1 = src.add(sample_files["pdf"], "Science")
    d2 = src.add(sample_files["txt"], "Hindi notes")
    zpath = src.export_zip(tmp_path / "backups")
    with zipfile.ZipFile(zpath) as z:
        assert "index.json" in z.namelist() and f"files/{d1.id}/{d1.name}" in z.namelist()

    dst = Library(tmp_path / "b")
    assert dst.import_zip(zpath) == 2
    assert {d.id for d in dst.documents()} == {d1.id, d2.id}
    assert dst.text(d1.id) == src.text(d1.id) and dst.file_path(d2.id).read_bytes() == sample_files["txt"].read_bytes()
    assert dst.import_zip(zpath) == 0                                # existing documents are kept, not duplicated

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("hello.txt", "x")
    with pytest.raises(LibraryError, match="not a StudyMate"):
        dst.import_zip(bad)
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("index.json", json.dumps({"documents": [dict(d1.__dict__, id="../../../x")]}))
    assert dst.import_zip(evil) == 0                                 # invalid ids are ignored
