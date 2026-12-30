from pathlib import Path

import pytest

from martialis.documents import list_documents, read_document, split_document
from martialis.errors import DocumentError
from martialis.schemas import Document


def test_reads_every_format(tmp_path: Path) -> None:
    import docx
    import openpyxl
    from fpdf import FPDF
    from pptx import Presentation

    word = docx.Document()
    word.add_paragraph("Alpha")
    table = word.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Beta", "42"
    word.save(str(tmp_path / "a.docx"))
    slides = Presentation()
    slide = slides.slides.add_slide(slides.slide_layouts[5])
    slide.shapes.title.text = "Alpha"
    slide.notes_slide.notes_text_frame.text = "Beta"
    slides.save(str(tmp_path / "b.pptx"))
    book = openpyxl.Workbook()
    book.active.append(["Alpha", 42])
    book.active.append(["Beta", None])
    book.save(tmp_path / "c.xlsx")
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica")
    pdf.multi_cell(0, 6, "Alpha\nBeta")
    pdf.output(str(tmp_path / "d.pdf"))
    (tmp_path / "e.html").write_text("<p>Alpha</p><script>no()</script><p>Beta</p>")
    (tmp_path / "f.txt").write_bytes("Alpha perché Beta".encode("cp1252"))

    found = list_documents(tmp_path)
    assert len(found) == 6
    for path in found.values():
        text = read_document(path).text
        assert "Alpha" in text and "Beta" in text and "no()" not in text
    assert "Beta | 42" in read_document(tmp_path / "a.docx").text
    assert "perché" in read_document(tmp_path / "f.txt").text


@pytest.mark.parametrize(
    ("name", "data"), [("a.txt", b"  \n"), ("a.pdf", b"nonsense"), ("a.docx", b"x")]
)
def test_unusable_files_are_explained(tmp_path: Path, name: str, data: bytes) -> None:
    (tmp_path / name).write_bytes(data)
    with pytest.raises(DocumentError, match=name):
        read_document(tmp_path / name)


def test_hidden_files_are_skipped(tmp_path: Path) -> None:
    (tmp_path / ".secret").mkdir()
    (tmp_path / ".secret" / "a.txt").write_text("x")
    (tmp_path / "~$b.docx").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.txt").write_text("x")
    assert list(list_documents(tmp_path)) == ["sub/c.txt"]


def test_splitting_loses_nothing() -> None:
    words = [f"word{i}" for i in range(4000)]
    text = "\n\n".join(". ".join(words[i : i + 50]) for i in range(0, 4000, 50))
    chunks = split_document(Document(id="d", text=text), size=200, overlap=20)
    assert len(chunks) > 10
    assert all(len(c.text) <= 800 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert all(f"{w}" in joined for w in words)
    assert chunks[1].text.split(".")[0].strip() in chunks[0].text  # overlap


def test_text_without_spaces_is_split() -> None:
    chunks = split_document(Document(id="d", text="x" * 5000), size=100, overlap=10)
    assert sum(len(c.text) for c in chunks) >= 5000 and max(len(c.text) for c in chunks) <= 400
