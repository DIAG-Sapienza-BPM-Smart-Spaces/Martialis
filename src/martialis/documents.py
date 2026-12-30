"""Reading and splitting the domain documents."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterator
from pathlib import Path

from martialis.errors import DocumentError
from martialis.schemas import Chunk, Document

CHARACTERS_PER_TOKEN = 4  # close enough to size passages, and independent of the model


def list_documents(folder: Path) -> dict[str, Path]:
    """Supported files below ``folder``, by document id. Hidden files are skipped."""
    if not folder.is_dir():
        raise DocumentError(f"Documents folder not found: {folder}")
    files = {}
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        hidden = any(part.startswith((".", "~$")) for part in relative.parts)
        if path.is_file() and not hidden and path.suffix.lower() in READERS:
            files[relative.as_posix()] = path
    return files


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_document(path: Path, document_id: str | None = None) -> Document:
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise DocumentError(f"{path.name}: this format is not supported")
    try:
        text = reader(path)
    except Exception as error:  # each library has its own exception types
        raise DocumentError(f"{path.name} cannot be read: {error}") from error
    text = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n").replace("\0", "")).strip()
    if not text:
        hint = ". It may be a scan: run OCR on it first" if path.suffix.lower() == ".pdf" else ""
        raise DocumentError(f"{path.name} contains no text{hint}")
    return Document(id=document_id or path.name, text=text)


# Readers


def _text(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _pdf(path: Path) -> str:
    import pypdfium2

    pages = []
    with pypdfium2.PdfDocument(path) as pdf:
        for page in pdf:
            text = page.get_textpage()
            pages.append(text.get_text_bounded())
            text.close()
            page.close()
    return "\n\n".join(pages)


def _table(rows: list[list[str]]) -> str:
    return "\n".join(" | ".join(" ".join(cell.split()) for cell in row) for row in rows if any(row))


def _docx(path: Path) -> str:
    import docx
    from docx.table import Table

    parts = []
    for item in docx.Document(str(path)).iter_inner_content():
        if isinstance(item, Table):
            parts.append(_table([[cell.text for cell in row.cells] for row in item.rows]))
        else:
            parts.append(item.text)
    return "\n\n".join(p for p in parts if p.strip())


def _pptx(path: Path) -> str:
    from pptx import Presentation

    slides = []
    for slide in Presentation(str(path)).slides:
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text_frame.text)
            elif getattr(shape, "has_table", False):
                parts.append(_table([[c.text for c in row.cells] for row in shape.table.rows]))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            parts.append(slide.notes_slide.notes_text_frame.text)
        slides.append("\n".join(p for p in parts if p.strip()))
    return "\n\n".join(slides)


def _xlsx(path: Path) -> str:
    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheets = [
            f"{sheet.title}\n"
            + _table(
                [
                    ["" if v is None else str(v) for v in row]
                    for row in sheet.iter_rows(values_only=True)
                ]
            )
            for sheet in book.worksheets
        ]
    finally:
        book.close()
    return "\n\n".join(sheets)


def _html(path: Path) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


READERS: dict[str, Callable[[Path], str]] = {
    **dict.fromkeys((".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".xml", ".rst"), _text),
    **dict.fromkeys((".html", ".htm"), _html),
    ".pdf": _pdf,
    ".docx": _docx,
    ".pptx": _pptx,
    ".xlsx": _xlsx,
}
SUPPORTED_SUFFIXES = frozenset(READERS)


# Splitting

_LEVELS = (
    re.compile(r"(?<=\n)\n+"),
    re.compile(r"(?<=\n)"),
    re.compile(r"(?<=[.!?;:])\s+"),
    re.compile(r"\s+"),
)


def _pieces(text: str, limit: int, level: int = 0) -> Iterator[str]:
    """Split at paragraphs, then lines, sentences and words, only as far as it is needed."""
    if len(text) <= limit:
        yield text
    elif level == len(_LEVELS):
        yield from (text[i : i + limit] for i in range(0, len(text), limit))
    else:
        position = 0
        for match in _LEVELS[level].finditer(text):
            if match.end() > position:
                yield from _pieces(text[position : match.end()], limit, level + 1)
                position = match.end()
        if position < len(text):
            yield from _pieces(text[position:], limit, level + 1)


def _tail(text: str, length: int) -> str:
    """The end of a text, from the start of a sentence if there is one, or else of a word."""
    if length <= 0:
        return ""
    end = text[-length:]
    for boundary in (r"(?<=[.!?;:])\s+|\n+", r"\s+"):
        if (match := re.search(boundary, end)) and match.end() < len(end):
            return end[match.end() :]
    return end


def split_document(document: Document, size: int, overlap: int) -> list[Chunk]:
    """Passages of up to ``size`` tokens. Each starts with the last ``overlap`` tokens or so of the
    previous one, so that a fact across the boundary is not lost.
    """
    limit = size * CHARACTERS_PER_TOKEN
    kept = min(overlap, size // 2) * CHARACTERS_PER_TOKEN
    passages: list[str] = []
    current = ""
    for piece in _pieces(document.text, limit - kept):
        if len(current) + len(piece) > limit:
            passages.append(current)
            current = _tail(current, kept)
        current += piece
    passages.append(current)
    texts = [p.strip() for p in passages if p.strip()]
    return [
        Chunk(id=f"{document.id}#{i}", document_id=document.id, text=t) for i, t in enumerate(texts)
    ]
