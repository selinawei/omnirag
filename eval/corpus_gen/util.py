"""Helpers shared by the corpus renderers, the manifest and the full-context baseline."""

from __future__ import annotations

import os
import sqlite3
import zipfile
from pathlib import Path

from docx import Document
from docx.table import Table
from openpyxl import load_workbook
from pypdf import PdfReader

FIXED_ZIP_DATE_TIME = (2026, 1, 1, 0, 0, 0)
_UNIX = 3  # ZipInfo.create_system value for Unix, fixed so archives match across platforms
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
TEXT_SUFFIXES = frozenset({".md", ".csv"})


def normalize_zip(path: Path) -> None:
    """Rewrite a zip-based file (xlsx, docx) in place so that its bytes depend only on its entries' contents.

    Every entry is copied in its original order with a fixed `date_time` of `FIXED_ZIP_DATE_TIME`, a fixed creator
    system and no extra field or comment; names, data, compression method and permission bits are kept.
    """
    path = Path(path)
    with zipfile.ZipFile(path) as src:
        entries = [(info, src.read(info)) for info in src.infolist()]
    tmp = path.with_name(path.name + ".normalizing")
    with zipfile.ZipFile(tmp, "w") as dst:
        for info, data in entries:
            fixed = zipfile.ZipInfo(info.filename, date_time=FIXED_ZIP_DATE_TIME)
            fixed.compress_type = info.compress_type
            fixed.external_attr = info.external_attr
            fixed.create_system = _UNIX
            dst.writestr(fixed, data)
    os.replace(tmp, path)


def extract_text(path: Path) -> str:
    """Plain text of one corpus file, the same way for every consumer (token estimates, full-context baseline).

    SQLite: a `[table <name>]` line, a header line and one tab-separated line per row, for every table in creation
    order. XLSX: a `[sheet <name>]` line and one tab-separated line per non-empty row. CSV and Markdown: the file as
    is. E-mail (.eml): the raw message. PDF: pypdf text of every page. DOCX: paragraphs and table rows (cells
    tab-separated) in document order. PPTX: per slide, in shape order, the paragraphs of every text frame and the rows
    of every table (cells tab-separated).
    Images: the empty string (their content is not text).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return ""
    if suffix in TEXT_SUFFIXES:
        return path.read_text(encoding="utf-8")
    if suffix == ".eml":  # the raw message, as a text reader sees it
        return path.read_bytes().decode("utf-8")
    if suffix == ".pptx":
        return _pptx_text(path)
    if suffix == ".db":
        return _sqlite_text(path)
    if suffix == ".xlsx":
        return _xlsx_text(path)
    if suffix == ".pdf":
        return _pdf_text(path)
    if suffix == ".docx":
        return _docx_text(path)
    raise ValueError(f"no text extractor for {path} (suffix {suffix or 'none'!r})")


def corpus_files(root: Path) -> list[Path]:
    """Files under `root` that belong to the corpus, sorted.

    Hidden files and directories (names starting with ".", e.g. a macOS .DS_Store) and generator-private files under
    `_gen/` are left out.
    """
    root = Path(root)
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and not any(part.startswith(".") or part == "_gen" for part in p.relative_to(root).parts)
    )


def estimate_tokens(path: Path) -> int:
    """Token estimate (extracted characters / 4, rounded down) of one file or of the corpus files under a directory.

    A directory is read through `corpus_files`; any other file without an extractor raises `ValueError` naming it.
    """
    path = Path(path)
    files = [path] if path.is_file() else corpus_files(path)
    return sum(len(extract_text(p)) for p in files) // 4


def _cell(value: object) -> str:
    return "" if value is None else str(value)


def _sqlite_text(path: Path) -> str:
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        tables = [row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid")]
        lines: list[str] = []
        for table in tables:
            cursor = con.execute(f'SELECT * FROM "{table}" ORDER BY rowid')
            lines.append(f"[table {table}]")
            lines.append("\t".join(column[0] for column in cursor.description))
            lines.extend("\t".join(_cell(v) for v in row) for row in cursor)
    finally:
        con.close()
    return "\n".join(lines) + "\n"


def _xlsx_text(path: Path) -> str:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        lines: list[str] = []
        for sheet in workbook.worksheets:
            lines.append(f"[sheet {sheet.title}]")
            for row in sheet.iter_rows(values_only=True):
                if any(v is not None for v in row):
                    lines.append("\t".join(_cell(v) for v in row).rstrip("\t"))
    finally:
        workbook.close()
    return "\n".join(lines) + "\n"


def _pdf_text(path: Path) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def _pptx_text(path: Path) -> str:
    from pptx import Presentation

    lines: list[str] = []
    for slide in Presentation(str(path)).slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                lines.extend(paragraph.text for paragraph in shape.text_frame.paragraphs)
            elif shape.has_table:
                lines.extend("\t".join(cell.text for cell in row.cells) for row in shape.table.rows)
    return "\n".join(lines) + "\n"


def _docx_text(path: Path) -> str:
    lines: list[str] = []
    for block in Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            lines.extend("\t".join(cell.text for cell in row.cells) for row in block.rows)
        else:
            lines.append(block.text)
    return "\n".join(lines) + "\n"
