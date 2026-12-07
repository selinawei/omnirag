"""Format detection (extension + magic bytes + content sniff) and the parser registry."""

from __future__ import annotations

import codecs
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from omnirag.ingest.contract import ParsedSource
from omnirag.ingest.parsers.docx import parse_docx
from omnirag.ingest.parsers.image import parse_image
from omnirag.ingest.parsers.markdown import parse_markdown
from omnirag.ingest.parsers.pdf import parse_pdf
from omnirag.ingest.parsers.sqlite import parse_sqlite
from omnirag.ingest.parsers.tabular import parse_csv, parse_xlsx

Parser = Callable[[Path], ParsedSource]

SNIFF_BYTES = 4096
EXT_FORMAT = {
    ".sqlite": "sqlite", ".sqlite3": "sqlite", ".db": "sqlite", ".pdf": "pdf", ".docx": "docx", ".xlsx": "xlsx",
    ".csv": "csv", ".tsv": "csv", ".md": "md", ".markdown": "md", ".png": "image", ".jpg": "image", ".jpeg": "image",
}  # fmt: skip


@dataclass
class Detection:
    format: str
    meta: dict = field(default_factory=dict)  # `extension_mismatch` when the extension disagrees with the content


TEXT_EXTS = (".csv", ".tsv", ".md", ".markdown", ".txt")


def _decode(head: bytes, lenient: bool) -> str | None:
    """Decode a possibly truncated sniff prefix. None if binary; non-UTF-8 only decodes when `lenient`."""
    if b"\0" in head:
        return None
    try:
        return codecs.getincrementaldecoder("utf-8")().decode(head, final=False)
    except UnicodeDecodeError:
        return head.decode("cp1252", errors="replace") if lenient else None


def _delimited(text: str) -> bool:
    """Strong evidence of a delimited table: >= 3 lines, same field count (>= 2) on every line, not JSON-like."""
    lines = [ln for ln in text.splitlines() if ln.strip()][:20]
    if len(text) >= SNIFF_BYTES - 8:
        lines = lines[:-1]  # last line may be cut off
    if len(lines) < 3 or any(ln.lstrip()[0] in "{[" for ln in lines):
        return False
    for d in (",", "\t", ";", "|"):
        counts = {ln.count(d) for ln in lines}
        if len(counts) == 1 and counts.pop() >= 1:
            return True
    return False


def _by_content(path: Path, ext: str) -> str:
    with open(path, "rb") as f:
        head = f.read(SNIFF_BYTES)
    if head.startswith(b"SQLite format 3\0"):
        return "sqlite"
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
        return "image"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as z:
                names = set(z.namelist())
        except zipfile.BadZipFile:
            return "unknown"
        if "word/document.xml" in names:
            return "docx"
        if "xl/workbook.xml" in names:
            return "xlsx"
        return "unknown"
    text = _decode(head, lenient=ext in TEXT_EXTS)
    if text is None:
        return "unknown"
    if ext in (".csv", ".tsv"):
        return "csv"
    if ext in (".md", ".markdown"):
        return "md"
    if ext == ".txt":
        return "text"
    return "csv" if _delimited(text) else "text"


def detect(path: Path) -> Detection:
    path = Path(path)
    ext = path.suffix.lower()
    fmt = _by_content(path, ext)
    meta: dict = {}
    expected = EXT_FORMAT.get(ext)
    if expected and expected != fmt:
        meta["extension_mismatch"] = {"extension": ext, "expected": expected, "detected": fmt}
    return Detection(fmt, meta)


def detect_format(path: Path) -> str:
    return detect(path).format


class ParserRegistry:
    """Maps a format signature to a parser; generated parsers register under their own signature."""

    def __init__(self, builtins: bool = True):
        self._parsers: dict[str, Parser] = {}
        if builtins:
            self.register("sqlite", parse_sqlite)
            self.register("csv", parse_csv)
            self.register("xlsx", parse_xlsx)
            self.register("pdf", parse_pdf)
            self.register("docx", parse_docx)
            self.register("md", parse_markdown)
            self.register("image", parse_image)

    def register(self, format_signature: str, parser: Parser) -> None:
        self._parsers[format_signature] = parser

    def get(self, format_signature: str) -> Parser | None:
        return self._parsers.get(format_signature)

    def __contains__(self, format_signature: str) -> bool:
        return format_signature in self._parsers

    def formats(self) -> list[str]:
        return sorted(self._parsers)
