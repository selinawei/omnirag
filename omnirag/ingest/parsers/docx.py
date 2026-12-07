"""DOCX parser: heading-style section paths, tables, inline images."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from omnirag.ingest.contract import ParsedImage, ParsedSource, ParsedText
from omnirag.ingest.parsers._tables import add_table, temp_dir, warn

_HEADING = re.compile(r"^heading\s*(\d+)$", re.IGNORECASE)
_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/bmp": ".bmp", "image/tiff": ".tif"}


def _level(p: Paragraph) -> int | None:
    name = p.style.name if p.style is not None else ""
    if name.lower() == "title":
        return 1
    m = _HEADING.match(name or "")
    return int(m[1]) if m else None


def _images(p: Paragraph, src: ParsedSource, counter: list[int]) -> None:
    for blip in p._p.xpath(".//a:blip"):
        rid = blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
        try:
            part = p.part.related_parts[rid]
            ext = _EXT.get(part.content_type, Path(str(part.partname)).suffix or ".bin")
            dest = temp_dir(src, "omnirag_docx_") / f"img{counter[0]}{ext}"
            dest.write_bytes(part.blob)
            counter[0] += 1
            src.images.append(ParsedImage(dest))
        except Exception as e:  # noqa: BLE001 - one bad element must not abort the file
            warn(src, f"image skipped: {e}")


def parse_docx(path: Path) -> ParsedSource:
    path = Path(path)
    doc = Document(str(path))
    src = ParsedSource(format="docx", title=(doc.core_properties.title or "").strip() or path.name)
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    n_tables = 0
    counter = [0]

    def section() -> str | None:
        return " > ".join(t for _, t in stack) or None

    def flush() -> None:
        text = "\n".join(buf).strip()
        buf.clear()
        if text:
            src.texts.append(ParsedText(text, None, section()))

    for k, item in enumerate(doc.iter_inner_content()):
        try:
            if isinstance(item, Table):
                flush()
                grid = [[c.text for c in row.cells] for row in item.rows]
                if add_table(src, grid, f"docx:t{n_tables}", None, section()):
                    n_tables += 1
            else:
                _images(item, src, counter)
                text = item.text.strip()
                if not text:
                    continue
                lvl = _level(item)
                if lvl is None:
                    buf.append(text)
                    continue
                flush()
                while stack and stack[-1][0] >= lvl:
                    stack.pop()
                stack.append((lvl, text))
        except Exception as e:  # noqa: BLE001 - one bad element must not abort the file
            warn(src, f"body element {k} skipped: {e}")
    flush()
    return src
