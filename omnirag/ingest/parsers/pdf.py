"""PDF parser (PyMuPDF): per-page text with exact page anchors, heading-based section labels, tables, images.

Text blocks inside a detected table are not page text: the table is stored as a SQL table plus a `table_text` chunk
(pipe-joined rows) on its page. That chunk is headed by the table's caption, the last `CAPTION_LINES` text lines above
it on the page (below the previous table), at most `CAPTION_CHARS` characters (F_core: a 10-K's balance-sheet rows
were stored without the statement title above them, under a stale section label, so a search for the statement did
not find its rows).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from omnirag.ingest.contract import ParsedImage, ParsedSource, ParsedText
from omnirag.ingest.parsers._tables import add_table, temp_dir, warn

MIN_IMAGE_PX = 100
HEADING_RATIO = 1.15
MAX_HEADING_WORDS = 14
COVER_MAX_BODY_WORDS = 20
CAPTION_LINES = 3
CAPTION_CHARS = 240
_NUMBERED = re.compile(r"^\d+(\.\d+)*\.?\s+\S")


@dataclass
class _Block:
    rect: pymupdf.Rect
    lines: list[tuple[str, float, bool]]  # (text, max span size, bold)


def _body_size(pages: list[list[_Block]]) -> float:
    sizes: Counter[float] = Counter()
    for blocks in pages:
        for b in blocks:
            for text, size, _ in b.lines:
                sizes[round(size, 1)] += len(text)
    return sizes.most_common(1)[0][0] if sizes else 0.0


def _blocks(page: pymupdf.Page) -> list[_Block]:
    out = []
    for block in page.get_text("dict")["blocks"]:
        lines = []
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if spans:
                text = " ".join("".join(s["text"] for s in spans).split())
                lines.append((text, max(s["size"] for s in spans), all(s["flags"] & 16 for s in spans)))
        if lines:
            out.append(_Block(pymupdf.Rect(block["bbox"]), lines))
    return out


def _is_heading(line: tuple[str, float, bool], body: float) -> bool:
    text, size, bold = line
    if len(text.split()) > MAX_HEADING_WORDS:
        return False
    return bool(body and size >= body * HEADING_RATIO) or (bold and bool(_NUMBERED.match(text)))


def _overlaps(rect: pymupdf.Rect, rects: list[pymupdf.Rect]) -> bool:
    area = rect.get_area() or 1.0
    return any((rect & r).get_area() / area > 0.5 for r in rects)


def _split_page(blocks: list[_Block], body: float, section: str | None, title_sizes: set[float]):
    """Cut one page's blocks at heading lines. Returns (segments [(section, text)], block sections, last section).

    Headings whose size is in `title_sizes` (a cover title) are returned as titles, not sections.
    """
    segments: list[tuple[str | None, str]] = []
    block_sections: list[str | None] = []
    titles: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        text = "\n".join(buf).strip()
        buf.clear()
        if text:
            segments.append((section, text))

    for b in blocks:
        cur: list[str] = []
        for line in b.lines:
            if _is_heading(line, body):
                if round(line[1], 1) in title_sizes:
                    titles.append(line[0])
                    cur.append(line[0])
                    continue
                if cur:
                    buf.append("\n".join(cur))
                    cur = []
                flush()
                section = line[0]
            cur.append(line[0])
        if cur:
            buf.append("\n".join(cur))
        block_sections.append(section)  # section in force at the END of the block
    flush()
    return segments, block_sections, section, titles


def _caption(blocks: list[_Block], rect: pymupdf.Rect, floor: float) -> str:
    """The last text lines above `rect` and below `floor` (the previous table's bottom edge on the page), from blocks
    that overlap the table horizontally (not the other column of a two-column page)."""
    lines = [line[0] for b in sorted(blocks, key=lambda b: (b.rect.y0, b.rect.x0))
             if b.rect.y1 <= rect.y0 + 2 and b.rect.y0 >= floor and b.rect.x1 > rect.x0 and b.rect.x0 < rect.x1
             for line in b.lines]  # fmt: skip
    out: list[str] = []
    for line in reversed(lines[-CAPTION_LINES:]):
        if sum(len(x) + 1 for x in out) + len(line) > CAPTION_CHARS:
            break
        out.insert(0, line)
    return "\n".join(out)


def _cover_sizes(pages: list[list[_Block]], body: float) -> set[float]:
    """Heading font sizes used only on a sparse first page: a cover title, not a section."""
    if len(pages) < 2 or not pages[0]:
        return set()
    words = sum(len(t.split()) for b in pages[0] for t, sz, bd in b.lines if not _is_heading((t, sz, bd), body))
    if words > COVER_MAX_BODY_WORDS:
        return set()
    first = {round(sz, 1) for b in pages[0] for t, sz, bd in b.lines if _is_heading((t, sz, bd), body)}
    rest = {round(sz, 1) for blocks in pages[1:] for b in blocks for _, sz, _ in b.lines}
    return first - rest


def parse_pdf(path: Path) -> ParsedSource:
    path = Path(path)
    src = ParsedSource(format="pdf", title=path.name)
    doc = pymupdf.open(path)
    try:
        meta_title = (doc.metadata or {}).get("title")
        if meta_title and meta_title.strip():
            src.title = meta_title.strip()
        all_blocks: list[list[_Block]] = []
        for page in doc:
            try:
                all_blocks.append(_blocks(page))
            except Exception as e:  # noqa: BLE001 - one bad element must not abort the file
                all_blocks.append([])
                warn(src, f"page {page.number + 1}: layout analysis failed: {e}")
        body = _body_size(all_blocks)
        cover = _cover_sizes(all_blocks, body)
        section: str | None = None
        for page, blocks in zip(doc, all_blocks, strict=True):
            no = page.number + 1
            tables: list[tuple[list, pymupdf.Rect]] = []
            try:
                tables = [(t.extract(), pymupdf.Rect(t.bbox)) for t in page.find_tables().tables]
            except Exception as e:  # noqa: BLE001 - one bad element must not abort the file
                warn(src, f"page {no}: table extraction failed: {e}")
            rects = [r for _, r in tables]
            kept = [b for b in blocks if not _overlaps(b.rect, rects)]
            start = section
            segments, block_sections, section, titles = _split_page(kept, body, section, cover)
            if titles and src.title == path.name:
                src.title = titles[0]
            for sec, text in segments:
                src.texts.append(ParsedText(text, no, sec))
            k = 0
            for grid, rect in tables:
                above = [sec for b, sec in zip(kept, block_sections, strict=True) if b.rect.y0 <= rect.y0]
                floor = max((r.y1 for r in rects if r.y1 <= rect.y0 + 2 and r != rect), default=0.0)
                caption = _caption(kept, rect, floor)
                if add_table(src, grid, f"pdf:p{no}:t{k}", no, above[-1] if above else start, caption):
                    k += 1
            try:
                images = page.get_images(full=True)
            except Exception as e:  # noqa: BLE001 - one bad element must not abort the file
                warn(src, f"page {no}: image listing failed: {e}")
                images = []
            for img in images:
                try:
                    info = doc.extract_image(img[0])
                    if not info or info["width"] < MIN_IMAGE_PX or info["height"] < MIN_IMAGE_PX:
                        continue
                    dest = temp_dir(src, "omnirag_pdf_") / f"p{no}_x{img[0]}.{info['ext']}"
                    dest.write_bytes(info["image"])
                    src.images.append(ParsedImage(dest, page=no))
                except Exception as e:  # noqa: BLE001 - one bad element must not abort the file
                    warn(src, f"page {no}: image {img[0]} skipped: {e}")
        src.meta["pages"] = len(doc)
    finally:
        doc.close()
    return src
