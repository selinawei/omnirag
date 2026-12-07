"""Shared helpers for document parsers: grid -> ParsedTable plus its text rendering."""

from __future__ import annotations

import tempfile
from pathlib import Path

from omnirag.ingest.contract import ParsedSource, ParsedTable, ParsedText
from omnirag.ingest.parsers.tabular import _blank, _build_table


def _cell(v: object) -> str:
    return " ".join(str(v).split()) if not _blank(v) else ""


def render_grid(grid: list[list]) -> str:
    """Pipe-joined rows, one per line; the text a reader (and the BM25 index) sees for a table."""
    lines = [" | ".join(_cell(c) for c in row) for row in grid]
    return "\n".join(ln for ln in lines if ln.strip(" |"))


def add_table(
    src: ParsedSource, grid: list[list], origin: str, page: int | None = None, section: str | None = None,
    caption: str = "",
) -> bool:
    """Append the table and its `table_text` rendering to `src`. False if the grid had no usable content.

    `caption` (the text right above the table on its page, e.g. a statement title and its unit line) heads the
    `table_text` rendering only, so a search for the table's subject finds its rows; the SQL table is unchanged."""
    grid = [[None if _blank(c) else _cell(c) for c in row] for row in grid]
    table: ParsedTable | None = _build_table(grid, origin, None)
    text = render_grid(grid)
    if table is None or not text:
        return False
    src.tables.append(table)
    head = "\n".join(x.strip() for x in caption.splitlines() if x.strip())
    src.texts.append(ParsedText(f"{head}\n{text}" if head else text, page, section, "table_text", len(src.tables) - 1,
                                head.count("\n") + 1 if head else 0))
    return True


def warn(src: ParsedSource, message: str) -> None:
    src.meta.setdefault("warnings", []).append(message)


def temp_dir(src: ParsedSource, prefix: str) -> Path:
    """Lazily create the parse's image directory; recorded in meta["temp_dirs"] so the pipeline owns cleanup."""
    dirs = src.meta.setdefault("temp_dirs", [])
    if not dirs:
        dirs.append(tempfile.mkdtemp(prefix=prefix))
    return Path(dirs[0])
