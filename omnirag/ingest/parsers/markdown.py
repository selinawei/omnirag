"""Markdown parser: heading-path sections, pipe tables, code blocks kept as text."""

from __future__ import annotations

from pathlib import Path

from markdown_it import MarkdownIt

from omnirag.ingest.contract import ParsedSource, ParsedText
from omnirag.ingest.parsers._tables import add_table


def _path(stack: list[tuple[int, str]]) -> str | None:
    return " > ".join(t for _, t in stack) or None


def parse_markdown(path: Path) -> ParsedSource:
    path = Path(path)
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    tokens = MarkdownIt("commonmark").enable("table").parse(raw)
    src = ParsedSource(format="md", title=path.name)
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    n_tables = 0

    def flush() -> None:
        text = "\n".join(buf).strip()
        buf.clear()
        if text:
            src.texts.append(ParsedText(text, None, _path(stack)))

    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.type == "heading_open":
            flush()
            level = int(t.tag[1:])
            title = tokens[i + 1].content.strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            if src.title == path.name and level == 1:
                src.title = title
            i += 3
            continue
        if t.type == "table_open":
            flush()
            grid: list[list] = []
            while tokens[i].type != "table_close":
                if tokens[i].type == "tr_open":
                    grid.append([])
                elif tokens[i].type in ("th_open", "td_open"):
                    grid[-1].append(tokens[i + 1].content)
                i += 1
            if add_table(src, grid, f"md:t{n_tables}", None, _path(stack)):
                n_tables += 1
            i += 1
            continue
        if t.type in ("fence", "code_block"):
            buf.append(t.content.rstrip("\n"))
        elif t.type == "inline":
            buf.append(t.content)
        i += 1
    flush()
    return src
