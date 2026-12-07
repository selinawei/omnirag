"""Page/section-bounded word-window chunker (the Fireworks `_chunk_pages` pattern, format-generic)."""

from __future__ import annotations

import re

from omnirag.ingest.contract import ParsedText
from omnirag.store.schema import ChunkSpec

MIN_BLOCK_WORDS = 20

_TOKEN = re.compile(r"\S+\s*")  # a word plus its trailing whitespace, so newlines/indentation survive

TableLinks = dict[int, tuple[str, list[int] | None]]


def _windows(text: str, words: int, overlap: int) -> list[str]:
    toks = _TOKEN.findall(text)
    if len(toks) <= words:
        return [text.strip()]
    step = max(1, words - max(0, min(overlap, words - 1)))
    out, start = [], 0
    while True:
        out.append("".join(toks[start : start + words]).strip())
        if start + words >= len(toks):
            return out
        start += step


def _split_table(
    text: str, words: int, rids: list[int] | None, head_lines: int = 0
) -> list[tuple[str, list[int] | None]]:
    """Split a table text longer than `words` at line (row) boundaries into pieces of at most `words` words.

    With rids and at least as many lines as rids, the last `len(rids)` lines are the data rows (one rid each) and the
    lines above them are the header (none for a header-less grid); each piece repeats the header (cut to half the
    limit when longer) and gets exactly the rids of its own rows. Otherwise (fewer lines than rids: blank rows were
    dropped; or no rids) the first line is the header and, with rids, every piece keeps all of them, a safe superset,
    never the rid of a row it does not hold. A line that does not fit a piece is split at word boundaries; a text
    without data lines falls back to word windows, each keeping all rids. `head_lines` caption lines (a PDF table's
    title lines above its own header) belong to the header in both cases."""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    exact = bool(rids) and len(lines) >= len(rids)
    n_head = len(lines) - len(rids) if exact else min(len(lines), 1 + head_lines)
    head_toks = _TOKEN.findall("\n".join(lines[:n_head]))
    if len(head_toks) > words // 2:
        head_toks = head_toks[: max(1, words // 2)]
    head = "".join(head_toks).strip()
    budget = max(1, words - len(head_toks))
    data = lines[n_head:]

    def rid_of(i: int) -> int | None:
        return rids[i] if exact else None

    all_rids = list(rids) if rids else None
    if not data:
        return [(w, all_rids) for w in _windows(text, words, 0)]
    pieces: list[tuple[list[str], list[int]]] = []
    cur: list[str] = []
    cur_rids: list[int] = []
    used = 0

    def close() -> None:
        nonlocal cur, cur_rids, used
        if cur:
            pieces.append((cur, cur_rids))
        cur, cur_rids, used = [], [], 0

    for i, ln in enumerate(data):
        rid = rid_of(i)
        toks = _TOKEN.findall(ln)
        parts = (
            ["".join(toks[j : j + budget]).strip() for j in range(0, len(toks), budget)] if len(toks) > budget else [ln]
        )
        for part in parts:
            n = len(_TOKEN.findall(part))
            if used + n > budget:
                close()
            cur.append(part)
            used += n
            if rid is not None and rid not in cur_rids:
                cur_rids.append(rid)
    close()
    out = []
    for body, r in pieces:
        out.append(("\n".join([head, *body]) if head else "\n".join(body), (r if exact else all_rids)))
    return out


def chunk(
    texts: list[ParsedText], words: int = 300, overlap: int = 60, table_links: TableLinks | None = None
) -> list[ChunkSpec]:
    """Split texts into chunks that never cross a page or section boundary.

    `table_links` maps `ParsedText.table_index` to (table_name, rids) once the store has assigned names. A table text
    of at most `words` words is emitted whole; a longer one is split at row boundaries (`_split_table`: pieces of at
    most `words` words, each with the header line(s) and only its own rids). Blocks under MIN_BLOCK_WORDS merge into the next block of the same page/section/kind.
    """
    if words <= 0:
        raise ValueError(f"words must be positive, got {words}")
    links = table_links or {}
    out: list[ChunkSpec] = []
    pending: ParsedText | None = None

    def emit(t: ParsedText, text: str) -> None:
        out.append(ChunkSpec(text, t.page, t.section, t.kind))

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            for w in _windows(pending.text, words, overlap):
                emit(pending, w)
            pending = None

    for t in texts:
        if not t.text.strip():
            continue
        if t.kind == "table_text":
            flush()
            name, rids = links.get(t.table_index, (None, None)) if t.table_index is not None else (None, None)
            if len(_TOKEN.findall(t.text)) <= words:
                out.append(ChunkSpec(t.text.strip(), t.page, t.section, t.kind, name, rids))
            else:
                for piece, piece_rids in _split_table(t.text, words, rids, t.head_lines):
                    out.append(ChunkSpec(piece, t.page, t.section, t.kind, name, piece_rids))
            continue
        same = pending is not None and (pending.page, pending.section, pending.kind) == (t.page, t.section, t.kind)
        if pending is not None and same and len(pending.text.split()) < MIN_BLOCK_WORDS:
            pending = ParsedText(pending.text.strip() + "\n" + t.text.strip(), t.page, t.section, t.kind)
            continue
        flush()
        pending = ParsedText(t.text.strip(), t.page, t.section, t.kind)
    flush()
    return out
