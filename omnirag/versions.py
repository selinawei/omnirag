"""Version comparison: a deterministic diff between two stored versions of one file (no model call).

Version scheme (omnirag/store/store.py): when a file changes and `components.versions` is on, the stored source
becomes an earlier version (`current = 0`, `superseded_at`, `successor`) with its source id, tables, chunks, card and
evidence ids unchanged, so answers that cited it stay resolvable. The new content is stored as the next version of
the same relpath: version 1 keeps `source_id_for(relpath)` (so existing indexes and evaluations are unaffected),
version n >= 2 gets `<version-1 id>_v<n>` and its tables `<version-1 table name>_v<n>` (`_2`, `_3` on a collision).
A removed file's current version is archived the same way, without a successor.

Text: the chunks of each version are joined back into their text blocks (the overlap of consecutive windows of one
block is removed), split into paragraphs (lines), and the normalised paragraph sequences are aligned with difflib's
SequenceMatcher; inside a replaced run, a deleted and an inserted paragraph whose similarity is at least
`versions.rewrite_min_ratio` become one `modified` change, the rest stay `removed` / `added`. Every change carries the
chunk ids that hold its text on each side.

Tables: the tables of the two versions are paired by origin (or, one table each, with each other); rows are aligned
by a key column (same name in both, unique and non-null in both, preferably named like an id), else by a hash of the
full row (then only `added` / `removed`). Each change carries the `row:` ids of both sides and the changed columns.

Diffs of consecutive versions are computed at ingestion and stored (`version_diffs`); other pairs on demand.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from omnirag.config import Config
from omnirag.store import evidence as ev
from omnirag.store.schema import Chunk, SourceInfo, TableInfo
from omnirag.store.store import Store, quote_ident

KINDS = ("added", "removed", "modified")
MAX_STORED_CHANGES = 2000  # changes kept per stored diff; the summary counts all of them
MAX_PAIR_COMPARISONS = 40_000  # paragraph pairs compared inside one replaced run (larger runs: removed + added)
_TOKEN = re.compile(r"\S+\s*")  # the chunker's word token (omnirag/ingest/chunker.py)
_KEY_NAME = re.compile(r"(^|_)(id|key|code|no|number)$", re.IGNORECASE)


# --- text ------------------------------------------------------------------------------------------------------
def _norm(text: str) -> str:
    return " ".join(text.split())


def _chunking(store: Store, config: Config | None) -> tuple[int, int]:
    """(chunk_words, overlap_words) the index was built with (store meta), else the configuration's."""
    raw = store.get_meta("ingest_settings")
    try:
        c = json.loads(raw)["chunking"] if raw else None
        return int(c["chunk_words"]), int(c["overlap_words"])
    except (KeyError, TypeError, ValueError):
        pass
    if config is not None:
        return int(config.retrieval["chunk_words"]), int(config.retrieval["overlap_words"])
    return 300, 60


def _text_chunks(store: Store, source_id: str) -> list[Chunk]:
    """The chunks compared as text: everything but table descriptions whose table is diffed row by row."""
    return [c for c in store.iter_chunks(source_id) if not (c.kind == "table_text" and c.linked_table)]


def paragraphs(chunks: list[Chunk], words: int, overlap: int) -> list[tuple[str, list[str]]]:
    """(paragraph text, chunk ids holding it) in document order.

    Consecutive windows of one block (same page, section and kind; the earlier one a full window of `words` tokens
    whose last `overlap` tokens open the next) are joined back first, so a paragraph cut by a window edge is one
    paragraph and the overlap is not counted twice."""
    blocks: list[list[tuple[str, list[str]]]] = []  # per block: (token, chunk ids)
    prev: Chunk | None = None
    k = max(0, min(overlap, words - 1))
    for c in chunks:
        toks = _TOKEN.findall(c.text)
        if not toks:
            continue
        merge = False
        if (
            prev is not None
            and blocks
            and k > 0
            and (prev.page, prev.section, prev.kind) == (c.page, c.section, c.kind)
        ):
            ptoks = _TOKEN.findall(prev.text)
            merge = (
                len(ptoks) == words
                and len(toks) >= k
                and [t.strip() for t in ptoks[-k:]] == [t.strip() for t in toks[:k]]
            )
        if merge:
            block = blocks[-1]
            for i in range(k):  # the overlap: the new window's token strings carry the right trailing whitespace
                tok, ids = block[len(block) - k + i]
                block[len(block) - k + i] = (toks[i], ids + [c.chunk_id])
            block.extend((t, [c.chunk_id]) for t in toks[k:])
        else:
            blocks.append([(t, [c.chunk_id]) for t in toks])
        prev = c
    out: list[tuple[str, list[str]]] = []
    for block in blocks:
        line: list[str] = []
        ids: list[str] = []
        for i, (tok, tids) in enumerate(block):
            line.append(tok)
            ids.extend(t for t in tids if t not in ids)
            if "\n" in tok or i == len(block) - 1:
                text = "".join(line).strip()
                if text:
                    out.append((text, ids))
                line, ids = [], []
    return out


def _ratio(a: str, b: str, floor: float = 0.0) -> float:
    """difflib similarity of two paragraphs; 0.0 without the full computation when the cheap upper bounds
    (`real_quick_ratio`, then `quick_ratio`) are already below `floor`."""
    m = SequenceMatcher(None, a, b, autojunk=False)
    if m.real_quick_ratio() < floor or m.quick_ratio() < floor or m.quick_ratio() == 0:
        return 0.0
    return m.ratio()


def _run(kind: str, old: list, new: list) -> dict:
    """One change over consecutive paragraphs (text joined by newlines, chunk ids in order)."""

    def ids(items: list) -> list[str]:
        out: list[str] = []
        for _, cids in items:
            out.extend(c for c in cids if c not in out)
        return out

    return {"kind": kind, "unit": "text", "old_ids": ids(old), "new_ids": ids(new),
            "old_text": "\n".join(t for t, _ in old), "new_text": "\n".join(t for t, _ in new)}  # fmt: skip


def diff_paragraphs(old: list[tuple[str, list[str]]], new: list[tuple[str, list[str]]], min_ratio: float) -> list[dict]:
    """Changes between two paragraph sequences (`paragraphs`), in document order."""
    a, b = [_norm(t) for t, _ in old], [_norm(t) for t, _ in new]
    changes: list[dict] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag == "delete":
            changes.append(_run("removed", old[i1:i2], []))
            continue
        if tag == "insert":
            changes.append(_run("added", [], new[j1:j2]))
            continue
        pairs: list[tuple[int, int]] = []  # monotonic best matches: (old index, new index)
        if (i2 - i1) * (j2 - j1) <= MAX_PAIR_COMPARISONS:
            j = j1
            for i in range(i1, i2):
                best, best_r = None, min_ratio
                for jj in range(j, j2):
                    r = _ratio(a[i], b[jj], best_r)  # pairs that cannot reach best_r are not computed
                    if r >= best_r and (best is None or r > best_r):
                        best, best_r = jj, r
                if best is not None:
                    pairs.append((i, best))
                    j = best + 1
        i, j = i1, j1
        for pi, pj in [*pairs, (i2, j2)]:
            if i < pi:
                changes.append(_run("removed", old[i:pi], []))
            if j < pj:
                changes.append(_run("added", [], new[j:pj]))
            if (pi, pj) != (i2, j2):
                changes.append(_run("modified", [old[pi]], [new[pj]]))
            i, j = pi + 1, pj + 1
    return changes


# --- tables ----------------------------------------------------------------------------------------------------
def _rows(conn: sqlite3.Connection, table: str) -> list[dict]:
    return [dict(r) for r in conn.execute(f"SELECT * FROM {quote_ident(table)} ORDER BY _rid")]


def key_column(old: TableInfo, new: TableInfo, old_rows: list[dict], new_rows: list[dict]) -> str | None:
    """A column with the same name in both versions whose values are unique and non-null in both (id-like names
    first, then column order; REAL columns are never keys)."""
    old_cols = {c.name: c for c in old.columns}
    cands = [c for c in new.columns if c.name in old_cols and c.type != "REAL" and old_cols[c.name].type != "REAL"]
    cands.sort(key=lambda c: 0 if _KEY_NAME.search(c.name) else 1)  # stable: column order within each group
    for c in cands:
        ok = True
        for rows in (old_rows, new_rows):
            vals = [r[c.name] for r in rows]
            if not vals or any(v is None for v in vals) or len(set(vals)) != len(vals):
                ok = False
                break
        if ok:
            return c.name
    return None


def _row_text(row: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in row.items() if k != "_rid")


def _row_change(kind: str, old_t: str | None, new_t: str | None, old_r: dict | None, new_r: dict | None,
                key: str | None, columns: list[str] | None = None) -> dict:  # fmt: skip
    ch = {
        "kind": kind, "unit": "row", "table_old": old_t, "table_new": new_t, "key": key,
        "old_ids": [ev.row_id(old_t, old_r["_rid"])] if old_r and old_t else [],
        "new_ids": [ev.row_id(new_t, new_r["_rid"])] if new_r and new_t else [],
        "old_text": _row_text(old_r) if old_r else "", "new_text": _row_text(new_r) if new_r else "",
    }  # fmt: skip
    if key is not None:
        ch["key_value"] = (new_r or old_r or {}).get(key)
    if columns is not None:
        ch["columns"] = columns
    return ch


def diff_table(conn: sqlite3.Connection, old: TableInfo | None, new: TableInfo | None) -> tuple[list[dict], dict]:
    """Row changes between two versions of one table (either may be None: the table was added or removed) and a
    summary `{table_old, table_new, key, columns_added, columns_removed}`."""
    old_rows = _rows(conn, old.table_name) if old else []
    new_rows = _rows(conn, new.table_name) if new else []
    ot, nt = (old.table_name if old else None), (new.table_name if new else None)
    info: dict[str, Any] = {"table_old": ot, "table_new": nt, "key": None, "columns_added": [], "columns_removed": []}
    if old is None or new is None:
        kind = "added" if old is None else "removed"
        rows = new_rows if old is None else old_rows
        return [_row_change(kind, ot, nt, None if old is None else r, r if old is None else None, None)
                for r in rows], info  # fmt: skip
    old_names, new_names = [c.name for c in old.columns], [c.name for c in new.columns]
    common = [n for n in new_names if n in old_names]
    info["columns_added"] = [n for n in new_names if n not in old_names]
    info["columns_removed"] = [n for n in old_names if n not in new_names]
    key = key_column(old, new, old_rows, new_rows)
    info["key"] = key
    changes: list[dict] = []
    if key is not None:
        olds = {r[key]: r for r in old_rows}
        news = {r[key]: r for r in new_rows}
        for r in old_rows:
            if r[key] not in news:
                changes.append(_row_change("removed", ot, nt, r, None, key))
        for r in new_rows:
            o = olds.get(r[key])
            if o is None:
                changes.append(_row_change("added", ot, nt, None, r, key))
                continue
            cols = [c for c in common if o[c] != r[c]]
            if cols:
                changes.append(_row_change("modified", ot, nt, o, r, key, cols))
        return changes, info

    def h(r: dict) -> str:
        return json.dumps([r[c] for c in sorted(common)], default=str)

    remaining = Counter(h(r) for r in new_rows)
    for r in old_rows:
        if remaining[h(r)] > 0:
            remaining[h(r)] -= 1
        else:
            changes.append(_row_change("removed", ot, nt, r, None, None))
    remaining = Counter(h(r) for r in old_rows)
    for r in new_rows:
        if remaining[h(r)] > 0:
            remaining[h(r)] -= 1
        else:
            changes.append(_row_change("added", ot, nt, None, r, None))
    return changes, info


def _pair_tables(old: list[TableInfo], new: list[TableInfo]) -> list[tuple[TableInfo | None, TableInfo | None]]:
    if len(old) == 1 and len(new) == 1:
        return [(old[0], new[0])]
    by_origin = {t.origin: t for t in old}
    pairs: list[tuple[TableInfo | None, TableInfo | None]] = []
    used: set[str] = set()
    for t in new:
        o = by_origin.get(t.origin)
        if o is not None and o.table_name not in used:
            used.add(o.table_name)
            pairs.append((o, t))
        else:
            pairs.append((None, t))
    pairs += [(o, None) for o in old if o.table_name not in used]
    return pairs


# --- whole sources ---------------------------------------------------------------------------------------------
def _counts(changes: list[dict], unit: str) -> dict[str, int]:
    c = Counter(ch["kind"] for ch in changes if ch["unit"] == unit)
    return {k: c[k] for k in KINDS}


def diff_sources(store: Store, old_id: str, new_id: str, config: Config | None = None) -> dict:
    """The diff of two versions of one file (see the module docstring); not stored."""
    old, new = store.get_source(old_id), store.get_source(new_id)
    min_ratio = config.versions.rewrite_min_ratio if config is not None else 0.5
    words, overlap = _chunking(store, config)
    changes = diff_paragraphs(paragraphs(_text_chunks(store, old_id), words, overlap),
                              paragraphs(_text_chunks(store, new_id), words, overlap), min_ratio)  # fmt: skip
    tables: list[dict] = []
    pairs = _pair_tables(store.list_tables(old_id), store.list_tables(new_id))
    if pairs:
        conn = sqlite3.connect(Path(store.records_path).resolve().as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            for o, n in pairs:
                rows, info = diff_table(conn, o, n)
                changes += rows
                tables.append({**info, **_counts(rows, "row")})
        finally:
            conn.close()
    summary = {"text": _counts(changes, "text"), "rows": _counts(changes, "row"), "tables": tables,
               "changes": len(changes), "stored": min(len(changes), MAX_STORED_CHANGES)}  # fmt: skip
    return {"from_source": old.source_id, "to_source": new.source_id, "relpath": new.relpath,
            "from_version": old.version, "to_version": new.version, "summary": summary,
            "changes": changes[:MAX_STORED_CHANGES]}  # fmt: skip


def record_diff(store: Store, old_id: str, new_id: str, config: Config | None = None) -> dict:
    """Compute and store the diff of two versions (at ingestion, for consecutive versions)."""
    diff = diff_sources(store, old_id, new_id, config)
    store.set_version_diff(diff)
    return diff


def get_diff(store: Store, old_id: str, new_id: str, config: Config | None = None) -> dict:
    """The stored diff of the pair, else computed now."""
    return store.get_version_diff(old_id, new_id) or diff_sources(store, old_id, new_id, config)


# --- rendering -------------------------------------------------------------------------------------------------
def summary_line(summary: dict) -> str:
    """`text: 1 added, 0 removed, 2 modified; rows: ...` (parts with changes only; "no changes" otherwise)."""
    parts = []
    for unit, label in (("text", "paragraphs"), ("rows", "rows")):
        c = summary.get(unit) or {}
        if any(c.get(k) for k in KINDS):
            parts.append(f"{label}: " + ", ".join(f"{c.get(k, 0)} {k}" for k in KINDS))
    return "; ".join(parts) or "no changes"


def _cut(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def change_lines(ch: dict, chars: int, ids: bool = True) -> list[str]:
    """One change as lines: head (kind, ids, table/key, changed columns), then old/new text."""
    where = ""
    if ch["unit"] == "row":
        table = ch.get("table_new") or ch.get("table_old")
        where = f" row of {table}" + (f" ({ch['key']}={ch.get('key_value')})" if ch.get("key") else "")
    head = f"{ch['kind']}{where}"
    if ids:
        old = " ".join(f"[{i}]" for i in ch["old_ids"])
        new = " ".join(f"[{i}]" for i in ch["new_ids"])
        head += " " + (f"{old} -> {new}" if old and new else old or new)
    if ch.get("columns"):
        head += "; changed: " + ", ".join(ch["columns"])
    lines = [head.rstrip()]
    if ch["old_text"]:
        lines.append(f"  old: {_cut(ch['old_text'], chars)}")
    if ch["new_text"]:
        lines.append(f"  new: {_cut(ch['new_text'], chars)}")
    return lines


def prompt_text(diff: dict, max_chars: int, chars: int = 600) -> str:
    """The changes as plain text for the card model (no evidence ids), cut at `max_chars`."""
    head = f"Changes from version {diff['from_version']} to version {diff['to_version']}: "
    lines = [head + summary_line(diff["summary"])]
    for t in diff["summary"].get("tables") or []:
        bits = [f"table {t['table_old'] or '(new)'} -> {t['table_new'] or '(removed)'}"]
        if t.get("columns_added"):
            bits.append("columns added: " + ", ".join(t["columns_added"]))
        if t.get("columns_removed"):
            bits.append("columns removed: " + ", ".join(t["columns_removed"]))
        lines.append("; ".join(bits))
    out = "\n".join(lines)
    for n, ch in enumerate(diff["changes"]):
        block = "\n".join(change_lines(ch, chars, ids=False))
        if len(out) + 1 + len(block) > max_chars:
            return out + f"\n... ({diff['summary']['changes'] - n} more changes not shown)"
        out += "\n" + block
    if diff["summary"]["changes"] > len(diff["changes"]):
        out += f"\n... ({diff['summary']['changes'] - len(diff['changes'])} more changes not shown)"
    return out[:max_chars]


def version_label(src: SourceInfo) -> str:
    """`v1 (superseded 2026-11-28)`, `v2 (current)` or `v2 (removed 2026-11-28)` for the last version of a removed
    file."""
    if src.current:
        return f"v{src.version} (current)"
    day = (src.superseded_at or "")[:10]
    what = "superseded" if src.successor else "removed"
    return f"v{src.version} ({what} {day})" if day else f"v{src.version} ({what})"


def earlier_versions(store: Store) -> dict[str, list[SourceInfo]]:
    """relpath -> its archived versions, oldest first (empty without archived versions)."""
    out: dict[str, list[SourceInfo]] = {}
    if not store.has_archived():
        return out
    for s in sorted((s for s in store.list_sources() if not s.current), key=lambda s: (s.relpath, s.version)):
        out.setdefault(s.relpath, []).append(s)
    return out


def archived_table_notes(store: Store, sql: str) -> list[str]:
    """One note per table of an earlier version that `sql` names (word-bounded, case-insensitive): which version it
    is and the current version's table of the same origin. [] without earlier versions."""
    if not store.has_archived():
        return []
    archived = {s.source_id: s for s in store.list_sources() if not s.current}
    notes = []
    for t in store.list_tables():
        src = archived.get(t.source_id)
        if src is None or not re.search(rf"(?<![\w]){re.escape(t.table_name)}(?![\w])", sql, re.IGNORECASE):
            continue
        cur = next((s for s in store.versions_of(src.relpath) if s.current), None)
        if cur is None:
            now = "the file was removed (no current version)"
        else:
            tables = store.list_tables(cur.source_id)
            same = [c.table_name for c in tables if c.origin == t.origin] or [c.table_name for c in tables]
            now = (f"the current table is `{same[0]}` (v{cur.version})" if same
                   else f"the current version v{cur.version} has no table")  # fmt: skip
        notes.append(f"note: `{t.table_name}` is {version_label(src)} of {src.relpath}; {now}")
    return notes


def versions_active(config: Config, store: Store) -> bool:
    """compare_versions and `search(include_versions=...)` are offered: the component is on and the index holds an
    earlier version of some file (otherwise prompts and tools are exactly the core ones)."""
    return bool(config.components.get("versions", False)) and store.has_archived()


__all__ = [
    "KINDS",
    "MAX_STORED_CHANGES",
    "archived_table_notes",
    "change_lines",
    "diff_paragraphs",
    "diff_sources",
    "diff_table",
    "earlier_versions",
    "get_diff",
    "key_column",
    "paragraphs",
    "prompt_text",
    "record_diff",
    "summary_line",
    "version_label",
    "versions_active",
]  # fmt: skip
