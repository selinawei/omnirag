"""SQLite parser: every user table becomes a ParsedTable keeping original rowids."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from omnirag.ingest.contract import ParsedSource, ParsedTable, ParsedText
from omnirag.store.schema import ColumnSpec


def affinity(declared: str) -> str:
    """SQLite's own affinity rules, collapsed onto INTEGER | REAL | TEXT."""
    d = (declared or "").upper()
    if "INT" in d:
        return "INTEGER"
    if any(k in d for k in ("REAL", "FLOA", "DOUB", "NUMERIC", "DECIMAL")):
        return "REAL"
    return "TEXT"


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _blob_text(b: bytes) -> str:
    return f"<blob {len(b)} bytes sha256:{hashlib.sha256(b).hexdigest()}>"


def _jsonable(rows: list[list]) -> tuple[list[list], set[int]]:
    """Replace bytes cells with placeholders; also return the indexes of columns that held any."""
    blob_cols: set[int] = set()
    for row in rows:
        for j, v in enumerate(row):
            if isinstance(v, bytes):
                row[j] = _blob_text(v)
                blob_cols.add(j)
    return rows, blob_cols


def parse_sqlite(path: Path) -> ParsedSource:
    path = Path(path)
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        objs = conn.execute(
            "SELECT type, name FROM sqlite_master WHERE type IN ('table','view') ORDER BY name"
        ).fetchall()
        src = ParsedSource(format="sqlite", title=path.name, meta={"views_skipped": []})
        for kind, name in objs:
            if name.startswith("sqlite_"):
                continue
            if kind == "view":
                src.meta["views_skipped"].append(name)
                continue
            info = conn.execute(f"PRAGMA table_info({_q(name)})").fetchall()
            cols = [ColumnSpec(r[1], affinity(r[2])) for r in info]
            try:
                cur = conn.execute(f"SELECT rowid, * FROM {_q(name)}")
                rows = cur.fetchall()
                rids = [r[0] for r in rows]
                data = [list(r[1:]) for r in rows]
            except sqlite3.OperationalError:  # WITHOUT ROWID table: no rowid, fall back to sequence
                data = [list(r) for r in conn.execute(f"SELECT * FROM {_q(name)}")]
                rids = None
            data, blob_cols = _jsonable(data)
            declared_blob = {j for j, r in enumerate(info) if "BLOB" in (r[2] or "").upper()}
            for j in blob_cols | declared_blob:
                c = cols[j]
                cols[j] = ColumnSpec(c.name, "TEXT", c.unit, "BLOB values replaced by size/sha256 placeholders")
            src.tables.append(ParsedTable(name, f"{path.name}:{name}", cols, data, rids, None))
            src.texts.append(
                ParsedText(
                    f"{path.name} table {name}: columns {', '.join(c.name for c in cols)}; {len(data)} rows",
                    kind="table_text", table_index=len(src.tables) - 1,
                )
            )  # fmt: skip
        return src
    finally:
        conn.close()
