"""Rendered text of evidence ids: the one place that turns an evidence id into the text a model, a reader or the
judge sees.

`render_evidence(store, id, limit)` gives the evidence text cut at `limit` characters (`UNRESOLVED` for an id that is
not in the store). With `without_sql=True` (every verifier and the reviser, SYSTEM_DESIGN §6) a `sql:` id shows its
result (columns, rows, row counts) but neither its query nor expression column headers.
"""

from __future__ import annotations

import re

from omnirag.store.store import Store

UNRESOLVED = "(unresolved: this evidence id is not in the store)"
SQL_ROWS = 40  # result rows of a sql: id shown without its SQL
_PLAIN_COLUMN = re.compile(r"[A-Za-z_][A-Za-z0-9_ ]{0,39}")


def _cell(v: object) -> str:
    return "" if v is None else " ".join(str(v).split())


def sql_result_text(data: dict) -> str:
    """A sql: evidence payload as its result only: no query, expression column headers replaced by `column_<n>`."""
    cols = [c if _PLAIN_COLUMN.fullmatch(str(c)) else f"column_{i}" for i, c in enumerate(data.get("columns", []), 1)]
    rows = data.get("rows", []) or []
    lines = ["query result", " | ".join(cols)]
    lines += [" | ".join(_cell(v) for v in r) for r in rows[:SQL_ROWS]]
    total = data.get("row_count", len(rows))
    lines.append(f"rows: {total}" + (f" (showing {min(len(rows), SQL_ROWS)})" if total > SQL_ROWS else ""))
    counts = data.get("lineage_counts") or {}
    if counts:
        lines.append("computed from: " + ", ".join(f"{t} {n} rows" for t, n in counts.items()))
    return "\n".join(lines)


def render_evidence(store: Store, evidence_id: str, limit: int, *, without_sql: bool = False) -> str:
    """The text of one evidence id cut at `limit` characters; `UNRESOLVED` when it is not in the store."""
    try:
        ev = store.resolve(evidence_id)
    except (KeyError, ValueError):
        return UNRESOLVED
    text = sql_result_text(ev.data) if without_sql and ev.kind == "sql" else ev.text
    return text if len(text) <= limit else text[:limit] + " ..."


__all__ = ["SQL_ROWS", "UNRESOLVED", "render_evidence", "sql_result_text"]
