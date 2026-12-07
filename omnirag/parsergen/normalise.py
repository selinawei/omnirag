"""Normalisation of a generated parser's raw result, applied to every sandbox run before any check and before storage.

`omnirag.parsergen.checks.traced_run` calls `normalise_output` on the result of every run (the parse, the reuse
re-check, the idempotence run and the cut copy of the malformed-input check), so what the checks see is exactly what
is stored, and the cut copy's result is normalised like the full file's. Two shape fixes, nothing else:

1. a table cell holding a list or an object becomes compact JSON text (`json.dumps(value, ensure_ascii=False,
   separators=(",", ":"), default=str)`), one note per column: "column 'x': N structured values stored as JSON text"
   (with the table named when the result has more than one);
2. a table row whose every cell is empty (null, empty or whitespace-only text) is dropped, one note per table; the
   matching `rids` entry goes with it (a table whose `rids` do not match its rows keeps its rows: the contract check
   reports the mismatch). Rows numbered by the store stay consecutive.

The checks that read values against the file (coverage, round trip) must not tokenise the JSON text itself: its
escapes (`\\n`, `\\t`, ...) glue a letter to the next word, and its keys are not values. `normalise_output` therefore
also returns the positions of the cells it serialised, each with `leaf_text` of the original value (its strings and
numbers, one per line). `checks.leaf_view` puts that text in those cells, and only those, for the two checks, and the
malformed-input check compares a cut record's serialised cell with the full one by that text. Text the file itself
holds that merely looks like JSON is never parsed.

Scalar values are never changed and nothing is invented. The notes are not the parser's own `warnings` (records it
skipped or partly read), so the skip-ratio check counts neither the dropped rows nor the notes; they become notes on
the stored file. A result of an unexpected shape is left as it is for the contract check to report.

Changing these rules changes what is stored: bump `PARSERGEN_OUTPUT_VERSION` in `omnirag/ingest/fingerprint.py`.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any


def _empty(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _as_json(v: Any) -> Any:
    try:
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"), default=str)
    except (TypeError, ValueError, RecursionError):  # left as it is: the contract check reports it
        return v


def _leaves(v: Any) -> Iterator[str]:
    if isinstance(v, dict):
        for x in v.values():
            yield from _leaves(x)
    elif isinstance(v, list):
        for x in v:
            yield from _leaves(x)
    elif isinstance(v, bool):
        yield "true" if v else "false"
    elif isinstance(v, str | int | float):
        yield str(v)


def leaf_text(value: Any) -> str:
    """The strings and numbers of a structured value (not its keys), one per line, in order."""
    try:
        return "\n".join(_leaves(value))
    except RecursionError:
        return ""


def _column_name(columns: Any, ci: int) -> str:
    col = columns[ci] if isinstance(columns, list) and ci < len(columns) else None
    name = col.get("name") if isinstance(col, dict) else None
    return repr(name) if isinstance(name, str) and name.strip() else f"#{ci + 1}"


def _table(t: Any, i: int, many: bool, notes: list[str], cells: dict[tuple[int, int, int], str]) -> Any:
    if not isinstance(t, dict) or not isinstance(rows := t.get("rows"), list):
        return t
    if not all(isinstance(r, list) for r in rows):
        return t
    rids = t.get("rids")
    out = t
    keep = [j for j, r in enumerate(rows) if not all(_empty(v) for v in r)]
    if len(keep) < len(rows) and (rids is None or (isinstance(rids, list) and len(rids) == len(rows))):
        out = {**t, "rows": [rows[j] for j in keep]}
        if rids is not None:
            out["rids"] = [rids[j] for j in keep]
        sub = t.get("sub")
        label = f"table {i}" + (f" ({sub!r})" if isinstance(sub, str) and sub.strip() else "")
        notes.append(f"{label}: {len(rows) - len(keep)} empty row(s) dropped (every cell empty)")
        rows = out["rows"]
    counts: dict[int, int] = {}
    new_rows = []
    for ri, r in enumerate(rows):
        if any(isinstance(v, list | dict) for v in r):
            r = list(r)
            for ci, v in enumerate(r):
                if isinstance(v, list | dict) and isinstance(text := _as_json(v), str):
                    counts[ci] = counts.get(ci, 0) + 1
                    cells[(i, ri, ci)] = leaf_text(v)
                    r[ci] = text
        new_rows.append(r)
    if counts:
        out = {**out, "rows": new_rows}
        for ci in sorted(counts):
            where = f"table {i} " if many else ""
            notes.append(f"{where}column {_column_name(t.get('columns'), ci)}: {counts[ci]} structured values stored "
                         "as JSON text")  # fmt: skip
    return out


Cells = dict[tuple[int, int, int], str]  # (table, row, column) of the normalised result -> `leaf_text` of the value


def normalise_output(output: Any) -> tuple[Any, list[str], Cells]:
    """(the result with structured cells as JSON text and all-empty rows dropped, notes on what changed, the cells
    serialised as JSON text with the leaf text of their original values).

    The input is not modified; it is returned as it is when nothing changes or its shape is unexpected."""
    if not isinstance(output, dict) or not isinstance(tables := output.get("tables"), list):
        return output, [], {}
    notes: list[str] = []
    cells: Cells = {}
    many = len(tables) > 1
    new = [_table(t, i, many, notes, cells) for i, t in enumerate(tables)]
    if not notes:
        return output, [], {}
    return {**output, "tables": new}, notes, cells


__all__ = ["Cells", "leaf_text", "normalise_output"]
