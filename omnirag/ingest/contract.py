"""The single output shape of every parser, built-in or LLM-generated."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omnirag.store.schema import COLUMN_TYPES, ColumnSpec

TEXT_KINDS = ("text", "image_caption", "ocr", "table_text")


@dataclass
class ParsedTable:
    sub: str | None
    origin: str
    columns: list[ColumnSpec]
    rows: list[list]
    rids: list[int] | None = None
    caption: str | None = None


@dataclass
class ParsedText:
    text: str
    page: int | None = None
    section: str | None = None
    kind: str = "text"
    table_index: int | None = None  # links this block to ParsedSource.tables[table_index]
    head_lines: int = 0  # table_text: caption lines above the table's own header (kept in every split piece)


@dataclass
class ParsedImage:
    path: Path
    page: int | None = None
    caption_hint: str | None = None


@dataclass
class ParsedSource:
    format: str
    title: str | None = None
    tables: list[ParsedTable] = field(default_factory=list)
    texts: list[ParsedText] = field(default_factory=list)
    images: list[ParsedImage] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "format": self.format,
            "title": self.title,
            "tables": [
                {
                    "sub": t.sub, "origin": t.origin, "columns": [vars(c) for c in t.columns],
                    "rows": t.rows, "rids": t.rids, "caption": t.caption,
                }
                for t in self.tables
            ],
            "texts": [{k: v for k, v in vars(t).items() if k != "head_lines" or v} for t in self.texts],
            "images": [{**vars(i), "path": str(i.path)} for i in self.images],
            "meta": self.meta,
        }  # fmt: skip

    @classmethod
    def from_json(cls, data: dict) -> ParsedSource:
        """Strict wrapper over `parse_json`: raises ValueError listing the problems."""
        parsed, problems = parse_json(data)
        if parsed is None:
            raise ValueError("; ".join(problems))
        return parsed


_TOP = {"format", "title", "tables", "texts", "images", "meta"}
_TABLE = {"sub", "origin", "columns", "rows", "rids", "caption"}
_COLUMN = {"name", "type", "unit", "desc"}
_TEXT = {"text", "page", "section", "kind", "table_index", "head_lines"}  # head_lines: optional, built-in PDF only
_IMAGE = {"path", "page", "caption_hint"}


def json_schema() -> dict:
    """JSON Schema of `ParsedSource.to_json()`, the shape `parse_json` accepts (shown to the parser writer).

    Its property and required sets mirror the key sets above; `validate()` adds rules a schema cannot state (some
    content, unique column names, every cell fitting its column type, `table_index` in range).
    """
    s_or_null = {"type": ["string", "null"]}
    i_or_null = {"type": ["integer", "null"]}
    column = {
        "type": "object",
        "required": ["name", "type"],
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "minLength": 1, "description": "unique within the table (case-insensitive)"},
            "type": {"enum": list(COLUMN_TYPES)},
            "unit": {**s_or_null, "description": "unit of the values, e.g. 'USD' or 'm'"},
            "desc": {**s_or_null, "description": "what the column holds"},
        },
    }
    table = {
        "type": "object",
        "required": ["origin", "columns", "rows"],
        "additionalProperties": False,
        "properties": {
            "sub": {**s_or_null, "description": "short snake_case table name"},
            "origin": {"type": "string", "description": "where in the file the table comes from, e.g. 'section:1'"},
            "columns": {"type": "array", "minItems": 1, "items": column},
            "rows": {
                "type": "array",
                "description": "one list per record, values in column order; each value fits its column type",
                "items": {"type": "array", "items": {"type": ["string", "number", "null"]}},
            },
            "rids": {
                "type": ["array", "null"], "items": {"type": "integer"},
                "description": "optional unique record ids, one per row; null numbers rows 1..n",
            },
            "caption": s_or_null,
        },
    }  # fmt: skip
    text = {
        "type": "object",
        "required": ["text"],
        "additionalProperties": False,
        "properties": {
            "text": {"type": "string"},
            "page": {**i_or_null, "description": "page or slide number"},
            "section": {**s_or_null, "description": "heading, slide or chapter title the text belongs to"},
            "kind": {"enum": list(TEXT_KINDS), "default": "text"},
            "table_index": {**i_or_null, "description": "for kind 'table_text': index into tables"},
            "head_lines": {"type": "integer", "description": "for kind 'table_text': caption lines above the "
                           "table's own header (default 0)"},
        },
    }
    image = {
        "type": "object",
        "required": ["path"],
        "additionalProperties": False,
        "properties": {"path": {"type": "string"}, "page": i_or_null, "caption_hint": s_or_null},
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "ParsedSource",
        "type": "object",
        "required": ["format"],
        "additionalProperties": False,
        "properties": {
            "format": {"type": "string"},
            "title": s_or_null,
            "tables": {"type": "array", "items": table},
            "texts": {"type": "array", "items": text},
            "images": {"type": "array", "items": image},
            "meta": {"type": "object"},
        },
    }


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _keys(obj: Any, where: str, allowed: set[str], required: set[str], problems: list[str]) -> bool:
    if not isinstance(obj, dict):
        problems.append(f"{where}: expected an object, got {type(obj).__name__}")
        return False
    for k in sorted(required - obj.keys()):
        problems.append(f"{where}: missing key {k!r}")
    for k in sorted(obj.keys() - allowed):
        problems.append(f"{where}: unexpected key {k!r}")
    return not (required - obj.keys())


def _opt(obj: dict, key: str, kind: Callable[[Any], bool], label: str, where: str, problems: list[str]) -> None:
    v = obj.get(key)
    if v is not None and not kind(v):
        problems.append(f"{where}: {key!r} must be {label} or null")


def _list_of(obj: dict, key: str, where: str, problems: list[str]) -> list:
    v = obj.get(key, [])
    if v is None:
        return []
    if not isinstance(v, list):
        problems.append(f"{where}: {key!r} must be a list")
        return []
    return v


def parse_json(obj: Any) -> tuple[ParsedSource | None, list[str]]:
    """Build a ParsedSource from untrusted JSON without ever raising.

    Returns (source, []) when the shape is right, else (None, problems) for missing or extra keys and wrong types.
    """
    problems: list[str] = []
    if not _keys(obj, "source", _TOP, {"format"}, problems):
        return None, problems
    if not isinstance(obj["format"], str):
        problems.append("source: 'format' must be a string")
    _opt(obj, "title", lambda v: isinstance(v, str), "a string", "source", problems)
    if obj.get("meta") is not None and not isinstance(obj["meta"], dict):
        problems.append("source: 'meta' must be an object")
    tables, texts, images = [], [], []
    for i, t in enumerate(_list_of(obj, "tables", "source", problems)):
        where = f"tables[{i}]"
        if not _keys(t, where, _TABLE, {"origin", "columns", "rows"}, problems):
            continue
        if not isinstance(t["origin"], str):
            problems.append(f"{where}: 'origin' must be a string")
        _opt(t, "sub", lambda v: isinstance(v, str), "a string", where, problems)
        _opt(t, "caption", lambda v: isinstance(v, str), "a string", where, problems)
        cols = []
        for j, c in enumerate(_list_of(t, "columns", where, problems)):
            cw = f"{where}.columns[{j}]"
            if not _keys(c, cw, _COLUMN, {"name", "type"}, problems):
                continue
            for k in ("name", "type"):
                if not isinstance(c[k], str):
                    problems.append(f"{cw}: {k!r} must be a string")
            for k in ("unit", "desc"):
                _opt(c, k, lambda v: isinstance(v, str), "a string", cw, problems)
            if all(isinstance(c[k], str) for k in ("name", "type")):
                cols.append(ColumnSpec(c["name"], c["type"], c.get("unit"), c.get("desc")))
        rows = _list_of(t, "rows", where, problems)
        rids = t.get("rids")
        if rids is not None and not (isinstance(rids, list) and all(_is_int(r) for r in rids)):
            problems.append(f"{where}: 'rids' must be a list of integers or null")
            rids = None
        if all(isinstance(r, list) for r in rows):
            tables.append(ParsedTable(t.get("sub"), t["origin"], cols, rows, rids, t.get("caption")))
        else:
            problems.append(f"{where}: every row must be a list")
    for i, x in enumerate(_list_of(obj, "texts", "source", problems)):
        where = f"texts[{i}]"
        if not _keys(x, where, _TEXT, {"text"}, problems):
            continue
        for k in ("page", "table_index", "head_lines"):
            _opt(x, k, _is_int, "an integer", where, problems)
        for k in ("section", "kind"):
            _opt(x, k, lambda v: isinstance(v, str), "a string", where, problems)
        if not isinstance(x["text"], str):
            problems.append(f"{where}: 'text' must be a string")
        else:
            texts.append(
                ParsedText(x["text"], x.get("page"), x.get("section"), x.get("kind") or "text", x.get("table_index"),
                           x.get("head_lines") or 0)
            )
    for i, im in enumerate(_list_of(obj, "images", "source", problems)):
        where = f"images[{i}]"
        if not _keys(im, where, _IMAGE, {"path"}, problems):
            continue
        _opt(im, "page", _is_int, "an integer", where, problems)
        _opt(im, "caption_hint", lambda v: isinstance(v, str), "a string", where, problems)
        if not isinstance(im["path"], str):
            problems.append(f"{where}: 'path' must be a string")
        else:
            images.append(ParsedImage(Path(im["path"]), im.get("page"), im.get("caption_hint")))
    if problems:
        return None, problems
    src = ParsedSource(obj["format"], obj.get("title"), tables, texts, images, dict(obj.get("meta") or {}))
    return src, []


_PY_TYPES = {"INTEGER": (int,), "REAL": (int, float), "TEXT": (str,)}
_INT64 = 2**63


def _cell_problem(v: Any, ctype: str) -> str | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, str | int | float):
        return f"value {v!r} ({type(v).__name__}) is not JSON-serialisable text or number"
    if ctype in _PY_TYPES and not isinstance(v, _PY_TYPES[ctype]):
        return f"value {v!r} does not fit column type {ctype}"
    if isinstance(v, int) and not -_INT64 <= v < _INT64:
        return f"integer {v} exceeds SQLite's 64-bit range"
    if isinstance(v, float) and not math.isfinite(v):
        return f"value {v!r} is not a finite number"
    return None


def validate(parsed: ParsedSource) -> list[str]:
    """Return the problems that make a parse unusable; an empty list means acceptable."""
    problems: list[str] = []
    if not (parsed.tables or parsed.texts or parsed.images):
        problems.append("no content: no tables, texts or images")
    for i, t in enumerate(parsed.tables):
        if not t.columns:
            problems.append(f"table {i}: no columns")
        seen: set[str] = set()
        for c in t.columns:
            if not isinstance(c.name, str) or not c.name.strip():
                problems.append(f"table {i}: empty column name")
            elif c.name.lower() in seen:
                problems.append(f"table {i}: duplicate column name {c.name!r} (case-insensitive)")
            else:
                seen.add(c.name.lower())
            if c.type not in COLUMN_TYPES:
                problems.append(f"table {i}: column {c.name!r} has invalid type {c.type!r}")
        shape_reported = cell_reported = False
        for j, row in enumerate(t.rows):
            if not isinstance(row, list):
                problems.append(f"table {i} row {j}: row is {type(row).__name__}, expected a list")
                break
            if len(row) != len(t.columns):
                if not shape_reported:
                    problems.append(f"table {i} row {j}: {len(row)} values, expected {len(t.columns)}")
                    shape_reported = True
                continue
            for c, v in zip(t.columns, row, strict=True):
                msg = _cell_problem(v, c.type)
                if msg and not cell_reported:
                    problems.append(f"table {i} row {j} column {c.name!r}: {msg}")
                    cell_reported = True
        if t.rids is not None and len(t.rids) != len(t.rows):
            problems.append(f"table {i}: {len(t.rids)} rids for {len(t.rows)} rows")
    for i, x in enumerate(parsed.texts):
        if not isinstance(x.text, str):
            problems.append(f"text {i}: text is not a string")
        if x.kind not in TEXT_KINDS:
            problems.append(f"text {i}: unknown kind {x.kind!r}")
        if x.table_index is not None and not (0 <= x.table_index < len(parsed.tables)):
            problems.append(f"text {i}: table_index {x.table_index} out of range")
    return problems
