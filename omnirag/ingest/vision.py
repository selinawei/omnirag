"""Image reading through the `vision` role: caption, OCR text and an approximate data table, cached per image."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from omnirag.config import ConfigError
from omnirag.ingest.contract import ParsedTable
from omnirag.ingest.parsers.tabular import _blank, _clean_name, _infer, _split_header
from omnirag.llm.client import LLMClient, parse_arguments, thinking_kwargs
from omnirag.store.schema import ColumnSpec
from omnirag.trace import Tracer

VISION_ROLE = "vision"
APPROX_ORIGIN = "image:approx"
_MIME = {"PNG": "image/png", "JPEG": "image/jpeg"}

# Bump VISION_PROMPT_VERSION with every change of VISION_PROMPT: cached readings of another version are misses, and
# the version is part of the ingestion fingerprint (omnirag/ingest/fingerprint.py). 2: charts keep their colours
# (F_core: chart questions that name a series by its colour were unanswerable from readings without colours).
VISION_PROMPT_VERSION = 2
VISION_PROMPT = """Read this image for a document search index. Reply with JSON only:
- caption: one to four sentences on what the image shows (kind of image, subject, title; for charts the axes,
  legend and units, and the main values or trend). For a chart, state the legend mapping: each series with the colour
  or marker that shows it (e.g. "legend: Exports = green bars, Imports = grey bars"); for a chart with one unlabeled
  series, the colour of its bars or line.
- ocr_text: all legible text in the image, verbatim, in reading order, one line per text line; "" if there is none.
- data_table: if the image is a chart or a table that encodes data values, those values as {"columns": [...],
  "rows": [[...], ...]} with one row per data point, numbers as plain numbers (units go in the column names, not in
  the cells); otherwise null. For a chart, name each series column with its colour or marker in parentheses, e.g.
  "Exports (green)", "Forecast (dashed line)"; a single unlabeled series is named by what it measures with its colour.
Report only values you can actually read; do not guess."""

_CELL = {"anyOf": [{"type": "string"}, {"type": "number"}, {"type": "null"}]}
READING_SCHEMA = {
    "type": "object",
    "properties": {
        "caption": {"type": "string"},
        "ocr_text": {"type": "string"},
        "data_table": {
            "anyOf": [
                {"type": "null"},
                {
                    "type": "object",
                    "properties": {
                        "columns": {"type": "array", "items": {"type": "string"}},
                        "rows": {"type": "array", "items": {"type": "array", "items": _CELL}},
                    },
                    "required": ["columns", "rows"],
                    "additionalProperties": False,
                },
            ]
        },
    },
    "required": ["caption", "ocr_text", "data_table"],
    "additionalProperties": False,
}
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "image_reading", "strict": True, "schema": READING_SCHEMA},
}


@dataclass(frozen=True)
class ImageReading:
    caption: str
    ocr_text: str
    data_table: dict | None  # {"columns": [str], "rows": [[str | int | float | None]]}, rows padded to the columns
    model: str  # vision model id that produced the reading

    def to_json(self) -> dict:
        return {"caption": self.caption, "ocr_text": self.ocr_text, "data_table": self.data_table}


def _cell(v: Any) -> str | int | float | None:
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v):
        return v
    return str(v)


def _table(obj: Any) -> dict | None:
    """Normalise a model-reported table; None unless it has columns and at least one non-blank row."""
    if not isinstance(obj, dict):
        return None
    columns, rows = obj.get("columns"), obj.get("rows")
    if not isinstance(columns, list) or not columns or not isinstance(rows, list):
        return None
    cols = ["" if c is None else str(c).strip() for c in columns]
    out = []
    for row in rows:
        if not isinstance(row, list):
            continue
        cells = [_cell(v) for v in row[: len(cols)]] + [None] * (len(cols) - len(row))
        if any(not _blank(c) for c in cells):
            out.append(cells)
    return {"columns": cols, "rows": out} if out else None


def reading_from_json(obj: Any, model: str) -> ImageReading:
    """Validate a model response or cache entry; ValueError if it has no caption."""
    caption = obj.get("caption") if isinstance(obj, dict) else None
    if not isinstance(caption, str):
        raise ValueError("vision response has no string 'caption'")  # noqa: TRY004 - bad model output, not a bug
    ocr = obj.get("ocr_text")
    ocr = ocr.strip() if isinstance(ocr, str) else ""
    return ImageReading(caption.strip(), ocr, _table(obj.get("data_table")), model)


class VisionCache:
    """Readings keyed by image sha256 + vision model id, in one JSON file; `save()` writes it atomically."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._entries: dict[str, dict] = {}
        self._dirty = False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):  # missing or unreadable: readings are simply redone
            data = {}
        if isinstance(data, dict):
            self._entries = {k: v for k, v in data.items() if isinstance(v, dict)}

    @staticmethod
    def key(sha256: str, model: str) -> str:
        return f"{sha256}:{model}"

    def get(self, sha256: str, model: str) -> dict | None:
        """The cached reading, or None (also for a reading made with another `VISION_PROMPT_VERSION`; entries without a
        version are version 1)."""
        entry = self._entries.get(self.key(sha256, model))
        return entry if entry is not None and entry.get("prompt_version", 1) == VISION_PROMPT_VERSION else None

    def put(self, sha256: str, model: str, reading: ImageReading) -> None:
        self._entries[self.key(sha256, model)] = {**reading.to_json(), "prompt_version": VISION_PROMPT_VERSION}
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".vision_cache_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._entries, f, ensure_ascii=False, sort_keys=True)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        self._dirty = False


def _encode(data: bytes, max_side: int) -> tuple[str, bytes]:
    """(mime, bytes) to send: PNG/JPEG within `max_side` as is, anything else downscaled and/or re-encoded."""
    with Image.open(io.BytesIO(data)) as im:
        fmt = im.format
        if fmt in _MIME and max(im.size) <= max_side:
            return _MIME[fmt], data
        im.thumbnail((max_side, max_side))
        out_fmt = "JPEG" if fmt == "JPEG" else "PNG"
        allowed = ("RGB", "L") if out_fmt == "JPEG" else ("RGB", "RGBA", "L", "LA")
        if im.mode not in allowed:
            im = im.convert("RGB" if out_fmt == "JPEG" else "RGBA")
        buf = io.BytesIO()
        im.save(buf, out_fmt)
        return _MIME[out_fmt], buf.getvalue()


def describe_image(path: Path, llm: LLMClient, tracer: Tracer, *, cache: VisionCache | None = None) -> ImageReading:
    """One structured vision call per image (thinking off); a cached reading for the same bytes and model is reused.

    Raises ConfigError when no endpoint serves the `vision` role, ValueError for a response without a caption or cut
    at `vision.max_tokens` (`finish_reason=length`), LLMError for failed calls and PIL/OS errors for unreadable images.
    """
    path = Path(path)
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    try:
        _, ep = llm.config.endpoint_for(VISION_ROLE)
    except KeyError as exc:
        raise ConfigError(str(exc.args[0])) from None
    span_input = {"path": str(path), "sha256": sha, "model": ep.model}
    with tracer.span("vision", "step", name=path.name, input=span_input) as span:
        reading: ImageReading | None = None
        cached = cache.get(sha, ep.model) if cache is not None else None
        if cached is not None:
            with contextlib.suppress(ValueError):  # a corrupt or outdated entry is a miss and gets overwritten
                reading = reading_from_json(cached, ep.model)
        span.set_meta(cache_hit=reading is not None)
        if reading is None:
            mime, payload = _encode(data, llm.config.ingest.vision_max_side)
            url = f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"
            content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": VISION_PROMPT}]
            result = llm.chat(
                VISION_ROLE, [{"role": "user", "content": content}], response_format=RESPONSE_FORMAT,
                temperature=0.0, max_tokens=llm.config.vision.max_tokens,
                extra_body=thinking_kwargs(llm.config.vision.thinking), component="vision",
            )  # fmt: skip
            if result.finish_reason == "length":  # a cut JSON reading is not a reading: the image counts as failed
                raise ValueError(f"vision reply cut at vision.max_tokens ({llm.config.vision.max_tokens})")
            parsed, err = parse_arguments(result.content or "")
            if parsed is None:
                raise ValueError(f"vision response is not a JSON object: {err}")
            reading = reading_from_json(parsed, ep.model)
            if cache is not None:
                cache.put(sha, ep.model, reading)
        span.set_output(reading.to_json())
    return reading


def approx_table(reading: ImageReading) -> ParsedTable | None:
    """The reading's data table as a typed ParsedTable(origin="image:approx"); every column is marked approximate."""
    t = reading.data_table
    if t is None:
        return None
    marker = f"approximate, read from the image by {reading.model}"
    columns: list[ColumnSpec] = []
    values: list[list] = []
    taken: set[str] = set()
    for j, raw in enumerate(t["columns"]):
        base, unit = _split_header(raw) if raw else ("", None)
        stem = _clean_name(base) or f"col_{j + 1}"
        name, n = stem, 2
        while name in taken:
            name, n = f"{stem}_{n}", n + 1
        taken.add(name)
        ctype, vals, note = _infer([row[j] for row in t["rows"]], unit)
        desc = [marker] + ([f"header: {raw}"] if raw and raw != name else []) + ([note] if note else [])
        columns.append(ColumnSpec(name, ctype, unit, "; ".join(desc)))
        values.append(vals)
    rows = [list(r) for r in zip(*values, strict=True)]
    return ParsedTable(None, APPROX_ORIGIN, columns, rows)
