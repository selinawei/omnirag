"""Extraction accuracy of a parser's output against the reference parser's output (controller ruling S3).

Both sides are `ParsedSource` objects (the ingestion contract), so a generated parser can be scored field by field
whatever table layout it chose. Values are compared after normalisation, as multisets:

- cells: numbers by value (`"1,234.50"` = `1234.5` = `1234.50`, 6 decimals kept), dates by day, other text case-
  and whitespace-folded; nulls and empty strings are not cells. Date-times (ISO 8601, `YYYY-MM-DD HH:MM:SS +ZZZZ`,
  RFC 2822 and `YYYYMMDDTHHMMSS[Z]` forms) match in two passes: first by wall time as written (offset dropped, so
  `2026-03-02 09:30:00 +0100` = `2026-03-02T09:30:00` = `20260302T093000`), then the remaining ones by instant (an
  offset converts to UTC, a naive value is taken as UTC), so a parser that converted times to UTC also matches.
- text tokens: words of two or more letters (case-folded) and numbers (by value) of the reference's text blocks
  (`table_text` blocks excluded, they describe tables). A candidate token counts wherever the candidate put it (text,
  section, title or table cell), so moving content between text and tables is not penalised in the text score.

Metrics (None when the reference has nothing of that kind):

- `cell_recall` / `cell_precision` / `cell_f1`: multiset overlap of normalised cell values;
- `row_recall`: share of reference rows whose values all occur together in one candidate row (the record was kept
  intact); `row_match`: mean over reference rows of the best share of their values found in one candidate row;
- `text_token_recall`: share of the reference text tokens found in the candidate; `text_token_precision`: share of the
  candidate's own text-block tokens found anywhere in the reference;
- `score`: mean of the available `cell_f1`, `row_recall` and `text_token_recall`.

Identical sources score 1.0 on every metric. Known limits: values the reference derives (e.g. 1-based track indices)
must be derived the same way to match; a unit conversion (km vs m) counts as a different value.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from typing import Any

from omnirag.ingest.contract import ParsedSource

_NUMBER = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$|^[+-]?\.\d+$")
_ISO = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:[.,](\d+))?)?\s?(Z|[+-]\d{2}:?\d{2})?)?$"
)
_COMPACT = re.compile(r"^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})(Z)?$")
_RFC2822 = re.compile(r"^(?:[A-Za-z]{3},\s*)?\d{1,2}\s+[A-Za-z]{3}\s+\d{4}\s+\d{1,2}:\d{2}")
_WORD = re.compile(r"[^\W\d_]{2,}")
_DIGITS = re.compile(r"\d+(?:\.\d+)?")
_ROW_CANDIDATE_VALUES = 2  # candidate rows considered per reference row: those sharing one of its 2 rarest values


def _number(v: Any) -> str | None:
    try:
        d = Decimal(str(v).replace(",", ""))
    except InvalidOperation:
        return None
    if not d.is_finite():
        return None
    d = d.quantize(Decimal("0.000001")) if abs(d) < Decimal(10) ** 20 else d
    return "n:" + ("0" if d == 0 else format(d.normalize(), "f"))


def _tz(text: str | None) -> timezone | None:
    if not text:
        return None
    if text == "Z":
        return UTC
    sign = -1 if text[0] == "-" else 1
    digits = text[1:].replace(":", "")
    return timezone(sign * timedelta(hours=int(digits[:2]), minutes=int(digits[2:])))


Keys = tuple[str, str]  # (wall-time key, instant key); the same string twice for anything but a date-time


def _stamp(dt: datetime) -> Keys:
    wall = "t:" + dt.strftime("%Y-%m-%dT%H:%M:%S")
    return wall, ("t:" + dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S") if dt.tzinfo is not None else wall)


def _datetime(s: str) -> Keys | None:
    try:
        if m := _ISO.match(s):
            y, mo, d, h, mi, sec, _frac, tz = m.groups()
            if h is None:
                day = "d:" + datetime(int(y), int(mo), int(d)).date().isoformat()
                return day, day
            return _stamp(datetime(int(y), int(mo), int(d), int(h), int(mi), int(sec or 0), tzinfo=_tz(tz)))
        if m := _COMPACT.match(s):
            y, mo, d, h, mi, sec, z = m.groups()
            return _stamp(datetime(int(y), int(mo), int(d), int(h), int(mi), int(sec), tzinfo=UTC if z else None))
        if _RFC2822.match(s):
            return _stamp(parsedate_to_datetime(s))
    except (TypeError, ValueError, IndexError):
        return None
    return None


def value_keys(v: Any) -> Keys | None:
    """Both match keys of one cell value (see the module doc); None for null and empty values."""
    if v is None:
        return None
    if isinstance(v, bool):
        key = f"s:{str(v).lower()}"
    elif isinstance(v, int | float):
        key = _number(v)
    else:
        s = " ".join(str(v).split())
        if not s:
            return None
        if _NUMBER.match(s):
            key = _number(s)
        elif (s[:1].isdigit() or s[:3].isalpha()) and (stamps := _datetime(s)) is not None:
            return stamps
        else:
            key = "s:" + s.casefold()
    return None if key is None else (key, key)


def normalize_value(v: Any) -> str | None:
    """Canonical (wall-time) form of one cell value; None for null and empty values."""
    keys = value_keys(v)
    return None if keys is None else keys[0]


def text_tokens(text: str) -> Counter:
    words = Counter(w.casefold() for w in _WORD.findall(text))
    nums = Counter(n for x in _DIGITS.findall(text) if (n := _number(x)) is not None)
    return words + nums


def _cells(src: ParsedSource) -> list[Keys]:
    return [k for t in src.tables for row in t.rows for v in row if (k := value_keys(v)) is not None]


def _cell_matches(ref: list[Keys], cand: list[Keys]) -> int:
    """Multiset matches: by wall-time key first, then the leftovers by instant key."""
    first = Counter(k[0] for k in ref) & Counter(k[0] for k in cand)

    def leftovers(keys: list[Keys]) -> Counter:
        budget, out = first.copy(), Counter()
        for wall, instant in keys:
            if budget[wall] > 0:
                budget[wall] -= 1
            else:
                out[instant] += 1
        return out

    return sum(first.values()) + _overlap(leftovers(ref), leftovers(cand))


def _rows(src: ParsedSource) -> list[list[Keys]]:
    out = []
    for t in src.tables:
        for row in t.rows:
            values = [k for v in row if (k := value_keys(v)) is not None]
            if values:
                out.append(values)
    return out


def _all_tokens(src: ParsedSource) -> Counter:
    """Every token the source carries anywhere: title, text blocks, sections, captions, column names and cells."""
    parts = [src.title or ""]
    for t in src.texts:
        parts += [t.text, t.section or ""]
    for tbl in src.tables:
        parts += [tbl.caption or "", tbl.sub or "", *(c.name for c in tbl.columns)]
        parts += [str(v) for row in tbl.rows for v in row if v is not None]
    return text_tokens("\n".join(parts))


def _overlap(a: Counter, b: Counter) -> int:
    return sum((a & b).values())


def _ratio(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def _row_scores(ref_rows: list[list[Keys]], cand_rows: list[list[Keys]]) -> tuple[float | None, float | None]:
    """(share of reference rows found whole in one candidate row, mean best share per reference row)."""
    if not ref_rows:
        return None, None
    cand_sets = [{k for keys in row for k in keys} for row in cand_rows]
    postings: dict[str, list[int]] = {}
    for i, keys in enumerate(cand_sets):
        for k in keys:
            postings.setdefault(k, []).append(i)
    complete, best_sum = 0, 0.0
    for row in ref_rows:
        rarity = sorted({min((k for k in keys if k in postings), key=lambda k: (len(postings[k]), k))
                         for keys in row if any(k in postings for k in keys)}, key=lambda k: (len(postings[k]), k))  # fmt: skip
        candidates = sorted({i for k in rarity[:_ROW_CANDIDATE_VALUES] for i in postings[k]})
        best = max((sum(1 for keys in row if keys[0] in cand_sets[i] or keys[1] in cand_sets[i])
                    for i in candidates), default=0)  # fmt: skip
        complete += best == len(row)
        best_sum += best / len(row)
    return complete / len(ref_rows), best_sum / len(ref_rows)


def extraction_accuracy(reference: ParsedSource, candidate: ParsedSource) -> dict[str, Any]:
    """Compare `candidate` with `reference` (see the module doc for the metrics); every rate is in [0, 1] or None."""
    ref_cells, cand_cells = _cells(reference), _cells(candidate)
    matched = _cell_matches(ref_cells, cand_cells)
    ref_n, cand_n = len(ref_cells), len(cand_cells)
    recall, precision = _ratio(matched, ref_n), _ratio(matched, cand_n) if ref_n else None
    f1 = None
    if recall is not None:  # precision is None only when the candidate has no cells, so recall is 0 then
        f1 = 0.0 if recall == 0 or not precision else 2 * recall * precision / (recall + precision)
    row_recall, row_match = _row_scores(_rows(reference), _rows(candidate))
    ref_text = text_tokens("\n".join(t.text for t in reference.texts if t.kind != "table_text"))
    cand_text = text_tokens("\n".join(t.text for t in candidate.texts if t.kind != "table_text"))
    ref_text_n, cand_text_n = sum(ref_text.values()), sum(cand_text.values())
    text_recall = _ratio(_overlap(ref_text, _all_tokens(candidate)), ref_text_n)
    text_precision = _ratio(_overlap(cand_text, _all_tokens(reference)), cand_text_n) if ref_text_n else None
    parts = [x for x in (f1, row_recall, text_recall) if x is not None]
    return {
        "cell_recall": recall, "cell_precision": precision, "cell_f1": f1, "row_recall": row_recall,
        "row_match": row_match, "text_token_recall": text_recall, "text_token_precision": text_precision,
        "score": sum(parts) / len(parts) if parts else None,
        "ref_cells": ref_n, "cand_cells": cand_n, "matched_cells": matched,
        "ref_rows": sum(len(t.rows) for t in reference.tables), "cand_rows": sum(len(t.rows) for t in candidate.tables),
        "ref_text_tokens": ref_text_n, "cand_text_tokens": cand_text_n,
    }  # fmt: skip


def corpus_extraction_accuracy(
    reference: dict[str, ParsedSource], candidate: dict[str, ParsedSource | None]
) -> dict[str, Any]:
    """Per-file accuracy plus a micro average over files (a file the candidate failed to parse scores 0)."""
    per_file: dict[str, dict[str, Any]] = {}
    empty = ParsedSource(format="none")
    for name, ref in reference.items():
        cand = candidate.get(name)
        per_file[name] = extraction_accuracy(ref, cand if cand is not None else empty)
        per_file[name]["parsed"] = cand is not None
    scores = [r["score"] for r in per_file.values() if r["score"] is not None]
    return {"files": per_file, "mean_score": sum(scores) / len(scores) if scores else None,
            "parsed_files": sum(r["parsed"] for r in per_file.values()), "total_files": len(per_file)}  # fmt: skip
