"""CSV/TSV and XLSX parsers: header detection, type inference, unit extraction, date normalisation."""

from __future__ import annotations

import contextvars
import csv
import math
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

from omnirag.ingest.contract import ParsedSource, ParsedTable, ParsedText
from omnirag.store.schema import ColumnSpec

_INT = re.compile(r"^[+-]?(?:0|[1-9]\d*)$")
_INT_COMMA = re.compile(r"^[+-]?[1-9]\d{0,2}(?:,\d{3})+$")
_FLOAT = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_FLOAT_COMMA = re.compile(r"^[+-]?[1-9]\d{0,2}(?:,\d{3})+\.\d+$")
_UNIT = re.compile(r"^(.*?)\s*[(\[]([^()\[\]]*)[)\]]\s*$")
_MONTHS = {
    m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)
}
_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2})?))?$")
_YMD_SLASH = re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})$")
_MON_D_Y = re.compile(r"^([A-Za-z]{3,9})\.? (\d{1,2}), (\d{4})$")
_D_MON_Y = re.compile(r"^(\d{1,2}) ([A-Za-z]{3,9})\.?,? (\d{4})$")
_AMBIGUOUS = re.compile(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}$")

# Header detection (`ingest.table_headers`, set per parse by the ingest pipeline): `multirow` (freeze-8) also reads the
# headers of annual-report tables (a blank top-left cell, a row of years, a spanning "Year Ended ..." title row, unit
# rows, several header rows); `legacy` is the freeze-7 rule (the first row with mostly text cells), which took the
# first label row with a text cell such as "—" as the header of such tables (TAT-QA: generic col_1.. names, rows lost).
HEADER_MODES = ("multirow", "legacy")
HEADER_MODE: contextvars.ContextVar[str] = contextvars.ContextVar("table_headers", default="multirow")
_YEARISH = re.compile(
    r"^(?:(?:fy|fiscal(?: year)?|cy)\s*'?)?(?:19|20)\d{2}(?:\s*(?:/|-|–)\s*\d{2,4})?(?:\s*[*†]+)?$"
    r"|^(?:q[1-4]|h[12])\s*(?:fy\s*)?'?(?:19|20)?\d{2}$|^(?:19|20)\d{2}\s*(?:q[1-4]|h[12])$",
    re.IGNORECASE,
)
_DATEISH = re.compile(
    r"^(?:(?:as of|at|year ended|years ended|fiscal year ended|three months ended|six months ended|nine months ended|"
    r"twelve months ended|for the years? ended|period ended)\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"[a-z]*\.?\s+\d{1,2},?(?:\s+(?:19|20)\d{2})?$",
    re.IGNORECASE,
)
_UNIT_CELL = re.compile(
    r"^\(?\s*(?:(?:amounts?|dollars?|figures?|values?)\s+)?(?:(?:expressed\s+)?in\s+)?(?:(?:us|u\.s\.)\s*)?"
    r"(?:\$|usd|eur|gbp|€|£|%|percent(?:age)?|thousands?|millions?|billions?|000s?|\$\s*000s?|\$\s*in\s+"
    r"(?:thousands|millions|billions)|(?:thousands|millions|billions)\s+of\s+(?:us\s+)?dollars|"
    r"(?:in\s+)?(?:thousands|millions|billions)(?:,\s*except\s+[^)]*)?)\s*\)?$",
    re.IGNORECASE,
)
_DASH = re.compile(r"^\s*(?:[-–—]+|n/?a|nm|\*)\s*$", re.IGNORECASE)


# --- cell level ---
def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, float) and math.isnan(v))


def _to_number(v: Any) -> int | float | None:
    """Numeric value of a cell, or None if it is not a plain number."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int | float):
        return v
    if not isinstance(v, str):
        return None
    s = v.strip()
    if _INT.match(s):
        return int(s)
    if _INT_COMMA.match(s):
        return int(s.replace(",", ""))
    if _FLOAT.match(s) and not (len(s) > 1 and s[0] == "0" and s[1].isdigit()):
        return float(s)
    if _FLOAT_COMMA.match(s):
        return float(s.replace(",", ""))
    return None


def _month(name: str) -> int | None:
    return _MONTHS.get(name.lower()[:3])


def _date_iso(v: Any) -> str | None:
    """ISO-8601 string if the cell is unambiguously a date, else None."""
    if isinstance(v, datetime):
        return v.date().isoformat() if v.time() == datetime.min.time() else v.isoformat(timespec="seconds")
    if isinstance(v, date):
        return v.isoformat()
    if not isinstance(v, str):
        return None
    s = v.strip()
    try:
        if m := _ISO.match(s):
            d = date(int(m[1]), int(m[2]), int(m[3])).isoformat()
            return f"{d}T{m[4]}" if m[4] else d
        if m := _YMD_SLASH.match(s):
            return date(int(m[1]), int(m[2]), int(m[3])).isoformat()
        if (m := _MON_D_Y.match(s)) and _month(m[1]):
            return date(int(m[3]), _month(m[1]), int(m[2])).isoformat()
        if (m := _D_MON_Y.match(s)) and _month(m[2]):
            return date(int(m[3]), _month(m[2]), int(m[1])).isoformat()
    except ValueError:
        return None
    return None


def _text(v: Any) -> str | None:
    if _blank(v):
        return None
    if isinstance(v, datetime | date):
        return _date_iso(v)
    return v.strip() if isinstance(v, str) else str(v)


# --- grid level ---
def _trim(grid: list[list]) -> list[list]:
    """Drop fully blank rows and columns, pad rows to equal width."""
    grid = [r for r in grid if any(not _blank(c) for c in r)]
    if not grid:
        return []
    width = max(len(r) for r in grid)
    grid = [list(r) + [None] * (width - len(r)) for r in grid]
    keep = [j for j in range(width) if any(not _blank(r[j]) for r in grid)]
    return [[r[j] for j in keep] for r in grid]


def _is_header(row: list) -> bool:
    cells = [c for c in row if not _blank(c)]
    if len(cells) * 2 < len(row):
        return False
    texty = sum(1 for c in cells if _to_number(c) is None and _date_iso(c) is None)
    return texty * 2 >= len(cells)


def _find_header(grid: list[list]) -> int | None:
    return next((i for i, r in enumerate(grid) if _is_header(r)), None)


def _yearish(v: Any) -> bool:
    """A period label of a column: a year (2019, "2019", FY2019, 2018/19), a quarter or half ("Q1 2019"), or a
    balance date ("July 27, 2019", "March 31,", "As of December 31, 2019")."""
    if isinstance(v, bool):
        return False
    if isinstance(v, int | float) and not (isinstance(v, float) and not float(v).is_integer()):
        return 1900 <= int(v) <= 2100
    if isinstance(v, datetime | date):
        return True
    t = str(v).strip() if isinstance(v, str) else ""
    return bool(t) and bool(_YEARISH.match(t) or _DATEISH.match(t))


def _unit_cell(v: Any) -> bool:
    return isinstance(v, str) and bool(_UNIT_CELL.match(v.strip()))


def _row_kind(row: list) -> str:
    """How a row at the top of a grid reads: `header` (a column-label row: a blank first cell and labels, years or
    units in the others, or a text first cell and years), `unit` (only a unit phrase such as "(in thousands)"),
    `data` otherwise (a label row with values, a section row such as "Operating income:", a totals row)."""
    first, rest = row[0], [c for c in row[1:] if not _blank(c)]
    labels = all(_to_number(c) is None or _yearish(c) for c in rest)
    if _blank(first):
        return "header" if rest and labels else "data"
    if not rest:
        return "unit" if _unit_cell(first) else "data"
    if _to_number(first) is None and _date_iso(first) is None and labels and any(_yearish(c) for c in rest):
        return "header"  # "Item | 2019 | 2018": years are numbers, so the freeze-7 rule never saw this row
    return "data"


def _header_block(grid: list[list]) -> tuple[list[int], list[int]] | None:
    """(header rows, title rows) of a report-style table, or None (then the freeze-7 rule applies): the leading rows
    that are `header` or `unit` rows, with at least one `header` row whose cells hold a year or date or whose first
    cell is blank, followed by data. A header row with one label over a wider table ("Year Ended September 30,") is a
    title row (caption), as is a unit row."""
    block = []
    for i, row in enumerate(grid):
        kind = _row_kind(row)
        if kind == "data":
            break
        block.append((i, kind, row))
    while block:  # a row of periods heads columns of values; otherwise it is data (a year column of a plain table)
        bad = next((n for n, (i, kind, row) in enumerate(block)
                    if kind == "header" and not _period_row_ok(grid, row, len(block))), None)  # fmt: skip
        if bad is None:
            break
        block = block[:bad]
    if not block or len(block) == len(grid):
        return None
    headers, titles = [], []
    width = len(grid[0])
    for n, (i, kind, row) in enumerate(block):
        filled = [c for c in row if not _blank(c)]
        spanning = width > 2 and len(filled) == 1 and _blank(row[0])  # "Year Ended September 30," over the years
        lower = [r for _, k, r in block[n + 1 :] if k == "header"]
        below = any(sum(not _blank(c) for c in r) > 1 for r in lower)
        periods = all(_period_phrase(c) for c in filled) and any(_yearish(c) for r in lower for c in r)
        if kind == "unit" or (spanning and below) or periods or (len(filled) == 1 and _unit_cell(filled[0])):
            titles.append(i)  # "As of / Year Ended December 31," over a row of years; "(in thousands)"
        else:
            headers.append(i)  # column labels, or a row of units over the columns ("$", "%")
    if not any(sum(not _blank(c) for c in grid[i]) > 1 for i in headers):
        return None  # no row of column labels (only a title over an ordinary header row): the freeze-7 rule
    return headers, titles


_PERIOD_PHRASE = re.compile(
    r"^(?:as|as of|as at|at|of|year|years|fiscal|three|six|nine|twelve|for the|period|ended|months|quarter|year ended|"
    r"years ended)\b|^/$",
    re.IGNORECASE,
)


def _period_phrase(v: Any) -> bool:
    """A label naming the kind of period above a row of years, with no year of its own ("Year Ended December 31,",
    "As of /", "Fiscal Year Ended")."""
    if not isinstance(v, str) or re.search(r"\d{4}", v):
        return False
    return bool(_PERIOD_PHRASE.match(v.strip()) or _DATEISH.match(v.strip()))


_FOOTNOTE = re.compile(r"^\s*\(\s*\d{1,2}\s*\)\s*$")
_ACCOUNTING = re.compile(r"^\$?\s*\(\s*\$?\s*(\d[\d,]*(?:\.\d+)?)\s*\)\s*%?$")
_DOLLAR = re.compile(r"^\$\s*(-?\d[\d,]*(?:\.\d+)?)$|^(-?\d[\d,]*(?:\.\d+)?)\s*%$")


def _accounting(v: Any) -> Any:
    """A report cell as a number where it plainly is one: `(1,011)`, `$(1,011)` and `(13)%` are negatives, `$6,489`
    is 6489, `20%` is 20; anything else unchanged. Applied to a column only when every non-empty cell converts."""
    if not isinstance(v, str):
        return v
    t = v.strip()
    if m := _ACCOUNTING.match(t):
        n = _to_number(m[1])
        return -n if n is not None else v
    if m := _DOLLAR.match(t):
        n = _to_number(m[1] or m[2])
        return n if n is not None else v
    return v


PERIOD_VALUES_SHARE = 0.8  # share of the cells under a period label that must be numbers (and not years)


def _period_row_ok(grid: list[list], row: list, start: int) -> bool:
    """A header row with period labels (years, balance dates) reads as a header only when it has at least two of them
    and the column under each holds values: at least `PERIOD_VALUES_SHARE` of the non-empty cells below (from row
    `start`; accounting forms allowed, dashes skipped) are numbers, and less than that share are years themselves. "Alice | 2019 | 2021" over "Bob | 2018 | 2020" (start and end
    years of a plain table) is data. A row without period labels is not judged here."""
    cols = [j for j in range(1, len(row)) if not _blank(row[j]) and _yearish(row[j])
            and re.search(r"(?:19|20)\d{2}", str(row[j]))]  # a year itself, not a "Year Ended June 30," label  # fmt: skip
    if not cols:
        return True
    if len(cols) < 2:
        return False
    for j in cols:
        below = [r[j] for r in grid[start:] if not _blank(r[j]) and not (isinstance(r[j], str) and _DASH.match(r[j]))]
        nums = [_to_number(_accounting(v)) for v in below]
        numeric = sum(n is not None for n in nums)
        years = sum(bool(_yearish(v)) for v in below)
        # mostly numbers (OCR'd reports carry a few "S1,173,946"), and not mostly years themselves
        if not below or numeric < PERIOD_VALUES_SHARE * len(below) or years >= PERIOD_VALUES_SHARE * len(below):
            return False
    return True


def _sql_name(stem: str) -> str:
    """A column name that SQL can use unquoted: a name starting with a digit gets a prefix (`2019` -> `y2019`)."""
    if stem and stem[0].isdigit():
        return ("y" if re.fullmatch(r"(?:19|20)\d{2}", stem) else "c_") + stem
    return stem


def _multirow_header(grid: list[list], headers: list[int]) -> tuple[list[str | None], list[str | None]]:
    """(label, unit) per column from the header rows: a label spanning blank cells to its right in an upper header row
    is carried over them ("Revenue" over 2019 and 2018); cells that are only a unit set the column's unit."""
    width = len(grid[0])
    parts: list[list[str]] = [[] for _ in range(width)]
    units: list[str | None] = [None] * width
    years = any(_yearish(c) for i in headers for c in grid[i][1:])
    for n, i in enumerate(headers):
        row = [None if years and j and _period_phrase(c) else c for j, c in enumerate(grid[i])]  # period kind: caption
        if n < len(headers) - 1:  # carry a spanning label of an upper header row to the right
            carry = None
            for j in range(1, width):
                if not _blank(row[j]):
                    carry = row[j]
                elif carry is not None:
                    row[j] = carry
        for j, c in enumerate(row):
            if _blank(c):
                continue
            text = _text(c) or ""
            if isinstance(c, int | float) and not isinstance(c, bool) and float(c).is_integer():
                text = str(int(c))
            if _unit_cell(c):
                units[j] = units[j] or text.strip("() ")
            elif text not in parts[j]:
                parts[j].append(text)
    return [" ".join(p) if p else None for p in parts], units


def _clean_name(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")


def _split_header(raw: str) -> tuple[str, str | None]:
    """`Budget (USD k)` -> ('Budget', 'USD k'); `Growth %` -> ('Growth', '%')."""
    raw = raw.strip()
    if (m := _UNIT.match(raw)) and m[1].strip() and m[2].strip():
        return m[1].strip(), m[2].strip()
    if raw.endswith("%") and raw.rstrip("% ").strip():
        return raw.rstrip("% ").strip(), "%"
    return raw, None


def _infer(values: list, unit: str | None) -> tuple[str, list, str | None]:
    """(type, converted values, desc note) for one column's raw cells."""
    present = [v for v in values if not _blank(v)]
    if not present:
        return "TEXT", [None] * len(values), None
    pct = unit == "%" or _all_percent(present)
    source = [v.strip().rstrip("%").strip() if pct and isinstance(v, str) else v for v in values]
    nums = [None if _blank(v) else _to_number(v) for v in source]
    if all(n is not None for n, v in zip(nums, source, strict=True) if not _blank(v)):
        if all(isinstance(n, int) for n in nums if n is not None):
            if any(n is not None and not -(2**63) <= n < 2**63 for n in nums):
                return "TEXT", [_text(v) for v in source], "integers beyond 64-bit range; kept as text"
            return "INTEGER", nums, None
        return "REAL", [None if n is None else float(n) for n in nums], None
    dates = [None if _blank(v) else _date_iso(v) for v in values]
    if all(d is not None for d, v in zip(dates, values, strict=True) if not _blank(v)):
        return "TEXT", dates, "ISO-8601 dates"
    note = None
    if all(isinstance(v, str) and _AMBIGUOUS.match(v.strip()) for v in present):
        note = "dates in ambiguous numeric format (MM/DD vs DD/MM); kept as text"
    return "TEXT", [_text(v) for v in values], note


def _all_percent(values: list) -> bool:
    present = [v for v in values if not _blank(v)]
    return bool(present) and all(isinstance(v, str) and v.strip().endswith("%") for v in present)


def _build_table(grid: list[list], origin: str, sub: str | None) -> ParsedTable | None:
    grid = _trim(grid)
    if not grid:
        return None
    width = len(grid[0])
    block = _header_block(grid) if HEADER_MODE.get() == "multirow" else None
    header_units: list[str | None] = [None] * width
    if block is not None:  # a report-style table: every row after the header block is data
        headers, titles = block
        header, header_units = _multirow_header(grid, headers)
        last = max(headers + titles)
        data, title_rows = grid[last + 1 :], [grid[i] for i in titles]
    else:
        h = _find_header(grid)
        if h is None:
            header, data, title_rows = [None] * width, grid, []
        else:
            header, data, title_rows = grid[h], grid[h + 1 :], grid[:h]
    columns: list[ColumnSpec] = []
    out_cols: list[list] = []
    taken: set[str] = set()
    for j in range(width):
        raw = "" if _blank(header[j]) else str(header[j]).strip()
        base, unit = _split_header(raw) if raw else ("", None)
        if block is not None and "/(" in raw:
            base, unit = raw, None  # "Increase/(decrease)" is a label, not a unit in parentheses
        unit = unit or header_units[j]
        stem = _clean_name(base) or f"col_{j + 1}"
        if block is not None:
            cells = [r[j] for r in data if not _blank(r[j])]
            if not raw and j == 0 and cells and all(_to_number(c) is None for c in cells):
                stem = "item"  # the row labels of a report table (blank top-left cell)
            stem = _sql_name(stem)
        name, n = stem, 2
        while name in taken:
            name, n = f"{stem}_{n}", n + 1
        taken.add(name)
        values_in = [r[j] for r in data]
        if block is not None:  # accounting forms, only in a column where every non-empty cell then is a number
            conv = [_accounting(v) for v in values_in]  # (a footnote marker "(1)" in a text column stays text)
            filled = [v for v in conv if not _blank(v) and not (isinstance(v, str) and _DASH.match(v))]
            cells = [v for v in values_in if not _blank(v)]  # numeric cells included: 7, "(5)", "(12)" are values
            footnotes = bool(cells) and all(isinstance(v, str) and _FOOTNOTE.match(v) for v in cells)  # only "(1)", "(2)"
            if filled and not footnotes and all(_to_number(v) is not None for v in filled) and conv != values_in:
                if unit is None and any(isinstance(v, str) and v.strip().endswith("%") for v in values_in):
                    unit = "%"  # "20%", "(13)%": the numbers are kept, the percent goes to the unit
                values_in = conv
        dash_note = None
        if block is not None and any(isinstance(v, str) and _DASH.match(v) for v in values_in):
            rest = [v for v in values_in if not _blank(v) and not (isinstance(v, str) and _DASH.match(v))]
            if rest and all(_to_number(v) is not None for v in rest):  # "—" in a column of numbers: no value
                values_in = [None if isinstance(v, str) and _DASH.match(v) else v for v in values_in]
                dash_note = "dash cells (—, n/a) read as empty"
        ctype, values, note = _infer(values_in, unit)
        note = "; ".join(x for x in (note, dash_note) if x) or None
        if unit is None and ctype != "TEXT" and _all_percent([r[j] for r in data]):
            unit = "%"
        desc_parts = [f"header: {raw}"] if raw and raw != name else []
        if note:
            desc_parts.append(note)
        columns.append(ColumnSpec(name, ctype, unit, "; ".join(desc_parts) or None))
        out_cols.append(values)
    rows = [[out_cols[j][i] for j in range(width)] for i in range(len(data))]
    caption = " ".join(str(c).strip() for r in title_rows for c in r if not _blank(c)) or None
    return ParsedTable(sub, origin, columns, rows, None, caption)


def _describe(label: str, table: ParsedTable, index: int) -> ParsedText:
    text = f"{label}: columns {', '.join(c.name for c in table.columns)}; {len(table.rows)} rows"
    if table.caption:
        text += f"; title: {table.caption}"
    return ParsedText(text, kind="table_text", table_index=index)


# --- readers ---
def _encoding(path: Path) -> str:
    """utf-8-sig if the whole file decodes as UTF-8, else cp1252, else latin-1 (streamed, no full copy)."""
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=enc) as f:
                while f.read(1 << 20):
                    pass
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _delimiter(sample: str, path: Path) -> str:
    if path.suffix.lower() == ".tsv":
        return "\t"
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def parse_csv(path: Path) -> ParsedSource:
    path = Path(path)
    with open(path, encoding=_encoding(path), newline="") as f:
        delim = _delimiter(f.read(4096), path)
        f.seek(0)
        grid = [row for row in csv.reader(f, delimiter=delim)]
    src = ParsedSource(format="csv", title=path.name, meta={})
    table = _build_table(grid, path.name, None)
    if table:
        src.tables.append(table)
        src.texts.append(_describe(path.name, table, 0))
    return src


def parse_xlsx(path: Path) -> ParsedSource:
    from openpyxl import load_workbook

    path = Path(path)
    wb = load_workbook(path, data_only=True)
    grids = [(ws.title, [list(r) for r in ws.iter_rows(values_only=True)]) for ws in wb.worksheets]
    wb.close()
    grids = [(n, g) for n, g in grids if _trim(g)]
    multi = len(grids) > 1
    src = ParsedSource(format="xlsx", title=path.name, meta={"sheets": [n for n, _ in grids]})
    for name, grid in grids:
        table = _build_table(grid, f"{path.name}:{name}", name if multi else None)
        if table:
            src.tables.append(table)
            src.texts.append(_describe(f"{path.name} sheet {name}", table, len(src.tables) - 1))
    return src
