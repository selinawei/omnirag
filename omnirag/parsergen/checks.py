"""Acceptance checks for a generated parser, and the report fed back to the writer.

A parser is accepted only when every check passes on every sample:

1. runs        - `parse` returns a result within the sandbox limits (time, memory, output size);
2. contract    - `parse_json` accepts the result and `validate()` finds no problem (no images, unique rids);
2b. skipped    - the records the parser lists in `warnings` as skipped or partly read are at most
                 `max_skip_share` of (table rows + text blocks + skipped): a lenient parser that misreads the format and skips most
                 records (their text perhaps still in texts, so coverage alone would pass) is rejected;
3. structure   - records become table rows: plain text of keyed records (`KEY:value` lines, two or more keys each on
                 3+ lines, most lines keyed: vCard, iCalendar) needs a table with 2+ rows; a JSON array or JSON Lines
                 of 2+ objects needs table rows; delimited text records (`|`, tab, `;`, `,`) must not come back as a
                 verbatim copy (50%+ of the file) without a table: no echo of the file passed off as a parser;
4. coverage    - at least `min_coverage` of the numbers, ISO-ish dates and capitalised words of the file's raw text
                 appear somewhere in the result (title, texts, sections, captions, column names, cells);
5. roundtrip   - `roundtrip_samples` random cell values and text passages (not the `table_text` descriptions) are all
                 found in the raw text: each of their words and numbers occurs in the file. A word or number that is
                 not a token of the file also counts when the file has it split by whitespace and line breaks only
                 (a value wrapped over several lines and joined by the parser): it must occur in the file's own text
                 (for text, JSON and XML the decoded file, so keys and tags still separate field values) with
                 all whitespace removed, beginning and ending where words (or numbers) of the file begin and end;
5b. empty_columns - a declared column must not be empty (null, "" or blank) in every row of a table with at least
                 `empty_column_min_rows` rows while the file names that field about once per record: its name
                 (case-insensitive, whole word, `_` and `-` also matching a space) occurs in the file's text at least
                 max(3, `empty_column_label_share` x rows) times, not counting occurrences followed directly by an
                 empty value (`name:` / `name =` / `"name": null` with nothing after it). A column that is empty and
                 whose name does not recur passes (a legitimately empty optional field), and so does one whose name
                 is a column with values in another table of the result (the occurrences may be that table's field);
6. idempotence - a second run gives an identical result;
7. malformed   - on a copy cut to `truncate_fraction` of its bytes (lenient-parsing contract): a parser of a text or
                 email file must not raise (a cut-off ending or one bad record is skipped or partially parsed and
                 noted in `warnings`); for other kinds (zip, parquet, XML, JSON, binary: a container a standard reader
                 must read whole) raising is accepted. An empty result is accepted. Otherwise the result is compared
                 with the full file's result: rows equal rows of the full result, except that the last row of a table
                 may be a cut record, field by field a beginning of a full-result row (each cell equal, null, a
                 string prefix, or a number whose digits begin the full number's); texts equal, or are the beginning
                 of, texts of the full result. Never changed or invented values. A missing end marker (`END`,
                 `</html>`, a repeated record terminator) is only named in the report.

A result may carry an optional top-level `warnings` list (strings: the records a lenient parser skipped or only
partly read). It is not part of the ParsedSource contract: `split_warnings` takes it off before every check, and the
accepted parser's warnings become notes on the file.

Every run's result is normalised first (`traced_run`, omnirag/parsergen/normalise.py): a list or object in a table cell
becomes compact JSON text and a row with every cell empty is dropped, on the full file and on the cut copy alike, so
the checks judge exactly what is stored. Its notes (`CheckReport.normalised`) are not skipped records. Coverage and the
round trip read such a cell as the strings and numbers of the original value (`leaf_view`), not as its JSON text.

The raw text per format (`raw_dump`), so the checks compare against what a reader sees rather than encoded bytes:

- text: decoded leniently (UTF-8, else cp1252). Line-leading keys (`KEY:`, `KEY;PARAM=X:`, `KEY=`) and lines repeated
  verbatim three or more times (record markers such as `BEGIN:VCARD`) only count for the round trip, like JSON keys;
- email (RFC 5322): header values and text parts, decoded (quoted-printable / base64 / encoded words undone, HTML
  stripped); coverage expects From/To/Cc/Subject/Date/Reply-To and the bodies, the round trip also accepts the other
  headers, attachment names and the raw text;
- XML: text nodes and attribute values, entities unescaped; comments, scripts, styles and xmlns/xsi attributes
  only count for the round trip, as do tag and attribute names;
- HTML (root `html` or an HTML doctype): text nodes and `alt` values (the only trace of an image, since generated
  parsers return no images); every other attribute (title tooltips, href, src, class, id, width, data-*, charset)
  only counts for the round trip;
- JSON / JSON Lines: every string and number value (base64 blobs and data URLs skipped); keys only count for the
  round trip;
- Jupyter notebooks (JSON with `cells` and `nbformat`): cell sources and text outputs (text/plain, text/markdown,
  text/html, stream text, error name/value); metadata, execution counts and format versions only count for the
  round trip;
- zip (.pptx, .epub, Slack export zips, other OOXML): text nodes of XML/XHTML members, JSON values and plain-text
  members; Office boilerplate (slide layouts and masters, themes, docProps, rels, styles, settings) and XML
  attribute values only count for the round trip, so placeholder text and layout geometry are not expected;
- parquet: every cell value, read with pyarrow;
- other binary: coverage expects only printable runs that look like text (16+ characters with 2+ spaces), so random
  or compressed bytes expect nothing; all printable runs of 4+ characters count for the round trip.

Booleans and nulls of JSON and parquet add `true` / `false` / `null` (and 1 / 0) to the round-trip universe, since a
parser may write them as text or 0/1. Zip members are read with one decompressed-bytes budget (`dump_max_chars`),
and media and other binary members are not decompressed at all.

Numbers compare by value ("1,234.50" = 1234.5, "007" = 7; signs ignored), dates by calendar day whatever the
notation (ISO, YYYY/MM/DD, "5 Mar 2024", "Mar 5, 2024"), words case-insensitively. The dump is capped at
`dump_max_chars`; beyond the cap coverage uses the prefix and the round trip is skipped (reported).
"""

from __future__ import annotations

import ast
import codecs
import csv
import email
import email.message
import email.policy
import hashlib
import html
import json
import random
import re
import shutil
import string
import tempfile
import zipfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from omnirag.config import ParsergenSettings
from omnirag.ingest.contract import ParsedSource, parse_json, validate
from omnirag.parsergen.normalise import normalise_output
from omnirag.parsergen.probe import decode_text, load_json, read_head, sniff_kind, xml_root
from omnirag.parsergen.sandbox import RunResult, Sandbox
from omnirag.trace import Tracer

CHECK_NAMES = (
    "module", "runs", "contract", "skipped", "structure", "coverage", "roundtrip", "empty_columns", "idempotence",
    "malformed",
)  # fmt: skip
TITLES = {
    "module": "module", "runs": "runs", "contract": "contract", "skipped": "skipped records",
    "structure": "record structure",
    "coverage": "content coverage", "roundtrip": "round trip", "empty_columns": "empty columns",
    "idempotence": "idempotence", "malformed": "malformed input",
}  # fmt: skip
SPAN_WORDS = 12  # words per sampled text passage
SUMMARY_CHARS = 1000  # CheckReport.summary()
EXPECT_HEADERS = frozenset({"from", "to", "cc", "subject", "date", "reply-to"})
_ZIP_BOILER_DIRS = (
    "_rels/", "docProps/", "theme/", "slideLayouts/", "slideMasters/", "notesMasters/", "handoutMasters/",
    "META-INF/", "__MACOSX/", "customXml/", "printerSettings/",
)  # fmt: skip
_ZIP_BOILER_FILES = frozenset(
    {"[Content_Types].xml", "mimetype", "presProps.xml", "viewProps.xml", "tableStyles.xml", "styles.xml",
     "settings.xml", "fontTable.xml", "webSettings.xml", "commentAuthors.xml", "app.xml", "core.xml"}
)  # fmt: skip
_XML_EXTS = (".xml", ".xhtml", ".html", ".htm", ".opf", ".ncx", ".svg", ".rels", ".vml")
_JSON_EXTS = (".json", ".ipynb", ".geojson", ".jsonl")
_MEDIA_EXTS = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".ico", ".emf", ".wmf", ".heic", ".mp3",
     ".mp4", ".m4a", ".wav", ".ogg", ".mov", ".avi", ".ttf", ".otf", ".woff", ".woff2", ".odttf", ".pdf", ".zip",
     ".gz", ".bz2", ".xz", ".7z", ".bin", ".dat", ".exe", ".dll", ".so", ".pyc", ".jar", ".class"}
)  # fmt: skip
HTML_TEXT_ATTRS = frozenset({"alt"})  # HTML attributes whose values are content (image descriptions)
REPEATED_LINE = 3  # a text line repeated verbatim this often is a record marker, not content
# Plain-text records: a line-leading key with optional ;PARAM=VALUE parts, then ':' or '='.
_KEY_LINE = re.compile(r"[ \t]*([A-Za-z][A-Za-z0-9_.-]{0,40})((?:;[^:\r\n]*)?)[ \t]*[:=]")
# Last lines that close a file: END / EOF / END:VCARD / END OF DATA (upper case), </tag>, ---, ===, $$$$.
_END_LINE = re.compile(r"END|EOF|END[:_ .\-][A-Z0-9_:. \-]{1,30}|</[A-Za-z_][\w:.-]*\s*>|-{3,}|={3,}|\$\$\$\$")

_XML_TOKEN = re.compile(
    r"<!--.*?-->"
    r"|<!\[CDATA\[(?P<cdata>.*?)\]\]>"
    r"|<\?.*?\?>"
    r"|<!(?:[^>\[]|\[.*?\])*>"
    r"|<(?P<close>/)?(?P<tag>[A-Za-z_][\w:.-]*)(?P<attrs>(?:[^>\"']|\"[^\"]*\"|'[^']*')*)>",
    re.DOTALL,
)
_ATTR = re.compile(r"([A-Za-z_][\w:.-]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)')")
_BLOB = re.compile(r"[A-Za-z0-9+/=\s]+")
_PRINTABLE = re.compile(rb"[\x20-\x7e]{4,}")
_TEXT_RUN = re.compile(rb"[\x20-\x7e]{16,}")

_MON = r"(?i:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_WDAY = r"(?:(?i:mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?,?\s+)?"


def _iso_time(k: int) -> str:  # T09:30[:00[.123]][Z | +01:00 | +0100]
    return (rf"(?:[T ](?P<H{k}>\d{{1,2}}):(?P<M{k}>\d{{2}})(?::(?P<S{k}>\d{{2}})(?:[.,]\d+)?)?"
            rf"(?:\s?(?P<z{k}>Z|[+-]\d{{2}}:?\d{{2}}))?)?")  # fmt: skip


def _txt_time(k: int) -> str:  # , 09:30[:00] [+0100 | UTC | GMT | EST]
    return (rf"(?:,?\s+(?P<H{k}>\d{{1,2}}):(?P<M{k}>\d{{2}})(?::(?P<S{k}>\d{{2}}))?"
            rf"(?:\s*(?P<z{k}>[+-]\d{{4}}|UTC|GMT|[A-Z]{{3}}))?)?")  # fmt: skip


# Dates (with an optional time and UTC offset): ISO, YYYY/MM/DD, "5 Mar 2024", "Mar 5, 2024", and the compact
# iCalendar / ISO basic form YYYYMMDD[THHMMSS[Z | +0100]] (a bare YYYYMMDD only for years 1900-2099).
_DATE = re.compile(
    rf"(?<![\w.])(?P<y1>\d{{4}})-(?P<m1>\d{{1,2}})-(?P<d1>\d{{1,2}}){_iso_time(1)}(?!\d)"
    rf"|(?<![\w.])(?P<y2>\d{{4}})/(?P<m2>\d{{1,2}})/(?P<d2>\d{{1,2}})(?![\d/])"
    rf"|{_WDAY}(?<![\w.])(?P<d3>\d{{1,2}})\s+(?P<b3>{_MON})\s+(?P<y3>\d{{4}})(?!\d){_txt_time(3)}"
    rf"|{_WDAY}(?<![\w.])(?P<b4>{_MON})\s+(?P<d4>\d{{1,2}}),?\s+(?P<y4>\d{{4}})(?!\d){_txt_time(4)}"
    r"|(?<![\w.+-])(?P<y5>\d{4})(?P<m5>\d{2})(?P<d5>\d{2})"
    r"(?:T(?P<H5>\d{2})(?P<M5>\d{2})(?P<S5>\d{2})(?P<z5>Z|[+-]\d{4})?)?(?![\w.])"
)
# Id-like tokens: a uuid, or a run of 8+ hex characters mixing digits and letters a-f of one case (optionally
# 0x-prefixed; a mixed-case run such as "Facade2024" is a word and a number, not an id).
_ID = re.compile(
    r"(?<![\w.-])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![\w-])"
    r"|(?<![\w.])(?:0[xX])?(?:(?=[0-9a-f]*[0-9])(?=[0-9a-f]*[a-f])[0-9a-f]{8,}"
    r"|(?=[0-9A-F]*[0-9])(?=[0-9A-F]*[A-F])[0-9A-F]{8,})(?!\w)"
)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
# A number as written: optional sign (not after a word), thousands groups or plain digits, optional decimals.
_NUM = re.compile(r"(?:(?<![\w.])-|(?<![\w.-]))(?P<n>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)")
_DIGITS = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[^\W\d_]+")


# ---------------------------------------------------------------------------------------------------- raw text dump
class _Acc:
    """Text pieces up to a character limit."""

    def __init__(self, limit: int):
        self.parts: list[str] = []
        self.n = 0
        self.limit = limit
        self.capped = False

    @property
    def full(self) -> bool:
        return self.n >= self.limit

    def add(self, s: str) -> None:
        s = s.strip() if s else ""
        if not s:
            return
        if self.n + len(s) > self.limit:
            s = s[: max(0, self.limit - self.n)]
            self.capped = True
        if s:
            self.parts.append(s)
            self.n += len(s) + 1

    def text(self) -> str:
        return "\n".join(self.parts)


@dataclass
class RawDump:
    kind: str
    expect: str  # text whose numbers, dates and capitalised words the result should contain
    universe: str  # everything readable in the file (expect + names, attributes, boilerplate): the round trip
    capped: bool
    keys: dict[str, int] = field(default_factory=dict)  # text kind: lines starting with each key
    lines: int = 0  # text kind: non-empty lines
    delimiter: str | None = None  # text kind: a field delimiter most lines share (records), e.g. "|" or "\t"
    json_records: int = 0  # json kind: object items of a top-level array or JSON Lines
    raw: str = ""  # text, json and xml kinds: the decoded text (anti-echo check, field names per record)


def _lenient(data: bytes) -> str:
    try:
        return codecs.getincrementaldecoder("utf-8-sig")().decode(data, final=False)
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _xml_text(text: str, expect: _Acc, extra: _Acc, attributes: bool | frozenset[str]) -> None:
    """Text nodes, and attribute values if `attributes` (all, or those named), to `expect`; the rest to `extra`."""
    pos, skip = 0, None
    names: set[str] = set()  # tag and attribute names go to `extra` once, not per element
    for m in _XML_TOKEN.finditer(text):
        if skip is None:
            expect.add(html.unescape(text[pos : m.start()]))
        pos = m.end()
        if m.group("cdata") is not None:
            (expect if skip is None else extra).add(m.group("cdata"))
            continue
        tag = m.group("tag")
        if tag is None:
            continue
        local = tag.rsplit(":", 1)[-1].lower()
        if m.group("close"):
            if skip == local:
                skip = None
            continue
        if tag not in names:
            names.add(tag)
            extra.add(tag)
        attrs = m.group("attrs")
        if local in ("script", "style") and not attrs.rstrip().endswith("/"):
            skip = local
        for name, v1, v2 in _ATTR.findall(attrs):
            if name not in names:
                names.add(name)
                extra.add(name)
            value = html.unescape(v1 or v2)
            wanted = name.lower() in attributes if isinstance(attributes, frozenset) else attributes
            if wanted and not name.startswith(("xmlns", "xsi:")):
                expect.add(value)
            else:
                extra.add(value)
        if expect.full:
            return
    if skip is None:
        expect.add(html.unescape(text[pos:]))


def _is_blob(s: str) -> bool:
    if s.startswith("data:") and ";base64," in s[:100]:
        return True
    return len(s) >= 200 and " " not in s.strip() and _BLOB.fullmatch(s) is not None


def _literals(flags: set[str], extra: _Acc) -> None:
    """true / false / null (and 1 / 0) for the round trip: a parser may write booleans as text or as 0/1."""
    for f in sorted(flags):
        extra.add(f)
        if f in ("true", "false"):
            extra.add("1" if f == "true" else "0")


def _json_values(value: Any, expect: _Acc, extra: _Acc) -> None:
    keys: set[str] = set()
    flags: set[str] = set()
    stack = [value]
    while stack and not expect.full:
        v = stack.pop()
        if isinstance(v, dict):
            for k in v:
                if k not in keys:
                    keys.add(k)
                    extra.add(str(k))
            stack.extend(reversed(list(v.values())))
        elif isinstance(v, list):
            stack.extend(reversed(v))
        elif isinstance(v, str):
            if not _is_blob(v):
                expect.add(v)
        elif isinstance(v, bool):
            flags.add("true" if v else "false")
        elif v is None:
            flags.add("null")
        elif isinstance(v, float):
            expect.add(repr(v))
        elif isinstance(v, int):
            expect.add(str(v))
    _literals(flags, extra)


def _is_notebook(value: Any) -> bool:
    return isinstance(value, dict) and isinstance(value.get("cells"), list) and "nbformat" in value


def _notebook_values(nb: dict, expect: _Acc, extra: _Acc) -> None:
    """Jupyter: cell sources and textual outputs are content; metadata, counts and format versions are not."""
    for cell in nb["cells"]:
        if not isinstance(cell, dict):
            continue
        _json_values(cell.get("source"), expect, extra)
        for out in cell.get("outputs") or []:
            if not isinstance(out, dict):
                continue
            data = out.get("data") if isinstance(out.get("data"), dict) else {}
            for mime in ("text/plain", "text/markdown", "text/html"):
                _json_values(data.get(mime), expect, extra)
            for key in ("text", "ename", "evalue"):
                _json_values(out.get(key), expect, extra)
    _json_values(nb, extra, extra)  # everything (metadata, counts, other mime types) for the round trip


def _header_values(part: email.message.Message, name: str) -> list[str]:
    try:
        return [str(v) for v in part.get_all(name, [])]
    except Exception:  # noqa: BLE001 - a malformed header is skipped, not fatal
        return []


def _email_text(data: bytes, expect: _Acc, extra: _Acc) -> None:
    msg = email.message_from_bytes(data, policy=email.policy.default)
    for part in msg.walk():
        for name in part:
            extra.add(name)
            for v in _header_values(part, name):
                (expect if name.lower() in EXPECT_HEADERS else extra).add(v)
        if part.is_multipart():
            continue
        if part.get_content_maintype() != "text":
            if fn := part.get_filename():
                extra.add(fn)
            continue
        try:
            body = part.get_content()
        except Exception:  # noqa: BLE001 - undecodable part: fall back to the raw payload
            body = _lenient(part.get_payload(decode=True) or b"")
        if not isinstance(body, str):
            continue
        if part.get_content_subtype() == "html":
            _xml_text(body, expect, extra, attributes=False)
        else:
            expect.add(body)
    extra.add(_lenient(data))


def _zip_boilerplate(name: str) -> bool:
    base = name.rsplit("/", 1)[-1]
    return base in _ZIP_BOILER_FILES or base.endswith(".rels") or any(f"/{d}" in f"/{name}" for d in _ZIP_BOILER_DIRS)


def _zip_text(path: Path, expect: _Acc, extra: _Acc) -> bool:
    """Members in name order under one decompressed-bytes budget (a zip bomb stops at the budget)."""
    capped = False
    budget = expect.limit
    with zipfile.ZipFile(path) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            extra.add(info.filename)
            lower = info.filename.lower()
            if info.is_dir() or Path(lower).suffix in _MEDIA_EXTS:
                continue
            if budget <= 0 or expect.full:
                capped = True
                continue
            target = extra if _zip_boilerplate(info.filename) else expect
            try:
                with z.open(info) as member:
                    data = member.read(min(budget, 4096))
                    known = lower.endswith(_XML_EXTS + _JSON_EXTS)
                    if not known and decode_text(data) is None:
                        continue  # a binary member: not decompressed further
                    data += member.read(max(0, budget - len(data)))
                    capped |= bool(member.read(1))
            except (RuntimeError, zipfile.BadZipFile, OSError, EOFError, NotImplementedError):
                continue  # encrypted or damaged member
            budget -= len(data)
            if lower.endswith(_XML_EXTS):
                _xml_text(_lenient(data), target, extra, attributes=False)
            elif lower.endswith(_JSON_EXTS):
                loaded = load_json(data)
                if loaded is not None and _is_notebook(loaded[1]):
                    _notebook_values(loaded[1], target, extra)
                elif loaded is not None:
                    _json_values(loaded[1], target, extra)
                else:
                    target.add(_lenient(data))
            elif (text := decode_text(data)) is not None:
                target.add(text)
    return capped


def _py_text(v: Any) -> str | None:
    if v is None or isinstance(v, bool | bytes):
        return None
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, dict | list):
        return json.dumps(v, default=str, ensure_ascii=False)
    return str(v)


def _parquet_text(path: Path, expect: _Acc, extra: _Acc) -> None:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for name in pf.schema_arrow.names:
        extra.add(name)
    flags: set[str] = set()
    for batch in pf.iter_batches(batch_size=4096):
        for col in batch.columns:
            for v in col.to_pylist():
                if isinstance(v, bool):
                    flags.add("true" if v else "false")
                elif v is None:
                    flags.add("null")
                elif (s := _py_text(v)) is not None:
                    expect.add(s)
        if expect.full:
            break
    _literals(flags, extra)


def _text_lines(text: str, expect: _Acc, extra: _Acc) -> tuple[dict[str, int], int]:
    """Plain text line by line: line-leading keys and verbatim-repeated lines (record markers) are structure, so they
    go to `extra`; the rest to `expect`. Returns (lines starting with each key, non-empty lines)."""
    lines = text.splitlines()
    counts = Counter(s for ln in lines if (s := ln.strip()))
    repeated = {s for s, n in counts.items() if n >= REPEATED_LINE and len(s) <= 80}
    keys: Counter[str] = Counter()
    seen: set[str] = set()

    def structure(part: str) -> None:
        if part not in seen:
            seen.add(part)
            extra.add(part)

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        m = _KEY_LINE.match(ln)
        if m:
            keys[m.group(1).upper()] += 1
        if s in repeated:
            structure(s)
        elif m:
            structure(ln[: m.end()].strip())
            expect.add(ln[m.end() :])
        else:
            expect.add(s)
    return dict(keys), sum(counts.values())


_TIME_COMMA = re.compile(r"(\d{1,2}:\d{2}(?::\d{2})?),(\d{1,3})\b")  # 00:00:01,000 (subtitles): not a field comma
_SENTENCE_END = (".", "!", "?", "\u2026")


def _fields(line: str, d: str) -> list[str]:
    if d in ",;":  # quoted fields may hold the delimiter
        try:
            return next(csv.reader([line], delimiter=d), [])
        except csv.Error:  # e.g. a field longer than csv.field_size_limit(): split plainly
            pass
    return line.split(d)


def _short_column(rows: list[list[str]]) -> bool:
    """Some column position holds a short value (1-20 characters: an id, date, number or code) in 80%+ of rows."""
    shorts = [sum(1 for f in rows if 1 <= len(f[k].strip()) <= 20) for k in range(len(rows[0]))]
    return any(n * 5 >= 4 * len(rows) for n in shorts)


def _delimiter(text: str) -> str | None:
    """A field delimiter with a tabular signal, or None for prose.

    Lines are stripped first (a leading tab is indentation, not an empty first field) and the commas of times such as
    `00:00:01,000` do not count. A delimiter needs 3+ lines, covering 60%+ of the non-empty lines, that split into the
    same number (2+) of fields; then:
    - tab or pipe with 3+ fields: tabular (prose almost never has a consistent count of 2+ tabs or pipes);
    - comma or semicolon with 4+ fields: tabular when some column is short (1-20 characters) in 80%+ of rows, even
      if other columns hold long sentences (descriptions, addresses);
    - otherwise (any 2-field split, or no short column): tabular only if the fields are short (median 20 characters
      or less) and fewer than half of those lines end like a sentence.
    """
    lines = [_TIME_COMMA.sub(r"\1.\2", s) for ln in text.splitlines()[:2000] if (s := ln.strip())]
    for d in ("|", "\t", ";", ","):
        split = [_fields(ln, d) for ln in lines if d in ln]
        counts = Counter(len(f) for f in split)
        if not counts:
            continue
        n, top = counts.most_common(1)[0]
        if n < 2 or top < 3 or top * 5 < 3 * len(lines):
            continue
        rows = [f for f in split if len(f) == n]
        if d in "|\t" and n >= 3:
            return d
        if d in ",;" and n >= 4 and _short_column(rows):
            return d
        sizes = sorted(len(x.strip()) for f in rows for x in f)
        sentences = sum(1 for f in rows if f[-1].rstrip().endswith(_SENTENCE_END))
        if sizes[len(sizes) // 2] <= 20 and sentences * 2 < len(rows):
            return d
    return None


def _binary_text(data: bytes, expect: _Acc, extra: _Acc) -> None:
    """Printable runs: text-like ones (16+ characters, 2+ spaces) are expected, every run of 4+ is in the universe."""
    for run in _PRINTABLE.findall(data):
        text = run.decode("ascii")
        (expect if len(run) >= 16 and run.count(b" ") >= 2 else extra).add(text)


def is_html(text: str) -> bool:
    root, _ = xml_root(text)
    return (root or "").lower() == "html" or text.lstrip()[:14].lower() == "<!doctype html"


def raw_dump(path: Path, max_chars: int) -> RawDump:
    """The file's readable text for the coverage and round-trip checks (see the module doc for each format)."""
    path = Path(path)
    size = path.stat().st_size
    head = read_head(path)
    kind = sniff_kind(head)
    expect, extra = _Acc(max_chars), _Acc(max_chars)
    capped = False
    keys: dict[str, int] = {}
    n_lines = 0
    delimiter, json_records, raw = None, 0, ""
    try:
        if kind == "zip":
            capped = _zip_text(path, expect, extra)
        elif kind == "parquet":
            _parquet_text(path, expect, extra)
        else:
            data = read_head(path, max_chars)
            capped = size > max_chars
            if kind == "xml":
                text = raw = _lenient(data)
                _xml_text(text, expect, extra, attributes=HTML_TEXT_ATTRS if is_html(text) else True)
            elif kind == "json":
                raw = _lenient(data)
                loaded = None if capped else load_json(data)
                if loaded is not None and isinstance(loaded[1], list):
                    json_records = sum(1 for v in loaded[1] if isinstance(v, dict))
                if loaded is not None and _is_notebook(loaded[1]):
                    _notebook_values(loaded[1], expect, extra)
                elif loaded is not None:
                    _json_values(loaded[1], expect, extra)
                else:
                    expect.add(_lenient(data))
            elif kind == "email":
                _email_text(data, expect, extra)
            elif kind == "text":
                raw = _lenient(data)
                keys, n_lines = _text_lines(raw, expect, extra)
                delimiter = _delimiter(raw)
            else:
                _binary_text(data, expect, extra)
    except Exception:  # noqa: BLE001 - an unreadable container: fall back to its printable bytes
        expect, extra = _Acc(max_chars), _Acc(max_chars)
        _binary_text(read_head(path, max_chars), expect, extra)
    universe = f"{expect.text()}\n{extra.text()}\n{path.name}"
    capped = capped or expect.capped or extra.capped
    return RawDump(kind, expect.text(), universe, capped, keys, n_lines, delimiter, json_records, raw)


# ---------------------------------------------------------------------------------------------------------- tokens
def canon(s: str) -> str | None:
    """A number as written -> canonical unsigned decimal text ('1,234.50' -> '1234.5', '007' -> '7')."""
    try:
        d = Decimal(s.replace(",", "").lstrip("+-"))
    except InvalidOperation:
        return None
    if not d.is_finite():
        return None
    return "0" if d == 0 else format(d.normalize(), "f")


def canon_value(v: Any) -> str | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return str(abs(v))
    if isinstance(v, float):
        return canon(repr(v))
    return None


def _date_ymd(m: re.Match) -> tuple[int, int, int] | None:
    g = m.groupdict()
    try:
        if g["y1"]:
            y, mo, d = int(g["y1"]), int(g["m1"]), int(g["d1"])
        elif g["y2"]:
            y, mo, d = int(g["y2"]), int(g["m2"]), int(g["d2"])
        elif g["y3"]:
            y, mo, d = int(g["y3"]), _MONTHS.index(g["b3"][:3].lower()) + 1, int(g["d3"])
        elif g["y4"]:
            y, mo, d = int(g["y4"]), _MONTHS.index(g["b4"][:3].lower()) + 1, int(g["d4"])
        else:
            y, mo, d = int(g["y5"]), int(g["m5"]), int(g["d5"])
            if not 1900 <= y <= 2099 or g["H5"] and _date_hms(m) is None:
                return None  # an 8-digit number, not a compact date
    except (TypeError, ValueError):
        return None
    return (y, mo, d) if 1000 <= y <= 2999 and 1 <= mo <= 12 and 1 <= d <= 31 else None


def _date_k(m: re.Match) -> int:
    """Which form of `_DATE` matched (1 ISO, 2 slashes, 3 "5 Mar 2024", 4 "Mar 5, 2024", 5 compact)."""
    return next(k for k in range(1, 6) if m.group(f"y{k}"))


def _date_hms(m: re.Match) -> tuple[int, int, int] | None:
    """The time of a date match (hour, minute, second), or None (no time, or not a valid one)."""
    k = _date_k(m)
    if k == 2 or not m.group(f"H{k}"):
        return None
    hms = int(m.group(f"H{k}")), int(m.group(f"M{k}")), int(m.group(f"S{k}") or 0)
    return hms if hms[0] <= 23 and hms[1] <= 59 and hms[2] <= 59 else None


def _date_utc(m: re.Match, ymd: tuple[int, int, int]) -> datetime | None:
    """The UTC date-time of a date match with a time and a stated non-zero numeric offset (`+01:00`, `-0500`)."""
    k = _date_k(m)
    zone = m.group(f"z{k}") if k != 2 else None
    if not zone or zone[0] not in "+-" or (hms := _date_hms(m)) is None:
        return None
    hh, mm = int(zone[1:3]), int(zone[-2:])
    offset = (1 if zone[0] == "+" else -1) * (60 * hh + mm)
    if offset == 0 or hh > 23 or mm > 59:
        return None
    try:
        return datetime(*ymd, *hms) - timedelta(minutes=offset)
    except ValueError:
        return None


def _iso(ymd: tuple[int, int, int]) -> str:
    return f"{ymd[0]:04d}-{ymd[1]:02d}-{ymd[2]:02d}"


def expected_tokens(text: str) -> dict[tuple, str]:
    """{(kind, value, parts): as written} for the dates, numbers and capitalised words of `text` (first-seen order).

    A date's `parts` are the alternatives that also cover it: the UTC day of a time with a stated offset when that
    is another day, and the number as written of a compact date (20260302). Id-like tokens (uuids, hex runs) expect
    nothing: their digit runs are not quantities.
    """
    out: dict[tuple, str] = {}

    def date(m: re.Match) -> str:
        ymd = _date_ymd(m)
        if ymd is None:
            return m.group(0)
        alts = []
        if (utc := _date_utc(m, ymd)) is not None and (day := _iso((utc.year, utc.month, utc.day))) != _iso(ymd):
            alts.append(day)
        if m.group("y5"):
            alts.append(canon(m.group(0)[:8]))
        out.setdefault(("d", _iso(ymd), tuple(alts)), m.group(0).strip())
        return " "

    rest = _DATE.sub(date, _ID.sub(" ", text))
    for m in _NUM.finditer(rest):
        raw = m.group("n")
        if (c := canon(raw)) is not None:
            parts = tuple(p for p in (canon(x) for x in raw.split(",")) if p) if "," in raw else ()
            out.setdefault(("n", c, parts), raw)
    for w in _WORD.findall(rest):
        if len(w) >= 3 and w[0].isupper():
            out.setdefault(("w", w.lower(), ()), w)
    return out


@dataclass
class TokenSets:
    dates: set[str] = field(default_factory=set)
    nums: set[str] = field(default_factory=set)
    words: set[str] = field(default_factory=set)

    def scan(self, text: str, *, utc: bool = False) -> TokenSets:
        """Lenient tokenisation (every digit run, every word of 2+ letters, every date and its parts, the hour, minute
        and second of its time). With `utc` (the file's side), also the UTC date and time of each time with a stated
        offset, so a parser that converts `09:30:00+01:00` to `08:30:00Z` is traceable (and no other time is)."""
        for m in _DATE.finditer(text):
            if (ymd := _date_ymd(m)) is not None:
                self.dates.add(_iso(ymd))
                self.nums.update(str(x) for x in ymd)
                if (hms := _date_hms(m)) is not None:
                    self.nums.update(str(x) for x in hms)
                if utc and (t := _date_utc(m, ymd)) is not None:
                    self.dates.add(_iso((t.year, t.month, t.day)))
                    self.nums.update(str(x) for x in (t.year, t.month, t.day, t.hour, t.minute, t.second))
        for x in _DIGITS.findall(text):
            if (c := canon(x)) is not None:
                self.nums.add(c)
        for m in _NUM.finditer(text):
            if "," in m.group("n") and (c := canon(m.group("n"))) is not None:
                self.nums.add(c)
        self.words.update(w.lower() for w in _WORD.findall(text) if len(w) >= 2)
        return self

    def add_epoch_parts(self) -> None:
        """Calendar parts of epoch-second/millisecond numbers, so an ISO rendering of a timestamp is traceable."""
        for c in list(self.nums):
            whole = c.split(".")[0]
            if len(whole) not in (10, 13):
                continue
            secs = float(c) / (1000 if len(whole) == 13 else 1)
            try:
                t = datetime.fromtimestamp(secs, UTC)
            except (OverflowError, OSError, ValueError):
                continue
            self.nums.update(str(x) for x in (t.year, t.month, t.day, t.hour, t.minute, t.second))

    def has(self, token: tuple) -> bool:
        kind, value, parts = token
        if kind == "d":  # parts: alternative UTC days (YYYY-MM-DD) and the compact date as a number
            return value in self.dates or any(p in (self.dates if "-" in p else self.nums) for p in parts)
        if kind == "n":
            return value in self.nums or bool(parts) and all(p in self.nums for p in parts)
        return value in self.words


def _output_strings(src: ParsedSource) -> Iterator[str]:
    if src.title:
        yield src.title
    for t in src.texts:
        yield t.text
        if t.section:
            yield t.section
    for tbl in src.tables:
        for s in (tbl.caption, tbl.sub, *(x for c in tbl.columns for x in (c.name, c.unit, c.desc))):
            if s:
                yield s
        for row in tbl.rows:
            for v in row:
                if isinstance(v, str):
                    yield v


def output_tokens(src: ParsedSource) -> TokenSets:
    tokens = TokenSets().scan("\n".join(_output_strings(src)))
    for tbl in src.tables:
        for row in tbl.rows:
            for v in row:
                if (c := canon_value(v)) is not None:
                    tokens.nums.add(c)
    return tokens


def leaf_view(src: ParsedSource, cells: dict[tuple[int, int, int], str]) -> ParsedSource:
    """`src` with each cell the normalisation serialised as JSON text (`cells`: (table, row, column) -> leaf text)
    replaced by the leaf text of its original value, for the checks that compare values with the file (coverage,
    round trip); other cells, including file text that looks like JSON, are read as they are. `src` is not modified."""
    if not cells:
        return src
    tables = []
    for ti, tbl in enumerate(src.tables):
        rows = [
            [cells.get((ti, ri, ci), v) for ci, v in enumerate(row)] if isinstance(row, list) else row
            for ri, row in enumerate(tbl.rows)
        ]
        tables.append(replace(tbl, rows=rows))
    return replace(src, tables=tables)


def _item_tokens(v: Any) -> tuple[set[str], set[str]]:
    if (c := canon_value(v)) is not None:
        return set(), {c}
    s = str(v)
    nums = {c for x in _DIGITS.findall(s) if (c := canon(x)) is not None}
    return {w.lower() for w in _WORD.findall(s) if len(w) >= 2}, nums


def _population(src: ParsedSource) -> list[tuple]:
    """Round-trip candidates: ("cell", table, row, col, value) and ("text", block, passage of SPAN_WORDS words)."""
    pop: list[tuple] = []
    for ti, tbl in enumerate(src.tables):
        for ri, row in enumerate(tbl.rows):
            for ci, v in enumerate(row):
                if v is not None and not (isinstance(v, str) and not v.strip()):
                    pop.append(("cell", ti, ri, ci, v))
    for xi, t in enumerate(src.texts):
        if t.kind == "table_text":
            continue
        words = t.text.split()
        for k in range(0, len(words), SPAN_WORDS):
            pop.append(("text", xi, " ".join(words[k : k + SPAN_WORDS])))
    return pop


def _label(item: tuple) -> str:
    if item[0] == "cell":
        return f"tables[{item[1]}].rows[{item[2]}][{item[3]}]"
    return f"texts[{item[1]}]"


def _untraced(item: tuple, universe: TokenSets) -> list[str]:
    words, nums = _item_tokens(item[-1])
    return sorted(words - universe.words) + sorted(nums - universe.nums)


_SPACE = re.compile(r"\s+")
_LETTER = r"[^\W\d_]"  # what `_WORD` tokens are made of


class JoinedText:
    """The file's text with all whitespace removed (lower case, like the token universe), built on first use: a token
    of an output value that is not a token of the file still counts as found when the file has it split by whitespace
    only, e.g. a value wrapped over two lines (`under` + line break + ` Platform`) that the parser joined
    (`underPlatform`). The occurrence must begin and end where a word (or number) of the file begins and ends, so a
    piece of a longer word does not count."""

    def __init__(self, text: str):
        self.text = text
        self._squashed: str | None = None

    def has(self, token: str) -> bool:
        if not token:
            return False
        if self._squashed is None:
            self._squashed = _SPACE.sub("", self.text).lower()
        if token not in self._squashed:
            return False
        cls = r"\d" if token[0].isdigit() else _LETTER
        pattern = rf"(?<!{cls})" + r"\s*".join(map(re.escape, token)) + rf"(?!{cls})"
        return re.search(pattern, self.text, re.IGNORECASE) is not None


def universe_tokens(dump: RawDump) -> TokenSets:
    tokens = TokenSets().scan(dump.universe, utc=True)
    tokens.add_epoch_parts()
    return tokens


def _short(v: Any, n: int = 80) -> str:
    """A value for the report: strings quoted (and cut at `n` characters), numbers as they are."""
    if not isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)[:n]
    return json.dumps(v[:n] + ("..." if len(v) > n else ""), ensure_ascii=False)


# ---------------------------------------------------------------------------------------------------------- report
@dataclass
class CheckResult:
    name: str  # one of CHECK_NAMES
    passed: bool
    detail: str
    sample: str | None = None
    examples: list[str] = field(default_factory=list)
    value: float | None = None
    raised: bool = False  # failed because `parse` raised (the writer then gets the lenient-parsing rule restated)

    def headline(self) -> str:
        """`title: detail`, plus the first concrete problems of a failed check (not the traceback of `runs`, whose
        detail already names the exception): what notes and attempt histories show."""
        out = f"{TITLES[self.name]}: {self.detail}"
        if not self.passed and self.examples and self.name != "runs":
            out += " [" + "; ".join(e.strip()[:200] for e in self.examples[:3]) + "]"
        return out

    def to_json(self) -> dict:
        return {
            "name": self.name, "passed": self.passed, "detail": self.detail, "sample": self.sample,
            "examples": self.examples[:20], "value": self.value,
        }  # fmt: skip


@dataclass
class CheckReport:
    checks: list[CheckResult] = field(default_factory=list)
    outputs: dict[str, dict] = field(default_factory=dict)  # sample path -> its (first-run) result, `warnings` off
    warnings: dict[str, list[str]] = field(default_factory=dict)  # sample path -> the result's `warnings`
    normalised: dict[str, list[str]] = field(default_factory=dict)  # sample path -> notes of the normalisation
    stderr: str = ""  # stderr tail of the first failing sample's run

    @property
    def raised(self) -> bool:
        """A check failed because `parse` raised (on the file or on its cut copy)."""
        return any(c.raised for c in self.failed())

    def only_failed(self, name: str) -> CheckResult | None:
        """The failed check when `name` is the only check that failed, else None."""
        bad = self.failed()
        return bad[0] if len(bad) == 1 and bad[0].name == name else None

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    def failed(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def summary(self) -> str:
        bad = self.failed()
        if not bad and self.checks:
            return "all checks passed"
        return "; ".join(c.headline() for c in bad)[:SUMMARY_CHARS] or "no checks ran"

    def to_text(self) -> str:
        """The report as the writer sees it on the next attempt."""
        lines = ["Check results (every check must pass):"]
        for c in self.checks:
            where = f" on {c.sample}" if c.sample else ""
            lines.append(f"- [{'PASS' if c.passed else 'FAIL'}] {TITLES[c.name]}{where}: {c.detail}")
            if not c.passed:
                lines.extend(f"    {e}" for e in c.examples[:20])
        ran = {c.name for c in self.checks}
        skipped = [TITLES[n] for n in CHECK_NAMES if n not in ran]
        if skipped and not self.passed:
            lines.append(f"Not run because an earlier check failed: {', '.join(skipped)}.")
        if self.stderr.strip():
            tail = self.stderr.strip().splitlines()[-25:]
            lines += ["Output of the parser on stderr (last lines):", *(f"    {ln[:300]}" for ln in tail)]
        return "\n".join(lines)

    def to_json(self) -> dict:
        return {"passed": self.passed, "checks": [c.to_json() for c in self.checks]}


# ---------------------------------------------------------------------------------------------------------- checks
def check_module(code: str) -> CheckResult:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return CheckResult("module", False, f"syntax error at line {e.lineno}: {e.msg}")
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse"]
    if not fns:
        return CheckResult("module", False, "the module has no top-level `def parse(path)`")
    a = fns[0].args
    if not (a.posonlyargs or a.args or a.vararg):
        return CheckResult("module", False, "parse must take the file path as its first argument")
    return CheckResult("module", True, "compiles and defines parse(path)")


def traced_run(sandbox: Sandbox, tracer: Tracer, code: str, sample: Path, purpose: str) -> RunResult:
    """One sandbox run as a `tool` span (component `parsergen`), its result normalised (`normalise_output`; the notes
    in `RunResult.normalised`): every check and the stored result see the normalised result."""
    span_input = {
        "mode": sandbox.mode, "purpose": purpose, "sample": Path(sample).name,
        "code_sha256": hashlib.sha256(code.encode()).hexdigest()[:16],
    }  # fmt: skip
    with tracer.span("parsergen", "tool", name=f"sandbox:{purpose}", input=span_input) as span:
        result = sandbox.run(code, Path(sample))
        if result.status == "ok":
            result.output, result.normalised, result.structured = normalise_output(result.output)
        out = result.to_json()
        if result.normalised:
            out["normalised"] = result.normalised
        span.set_output(out)
    return result


def _runs_result(r: RunResult, sample: str) -> CheckResult:
    if r.status == "ok":
        return CheckResult("runs", True, r.describe(), sample, value=r.seconds)
    examples = r.traceback.strip().splitlines()[-12:] if r.traceback else []
    return CheckResult("runs", False, f"parse {r.describe()}", sample, examples, r.seconds, raised=r.status == "error")


WARNINGS_KEY = "warnings"
WARNING_CHARS = 300


def split_warnings(output: Any) -> tuple[Any, list[str], list[str]]:
    """(the result without its optional top-level `warnings`, the warnings, problems with them).

    `warnings` is a list of strings (or null) a lenient parser fills with the records it skipped or only partly read.
    """
    if not isinstance(output, dict) or WARNINGS_KEY not in output:
        return output, [], []
    rest = {k: v for k, v in output.items() if k != WARNINGS_KEY}
    raw = output[WARNINGS_KEY]
    if raw is None:
        return rest, [], []
    if not isinstance(raw, list) or not all(isinstance(w, str) for w in raw):
        return rest, [], ["source: 'warnings' must be a list of strings or null"]
    return rest, [w.strip()[:WARNING_CHARS] for w in raw if w.strip()], []


def check_skipped(src: ParsedSource, warnings: list[str], settings: ParsergenSettings, sample: str) -> CheckResult:
    """Skipped or partly read records (one `warnings` entry each) against `max_skip_share` of all records: table rows,
    text blocks (not `table_text`) and the skipped ones."""
    n = len(warnings)
    rows = sum(len(t.rows) for t in src.tables)
    blocks = sum(1 for t in src.texts if t.kind != "table_text")
    if not n:
        return CheckResult("skipped", True, "no record skipped or partly read", sample, value=0.0)
    share = n / (rows + blocks + n)
    detail = (
        f"{n} record(s) skipped or partly read against {rows} table row(s) and {blocks} text block(s): {share:.0%} "
        f"(at most {settings.max_skip_share:.0%} may be)"
    )
    if share <= settings.max_skip_share:
        return CheckResult("skipped", True, detail, sample, value=share)
    detail += (
        "; the parser fails on records the file holds: fix the parsing of the records named in these warnings "
        "so that they are read (skipping is only for a genuinely malformed record)"
    )
    return CheckResult("skipped", False, detail, sample, [f"warning: {w}" for w in warnings[:10]], share)


def contract_problems(output: Any) -> tuple[ParsedSource | None, list[str]]:
    output, _, warning_problems = split_warnings(output)
    parsed, problems = parse_json(output)
    if parsed is None:
        return None, problems + warning_problems
    problems = warning_problems + validate(parsed)
    if parsed.images:
        problems.append("images: generated parsers cannot return images; return []")
    for i, t in enumerate(parsed.tables):
        if t.rids is not None and len(set(t.rids)) != len(t.rids):
            problems.append(f"table {i}: rids are not unique (leave rids null)")
    return parsed, problems


def record_keys(dump: RawDump) -> list[str]:
    """Keys of a plain-text file made of keyed records: 2+ keys each starting 3+ lines, keyed lines most of the text."""
    repeated = sorted(k for k, n in dump.keys.items() if n >= REPEATED_LINE)
    if len(repeated) < 2 or sum(dump.keys.values()) * 2 < dump.lines:
        return []
    return repeated


def echo_share(raw: str, src: ParsedSource) -> float:
    """Share of the file's non-whitespace characters that text blocks (not `table_text`) copy verbatim, line for
    line: a line echo or a whole-file echo scores about 1."""
    total = sum(1 for c in raw if not c.isspace())
    if not total:
        return 0.0
    lines = {s for ln in raw.splitlines() if (s := ln.strip())}
    copied = 0
    for t in src.texts:
        if t.kind == "table_text":
            continue
        parts = [s for ln in t.text.splitlines() if (s := ln.strip())]
        if parts and all(s in lines for s in parts):
            copied += sum(1 for c in t.text if not c.isspace())
    return min(1.0, copied / total)


ONE_ROW = "emit one row per record in a table (one column per field) instead of copying the file as text"


def check_structure(dump: RawDump, src: ParsedSource, sample: str) -> CheckResult:
    """Records must become table rows: keyed text records, JSON arrays / JSON Lines of objects, and delimited text
    copied as text instead of parsed (the plain-text fallback dressed up as a parser)."""
    rows = max((len(t.rows) for t in src.tables), default=0)
    total = sum(len(t.rows) for t in src.tables)
    keys = record_keys(dump)
    if keys:
        shown = ", ".join(f"{k} ({dump.keys[k]} lines)" for k in keys[:8])
        if rows < 2:
            detail = f"the file is made of keyed records ({shown}) but the result has no table with 2 or more rows; "
            return CheckResult("structure", False, detail + ONE_ROW, sample)
    if dump.json_records >= 2 and total == 0:
        detail = f"the file holds {dump.json_records} JSON records (objects) but the result has no table rows; "
        return CheckResult("structure", False, detail + ONE_ROW, sample)
    if (keys or dump.delimiter) and rows < 2 and (share := echo_share(dump.raw, src)) >= 0.5:
        what = f"fields delimited by {dump.delimiter!r}" if dump.delimiter else "keyed lines"
        detail = f"the file has records ({what}) but the texts copy {share:.0%} of it verbatim and no table has rows; "
        return CheckResult("structure", False, detail + ONE_ROW, sample)
    if keys:
        return CheckResult("structure", True, f"keyed records ({shown}) are in a table of {rows} rows", sample)
    if dump.json_records >= 2 or dump.delimiter:
        return CheckResult("structure", True, f"records are in tables ({total} rows)", sample)
    return CheckResult("structure", True, "no repeated records to tabulate", sample)


def check_coverage(dump: RawDump, src: ParsedSource, settings: ParsergenSettings, sample: str) -> CheckResult:
    expected = expected_tokens(dump.expect)
    if not expected:
        return CheckResult("coverage", True, "no numbers, dates or capitalised words in the file's text", sample)
    keys = list(expected)
    if len(keys) > settings.coverage_max_tokens:
        picked = set(random.Random(settings.seed).sample(range(len(keys)), settings.coverage_max_tokens))
        keys = [k for i, k in enumerate(keys) if i in picked]
    have = output_tokens(src)
    missing = [k for k in keys if not have.has(k)]
    frac = 1 - len(missing) / len(keys)
    note = " (file text capped; prefix checked)" if dump.capped else ""
    detail = (
        f"{frac:.0%} of {len(keys)} numbers, dates and capitalised words in the file appear in the result "
        f"(need {settings.min_coverage:.0%}){note}"
    )
    examples = [f"missing: {', '.join(json.dumps(expected[k], ensure_ascii=False) for k in missing[:25])}"]
    return CheckResult("coverage", frac >= settings.min_coverage, detail, sample, examples if missing else [], frac)


def check_roundtrip(dump: RawDump, src: ParsedSource, settings: ParsergenSettings, sample: str) -> CheckResult:
    if dump.capped:
        return CheckResult("roundtrip", True, "skipped: the file's text is longer than the dump cap", sample)
    pop = _population(src)
    n = settings.roundtrip_samples
    order = random.Random(settings.seed).sample(range(len(pop)), min(len(pop), 5 * n))
    picks = [pop[i] for i in order if any(_item_tokens(pop[i][-1]))][:n]
    if not picks:
        return CheckResult("roundtrip", True, "no cell values or text passages to sample", sample)
    universe = universe_tokens(dump)
    # the file's own text (keys and tags still between field values), one whitespace-free copy per check call
    joined = JoinedText(dump.raw or dump.universe)
    missing, n_joined = [], 0
    for item in picks:
        untraced = _untraced(item, universe)
        lost = [t for t in untraced if not joined.has(t)]
        n_joined += len(untraced) - len(lost)
        if lost:
            missing.append(f"{_label(item)} = {_short(item[-1])}: not in the file: {', '.join(lost[:6])}")
    found = len(picks) - len(missing)
    detail = f"{found} of {len(picks)} sampled cell values and text passages are found in the file (need all)"
    if n_joined:
        detail += f"; {n_joined} word(s) or number(s) found only joined across whitespace or line breaks"
    return CheckResult("roundtrip", not missing, detail, sample, missing, found / len(picks))


def _blank(v: Any) -> bool:
    return v is None or not str(v).strip()


# After a field name: nothing but an empty value (`name:` / `name =` / `"name": null` / `"name": ""`) up to the end of
# the line or the next field: the field is named but not stated, so it does not count.
_EMPTY_AFTER = r"(?![\"']?[ \t]*[:=][ \t]*(?:null|none|\"\"|'')?[ \t\r]*(?:[,;}\]]|$))"


def _column_key(name: str) -> str:
    return re.sub(r"[\s_-]+", "_", name.casefold().strip("_- \t\r\n"))


def label_pattern(name: str) -> re.Pattern | None:
    """A column name as a whole word of case-folded text, `_`, `-` and whitespace each matching any of them; None for a
    name with no letter or digit."""
    name = name.casefold().strip("_- \t\r\n")
    if not any(c.isalnum() for c in name):
        return None
    body = "".join(r"[\s_-]" if c in "_-" or c.isspace() else re.escape(c) for c in name)
    return re.compile(rf"(?<!\w){body}(?!\w){_EMPTY_AFTER}", re.MULTILINE)


def check_empty_columns(dump: RawDump, src: ParsedSource, settings: ParsergenSettings, sample: str) -> CheckResult:
    """A declared column with no value in any row of a table of `empty_column_min_rows`+ rows, whose name the file
    states about once per record (see the module docstring, item 5b): the parser declared the field and extracted
    nothing."""
    filled: dict[str, set[int]] = {}  # column name (normalised) -> tables where that column has a value
    for ti, tbl in enumerate(src.tables):
        for ci, col in enumerate(tbl.columns):
            if any(ci < len(row) and not _blank(row[ci]) for row in tbl.rows):
                filled.setdefault(_column_key(col.name), set()).add(ti)
    text: str | None = None
    bad: list[tuple[int, str, int, int, float]] = []  # (table, column, rows, name occurrences, needed)
    quiet = elsewhere = 0
    for ti, tbl in enumerate(src.tables):
        n = len(tbl.rows)
        if n < settings.empty_column_min_rows:
            continue
        for ci, col in enumerate(tbl.columns):
            if ti in (tables := filled.get(_column_key(col.name), set())):
                continue
            if tables:  # another table has this field filled: the file's occurrences of the name may be its records
                elsewhere += 1
                continue
            need = max(3.0, settings.empty_column_label_share * n)
            k = 0
            if (pattern := label_pattern(col.name)) is not None:
                if text is None:  # built once per call, and only for an all-empty column
                    text = (dump.raw or dump.universe).casefold()
                k = sum(1 for _ in pattern.finditer(text))
            if k >= need:
                bad.append((ti, col.name, n, k, need))
            else:
                quiet += 1
    note = " (file text capped; its prefix counted)" if dump.capped and (bad or quiet) else ""
    if bad:
        ti, name, n, k, _ = bad[0]
        more = f" ({len(bad) - 1} more column(s) likewise)" if len(bad) > 1 else ""
        detail = (
            f"column {name!r} of tables[{ti}] is empty in all {n} rows although its name occurs {k} times in the "
            f"file{more}{note}: the file states this field for its records but the parser extracted nothing; extract "
            "the column's values from the file, or drop the column"
        )
        examples = [
            f"tables[{t}] column {c!r}: empty in all {r} rows; its name occurs {m} times in the file (from {x:g} on "
            "it counts as a field stated per record)"
            for t, c, r, m, x in bad
        ]
        return CheckResult("empty_columns", False, detail, sample, examples, float(len(bad)))
    if quiet or elsewhere:
        parts = [f"{quiet} whose names do not recur in the file (optional fields){note}"] if quiet else []
        parts += [f"{elsewhere} filled in another table under the same name"] if elsewhere else []
        detail = f"column(s) empty in every row: {'; '.join(parts)}"
        return CheckResult("empty_columns", True, detail, sample, value=0.0)
    return CheckResult("empty_columns", True, "no declared column is empty in every row", sample, value=0.0)


def _first_difference(a: Any, b: Any, path: str = "result") -> str:
    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                return f"{path}.{k}: present in one run only"
            if d := _first_difference(a[k], b[k], f"{path}.{k}"):
                return d
        return ""
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} vs {len(b)} items"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            if d := _first_difference(x, y, f"{path}[{i}]"):
                return d
        return ""
    return "" if a == b else f"{path}: {_short(a, 60)} vs {_short(b, 60)}"


def check_idempotence(first: RunResult, second: RunResult, sample: str) -> CheckResult:
    if second.status != "ok":
        return CheckResult("idempotence", False, f"the second run {second.describe()}", sample)
    if json.dumps(first.output, sort_keys=True) == json.dumps(second.output, sort_keys=True):
        return CheckResult("idempotence", True, "two runs gave identical results", sample)
    try:
        where = _first_difference(first.output, second.output)
    except RecursionError:
        where = "(nested too deeply to locate)"
    return CheckResult("idempotence", False, f"two runs gave different results; first difference: {where}", sample)


def is_empty(output: Any) -> bool:
    """No non-blank text, no table rows and no images (judged leniently on the raw result)."""
    if not isinstance(output, dict):
        return False
    if output.get("images"):
        return False
    for t in output.get("texts") or []:
        if not isinstance(t, dict) or str(t.get("text") or "").strip():
            return False
    for t in output.get("tables") or []:
        if not isinstance(t, dict) or t.get("rows"):
            return False
    return True


def _last_line(text: str) -> str:
    for ln in reversed(text.splitlines()):
        if ln.strip():
            return ln.strip()
    return ""


def end_marker(full: Path, cut: Path, max_bytes: int) -> str | None:
    """The full file's closing line when it is an end marker the cut copy lacks (so the cut copy is truncated).

    A marker is a short last line that looks like one (`END`, `EOF`, `END:VCARD`, `END OF DATA`, `</html>`, `---`,
    `===`, `$$$$`), or a line of ASCII punctuation only (`//`, `%%`, `~~~`) that also closes earlier records (it occurs
    `REPEATED_LINE` times or more). A repeated line with words or digits (a sign-off, a subtitle, a repeated row) is
    content, not a marker.
    """
    with open(full, "rb") as f:
        f.seek(max(0, full.stat().st_size - 4096))
        last = _last_line(_lenient(f.read()))
    if not last or len(last) > 40:
        return None
    marker = _END_LINE.fullmatch(last) is not None
    if not marker and all(c in string.punctuation for c in last) and full.stat().st_size <= max_bytes:
        marker = sum(1 for ln in _lenient(full.read_bytes()).splitlines() if ln.strip() == last) >= REPEATED_LINE
    if not marker:
        return None
    return None if _last_line(_lenient(cut.read_bytes()[-4096:])) == last else last


def _rows_of(output: Any) -> Iterator[tuple[str, list]]:
    for i, t in enumerate(output.get("tables") or [] if isinstance(output, dict) else []):
        for j, row in enumerate(t.get("rows") or [] if isinstance(t, dict) else []):
            yield f"tables[{i}].rows[{j}]", row


def _texts_of(output: Any) -> Iterator[tuple[str, str]]:
    for i, t in enumerate(output.get("texts") or [] if isinstance(output, dict) else []):
        text = t.get("text") if isinstance(t, dict) and t.get("kind") != "table_text" else None
        if isinstance(text, str) and text.strip():
            yield f"texts[{i}]", text


def _prefix_cell(cut: Any, full: Any) -> bool:
    """A cell of a record cut short: equal, null (not reached), a string prefix, or a number whose digits begin the
    full number's (1 of 15, -0 of -0.4, 6.0 read from "-6." of -6.1)."""
    if cut is None or cut == full:
        return True
    if isinstance(cut, str) and isinstance(full, str):
        return full.startswith(cut.removesuffix(REPLACEMENT))  # a lenient decode of a cut character
    c, f = canon_value(cut), canon_value(full)
    return c is not None and f is not None and f.startswith(c)


def _cut_shape(row: list) -> bool:
    """A record cut short has at least one value, and its nulls (fields not reached) come after its values."""
    filled = [c is not None for c in row]
    return any(filled) and filled == sorted(filled, reverse=True)


def not_in_full(
    cut_output: Any, full_output: Any, *, cut_last_record: bool, cut_cells: dict | None = None,
    full_cells: dict | None = None,
) -> list[str]:  # fmt: skip
    """What the result for the cut copy has that the full file's result does not.

    Every row must be a row of the full result and every text one of its texts. With `cut_last_record` (the malformed
    check: a lenient parser may partly read the record the cut went through), the last row of a table may be a
    field-wise prefix of a full-result row (once per result), and a text may be the beginning of a full-result text.
    A cell the normalisation serialised as JSON text in both results (`cut_cells` / `full_cells`, (table, row, column)
    -> leaf text) is compared by its leaf text, since the JSON text of a cut value is no prefix of the full one's.
    """
    cut_cells, full_cells = cut_cells or {}, full_cells or {}
    full_list = [
        (ti, ri, row)
        for ti, t in enumerate(full_output.get("tables") or [] if isinstance(full_output, dict) else [])
        for ri, row in enumerate(t.get("rows") or [] if isinstance(t, dict) else [])
        if isinstance(row, list)
    ]
    full_rows = {json.dumps(row, sort_keys=True) for _, _, row in full_list}

    def prefix_of(i: int, j: int, row: list, fi: int, fj: int, full: list) -> bool:
        return len(full) == len(row) and all(
            _prefix_cell(cut_cells[(i, j, k)], full_cells[(fi, fj, k)])
            if (i, j, k) in cut_cells and (fi, fj, k) in full_cells
            else _prefix_cell(c, f)
            for k, (c, f) in enumerate(zip(row, full, strict=True))
        )

    full_texts = [t for _, t in _texts_of(full_output)]
    exact = set(full_texts)
    problems, used = [], False
    tables = cut_output.get("tables") or [] if isinstance(cut_output, dict) else []
    for i, t in enumerate(tables):
        rows = t.get("rows") or [] if isinstance(t, dict) else []
        for j, row in enumerate(rows):
            if json.dumps(row, sort_keys=True) in full_rows:
                continue
            last = j == len(rows) - 1 and isinstance(row, list)
            if cut_last_record and last and not used and _cut_shape(row):
                if any(prefix_of(i, j, row, fi, fj, f) for fi, fj, f in full_list):
                    used = True
                    continue
                problems.append(
                    f"tables[{i}].rows[{j}] = {_short(row, 120)}: not a row of the full file's result, and not its "
                    "beginning either (a cut last record may only lack the end of its values)"
                )
            else:
                problems.append(f"tables[{i}].rows[{j}] = {_short(row, 120)}: not a row of the full file's result")
    for where, text in _texts_of(cut_output):
        head = text.removesuffix(REPLACEMENT)  # a lenient decode of a character the cut went through
        if text in exact or (cut_last_record and any(t.startswith(head) for t in full_texts)):
            continue
        what = "neither a text of the full file's result nor its beginning" if cut_last_record else (
            "not a complete text of the full file's result"
        )  # fmt: skip
        problems.append(f"{where} = {_short(text)}: {what}")
        if len(problems) >= 20:
            break
    return problems


LENIENT_KINDS = ("text", "email")  # kinds whose parser must not raise on a cut copy (lenient-parsing contract)
REPLACEMENT = "\ufffd"  # what a lenient decode (errors="replace") makes of an incomplete UTF-8 character


def char_boundary(path: Path, cut: int) -> int:
    """`cut` moved back so the file's first `cut` bytes do not end inside a UTF-8 multi-byte character (the byte at
    the cut is then no continuation byte); at most 3 bytes back, never below 1."""
    start = max(0, cut - 3)
    with open(path, "rb") as f:
        f.seek(start)
        window = f.read(cut - start + 1)
    back = 0
    while (
        cut - back > 1 and back < 3 and cut - back - start < len(window) and window[cut - back - start] & 0xC0 == 0x80
    ):
        back += 1
    return cut - back


def check_malformed(
    sandbox: Sandbox, tracer: Tracer, code: str, sample: Path, settings: ParsergenSettings, full_output: dict,
    full_cells: dict | None = None,
) -> CheckResult:  # fmt: skip
    """The cut-copy check of the lenient-parsing contract (see the module docstring, item 7). `full_cells`: the cells
    of the full result that the normalisation serialised (`RunResult.structured`)."""
    sample = Path(sample)
    size = sample.stat().st_size
    if size < 2:
        return CheckResult("malformed", True, "skipped: the file is too small to cut", sample.name)
    cut = max(1, int(size * settings.truncate_fraction))
    kind = sniff_kind(read_head(sample))
    if kind in LENIENT_KINDS:  # cut text between characters: a split character is no malformed record
        cut = char_boundary(sample, cut)
    what = f"a copy cut to its first {cut} of {size} bytes"
    tmp = Path(tempfile.mkdtemp(prefix="omnirag-pg-cut-"))
    try:
        tmp.chmod(0o755)
        short = tmp / sample.name
        with open(sample, "rb") as src, open(short, "wb") as dst:
            remaining = cut
            while remaining and (block := src.read(min(remaining, 1 << 20))):
                dst.write(block)
                remaining -= len(block)
        short.chmod(0o644)
        r = traced_run(sandbox, tracer, code, short, "malformed")
        if r.status == "error" and kind in LENIENT_KINDS:
            detail = (
                f"raised {r.error_type} on {what}: {r.error}; a cut-off ending or a malformed record must not make "
                "parse raise: return the complete records before the cut (the cut one skipped or partly read) and "
                "note what was skipped in `warnings`"
            )
            examples = r.traceback.strip().splitlines()[-12:] if r.traceback else []
            return CheckResult("malformed", False, detail, sample.name, examples, raised=True)
        if r.status == "error":
            detail = f"raised {r.error_type} on {what} (kind {kind}: a cut copy may be unreadable)"
            return CheckResult("malformed", True, detail, sample.name)
        if r.status != "ok":
            return CheckResult("malformed", False, f"on {what} parse {r.describe()}", sample.name)
        output, _, _ = split_warnings(r.output)
        if is_empty(output):
            return CheckResult("malformed", True, f"returned an empty result for {what}", sample.name)
        marker = None
        if kind in ("text", "xml", "email"):
            marker = end_marker(sample, short, settings.dump_max_chars)
        parsed, problems = contract_problems(r.output)
        if parsed is None:
            return CheckResult("malformed", False, f"returned a malformed result for {what}", sample.name, problems)
        partial = not_in_full(output, full_output, cut_last_record=True, cut_cells=r.structured,
                              full_cells=full_cells)  # fmt: skip
        if partial:
            detail = (
                f"returned content for {what} that the full file's result does not have: whole records only, plus at "
                "most a last record cut short (its values the beginnings of the real ones), never changed or "
                "invented values; notes on skipped records belong in `warnings`, not in texts or tables"
            )
            if marker:
                detail += f" (the cut copy lacks the file's end marker {marker!r})"
            return CheckResult("malformed", False, detail, sample.name, partial[:10])
        detail = f"returned whole records (the last possibly cut short) and leading texts of the full result for {what}"
        if marker:
            detail += f" (its end marker {marker!r} is missing)"
        return CheckResult("malformed", True, detail, sample.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_checks(
    sandbox: Sandbox, code: str, samples: list[Path], settings: ParsergenSettings, tracer: Tracer, *, full: bool = True
) -> CheckReport:
    """All checks on every sample. `full=False` (re-checking a registered parser on a new file) skips idempotence and
    the malformed-input run, which are properties of the code already established when it was accepted."""
    report = CheckReport()
    module = check_module(code)
    report.checks.append(module)
    if not module.passed:
        return report
    for sample in map(Path, samples):
        name = sample.name
        first = traced_run(sandbox, tracer, code, sample, "parse" if full else "reuse")
        report.checks.append(_runs_result(first, name))
        if first.status != "ok":
            report.stderr = report.stderr or first.stderr_tail
            continue
        output, warnings, _ = split_warnings(first.output)
        report.outputs[str(sample)] = output
        report.warnings[str(sample)] = warnings
        report.normalised[str(sample)] = first.normalised
        parsed, problems = contract_problems(first.output)
        detail = f"{len(problems)} problem(s), first: {problems[0]}" if problems else "valid"
        report.checks.append(CheckResult("contract", not problems, detail, name, problems[:15]))
        if parsed is not None and not problems:
            report.checks.append(check_skipped(parsed, warnings, settings, name))
            dump = raw_dump(sample, settings.dump_max_chars)
            report.checks.append(check_structure(dump, parsed, name))
            values = leaf_view(parsed, first.structured)  # structured cells: their strings and numbers, not JSON text
            report.checks.append(check_coverage(dump, values, settings, name))
            report.checks.append(check_roundtrip(dump, values, settings, name))
            report.checks.append(check_empty_columns(dump, parsed, settings, name))
        if full:
            second = traced_run(sandbox, tracer, code, sample, "idempotence")
            report.checks.append(check_idempotence(first, second, name))
            report.checks.append(check_malformed(sandbox, tracer, code, sample, settings, output, first.structured))
        if not report.passed:
            report.stderr = report.stderr or first.stderr_tail
    return report
