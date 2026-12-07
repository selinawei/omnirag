"""Hand-written reference parsers of the all-format and dev formats, emitting the ingestion contract (`ParsedSource`).

They read the corpus files only (never the generator), so the gold answers recomputed from their output are an
independent check of the generator's facts, and their output is the reference that generated parsers are scored
against (`accuracy.extraction_accuracy`, controller ruling S3). They extract what the file says, not derived values:
times stay as written (an RFC 2822 email date becomes ISO 8601 with its offset), quantities keep their units, and
child records are linked by keys that occur in the file (a workout's start date, a message id, a contact's name)
rather than by invented row numbers, so the output also passes parser generation's round-trip check.

Tables per format (`sub` names; a corpus-level table of the same `sub` has the same columns in every file):

- gpx: `tracks(track, name, type)`, `trackpoints(track, segment, lat, lon, ele, time, hr, cad)`, `waypoints(...)`;
- slack (export zip): `users`, `channels`, `messages(channel, day, ts, user, subtype, text, thread_ts,
  parent_user_id, reply_count, bot_id, username, client_msg_id, block_ids)`, `reactions(channel, ts, name, user)`,
  `integration_logs`;
- health (export.xml): `me`, `records` (metadata entries folded into a `metadata` column), `workouts`,
  `workout_metadata`, `workout_statistics`, `workout_routes` (children linked by `workout_start`, the workout's
  startDate), `activity_summaries`;
- parquet: one table named after the file, columns and types from the schema (timestamps as ISO text);
- pptx: one table per slide table (`slide<n>_table<k>`, header row = column names, caption = slide title); a text
  block per slide (title + body, `page` = slide number) and per speaker-notes page;
- epub: a text block per spine document (`page` = chapter number in reading order, `section` = its heading); one
  table per HTML table (`chapter<n>_table<k>`);
- ipynb: a text block per cell source and per text output (`page` = cell number), one table per HTML table output
  (`cell<n>_output<k>`; its text/plain twin is then not repeated as text);
- eml: `messages(message_id, date, from_name, from_address, to, cc, subject, in_reply_to, references)`,
  `attachments(message_id, ...)`, one table per HTML table in a body and per CSV attachment; a text block per message body (`page` =
  message number) and per digest wrapper part. A MIME digest yields one row per enclosed message;
- ics: `calendar(property, value)`, `timezones`, `events` (DTSTART/DTEND as written plus TZID),
  `attendees(uid, ...)`;
  vcf: `contacts`, `phones(fn, ...)`, `emails(fn, ...)`; srt: `cues(cue, start, end, text)` (times as written);
  bib: `entries`.

The dev-format parsers are strict: a structurally broken file raises `MalformedFileError` (the dev corpora contain
one such file per format on purpose).
"""

from __future__ import annotations

import csv
import email
import email.policy
import io
import json
import re
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from email.message import EmailMessage
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from typing import Any
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

from omnirag.ingest.contract import ParsedSource, ParsedTable, ParsedText
from omnirag.store.schema import ColumnSpec


class MalformedFileError(ValueError):
    """The file is structurally broken (strict dev-format parsers)."""


Col = tuple  # (name, type[, unit[, desc]])


def _table(sub: str, origin: str, cols: list[Col], rows: list[list], caption: str | None = None) -> ParsedTable:
    return ParsedTable(sub, origin, [ColumnSpec(*c) for c in cols], rows, None, caption)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _text(el: ET.Element | None) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def _child(el: ET.Element, name: str) -> ET.Element | None:
    return next((c for c in el if _local(c.tag) == name), None)


def _num(s: str) -> int | float | None:
    t = s.strip().replace(",", "").removeprefix("+").removesuffix("%").strip()
    if not t:
        return None
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        return None


def _unique(names: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for j, raw in enumerate(names):
        name = " ".join(raw.split()) or ("index" if j == 0 else f"column_{j + 1}")
        base, k = name, 2
        while name.lower() in seen:
            name, k = f"{base}_{k}", k + 1
        seen.add(name.lower())
        out.append(name)
    return out


def typed_table(sub: str, origin: str, header: list[str], rows: list[list[str]], caption: str | None = None
                ) -> ParsedTable:  # fmt: skip
    """A table of strings with per-column types: INTEGER / REAL when every non-empty cell is a number
    (thousands separators, a leading '+' and a trailing '%' allowed), else TEXT; empty cells become null."""
    width = len(header)
    rows = [(r + [""] * width)[:width] for r in rows]
    cols, out_cols = _unique(header), []
    converted = [list(r) for r in rows]
    for j, name in enumerate(cols):
        cells = [r[j].strip() for r in rows]
        nums = [_num(c) for c in cells if c]
        if nums and all(n is not None for n in nums):
            kind = "INTEGER" if all(isinstance(n, int) for n in nums) else "REAL"
            for i, c in enumerate(cells):
                v = _num(c) if c else None
                converted[i][j] = float(v) if kind == "REAL" and v is not None else v
        else:
            kind = "TEXT"
            for i, c in enumerate(cells):
                converted[i][j] = c or None
        out_cols.append((name, kind))
    return _table(sub, origin, out_cols, converted, caption)


class _HtmlTables(HTMLParser):
    """Tables and the visible text of an HTML/XHTML fragment.

    A table is {"caption", "rows": [[cells, header_row]]}; a row is a header row when it is inside <thead> or has
    only <th> cells (a pandas index cell is a <th> in a row of <td>, so such rows are body rows).
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[dict[str, Any]] = []
        self.text: list[str] = []
        self._open: list[dict[str, Any]] = []
        self._cell: list[str] | None = None
        self._caption: list[str] | None = None
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in ("style", "script"):
            self._skip += 1
        elif tag == "table":
            self._open.append({"caption": None, "rows": [], "in_head": False})
        elif self._open:
            t = self._open[-1]
            if tag == "thead":
                t["in_head"] = True
            elif tag == "tr":
                t["rows"].append([[], t["in_head"], True])
            elif tag in ("td", "th"):
                self._cell = []
                if tag == "td" and t["rows"]:
                    t["rows"][-1][2] = False
            elif tag == "caption":
                self._caption = []
        if tag in ("br", "p", "div", "tr", "li", "h1", "h2", "h3"):
            self.text.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("style", "script"):
            self._skip = max(0, self._skip - 1)
        elif tag == "table" and self._open:
            self.tables.append(self._open.pop())
        elif self._open:
            t = self._open[-1]
            if tag in ("td", "th") and self._cell is not None:
                if t["rows"]:
                    t["rows"][-1][0].append(" ".join("".join(self._cell).split()))
                self._cell = None
            elif tag == "thead":
                t["in_head"] = False
            elif tag == "caption" and self._caption is not None:
                t["caption"] = " ".join("".join(self._caption).split())
                self._caption = None
        if tag in ("p", "div", "tr", "table", "h1", "h2", "h3", "li"):
            self.text.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._cell is not None:
            self._cell.append(data)
            self.text.append(data + " ")
        elif self._caption is not None:
            self._caption.append(data)
            self.text.append(data)
        else:
            self.text.append(data)


def html_tables(markup: str) -> tuple[list[tuple[str | None, list[str], list[list[str]]]], str]:
    """([(caption, header, rows)], visible text) of an HTML fragment.

    The header is the last of the leading header rows (else the first row); the remaining rows are the body.
    """
    p = _HtmlTables()
    p.feed(markup)
    p.close()
    out = []
    for t in p.tables:
        rows = [r for r in t["rows"] if r[0]]
        if not rows:
            continue
        n_head = 0
        while n_head < len(rows) and (rows[n_head][1] or rows[n_head][2]):
            n_head += 1
        n_head = max(1, n_head)
        out.append((t["caption"], rows[n_head - 1][0], [r[0] for r in rows[n_head:]]))
    lines = [" ".join(ln.split()) for ln in "".join(p.text).split("\n")]
    return out, "\n".join(ln for ln in lines if ln)


# ================================================================================================================ GPX
def parse_gpx(path: Path) -> ParsedSource:
    root = ET.parse(path).getroot()
    meta: dict[str, Any] = {"creator": root.get("creator"), "version": root.get("version")}
    title = None
    if (md := _child(root, "metadata")) is not None:
        title = _text(_child(md, "name")) or None
        author = _child(md, "author")
        meta["author"] = _text(_child(author, "name")) if author is not None else None
        meta["time"] = _text(_child(md, "time")) or None

    def fnum(el: ET.Element | None) -> float | None:
        return float(_text(el)) if el is not None and _text(el) else None

    tracks, points, waypoints = [], [], []
    for el in root:
        name = _local(el.tag)
        if name == "wpt":
            waypoints.append([_text(_child(el, "name")) or None, float(el.get("lat")), float(el.get("lon")),
                              fnum(_child(el, "ele")), _text(_child(el, "time")) or None,
                              _text(_child(el, "sym")) or None, _text(_child(el, "type")) or None,
                              _text(_child(el, "desc")) or None])  # fmt: skip
        elif name == "trk":
            k = len(tracks) + 1
            tracks.append([k, _text(_child(el, "name")) or None, _text(_child(el, "type")) or None,
                           _text(_child(el, "desc")) or None])  # fmt: skip
            segments = [s for s in el if _local(s.tag) == "trkseg"]
            for si, seg in enumerate(segments, start=1):
                for pt in seg:
                    if _local(pt.tag) != "trkpt":
                        continue
                    hr = cad = None
                    if (ext := _child(pt, "extensions")) is not None:
                        for x in ext.iter():
                            if _local(x.tag) == "hr" and x.text:
                                hr = int(x.text)
                            elif _local(x.tag) == "cad" and x.text:
                                cad = int(x.text)
                    points.append([k, si, float(pt.get("lat")), float(pt.get("lon")), fnum(_child(pt, "ele")),
                                   _text(_child(pt, "time")) or None, hr, cad])  # fmt: skip
    tables = [
        _table("tracks", "trk", [("track", "INTEGER", None, "1-based track number in the file"), ("name", "TEXT"),
                                 ("type", "TEXT"), ("description", "TEXT")], tracks),
        _table("trackpoints", "trk/trkseg/trkpt", [
            ("track", "INTEGER", None, "track number"), ("segment", "INTEGER", None, "1-based segment number"),
            ("lat", "REAL", "deg"), ("lon", "REAL", "deg"), ("ele", "REAL", "m"), ("time", "TEXT", None, "UTC"),
            ("hr", "INTEGER", "bpm"), ("cad", "INTEGER", "rpm")], points),
        _table("waypoints", "wpt", [("name", "TEXT"), ("lat", "REAL", "deg"), ("lon", "REAL", "deg"),
                                    ("ele", "REAL", "m"), ("time", "TEXT"), ("sym", "TEXT"), ("type", "TEXT"),
                                    ("description", "TEXT")], waypoints),
    ]  # fmt: skip
    return ParsedSource("gpx", title, tables, [], [], meta)


# ============================================================================================================== Slack
def parse_slack_export(path: Path) -> ParsedSource:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        users = json.loads(z.read("users.json"))
        channels = json.loads(z.read("channels.json"))
        logs = json.loads(z.read("integration_logs.json")) if "integration_logs.json" in names else []
        days = sorted(n for n in names if re.fullmatch(r"[^/]+/\d{4}-\d{2}-\d{2}\.json", n))
        messages, reactions = [], []
        for n in days:
            channel, day = n.split("/")[0], n.split("/")[1][:-5]
            for m in json.loads(z.read(n)):
                blocks = ",".join(b.get("block_id", "") for b in m.get("blocks") or []) or None
                messages.append([channel, day, m.get("ts"), m.get("user"), m.get("subtype"), m.get("text"),
                                 m.get("thread_ts"), m.get("parent_user_id"), m.get("reply_count"), m.get("bot_id"),
                                 m.get("username"), m.get("client_msg_id"), blocks])  # fmt: skip
                for r in m.get("reactions") or []:
                    reactions += [[channel, m.get("ts"), r.get("name"), u] for u in r.get("users") or []]
    user_rows = [[u["id"], u.get("team_id"), u.get("name"), u.get("real_name") or u.get("profile", {}).get("real_name"),
                  u.get("profile", {}).get("display_name") or None, u.get("profile", {}).get("title") or None,
                  u.get("tz"), u.get("tz_label"), u.get("tz_offset"), u.get("color"), u.get("updated"),
                  int(bool(u.get("is_bot"))), int(bool(u.get("deleted")))] for u in users]  # fmt: skip
    log_rows = [[x.get("service_id"), x.get("service_type"), x.get("user_id"), x.get("user_name"), x.get("date"),
                 x.get("change_type"), x.get("scope"), x.get("bot_id"), x.get("reason")] for x in logs]  # fmt: skip
    channel_rows = [[c["id"], c["name"], c.get("created"), c.get("creator"), int(bool(c.get("is_archived"))),
                     (c.get("topic") or {}).get("value") or None, (c.get("purpose") or {}).get("value") or None,
                     ",".join(c.get("members") or [])] for c in channels]  # fmt: skip
    tables = [
        _table("users", "users.json", [("id", "TEXT"), ("team_id", "TEXT"), ("name", "TEXT"), ("real_name", "TEXT"),
                                       ("display_name", "TEXT"), ("title", "TEXT"), ("tz", "TEXT"),
                                       ("tz_label", "TEXT"), ("tz_offset", "INTEGER", "s"), ("color", "TEXT"),
                                       ("updated", "INTEGER", "unix s"), ("is_bot", "INTEGER"),
                                       ("deleted", "INTEGER")], user_rows),
        _table("channels", "channels.json", [("id", "TEXT"), ("name", "TEXT"), ("created", "INTEGER", "unix s"),
                                             ("creator", "TEXT"), ("is_archived", "INTEGER"), ("topic", "TEXT"),
                                             ("purpose", "TEXT"), ("members", "TEXT", None, "comma-separated user ids")],
               channel_rows),
        _table("messages", "<channel>/<day>.json", [
            ("channel", "TEXT"), ("day", "TEXT", None, "from the file name"), ("ts", "TEXT", "unix s"),
            ("user", "TEXT", None, "user id"), ("subtype", "TEXT"), ("text", "TEXT"), ("thread_ts", "TEXT"),
            ("parent_user_id", "TEXT"), ("reply_count", "INTEGER"), ("bot_id", "TEXT"), ("username", "TEXT"),
            ("client_msg_id", "TEXT"), ("block_ids", "TEXT")], messages),
        _table("reactions", "<channel>/<day>.json reactions", [("channel", "TEXT"), ("ts", "TEXT"), ("name", "TEXT"),
                                                                 ("user", "TEXT")], reactions),
        _table("integration_logs", "integration_logs.json", [
            ("service_id", "TEXT"), ("service_type", "TEXT"), ("user_id", "TEXT"), ("user_name", "TEXT"),
            ("date", "TEXT", "unix s"), ("change_type", "TEXT"), ("scope", "TEXT"), ("bot_id", "TEXT"),
            ("reason", "TEXT")], log_rows),
    ]  # fmt: skip
    return ParsedSource("slack_export", Path(path).stem, tables, [], [], {"members": len(names)})


# ======================================================================================================= Apple Health
_RECORD_ATTRS = ("type", "sourceName", "sourceVersion", "device", "unit", "creationDate", "startDate", "endDate", "value")
_WORKOUT_ATTRS = ("workoutActivityType", "duration", "durationUnit", "sourceName", "sourceVersion", "device",
                  "creationDate", "startDate", "endDate")  # fmt: skip
_STAT_ATTRS = ("type", "startDate", "endDate", "average", "minimum", "maximum", "sum", "unit")
_SUMMARY_ATTRS = ("dateComponents", "activeEnergyBurned", "activeEnergyBurnedGoal", "activeEnergyBurnedUnit",
                  "appleMoveTime", "appleMoveTimeGoal", "appleExerciseTime", "appleExerciseTimeGoal",
                  "appleStandHours", "appleStandHoursGoal")  # fmt: skip


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _f(v: str | None) -> float | None:
    return None if v is None or v == "" else float(v)


def parse_apple_health(path: Path) -> ParsedSource:
    root = ET.parse(path).getroot()
    meta: dict[str, Any] = {"locale": root.get("locale")}
    me_cols: list[str] = []
    me_row: list = []
    records, workouts, w_meta, stats, routes, summaries = [], [], [], [], [], []
    for el in root:
        tag = el.tag
        if tag == "ExportDate":
            meta["export_date"] = el.get("value")
        elif tag == "Me":
            me_cols = list(el.attrib)
            me_row = [el.get(k) for k in me_cols]
        elif tag == "Record":
            entries = [f"{m.get('key')}={m.get('value')}" for m in el if m.tag == "MetadataEntry"]
            records.append([*(el.get(a) for a in _RECORD_ATTRS), "; ".join(entries) or None])
        elif tag == "Workout":
            row = [el.get(a) for a in _WORKOUT_ATTRS]
            row[1] = _f(row[1])
            workouts.append(row)
            key = el.get("startDate")  # children are linked to their workout by its start date (unique per person)
            for c in el:
                if c.tag == "MetadataEntry":
                    w_meta.append([key, c.get("key"), c.get("value")])
                elif c.tag == "WorkoutStatistics":
                    st = [c.get(a) for a in _STAT_ATTRS]
                    stats.append([key, *st[:3], *(_f(x) for x in st[3:7]), st[7]])
                elif c.tag == "WorkoutRoute":
                    ref = next((x for x in c.iter("FileReference")), None)
                    routes.append([key, c.get("startDate"), c.get("endDate"),
                                   ref.get("path") if ref is not None else None])  # fmt: skip
        elif tag == "ActivitySummary":
            row = [el.get(a) for a in _SUMMARY_ATTRS]
            summaries.append([row[0], _f(row[1]), _f(row[2]), row[3], *(_f(x) for x in row[4:])])
    text = "date as written: YYYY-MM-DD HH:MM:SS +ZZZZ (local time and its UTC offset)"
    tables = [
        _table("me", "Me", [(_snake(c.removeprefix("HKCharacteristicTypeIdentifier")), "TEXT") for c in me_cols],
               [me_row] if me_row else []),
        _table("records", "Record", [(_snake(a), "TEXT", None, text if a.endswith("Date") else None)
                                     for a in _RECORD_ATTRS] + [("metadata", "TEXT", None, "key=value; ...")],
               records),
        _table("workouts", "Workout", [(_snake(a), "REAL" if a == "duration" else "TEXT") for a in _WORKOUT_ATTRS],
               workouts),
        _table("workout_metadata", "Workout/MetadataEntry", [("workout_start", "TEXT", None, "the workout's startDate"),
                                                              ("key", "TEXT"), ("value", "TEXT")], w_meta),
        _table("workout_statistics", "Workout/WorkoutStatistics", [("workout_start", "TEXT")]
               + [(_snake(a), "REAL" if a in ("average", "minimum", "maximum", "sum") else "TEXT")
                  for a in _STAT_ATTRS], stats),
        _table("workout_routes", "Workout/WorkoutRoute", [("workout_start", "TEXT"), ("start_date", "TEXT"),
                                                           ("end_date", "TEXT"), ("file_path", "TEXT")], routes),
        _table("activity_summaries", "ActivitySummary",
               [("date_components", "TEXT")] + [(_snake(a), "TEXT" if a.endswith("Unit") else "REAL")
                                                for a in _SUMMARY_ATTRS[1:]], summaries),
    ]  # fmt: skip
    tables = [t for t in tables if t.columns]
    return ParsedSource("apple_health_export", "Apple Health export", tables, [], [], meta)


# ============================================================================================================ Parquet
def parse_parquet(path: Path) -> ParsedSource:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    cols, converters = [], []
    for f in table.schema:
        t = f.type
        if pa.types.is_integer(t) or pa.types.is_boolean(t):
            cols.append((f.name, "INTEGER"))
            converters.append(lambda v: None if v is None else int(v))
        elif pa.types.is_floating(t) or pa.types.is_decimal(t):
            cols.append((f.name, "REAL"))
            converters.append(lambda v: None if v is None else float(v))
        elif pa.types.is_timestamp(t) or pa.types.is_date(t):
            cols.append((f.name, "TEXT", None, "ISO 8601"))
            converters.append(lambda v: None if v is None else v.isoformat(sep=" ") if isinstance(v, datetime)
                              else v.isoformat())  # fmt: skip
        else:
            cols.append((f.name, "TEXT"))
            converters.append(lambda v: None if v is None else str(v))
    data = [[conv(v) for v in table.column(i).to_pylist()] for i, conv in enumerate(converters)]
    rows = [list(r) for r in zip(*data, strict=True)] if data else []
    stem = Path(path).stem
    sub = re.sub(r"\W+", "_", stem).strip("_").lower()
    return ParsedSource("parquet", stem, [_table(sub, "parquet", cols, rows)], [], [],
                        {"rows": table.num_rows, "schema": str(table.schema)})  # fmt: skip


# =============================================================================================================== PPTX
_NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _rels(z: zipfile.ZipFile, part: str) -> dict[str, tuple[str, str]]:
    """rId -> (type suffix, absolute part name) of an OPC part."""
    p = PurePosixPath(part)
    rels_name = str(p.parent / "_rels" / (p.name + ".rels"))
    if rels_name not in z.namelist():
        return {}
    out = {}
    for r in ET.fromstring(z.read(rels_name)):
        target = r.get("Target", "")
        parts: list[str] = []
        for seg in (str(p.parent) + "/" + target).split("/"):
            if seg == "..":
                parts.pop()
            elif seg not in ("", "."):
                parts.append(seg)
        out[r.get("Id")] = (r.get("Type", "").rsplit("/", 1)[-1], "/".join(parts))
    return out


def _paragraphs(el: ET.Element) -> list[str]:
    out = []
    for p in el.iter():
        if _local(p.tag) == "p" and p.tag.startswith("{http://schemas.openxmlformats.org/drawingml"):
            out.append("".join(t.text or "" for t in p.iter() if _local(t.tag) == "t"))
    return out


def _placeholder(sp: ET.Element) -> str | None:
    for el in sp.iter():
        if _local(el.tag) == "ph":
            return el.get("type") or "body"
    return None


def parse_pptx(path: Path) -> ParsedSource:
    texts, tables = [], []
    with zipfile.ZipFile(path) as z:
        pres = ET.fromstring(z.read("ppt/presentation.xml"))
        rels = _rels(z, "ppt/presentation.xml")
        order = [rels[s.get(f"{{{_NS_REL}}}id")][1] for s in pres.iter() if _local(s.tag) == "sldId"]
        title = None
        if "docProps/core.xml" in z.namelist():
            core = ET.fromstring(z.read("docProps/core.xml"))
            title = next((_text(e) for e in core if _local(e.tag) == "title"), None) or None
        for n, part in enumerate(order, start=1):
            slide = ET.fromstring(z.read(part))
            slide_title, body = None, []
            for sp in slide.iter():
                kind = _local(sp.tag)
                if kind == "sp":
                    lines = [ln for ln in _paragraphs(sp) if ln.strip()]
                    if _placeholder(sp) in ("title", "ctrTitle") and slide_title is None:
                        slide_title = " ".join(lines)
                    else:
                        body += lines
                elif kind == "graphicFrame":
                    for tbl in (e for e in sp.iter() if _local(e.tag) == "tbl"):
                        grid = [["\n".join(_paragraphs(tc)) for tc in tr if _local(tc.tag) == "tc"]
                                for tr in tbl if _local(tr.tag) == "tr"]  # fmt: skip
                        if grid:
                            k = sum(1 for t in tables if t.origin.startswith(f"slide:{n}:")) + 1
                            tables.append(typed_table(f"slide{n}_table{k}", f"slide:{n}:table:{k}", grid[0], grid[1:],
                                                      slide_title))  # fmt: skip
            for t in tables:
                if t.origin.startswith(f"slide:{n}:") and t.caption is None:
                    t.caption = slide_title
            texts.append(ParsedText("\n".join([slide_title or "", *body]).strip(), n, slide_title))
            notes = [target for kind, target in _rels(z, part).values() if kind == "notesSlide"]
            for target in notes:
                note_xml = ET.fromstring(z.read(target))
                lines = []
                for sp in note_xml.iter():
                    if _local(sp.tag) == "sp" and _placeholder(sp) == "body":
                        lines += [ln for ln in _paragraphs(sp) if ln.strip()]
                if lines:
                    texts.append(ParsedText("\n".join(lines), n, f"{slide_title} (speaker notes)"))
    return ParsedSource("pptx", title, tables, texts, [], {"slides": len(order)})


# =============================================================================================================== EPUB
def parse_epub(path: Path) -> ParsedSource:
    texts, tables = [], []
    with zipfile.ZipFile(path) as z:
        container = ET.fromstring(z.read("META-INF/container.xml"))
        opf_path = next(e.get("full-path") for e in container.iter() if _local(e.tag) == "rootfile")
        opf = ET.fromstring(z.read(opf_path))
        base = str(PurePosixPath(opf_path).parent)
        meta: dict[str, Any] = {}
        for e in opf.iter():
            if e.tag.startswith("{http://purl.org/dc/elements/1.1/}") and _text(e):
                meta.setdefault(_local(e.tag), _text(e))
        manifest = {e.get("id"): (e.get("href"), e.get("properties") or "") for e in opf.iter()
                    if _local(e.tag) == "item"}  # fmt: skip
        spine = [manifest[e.get("idref")] for e in opf.iter() if _local(e.tag) == "itemref"]
        chapter = 0
        for href, props in spine:
            if "nav" in props.split():
                continue
            chapter += 1
            name = f"{base}/{href}" if base not in ("", ".") else href
            doc = z.read(name).decode("utf-8")
            found, _ = html_tables(doc)
            root = ET.fromstring(doc.encode("utf-8"))
            heading = next((_text(e) for e in root.iter() if _local(e.tag) in ("h1", "h2")), None)
            paras = [" ".join(_text(e).split()) for e in root.iter() if _local(e.tag) == "p"]
            texts.append(ParsedText("\n\n".join(p for p in paras if p), chapter, heading))
            for k, (caption, header, rows) in enumerate(found, start=1):
                tables.append(typed_table(f"chapter{chapter}_table{k}", f"chapter:{chapter}:table:{k}", header, rows,
                                          caption or heading))  # fmt: skip
    meta["chapters"] = chapter
    return ParsedSource("epub", meta.get("title"), tables, texts, [], meta)


# ============================================================================================================== IPYNB
def _joined(v: Any) -> str:
    return "".join(v) if isinstance(v, list) else (v or "")


def parse_ipynb(path: Path) -> ParsedSource:
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    texts, tables = [], []
    title = None
    for i, cell in enumerate(nb.get("cells", []), start=1):
        source = _joined(cell.get("source"))
        kind = cell.get("cell_type")
        if kind == "markdown":
            if title is None:
                title = next((ln.lstrip("#").strip() for ln in source.splitlines() if ln.startswith("#")), None)
            texts.append(ParsedText(source, i, "markdown"))
            continue
        label = f"In [{cell.get('execution_count') or ' '}]"
        if source.strip():
            texts.append(ParsedText(source, i, label))
        for k, out in enumerate(cell.get("outputs") or [], start=1):
            otype = out.get("output_type")
            out_label = f"Out [{cell.get('execution_count') or ' '}]"
            if otype == "stream":
                texts.append(ParsedText(_joined(out.get("text")), i, f"{out_label} {out.get('name', 'stdout')}"))
            elif otype in ("execute_result", "display_data"):
                data = out.get("data") or {}
                found = html_tables(_joined(data["text/html"]))[0] if "text/html" in data else []
                for j, (caption, header, rows) in enumerate(found, start=1):
                    sub = f"cell{i}_output{k}" + (f"_{j}" if len(found) > 1 else "")
                    tables.append(typed_table(sub, f"cell:{i}:output:{k}", header, rows, caption))
                if not found and "text/plain" in data:
                    texts.append(ParsedText(_joined(data["text/plain"]), i, out_label))
            elif otype == "error":
                texts.append(ParsedText(f"{out.get('ename')}: {out.get('evalue')}", i, f"{out_label} error"))
    kernel = (nb.get("metadata") or {}).get("kernelspec") or {}
    meta = {"nbformat": f"{nb.get('nbformat')}.{nb.get('nbformat_minor')}", "kernel": kernel.get("name"),
            "cells": len(nb.get("cells", []))}  # fmt: skip
    return ParsedSource("ipynb", title, tables, texts, [], meta)


# ================================================================================================================ EML
def _iso_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return parsedate_to_datetime(value).isoformat()
    except (TypeError, ValueError):
        return value


def _body(msg: EmailMessage) -> str:
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    content = part.get_content()
    if part.get_content_subtype() == "html":
        return html_tables(content)[1]
    return content


def parse_eml(path: Path) -> ParsedSource:
    top = email.message_from_bytes(Path(path).read_bytes(), policy=email.policy.default)
    assert isinstance(top, EmailMessage)
    enclosed = [p.get_payload()[0] for p in top.walk() if p.get_content_type() == "message/rfc822"]
    texts, tables, msg_rows, att_rows = [], [], [], []
    meta: dict[str, Any] = {}
    if enclosed:  # a MIME digest: the wrapper's own text parts, then one record per enclosed message
        meta = {"digest": True, "subject": top["Subject"], "date": _iso_date(top["Date"]), "list_id": top["List-Id"]}
        for part in top.iter_parts():
            if part.get_content_maintype() == "text":
                texts.append(ParsedText(part.get_content(), None, part["Content-Description"] or "digest"))
        messages = enclosed
    else:
        messages = [top]
    for i, m in enumerate(messages, start=1):
        sender = m["From"]
        addrs = getattr(sender, "addresses", ()) if sender is not None else ()
        name = addrs[0].display_name if addrs else None
        address = addrs[0].addr_spec if addrs else (str(sender) if sender else None)
        subject = str(m["Subject"]) if m["Subject"] is not None else None
        msg_rows.append([m["Message-ID"], _iso_date(m["Date"]), name or None, address, m["To"] and str(m["To"]),
                         m["Cc"] and str(m["Cc"]), subject, m["In-Reply-To"], m["References"]])  # fmt: skip
        texts.append(ParsedText(_body(m), i, subject))
        k = 0
        for part in m.walk():
            if part.get_content_type() == "text/html" and not part.is_attachment():
                for caption, header, rows in html_tables(part.get_content())[0]:
                    k += 1
                    tables.append(typed_table(f"message{i}_table{k}", f"message:{i}:html:table:{k}", header, rows,
                                              caption or subject))  # fmt: skip
        for att in m.iter_attachments():
            payload = att.get_payload(decode=True) or b""
            filename = att.get_filename()
            att_rows.append([m["Message-ID"], filename, att.get_content_type(), len(payload)])
            if att.get_content_type() == "text/csv" or (filename or "").lower().endswith(".csv"):
                grid = list(csv.reader(io.StringIO(payload.decode("utf-8-sig"))))
                if grid:
                    stem = re.sub(r"\W+", "_", PurePosixPath(filename or "attachment").stem).strip("_").lower()
                    tables.append(typed_table(stem, f"message:{i}:attachment:{filename}", grid[0], grid[1:],
                                              filename))  # fmt: skip
    cols = [("message_id", "TEXT"),
            ("date", "TEXT", None, "ISO 8601 with the sender's UTC offset"), ("from_name", "TEXT"),
            ("from_address", "TEXT"), ("to", "TEXT"), ("cc", "TEXT"), ("subject", "TEXT"), ("in_reply_to", "TEXT"),
            ("references", "TEXT")]  # fmt: skip
    tables.insert(0, _table("messages", "headers", cols, msg_rows))
    if att_rows:
        tables.insert(1, _table("attachments", "attachments", [("message_id", "TEXT"), ("filename", "TEXT"),
                                                               ("content_type", "TEXT"), ("size_bytes", "INTEGER")],
                                att_rows))  # fmt: skip
    title = str(top["Subject"]) if top["Subject"] is not None else None
    return ParsedSource("eml", title, tables, texts, [], meta)


# ========================================================================================================= dev: .ics
def _unfold(text: str) -> list[str]:
    lines: list[str] = []
    for raw in text.replace("\r\n", "\n").split("\n"):
        if raw[:1] in (" ", "\t") and lines:
            lines[-1] += raw[1:]
        elif raw:
            lines.append(raw)
    return lines


def _content_line(line: str, where: str) -> tuple[str, dict[str, str], str]:
    if ":" not in line:
        raise MalformedFileError(f"{where}: content line without ':': {line[:60]!r}")
    head, value = line.split(":", 1)
    name, *params = head.split(";")
    out = {}
    for p in params:
        k, _, v = p.partition("=")
        out[k.upper()] = v.strip('"')
    return name.upper(), out, value


_ICS_DT = re.compile(r"^\d{8}(T\d{6}Z?)?$")


def ics_datetime(value: str, tzid: str | None) -> datetime:
    """An iCalendar DATE-TIME as an aware datetime (UTC for a trailing Z, else the TZID zone; naive without both)."""
    if "T" not in value:
        return datetime.strptime(value[:8], "%Y%m%d")
    dt = datetime.strptime(value[:15], "%Y%m%dT%H%M%S")
    if value.endswith("Z"):
        return dt.replace(tzinfo=UTC)
    return dt.replace(tzinfo=ZoneInfo(tzid)) if tzid else dt


def parse_ics(path: Path) -> ParsedSource:
    lines = _unfold(Path(path).read_text(encoding="utf-8"))
    stack: list[str] = []
    cal_name = None
    events, attendees, calendar, zones = [], [], [], []
    current: dict[str, Any] | None = None
    for n, line in enumerate(lines, start=1):
        name, params, value = _content_line(line, f"line {n}")
        if name == "BEGIN":
            if value.upper() == "VEVENT" and current is not None:
                raise MalformedFileError(f"line {n}: VEVENT opened inside a VEVENT")
            stack.append(value.upper())
            if value.upper() == "VEVENT":
                current = {"attendees": []}
            continue
        if name == "END":
            if not stack or stack[-1] != value.upper():
                raise MalformedFileError(f"line {n}: END:{value} does not close {stack[-1] if stack else 'anything'}")
            stack.pop()
            if value.upper() == "VEVENT" and current is not None:
                uid = current.get("UID")
                events.append([uid, current.get("SUMMARY"), current.get("LOCATION"), current.get("DTSTART"),
                               current.get("DTEND"), current.get("TZID"), current.get("DTSTAMP"),
                               current.get("ORGANIZER"), current.get("DESCRIPTION")])  # fmt: skip
                attendees += [[uid, *a] for a in current["attendees"]]
                current = None
            continue
        if name == "X-WR-CALNAME":
            cal_name = value
        if stack == ["VCALENDAR"]:
            calendar.append([name, value])
        elif len(stack) >= 2 and stack[1] == "VTIMEZONE":
            zones.append([stack[-1], name, value])
        if current is None:
            continue
        if name in ("DTSTART", "DTEND"):
            if not _ICS_DT.match(value):
                raise MalformedFileError(f"line {n}: bad date-time value {value!r}")
            current[name] = value
            if "TZID" in params:
                current["TZID"] = params["TZID"]
        elif name == "ORGANIZER":
            current[name] = params.get("CN") or value.removeprefix("mailto:")
        elif name == "ATTENDEE":
            current["attendees"].append([params.get("CN"), value.removeprefix("mailto:"), params.get("ROLE"),
                                         params.get("PARTSTAT")])  # fmt: skip
        else:
            current[name] = value.replace("\\,", ",").replace("\\;", ";").replace("\\n", "\n")
    if stack:
        raise MalformedFileError(f"unterminated components at end of file: {stack}")
    tables = [
        _table("calendar", "VCALENDAR", [("property", "TEXT"), ("value", "TEXT")], calendar,
               "VCALENDAR properties"),
        _table("timezones", "VTIMEZONE", [("component", "TEXT"), ("property", "TEXT"), ("value", "TEXT")], zones,
               "VTIMEZONE rules (BEGIN:STANDARD / BEGIN:DAYLIGHT components)"),
        _table("events", "VEVENT", [("uid", "TEXT"), ("summary", "TEXT"), ("location", "TEXT"),
                                    ("dtstart", "TEXT", None, "as written (YYYYMMDDTHHMMSS[Z])"),
                                    ("dtend", "TEXT", None, "as written"), ("tzid", "TEXT"), ("dtstamp", "TEXT"),
                                    ("organizer", "TEXT"), ("description", "TEXT")], events,
               "VEVENT components (BEGIN:VEVENT ... END:VEVENT)"),
        _table("attendees", "VEVENT/ATTENDEE", [("uid", "TEXT"), ("name", "TEXT"), ("email", "TEXT"),
                                                ("role", "TEXT"), ("partstat", "TEXT")], attendees,
               "ATTENDEE properties of each VEVENT"),
    ]  # fmt: skip
    return ParsedSource("ics", cal_name, tables, [], [], {})


# ========================================================================================================= dev: .vcf
def parse_vcf(path: Path) -> ParsedSource:
    lines = _unfold(Path(path).read_text(encoding="utf-8"))
    contacts, phones, emails = [], [], []
    card: dict[str, Any] | None = None
    for n, line in enumerate(lines, start=1):
        name, params, value = _content_line(line, f"line {n}")
        if name == "BEGIN" and value.upper() == "VCARD":
            if card is not None:
                raise MalformedFileError(f"line {n}: BEGIN:VCARD before the previous card ended")
            card = {}
            continue
        if card is None:
            raise MalformedFileError(f"line {n}: content outside a vCard")
        if name == "END" and value.upper() == "VCARD":
            k = card.get("FN")
            family, given = (card.get("N", "").split(";") + ["", ""])[:2]
            org = card.get("ORG", "").split(";")
            contacts.append([card.get("VERSION"), k, family or None, given or None, org[0] or None,
                             org[1] if len(org) > 1 and org[1] else None, card.get("TITLE"), card.get("BDAY"),
                             card.get("ADR"), card.get("NOTE")])  # fmt: skip
            phones += [[k, t, v] for t, v in card.get("_tel", [])]
            emails += [[k, t, v] for t, v in card.get("_email", [])]
            card = None
            continue
        kind = params.get("TYPE", "").lower() or None
        if name == "TEL":
            card.setdefault("_tel", []).append((kind, value.removeprefix("tel:")))
        elif name == "EMAIL":
            card.setdefault("_email", []).append((kind, value))
        elif name == "ADR":
            card["ADR"] = ", ".join(p for p in value.split(";") if p)
        else:
            card[name] = value
    if card is not None:
        raise MalformedFileError("vCard not terminated by END:VCARD")
    tables = [
        _table("contacts", "VCARD", [("version", "TEXT"), ("fn", "TEXT"),
                                     ("family_name", "TEXT"), ("given_name", "TEXT"), ("org", "TEXT"),
                                     ("department", "TEXT"), ("title", "TEXT"), ("bday", "TEXT"), ("address", "TEXT"),
                                     ("note", "TEXT")], contacts),
        _table("phones", "VCARD/TEL", [("fn", "TEXT"), ("type", "TEXT"), ("number", "TEXT")], phones),
        _table("emails", "VCARD/EMAIL", [("fn", "TEXT"), ("type", "TEXT"), ("address", "TEXT")], emails),
    ]  # fmt: skip
    return ParsedSource("vcf", Path(path).stem, tables, [], [], {})


# ========================================================================================================= dev: .srt
_SRT_TIMING = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})$")


def parse_srt(path: Path) -> ParsedSource:
    text = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip("\n")
    rows = []
    for b, block in enumerate(re.split(r"\n\s*\n", text), start=1):
        lines = block.split("\n")
        if len(lines) < 3 or not lines[0].strip().isdigit():
            raise MalformedFileError(f"cue {b}: expected an index line, a timing line and text")
        m = _SRT_TIMING.match(lines[1].strip())
        if m is None:
            raise MalformedFileError(f"cue {b}: bad timing line {lines[1]!r}")
        start_txt, end_txt = (x.strip() for x in lines[1].split("-->"))
        rows.append([int(lines[0]), start_txt, end_txt, "\n".join(lines[2:])])
    cols = [("cue", "INTEGER"), ("start", "TEXT", None, "HH:MM:SS,mmm"), ("end", "TEXT", None, "HH:MM:SS,mmm"),
            ("text", "TEXT")]  # fmt: skip
    return ParsedSource("srt", Path(path).stem, [_table("cues", "cue", cols, rows)], [], [], {})


# ========================================================================================================= dev: .bib
_BIB_FIELDS = ("author", "title", "year", "journal", "booktitle", "publisher", "volume", "number", "pages", "doi",
               "howpublished", "note")  # fmt: skip


def _bib_value(s: str, i: int) -> tuple[str, int]:
    """Value starting at s[i] ({...}, "..." or a bare word) and the index after it."""
    if s[i] == "{":
        depth, j = 0, i
        while j < len(s):
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            if depth == 0:
                return s[i + 1 : j], j + 1
            j += 1
        raise MalformedFileError("unbalanced braces in a field value")
    if s[i] == '"':
        j = s.find('"', i + 1)
        if j < 0:
            raise MalformedFileError("unterminated quoted value")
        return s[i + 1 : j], j + 1
    m = re.match(r"[\w.:-]+", s[i:])
    if m is None:
        raise MalformedFileError(f"bad field value at offset {i}")
    return m.group(0), i + m.end()


def parse_bib(path: Path) -> ParsedSource:
    s = Path(path).read_text(encoding="utf-8")
    rows = []
    for m in re.finditer(r"@(\w+)\s*\{", s):
        kind = m.group(1).lower()
        i = m.end()
        km = re.match(r"\s*([^,\s{}]+)\s*,", s[i:])
        if km is None:
            raise MalformedFileError(f"entry at offset {m.start()}: missing citation key or comma after it")
        key, i = km.group(1), i + km.end()
        fields: dict[str, str] = {}
        while True:
            fm = re.match(r"\s*(\w+)\s*=\s*", s[i:])
            if fm is None:
                break
            value, i = _bib_value(s, i + fm.end())
            fields[fm.group(1).lower()] = " ".join(value.replace("{", "").replace("}", "").split())
            cm = re.match(r"\s*,", s[i:])
            if cm is None:
                break
            i += cm.end()
        end = re.match(r"\s*\}", s[i:])
        if end is None:
            raise MalformedFileError(f"entry {key!r} is not closed by '}}'")
        year = fields.get("year")
        rows.append([key, kind, *(int(year) if f == "year" and year and year.isdigit() else fields.get(f)
                                  for f in _BIB_FIELDS)])  # fmt: skip
    cols = [("key", "TEXT"), ("entry_type", "TEXT")] + [(f, "INTEGER" if f == "year" else "TEXT") for f in _BIB_FIELDS]
    return ParsedSource("bib", Path(path).stem, [_table("entries", "@entry", cols, rows)], [], [], {})


REFERENCE_PARSERS: dict[str, Callable[[Path], ParsedSource]] = {
    "eml": parse_eml, "gpx": parse_gpx, "slack": parse_slack_export, "health": parse_apple_health,
    "parquet": parse_parquet, "pptx": parse_pptx, "epub": parse_epub, "ipynb": parse_ipynb,
    "ics": parse_ics, "vcf": parse_vcf, "srt": parse_srt, "bib": parse_bib,
}  # fmt: skip


def parse_corpus(fmt: str, files_dir: Path) -> tuple[dict[str, ParsedSource], dict[str, str]]:
    """({relpath: ParsedSource}, {relpath: error}) for every file of a corpus (sorted; hidden files skipped)."""
    files_dir = Path(files_dir)
    parsed, errors = {}, {}
    for p in sorted(files_dir.rglob("*")):
        if not p.is_file() or any(part.startswith(".") for part in p.relative_to(files_dir).parts):
            continue
        rel = p.relative_to(files_dir).as_posix()
        try:
            parsed[rel] = REFERENCE_PARSERS[fmt](p)
        except MalformedFileError as e:
            errors[rel] = str(e)
    return parsed, errors
