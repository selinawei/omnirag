"""SQL schema of the system database and the record types the store exposes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "2"  # 2: source versions (version, current, superseded_at, successor) and version_diffs
COLUMN_TYPES = ("INTEGER", "REAL", "TEXT")

SYSTEM_DDL = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE sources(
    source_id TEXT PRIMARY KEY, relpath TEXT, format TEXT, parser TEXT,
    sha256 TEXT, size_bytes INTEGER, title TEXT, meta TEXT,
    version INTEGER NOT NULL DEFAULT 1, current INTEGER NOT NULL DEFAULT 1, superseded_at TEXT, successor TEXT);
CREATE UNIQUE INDEX sources_current_relpath ON sources(relpath) WHERE current = 1;
CREATE UNIQUE INDEX sources_relpath_version ON sources(relpath, version);
CREATE TABLE tables(
    table_name TEXT PRIMARY KEY, source_id TEXT, origin TEXT, columns TEXT, n_rows INTEGER);
CREATE TABLE chunks(
    chunk_id TEXT PRIMARY KEY, source_id TEXT, ord INTEGER, page INTEGER, section TEXT, kind TEXT,
    text TEXT, n_words INTEGER, linked_table TEXT, linked_rids TEXT);
CREATE INDEX chunks_source ON chunks(source_id, ord);
CREATE TABLE cards(source_id TEXT PRIMARY KEY, short TEXT, body TEXT, profile TEXT);
CREATE TABLE evidence(evidence_id TEXT PRIMARY KEY, kind TEXT, payload TEXT, created_at TEXT);
CREATE TABLE version_diffs(
    from_source TEXT, to_source TEXT, relpath TEXT, from_version INTEGER, to_version INTEGER, summary TEXT,
    changes TEXT, created_at TEXT, PRIMARY KEY (from_source, to_source));
"""

# Schema 1 -> 2: `relpath` is no longer unique (earlier versions of a file keep it), so `sources` is rebuilt; every
# existing source becomes version 1 and current.
MIGRATE_1_TO_2 = (
    """CREATE TABLE sources_v2(
    source_id TEXT PRIMARY KEY, relpath TEXT, format TEXT, parser TEXT,
    sha256 TEXT, size_bytes INTEGER, title TEXT, meta TEXT,
    version INTEGER NOT NULL DEFAULT 1, current INTEGER NOT NULL DEFAULT 1, superseded_at TEXT, successor TEXT)""",
    """INSERT INTO sources_v2(source_id, relpath, format, parser, sha256, size_bytes, title, meta, version, current)
    SELECT source_id, relpath, format, parser, sha256, size_bytes, title, meta, 1, 1 FROM sources""",
    "DROP TABLE sources",
    "ALTER TABLE sources_v2 RENAME TO sources",
    "CREATE UNIQUE INDEX sources_current_relpath ON sources(relpath) WHERE current = 1",
    "CREATE UNIQUE INDEX sources_relpath_version ON sources(relpath, version)",
    """CREATE TABLE version_diffs(
    from_source TEXT, to_source TEXT, relpath TEXT, from_version INTEGER, to_version INTEGER, summary TEXT,
    changes TEXT, created_at TEXT, PRIMARY KEY (from_source, to_source))""",
    "UPDATE meta SET value = '2' WHERE key = 'schema_version'",
)


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    type: str  # INTEGER | REAL | TEXT
    unit: str | None = None
    desc: str | None = None


@dataclass(frozen=True)
class ChunkSpec:
    text: str
    page: int | None = None
    section: str | None = None
    kind: str = "text"  # text | image_caption | ocr | table_text
    linked_table: str | None = None
    linked_rids: list[int] | None = None


@dataclass(frozen=True)
class SourceInfo:
    source_id: str
    relpath: str
    format: str
    parser: str
    sha256: str
    size_bytes: int
    title: str | None
    meta: dict[str, Any] = field(default_factory=dict)
    version: int = 1  # 1, 2, ... per relpath (omnirag/versions.py)
    current: bool = True  # False: an earlier version (archived), kept so its evidence ids stay resolvable
    superseded_at: str | None = None  # when it stopped being current
    successor: str | None = None  # the source id of the next version (None: the newest, or the file was removed)


@dataclass(frozen=True)
class TableInfo:
    table_name: str
    source_id: str
    origin: str
    columns: list[ColumnSpec]
    n_rows: int


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_id: str
    ord: int
    page: int | None
    section: str | None
    kind: str
    text: str
    n_words: int
    linked_table: str | None
    linked_rids: list[int] | None


@dataclass(frozen=True)
class Card:
    source_id: str
    short: str
    body: str
    profile: dict[str, Any]


@dataclass(frozen=True)
class Evidence:
    id: str
    kind: str
    source_id: str | None
    text: str
    data: dict[str, Any]
