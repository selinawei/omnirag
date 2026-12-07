"""The unified store: one index directory holding system tables and data tables."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from omnirag.store import evidence as ev
from omnirag.store.schema import (
    COLUMN_TYPES,
    MIGRATE_1_TO_2,
    SCHEMA_VERSION,
    SYSTEM_DDL,
    Card,
    Chunk,
    ChunkSpec,
    ColumnSpec,
    Evidence,
    SourceInfo,
    TableInfo,
)

OMNI_FILE = "omni.sqlite"
RECORDS_FILE = "records.sqlite"
IMAGES_DIR = "images"  # kept image copies: <index_dir>/images/<source_id>/<file>, listed in source meta["images"]
_MAX_SLUG = 48
# Confirmed memory (omnirag/memory.py): one built-in source with this id and format, one chunk per item. Its relpath
# holds "//", which no corpus file's relpath can, so ingestion never matches, versions or removes it. Item metadata
# (created_at, origin qid / conversation id, quote, overrides, disputed_with) is in the source meta under "items";
# the store meta key MEMORY_LEDGER keeps the next chunk ord and the deleted items, so an id is never reused and a
# deleted item's id still resolves (to a "deleted memory" record) after the memory source itself is gone.
MEMORY_SOURCE = "memory"
MEMORY_FORMAT = "memory"
MEMORY_RELPATH = "memory://confirmed"
MEMORY_LEDGER = "memory_ledger"
_REQUIRED = {
    "sql": ("sql", "columns", "rows", "row_count", "lineage", "lineage_counts", "lineage_exact", "lineage_note"),
    "calc": ("expression", "value"),
}


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _unique(name: str, taken: set[str]) -> str:
    if name not in taken:
        return name
    n = 2
    while f"{name}_{n}" in taken:
        n += 1
    return f"{name}_{n}"


def source_id_for(relpath: str, taken: set[str] | frozenset[str] = frozenset()) -> str:
    """`policies/gpu_memo.pdf` -> `policies__gpu_memo_pdf`; suffix `_2`, `_3` on collision."""
    s = relpath.replace("\\", "/").strip("/").replace("/", "__").replace(".", "_").lower()
    s = re.sub(r"[^a-z0-9_]", "_", s).strip("_") or "source"
    if s[0].isdigit():
        s = "s_" + s
    return _unique(s, set(taken))


def version_suffix(version: int) -> str:
    """The id suffix of a file's version: "" for version 1, `_v<n>` for later ones (source ids and table names)."""
    return "" if version <= 1 else f"_v{version}"


def table_name_for(relpath: str, sub: str | None = None, taken: set[str] | frozenset[str] = frozenset()) -> str:
    """Slug of the file stem (+ `__<sub>`); parent directory prefix, then `_2`, `_3` on collision."""
    path = PurePosixPath(relpath.replace("\\", "/"))
    stem = _slug(path.stem)[:_MAX_SLUG].strip("_") or "table"
    name = stem
    if sub:
        name = f"{stem}__{_slug(sub)[:_MAX_SLUG].strip('_') or 'x'}"
    if name[0].isdigit():
        name = "t_" + name
    taken = set(taken)
    if name in taken and path.parent.name:
        parent = _slug(path.parent.name)[:_MAX_SLUG].strip("_")
        if parent:
            name = f"{parent}__{name}"
    if name.startswith("sqlite_"):  # reserved by SQLite
        name = "t_" + name
    return _unique(name, taken)


def normalize_columns(columns: list[ColumnSpec]) -> list[ColumnSpec]:
    """Make column names safe: case-insensitive unique, no `_rid`. Renames are recorded in `desc`."""
    seen = {"_rid"}
    out = []
    for c in columns:
        base = "rid_src" if c.name.lower() == "_rid" else c.name
        name, n = base, 2
        while name.lower() in seen:
            name = f"{base}_{n}"
            n += 1
        seen.add(name.lower())
        if name != c.name:
            note = f"original header: {c.name}"
            c = ColumnSpec(name, c.type, c.unit, f"{c.desc}; {note}" if c.desc else note)
        out.append(c)
    return out


def memory_header(item: dict) -> str:
    """`user-confirmed memory, <date>, from: '<quote>'`: how a memory item is shown as evidence."""
    day = str(item.get("created_at") or "")[:10] or "unknown date"
    quote = " ".join(str(item.get("quote") or "").split())
    return f"user-confirmed memory, {day}, from: '{quote}'"


def quote_ident(ident: str) -> str:
    """Quote an SQL identifier."""
    return '"' + ident.replace('"', '""') + '"'


_q = quote_ident  # backward-compatible alias


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        self.omni_path = self.index_dir / OMNI_FILE
        self.records_path = self.index_dir / RECORDS_FILE
        self._local = threading.local()
        self._write_lock = threading.Lock()
        self.legacy = False  # a schema-1 store opened without migration: read-only, no versions

    @classmethod
    def create(cls, index_dir: Path) -> Store:
        index_dir = Path(index_dir)
        if (index_dir / OMNI_FILE).exists() or (index_dir / RECORDS_FILE).exists():
            raise FileExistsError(f"store already exists at {index_dir}")
        index_dir.mkdir(parents=True, exist_ok=True)
        store = cls(index_dir)
        omni = store._omni()
        omni.executescript(SYSTEM_DDL)
        omni.executemany("INSERT INTO meta VALUES (?, ?)", [("schema_version", SCHEMA_VERSION), ("created_at", _now())])
        omni.commit()
        store._records().commit()  # materialise records.sqlite so read-only opens work
        return store

    @classmethod
    def open(cls, index_dir: Path, *, migrate: bool = True) -> Store:
        """Open an existing store. A schema-1 store (before versions) is migrated in place; with `migrate=False`
        (e.g. scoring an index another checkout still uses) it is opened as it is, for reading only: every source
        counts as version 1 and current, and writes of versions raise."""
        index_dir = Path(index_dir)
        for fname in (OMNI_FILE, RECORDS_FILE):
            if not (index_dir / fname).exists():
                raise FileNotFoundError(f"missing {fname} in {index_dir}")
        store = cls(index_dir)
        row = store._omni().execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        if row is not None and row[0] == "1" and not migrate:
            store.legacy = True
            return store
        if row is not None and row[0] == "1":
            store._migrate_1_to_2()
            row = store._omni().execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        if row is None or row[0] != SCHEMA_VERSION:
            raise ValueError(f"unsupported store schema version: {row[0] if row else None}")
        return store

    def _migrate_1_to_2(self) -> None:
        """Schema 1 -> 2 in one transaction (schema.MIGRATE_1_TO_2): every existing source becomes version 1 and
        current, so source ids, tables, chunks and evidence ids are unchanged."""
        with self._write_lock:
            omni = self._omni()
            omni.execute("BEGIN IMMEDIATE")
            try:
                row = omni.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
                if row is not None and row[0] == "1":  # another process may have migrated it meanwhile
                    for stmt in MIGRATE_1_TO_2:
                        omni.execute(stmt)
                omni.commit()
            except BaseException:
                omni.rollback()
                raise

    # --- store meta (key/value) ---
    def get_meta(self, key: str) -> str | None:
        row = self._omni().execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return None if row is None else row[0]

    def set_meta(self, key: str, value: str) -> None:
        with self._write_lock:
            omni = self._omni()
            omni.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))
            omni.commit()

    # --- connections (one per thread) ---
    def _conn(self, name: str, path: Path) -> sqlite3.Connection:
        conn = getattr(self._local, name, None)
        if conn is None:
            conn = sqlite3.connect(path)
            conn.row_factory = sqlite3.Row
            setattr(self._local, name, conn)
        return conn

    def close(self) -> None:
        """Close the calling thread's connections. Other threads' connections close when those threads exit."""
        for name in ("omni", "records"):
            conn = getattr(self._local, name, None)
            if conn is not None:
                conn.close()
                delattr(self._local, name)

    def _omni(self) -> sqlite3.Connection:
        return self._conn("omni", self.omni_path)

    def _records(self) -> sqlite3.Connection:
        return self._conn("records", self.records_path)

    # --- sources ---
    def add_source(
        self,
        relpath: str,
        abspath: Path,
        format: str,
        parser: str,
        title: str | None = None,
        meta: dict | None = None,
    ) -> str:
        h = hashlib.sha256()
        size = 0
        with open(abspath, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
                size += len(block)
        self._check_writable()
        with self._write_lock:
            omni = self._omni()
            if omni.execute("SELECT 1 FROM sources WHERE relpath=? AND current=1", (relpath,)).fetchone():
                raise ValueError(f"source already added: {relpath}")
            taken = {r[0] for r in omni.execute("SELECT source_id FROM sources")} | {MEMORY_SOURCE}  # reserved
            top = omni.execute("SELECT MAX(version) FROM sources WHERE relpath=?", (relpath,)).fetchone()[0]
            version = (top or 0) + 1
            if version == 1:
                sid = source_id_for(relpath, taken)
            else:  # `<v1 id>_v<n>`: the first version's id (or the relpath's base id) plus the version suffix
                v1 = omni.execute("SELECT source_id FROM sources WHERE relpath=? AND version=1", (relpath,)).fetchone()
                base = v1[0] if v1 else source_id_for(relpath, {MEMORY_SOURCE})
                sid = _unique(base + version_suffix(version), taken)
            omni.execute(
                "INSERT INTO sources(source_id, relpath, format, parser, sha256, size_bytes, title, meta, version, "
                "current) VALUES (?,?,?,?,?,?,?,?,?,1)",
                (sid, relpath, format, parser, h.hexdigest(), size, title, _dumps(meta or {}), version),
            )
            omni.commit()
        return sid

    def add_builtin_source(self, source_id: str, relpath: str, format: str, title: str | None = None,
                           meta: dict | None = None) -> str:  # fmt: skip
        """A source with no file behind it (confirmed memory) under a fixed id; ValueError if the id is taken."""
        self._check_writable()
        with self._write_lock:
            omni = self._omni()
            if omni.execute("SELECT 1 FROM sources WHERE source_id=?", (source_id,)).fetchone():
                raise ValueError(f"source id already taken: {source_id}")
            omni.execute(
                "INSERT INTO sources(source_id, relpath, format, parser, sha256, size_bytes, title, meta, version, "
                "current) VALUES (?,?,?,?,?,?,?,?,1,1)",
                (source_id, relpath, format, "builtin", hashlib.sha256(b"").hexdigest(), 0, title, _dumps(meta or {})),
            )
            omni.commit()
        return source_id

    @staticmethod
    def _source(r: sqlite3.Row) -> SourceInfo:
        if "version" not in r.keys():  # noqa: SIM118 - sqlite3.Row: `in` tests values. A schema-1 store, not migrated
            return SourceInfo(r["source_id"], r["relpath"], r["format"], r["parser"], r["sha256"], r["size_bytes"],
                              r["title"], json.loads(r["meta"] or "{}"))  # fmt: skip
        return SourceInfo(
            r["source_id"], r["relpath"], r["format"], r["parser"], r["sha256"], r["size_bytes"],
            r["title"], json.loads(r["meta"] or "{}"), int(r["version"]), bool(r["current"]), r["superseded_at"],
            r["successor"],
        )  # fmt: skip

    def get_source(self, source_id: str) -> SourceInfo:
        r = self._omni().execute("SELECT * FROM sources WHERE source_id=?", (source_id,)).fetchone()
        if r is None:
            raise KeyError(source_id)
        return self._source(r)

    def update_source_meta(self, source_id: str, updates: dict) -> None:
        """Merge `updates` into a source's meta (a None value removes the key); KeyError if the source is unknown."""
        with self._write_lock:
            omni = self._omni()
            row = omni.execute("SELECT meta FROM sources WHERE source_id=?", (source_id,)).fetchone()
            if row is None:
                raise KeyError(source_id)
            meta = json.loads(row[0] or "{}")
            for k, v in updates.items():
                if v is None:
                    meta.pop(k, None)
                else:
                    meta[k] = v
            omni.execute("UPDATE sources SET meta=? WHERE source_id=?", (_dumps(meta), source_id))
            omni.commit()

    def list_sources(self, *, archived: bool = True) -> list[SourceInfo]:
        """Every source by id; `archived=False`: current versions only (what default routing shows)."""
        q = "SELECT * FROM sources" + ("" if archived or self.legacy else " WHERE current=1") + " ORDER BY source_id"
        return [self._source(r) for r in self._omni().execute(q)]

    # --- versions (omnirag/versions.py) ---
    def archived_source_ids(self) -> set[str]:
        """Ids of the earlier versions (not current) of files."""
        if self.legacy:
            return set()
        return {r[0] for r in self._omni().execute("SELECT source_id FROM sources WHERE current=0")}

    def has_archived(self) -> bool:
        if self.legacy:
            return False
        return self._omni().execute("SELECT 1 FROM sources WHERE current=0 LIMIT 1").fetchone() is not None

    def versions_of(self, relpath: str) -> list[SourceInfo]:
        """Every stored version of one file, oldest first."""
        q = "SELECT * FROM sources WHERE relpath=?" + ("" if self.legacy else " ORDER BY version")
        return [self._source(r) for r in self._omni().execute(q, (relpath,))]

    def _check_writable(self) -> None:
        if self.legacy:
            raise ValueError(f"the store at {self.index_dir} has schema 1 and was opened without migration: read-only")

    def previous_version(self, source_id: str) -> SourceInfo | None:
        """The archived version just before `source_id` (same relpath, the highest lower version), if any."""
        if self.legacy:
            return None
        src = self.get_source(source_id)
        r = self._omni().execute(
            "SELECT * FROM sources WHERE relpath=? AND version<? AND current=0 ORDER BY version DESC LIMIT 1",
            (src.relpath, src.version),
        ).fetchone()
        return self._source(r) if r else None

    def archive_source(self, source_id: str, when: str | None = None) -> None:
        """Make a source an earlier version: not current, superseded now. Its rows, tables, chunks, card and evidence
        ids stay. KeyError if unknown."""
        self.get_source(source_id)
        self._check_writable()
        with self._write_lock:
            omni = self._omni()
            omni.execute("UPDATE sources SET current=0, superseded_at=? WHERE source_id=? AND current=1",
                         (when or _now(), source_id))  # fmt: skip
            omni.commit()

    def unarchive_source(self, source_id: str) -> None:
        """Undo `archive_source` (a failed ingest of the next version puts the previous one back)."""
        self._check_writable()
        with self._write_lock:
            omni = self._omni()
            omni.execute("UPDATE sources SET current=1, superseded_at=NULL, successor=NULL WHERE source_id=?",
                         (source_id,))  # fmt: skip
            omni.commit()

    def link_versions(self, old: str, new: str) -> None:
        """Record `new` as the successor of the archived source `old`."""
        self._check_writable()
        with self._write_lock:
            omni = self._omni()
            omni.execute("UPDATE sources SET successor=? WHERE source_id=?", (new, old))
            omni.commit()

    def set_version_diff(self, diff: dict) -> None:
        """Store a diff of omnirag/versions.py (keys from_source, to_source, relpath, from_version, to_version,
        summary, changes), replacing an earlier one of the same pair."""
        self._check_writable()
        with self._write_lock:
            omni = self._omni()
            omni.execute(
                "INSERT OR REPLACE INTO version_diffs VALUES (?,?,?,?,?,?,?,?)",
                (diff["from_source"], diff["to_source"], diff["relpath"], diff["from_version"], diff["to_version"],
                 _dumps(diff["summary"]), _dumps(diff["changes"]), _now()),
            )  # fmt: skip
            omni.commit()

    def get_version_diff(self, from_source: str, to_source: str) -> dict | None:
        if self.legacy:
            return None
        r = self._omni().execute(
            "SELECT * FROM version_diffs WHERE from_source=? AND to_source=?", (from_source, to_source)
        ).fetchone()
        if r is None:
            return None
        return {
            "from_source": r["from_source"], "to_source": r["to_source"], "relpath": r["relpath"],
            "from_version": r["from_version"], "to_version": r["to_version"], "summary": json.loads(r["summary"]),
            "changes": json.loads(r["changes"]), "created_at": r["created_at"],
        }  # fmt: skip

    def images_dir(self, source_id: str) -> Path:
        return self.index_dir / IMAGES_DIR / source_id

    def remove_source(self, source_id: str) -> None:
        """Delete a source with its chunks, card, data tables and kept images; KeyError if unknown.

        Registered `sql:`/`calc:` evidence stays. The registry (omni.sqlite) is committed first, so a crash between
        the two databases can only leave orphan data tables, never registry rows that point at dropped tables.
        """
        self.get_source(source_id)
        with self._write_lock:
            omni, rec = self._omni(), self._records()
            tables = [r[0] for r in omni.execute("SELECT table_name FROM tables WHERE source_id=?", (source_id,))]
            try:
                for table in ("chunks", "cards", "tables", "sources"):
                    omni.execute(f"DELETE FROM {table} WHERE source_id=?", (source_id,))
                if not self.legacy:
                    omni.execute("DELETE FROM version_diffs WHERE from_source=? OR to_source=?",
                                 (source_id, source_id))  # fmt: skip
                omni.commit()
            except BaseException:
                omni.rollback()
                raise
            try:
                rec.execute("BEGIN")
                for name in tables:
                    rec.execute(f"DROP TABLE IF EXISTS {_q(name)}")
                rec.commit()
            except BaseException:
                rec.rollback()
                raise
        shutil.rmtree(self.images_dir(source_id), ignore_errors=True)

    # --- data tables ---
    def add_table(
        self,
        source_id: str,
        sub: str | None,
        origin: str,
        columns: list[ColumnSpec],
        rows: Iterable[Sequence],
        rids: Iterable[int] | None = None,
    ) -> TableInfo:
        src = self.get_source(source_id)
        if not columns:
            raise ValueError("a table needs at least one column")
        for c in columns:
            if c.type not in COLUMN_TYPES:
                raise ValueError(f"column {c.name!r}: type must be one of {COLUMN_TYPES}, got {c.type!r}")
        columns = normalize_columns(columns)
        with self._write_lock:
            omni, rec = self._omni(), self._records()
            taken = {r[0] for r in omni.execute("SELECT table_name FROM tables")}
            taken |= {r[0] for r in rec.execute("SELECT name FROM sqlite_master")}
            if src.version == 1:
                name = table_name_for(src.relpath, sub, taken)
            else:  # a later version: the first version's table of the same origin (else the plain name) + `_v<n>`
                r = omni.execute(
                    "SELECT t.table_name FROM tables t JOIN sources s ON s.source_id = t.source_id "
                    "WHERE s.relpath=? AND s.version=1 AND t.origin=? ORDER BY t.table_name LIMIT 1",
                    (src.relpath, origin),
                ).fetchone()
                base = r[0] if r else table_name_for(src.relpath, sub)
                name = _unique(base + version_suffix(src.version), taken)
            ddl_cols = ", ".join(f"{_q(c.name)} {c.type}" for c in columns)
            ph = ", ".join("?" * (len(columns) + 1))
            rid_iter = iter(rids) if rids is not None else None
            n = 0

            def gen():
                nonlocal n
                for i, row in enumerate(rows, start=1):
                    if len(row) != len(columns):
                        raise ValueError(f"row {i} has {len(row)} values, expected {len(columns)}")
                    if rid_iter is None:
                        rid = i
                    else:
                        rid = next(rid_iter, None)
                        if rid is None:
                            raise ValueError(f"rids exhausted at row {i}")
                    n += 1
                    yield (rid, *row)

            created = False
            try:
                rec.execute("BEGIN")  # explicit: Python autocommits DDL otherwise
                rec.execute(f"CREATE TABLE {_q(name)} (_rid INTEGER PRIMARY KEY, {ddl_cols})")
                created = True
                rec.executemany(f"INSERT INTO {_q(name)} VALUES ({ph})", gen())
                info = TableInfo(name, source_id, origin, list(columns), n)
                omni.execute(
                    "INSERT INTO tables VALUES (?,?,?,?,?)",
                    (name, source_id, origin, _dumps([vars(c) for c in columns]), n),
                )
                rec.commit()
            except BaseException:
                rec.rollback()
                omni.rollback()
                raise
            try:
                omni.commit()
            except BaseException:
                if created:  # registration failed after the data commit: remove the orphan
                    rec.execute(f"DROP TABLE {_q(name)}")
                    rec.commit()
                raise
        return info

    @staticmethod
    def _table(r: sqlite3.Row) -> TableInfo:
        cols = [ColumnSpec(**c) for c in json.loads(r["columns"])]
        return TableInfo(r["table_name"], r["source_id"], r["origin"], cols, r["n_rows"])

    def list_tables(self, source_id: str | None = None, *, archived: bool = True) -> list[TableInfo]:
        """Data tables (of one source); `archived=False`: tables of current sources only."""
        q, args, where = "SELECT * FROM tables", (), []
        if source_id is not None:
            where, args = ["source_id=?"], (source_id,)
        if not archived and not self.legacy:
            where.append("source_id NOT IN (SELECT source_id FROM sources WHERE current=0)")
        if where:
            q += " WHERE " + " AND ".join(where)
        return [self._table(r) for r in self._omni().execute(q + " ORDER BY table_name", args)]

    def _get_table(self, table: str) -> TableInfo:
        r = self._omni().execute("SELECT * FROM tables WHERE table_name=?", (table,)).fetchone()
        if r is None:
            raise KeyError(table)
        return self._table(r)

    def get_rows(self, table: str, rids: Sequence[int]) -> list[dict]:
        """Rows (including `_rid`) in the requested order; unknown rids are skipped."""
        self._get_table(table)  # validates the table name against the registry
        found: dict[int, dict] = {}
        rids = list(rids)
        for i in range(0, len(rids), 500):
            part = rids[i : i + 500]
            q = f"SELECT * FROM {_q(table)} WHERE _rid IN ({','.join('?' * len(part))})"
            for r in self._records().execute(q, part):
                found[r["_rid"]] = dict(r)
        return [found[r] for r in rids if r in found]

    # --- chunks ---
    @staticmethod
    def _chunk(r: sqlite3.Row) -> Chunk:
        lr = json.loads(r["linked_rids"]) if r["linked_rids"] else None
        return Chunk(
            r["chunk_id"], r["source_id"], r["ord"], r["page"], r["section"], r["kind"], r["text"],
            r["n_words"], r["linked_table"], lr,
        )  # fmt: skip

    def add_chunks(self, source_id: str, chunks: list[ChunkSpec], *, min_ord: int = 0) -> list[str]:
        """Append chunks after the source's last one; `min_ord` is the lowest ord to use (ids of deleted chunks are
        never handed out again)."""
        self.get_source(source_id)
        with self._write_lock:
            omni = self._omni()
            r = omni.execute("SELECT MAX(ord) FROM chunks WHERE source_id=?", (source_id,)).fetchone()
            nxt = max(min_ord, 0 if r[0] is None else r[0] + 1)
            ids = []
            for spec in chunks:
                cid = ev.chunk_id(source_id, nxt)
                omni.execute(
                    "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        cid, source_id, nxt, spec.page, spec.section, spec.kind, spec.text,
                        len(spec.text.split()), spec.linked_table,
                        _dumps(spec.linked_rids) if spec.linked_rids is not None else None,
                    ),
                )  # fmt: skip
                ids.append(cid)
                nxt += 1
            omni.commit()
        return ids

    def remove_chunk(self, chunk_id: str) -> None:
        """Delete one chunk (a confirmed-memory item); KeyError if unknown."""
        self.get_chunk(chunk_id)
        with self._write_lock:
            omni = self._omni()
            omni.execute("DELETE FROM chunks WHERE chunk_id=?", (chunk_id,))
            omni.commit()

    def iter_chunks(self, source_id: str | None = None) -> Iterator[Chunk]:
        q, args = "SELECT * FROM chunks", ()
        if source_id is not None:
            q, args = q + " WHERE source_id=?", (source_id,)
        for r in self._omni().execute(q + " ORDER BY source_id, ord", args).fetchall():
            yield self._chunk(r)

    def get_chunk(self, chunk_id: str) -> Chunk:
        r = self._omni().execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        if r is None:
            raise KeyError(chunk_id)
        return self._chunk(r)

    def _sections(self, source_id: str) -> list[str]:
        """Section names of a source in order of first appearance; the index is the section ord."""
        q = "SELECT section FROM chunks WHERE source_id=? AND section IS NOT NULL GROUP BY section ORDER BY MIN(ord)"
        return [r[0] for r in self._omni().execute(q, (source_id,))]

    # --- cards ---
    def set_card(self, source_id: str, short: str, body: str, profile: dict) -> None:
        self.get_source(source_id)
        with self._write_lock:
            omni = self._omni()
            omni.execute("INSERT OR REPLACE INTO cards VALUES (?,?,?,?)", (source_id, short, body, _dumps(profile)))
            omni.commit()

    @staticmethod
    def _card(r: sqlite3.Row) -> Card:
        return Card(r["source_id"], r["short"], r["body"], json.loads(r["profile"] or "{}"))

    def get_card(self, source_id: str) -> Card | None:
        r = self._omni().execute("SELECT * FROM cards WHERE source_id=?", (source_id,)).fetchone()
        return self._card(r) if r else None

    def list_cards(self) -> list[Card]:
        return [self._card(r) for r in self._omni().execute("SELECT * FROM cards ORDER BY source_id")]

    # --- evidence ---
    def register_evidence(self, kind: Literal["sql", "calc"], payload: dict) -> str:
        if kind not in ("sql", "calc"):
            raise ValueError(f"cannot register evidence of kind {kind!r}")
        missing = [k for k in _REQUIRED[kind] if k not in payload]
        if missing:
            raise ValueError(f"{kind} evidence payload is missing keys: {missing}")
        eid = ev.content_id(f"{kind}:", payload)
        with self._write_lock:
            omni = self._omni()
            omni.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?)", (eid, kind, _dumps(payload), _now()))
            omni.commit()
        return eid

    def resolve(self, evidence_id: str) -> Evidence:
        """Resolve an evidence id to readable text and structured data; KeyError if unknown or dangling."""
        ref = ev.parse_evidence_id(evidence_id)
        kind = ref.kind
        if kind == "row":
            table, rid = ref.parts
            info = self._get_table(table)
            rows = self.get_rows(table, [rid])
            if not rows:
                raise KeyError(evidence_id)
            row = {k: v for k, v in rows[0].items() if k != "_rid"}
            rel = self.get_source(info.source_id).relpath
            cells = ", ".join(f"{k}={v}" for k, v in row.items())
            data = {"table": table, "rid": rid, "row": row}
            return Evidence(evidence_id, kind, info.source_id, f"{table} row {rid} ({rel}): {cells}", data)
        if kind == "chunk":
            try:
                c = self.get_chunk(evidence_id)
            except KeyError:
                gone = self._deleted_memory(evidence_id)
                if gone is None:
                    raise
                return gone
            src = self.get_source(c.source_id)
            data = {"chunk_id": c.chunk_id, "page": c.page, "section": c.section, "kind": c.kind, "text": c.text}
            if src.format == MEMORY_FORMAT:  # a statement the user confirmed, not a document passage
                item = (src.meta.get("items") or {}).get(c.chunk_id) or {}
                return Evidence(evidence_id, kind, c.source_id, f"{memory_header(item)}\n{c.text}",
                                {**data, "memory": item})  # fmt: skip
            loc = self._locator(src.relpath, c.page, c.section)
            return Evidence(evidence_id, kind, c.source_id, f"{loc}\n{c.text}", data)
        if kind in ("page", "sec"):
            sid, n = ref.parts
            self._no_memory_anchor(evidence_id, sid)
            rel = self.get_source(sid).relpath
            if kind == "page":
                chunks = [c for c in self.iter_chunks(sid) if c.page == n]
                loc = self._locator(rel, n, None)
            else:
                secs = self._sections(sid)
                if n >= len(secs):
                    raise KeyError(evidence_id)
                chunks = [c for c in self.iter_chunks(sid) if c.section == secs[n]]
                loc = self._locator(rel, None, secs[n])
            if not chunks:
                raise KeyError(evidence_id)
            text = loc + "\n" + "\n".join(c.text for c in chunks)
            return Evidence(evidence_id, kind, sid, text, {"chunk_ids": [c.chunk_id for c in chunks]})
        if kind == "img":
            (sid,) = ref.parts
            self._no_memory_anchor(evidence_id, sid)
            src = self.get_source(sid)
            kept = src.meta.get("images")
            images = [  # kept copies, relative to the index directory
                f"{IMAGES_DIR}/{sid}/{im['file']}" for im in (kept if isinstance(kept, list) else [])
                if isinstance(im, dict) and im.get("file")
            ]  # fmt: skip
            chunks = [c for c in self.iter_chunks(sid) if c.kind in ("image_caption", "ocr")]
            text = "\n".join([src.relpath, *(f"image file: {p}" for p in images), *(c.text for c in chunks)])
            data = {"relpath": src.relpath, "images": images, "chunk_ids": [c.chunk_id for c in chunks]}
            return Evidence(evidence_id, kind, sid, text, data)
        r = self._omni().execute("SELECT payload FROM evidence WHERE evidence_id=?", (evidence_id,)).fetchone()
        if r is None:
            raise KeyError(evidence_id)
        payload = json.loads(r["payload"])
        if kind == "calc":
            return Evidence(evidence_id, kind, None, f"{payload['expression']} = {payload['value']}", payload)
        return Evidence(evidence_id, kind, None, self._render_sql(payload), payload)

    def _no_memory_anchor(self, evidence_id: str, source_id: str) -> None:
        """KeyError for a page/sec/img id of the memory source: its items are cited by their chunk ids only (a
        section id would shift with deletions and stop resolving once the memory source is gone)."""
        if source_id != MEMORY_SOURCE:
            return
        try:
            fmt = self.get_source(source_id).format
        except KeyError:
            fmt = MEMORY_FORMAT
        if fmt == MEMORY_FORMAT:
            raise KeyError(f"{evidence_id}: memory items are cited by their chunk ids (chunk:{MEMORY_SOURCE}:c<n>), "
                           "not by page, section or image")  # fmt: skip

    def memory_ledger(self) -> dict:
        """The confirmed-memory ledger: `{"next_ord": int, "deleted": {chunk_id: {...}}}`."""
        try:
            ledger = json.loads(self.get_meta(MEMORY_LEDGER) or "{}")
        except ValueError:
            ledger = {}
        if not isinstance(ledger, dict):
            ledger = {}
        return {"next_ord": int(ledger.get("next_ord") or 0), "deleted": dict(ledger.get("deleted") or {})}

    def _deleted_memory(self, evidence_id: str) -> Evidence | None:
        """The record a deleted memory item's id resolves to (earlier answers keep citing it), else None."""
        gone = self.memory_ledger()["deleted"].get(evidence_id)
        if gone is None:
            return None
        day = str(gone.get("deleted_at") or "")[:10]
        text = f"deleted memory: the user deleted this memory item{f' on {day}' if day else ''}"
        data = {"chunk_id": evidence_id, "deleted": True, **{k: gone.get(k) for k in ("deleted_at", "created_at")}}
        return Evidence(evidence_id, "chunk", MEMORY_SOURCE, text, data)

    @staticmethod
    def _locator(relpath: str, page: int | None, section: str | None) -> str:
        parts = [relpath]
        if page is not None:
            parts.append(f"page {page}")
        if section:
            parts.append(f"section {section}")
        return ", ".join(parts)

    @staticmethod
    def _render_sql(p: dict) -> str:
        cols, rows = p.get("columns", []), p.get("rows", [])
        lines = [f"SQL: {p.get('sql', '')}", " | ".join(map(str, cols))]
        lines += [" | ".join("" if v is None else str(v) for v in row) for row in rows]
        total = p.get("row_count", len(rows))
        lines.append(f"row_count: {total}" + (f" (showing first {len(rows)})" if total > len(rows) else ""))
        counts = p.get("lineage_counts", {})
        if counts:
            lines.append("lineage: " + ", ".join(f"{t}={n}" for t, n in counts.items()))
        if p.get("lineage_note"):
            lines.append(f"lineage note: {p['lineage_note']}")
        return "\n".join(lines)
