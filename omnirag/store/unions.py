"""Cross-file record unions (freeze-9 L1, `ingest.union_views`).

The same kind of record is often spread over many files: a database table plus monthly statements e-mailed as CSV
text, a table in every weekly note, one sheet per month. Each file becomes its own data table, so an agent that queries
the first table it finds computes a total over part of the records. This module, run at the end of every ingest,
makes the spread visible and queryable without hiding the per-file tables:

- **Union views.** Tables whose column names are equal after normalisation (lower case, non-alphanumerics to `_`)
  form a family. A family of >= 2 tables gets a SQL VIEW `all_<name>` in records.sqlite: every member's rows with a
  `source_file` column (the member's relpath) and the first member's column names. The member tables stay as they are
  (the view is an option, not a replacement). Not a family: tables with fewer than `MIN_COLUMNS` columns, tables with a
  generic column name (`col_3`, `y2023`, a blank-corner `item`: fragments of report tables, whose equal headers do not
  make them the same kind of record), and tables that all come from one prose document (a source with text chunks:
  its tables are fragments of one report).
- **Related groups.** Two groups (a view, or a single table outside every family that does not come from a prose
  document) from different sources whose
  canonical column names (normalised, then a trailing `id`/`code`/`utc`/`ts`/`date`, a leading `num`/`n`/`no`
  and a plural `s` removed) share at least `RELATED_MIN_SHARED` names and at least `RELATED_MIN_SHARE` of the smaller
  group's columns hold the same kind of record under different headers (`run_id` ~ `run`, `num_gpus` ~ `gpus`). They
  are not merged (the mapping is a guess); the catalog names the matching columns so the agent can UNION them.
- **Double counting guard.** For a view and for a related pair, a key column (non-null in >= 80 % of each member's
  rows and unique within each member) is looked for; the catalog then states how many key values occur in more than one
  file or in both groups. Disjoint records are safe to add up; shared ones are the same records listed twice and must
  be deduplicated on the key.

Each view row's `_rid` encodes its member: `k * RID_STRIDE + rid` for the k-th member. `run_sql` traces a view like a
data table and maps the view's rids back to the member tables (`expand_lineage`), so evidence, lineage and the
reflection's source units always name the real tables.

The description is stored in the store meta (`UNION_META`) and rendered by `catalog_lines` (the source list every
prompt carries) and `table_notes` (appended to a run_sql result that reads a member or a related table).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath

from omnirag.store.store import MEMORY_SOURCE, Store, quote_ident

UNION_META = "union_views"
VIEW_PREFIX = "all_"
RID_STRIDE = 1 << 32
SOURCE_FILE_COL = "source_file"
MIN_COLUMNS = 3
RELATED_MIN_SHARED = 3
RELATED_MIN_SHARE = 0.6
KEY_MIN_FILL = 0.8
MAX_COMPOUND = 400  # SQLite's default SQLITE_MAX_COMPOUND_SELECT is 500
MAX_CATALOG_GROUPS = 12  # views listed in the catalog
MAX_RELATED = 4  # related groups named per view / table
_GENERIC = re.compile(r"^(?:col_?\d+|c\d+|column_?\d+|field_?\d+|unnamed\w*|y\d{4}\w*|item|\d\w*|_\w*)$")
_STRIP_TAIL = {"id", "code", "utc", "ts", "date", "no", "num"}
_STRIP_HEAD = {"num", "n", "no", "nr"}


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def canon(name: str) -> str:
    """A loose form of a column name for relating groups: `run_id` -> `run`, `num_gpus` -> `gpu`, `start_utc` ->
    `start`, `gpu_hours` -> `gpu_hour`."""
    toks = [t for t in norm(name).split("_") if t]
    while len(toks) > 1 and toks[-1] in _STRIP_TAIL:
        toks.pop()
    while len(toks) > 1 and toks[0] in _STRIP_HEAD:
        toks.pop(0)
    toks = [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")) else t for t in toks]
    return "_".join(toks)


@dataclass
class _Member:
    table: str
    source_id: str
    relpath: str
    rows: int
    cols: dict[str, str]  # normalised name -> the table's own column name
    ncols: int  # the table's column count (more than len(cols) when two names normalise alike)


def _members(store: Store) -> list[_Member]:
    out = []
    rel = {s.source_id: s.relpath for s in store.list_sources(archived=False)}
    for t in store.list_tables(archived=False):
        if t.source_id == MEMORY_SOURCE or t.source_id not in rel:
            continue
        cols = {norm(c.name): c.name for c in t.columns}
        out.append(_Member(t.table_name, t.source_id, rel[t.source_id], t.n_rows, cols, len(t.columns)))
    return out


def _prose_sources(store: Store, source_ids: set[str]) -> set[str]:
    return {sid for sid in source_ids if any(c.kind == "text" for c in store.iter_chunks(sid))}


def _eligible(m: _Member) -> bool:
    return len(m.cols) >= MIN_COLUMNS and len(m.cols) == m.ncols and not any(_GENERIC.match(c) for c in m.cols)


def _view_name(members: list[_Member], taken: set[str]) -> str:
    """`all_` + the members' common directory when they are several files of one directory (`notes/weekly` ->
    `all_weekly`), else the name tokens every member table shares (digits dropped: the sheets of one workbook),
    else the first two columns."""
    files = {m.relpath for m in members}
    parents = {PurePosixPath(f).parent.as_posix() for f in files}
    parent = next(iter(parents)) if len(parents) == 1 and len(files) > 1 else ""
    toks = [[t for t in m.table.split("_") if t and not t[0].isdigit() and len(t) > 1 and t != "t"] for m in members]
    common = [t for t in toks[0] if all(t in other for other in toks[1:])]
    if parent not in ("", "."):
        base = norm(PurePosixPath(parent).name)
    elif common:
        base = "_".join(dict.fromkeys(common))
    else:
        base = "_".join(list(members[0].cols)[:2])
    name = norm(VIEW_PREFIX + base)[:60]
    out, n = name, 2
    while out.lower() in taken:
        out, n = f"{name}_{n}", n + 1
    return out


def _key(conn, members: list[tuple[str, dict[str, str]]], candidates: list[str]) -> tuple[str, int, int] | None:
    """(key, values in more than one member, distinct non-null values) for the first candidate that is non-null in
    >= KEY_MIN_FILL of each member's rows and unique within each member; None if no candidate is."""
    for key in candidates:
        ok = True
        for table, cols in members:
            q = quote_ident(cols[key])
            n, nn, nd = conn.execute(f"SELECT COUNT(*), COUNT({q}), COUNT(DISTINCT {q}) FROM {quote_ident(table)}").fetchone()
            if n == 0 or nn < KEY_MIN_FILL * n or nd != nn:
                ok = False
                break
        if not ok:
            continue
        union = " UNION ALL ".join(
            f"SELECT {quote_ident(cols[key])} AS k FROM {quote_ident(table)} WHERE {quote_ident(cols[key])} IS NOT NULL"
            for table, cols in members[:MAX_COMPOUND]
        )
        shared, distinct = conn.execute(
            f"SELECT COALESCE(SUM(c > 1), 0), COUNT(*) FROM (SELECT k, COUNT(*) AS c FROM ({union}) GROUP BY k)"
        ).fetchone()
        return key, int(shared), int(distinct)
    return None


def _key_candidates(names: list[str]) -> list[str]:
    """Columns that could identify a record, the id-like ones first, then the first column."""
    ids = [c for c in names if c == "id" or c.endswith(("_id", "_no", "_number", "_code")) or c in ("run", "key")]
    return list(dict.fromkeys([*ids, names[0]]))


def _create_view(conn, name: str, members: list[_Member], order: list[str]) -> None:
    def select(k: int, m: _Member) -> str:
        cols = ", ".join(f"{quote_ident(m.cols[c])} AS {quote_ident(members[0].cols[c])}" for c in order)
        rel = m.relpath.replace("'", "''")
        return (f"SELECT {k} * {RID_STRIDE} + _rid AS _rid, '{rel}' AS {SOURCE_FILE_COL}, {cols} "
                f"FROM {quote_ident(m.table)}")  # fmt: skip

    parts = [select(k, m) for k, m in enumerate(members)]
    if len(parts) <= MAX_COMPOUND:
        body = " UNION ALL ".join(parts)
    else:  # nested compound selects, each within SQLite's limit
        chunks = [parts[i : i + MAX_COMPOUND] for i in range(0, len(parts), MAX_COMPOUND)]
        body = " UNION ALL ".join(f"SELECT * FROM ({' UNION ALL '.join(c)})" for c in chunks)
    conn.execute(f"CREATE VIEW {quote_ident(name)} AS {body}")


def drop_views(store: Store) -> None:
    info = load(store)
    if not info:
        return
    conn = store._records()
    with store._write_lock:
        for v in info.get("views", []):
            conn.execute(f"DROP VIEW IF EXISTS {quote_ident(v['name'])}")
        conn.commit()
    store.set_meta(UNION_META, json.dumps({"views": [], "related": []}))


def build(store: Store) -> dict:
    """(Re)build the union views and the related-group description of the current tables; stored in the meta."""
    drop_views(store)
    members = _members(store)
    families: dict[frozenset[str], list[_Member]] = defaultdict(list)
    for m in members:
        if _eligible(m):
            families[frozenset(m.cols)].append(m)
    prose = _prose_sources(store, {m.source_id for m in members})
    conn = store._records()
    taken = {r[0].lower() for r in conn.execute("SELECT name FROM sqlite_master")}
    views: list[dict] = []
    grouped: set[str] = set()
    for cols, ms in sorted(families.items(), key=lambda kv: kv[1][0].table):
        sources = {m.source_id for m in ms}
        if len(ms) < 2 or (len(sources) == 1 and sources <= prose):
            continue
        ms = sorted(ms, key=lambda m: (m.relpath, m.table))
        if SOURCE_FILE_COL in cols:
            continue
        order = list(ms[0].cols)  # the first member's column order
        name = _view_name(ms, taken)
        with store._write_lock:
            _create_view(conn, name, ms, order)
            conn.commit()
        taken.add(name.lower())
        grouped |= {m.table for m in ms}
        key = _key(conn, [(m.table, m.cols) for m in ms], _key_candidates(order))
        files = sorted({m.relpath for m in ms})
        views.append({
            "name": name, "columns": [ms[0].cols[c] for c in order], "rows": sum(m.rows for m in ms),
            "members": [m.table for m in ms], "relpaths": [m.relpath for m in ms], "files": len(files),
            "pattern": _pattern(files), "key": ms[0].cols[key[0]] if key else None,
            "key_shared": key[1] if key else None, "key_distinct": key[2] if key else None,
        })  # fmt: skip
    # related groups: views and the tables outside every view, from disjoint sources
    by_table = {m.table: m for m in members}
    groups: list[dict] = []
    for v in views:
        ms = [by_table[t] for t in v["members"]]
        groups.append({"name": v["name"], "sources": {m.source_id for m in ms}, "rows": v["rows"],
                       "cols": {canon(c): c for c in v["columns"]}, "label": f"{v['files']} files {v['pattern']}",
                       "parts": [(m.table, m.cols) for m in ms]})  # fmt: skip
    for m in members:  # a lone table of a prose document is a report fragment, not a record table
        if m.table not in grouped and _eligible(m) and m.source_id not in prose:
            groups.append({"name": m.table, "sources": {m.source_id}, "rows": m.rows, "label": m.relpath,
                           "cols": {canon(c): c for c in m.cols.values()}, "parts": [(m.table, m.cols)]})  # fmt: skip
    related: list[dict] = []
    for i, a in enumerate(groups):
        for b in groups[i + 1 :]:
            if a["sources"] & b["sources"]:
                continue
            shared = [c for c in a["cols"] if c in b["cols"]]
            small = min(len(a["cols"]), len(b["cols"]))
            if len(shared) < RELATED_MIN_SHARED or len(shared) < RELATED_MIN_SHARE * small:
                continue
            related.append({"a": a["name"], "b": b["name"], "a_label": a["label"], "b_label": b["label"],
                            "a_rows": a["rows"], "b_rows": b["rows"],
                            "columns": [[a["cols"][c], b["cols"][c]] for c in shared],
                            "forms": _form_mismatches(conn, a, b, shared),
                            "key": _pair_overlap(conn, a, b, shared)})  # fmt: skip
    info = {"views": views, "related": related}
    store.set_meta(UNION_META, json.dumps(info))
    return info


def _values(conn, parts: list[tuple[str, dict]], c: str) -> set:
    sel = " UNION ".join(f"SELECT {quote_ident(cols[c])} AS k FROM {quote_ident(t)}" for t, cols in parts[:MAX_COMPOUND])
    return {r[0] for r in conn.execute(sel) if r[0] is not None}


def _pair_overlap(conn, a: dict, b: dict, shared: list[str]) -> dict | None:
    """Key values present in both groups, for the first shared canonical column that is a key in both."""
    for c in _key_candidates(shared):
        parts_a = [(t, {c: cols[norm(a["cols"][c])]}) for t, cols in a["parts"] if norm(a["cols"][c]) in cols]
        parts_b = [(t, {c: cols[norm(b["cols"][c])]}) for t, cols in b["parts"] if norm(b["cols"][c]) in cols]
        if not parts_a or not parts_b:
            continue
        ka, kb = _key(conn, parts_a, [c]), _key(conn, parts_b, [c])
        if ka is None or kb is None:
            continue

        both = _values(conn, parts_a, c) & _values(conn, parts_b, c)
        return {"a": a["cols"][c], "b": b["cols"][c], "shared": len(both)}
    return None


def _shape(v) -> str:
    """The written form of a value: letters -> a, digits -> 9, runs collapsed (`P018` -> `a9`, `R-00012` -> `a-9`,
    `Keiko Garrison` -> `a a`, `2026-01-05T13:57:00Z` -> `9-9-9a9:9:9a`); numbers -> `num`."""
    if isinstance(v, (int, float)):
        return "num"
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[0-9]", "9", re.sub(r"[A-Za-z]", "a", str(v).strip())))


def _forms(conn, parts: list[tuple[str, dict]], col: str) -> tuple[set[str], object]:
    vals = []
    for t, cols in parts[:20]:
        q = quote_ident(cols[col])
        vals += [r[0] for r in conn.execute(f"SELECT DISTINCT {q} FROM {quote_ident(t)} WHERE {q} IS NOT NULL LIMIT 20")]
    return {_shape(v) for v in vals}, (vals[0] if vals else None)


def _form_mismatches(conn, a: dict, b: dict, shared: list[str]) -> list[dict]:
    """Matched columns whose values are written in different forms in the two groups (an id vs a name, a date vs a
    timestamp): combining them needs a mapping, so the catalog says so."""
    out = []
    for c in shared:
        pa = [(t, {c: cols[norm(a["cols"][c])]}) for t, cols in a["parts"] if norm(a["cols"][c]) in cols]
        pb = [(t, {c: cols[norm(b["cols"][c])]}) for t, cols in b["parts"] if norm(b["cols"][c]) in cols]
        if not pa or not pb:
            continue
        (sa, ea), (sb, eb) = _forms(conn, pa, c), _forms(conn, pb, c)
        if sa and sb and not (sa & sb):
            out.append({"a": [a["cols"][c], str(ea)[:40]], "b": [b["cols"][c], str(eb)[:40]]})
    return out


def _pattern(files: list[str]) -> str:
    """The members' files as one pattern (`notes/weekly/*.md`) or the first and the count."""
    dirs = {PurePosixPath(f).parent.as_posix() for f in files}
    exts = {PurePosixPath(f).suffix for f in files}
    if len(files) == 1:
        return f"(sheets of {files[0]})"
    if len(dirs) == 1 and len(exts) == 1:
        d = dirs.pop()
        return f"({'' if d == '.' else d + '/'}*{exts.pop()})"
    return f"({files[0]}, ...)"


def load(store: Store) -> dict:
    raw = store.get_meta(UNION_META)
    if not raw:
        return {}
    try:
        info = json.loads(raw)
    except ValueError:
        return {}
    return info if isinstance(info, dict) else {}


def view_members(store: Store) -> dict[str, list[str]]:
    """View name -> its member tables in rid order (empty without views)."""
    return {v["name"]: list(v["members"]) for v in load(store).get("views", [])}


def expand_lineage(traced: dict[str, set[int]], members: dict[str, list[str]]) -> dict[str, set[int]]:
    """Lineage of views mapped to the member tables (`k * RID_STRIDE + rid` -> member k's rid)."""
    out: dict[str, set[int]] = {}
    for table, rids in traced.items():
        names = members.get(table)
        if names is None:
            out.setdefault(table, set()).update(rids)
            continue
        for r in rids:
            k, rid = divmod(int(r), RID_STRIDE)
            if 0 <= k < len(names):
                out.setdefault(names[k], set()).add(rid)
    return out


# --- rendering ------------------------------------------------------------------------------------------------------
def _key_line(v: dict) -> str:
    if not v.get("key"):
        return "no key column found: check for records listed in more than one file before adding them up"
    if v["key_shared"]:
        return (f"{v['key_shared']} `{v['key']}` values occur in more than one file (the same record listed twice): "
                f"count DISTINCT `{v['key']}` or deduplicate before adding up")  # fmt: skip
    return f"every `{v['key']}` value occurs in one file only (no record is listed twice)"


def _related_line(r: dict, this: str) -> str:
    other, label, rows = (r["b"], r["b_label"], r["b_rows"]) if r["a"] == this else (r["a"], r["a_label"], r["a_rows"])
    mine, theirs = (0, 1) if r["a"] == this else (1, 0)
    cols = ", ".join(f"{p[mine]}~{p[theirs]}" if p[0] != p[1] else p[0] for p in r["columns"])
    line = f"{other} ({label}; {rows} rows; matching columns {cols})"
    forms = r.get("forms") or []
    if forms:
        bits = []
        for f in forms:
            x, y = (f["a"], f["b"]) if r["a"] == this else (f["b"], f["a"])
            bits.append(f"{x[0]} like {x[1]!r} vs {y[0]} like {y[1]!r}")
        line += "; values written differently (map them, e.g. by a lookup table, before filtering on them): " + \
            "; ".join(bits)
    k = r.get("key")
    if k:
        a, b = (k["a"], k["b"]) if r["a"] == this else (k["b"], k["a"])
        line += (f"; {k['shared']} `{a}`/`{b}` values in both (same records listed twice: deduplicate)" if k["shared"]
                 else f"; no `{a}`/`{b}` value in both (different records)")  # fmt: skip
    return line


def _related_of(info: dict, name: str) -> list[dict]:
    return [r for r in info.get("related", []) if name in (r["a"], r["b"])][:MAX_RELATED]


def catalog_lines(store: Store) -> list[str]:
    """The catalog block of the source list: every union view, and the related groups of each view and table."""
    info = load(store)
    views = info.get("views") or []
    related = info.get("related") or []
    if not views and not related:
        return []
    lines = ["", ("Records of the same kind spread over several files (query these for totals over ALL records; the "
                  "per-file tables stay queryable; a record appears in the total once per file that lists it):")]
    for v in views[:MAX_CATALOG_GROUPS]:
        lines.append(f"- SQL view {v['name']}: the rows of {len(v['members'])} tables from {v['files']} files "
                     f"{v['pattern']}, {v['rows']} rows; column {SOURCE_FILE_COL} names the file; columns: "
                     f"{', '.join(v['columns'])}; {_key_line(v)}")  # fmt: skip
        for r in _related_of(info, v["name"]):
            lines.append(f"  same kind of record (UNION ALL the matching columns for a complete total): "
                         f"{_related_line(r, v['name'])}")  # fmt: skip
    if len(views) > MAX_CATALOG_GROUPS:
        lines.append(f"- ... {len(views) - MAX_CATALOG_GROUPS} more views: " + ", ".join(v["name"] for v in views[MAX_CATALOG_GROUPS:]))
    shown = {v["name"] for v in views[:MAX_CATALOG_GROUPS]}
    for r in related:
        if r["a"] in shown or r["b"] in shown:
            continue
        lines.append(f"- table {r['a']} ({r['a_label']}) holds the same kind of record as {_related_line(r, r['a'])}")
    return lines


def table_notes(store: Store, tables: list[str]) -> list[str]:
    """Notes for a run_sql result that read `tables`: a member table names its view, a view or table names the
    related groups the query did not read."""
    info = load(store)
    if not info:
        return []
    used = {t.lower() for t in tables}
    notes = []
    for v in info.get("views", []):
        hit = [t for t in v["members"] if t.lower() in used]
        if hit and v["name"].lower() not in used:
            notes.append(f"note: {hit[0]} is 1 of {len(v['members'])} tables with the same columns from {v['files']} "
                         f"files {v['pattern']}; the SQL view {v['name']} holds all of their {v['rows']} rows (column "
                         f"{SOURCE_FILE_COL}); a total over all records needs the view")  # fmt: skip
    for r in info.get("related", []):
        for this, other in ((r["a"], r["b"]), (r["b"], r["a"])):
            if this.lower() in used and other.lower() not in used:
                notes.append(f"note: other files hold the same kind of record as {this}: {_related_line(r, this)}; "
                             "if the question is about all records, include them (UNION ALL the matching columns)")
    return notes
