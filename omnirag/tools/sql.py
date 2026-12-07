"""Read-only SQL over the data tables; every result is registered as evidence together with its row lineage."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from omnirag.store import Store, unions
from omnirag.tools.base import ToolResult

ROW_CAP = 100_000  # rows fetched per query
EVIDENCE_ROWS = 200  # rows kept in the evidence payload
LINEAGE_CAP = 10_000  # rids kept per table (counts stay exact)
DENIED_FUNCTIONS = frozenset({"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"})
_ALLOWED_ACTIONS = frozenset(
    {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
)
# SQLite aggregates that sqlglot may keep as anonymous functions rather than aggregate nodes.
_ANON_AGGREGATES = frozenset(
    {
        "total", "string_agg", "json_group_array", "json_group_object", "jsonb_group_array", "jsonb_group_object",
        "median", "percentile", "percentile_cont", "percentile_disc",
    }
)  # fmt: skip
_RID_ALIAS = "__omni_rid_"
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _authorize(action: int, arg1: str | None, arg2: str | None, db_name: str | None, source: str | None) -> int:
    """SQLite authorizer: selects, reads, functions and recursive CTEs only; some functions are always denied."""
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in DENIED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


class _Timeout(Exception):
    """The progress handler aborted a statement at its deadline."""


class _ReadOnlyDB:
    """A read-only connection to records.sqlite; every statement runs under the authorizer and a deadline."""

    def __init__(self, path: Path, timeout_s: float):
        self.timeout_s = timeout_s
        self._deadline = math.inf
        self._timed_out = False
        self.conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        self.conn.execute("PRAGMA query_only = ON")
        self.conn.set_authorizer(_authorize)
        self.conn.set_progress_handler(self._tick, 1000)

    def _tick(self) -> int:
        if time.monotonic() > self._deadline:
            self._timed_out = True
            return 1
        return 0

    def query(self, sql: str, cap: int | None = None) -> tuple[list[str], list[tuple], bool]:
        """Columns, up to `cap` rows (all when None) and whether more rows existed. Raises _Timeout or sqlite3.Error."""
        self._deadline, self._timed_out = time.monotonic() + self.timeout_s, False
        try:
            cur = self.conn.execute(sql)
            rows = cur.fetchall() if cap is None else cur.fetchmany(cap + 1)
            cols = [d[0] for d in cur.description or ()]
            cur.close()
        except sqlite3.OperationalError:
            if self._timed_out:
                raise _Timeout from None
            raise
        finally:
            self._deadline = math.inf
        if cap is not None and len(rows) > cap:
            return cols, rows[:cap], True
        return cols, rows, False

    def close(self) -> None:
        self.conn.close()


@dataclass
class _Lineage:
    """How a query is traced.

    `plain`: rids ride along in the result rows; `filter`: every row passing FROM/JOIN/WHERE; `none`: not traced.
    """

    mode: str
    sources: list[tuple[str, str]] = field(default_factory=list)  # (alias in the query, data table)
    exact: bool = True
    notes: list[str] = field(default_factory=list)

    def untraced(self, note: str) -> _Lineage:
        self.mode, self.exact = "none", False
        self.notes.append(note)
        return self


def _parse(sql: Any) -> tuple[exp.Expression | None, str | None]:
    if not isinstance(sql, str) or not sql.strip():
        return None, "sql must be a non-empty string"
    try:
        sql.encode("utf-8")
    except UnicodeEncodeError:
        return None, "sql must be valid UTF-8 text (it contains a lone surrogate)"
    try:
        stmts = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except SqlglotError as e:
        return None, f"could not parse SQL: {_ANSI.sub('', str(e))}"
    except RecursionError:
        return None, "could not parse SQL: the query is nested too deeply"
    if len(stmts) != 1:
        return None, f"exactly one statement is allowed, got {len(stmts)}"
    if not isinstance(stmts[0], (exp.Select, exp.SetOperation)):
        return None, f"only read-only SELECT queries are allowed, got {stmts[0].key.upper()}"
    return stmts[0], None


def _plan(stmt: exp.Expression, tables: dict[str, str]) -> _Lineage:
    """Decide how to trace `stmt`; `tables` maps lower-case data table names to their registered names."""
    if isinstance(stmt, exp.SetOperation):
        return _Lineage("none").untraced("set operations (UNION/INTERSECT/EXCEPT) are not traced")
    if stmt.ctes:
        return _Lineage("none").untraced("queries with WITH (CTEs) are not traced")
    from_ = stmt.args.get("from_")
    items = ([from_.this] if from_ else []) + [j.this for j in stmt.args.get("joins") or []]
    # the top-level SELECT without descending into nested queries (those are yielded, not entered)
    scope = list(stmt.walk(prune=lambda n: n is not stmt and isinstance(n, exp.Query)))
    sources = []
    for item in items:
        if not isinstance(item, exp.Table) or not isinstance(item.this, exp.Identifier):
            return _Lineage("none").untraced("FROM/JOIN reads a subquery or table function, which is not traced")
        table = tables.get(item.name.lower())
        if item.args.get("catalog") or item.db.lower() not in ("", "main") or table is None:
            return _Lineage("none").untraced(f"{item.sql(dialect='sqlite')} is not a data table, so it is not traced")
        sources.append((item.alias_or_name, table))
    if sum(isinstance(n, exp.Table) for n in scope) != len(sources):
        return _Lineage("none").untraced("FROM clause shape is not supported for lineage")
    lin = _Lineage("plain", sources)
    if not sources:
        lin.notes.append("query reads no data tables")
    nested = [n for n in scope if n is not stmt and isinstance(n, exp.Query)]
    inner = sorted({t.name for q in nested for t in q.find_all(exp.Table)})
    if inner:
        lin.exact = False
        lin.notes.append(f"tables read inside subqueries are not traced: {', '.join(inner)}")
    aggregated = any(
        isinstance(n, (exp.AggFunc, exp.Window))
        or (isinstance(n, exp.Anonymous) and n.name.lower() in _ANON_AGGREGATES)
        for n in scope
    )
    if aggregated or any(stmt.args.get(k) for k in ("group", "distinct", "having")):
        lin.mode = "filter"
        if any(stmt.args.get(k) for k in ("having", "limit", "offset")):
            lin.exact = False
            lin.notes.append(
                "HAVING/LIMIT drop rows after aggregation; lineage lists every row that passed FROM/JOIN/WHERE "
                "(over-approximation)"
            )
    return lin


def _rid_column(alias: str) -> exp.Column:
    return exp.column("_rid", table=exp.to_identifier(alias, quoted=True))


def _plain_sql(stmt: exp.Select, sources: list[tuple[str, str]]) -> str:
    """The query with `<alias>._rid AS __omni_rid_<k>` appended to the projection for every base table."""
    q = stmt.copy()
    for k, (alias, _) in enumerate(sources):
        q.select(exp.alias_(_rid_column(alias), f"{_RID_ALIAS}{k}"), copy=False)
    return q.sql(dialect="sqlite")


def _filter_sql(stmt: exp.Select, alias: str) -> str:
    """`SELECT DISTINCT <alias>._rid` over the query's own FROM, JOINs and WHERE."""
    q = exp.select(_rid_column(alias)).distinct()
    q.set("from_", stmt.args["from_"].copy())
    if stmt.args.get("joins"):
        q.set("joins", [j.copy() for j in stmt.args["joins"]])
    if stmt.args.get("where"):
        q.set("where", stmt.args["where"].copy())
    return q.sql(dialect="sqlite")


def _execute(
    db: _ReadOnlyDB, sql: str, stmt: exp.Expression, plan: _Lineage
) -> tuple[list[str], list[tuple], bool, dict[str, set[int]] | None]:
    """Run the query and trace it: (columns, rows, truncated_at_cap, rids per table or None)."""
    if plan.mode == "plain" and plan.sources:
        k = len(plan.sources)
        try:
            cols, rows, truncated = db.query(_plain_sql(stmt, plan.sources), ROW_CAP)
        except (sqlite3.Error, SqlglotError, RecursionError) as e:
            cols, rows, truncated = db.query(sql, ROW_CAP)  # the user's own text; its errors are the user's
            plan.untraced(f"lineage rewrite failed ({type(e).__name__}: {e}), so the result is not traced")
            return cols, rows, truncated, None
        lineage: dict[str, set[int]] = {t: set() for _, t in plan.sources}
        for row in rows:
            for (_, t), rid in zip(plan.sources, row[-k:]):
                if rid is not None:  # the unmatched side of an outer join
                    lineage[t].add(rid)
        if truncated:
            plan.exact = False
            plan.notes.append(f"result truncated at {ROW_CAP} rows; lineage covers the returned rows only")
        return cols[:-k], [r[:-k] for r in rows], truncated, lineage
    cols, rows, truncated = db.query(sql, ROW_CAP)
    if plan.mode == "none":
        return cols, rows, truncated, None
    lineage = {t: set() for _, t in plan.sources}
    for alias, t in plan.sources:
        try:
            _, rid_rows, _ = db.query(_filter_sql(stmt, alias))
        except _Timeout:
            plan.untraced(f"lineage query timed out after {db.timeout_s:g} s")
            return cols, rows, truncated, None
        except (sqlite3.Error, SqlglotError, RecursionError) as e:
            plan.untraced(f"lineage query failed ({type(e).__name__}: {e})")
            return cols, rows, truncated, None
        lineage[t].update(r[0] for r in rid_rows if r[0] is not None)
    if truncated:
        plan.exact = False
        plan.notes.append(
            f"result truncated at {ROW_CAP} rows; lineage lists every row that passed FROM/JOIN/WHERE, "
            "including rows behind results that were not returned"
        )
    return cols, rows, truncated, lineage


def _sqlite_error(store: Store, stmt: exp.Expression, err: Exception) -> str:
    text = str(err)
    msg = f"sqlite error: {text}"
    if "not authorized" in text:
        return msg + " (only read-only SELECT queries over the data tables are allowed)"
    if "no such table" in text or "no such column" in text:
        infos = store.list_tables()
        current = store.list_tables(archived=False)  # earlier versions' tables are queryable but not listed
        msg += "\navailable tables: " + (", ".join(t.table_name for t in current) or "(none)")
        views = unions.load(store).get("views") or []
        if views:
            msg += "\nunion views: " + "; ".join(f"{v['name']} ({', '.join(['source_file', *v['columns']])})"
                                                for v in views)  # fmt: skip
        used = {t.name.lower() for t in stmt.find_all(exp.Table)}
        for t in infos:
            if t.table_name.lower() in used:
                cols = ", ".join(["_rid INTEGER", *(f"{c.name} {c.type}" for c in t.columns)])
                msg += f"\ncolumns of {t.table_name}: {cols}"
    return msg


def _cell(v: Any) -> Any:
    return "x'" + v.hex() + "'" if isinstance(v, bytes) else v


def _text(v: Any) -> str:
    if v is None:
        return "NULL"
    return str(v).replace("|", "\\|").replace("\n", "\\n")


def _json_keys(cols: list[str]) -> list[str]:
    """Column names made unique for JSON objects (`id`, `id_2`, ...)."""
    keys: list[str] = []
    for c in cols:
        key, n = c, 2
        while key in keys:
            key, n = f"{c}_{n}", n + 1
        keys.append(key)
    return keys


def _render(eid: str | None, cols: list[str], rows: list[list], k: int, style: str, p: dict, truncated: bool) -> str:
    shown = rows[: max(k, 0)]
    lines = [f"evidence: {eid}"] if eid else []
    if style == "table":
        lines.append("| " + " | ".join(_text(c) for c in cols) + " |")
        lines.append("|" + " --- |" * len(cols))
        lines += ["| " + " | ".join(_text(v) for v in r) + " |" for r in shown]
    else:
        keys = _json_keys(cols)
        lines += [json.dumps(dict(zip(keys, r)), ensure_ascii=False, default=str) for r in shown]
    lines.append(f"rows: {len(rows)} (showing {len(shown)})")
    if truncated:
        lines.append(f"result truncated at {ROW_CAP} rows; add filters or aggregate")
    if p["lineage"]:
        lines += [f"lineage: {t} {n} rows" for t, n in p["lineage_counts"].items()]
        if p["lineage_note"]:
            lines.append(f"lineage note: {p['lineage_note']}")
    else:
        lines.append("lineage: none" + (f" ({p['lineage_note']})" if p["lineage_note"] else ""))
    return "\n".join(lines)


def run_sql(
    store: Store,
    sql: str,
    *,
    timeout_s: float = 10,
    max_rows_model: int = 50,
    style: str = "table",
    register: bool = True,
) -> ToolResult:
    """Run one read-only SELECT on the data tables and register the result, with row lineage, as `sql:` evidence.

    With `register=False` (internal validation, e.g. card examples) nothing is written to the store and the result
    carries no evidence id.
    """
    if style not in ("table", "json"):
        raise ValueError(f"style must be 'table' or 'json', got {style!r}")
    stmt, problem = _parse(sql)
    if stmt is None:
        return ToolResult.failure(problem or "invalid query")
    views = unions.view_members(store)  # union views (freeze-9 L1): traced like tables, mapped to their members
    names = {t.table_name.lower(): t.table_name for t in store.list_tables()}
    names.update({v.lower(): v for v in views})
    plan = _plan(stmt, names)
    db = _ReadOnlyDB(store.records_path, timeout_s)
    try:
        cols, raw, truncated, traced = _execute(db, sql, stmt, plan)
        if traced is not None and views:
            traced = unions.expand_lineage(traced, views)
    except _Timeout:
        return ToolResult.failure(f"query timed out after {timeout_s:g} s; add filters or aggregate")
    except (sqlite3.Error, sqlite3.Warning) as e:
        return ToolResult.failure(_sqlite_error(store, stmt, e))
    finally:
        db.close()

    rows = [[_cell(v) for v in r] for r in raw]
    lineage: dict[str, list[int]] | None = None
    counts: dict[str, int] | None = None
    if traced is not None:
        lineage, counts = {}, {}
        for t, rids in traced.items():
            ordered = sorted(rids)
            counts[t], lineage[t] = len(ordered), ordered[:LINEAGE_CAP]
            if len(ordered) > LINEAGE_CAP:
                plan.notes.append(f"{t}: lineage lists the first {LINEAGE_CAP} of {len(ordered)} rids")
    payload = {
        "sql": sql.strip(),
        "columns": cols,
        "rows": rows[:EVIDENCE_ROWS],
        "row_count": len(rows),
        "truncated_at_cap": truncated,
        "lineage": lineage,
        "lineage_counts": counts,
        "lineage_exact": traced is not None and plan.exact,
        "lineage_note": "; ".join(plan.notes) or None,
    }
    eid = store.register_evidence("sql", payload) if register else None
    content = _render(eid, cols, rows, max_rows_model, style, payload, truncated)
    data = {"evidence_id": eid, **payload, "rows": rows}
    return ToolResult(content=content, evidence_ids=[eid] if eid else [], data=data)
