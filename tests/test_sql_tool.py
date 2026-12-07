import json
import sqlite3
import time

import pytest

from omnirag.store import ColumnSpec, Store
from omnirag.tools import ToolResult, ToolSpec, run_sql
from omnirag.tools import sql as sql_tool
from omnirag.tools.sql import DENIED_FUNCTIONS, LINEAGE_CAP, _authorize, _ReadOnlyDB

RUN_COLS = [ColumnSpec("project", "TEXT"), ColumnSpec("gpu", "TEXT"), ColumnSpec("cost", "REAL", unit="USD")]
RUNS = [  # rid: project, gpu, cost
    ("A", "H100", 10.5),  # 1
    ("B", "H200", 20.0),  # 2
    ("A", "H200", 5.25),  # 3
    ("C", "A100", 7.0),  # 4
    ("A", "A100", 1.0),  # 5
    ("B", "H100", 3.0),  # 6
]
PROJ_COLS = [ColumnSpec("code", "TEXT"), ColumnSpec("team", "TEXT")]
PROJECTS = [("A", "speech"), ("B", "vision"), ("C", "speech")]


def add_table(store, tmp_path, relpath, cols, rows):
    f = tmp_path / "src.bin"
    f.write_bytes(relpath.encode())
    sid = store.add_source(relpath, f, "csv", "test")
    return store.add_table(sid, None, "csv", cols, rows).table_name


@pytest.fixture
def store(tmp_path):
    s = Store.create(tmp_path / "index")
    assert add_table(s, tmp_path, "data/runs.csv", RUN_COLS, RUNS) == "runs"
    assert add_table(s, tmp_path, "data/projects.csv", PROJ_COLS, PROJECTS) == "projects"
    return s


def ok(res: ToolResult) -> ToolResult:
    assert res.error is None, res.content
    return res


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO runs (project, gpu, cost) VALUES ('Z', 'H100', 1)",
        "UPDATE runs SET cost = 0",
        "DELETE FROM runs",
        "DROP TABLE runs",
        "ATTACH DATABASE 'other.db' AS other",
        "PRAGMA table_info(runs)",
        "CREATE TABLE t (x INTEGER)",
        "SELECT 1; SELECT 2",
        "SELECT * FROM runs; DROP TABLE runs",
        "",
    ],
)
def test_rejects_everything_but_one_select(store, sql):
    res = run_sql(store, sql)
    assert res.error and res.content.startswith("error: ")
    assert res.evidence_ids == []
    assert len(ok(run_sql(store, "SELECT * FROM runs")).data["rows"]) == len(RUNS)


@pytest.mark.parametrize(
    "sql",
    ["SELECT readfile('/etc/passwd')", "SELECT load_extension('mod_spatialite')", "SELECT fts3_tokenizer('simple')"],
)
def test_denied_functions_return_errors(store, sql):
    res = run_sql(store, sql)
    assert res.error and res.evidence_ids == []


def test_authorizer_allows_only_reads():
    allowed = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE)
    for action in allowed:
        assert _authorize(action, None, "sum", "main", None) == sqlite3.SQLITE_OK
    for action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE, sqlite3.SQLITE_PRAGMA,
                   sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_CREATE_TABLE, sqlite3.SQLITE_TRANSACTION):  # fmt: skip
        assert _authorize(action, "runs", None, "main", None) == sqlite3.SQLITE_DENY
    for fn in DENIED_FUNCTIONS:
        assert _authorize(sqlite3.SQLITE_FUNCTION, None, fn.upper(), None, None) == sqlite3.SQLITE_DENY


def test_timeout_on_endless_recursive_cte(store):
    sql = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT COUNT(*) FROM r"
    t0 = time.monotonic()
    res = run_sql(store, sql, timeout_s=0.2)
    assert time.monotonic() - t0 < 5
    assert res.error == "query timed out after 0.2 s; add filters or aggregate"
    assert res.evidence_ids == []


def test_sum_with_where_traces_matching_rows(store):
    res = ok(run_sql(store, "SELECT SUM(cost) AS total FROM runs WHERE project = 'A'"))
    d = res.data
    assert d["columns"] == ["total"] and d["rows"] == [[16.75]]
    assert d["lineage"] == {"runs": [1, 3, 5]} and d["lineage_counts"] == {"runs": 3}
    assert d["lineage_exact"] is True and d["lineage_note"] is None


def test_unrecognised_aggregate_still_traces_all_rows(store):
    # sqlglot keeps total() as an anonymous function; it must not be traced like a plain select
    res = ok(run_sql(store, "SELECT total(cost) FROM runs WHERE gpu = 'H100'"))
    assert res.data["rows"] == [[13.5]]
    assert res.data["lineage"] == {"runs": [1, 6]}


def test_join_lineage_covers_both_tables(store):
    sql = (
        "SELECT p.team, SUM(r.cost) FROM runs AS r JOIN projects AS p ON r.project = p.code "
        "WHERE p.team = 'speech' GROUP BY p.team"
    )
    d = ok(run_sql(store, sql)).data
    assert d["rows"] == [["speech", 23.75]]
    assert d["lineage"] == {"runs": [1, 3, 4, 5], "projects": [1, 3]}
    assert d["lineage_counts"] == {"runs": 4, "projects": 2} and d["lineage_exact"] is True


def test_plain_select_lineage_matches_returned_rows(store):
    sql = "SELECT _rid, project, cost FROM runs WHERE cost > 2 ORDER BY cost DESC LIMIT 3"
    d = ok(run_sql(store, sql)).data
    assert d["columns"] == ["_rid", "project", "cost"]
    assert d["rows"] == [[2, "B", 20.0], [1, "A", 10.5], [4, "C", 7.0]]
    assert d["lineage"] == {"runs": [1, 2, 4]} and d["lineage_exact"] is True


def test_plain_join_with_quoted_aliases(store):
    sql = (
        'SELECT "R".gpu, "P"."team" FROM "runs" AS "R" JOIN projects "P" ON "R".project = "P".code '
        'WHERE "P".team = \'vision\' ORDER BY "R"._rid'
    )
    d = ok(run_sql(store, sql)).data
    assert d["columns"] == ["gpu", "team"] and d["rows"] == [["H200", "vision"], ["H100", "vision"]]
    assert d["lineage"] == {"runs": [2, 6], "projects": [2]} and d["lineage_exact"] is True


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM runs",
        "SELECT r.*, p.team FROM runs r, projects p WHERE r.project = p.code AND p.team = 'speech'",
        "SELECT p.code, r.cost FROM projects p LEFT JOIN runs r ON r.project = p.code AND r.cost > 100",
        "SELECT substr(gpu, 1, 2) AS fam, ifnull(cost, 0) / 2, cost IS NOT NULL FROM runs WHERE gpu GLOB 'H*'",
        "SELECT project FROM runs WHERE project NOT IN ('B') ORDER BY 1 LIMIT -1 OFFSET 1",
    ],
)
def test_plain_rewrite_returns_the_original_rows(store, sql):
    direct = sqlite3.connect(store.records_path)
    expected = [list(r) for r in direct.execute(sql).fetchall()]
    direct.close()
    d = ok(run_sql(store, sql)).data
    assert sorted(d["rows"], key=repr) == sorted(expected, key=repr)  # unordered queries may come back reordered
    assert not any(c.startswith("__omni_rid_") for c in d["columns"])


def test_left_join_skips_unmatched_side(store):
    sql = "SELECT p.code, r.cost FROM projects p LEFT JOIN runs r ON r.project = p.code AND r.cost > 100"
    d = ok(run_sql(store, sql)).data
    assert d["lineage"] == {"projects": [1, 2, 3], "runs": []}


def test_having_marks_lineage_inexact(store):
    sql = "SELECT project, SUM(cost) FROM runs GROUP BY project HAVING SUM(cost) > 10 ORDER BY project"
    d = ok(run_sql(store, sql)).data
    assert d["rows"] == [["A", 16.75], ["B", 23.0]]
    assert d["lineage_exact"] is False and "HAVING" in d["lineage_note"]
    assert d["lineage"] == {"runs": [1, 2, 3, 4, 5, 6]}  # over-approximation: every row that passed WHERE


def test_subquery_tables_mark_lineage_inexact(store):
    sql = "SELECT SUM(cost) FROM runs WHERE project IN (SELECT code FROM projects WHERE team = 'speech')"
    d = ok(run_sql(store, sql)).data
    assert d["lineage"] == {"runs": [1, 3, 4, 5]}
    assert d["lineage_exact"] is False and "projects" in d["lineage_note"]


@pytest.mark.parametrize(
    ("sql", "word"),
    [
        ("SELECT project FROM runs UNION SELECT code FROM projects", "set operation"),
        ("WITH a AS (SELECT * FROM runs WHERE project = 'A') SELECT SUM(cost) FROM a", "WITH"),
        ("SELECT SUM(c) FROM (SELECT cost AS c FROM runs)", "subquery"),
    ],
)
def test_untraceable_queries_have_no_lineage(store, sql, word):
    res = ok(run_sql(store, sql))
    d = res.data
    assert d["lineage"] is None and d["lineage_exact"] is False
    assert word in d["lineage_note"]
    assert "lineage: none (" in res.content


def test_lineage_query_failure_never_fails_the_query(store):
    # SQLite lets WHERE use a result alias; the lineage query has no such alias and fails
    d = ok(run_sql(store, "SELECT COUNT(*) AS n, cost * 2 AS c2 FROM runs WHERE c2 > 10")).data
    assert d["rows"][0][0] == 4
    assert d["lineage"] is None and d["lineage_exact"] is False
    assert "lineage query failed" in d["lineage_note"]


def test_error_hint_lists_tables_and_columns(store):
    res = run_sql(store, "SELECT * FROM nope")
    assert "no such table: nope" in res.error and "available tables: projects, runs" in res.error
    res = run_sql(store, "SELECT r.bogus FROM runs r")
    assert "no such column" in res.error
    assert "columns of runs: _rid INTEGER, project TEXT, gpu TEXT, cost REAL" in res.error
    assert res.content == f"error: {res.error}" and res.evidence_ids == []


def test_resolving_the_evidence_gives_the_same_rows(store):
    res = ok(run_sql(store, "SELECT project, gpu, cost FROM runs WHERE cost < 10 ORDER BY _rid"))
    (eid,) = res.evidence_ids
    assert eid.startswith("sql:")
    ev = store.resolve(eid)
    assert ev.data["rows"] == res.data["rows"] == [["A", "H200", 5.25], ["C", "A100", 7.0], ["A", "A100", 1.0],
                                                   ["B", "H100", 3.0]]  # fmt: skip
    assert ev.data["lineage"] == {"runs": [3, 4, 5, 6]} and ev.data["lineage_exact"] is True
    assert ev.data["sql"].startswith("SELECT project")
    assert run_sql(store, "SELECT project, gpu, cost FROM runs WHERE cost < 10 ORDER BY _rid").evidence_ids == [eid]


def test_content_table_and_json_styles(store):
    sql = "SELECT project, cost FROM runs WHERE project = 'A' ORDER BY _rid"
    res = ok(run_sql(store, sql, max_rows_model=2))
    lines = res.content.splitlines()
    assert lines[0] == f"evidence: {res.evidence_ids[0]}"
    assert lines[1:5] == ["| project | cost |", "| --- | --- |", "| A | 10.5 |", "| A | 5.25 |"]
    assert lines[5:] == ["rows: 3 (showing 2)", "lineage: runs 3 rows"]
    res = ok(run_sql(store, sql, max_rows_model=1, style="json"))
    lines = res.content.splitlines()
    assert json.loads(lines[1]) == {"project": "A", "cost": 10.5}
    assert lines[2:] == ["rows: 3 (showing 1)", "lineage: runs 3 rows"]


def test_lineage_keeps_at_most_10000_rids_with_exact_counts(tmp_path):
    s = Store.create(tmp_path / "big")
    add_table(s, tmp_path, "big.csv", [ColumnSpec("v", "INTEGER")], [(i,) for i in range(LINEAGE_CAP + 50)])
    d = ok(run_sql(s, "SELECT COUNT(*) FROM big WHERE v >= 0")).data
    assert d["lineage_counts"] == {"big": LINEAGE_CAP + 50}
    assert d["lineage"]["big"] == list(range(1, LINEAGE_CAP + 1))
    assert "first 10000 of 10050" in d["lineage_note"]
    assert len(s.resolve(d["evidence_id"]).data["rows"]) == 1


def test_evidence_keeps_first_200_rows(tmp_path):
    s = Store.create(tmp_path / "rows")
    add_table(s, tmp_path, "t.csv", [ColumnSpec("v", "INTEGER")], [(i,) for i in range(250)])
    res = ok(run_sql(s, "SELECT v FROM t", max_rows_model=5))
    assert res.data["row_count"] == 250 and len(res.data["rows"]) == 250
    assert len(s.resolve(res.evidence_ids[0]).data["rows"]) == 200
    assert "rows: 250 (showing 5)" in res.content


def test_row_cap_truncates_and_lineage_follows_returned_rows(store, monkeypatch):
    monkeypatch.setattr(sql_tool, "ROW_CAP", 4)
    res = ok(run_sql(store, "SELECT _rid FROM runs ORDER BY _rid"))
    d = res.data
    assert d["truncated_at_cap"] is True and d["row_count"] == 4
    assert d["lineage"] == {"runs": [1, 2, 3, 4]} and d["lineage_exact"] is False
    assert "truncated at 4 rows" in d["lineage_note"]
    assert "result truncated at 4 rows" in res.content


def test_truncated_aggregate_lineage_is_not_exact(store, monkeypatch):
    monkeypatch.setattr(sql_tool, "ROW_CAP", 1)
    d = ok(run_sql(store, "SELECT project, SUM(cost) FROM runs GROUP BY project ORDER BY project")).data
    assert d["truncated_at_cap"] is True and d["rows"] == [["A", 16.75]]
    assert d["lineage"] == {"runs": [1, 2, 3, 4, 5, 6]}  # every row that passed WHERE, not just group A
    assert d["lineage_exact"] is False and "truncated at 1 rows" in d["lineage_note"]


def test_deeply_nested_query_is_an_error_result(store):
    res = run_sql(store, "SELECT " + "(" * 300 + "1" + ")" * 300)
    assert res.error and "nested too deeply" in res.error and res.evidence_ids == []


@pytest.mark.parametrize("sql", ["SELECT '\ud800'", "SELECT 1\x00", "SELECT " + " + ".join(["1"] * 3000)])
def test_pathological_text_is_an_error_result(store, sql):
    res = run_sql(store, sql)
    assert res.error and res.evidence_ids == []


def test_read_only_connection_rejects_writes_without_the_parser(store):
    db = _ReadOnlyDB(store.records_path, timeout_s=5)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            db.query("DELETE FROM runs")
        db.conn.set_authorizer(None)  # what remains is mode=ro and query_only
        assert db.query("PRAGMA query_only")[1] == [(1,)]
        for write in ("DELETE FROM runs", "UPDATE runs SET cost = 0", "CREATE TABLE t (x INTEGER)"):
            with pytest.raises(sqlite3.OperationalError, match="readonly|read-only|query_only"):
                db.query(write)
    finally:
        db.close()
    assert len(ok(run_sql(store, "SELECT * FROM runs")).data["rows"]) == len(RUNS)


def test_tool_spec_to_openai(store):
    spec = ToolSpec("run_sql", "Run one read-only SELECT.", {"type": "object", "properties": {}}, run_sql)
    assert spec.to_openai() == {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Run one read-only SELECT.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
