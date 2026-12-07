"""Freeze-9 L1: cross-file union views, related tables and their double-counting guard (omnirag/store/unions.py)."""

from __future__ import annotations

from pathlib import Path

from omnirag.config import load_config
from omnirag.ingest.cards import cards_for_prompt
from omnirag.ingest.fingerprint import ingest_fingerprint
from omnirag.store import ChunkSpec, ColumnSpec, Store, unions
from omnirag.tools import run_sql


def _src(store: Store, tmp: Path, rel: str, fmt: str, text: str | None = None) -> str:
    p = tmp / rel.replace("/", "_")
    p.write_text(rel)
    sid = store.add_source(rel, p, fmt, "builtin")
    if text:
        store.add_chunks(sid, [ChunkSpec(text)])
    return sid


RUN_COLS = [ColumnSpec("run_id", "TEXT"), ColumnSpec("project_code", "TEXT"), ColumnSpec("num_gpus", "INTEGER"),
            ColumnSpec("start_ts", "TEXT"), ColumnSpec("gpu_hours", "REAL"), ColumnSpec("status", "TEXT"),
            ColumnSpec("owner_id", "TEXT")]  # fmt: skip
NOTE_COLS = [ColumnSpec("run", "TEXT"), ColumnSpec("project", "TEXT"), ColumnSpec("gpus", "INTEGER"),
             ColumnSpec("start_utc", "TEXT"), ColumnSpec("GPU-hours", "REAL"), ColumnSpec("status", "TEXT"),
             ColumnSpec("Owner", "TEXT")]  # fmt: skip


def _corpus(tmp_path: Path, dup: bool = False) -> Store:
    """A database table of runs, three weekly notes each with a small table of more runs (other headers), and a
    report whose two tables share generic headers."""
    store = Store.create(tmp_path / "idx")
    db = _src(store, tmp_path, "data/experiments.db", "sqlite")
    store.add_table(db, "runs", "runs", RUN_COLS, [
        ("R-1", "A", 4, "2026-01-02", 10.0, "completed", "P01"),
        ("R-2", "A", 2, "2026-01-03", 5.0, "completed", "P02"),
        ("R-3", "B", 1, "2026-01-04", 1.0, "failed", "P01"),
    ])  # fmt: skip
    notes = [("notes/weekly/2026-W01_lang.md", [("R-10", "A", 1, "2026-01-05", 2.0, "completed")]),
             ("notes/weekly/2026-W02_lang.md", [("R-11", "A", 1, "2026-01-12", 3.0, "completed"),
                                                ("R-12", "B", 1, "2026-01-13", 4.0, "completed")]),
             ("notes/weekly/2026-W03_vision.md", [("R-1" if dup else "R-13", "A", 1, "2026-01-19", 6.0, "completed")])]
    for rel, rows in notes:
        rows = [(*r, "Keiko Garrison") for r in rows]
        sid = _src(store, tmp_path, rel, "md", "Weekly notes. Interactive runs of the team.")
        store.add_table(sid, None, "table 1", NOTE_COLS, rows)
    report = _src(store, tmp_path, "reports/annual.md", "md", "Annual report text.")
    for i in (1, 2):
        store.add_table(report, f"t{i}", f"table {i}", [ColumnSpec("item", "TEXT"), ColumnSpec("y2023", "REAL"),
                                                      ColumnSpec("y2022", "REAL")], [("Revenue", 1.0, 2.0)])  # fmt: skip
    return store


def test_view_over_same_schema_tables_with_source_file(tmp_path):
    store = _corpus(tmp_path)
    info = unions.build(store)
    assert [v["name"] for v in info["views"]] == ["all_weekly"]
    v = info["views"][0]
    assert v["files"] == 3 and v["rows"] == 4 and v["pattern"] == "(notes/weekly/*.md)"
    assert v["key"] == "run" and v["key_shared"] == 0
    res = run_sql(store, "SELECT source_file, SUM(\"GPU-hours\") AS h FROM all_weekly GROUP BY source_file "
                         "ORDER BY source_file")  # fmt: skip
    assert res.error is None
    assert res.data["rows"][1] == ["notes/weekly/2026-W02_lang.md", 7.0]
    # lineage names the member tables, never the view
    members = set(v["members"])
    assert set(res.data["lineage"]) == members and sum(res.data["lineage_counts"].values()) == 4
    plain = run_sql(store, "SELECT run FROM all_weekly WHERE project = 'B'")
    (table, rids), = plain.data["lineage"].items()  # fmt: skip
    assert table in members and rids == [2]
    assert store.get_rows(table, rids)[0]["run"] == "R-12"


def test_report_fragments_with_generic_headers_are_not_unioned(tmp_path):
    info = unions.build(_corpus(tmp_path))
    assert all("annual" not in m for v in info["views"] for m in v["members"])
    assert not any("annual" in r["a"] or "annual" in r["b"] for r in info["related"])


def test_related_table_with_other_headers_is_named_not_merged(tmp_path):
    store = _corpus(tmp_path)
    info = unions.build(store)
    (rel,) = info["related"]
    assert {rel["a"], rel["b"]} == {"experiments__runs", "all_weekly"}
    pairs = {tuple(p) for p in rel["columns"]}
    assert ("run", "run_id") in pairs or ("run_id", "run") in pairs
    assert rel["key"]["shared"] == 0
    cat = cards_for_prompt(store)
    assert "SQL view all_weekly" in cat and "source_file" in cat
    assert "same kind of record" in cat and "experiments__runs (data/experiments.db" in cat
    assert "no `run`/`run_id` value in both (different records)" in cat
    # an id column matched to a name column is flagged, not silently merged
    assert "values written differently" in cat and "'P01'" in cat and "'Keiko Garrison'" in cat
    assert "start_utc like" not in cat  # same written form: not flagged


def test_run_sql_on_one_member_or_the_primary_table_points_to_the_rest(tmp_path):
    from omnirag.agent.tools import _run_sql

    store = _corpus(tmp_path)
    info = unions.build(store)
    member = info["views"][0]["members"][0]

    class Ctx:
        config = load_config(Path(__file__).parent / "fixtures" / "config.yaml")

    ctx = Ctx()
    ctx.store = store
    out = _run_sql(ctx, "SELECT SUM(gpu_hours) FROM experiments__runs").content
    assert "other files hold the same kind of record as experiments__runs" in out and "all_weekly" in out
    out = _run_sql(ctx, f"SELECT COUNT(*) FROM {member}").content
    assert "the SQL view all_weekly holds all of their 4 rows" in out
    out = _run_sql(ctx, "SELECT COUNT(*) FROM all_weekly").content
    assert "is 1 of" not in out


def test_duplicate_keys_are_reported(tmp_path):
    store = _corpus(tmp_path, dup=True)
    info = unions.build(store)
    assert info["related"][0]["key"]["shared"] == 1
    assert "1 `run`/`run_id` values in both (same records listed twice: deduplicate)" in cards_for_prompt(store) or \
        "1 `run_id`/`run` values in both (same records listed twice: deduplicate)" in cards_for_prompt(store)


def test_rebuild_after_a_source_is_removed(tmp_path):
    store = _corpus(tmp_path)
    unions.build(store)
    gone = next(s for s in store.list_sources() if s.relpath.endswith("W03_vision.md"))
    store.remove_source(gone.source_id)
    info = unions.build(store)
    assert info["views"][0]["rows"] == 3
    res = run_sql(store, "SELECT COUNT(*) FROM all_weekly")
    assert res.error is None, res.error
    assert res.data["rows"] == [[3]]


def test_single_prose_document_and_no_views_without_families(tmp_path):
    store = Store.create(tmp_path / "idx")
    sid = _src(store, tmp_path, "report.md", "md", "Text.")
    cols = [ColumnSpec("name", "TEXT"), ColumnSpec("title", "TEXT"), ColumnSpec("date", "TEXT")]
    store.add_table(sid, "a", "table 1", cols, [("x", "y", "2024-02-16")])
    store.add_table(sid, "b", "table 2", cols, [("x", "y", "2024-02-16")])
    assert unions.build(store) == {"views": [], "related": []}
    assert "same kind" not in cards_for_prompt(store)


def test_sheets_of_one_workbook_are_unioned(tmp_path):
    store = Store.create(tmp_path / "idx")
    sid = _src(store, tmp_path, "finance/london.xlsx", "xlsx")
    cols = [ColumnSpec("claim_id", "TEXT"), ColumnSpec("amount_gbp", "REAL"), ColumnSpec("category", "TEXT")]
    for m in ("jan", "feb"):
        store.add_table(sid, m, m, cols, [(f"{m}-1", 1.0, "travel")])
    (v,) = unions.build(store)["views"]
    assert v["files"] == 1 and v["pattern"] == "(sheets of finance/london.xlsx)"
    assert run_sql(store, f"SELECT SUM(amount_gbp) FROM {v['name']}").data["rows"] == [[2.0]]


def test_switches_fingerprint_and_control_profile():
    base = load_config()
    assert base.ingest.union_views and base.ingest.record_dates
    ctl = load_config(profiles=["freeze8_controls"])
    assert not ctl.ingest.union_views and not ctl.ingest.record_dates
    assert ingest_fingerprint(base) != ingest_fingerprint(ctl)
    # off = the freeze-8 hash: the controls reuse the freeze-8 indexes
    f8 = load_config(overrides=["ingest.union_views=false", "ingest.record_dates=false",
                                "ingest.record_date_min_rows=5"])  # fmt: skip
    assert ingest_fingerprint(f8) == ingest_fingerprint(ctl)
    assert ingest_fingerprint(load_config(overrides=["ingest.union_views=false"])) != ingest_fingerprint(base)
    f7 = load_config(profiles=["freeze7_controls"])
    assert not f7.ingest.union_views and not f7.ingest.record_dates


def test_lone_tables_of_two_reports_are_not_related(tmp_path):
    """Two companies' reports with a table under the same headers: report fragments, neither unioned nor related."""
    store = Store.create(tmp_path / "idx")
    cols = [ColumnSpec("name", "TEXT"), ColumnSpec("age", "INTEGER"), ColumnSpec("position", "TEXT")]
    for co in ("acme", "globex"):
        sid = _src(store, tmp_path, f"{co}_10k.md", "md", "Annual report.")
        store.add_table(sid, None, "table 1", cols, [("A. Smith", 50, "CEO")])
        store.add_table(sid, "b", "table 2", [ColumnSpec("segment", "TEXT"), ColumnSpec("revenue_usd", "REAL"),
                                              ColumnSpec("margin_pct", "REAL")], [("x", 1.0, 2.0)])  # fmt: skip
    info = unions.build(store)
    assert info["related"] == []
    assert len(info["views"]) == 2  # same headers across two documents: an option, with source_file
