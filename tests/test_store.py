import sqlite3

import pytest

from omnirag.store import ChunkSpec, ColumnSpec, Store, content_id, parse_evidence_id
from omnirag.store.evidence import chunk_id, img_id, page_id, row_id, sec_id
from omnirag.store.store import source_id_for, table_name_for

COLS = [ColumnSpec("name", "TEXT"), ColumnSpec("score", "REAL", unit="pts")]


@pytest.fixture
def store(tmp_path):
    return Store.create(tmp_path / "index")


def add_src(store, tmp_path, relpath="data/runs.csv", fmt="csv"):
    f = tmp_path / "f.bin"
    f.write_bytes(b"hello")
    return store.add_source(relpath, f, fmt, "test", title="T", meta={"k": 1})


def test_create_open_round_trip(tmp_path):
    s = Store.create(tmp_path / "idx")
    sid = add_src(s, tmp_path)
    with pytest.raises(FileExistsError):
        Store.create(tmp_path / "idx")
    s2 = Store.open(tmp_path / "idx")
    src = s2.get_source(sid)
    assert (src.relpath, src.size_bytes, src.meta) == ("data/runs.csv", 5, {"k": 1})
    assert len(src.sha256) == 64
    assert [x.source_id for x in s2.list_sources()] == [sid]
    with pytest.raises(FileNotFoundError):
        Store.open(tmp_path / "nope")
    (tmp_path / "idx" / "records.sqlite").unlink()
    with pytest.raises(FileNotFoundError, match="records.sqlite"):
        Store.open(tmp_path / "idx")
    s.close()
    s.close()  # idempotent


def test_register_evidence_requires_keys(store):
    with pytest.raises(ValueError):
        store.register_evidence("calc", {"expression": "1"})
    with pytest.raises(ValueError):
        store.register_evidence("sql", {"sql": "select 1"})
    with pytest.raises(ValueError):
        store.register_evidence("row", {})  # type: ignore[arg-type]


def test_source_ids():
    assert source_id_for("policies/gpu_memo.pdf") == "policies__gpu_memo_pdf"
    assert source_id_for("a.b", {"a_b"}) == "a_b_2"
    assert source_id_for("a.b", {"a_b", "a_b_2"}) == "a_b_3"


def test_source_id_collision_in_store(store, tmp_path):
    a = add_src(store, tmp_path, "x/a.b")
    b = add_src(store, tmp_path, "x/a_b")
    assert (a, b) == ("x__a_b", "x__a_b_2")


def test_table_naming():
    assert table_name_for("data/My Runs-2024.csv") == "my_runs_2024"
    assert table_name_for("data/2024.csv") == "t_2024"
    assert table_name_for("b.xlsx", "Sheet 1") == "b__sheet_1"
    assert table_name_for("d/pdf1.pdf", "p3_t1") == "pdf1__p3_t1"
    assert len(table_name_for("x" * 100 + ".csv")) == 48
    assert table_name_for("a/runs.csv", taken={"runs"}) == "a__runs"
    assert table_name_for("a/runs.csv", taken={"runs", "a__runs"}) == "a__runs_2"
    assert table_name_for("runs.csv", taken={"runs", "runs_2"}) == "runs_3"


def test_rids_sequential_and_preserved(store, tmp_path):
    sid = add_src(store, tmp_path)
    t = store.add_table(sid, None, "csv", COLS, [("a", 1.5), ("b", 2.5)])
    assert t.table_name == "runs" and t.n_rows == 2
    assert [r["_rid"] for r in store.get_rows("runs", [1, 2])] == [1, 2]
    t2 = store.add_table(sid, "runs", "sqlite:runs", COLS, [("c", 3.0), ("d", 4.0)], rids=[10, 42])
    assert t2.table_name == "runs__runs"
    rows = store.get_rows(t2.table_name, [42, 10, 99])
    assert [(r["_rid"], r["name"]) for r in rows] == [(42, "d"), (10, "c")]
    assert store.list_tables(sid)[0].columns[1].unit == "pts"
    assert store.list_tables("other") == []


def _record_tables(store):
    con = sqlite3.connect(store.records_path)
    try:
        return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        con.close()


def test_add_table_validation(store, tmp_path):
    sid = add_src(store, tmp_path)
    with pytest.raises(ValueError):
        store.add_table(sid, None, "csv", [ColumnSpec("a", "BLOB")], [])
    with pytest.raises(ValueError):
        store.add_table(sid, None, "csv", [], [])
    assert store.list_tables() == []


def test_add_table_failure_is_atomic_and_retryable(store, tmp_path):
    sid = add_src(store, tmp_path)
    bad_calls = [
        ([("only-one",)], None),  # wrong width
        ([("a", 1.0), ("b", 2.0)], [5, 5]),  # duplicate rid
        ([("a", 1.0), ("b", 2.0)], [1]),  # exhausted rids
    ]
    for rows, rids in bad_calls:
        with pytest.raises((ValueError, sqlite3.IntegrityError)):
            store.add_table(sid, None, "csv", COLS, rows, rids=rids)
        assert _record_tables(store) == set()
        assert store.list_tables() == []
        t = store.add_table(sid, None, "csv", COLS, [("ok", 1.0)])
        assert t.table_name == "runs" and _record_tables(store) == {"runs"}
        # reset for the next case
        con = sqlite3.connect(store.records_path)
        con.execute("DROP TABLE runs")
        con.commit()
        con.close()
        store._omni().execute("DELETE FROM tables")
        store._omni().commit()


def test_orphan_in_records_is_avoided(store, tmp_path):
    sid = add_src(store, tmp_path)
    con = sqlite3.connect(store.records_path)
    con.execute("CREATE TABLE runs (x)")
    con.commit()
    con.close()
    assert store.add_table(sid, None, "csv", COLS, [("a", 1.0)]).table_name == "data__runs"


def test_column_normalization(store, tmp_path):
    sid = add_src(store, tmp_path)
    cols = [ColumnSpec("A", "TEXT"), ColumnSpec("a", "TEXT", desc="d"), ColumnSpec("_RID", "INTEGER"),
            ColumnSpec("a", "REAL")]  # fmt: skip
    t = store.add_table(sid, None, "csv", cols, [("x", "y", 7, 1.5)])
    assert [c.name for c in t.columns] == ["A", "a_2", "rid_src", "a_3"]
    assert t.columns[0].desc is None
    assert t.columns[1].desc == "d; original header: a"
    assert t.columns[2].desc == "original header: _RID"
    assert store.list_tables()[0].columns == t.columns
    row = store.get_rows("runs", [1])[0]
    assert row["rid_src"] == 7 and row["_rid"] == 1


def test_sqlite_prefixed_table_name():
    assert table_name_for("sqlite_stuff.csv") == "t_sqlite_stuff"


def test_records_has_only_data_tables(store, tmp_path):
    sid = add_src(store, tmp_path)
    store.add_table(sid, None, "csv", COLS, [("a", 1.0)])
    store.register_evidence("calc", {"expression": "1+1", "value": 2})
    con = sqlite3.connect(store.records_path)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert names == {"runs"}
    assert con.execute("SELECT _rid FROM runs").fetchall() == [(1,)]
    assert next(r[1] for r in con.execute("PRAGMA table_info(runs)")) == "_rid"


def test_chunks_sequential_ord(store, tmp_path):
    sid = add_src(store, tmp_path, "m.md", "markdown")
    a = store.add_chunks(sid, [ChunkSpec("one two three", page=1, section="Intro"), ChunkSpec("four")])
    b = store.add_chunks(sid, [ChunkSpec("five", linked_table="t", linked_rids=[1, 2], kind="table_text")])
    assert a == [chunk_id(sid, 0), chunk_id(sid, 1)] and b == [chunk_id(sid, 2)]
    chunks = list(store.iter_chunks(sid))
    assert [c.ord for c in chunks] == [0, 1, 2]
    assert chunks[0].n_words == 3
    assert store.get_chunk(b[0]).linked_rids == [1, 2]
    with pytest.raises(KeyError):
        store.get_chunk("chunk:x:c9")


def test_cards(store, tmp_path):
    sid = add_src(store, tmp_path)
    assert store.get_card(sid) is None
    store.set_card(sid, "short", "body", {"n": 1})
    store.set_card(sid, "short2", "body", {"n": 2})
    assert store.get_card(sid).short == "short2"
    assert [c.profile for c in store.list_cards()] == [{"n": 2}]


def test_parse_and_format_ids():
    cases = [
        (row_id("runs", 3), "row", ("runs", 3)),
        (chunk_id("a__b_pdf", 7), "chunk", ("a__b_pdf", 7)),
        (page_id("a__b_pdf", 2), "page", ("a__b_pdf", 2)),
        (sec_id("a__b_pdf", 1), "sec", ("a__b_pdf", 1)),
        (img_id("pics__x_png"), "img", ("pics__x_png",)),
        ("sql:0123456789ab", "sql", ("0123456789ab",)),
        ("calc:0123456789ab", "calc", ("0123456789ab",)),
    ]
    for s, kind, parts in cases:
        ref = parse_evidence_id(s)
        assert (ref.kind, ref.parts) == (kind, parts)
    for bad in ["row:t:1\n", "row:t:1 ", " row:t:1", "row:t:\u0661", "chunk:a:c\u0663", "sql:0123456789ab\n", ""]:
        with pytest.raises(ValueError):
            parse_evidence_id(bad)
    for bad in ["", "row:t", "row:t:x", "chunk:a:3", "sql:XYZ", "sql:0123456789a", "foo:bar", "page:a:1:2"]:
        with pytest.raises(ValueError):
            parse_evidence_id(bad)
    assert content_id("sql:", {"b": 1, "a": 2}) == content_id("sql:", {"a": 2, "b": 1})
    assert len(content_id("calc:", {})) == len("calc:") + 12


def test_resolve_all_kinds(store, tmp_path):
    csv = add_src(store, tmp_path)
    store.add_table(csv, None, "csv", COLS, [("a", 1.5), ("b", 2.5)])
    ev = store.resolve("row:runs:2")
    assert ev.text == "runs row 2 (data/runs.csv): name=b, score=2.5"
    assert ev.source_id == csv and ev.data["row"] == {"name": "b", "score": 2.5}

    pdf = add_src(store, tmp_path, "pol/memo.pdf", "pdf")
    store.add_chunks(
        pdf,
        [
            ChunkSpec("alpha", page=1, section="Intro"),
            ChunkSpec("beta", page=1, section="Intro"),
            ChunkSpec("gamma", page=2, section="Rules"),
        ],
    )
    c = store.resolve(chunk_id(pdf, 2))
    assert c.text == "pol/memo.pdf, page 2, section Rules\ngamma"
    assert store.resolve(page_id(pdf, 1)).text.endswith("alpha\nbeta")
    assert store.resolve(sec_id(pdf, 1)).text.endswith("gamma")
    assert store.resolve(sec_id(pdf, 0)).data["chunk_ids"] == [chunk_id(pdf, 0), chunk_id(pdf, 1)]

    img = add_src(store, tmp_path, "pics/a.png", "image")
    store.add_chunks(img, [ChunkSpec("a red chart", kind="image_caption"), ChunkSpec("Q3", kind="ocr")])
    assert store.resolve(img_id(img)).text == "pics/a.png\na red chart\nQ3"

    payload = {
        "sql": "SELECT name FROM runs", "columns": ["name"], "rows": [["a"], ["b"]], "row_count": 2,
        "lineage": {"runs": [1, 2]}, "lineage_counts": {"runs": 2}, "lineage_exact": True, "lineage_note": "",
    }  # fmt: skip
    sid = store.register_evidence("sql", payload)
    assert sid == store.register_evidence("sql", dict(reversed(payload.items())))
    r = store.resolve(sid)
    assert "SELECT name FROM runs" in r.text and "row_count: 2" in r.text and "runs=2" in r.text
    assert r.data["lineage"] == {"runs": [1, 2]}
    cid = store.register_evidence("calc", {"expression": "2*3", "value": 6})
    assert store.resolve(cid).text == "2*3 = 6"


def test_resolve_errors(store, tmp_path):
    sid = add_src(store, tmp_path)
    store.add_table(sid, None, "csv", COLS, [("a", 1.0)])
    with pytest.raises(ValueError):
        store.resolve("garbage")
    for dangling in [
        "row:runs:9", "row:nope:1", "chunk:nope:c0", "page:nope:1", f"page:{sid}:5", f"sec:{sid}:0",
        f"img:{sid}x", "sql:0123456789ab", "calc:0123456789ab",
    ]:  # fmt: skip
        with pytest.raises(KeyError):
            store.resolve(dangling)


def test_remove_source_deletes_everything_it_owns(store, tmp_path):
    keep = add_src(store, tmp_path, "keep.csv")
    store.add_table(keep, None, "csv", COLS, [("k", 1.0)])
    sid = add_src(store, tmp_path, "pics/chart.png", "image")
    store.add_table(sid, None, "image:approx", COLS, [("a", 1.0), ("b", 2.0)])
    store.add_chunks(sid, [ChunkSpec("a chart", kind="image_caption")])
    store.set_card(sid, "short", "body", {})
    store.images_dir(sid).mkdir(parents=True)
    (store.images_dir(sid) / "chart.png").write_bytes(b"png")
    calc = store.register_evidence("calc", {"expression": "1+1", "value": 2})

    store.remove_source(sid)
    with pytest.raises(KeyError):
        store.get_source(sid)
    assert [s.source_id for s in store.list_sources()] == [keep]
    assert [t.table_name for t in store.list_tables()] == ["keep"]
    assert list(store.iter_chunks(sid)) == [] and store.get_card(sid) is None
    assert not store.images_dir(sid).exists()
    with sqlite3.connect(store.records_path) as con:
        assert [r[0] for r in con.execute("SELECT name FROM sqlite_master")] == ["keep"]
    assert store.resolve(calc).text == "1+1 = 2"  # registered evidence stays
    with pytest.raises(KeyError):
        store.resolve(img_id(sid))
    with pytest.raises(KeyError):
        store.remove_source(sid)
    # the names are free again: a re-added source gets the same ids
    assert add_src(store, tmp_path, "pics/chart.png", "image") == sid
    assert store.add_table(sid, None, "image:approx", COLS, [("c", 3.0)]).table_name == "chart"


def test_img_evidence_lists_kept_image_copies(store, tmp_path):
    f = tmp_path / "doc.pdf"
    f.write_bytes(b"%PDF")
    images = [{"file": "p1_x5.png", "page": 1, "sha256": "ab"}, {"file": "p2_x9.png", "page": 2, "sha256": "cd"}]
    sid = store.add_source("doc.pdf", f, "pdf", "builtin", meta={"images": images})
    store.add_chunks(sid, [ChunkSpec("a logo", page=1, kind="image_caption"), ChunkSpec("ACME", page=1, kind="ocr")])
    ev = store.resolve(img_id(sid))
    assert ev.data["images"] == ["images/doc_pdf/p1_x5.png", "images/doc_pdf/p2_x9.png"]
    assert ev.text == (
        "doc.pdf\nimage file: images/doc_pdf/p1_x5.png\nimage file: images/doc_pdf/p2_x9.png\na logo\nACME"
    )
    assert store.images_dir(sid) / "p1_x5.png" == store.index_dir / ev.data["images"][0]
