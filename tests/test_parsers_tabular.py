import sqlite3

from openpyxl import Workbook

from omnirag.ingest.contract import validate
from omnirag.ingest.parsers.sqlite import parse_sqlite
from omnirag.ingest.parsers.tabular import parse_csv, parse_xlsx
from omnirag.store.store import Store


def _csv(tmp_path, text, name="d.csv"):
    p = tmp_path / name
    p.write_text(text)
    return parse_csv(p)


def test_header_detection_skips_title_rows(tmp_path):
    s = _csv(tmp_path, "Quarterly Report,,\n\nname,qty,price\nwidget,3,1.5\ngadget,4,2.5\n")
    t = s.tables[0]
    assert [c.name for c in t.columns] == ["name", "qty", "price"]
    assert t.rows == [["widget", 3, 1.5], ["gadget", 4, 2.5]]
    assert t.caption == "Quarterly Report"
    assert validate(s) == []


def test_headerless_numeric_data_gets_synthetic_names(tmp_path):
    t = _csv(tmp_path, "1,2\n3,4\n").tables[0]
    assert [c.name for c in t.columns] == ["col_1", "col_2"]
    assert len(t.rows) == 2


def test_type_inference_and_nulls(tmp_path):
    t = _csv(tmp_path, "id,score,label,flag\n1,1.5,a,007\n2,,b,008\n3,2,,009\n").tables[0]
    assert [c.type for c in t.columns] == ["INTEGER", "REAL", "TEXT", "TEXT"]
    assert t.rows[1] == [2, None, "b", "008"]  # leading zeros preserved
    assert t.rows[2][2] is None
    assert t.rows[2][1] == 2.0


def test_date_normalisation(tmp_path):
    csvtext = (
        'a,b,c,d\n2024-01-05,2024/1/6,"Jan 7, 2024",8 Jan 2024\n2024-02-10,2024/02/11,"Feb 12, 2024",9 February 2024\n'
    )
    t = _csv(tmp_path, csvtext).tables[0]
    assert t.rows[0] == ["2024-01-05", "2024-01-06", "2024-01-07", "2024-01-08"]
    assert t.rows[1][3] == "2024-02-09"
    assert all(c.type == "TEXT" for c in t.columns)


def test_ambiguous_slash_dates_stay_text_with_note(tmp_path):
    t = _csv(tmp_path, "when,n\n03/04/2024,1\n05/06/2024,2\n").tables[0]
    assert t.rows[0][0] == "03/04/2024"
    assert "ambiguous" in t.columns[0].desc


def test_mixed_column_is_not_converted_to_dates(tmp_path):
    t = _csv(tmp_path, "when\n2024-01-05\nsoon\n").tables[0]
    assert t.rows == [["2024-01-05"], ["soon"]]


def test_unit_extraction(tmp_path):
    t = _csv(tmp_path, "Team Name,Budget (USD k),Growth %,Share\nA,100,5%,10%\nB,200,7%,20%\n").tables[0]
    names = [c.name for c in t.columns]
    assert names == ["team_name", "budget", "growth", "share"]
    budget, growth, share = t.columns[1:]
    assert (budget.unit, budget.type) == ("USD k", "INTEGER")
    assert (growth.unit, growth.type) == ("%", "INTEGER")
    assert share.unit == "%"
    assert t.rows[0] == ["A", 100, 5, 10]
    assert "Budget (USD k)" in budget.desc


def test_duplicate_headers_made_unique(tmp_path):
    t = _csv(tmp_path, "x,x,X\n1,2,3\n").tables[0]
    assert [c.name for c in t.columns] == ["x", "x_2", "x_3"]


def test_table_description_text(tmp_path):
    s = _csv(tmp_path, "a,b\n1,2\n3,4\n")
    assert s.texts[0].text == "d.csv: columns a, b; 2 rows"
    assert s.texts[0].kind == "table_text" and s.texts[0].table_index == 0


def test_tsv(tmp_path):
    s = _csv(tmp_path, "a\tb\n1\t2\n", name="x.tsv")
    assert s.tables[0].rows == [[1, 2]]


def test_multi_sheet_xlsx(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Title row"])
    ws.append(["region", "total (USD)", "when"])
    ws.append(["east", 10, "2024-03-01"])
    ws.append(["west", 12.5, "2024-03-02"])
    ws2 = wb.create_sheet("Staff")
    ws2.append(["name", "age"])
    ws2.append(["ann", 30])
    ws2.merge_cells("A3:B3")
    ws2["A3"] = "merged"
    wb.create_sheet("Empty")
    p = tmp_path / "book.xlsx"
    wb.save(p)
    s = parse_xlsx(p)
    assert validate(s) == []
    assert [t.sub for t in s.tables] == ["Sales", "Staff"]
    sales, staff = s.tables
    assert sales.columns[1].unit == "USD" and sales.columns[1].type == "REAL"
    assert sales.rows[0] == ["east", 10.0, "2024-03-01"]
    assert staff.rows == [["ann", 30], ["merged", None]]
    assert s.texts[0].text == "book.xlsx sheet Sales: columns region, total, when; 2 rows; title: Title row"
    assert s.texts[1].table_index == 1


def test_single_sheet_xlsx_has_no_sub_and_native_dates(tmp_path):
    import datetime

    wb = Workbook()
    wb.active.append(["d", "n"])
    wb.active.append([datetime.datetime(2024, 5, 1), 1])
    p = tmp_path / "one.xlsx"
    wb.save(p)
    t = parse_xlsx(p).tables[0]
    assert t.sub is None and t.rows == [["2024-05-01", 1]]


def test_sqlite_preserves_rowids_and_skips_views(tmp_path):
    p = tmp_path / "x.sqlite"
    conn = sqlite3.connect(p)
    conn.execute("create table people(id integer, name varchar(20), score double, blob_col blob)")
    conn.executemany("insert into people(rowid, id, name, score) values (?,?,?,?)",
                     [(10, 1, "ann", 1.5), (20, 2, "bob", 2.5)])  # fmt: skip
    conn.execute("create view v as select * from people")
    conn.execute("create table other(a)")
    conn.commit()
    conn.close()
    s = parse_sqlite(p)
    assert validate(s) == []
    people = next(t for t in s.tables if t.sub == "people")
    assert people.rids == [10, 20]
    assert [(c.name, c.type) for c in people.columns] == [
        ("id", "INTEGER"), ("name", "TEXT"), ("score", "REAL"), ("blob_col", "TEXT"),
    ]  # fmt: skip
    assert people.rows[0][:3] == [1, "ann", 1.5]
    assert s.meta["views_skipped"] == ["v"]
    assert {t.sub for t in s.tables} == {"people", "other"}


def test_parsed_tables_load_into_store(tmp_path):
    p = tmp_path / "x.sqlite"
    conn = sqlite3.connect(p)
    conn.execute("create table t(a integer)")
    conn.execute("insert into t(rowid, a) values (7, 1)")
    conn.commit()
    conn.close()
    s = parse_sqlite(p)
    store = Store.create(tmp_path / "idx")
    sid = store.add_source("x.sqlite", p, "sqlite", "builtin")
    t = s.tables[0]
    info = store.add_table(sid, t.sub, t.origin, t.columns, t.rows, rids=t.rids)
    assert store.get_rows(info.table_name, [7])[0]["a"] == 1


def test_multiline_quoted_cell_preserved(tmp_path):
    p = tmp_path / "m.csv"
    p.write_bytes(b'id,note\r\n1,"line1\r\nline2"\r\n2,"a\nb"\r\n')
    t = parse_csv(p).tables[0]
    assert t.rows == [[1, "line1\r\nline2"], [2, "a\nb"]]


def test_cp1252_csv_parses(tmp_path):
    p = tmp_path / "c.csv"
    p.write_bytes("name,city\nJosé,Zürich\nAna,Köln\n".encode("cp1252"))
    t = parse_csv(p).tables[0]
    assert t.rows[0] == ["José", "Zürich"]


def test_huge_integers_become_text(tmp_path):
    t = _csv(tmp_path, "id,n\n12345678901234567890123,1\n2,2\n").tables[0]
    assert t.columns[0].type == "TEXT" and "64-bit" in t.columns[0].desc
    assert t.rows[0][0] == "12345678901234567890123"
    assert t.columns[1].type == "INTEGER"


def test_sqlite_blob_is_json_dumpable(tmp_path):
    import json

    p = tmp_path / "b.sqlite"
    conn = sqlite3.connect(p)
    conn.execute("create table t(a integer, b blob)")
    conn.execute("insert into t values (1, ?)", (b"\x00\x01\x02",))
    conn.commit()
    conn.close()
    s = parse_sqlite(p)
    assert s.tables[0].columns[1].type == "TEXT"
    assert "BLOB" in s.tables[0].columns[1].desc
    assert s.tables[0].rows[0][1].startswith("<blob 3 bytes sha256:")
    json.dumps(s.to_json())
    assert validate(s) == []


# --- freeze-8: report-table headers (synthetic shapes of annual-report tables; no benchmark content) ---------------
def _xlsx(tmp_path, rows, name="r.xlsx"):
    wb = Workbook()
    for r in rows:
        wb.active.append(list(r))
    p = tmp_path / name
    wb.save(p)
    return parse_xlsx(p)


def test_blank_corner_year_row_keeps_every_row(tmp_path):
    """Blank top-left cell over a row of years; a label row with a dash cell must stay a data row (freeze-7 took it
    for the header: generic col_ names and the rows above it lost to the caption)."""
    t = _xlsx(tmp_path, [(None, "2021", "2020", "2019"), ("Widgets", 120, 135, 98), ("Gadgets", 40, 52, 61),
                         ("Spare parts", "—", 7, 9), ("Total", 160, 194, 168)]).tables[0]  # fmt: skip
    assert [c.name for c in t.columns] == ["item", "y2021", "y2020", "y2019"]
    assert [c.type for c in t.columns] == ["TEXT", "INTEGER", "INTEGER", "INTEGER"]
    assert [r[0] for r in t.rows] == ["Widgets", "Gadgets", "Spare parts", "Total"] and t.rows[2][1] is None
    assert "dash" in (t.columns[1].desc or "") and t.caption is None


def test_spanning_title_and_unit_rows_become_the_caption(tmp_path):
    t = _xlsx(tmp_path, [("(in thousands)", None, None, None), (None, None, "Year Ended June 30,", None),
                         (None, "2021", "2020", "2019"), ("North", 10, 11, 12), ("South", 20, 21, 22)]).tables[0]  # fmt: skip
    assert [c.name for c in t.columns] == ["item", "y2021", "y2020", "y2019"]
    assert t.caption == "(in thousands) Year Ended June 30," and len(t.rows) == 2


def test_multirow_header_carries_a_spanning_label(tmp_path):
    t = _xlsx(tmp_path, [(None, "Revenue", None, "Cost", None), (None, "2021", "2020", "2021", "2020"),
                         ("Retail", 5, 4, 3, 2), ("Online", 9, 8, 7, 6)]).tables[0]  # fmt: skip
    assert [c.name for c in t.columns] == ["item", "revenue_2021", "revenue_2020", "cost_2021", "cost_2020"]
    assert t.rows == [["Retail", 5, 4, 3, 2], ["Online", 9, 8, 7, 6]]


def test_text_corner_with_years_dates_units_and_accounting_negatives(tmp_path):
    t = _xlsx(tmp_path, [("Segment", "March 31, 2021", "March 31, 2020", "Change", "% Change"),
                         ("East", 300, 250, "$50", "20%"), ("West", 100, 125, "$(25)", "(20)%"),
                         ("Corporate", -40, -35, "(5)", None)]).tables[0]  # fmt: skip
    assert [c.name for c in t.columns] == ["segment", "march_31_2021", "march_31_2020", "change", "change_2"]
    assert [r[3] for r in t.rows] == [50, -25, -5] and [r[4] for r in t.rows] == [20, -20, None]
    assert t.columns[4].unit == "%"


def test_section_rows_and_unlabelled_total_rows_stay_data(tmp_path):
    t = _xlsx(tmp_path, [(None, "2021", "2020"), ("Operating income:", None, None), ("Unit A", 1.5, 2.5),
                         ("Unit B", 3.5, 4.5), (None, 5.0, 7.0)]).tables[0]  # fmt: skip
    assert [r[0] for r in t.rows] == ["Operating income:", "Unit A", "Unit B", None] and t.rows[-1][1:] == [5.0, 7.0]


def test_legacy_header_mode_is_the_freeze7_rule(tmp_path):
    from omnirag.ingest.parsers.tabular import HEADER_MODE

    rows = [(None, "2021", "2020"), ("Widgets", 120, 135), ("Spare parts", "—", 7), ("Total", 160, 194)]
    token = HEADER_MODE.set("legacy")
    try:
        t = _xlsx(tmp_path, rows).tables[0]
    finally:
        HEADER_MODE.reset(token)
    assert [c.name for c in t.columns][0] == "spare_parts" and len(t.rows) == 1  # the freeze-7 failure shape
    assert len(_xlsx(tmp_path, rows, "m.xlsx").tables[0].rows) == 3  # multirow (default)


def test_plain_header_rows_are_unchanged(tmp_path):
    """A table whose first row is an ordinary text header keeps the freeze-7 reading (DataBench / synthetic CSVs)."""
    t = _csv(tmp_path, "project,year,cost\nspeech,2021,4000\nvision,2020,1000\n").tables[0]
    assert [c.name for c in t.columns] == ["project", "year", "cost"] and len(t.rows) == 2


def test_percent_cells_of_a_report_table_keep_the_unit(tmp_path):
    t = _xlsx(tmp_path, [(None, "2021", "2020", "Margin"), ("East", 300, 280, "12%"), ("West", 100, 90, "(3)%")]).tables[0]
    assert t.columns[3].name == "margin" and t.columns[3].unit == "%" and [r[3] for r in t.rows] == [12, -3]


def test_period_phrases_over_years_go_to_the_caption_not_the_names(tmp_path):
    """10-K shape: an "As of / Year Ended ..." label row (split over cells) above the years, beside a "Change" label."""
    t = _xlsx(tmp_path, [(None, "As of /", "Year Ended December 31,", None, "Change"),
                         (None, "2021", "2020", "2019", "2021 vs 2020"), ("Members", 50, 40, 30, 10)]).tables[0]  # fmt: skip
    assert [c.name for c in t.columns] == ["item", "y2021", "y2020", "y2019", "change_2021_vs_2020"]
    assert t.rows == [["Members", 50, 40, 30, 10]]


def test_a_lone_title_over_an_ordinary_header_keeps_the_freeze7_reading(tmp_path):
    """A single label over a text header row with no years ("Payments due by period" over "Total | < 1 year"): the
    text header row is the header, as before."""
    t = _xlsx(tmp_path, [(None, None, "Payments due by period", None), ("Obligations", "Total", "Less than 1 year",
                                                                      "1-3 years"), ("Debt", 90, 10, 30)]).tables[0]  # fmt: skip
    assert [c.name for c in t.columns] == ["obligations", "total", "less_than_1_year", "1_3_years"]
    assert t.rows == [["Debt", 90, 10, 30]] and t.caption == "Payments due by period"


def test_accounting_forms_only_in_all_numeric_columns(tmp_path):
    """review: "(1)" footnote markers in a text column stay text; a column with one non-number keeps every cell."""
    t = _xlsx(tmp_path, [(None, "2021", "Note", "Change"), ("Revenue", 300, "(1)", "(5)"),
                         ("Cost", 100, "(2)", "n.m. see below"), ("Other", 7, "see (3)", "(4)")]).tables[0]  # fmt: skip
    note, change = t.columns[2], t.columns[3]
    assert note.type == "TEXT" and [r[2] for r in t.rows] == ["(1)", "(2)", "see (3)"]
    assert change.type == "TEXT" and [r[3] for r in t.rows] == ["(5)", "n.m. see below", "(4)"]
    assert t.columns[1].type == "INTEGER"


def test_a_column_of_footnote_markers_stays_text(tmp_path):
    t = _xlsx(tmp_path, [(None, "2021", "2020", "Note"), ("Revenue", 300, 1, "(1)"), ("Cost", 100, 2, "(2)"),
                         ("Tax", 9, 3, None)]).tables[0]  # fmt: skip
    assert t.columns[3].type == "TEXT" and [r[3] for r in t.rows] == ["(1)", "(2)", None]
    t = _xlsx(tmp_path, [(None, "2021", "2020", "Change"), ("Revenue", 300, 1, "(1,011)"), ("Cost", 100, 2, "$(25)")],
              "b.xlsx").tables[0]  # fmt: skip
    assert [r[3] for r in t.rows] == [-1011, -25]  # real accounting negatives still convert


def test_headerless_table_with_a_year_column_keeps_its_first_row_as_data(tmp_path):
    """review: "text | year-like numbers" as the first row of a headerless table (start and end years; a year and an
    amount) is data, read exactly as freeze-7 read it."""
    from omnirag.ingest.parsers.tabular import HEADER_MODE

    for rows in ([("Alice", 2019, 2021), ("Bob", 2018, 2020), ("Cara", 2020, 2022)],
                 [("Alice", 2019, 120), ("Bob", 2018, 95)],
                 [("Alice", "2019", "2021"), ("Bob", "Mar 31, 2018", "Mar 31, 2020")],
                 [("Total", 2019, 2020), ("Unit A", "x", "y")]):  # fmt: skip
        t = _xlsx(tmp_path, rows, "new.xlsx").tables[0]
        token = HEADER_MODE.set("legacy")
        try:
            old = _xlsx(tmp_path, rows, "old.xlsx").tables[0]
        finally:
            HEADER_MODE.reset(token)
        assert [c.name for c in t.columns] == [c.name for c in old.columns] and t.rows == old.rows
        assert [c.name for c in t.columns][0] != "item"  # never read as a report table with a year header


def test_single_year_header_falls_back_to_the_freeze7_rule(tmp_path):
    t = _xlsx(tmp_path, [(None, "2021"), ("Widgets", 120), ("Gadgets", 40)]).tables[0]
    assert [c.name for c in t.columns] != ["item", "y2021"]  # one period label is not enough to call it a header


def test_numeric_positives_with_parenthesised_negatives_convert(tmp_path):
    """re-review: a TAT-QA-shaped change column of numbers and string negatives "(5)", "(12)" is numeric; only a
    column of nothing but markers is footnotes."""
    t = _xlsx(tmp_path, [(None, "2021", "2020", "Change"), ("Revenue", 300, 295, 5), ("Cost", 100, 105, "(5)"),
                         ("Tax", 9, 21, "(12)"), ("Other", 40, 33, 7)]).tables[0]  # fmt: skip
    assert t.columns[3].type == "INTEGER" and [r[3] for r in t.rows] == [5, -5, -12, 7]
