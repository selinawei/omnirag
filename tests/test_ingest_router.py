import sqlite3
import zipfile
from decimal import Decimal

import pytest
from openpyxl import Workbook

from omnirag.ingest.contract import (
    ParsedImage,
    ParsedSource,
    ParsedTable,
    ParsedText,
    parse_json,
    validate,
)
from omnirag.ingest.router import ParserRegistry, detect, detect_format
from omnirag.store.schema import ColumnSpec

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 20
JPG = b"\xff\xd8\xff\xe0" + b"\0" * 20


def _docx(p):
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("word/document.xml", "<w/>")
    return p


def test_detects_every_builtin_format(tmp_path):
    db = tmp_path / "a.sqlite"
    sqlite3.connect(db).execute("create table t(x)").connection.close()
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.7\n...")
    _docx(tmp_path / "a.docx")
    wb = Workbook()
    wb.save(tmp_path / "a.xlsx")
    (tmp_path / "a.csv").write_text("a,b\n1,2\n")
    (tmp_path / "a.tsv").write_text("a\tb\n1\t2\n")
    (tmp_path / "a.md").write_text("# Title\n\nbody\n")
    (tmp_path / "a.png").write_bytes(PNG)
    (tmp_path / "a.jpg").write_bytes(JPG)
    (tmp_path / "a.txt").write_text("just some prose here.\nAnother line without delimiters\n")
    expected = {"a.sqlite": "sqlite", "a.pdf": "pdf", "a.docx": "docx", "a.xlsx": "xlsx", "a.csv": "csv",
                "a.tsv": "csv", "a.md": "md", "a.png": "image", "a.jpg": "image", "a.txt": "text"}  # fmt: skip
    for name, fmt in expected.items():
        d = detect(tmp_path / name)
        assert d.format == fmt, name
        assert "extension_mismatch" not in d.meta, name


def test_extension_mismatch_decided_by_content(tmp_path):
    p = tmp_path / "report.csv"
    p.write_bytes(b"%PDF-1.4\nbody")
    d = detect(p)
    assert d.format == "pdf"
    assert d.meta["extension_mismatch"] == {"extension": ".csv", "expected": "csv", "detected": "pdf"}
    assert detect_format(p) == "pdf"


def test_sniffs_delimited_text_without_extension(tmp_path):
    p = tmp_path / "data.dat"
    p.write_text("a;b;c\n1;2;3\n4;5;6\n")
    assert detect_format(p) == "csv"


def test_unknown_binary_and_plain_zip(tmp_path):
    b = tmp_path / "blob.bin"
    b.write_bytes(bytes(range(256)))
    assert detect_format(b) == "unknown"
    z = tmp_path / "x.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("a.txt", "hi")
    assert detect_format(z) == "unknown"


def test_registry_builtins_and_register(tmp_path):
    reg = ParserRegistry()
    assert {"sqlite", "csv", "xlsx"} <= set(reg.formats())

    def custom(path):
        return ParsedSource(format="weird", texts=[ParsedText("x")])

    reg.register("weird", custom)
    assert "weird" in reg and reg.get("weird") is custom
    assert reg.get("nope") is None
    assert "weird" not in ParserRegistry()


def _ok():
    return ParsedSource(
        format="csv",
        tables=[ParsedTable(None, "o", [ColumnSpec("a", "INTEGER")], [[1], [2]])],
        texts=[ParsedText("hello", kind="table_text", table_index=0)],
    )


def test_validate_accepts_good_source_and_json_roundtrip(tmp_path):
    s = _ok()
    s.images.append(ParsedImage(tmp_path / "i.png", 1, "hint"))
    assert validate(s) == []
    again = ParsedSource.from_json(s.to_json())
    assert again == s


def test_validate_catches_each_problem_class():
    assert any("no content" in p for p in validate(ParsedSource(format="x")))
    s = _ok()
    s.tables[0].rows.append([1, 2])
    assert any("expected 1" in p for p in validate(s))
    s = _ok()
    s.texts[0].text = 5  # type: ignore[assignment]
    assert any("not a string" in p for p in validate(s))
    s = _ok()
    s.tables[0].columns[0] = ColumnSpec(" ", "INTEGER")
    assert any("empty column name" in p for p in validate(s))
    s = _ok()
    s.texts[0].table_index = 3
    assert any("out of range" in p for p in validate(s))
    s = _ok()
    s.texts[0].kind = "bogus"
    assert any("unknown kind" in p for p in validate(s))
    s = _ok()
    s.tables[0].rids = [1]
    assert any("rids" in p for p in validate(s))


def test_cp1252_csv_detected_as_csv(tmp_path):
    p = tmp_path / "c.csv"
    p.write_bytes("name,city\nJosé,Zürich\n".encode("cp1252"))
    d = detect(p)
    assert d.format == "csv" and "extension_mismatch" not in d.meta


def test_jsonl_txt_and_prose_are_text(tmp_path):
    a = tmp_path / "a.txt"
    a.write_text('{"a": 1, "b": 2}\n{"a": 3, "b": 4}\n{"a": 5, "b": 6}\n')
    b = tmp_path / "b.txt"
    b.write_text("Dear John,\nThanks for the note, it helped.\nBest, Sam\n")
    c = tmp_path / "c.dat"
    c.write_text('{"a": 1, "b": 2}\n{"a": 3, "b": 4}\n{"a": 5, "b": 6}\n')
    d = tmp_path / "d.dat"
    d.write_text("Dear John,\nBest, Sam\n")
    assert [detect_format(x) for x in (a, b, c, d)] == ["text"] * 4


def test_non_utf8_unknown_extension_is_unknown(tmp_path):
    p = tmp_path / "x.dat"
    p.write_bytes("José\n".encode("cp1252"))
    assert detect_format(p) == "unknown"


def test_validate_cell_types_duplicates_and_row_shape():
    def src(cols, rows):
        return ParsedSource(format="x", tables=[ParsedTable(None, "o", cols, rows)])

    assert any("does not fit" in p for p in validate(src([ColumnSpec("a", "INTEGER")], [["x"]])))
    assert any("does not fit" in p for p in validate(src([ColumnSpec("a", "TEXT")], [[1]])))
    assert validate(src([ColumnSpec("a", "REAL")], [[1], [2.5], [None]])) == []
    assert any("serialisable" in p for p in validate(src([ColumnSpec("a", "TEXT")], [[b"x"]])))
    assert any("serialisable" in p for p in validate(src([ColumnSpec("a", "TEXT")], [[Decimal(1)]])))
    assert any("64-bit" in p for p in validate(src([ColumnSpec("a", "INTEGER")], [[2**70]])))
    assert any(
        "duplicate" in p for p in validate(src([ColumnSpec("a", "TEXT"), ColumnSpec("A", "TEXT")], [["x", "y"]]))
    )
    assert any("expected a list" in p for p in validate(src([ColumnSpec("a", "TEXT")], [("x",)])))


def test_parse_json_never_raises_and_reports_problems():
    good = {"format": "x", "texts": [{"text": "hi"}]}
    s, problems = parse_json(good)
    assert problems == [] and s.texts[0].text == "hi"
    assert ParsedSource.from_json(good) == s
    bad_inputs = [
        None, [], "x", {}, {"format": 3}, {"format": "x", "extra": 1},
        {"format": "x", "tables": {}}, {"format": "x", "tables": [5]},
        {"format": "x", "tables": [{"origin": "o", "columns": [{"name": 1, "type": "TEXT"}], "rows": []}]},
        {"format": "x", "tables": [{"origin": "o", "columns": [], "rows": ["r"]}]},
        {"format": "x", "texts": [{"text": 5}]}, {"format": "x", "texts": [{}]},
        {"format": "x", "images": [{"path": 3}]}, {"format": "x", "meta": []},
        {"format": "x", "tables": [{"origin": "o", "columns": [], "rows": [], "rids": ["a"]}]},
    ]  # fmt: skip
    for bad in bad_inputs:
        s, problems = parse_json(bad)
        assert s is None and problems, bad
        with pytest.raises(ValueError):
            ParsedSource.from_json(bad)
