from omnirag.ingest.chunker import chunk
from omnirag.ingest.contract import ParsedText


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_windows_and_overlap():
    out = chunk([ParsedText(words(100), page=1)], words=40, overlap=10)
    assert [len(c.text.split()) for c in out] == [40, 40, 40]
    a, b = out[0].text.split(), out[1].text.split()
    assert a[-10:] == b[:10]
    assert out[-1].text.split()[-1] == "w99"
    assert all(c.page == 1 for c in out)


def test_never_crosses_page_or_section():
    texts = [
        ParsedText(words(30, "a"), page=1, section="S1"),
        ParsedText(words(30, "b"), page=2, section="S1"),
        ParsedText(words(30, "c"), page=2, section="S2"),
    ]
    out = chunk(texts, words=100, overlap=10)
    assert [(c.page, c.section) for c in out] == [(1, "S1"), (2, "S1"), (2, "S2")]
    assert all(len({w[0] for w in c.text.split()}) == 1 for c in out)


def test_short_block_merges_with_next_same_section():
    texts = [
        ParsedText("tiny intro", page=1, section="S"),
        ParsedText(words(30), page=1, section="S"),
        ParsedText("lonely", page=2, section="S"),
    ]
    out = chunk(texts, words=100, overlap=10)
    assert len(out) == 2
    assert out[0].text.startswith("tiny intro") and "w29" in out[0].text
    assert out[1].text == "lonely" and out[1].page == 2


def test_table_text_unsplit_and_linked():
    big = words(50)
    texts = [
        ParsedText(words(50), page=1, section="S"),
        ParsedText(big, page=1, section="S", kind="table_text", table_index=1),
        ParsedText("x " * 30, page=1, section="S"),
    ]
    out = chunk(texts, words=100, overlap=10, table_links={1: ("t_report_1", [3, 4])})
    tables = [c for c in out if c.kind == "table_text"]
    assert len(tables) == 1 and len(tables[0].text.split()) == 50
    assert (tables[0].linked_table, tables[0].linked_rids) == ("t_report_1", [3, 4])
    assert [c.kind for c in out] == ["text", "table_text", "text"]


def test_table_without_link_map_and_degenerate_overlap():
    out = chunk([ParsedText("a | b", kind="table_text", table_index=0), ParsedText(words(50))], words=10, overlap=99)
    assert out[0].linked_table is None
    assert all(len(c.text.split()) <= 10 for c in out) and len(out) > 5


def test_empty_blocks_skipped():
    assert chunk([ParsedText("  "), ParsedText("")], 100, 10) == []


def test_newlines_and_indentation_preserved():
    code = "def f(x):\n    if x:\n        return 1\n    return 0"
    bullets = "- first item here\n- second item here\n  - nested item"
    out = chunk([ParsedText(code + "\n" + words(30), section="S")], words=200, overlap=10)
    assert out[0].text.startswith(code)
    out = chunk([ParsedText(bullets + " " + words(30))], words=200, overlap=10)
    assert out[0].text.startswith(bullets)
    split = chunk([ParsedText("\n".join(words(5, f"l{i}_") for i in range(20)))], words=30, overlap=5)
    assert all("\n" in c.text for c in split)


def test_nonpositive_words_rejected():
    import pytest

    with pytest.raises(ValueError):
        chunk([ParsedText("a b c")], words=0, overlap=0)


def _grid_text(n_rows, cols=10):
    head = " | ".join(f"c{j}" for j in range(cols))
    rows = [" | ".join(f"r{i}x{j}" for j in range(cols)) for i in range(n_rows)]
    return "\n".join([head, *rows])


def test_long_table_text_split_at_rows_with_header_and_rids():
    text = _grid_text(200)  # 201 lines, ~ 2,000+ words (pipes are words)
    assert len(text.split()) > 2000
    rids = list(range(1, 201))
    out = chunk([ParsedText(text, 4, "Tbl", "table_text", 0)], words=300, overlap=60, table_links={0: ("t_x_1", rids)})
    assert len(out) > 6
    header = text.splitlines()[0]
    seen = []
    for c in out:
        assert len(c.text.split()) <= 300
        assert c.text.splitlines()[0] == header
        assert c.kind == "table_text" and c.linked_table == "t_x_1" and (c.page, c.section) == (4, "Tbl")
        lines = c.text.splitlines()[1:]
        assert [int(ln.split()[0][1:].split("x")[0]) + 1 for ln in lines] == c.linked_rids  # row i <-> rid i + 1
        seen += c.linked_rids
    assert seen == rids  # every row exactly once, no overlap


def test_table_text_with_title_rows_maps_rids_from_the_end():
    lines = ["Title of table", "a | b", *[f"v{i} | w{i}" for i in range(100)]]
    out = chunk([ParsedText("\n".join(lines), None, None, "table_text", 0)], words=60, overlap=0,
                table_links={0: ("t", list(range(10, 110)))})  # fmt: skip
    assert len(out) > 1
    assert all(c.text.startswith("Title of table\na | b\n") for c in out)
    first = out[0]
    assert first.linked_rids[0] == 10 and first.text.splitlines()[2].startswith("v0 ")
    assert [r for c in out for r in c.linked_rids] == list(range(10, 110))


def test_single_huge_row_split_at_words():
    huge = " ".join(f"x{i}" for i in range(1000))
    out = chunk([ParsedText(f"h1 | h2\n{huge}", 1, None, "table_text", 0)], words=100, overlap=0,
                table_links={0: ("t", [7])})  # fmt: skip
    assert len(out) > 9
    assert all(len(c.text.split()) <= 100 and c.text.startswith("h1 | h2\n") and c.linked_rids == [7] for c in out)
    body = " ".join(" ".join(c.text.split()[3:]) for c in out)
    assert body == huge


def test_long_ocr_and_caption_capped_by_words():
    out = chunk([ParsedText(words(1000), 1, None, "ocr"), ParsedText(words(700), 2, None, "image_caption")],
                words=100, overlap=10)  # fmt: skip
    assert all(len(c.text.split()) <= 100 for c in out) and {c.kind for c in out} == {"ocr", "image_caption"}


def test_headerless_numeric_grid_rids_exact():
    lines = [" | ".join(str(i * 10 + j) for j in range(10)) for i in range(100)]
    out = chunk([ParsedText("\n".join(lines), None, None, "table_text", 0)], words=120, overlap=0,
                table_links={0: ("t", list(range(1, 101)))})  # fmt: skip
    assert len(out) > 5
    assert [r for c in out for r in c.linked_rids] == list(range(1, 101))
    for c in out:
        assert len(c.text.split()) <= 120
        assert [int(ln.split()[0]) // 10 + 1 for ln in c.text.splitlines()] == c.linked_rids


def test_table_text_without_data_lines_falls_back_to_windows():
    text = " ".join(f"w{i}" for i in range(700))
    out = chunk([ParsedText(text, 1, None, "table_text", 0)], words=100, overlap=0, table_links={0: ("t", [1, 2, 3])})
    assert len(out) == 7 and all(len(c.text.split()) <= 100 for c in out)
    assert all(c.linked_table == "t" and c.linked_rids == [1, 2, 3] for c in out)  # unknown rows: all rids kept


def test_fewer_lines_than_rids_keeps_all_rids():
    text = "\n".join(["a | b", *[f"v{i} | w{i}" for i in range(60)]])
    out = chunk([ParsedText(text, None, None, "table_text", 0)], words=40, overlap=0,
                table_links={0: ("t", list(range(1, 81)))})  # fmt: skip
    assert len(out) > 2
    assert all(c.linked_rids == list(range(1, 81)) and c.text.startswith("a | b\n") for c in out)


def test_split_table_keeps_caption_lines_with_the_header():
    """A PDF table's caption lines (its title above the column header) are part of the header of every piece, also
    when the rids do not line up with the lines (non-exact split)."""
    rows = [f"item {i} | {i * 10} | {i * 11}" for i in range(60)]
    text = "\n".join(["Statement of Widgets", "(In thousands)", "Item | 2024 | 2023", *rows])
    out = chunk([ParsedText(text, page=4, kind="table_text", table_index=0, head_lines=2)], words=60,
                table_links={0: ("t", None)})  # fmt: skip
    assert len(out) > 2
    for c in out:
        assert c.text.startswith("Statement of Widgets\n(In thousands)\nItem | 2024 | 2023\n")
