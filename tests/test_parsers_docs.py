from pathlib import Path

import docx
import pymupdf
import pytest
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

from omnirag.ingest.contract import validate
from omnirag.ingest.parsers.docx import parse_docx
from omnirag.ingest.parsers.image import parse_image
from omnirag.ingest.parsers.markdown import parse_markdown
from omnirag.ingest.parsers.pdf import parse_pdf
from omnirag.ingest.router import ParserRegistry


def png(path, size=(150, 150)):
    Image.new("RGB", size, (200, 30, 30)).save(path)
    return path


@pytest.fixture
def pdf_path(tmp_path):
    styles = getSampleStyleSheet()
    grid = [["Region", "Revenue", "Growth"], ["North", "120", "5%"], ["South", "90", "7%"]]
    tbl = Table(grid)
    tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, (0, 0, 0))]))
    body = " ".join(["Ordinary body sentence about operations."] * 12)
    story = [
        Paragraph("1 Overview", styles["Heading1"]),
        Paragraph(body, styles["BodyText"]),
        tbl,
        PageBreak(),
        Paragraph("2 Outlook", styles["Heading1"]),
        Paragraph("Second page unique marker zebra. " + body, styles["BodyText"]),
    ]
    p = tmp_path / "report.pdf"
    SimpleDocTemplate(str(p), pagesize=A4).build(story)
    return p


def test_pdf_pages_sections_and_tables(pdf_path):
    src = parse_pdf(pdf_path)
    assert validate(src) == []
    pages = {t.page for t in src.texts}
    assert pages == {1, 2}
    p2 = [t for t in src.texts if t.page == 2 and t.kind == "text"]
    assert p2 and "zebra" in p2[0].text and "zebra" not in " ".join(t.text for t in src.texts if t.page == 1)
    assert [t.section for t in src.texts if t.kind == "text"] == ["1 Overview", "2 Outlook"]
    assert len(src.tables) == 1
    t = src.tables[0]
    assert t.origin == "pdf:p1:t0"
    assert [c.name for c in t.columns] == ["region", "revenue", "growth"]
    assert t.rows[0] == ["North", 120, 5]
    tt = [x for x in src.texts if x.kind == "table_text"]
    assert len(tt) == 1 and tt[0].table_index == 0 and tt[0].page == 1 and "South | 90 | 7%" in tt[0].text
    # table content is not duplicated in the page's plain text
    assert "South" not in next(x for x in src.texts if x.page == 1 and x.kind == "text").text


def test_pdf_images_and_bad_file(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Caption page")
    page.insert_image(pymupdf.Rect(72, 100, 272, 300), filename=str(png(tmp_path / "big.png", (200, 200))))
    page.insert_image(pymupdf.Rect(300, 100, 330, 130), filename=str(png(tmp_path / "small.png", (30, 30))))
    p = tmp_path / "img.pdf"
    doc.save(p)
    src = parse_pdf(p)
    assert len(src.images) == 1 and src.images[0].page == 1 and src.images[0].path.exists()
    with pytest.raises(pymupdf.FileNotFoundError):  # an unreadable file is the pipeline's to record
        parse_pdf(tmp_path / "missing.pdf")


@pytest.fixture
def docx_path(tmp_path):
    d = docx.Document()
    d.add_heading("2 Decisions", 1)
    d.add_paragraph("We decided to ship the release in March.")
    d.add_heading("2.1 Release", 2)
    d.add_paragraph("Release owner is Dana.")
    t = d.add_table(rows=3, cols=2)
    for r, (a, b) in enumerate([("Item", "Cost"), ("Server", "40"), ("Licence", "15")]):
        t.cell(r, 0).text, t.cell(r, 1).text = a, b
    d.add_heading("3 Risks", 1)
    d.add_paragraph("Vendor delay.")
    d.add_picture(str(png(tmp_path / "pic.png")))
    p = tmp_path / "notes.docx"
    d.save(p)
    return p


def test_docx_sections_table_image(docx_path):
    src = parse_docx(docx_path)
    assert validate(src) == []
    secs = [(t.section, t.text) for t in src.texts if t.kind == "text"]
    assert secs == [
        ("2 Decisions", "We decided to ship the release in March."),
        ("2 Decisions > 2.1 Release", "Release owner is Dana."),
        ("3 Risks", "Vendor delay."),
    ]
    assert src.tables[0].origin == "docx:t0" and src.tables[0].rows == [["Server", 40], ["Licence", 15]]
    tt = next(t for t in src.texts if t.kind == "table_text")
    assert tt.section == "2 Decisions > 2.1 Release" and tt.table_index == 0 and "Server | 40" in tt.text
    assert len(src.images) == 1 and src.images[0].path.exists()
    assert "warnings" not in src.meta


MD = """# Plan

Intro paragraph.

## Budget

| Item | Cost |
|------|------|
| Server | 40 |
| Licence | 15 |

### Notes

```python
x = 1
```

## Risks

Vendor delay.
"""


def test_markdown_sections_and_table(tmp_path):
    p = tmp_path / "plan.md"
    p.write_text(MD)
    src = parse_markdown(p)
    assert validate(src) == []
    assert src.title == "Plan"
    text = {t.section: t.text for t in src.texts if t.kind == "text"}
    assert text["Plan"] == "Intro paragraph."
    assert text["Plan > Budget > Notes"] == "x = 1"
    assert text["Plan > Risks"] == "Vendor delay."
    assert src.tables[0].origin == "md:t0" and src.tables[0].rows == [["Server", 40], ["Licence", 15]]
    tt = next(t for t in src.texts if t.kind == "table_text")
    assert tt.section == "Plan > Budget" and tt.table_index == 0


def test_image_parser_and_registry(tmp_path):
    p = png(tmp_path / "a.png")
    src = parse_image(p)
    assert src.format == "image" and src.images[0].path == p and validate(src) == []
    reg = ParserRegistry()
    assert {"pdf", "docx", "md", "image"} <= set(reg.formats())


def make_pdf(path, pages):
    """pages: list of [(y, fontsize, text)]; one text line each."""
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page()
        for y, size, text in items:
            page.insert_text((72, y), text, fontsize=size)
    doc.save(path)
    return path


BODY = "plain body words go here for the section"


def test_pdf_sections_per_block_and_carry_over(tmp_path):
    p = make_pdf(
        tmp_path / "s.pdf",
        [
            [(80, 11, "1 Intro body line"), (100, 11, BODY), (200, 20, "2 Methods"), (240, 11, "methods " + BODY)],
            [
                (80, 11, "still methods text continues"),
                (100, 11, BODY),
                (200, 20, "3 Results"),
                (240, 11, "res " + BODY),
                (400, 20, "4 Discussion"),
                (440, 11, "disc " + BODY),
            ],
            [(80, 11, "discussion goes on without a heading"), (100, 11, BODY)],
        ],
    )
    src = parse_pdf(p)

    def at(marker):
        return next((t.page, t.section) for t in src.texts if marker in t.text)

    assert at("1 Intro") == (1, None)
    assert at("methods " + BODY) == (1, "2 Methods")
    assert at("still methods") == (2, "2 Methods")  # page starts mid-section
    assert at("res " + BODY) == (2, "3 Results")
    assert at("disc " + BODY) == (2, "4 Discussion")  # second heading on the same page
    assert at("discussion goes on") == (3, "4 Discussion")  # carried to a page with no heading


def test_pdf_table_gets_section_of_heading_above(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "1 Intro", fontsize=20)
    page.insert_text((72, 110), BODY, fontsize=11)
    page.insert_text((72, 160), "2 Methods", fontsize=20)
    p = tmp_path / "t.pdf"
    doc.save(p)
    # build the table with reportlab-free ruled lines so find_tables sees it
    doc = pymupdf.open(p)
    page = doc[0]
    x0, y0, cw, rh = 72, 180, 80, 20
    cells = [["Item", "Cost"], ["Server", "40"], ["Licence", "15"]]
    for r in range(4):
        page.draw_line((x0, y0 + r * rh), (x0 + 2 * cw, y0 + r * rh))
    for c in range(3):
        page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + 3 * rh))
    for r, row in enumerate(cells):
        for c, v in enumerate(row):
            page.insert_text((x0 + c * cw + 4, y0 + r * rh + 14), v, fontsize=11)
    p2 = tmp_path / "t2.pdf"
    doc.save(p2)
    src = parse_pdf(p2)
    tt = next(t for t in src.texts if t.kind == "table_text")
    assert tt.section == "2 Methods"


def _ruled_table(page, x0, y0, cells, cw=90, rh=20):
    for r in range(len(cells) + 1):
        page.draw_line((x0, y0 + r * rh), (x0 + len(cells[0]) * cw, y0 + r * rh))
    for c in range(len(cells[0]) + 1):
        page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + len(cells) * rh))
    for r, row in enumerate(cells):
        for c, v in enumerate(row):
            page.insert_text((x0 + c * cw + 4, y0 + r * rh + 14), v, fontsize=10)


def test_pdf_table_text_is_headed_by_the_lines_above_it(tmp_path):
    """A table's `table_text` chunk starts with the text right above it on its page (a statement title, its unit
    line), so a search for the statement finds its rows; a second table gets only the lines between the two; the
    SQL table and the page text are unchanged."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), BODY, fontsize=11)
    page.insert_text((72, 100), "Consolidated Statement of Widgets", fontsize=11)
    page.insert_text((72, 115), "(In thousands)", fontsize=11)
    _ruled_table(page, 72, 130, [["Item", "2024", "2023"], ["Gears, net", "120", "110"], ["Bolts", "15", "12"]])
    page.insert_text((72, 230), "Segment detail", fontsize=11)
    _ruled_table(page, 72, 245, [["Segment", "Units"], ["North", "7"], ["South", "9"]])
    p = tmp_path / "w.pdf"
    doc.save(p)
    src = parse_pdf(p)
    first, second = [t for t in src.texts if t.kind == "table_text"]
    head = "Consolidated Statement of Widgets\n(In thousands)\nItem |"
    assert head in first.text and first.text.index(head) < first.text.index("Gears, net") and first.page == 1
    assert len(first.text.split("\nItem |")[0].splitlines()) <= 3  # at most CAPTION_LINES lines
    assert second.text.startswith("Segment detail\nSegment |") and "Widgets" not in second.text
    assert len(src.tables) == 2 and any("Gears, net" in r for r in src.tables[0].rows)  # the SQL rows: no caption
    page_text = " ".join(t.text for t in src.texts if t.kind == "text")
    assert "Consolidated Statement of Widgets" in page_text and "Gears, net" not in page_text


def test_pdf_caption_comes_from_the_table_column_only(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((400, 80), "Other column heading", fontsize=11)
    page.insert_text((72, 100), "Statement of Gadgets", fontsize=11)
    _ruled_table(page, 72, 120, [["Item", "2024"], ["Cogs", "5"], ["Pins", "6"]])
    p = tmp_path / "c2.pdf"
    doc.save(p)
    (tt,) = [t for t in parse_pdf(p).texts if t.kind == "table_text"]
    assert tt.text.startswith("Statement of Gadgets\n") and "Other column" not in tt.text and tt.head_lines == 1


def test_pdf_cover_title_is_not_a_section(tmp_path):
    p = make_pdf(
        tmp_path / "c.pdf",
        [
            [(200, 30, "Annual Report")],
            [(80, 11, BODY), (100, 11, BODY)],
        ],
    )
    src = parse_pdf(p)
    assert src.title == "Annual Report"
    assert all(t.section is None for t in src.texts)


def test_pdf_one_bad_image_does_not_abort_rest(tmp_path, monkeypatch):
    doc = pymupdf.open()
    page = doc.new_page()
    for i, x in enumerate((72, 300)):
        img = png(tmp_path / f"i{i}.png", (200 + i * 10, 200 + i * 10))
        page.insert_image(pymupdf.Rect(x, 100, x + 150, 250), filename=str(img))
    p = tmp_path / "two.pdf"
    doc.save(p)
    real = pymupdf.Document.extract_image
    calls = []

    def flaky(self, xref):
        calls.append(xref)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return real(self, xref)

    monkeypatch.setattr(pymupdf.Document, "extract_image", flaky)
    src = parse_pdf(p)
    assert len(src.images) == 1 and len(src.meta["warnings"]) == 1


def test_temp_dirs_lazy_and_recorded(tmp_path):
    d = docx.Document()
    d.add_paragraph("no images here")
    p = tmp_path / "plain.docx"
    d.save(p)
    assert "temp_dirs" not in parse_docx(p).meta
    withimg = parse_docx_with_image(tmp_path)
    assert len(withimg.meta["temp_dirs"]) == 1 and withimg.images[0].path.parent == Path(withimg.meta["temp_dirs"][0])


def parse_docx_with_image(tmp_path):
    d = docx.Document()
    d.add_picture(str(png(tmp_path / "q.png")))
    p = tmp_path / "img.docx"
    d.save(p)
    return parse_docx(p)


def test_pdf_short_first_page_keeps_h1_as_section(tmp_path):
    p = make_pdf(
        tmp_path / "short.pdf",
        [
            [(100, 20, "1 Summary"), (140, 11, "short intro " + BODY), (160, 11, BODY), (180, 11, BODY)],
            [(80, 11, BODY), (100, 11, BODY)],
        ],
    )
    src = parse_pdf(p)
    assert src.title == "short.pdf"
    assert [t.section for t in src.texts] == ["1 Summary", "1 Summary"]
