import base64
import hashlib
import io
import json
import sqlite3
import tempfile
from pathlib import Path

import docx
import pytest
from openpyxl import Workbook
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as PdfImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from omnirag.config import ConfigError, load_config
from omnirag.ingest.contract import ParsedSource, ParsedTable, ParsedText
from omnirag.ingest.pipeline import ingest
from omnirag.ingest.vision import APPROX_ORIGIN, VisionCache, describe_image
from omnirag.llm import FakeTransport, LLMClient, fake_text
from omnirag.store.schema import ColumnSpec
from omnirag.store.store import Store
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG

RED, BLUE = (200, 30, 30), (30, 30, 200)
CHART = {
    "caption": "Bar chart of monthly GPU spend",
    "ocr_text": "GPU spend (USD)\nJan Feb Mar",
    "data_table": {"columns": ["Month", "Spend (USD)"], "rows": [["Jan", 100], ["Feb", "120"], ["Mar", 90.5]]},
}
LOGO = {"caption": "A blue square logo", "ocr_text": "", "data_table": None}
CORPUS_FILES = [
    "budget.xlsx", "charts/spend.png", "notes.docx", "readme.md", "report.pdf", "runs.sqlite", "sales.csv",
]  # fmt: skip


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "local-key-value")


def sent_image(payload) -> Image.Image:
    part = next(p for p in payload["messages"][0]["content"] if p["type"] == "image_url")
    head, data = part["image_url"]["url"].split(",", 1)
    assert head.startswith("data:image/") and head.endswith(";base64")
    return Image.open(io.BytesIO(base64.b64decode(data)))


def raw_image(payload) -> bytes:
    part = next(p for p in payload["messages"][0]["content"] if p["type"] == "image_url")
    return base64.b64decode(part["image_url"]["url"].split(",", 1)[1])


def fake_vision(endpoint, payload):
    """Red images are charts with a data table; anything else is a logo."""
    r, _, b = sent_image(payload).convert("RGB").getpixel((0, 0))
    return fake_text(json.dumps(CHART if r > b else LOGO))


def make(tmp_path, overrides=(), script=fake_vision, index="index"):
    cfg = load_config(FIXTURE_CONFIG, overrides=list(overrides))
    tracer = Tracer.null()
    transport = FakeTransport(script)
    llm = LLMClient(cfg, tracer, transport=transport, sleep=lambda s: None)
    return cfg, llm, tracer, transport, Store.create(tmp_path / index)


def png(path, color, size=(160, 120)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def make_pdf(path, logo):
    styles = getSampleStyleSheet()
    table = Table([["Quarter", "Cost"], ["Q1", "10"], ["Q2", "12"]])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, (0, 0, 0))]))
    body = " ".join(["The quarterly report covers infrastructure costs."] * 6)
    story = [Paragraph("1 Overview", styles["Heading1"]), Paragraph(body, styles["BodyText"]), table]
    if logo is not None:  # the spacer keeps PyMuPDF's table finder from merging the image into the table
        story += [Spacer(1, 40), PdfImage(str(logo), 150, 150)]
    SimpleDocTemplate(str(path), pagesize=A4).build(story)
    return path


def make_sqlite(path, rows=((10, "a", 1.5), (20, "b", 2.0))):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE runs(name TEXT, gpu_hours REAL)")
    con.executemany("INSERT INTO runs(rowid, name, gpu_hours) VALUES (?, ?, ?)", rows)
    con.commit()
    con.close()
    return path


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "sales.csv").write_text("region,revenue\nNorth,120\nSouth,90\nEast,75\n")
    wb = Workbook()
    ws = wb.active
    ws.title = "Budget"
    for row in (["team", "budget"], ["infra", 50], ["ml", 70]):
        ws.append(row)
    wb.save(root / "budget.xlsx")
    make_sqlite(root / "runs.sqlite")
    make_pdf(root / "report.pdf", png(tmp_path / "logo.png", BLUE, (150, 150)))
    d = docx.Document()
    d.add_heading("Decisions", 1)
    d.add_paragraph("We decided to buy more GPUs for the training cluster.")
    t = d.add_table(rows=3, cols=2)
    for r, (a, b) in enumerate([("Item", "Cost"), ("Server", "40"), ("Licence", "15")]):
        t.cell(r, 0).text, t.cell(r, 1).text = a, b
    d.save(root / "notes.docx")
    (root / "readme.md").write_text(
        "# Guide\n\nHow the team works.\n\n| tool | owner |\n| --- | --- |\n| sql | ana |\n"
    )
    png(root / "charts" / "spend.png", RED)
    (root / ".hidden.txt").write_text("not for the index")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]")
    (root / "_gen").mkdir()
    (root / "_gen" / "truth.json").write_text('{"answer": 42}')
    return root


@pytest.fixture
def mkdtemp_spy(monkeypatch):
    made: list[str] = []
    real = tempfile.mkdtemp

    def spy(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(tempfile, "mkdtemp", spy)
    return made


def test_mini_corpus_counts_links_and_images(tmp_path, corpus, mkdtemp_spy):
    cfg, llm, tracer, fake, store = make(tmp_path)
    report = ingest(corpus, store, cfg, llm, tracer)
    files = {f.relpath: f for f in report.files}
    assert [f.relpath for f in report.files] == CORPUS_FILES  # sorted; hidden and _gen/ skipped
    assert all(f.status == "ingested" and f.reason is None and f.seconds > 0 for f in report.files)
    assert {r: (f.format, f.parser) for r, f in files.items()} == {
        "budget.xlsx": ("xlsx", "builtin"), "charts/spend.png": ("image", "builtin"), "notes.docx": ("docx", "builtin"),
        "readme.md": ("md", "builtin"), "report.pdf": ("pdf", "builtin"), "runs.sqlite": ("sqlite", "builtin"),
        "sales.csv": ("csv", "builtin"),
    }  # fmt: skip
    assert {r: (f.tables, f.rows, f.images) for r, f in files.items()} == {
        "budget.xlsx": (1, 2, 0), "charts/spend.png": (1, 3, 1), "notes.docx": (1, 2, 0), "readme.md": (1, 1, 0),
        "report.pdf": (1, 2, 1), "runs.sqlite": (1, 2, 0), "sales.csv": (1, 3, 0),
    }  # fmt: skip
    for f in report.files:  # report counts are what the store holds
        assert len(list(store.iter_chunks(f.source_id))) == f.chunks > 0
        assert sum(t.n_rows for t in store.list_tables(f.source_id)) == f.rows
    assert report.summary() | {"seconds": 0} == {
        "files": 7, "ingested": 7, "updated": 0, "unchanged": 0, "skipped": 0, "failed": 0, "tables": 7, "rows": 15,
        "chunks": sum(f.chunks for f in report.files), "images": 2, "degraded": 0, "seconds": 0,
    }  # fmt: skip

    # every table text is linked to its stored table and rids
    linked = {c.source_id: c for c in store.iter_chunks() if c.kind == "table_text"}
    assert len(linked) == 7 and len(store.list_tables()) == 7
    tables = {t.table_name: t for t in store.list_tables()}
    for c in linked.values():
        assert tables[c.linked_table].source_id == c.source_id
        assert len(store.get_rows(c.linked_table, c.linked_rids)) == len(c.linked_rids) == tables[c.linked_table].n_rows
    runs = linked[files["runs.sqlite"].source_id]
    assert runs.linked_rids == [10, 20] and store.get_rows(runs.linked_table, [20])[0]["gpu_hours"] == 2.0
    pdf = linked[files["report.pdf"].source_id]
    assert pdf.page == 1 and "Q2 | 12" in pdf.text and store.get_rows(pdf.linked_table, [2])[0]["cost"] == 12

    # standalone image: caption + OCR chunks, an approximate typed table, a kept copy
    sid = files["charts/spend.png"].source_id
    assert [c.kind for c in store.iter_chunks(sid)] == ["image_caption", "ocr", "table_text"]
    (approx,) = store.list_tables(sid)
    assert approx.origin == APPROX_ORIGIN and approx.table_name == "spend"
    assert [(c.name, c.type, c.unit) for c in approx.columns] == [("month", "TEXT", None), ("spend", "REAL", "USD")]
    assert all(c.desc.startswith("approximate, read from the image by omni-answer") for c in approx.columns)
    assert store.get_rows("spend", [2])[0] == {"_rid": 2, "month": "Feb", "spend": 120.0}
    assert linked[sid].linked_table == "spend" and "approximate data table" in linked[sid].text
    img = store.resolve(f"img:{sid}")
    assert "Bar chart of monthly GPU spend" in img.text and "Jan Feb Mar" in img.text
    assert img.data["images"] == [f"images/{sid}/spend.png"] and f"image file: images/{sid}/spend.png" in img.text
    meta = store.get_source(sid).meta
    assert meta["images"] == [{"file": "spend.png", "page": None, "sha256": meta["images"][0]["sha256"]}]
    assert (store.index_dir / "images" / sid / "spend.png").read_bytes() == (corpus / "charts/spend.png").read_bytes()

    # embedded PDF image: caption chunk on its page, kept copy, temp dir removed
    sid = files["report.pdf"].source_id
    caps = [c for c in store.iter_chunks(sid) if c.kind == "image_caption"]
    assert [(c.page, c.text) for c in caps] == [(1, "A blue square logo")]
    (kept,) = store.get_source(sid).meta["images"]
    assert kept["page"] == 1 and (store.index_dir / "images" / sid / kept["file"]).is_file()
    assert "temp_dirs" not in store.get_source(sid).meta
    assert mkdtemp_spy and not any(Path(d).exists() for d in mkdtemp_spy)

    # the vision request: role vision, data-URL image, JSON schema, thinking off, temperature 0
    assert len(fake.calls) == 2
    call = fake.calls[0]
    assert call["model"] == "omni-answer" and call["temperature"] == 0.0
    assert call["chat_template_kwargs"] == {"enable_thinking": False}
    schema = call["response_format"]["json_schema"]["schema"]
    assert call["response_format"]["type"] == "json_schema"
    assert schema["required"] == ["caption", "ocr_text", "data_table"]
    assert {"type": "null"} in schema["properties"]["data_table"]["anyOf"]
    components = {(r["component"], r["kind"]) for r in tracer.records()}
    vision_llm = [r for r in tracer.records() if (r["component"], r["kind"]) == ("vision", "llm")]
    assert len(vision_llm) == 2 and all(";base64," not in json.dumps(r) for r in vision_llm)
    url = vision_llm[0]["input"]["messages"][0]["content"][0]["image_url"]["url"]
    assert url.startswith("data:image/png;sha256=") and url.endswith(";bytes=" + str(len(raw_image(call))))
    assert call["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")  # request intact
    assert {("ingest", "step"), ("vision", "step"), ("vision", "llm")} <= components


def test_vision_cache_reused_on_rebuild_and_rekeyed_by_model(tmp_path, corpus):
    cfg, llm, tracer, fake, store = make(tmp_path)
    ingest(corpus, store, cfg, llm, tracer)
    assert len(fake.calls) == 2
    cache = json.loads((store.index_dir / "vision_cache.json").read_text())
    assert len(cache) == 2 and all(k.endswith(":omni-answer") and len(k.split(":")[0]) == 64 for k in cache)

    def rebuild(overrides=()):
        store.close()
        for name in ("omni.sqlite", "records.sqlite"):
            (store.index_dir / name).unlink()
        return make(tmp_path, overrides=overrides)

    cfg, llm, tracer, fake, store = rebuild()
    report = ingest(corpus, store, cfg, llm, tracer)
    assert fake.calls == [] and report.summary()["images"] == 2
    assert any(c.text == "Bar chart of monthly GPU spend" for c in store.iter_chunks())
    assert any(r["meta"].get("cache_hit") for r in tracer.records() if r["component"] == "vision")

    cfg, llm, tracer, fake, store = rebuild(["endpoints.local_answer.model=other-vl"])
    ingest(corpus, store, cfg, llm, tracer)
    assert len(fake.calls) == 2 and {c["model"] for c in fake.calls} == {"other-vl"}
    assert len(json.loads((store.index_dir / "vision_cache.json").read_text())) == 4


def test_incremental_skips_unchanged_and_reingests_changed(tmp_path, corpus):
    # versions off: a changed file is replaced in place (tests/test_versions.py: versions kept)
    cfg, llm, tracer, fake, store = make(tmp_path, ["components.versions=false"])
    ingest(corpus, store, cfg, llm, tracer)
    n_chunks, n_calls = len(list(store.iter_chunks())), len(fake.calls)
    again = ingest(corpus, store, cfg, llm, tracer)
    assert [(f.relpath, f.status) for f in again.files] == [(r, "unchanged") for r in CORPUS_FILES]
    assert all(f.source_id and f.format and f.parser == "builtin" for f in again.files)
    assert len(list(store.iter_chunks())) == n_chunks and len(fake.calls) == n_calls

    (corpus / "sales.csv").write_text("region,revenue\nNorth,999\n")
    (corpus / "later.md").write_text("# Later\n\nA note added after the first ingest.\n")
    third = {f.relpath: f for f in ingest(corpus, store, cfg, llm, tracer).files}
    assert third["later.md"].status == "ingested"
    sales = third["sales.csv"]
    assert (sales.status, sales.source_id, sales.tables, sales.rows) == ("updated", "sales_csv", 1, 1)
    assert third["budget.xlsx"].status == "unchanged"
    (table,) = store.list_tables("sales_csv")
    assert table.table_name == "sales" and table.n_rows == 1
    assert store.get_rows("sales", [1, 2, 3]) == [{"_rid": 1, "region": "North", "revenue": 999}]
    (text,) = store.iter_chunks("sales_csv")
    assert text.chunk_id == "chunk:sales_csv:c0" and "1 rows" in text.text and text.linked_rids == [1]
    assert len(list(store.iter_chunks())) == n_chunks + 1  # later.md added, sales.csv replaced one for one
    assert {f.status for f in ingest(corpus, store, cfg, llm, tracer).files} == {"unchanged"}


def test_two_paths_false_stores_no_tables(tmp_path, corpus):
    cfg, llm, tracer, _, store = make(tmp_path, ["components.two_paths=false"])
    report = ingest(corpus, store, cfg, llm, tracer)
    files = {f.relpath: f for f in report.files}
    assert all(f.status == "ingested" for f in report.files)
    assert store.list_tables() == [] and report.summary()["tables"] == report.summary()["rows"] == 0
    chunks = list(store.iter_chunks())
    assert all(c.kind != "table_text" and c.linked_table is None for c in chunks)

    def text_of(rel):
        return "\n".join(c.text for c in store.iter_chunks(files[rel].source_id))

    assert "region=North; revenue=120\nregion=South; revenue=90" in text_of("sales.csv")
    assert "name=b; gpu_hours=2.0" in text_of("runs.sqlite")
    assert "quarter=Q2; cost=12" in text_of("report.pdf")
    assert "month=Feb; spend=120.0 USD" in text_of("charts/spend.png")
    spend = [c.kind for c in store.iter_chunks(files["charts/spend.png"].source_id)]
    assert spend == ["image_caption", "ocr", "text"]


def test_unknown_formats_fallback_skip_and_handler(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "notes.txt").write_text("Plain meeting notes about the launch.")
    (root / "events.ics").write_text("BEGIN:VCALENDAR\nSUMMARY:standup\nEND:VCALENDAR\n")
    (root / "menu.log").write_bytes(b"caf\xe9 opens at nine")  # not UTF-8
    (root / "blob.bin").write_bytes(b"\x00\x01\x02binary payload")

    # no handler: plain-text fallback, binary skipped
    cfg, llm, tracer, _, store = make(tmp_path)
    files = {f.relpath: f for f in ingest(root, store, cfg, llm, tracer).files}
    assert (files["notes.txt"].parser, files["notes.txt"].warnings) == ("plaintext", [])
    assert (
        files["events.ics"].parser == "plaintext" and "no parser for format 'text'" in files["events.ics"].warnings[0]
    )
    assert next(store.iter_chunks(files["menu.log"].source_id)).text == "café opens at nine"
    assert files["blob.bin"].status == "skipped" and "binary" in files["blob.bin"].reason
    assert {s.relpath for s in store.list_sources()} == {"notes.txt", "events.ics", "menu.log"}

    # handler (parsergen on): called for unknown formats only, never for .txt
    calls = []

    def handler(path, detection):
        calls.append((path.name, detection.format))
        if path.suffix != ".ics":
            return None
        table = ParsedTable(None, "ics:events", [ColumnSpec("summary", "TEXT")], [["standup"]])
        text = ParsedText("calendar: 1 event", kind="table_text", table_index=0)
        return ParsedSource("ics", "events", [table], [text], meta={"parser": "generated:ics"})

    cfg, llm, tracer, _, store = make(tmp_path, index="index2")
    files = {f.relpath: f for f in ingest(root, store, cfg, llm, tracer, unknown_handler=handler).files}
    assert sorted(calls) == [("blob.bin", "unknown"), ("events.ics", "text"), ("menu.log", "unknown")]
    ics = files["events.ics"]
    assert (ics.format, ics.parser, ics.tables, ics.rows, ics.warnings) == ("ics", "generated:ics", 1, 1, [])
    chunk = next(store.iter_chunks(ics.source_id))
    assert chunk.linked_table == "events" and chunk.linked_rids == [1]
    assert "parser" not in store.get_source(ics.source_id).meta
    assert files["menu.log"].parser == "plaintext" and files["blob.bin"].status == "skipped"

    # a raising handler falls back to plain text; parsergen off never calls the handler
    def broken(path, detection):
        raise RuntimeError("sandbox down")

    cfg, llm, tracer, _, store = make(tmp_path, index="index3")
    ics = next(
        f for f in ingest(root, store, cfg, llm, tracer, unknown_handler=broken).files if f.relpath == "events.ics"
    )
    assert ics.parser == "plaintext" and "parser generation failed: RuntimeError: sandbox down" in ics.warnings
    calls.clear()
    cfg, llm, tracer, _, store = make(tmp_path, ["components.parsergen=false"], index="index4")
    files = {f.relpath: f for f in ingest(root, store, cfg, llm, tracer, unknown_handler=handler).files}
    assert calls == [] and files["events.ics"].parser == "plaintext"


def test_bad_files_and_images_are_recorded_not_fatal(tmp_path, mkdtemp_spy):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "good.csv").write_text("a,b\n1,2\n")
    (root / "broken.pdf").write_bytes(b"%PDF-1.4 this is not really a pdf")
    make_pdf(root / "report.pdf", png(tmp_path / "logo.png", BLUE, (150, 150)))
    png(root / "pic.png", RED)
    cfg, llm, tracer, _, store = make(tmp_path, script=lambda ep, payload: fake_text("sorry, I cannot help"))
    files = {f.relpath: f for f in ingest(root, store, cfg, llm, tracer).files}
    assert files["good.csv"].status == "ingested"
    assert files["broken.pdf"].status == "failed" and files["broken.pdf"].reason
    report_pdf = files["report.pdf"]
    assert report_pdf.status == "ingested" and report_pdf.images == 0 and report_pdf.tables == 1
    assert any("not described: ValueError" in w for w in report_pdf.warnings)
    # an image-only source whose image could not be read is not stored, so a re-run retries it
    assert files["pic.png"].status == "failed" and "could not be described" in files["pic.png"].reason
    assert {s.relpath for s in store.list_sources()} == {"good.csv", "report.pdf"}
    assert mkdtemp_spy and not any(Path(d).exists() for d in mkdtemp_spy)
    assert (store.index_dir / "vision_cache.json").exists() is False  # failed readings are not cached


def test_failure_after_add_source_rolls_back_and_is_retried(tmp_path, mkdtemp_spy, monkeypatch):
    root = tmp_path / "corpus"
    root.mkdir()
    make_pdf(root / "report.pdf", png(tmp_path / "logo.png", BLUE, (150, 150)))
    cfg, llm, tracer, _, store = make(tmp_path)

    def boom(source_id, chunks):
        raise RuntimeError("disk full")

    monkeypatch.setattr(store, "add_chunks", boom)
    (rep,) = ingest(root, store, cfg, llm, tracer).files
    assert rep.status == "failed" and rep.reason == "RuntimeError: disk full"
    assert (rep.source_id, rep.tables, rep.rows) == (None, 0, 0)
    assert mkdtemp_spy and not any(Path(d).exists() for d in mkdtemp_spy)
    # nothing of the source is left: no row, table, data table, chunk or kept image
    assert store.list_sources() == [] and store.list_tables() == [] and list(store.iter_chunks()) == []
    with sqlite3.connect(store.records_path) as con:
        assert con.execute("SELECT name FROM sqlite_master").fetchall() == []
    assert not (store.index_dir / "images" / "report_pdf").exists()

    monkeypatch.undo()
    (rep,) = ingest(root, store, cfg, llm, tracer).files
    assert (rep.status, rep.tables, rep.images) == ("ingested", 1, 1) and rep.chunks > 0


def test_temp_dirs_outside_the_system_temp_dir_are_never_removed(tmp_path, monkeypatch):
    systmp, outside = tmp_path / "systmp", tmp_path / "precious"
    inside = systmp / "parse_1"
    for d in (inside, outside):
        d.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(systmp))
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "data.xyz").write_text("key: value")

    def handler(path, detection):
        return ParsedSource("xyz", texts=[ParsedText("key: value")], meta={"temp_dirs": [str(inside), str(outside)]})

    cfg, llm, tracer, _, store = make(tmp_path)
    (rep,) = ingest(root, store, cfg, llm, tracer, unknown_handler=handler).files
    assert rep.status == "ingested" and not inside.exists() and outside.is_dir()
    assert rep.warnings == [f"temp dir {outside} is outside the system temp directory; not removed"]


def test_extension_mismatch_copied_to_source_meta(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    make_sqlite(root / "legacy.csv")
    cfg, llm, tracer, _, store = make(tmp_path)
    (rep,) = ingest(root, store, cfg, llm, tracer).files
    assert (rep.status, rep.format) == ("ingested", "sqlite")
    assert rep.warnings == ["extension .csv but the content is sqlite"]
    mismatch = store.get_source(rep.source_id).meta["extension_mismatch"]
    assert mismatch == {"extension": ".csv", "expected": "csv", "detected": "sqlite"}


def test_index_dir_inside_the_corpus_is_not_ingested(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "a.md").write_text("# A\n\nSome text.\n")
    cfg, llm, tracer, _, store = make(tmp_path, index="corpus/index")
    assert [f.relpath for f in ingest(root, store, cfg, llm, tracer).files] == ["a.md"]


def test_describe_image_downscales_and_uses_cache(tmp_path):
    _, llm, tracer, fake, _ = make(tmp_path)
    big = png(tmp_path / "wide.png", RED, (2400, 600))
    cache = VisionCache(tmp_path / "cache.json")
    reading = describe_image(big, llm, tracer, cache=cache)
    assert sent_image(fake.calls[0]).size == (800, 200)  # fixture ingest.vision_max_side = 800
    assert (reading.caption, reading.model) == (CHART["caption"], "omni-answer")
    assert reading.data_table == {"columns": ["Month", "Spend (USD)"], "rows": CHART["data_table"]["rows"]}
    assert describe_image(big, llm, tracer, cache=cache) == reading and len(fake.calls) == 1
    cache.save()
    assert describe_image(big, llm, tracer, cache=VisionCache(tmp_path / "cache.json")) == reading
    assert len(fake.calls) == 1

    small = png(tmp_path / "small.png", BLUE, (50, 40))
    describe_image(small, llm, tracer)
    assert sent_image(fake.calls[1]).size == (50, 40)


def test_invalid_cache_entry_is_a_miss_and_overwritten(tmp_path):
    _, llm, tracer, fake, _ = make(tmp_path)
    img = png(tmp_path / "chart.png", RED)
    sha = hashlib.sha256(img.read_bytes()).hexdigest()
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({f"{sha}:omni-answer": {"caption": 7, "ocr": "old layout"}}))
    reading = describe_image(img, llm, tracer, cache=(cache := VisionCache(path)))
    assert reading.caption == CHART["caption"] and len(fake.calls) == 1
    cache.save()
    assert json.loads(path.read_text())[f"{sha}:omni-answer"]["caption"] == CHART["caption"]
    assert describe_image(img, llm, tracer, cache=VisionCache(path)) == reading and len(fake.calls) == 1


def test_vision_prompt_asks_for_chart_colours_and_versions_the_cache(tmp_path):
    """A chart reading names each series with its colour (legend mapping in the caption, colour-qualified column
    names); a reading cached under an earlier prompt version is a miss, and the version joins the fingerprint."""
    from omnirag.ingest import fingerprint
    from omnirag.ingest.vision import VISION_PROMPT, VISION_PROMPT_VERSION

    assert "legend mapping" in VISION_PROMPT and "colour or marker in parentheses" in VISION_PROMPT
    assert "unlabeled" in VISION_PROMPT and VISION_PROMPT_VERSION >= 2
    cfg, llm, tracer, fake, _ = make(tmp_path)
    img = png(tmp_path / "chart.png", RED)
    sha = hashlib.sha256(img.read_bytes()).hexdigest()
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({f"{sha}:omni-answer": {"caption": "old reading", "ocr_text": "", "data_table": None}}))
    reading = describe_image(img, llm, tracer, cache=(cache := VisionCache(path)))
    assert reading.caption == CHART["caption"] and len(fake.calls) == 1  # version 1 entry: read again
    sent = fake.calls[0]["messages"][0]["content"][1]["text"]
    assert sent == VISION_PROMPT
    cache.save()
    assert json.loads(path.read_text())[f"{sha}:omni-answer"]["prompt_version"] == VISION_PROMPT_VERSION
    assert describe_image(img, llm, tracer, cache=VisionCache(path)) == reading and len(fake.calls) == 1
    settings = fingerprint.ingest_settings(cfg)
    assert settings["vision_prompt"] == VISION_PROMPT_VERSION
    assert settings["ingest_output"] == fingerprint.INGEST_OUTPUT_VERSION


def test_output_versions_join_the_ingest_fingerprint(tmp_path, monkeypatch):
    """Code changes to what ingestion stores bump a version, so a stale index is never reused silently."""
    from omnirag.ingest import fingerprint

    cfg = make(tmp_path)[0]
    base = fingerprint.ingest_fingerprint(cfg)
    monkeypatch.setattr(fingerprint, "INGEST_OUTPUT_VERSION", fingerprint.INGEST_OUTPUT_VERSION + 1)
    bumped = fingerprint.ingest_fingerprint(cfg)
    monkeypatch.setattr(fingerprint, "VISION_PROMPT_VERSION", fingerprint.VISION_PROMPT_VERSION + 1)
    assert len({base, bumped, fingerprint.ingest_fingerprint(cfg)}) == 3


def test_describe_image_rejects_bad_output_and_missing_role(tmp_path):
    img = png(tmp_path / "x.png", RED)
    cfg, llm, tracer, _, _ = make(tmp_path, script=lambda ep, p: fake_text('{"ocr_text": "no caption"}'))
    with pytest.raises(ValueError, match="caption"):
        describe_image(img, llm, tracer)
    cfg.roles["local"].pop("vision")
    with pytest.raises(ConfigError, match="vision"):
        describe_image(img, llm, tracer)


def test_ingest_settings_section(load):
    assert load().ingest.vision_max_side == 800
    assert load(overrides=["ingest.vision_max_side=512"]).ingest.vision_max_side == 512
    assert load_config().ingest.vision_max_side == 1536  # configs/default.yaml
    with pytest.raises(ConfigError):
        load(overrides=["ingest.max_images=3"])
    with pytest.raises(ConfigError):
        load(overrides=["ingest.vision_max_side=0"])


# --- degraded sources are re-processed (final review S4) ----------------------------------------------------------
def test_images_not_described_mark_the_source_degraded_and_are_retried(tmp_path):
    root = tmp_path / "corpus"
    png(root / "chart.png", RED)
    calls = {"n": 0}

    def flaky(endpoint, payload):
        calls["n"] += 1
        if calls["n"] == 1:
            return fake_text("not json")  # the first reading fails
        return fake_vision(endpoint, payload)

    cfg, llm, tracer, _, store = make(tmp_path, script=flaky)
    (rep,) = ingest(root, store, cfg, llm, tracer).files
    assert rep.status == "failed" and "images could not be described" in rep.reason  # nothing else to store

    docx_path = root / "notes.docx"
    d = docx.Document()
    d.add_paragraph("GPU notes with a chart.")
    d.add_picture(str(png(tmp_path / "red.png", RED)))
    d.save(docx_path)
    (root / "chart.png").unlink()
    calls["n"] = 0
    (rep,) = ingest(root, store, cfg, llm, tracer).files
    assert rep.status == "ingested" and rep.degraded == {"images": "1 image(s) not described"}
    assert store.get_source(rep.source_id).meta["degraded"] == {"images": "1 image(s) not described"}
    report = ingest(root, store, cfg, llm, tracer)  # unchanged file, degraded: parsed again
    (rep,) = report.files
    assert rep.status == "updated" and rep.degraded == {} and rep.images == 1
    assert "re-processed: the stored version was degraded (images: 1 image(s) not described; retry 1)" in rep.warnings
    assert "degraded" not in store.get_source(rep.source_id).meta
    (rep,) = ingest(root, store, cfg, llm, tracer).files
    assert rep.status == "unchanged"


def test_degraded_reasons_and_which_are_retried():
    from omnirag.ingest.degraded import reparse_reason

    meta = lambda **d: {"degraded": d}
    assert reparse_reason({}) is None and reparse_reason(meta(card="x")) is None  # cards are rewritten, not reparsed
    assert reparse_reason(meta(parsergen="llm_error")) == "parsergen: llm_error"
    assert reparse_reason(meta(parsergen="sandbox_unavailable")) == "parsergen: sandbox_unavailable"
    assert reparse_reason(meta(parsergen="sandbox_unavailable"), sandbox_down=True) is None
    assert reparse_reason(meta(parsergen="checks_failed")) is None
    assert reparse_reason(meta(parsergen="checks_failed"), retry_degraded=True) == "parsergen: checks_failed"
    # Task 20: an unexpected parser-generator exception is permanent too; automatic retries are bounded
    assert reparse_reason(meta(parsergen="error")) is None
    assert reparse_reason(meta(parsergen="error"), retry_degraded=True) == "parsergen: error"
    twice = {"degraded": {"images": "1 image(s) not described"}, "degraded_retries": 2}
    assert reparse_reason(twice, max_retries=3) == "images: 1 image(s) not described"
    assert reparse_reason(twice, max_retries=2) is None
    assert reparse_reason(twice, retry_degraded=True, max_retries=2) == "images: 1 image(s) not described"


# --- Task 20 -------------------------------------------------------------------------------------------------------
def test_vision_output_is_capped_and_a_reply_cut_at_the_cap_is_a_failed_image(tmp_path):
    def cut(endpoint, payload):
        reply = fake_vision(endpoint, payload)  # a complete-looking JSON reading, but the model hit max_tokens
        reply["choices"][0]["finish_reason"] = "length"
        return reply

    root = tmp_path / "corpus"
    root.mkdir()
    d = docx.Document()
    d.add_paragraph("GPU notes with a chart.")
    d.add_picture(str(png(tmp_path / "red.png", RED)))
    d.save(root / "notes.docx")
    cfg, llm, tracer, transport, store = make(tmp_path, script=cut)
    assert cfg.vision.max_tokens == 4096
    (rep,) = ingest(root, store, cfg, llm, tracer).files
    assert [c["max_tokens"] for c in transport.calls] == [4096]
    assert rep.status == "ingested" and rep.images == 0 and rep.degraded == {"images": "1 image(s) not described"}
    assert any("cut at vision.max_tokens (4096)" in w for w in rep.warnings)
    assert VisionCache(store.index_dir / "vision_cache.json")._entries == {}  # a cut reading is never cached


def test_degraded_retries_are_counted_and_bounded_and_reprocessing_can_be_off(tmp_path):
    def broken(endpoint, payload):
        return fake_text("not json")  # the image is never described

    root = tmp_path / "corpus"
    root.mkdir()
    d = docx.Document()
    d.add_paragraph("GPU notes with a chart.")
    d.add_picture(str(png(tmp_path / "red.png", RED)))
    d.save(root / "notes.docx")
    cfg, llm, tracer, transport, store = make(tmp_path, script=broken)
    assert cfg.ingest.max_degraded_retries == 2

    def run(**kw):
        (rep,) = ingest(root, store, cfg, llm, tracer, **kw).files
        return rep, store.get_source("notes_docx").meta

    rep, meta = run()
    assert rep.status == "ingested" and "degraded_retries" not in meta
    rep, meta = run(reprocess_degraded=False)  # a stable index: nothing unchanged is re-processed
    assert rep.status == "unchanged" and rep.degraded and len(transport.calls) == 1
    for n in (1, 2):
        rep, meta = run()
        assert rep.status == "updated" and meta["degraded_retries"] == n and f"; retry {n})" in rep.warnings[0]
    rep, meta = run()  # out of automatic retries (ingest.max_degraded_retries = 2)
    assert rep.status == "unchanged" and meta["degraded_retries"] == 2 and len(transport.calls) == 3
    rep, meta = run(retry_degraded=True)  # an explicit retry still runs
    assert rep.status == "updated" and meta["degraded_retries"] == 3 and len(transport.calls) == 4


def test_the_retry_limit_is_not_part_of_the_ingestion_fingerprint():
    from omnirag.ingest.fingerprint import ingest_fingerprint

    base = load_config(FIXTURE_CONFIG)
    assert ingest_fingerprint(base) == ingest_fingerprint(load_config(FIXTURE_CONFIG, ["ingest.max_degraded_retries=5"]))
    assert ingest_fingerprint(base) != ingest_fingerprint(load_config(FIXTURE_CONFIG, ["vision.max_tokens=1000"]))


def test_table_headers_setting_joins_the_fingerprint_and_legacy_keeps_the_freeze7_hash(tmp_path):
    """freeze-8: `ingest.table_headers: multirow` changes what is stored (output version 4); `legacy` hashes exactly as
    freeze-7 did (version 3, the key left out), so a freeze-7 index serves the legacy control."""
    from omnirag.ingest import fingerprint

    cfg = make(tmp_path)[0]
    assert cfg.ingest.table_headers == "multirow" and fingerprint.ingest_settings(cfg)["ingest_output"] == 4
    legacy = cfg.model_copy(update={"ingest": cfg.ingest.model_copy(update={"table_headers": "legacy"})})
    settings = fingerprint.ingest_settings(legacy)
    assert settings["ingest_output"] == 3 and "table_headers" not in settings["ingest"]
    assert fingerprint.ingest_fingerprint(legacy) != fingerprint.ingest_fingerprint(cfg)
