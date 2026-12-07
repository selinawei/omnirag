import hashlib
import itertools
import json
import re
import sqlite3
import zipfile
from datetime import date

import pytest
from docx import Document
from PIL import Image
from pypdf import PdfReader

from eval.corpus_gen import build_world, render_docs, render_structured
from eval.corpus_gen.filler import TOPICS, Filler, vocabulary
from eval.corpus_gen.render_docs import (
    APPROVAL_RULE,
    BILLABLE_RULE,
    BODY_FONT_SIZE,
    BUDGET_RULE,
    CHARTS_JSON,
    COMPUTE_POLICY_PDF,
    CONFERENCE_SENTENCE,
    DATA_RETENTION_PDF,
    H200_EXCEPTION_SENTENCE,
    LEGACY_RULE,
    OKR_SCREEN_JPG,
    PER_DIEM_SENTENCE,
    PRICING_MEMO_PDF,
    PROJECT_INDEX_MD,
    RATE_CHANGE_SENTENCE,
    RETENTION_PERIODS,
    RETRACTED_RULE,
    SPEND_CHART_PNG,
    SPEND_FIGSIZE,
    START_DATE_RULE,
    TRAVEL_DATE_RULE,
    TRAVEL_EFFECTIVE_SENTENCE,
    TRAVEL_FX_RULE,
    _okr_entry,
    _spend_entry,
    eval_curve_figure,
    minutes_path,
    okr_figure,
    save_jpg,
    save_png,
    spend_chart_figure,
    travel_policy_path,
)
from eval.corpus_gen.render_structured import EXPENSES_CSV, EXPERIMENTS_DB, RATE_CARD_XLSX
from eval.corpus_gen.util import FIXED_ZIP_DATE_TIME, corpus_files, estimate_tokens, extract_text
from eval.corpus_gen.world import (
    DECOY_STYLE,
    MODEL_REVIEWS,
    PROJECT_POOL,
    TEAMS,
    UNRECORDED_FACTS,
    quarter_of,
    team_report_path,
    team_wiki_path,
)

DOC_SUFFIXES = {".pdf", ".docx", ".md", ".png", ".jpg"}
PRECEDENCE_WORDS = ("precedence", "authoritative", "source of truth", "supersede", "prevail", "takes priority")
UNRECORDED_WORDS = ("kwh", "energy", "carbon", "emission", "utilisation", "utilization", "memory", "storage cost",
                    "salary", "salaries", "compensation")  # fmt: skip
FILLER_FORBIDDEN = (
    *PRECEDENCE_WORDS, *UNRECORDED_WORDS, "approv", "bill", "price", "pricing", "cost", "budget", "spend", "per diem",
    "headcount", "expense", "deadline", "version", "retract", "legacy",
)  # fmt: skip
FILLER_FORBIDDEN_WORDS = re.compile(r"\b(rates?|caps?|ids?)\b")
INVARIANT_PDF_DATE = "D:20000101000000+00'00'"


def render(world, out):
    render_structured(world, out)
    render_docs(world, out)


@pytest.fixture(scope="module")
def easy():
    return build_world(101, "easy")


@pytest.fixture(scope="module")
def hard():
    return build_world(202, "hard")


@pytest.fixture(scope="module")
def easy_out(easy, tmp_path_factory):
    out = tmp_path_factory.mktemp("easy")
    render(easy, out)
    return out


@pytest.fixture(scope="module")
def hard_out(hard, tmp_path_factory):
    out = tmp_path_factory.mktemp("hard")
    render(hard, out)
    return out


def corpus(request, mode):
    return request.getfixturevalue(mode), request.getfixturevalue(f"{mode}_out") / "files"


def norm(text):
    return " ".join(text.split())


def doc_texts(files):
    return {
        p.relative_to(files).as_posix(): extract_text(p)
        for p in sorted(files.rglob("*"))
        if p.is_file() and p.suffix in DOC_SUFFIXES
    }


def file_hashes(root):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


def text_spans(path):
    """(text, font size) of every text fragment pypdf reads from the PDF."""
    spans = []
    for page in PdfReader(path).pages:
        page.extract_text(visitor_text=lambda text, cm, tm, font, size: spans.append((text, size)))
    return [(text, size) for text, size in spans if text.strip()]


def png_chunk_types(data):
    pos, types = 8, []
    while pos < len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        types.append(data[pos + 4 : pos + 8].decode("ascii"))
        pos += 12 + length
    return types


# determinism ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("seed", "difficulty"), [(101, "easy"), (202, "hard")])
def test_same_seed_gives_identical_document_bytes(seed, difficulty, tmp_path):
    written = render_docs(build_world(seed, difficulty), tmp_path / "a")
    render_docs(build_world(seed, difficulty), tmp_path / "b")
    first, second = file_hashes(tmp_path / "a"), file_hashes(tmp_path / "b")
    assert first == second
    files = sorted(k for k in first if k.startswith("files/"))
    assert files == sorted(p.relative_to(tmp_path / "a").as_posix() for p in written)
    assert {p.suffix for p in written} == DOC_SUFFIXES
    assert CHARTS_JSON in first


def test_documents_carry_fixed_metadata(easy_out):
    """Two renders in the same second cannot reveal a clock leak, so check every stamped value directly."""
    files = easy_out / "files"
    for path in files.rglob("*.pdf"):
        meta = PdfReader(path).metadata
        assert (meta["/CreationDate"], meta["/ModDate"]) == (INVARIANT_PDF_DATE, INVARIANT_PDF_DATE)
    for path in files.rglob("*.docx"):
        with zipfile.ZipFile(path) as archive:
            assert {info.date_time for info in archive.infolist()} == {FIXED_ZIP_DATE_TIME}
            core = archive.read("docProps/core.xml").decode()
        stamps = re.findall(r"<dcterms:(created|modified)[^>]*>([^<]*)</dcterms:\1>", core)
        assert sorted(stamps) == [("created", "2026-01-01T00:00:00Z"), ("modified", "2026-01-01T00:00:00Z")]
    pngs = list(files.rglob("*.png"))
    assert len(pngs) == 6
    for path in pngs:
        assert set(png_chunk_types(path.read_bytes())) == {"IHDR", "pHYs", "IDAT", "IEND"}  # no text, no tIME
    with Image.open(files / OKR_SCREEN_JPG) as image:
        assert image.format == "JPEG"
        assert "exif" not in image.info and not image.getexif()


def test_rendering_into_a_used_directory_leaves_no_stale_files(easy, tmp_path):
    render_docs(build_world(303, "hard"), tmp_path / "used")
    render_docs(easy, tmp_path / "used")
    render_docs(easy, tmp_path / "fresh")
    assert file_hashes(tmp_path / "used") == file_hashes(tmp_path / "fresh")


# corpus size ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["easy", "hard"])
def test_corpus_has_110_to_130_files_and_150k_to_200k_tokens(mode, request):
    _, files = corpus(request, mode)
    count = sum(1 for p in files.rglob("*") if p.is_file())
    assert 110 <= count <= 130
    assert 150_000 <= estimate_tokens(files) <= 200_000


# policies ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["easy", "hard"])
def test_pricing_memo_states_rate_change_and_h200_exception(mode, request):
    world, files = corpus(request, mode)
    path = files / PRICING_MEMO_PDF
    text = norm(extract_text(path))
    exception = H200_EXCEPTION_SENTENCE.format(rate=f"{world.rate('H200', date(2026, 1, 1)):.2f}")
    assert exception in text
    assert RATE_CHANGE_SENTENCE in text
    for gpu_type in ("A100-80G", "H100", "L40S"):
        old, new = world.rate(gpu_type, date(2026, 7, 31)), world.rate(gpu_type, date(2026, 8, 1))
        assert f"{gpu_type} {old:.2f} {new:.2f}" in text
    h200_spans = [size for span, size in text_spans(path) if "H200" in span]
    if world.hard:  # only in the footnote: smaller type, and the rate table leaves H200 out
        assert h200_spans and all(size < BODY_FONT_SIZE for size in h200_spans)
        assert text.count("H200") == exception.count("H200")
        assert "listed in the table below.1" in text
    else:
        assert BODY_FONT_SIZE in h200_spans
        rate = world.rate("H200", date(2026, 1, 1))
        assert f"H200 {rate:.2f} {rate:.2f}" in text


@pytest.mark.parametrize("mode", ["easy", "hard"])
def test_compute_policy_states_threshold_billing_and_pricing_rules(mode, request):
    world, files = corpus(request, mode)
    path = files / COMPUTE_POLICY_PDF
    assert 2 <= len(PdfReader(path).pages) <= 3
    text = norm(extract_text(path))
    for rule in (APPROVAL_RULE.format(threshold=512), BILLABLE_RULE, START_DATE_RULE, BUDGET_RULE):
        assert norm(rule) in text
    assert (norm(RETRACTED_RULE) in text) == world.hard
    assert (norm(LEGACY_RULE) in text) == world.hard
    if not world.hard:
        assert "retracted" not in text and "legacy" not in text


@pytest.mark.parametrize("mode", ["easy", "hard"])
def test_travel_policies_state_dates_caps_and_the_expense_date_rule(mode, request):
    world, files = corpus(request, mode)
    for policy in world.travel_policies:
        text = norm(extract_text(files / travel_policy_path(world, policy.version)))
        assert TRAVEL_EFFECTIVE_SENTENCE.format(date=policy.effective_from.isoformat()) in text
        assert PER_DIEM_SENTENCE.format(cap=f"{policy.per_diem_cap_usd:.2f}") in text
        assert CONFERENCE_SENTENCE.format(cap=f"{policy.conference_cap_usd:.2f}") in text
        assert norm(TRAVEL_DATE_RULE) in text
        assert norm(TRAVEL_FX_RULE) in text


def test_hard_travel_policies_carry_no_version_marker(hard, hard_out):
    marker = re.compile(r"\bv\s*[12]\b|version", re.IGNORECASE)
    paths = [hard_out / "files" / travel_policy_path(hard, p.version) for p in hard.travel_policies]
    assert [p.name for p in paths] == ["travel_policy.pdf", "travel_policy_rev.pdf"]
    for path, policy in zip(paths, hard.travel_policies, strict=True):
        meta = PdfReader(path).metadata
        for value in (path.name, meta.title, meta.subject, extract_text(path)):
            assert not marker.search(value)
        assert meta.title == "Travel and Expense Policy"
        assert f"Effective date: {policy.effective_from.isoformat()}" in extract_text(path)


def test_easy_travel_policies_carry_their_version(easy, easy_out):
    for policy in easy.travel_policies:
        path = easy_out / "files" / travel_policy_path(easy, policy.version)
        assert path.name == f"travel_policy_{policy.version}.pdf"
        assert PdfReader(path).metadata.title == f"Travel and Expense Policy {policy.version}"


@pytest.mark.parametrize("mode", ["easy", "hard"])
def test_retention_periods_are_stated_once_by_the_policy_table(mode, request):
    _, files = corpus(request, mode)
    text = norm(extract_text(files / DATA_RETENTION_PDF))
    for data_class, period in RETENTION_PERIODS.items():
        assert text.count(period) == 1, (data_class, period)
        assert f"{data_class} {period}" in text  # the table row
    units = re.compile(r"\b(days?|weeks?|months?|years?|life of)\b")
    assert len(units.findall(text)) == sum(len(units.findall(period)) for period in RETENTION_PERIODS.values())


# facts in documents -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["easy", "hard"])
def test_conflicting_facts_are_stated_only_by_their_two_sources(mode, request):
    world, files = corpus(request, mode)
    texts = doc_texts(files)
    for conflict in world.conflicts:
        first, second = conflict.statements
        assert first.date.isocalendar()[:2] == second.date.isocalendar()[:2]
        for statement in conflict.statements:
            assert statement.date.isoformat() in texts[statement.source]
        if conflict.attribute == "planned_headcount_2027":
            for statement in conflict.statements:
                assert f"Approved headcount for 2027: {statement.value}." in texts[statement.source]
        else:
            project = world.project(conflict.subject)
            for statement in conflict.statements:
                row = next(line for line in texts[statement.source].splitlines() if project.name in line)
                assert statement.value in row
                others = {name for name, text in texts.items() if statement.value in text}
                assert others == {statement.source}
    stating = {name for name, text in texts.items() if "headcount for 2027" in text}
    expected = {team_wiki_path(t) for t in TEAMS} | {team_report_path(t, "Q3") for t in TEAMS}
    assert stating == expected  # never the Q2 reports, notes, minutes or policies
    for name, text in texts.items():
        lowered = text.lower()
        assert not any(word in lowered for word in PRECEDENCE_WORDS), name
        assert not any(word in lowered for word in UNRECORDED_WORDS), name


@pytest.mark.parametrize("mode", ["easy", "hard"])
def test_project_index_and_team_pages_match_the_world(mode, request):
    world, files = corpus(request, mode)
    index = (files / PROJECT_INDEX_MD).read_text()
    for project in world.projects:
        lead = world.person(project.lead_id).name
        assert f"| {project.code} | {project.name} | {'; '.join(project.aliases)} | {project.team} | {lead} |" in index
    for team in TEAMS:
        page = (files / team_wiki_path(team)).read_text()
        members = world.team_members(team)
        assert all(f"| {p.name} | {p.role} | {p.email} | {p.office} |" in page for p in members)
        assert f"The {team} team currently has {len(members)} members." in page
        assert "Last updated: 2026-09-30" in page


@pytest.mark.parametrize("mode", ["easy", "hard"])
def test_minutes_record_release_decisions(mode, request):
    world, files = corpus(request, mode)
    for meeting, day, count in MODEL_REVIEWS:
        text = extract_text(files / minutes_path(day, "model_review"))
        decisions_part = text[text.index("\nDecisions\n") : text.index("\nAction items\n")]
        decisions = [d for d in world.decisions if d.meeting == meeting]
        assert len(decisions) == count
        for decision in decisions:
            project = world.project(decision.project_code)
            line = next(row for row in decisions_part.splitlines() if decision.run_id in row)
            assert decision.release_deadline.isoformat() in line and decision.benchmark in line
            if world.hard:
                assert any(alias in line for alias in project.aliases)
                assert project.code not in decisions_part
            else:
                assert line.split("\t")[:2] == [f"{project.code} ({project.name})", decision.run_id]


@pytest.mark.parametrize("mode", ["easy", "hard"])
def test_quarterly_reports_state_headcount_and_preliminary_spend(mode, request):
    world, files = corpus(request, mode)
    for report in world.quarterly_reports:
        doc = Document(str(files / team_report_path(report.team, report.quarter)))
        text = "\n".join(p.text for p in doc.paragraphs)
        assert f"has {report.headcount} members at the end of {report.quarter} 2026" in text
        assert ("2027" in text) == (report.quarter == "Q3")
        spend = next(t for t in doc.tables if t.rows[0].cells[0].text == "Month")
        figures = [row.cells[1].text for row in spend.rows[1:]]
        assert figures == [f"{int(v):,}" for v in report.gpu_spend_reported_usd.values()]


@pytest.mark.parametrize("mode", ["easy", "hard"])
def test_weekly_note_run_facts_match_the_database(mode, request):
    world, files = corpus(request, mode)
    pattern = re.compile(r"Run (R-\d{5}) on (.+?) (completed|failed|was cancelled|is still running) \((\d) x (\S+)\)\.")
    statuses = {"completed": "completed", "failed": "failed", "was cancelled": "cancelled",
                "is still running": "running"}  # fmt: skip
    found = 0
    for path in (files / "notes" / "weekly").glob("*.md"):
        for run_id, ref, status, gpus, gpu_type in pattern.findall(path.read_text()):
            run = world.run(run_id)
            project = world.project(run.project_code)
            assert (statuses[status], int(gpus), gpu_type) == (run.status, run.num_gpus, run.gpu_type)
            assert ref in project.aliases if world.hard else ref == f"{project.code} ({project.name})"
            assert not run.retracted
            found += 1
    assert found >= 40


# charts and screenshots -------------------------------------------------------------------------------------------


def test_charts_json_matches_the_values_drawn(hard, hard_out, tmp_path):
    files = hard_out / "files"
    charts = json.loads((hard_out / CHARTS_JSON).read_text())

    spend = charts["monthly_gpu_spend_by_team"]
    assert spend["file"] == SPEND_CHART_PNG and len(spend["months"]) == 10
    assert [s["team"] for s in spend["series"]] == list(TEAMS)
    for line in spend["series"]:
        assert line["values"] == [str(hard.team_gpu_spend(line["team"], m)) for m in spend["months"]]
    fig = spend_chart_figure(spend)
    ax = fig.axes[0]
    assert [[bar.get_width() for bar in c] for c in ax.containers] == [
        [float(v) for v in s["values"]] for s in spend["series"]
    ]
    assert [t.get_text() for t in ax.texts] == [label for s in spend["series"] for label in s["labels"]]
    assert save_png(fig, tmp_path / "spend.png").read_bytes() == (files / SPEND_CHART_PNG).read_bytes()

    curves = charts["eval_curves"]
    assert len(curves) == len(hard.real_projects()) // 2
    for entry in curves:
        for point in entry["points"]:
            run = hard.run(point["run_id"])
            assert run.project_code == entry["project_code"] and run.status == "completed" and not run.retracted
            assert point["value"] == str(hard.eval_value(run.run_id, entry["benchmark"]))
        fig = eval_curve_figure(entry)
        ax = fig.axes[0]
        assert list(ax.lines[0].get_ydata()) == [float(p["value"]) for p in entry["points"]]
        assert [t.get_text() for t in ax.texts] == [p["value"] for p in entry["points"]]
        assert [t.get_text() for t in ax.get_xticklabels()] == [p["run_id"] for p in entry["points"]]
        drawn = save_png(fig, tmp_path / "curve.png").read_bytes()
        assert drawn == (files / entry["file"]).read_bytes()

    okr = charts["okr_dashboard_q3"]
    assert {row[0] for row in okr["rows"]} == set(TEAMS)
    fig = okr_figure(okr)
    cells = fig.axes[0].tables[0].get_celld()
    assert [cells[(0, c)].get_text().get_text() for c in range(5)] == okr["columns"]
    for r, row in enumerate(okr["rows"], start=1):
        assert [cells[(r, c)].get_text().get_text() for c in range(5)] == row
    assert save_jpg(fig, tmp_path / "okr.jpg").read_bytes() == (files / OKR_SCREEN_JPG).read_bytes()


def test_okr_targets_exist_only_in_the_screenshot(hard, hard_out):
    okr = json.loads((hard_out / CHARTS_JSON).read_text())["okr_dashboard_q3"]
    texts = doc_texts(hard_out / "files")
    for row in okr["rows"]:
        for value in (row[2], row[3]):
            assert not any(value in text for text in texts.values())


def assert_spend_labels_legible(entry):
    """Every value label is horizontal, at least 10 pt at the saved size, inside the axes and overlaps no other."""
    fig = spend_chart_figure(entry)
    assert tuple(fig.get_size_inches()) == SPEND_FIGSIZE
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax = fig.axes[0]
    area = ax.get_window_extent(renderer)
    boxes = []
    for label in ax.texts:
        assert label.get_rotation() == 0 and label.get_fontsize() >= 10
        box = label.get_window_extent(renderer)
        assert area.x0 <= box.x0 and box.x1 <= area.x1 and area.y0 <= box.y0 and box.y1 <= area.y1, label
        boxes.append(box)
    assert len(boxes) == sum(len(line["values"]) for line in entry["series"])
    assert not any(a.overlaps(b) for a, b in itertools.combinations(boxes, 2))


def synthetic_spend_entry(values_for_month):
    """A spend-chart entry with the given per-team values in every month (labels formatted like the renderer's)."""
    entry = _spend_entry(build_world(101, "easy"))
    for line, value in zip(entry["series"], values_for_month, strict=True):
        line["values"] = [str(value)] * len(entry["months"])
        line["labels"] = [f"{line['team']} ${round(value):,}"] * len(entry["months"])
    return entry


@pytest.mark.parametrize("difficulty", ["easy", "hard"])
@pytest.mark.parametrize("seed", [*range(1, 31), 101, 202, 303])
def test_spend_chart_labels_are_legible_and_do_not_overlap(seed, difficulty):
    assert_spend_labels_legible(_spend_entry(build_world(seed, difficulty)))


@pytest.mark.parametrize("values", [(999_999.99,) * 4, (1.0, 999_999.99, 1.0, 999_999.99), (5.0, 3.0, 8.0, 1.0)])
def test_spend_chart_labels_fit_extreme_values(values):
    assert_spend_labels_legible(synthetic_spend_entry(values))


def test_okr_targets_need_completed_q2_runs():
    world = build_world(101, "easy")
    world.runs = [r for r in world.runs if not (r.status == "completed" and quarter_of(r.start_ts.date()) == "Q2")]
    with pytest.raises(AssertionError, match=r"no completed Q2 run of [A-Z]{3}-[A-Z]+"):
        _okr_entry(world)


# filler -----------------------------------------------------------------------------------------------------------


def _names_and_aliases():
    names = []
    for entries in PROJECT_POOL.values():
        for word, name, aliases in entries:
            names += [word, name, *aliases]
    for suffix, _, aliases in DECOY_STYLE.values():
        names += [suffix, *aliases]
    return names


def test_filler_cannot_contradict_facts():
    generated = []
    for topic in TOPICS:
        filler = Filler(7, f"test:{topic}")
        generated += filler.paragraphs(topic, 20)
        for kind in ("done", "next", "risk", "step", "action"):
            generated += filler.items(kind, "ops" if topic in ("policy", "retention") else topic, 5)
    generated += Filler(7, "rules").items("rule", "policy", 10)
    forbidden_names = [re.compile(rf"\b{re.escape(n.lower())}\b") for n in _names_and_aliases()]
    for text in vocabulary() + generated:
        lowered = text.lower()
        assert not re.search(r"\d", text), text
        assert not any(word in lowered for word in FILLER_FORBIDDEN), text
        assert not FILLER_FORBIDDEN_WORDS.search(lowered), text
        assert not any(p.search(lowered) for p in forbidden_names), text
        assert not any(fact.split(" (")[0] in lowered for fact in UNRECORDED_FACTS), text


def test_filler_is_seeded_and_avoids_repeats():
    first = Filler(5, "notes").paragraphs("speech", 6)
    assert first == Filler(5, "notes").paragraphs("speech", 6)
    assert first != Filler(6, "notes").paragraphs("speech", 6)
    assert first != Filler(5, "other").paragraphs("speech", 6)
    sentences = [s for p in first for s in re.split(r"(?<=\.) ", p)]
    assert len(sentences) == len(set(sentences))
    report = Filler(5, "report").paragraph("report:platform")
    assert not any(noun in report for noun in ("tokenizer", "detection head", "beam-search decoder"))


# text extraction --------------------------------------------------------------------------------------------------


def test_extract_text_handles_every_corpus_format(easy, easy_out, tmp_path):
    files = easy_out / "files"
    db_text = extract_text(files / EXPERIMENTS_DB).splitlines()
    with sqlite3.connect(files / EXPERIMENTS_DB) as con:
        tables = [row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        rows = sum(con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables)
    assert [line for line in db_text if line.startswith("[table ")] == [f"[table {t}]" for t in tables]
    assert len(db_text) == rows + 2 * len(tables)
    run = easy.runs[0]
    assert any(line.startswith(f"{run.run_id}\t{run.project_code}\t{run.owner_id}") for line in db_text)
    xlsx = extract_text(files / RATE_CARD_XLSX).splitlines()
    assert xlsx[:2] == ["[sheet From 2026-01-01]", "GPU type\tEffective from\tUSD per GPU-hour"]
    assert len(xlsx) == 2 * (1 + 1 + 4)
    assert extract_text(files / EXPENSES_CSV) == (files / EXPENSES_CSV).read_text()
    assert extract_text(files / PROJECT_INDEX_MD) == (files / PROJECT_INDEX_MD).read_text()
    assert extract_text(files / PRICING_MEMO_PDF).startswith("GPU pricing memo\n")
    report = extract_text(files / team_report_path("Speech", "Q2"))
    assert report.startswith("Speech team - quarterly report, Q2 2026\n")
    assert "\nMonth\tGPU spend (USD, preliminary)\n" in report
    assert extract_text(files / SPEND_CHART_PNG) == extract_text(files / OKR_SCREEN_JPG) == ""
    assert estimate_tokens(files / PRICING_MEMO_PDF) == len(extract_text(files / PRICING_MEMO_PDF)) // 4
    total = sum(len(extract_text(p)) for p in files.rglob("*") if p.is_file())
    assert estimate_tokens(files) == total // 4
    unknown = tmp_path / "notes.txt"
    unknown.write_text("x")
    with pytest.raises(ValueError, match="no text extractor"):
        extract_text(unknown)


def test_token_estimate_skips_hidden_and_generator_files(easy_out, tmp_path):
    files = easy_out / "files"
    before = estimate_tokens(files)
    corpus = corpus_files(files)
    hidden = [files / ".DS_Store", files / "notes" / ".DS_Store", files / ".cache" / "x.bin", files / "_gen" / "y.json"]
    try:
        for path in hidden:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\x00\x01 not a corpus file")
        assert corpus_files(files) == corpus
        assert estimate_tokens(files) == before
        assert estimate_tokens(easy_out) == before  # out_dir/_gen/charts.json is skipped as well
    finally:
        for path in hidden:
            path.unlink()
        (files / ".cache").rmdir()
        (files / "_gen").rmdir()
    stray = tmp_path / "corpus" / "notes" / "todo.txt"
    stray.parent.mkdir(parents=True)
    stray.write_text("x")
    with pytest.raises(ValueError, match=r"no text extractor for .*notes/todo\.txt"):
        estimate_tokens(tmp_path / "corpus")
