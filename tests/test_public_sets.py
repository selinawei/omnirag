"""Public-dataset sets (eval/public): converters on tiny fixtures and the committed question/gold files. Offline."""

import copy
import json
import sqlite3
import zipfile

import pytest
from docx import Document
from openpyxl import load_workbook

from eval.public import bird, chartqa, financebench, tatqa
from eval.public.__main__ import main
from eval.public.build import (
    CORE_PER_DATASET,
    CORE_SET,
    CORPORA_DIR,
    DATASETS,
    DEV_SET,
    GOLD_DIR,
    GOLD_KEYS,
    MANIFEST,
    QUESTION_KEYS,
    QUESTIONS_DIR,
    block_records,
    check_corpora,
    check_records,
    committed,
    rederive_gold,
    write_sets,
)
from eval.public.common import PublicItem, seeded_order, significant_digits

# ------------------------------------------------------------------------------------------------ TAT-QA

TABLE = [
    ["", "Year Ended", "", ""],
    ["", "2019", "2018", "% Change"],
    ["Revenue", "$1,571.7", "$1,402.0", "12.1 %"],
    ["Cost of sales", "(831.7)", "(840.4)", "(1.0)"],
    ["Other items", "—", "93.8", ""],
    ["Total", "$740.0", "$655.4", "12.9%"],
]
PARAGRAPHS = [
    {"uid": "b", "order": 2, "text": "Revenue grew because of new contracts."},
    {"uid": "a", "order": 1, "text": "Amounts are in millions of dollars."},
]


def tatqa_context(uid="0123456789abcdef", question=None):
    question = question or {
        "uid": "q1",
        "order": 1,
        "question": "What was the change in revenue between 2018 and 2019?",
        "answer": 169.7,
        "derivation": "1,571.7 - 1,402.0",
        "answer_type": "arithmetic",
        "answer_from": "table-text",
        "rel_paragraphs": ["1"],
        "scale": "million",
        "facts": ["1571.7", "1402.0"],
    }
    return {"table": {"uid": uid, "table": TABLE}, "paragraphs": PARAGRAPHS, "questions": [question]}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$831.7", (831.7, '"$"#,##0.0')),
        ("(3.1)", (-3.1, "#,##0.0;(#,##0.0)")),
        ("1,571.7", (1571.7, "#,##0.0")),
        ("$ 6,577", (6577, '"$"#,##0')),
        ("2019", (2019, "0")),
        ("-34.8", (-34.8, "#,##0.0")),
        ("38.3 %", (38.3, '#,##0.0" %"')),
        ("—", None),
        ("n/a", None),
        ("(3.1", None),
        ("", None),
    ],
)
def test_tatqa_parse_cell(text, expected):
    assert tatqa.parse_cell(text) == expected


def test_tatqa_table_to_xlsx_keeps_headers_as_text_and_numbers_as_numbers(tmp_path):
    assert tatqa.header_rows(TABLE) == 2
    path = tatqa.table_to_xlsx(TABLE, tmp_path / "t.xlsx")
    sheet = load_workbook(path).active
    assert sheet.title == "Table"
    assert [c.value for c in sheet[2]] == [None, "2019", "2018", "% Change"]  # header years stay text
    revenue = sheet[3]
    assert [c.value for c in revenue] == ["Revenue", 1571.7, 1402, 12.1]
    assert revenue[1].number_format == '"$"#,##0.0'
    assert revenue[3].number_format == '#,##0.0" %"'
    assert [c.value for c in sheet[4]][1:] == [-831.7, -840.4, -1]
    assert sheet["B5"].value == "—" and sheet["D5"].value is None
    # deterministic bytes: a second write is identical
    again = tatqa.table_to_xlsx(TABLE, tmp_path / "u.xlsx")
    assert again.read_bytes() == path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        assert all(info.date_time == (2026, 1, 1, 0, 0, 0) for info in archive.infolist())


def test_tatqa_paragraphs_to_docx_in_order_and_deterministic(tmp_path):
    path = tatqa.paragraphs_to_docx(PARAGRAPHS, tmp_path / "t.docx", "Report excerpt x")
    texts = [p.text for p in Document(str(path)).paragraphs]
    assert texts == [
        "Report excerpt x",
        "Amounts are in millions of dollars.",
        "Revenue grew because of new contracts.",
    ]
    assert (
        tatqa.paragraphs_to_docx(PARAGRAPHS, tmp_path / "u.docx", "Report excerpt x").read_bytes() == path.read_bytes()
    )


def test_tatqa_derivation_and_candidates():
    assert tatqa.eval_derivation("((2,756-2,680)/2,680) * 100") == pytest.approx(2.8358, rel=1e-4)
    assert tatqa.eval_derivation("$22,325-$29,088") == -6763
    assert tatqa.eval_derivation("2019: 1,234") is None
    assert tatqa.eval_derivation("__import__('os')") is None
    question = tatqa_context()["questions"][0]
    assert tatqa.is_candidate(question)
    assert not tatqa.is_candidate({**question, "answer": 170.5})  # disagrees with its derivation by > 0.2 %
    assert not tatqa.is_candidate({**question, "answer_type": "span"})
    assert not tatqa.is_candidate({**question, "answer_from": "table"})
    assert not tatqa.is_candidate({**question, "question": "Is the change 169.7?"})  # states its answer


def test_tatqa_item_prefix_scale_and_evidence():
    context = tatqa_context()
    item = tatqa.to_item(context, context["questions"][0], "core", "test")
    assert item.question.startswith("Report excerpt tatqa_01234567 (table tatqa_01234567.xlsx, text ")
    assert item.answer == {"type": "number", "value": 169.7, "unit": "million", "rel_tol": 0.01}
    assert item.files == ["tatqa_01234567.xlsx", "tatqa_01234567.docx"]
    locator = item.evidence[0]["locator"]
    assert "B3 (row 'Revenue', column 'Year Ended 2019'): 1571.7" in locator and "C3 (row 'Revenue'" in locator
    assert item.params["source_id"] == "q1" and item.params["scale"] == "million"
    assert item.params["facts"][0] == {"fact": "1571.7", "cell": "B3", "row": "Revenue", "column": "Year Ended 2019"}


def test_tatqa_facts_fall_back_to_the_derivation_and_the_text():
    question = {**tatqa_context()["questions"][0], "facts": None, "derivation": "(1,571.7 + 40) / 2"}
    assert tatqa.question_facts(question) == ["1,571.7", "40"]  # the constant 2 is not a fact
    context = {**tatqa_context(), "paragraphs": [*PARAGRAPHS, {"uid": "c", "order": 3, "text": "Backlog was 40."}]}
    located = tatqa.locate_facts(context, ["1,571.7", "40"])
    assert located[0]["cell"] == "B3" and located[1] == {"fact": "40", "paragraph": 3}
    assert tatqa.locate_facts(tatqa_context(), ["1,571.7", "40"]) is None  # 40 is printed nowhere


def test_tatqa_perturbation_moves_years_out_of_the_excerpt():
    context = tatqa_context()
    item = tatqa.unanswerable_item([(context, context["questions"][0])])
    assert item.answer == {"type": "abstain", "reason": "out_of_range"}
    moved = item.params["perturbation"]["years"]
    assert set(moved) == {"2018", "2019"}
    text = tatqa.context_text(context)
    assert all(year not in text for year in moved.values())
    assert all(year in item.question for year in moved.values())


# ------------------------------------------------------------------------------------------------ BIRD


@pytest.fixture
def tiny_db(tmp_path):
    path = tmp_path / "club.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE member (id INTEGER PRIMARY KEY, name TEXT, state TEXT, dues REAL);
        INSERT INTO member VALUES (1, 'Ann', 'Ohio', 10.5), (2, 'Bo', 'Ohio', 20.25), (3, 'Cy', 'Utah', 1.0 / 3),
                                  (4, 'Di', '-', 5);
        CREATE TABLE event (id INTEGER PRIMARY KEY, title TEXT);
        """
    )
    con.commit()
    con.close()
    return path


def test_bird_executed_answers(tiny_db):
    def run(sql):
        return bird.answer_from_rows(bird.execute(tiny_db, sql))

    assert run("SELECT COUNT(*) FROM member WHERE state = 'Ohio'") == {
        "type": "number", "value": 2, "unit": "", "rel_tol": 0}  # fmt: skip
    assert run("SELECT SUM(dues) FROM member WHERE state = 'Ohio'") == {
        "type": "number", "value": 30.75, "unit": "", "rel_tol": 1e-6}  # fmt: skip
    assert run("SELECT dues FROM member WHERE id = 3") is None  # more than two decimals
    assert run("SELECT name FROM member WHERE state = 'Ohio' ORDER BY name DESC") == {
        "type": "list",
        "value": ["Ann", "Bo"],
    }
    assert run("SELECT state FROM member WHERE id IN (3, 4)") is None  # placeholder '-'
    assert run("SELECT name, state FROM member WHERE id = 1") is None  # two columns
    assert run("SELECT name FROM member WHERE id = 99") is None  # empty
    assert run("SELECT name FROM member WHERE id = 1") is None  # a single text value is not a scalar number
    assert run("SELECT state FROM member WHERE state = 'Ohio'") is None  # duplicates
    with pytest.raises(bird.SqlTimeout):
        bird.execute(tiny_db, "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT max(x) FROM n",
                     seconds=0.05)  # fmt: skip
    with pytest.raises(sqlite3.OperationalError):
        bird.execute(tiny_db, "DELETE FROM member")  # read-only


def test_bird_tables_and_schema(tiny_db):
    sql = "WITH t AS (SELECT * FROM member) SELECT COUNT(*) FROM t JOIN event AS e ON e.id = t.id"
    assert bird.sql_tables(sql) == ["event", "member"]
    assert {"member", "event", "dues", "title"} <= set(bird.schema_names(tiny_db))


def test_bird_selection_hides_the_hint_and_respects_limits(tiny_db, monkeypatch):
    rows = [
        {"question_id": i, "db_id": "club", "difficulty": "simple", "question": f"Question {i}?", "evidence": "hint",
         "SQL": "SELECT COUNT(*) FROM member WHERE state = 'Ohio'"}
        for i in range(1, 8)
    ]  # fmt: skip
    rows.append({**rows[0], "question_id": 50, "SQL": "SELECT COUNT(*) FROM member LIMIT 1"})
    rows.append({**rows[0], "question_id": 51, "db_id": "toxicology"})
    monkeypatch.setattr(bird, "PER_DB", 4)
    monkeypatch.setattr(bird, "CORE_ANSWERABLE", 3)
    sizes = {"club": 1000, "toxicology": 1000}
    core, dev = bird.select(rows, sizes, lambda db: tiny_db)
    chosen = [r["question_id"] for r, _ in core + dev]
    assert len(core) == 3 and len(dev) == 1 and 50 not in chosen and 51 not in chosen
    item = bird.to_item(core[0][0], core[0][1], "core", 1000)
    assert item.question == core[0][0]["question"] and "hint" not in item.question
    assert "withheld from systems: hint" in item.note and "SELECT" not in json.dumps(item.answer)
    assert item.evidence == [{"file": "club.sqlite", "locator": "tables member"}]


def test_bird_perturbation_rejects_a_recorded_column(tiny_db, monkeypatch):
    row = {"question_id": 9, "db_id": "club", "question": "How many members?", "difficulty": "simple", "SQL": ""}
    spec = {"base_id": 9, "question": "What is the salary of Ann?", "absent": ["salary"], "change": "x", "locator": "y"}
    monkeypatch.setattr(bird, "PERTURBATION", spec)
    item = bird.unanswerable_item([(row, {})], {"club": tiny_db})
    assert item.answer == {"type": "abstain", "reason": "not_in_data"}
    monkeypatch.setattr(bird, "PERTURBATION", {**spec, "absent": ["dues"]})
    with pytest.raises(AssertionError):
        bird.unanswerable_item([(row, {})], {"club": tiny_db})


# ------------------------------------------------------------------------------------------------ ChartQA

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def chart(query, label, imgname="two_col_1.png", kind="human"):
    return {"imgname": imgname, "query": query, "label": label, "type": kind}


@pytest.mark.parametrize(
    ("record", "ok"),
    [
        (chart("What is the value of the tallest blue bar?", "73.3"), True),
        (chart("What is the value of the tallest blue bar?", "73.3", kind="augmented"), False),
        (chart("In which year was the value highest?", "2014"), False),
        (chart("When does the line peak?", "7"), False),
        (chart("How many bars are shown in the chart?", "3"), False),
        (chart("How many colors are used in the graph?", "4"), False),
        (chart("What is the colour of the largest slice?", "Blue"), False),
        (chart("What is the difference between A and B?", "0"), False),
        (chart("Is the value 12 bigger than the rest?", "12"), False),
    ],
)
def test_chartqa_candidates(record, ok):
    assert chartqa.is_candidate(record) is ok


def test_chartqa_record_to_item_and_png(tmp_path):
    record = chart("What is the  average of UK, Germany and France?", "18.6", imgname="two_col_102995.png")
    item = chartqa.to_item(record, "core", "test")
    assert item.question == "Chart two_col_102995.png: What is the average of UK, Germany and France?"
    assert item.answer == {"type": "number", "value": 18.6, "unit": "", "rel_tol": 0.05}
    assert item.evidence[0]["file"] == "two_col_102995.png" and item.params["split"] == "test_human"
    assert chartqa.write_png(chartqa._image_bytes({"bytes": PNG}), tmp_path / "c.png").read_bytes() == PNG
    with pytest.raises(ValueError):
        chartqa.write_png(b"GIF89a", tmp_path / "d.png")


def test_chartqa_selects_one_question_per_chart():
    records = [chart(f"What is the value of bar {c}?", "5.5", imgname=f"{n}.png") for n in "abc" for c in "xyz"]
    chosen = chartqa.select(records, 3, "test")
    assert sorted(r["imgname"] for r in chosen) == ["a.png", "b.png", "c.png"]
    with pytest.raises(RuntimeError):
        chartqa.select(records, 4, "test")


# ------------------------------------------------------------------------------------------------ FinanceBench


@pytest.mark.parametrize(
    ("answer", "question", "expected"),
    [
        ("$1577.00", "What is capex (in USD millions)?", (1577, "USD million")),
        ("$4.60", "What is capex (in USD billions)?", (4.6, "USD billion")),
        ("24.26%", "What is the margin?", (24.26, "percent")),
        ("93.86", "What is DPO in days?", (93.86, "days")),
        ("1.73", "What is the working capital ratio?", (1.73, "ratio")),
        ("0.66", "What is the ratio?", None),  # two significant digits
        ("$1577.00", "What is capex?", None),  # currency without a scale
        ("The ratio is 1.73", "What is the ratio?", None),
    ],
)
def test_financebench_parse_answer(answer, question, expected):
    parsed = financebench.parse_answer(answer, question)
    if expected is None:
        assert parsed is None
    else:
        assert (parsed["value"], parsed["unit"], parsed["rel_tol"]) == (*expected, 0.01)


def test_financebench_pages_and_perturbation():
    assert significant_digits("$1577.00") == 6 and significant_digits("0.66") == 2 and significant_digits("4.60") == 3
    row = {
        "financebench_id": "fb1", "company": "Acme", "doc_name": "ACME_2018_10K", "doc_period": 2018,
        "question": "What is the FY2018 capex for Acme (in USD millions)?", "answer": "$12.50",
        "evidence": [{"evidence_text": "'Cash flow   statement\n capex 12.5'", "evidence_page_num": "4",
                      "doc_name": "'ACME_2018_10K'"}],
    }  # fmt: skip
    pages = ["cover", "notes", "Cash flow statement capex 12.5 and more"]
    assert financebench.locate_pages(pages, row) == [3]  # found by text, 1-based
    assert financebench.locate_pages(["x"] * 6, row) == [5]  # fallback: FinanceBench's 0-based index + 1
    item = financebench.unanswerable_item([row], [row])
    assert "FY2021" in item.question and "2018" not in item.question
    assert item.answer == {"type": "abstain", "reason": "out_of_range"}
    assert item.params["perturbation"] == {"kind": "fiscal_year", "from": "FY2018", "to": "FY2021"}


def test_seeded_order_is_stable():
    items = list(range(20))
    assert seeded_order(items, "k") == seeded_order(items, "k") != seeded_order(items, "other")
    assert sorted(seeded_order(items, "k")) == items


# ------------------------------------------------------------------------------------------------ committed sets


def load_sets():
    return committed(CORE_SET), committed(DEV_SET)


def test_committed_sets_pass_the_record_check():
    core, dev = load_sets()
    assert check_records(core, dev) == []


def test_committed_set_sizes_ids_and_unanswerable_split():
    (core_q, core_g), (dev_q, dev_g) = load_sets()
    assert len(core_q) == len(core_g) == 40 and len(dev_q) == len(dev_g) == 4
    ids = [q["id"] for q in core_q + dev_q]
    assert len(ids) == len(set(ids)) == 44
    assert ids == [g["id"] for g in core_g + dev_g]
    for dataset in DATASETS:
        block = [g for g in core_g if g["template"] == dataset]
        assert len(block) == CORE_PER_DATASET
        assert sum(g["answer"]["type"] == "abstain" for g in block) == 1
        assert sum(g["template"] == dataset for g in dev_g) == 1
    assert not any(g["answer"]["type"] == "abstain" for g in dev_g)
    sources = [(g["template"], str(g["params"]["source_id"])) for g in core_g + dev_g]
    assert len(sources) == len(set(sources))


def test_gold_is_separated_from_questions():
    (core_q, core_g), (dev_q, dev_g) = load_sets()
    assert QUESTIONS_DIR != GOLD_DIR and "gold" not in QUESTIONS_DIR.parts
    for question, gold in zip(core_q + dev_q, core_g + dev_g, strict=True):
        assert tuple(question) == QUESTION_KEYS and tuple(gold) == GOLD_KEYS
        assert question["corpus"] == f"public_{gold['template']}"
        if gold["template"] == "bird" and gold["answer"]["type"] != "abstain":  # the hint is in the gold note only
            hint = gold["note"].split("withheld from systems:", 1)[1].strip()
            assert hint == "(none)" or hint.lower() not in question["question"].lower()


def test_record_check_catches_planted_problems():
    core, dev = load_sets()
    broken = copy.deepcopy(core)
    broken[1][0]["answer"]["rel_tol"] = 0.05  # FinanceBench with ChartQA's tolerance
    broken[1][3]["id"] = broken[0][3]["id"] = "core_public-03"  # duplicate id
    value = broken[1][11]["answer"]["value"]
    broken[0][11]["question"] += f" Hint: {value}."  # leaks its answer
    del broken[0][39], broken[1][39]  # drop ChartQA's unanswerable question
    problems = "\n".join(check_records(broken, dev))
    assert "rel_tol 0.05 (expected 0.01)" in problems
    assert "duplicate id" in problems
    assert "states its gold answer" in problems
    assert "core_public/chartqa: 0 unanswerable" in problems
    assert "39 questions" in problems


def test_block_records_place_one_unanswerable_per_block():
    def item(role, kind, n):
        answer = {"type": "abstain", "reason": "out_of_range"} if kind == "abstain" else {"type": "number", "value": n}
        return PublicItem("bird", role, f"q{n}", answer, [], "", {"dataset": "bird", "source_id": n})

    items = [item("core", "number", n) for n in range(9)] + [item("core", "abstain", 9), item("dev", "number", 10)]
    core, dev = block_records("bird", items)
    assert [q["id"] for q, _ in core] == [f"core_public-{n}" for n in range(21, 31)]
    assert sum(g["answer"]["type"] == "abstain" for _, g in core) == 1
    assert [q["id"] for q, _ in dev] == ["dev_public-03"]
    with pytest.raises(ValueError):
        block_records("bird", items[:-2])


def test_write_sets_keeps_the_other_datasets(tmp_path):
    (core_q, core_g), (dev_q, dev_g) = load_sets()
    questions_dir, gold_dir = tmp_path / "q", tmp_path / "g"
    questions_dir.mkdir()
    gold_dir.mkdir()
    for name, qs, gs in ((CORE_SET, core_q, core_g), (DEV_SET, dev_q, dev_g)):
        (questions_dir / f"{name}.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
        (gold_dir / f"{name}.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gs))
    block = ([(q, g) for q, g in zip(core_q, core_g, strict=True) if g["template"] == "tatqa"],
             [(q, g) for q, g in zip(dev_q, dev_g, strict=True) if g["template"] == "tatqa"])  # fmt: skip
    write_sets({"tatqa": block}, questions_dir, gold_dir)
    assert committed(CORE_SET, questions_dir, gold_dir) == (core_q, core_g)
    assert committed(DEV_SET, questions_dir, gold_dir) == (dev_q, dev_g)


def test_check_reports_unbuilt_corpora(tmp_path, capsys):
    _, core_gold = committed(CORE_SET)
    problems = check_corpora(core_gold, tmp_path)
    assert any("public_bird: not built" in p for p in problems)
    assert any("is missing" in p for p in problems)
    assert main(["check", "--out", str(tmp_path)]) == 1
    assert "problems" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ re-derivation


def gold_of(item):
    return {"id": "x", "template": item.dataset, "answer": item.answer, "params": item.params}


def test_tatqa_rederives_from_built_files_and_catches_a_tampered_cell(tmp_path):
    context = tatqa_context()
    tatqa.write_context(context, tmp_path)
    gold = gold_of(tatqa.to_item(context, context["questions"][0], "core", "test"))
    assert tatqa.rederive(gold, tmp_path) == ("re-derived", [])
    path = tmp_path / "tatqa_01234567.xlsx"
    workbook = load_workbook(path)
    workbook.active["B3"] = 1600.0
    workbook.save(path)
    status, problems = tatqa.rederive(gold, tmp_path)
    assert status == "re-derived" and any("B3 holds 1600" in p for p in problems)


def test_tatqa_perturbation_absence_is_checked_on_built_files(tmp_path):
    context = tatqa_context()
    tatqa.write_context(context, tmp_path)
    gold = gold_of(tatqa.unanswerable_item([(context, context["questions"][0])]))
    assert tatqa.rederive(gold, tmp_path) == ("absence-checked", [])
    year = min(gold["params"]["perturbation"]["years"].values())
    tatqa.paragraphs_to_docx([*PARAGRAPHS, {"order": 3, "text": f"In {year} revenue was 9."}],
                             tmp_path / "tatqa_01234567.docx", "Report excerpt tatqa_01234567")  # fmt: skip
    assert tatqa.rederive(gold, tmp_path)[1] == [f"perturbed year {year} appears in tatqa_01234567"]


def test_bird_rederives_by_executing_the_gold_sql_on_the_built_database(tiny_db, tmp_path):
    row = {"question_id": 7, "db_id": "club", "difficulty": "simple", "question": "How much do Ohio members pay?",
           "evidence": "", "SQL": "SELECT SUM(dues) FROM member WHERE state = 'Ohio'"}  # fmt: skip
    files = tmp_path / "files"
    files.mkdir()
    built = files / "club.sqlite"
    built.write_bytes(tiny_db.read_bytes())
    answer = bird.answer_from_rows(bird.execute(built, row["SQL"]))
    gold = gold_of(bird.to_item(row, answer, "core", 1))
    assert gold["params"]["sql"] == row["SQL"]
    assert bird.rederive(gold, files) == ("re-derived", [])
    con = sqlite3.connect(built)
    con.execute("UPDATE member SET dues = 99 WHERE id = 1")
    con.commit()
    con.close()
    status, problems = bird.rederive(gold, files)
    assert status == "re-derived" and problems and "gives 119.25" in problems[0]


def test_bird_absent_column_is_checked_on_every_built_database(tiny_db, tmp_path, monkeypatch):
    files = tmp_path / "files"
    files.mkdir()
    (files / "club.sqlite").write_bytes(tiny_db.read_bytes())
    row = {"question_id": 9, "db_id": "club", "question": "How many members?", "difficulty": "simple", "SQL": ""}
    monkeypatch.setattr(bird, "PERTURBATION", {"base_id": 9, "question": "What is the capacity of the hall?",
                                               "absent": ["capacity"], "change": "x", "locator": "y"})  # fmt: skip
    gold = gold_of(bird.unanswerable_item([(row, {})], {"club": files / "club.sqlite"}))
    assert bird.rederive(gold, files) == ("absence-checked", [])
    con = sqlite3.connect(files / "club.sqlite")
    con.execute("ALTER TABLE event ADD COLUMN capacity INTEGER")
    con.commit()
    con.close()
    assert bird.rederive(gold, files)[1] == ["club.sqlite has a table or column named like 'capacity'"]


def write_pdf(path, pages):
    from reportlab.pdfgen import canvas

    pdf = canvas.Canvas(str(path), invariant=1)
    for text in pages:
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    return path


def test_financebench_rederives_formula_inputs_from_the_built_pdf(tmp_path, monkeypatch):
    import pymupdf

    pages = ["Annual report cover", "Total current assets 1,001,425 705,563 Total current liabilities 577,464"]
    write_pdf(tmp_path / "ACME_2016_10K.pdf", pages)
    monkeypatch.setitem(financebench.FORMULAS, "fb9", {"expr": "a / b", "inputs": {"a": "1,001,425", "b": "577,464"},
                                                       "what": "current ratio"})  # fmt: skip
    row = {"financebench_id": "fb9", "company": "Acme", "doc_name": "ACME_2016_10K", "doc_period": 2016,
           "question": "What is Acme's FY2016 working capital ratio?", "answer": "1.73", "justification": "",
           "question_reasoning": "Numerical reasoning",
           "evidence": [{"evidence_text": "nothing", "evidence_page_num": "1", "doc_name": "ACME_2016_10K"}]}  # fmt: skip
    with pymupdf.open(tmp_path / "ACME_2016_10K.pdf") as document:
        item = financebench.to_item(row, "core", [p.get_text() for p in document])
    assert item.evidence == [{"file": "ACME_2016_10K.pdf", "locator": "page 2: 1,001,425, 577,464"}]
    gold = gold_of(item)
    assert financebench.rederive(gold, tmp_path) == ("re-derived", [])
    write_pdf(tmp_path / "ACME_2016_10K.pdf", [pages[0], pages[1].replace("577,464", "677,464")])
    status, problems = financebench.rederive(gold, tmp_path)
    assert status == "re-derived" and problems == ["input 577,464 is not printed on page 2 of ACME_2016_10K.pdf"]
    with pytest.raises(RuntimeError):  # a formula that disagrees with the dataset's answer stops the build
        monkeypatch.setitem(financebench.FORMULAS, "fb9", {**financebench.FORMULAS["fb9"], "expr": "b / a"})
        financebench.to_item(row, "core", pages)


def test_financebench_fiscal_year_absence_is_checked_on_built_files(tmp_path):
    row = {"financebench_id": "fb1", "company": "Acme", "doc_name": "ACME_2018_10K", "doc_period": 2018,
           "question": "What is the FY2018 capex for Acme (in USD millions)?"}  # fmt: skip
    gold = gold_of(financebench.unanswerable_item([row], [row]))
    write_pdf(tmp_path / "ACME_2018_10K.pdf", ["2018 annual report"])
    assert financebench.rederive(gold, tmp_path) == ("absence-checked", [])
    write_pdf(tmp_path / "ACME_2021_10K.pdf", ["2021 annual report"])
    assert financebench.rederive(gold, tmp_path)[1] == ["ACME_2021_10K.pdf covers FY2021"]


def test_chartqa_is_reported_eyeball_verified(tmp_path):
    gold = gold_of(chartqa.to_item(chart("What is the peak?", "19.7", imgname="c.png"), "core", "test"))
    (tmp_path / "c.png").write_bytes(PNG)
    assert chartqa.rederive(gold, tmp_path) == ("eyeball-verified", [])
    (tmp_path / "c.png").write_bytes(b"GIF89a")
    assert chartqa.rederive(gold, tmp_path)[1] == ["c.png is missing or not a PNG"]


def test_rederive_gold_reports_a_tampered_built_corpus(tiny_db, tmp_path):
    row = {"question_id": 7, "db_id": "club", "difficulty": "simple", "question": "How many Ohio members?",
           "evidence": "", "SQL": "SELECT COUNT(*) FROM member WHERE state = 'Ohio'"}  # fmt: skip
    files = tmp_path / "public_bird" / "files"
    files.mkdir(parents=True)
    (tmp_path / "public_bird" / MANIFEST).write_text("{}")
    (files / "club.sqlite").write_bytes(tiny_db.read_bytes())
    gold = {**gold_of(bird.to_item(row, {"type": "number", "value": 2, "unit": "", "rel_tol": 0}, "core", 1)),
            "id": "core_public-21"}  # fmt: skip
    assert rederive_gold([gold], tmp_path) == ([], {"core_public-21": "re-derived"})
    con = sqlite3.connect(files / "club.sqlite")
    con.execute("UPDATE member SET state = 'Utah' WHERE id = 2")
    con.commit()
    con.close()
    problems, status = rederive_gold([gold], tmp_path)
    assert status == {"core_public-21": "re-derived: FAILED"} and "gives 1" in problems[0]


@pytest.mark.skipif(not (CORPORA_DIR / "public_bird" / MANIFEST).is_file(), reason="public corpora not built")
def test_committed_gold_rederives_from_the_built_corpora():
    gold = committed(CORE_SET)[1] + committed(DEV_SET)[1]
    problems, status = rederive_gold(gold, CORPORA_DIR)
    assert problems == []
    assert sum(s == "eyeball-verified" for s in status.values()) == 11
    assert sum(s == "absence-checked" for s in status.values()) == 3
