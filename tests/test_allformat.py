import json
from collections import Counter

import pytest

from eval.allformat import DEV_FORMATS, FORMATS, corpus_name, extraction_accuracy
from eval.allformat.__main__ import main
from eval.allformat.accuracy import corpus_extraction_accuracy, normalize_value
from eval.allformat.build import (
    GOLD_DIR,
    QUESTIONS_DIR,
    SETS,
    build_format,
    build_set,
    determinism,
    file_hashes,
    verify_set,
)
from eval.allformat.questions import QUESTIONS_PER_FORMAT, RECOMPUTE, agrees, questions_for, records, to_jsonl
from eval.allformat.reference_parsers import (
    REFERENCE_PARSERS,
    MalformedFileError,
    html_tables,
    parse_corpus,
    typed_table,
)
from eval.corpus_gen.questions import leaks_answer
from omnirag.ingest.contract import ParsedSource, ParsedTable, ParsedText, validate
from omnirag.store.schema import ColumnSpec

QUESTION_KEYS = {"id", "set", "corpus", "question"}
GOLD_KEYS = {"id", "template", "difficulty", "answer", "evidence", "recompute", "note", "params", "format", "requires"}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Every corpus built once into a temporary directory: (corpora dir, {fmt: facts}, {set: (questions, gold)})."""
    out = tmp_path_factory.mktemp("corpora")
    facts, recs = {}, {}
    for set_name, fmts in SETS.items():
        qs, gs = [], []
        for fmt in fmts:
            _, facts[fmt] = build_format(fmt, out)
            q, g = records(fmt, questions_for(fmt, facts[fmt]))
            qs += q
            gs += g
        recs[set_name] = (qs, gs)
    return out, facts, recs


@pytest.fixture(scope="module")
def parsed(built):
    out, _, _ = built
    return {fmt: parse_corpus(fmt, out / corpus_name(fmt) / "files") for fmt in FORMATS + DEV_FORMATS}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ------------------------------------------------------------------------------------------------------ set sizes
def test_set_sizes_and_record_shapes(built):
    _, _, recs = built
    questions, gold = recs["allformat"]
    assert len(questions) == 40
    assert Counter(g["format"] for g in gold) == dict.fromkeys(FORMATS, 5)
    dev_q, dev_g = recs["dev_formats"]
    assert len(dev_q) == 8
    assert Counter(g["format"] for g in dev_g) == dict.fromkeys(DEV_FORMATS, 2)
    for qs, gs, set_name in ((questions, gold, "allformat"), (dev_q, dev_g, "dev_formats")):
        assert [q["id"] for q in qs] == [g["id"] for g in gs]
        assert len({q["id"] for q in qs}) == len(qs)
        for q, g in zip(qs, gs, strict=True):
            assert set(q) == QUESTION_KEYS and set(g) == GOLD_KEYS
            assert q["set"] == set_name and q["corpus"] == corpus_name(g["format"])
            assert g["recompute"] == "reference_parser" and g["difficulty"] in ("easy", "hard")
            assert g["template"] in RECOMPUTE and g["evidence"] and g["requires"]
            assert g["answer"]["type"] in ("number", "text")  # every question is answerable
            if g["answer"]["type"] == "number":
                assert g["answer"]["rel_tol"] >= 0 and "decimals" in g["params"]
            assert not leaks_answer(q["question"], g["answer"]), q["id"]
    assert QUESTIONS_PER_FORMAT == {**dict.fromkeys(FORMATS, 5), **dict.fromkeys(DEV_FORMATS, 2)}


def test_evidence_files_exist_and_corpora_have_two_to_six_files(built):
    out, _, recs = built
    for fmt in FORMATS + DEV_FORMATS:
        files = sorted(p.name for p in (out / corpus_name(fmt) / "files").iterdir())
        assert 2 <= len(files) <= 6, (fmt, files)
    for _, gold in recs.values():
        for g in gold:
            for e in g["evidence"]:
                assert (out / corpus_name(g["format"]) / "files" / e["file"]).is_file(), (g["id"], e["file"])


def test_committed_jsonl_matches_the_generator(built):
    _, _, recs = built
    for set_name, (qs, gs) in recs.items():
        assert (QUESTIONS_DIR / f"{set_name}.jsonl").read_text(encoding="utf-8") == to_jsonl(qs)
        assert (GOLD_DIR / f"{set_name}.jsonl").read_text(encoding="utf-8") == to_jsonl(gs)


# ---------------------------------------------------------------------------------- reference parsers vs facts
def test_verify_recomputes_every_gold_answer(built):
    out, _, recs = built
    for set_name, (_, gold) in recs.items():
        report = verify_set(set_name, out, gold)
        assert report.checked == len(gold)
        assert report.mismatches == [] and report.parse_problems == []


def test_verify_reports_a_wrong_gold_answer(built):
    out, _, recs = built
    gold = json.loads(json.dumps(recs["dev_formats"][1]))
    gold[0]["answer"]["value"] += 1
    report = verify_set("dev_formats", out, gold)
    assert len(report.mismatches) == 1 and gold[0]["id"] in report.mismatches[0]


def test_reference_outputs_are_valid_contract_json(parsed):
    for fmt, (by_file, _) in parsed.items():
        assert by_file, fmt
        for rel, src in by_file.items():
            assert validate(src) == [], (fmt, rel)
            assert ParsedSource.from_json(json.loads(json.dumps(src.to_json()))).to_json() == src.to_json()


def _rows(src, sub):
    return [dict(zip([c.name for c in t.columns], r, strict=True)) for t in src.tables if t.sub == sub for r in t.rows]


def test_reference_parsers_agree_with_generator_facts(built, parsed):
    _, facts, _ = built
    gpx, _ = parsed["gpx"]
    assert sum(len(_rows(s, "trackpoints")) for s in gpx.values()) == sum(len(t.points) for t in facts["gpx"].tracks)
    first = facts["gpx"].tracks[0]
    p0 = _rows(gpx[first.file], "trackpoints")[0]
    assert (p0["lat"], p0["lon"], p0["ele"], p0["hr"]) == (first.points[0].lat, first.points[0].lon,
                                                           first.points[0].ele, first.points[0].hr)  # fmt: skip
    slack, _ = parsed["slack"]
    exported = [m for m in facts["slack"].messages if m.day <= "2026-06-30"]  # late-June threads go on in July
    assert sum(len(_rows(s, "messages")) for s in slack.values()) == len(exported)
    assert sum(len(_rows(s, "reactions")) for s in slack.values()) == sum(
        len(us) for m in exported for _, us in m.reactions
    )
    health, _ = parsed["health"]
    for person in facts["health"].people.values():
        assert len(_rows(health[person.file], "records")) == len(person.records)
        assert len(_rows(health[person.file], "workouts")) == len(person.workouts)
        assert len(_rows(health[person.file], "activity_summaries")) == len(person.summaries)
    pq, _ = parsed["parquet"]
    for file in facts["parquet"].files:
        (table,) = pq[file].tables
        trips = [t for t in facts["parquet"].trips if t.file == file]
        assert len(table.rows) == len(trips)
        assert table.rows[0][4] == trips[0].distance and table.rows[0][13] == trips[0].tip
    pptx, _ = parsed["pptx"]
    for deck in facts["pptx"].decks:
        assert len(pptx[deck.file].tables) == sum(s.table is not None for s in deck.slides)
        notes = [t for t in pptx[deck.file].texts if (t.section or "").endswith("(speaker notes)")]
        assert len(notes) == sum(s.notes is not None for s in deck.slides)
    epub, _ = parsed["epub"]
    for book in (facts["epub"].novel, facts["epub"].guide):
        assert [t.page for t in epub[book.file].texts] == [c.number for c in book.chapters]
    nb, _ = parsed["ipynb"]
    (churn,) = nb["churn_by_segment.ipynb"].tables
    assert [r[1] for r in churn.rows] == [r["segment"] for r in facts["ipynb"].churn]
    eml, _ = parsed["eml"]
    per_file = Counter(m.file for m in facts["eml"].messages)
    assert {f: len(_rows(s, "messages")) for f, s in eml.items()} == per_file
    ics, _ = parsed["ics"]
    assert len(_rows(ics["team_calendar.ics"], "events")) == len(facts["ics"].events)
    vcf, _ = parsed["vcf"]
    assert sum(len(_rows(s, "contacts")) for s in vcf.values()) == len(facts["vcf"].contacts)
    srt, _ = parsed["srt"]
    assert sum(len(_rows(s, "cues")) for s in srt.values()) == len(facts["srt"].cues)
    bib, _ = parsed["bib"]
    assert sum(len(_rows(s, "entries")) for s in bib.values()) == len(facts["bib"].entries)


def test_malformed_dev_files_raise_and_only_those(built, parsed):
    out, facts, _ = built
    for fmt in DEV_FORMATS:
        _, errors = parsed[fmt]
        assert sorted(errors) == sorted(facts[fmt].malformed)
        for rel in facts[fmt].malformed:
            with pytest.raises(MalformedFileError):
                REFERENCE_PARSERS[fmt](out / corpus_name(fmt) / "files" / rel)


def test_html_tables_and_typed_table():
    found, text = html_tables(
        "<div><table><caption>Rates</caption><thead><tr><th></th><th>name</th><th>n</th></tr></thead>"
        "<tbody><tr><th>0</th><td>A</td><td>1,234</td></tr><tr><th>1</th><td>B</td><td>+4.5%</td></tr></tbody>"
        "</table><p>after</p></div>"
    )
    assert found == [("Rates", ["", "name", "n"], [["0", "A", "1,234"], ["1", "B", "+4.5%"]])]
    assert "after" in text
    t = typed_table("t", "o", *found[0][1:])
    assert [(c.name, c.type) for c in t.columns] == [("index", "INTEGER"), ("name", "TEXT"), ("n", "REAL")]
    assert t.rows == [[0, "A", 1234.0], [1, "B", 4.5]]


def test_agrees_uses_the_gold_precision():
    gold = {"type": "number", "value": 12.35}
    assert agrees(gold, 12.3549, {"decimals": 2}) and not agrees(gold, 12.356, {"decimals": 2})
    assert agrees({"type": "text", "value": "Cirrus"}, "Cirrus", {})
    assert not agrees({"type": "text", "value": "Cirrus"}, "Atlas", {})


# ---------------------------------------------------------------------------------------------------- determinism
def test_builds_are_byte_identical():
    assert determinism("dev_formats") == []
    assert determinism("allformat") == []


def test_zip_containers_have_fixed_entry_times(built):
    import zipfile

    out, _, _ = built
    for fmt in ("pptx", "epub", "slack"):
        for p in (out / corpus_name(fmt) / "files").iterdir():
            with zipfile.ZipFile(p) as z:
                assert {i.date_time for i in z.infolist()} == {(2026, 1, 1, 0, 0, 0)}
                if fmt == "epub":
                    first = z.infolist()[0]
                    assert first.filename == "mimetype" and first.compress_type == zipfile.ZIP_STORED


def test_cli_verify_and_non_default_build(built, tmp_path, capsys):
    out, _, _ = built
    assert main(["verify", "--set", "dev_formats", "--out", str(out)]) == 0
    assert "0 mismatches" in capsys.readouterr().out
    before = (GOLD_DIR / "dev_formats.jsonl").stat().st_mtime_ns
    assert build_set("dev_formats", tmp_path) is False  # non-default directory: JSONL files left alone
    assert (GOLD_DIR / "dev_formats.jsonl").stat().st_mtime_ns == before
    assert file_hashes(tmp_path / "devformat_ics" / "files") == file_hashes(out / "devformat_ics" / "files")


# ---------------------------------------------------------------------------------------------- extraction accuracy
def _table(rows, cols=("name", "when", "amount"), sub="t"):
    types = {"name": "TEXT", "when": "TEXT", "amount": "REAL"}
    return ParsedTable(sub, "o", [ColumnSpec(c, types.get(c, "TEXT")) for c in cols], [list(r) for r in rows])


ROWS = [
    ("Harbor Point", "2026-03-02 09:30:00 +0100", 1234.5),
    ("Mill Creek", "2026-03-02 10:00:00 +0100", 80.0),
    ("Ropewalk", "2026-03-03 11:15:00 +0100", 12.25),
    ("Saltmarket", "2026-03-04 08:05:00 +0100", 7.0),
]
REFERENCE = ParsedSource("x", "T", [_table(ROWS)], [ParsedText("The quick brown fox jumps over 13 lazy dogs.")])


def test_identical_sources_score_one(parsed):
    for fmt in ("parquet", "pptx", "eml", "ics"):
        for src in parsed[fmt][0].values():
            acc = extraction_accuracy(src, src)
            for key in ("cell_recall", "cell_precision", "cell_f1", "row_recall", "row_match", "score"):
                assert acc[key] in (1.0, None), (fmt, key)
            assert acc["score"] == 1.0
    acc = extraction_accuracy(REFERENCE, REFERENCE)
    assert acc["cell_f1"] == acc["row_recall"] == acc["text_token_recall"] == acc["score"] == 1.0


def test_dropped_rows_lower_recall_not_precision():
    cand = ParsedSource("x", "T", [_table(ROWS[:2])], list(REFERENCE.texts))
    acc = extraction_accuracy(REFERENCE, cand)
    assert acc["cell_recall"] == 0.5 and acc["cell_precision"] == 1.0
    assert acc["row_recall"] == 0.5 and acc["score"] < 1.0


def test_extra_rows_lower_precision_not_recall():
    junk = [("Invented", "2026-01-01 00:00:00 +0100", 1.0)] * 4
    acc = extraction_accuracy(REFERENCE, ParsedSource("x", "T", [_table(ROWS + junk)], list(REFERENCE.texts)))
    assert acc["cell_recall"] == 1.0 and acc["cell_precision"] == 0.5 and acc["row_recall"] == 1.0


def test_representation_changes_still_match():
    """Numbers as text, UTC-converted or compact times, other column order and split tables: still a full match."""
    utc = [("harbor point", "2026-03-02T08:30:00Z", "1,234.50"), ("MILL CREEK", "2026-03-02T09:00:00Z", "80")]
    wall = [("20260303T111500", "Ropewalk", 12.25), ("2026-03-04T08:05:00", "Saltmarket", "7.00")]
    cand = ParsedSource("x", None, [_table(utc), _table(wall, cols=("when", "name", "amount"), sub="u")],
                        [ParsedText("the QUICK brown fox jumps over 13 lazy dogs")])  # fmt: skip
    acc = extraction_accuracy(REFERENCE, cand)
    assert acc["cell_recall"] == acc["cell_precision"] == acc["row_recall"] == 1.0
    assert acc["text_token_recall"] == 1.0


def test_text_moved_into_a_table_keeps_text_recall_but_dropped_text_lowers_it():
    moved = ParsedSource("x", None, [_table(ROWS), _table([("The quick brown fox jumps over 13 lazy dogs.",)],
                                                          cols=("note",), sub="notes")])  # fmt: skip
    assert extraction_accuracy(REFERENCE, moved)["text_token_recall"] == 1.0
    half = ParsedSource("x", None, [_table(ROWS)], [ParsedText("The quick brown fox")])
    acc = extraction_accuracy(REFERENCE, half)
    assert 0 < acc["text_token_recall"] < 1.0


def test_empty_candidate_and_corpus_average():
    acc = extraction_accuracy(REFERENCE, ParsedSource("x"))
    assert acc["cell_recall"] == 0.0 and acc["row_recall"] == 0.0 and acc["text_token_recall"] == 0.0
    assert acc["score"] == 0.0
    both = corpus_extraction_accuracy({"a": REFERENCE, "b": REFERENCE}, {"a": REFERENCE, "b": None})
    assert both["parsed_files"] == 1 and both["mean_score"] == 0.5


def test_normalize_value():
    assert normalize_value("1,234.50") == normalize_value(1234.5) == "n:1234.5"
    assert normalize_value("2026-03-02 09:30:00 +0100") == normalize_value("20260302T093000")
    assert normalize_value("Mon, 02 Mar 2026 09:30:00 +0100") == normalize_value("2026-03-02T09:30:00+01:00")
    assert normalize_value("  Harbor   Point ") == normalize_value("harbor point")
    assert normalize_value(None) is None and normalize_value("") is None
