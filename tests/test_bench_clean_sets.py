"""Offline tests of the 2026-12-03 clean OOLONG / DataBench slices: the multi-line record parser, the selection
rules, and the committed dev / held-out sets (disjoint from each other and from the original sets)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.bench import databench, databench_clean, oolong, oolong_clean
from eval.bench.common import check_set

ROOT = Path(__file__).resolve().parent.parent

MULTI = """The following lines contain 3 movie reviews, one per line.

Date: Oct 29, 2022 || User: 1 || Instance: One line || Label: positive
Date: Oct 30, 2022 || User: 2 || Instance: Two
lines, "quoted" || Label: negative
Date: Oct 31, 2022 || User: 3 || Instance: Three || Label: positive
Recall: the preceding lines contain 3 movie reviews."""


def _read(kind: str, name: str) -> list[dict]:
    d = "eval/data/questions" if kind == "q" else "eval/gold"
    return [json.loads(x) for x in (ROOT / d / f"{name}.jsonl").read_text().splitlines() if x.strip()]


def test_multiline_parser_keeps_inner_line_breaks_and_checks_the_count() -> None:
    records, description = oolong_clean.parse_context(MULTI)
    assert [r["User"] for r in records] == ["1", "2", "3"]
    assert records[1]["Instance"] == 'Two\nlines, "quoted"' and records[1]["Label"] == "negative"
    assert description.startswith("The following lines contain 3") and description.endswith("3 movie reviews.")
    with pytest.raises(ValueError, match="states 4"):
        oolong_clean.parse_context(MULTI.replace("contain 3 movie reviews, one", "contain 4 movie reviews, one"))
    with pytest.raises(ValueError, match="without a label"):
        oolong_clean.parse_context(MULTI.replace(" || Label: positive\nRecall", "\nRecall"))


def test_multiline_parser_matches_the_one_line_parser_on_one_line_records() -> None:
    one = MULTI.replace("Two\nlines", "Two lines")
    assert oolong_clean.parse_context(one) == oolong.parse_context(one)


def _index() -> list[dict]:
    rows = []
    for k, ds in enumerate(["a", "b", "c", "d", "e", "f", "g", "h"]):
        for length in oolong.LENGTHS:
            rows += [{"shard": 0, "group": 0, "context_len": length, "dataset": ds, "window": 100 * k + w, "rows": 25}
                     for w in (2, 1)]  # fmt: skip
    return rows


def test_oolong_clean_selection_avoids_the_used_sources_and_splits_by_source() -> None:
    index = _index()
    sel = oolong_clean.select(index)
    used = set(oolong_clean.used_sources(index))
    dev = {s for _, s, _ in sel[oolong_clean.DEV]}
    held = {s for _, s, _ in sel[oolong_clean.HELDOUT]}
    assert len(dev) == len(held) == 3 and not dev & held and not (dev | held) & used
    for windows in sel.values():
        assert [length for length, _, _ in windows] == list(oolong.LENGTHS)
        assert all(w % 100 == 1 for _, _, w in windows)  # the lowest window id
    assert oolong_clean.select(index) == sel  # seeded, stable


def test_databench_clean_bands_and_selection() -> None:
    assert databench_clean.band({"o200k": 150_000, "chars": 300_000}) == "fits_all"
    assert databench_clean.band({"o200k": 150_000, "chars": 450_000}) is None  # over GPT-5 mini's chars/4 gate
    assert databench_clean.band({"o200k": 400_000, "chars": 900_000}) == "fits_1m"
    assert databench_clean.band({"o200k": 785_000, "chars": 1_150_000}) is None  # above the largest table that ran
    assert databench_clean.band({"o200k": 250_000, "chars": 500_000}) is None  # between the bands
    survey = databench_clean.load_survey()
    sel = databench_clean.select(survey, {"033_Employee": "018_Staff"})
    tables = [t for ts in sel.values() for t, _ in ts]
    assert len(tables) == len(set(tables)) and not set(tables) & set(databench.TABLES)
    assert "033_Employee" not in tables
    assert all(survey[t]["rows"] >= databench_clean.MIN_ROWS for t in tables)
    for set_name, take in databench_clean.TAKE.items():
        bands = [b for _, b in sel[set_name]]
        assert {b: bands.count(b) for b in take} == take


@pytest.mark.parametrize(("dev", "held", "orig", "bench", "sizes"), [
    ("bench_oolong_dev", "bench_oolong_heldout", "bench_oolong", "oolong", (75, 75)),
    ("bench_databench_dev", "bench_databench_heldout", "bench_databench", "databench", (72, 91)),
])  # fmt: skip
def test_committed_clean_sets(dev: str, held: str, orig: str, bench: str, sizes: tuple[int, int]) -> None:
    for name, n in zip((dev, held), sizes, strict=True):
        assert check_set(name, bench, corpora_dir=None) == []
        assert len(_read("q", name)) == n
    corpora = {name: {q["corpus"] for q in _read("q", name)} for name in (dev, held, orig)}
    assert not corpora[dev] & corpora[held] and not (corpora[dev] | corpora[held]) & corpora[orig]
    src = {name: {g["params"]["source_id"] for g in _read("g", name)} for name in (dev, held, orig)}
    assert not src[dev] & src[held] and not (src[dev] | src[held]) & src[orig]
