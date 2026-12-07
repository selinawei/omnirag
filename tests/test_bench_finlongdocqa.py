"""Offline tests of the FinLongDocQA builder (eval/bench/finlongdocqa.py): report rules, question rules, seeded
selection, gold records and scoring, and the committed sets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from eval.bench import finlongdocqa as fl
from eval.bench.common import check_set
from eval.score import score_answer

ROOT = Path(__file__).resolve().parent.parent
PROSE = "The company and its segments report the results of operations for the year in this section. "


def _report(pages: int, prose: str = PROSE) -> str:
    return "".join(f"\n\n---\n\n# Page {p}\n\n{prose}\n| a | b |\n|---|---|\n| 1 | 2 |\n" for p in range(1, pages + 1))


def _q(qid: int, company: str, year: str = "2023", kind: str = "mixed", pages=(2, 3), answer=1.5, text=None) -> dict:
    return {"id": str(qid), "company": company, "year": year, "question": text or f"What is ratio {qid}?",
            "type": kind, "thoughts": "t", "page_numbers": list(pages), "python_code": "round(1.5,2)", "answer": answer}


def test_report_rules() -> None:
    s = fl.report_stats(_report(60))
    assert s["pages"] == 60 and s["max_page"] == 60 and s["tables"] == 60 and fl.report_ok(s)
    assert not fl.report_ok(fl.report_stats(_report(20)))  # too short
    garbled = fl.report_stats(_report(60, prose="qVX 9A; vp= WqU Xs " * 5))
    assert garbled["function_word_share"] < fl.MIN_FUNCTION_WORD_SHARE and not fl.report_ok(garbled)


def test_question_rules() -> None:
    s = fl.report_stats(_report(60))
    assert fl.question_ok(_q(1, "A"), s)
    assert not fl.question_ok(_q(1, "A", kind="text"), s)
    assert not fl.question_ok(_q(1, "A", pages=(2, 61)), s)  # an evidence page the report does not have
    assert not fl.question_ok(_q(1, "A", answer=float("nan")), s)
    dup = [_q(1, "A", text="Same?"), _q(2, "A", text="same? "), _q(3, "A")]
    assert [q["id"] for q in fl.eligible_questions(dup, s)] == ["1", "3"]


def test_selection_is_seeded_one_report_per_company_and_skips_bad_reports(monkeypatch) -> None:
    monkeypatch.setattr(fl, "N_TEST_REPORTS", 3)
    monkeypatch.setattr(fl, "N_DEV_REPORTS", 1)
    questions = []
    for c in "ABCDEFG":
        for y in ("2022", "2023"):
            questions += [_q(1000 * ord(c) + 10 * int(y[-1]) + k, c, y) for k in range(5)]
    reports = {(c, y): _report(60) for c in "ABCDEFG" for y in ("2022", "2023")}
    reports[("B", "2022")] = reports[("B", "2023")] = _report(10)  # B has no eligible report
    sel = fl.select(questions, lambda c, y: reports.get((c, y)))
    assert fl.select(questions, lambda c, y: reports.get((c, y))) == sel
    companies = [c for s in sel.values() for c, _, _, _ in s]
    assert len(sel[fl.TEST]) == 3 and len(sel[fl.DEV]) == 1 and len(set(companies)) == 4 and "B" not in companies
    assert all(len(qs) == fl.PER_REPORT for s in sel.values() for _, _, qs, _ in s)


def test_gold_and_question() -> None:
    g = fl.gold_answer(_q(1, "A", text="What percentage of revenue was R&D?", answer=7.04))
    assert g == {"type": "number", "value": 7.04, "unit": "%", "rel_tol": 1e-3, "abs_tol": 1e-4}
    assert fl.gold_answer(_q(1, "A", answer=3.0))["value"] == 3 and fl.gold_answer(_q(1, "A"))["unit"] == ""
    assert fl.question_text(_q(1, "A", text="What  is X?")) == f"What is X? {fl.ROUNDING}"


@pytest.mark.parametrize(("answer", "ok"), [("7.04%", True), ("Answer: 0.0704", True), ("7.0%", False),
                                            ("about 7.05 percent", False)])  # fmt: skip
def test_tolerance_scoring(answer: str, ok: bool) -> None:
    settings = yaml.safe_load((ROOT / "eval/scoring.yaml").read_text())
    gold = {"id": "x", "answer": fl.gold_answer(_q(1, "A", text="What percentage of revenue was R&D?", answer=7.04))}
    assert score_answer({"question": "What percentage of revenue was R&D?", "answer": answer}, gold,
                        settings)["correct"] is ok  # fmt: skip


def test_committed_sets() -> None:
    def read(kind: str, name: str) -> list[dict]:
        d = "eval/data/questions" if kind == "q" else "eval/gold"
        return [json.loads(x) for x in (ROOT / d / f"{name}.jsonl").read_text().splitlines() if x.strip()]

    for name, n in ((fl.TEST, 100), (fl.DEV, 16)):
        assert check_set(name, fl.BENCH, corpora_dir=None) == []
        assert len(read("q", name)) == n
        assert all(q["question"].endswith(fl.ROUNDING) for q in read("q", name))
    companies = {name: {g["params"]["company"] for g in read("g", name)} for name in (fl.TEST, fl.DEV)}
    assert len(companies[fl.TEST]) == fl.N_TEST_REPORTS and len(companies[fl.DEV]) == fl.N_DEV_REPORTS
    assert not companies[fl.TEST] & companies[fl.DEV]
    assert all(g["params"]["type"] in fl.TYPES for name in fl.SETS for g in read("g", name))
