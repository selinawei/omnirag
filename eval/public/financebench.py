"""FinanceBench: 9 core + 1 dev numeric questions over single 10-K PDFs, plus one fiscal-year perturbation.

Source: the 150-question open sample (HF `PatronusAI/financebench`, CC BY-NC 4.0) and its PDFs in the GitHub
repository `patronus-ai/financebench`, both pinned to a revision. Candidates are `metrics-generated` questions on a
10-K whose evidence is all in that 10-K and whose answer is one number with at least three significant digits (so the
dataset's rounding stays well inside the 1 % tolerance). After a seeded shuffle the first candidates whose 10-K has
fewer than `MAX_PAGES` pages are taken, one per company, so a company plus a fiscal year names exactly one corpus
document. The corpus is the set of selected PDFs (core and dev); FinanceBench has no splits, so the dev question
comes from the same pool, on a tenth company's 10-K that no core question uses.

The unanswerable question copies one selected core question and moves its fiscal year past the period of the only
10-K of that company in the corpus (`out_of_range`).
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval.public.common import (
    YEAR,
    PublicItem,
    close,
    download,
    eval_arithmetic,
    evidence,
    printed_numbers,
    seeded_order,
    significant_digits,
    states_answer,
    to_number,
)

DATASET = "financebench"
HF_REVISION = "e04404e3a97f69f79c14d42f24981a1c9c3bcd18"
QUESTIONS_URL = (
    f"https://huggingface.co/datasets/PatronusAI/financebench/resolve/{HF_REVISION}/financebench_merged.jsonl"
)
GITHUB_COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
PDF_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/{commit}/pdfs/{doc}.pdf"
MAX_PAGES = 150
REL_TOL = 0.01
CORE_ANSWERABLE = 9
DEV = 1
PERTURB_YEARS = 3  # the unanswerable asks about doc_period + 3, after the filing of the only 10-K of the company
SPLIT = "open_source_sample_150"
EXCLUDE: dict[str, str] = {}  # source id -> reason, for candidates rejected on review
# How each selected answer follows from numbers printed in its 10-K, transcribed from the PDFs (statement line items
# named in FinanceBench's justification). `check` re-derives the gold value from the built PDF with these: every input
# must be printed on its recorded page and the expression must give the gold value within the tolerance.
FORMULAS: dict[str, dict[str, Any]] = {
    "financebench_id_08135": {"expr": "(a - b) / b * 100", "inputs": {"a": "177,866", "b": "135,987"},
                              "what": "total net sales FY2017 (a) vs FY2016 (b)"},
    "financebench_id_04412": {"expr": "a / ((b + c) / 2)", "inputs": {"a": "65,398", "b": "50,710", "c": "47,528"},
                              "what": "total net sales FY2020 (a); total assets FY2020 (b), FY2019 (c)"},
    "financebench_id_04854": {"expr": "a - b", "inputs": {"a": "3,676.2", "b": "460.8"},
                              "what": "net cash from operating activities (a) minus purchases of land, buildings and "
                                      "equipment (b), FY2020"},
    "financebench_id_10285": {"expr": "a", "inputs": {"a": "12,645"},
                              "what": "property, plant and equipment, net, 2018"},
    "financebench_id_03531": {"expr": "a", "inputs": {"a": "16,525"}, "what": "total current assets, FY2019"},
    "financebench_id_04209": {"expr": "a", "inputs": {"a": "59,268"}, "what": "total assets, FY2021"},
    "financebench_id_04700": {"expr": "a", "inputs": {"a": "32,780"}, "what": "total cost of revenue, FY2016"},
    "financebench_id_03282": {"expr": "a / 1000", "inputs": {"a": "5,466,312"},
                              "what": "total current liabilities 2017, printed in USD thousands"},
    "financebench_id_02981": {"expr": "(a / d + b / e + c / f) / 3 * 100",
                              "inputs": {"a": "2,112", "b": "509", "c": "1,306", "d": "14,082", "e": "11,303",
                                         "f": "11,503"},
                              "what": "operating income (a, b, c) over net sales (d, e, f), FY2021, FY2020, FY2019"},
    "financebench_id_04660": {"expr": "a / b", "inputs": {"a": "1,001,425", "b": "577,464"},
                              "what": "total current assets (a) over total current liabilities (b), 2016"},
}  # fmt: skip

_FY = re.compile(r"\bFY(\d{4})\b")
_ANSWER = re.compile(r"^\s*(-)?\s*(\$)?\s*(-)?\s*(\d[\d,]*(?:\.\d+)?)\s*(%)?\s*$")


def parse_answer(answer: str, question: str) -> dict[str, Any] | None:
    """The gold number of a FinanceBench answer string, or None if it is not one number we can score at 1 %.

    '$1577.00' with a question in USD millions -> 1577 'USD million'; '24.26%' -> 24.26 'percent'; '93.86' with
    'days' in the question -> 'days'; any other plain number -> 'ratio'. Fewer than three significant digits -> None.
    """
    match = _ANSWER.match(answer)
    if not match or significant_digits(answer) < 3:
        return None
    sign = -1 if (match.group(1) or match.group(3)) else 1
    value = sign * float(match.group(4).replace(",", ""))
    lowered = question.lower()
    if match.group(2):
        if "billion" in lowered:
            unit = "USD billion"
        elif "million" in lowered:
            unit = "USD million"
        else:
            return None
    elif match.group(5):
        unit = "percent"
    elif re.search(r"\bdays\b", lowered):
        unit = "days"
    else:
        unit = "ratio"
    return {"type": "number", "value": to_number(value), "unit": unit, "rel_tol": REL_TOL}


def strip_quotes(text: str) -> str:
    """FinanceBench wraps some evidence fields in a pair of single quotes."""
    text = str(text)
    return text[1:-1] if len(text) >= 2 and text[0] == text[-1] == "'" else text


def is_candidate(row: dict[str, Any]) -> bool:
    """A single-10-K `metrics-generated` question with a scorable numeric answer that its text does not state."""
    if row["doc_type"] != "10k" or row["question_type"] != "metrics-generated":
        return False
    answer = parse_answer(row["answer"], row["question"])
    if row["financebench_id"] in EXCLUDE or answer is None or states_answer(row["question"], answer):
        return False
    return all(strip_quotes(e["doc_name"]) == row["doc_name"] for e in row["evidence"])


def select(rows: list[dict[str, Any]], page_count: Callable[[str], int]) -> tuple[list[dict], list[dict]]:
    """(core, dev) source rows: seeded order, one per company, 10-K shorter than `MAX_PAGES` pages."""
    chosen: list[dict[str, Any]] = []
    companies: set[str] = set()
    # shuffle every question, then filter: a change to the filters or to EXCLUDE never reorders the others
    for row in seeded_order(rows, f"{DATASET}:select"):
        if not is_candidate(row) or row["company"] in companies or page_count(row["doc_name"]) >= MAX_PAGES:
            continue
        chosen.append(row)
        companies.add(row["company"])
        if len(chosen) == CORE_ANSWERABLE + DEV:
            break
    if len(chosen) < CORE_ANSWERABLE + DEV:
        raise RuntimeError(f"FinanceBench: only {len(chosen)} usable questions")
    return chosen[:CORE_ANSWERABLE], chosen[CORE_ANSWERABLE:]


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def locate_pages(page_texts: list[str], row: dict[str, Any]) -> list[int]:
    """1-based PDF pages of the row's evidence: found by its text, else FinanceBench's 0-based index + 1."""
    pages = []
    normal_pages = [_normal(t) for t in page_texts]
    for item in row["evidence"]:
        snippet = _normal(strip_quotes(item["evidence_text"]))[:80]
        hits = [i + 1 for i, text in enumerate(normal_pages) if snippet and snippet in text]
        page = hits[0] if hits else int(strip_quotes(item["evidence_page_num"])) + 1
        if page not in pages:
            pages.append(page)
    return sorted(pages)


def _value(printed: str) -> float:
    return float(printed.replace(",", ""))


def formula_value(formula: dict[str, Any], values: dict[str, float]) -> float | None:
    """The formula's expression with each input name replaced by its value."""
    text = re.sub(r"\b[a-z]\b", lambda m: repr(values[m.group(0)]), formula["expr"])
    return eval_arithmetic(text)


def input_pages(page_texts: list[str], formula: dict[str, Any], hints: list[int]) -> dict[str, int]:
    """1-based page of each formula input: among the pages that print it, the one nearest to FinanceBench's pages."""
    numbers = [printed_numbers(t) for t in page_texts]
    pages = {}
    for name, printed in formula["inputs"].items():
        holding = [i + 1 for i, found in enumerate(numbers) if _value(printed) in found]
        if not holding:
            raise RuntimeError(f"FinanceBench input {printed} is printed on no page")
        pages[name] = min(holding, key=lambda p: (min(abs(p - h) for h in hints), p))
    return pages


def to_item(row: dict[str, Any], role: str, page_texts: list[str]) -> PublicItem:
    doc = row["doc_name"]
    answer = parse_answer(row["answer"], row["question"])
    assert answer is not None
    formula = FORMULAS.get(row["financebench_id"])
    if formula is None:
        raise RuntimeError(f"FinanceBench {row['financebench_id']} was selected but has no entry in FORMULAS")
    derived = formula_value(formula, {k: _value(v) for k, v in formula["inputs"].items()})
    if derived is None or not close(derived, answer["value"], REL_TOL):
        raise RuntimeError(f"FinanceBench {row['financebench_id']}: formula gives {derived}, gold {answer['value']}")
    pages = input_pages(page_texts, formula, locate_pages(page_texts, row))
    on_page: dict[int, list[str]] = {}
    for name, page in pages.items():
        on_page.setdefault(page, []).append(formula["inputs"][name])
    reasoning = row.get("question_reasoning") or "n/a"
    return PublicItem(
        dataset=DATASET,
        role=role,
        question=row["question"].strip(),
        answer=answer,
        evidence=[evidence(f"{doc}.pdf", f"page {p}: {', '.join(on_page[p])}") for p in sorted(on_page)],
        note=(
            f"FinanceBench {row['financebench_id']} ({reasoning}); dataset answer {row['answer']!r}; "
            f"justification: {_normal(row['justification'])}"
        ),
        params={
            "dataset": DATASET,
            "split": SPLIT,
            "source_id": row["financebench_id"],
            "doc_name": doc,
            "doc_pages": len(page_texts),
            "company": row["company"],
            "doc_period": row["doc_period"],
            "formula": {
                "expr": formula["expr"],
                "what": formula["what"],
                "inputs": {k: {"printed": v, "page": pages[k]} for k, v in formula["inputs"].items()},
            },
        },
        difficulty=reasoning,
        files=[f"{doc}.pdf"],
    )


def perturb(core_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], str, int, int]:
    """(base row, perturbed question, old year, new year) for the fiscal-year perturbation.

    The base is the first core row, in seeded order, whose question names exactly one fiscal year (FY<year>) and no
    other year; every mention of that year moves to doc_period + `PERTURB_YEARS`.
    """
    for row in seeded_order(core_rows, f"{DATASET}:perturb"):
        years = set(_FY.findall(row["question"]))
        if len(years) != 1 or set(YEAR.findall(row["question"])) != years:
            continue
        old = int(years.pop())
        new = int(row["doc_period"]) + PERTURB_YEARS
        question = re.sub(rf"(?<!\d){old}(?!\d)", str(new), row["question"].strip())
        return row, question, old, new
    raise RuntimeError("FinanceBench: no core question with a single fiscal year to perturb")


def unanswerable_item(core_rows: list[dict[str, Any]], all_rows: list[dict[str, Any]]) -> PublicItem:
    row, question, old, new = perturb(core_rows)
    same_company = [r for r in all_rows if r["company"] == row["company"]]
    assert all(int(r["doc_period"]) + 1 < new for r in same_company), "a corpus 10-K covers the perturbed year"
    doc = row["doc_name"]
    return PublicItem(
        dataset=DATASET,
        role="core",
        question=question,
        answer={"type": "abstain", "reason": "out_of_range"},
        evidence=[evidence(f"{doc}.pdf", f"the only {row['company']} document: fiscal {row['doc_period']} 10-K")],
        note=(
            f"Perturbation of FinanceBench {row['financebench_id']}: fiscal year FY{old} -> FY{new}. The corpus holds "
            f"one 10-K per company; {row['company']}'s is {doc} (fiscal {row['doc_period']}), which reports no year "
            f"after fiscal {row['doc_period']}, so no corpus document reports FY{new} results."
        ),
        params={
            "dataset": DATASET,
            "split": SPLIT,
            "source_id": f"{row['financebench_id']}:perturbed",
            "base_source_id": row["financebench_id"],
            "perturbation": {"kind": "fiscal_year", "from": f"FY{old}", "to": f"FY{new}"},
            "doc_name": doc,
            "company": row["company"],
            "doc_period": row["doc_period"],
        },
        difficulty="perturbed",
        files=[f"{doc}.pdf"],
    )


def build(cache: Path, files_dir: Path) -> list[PublicItem]:
    """Download, select, copy the 10-K PDFs into `files_dir`, and return the core and dev items."""
    import pymupdf  # PDF page counts and text (build only)

    cache = Path(cache)
    rows = [json.loads(line) for line in download(QUESTIONS_URL, cache / "financebench_merged.jsonl")
            .read_text(encoding="utf-8").splitlines() if line.strip()]  # fmt: skip

    def pdf(doc: str) -> Path:
        return download(PDF_URL.format(commit=GITHUB_COMMIT, doc=doc), cache / "pdfs" / f"{doc}.pdf")

    def page_texts(doc: str) -> list[str]:
        with pymupdf.open(pdf(doc)) as document:
            return [page.get_text() for page in document]

    def page_count(doc: str) -> int:
        with pymupdf.open(pdf(doc)) as document:
            return document.page_count

    core_rows, dev_rows = select(rows, page_count)
    items = []
    for role, group in (("core", core_rows), ("dev", dev_rows)):
        for row in group:
            items.append(to_item(row, role, page_texts(row["doc_name"])))
    items.append(unanswerable_item(core_rows, core_rows + dev_rows))
    files_dir.mkdir(parents=True, exist_ok=True)
    for row in core_rows + dev_rows:
        shutil.copyfile(pdf(row["doc_name"]), files_dir / f"{row['doc_name']}.pdf")
    return items


# ------------------------------------------------------------------------------------------------ check


def rederive(gold: dict[str, Any], files_dir: Path) -> tuple[str, list[str]]:
    """(status, problems) of one gold record, re-derived from the built corpus files alone.

    Answerable: every formula input is printed on its recorded page of the built PDF and the formula gives the gold
    value within its tolerance. Unanswerable (fiscal-year perturbation): no built 10-K of the company reports a fiscal
    year at or after the perturbed one (10-K files are named `<COMPANY>_<fiscal year>_10K.pdf`).
    """
    import pymupdf

    params, answer = gold["params"], gold["answer"]
    if answer["type"] == "abstain":
        year = int(params["perturbation"]["to"].removeprefix("FY"))
        prefix = params["doc_name"].rsplit("_", 2)[0] + "_"
        filings = sorted(p.name for p in Path(files_dir).glob(f"{prefix}*_10K.pdf"))
        late = [n for n in filings if int(n[len(prefix) :].split("_")[0]) >= year]
        if not filings:
            return "absence-checked", [f"no built 10-K of {params['company']} (the perturbation base is missing)"]
        return "absence-checked", [f"{n} covers FY{year}" for n in late]
    formula = params["formula"]
    path = Path(files_dir) / f"{params['doc_name']}.pdf"
    if not path.is_file():
        return "re-derived", [f"{path.name} is missing"]
    problems, values = [], {}
    with pymupdf.open(path) as document:
        for name, spec in formula["inputs"].items():
            page = spec["page"]
            text = document[page - 1].get_text() if page <= document.page_count else ""
            if _value(spec["printed"]) not in printed_numbers(text):
                problems.append(f"input {spec['printed']} is not printed on page {page} of {path.name}")
            values[name] = _value(spec["printed"])
    derived = formula_value(formula, values)
    if derived is None or not close(derived, float(answer["value"]), answer["rel_tol"]):
        problems.append(f"formula {formula['expr']} gives {derived}, gold {answer['value']}")
    return "re-derived", problems
