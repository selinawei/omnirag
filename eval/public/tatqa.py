"""TAT-QA: 9 core (test split) + 1 dev (dev split) arithmetic questions over a table and its paragraphs.

Source: `NExTplusplus/TAT-QA` on GitHub (CC BY 4.0), pinned to a commit; the core questions come from
`tatqa_dataset_test_gold.json`, the dev question from `tatqa_dataset_dev.json`. Candidates are `arithmetic`
questions whose answer comes from the table and the text (`table-text`), whose numeric answer agrees with its own
`derivation` within 0.2 % (so the dataset's rounding stays well inside the 1 % tolerance) and is not zero. After a
seeded shuffle one question per context is taken.

Each selected context (a table plus its paragraphs) becomes two corpus files: `tatqa_<uid8>.xlsx` (the table, numbers
as numbers with a number format that reproduces the printed cell) and `tatqa_<uid8>.docx` (the paragraphs in order).
TAT-QA questions name no company or report ("What was the change in accrued taxes between 2018 and 2019?"), so in a
pooled corpus they would be ambiguous; each question is prefixed with the name of its excerpt. The gold keeps TAT-QA's
scale (`thousand`, `million`, `percent`, or none) as the unit, with a 1 % relative tolerance in that scale.

The unanswerable question copies one core question and moves every year it names to years that appear nowhere in its
excerpt (`out_of_range`).
"""

from __future__ import annotations

import json
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from docx import Document
from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.writer.excel import ExcelWriter

from eval.corpus_gen.util import normalize_zip
from eval.public.common import (
    YEAR,
    PublicItem,
    close,
    download,
    eval_arithmetic,
    evidence,
    printed_numbers,
    seeded_order,
    states_answer,
    to_number,
)

DATASET = "tatqa"
COMMIT = "870accc41953dcde885aabeb963d94aabdc0fbc3"
RAW_URL = "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{commit}/dataset_raw/{name}"
TEST_FILE = "tatqa_dataset_test_gold.json"
DEV_FILE = "tatqa_dataset_dev.json"
REL_TOL = 0.01
DERIVATION_TOL = 0.002
CORE_ANSWERABLE = 9
DEV = 1
SCALES = ("", "thousand", "million", "percent")
EXCLUDE: dict[str, str] = {}  # question uid -> reason, for candidates rejected on review
_FIXED_TIME = (2026, 1, 1)

# ------------------------------------------------------------------------------------------------ table cells

_CELL_NUMBER = re.compile(
    r"^(?P<open>\()?\s*(?P<minus1>-)?\s*(?P<dollar>\$)?\s*(?P<minus2>-)?\s*"
    r"(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?(?P<pct>\s*%)?\s*(?P<close>\))?$"
)


def parse_cell(text: str) -> tuple[int | float, str] | None:
    """(value, Excel number format) of a printed numeric cell, or None for anything else.

    '$831.7' -> (831.7, '"$"#,##0.0'); '(3.1)' -> (-3.1, '#,##0.0;(#,##0.0)'); '2019' -> (2019, '0');
    '38.3 %' -> (38.3, '#,##0.0" %"'): a percentage keeps its printed number (TAT-QA columns mix '38.3 %' and
    '32.9'), the sign is part of the format, not an Excel percent scaling. Dashes and text stay text (None).
    """
    match = _CELL_NUMBER.match(text.strip().replace(" ", " "))
    if not match or bool(match.group("open")) != bool(match.group("close")):
        return None
    integer, decimals = match.group("int"), match.group("dec") or ""
    value = float(integer.replace(",", "") + decimals)
    negative = bool(match.group("open") or match.group("minus1") or match.group("minus2"))
    grouping = "#,##0" if ("," in integer or value < 1000) else "0"
    base = grouping + ("." + "0" * (len(decimals) - 1) if len(decimals) > 1 else "")
    if match.group("dollar"):
        base = '"$"' + base
    if match.group("pct"):
        base += f'"{match.group("pct")}"'
    number_format = f"{base};({base})" if match.group("open") else base
    return to_number(-value if negative else value), number_format


def header_rows(table: list[list[str]]) -> int:
    """Rows before the first data row (a row with a label in its first cell and a number in another cell)."""
    for index, row in enumerate(table):
        if row and row[0].strip() and any(parse_cell(c) is not None for c in row[1:]):
            return index
    return len(table)


def table_to_xlsx(table: list[list[str]], path: Path, sheet: str = "Table") -> Path:
    """Write a TAT-QA table: header rows as text, numeric cells of the data rows as formatted numbers."""
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = sheet
    first_data = header_rows(table)
    for r, row in enumerate(table, start=1):
        for c, text in enumerate(row, start=1):
            text = text.strip()
            if not text:
                continue
            parsed = parse_cell(text) if r - 1 >= first_data and c > 1 else None
            cell = worksheet.cell(row=r, column=c)
            if parsed is None:
                cell.value = text
            else:
                cell.value, cell.number_format = parsed
    workbook.properties.created = workbook.properties.modified = datetime(*_FIXED_TIME)
    workbook.properties.creator = "omnirag-eval"
    path.parent.mkdir(parents=True, exist_ok=True)
    # ExcelWriter directly: Workbook.save would stamp the current time as `modified`
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        ExcelWriter(workbook, archive).save()
    normalize_zip(path)
    return path


def paragraphs_to_docx(paragraphs: list[dict[str, Any]], path: Path, title: str) -> Path:
    """Write the paragraphs of a TAT-QA context in their `order`, under one heading."""
    document = Document()
    props = document.core_properties
    props.author = props.last_modified_by = "omnirag-eval"
    props.created = props.modified = datetime(*_FIXED_TIME)
    props.title = title
    document.add_heading(title, level=1)
    for paragraph in sorted(paragraphs, key=lambda p: int(p["order"])):
        document.add_paragraph(paragraph["text"].strip())
    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(path))
    normalize_zip(path)
    return path


# ------------------------------------------------------------------------------------------------ derivations


def eval_derivation(derivation: str) -> float | None:
    """The value of an arithmetic TAT-QA derivation ('(2,756-2,680)/2,680 * 100'), or None if it is not one."""
    return eval_arithmetic(derivation)


def numeric_answer(question: dict[str, Any]) -> float | None:
    answer = question["answer"]
    if isinstance(answer, bool) or not isinstance(answer, int | float | str):
        return None
    try:
        return float(answer)
    except ValueError:
        return None


def is_candidate(question: dict[str, Any]) -> bool:
    if question["answer_type"] != "arithmetic" or question["answer_from"] != "table-text":
        return False
    if question["uid"] in EXCLUDE or question["scale"] not in SCALES:
        return False
    value = numeric_answer(question)
    derived = eval_derivation(question.get("derivation", ""))
    if value is None or value == 0 or derived is None or derived == 0:
        return False
    if states_answer(question["question"], {"type": "number", "value": value}):
        return False
    return abs(derived - value) <= DERIVATION_TOL * abs(derived)


def select(contexts: list[dict[str, Any]], count: int, key: str) -> list[tuple[dict, dict]]:
    """`count` (context, question) pairs, one per context, in seeded order."""
    pool = [(c, q) for c in contexts for q in c["questions"]]
    chosen, seen = [], set()
    # shuffle every question, then filter: a change to the filters or to EXCLUDE never reorders the others
    for context, question in seeded_order(pool, f"{DATASET}:{key}"):
        if not is_candidate(question) or context["table"]["uid"] in seen:
            continue
        if locate_facts(context, question_facts(question)) is None:  # recomputable from the rendered files only
            continue
        chosen.append((context, question))
        seen.add(context["table"]["uid"])
        if len(chosen) == count:
            return chosen
    raise RuntimeError(f"TAT-QA: only {len(chosen)} usable {key} questions")


# ------------------------------------------------------------------------------------------------ items


def stem(context: dict[str, Any]) -> str:
    return f"tatqa_{context['table']['uid'][:8]}"


def prefixed(context: dict[str, Any], question: str) -> str:
    name = stem(context)
    return f"Report excerpt {name} (table {name}.xlsx, text {name}.docx): {question.strip()}"


def _column_labels(table: list[list[str]]) -> list[str]:
    heads = table[: header_rows(table)]
    width = max((len(r) for r in table), default=0)
    return [" ".join(r[c].strip() for r in heads if c < len(r) and r[c].strip()) for c in range(width)]


def _fact_value(fact: Any) -> float | None:
    try:
        return abs(float(str(fact).replace(",", "").replace("$", "").replace("%", "").strip()))
    except ValueError:
        return None


_DERIVATION_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CONSTANTS = {2.0, 3.0, 4.0, 5.0, 12.0, 100.0, 1000.0}


def question_facts(question: dict[str, Any]) -> list[str]:
    """The question's `facts` (test split), else the numbers of its derivation that are not arithmetic constants
    such as /2, /3 or *100 (the dev split has no `facts`)."""
    if question.get("facts"):
        return [str(f) for f in question["facts"]]
    tokens = [m.group(0) for m in _DERIVATION_NUMBER.finditer(question.get("derivation", ""))]
    return [t for t in dict.fromkeys(tokens) if float(t.replace(",", "")) not in _CONSTANTS]


def locate_facts(context: dict[str, Any], facts: list[Any]) -> list[dict[str, Any]] | None:
    """Where each fact is printed in the excerpt as the corpus renders it; None if a fact is found nowhere.

    A table fact is `{fact, cell, row, column}` (`cell` is the XLSX reference, the table's row/column indices + 1);
    a value printed in several rows goes to the row holding the most facts (then the first such row). A fact found
    only in the text is `{fact, paragraph}` with the index of its DOCX paragraph (0 is the heading).
    """
    table = context["table"]["table"]
    labels = _column_labels(table)
    first = header_rows(table)
    targets = [(fact, _fact_value(fact)) for fact in facts]
    if not targets or any(v is None for _, v in targets):
        return None

    def hits(row: list[str], target: float) -> list[int]:
        return [c for c in range(1, len(row)) if (p := parse_cell(row[c])) and abs(p[0]) == target]

    weight = {r: sum(bool(hits(table[r], t)) for _, t in targets) for r in range(first, len(table))}
    paragraphs = sorted(context["paragraphs"], key=lambda p: int(p["order"]))
    out: list[dict[str, Any]] = []
    for fact, target in targets:
        holding = [r for r in range(first, len(table)) if hits(table[r], target)]
        if holding:
            r = max(holding, key=lambda i: (weight[i], -i))
            c = hits(table[r], target)[0]
            out.append({"fact": str(fact), "cell": f"{get_column_letter(c + 1)}{r + 1}",
                        "row": table[r][0].strip() or "(unlabelled row)",
                        "column": labels[c] if c < len(labels) and labels[c] else f"column {c + 1}"})  # fmt: skip
            continue
        para = next((i for i, p in enumerate(paragraphs, start=1) if target in printed_numbers(p["text"])), None)
        if para is None:
            return None
        out.append({"fact": str(fact), "paragraph": para})
    return out


def _fact_locator(located: list[dict[str, Any]]) -> str:
    cells = [f"{f['cell']} (row '{f['row']}', column '{f['column']}'): {f['fact']}" for f in located if "cell" in f]
    return "; ".join(cells) if cells else "table"


def to_item(context: dict[str, Any], question: dict[str, Any], role: str, split: str) -> PublicItem:
    name = stem(context)
    value = numeric_answer(question)
    assert value is not None
    located = locate_facts(context, question_facts(question))
    assert located is not None, f"TAT-QA {question['uid']}: a fact is printed nowhere in its excerpt"
    paragraphs = ", ".join(str(p) for p in question.get("rel_paragraphs", []))
    in_text = sorted({f["paragraph"] for f in located if "paragraph" in f})
    scale = question["scale"]
    return PublicItem(
        dataset=DATASET,
        role=role,
        question=prefixed(context, question["question"]),
        answer={"type": "number", "value": to_number(value), "unit": scale, "rel_tol": REL_TOL},
        evidence=[
            evidence(f"{name}.xlsx", _fact_locator(located)),
            evidence(
                f"{name}.docx",
                f"body paragraph(s) {paragraphs} (TAT-QA paragraph order)"
                + (f"; facts printed in paragraph(s) {', '.join(map(str, in_text))}" if in_text else ""),
            ),
        ],
        note=(
            f"TAT-QA {question['uid']} ({question['answer_from']}, {question['answer_type']}); derivation: "
            f"{question['derivation'].strip()}; scale: {scale or 'none'} (the value is in the table's scale)."
        ),
        params={
            "dataset": DATASET,
            "split": split,
            "source_id": question["uid"],
            "context_uid": context["table"]["uid"],
            "scale": scale,
            "original_question": question["question"].strip(),
            "derivation": question["derivation"].strip(),
            "facts": located,
        },
        difficulty=question["answer_from"],
        files=[f"{name}.xlsx", f"{name}.docx"],
    )


def context_text(context: dict[str, Any]) -> str:
    cells = " ".join(c for row in context["table"]["table"] for c in row)
    return cells + " " + " ".join(p["text"] for p in context["paragraphs"])


def perturb(core: list[tuple[dict, dict]]) -> tuple[dict, dict, str, dict[str, str]]:
    """(context, base question, perturbed text, year map): the first core question, in seeded order, whose years can
    all move back by the same offset to years absent from its excerpt (table and paragraphs)."""
    for context, question in seeded_order(core, f"{DATASET}:perturb"):
        years = sorted(set(YEAR.findall(question["question"])))
        if not years:
            continue
        present = set(YEAR.findall(context_text(context)))
        for offset in range(len(years) + 1, 10):
            moved = {y: str(int(y) - offset) for y in years}
            if not present & set(moved.values()):
                text = YEAR.sub(lambda m, moved=moved: moved[m.group(0)], question["question"])
                return context, question, text, moved
    raise RuntimeError("TAT-QA: no core question with years to perturb")


def unanswerable_item(core: list[tuple[dict, dict]]) -> PublicItem:
    context, question, text, moved = perturb(core)
    name = stem(context)
    covered = sorted(set(YEAR.findall(context_text(context))))
    mapping = ", ".join(f"{a} -> {b}" for a, b in moved.items())
    return PublicItem(
        dataset=DATASET,
        role="core",
        question=prefixed(context, text),
        answer={"type": "abstain", "reason": "out_of_range"},
        evidence=[
            evidence(f"{name}.xlsx", f"columns cover {', '.join(covered) or 'no year'} only"),
            evidence(f"{name}.docx", "the text names no value for the perturbed years"),
        ],
        note=(
            f"Perturbation of TAT-QA {question['uid']}: years {mapping}. The excerpt {name} (table and text) mentions "
            f"only the years {', '.join(covered)}; the question names the excerpt, so no other document applies."
        ),
        params={
            "dataset": DATASET,
            "split": "test",
            "source_id": f"{question['uid']}:perturbed",
            "base_source_id": question["uid"],
            "context_uid": context["table"]["uid"],
            "perturbation": {"kind": "year_column", "years": moved},
            "original_question": question["question"].strip(),
        },
        difficulty="perturbed",
        files=[f"{name}.xlsx", f"{name}.docx"],
    )


def write_context(context: dict[str, Any], files_dir: Path) -> None:
    name = stem(context)
    table_to_xlsx(context["table"]["table"], files_dir / f"{name}.xlsx")
    paragraphs_to_docx(context["paragraphs"], files_dir / f"{name}.docx", f"Report excerpt {name}")


def build(cache: Path, files_dir: Path) -> list[PublicItem]:
    cache = Path(cache)
    test = json.loads(download(RAW_URL.format(commit=COMMIT, name=TEST_FILE), cache / TEST_FILE).read_text("utf-8"))
    dev = json.loads(download(RAW_URL.format(commit=COMMIT, name=DEV_FILE), cache / DEV_FILE).read_text("utf-8"))
    core = select(test, CORE_ANSWERABLE, "core")
    dev_pick = select(dev, DEV, "dev")
    items = [to_item(c, q, "core", "test") for c, q in core]
    items += [to_item(c, q, "dev", "dev") for c, q in dev_pick]
    items.append(unanswerable_item(core))
    files_dir.mkdir(parents=True, exist_ok=True)
    for context, _ in core + dev_pick:
        write_context(context, files_dir)
    return items


# ------------------------------------------------------------------------------------------------ check


def built_text(files_dir: Path, name: str) -> tuple[dict[str, Any], list[str]]:
    """(cell reference -> value of the built XLSX, paragraph texts of the built DOCX) of one excerpt."""
    workbook = load_workbook(Path(files_dir) / f"{name}.xlsx", data_only=True)
    try:
        cells = {c.coordinate: c.value for row in workbook.active.iter_rows() for c in row if c.value is not None}
    finally:
        workbook.close()
    paragraphs = [p.text for p in Document(str(Path(files_dir) / f"{name}.docx")).paragraphs]
    return cells, paragraphs


def rederive(gold: dict[str, Any], files_dir: Path) -> tuple[str, list[str]]:
    """(status, problems) of one gold record, re-derived from the built XLSX/DOCX alone.

    Answerable: each fact is read from its recorded cell (or found in its recorded paragraph), the derivation is
    evaluated with the values read from the built files, and it must match the gold value within 0.2 %.
    Unanswerable (year perturbation): none of the perturbed years appears in the built table or text.
    """
    params, answer = gold["params"], gold["answer"]
    name = f"tatqa_{params['context_uid'][:8]}"
    if not (Path(files_dir) / f"{name}.xlsx").is_file() or not (Path(files_dir) / f"{name}.docx").is_file():
        return "re-derived", [f"{name}.xlsx/.docx missing"]
    cells, paragraphs = built_text(files_dir, name)
    if answer["type"] == "abstain":
        text = " ".join(str(v) for v in cells.values()) + " " + " ".join(paragraphs)
        present = sorted(set(params["perturbation"]["years"].values()) & set(YEAR.findall(text)))
        return "absence-checked", [f"perturbed year {y} appears in {name}" for y in present]
    problems: list[str] = []
    read: dict[float, float] = {}
    for fact in params["facts"]:
        target = _fact_value(fact["fact"])
        if "cell" in fact:
            value = cells.get(fact["cell"])
            if isinstance(value, bool) or not isinstance(value, int | float):
                problems.append(f"{name}.xlsx {fact['cell']} holds {value!r}, not a number")
                continue
            read[target] = abs(float(value))
            if abs(float(value)) != target:
                problems.append(f"{name}.xlsx {fact['cell']} holds {value}, gold fact {fact['fact']}")
        else:
            index = fact["paragraph"]
            if index >= len(paragraphs) or target not in printed_numbers(paragraphs[index]):
                problems.append(f"{name}.docx paragraph {index} does not print {fact['fact']}")
            read[target] = target
    if problems:
        return "re-derived", problems

    def substitute(match: re.Match) -> str:
        value = float(match.group(0).replace(",", ""))
        return repr(read.get(value, value))

    derived = eval_arithmetic(_DERIVATION_NUMBER.sub(substitute, params["derivation"]))
    if derived is None or not close(derived, float(answer["value"]), DERIVATION_TOL):
        problems.append(f"derivation {params['derivation']} on the built cells gives {derived}, gold {answer['value']}")
    return "re-derived", problems
