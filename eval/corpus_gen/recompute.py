"""Independent recomputation of the gold answers from the rendered corpus files.

Nothing here calls a `World` helper or reads the world. Values come from the files a system would see:

- SQL over `data/experiments.db` (sqlite3, read-only). The run tables are found from the schema: every table with
  `run_id` and `status`, with usage in `gpu_hours` or `gpu_minutes`, and rows with `retracted = 1` left out.
- Multi-source corpora (core_large): the CSV lines of the burst-partition statements (`mail/burst/*.eml`, owner by
  e-mail address) and the 'Interactive runs' tables of the weekly notes (owner by name) are run records too, and the
  London office's expense workbook adds expense lines; the compute and travel policies must state these rules.
- `openpyxl` for the rate card and budgets, and `csv` for expenses, FX rates and the directory.
- `pypdf` text, after collapsing whitespace, for the policy constants: rate-change date, the exempt GPU type and its
  rate, billable statuses, the approval threshold, the travel caps and their effective dates. The regular expressions
  are built from the sentence constants of `render_docs.py`, with the values turned into capture groups.
- `python-docx` for the minutes (decisions) and the quarterly reports (GPU spend tables, statements); `python-pptx`
  for the reports that are slide decks.
- The Markdown project index and team pages.
- Chart-only values come from `_gen/charts.json`; the gold records of those questions say `recompute: "source-data"`.

Money is summed exactly with `Decimal(str(x))` for every value read from SQLite, CSV or XLSX, and rounded half-up to
cents once at the end. `verify_set(name)` compares every gold record of a set with its recomputed value (exact for
counts, |delta| <= 0.005 for other numbers, set equality for lists). For every abstain record it checks the premise:
the measure or project is absent, the two sources disagree, or the period lies outside the data.
"""

from __future__ import annotations

import csv
import email
import json
import re
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple, Self

from docx import Document
from openpyxl import load_workbook

from eval.corpus_gen.build import CORPORA_DIR, GOLD_DIR, QUESTIONS_DIR
from eval.corpus_gen.render_docs import (
    APPROVAL_RULE,
    BILLABLE_RULE,
    BURST_DIR,
    BURST_RULE,
    CHARTS_JSON,
    COMPUTE_POLICY_PDF,
    CONFERENCE_SENTENCE,
    H200_EXCEPTION_SENTENCE,
    INTERACTIVE_HEADING,
    INTERACTIVE_RULE,
    LONDON_EXPENSES_RULE,
    PER_DIEM_SENTENCE,
    PRICING_MEMO_PDF,
    PROJECT_INDEX_MD,
    RATE_CHANGE_SENTENCE,
    RETRACTED_RULE,
    START_DATE_RULE,
    TRAVEL_CLAIM_RULE,
    TRAVEL_DATE_RULE,
    TRAVEL_EFFECTIVE_SENTENCE,
    TRAVEL_FX_RULE,
)
from eval.corpus_gen.render_structured import (
    BUDGETS_XLSX,
    DIRECTORY_CSV,
    EXPENSES_CSV,
    EXPERIMENTS_DB,
    FX_CSV,
    LONDON_EXPENSES_XLSX,
    RATE_CARD_XLSX,
)
from eval.corpus_gen.util import corpus_files, extract_text
from eval.corpus_gen.world import RATE_CHANGE_DATE, RATE_EXCEPTION_GPU  # literals of the sentence constants only

TOLERANCE = Decimal("0.005")
_CENT = Decimal("0.01")
_DATE = r"\d{4}-\d{2}-\d{2}"
_MONEY = r"\d+\.\d{2}"
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")  # fmt: skip


class RecomputeError(Exception):
    """The files do not support a recomputation (a missing sentence, an ambiguous reference, inconsistent data)."""


def collapse(text: str) -> str:
    return " ".join(text.split())


def sentence_pattern(sentence: str, **variables: tuple[str, str]) -> re.Pattern[str]:
    """A regular expression for one of `render_docs`' sentence constants.

    `variables` maps a group name to `(literal, regex)`: the first occurrence of `literal` in the sentence becomes a
    named group, later occurrences back-references. The sentence is matched against whitespace-collapsed text.
    """
    pattern = re.escape(collapse(sentence))
    for name, (literal, regex) in variables.items():
        token = re.escape(literal)
        head, found, tail = pattern.partition(token)
        if not found:
            raise ValueError(f"{literal!r} does not occur in {sentence!r}")
        pattern = f"{head}(?P<{name}>{regex}){tail.replace(token, f'(?P={name})')}"
    return re.compile(pattern)


RATE_CHANGE_RE = sentence_pattern(RATE_CHANGE_SENTENCE, date=(RATE_CHANGE_DATE.isoformat(), _DATE))
EXCEPTION_RE = sentence_pattern(
    H200_EXCEPTION_SENTENCE,
    gpu=(RATE_EXCEPTION_GPU, r"[A-Za-z0-9-]+"),
    rate=("{rate}", _MONEY),
    date=(RATE_CHANGE_DATE.isoformat(), _DATE),
)
APPROVAL_RE = sentence_pattern(APPROVAL_RULE, threshold=("{threshold}", r"\d+"))
BILLABLE_RE = sentence_pattern(
    BILLABLE_RULE, statuses=("completed, failed or cancelled", r"[a-z]+(?:, [a-z]+)* or [a-z]+")
)
EFFECTIVE_RE = sentence_pattern(TRAVEL_EFFECTIVE_SENTENCE, date=("{date}", _DATE))
PER_DIEM_RE = sentence_pattern(PER_DIEM_SENTENCE, cap=("{cap}", _MONEY))
CONFERENCE_RE = sentence_pattern(CONFERENCE_SENTENCE, cap=("{cap}", _MONEY))
HEADCOUNT_RE = re.compile(r"Approved headcount for 2027: (\d+)\.")
DECISION_RE = re.compile(
    r"Release checkpoint for (?P<project>.+?): the group selected run (?P<run>R-\d+), evaluated on "
    r"(?P<benchmark>\S+) \((?P<metric>[^)]+)\)\."
)
CLAIM_PREFIXES = {"per_diem": "Per diem - ", "registration": "Registration - "}


def cents(value: Decimal) -> Decimal:
    return value.quantize(_CENT, rounding=ROUND_HALF_UP)


def quarter_months(quarter: str) -> list[str]:
    first = 3 * (int(quarter[1]) - 1) + 1
    return [f"2026-{m:02d}" for m in range(first, first + 3)]


def _search(pattern: re.Pattern[str], text: str, what: str) -> re.Match[str]:
    match = pattern.search(text)
    if match is None:
        raise RecomputeError(f"{what} not found")
    return match


def _require(text: str, sentence: str, where: str) -> None:
    if collapse(sentence) not in text:
        raise RecomputeError(f"{where} does not state: {sentence[:60]}...")


def _markdown_table(text: str, first_header: str) -> list[dict[str, str]]:
    """Rows of the Markdown table whose header starts with `first_header`."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(f"| {first_header} |")), None)
    if start is None:
        raise RecomputeError(f"no table with header {first_header!r}")
    header = [cell.strip() for cell in lines[start].strip("|").split("|")]
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append(dict(zip(header, (cell.strip() for cell in line.strip("|").split("|")), strict=True)))
    return rows


def _docx_tables(document: Any) -> list[list[list[str]]]:
    return [[[cell.text for cell in row.cells] for row in table.rows] for table in document.tables]


class Report(NamedTuple):
    """Text of a quarterly report: its paragraphs (the title first) and its tables (rows of cell texts)."""

    paragraphs: list[str]
    tables: list[list[list[str]]]


def _pptx_report(path: Path) -> Report:
    """Paragraphs of every text frame (slide titles included) and tables of a slide deck, in slide and shape order."""
    from pptx import Presentation

    paragraphs: list[str] = []
    tables: list[list[list[str]]] = []
    for slide in Presentation(str(path)).slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                paragraphs += [p.text for p in shape.text_frame.paragraphs]
            elif shape.has_table:
                tables.append([[cell.text for cell in row.cells] for row in shape.table.rows])
    return Report(paragraphs, tables)


class RunRow(NamedTuple):
    run_id: str
    project_code: str
    owner_id: str
    gpu_type: str
    start: date
    status: str
    approval_id: str | None
    gpu_hours: Decimal | None


class Corpus:
    """Read access to one rendered corpus: `<root>/files/` and the generator-private `<root>/_gen/`."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.files = self.root / "files"
        db = self.files / EXPERIMENTS_DB
        if not db.is_file():
            raise FileNotFoundError(f"no corpus at {self.root}; build it with `python -m eval.corpus_gen build`")
        self._con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
        self._texts: dict[str, str] = {}

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def sql(self, query: str, args: Iterable[Any] = ()) -> list[tuple]:
        return self._con.execute(query, tuple(args)).fetchall()

    def text(self, rel: str) -> str:
        """Whitespace-collapsed text of a corpus file."""
        if rel not in self._texts:
            self._texts[rel] = collapse(extract_text(self.files / rel))
        return self._texts[rel]

    def raw_text(self, rel: str) -> str:
        return (self.files / rel).read_text(encoding="utf-8")

    @cached_property
    def all_text(self) -> str:
        """Lower-cased text of every corpus file (SQLite text includes the column names)."""
        return "\n".join(extract_text(p) for p in corpus_files(self.files)).lower()

    # runs ------------------------------------------------------------------------------------------------------

    @cached_property
    def run_tables(self) -> list[tuple[str, str, Decimal, bool]]:
        """(table, usage column, units per GPU-hour, has a retracted column) for every table of run records."""
        out = []
        for (table,) in self.sql("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"):
            columns = [row[1] for row in self.sql(f'PRAGMA table_info("{table}")')]
            if "run_id" not in columns or "status" not in columns:
                continue
            if "gpu_hours" in columns:
                usage, per_hour = "gpu_hours", Decimal(1)
            elif "gpu_minutes" in columns:
                usage, per_hour = "gpu_minutes", Decimal(60)
            else:
                raise RecomputeError(f"run table {table} has no usage column")
            out.append((table, usage, per_hour, "retracted" in columns))
        if any(retracted for *_, retracted in out):
            _require(self.text(COMPUTE_POLICY_PDF), RETRACTED_RULE, COMPUTE_POLICY_PDF)
        return out

    def runs(
        self,
        months: Sequence[str],
        *,
        project: str | None = None,
        owners: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
    ) -> list[RunRow]:
        """Non-retracted runs that started in `months`, from every run table, filtered in SQL."""
        conditions = [f"substr(start_ts, 1, 7) IN ({', '.join('?' * len(months))})"]
        args: list[Any] = list(months)
        if project is not None:
            conditions.append("project_code = ?")
            args.append(project)
        for column, values in (("owner_id", owners), ("status", statuses)):
            if values is not None:
                conditions.append(f"{column} IN ({', '.join('?' * len(values))})")
                args += list(values)
        rows = []
        for table, usage, per_hour, has_retracted in self.run_tables:
            where = " AND ".join(conditions + (["retracted = 0"] if has_retracted else []))
            query = (
                f"SELECT run_id, project_code, owner_id, gpu_type, start_ts, status, approval_id, {usage} "
                f'FROM "{table}" WHERE {where}'
            )
            for run_id, code, owner, gpu_type, start, status, approval, amount in self.sql(query, args):
                hours = None if amount is None else Decimal(str(amount)) / per_hour
                rows.append(
                    RunRow(run_id, code, owner, gpu_type, date.fromisoformat(start[:10]), status, approval, hours)
                )
        rows += [
            r
            for r in self.other_runs
            if r.start.isoformat()[:7] in months
            and (project is None or r.project_code == project)
            and (owners is None or r.owner_id in owners)
            and (statuses is None or r.status in statuses)
        ]
        return sorted(rows)

    @cached_property
    def other_runs(self) -> list[RunRow]:
        """Run records outside the database: burst-statement lines and weekly-note 'Interactive runs' rows."""
        rows = self._burst_runs() + self._interactive_runs()
        ids = [r.run_id for r in rows]
        if len(ids) != len(set(ids)):
            raise RecomputeError("a run id appears in more than one statement or weekly note")
        return rows

    def _burst_runs(self) -> list[RunRow]:
        paths = sorted((self.files / BURST_DIR).glob("*.eml"))
        if not paths:
            return []
        _require(self.text(COMPUTE_POLICY_PDF), BURST_RULE, COMPUTE_POLICY_PDF)
        by_email = {mail: pid for pid, mail in self.sql("SELECT person_id, email FROM people")}
        rows = []
        for path in paths:
            body = email.message_from_bytes(path.read_bytes()).get_payload()
            lines = body.splitlines()
            start = next((i for i, line in enumerate(lines) if line.startswith("run_id,")), None)
            if start is None:
                raise RecomputeError(f"no statement lines in {path.name}")
            block = []
            for line in lines[start:]:
                if not line.strip():
                    break
                block.append(line)
            for cells in csv.DictReader(block):
                hours = Decimal(cells["gpu_hours"]) if cells["gpu_hours"] else None
                rows.append(RunRow(cells["run_id"], cells["project_code"], by_email[cells["owner_email"]],
                                   cells["gpu_type"], date.fromisoformat(cells["start_utc"][:10]), cells["status"],
                                   cells["approval_id"] or None, hours))  # fmt: skip
        return rows

    def _interactive_runs(self) -> list[RunRow]:
        rows = []
        for path in sorted((self.files / "notes" / "weekly").glob("*.md")):
            text = path.read_text(encoding="utf-8")
            if f"## {INTERACTIVE_HEADING}" not in text or "| Run |" not in text:
                continue
            for cells in _markdown_table(text, "Run"):
                hours = None if cells["GPU-hours"] == "-" else Decimal(cells["GPU-hours"])
                rows.append(RunRow(cells["Run"], cells["Project"], self.person_id(cells["Owner"]), cells["GPU type"],
                                   date.fromisoformat(cells["Start (UTC)"][:10]), cells["Status"], None, hours))  # fmt: skip
        if rows:
            _require(self.text(COMPUTE_POLICY_PDF), INTERACTIVE_RULE, COMPUTE_POLICY_PDF)
        return rows

    @cached_property
    def run_months(self) -> tuple[str, str]:
        """(first, last) start month over every run record of every run table."""
        bounds = [
            self.sql(f'SELECT min(substr(start_ts, 1, 7)), max(substr(start_ts, 1, 7)) FROM "{table}"')[0]
            for table, *_ in self.run_tables
        ]
        bounds += [(r.start.isoformat()[:7], r.start.isoformat()[:7]) for r in self.other_runs]
        return min(b[0] for b in bounds), max(b[1] for b in bounds)

    @cached_property
    def billable_statuses(self) -> list[str]:
        match = _search(BILLABLE_RE, self.text(COMPUTE_POLICY_PDF), "billable rule")
        return re.split(r", | or ", match["statuses"])

    @cached_property
    def approval_threshold(self) -> Decimal:
        return Decimal(_search(APPROVAL_RE, self.text(COMPUTE_POLICY_PDF), "approval rule")["threshold"])

    # rates and cost --------------------------------------------------------------------------------------------

    @cached_property
    def rates(self) -> dict[str, list[tuple[date, Decimal]]]:
        """GPU type -> [(effective from, USD per GPU-hour)]; a non-numeric cell is filled from the memo's exception."""
        memo = self.text(PRICING_MEMO_PDF)
        change = date.fromisoformat(_search(RATE_CHANGE_RE, memo, "rate change sentence")["date"])
        exception = EXCEPTION_RE.search(memo)
        _require(self.text(COMPUTE_POLICY_PDF), START_DATE_RULE, COMPUTE_POLICY_PDF)
        periods: dict[str, list[tuple[date, Decimal]]] = {}
        workbook = load_workbook(self.files / RATE_CARD_XLSX, read_only=True, data_only=True)
        try:
            for sheet in workbook.worksheets:
                rows = list(sheet.iter_rows(values_only=True))
                header = list(rows[0])
                for row in rows[1:]:
                    cells = dict(zip(header, row, strict=True))
                    gpu_type, effective = cells["GPU type"], date.fromisoformat(str(cells["Effective from"]))
                    value = cells["USD per GPU-hour"]
                    if isinstance(value, int | float):
                        rate = Decimal(str(value))
                    elif (
                        exception
                        and exception["gpu"] == gpu_type
                        and date.fromisoformat(exception["date"]) <= effective
                    ):
                        rate = Decimal(exception["rate"])
                    else:
                        raise RecomputeError(f"rate card cell {value!r} for {gpu_type} and no matching memo exception")
                    periods.setdefault(gpu_type, []).append((effective, rate))
        finally:
            workbook.close()
        for gpu_type, entries in periods.items():
            entries.sort()
            if entries[-1][0] != change:
                raise RecomputeError(f"rate card periods of {gpu_type} do not match the memo's change date {change}")
        if exception:
            gpu_type, rate = exception["gpu"], Decimal(exception["rate"])
            if periods[gpu_type][0][1] != rate or periods[gpu_type][-1][1] != rate:
                raise RecomputeError(f"{gpu_type} exception rate {rate} disagrees with the rate card")
        return periods

    def rate(self, gpu_type: str, day: date) -> Decimal:
        in_force = [entry for entry in self.rates[gpu_type] if entry[0] <= day]
        if not in_force:
            raise RecomputeError(f"no {gpu_type} rate in force on {day}")
        return in_force[-1][1]

    def cost(self, rows: Iterable[RunRow]) -> Decimal:
        """Exact (unrounded) cost: GPU-hours times the rate in force on the start date."""
        total = Decimal(0)
        for row in rows:
            if row.gpu_hours is None:
                raise RecomputeError(f"{row.run_id} has no GPU-hours")
            total += row.gpu_hours * self.rate(row.gpu_type, row.start)
        return total

    # people and projects ---------------------------------------------------------------------------------------

    @cached_property
    def projects(self) -> list[dict[str, str]]:
        return _markdown_table(self.raw_text(PROJECT_INDEX_MD), "Code")

    def project(self, ref: str) -> dict[str, str]:
        """The project index row a reference names: code, codename word, official name or alias (exactly one)."""
        key = ref.strip().lower()
        hits = [
            row
            for row in self.projects
            if key in (row["Code"].lower(), row["Code"].split("-", 1)[1].lower(), row["Official name"].lower())
            or key in [alias.strip().lower() for alias in row["Aliases"].split(";")]
        ]
        if len(hits) != 1:
            raise RecomputeError(f"project reference {ref!r} matches {len(hits)} rows of the project index")
        return hits[0]

    @cached_property
    def people(self) -> list[tuple[str, str, str, str]]:
        return self.sql("SELECT person_id, name, team, role FROM people ORDER BY person_id")

    def person_id(self, name: str) -> str:
        hits = [pid for pid, person, _, _ in self.people if person == name]
        if len(hits) != 1:
            raise RecomputeError(f"person {name!r} matches {len(hits)} rows of the people table")
        return hits[0]

    def team_of(self, person_id: str) -> str:
        return next(team for pid, _, team, _ in self.people if pid == person_id)

    def members(self, team: str) -> list[str]:
        return [pid for (pid,) in self.sql("SELECT person_id FROM people WHERE team = ? ORDER BY person_id", [team])]

    # finance ---------------------------------------------------------------------------------------------------

    def _csv(self, rel: str) -> list[dict[str, str]]:
        with (self.files / rel).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    @cached_property
    def directory_teams(self) -> dict[str, str]:
        return {row["person_id"]: row["team"] for row in self._csv(DIRECTORY_CSV)}

    @cached_property
    def expenses(self) -> list[dict[str, str]]:
        """Lines of the expense CSV plus, when it exists, of the London office's workbook (one sheet per month)."""
        lines = self._csv(EXPENSES_CSV)
        london = self.files / LONDON_EXPENSES_XLSX
        if london.is_file():
            if not any(collapse(LONDON_EXPENSES_RULE) in self.text(p) for p in self._travel_policy_paths):
                raise RecomputeError(f"no travel policy states where {LONDON_EXPENSES_XLSX} fits")
            workbook = load_workbook(london, read_only=True, data_only=True)
            try:
                for sheet in workbook.worksheets:
                    rows = list(sheet.iter_rows(values_only=True))
                    header = [str(h) for h in rows[0]]
                    for row in rows[1:]:
                        cells = dict(zip(header, row, strict=True))
                        cells["amount"] = f"{Decimal(str(cells['amount'])):.2f}"
                        lines.append({k: str(v) for k, v in cells.items()})
            finally:
                workbook.close()
        return lines

    @property
    def _travel_policy_paths(self) -> list[str]:
        return [
            p.relative_to(self.files).as_posix() for p in sorted((self.files / "policies").glob("travel_policy*.pdf"))
        ]

    @cached_property
    def fx(self) -> dict[tuple[str, str], Decimal]:
        return {(row["month"], row["currency"]): Decimal(row["usd_per_unit"]) for row in self._csv(FX_CSV)}

    def usd(self, expense: dict[str, str]) -> Decimal:
        """Exact USD value at the FX rate of the expense month."""
        amount, currency, month = Decimal(expense["amount"]), expense["currency"], expense["date"][:7]
        if currency == "USD":
            return amount
        if (month, currency) not in self.fx:
            raise RecomputeError(f"no {currency} rate for {month}")
        return amount * self.fx[(month, currency)]

    @cached_property
    def budgets(self) -> dict[tuple[str, str], Decimal]:
        """(project code, quarter) -> USD; a 'Budget (USD k)' sheet is in thousands."""
        workbook = load_workbook(self.files / BUDGETS_XLSX, read_only=True, data_only=True)
        try:
            rows = list(workbook.worksheets[0].iter_rows(values_only=True))
        finally:
            workbook.close()
        title = str(rows[0][0])
        scale = {"Budget (USD)": Decimal(1), "Budget (USD k)": Decimal(1000)}.get(title)
        if scale is None:
            raise RecomputeError(f"unknown budget unit {title!r}")
        header = list(rows[1])
        out = {}
        for row in rows[2:]:
            cells = dict(zip(header, row, strict=True))
            for quarter in ("Q1", "Q2", "Q3", "Q4"):
                out[(str(cells["Project code"]), quarter)] = Decimal(str(cells[quarter])) * scale
        return out

    @cached_property
    def travel_policies(self) -> list[tuple[date, Decimal, Decimal]]:
        """(effective from, per-diem cap, conference cap) of every travel policy edition, oldest first."""
        out = []
        for path in sorted((self.files / "policies").glob("travel_policy*.pdf")):
            rel = path.relative_to(self.files).as_posix()
            text = self.text(rel)
            for rule in (TRAVEL_DATE_RULE, TRAVEL_FX_RULE, TRAVEL_CLAIM_RULE):
                _require(text, rule, rel)
            effective = date.fromisoformat(_search(EFFECTIVE_RE, text, f"effective date in {rel}")["date"])
            per_diem = Decimal(_search(PER_DIEM_RE, text, f"per-diem cap in {rel}")["cap"])
            conference = Decimal(_search(CONFERENCE_RE, text, f"conference cap in {rel}")["cap"])
            out.append((effective, per_diem, conference))
        if len(out) < 2:
            raise RecomputeError("fewer than two travel policy editions")
        return sorted(out)

    def policy_on(self, day: date) -> tuple[date, Decimal, Decimal]:
        """The edition with the latest effective date on or before `day`."""
        in_force = [p for p in self.travel_policies if p[0] <= day]
        if not in_force:
            raise RecomputeError(f"no travel policy in force on {day}")
        return in_force[-1]

    # minutes, reports, wiki, charts ----------------------------------------------------------------------------

    def review_decisions(self, month: str) -> list[tuple[str, str, str, str]]:
        """(project reference, run id, benchmark, metric) of the model-review minutes dated in `month`."""
        found = []
        for path in sorted((self.files / "meetings").glob("*.docx")):
            document = Document(str(path))
            if "model review" not in document.paragraphs[0].text.lower():
                continue
            day = next(p.text.removeprefix("Date: ") for p in document.paragraphs if p.text.startswith("Date: "))
            if day[:7] != month:
                continue
            for table in _docx_tables(document):
                if "Release checkpoint (run)" not in table[0]:
                    continue
                for row in table[1:]:
                    cells = dict(zip(table[0], row, strict=True))
                    benchmark, _, metric = cells["Headline benchmark"].partition(" (")
                    project = cells["Project"].split(" (")[0]
                    found.append((project, cells["Release checkpoint (run)"], benchmark, metric.rstrip(")")))
            for paragraph in document.paragraphs:
                if match := DECISION_RE.search(paragraph.text):
                    found.append((match["project"], match["run"], match["benchmark"], match["metric"]))
        return found

    def report(self, team: str, quarter: str) -> Report:
        """The quarterly report (document or slide deck) of `team` for `quarter`, found by its title."""
        title = f"{team} team - quarterly report, {quarter} 2026"
        for path in sorted((self.files / "reports").glob("*.docx")):
            document = Document(str(path))
            if document.paragraphs[0].text == title:
                return Report([p.text for p in document.paragraphs], _docx_tables(document))
        for path in sorted((self.files / "reports").glob("*.pptx")):
            report = _pptx_report(path)
            if report.paragraphs and report.paragraphs[0] == title:
                return report
        raise RecomputeError(f"no report titled {title!r}")

    def report_spend(self, team: str, quarter: str) -> dict[str, Decimal]:
        """'<Month> 2026' -> preliminary GPU spend of the report's GPU spend table."""
        for table in self.report(team, quarter).tables:
            if table[0] == ["Month", "GPU spend (USD, preliminary)"]:
                return {month: Decimal(value.replace(",", "")) for month, value in table[1:]}
        raise RecomputeError(f"no GPU spend table in the {quarter} report of {team}")

    @cached_property
    def charts(self) -> dict[str, Any]:
        return json.loads((self.root / CHARTS_JSON).read_text(encoding="utf-8"))

    def chart_spend(self, team: str, month: str) -> Decimal:
        entry = self.charts["monthly_gpu_spend_by_team"]
        series = next(s for s in entry["series"] if s["team"] == team)
        return Decimal(series["values"][entry["months"].index(month)])

    def team_spend(self, team: str, month: str) -> Decimal:
        """GPU spend of the team's projects (project index) in a month: billable runs by start month, in cents."""
        codes = [row["Code"] for row in self.projects if row["Team"] == team]
        rows = [r for r in self.runs([month], statuses=self.billable_statuses) if r.project_code in codes]
        return cents(self.cost(rows))


# ------------------------------------------------------------------------------------------- answerable templates


def _a1(c: Corpus, p: dict[str, Any]) -> Decimal:
    code = c.project(p["project"])["Code"]
    return cents(c.cost(c.runs(p["months"], project=code, statuses=[p["status"]])))


def _a2(c: Corpus, p: dict[str, Any]) -> int:
    team = c.project(p["project"])["Team"]  # the question names the team only through a project (project index)
    return len(c.runs(quarter_months(p["quarter"]), owners=c.members(team), statuses=[p["status"]]))


def _a3(c: Corpus, p: dict[str, Any]) -> Decimal:
    code = c.project(p["project"])["Code"]
    spend = c.cost(c.runs(quarter_months(p["quarter"]), project=code, statuses=c.billable_statuses))
    return cents(c.budgets[(code, p["quarter"])] - spend)


def _a4(c: Corpus, p: dict[str, Any]) -> int | list[str]:
    threshold = c.approval_threshold
    ids = [
        r.run_id
        for r in c.runs(p["months"])
        if r.gpu_hours is not None and r.gpu_hours > threshold and not r.approval_id
    ]
    return ids if p["variant"] == "list" else len(ids)


def _a5(c: Corpus, p: dict[str, Any]) -> Decimal:
    code = c.project(p["project"])["Code"]
    chosen = [d for d in c.review_decisions(p["review_month"]) if c.project(d[0])["Code"] == code]
    if len(chosen) != 1:
        raise RecomputeError(f"{len(chosen)} decisions for {code} in the {p['review_month']} model review")
    _, run_id, benchmark, metric = chosen[0]
    rows = c.sql("SELECT metric, value FROM eval_results WHERE run_id = ? AND benchmark = ?", [run_id, benchmark])
    if len(rows) != 1 or rows[0][0] != metric:
        raise RecomputeError(f"eval_results has {rows} for {run_id} on {benchmark} ({metric})")
    return Decimal(str(rows[0][1]))


def _a6(c: Corpus, p: dict[str, Any]) -> Decimal:
    lines = [
        e
        for e in c.expenses
        if c.directory_teams[e["person_id"]] == p["team"]
        and e["category"] == p["category"]
        and e["date"][:7] in p["months"]
    ]
    return cents(sum((c.usd(e) for e in lines), Decimal(0)))


def _a7(c: Corpus, p: dict[str, Any]) -> Decimal:
    team, month = p["team"], p["month"]
    chart = c.chart_spend(team, month)
    from_runs = c.team_spend(team, month)
    if from_runs != chart:  # the chart data must agree with an independent computation from the runs
        raise RecomputeError(f"chart value {chart} for {team} {month} differs from the runs database ({from_runs})")
    reported = c.report_spend(team, p["quarter"])[f"{MONTHS[int(month[5:]) - 1]} 2026"]
    return chart - reported


def _a8(c: Corpus, p: dict[str, Any]) -> int | list[str]:
    prefix = CLAIM_PREFIXES[p["kind"]]
    cap_index = 1 if p["kind"] == "per_diem" else 2
    over = [
        e["expense_id"]
        for e in c.expenses
        if e["description"].startswith(prefix)
        and e["date"][:7] in p["months"]
        and c.usd(e) > c.policy_on(date.fromisoformat(e["date"]))[cap_index]
    ]
    return over if p["variant"] == "list" else len(over)


def _a9(c: Corpus, p: dict[str, Any]) -> int:
    lead = c.person_id(c.project(p["project"])["Lead"])
    return len(c.runs(quarter_months(p["quarter"]), owners=[lead], statuses=["completed"]))


RECOMPUTE: dict[str, Callable[[Corpus, dict[str, Any]], Any]] = {
    "A1": _a1,
    "A2": _a2,
    "A3": _a3,
    "A4": _a4,
    "A5": _a5,
    "A6": _a6,
    "A7": _a7,
    "A8": _a8,
    "A9": _a9,
}


# --------------------------------------------------------------------------------------------- abstain checks

MEASURE_WORDS = {
    "energy": ("energy", "kwh"),
    "carbon": ("carbon", "co2", "emission"),
    "utilisation": ("utilisation", "utilization"),
    "memory": ("memory",),
    "storage": ("storage",),
    "salary": ("salary", "salaries", "compensation"),
}


def _project_absent(c: Corpus, name: str) -> str | None:
    if any(name.lower() == row["Official name"].lower() for row in c.projects):
        return f"{name} is in the project index"
    if name.lower() in c.all_text:
        return f"{name} is mentioned in the corpus"
    return None


def _conflicting_values(c: Corpus, p: dict[str, Any]) -> tuple[str | None, str | None]:
    """The fact as stated by the team wiki page and by the team's Q3 report."""
    if p["kind"] == "headcount":
        team = p["team"]
        wiki = HEADCOUNT_RE.search(c.raw_text(f"wiki/teams/{team.lower()}.md"))
        report = next((m for para in c.report(team, "Q3").paragraphs if (m := HEADCOUNT_RE.search(para))), None)
        return (wiki and wiki[1]), (report and report[1])
    project = c.project(p["project"])
    code, name, team = project["Code"], project["Official name"], project["Team"]
    wiki_rows = _markdown_table(c.raw_text(f"wiki/teams/{team.lower()}.md"), "Code")
    wiki = next((r["Start date"] for r in wiki_rows if r["Code"] == code), None)
    report = None
    for table in c.report(team, "Q3").tables:
        if "Start date" in table[0]:
            for cells in (dict(zip(table[0], values, strict=True)) for values in table[1:]):
                if cells["Project"] in (name, f"{code} ({name})"):
                    report = cells["Start date"]
    return wiki, report


def _shift_month(month: str, delta: int) -> str:
    index = int(month[:4]) * 12 + int(month[5:7]) - 1 + delta
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _anchor_months(c: Corpus, anchor: str) -> list[str]:
    """The months an out-of-range period names, resolved from the run records for the relative anchors."""
    first, last = c.run_months
    if anchor == "end_of_2025":
        return ["2025-12"]
    if anchor == "before_first_run":
        return [_shift_month(first, -1)]
    if anchor == "after_last_run":
        return [_shift_month(last, 1)]
    if anchor == "two_after_last_run":
        return [_shift_month(last, 1), _shift_month(last, 2)]
    if anchor == "quarter_after_last_run":
        quarter_start = f"{last[:5]}{3 * ((int(last[5:7]) - 1) // 3) + 1:02d}"
        return [_shift_month(quarter_start, d) for d in (3, 4, 5)]
    raise RecomputeError(f"unknown period anchor {anchor!r}")


def _covered(c: Corpus, kind: str, month: str, p: dict[str, Any]) -> bool:
    """Whether the files hold the asked value for one month."""
    if kind == "fx":
        return (month, p["currency"]) in c.fx
    if kind == "rate":
        return month >= c.rates[p["gpu_type"]][0][0].isoformat()[:7]
    if kind == "spend":
        return month in c.charts["monthly_gpu_spend_by_team"]["months"] or bool(c.runs([month]))
    return month[:4] in c.text(BUDGETS_XLSX)  # budget: the sheet covers the quarters of the years it names


def _out_of_range(c: Corpus, p: dict[str, Any]) -> str | None:
    """None if every month of the period lies outside what the files cover (a partly covered period is answerable)."""
    months = _anchor_months(c, p["anchor"])
    if months != p["months"]:
        return f"{p['anchor']} resolves to {months}, not {p['months']}"
    if p["kind"] == "spend" and not any(row["Team"] == p["team"] for row in c.projects):
        return f"unknown team {p['team']}"
    if p["kind"] == "budget":
        c.project(p["project"])  # the project must exist
    covered = [m for m in months if _covered(c, p["kind"], m, p)]
    return f"the files cover {covered}" if covered else None


def check_abstain(c: Corpus, template: str, p: dict[str, Any]) -> str | None:
    """None if the files support the abstention, else what contradicts it."""
    if template == "U1":
        if p["kind"] == "project":
            return _project_absent(c, p["project"])
        found = [word for word in MEASURE_WORDS[p["measure"]] if word in c.all_text]
        return f"the corpus mentions {found}" if found else None
    if template == "U2":
        wiki, report = _conflicting_values(c, p)
        if wiki is None or report is None or wiki == report:
            return f"no conflict: wiki {wiki!r}, Q3 report {report!r}"
        return None
    if template == "U3":
        return _out_of_range(c, p)
    return f"unknown abstain template {template}"


# ---------------------------------------------------------------------------------------------------- verify


@dataclass(frozen=True)
class Mismatch:
    set_name: str
    qid: str
    template: str
    expected: str
    actual: str
    detail: str = ""

    def __str__(self) -> str:
        text = f"{self.qid} ({self.template}): expected {self.expected}, got {self.actual}"
        return f"{text} - {self.detail}" if self.detail else text


def recompute(c: Corpus, record: dict[str, Any]) -> Any:
    """The recomputed answer of one answerable gold record."""
    return RECOMPUTE[record["template"]](c, record["params"])


def agrees(answer: dict[str, Any], actual: Any) -> bool:
    """Counts exactly, other numbers within 0.005, lists as sets (without duplicates)."""
    if answer["type"] == "list":
        return isinstance(actual, list) and len(actual) == len(set(actual)) and set(actual) == set(answer["value"])
    if answer["type"] != "number":
        return False
    if answer.get("rel_tol") == 0:
        return isinstance(actual, int) and actual == answer["value"]
    return isinstance(actual, Decimal) and abs(Decimal(str(answer["value"])) - actual) <= TOLERANCE


# what a recomputation raises when the files do not support it (missing rows, sentences, references)
_FAILURES = (RecomputeError, LookupError, ValueError, ArithmeticError, StopIteration, sqlite3.Error, OSError)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_set(
    set_name: str,
    corpora_dir: Path = CORPORA_DIR,
    gold_dir: Path = GOLD_DIR,
    questions_dir: Path = QUESTIONS_DIR,
) -> list[Mismatch]:
    """Recompute every gold answer of `set_name` from its rendered corpus; return the disagreements."""
    gold = _read_jsonl(Path(gold_dir) / f"{set_name}.jsonl")
    questions = _read_jsonl(Path(questions_dir) / f"{set_name}.jsonl")
    mismatches = []
    if [q["id"] for q in questions] != [g["id"] for g in gold]:
        mismatches.append(Mismatch(set_name, "*", "*", "question ids = gold ids", "different ids"))
    with Corpus(Path(corpora_dir) / set_name) as corpus:
        for record in gold:
            answer, template = record["answer"], record["template"]
            try:
                if answer["type"] == "abstain":
                    problem = check_abstain(corpus, template, record["params"])
                    if problem:
                        mismatches.append(Mismatch(set_name, record["id"], template, answer["reason"], "answerable",
                                                   problem))  # fmt: skip
                    continue
                actual = recompute(corpus, record)
            except _FAILURES as exc:  # a failed recomputation is a mismatch, reported with its cause
                mismatches.append(Mismatch(set_name, record["id"], template, json.dumps(answer.get("value", answer.get("reason"))), "error",
                                           f"{type(exc).__name__}: {exc}"))  # fmt: skip
                continue
            if not agrees(answer, actual):
                shown = json.dumps(actual if isinstance(actual, int | list) else str(actual))
                mismatches.append(Mismatch(set_name, record["id"], template, json.dumps(answer["value"]), shown))
    return mismatches
