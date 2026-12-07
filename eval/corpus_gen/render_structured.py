"""Render the record-type files of the corpus (SQLite, XLSX, CSV) from a `World`.

Every writer is deterministic: rows follow the world's list order, CSVs use `\\n` line endings, XLSX core properties
carry a fixed timestamp and the archives are normalised with `normalize_zip`.
"""

from __future__ import annotations

import csv
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import Workbook
from openpyxl.writer.excel import ExcelWriter

from eval.corpus_gen.util import FIXED_ZIP_DATE_TIME, normalize_zip
from eval.corpus_gen.world import (
    DATA_START,
    GPU_TYPES,
    LEGACY_TABLE,
    QUARTERS,
    RATE_CHANGE_DATE,
    RATE_EXCEPTION_GPU,
    Expense,
    Run,
    World,
    iso_utc,
    month_of,
)

# corpus paths, relative to <out_dir>/files/
EXPERIMENTS_DB = "data/experiments.db"
RATE_CARD_XLSX = "finance/gpu_rate_card_2026.xlsx"
BUDGETS_XLSX = "finance/budgets_2026.xlsx"
EXPENSES_CSV = "finance/expenses_2026.csv"
LONDON_EXPENSES_XLSX = "finance/expenses_london_2026.xlsx"  # multi-source scale: expenses of the London office
LONDON_OFFICE = "London"
EXPENSE_COLUMNS = ("expense_id", "person_id", "date", "category", "amount", "currency", "description")
FX_CSV = "finance/fx_monthly_2026.csv"
DIRECTORY_CSV = "hr/directory.csv"

HARD_RATE_PLACEHOLDER = "see memo"
_FIXED_TIMESTAMP = datetime(*FIXED_ZIP_DATE_TIME)

_RUN_COLUMNS = """run_id TEXT PRIMARY KEY,
    project_code TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    gpu_type TEXT NOT NULL,
    num_gpus INTEGER NOT NULL,
    start_ts TEXT NOT NULL,
    end_ts TEXT,
    {usage},
    status TEXT NOT NULL,
    approval_id TEXT{retracted}"""


def render_structured(world: World, out_dir: Path) -> list[Path]:
    """Write the SQLite database, spreadsheets and CSVs under `out_dir/files/`; return the written paths."""
    files = Path(out_dir) / "files"
    (files / LONDON_EXPENSES_XLSX).unlink(missing_ok=True)
    extra = [_write_london_expenses(world, files / LONDON_EXPENSES_XLSX)] if world.multi_source else []
    return [
        _write_experiments_db(world, files / EXPERIMENTS_DB),
        _write_rate_card(world, files / RATE_CARD_XLSX),
        _write_budgets(world, files / BUDGETS_XLSX),
        _write_csv(
            files / EXPENSES_CSV,
            EXPENSE_COLUMNS,
            (_expense_row(e) for e in world.expenses if expense_file(world, e) == EXPENSES_CSV),
        ),
        _write_csv(
            files / FX_CSV,
            ("month", "currency", "usd_per_unit"),
            ((f.month, f.currency, f"{f.usd_per_unit:.4f}") for f in world.fx_rates),
        ),
        _write_csv(
            files / DIRECTORY_CSV,
            ("person_id", "name", "email", "team", "office"),
            ((p.person_id, p.name, p.email, p.team, p.office) for p in world.people),
        ),
        *extra,
    ]


def expense_file(world: World, expense: Expense) -> str:
    """The file that records an expense: the CSV, or on a multi-source scale the London workbook for the London
    office's expenses."""
    if world.multi_source and world.person(expense.person_id).office == LONDON_OFFICE:
        return LONDON_EXPENSES_XLSX
    return EXPENSES_CSV


def _expense_row(e: Expense) -> tuple[str, ...]:
    return (e.expense_id, e.person_id, e.date.isoformat(), e.category, f"{e.amount:.2f}", e.currency, e.description)


def _write_london_expenses(world: World, path: Path) -> Path:
    """One sheet per month (`2026-01` ...) with the columns of the expense CSV; amounts as numbers."""
    workbook = Workbook()
    workbook.remove(workbook.active)
    lines = [e for e in world.expenses if expense_file(world, e) == LONDON_EXPENSES_XLSX]
    for month in sorted({month_of(e.date) for e in lines}):
        sheet = workbook.create_sheet(month)
        sheet.append(list(EXPENSE_COLUMNS))
        for e in (e for e in lines if month_of(e.date) == month):
            row: list[str | float] = list(_expense_row(e))
            row[4] = float(e.amount)
            sheet.append(row)
        for column, width in zip("ABCDEFG", (12, 10, 12, 12, 11, 9, 44), strict=True):
            sheet.column_dimensions[column].width = width
    return _save_workbook(workbook, path)


def _prepare(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    return path


def _run_row(run: Run, usage: float | None, with_retracted: bool) -> tuple:
    row = (
        run.run_id,
        run.project_code,
        run.owner_id,
        run.gpu_type,
        run.num_gpus,
        iso_utc(run.start_ts),
        None if run.end_ts is None else iso_utc(run.end_ts),
        usage,
        run.status,
        run.approval_id,
    )
    return (*row, int(run.retracted)) if with_retracted else row


def _write_experiments_db(world: World, path: Path) -> Path:
    """Tables `people`, `runs`, `eval_results`, and in hard mode `runs_legacy_janfeb` (gpu_minutes, Jan-Feb runs)."""
    hard = world.hard
    retracted = ",\n    retracted INTEGER NOT NULL" if hard else ""
    marks = ", ".join("?" * (11 if hard else 10))
    con = sqlite3.connect(_prepare(path))
    try:
        con.execute(
            "CREATE TABLE people (person_id TEXT PRIMARY KEY, name TEXT NOT NULL, team TEXT NOT NULL, "
            "role TEXT NOT NULL, email TEXT NOT NULL, start_date TEXT NOT NULL)"
        )
        con.execute(f"CREATE TABLE runs ({_RUN_COLUMNS.format(usage='gpu_hours REAL', retracted=retracted)})")
        if hard:
            columns = _RUN_COLUMNS.format(usage="gpu_minutes INTEGER", retracted=retracted)
            con.execute(f"CREATE TABLE {LEGACY_TABLE} ({columns})")
        con.execute(
            "CREATE TABLE eval_results (run_id TEXT NOT NULL, benchmark TEXT NOT NULL, metric TEXT NOT NULL, "
            "value REAL NOT NULL)"
        )
        con.executemany(
            "INSERT INTO people VALUES (?, ?, ?, ?, ?, ?)",
            [(p.person_id, p.name, p.team, p.role, p.email, p.start_date.isoformat()) for p in world.people],
        )
        current = [r for r in world.runs if world.run_source(r) == "runs"]
        con.executemany(
            f"INSERT INTO runs VALUES ({marks})",
            [_run_row(r, None if r.gpu_hours is None else float(r.gpu_hours), hard) for r in current],
        )
        if hard:
            legacy = [r for r in world.runs if world.run_source(r) == LEGACY_TABLE]
            con.executemany(
                f"INSERT INTO {LEGACY_TABLE} VALUES ({marks})", [_run_row(r, r.gpu_minutes, hard) for r in legacy]
            )
        con.executemany(
            "INSERT INTO eval_results VALUES (?, ?, ?, ?)",
            [(e.run_id, e.benchmark, e.metric, float(e.value)) for e in world.eval_results],
        )
        con.commit()
    finally:
        con.close()
    return path


def _save_workbook(workbook: Workbook, path: Path) -> Path:
    """Save with fixed document timestamps (openpyxl's `save` stamps the current time), then normalise the zip."""
    workbook.properties.creator = "Halcyon Finance"
    workbook.properties.created = _FIXED_TIMESTAMP
    workbook.properties.modified = _FIXED_TIMESTAMP
    ExcelWriter(workbook, ZipFile(_prepare(path), "w", ZIP_DEFLATED, allowZip64=True)).save()
    normalize_zip(path)
    return path


def _write_rate_card(world: World, path: Path) -> Path:
    """One sheet per rate period. Hard mode shows the H200 cell of the new period as `see memo`."""
    workbook = Workbook()
    workbook.remove(workbook.active)
    for effective in (DATA_START, RATE_CHANGE_DATE):
        sheet = workbook.create_sheet(f"From {effective.isoformat()}")
        sheet.append(["GPU type", "Effective from", "USD per GPU-hour"])
        for gpu_type in GPU_TYPES:
            value: float | str = float(world.rate(gpu_type, effective))
            if world.hard and effective == RATE_CHANGE_DATE and gpu_type == RATE_EXCEPTION_GPU:
                value = HARD_RATE_PLACEHOLDER
            sheet.append([gpu_type, effective.isoformat(), value])
        sheet.column_dimensions["A"].width = 12
        sheet.column_dimensions["B"].width = 14
        sheet.column_dimensions["C"].width = 18
    return _save_workbook(workbook, path)


def _write_budgets(world: World, path: Path) -> Path:
    """Quarterly GPU budgets per project; hard mode states them in thousands of USD."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Budgets 2026"
    sheet.append(["Budget (USD k)" if world.hard else "Budget (USD)"])
    sheet.append(["Project code", "Project", *QUARTERS])
    amounts = {(b.project_code, b.quarter): b.amount_usd for b in world.budgets}
    for project in world.projects:
        row: list[str | int | float] = [project.code, project.name]
        for quarter in QUARTERS:
            amount = amounts[(project.code, quarter)]
            row.append(float(amount / Decimal(1000)) if world.hard else int(amount))
        sheet.append(row)
    sheet.column_dimensions["A"].width = 14
    sheet.column_dimensions["B"].width = 28
    return _save_workbook(workbook, path)


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> Path:
    with _prepare(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path
