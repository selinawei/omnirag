import csv
import hashlib
import json
import re
import sqlite3
import zipfile
from datetime import UTC, date, datetime
from decimal import Decimal

import openpyxl
import pytest

from eval.corpus_gen import build_world, render_structured
from eval.corpus_gen.render_structured import (
    BUDGETS_XLSX,
    DIRECTORY_CSV,
    EXPENSES_CSV,
    EXPERIMENTS_DB,
    FX_CSV,
    RATE_CARD_XLSX,
)
from eval.corpus_gen.util import FIXED_ZIP_DATE_TIME, normalize_zip
from eval.corpus_gen.world import (
    APPROVAL_THRESHOLD_GPU_HOURS,
    BILLABLE_STATUSES,
    GPU_TYPES,
    HARD_RETRACTED,
    LAST_WEEK_START,
    LEGACY_TABLE,
    LEGACY_TABLE_END,
    MODEL_REVIEWS,
    RATE_CHANGE_DATE,
    RUNS_START,
    TEAMS,
    cents,
    quarter_of,
)

CORE_SEEDS = [(101, "easy"), (202, "hard"), (303, "hard")]  # core_easy, core_hard, dev (Task 7)
END_OF_DATA = datetime(2026, 10, 31, 23, 59, 59, tzinfo=UTC)


@pytest.fixture(scope="module")
def easy():
    return build_world(101, "easy")


@pytest.fixture(scope="module")
def hard():
    return build_world(202, "hard")


@pytest.fixture(scope="module")
def easy_files(easy, tmp_path_factory):
    out = tmp_path_factory.mktemp("easy")
    render_structured(easy, out)
    return out / "files"


@pytest.fixture(scope="module")
def hard_files(hard, tmp_path_factory):
    out = tmp_path_factory.mktemp("hard")
    render_structured(hard, out)
    return out / "files"


def file_hashes(root):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


def counted_completed(world):
    return [r for r in world.counted_runs() if r.status == "completed"]


# determinism ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("seed", "difficulty"), CORE_SEEDS)
def test_same_seed_gives_identical_world_json(seed, difficulty):
    text = build_world(seed, difficulty).to_json()
    assert text == build_world(seed, difficulty).to_json()
    data = json.loads(text)
    assert data["org_name"] == "Halcyon Applied AI Lab"
    assert len(data["runs"]) == {"easy": 900, "hard": 1500}[difficulty]


def test_different_seeds_give_different_worlds():
    assert build_world(101, "easy").to_json() != build_world(102, "easy").to_json()
    assert build_world(202, "hard").to_json() != build_world(303, "hard").to_json()


@pytest.mark.parametrize(("seed", "difficulty"), [(101, "easy"), (202, "hard")])
def test_same_seed_gives_identical_file_bytes(seed, difficulty, tmp_path):
    written = render_structured(build_world(seed, difficulty), tmp_path / "a")
    render_structured(build_world(seed, difficulty), tmp_path / "b")
    first, second = file_hashes(tmp_path / "a"), file_hashes(tmp_path / "b")
    assert first == second
    assert sorted(first) == sorted(p.relative_to(tmp_path / "a").as_posix() for p in written)
    assert len(written) == 6
    # two renders in the same second cannot reveal a clock leak, so check the stamped values directly
    for name in (RATE_CARD_XLSX, BUDGETS_XLSX):
        with zipfile.ZipFile(tmp_path / "a" / "files" / name) as archive:
            assert {info.date_time for info in archive.infolist()} == {FIXED_ZIP_DATE_TIME}
            core = archive.read("docProps/core.xml").decode()
        stamps = re.findall(r"<dcterms:(created|modified)[^>]*>([^<]*)</dcterms:\1>", core)
        assert sorted(stamps) == [("created", "2026-01-01T00:00:00Z"), ("modified", "2026-01-01T00:00:00Z")]


def test_rendering_overwrites_previous_output(easy, tmp_path):
    render_structured(build_world(303, "hard"), tmp_path)
    render_structured(easy, tmp_path / "fresh")
    render_structured(easy, tmp_path)
    assert file_hashes(tmp_path / "files") == file_hashes(tmp_path / "fresh" / "files")


def test_normalize_zip_fixes_timestamps_and_keeps_order(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(zipfile.ZipInfo("b.xml", date_time=(2030, 5, 6, 7, 8, 10)), "<b/>")
        archive.writestr(zipfile.ZipInfo("a.xml", date_time=(1999, 1, 2, 3, 4, 6)), "<a/>" * 50)
    normalize_zip(path)
    with zipfile.ZipFile(path) as archive:
        assert [i.filename for i in archive.infolist()] == ["b.xml", "a.xml"]
        assert {i.date_time for i in archive.infolist()} == {FIXED_ZIP_DATE_TIME}
        assert archive.read("a.xml") == b"<a/>" * 50
    once = path.read_bytes()
    normalize_zip(path)
    assert path.read_bytes() == once


def test_unknown_difficulty_is_rejected():
    with pytest.raises(ValueError, match="difficulty"):
        build_world(1, "medium")


# pricing ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("world_name", ["easy", "hard"])
def test_h200_keeps_january_rate_while_others_change(world_name, request):
    world = request.getfixturevalue(world_name)
    before, after = date(2026, 7, 31), RATE_CHANGE_DATE
    for gpu_type in GPU_TYPES:
        assert world.rate(gpu_type, date(2026, 1, 1)) == world.rate(gpu_type, before)
        if gpu_type == "H200":
            assert world.rate(gpu_type, after) == world.rate(gpu_type, before)
        else:
            assert world.rate(gpu_type, after) != world.rate(gpu_type, before)


def test_run_cost_uses_start_date_rate_and_totals_round_once(easy):
    runs = [r for r in counted_completed(easy) if r.gpu_type == "A100-80G"][:40]
    for run in runs:
        assert easy.run_cost(run) == run.gpu_hours * easy.rate("A100-80G", run.start_ts.date())
    exact = sum(easy.run_cost(r) for r in runs)
    assert easy.gpu_cost(runs) == exact.quantize(Decimal("0.01"))
    assert easy.gpu_cost(runs) == cents(exact)
    running = next(r for r in easy.runs if r.status == "running")
    with pytest.raises(ValueError, match="running"):
        easy.run_cost(running)


# runs -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("world_name", ["easy", "hard"])
def test_gpu_hours_equal_gpus_times_duration(world_name, request):
    world = request.getfixturevalue(world_name)
    for run in world.runs:
        assert run.start_ts >= datetime.combine(RUNS_START, datetime.min.time(), UTC)
        if run.status == "running":
            assert run.start_ts.date() >= LAST_WEEK_START
            assert run.end_ts is None and run.gpu_hours is None
            continue
        assert run.end_ts <= END_OF_DATA
        assert (run.end_ts.year, run.end_ts.month) == (run.start_ts.year, run.start_ts.month)
        exact = run.num_gpus * Decimal(int((run.end_ts - run.start_ts).total_seconds())) / 3600
        assert exact == exact.quantize(Decimal("0.01")) == run.gpu_hours
        assert run.num_gpus in (1, 2, 4, 8)
    assert {r.status for r in world.runs} == {"completed", "failed", "cancelled", "running"}


@pytest.mark.parametrize(("seed", "difficulty"), CORE_SEEDS)
def test_percentage_metrics_stay_valid(seed, difficulty):
    world = build_world(seed, difficulty)
    percent = [e.value for e in world.eval_results if e.metric != "latency_ms"]
    assert percent and all(Decimal(0) < v <= Decimal(100) for v in percent)


@pytest.mark.parametrize("world_name", ["easy", "hard"])
def test_approval_ids_only_above_threshold_with_seeded_violations(world_name, request):
    world = request.getfixturevalue(world_name)
    threshold = Decimal(APPROVAL_THRESHOLD_GPU_HOURS)
    approved = [r for r in world.runs if r.approval_id is not None]
    assert approved and all(r.gpu_hours > threshold for r in approved)
    assert len({r.approval_id for r in approved}) == len(approved)
    violations = [r for r in world.runs if r.gpu_hours is not None and r.gpu_hours > threshold and not r.approval_id]
    assert 3 <= len(violations) <= 8
    assert not any(r.retracted for r in violations)


@pytest.mark.parametrize("seed", [202, 303])
def test_hard_mode_violations_need_the_legacy_table(seed, tmp_path):
    world = build_world(seed, "hard")
    render_structured(world, tmp_path)
    with sqlite3.connect(tmp_path / "files" / EXPERIMENTS_DB) as con:
        in_runs = con.execute("SELECT count(*) FROM runs WHERE gpu_hours > 512 AND approval_id IS NULL").fetchone()[0]
        in_legacy = con.execute(
            f"SELECT count(*) FROM {LEGACY_TABLE} WHERE gpu_minutes / 60.0 > 512 AND approval_id IS NULL"
        ).fetchone()[0]
    expected = sum(r.gpu_hours is not None and r.gpu_hours > 512 and r.approval_id is None for r in world.runs)
    assert in_runs + in_legacy == expected
    assert in_runs != in_runs + in_legacy
    assert 1 <= in_legacy <= expected // 2


def test_hard_mode_has_decoys_retracted_runs_and_legacy_table(hard, hard_files):
    decoys = [p for p in hard.projects if p.is_decoy]
    assert len(decoys) == 2
    for decoy in decoys:
        real = hard.project(decoy.decoy_of)
        word = real.name.split()[0]
        assert decoy.name.split()[0] == word and decoy.team != real.team
        assert word.upper() in decoy.code
    retracted = [r for r in hard.runs if r.retracted]
    assert len(retracted) == HARD_RETRACTED
    assert 0.02 <= len(retracted) / len(counted_completed(hard)) <= 0.04
    for dup in retracted:
        original = hard.run(dup.duplicate_of)
        assert dup.status == "completed" and not original.retracted
        assert (dup.project_code, dup.owner_id, dup.gpu_type, dup.start_ts, dup.end_ts, dup.gpu_hours) == (
            original.project_code,
            original.owner_id,
            original.gpu_type,
            original.start_ts,
            original.end_ts,
            original.gpu_hours,
        )
        assert [(e.benchmark, e.value) for e in hard.evals_of(dup.run_id)] == [
            (e.benchmark, e.value) for e in hard.evals_of(original.run_id)
        ]
    with sqlite3.connect(hard_files / EXPERIMENTS_DB) as con:
        assert con.execute("SELECT min(start_ts) FROM runs").fetchone()[0] >= LEGACY_TABLE_END.isoformat()
        assert con.execute(f"SELECT max(start_ts) FROM {LEGACY_TABLE}").fetchone()[0] < LEGACY_TABLE_END.isoformat()
        legacy_columns = [row[1] for row in con.execute(f"PRAGMA table_info({LEGACY_TABLE})")]
        run_columns = [row[1] for row in con.execute("PRAGMA table_info(runs)")]
        assert legacy_columns == [c if c != "gpu_hours" else "gpu_minutes" for c in run_columns]
        assert "retracted" in run_columns
        rows = con.execute(f"SELECT run_id, gpu_minutes, retracted FROM {LEGACY_TABLE}").fetchall()
        assert rows
        for run_id, minutes, flag in rows:
            run = hard.run(run_id)
            assert Decimal(minutes) == run.gpu_hours * 60 and flag == int(run.retracted)
        assert con.execute("SELECT sum(retracted) FROM runs").fetchone()[0] + con.execute(
            f"SELECT sum(retracted) FROM {LEGACY_TABLE}"
        ).fetchone()[0] == len(retracted)


def test_easy_mode_has_no_decoys_retracted_runs_or_legacy_table(easy, easy_files):
    assert not any(p.is_decoy for p in easy.projects)
    assert len(easy.projects) == 10
    assert not any(r.retracted for r in easy.runs)
    assert any(r.start_ts.date() < LEGACY_TABLE_END for r in easy.runs)
    with sqlite3.connect(easy_files / EXPERIMENTS_DB) as con:
        tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert tables == {"people", "runs", "eval_results"}
        assert "retracted" not in [row[1] for row in con.execute("PRAGMA table_info(runs)")]


def test_projects_teams_and_people(easy, hard):
    for world in (easy, hard):
        assert 26 <= len(world.people) <= 30
        assert len({p.email for p in world.people}) == len(world.people)
        assert all(p.email == f"{p.first_name}.{p.last_name}@halcyon.example".lower() for p in world.people)
        real = world.real_projects()
        assert len(real) == 10
        assert all(2 <= sum(p.team == t for p in real) <= 3 for t in TEAMS)
        assert all(2 <= len(p.aliases) <= 3 for p in real)
        assert all(world.person(p.lead_id).team == p.team for p in world.projects)
        assert [p.status for p in real].count("on hold") == 1
        held = next(p for p in real if p.status == "on hold")
        assert not any(r.project_code == held.code and r.start_ts.month >= 10 for r in world.runs)


# rendered files ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("world_name", "files_name"), [("easy", "easy_files"), ("hard", "hard_files")])
def test_sqlite_row_counts_and_values_match_world(world_name, files_name, request):
    world, files = request.getfixturevalue(world_name), request.getfixturevalue(files_name)
    with sqlite3.connect(files / EXPERIMENTS_DB) as con:
        tables = ["runs", LEGACY_TABLE] if world.hard else ["runs"]
        run_rows = sum(con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables)
        assert run_rows == len(world.runs)
        assert con.execute("SELECT count(*) FROM people").fetchone()[0] == len(world.people)
        assert con.execute("SELECT count(*) FROM eval_results").fetchone()[0] == len(world.eval_results)
        sample = next(r for r in world.runs if world.run_table(r) == "runs" and r.approval_id)
        row = con.execute(
            "SELECT project_code, owner_id, gpu_type, num_gpus, start_ts, gpu_hours, status, approval_id FROM runs "
            "WHERE run_id = ?",
            (sample.run_id,),
        ).fetchone()
        assert row == (
            sample.project_code,
            sample.owner_id,
            sample.gpu_type,
            sample.num_gpus,
            sample.start_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            float(sample.gpu_hours),
            sample.status,
            sample.approval_id,
        )
        running = con.execute("SELECT end_ts, gpu_hours FROM runs WHERE status = 'running'").fetchall()
        assert running and set(running) == {(None, None)}
        person = world.people[0]
        assert con.execute(
            "SELECT name, team, role, email FROM people WHERE person_id = ?", (person.person_id,)
        ).fetchone() == (
            person.name,
            person.team,
            person.role,
            person.email,
        )


def test_rate_card_lists_both_periods(easy, hard, easy_files, hard_files):
    for world, files in ((easy, easy_files), (hard, hard_files)):
        book = openpyxl.load_workbook(files / RATE_CARD_XLSX)
        assert book.sheetnames == ["From 2026-01-01", "From 2026-08-01"]
        for sheet_name, effective in zip(book.sheetnames, (date(2026, 1, 1), RATE_CHANGE_DATE), strict=True):
            rows = list(book[sheet_name].iter_rows(values_only=True))
            assert rows[0] == ("GPU type", "Effective from", "USD per GPU-hour")
            for gpu_type, effective_text, value in rows[1:]:
                assert effective_text == effective.isoformat()
                if world.hard and effective == RATE_CHANGE_DATE and gpu_type == "H200":
                    assert value == "see memo"
                else:
                    assert Decimal(str(value)) == world.rate(gpu_type, effective)


def test_budgets_sheet_units(easy, hard, easy_files, hard_files):
    for world, files, header, scale in (
        (easy, easy_files, "Budget (USD)", Decimal(1)),
        (hard, hard_files, "Budget (USD k)", Decimal(1000)),
    ):
        rows = list(openpyxl.load_workbook(files / BUDGETS_XLSX).active.iter_rows(values_only=True))
        assert rows[0][0] == header
        assert rows[1] == ("Project code", "Project", "Q1", "Q2", "Q3", "Q4")
        assert len(rows) - 2 == len(world.projects)
        budgets = {(b.project_code, b.quarter): b.amount_usd for b in world.budgets}
        for code, _, *values in rows[2:]:
            for quarter, value in zip(("Q1", "Q2", "Q3", "Q4"), values, strict=True):
                assert Decimal(str(value)) * scale == budgets[(code, quarter)]


def test_csv_files_match_world(easy, easy_files):
    with (easy_files / EXPENSES_CSV).open(encoding="utf-8", newline="") as handle:
        expenses = list(csv.DictReader(handle))
    assert len(expenses) == len(easy.expenses) == 400
    for row, expense in zip(expenses, easy.expenses, strict=True):
        assert (row["expense_id"], row["person_id"], row["date"], row["category"], row["currency"]) == (
            expense.expense_id,
            expense.person_id,
            expense.date.isoformat(),
            expense.category,
            expense.currency,
        )
        assert Decimal(row["amount"]) == expense.amount
    with (easy_files / FX_CSV).open(encoding="utf-8", newline="") as handle:
        fx_rows = list(csv.DictReader(handle))
    assert len(fx_rows) == 20
    assert all(easy.fx(r["month"], r["currency"]) == Decimal(r["usd_per_unit"]) for r in fx_rows)
    with (easy_files / DIRECTORY_CSV).open(encoding="utf-8", newline="") as handle:
        directory = list(csv.DictReader(handle))
    assert list(directory[0]) == ["person_id", "name", "email", "team", "office"]
    assert [(r["person_id"], r["office"]) for r in directory] == [(p.person_id, p.office) for p in easy.people]


# facts for questions ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("seed", "difficulty"), CORE_SEEDS)
def test_conflicting_facts(seed, difficulty):
    world = build_world(seed, difficulty)
    assert len(world.conflicts) >= 3
    subjects = [c.subject for c in world.conflicts]
    assert len(set(subjects)) == len(subjects)
    for conflict in world.conflicts:
        first, second = conflict.statements
        assert first.value != second.value and first.source != second.source
        assert first.date.isocalendar()[:2] == second.date.isocalendar()[:2]
        if conflict.attribute == "planned_headcount_2027":
            assert world.team(conflict.subject).planned_headcount_2027 is None
        else:
            assert conflict.attribute == "start_date"
            assert world.project(conflict.subject).start_date is None
            first_run = min(r.start_ts.date() for r in world.runs if r.project_code == conflict.subject)
            assert all(date.fromisoformat(s.value) < first_run for s in conflict.statements)
    assert sum(t.planned_headcount_2027 is None for t in world.teams) == 2


@pytest.mark.parametrize(("seed", "difficulty"), CORE_SEEDS)
def test_travel_expenses_straddle_both_policy_versions(seed, difficulty):
    world = build_world(seed, difficulty)
    low, high = sorted(p.per_diem_cap_usd for p in world.travel_policies)
    for version in ("v1", "v2"):
        per_diem = [
            e for e in world.expenses if e.kind == "per_diem" and world.travel_policy_on(e.date).version == version
        ]
        cap = next(p.per_diem_cap_usd for p in world.travel_policies if p.version == version)
        usd = [world.expense_usd(e) for e in per_diem]
        assert any(u > cap for u in usd) and any(u < cap for u in usd)
        assert any(low < u < high for u in usd)  # wrong version -> wrong answer
        assert all("Per diem" in e.description for e in per_diem)
    for expense in world.expenses:
        if expense.kind in ("per_diem", "registration"):
            caps = [
                p.per_diem_cap_usd if expense.kind == "per_diem" else p.conference_cap_usd
                for p in world.travel_policies
            ]
            assert all(abs(world.expense_usd(expense) - cap) > Decimal("0.03") * cap for cap in caps)
    assert {e.currency for e in world.expenses} == {"USD", "EUR", "GBP"}
    assert {e.category for e in world.expenses} == {"travel", "conference", "hardware", "software"}


@pytest.mark.parametrize(("seed", "difficulty"), CORE_SEEDS)
def test_world_supports_answerable_templates(seed, difficulty):
    world = build_world(seed, difficulty)
    done = counted_completed(world)
    team_of = {p.person_id: p.team for p in world.people}
    for project in world.real_projects():
        mine = [r for r in done if r.project_code == project.code]
        aug_sep = [r for r in mine if date(2026, 8, 1) <= r.start_ts.date() <= date(2026, 9, 30)]
        assert any(r.gpu_type == "H200" for r in aug_sep)  # A1: the exception matters
        assert any(r.gpu_type != "H200" for r in aug_sep)  # A1: the new rates matter
        assert any(date(2026, 6, 1) <= r.start_ts.date() <= date(2026, 7, 31) for r in mine)
        for quarter in ("Q1", "Q2", "Q3"):
            assert sum(quarter_of(r.start_ts.date()) == quarter for r in mine) >= 5
            lead_runs = [r for r in done if r.owner_id == project.lead_id and quarter_of(r.start_ts.date()) == quarter]
            assert len(lead_runs) >= 2  # A9
    for team in TEAMS:  # A2
        for quarter in ("Q1", "Q2", "Q3"):
            assert any(
                r.status == "failed" and team_of[r.owner_id] == team and quarter_of(r.start_ts.date()) == quarter
                for r in world.counted_runs()
            )
    q3_left = []  # A3
    for project in world.real_projects():
        budget = next(b.amount_usd for b in world.budgets if b.project_code == project.code and b.quarter == "Q3")
        spend = world.gpu_cost(
            r
            for r in world.counted_runs()
            if r.project_code == project.code
            and r.status in BILLABLE_STATUSES
            and quarter_of(r.start_ts.date()) == "Q3"
        )
        q3_left.append(budget - spend)
    assert min(q3_left) < 0 < max(q3_left)
    assert len(world.budgets) == 4 * len(world.projects)
    for meeting, _, count in MODEL_REVIEWS:  # A5
        decisions = [d for d in world.decisions if d.meeting == meeting]
        assert len(decisions) == count and len({d.project_code for d in decisions}) == count
        for decision in decisions:
            run = world.run(decision.run_id)
            assert run.status == "completed" and not run.retracted and run.end_ts.date() < decision.meeting_date
            assert world.eval_value(run.run_id, decision.benchmark) > 0
    teams_with_conference = {
        team_of[e.person_id] for e in world.expenses if e.category == "conference" and e.date.month in (7, 8)
    }
    assert len(teams_with_conference) >= 2  # A6
    for report in world.quarterly_reports:  # A7
        for month, figure in report.gpu_spend_reported_usd.items():
            assert 0 < figure < world.team_gpu_spend(report.team, month)
        assert report.headcount == len(world.team_members(report.team))
