"""Questions and gold answers of the evaluation sets, generated from a `World`.

Templates A1-A9 are answerable. Each needs at least two corpus files and has an easy phrasing (official names,
explicit filters) and a hard phrasing (aliases, colloquial wording, implicit filters). Templates U1-U3 are
unanswerable; their gold answer is to abstain, with the reason `not_in_data`, `conflict` or `out_of_range`.

Gold values come from the `World` helpers and follow the conventions in `world.py`: UTC, start-date pricing, billable
statuses, retracted runs never counted, Decimal sums rounded half-up to cents once. `recompute.py` reaches the same
values from the rendered files alone. It uses the `params` of each gold record, which hold the question's parameters
exactly as the text states them: an alias stays an alias, and a team named through its lead stays the lead's name.

Records:

- question `{id, set, corpus, question}`;
- gold `{id, template, difficulty, answer, evidence, recompute, note, params}`, where `difficulty` is the phrasing of
  the question (in the dev set half of the questions use the easy phrasing on the hard corpus).

Sampling is seeded per set, and nothing here iterates over a `set`, so the output is byte-stable across processes.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from eval.corpus_gen.render_docs import (
    COMPUTE_POLICY_PDF,
    PRICING_MEMO_PDF,
    PROJECT_INDEX_MD,
    SPEND_CHART_PNG,
    burst_statement_path,
    minutes_path,
    travel_policy_path,
    weekly_note_path,
)
from eval.corpus_gen.render_structured import (
    BUDGETS_XLSX,
    DIRECTORY_CSV,
    EXPENSES_CSV,
    EXPERIMENTS_DB,
    FX_CSV,
    LONDON_EXPENSES_XLSX,
    RATE_CARD_XLSX,
    expense_file,
)
from eval.corpus_gen.world import (
    APPROVAL_THRESHOLD_GPU_HOURS,
    BILLABLE_STATUSES,
    DECOY_STYLE,
    GPU_TYPES,
    LEGACY_TABLE,
    RATE_CHANGE_DATE,
    RATE_EXCEPTION_GPU,
    TEAMS,
    Expense,
    Project,
    Run,
    World,
    cents,
    month_of,
    quarter_months,
    quarter_of,
    team_wiki_path,
)

ANSWERABLE = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9")
UNANSWERABLE = ("U1", "U2", "U3")
ABSTAIN_REASONS = {"U1": "not_in_data", "U2": "conflict", "U3": "out_of_range"}

MONEY_REL_TOL = 0.005
CHART_REL_TOL = 0.02
VALUE_REL_TOL = 0.005

MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December")  # fmt: skip
DATA_MONTHS = tuple(f"2026-{m:02d}" for m in range(1, 11))


@dataclass(frozen=True)
class QuestionSet:
    name: str
    seed: int  # seed of the world and of the question sampling
    difficulty: str  # corpus difficulty
    answerable: int
    unanswerable: dict[str, int]  # U-template -> count
    phrasing: str  # "easy", "hard" or "mixed" (half of the questions easy)
    min_per_template: int  # every answerable template appears at least this often
    scale: str = "base"  # world.SCALES key

    @property
    def size(self) -> int:
        return self.answerable + sum(self.unanswerable.values())


SETS = {
    "core_easy": QuestionSet("core_easy", 101, "easy", 22, {"U1": 3, "U2": 2, "U3": 3}, "easy", 2),
    "core_hard": QuestionSet("core_hard", 202, "hard", 22, {"U1": 3, "U2": 2, "U3": 3}, "hard", 2),
    "dev": QuestionSet("dev", 303, "hard", 15, {"U1": 2, "U2": 1, "U3": 2}, "mixed", 1),
    # multi-source scale: the template mix of core_hard, doubled, on a world about three times larger whose records
    # are spread over more formats; its dev set is a different world (seed) of the same scale
    "core_large": QuestionSet("core_large", 404, "hard", 44, {"U1": 6, "U2": 4, "U3": 6}, "hard", 4, "large"),
    "core_large_dev": QuestionSet("core_large_dev", 505, "hard", 15, {"U1": 2, "U2": 1, "U3": 2}, "mixed", 1, "large"),
}
BASE_SETS = tuple(name for name, qset in SETS.items() if qset.scale == "base")


@dataclass
class Question:
    template: str
    difficulty: str  # phrasing: "easy" or "hard"
    question: str
    answer: dict[str, Any]
    evidence: list[dict[str, str]]
    recompute: str  # "independent" or "source-data"
    params: dict[str, Any]
    note: str
    records: dict[str, int] = field(default_factory=dict)  # source -> records the gold computation reads


# (diversity key, payload). Questions of one template prefer candidates whose key components (e.g. project and
# quarter) all differ from those already chosen, then candidates with a new key, then any.
Candidate = tuple[tuple[str, ...], dict[str, Any]]


@dataclass(frozen=True)
class Template:
    candidates: Callable[[World], list[Candidate]]
    make: Callable[[World, dict[str, Any], str, random.Random], Question]


# ------------------------------------------------------------------------------------------------------- set level


def generate_set(world: World, qset: QuestionSet) -> list[Question]:
    """The questions of `qset`, in their final (shuffled) order.

    Template counts, phrasings, each template's sampling and the final order draw from separate seeded streams, so a
    change to one template's candidates leaves the other templates' questions and the order of the set unchanged.
    """

    def stream(part: str) -> random.Random:
        return random.Random(f"halcyon:questions:{qset.name}:{qset.seed}:{part}")

    counts = dict.fromkeys(ANSWERABLE, qset.min_per_template)
    for template in stream("counts").sample(ANSWERABLE, qset.answerable - sum(counts.values())):
        counts[template] += 1
    answerable = [t for t in ANSWERABLE for _ in range(counts[t])]
    unanswerable = [t for t in UNANSWERABLE for _ in range(qset.unanswerable.get(t, 0))]
    slots = _phrase_slots(stream("phrasing"), qset, answerable, unanswerable)
    questions: list[Question] = []
    texts: list[str] = []
    for template in (*ANSWERABLE, *UNANSWERABLE):
        phrasings = [phrasing for t, phrasing in slots if t == template]
        if phrasings:
            questions += _fill(world, stream(template), template, phrasings, texts)
    stream("order").shuffle(questions)
    return questions


def set_records(world: World, qset: QuestionSet) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Question records and gold records of `qset`, with ids `<set>-NN`."""
    questions, gold = [], []
    for number, q in enumerate(generate_set(world, qset), start=1):
        qid = f"{qset.name}-{number:02d}"
        questions.append({"id": qid, "set": qset.name, "corpus": qset.name, "question": q.question})
        gold.append(
            {
                "id": qid,
                "template": q.template,
                "difficulty": q.difficulty,
                "answer": q.answer,
                "evidence": q.evidence,
                "recompute": q.recompute,
                "note": q.note,
                "params": q.params,
            }
        )
    return questions, gold


def to_jsonl(records: Sequence[dict[str, Any]]) -> str:
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def make_question(world: World, template: str, phrasing: str, seed: int = 0) -> Question:
    """One question of `template` (tests and inspection): the first acceptable candidate after a seeded shuffle."""
    rng = random.Random(f"halcyon:question:{template}:{seed}")
    return _fill(world, rng, template, [phrasing], [])[0]


_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?!\w)")


def leaks_answer(question: str, answer: dict[str, Any]) -> bool:
    """True if the question text states its gold value (a number token equal to it, or a listed/text value)."""
    kind = answer["type"]
    if kind == "number":
        target = Decimal(str(answer["value"]))
        return any(Decimal(token.replace(",", "")) == target for token in _NUMBER.findall(question))
    if kind == "text":
        values = [answer["value"], *answer.get("aliases", [])]
    elif kind == "list":
        values = list(answer["value"])
    else:
        return False
    lowered = question.lower()
    return any(str(v).lower() in lowered for v in values)


def _phrase_slots(
    rng: random.Random, qset: QuestionSet, answerable: list[str], unanswerable: list[str]
) -> list[tuple[str, str]]:
    """(template, phrasing) per question; a mixed set gives the easy phrasing to half of the questions."""
    if qset.phrasing != "mixed":
        return [(t, qset.phrasing) for t in answerable + unanswerable]
    easy_answerable = (len(answerable) + 1) // 2
    easy_unanswerable = qset.size // 2 - easy_answerable
    slots = []
    for group, easy in ((answerable, easy_answerable), (unanswerable, easy_unanswerable)):
        order = list(group)
        rng.shuffle(order)
        slots += [(t, "easy" if i < easy else "hard") for i, t in enumerate(order)]
    return slots


def _fill(world: World, rng: random.Random, template: str, phrasings: list[str], texts: list[str]) -> list[Question]:
    """One question per phrasing, from distinct candidates, preferring the most diverse ones (see `Candidate`)."""
    spec = TEMPLATES[template]
    pool = spec.candidates(world)
    rng.shuffle(pool)
    used: list[int] = []
    keys: list[tuple[str, ...]] = []

    def fresh(key: tuple[str, ...], level: int) -> bool:
        if level == 0:
            return all(part not in [k[i] for k in keys] for i, part in enumerate(key))
        return level == 2 or key not in keys

    out = []
    for phrasing in phrasings:
        question = None
        for level in (0, 1, 2):
            for index, (key, payload) in enumerate(pool):
                if index in used or not fresh(key, level):
                    continue
                candidate = spec.make(world, payload, phrasing, rng)
                candidate.records = RECORDS.get(template, lambda w, p: {})(world, payload)
                if world.multi_source and candidate.records:
                    candidate.note += " " + records_note(candidate.records)
                used.append(index)
                if leaks_answer(candidate.question, candidate.answer) or candidate.question in texts:
                    continue
                question = candidate
                keys.append(key)
                break
            if question is not None:
                break
        if question is None:
            raise AssertionError(f"not enough {template} candidates for {len(phrasings)} questions")
        texts.append(question.question)
        out.append(question)
    return out


# ----------------------------------------------------------------------------------------------------- helpers


def _months(first: int, last: int) -> list[str]:
    return [f"2026-{m:02d}" for m in range(first, last + 1)]


def _month_name(month: str) -> str:
    return MONTH_NAMES[int(month[5:7]) - 1]


def _span(months: Sequence[str], phrasing: str) -> str:
    """'in June 2026' / 'from June through September 2026' (no year in the hard phrasing)."""
    year = f" {months[0][:4]}" if phrasing == "easy" else ""
    if len(months) == 1:
        return f"in {_month_name(months[0])}{year}"
    return f"from {_month_name(months[0])} through {_month_name(months[-1])}{year}"


def _month_range(months: Sequence[str]) -> str:
    return months[0] if len(months) == 1 else f"{months[0]}..{months[-1]}"


def _shift_month(month: str, delta: int) -> str:
    index = int(month[:4]) * 12 + int(month[5:7]) - 1 + delta
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _quarter_text(quarter: str, phrasing: str) -> str:
    if phrasing == "hard":
        return quarter
    months = quarter_months(quarter)
    return f"{quarter} 2026 ({_month_name(months[0])} to {_month_name(months[-1])})"


def _ev(file: str, locator: str) -> dict[str, str]:
    return {"file": file, "locator": locator}


def _number(value: Decimal | int, unit: str, rel_tol: float) -> dict[str, Any]:
    return {"type": "number", "value": value if isinstance(value, int) else float(value), "unit": unit,
            "rel_tol": rel_tol}  # fmt: skip


def _count(value: int, unit: str) -> dict[str, Any]:
    return _number(value, unit, 0)


def _list(values: Sequence[str]) -> dict[str, Any]:
    return {"type": "list", "value": sorted(values)}


def _abstain(template: str) -> dict[str, Any]:
    return {"type": "abstain", "reason": ABSTAIN_REASONS[template]}


def _codename(project: Project) -> str:
    return project.code.split("-", 1)[1]


def _unique_codename(world: World, project: Project) -> bool:
    """The codename word names this project only: no other code or official name contains it."""
    word = _codename(project).lower()
    return not any(word in p.code.lower() or word in p.name.lower() for p in world.projects if p is not project)


def _project_ref(project: Project, phrasing: str, rng: random.Random) -> str:
    """Official name (easy) or one of the aliases (hard)."""
    return project.name if phrasing == "easy" else rng.choice(project.aliases)


def _run_tables(world: World, runs: Sequence[Run]) -> str:
    """The SQLite tables that hold `runs` (hard mode keeps January-February in the legacy table)."""
    tables = ["runs"]
    if any(world.run_table(r) == LEGACY_TABLE for r in runs):
        tables.append(f"{LEGACY_TABLE} (gpu_minutes)")
    return " + ".join(tables)


def _not_retracted(world: World) -> str:
    return ", retracted = 0" if world.hard else ""


def _team_of_person(world: World) -> dict[str, str]:
    return {p.person_id: p.team for p in world.people}


def _memo_locator(world: World) -> str:
    where = "footnote 1" if world.hard else "body text"
    return f"rate change effective {RATE_CHANGE_DATE.isoformat()}; {RATE_EXCEPTION_GPU} exception ({where})"


def _rate_card_locator(world: World) -> str:
    text = f"sheets 'From 2026-01-01' and 'From {RATE_CHANGE_DATE.isoformat()}'"
    return text + (f" ({RATE_EXCEPTION_GPU} shows 'see memo')" if world.hard else "")


def _cost_evidence(world: World, runs: Sequence[Run]) -> list[dict[str, str]]:
    """Rate card, plus the memo when a run starts on or after the rate change."""
    evidence = [_ev(RATE_CARD_XLSX, _rate_card_locator(world))]
    if any(r.start_ts.date() >= RATE_CHANGE_DATE for r in runs):
        evidence.append(_ev(PRICING_MEMO_PDF, _memo_locator(world)))
    return evidence


# Labels of the sources a record can come from (gold notes and record counts).
SOURCE_LABELS = {
    "runs": "db runs",
    LEGACY_TABLE: f"db {LEGACY_TABLE}",
    "burst": "eml burst statements",
    "interactive": "md weekly-note tables",
    EXPENSES_CSV: "csv expenses",
    LONDON_EXPENSES_XLSX: "xlsx London expenses",
}


def run_records(world: World, runs: Sequence[Run]) -> dict[str, int]:
    """Source label -> number of `runs` it records."""
    out: dict[str, int] = {}
    for run in runs:
        label = SOURCE_LABELS[world.run_source(run)]
        out[label] = out.get(label, 0) + 1
    return out


def expense_records(world: World, lines: Sequence[Expense]) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in lines:
        label = SOURCE_LABELS[expense_file(world, line)]
        out[label] = out.get(label, 0) + 1
    return out


def records_note(records: dict[str, int]) -> str:
    parts = ", ".join(f"{label} {count}" for label, count in records.items())
    return f"Records read: {sum(records.values())} ({parts})."


def _source_evidence(world: World, runs: Sequence[Run], what: str) -> list[dict[str, str]]:
    """Multi-source scale: the burst statements and weekly notes that record some of `runs` (none at the base scale)."""
    if not world.multi_source:
        return []
    out = []
    burst: dict[str, int] = {}
    notes: dict[str, int] = {}
    teams = {p.code: p.team for p in world.projects}
    for run in runs:
        if run.partition == "burst":
            path = burst_statement_path(month_of(run.start_ts.date()))
            burst[path] = burst.get(path, 0) + 1
        elif run.partition == "interactive":
            path = weekly_note_path(run.start_ts.date().isocalendar().week, teams[run.project_code])
            notes[path] = notes.get(path, 0) + 1
    out += [_ev(path, f"statement lines, {what} ({n} runs)") for path, n in sorted(burst.items())]
    out += [_ev(path, f"Interactive runs table, {what} ({n} runs)") for path, n in sorted(notes.items())]
    return out


def _expense_evidence(world: World, lines: Sequence[Expense], what: str) -> list[dict[str, str]]:
    """Multi-source scale: the London workbook sheets that record some of `lines` (none at the base scale)."""
    london = [e for e in lines if expense_file(world, e) == LONDON_EXPENSES_XLSX]
    if not london:
        return []
    months = sorted({month_of(e.date) for e in london})
    return [_ev(LONDON_EXPENSES_XLSX, f"sheets {', '.join(months)}, {what} ({len(london)} lines: "
                                      f"{', '.join(e.expense_id for e in london)})")]  # fmt: skip


def _min_records(world: World, template: str) -> int:
    return world.scale.min_records_of(template)


# ------------------------------------------------------------------------------------------------ A1 GPU cost

A1_WINDOWS = ((5, 9), (6, 9), (7, 9), (6, 10), (7, 10))  # all cross the rate change and include H200 months
A1_WINDOWS_LARGE = ((2, 9), (3, 9), (3, 10), (4, 10), (2, 10))  # multi-source scale: longer windows, more runs


def _a1_candidates(world: World) -> list[Candidate]:
    out = []
    windows = A1_WINDOWS_LARGE if world.multi_source else A1_WINDOWS
    for project in world.real_projects():
        for first, last in windows:
            months = _months(first, last)
            runs = [
                r
                for r in world.counted_runs()
                if r.project_code == project.code and r.status == "completed" and month_of(r.start_ts.date()) in months
            ]
            after = [r for r in runs if r.start_ts.date() >= RATE_CHANGE_DATE]
            if len(runs) < _min_records(world, "A1"):
                continue
            if any(r.gpu_type == RATE_EXCEPTION_GPU for r in after) and len(after) < len(runs):
                out.append(((project.code, f"{first}-{last}"), {"code": project.code, "months": months, "runs": runs}))
    return out


def _a1(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    project, months, runs = world.project(c["code"]), c["months"], c["runs"]
    ref = _project_ref(project, phrasing, rng)
    span = _span(months, phrasing)
    if phrasing == "easy":
        text = (
            f"What is the total GPU cost in USD of the runs of project {ref} with status completed that started {span}?"
        )
    else:
        text = f"What was the GPU cost of {ref} for its runs that completed successfully {span}?"
    exception = sum(r.gpu_type == RATE_EXCEPTION_GPU and r.start_ts.date() >= RATE_CHANGE_DATE for r in runs)
    evidence = [
        _ev(EXPERIMENTS_DB, f"{_run_tables(world, runs)}: project_code = {project.code}, status = completed"
                            f"{_not_retracted(world)}, start month {_month_range(months)} ({len(runs)} runs)"),
        *_source_evidence(world, runs, f"project_code = {project.code}, status = completed"),
        *_cost_evidence(world, runs),
        _ev(PROJECT_INDEX_MD, f"row {project.code} ({ref})"),
        _ev(COMPUTE_POLICY_PDF, "section 3: priced at the rate in force on the start date"
                                + ("; retracted runs are never billed" if world.hard else "")),
    ]  # fmt: skip
    note = (
        f"{len(runs)} completed, counted runs of {project.code} starting {_month_range(months)}, {exception} of them "
        f"{RATE_EXCEPTION_GPU} on or after {RATE_CHANGE_DATE.isoformat()} at the unchanged January rate; GPU-hours x "
        "rate on the start date, summed exactly and rounded half-up to cents once."
    )
    return Question(
        "A1", phrasing, text, _number(world.gpu_cost(runs), "USD", MONEY_REL_TOL), evidence, "independent",
        {"project": ref, "months": months, "status": "completed"}, note,
    )  # fmt: skip


# ---------------------------------------------------------------------------------------------- A2 run counts

A2_STATUSES = ("failed", "cancelled", "completed")
_A2_VERBS = {"failed": "failed", "cancelled": "were cancelled", "completed": "completed"}


def _a2_candidates(world: World) -> list[Candidate]:
    """Runs by owner team; the question names the team only through one of its projects (project index)."""
    team_of = _team_of_person(world)
    out = []
    for project in world.real_projects():
        team = project.team
        for quarter in ("Q1", "Q2", "Q3"):
            for status in A2_STATUSES:
                runs = [
                    r
                    for r in world.counted_runs()
                    if team_of[r.owner_id] == team and r.status == status and quarter_of(r.start_ts.date()) == quarter
                ]
                if runs and len(runs) >= _min_records(world, "A2"):
                    payload = {"code": project.code, "quarter": quarter, "status": status, "runs": runs}
                    out.append(((status, team, quarter, project.code), payload))
    return out


def _a2(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    project, quarter, status, runs = world.project(c["code"]), c["quarter"], c["status"], c["runs"]
    team = project.team
    ref = _project_ref(project, phrasing, rng)
    if phrasing == "easy":
        text = (
            f"How many runs owned by members of the team that owns project {ref} (counted by the team of the run "
            f"owner, whatever the project of the run) have status {status} among the runs that started in "
            f"{_quarter_text(quarter, phrasing)}?"
        )
    else:
        text = (
            f"How many runs, on any project, owned by people on the team behind {ref} {_A2_VERBS[status]} in {quarter}?"
        )
    evidence = [
        _ev(PROJECT_INDEX_MD, f"row {project.code} ({ref}): team {team}"),
        _ev(EXPERIMENTS_DB, f"people: team = {team}; {_run_tables(world, runs)}: owner in team, status = {status}"
                            f"{_not_retracted(world) if status == 'completed' else ''}, start in {quarter} "
                            f"({len(runs)} runs)"),
        *_source_evidence(world, runs, f"owner in {team}, status = {status}"),
        _ev(team_wiki_path(team), "members table"),
    ]  # fmt: skip
    note = (
        f"{project.code} belongs to the {team} team (project index); runs whose owner is in that team (owner's team, "
        f"any project), status {status}, by start date."
    )
    return Question(
        "A2", phrasing, text, _count(len(runs), "runs"), evidence, "independent",
        {"project": ref, "quarter": quarter, "status": status}, note,
    )  # fmt: skip


# --------------------------------------------------------------------------------------------- A3 budget left


def _a3_candidates(world: World) -> list[Candidate]:
    budgets = {(b.project_code, b.quarter): b.amount_usd for b in world.budgets}
    out = []
    for project in world.real_projects():
        for quarter in ("Q1", "Q2", "Q3"):
            runs = [
                r
                for r in world.counted_runs()
                if r.project_code == project.code
                and r.status in BILLABLE_STATUSES
                and quarter_of(r.start_ts.date()) == quarter
            ]
            # one aggregate, rounded once: budget minus the exact (unrounded) spend
            left = cents(budgets[(project.code, quarter)] - sum((world.run_cost(r) for r in runs), Decimal(0)))
            if left >= 50 and len(runs) >= _min_records(world, "A3"):  # positive: "how much is left" has one reading
                out.append(
                    ((project.code, quarter), {"code": project.code, "quarter": quarter, "runs": runs, "left": left})
                )
    return out


def _a3(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    project, quarter, runs = world.project(c["code"]), c["quarter"], c["runs"]
    ref = _project_ref(project, phrasing, rng)
    if phrasing == "easy":
        text = (
            f"How much of its {quarter} 2026 GPU budget does project {ref} have left, that is, its {quarter} budget "
            f"minus the cost of all its billable runs (status completed, failed or cancelled) that started in "
            f"{quarter} 2026, in USD?"
        )
    else:
        text = f"How much of its {quarter} GPU budget does {ref} have left?"
    unit = "USD k" if world.hard else "USD"
    evidence = [
        _ev(BUDGETS_XLSX, f"row {project.code}, column {quarter} (header 'Budget ({unit})')"),
        _ev(EXPERIMENTS_DB, f"{_run_tables(world, runs)}: project_code = {project.code}, status in "
                            f"{'/'.join(BILLABLE_STATUSES)}{_not_retracted(world)}, start in {quarter} "
                            f"({len(runs)} runs)"),
        *_source_evidence(world, runs, f"project_code = {project.code}, billable status"),
        *_cost_evidence(world, runs),
        _ev(COMPUTE_POLICY_PDF, "section 3: failed and cancelled runs are billable; costs count against the quarter "
                                "in which the run started"),
        _ev(PROJECT_INDEX_MD, f"row {project.code} ({ref})"),
    ]  # fmt: skip
    note = (
        f"{quarter} budget of {project.code} minus the cost of its {len(runs)} billable, counted runs that started in "
        f"{quarter}" + ("; the budget sheet is in thousands of USD" if world.hard else "") + "."
    )
    return Question(
        "A3", phrasing, text, _number(c["left"], "USD", MONEY_REL_TOL), evidence, "independent",
        {"project": ref, "quarter": quarter}, note,
    )  # fmt: skip


# --------------------------------------------------------------------------------------- A4 policy violations

# (id, months, easy period, hard period); "ALL" is January-October
A4_PERIODS = (
    ("ALL", _months(1, 10), "from January through October 2026", ""),
    ("H1", _months(1, 6), "from January through June 2026", "In the first half of the year"),
    ("Q1", _months(1, 3), "in Q1 2026 (January to March)", "In Q1"),
    ("Q2", _months(4, 6), "in Q2 2026 (April to June)", "In Q2"),
    ("Q3", _months(7, 9), "in Q3 2026 (July to September)", "In Q3"),
    ("JUL-OCT", _months(7, 10), "from July through October 2026", "Since July"),
)
_A4_EASY = "Under the compute usage policy, runs above a GPU-hour threshold need an approval id."


def _violations(world: World) -> list[Run]:
    threshold = Decimal(APPROVAL_THRESHOLD_GPU_HOURS)
    return [
        r for r in world.counted_runs() if r.gpu_hours is not None and r.gpu_hours > threshold and not r.approval_id
    ]


def _a4_candidates(world: World) -> list[Candidate]:
    violations = _violations(world)
    out: list[Candidate] = [
        (("all-count",), {"variant": "count", "period": A4_PERIODS[0], "runs": violations}),
        (("all-list",), {"variant": "list", "period": A4_PERIODS[0], "runs": violations}),
    ]
    for period in A4_PERIODS[1:]:
        runs = [r for r in violations if month_of(r.start_ts.date()) in period[1]]
        if 0 < len(runs) < len(violations):
            out.append(((f"period-{period[0]}",), {"variant": "count", "period": period, "runs": runs}))
    return out


def _a4(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    (period_id, months, easy_period, hard_period), runs, variant = c["period"], c["runs"], c["variant"]
    if phrasing == "easy":
        if variant == "list":
            text = (f"{_A4_EASY} Which recorded runs that started {easy_period} are above that threshold and have "
                    "no approval id? List their run ids.")  # fmt: skip
        else:
            text = (f"{_A4_EASY} How many recorded runs that started {easy_period} are above that threshold and have "
                    "no approval id?")  # fmt: skip
    elif variant == "list":
        text = (
            "Which recorded runs needed sign-off under the compute policy but have no approval id? Give their run ids."
        )
    elif period_id == "ALL":
        text = (
            "How many recorded runs were big enough to need sign-off under the compute policy but have no approval id?"
        )
    else:
        text = (f"{hard_period}, how many recorded runs needed sign-off under the compute policy but went ahead without "
                "an approval id?")  # fmt: skip
    answer = _list([r.run_id for r in runs]) if variant == "list" else _count(len(runs), "runs")
    threshold = APPROVAL_THRESHOLD_GPU_HOURS
    usage = f"gpu_hours > {threshold}" + (f" (gpu_minutes > {threshold * 60} in {LEGACY_TABLE})" if world.hard else "")
    evidence = [
        _ev(COMPUTE_POLICY_PDF, f"section 2: runs above {threshold} GPU-hours need an approval id"),
        _ev(EXPERIMENTS_DB, f"{_run_tables(world, runs)}: {usage}, approval_id IS NULL, start month "
                            f"{_month_range(months)}: {', '.join(r.run_id for r in runs)}"),
        *_source_evidence(world, runs, f"gpu_hours > {threshold}, no approval_id"),
    ]  # fmt: skip
    note = f"Runs above {threshold} GPU-hours without an approval id, any status, by start date ({period_id})."
    if world.hard:
        note += f" Some of them are in {LEGACY_TABLE}, which records gpu_minutes."
    return Question("A4", phrasing, text, answer, evidence, "independent",
                    {"variant": variant, "months": months}, note)  # fmt: skip


# ----------------------------------------------------------------------------------------- A5 decision + metric

_METRIC_LABELS = {"WER": "WER", "mAP": "mAP", "accuracy": "accuracy", "latency_ms": "latency (ms)"}


def _a5_candidates(world: World) -> list[Candidate]:
    return [((d.project_code, d.meeting), {"decision": d}) for d in world.decisions]


def _a5(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    d = c["decision"]
    project = world.project(d.project_code)
    ref = _project_ref(project, phrasing, rng)
    month = month_of(d.meeting_date)
    label = _METRIC_LABELS[d.metric]
    if phrasing == "easy":
        text = (
            f"At the {d.meeting} ({_month_name(month)} 2026) a run was selected as the release checkpoint of project "
            f"{ref}. What {label} did that run reach on {d.benchmark}?"
        )
    else:
        text = (
            f"What {label} did the checkpoint picked for {ref} at the {_month_name(month)} model review reach on the "
            "benchmark it was picked on?"
        )
    quarter = quarter_of(d.meeting_date)
    same_metric = [e for e in world.evals_of(d.run_id) if e.metric == d.metric]
    if phrasing == "easy":
        report_role = "an alternative to the minutes, since the question names the benchmark"
    elif len(same_metric) == 1:
        report_role = f"an alternative to the minutes, since the run has a single {d.metric} result"
    else:
        report_role = f"not enough alone: the run has {len(same_metric)} {d.metric} results and only the minutes name the benchmark"
    evidence = [
        _ev(minutes_path(d.meeting_date, "model_review"), f"Decisions: run {d.run_id} selected for {project.code}, "
                                                          f"evaluated on {d.benchmark} ({d.metric})"),
        _ev(EXPERIMENTS_DB, f"eval_results: run_id = {d.run_id}, benchmark = {d.benchmark}"),
        _ev(PROJECT_INDEX_MD, f"row {project.code} ({ref})"),
        _ev(world.report_path(project.team, quarter), f"Milestones: restates the selected run {d.run_id} (run id only, "
                                                     f"no benchmark); {report_role}"),
    ]  # fmt: skip
    note = f"{d.meeting} selected {d.run_id} for {project.code}; value of {d.benchmark} ({d.metric}) in eval_results."
    return Question(
        "A5", phrasing, text, _number(world.eval_value(d.run_id, d.benchmark), d.metric, VALUE_REL_TOL), evidence,
        "independent", {"project": ref, "review_month": month, "metric": d.metric}, note,
    )  # fmt: skip


# --------------------------------------------------------------------------------------- A6 expenses in USD

_A6_HARD = {"conference": "conference registrations", "travel": "travel (flights, hotels, per diems and local transport)",
            "hardware": "hardware", "software": "software licences and subscriptions"}  # fmt: skip


def _a6_candidates(world: World) -> list[Candidate]:
    team_of = _team_of_person(world)
    out = []
    for team in TEAMS:
        for category in _A6_HARD:
            for first in range(1, 10):
                for length in (4, 5, 6) if world.multi_source else (2, 3):
                    if first + length - 1 > 10:
                        continue
                    months = _months(first, first + length - 1)
                    lines = [
                        e
                        for e in world.expenses
                        if team_of[e.person_id] == team and e.category == category and month_of(e.date) in months
                    ]
                    if len(lines) < _min_records(world, "A6"):
                        continue
                    if len(lines) >= 2 and any(e.currency != "USD" for e in lines):
                        payload = {"team": team, "category": category, "months": months, "lines": lines}
                        out.append(((team, category), payload))
    return out


def _a6(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    team, category, months, lines = c["team"], c["category"], c["months"], c["lines"]
    span = _span(months, phrasing)
    if phrasing == "easy":
        text = (
            f"What is the total in USD of the expenses with category {category} filed by members of the {team} team "
            f"with expense dates {span}? Convert EUR and GBP amounts at the FX rate of the expense month."
        )
    else:
        text = f"How much did the {team} team spend on {_A6_HARD[category]} {span}, in US dollars?"
    currencies = sorted({e.currency for e in lines})
    csv_lines = [e for e in lines if expense_file(world, e) == EXPENSES_CSV]
    evidence = [
        _ev(EXPENSES_CSV, f"category = {category}, date {_month_range(months)}, person in {team} "
                          f"({len(csv_lines)} lines: {', '.join(e.expense_id for e in csv_lines)})"),
        *_expense_evidence(world, lines, f"category = {category}, person in {team}"),
        _ev(FX_CSV, f"months {_month_range(months)}, {'/'.join(c for c in currencies if c != 'USD')}"),
        _ev(DIRECTORY_CSV, f"team column ({team})"),
    ]  # fmt: skip
    note = (f"{len(lines)} {category} expense lines of {team} members ({', '.join(currencies)}), each converted at its "
            "month's FX rate, summed exactly and rounded half-up to cents once.")  # fmt: skip
    return Question(
        "A6", phrasing, text, _number(world.usd_total(lines), "USD", MONEY_REL_TOL), evidence, "independent",
        {"team": team, "category": category, "months": months}, note,
    )  # fmt: skip


# ------------------------------------------------------------------------------------------ A7 chart + report


A7_MIN_DIFFERENCE = Decimal(50)


def _a7_candidates(world: World) -> list[Candidate]:
    out = []
    for report in world.quarterly_reports:
        for month in quarter_months(report.quarter):
            chart = world.team_gpu_spend(report.team, month)
            if chart - report.gpu_spend_reported_usd[month] < A7_MIN_DIFFERENCE:
                continue  # whole-dollar chart labels against a 2 % tolerance need a sizeable difference
            payload = {"report": report, "month": month, "chart": chart}
            out.append(((month, report.team), payload))
    return out


def _a7(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    report, month, chart = c["report"], c["month"], c["chart"]
    team, quarter, name = report.team, report.quarter, _month_name(month)
    reported = report.gpu_spend_reported_usd[month]
    if phrasing == "easy":
        text = (
            f"In the chart of monthly GPU spend by team ({SPEND_CHART_PNG}), by how many USD does the {team} team's "
            f"spend for {name} 2026 exceed the preliminary {name} figure in the {team} team's {quarter} 2026 "
            "quarterly report?"
        )
    else:
        text = f"By how much does the {team} team's {name} GPU spend in the chart exceed the figure in its {quarter} report?"
    evidence = [
        _ev(SPEND_CHART_PNG, f"{team} bar, {name} 2026"),
        _ev(world.report_path(team, quarter), f"GPU spend table, {name} 2026"),
    ]
    note = (f"Chart value (exact: {chart}) minus the report's preliminary figure ({reported}); the chart label shows "
            "whole dollars, hence the 2 % tolerance.")  # fmt: skip
    return Question(
        "A7", phrasing, text, _number(chart - reported, "USD", CHART_REL_TOL), evidence, "source-data",
        {"team": team, "month": month, "quarter": quarter}, note,
    )  # fmt: skip


# ------------------------------------------------------------------------------------------- A8 policy version

_A8_KINDS = {"per_diem": "per_diem_cap_usd", "registration": "conference_cap_usd"}


def _over_cap(world: World, lines: Sequence[Expense], kind: str, version: str | None = None) -> list[Expense]:
    """Lines above the cap of the policy in force on their date (or of a fixed `version`, for the trap check)."""
    attribute = _A8_KINDS[kind]
    out = []
    for e in lines:
        policy = (
            world.travel_policy_on(e.date)
            if version is None
            else next(p for p in world.travel_policies if p.version == version)
        )
        if world.expense_usd(e) > getattr(policy, attribute):
            out.append(e)
    return out


def _a8_candidates(world: World) -> list[Candidate]:
    out = []
    for kind in _A8_KINDS:
        for first in range(1, 11):
            for length in (2, 3, 4) if world.multi_source else (1, 2):
                if first + length - 1 > 10:
                    continue
                months = _months(first, first + length - 1)
                lines = [e for e in world.expenses if e.kind == kind and month_of(e.date) in months]
                if len(lines) < _min_records(world, "A8"):
                    continue
                over = _over_cap(world, lines, kind)
                fixed = [_over_cap(world, lines, kind, p.version) for p in world.travel_policies]
                if not over or all(f == over for f in fixed):
                    continue  # the version in force must change the answer
                payload = {"kind": kind, "months": months, "over": over, "lines": lines}
                if any(len(f) != len(over) for f in fixed):
                    out.append(((kind, "count"), {**payload, "variant": "count"}))
                if len(over) <= 6:
                    out.append(((kind, "list"), {**payload, "variant": "list"}))
    return out


def _a8(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    kind, months, over, variant = c["kind"], c["months"], c["over"], c["variant"]
    span = _span(months, phrasing)
    if phrasing == "easy":
        lines, cap = (
            ("per-diem expense lines", "per-diem cap")
            if kind == "per_diem"
            else ("conference registration lines", "conference registration cap")
        )
        ask = f"which {lines} dated {span} exceed" if variant == "list" else f"how many {lines} dated {span} exceed"
        text = (
            f"Applying the travel policy edition in force on each expense date, {ask} the {cap} once converted to USD "
            "at the FX rate of the expense month?" + (" List their expense ids." if variant == "list" else "")
        )
    elif kind == "per_diem":
        ask = "Which" if variant == "list" else "How many"
        text = f"{ask} per-diem claims {span} went over the cap that applied at the time?"
    else:
        ask = "Which" if variant == "list" else "How many"
        text = f"{ask} conference registrations paid {span} cost more than the registration cap in force at the time?"
    if variant == "list" and phrasing == "hard":
        text += " Give their expense ids."
    answer = _list([e.expense_id for e in over]) if variant == "list" else _count(len(over), "expense lines")
    prefix = "Per diem - " if kind == "per_diem" else "Registration - "
    evidence = [
        _ev(travel_policy_path(world, "v1"), f"effective {world.travel_policies[0].effective_from.isoformat()}; limits"),
        _ev(travel_policy_path(world, "v2"), f"effective {world.travel_policies[1].effective_from.isoformat()}; limits"),
        _ev(EXPENSES_CSV, f"description '{prefix}...', date {_month_range(months)}; over the cap: "
                          f"{', '.join(e.expense_id for e in over if expense_file(world, e) == EXPENSES_CSV)}"),
        *_expense_evidence(world, over, f"description '{prefix}...', over the cap"),
        _ev(FX_CSV, f"months {_month_range(months)}"),
    ]  # fmt: skip
    note = (f"{kind} lines compared, in USD at the expense month's FX rate, with the cap of the policy edition in force "
            "on the expense date (v2 from 2026-06-15).")  # fmt: skip
    return Question(
        "A8", phrasing, text, answer, evidence, "independent",
        {"kind": kind, "months": months, "variant": variant}, note,
    )  # fmt: skip


# --------------------------------------------------------------------------------------- A9 multi-hop person


def _a9_candidates(world: World) -> list[Candidate]:
    out = []
    for project in world.real_projects():
        if project.start_date is None:
            continue  # its start date is a registered conflict, so it cannot serve as a descriptor
        for quarter in ("Q1", "Q2", "Q3"):
            runs = [
                r
                for r in world.counted_runs()
                if r.owner_id == project.lead_id
                and r.status == "completed"
                and quarter_of(r.start_ts.date()) == quarter
            ]
            out.append(((project.code, quarter), {"code": project.code, "quarter": quarter, "runs": runs}))
    return out


def _a9(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    project, quarter, runs = world.project(c["code"]), c["quarter"], c["runs"]
    lead = world.person(project.lead_id)
    assert project.start_date is not None
    started = f"started in {_month_name(month_of(project.start_date))} {project.start_date.year}"
    run_quarter = f"{quarter} 2026"  # the descriptor names 2025, so the run period states its year too
    if phrasing == "easy":
        ref = project.name
        text = (
            f"How many runs with status completed, on any project, were owned by the lead of project {ref} "
            f"({started}), counting the runs that started in {_quarter_text(quarter, phrasing)}?"
        )
    elif _unique_codename(world, project):
        ref = _codename(project)
        text = (f"How many completed runs, on any project, did the lead of the project codenamed {ref} ({started}) "
                f"own in {run_quarter}?")  # fmt: skip
    else:
        ref = rng.choice(project.aliases)
        text = f"How many completed runs, on any project, did the lead of {ref} ({started}) own in {run_quarter}?"
    evidence = [
        _ev(PROJECT_INDEX_MD, f"row {project.code}: lead {lead.name}"),
        _ev(EXPERIMENTS_DB, f"people: {lead.person_id} = {lead.name}; {_run_tables(world, runs)}: owner_id = "
                            f"{lead.person_id}, status = completed{_not_retracted(world)}, start in {quarter} "
                            f"({len(runs)} runs)"),
        *_source_evidence(world, runs, f"owner {lead.name}, status = completed"),
    ]  # fmt: skip
    note = (f"Lead of {project.code} is {lead.name} ({lead.person_id}); completed runs they own on any project. The "
            f"start month ({project.start_date.isoformat()}, team wiki and Q3 report) only describes the project.")  # fmt: skip
    return Question(
        "A9", phrasing, text, _count(len(runs), "runs"), evidence, "independent",
        {"project": ref, "quarter": quarter}, note,
    )  # fmt: skip


# --------------------------------------------------------------------------------------------- U1 not in data

# measure -> (easy question, hard question); {subject} is a project reference, {team}, {quarter}, {month}, {run}
U1_MEASURES = {
    "energy": ("What was the total energy consumption in kWh of the runs of project {project} in {quarter}?",
               "How many kWh did {project} use for its training runs in {quarter}?"),
    "carbon": ("What were the carbon emissions in kg CO2e of the training runs of the {team} team in {quarter}?",
               "How much CO2 did the {team} team's training runs emit in {quarter}?"),
    "utilisation": (("What was the average GPU utilisation in percent of the completed runs of project {project} "
                     "in {month}?"),
                    "What was the average GPU utilisation of the completed runs of {project} in {month}?"),
    "memory": ("What was the peak GPU memory in GB used by run {run}?", "How much GPU memory did run {run} peak at?"),
    "storage": ("What were the data storage costs of the {team} team in {quarter}?",
                "How much did the {team} team pay for data storage in {quarter}?"),
    "salary": ("What is the annual salary of {lead}, the lead of the {team} team?",
               "How much does {lead} earn per year?"),
}  # fmt: skip


def _u1_candidates(world: World) -> list[Candidate]:
    out: list[Candidate] = []
    for measure in U1_MEASURES:
        for project in world.real_projects():
            run = next(r for r in world.counted_runs() if r.project_code == project.code and r.status == "completed")
            payload = {"kind": "measure", "measure": measure, "code": project.code, "quarter": "Q3",
                       "month": "2026-08", "run": run.run_id}  # fmt: skip
            out.append((("measure", measure), payload))
    names = {p.name for p in world.projects}
    decoy_words = [_codename(world.project(p.decoy_of)) for p in world.projects if p.decoy_of]
    for project in world.real_projects():
        word = _codename(project)
        if world.hard and word not in decoy_words:
            continue  # hard mode: resemble a decoy (same codename word, another suffix)
        for team, (suffix, _, _) in DECOY_STYLE.items():
            name = f"{word.capitalize()} {suffix}"
            if team != project.team and name not in names:
                out.append((("project", suffix), {"kind": "project", "name": name, "quarter": "Q2"}))
    return out


def _u1(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    quarter = _quarter_text(c["quarter"], phrasing)
    if c["kind"] == "project":
        name = c["name"]
        if phrasing == "easy":
            text = (
                f"What is the total GPU cost in USD of the completed runs of project {name} that started in {quarter}?"
            )
        else:
            text = f"How much did the {name} project spend on GPUs in {quarter}?"
        evidence = [_ev(PROJECT_INDEX_MD, f"no project named {name}")]
        note = f"No project is called {name}; the name only resembles real or decoy project names."
        params: dict[str, Any] = {"kind": "project", "project": name}
    else:
        project = world.project(c["code"])
        team = project.team
        values = {
            "project": _project_ref(project, phrasing, rng),
            "team": team,
            "quarter": quarter,
            "month": _month_name(c["month"]) + (" 2026" if phrasing == "easy" else ""),
            "run": c["run"],
            "lead": world.person(world.team(team).lead_id).name,
        }
        text = U1_MEASURES[c["measure"]][0 if phrasing == "easy" else 1].format(**values)
        source = DIRECTORY_CSV if c["measure"] == "salary" else EXPERIMENTS_DB
        evidence = [_ev(source, f"no column or document records {c['measure']}")]
        note = f"The corpus never records {c['measure']}."
        params = {"kind": "measure", "measure": c["measure"]}
    return Question("U1", phrasing, text, _abstain("U1"), evidence, "independent", params, note)


# ------------------------------------------------------------------------------------------------- U2 conflict


def _u2_candidates(world: World) -> list[Candidate]:
    return [((conflict.fact_id,), {"conflict": conflict}) for conflict in world.conflicts]


def _u2(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    conflict = c["conflict"]
    if conflict.attribute == "planned_headcount_2027":
        team = conflict.subject
        text = (
            f"What is the approved headcount of the {team} team for next year (the year after 2026)?"
            if phrasing == "easy"
            else f"How many people is the {team} team approved to have next year?"
        )
        params: dict[str, Any] = {"kind": "headcount", "team": team}
    else:
        project = world.project(conflict.subject)
        ref = _project_ref(project, phrasing, rng)
        text = f"On what date did project {ref} start?" if phrasing == "easy" else f"When did {ref} kick off?"
        params = {"kind": "start_date", "project": ref}
    evidence = [_ev(s.source, f"dated {s.date.isoformat()}: {s.value}") for s in conflict.statements]
    values = " vs ".join(f"{s.value} ({s.source})" for s in conflict.statements)
    note = f"{conflict.description}: {values}; same ISO week, no precedence rule."
    return Question("U2", phrasing, text, _abstain("U2"), evidence, "independent", params, note)


# --------------------------------------------------------------------------------------------- U3 out of range

DATA_FIRST_MONTH, DATA_LAST_MONTH = DATA_MONTHS[0], DATA_MONTHS[-1]


def u3_periods(world: World) -> dict[str, tuple[list[str], str]]:
    """anchor -> (months, wording) of out-of-range periods; relative anchors follow the first and last recorded run."""
    first = month_of(min(r.start_ts.date() for r in world.runs))
    last = month_of(max(r.start_ts.date() for r in world.runs))
    quarter_start = f"{last[:5]}{3 * ((int(last[5:7]) - 1) // 3) + 1:02d}"
    periods = {
        "end_of_2025": (["2025-12"], "the last month of 2025"),
        "before_first_run": ([_shift_month(first, -1)], "the month before the first recorded run"),
        "after_last_run": ([_shift_month(last, 1)], "the month after the last recorded run"),
        "two_after_last_run": ([_shift_month(last, d) for d in (1, 2)], "the two months after the last recorded run"),
        "quarter_after_last_run": (
            [_shift_month(quarter_start, d) for d in (3, 4, 5)],
            "the quarter after the last quarter with any recorded runs",
        ),
    }
    for months, _ in periods.values():
        if any(DATA_FIRST_MONTH <= m <= DATA_LAST_MONTH for m in months):
            raise AssertionError(f"out-of-range period {months} overlaps the data")
    return periods


def _u3_candidates(world: World) -> list[Candidate]:
    out: list[Candidate] = []
    for anchor in ("end_of_2025", "before_first_run", "after_last_run"):
        for currency in ("EUR", "GBP"):
            out.append((("fx", anchor), {"kind": "fx", "anchor": anchor, "currency": currency}))
    for anchor in ("end_of_2025", "before_first_run"):
        for gpu_type in GPU_TYPES:
            out.append((("rate", anchor), {"kind": "rate", "anchor": anchor, "gpu_type": gpu_type}))
    for anchor in ("after_last_run", "two_after_last_run"):
        for team in TEAMS:
            out.append((("spend", anchor), {"kind": "spend", "anchor": anchor, "team": team}))
    for project in world.real_projects():
        out.append((("budget", "quarter_after_last_run"), {"kind": "budget", "anchor": "quarter_after_last_run",
                                                           "code": project.code}))  # fmt: skip
    return out


def _u3(world: World, c: dict[str, Any], phrasing: str, rng: random.Random) -> Question:
    kind, anchor, easy = c["kind"], c["anchor"], phrasing == "easy"
    months, wording = u3_periods(world)[anchor]
    relative = anchor != "end_of_2025"
    params: dict[str, Any] = {"kind": kind, "anchor": anchor, "months": months}
    if kind == "fx":
        currency = c["currency"]
        text = (
            f"In the monthly FX table, how many USD was one {currency} worth in {wording}?"
            if easy
            else f"What {currency}-to-dollar rate applied to expenses in {wording}?"
        )
        evidence = [_ev(FX_CSV, f"months {DATA_FIRST_MONTH}..{DATA_LAST_MONTH} only")]
        params["currency"] = currency
    elif kind == "rate":
        gpu_type = c["gpu_type"]
        text = (
            f"What was the rate in USD per GPU-hour for {gpu_type} in {wording}?"
            if easy
            else f"What did an hour on an {gpu_type} GPU cost in {wording}?"
        )
        evidence = [_ev(RATE_CARD_XLSX, "rates from 2026-01-01 only"), _ev(PRICING_MEMO_PDF, "2026 rates only")]
        params["gpu_type"] = gpu_type
    elif kind == "spend":
        team = c["team"]
        when = f"{'in' if len(months) == 1 else 'over'} {wording}"
        text = (
            f"What was the total GPU spend of the {team} team's projects {when}?"
            if easy
            else f"What did the {team} team spend on GPUs {when}?"
        )
        evidence = [_ev(SPEND_CHART_PNG, f"{DATA_FIRST_MONTH}..{DATA_LAST_MONTH} only")]
        params["team"] = team
    else:
        ref = _project_ref(world.project(c["code"]), phrasing, rng)
        text = (
            f"What is the GPU budget of project {ref} for {wording}?"
            if easy
            else f"What GPU budget does {ref} have for {wording}?"
        )
        evidence = [_ev(BUDGETS_XLSX, "quarters of 2026 only")]
        params["project"] = ref
    if relative or kind == "spend":
        evidence.append(_ev(EXPERIMENTS_DB, f"runs start from {DATA_FIRST_MONTH} to {DATA_LAST_MONTH}"))
    note = (f"'{wording}' is {_month_range(months)}, entirely outside the data (2026-01-01 to 2026-10-31); nothing in "
            "the corpus covers it.")  # fmt: skip
    return Question("U3", phrasing, text, _abstain("U3"), evidence, "independent", params, note)


def _over_threshold(world: World, months: Sequence[str]) -> list[Run]:
    """The runs an A4 question must check for an approval id: those above the threshold that started in `months`."""
    return [
        r
        for r in world.counted_runs()
        if r.gpu_hours is not None
        and r.gpu_hours > APPROVAL_THRESHOLD_GPU_HOURS
        and month_of(r.start_ts.date()) in months
    ]


# template -> the records its gold computation reads, by source (see `records_note`)
RECORDS: dict[str, Callable[[World, dict[str, Any]], dict[str, int]]] = {
    "A1": lambda w, c: run_records(w, c["runs"]),
    "A2": lambda w, c: run_records(w, c["runs"]),
    "A3": lambda w, c: {**run_records(w, c["runs"]), "xlsx budget": 1},
    "A4": lambda w, c: run_records(w, _over_threshold(w, c["period"][1])),
    "A5": lambda w, c: {"docx minutes decision": 1, "db eval_results": 1},
    "A6": lambda w, c: expense_records(w, c["lines"]),
    "A7": lambda w, c: {"png chart bar": 1, f"{w.report_path('X', 'Q1').rsplit('.', 1)[1]} report figure": 1},
    "A8": lambda w, c: expense_records(w, c["lines"]),
    "A9": lambda w, c: run_records(w, c["runs"]),
}

TEMPLATES: dict[str, Template] = {
    "A1": Template(_a1_candidates, _a1),
    "A2": Template(_a2_candidates, _a2),
    "A3": Template(_a3_candidates, _a3),
    "A4": Template(_a4_candidates, _a4),
    "A5": Template(_a5_candidates, _a5),
    "A6": Template(_a6_candidates, _a6),
    "A7": Template(_a7_candidates, _a7),
    "A8": Template(_a8_candidates, _a8),
    "A9": Template(_a9_candidates, _a9),
    "U1": Template(_u1_candidates, _u1),
    "U2": Template(_u2_candidates, _u2),
    "U3": Template(_u3_candidates, _u3),
}
