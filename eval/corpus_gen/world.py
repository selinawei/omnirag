"""Seeded world model of the Halcyon Applied AI Lab, the fictional organisation behind the evaluation corpus.

`build_world(seed, difficulty)` returns a `World` of plain dataclasses. The renderers turn it into files and the
question generator computes gold answers with the `World` helper methods. All randomness comes from
`random.Random` instances seeded with a string derived from `seed`; nothing reads the clock.

Conventions that gold answers depend on (the policy documents of the corpus state the same rules):

- Times are UTC. A run is priced at the rate in force on the date its `start_ts` falls on. No run crosses a calendar
  month boundary, so a month (or quarter) filter on start or end time selects the same runs and the 2026-08-01 rate
  change never splits a run. `running` runs exist only in the last week (from 2026-10-25) and have no end and no
  GPU-hours.
- `gpu_hours = num_gpus x duration in hours`; durations are whole multiples of 3 minutes, so the value is exact to
  2 decimals and `gpu_minutes = gpu_hours x 60` is an integer.
- Billable runs are those with a status in `BILLABLE_STATUSES` (all runs that consumed GPU time). Retracted runs
  (hard mode) are duplicates and never count for anything.
- Money uses `Decimal`. Per-item values (`World.run_cost`, `World.expense_usd`) are exact and unrounded; aggregates
  (`World.gpu_cost`, `World.team_gpu_spend`, `World.usd_total`) sum the exact values and round to cents
  (ROUND_HALF_UP) once, at the end.
- Travel caps are in USD. The policy version in force for an expense is the latest one effective on the expense
  date; non-USD amounts convert with the FX rate of the expense month. No capped expense lies within 3 % of a cap.
- Facts that two sources state differently are listed in `World.conflicts`; the matching dataclass field is `None`
  so that no renderer states a third value.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import random
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from functools import cached_property
from typing import Literal

ORG_NAME = "Halcyon Applied AI Lab"
EMAIL_DOMAIN = "halcyon.example"
TEAMS = ("Speech", "Vision", "Language", "Platform")
TEAM_CODES = {"Speech": "SPC", "Vision": "VIS", "Language": "LNG", "Platform": "PLT"}
OFFICES = {"Boston": "USD", "London": "GBP"}  # office -> local currency

GPU_TYPES = ("A100-80G", "H100", "H200", "L40S")
NUM_GPUS = (1, 2, 4, 8)
BILLABLE_STATUSES = ("completed", "failed", "cancelled")
QUARTERS = ("Q1", "Q2", "Q3", "Q4")

DATA_START = date(2026, 1, 1)
DATA_END = date(2026, 10, 31)  # nothing in the corpus happens after this day
RUNS_START = date(2026, 1, 5)
LAST_WEEK_START = date(2026, 10, 25)  # only runs starting on or after this day may still be running
RATE_CHANGE_DATE = date(2026, 8, 1)
RATE_EXCEPTION_GPU = "H200"  # keeps its January rate after RATE_CHANGE_DATE
APPROVAL_THRESHOLD_GPU_HOURS = 512  # runs above this need an approval id (compute usage policy)
LEGACY_TABLE = "runs_legacy_janfeb"
LEGACY_TABLE_END = date(2026, 3, 1)  # hard mode: runs starting before this day live only in LEGACY_TABLE
TRAVEL_POLICY_DATES = {"v1": date(2026, 1, 1), "v2": date(2026, 6, 15)}

RUN_COUNTS = {"easy": 900, "hard": 1500}  # hard includes the retracted duplicates
HARD_RETRACTED = 36  # about 3 % of the completed runs
EXPENSE_COUNT = 400
PARTITIONS = ("main", "burst", "interactive")  # where a run is recorded: experiments.db, e-mails, weekly notes
INTERACTIVE_MAX_GPUS = 2
INTERACTIVE_MAX_MINUTES = 480
WIKI_UPDATED = date(2026, 9, 30)  # "last updated" date of the team wiki pages
REPORT_DATES = {"Q2": date(2026, 7, 3), "Q3": date(2026, 10, 2)}  # quarterly team reports
MODEL_REVIEWS = (("Q2 model review", date(2026, 6, 18), 4), ("Q3 model review", date(2026, 9, 18), 5))

UNRECORDED_FACTS = (
    "energy consumption (kWh) of GPU runs",
    "carbon emissions of training runs",
    "GPU utilisation percentage of runs",
    "peak GPU memory of runs",
    "data storage costs",
    "salaries and compensation",
)

FIRST_NAMES = (
    "Amara", "Bastian", "Camille", "Dmitri", "Elena", "Farah", "Gideon", "Hana", "Ilya", "Jonah", "Keiko", "Lucas",
    "Mira", "Nikhil", "Olivia", "Priya", "Quentin", "Rosa", "Samir", "Tessa", "Umar", "Vera", "Wesley", "Ximena",
    "Yusuf", "Zara", "Anton", "Beatriz", "Caleb", "Daria", "Emeka", "Freya", "Goran", "Helena", "Idris", "Juno",
)  # fmt: skip
LAST_NAMES = (
    "Abbott", "Brennan", "Castillo", "Delacroix", "Eriksen", "Fontaine", "Garrison", "Hollis", "Ivanova", "Jaramillo",
    "Kowalski", "Lindqvist", "Moreau", "Nakamura", "Okafor", "Petrov", "Quinlan", "Rasmussen", "Sandoval",
    "Takahashi", "Underwood", "Valdez", "Whitfield", "Xu", "Yamamoto", "Zielinski", "Achebe", "Bergstrom",
    "Carvalho", "Dunmore", "Engel", "Farrow", "Gallo", "Haddad", "Iyer", "Jensen",
)  # fmt: skip

# team -> (codename, official name, colloquial aliases); each world picks 2-3 per team
PROJECT_POOL = {
    "Speech": (
        ("ORCA", "Orca Streaming ASR", ("the streaming speech project", "real-time ASR", "the live captioning model")),
        ("WREN", "Wren Speaker Diarization", ("the diarization work", "the who-spoke-when project")),
        ("LARK", "Lark Multilingual TTS", ("the text-to-speech project", "the voice synthesis effort")),
        ("TERN", "Tern Keyword Spotting", ("the wake-word project", "on-device keyword spotting")),
    ),
    "Vision": (
        ("HAWK", "Hawk Shelf Detection", ("the retail shelf detector", "the shelf-scanning model")),
        ("MOTH", "Moth Document OCR", ("the OCR project", "the document reading model")),
        ("KITE", "Kite Video Segmentation", ("the video segmentation project", "the frame segmenter")),
        ("FINCH", "Finch Defect Inspection", ("the factory inspection model", "the defect detector")),
    ),
    "Language": (
        ("HERON", "Heron Support Assistant", ("the support chatbot", "the customer-support LLM")),
        ("IBIS", "Ibis Contract Summarizer", ("the legal summarization project", "the contract summaries work")),
        ("PLOVER", "Plover Code Review Bot", ("the code review assistant", "the PR bot")),
        ("EGRET", "Egret Search Reranker", ("the reranking project", "the search relevance model")),
    ),
    "Platform": (
        ("KESTREL", "Kestrel Inference Gateway", ("the serving gateway", "the inference platform")),
        ("FALCON", "Falcon Training Scheduler", ("the job scheduler", "the cluster scheduler")),
        ("SWIFT", "Swift Eval Harness", ("the evaluation harness", "the benchmark runner")),
        ("OSPREY", "Osprey Feature Store", ("the feature store", "the shared embeddings cache")),
    ),
}
# decoy team -> (name suffix, code suffix, aliases); a decoy is "<Codename> <suffix>" of a real project in another team
DECOY_STYLE = {
    "Speech": ("Audio Archive", "AA", ("the audio archive", "the recordings store")),
    "Vision": ("Label Studio", "LS", ("the labelling tool", "the annotation studio")),
    "Language": ("Prompt Library", "PL", ("the prompt library", "the shared prompt repo")),
    "Platform": ("Data Pipeline", "DP", ("the ingestion pipeline", "the data pipeline")),
}

# team -> (benchmark, metric, lower_is_better, base range); the first entries are the headline candidates
BENCHMARKS = {
    "Speech": (
        ("librispeech-test-clean", "WER", True, (4.0, 7.0)),
        ("librispeech-test-other", "WER", True, (8.0, 13.0)),
        ("callcenter-v2", "WER", True, (12.0, 20.0)),
        ("streaming-latency-p50", "latency_ms", True, (120.0, 260.0)),
    ),
    "Vision": (
        ("coco-val2017", "mAP", False, (38.0, 48.0)),
        ("shelf-v3", "mAP", False, (52.0, 64.0)),
        ("imagenet-1k-val", "accuracy", False, (78.0, 85.0)),
        ("edge-latency-p50", "latency_ms", True, (18.0, 45.0)),
    ),
    "Language": (
        ("mmlu", "accuracy", False, (55.0, 68.0)),
        ("gsm8k", "accuracy", False, (48.0, 70.0)),
        ("support-qa", "accuracy", False, (70.0, 82.0)),
        ("generation-latency-p50", "latency_ms", True, (220.0, 480.0)),
    ),
    "Platform": (
        ("serve-bench-p50", "latency_ms", True, (35.0, 60.0)),
        ("serve-bench-p95", "latency_ms", True, (90.0, 160.0)),
        ("regression-suite", "accuracy", False, (93.0, 98.0)),
    ),
}
HEADLINE_CANDIDATES = {"Speech": 3, "Vision": 3, "Language": 3, "Platform": 2}
BENCHMARK_SPECS = {name: (metric, lower, base) for specs in BENCHMARKS.values() for name, metric, lower, base in specs}
PERCENT_METRIC_CAP = 99.9  # percentage metrics (all but latency_ms) never exceed this, even after noise

JAN_RATES = {"A100-80G": ("1.79", "1.89", "1.99"), "H100": ("2.69", "2.79", "2.89"),
             "H200": ("3.49", "3.59", "3.69"), "L40S": ("0.89", "0.99", "1.09")}  # fmt: skip
AUG_RATE_DELTAS = {"A100-80G": ("-0.20", "-0.25", "-0.30"), "H100": ("-0.30", "-0.35", "-0.40"),
                   "L40S": ("0.10", "0.15")}  # fmt: skip
GPU_TYPE_WEIGHTS = {"A100-80G": 3.0, "H100": 3.0, "H200": 2.2, "L40S": 1.8}

# (name, city, currency, first day, last day, focus team)
EVENTS = (
    ("MLSys Practitioners Meetup 2026", "Austin", "USD", date(2026, 3, 17), date(2026, 3, 19), "Platform"),
    ("EuroSpeech Forum 2026", "Lisbon", "EUR", date(2026, 4, 21), date(2026, 4, 24), "Speech"),
    ("Applied Vision Summit 2026", "Edinburgh", "GBP", date(2026, 6, 9), date(2026, 6, 11), "Vision"),
    ("Perception Workshop 2026", "Munich", "EUR", date(2026, 6, 29), date(2026, 7, 1), "Vision"),
    ("Language Systems Conference 2026", "Vienna", "EUR", date(2026, 7, 13), date(2026, 7, 16), "Language"),
    ("Open Models Symposium 2026", "London", "GBP", date(2026, 8, 24), date(2026, 8, 26), "Language"),
    ("Speech and Audio Week 2026", "Dublin", "EUR", date(2026, 9, 14), date(2026, 9, 17), "Speech"),
    ("AI Infrastructure Forum 2026", "Seattle", "USD", date(2026, 10, 6), date(2026, 10, 8), "Platform"),
)
SHORT_TRIPS = 12
TRIP_CITIES = (("New York", "USD"), ("Chicago", "USD"), ("San Francisco", "USD"), ("Manchester", "GBP"),
               ("Paris", "EUR"), ("Amsterdam", "EUR"))  # fmt: skip
TRIP_PURPOSES = ("customer visit", "partner workshop", "recruiting event")
# (description, USD low, USD high, team or None for everyone)
HARDWARE_ITEMS = (
    ("Laptop (64 GB RAM)", 1800, 3200, None),
    ("External monitor", 250, 700, None),
    ("Docking station", 150, 350, None),
    ("Headset", 80, 300, None),
    ("NVMe SSD (4 TB)", 250, 600, None),
    ("GPU workstation", 6000, 14000, None),
    ("Microphone array kit", 400, 1500, "Speech"),
    ("Camera rig", 800, 3000, "Vision"),
)
SOFTWARE_ITEMS = (
    ("Annotation tool licence (monthly)", 50, 400, None),
    ("Cloud notebook seats (monthly)", 100, 600, None),
    ("Experiment tracking seats (monthly)", 200, 900, None),
    ("Profiler licence (annual)", 500, 2000, None),
    ("IDE licence (annual)", 150, 600, None),
    ("Transcription API credits", 100, 1200, "Speech"),
    ("Load-testing service (monthly)", 150, 800, "Platform"),
)
CAP_BANDS = ("below", "between", "above")  # below both versions' caps, between them, above both
CAP_BAND_WEIGHTS = (55, 25, 20)

CENT = Decimal("0.01")


@dataclass(frozen=True)
class Scale:
    """Size knobs of a world.

    `BASE` is the scale of core_easy, core_hard and dev and reproduces them byte for byte. A multi-source scale
    (`LARGE`) also spreads the records over more formats: some runs are recorded only in the burst-partition
    statements (e-mail) or in the weekly notes (interactive partition), the London office's expenses go to their own
    workbook, team reports are slide decks, and there are weekly notes for every week.
    """

    name: str
    run_counts: tuple[int, int]  # (easy, hard); hard includes the retracted duplicates
    retracted: int  # hard mode: retracted duplicate rows
    expense_count: int
    short_trips: int
    attendees: tuple[int, int, int, int]  # per event: (min, max) of the focus team, (min, max) of other teams
    violations: tuple[int, int]  # (min, max) runs above the approval threshold without an approval id
    extra_benchmarks: tuple[int, ...]  # choices of the number of non-headline benchmarks of a completed run
    burst_share: float = 0.0  # share of the runs on the burst partition
    interactive_share: float = 0.0  # share of the small runs (<= 2 GPUs, <= 8 hours) on the interactive partition
    start_date_conflicts: int = 1  # projects whose start date two sources state differently
    min_records: tuple[tuple[str, int], ...] = ()  # question template -> records a question must touch at least

    @property
    def multi_source(self) -> bool:
        return self.burst_share > 0 or self.interactive_share > 0

    def min_records_of(self, template: str) -> int:
        return dict(self.min_records).get(template, 0)


BASE = Scale("base", (RUN_COUNTS["easy"], RUN_COUNTS["hard"]), HARD_RETRACTED, EXPENSE_COUNT, SHORT_TRIPS,
             (2, 4, 0, 2), (3, 8), (0, 1, 1, 2))  # fmt: skip
LARGE = Scale(
    "large", (3700, 4000), 80, 1500, 60, (4, 7, 1, 3), (8, 14), (0, 0, 0, 1),
    burst_share=0.22, interactive_share=0.3, start_date_conflicts=2,
    min_records=(("A1", 150), ("A2", 120), ("A3", 100), ("A6", 50), ("A8", 40)),
)  # fmt: skip
SCALES = {s.name: s for s in (BASE, LARGE)}


# ---------------------------------------------------------------------------------------------------------- records


@dataclass
class Person:
    person_id: str
    name: str
    first_name: str
    last_name: str
    team: str
    role: str
    email: str
    start_date: date
    office: str


@dataclass
class Team:
    name: str
    lead_id: str
    planned_headcount_2027: int | None  # None: two sources disagree, see World.conflicts


@dataclass
class Project:
    code: str
    name: str
    aliases: list[str]
    team: str
    lead_id: str
    start_date: date | None  # None: two sources disagree, see World.conflicts
    status: str  # "active", or "on hold" (no runs start after 2026-09-30)
    headline_benchmark: str  # every completed run of the project is evaluated on it
    is_decoy: bool = False  # hard mode: shares its codename with the real project `decoy_of`
    decoy_of: str | None = None


@dataclass
class GpuRate:
    gpu_type: str
    effective_from: date
    usd_per_gpu_hour: Decimal


@dataclass
class Run:
    run_id: str
    project_code: str
    owner_id: str
    gpu_type: str
    num_gpus: int
    start_ts: datetime
    end_ts: datetime | None  # None while running
    gpu_hours: Decimal | None  # None while running
    status: str
    approval_id: str | None = None
    retracted: bool = False  # hard mode only: a duplicate that must not be counted
    duplicate_of: str | None = None  # generator-private: the run a retracted row duplicates
    partition: str = "main"  # PARTITIONS; only a multi-source scale uses the others

    @property
    def gpu_minutes(self) -> int | None:
        return None if self.gpu_hours is None else int(self.gpu_hours * 60)


@dataclass
class EvalResult:
    run_id: str
    benchmark: str
    metric: str
    value: Decimal


@dataclass
class Budget:
    project_code: str
    quarter: str
    amount_usd: Decimal  # GPU compute budget, a multiple of 500


@dataclass
class Expense:
    expense_id: str
    person_id: str
    date: date
    category: str
    amount: Decimal
    currency: str
    description: str
    kind: str  # generator-private: registration, airfare, hotel, per_diem, local_transport, hardware, software


@dataclass
class FxRate:
    month: str  # "2026-07"
    currency: str
    usd_per_unit: Decimal


@dataclass
class TravelPolicy:
    version: str
    effective_from: date
    per_diem_cap_usd: Decimal  # per day, applies to "Per diem" claims
    conference_cap_usd: Decimal  # per conference registration


@dataclass
class Decision:
    """A model review decision: the run selected as the release checkpoint of a project."""

    meeting: str
    meeting_date: date
    project_code: str
    run_id: str
    benchmark: str
    metric: str
    release_deadline: date


@dataclass
class QuarterlyReport:
    team: str
    quarter: str
    report_date: date
    headcount: int  # current members, consistent with the directory
    gpu_spend_reported_usd: dict[str, Decimal]  # month -> preliminary figure, below the actual spend


@dataclass
class Statement:
    source: str  # corpus path, relative to files/
    date: date  # date the source carries
    value: str


@dataclass
class ConflictFact:
    """A fact two sources of the same week state differently, with no rule saying which wins.

    Only the listed sources may state the fact; no other file may mention it.
    """

    fact_id: str
    subject: str  # team name or project code
    attribute: str  # "planned_headcount_2027" or "start_date"
    description: str
    statements: list[Statement]


# ------------------------------------------------------------------------------------------------------ helpers


def cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def month_of(day: date) -> str:
    return f"{day.year:04d}-{day.month:02d}"


def quarter_of(day: date) -> str:
    return f"Q{(day.month - 1) // 3 + 1}"


def quarter_months(quarter: str) -> list[str]:
    first = 3 * (int(quarter[1]) - 1) + 1
    return [f"2026-{m:02d}" for m in range(first, first + 3)]


def iso_utc(ts: datetime) -> str:
    return ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def team_wiki_path(team: str) -> str:
    return f"wiki/teams/{team.lower()}.md"


def team_report_path(team: str, quarter: str, extension: str = "docx") -> str:
    return f"reports/2026-{quarter}_{team.lower()}_report.{extension}"


def _encode(value: object) -> str:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return iso_utc(value)
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"cannot encode {type(value).__name__}")


# -------------------------------------------------------------------------------------------------------- world


@dataclass
class World:
    seed: int
    difficulty: str
    org_name: str
    teams: list[Team]
    people: list[Person]
    projects: list[Project]  # real projects first, then decoys (hard mode)
    gpu_rates: list[GpuRate]
    runs: list[Run]  # ordered by run_id, which follows start time
    eval_results: list[EvalResult]
    budgets: list[Budget]
    expenses: list[Expense]
    fx_rates: list[FxRate]
    travel_policies: list[TravelPolicy]
    decisions: list[Decision]
    quarterly_reports: list[QuarterlyReport]
    conflicts: list[ConflictFact]
    unrecorded_facts: list[str]
    scale: Scale = BASE

    def to_json(self) -> str:
        data = dataclasses.asdict(self)
        if self.scale == BASE:  # the base-scale JSON (and its fingerprint) stays what it was before scales existed
            del data["scale"]
            for run in data["runs"]:
                del run["partition"]
        return json.dumps(data, default=_encode, sort_keys=True, indent=1)

    @property
    def multi_source(self) -> bool:
        return self.scale.multi_source

    @property
    def hard(self) -> bool:
        return self.difficulty == "hard"

    # lookups ---------------------------------------------------------------------------------------------------

    @cached_property
    def _people_by_id(self) -> dict[str, Person]:
        return {p.person_id: p for p in self.people}

    @cached_property
    def _projects_by_code(self) -> dict[str, Project]:
        return {p.code: p for p in self.projects}

    @cached_property
    def _runs_by_id(self) -> dict[str, Run]:
        return {r.run_id: r for r in self.runs}

    @cached_property
    def _evals_by_run(self) -> dict[str, list[EvalResult]]:
        out: dict[str, list[EvalResult]] = {}
        for e in self.eval_results:
            out.setdefault(e.run_id, []).append(e)
        return out

    @cached_property
    def _fx_table(self) -> dict[tuple[str, str], Decimal]:
        return {(f.month, f.currency): f.usd_per_unit for f in self.fx_rates}

    def person(self, person_id: str) -> Person:
        return self._people_by_id[person_id]

    def project(self, code: str) -> Project:
        return self._projects_by_code[code]

    def run(self, run_id: str) -> Run:
        return self._runs_by_id[run_id]

    def team(self, name: str) -> Team:
        return next(t for t in self.teams if t.name == name)

    def team_members(self, team: str) -> list[Person]:
        return [p for p in self.people if p.team == team]

    def real_projects(self) -> list[Project]:
        return [p for p in self.projects if not p.is_decoy]

    def conflict(self, fact_id: str) -> ConflictFact:
        return next(c for c in self.conflicts if c.fact_id == fact_id)

    def run_table(self, run: Run) -> str:
        """SQLite table holding the run: hard mode keeps runs starting in January-February in the legacy table."""
        return LEGACY_TABLE if self.hard and run.start_ts.date() < LEGACY_TABLE_END else "runs"

    def run_source(self, run: Run) -> str:
        """Where the run is recorded: its SQLite table (`run_table`), or `burst` / `interactive` for the runs of
        those partitions (burst statements, weekly notes)."""
        return self.run_table(run) if run.partition == "main" else run.partition

    def report_path(self, team: str, quarter: str) -> str:
        return team_report_path(team, quarter, "pptx" if self.multi_source else "docx")

    def counted_runs(self) -> list[Run]:
        """All runs except retracted duplicates."""
        return [r for r in self.runs if not r.retracted]

    def eval_value(self, run_id: str, benchmark: str) -> Decimal:
        return next(e.value for e in self._evals_by_run.get(run_id, []) if e.benchmark == benchmark)

    def evals_of(self, run_id: str) -> list[EvalResult]:
        return list(self._evals_by_run.get(run_id, []))

    # money -----------------------------------------------------------------------------------------------------

    def rate(self, gpu_type: str, on: date) -> Decimal:
        """USD per GPU-hour of `gpu_type` in force on day `on`."""
        periods = [r for r in self.gpu_rates if r.gpu_type == gpu_type and r.effective_from <= on]
        if not periods:
            raise KeyError(f"no {gpu_type} rate in force on {on}")
        return max(periods, key=lambda r: r.effective_from).usd_per_gpu_hour

    def run_cost(self, run: Run) -> Decimal:
        """Exact, unrounded cost: GPU-hours times the rate in force on the run's start date."""
        if run.gpu_hours is None:
            raise ValueError(f"{run.run_id} is still running and has no cost yet")
        return run.gpu_hours * self.rate(run.gpu_type, run.start_ts.date())

    def gpu_cost(self, runs: Iterable[Run]) -> Decimal:
        """Total cost of `runs`, summed exactly and rounded to cents once."""
        return cents(sum((self.run_cost(r) for r in runs), Decimal(0)))

    def team_gpu_spend(self, team: str, month: str) -> Decimal:
        """GPU spend of a team's projects in a month: billable, counted runs by start month, rounded to cents."""
        codes = {p.code for p in self.projects if p.team == team}
        return self.gpu_cost(
            r
            for r in self.counted_runs()
            if r.project_code in codes and r.status in BILLABLE_STATUSES and month_of(r.start_ts.date()) == month
        )

    def fx(self, month: str, currency: str) -> Decimal:
        """USD per unit of `currency` in `month` ("2026-07"); USD is 1."""
        return Decimal(1) if currency == "USD" else self._fx_table[(month, currency)]

    def expense_usd(self, expense: Expense) -> Decimal:
        """Exact, unrounded USD value of an expense at its month's FX rate."""
        return expense.amount * self.fx(month_of(expense.date), expense.currency)

    def usd_total(self, expenses: Iterable[Expense]) -> Decimal:
        """USD total of `expenses`, summed exactly and rounded to cents once."""
        return cents(sum((self.expense_usd(e) for e in expenses), Decimal(0)))

    def travel_policy_on(self, day: date) -> TravelPolicy:
        """The travel policy version in force on `day`."""
        return max((p for p in self.travel_policies if p.effective_from <= day), key=lambda p: p.effective_from)


# ---------------------------------------------------------------------------------------------------- generation


def build_world(seed: int, difficulty: Literal["easy", "hard"], scale: Scale | str = BASE) -> World:
    """Build the world for `seed`; the same arguments always give the same world."""
    if difficulty not in RUN_COUNTS:
        raise ValueError(f"difficulty must be 'easy' or 'hard', got {difficulty!r}")
    scale = SCALES[scale] if isinstance(scale, str) else scale
    hard = difficulty == "hard"
    people = _make_people(_rng(seed, "people"))
    teams = [Team(t, next(p.person_id for p in people if p.team == t and p.role == "lead"), None) for t in TEAMS]
    projects = _make_projects(_rng(seed, "projects"), people, hard)
    gpu_rates = _make_gpu_rates(_rng(seed, "rates"))
    total = scale.run_counts[1 if hard else 0]
    runs = _make_runs(_rng(seed, "runs"), people, projects, total, hard, scale, _rng(seed, "partitions"))
    eval_results = _make_eval_results(_rng(seed, "evals"), projects, runs, scale.extra_benchmarks)
    fx_rates = _make_fx_rates(_rng(seed, "fx"))
    travel_policies = _make_travel_policies(_rng(seed, "travel"))
    expenses = _make_expenses(_rng(seed, "expenses"), people, travel_policies, fx_rates, scale)
    world = World(
        seed=seed,
        difficulty=difficulty,
        org_name=ORG_NAME,
        teams=teams,
        people=people,
        projects=projects,
        gpu_rates=gpu_rates,
        runs=runs,
        eval_results=eval_results,
        budgets=[],
        expenses=expenses,
        fx_rates=fx_rates,
        travel_policies=travel_policies,
        decisions=[],
        quarterly_reports=[],
        conflicts=[],
        unrecorded_facts=list(UNRECORDED_FACTS),
        scale=scale,
    )
    # The remaining parts are derived from runs and costs, so they use the same helpers as gold computation.
    world.budgets = _make_budgets(_rng(seed, "budgets"), world)
    world.quarterly_reports = _make_quarterly_reports(_rng(seed, "reports"), world)
    world.decisions = _make_decisions(_rng(seed, "decisions"), world)
    world.conflicts = _make_conflicts(_rng(seed, "conflicts"), world)
    return world


def _rng(seed: int, part: str) -> random.Random:
    """An independent stream per world part, so changing one part leaves the others unchanged."""
    return random.Random(f"halcyon:{seed}:{part}")


def _dec(x: float, places: int = 2) -> Decimal:
    return Decimal(f"{x:.{places}f}")


def _round_to(value: Decimal, step: int, rounding: str = ROUND_HALF_UP) -> Decimal:
    return (value / step).quantize(Decimal(1), rounding=rounding) * step


def _make_people(rng: random.Random) -> list[Person]:
    n = rng.randint(26, 30)
    sizes = dict.fromkeys(TEAMS, 6)
    for _ in range(n - 24):
        sizes[rng.choice(TEAMS)] += 1
    pm_teams = rng.sample(TEAMS, 2)
    slots: list[tuple[str, str]] = []
    for team in TEAMS:
        roles = ["lead"] + (["program manager"] if team in pm_teams else [])
        rest = sizes[team] - len(roles)
        scientists = 1 if team == "Platform" else rest // 2 + 1
        roles += ["research scientist"] * scientists + ["engineer"] * (rest - scientists)
        slots += [(team, role) for role in roles]
    rng.shuffle(slots)
    firsts, lasts = rng.sample(FIRST_NAMES, n), rng.sample(LAST_NAMES, n)
    people = []
    for i, ((team, role), first, last) in enumerate(zip(slots, firsts, lasts, strict=True), start=1):
        weeks = 200 if role == "lead" else 360  # Mondays from 2019-01-07 to 2022-11 (leads) or 2025-11
        people.append(
            Person(
                person_id=f"P{i:03d}",
                name=f"{first} {last}",
                first_name=first,
                last_name=last,
                team=team,
                role=role,
                email=f"{first.lower()}.{last.lower()}@{EMAIL_DOMAIN}",
                start_date=date(2019, 1, 7) + timedelta(weeks=rng.randrange(weeks)),
                office="London" if rng.random() < 0.3 else "Boston",
            )
        )
    return people


def _lead_candidates(people: list[Person], team: str) -> list[Person]:
    senior = "engineer" if team == "Platform" else "research scientist"
    return [p for p in people if p.team == team and p.role in ("lead", senior)]


def _make_projects(rng: random.Random, people: list[Person], hard: bool) -> list[Project]:
    three = rng.sample(TEAMS, 2)  # teams with three projects; the others have two
    projects: list[Project] = []
    for team in TEAMS:
        n = 3 if team in three else 2
        leads = rng.sample(_lead_candidates(people, team), n)
        for (word, name, aliases), lead in zip(rng.sample(PROJECT_POOL[team], n), leads, strict=True):
            projects.append(
                Project(
                    code=f"{TEAM_CODES[team]}-{word}",
                    name=name,
                    aliases=list(aliases),
                    team=team,
                    lead_id=lead.person_id,
                    start_date=date(2025, 1, 6) + timedelta(days=rng.randrange(300)),
                    status="active",
                    headline_benchmark=rng.choice(BENCHMARKS[team][: HEADLINE_CANDIDATES[team]])[0],
                )
            )
    rng.choice(projects).status = "on hold"
    if hard:
        projects += _make_decoys(rng, people, projects)
    return projects


def _make_decoys(rng: random.Random, people: list[Person], real: list[Project]) -> list[Project]:
    base_teams = rng.sample(TEAMS, 2)
    decoys: list[Project] = []
    used_teams: list[str] = []
    leading = {p.lead_id for p in real}
    for base_team in base_teams:
        base = rng.choice([p for p in real if p.team == base_team])
        team = rng.choice([t for t in TEAMS if t != base_team and t not in used_teams])
        used_teams.append(team)
        suffix, code_suffix, aliases = DECOY_STYLE[team]
        word = base.code.split("-")[1]
        candidates = [p for p in _lead_candidates(people, team) if p.person_id not in leading]
        lead = rng.choice(candidates or _lead_candidates(people, team))
        leading.add(lead.person_id)
        decoys.append(
            Project(
                code=f"{TEAM_CODES[team]}-{word}{code_suffix}",
                name=f"{word.capitalize()} {suffix}",
                aliases=list(aliases),
                team=team,
                lead_id=lead.person_id,
                start_date=date(2026, 1, 12) + timedelta(days=rng.randrange(35)),
                status="active",
                headline_benchmark=rng.choice(BENCHMARKS[team][: HEADLINE_CANDIDATES[team]])[0],
                is_decoy=True,
                decoy_of=base.code,
            )
        )
    return decoys


def _make_gpu_rates(rng: random.Random) -> list[GpuRate]:
    january = {t: Decimal(rng.choice(JAN_RATES[t])) for t in GPU_TYPES}
    august = {
        t: january[t] if t == RATE_EXCEPTION_GPU else january[t] + Decimal(rng.choice(AUG_RATE_DELTAS[t]))
        for t in GPU_TYPES
    }
    return [GpuRate(t, DATA_START, january[t]) for t in GPU_TYPES] + [
        GpuRate(t, RATE_CHANGE_DATE, august[t]) for t in GPU_TYPES
    ]


def _next_month_start(ts: datetime) -> datetime:
    year, month = (ts.year + 1, 1) if ts.month == 12 else (ts.year, ts.month + 1)
    return datetime(year, month, 1, tzinfo=UTC)


def _draw_shape(rng: random.Random) -> tuple[int, int]:
    """(duration in minutes, a multiple of 3; number of GPUs)."""
    r = rng.random()
    if r < 0.55:
        minutes, gpu_weights = rng.randint(10, 480), (35, 30, 20, 15)
    elif r < 0.88:
        minutes, gpu_weights = rng.randint(480, 2160), (20, 30, 30, 20)
    else:
        minutes, gpu_weights = rng.randint(2160, 6600), (5, 15, 30, 50)
    return max(3, minutes // 3 * 3), rng.choices(NUM_GPUS, gpu_weights)[0]


def _make_runs(
    rng: random.Random,
    people: list[Person],
    projects: list[Project],
    total: int,
    hard: bool,
    scale: Scale = BASE,
    partition_rng: random.Random | None = None,
) -> list[Run]:
    base_count = total - scale.retracted if hard else total
    project_weights = [0.45 if p.is_decoy else rng.uniform(0.8, 1.4) for p in projects]
    gpu_weights = {p.code: [GPU_TYPE_WEIGHTS[t] * rng.uniform(0.6, 1.4) for t in GPU_TYPES] for p in projects}
    platform_engineers = [p for p in people if p.team == "Platform" and p.role == "engineer"]
    threshold = Decimal(APPROVAL_THRESHOLD_GPU_HOURS)
    end_of_data = datetime.combine(DATA_END, time(23, 59), UTC)
    runs: list[Run] = []
    for _ in range(base_count):
        project = rng.choices(projects, project_weights)[0]
        owner = _draw_owner(rng, people, project, platform_engineers)
        gpu_type = rng.choices(GPU_TYPES, gpu_weights[project.code])[0]
        assert project.start_date is not None
        low = datetime.combine(max(RUNS_START, project.start_date + timedelta(days=1)), time(0), UTC)
        high = datetime(2026, 9, 30, 23, 59, tzinfo=UTC) if project.status == "on hold" else end_of_data
        span = int((high - low).total_seconds() // 60)
        while True:
            start = low + timedelta(minutes=rng.randint(0, span))
            if start.date() >= LAST_WEEK_START and rng.random() < 0.4:
                status, minutes, num_gpus = "running", None, rng.choice(NUM_GPUS)
                break
            status = rng.choices(BILLABLE_STATUSES, (80, 12, 8))[0]
            minutes, num_gpus = _draw_shape(rng)
            if status != "completed":  # stopped early
                minutes = max(3, int(minutes * rng.uniform(0.05, 0.9)) // 3 * 3)
            gpu_hours = Decimal(num_gpus * minutes) / 60
            if start + timedelta(minutes=minutes) < _next_month_start(start) and not (
                threshold - 1 <= gpu_hours <= threshold + 1
            ):
                break
        runs.append(
            Run(
                run_id="",
                project_code=project.code,
                owner_id=owner.person_id,
                gpu_type=gpu_type,
                num_gpus=num_gpus,
                start_ts=start,
                end_ts=None if minutes is None else start + timedelta(minutes=minutes),
                gpu_hours=None if minutes is None else (Decimal(num_gpus * minutes) / 60).quantize(CENT),
                status=status,
            )
        )
    _ensure_h200_after_rate_change(rng, projects, runs)
    _ensure_leads_own_runs(rng, projects, runs)
    runs.sort(key=lambda r: r.start_ts)  # stable: ties keep generation order
    if scale.multi_source:
        assert partition_rng is not None
        _assign_partitions(partition_rng, runs, scale)
    if hard:
        runs = _add_retracted_duplicates(rng, runs, scale.retracted)
    for i, run in enumerate(runs, start=1):
        run.run_id = f"R-{i:05d}"
    for previous, run in itertools.pairwise(runs):
        if run.retracted:
            run.duplicate_of = previous.run_id
    if scale.multi_source:
        _assign_approvals_multi_source(rng, runs, hard, scale)
    else:
        _assign_approvals(rng, runs, hard)
    return runs


def _assign_partitions(rng: random.Random, runs: list[Run], scale: Scale) -> None:
    """Multi-source scale: small runs may be interactive, the others may go to the burst partition."""
    for run in runs:
        minutes = None if run.end_ts is None else int((run.end_ts - run.start_ts).total_seconds() // 60)
        small = minutes is not None and minutes <= INTERACTIVE_MAX_MINUTES and run.num_gpus <= INTERACTIVE_MAX_GPUS
        draw = rng.random()
        if small and draw < scale.interactive_share:
            run.partition = "interactive"
        elif not small and draw < scale.burst_share:
            run.partition = "burst"


def _draw_owner(rng: random.Random, people: list[Person], project: Project, platform: list[Person]) -> Person:
    if project.team != "Platform" and rng.random() < 0.08:
        return rng.choice(platform)  # Platform engineers also run jobs for other teams' projects
    pool = [p for p in people if p.team == project.team and p.role != "program manager"]
    weights = [
        {"lead": 1.0, "research scientist": 2.0, "engineer": 1.5}[p.role]
        + (1.5 if p.person_id == project.lead_id else 0)
        for p in pool
    ]
    return rng.choices(pool, weights)[0]


def _ensure_h200_after_rate_change(rng: random.Random, projects: list[Project], runs: list[Run]) -> None:
    """Every real project gets at least two completed H200 runs in August-September (the rate-change exception)."""
    for project in projects:
        if project.is_decoy:
            continue
        window = [
            r
            for r in runs
            if r.project_code == project.code
            and r.status == "completed"
            and RATE_CHANGE_DATE <= r.start_ts.date() < date(2026, 10, 1)
        ]
        missing = 2 - sum(r.gpu_type == RATE_EXCEPTION_GPU for r in window)
        if missing > 0:
            for run in rng.sample([r for r in window if r.gpu_type != RATE_EXCEPTION_GPU], missing):
                run.gpu_type = RATE_EXCEPTION_GPU


def _ensure_leads_own_runs(rng: random.Random, projects: list[Project], runs: list[Run]) -> None:
    """Every real project's lead owns at least two completed runs in each of Q1-Q3 (multi-hop person questions)."""
    team_of = {p.code: p.team for p in projects}
    leads = [p.lead_id for p in projects if not p.is_decoy]
    for project in projects:
        if project.is_decoy:
            continue
        lead = project.lead_id
        for quarter in ("Q1", "Q2", "Q3"):
            done = [r for r in runs if r.status == "completed" and quarter_of(r.start_ts.date()) == quarter]
            missing = 2 - sum(r.owner_id == lead for r in done)
            if missing > 0:  # take runs of the lead's team that no project lead owns
                pool = [r for r in done if r.owner_id not in leads and team_of[r.project_code] == project.team]
                for run in rng.sample(pool, missing):
                    run.owner_id = lead


def _add_retracted_duplicates(rng: random.Random, runs: list[Run], count: int = HARD_RETRACTED) -> list[Run]:
    """Hard mode: re-logged copies of completed runs, flagged retracted, each right after its original.

    Only runs at or below the approval threshold are duplicated, so approval and violation counts are unaffected, and
    only runs recorded in experiments.db (main partition), the only source with a retracted flag.
    """
    threshold = Decimal(APPROVAL_THRESHOLD_GPU_HOURS)
    candidates = [
        r
        for r in runs
        if r.status == "completed" and r.gpu_hours is not None and r.gpu_hours <= threshold and r.partition == "main"
    ]
    chosen = {id(r) for r in rng.sample(candidates, count)}
    out: list[Run] = []
    for run in runs:
        out.append(run)
        if id(run) in chosen:
            out.append(dataclasses.replace(run, retracted=True))
    return out


def _assign_approvals(rng: random.Random, runs: list[Run], hard: bool) -> None:
    """Runs above the threshold get an approval id, except 3-8 seeded policy violations.

    Hard mode puts at least one and at most half of the violations in January-February, so that counting them from
    the `runs` table alone (ignoring the legacy table and its gpu_minutes) gives a wrong answer.
    """
    threshold = Decimal(APPROVAL_THRESHOLD_GPU_HOURS)
    over = [r for r in runs if r.gpu_hours is not None and r.gpu_hours > threshold]
    count = min(len(over), rng.randint(3, 8))
    if hard:
        legacy = [r for r in over if r.start_ts.date() < LEGACY_TABLE_END]
        current = [r for r in over if r.start_ts.date() >= LEGACY_TABLE_END]
        in_legacy = min(rng.randint(1, count // 2), len(legacy))
        if in_legacy == 0 or len(current) < count - in_legacy:
            raise AssertionError("not enough runs above the approval threshold to seed hard-mode violations")
        chosen = rng.sample(legacy, in_legacy) + rng.sample(current, count - in_legacy)
    else:
        chosen = rng.sample(over, count)
    violations = {r.run_id for r in chosen}
    number = 0
    for run in over:
        if run.run_id not in violations:
            number += 1
            run.approval_id = f"APR-26-{number:04d}"


def _assign_approvals_multi_source(rng: random.Random, runs: list[Run], hard: bool, scale: Scale) -> None:
    """Like `_assign_approvals`, with violations in every source that can hold a large run: at least one on the burst
    partition (statements only) and, in hard mode, at least one in the legacy table, so that reading one source alone
    gives a wrong answer. Interactive runs are too small to need an approval."""
    threshold = Decimal(APPROVAL_THRESHOLD_GPU_HOURS)
    over = [r for r in runs if r.gpu_hours is not None and r.gpu_hours > threshold]
    count = min(len(over), rng.randint(*scale.violations))
    burst = [r for r in over if r.partition == "burst"]
    legacy = [r for r in over if r.partition == "main" and hard and r.start_ts.date() < LEGACY_TABLE_END]
    rest = [r for r in over if r not in burst and r not in legacy]
    in_burst = min(rng.randint(1, max(1, count // 3)), len(burst))
    in_legacy = min(rng.randint(1, max(1, count // 3)), len(legacy)) if hard else 0
    if in_burst == 0 or (hard and in_legacy == 0) or len(rest) < count - in_burst - in_legacy:
        raise AssertionError("not enough runs above the approval threshold to seed violations in every source")
    chosen = (
        rng.sample(burst, in_burst) + rng.sample(legacy, in_legacy) + rng.sample(rest, count - in_burst - in_legacy)
    )
    violations = {r.run_id for r in chosen}
    number = 0
    for run in over:
        if run.run_id not in violations:
            number += 1
            run.approval_id = f"APR-26-{number:04d}"


def _make_eval_results(
    rng: random.Random, projects: list[Project], runs: list[Run], extra: tuple[int, ...] = BASE.extra_benchmarks
) -> list[EvalResult]:
    """1-3 results per completed run: the project's headline benchmark first, then 0-2 other team benchmarks."""
    params = {
        (p.code, name): (rng.uniform(*base), rng.uniform(0.04, 0.18))
        for p in projects
        for name, _, _, base in BENCHMARKS[p.team]
    }
    project_of = {p.code: p for p in projects}
    out: list[EvalResult] = []
    by_run: dict[str, list[EvalResult]] = {}
    for run in runs:
        if run.status != "completed":
            continue
        if run.retracted:
            assert run.duplicate_of is not None
            rows = [dataclasses.replace(e, run_id=run.run_id) for e in by_run[run.duplicate_of]]
        else:
            project = project_of[run.project_code]
            others = [name for name, *_ in BENCHMARKS[project.team] if name != project.headline_benchmark]
            names = [project.headline_benchmark] + rng.sample(others, rng.choice(extra))
            progress = (run.start_ts.date() - DATA_START).days / 304
            rows = []
            for name in names:
                metric, lower_is_better, _ = BENCHMARK_SPECS[name]
                base, gain = params[(project.code, name)]
                value = base * (1 - gain * progress) if lower_is_better else min(base * (1 + gain * progress / 2), 99.0)
                value *= 1 + rng.gauss(0, 0.025)
                if metric != "latency_ms":  # WER, mAP and accuracy are percentages
                    value = min(value, PERCENT_METRIC_CAP)
                rows.append(EvalResult(run.run_id, name, metric, _dec(value, 1 if metric == "latency_ms" else 2)))
        by_run[run.run_id] = rows
        out += rows
    return out


def _make_fx_rates(rng: random.Random) -> list[FxRate]:
    level = {"EUR": rng.uniform(1.06, 1.12), "GBP": rng.uniform(1.24, 1.32)}
    rates = []
    for month in range(1, 11):
        for currency in ("EUR", "GBP"):
            if month > 1:
                level[currency] *= 1 + rng.gauss(0, 0.01)
            rates.append(FxRate(f"2026-{month:02d}", currency, _dec(level[currency], 4)))
    return rates


def _make_travel_policies(rng: random.Random) -> list[TravelPolicy]:
    """v2 lowers the per-diem cap and raises the conference cap, so applying the wrong version changes answers."""
    per_diem = rng.choice((75, 80, 85))
    conference = rng.choice((900, 1000, 1100))
    return [
        TravelPolicy("v1", TRAVEL_POLICY_DATES["v1"], Decimal(per_diem), Decimal(conference)),
        TravelPolicy(
            "v2",
            TRAVEL_POLICY_DATES["v2"],
            Decimal(per_diem - rng.choice((10, 15))),
            Decimal(conference + rng.choice((200, 300))),
        ),
    ]


def _cap_bands(rng: random.Random, n: int) -> list[str]:
    """`n` bands, containing each band at least once when n >= 3."""
    bands = list(CAP_BANDS[:n]) + rng.choices(CAP_BANDS, CAP_BAND_WEIGHTS, k=max(0, n - len(CAP_BANDS)))
    rng.shuffle(bands)
    return bands


def _usd_in_band(rng: random.Random, band: str, caps: tuple[Decimal, Decimal]) -> Decimal:
    """A USD amount at least 3 % away from both caps: below both, strictly between them, or above both."""
    low, high = float(min(caps)), float(max(caps))
    if band == "below":
        return _dec(rng.uniform(0.55, 0.95) * low)
    if band == "between":
        return _dec(rng.uniform(1.04 * low, 0.96 * high))
    return _dec(rng.uniform(1.05, 1.5) * high)


def _make_expenses(
    rng: random.Random,
    people: list[Person],
    policies: list[TravelPolicy],
    fx_rates: list[FxRate],
    scale: Scale = BASE,
) -> list[Expense]:
    fx = {(f.month, f.currency): f.usd_per_unit for f in fx_rates}
    per_diem_caps = (policies[0].per_diem_cap_usd, policies[1].per_diem_cap_usd)
    conference_caps = (policies[0].conference_cap_usd, policies[1].conference_cap_usd)
    drafts: list[tuple[date, str, str, str, Decimal, str, str]] = []

    def add(day: date, person: Person, category: str, kind: str, usd: Decimal, currency: str, text: str) -> None:
        rate = Decimal(1) if currency == "USD" else fx[(month_of(day), currency)]
        drafts.append((day, person.person_id, category, kind, cents(usd / rate), currency, text))

    for name, city, currency, first, last, focus in EVENTS:
        same_team = [p for p in people if p.team == focus]
        others = [p for p in people if p.team != focus]
        same_low, same_high, other_low, other_high = scale.attendees
        attendees = rng.sample(same_team, min(len(same_team), rng.randint(same_low, same_high))) + rng.sample(
            others, rng.randint(other_low, other_high)
        )
        days = [first + timedelta(days=d) for d in range((last - first).days + 1)]
        for person, band in zip(attendees, _cap_bands(rng, len(attendees)), strict=True):
            registered = max(DATA_START, first - timedelta(days=rng.randint(20, 60)))
            add(registered, person, "conference", "registration", _usd_in_band(rng, band, conference_caps), currency,
                f"Registration - {name}")  # fmt: skip
        travellers = [p for p in attendees if p.office != city]
        bands = iter(_cap_bands(rng, len(travellers) * len(days)))
        for person in travellers:
            booked = max(DATA_START, first - timedelta(days=rng.randint(15, 45)))
            add(booked, person, "travel", "airfare", _dec(rng.uniform(350, 1400)), OFFICES[person.office],
                f"Airfare - {person.office} to {city} (round trip)")  # fmt: skip
            nights = len(days) + 1
            add(last, person, "travel", "hotel", _dec(rng.uniform(150, 280) * nights), currency,
                f"Hotel - {city}, {nights} nights")  # fmt: skip
            for day in days:
                add(day, person, "travel", "per_diem", _usd_in_band(rng, next(bands), per_diem_caps), currency,
                    f"Per diem - {city}")  # fmt: skip

    for _ in range(scale.short_trips):
        person = rng.choice(people)
        city, currency = rng.choice(TRIP_CITIES)
        purpose = rng.choice(TRIP_PURPOSES)
        n_days = rng.randint(1, 3)
        first = DATA_START + timedelta(days=rng.randint(0, (DATA_END - DATA_START).days - n_days))
        add(first, person, "travel", "local_transport", _dec(rng.uniform(20, 120)), currency,
            f"Local transport - {city} ({purpose})")  # fmt: skip
        for d in range(n_days):
            band = rng.choices(CAP_BANDS, CAP_BAND_WEIGHTS)[0]
            add(first + timedelta(days=d), person, "travel", "per_diem", _usd_in_band(rng, band, per_diem_caps),
                currency, f"Per diem - {city}")  # fmt: skip
        if n_days > 1:
            add(first + timedelta(days=n_days - 1), person, "travel", "hotel",
                _dec(rng.uniform(140, 260) * (n_days - 1)), currency, f"Hotel - {city}, {n_days - 1} nights")  # fmt: skip

    span = (DATA_END - DATA_START).days
    if len(drafts) > scale.expense_count:
        raise AssertionError(f"travel generated {len(drafts)} expenses, more than {scale.expense_count}")
    for _ in range(scale.expense_count - len(drafts)):
        person = rng.choice(people)
        category = "hardware" if rng.random() < 0.45 else "software"
        catalogue = HARDWARE_ITEMS if category == "hardware" else SOFTWARE_ITEMS
        text, low, high, _ = rng.choice([item for item in catalogue if item[3] in (None, person.team)])
        currency = "EUR" if category == "software" and rng.random() < 0.15 else OFFICES[person.office]
        add(DATA_START + timedelta(days=rng.randint(0, span)), person, category, category,
            _dec(rng.uniform(low, high)), currency, text)  # fmt: skip

    drafts.sort(key=lambda d: d[0])  # stable: same-day expenses keep generation order
    return [
        Expense(f"EXP-{i:04d}", person_id, day, category, amount, currency, text, kind)
        for i, (day, person_id, category, kind, amount, currency, text) in enumerate(drafts, start=1)
    ]


def _make_budgets(rng: random.Random, world: World) -> list[Budget]:
    """Quarterly GPU budgets around each project's billable spend (Q4 planned from Q3), so some are overspent."""
    budgets = []
    for project in world.projects:
        billable = [r for r in world.counted_runs() if r.project_code == project.code and r.status in BILLABLE_STATUSES]
        for quarter in QUARTERS:
            basis = "Q3" if quarter == "Q4" else quarter
            spend = world.gpu_cost(r for r in billable if quarter_of(r.start_ts.date()) == basis)
            amount = max(Decimal(1000), _round_to(spend * _dec(rng.uniform(0.75, 1.35), 3), 500))
            budgets.append(Budget(project.code, quarter, amount))
    return budgets


def _make_quarterly_reports(rng: random.Random, world: World) -> list[QuarterlyReport]:
    """Q2 and Q3 team reports; their monthly GPU spend is a preliminary figure, 4-15 % below the actual spend and
    rounded down to $100, so it is always lower than the actual (chart) value."""
    reports = []
    for team in TEAMS:
        for quarter in ("Q2", "Q3"):
            figures = {
                month: _round_to(world.team_gpu_spend(team, month) * _dec(rng.uniform(0.85, 0.96), 3), 100, ROUND_FLOOR)
                for month in quarter_months(quarter)
            }
            reports.append(
                QuarterlyReport(team, quarter, REPORT_DATES[quarter], len(world.team_members(team)), figures)
            )
    return reports


def _make_decisions(rng: random.Random, world: World) -> list[Decision]:
    """Release-checkpoint decisions of the model reviews: one of the three best recent runs of each reviewed project."""
    duplicated = {r.duplicate_of for r in world.runs if r.retracted}
    decisions = []
    for meeting, day, count in MODEL_REVIEWS:
        for project in rng.sample(world.real_projects(), count):
            candidates = [
                r
                for r in world.runs
                if r.project_code == project.code
                and r.status == "completed"
                and not r.retracted
                and r.run_id not in duplicated
                and day - timedelta(days=75) <= r.start_ts.date()
                and r.end_ts is not None
                and r.end_ts.date() < day
            ]
            if not candidates:
                raise AssertionError(f"no release candidate for {project.code} before the {meeting}")
            metric, lower_is_better, _ = BENCHMARK_SPECS[project.headline_benchmark]
            sign = 1 if lower_is_better else -1
            candidates.sort(key=lambda r: (sign * world.eval_value(r.run_id, project.headline_benchmark), r.run_id))
            chosen = rng.choice(candidates[:3])
            decisions.append(
                Decision(
                    meeting=meeting,
                    meeting_date=day,
                    project_code=project.code,
                    run_id=chosen.run_id,
                    benchmark=project.headline_benchmark,
                    metric=metric,
                    release_deadline=day + timedelta(days=rng.randint(10, 30)),
                )
            )
    return decisions


def _make_conflicts(rng: random.Random, world: World) -> list[ConflictFact]:
    """Planned 2027 headcount for every team; two teams' values and one project's start date become conflicts.

    Each conflicting fact is stated by the team wiki page (updated 2026-09-30) and the team's Q3 report (dated
    2026-10-02), both in ISO week 40, and the facts concern different teams (three facts at the base scale, one more
    start date per extra `Scale.start_date_conflicts`).
    """
    for team in world.teams:
        team.planned_headcount_2027 = len(world.team_members(team.name)) + rng.randint(1, 3)
    order = rng.sample(TEAMS, len(TEAMS))
    conflicts = []
    for i, name in enumerate(order[:2], start=1):
        team = world.team(name)
        assert team.planned_headcount_2027 is not None
        wiki_value = team.planned_headcount_2027
        report_value = wiki_value + rng.choice((-1, 1, 2))
        team.planned_headcount_2027 = None
        conflicts.append(
            ConflictFact(
                fact_id=f"CF{i}",
                subject=name,
                attribute="planned_headcount_2027",
                description=f"approved headcount of the {name} team for 2027",
                statements=[
                    Statement(team_wiki_path(name), WIKI_UPDATED, str(wiki_value)),
                    Statement(world.report_path(name, "Q3"), REPORT_DATES["Q3"], str(report_value)),
                ],
            )
        )
    for i, team_name in enumerate(order[2 : 2 + world.scale.start_date_conflicts], start=3):
        project = rng.choice([p for p in world.real_projects() if p.team == team_name])
        assert project.start_date is not None
        wiki_day = project.start_date
        report_day = wiki_day + timedelta(days=rng.choice((-21, -14, -7, 7, 14, 21)))
        project.start_date = None
        conflicts.append(
            ConflictFact(
                fact_id=f"CF{i}",
                subject=project.code,
                attribute="start_date",
                description=f"start date of project {project.code} ({project.name})",
                statements=[
                    Statement(team_wiki_path(project.team), WIKI_UPDATED, wiki_day.isoformat()),
                    Statement(world.report_path(project.team, "Q3"), REPORT_DATES["Q3"], report_day.isoformat()),
                ],
            )
        )
    return conflicts
