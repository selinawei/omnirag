"""Render the document-type files of the corpus (PDF, DOCX, Markdown, PNG, JPG) from a `World`.

`render_docs(world, out_dir)` writes under `out_dir/files/` and saves the data behind every chart and screenshot to
`out_dir/_gen/charts.json` (generator-private). Facts come from the world; bulk text comes from `filler.py`.

Rules the documents follow (Task 7 builds questions and regex recomputation on them):

- Policy constants are stated in the plain sentences defined below (`*_RULE`, `*_SENTENCE`), with ISO dates and
  money written as `USD <amount>` with two decimals and no thousands separator. pypdf breaks lines inside a
  sentence, so match them after collapsing whitespace.
- A conflicting fact (`World.conflicts`) is stated only by its two registered sources, each with its registered
  value; no document says which source wins.
- Hard mode: the H200 exception is only a footnote of the pricing memo (whose rate table leaves H200 out), the travel
  policy files carry no version marker (only their effective dates), and minutes, reports and weekly notes refer to
  projects by alias or official name instead of code.
- Determinism: reportlab `invariant=1`; DOCX core properties fixed, then `normalize_zip`; matplotlib with a fixed
  figure size, dpi and font and no Software metadata; JPEG via Pillow with a fixed quality and no EXIF.
"""

from __future__ import annotations

import json
import random
import shutil
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from email.utils import format_datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import matplotlib
from docx import Document
from docx.document import Document as DocxDocument
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import BaseDocTemplate, Flowable, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle

from eval.corpus_gen.filler import Filler
from eval.corpus_gen.render_structured import (
    BUDGETS_XLSX,
    DIRECTORY_CSV,
    EXPENSES_CSV,
    EXPERIMENTS_DB,
    FX_CSV,
    LONDON_EXPENSES_XLSX,
    RATE_CARD_XLSX,
)
from eval.corpus_gen.util import FIXED_ZIP_DATE_TIME, normalize_zip
from eval.corpus_gen.world import (
    APPROVAL_THRESHOLD_GPU_HOURS,
    BENCHMARK_SPECS,
    DATA_START,
    EVENTS,
    GPU_TYPES,
    INTERACTIVE_MAX_GPUS,
    INTERACTIVE_MAX_MINUTES,
    LEGACY_TABLE,
    LEGACY_TABLE_END,
    MODEL_REVIEWS,
    ORG_NAME,
    RATE_CHANGE_DATE,
    RATE_EXCEPTION_GPU,
    TEAMS,
    WIKI_UPDATED,
    Project,
    QuarterlyReport,
    Run,
    TravelPolicy,
    World,
    iso_utc,
    month_of,
    quarter_months,
    quarter_of,
    team_wiki_path,
)

# corpus paths, relative to <out_dir>/files/
COMPUTE_POLICY_PDF = "policies/compute_usage_policy.pdf"
PRICING_MEMO_PDF = "policies/gpu_pricing_memo_2026-07.pdf"
DATA_RETENTION_PDF = "policies/data_retention_policy.pdf"
TRAVEL_POLICY_PDFS = {
    "easy": {"v1": "policies/travel_policy_v1.pdf", "v2": "policies/travel_policy_v2.pdf"},
    "hard": {"v1": "policies/travel_policy.pdf", "v2": "policies/travel_policy_rev.pdf"},
}
PROJECT_INDEX_MD = "wiki/project_index.md"
ONBOARDING_DOCX = "wiki/onboarding_guide.docx"
SPEND_CHART_PNG = "charts/monthly_gpu_spend_by_team.png"
OKR_SCREEN_JPG = "screens/okr_dashboard_q3.jpg"
CHARTS_JSON = "_gen/charts.json"  # relative to <out_dir>, never part of the corpus
DOC_DIRS = ("policies", "meetings", "reports", "wiki", "runbooks", "notes", "charts", "screens", "mail")
BURST_DIR = "mail/burst"  # multi-source scale: monthly burst-partition statements
BURST_SENDER = "Nimbus Cloud billing <billing@nimbus-cloud.example>"
BURST_COLUMNS = ("run_id", "project_code", "owner_email", "gpu_type", "num_gpus", "start_utc", "end_utc", "gpu_hours",
                 "status", "approval_id")  # fmt: skip
INTERACTIVE_HEADING = "Interactive runs"
INTERACTIVE_COLUMNS = ("Run", "Project", "Owner", "GPU type", "GPUs", "Start (UTC)", "End (UTC)", "GPU-hours", "Status")

MEMO_DATE = date(2026, 7, 15)
COMPUTE_POLICY_DATE = DATA_START
RETENTION_POLICY_DATE = date(2026, 2, 1)
WEEKLY_NOTES_PER_TEAM = 18
FIRST_WEEK, LAST_WEEK = 2, 44  # ISO weeks of 2026 that hold runs (2026-01-05 .. 2026-10-31)
FILLER_MEETINGS = (
    (date(2026, 2, 12), "infra_sync", "Infrastructure sync"),
    (date(2026, 3, 26), "lab_all_hands", "Lab all-hands"),
    (date(2026, 5, 14), "data_governance", "Data governance review"),
    (date(2026, 7, 9), "security_review", "Security review"),
    (date(2026, 8, 27), "lab_all_hands", "Lab all-hands"),
    (date(2026, 10, 15), "infra_sync", "Infrastructure sync"),
)
RUNBOOKS = (
    ("gpu_job_submission", "Submitting GPU jobs", "platform"),
    ("checkpoint_management", "Managing checkpoints", "ops"),
    ("oncall_handbook", "On-call handbook", "ops"),
    ("incident_response", "Incident response", "ops"),
    ("dataset_access", "Requesting dataset access", "ops"),
    ("model_release_checklist", "Model release checklist", "ops"),
    ("cluster_maintenance", "Cluster maintenance windows", "platform"),
    ("experiment_database", "Experiment database", "platform"),
)
# The retention policy's table is the only statement of these periods (retention filler states none).
RETENTION_PERIODS = {
    "Raw training data": "the life of the project",
    "Model checkpoints": "ninety days after the job ends, or as long as they are attached to a release",
    "Evaluation outputs": "twelve months after the end of the project",
    "Job logs": "ninety days after collection",
    "Access logs": "twelve months after collection",
    "Interactive notebook outputs": "thirty days after the session ends",
    "Annotation exports": "the life of the dataset they describe",
    "Audio and image samples used in demos": "six months after the demo",
}
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October")

# Sentences that state the policy constants (formatted with the world's values).
APPROVAL_RULE = (
    "A run that uses more than {threshold} GPU-hours must have an approval id, recorded in the approval_id field of "
    "the run, before it starts. Runs of {threshold} GPU-hours or less need no approval."
)
GPU_HOURS_RULE = "GPU-hours are the number of GPUs of a run times its duration in hours."
BILLABLE_RULE = (
    "Failed and cancelled runs are billed like completed runs: every run with status completed, failed or "
    "cancelled is billable for all the GPU-hours it used."
)
START_DATE_RULE = (
    "A run is priced at the GPU rate in force on its start date (UTC), for all of its GPU-hours, even if it ends "
    "after a rate change."
)
RUNNING_RULE = "A run that is still running has no GPU-hours yet and is billed once it ends."
RETRACTED_RULE = (
    "Run records marked retracted (retracted = 1) are duplicate log entries: they are never billed and never counted."
)
LEGACY_RULE = (
    f"Runs that started before {LEGACY_TABLE_END.isoformat()} are stored in the archive table {LEGACY_TABLE}, which "
    "records usage as gpu_minutes (GPU-minutes) instead of gpu_hours."
)
BUDGET_RULE = (
    f"Each project has a quarterly GPU budget in {BUDGETS_XLSX}; the cost of a run counts against the quarter in "
    "which it started."
)
RATE_CHANGE_SENTENCE = (
    f"The new GPU rates take effect on {RATE_CHANGE_DATE.isoformat()} and apply to runs that start on or after that "
    f"date (UTC); runs that start before {RATE_CHANGE_DATE.isoformat()} keep the January rates."
)
H200_EXCEPTION_SENTENCE = (
    f"{RATE_EXCEPTION_GPU} is exempt from this change: {RATE_EXCEPTION_GPU} runs keep the January rate of "
    f"USD {{rate}} per GPU-hour on and after {RATE_CHANGE_DATE.isoformat()}."
)
TRAVEL_EFFECTIVE_SENTENCE = "This policy is effective from {date}."
PER_DIEM_SENTENCE = "Per diem (meals and incidentals): up to USD {cap} per day."
CONFERENCE_SENTENCE = "Conference registration: up to USD {cap} per event."
TRAVEL_DATE_RULE = (
    "The policy that applies to an expense is the one in force on the expense date (the date of the expense line), "
    "not the date of the event or of the registration: it is the edition with the latest effective date on or "
    "before the expense date."
)
TRAVEL_FX_RULE = (
    f"Caps are in USD. Amounts in EUR or GBP are converted to USD at the rate for the month of the expense date in "
    f"{FX_CSV} before they are compared with a cap."
)
BURST_RULE = (
    f"Runs on the burst partition are not recorded in {EXPERIMENTS_DB}: they are listed only in the monthly burst "
    f"usage statements that the cloud provider e-mails to Finance ({BURST_DIR}/), which name the owner of each run by "
    "e-mail address."
)
INTERACTIVE_RULE = (
    f"Runs on the interactive partition (at most {INTERACTIVE_MAX_GPUS} GPUs and {INTERACTIVE_MAX_MINUTES // 60} hours) "
    f"are not recorded in {EXPERIMENTS_DB} either: each team lists the interactive runs of its projects in the "
    f"'{INTERACTIVE_HEADING}' table of its weekly notes (notes/weekly/), in the week the run started."
)
PARTITION_RULE = (
    "Every run counts and is billed under this policy, at the rates of the rate card, whichever partition it ran on."
)
LONDON_EXPENSES_RULE = (
    f"Expenses filed by members of the London office are not in {EXPENSES_CSV}: they are exported to "
    f"{LONDON_EXPENSES_XLSX}, one sheet per month, with the same columns."
)
TRAVEL_CLAIM_RULE = (
    "Each per-diem line ('Per diem - <city>' in the expense file) covers one day and each registration line "
    "('Registration - <event>') covers one event; a line above its cap exceeds the policy."
)

_CENT = Decimal("0.01")
_FIXED_TIME = datetime(*FIXED_ZIP_DATE_TIME, tzinfo=UTC)
_CREATOR = "Halcyon document generator"


def render_docs(world: World, out_dir: Path) -> list[Path]:
    """Write the documents, charts and screenshots under `out_dir/files/`; return the written corpus paths.

    The directories this renderer owns (`DOC_DIRS`) and `_gen/charts.json` are cleared first, so re-rendering into a
    used directory leaves no file of an earlier world behind.
    """
    out_dir = Path(out_dir)
    files = out_dir / "files"
    for name in DOC_DIRS:
        if (files / name).exists():
            shutil.rmtree(files / name)
    (out_dir / CHARTS_JSON).unlink(missing_ok=True)
    charts: dict[str, Any] = {}
    written = [
        *_render_policies(world, files),
        *_render_minutes(world, files),
        *_render_reports(world, files),
        _render_onboarding(world, files / ONBOARDING_DOCX),
        _render_project_index(world, files / PROJECT_INDEX_MD),
        *(_render_team_wiki(world, team, files / team_wiki_path(team)) for team in TEAMS),
        *_render_runbooks(world, files),
        *_render_weekly_notes(world, files),
        *_render_images(world, files, charts),
        *(_render_burst_statements(world, files) if world.multi_source else []),
    ]
    path = _target(out_dir / CHARTS_JSON)
    path.write_text(json.dumps(charts, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return written


def travel_policy_path(world: World, version: str) -> str:
    return TRAVEL_POLICY_PDFS[world.difficulty][version]


def minutes_path(day: date, slug: str) -> str:
    return f"meetings/{day.isoformat()}_{slug}.docx"


def weekly_note_path(week: int, team: str) -> str:
    return f"notes/weekly/2026-W{week:02d}_{team.lower()}.md"


def eval_curve_path(project_code: str) -> str:
    return f"charts/{project_code}_eval_curve.png"


# ------------------------------------------------------------------------------------------------------- helpers


def _target(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    return path


def _money(value: Decimal) -> str:
    return f"{value:.2f}"


def _whole_dollars(value: Decimal) -> str:
    return f"{value.quantize(Decimal(1), rounding=ROUND_HALF_UP):,}"


def _stated(world: World, attribute: str, subject: str, source: str, value: object) -> str | None:
    """What `source` states for `attribute` of `subject`.

    A conflicting fact is stated only by its registered sources, each with its registered value; any other fact is
    the world's value.
    """
    for conflict in world.conflicts:
        if conflict.attribute == attribute and conflict.subject == subject:
            return next((s.value for s in conflict.statements if s.source == source), None)
    return None if value is None else str(value)


def _project_ref(world: World, project: Project, rng: random.Random) -> str:
    """How a minute or note names a project: code and name in easy mode, an alias in hard mode."""
    return rng.choice(project.aliases) if world.hard else f"{project.code} ({project.name})"


def _team_projects(world: World, team: str) -> list[Project]:
    return [p for p in world.projects if p.team == team]


# ----------------------------------------------------------------------------------------------------------- PDF

_BODY = ParagraphStyle("Body", fontName="Helvetica", fontSize=10, leading=13.5, spaceAfter=6)
_TITLE = ParagraphStyle("Title", parent=_BODY, fontName="Helvetica-Bold", fontSize=17, leading=21, spaceAfter=4)
_META = ParagraphStyle("Meta", parent=_BODY, fontSize=9, leading=12, spaceAfter=1, textColor=colors.HexColor("#444"))
_HEADING = ParagraphStyle(
    "Heading", parent=_BODY, fontName="Helvetica-Bold", fontSize=12, leading=15, spaceBefore=8, spaceAfter=4
)
_CELL = ParagraphStyle("Cell", parent=_BODY, fontSize=9, leading=11.5, spaceAfter=0)
_FOOTNOTE = ParagraphStyle("Footnote", parent=_BODY, fontSize=7.5, leading=9.5, spaceAfter=0)
BODY_FONT_SIZE = _BODY.fontSize


class _Story:
    """Flowables of one PDF, built with escaped text."""

    def __init__(self, title: str, *meta: str) -> None:
        self.flowables: list[Flowable] = [Paragraph(escape(title), _TITLE)]
        self.flowables += [Paragraph(escape(line), _META) for line in meta]
        self.flowables.append(Spacer(1, 4 * mm))

    def heading(self, text: str) -> None:
        self.flowables.append(Paragraph(escape(text), _HEADING))

    def para(self, text: str, marker: str = "") -> None:
        """A body paragraph; `marker` is appended as a superscript footnote mark."""
        self.flowables.append(Paragraph(escape(text) + (f"<super>{marker}</super>" if marker else ""), _BODY))

    def paras(self, texts: Sequence[str]) -> None:
        for text in texts:
            self.para(text)

    def bullets(self, items: Sequence[str]) -> None:
        for item in items:
            self.flowables.append(Paragraph(escape(item), _BODY, bulletText="•"))

    def table(self, header: Sequence[str], rows: Sequence[Sequence[str]], widths: Sequence[float]) -> None:
        data = [[Paragraph(f"<b>{escape(h)}</b>", _CELL) for h in header]]
        data += [[Paragraph(escape(cell), _CELL) for cell in row] for row in rows]
        table = Table(data, colWidths=[w * mm for w in widths], hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#888")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e6e6")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        self.flowables += [table, Spacer(1, 4 * mm)]


def _write_pdf(path: Path, title: str, subject: str, story: _Story, footnote: str | None = None) -> Path:
    """A4 PDF with a page footer; `footnote` (marker 1) is set at the bottom of the first page."""
    doc = BaseDocTemplate(
        str(_target(path)),
        pagesize=A4,
        leftMargin=22 * mm,
        rightMargin=22 * mm,
        topMargin=20 * mm,
        bottomMargin=32 * mm,
        title=title,
        author=ORG_NAME,
        subject=subject,
        creator=_CREATOR,
        invariant=1,
    )

    def page_end(canvas: Any, document: Any) -> None:
        canvas.saveState()
        if footnote and document.page == 1:
            note = Paragraph(f"<super>1</super> {escape(footnote)}", _FOOTNOTE)
            _, height = note.wrap(document.width, 20 * mm)
            top = 18 * mm + height
            canvas.setLineWidth(0.5)
            canvas.line(document.leftMargin, top + 2 * mm, document.leftMargin + 50 * mm, top + 2 * mm)
            note.drawOn(canvas, document.leftMargin, 18 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(document.leftMargin, 10 * mm, f"{ORG_NAME} - {title}")
        canvas.drawRightString(document.leftMargin + document.width, 10 * mm, f"Page {document.page}")
        canvas.restoreState()

    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body")
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame], onPageEnd=page_end)])
    doc.build(story.flowables)
    return path


def _render_policies(world: World, files: Path) -> list[Path]:
    paths = [
        _compute_policy(world, files / COMPUTE_POLICY_PDF),
        _pricing_memo(world, files / PRICING_MEMO_PDF),
    ]
    paths += [_travel_policy(world, p, files / travel_policy_path(world, p.version)) for p in world.travel_policies]
    paths.append(_retention_policy(world, files / DATA_RETENTION_PDF))
    return paths


_COMPUTE_SECTIONS = (
    "Job submission",
    "Checkpoints and artefacts",
    "Fair use of shared resources",
    "Preemption and maintenance",
    "Data access and security",
    "Reproducibility",
    "Incidents",
)


def _compute_policy(world: World, path: Path) -> Path:
    filler = Filler(world.seed, "compute_policy")
    threshold = APPROVAL_THRESHOLD_GPU_HOURS
    story = _Story(
        "Compute Usage Policy",
        f"{ORG_NAME} - owned by the Platform team",
        f"Effective from {COMPUTE_POLICY_DATE.isoformat()}",
    )
    story.heading("1. Scope")
    story.para(
        "This policy covers every GPU job that runs on the shared cluster of the lab, whoever launches it and "
        "whichever project it serves. Each job is recorded as a run with an owner, a project code and a status."
    )
    story.para(filler.paragraph("policy"))
    story.heading("2. Large runs need an approval id")
    story.para(APPROVAL_RULE.format(threshold=threshold))
    story.para(
        "Approval ids have the form APR-26-NNNN and are issued by the team lead together with the Platform on-call "
        "engineer. A run above the threshold without an approval id is a policy violation, whatever its status."
    )
    story.table(
        ("Run size", "Requirement", "Who approves", "Where it is recorded"),
        (
            (f"up to {threshold} GPU-hours", "no approval needed", "-", "-"),
            (
                f"more than {threshold} GPU-hours",
                "approval id before launch",
                "team lead and Platform on-call",
                "approval_id field of the run",
            ),
        ),
        (38, 42, 44, 42),
    )
    story.heading("3. GPU-hours and billing")
    story.paras((GPU_HOURS_RULE, BILLABLE_RULE, START_DATE_RULE, RUNNING_RULE))
    if world.hard:
        story.para(RETRACTED_RULE)
    story.para(
        f"Rates are published in the GPU rate card ({RATE_CARD_XLSX}) and announced in pricing memos in the "
        "policies folder."
    )
    story.para(BUDGET_RULE)
    story.heading("4. Run records")
    story.para(
        f"Every run is recorded in {EXPERIMENTS_DB} with its project code, owner, GPU type, number of GPUs, start "
        "and end time (UTC), GPU-hours, status (completed, failed, cancelled or running) and approval id."
    )
    if world.hard:
        story.para(LEGACY_RULE)
    if world.multi_source:
        story.paras((BURST_RULE, INTERACTIVE_RULE, PARTITION_RULE))
    for number, section in enumerate(_COMPUTE_SECTIONS, start=5):
        story.heading(f"{number}. {section}")
        story.para(filler.paragraph("policy"))
        story.bullets(filler.items("rule", "policy", 3))
    return _write_pdf(path, "Compute Usage Policy", "Rules for GPU jobs on the shared cluster", story)


def _pricing_memo(world: World, path: Path) -> Path:
    hard = world.hard
    exception = H200_EXCEPTION_SENTENCE.format(rate=_money(world.rate(RATE_EXCEPTION_GPU, DATA_START)))
    story = _Story(
        "GPU pricing memo",
        "From: Finance and Platform teams",
        "To: all project leads",
        f"Date: {MEMO_DATE.isoformat()}",
        f"Subject: GPU rate change effective {RATE_CHANGE_DATE.isoformat()}",
    )
    story.para(RATE_CHANGE_SENTENCE)
    story.para(
        "The change follows the renewal of the lab's hardware contracts and brings the internal rates closer to "
        "what each GPU type costs to operate. Project leads should check their planned work for the rest of the "
        "year against the new rates."
    )
    story.para("The new rates are listed in the table below.", marker="1" if hard else "")
    types = [t for t in GPU_TYPES if not (hard and t == RATE_EXCEPTION_GPU)]
    rows = []
    for gpu_type in types:
        old, new = world.rate(gpu_type, DATA_START), world.rate(gpu_type, RATE_CHANGE_DATE)
        rows.append((gpu_type, _money(old), _money(new), f"{new - old:+.2f}"))
    story.table(
        (
            "GPU type",
            f"USD per GPU-hour until {(RATE_CHANGE_DATE - timedelta(days=1)).isoformat()}",
            f"USD per GPU-hour from {RATE_CHANGE_DATE.isoformat()}",
            "Change",
        ),
        rows,
        (30, 50, 50, 28),
    )
    if not hard:
        story.para(exception)
    story.para(START_DATE_RULE)
    story.para(
        f"The GPU rate card ({RATE_CARD_XLSX}) lists the rates of both periods. Questions about this memo go to the "
        "Finance team."
    )
    return _write_pdf(
        path, "GPU pricing memo", f"GPU rate change effective {RATE_CHANGE_DATE.isoformat()}", story,
        footnote=exception if hard else None,
    )  # fmt: skip


_TRAVEL_TEXT = (
    (
        "Book travel through the lab's travel desk as early as possible, and choose the most economical option "
        "that fits the purpose of the trip."
    ),
    (
        "Airfare is booked in economy class. Hotels should be close to the venue and booked at a standard business "
        "rate; receipts are required for every hotel stay."
    ),
    "Local transport is reimbursed for public transport and taxis between the hotel, the venue and the airport.",
    (
        "Claims are filed in the expense system with the date of the expense, the amount in the currency paid and "
        "a short description; the finance team exports them to the expense file every month."
    ),
)


def _travel_policy(world: World, policy: TravelPolicy, path: Path) -> Path:
    """One edition of the travel policy; easy mode names the version, hard mode states only its effective date."""
    hard = world.hard
    number = policy.version[1:]
    title = "Travel and Expense Policy" if hard else f"Travel and Expense Policy {policy.version}"
    effective = policy.effective_from.isoformat()
    meta = [f"{ORG_NAME} - owned by the Finance team", f"Effective date: {effective}"]
    if not hard:
        meta.insert(1, f"Version {number} ({policy.version})")
    story = _Story(title, *meta)
    story.heading("Purpose")
    story.para(TRAVEL_EFFECTIVE_SENTENCE.format(date=effective))
    if not hard:
        story.para(
            "This is version 1 (v1) of the travel policy."
            if policy.version == "v1"
            else f"Version 2 (v2) replaces version 1 (v1) for expenses dated on or after {effective}."
        )
    story.para(
        "The policy sets the limits for travel and conference expenses of everyone at the lab and explains how "
        "claims are checked."
    )
    story.heading("Limits")
    story.para(PER_DIEM_SENTENCE.format(cap=_money(policy.per_diem_cap_usd)))
    story.para(CONFERENCE_SENTENCE.format(cap=_money(policy.conference_cap_usd)))
    story.table(
        ("Expense type", "Limit (USD)", "Notes"),
        (
            ("Per diem (meals and incidentals)", _money(policy.per_diem_cap_usd), "per day"),
            ("Conference registration", _money(policy.conference_cap_usd), "per event"),
            ("Airfare", "-", "economy class"),
            ("Hotel", "-", "standard business rate, receipts required"),
            ("Local transport", "-", "public transport or taxi"),
        ),
        (60, 30, 76),
    )
    story.heading("Which policy applies")
    story.paras((TRAVEL_DATE_RULE, TRAVEL_FX_RULE, TRAVEL_CLAIM_RULE))
    story.heading("Booking and claims")
    story.paras(_TRAVEL_TEXT)
    if world.multi_source:
        story.para(LONDON_EXPENSES_RULE)
    subject = f"Travel and expense limits effective {effective}"
    return _write_pdf(path, title, subject, story)


def _retention_policy(world: World, path: Path) -> Path:
    filler = Filler(world.seed, "retention_policy")
    story = _Story(
        "Data Retention Policy",
        f"{ORG_NAME} - owned by the Platform team",
        f"Effective from {RETENTION_POLICY_DATE.isoformat()}",
    )
    story.heading("1. Purpose")
    story.para(
        "This policy says how long the lab keeps the data, models and logs it produces, and who is responsible for "
        "deleting them."
    )
    story.paras(filler.paragraphs("retention", 2))
    story.heading("2. Retention periods")
    story.table(("Data class", "Kept for"), list(RETENTION_PERIODS.items()), (60, 106))
    for number, section in enumerate(("Responsibilities", "Deletion", "Exceptions and audits"), start=3):
        story.heading(f"{number}. {section}")
        story.paras(filler.paragraphs("retention", 2))
        story.bullets(filler.items("rule", "policy", 2))
    return _write_pdf(path, "Data Retention Policy", "How long data, models and logs are kept", story)


# ---------------------------------------------------------------------------------------------------------- DOCX


def _new_docx(title: str) -> DocxDocument:
    doc = Document()
    props = doc.core_properties
    props.title = title
    props.author = ORG_NAME
    props.last_modified_by = _CREATOR
    props.created = props.modified = _FIXED_TIME
    props.revision = 1
    doc.add_heading(title, level=0)
    return doc


def _save_docx(doc: DocxDocument, path: Path) -> Path:
    doc.save(str(_target(path)))
    normalize_zip(path)
    return path


def _docx_table(doc: DocxDocument, header: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    for cell, text in zip(table.rows[0].cells, header, strict=True):
        cell.text = text
    for row in rows:
        for cell, text in zip(table.add_row().cells, row, strict=True):
            cell.text = text


def _docx_bullets(doc: DocxDocument, items: Sequence[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def _render_minutes(world: World, files: Path) -> list[Path]:
    paths = []
    for meeting, day, _ in MODEL_REVIEWS:
        decisions = [d for d in world.decisions if d.meeting == meeting]
        paths.append(_model_review_minutes(world, meeting, day, decisions, files / minutes_path(day, "model_review")))
    for day, slug, name in FILLER_MEETINGS:
        paths.append(_filler_minutes(world, name, day, files / minutes_path(day, slug)))
    return paths


def _model_review_minutes(world: World, meeting: str, day: date, decisions: list, path: Path) -> Path:
    """Release-checkpoint decisions: a table in easy mode, sentences naming projects by alias in hard mode."""
    filler = Filler(world.seed, f"minutes:{day.isoformat()}")
    rng = random.Random(f"halcyon:{world.seed}:minutes:{day.isoformat()}")
    doc = _new_docx(f"{meeting} - minutes")
    leads = [world.team(t).lead_id for t in TEAMS] + [world.project(d.project_code).lead_id for d in decisions]
    attendees = [world.person(pid).name for pid in dict.fromkeys(leads)]
    doc.add_paragraph(f"Date: {day.isoformat()}")
    doc.add_paragraph("Attendees: " + ", ".join(attendees))
    doc.add_heading("Agenda", level=1)
    _docx_bullets(
        doc,
        (
            "Release checkpoint selection for the reviewed projects",
            "Release deadlines",
            "Evaluation practice and open questions",
        ),
    )
    doc.add_heading("Discussion", level=1)
    for text in filler.paragraphs("review", 4):
        doc.add_paragraph(text)
    doc.add_heading("Decisions", level=1)
    if world.hard:
        for d in decisions:
            ref = _project_ref(world, world.project(d.project_code), rng)
            doc.add_paragraph(
                f"Release checkpoint for {ref}: the group selected run {d.run_id}, evaluated on {d.benchmark} "
                f"({d.metric}). The release is due by {d.release_deadline.isoformat()}."
            )
    else:
        doc.add_paragraph("The group selected the following runs as release checkpoints:")
        _docx_table(
            doc,
            ("Project", "Release checkpoint (run)", "Headline benchmark", "Release deadline"),
            [
                (
                    f"{d.project_code} ({world.project(d.project_code).name})",
                    d.run_id,
                    f"{d.benchmark} ({d.metric})",
                    d.release_deadline.isoformat(),
                )
                for d in decisions
            ],
        )
    doc.add_heading("Action items", level=1)
    owners = rng.sample(attendees, 3)
    _docx_bullets(doc, [f"{o}: {item}" for o, item in zip(owners, filler.items("action", "review", 3), strict=True)])
    return _save_docx(doc, path)


def _filler_minutes(world: World, name: str, day: date, path: Path) -> Path:
    filler = Filler(world.seed, f"minutes:{day.isoformat()}")
    rng = random.Random(f"halcyon:{world.seed}:minutes:{day.isoformat()}")
    doc = _new_docx(f"{name} - minutes")
    attendees = [p.name for p in rng.sample(world.people, rng.randint(6, 9))]
    doc.add_paragraph(f"Date: {day.isoformat()}")
    doc.add_paragraph("Attendees: " + ", ".join(attendees))
    for heading in ("Updates", "Discussion"):
        doc.add_heading(heading, level=1)
        for text in filler.paragraphs("meeting", 4):
            doc.add_paragraph(text)
    doc.add_heading("Action items", level=1)
    owners = rng.sample(attendees, 4)
    _docx_bullets(doc, [f"{o}: {item}" for o, item in zip(owners, filler.items("action", "meeting", 4), strict=True)])
    return _save_docx(doc, path)


def _render_reports(world: World, files: Path) -> list[Path]:
    render = _render_report_deck if world.multi_source else _render_report
    return [render(world, r, files / world.report_path(r.team, r.quarter)) for r in world.quarterly_reports]


def _render_report(world: World, report: QuarterlyReport, path: Path) -> Path:
    """A team's quarterly report: headcount, projects, milestones and preliminary monthly GPU spend.

    Only the Q3 report states the planned 2027 headcount and project start dates (both may be registered conflicts).
    """
    team, quarter = report.team, report.quarter
    source = world.report_path(team, quarter)
    filler = Filler(world.seed, f"report:{team}:{quarter}")
    doc = _new_docx(f"{team} team - quarterly report, {quarter} 2026")
    doc.add_paragraph(f"Report date: {report.report_date.isoformat()}")
    doc.add_paragraph(f"Prepared by: {world.person(world.team(team).lead_id).name} (team lead)")
    doc.add_heading("Summary", level=1)
    doc.add_paragraph(filler.paragraph(f"report:{team.lower()}"))
    doc.add_paragraph(filler.paragraph(team.lower()))
    doc.add_heading("Team", level=1)
    doc.add_paragraph(f"The {team} team has {report.headcount} members at the end of {quarter} 2026.")
    if quarter == "Q3":
        planned = _stated(world, "planned_headcount_2027", team, source, world.team(team).planned_headcount_2027)
        if planned is not None:
            doc.add_paragraph(f"Approved headcount for 2027: {planned}.")
    doc.add_heading("Projects", level=1)
    header = ["Project", "Lead", "Status"] + (["Start date"] if quarter == "Q3" else [])
    rows = []
    for project in _team_projects(world, team):
        name = project.name if world.hard else f"{project.code} ({project.name})"
        row = [name, world.person(project.lead_id).name, project.status if quarter == "Q3" else "active"]
        if quarter == "Q3":
            start = _stated(world, "start_date", project.code, source, project.start_date)
            row.append(start or "-")
        rows.append(row)
    _docx_table(doc, header, rows)
    doc.add_heading("Milestones", level=1)
    meeting, day, _ = next(m for m in MODEL_REVIEWS if quarter_of(m[1]) == quarter)
    decided = [d for d in world.decisions if d.meeting == meeting and world.project(d.project_code).team == team]
    for d in decided:
        project = world.project(d.project_code)
        name = project.name if world.hard else f"{project.code} ({project.name})"
        doc.add_paragraph(
            f"At the {meeting} on {day.isoformat()}, run {d.run_id} was selected as the release checkpoint of "
            f"{name}; the release is due by {d.release_deadline.isoformat()}."
        )
    if not decided:
        doc.add_paragraph(f"No release checkpoint of the team's projects was selected at the {meeting}.")
    _docx_bullets(doc, filler.items("done", team.lower(), 3))
    doc.add_heading("GPU spend", level=1)
    doc.add_paragraph(
        "Preliminary monthly GPU spend of the team's projects from the monthly finance close (late-booked usage is "
        "not included):"
    )
    _docx_table(
        doc,
        ("Month", "GPU spend (USD, preliminary)"),
        [
            (f"{MONTH_NAMES[int(month[5:]) - 1]} 2026", _whole_dollars(report.gpu_spend_reported_usd[month]))
            for month in quarter_months(quarter)
        ],
    )
    doc.add_heading("Risks and next quarter", level=1)
    doc.add_paragraph(filler.paragraph(f"report:{team.lower()}"))
    _docx_bullets(doc, filler.items("risk", team.lower(), 3))
    return _save_docx(doc, path)


def _render_report_deck(world: World, report: QuarterlyReport, path: Path) -> Path:
    """Multi-source scale: the quarterly report as a slide deck, with the same facts as `_render_report`."""
    from pptx import Presentation
    from pptx.util import Inches, Pt

    team, quarter = report.team, report.quarter
    source = world.report_path(team, quarter)
    filler = Filler(world.seed, f"report:{team}:{quarter}")
    title = f"{team} team - quarterly report, {quarter} 2026"
    deck = Presentation()
    props = deck.core_properties
    props.title, props.author, props.last_modified_by = title, ORG_NAME, _CREATOR
    props.created = props.modified = _FIXED_TIME.replace(tzinfo=None)
    props.revision = 1

    def bullets(heading: str, items: Sequence[str]) -> None:
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = heading
        body = slide.placeholders[1].text_frame
        body.text = items[0]
        for item in items[1:]:
            body.add_paragraph().text = item

    def table(heading: str, header: Sequence[str], rows: Sequence[Sequence[str]], intro: str = "") -> None:
        slide = deck.slides.add_slide(deck.slide_layouts[5])
        slide.shapes.title.text = heading
        top = Inches(1.5)
        if intro:
            box = slide.shapes.add_textbox(Inches(0.5), top, Inches(9.0), Inches(0.6))
            box.text_frame.word_wrap = True
            box.text_frame.text = intro
            top = Inches(2.2)
        shape = slide.shapes.add_table(len(rows) + 1, len(header), Inches(0.5), top, Inches(9.0),
                                       Inches(0.4) * (len(rows) + 1))  # fmt: skip
        for j, text in enumerate(header):
            shape.table.cell(0, j).text = text
        for i, row in enumerate(rows, start=1):
            for j, text in enumerate(row):
                cell = shape.table.cell(i, j)
                cell.text = text
                cell.text_frame.paragraphs[0].runs[0].font.size = Pt(12)

    cover = deck.slides.add_slide(deck.slide_layouts[0])
    cover.shapes.title.text = title
    cover.placeholders[1].text = (
        f"Report date: {report.report_date.isoformat()}\n"
        f"Prepared by: {world.person(world.team(team).lead_id).name} (team lead)"
    )
    bullets("Summary", [filler.paragraph(f"report:{team.lower()}"), filler.paragraph(team.lower())])
    team_lines = [f"The {team} team has {report.headcount} members at the end of {quarter} 2026."]
    if quarter == "Q3":
        planned = _stated(world, "planned_headcount_2027", team, source, world.team(team).planned_headcount_2027)
        if planned is not None:
            team_lines.append(f"Approved headcount for 2027: {planned}.")
    bullets("Team", team_lines)
    header = ["Project", "Lead", "Status"] + (["Start date"] if quarter == "Q3" else [])
    rows = []
    for project in _team_projects(world, team):
        name = project.name if world.hard else f"{project.code} ({project.name})"
        row = [name, world.person(project.lead_id).name, project.status if quarter == "Q3" else "active"]
        if quarter == "Q3":
            row.append(_stated(world, "start_date", project.code, source, project.start_date) or "-")
        rows.append(row)
    table("Projects", header, rows)
    meeting, day, _ = next(m for m in MODEL_REVIEWS if quarter_of(m[1]) == quarter)
    decided = [d for d in world.decisions if d.meeting == meeting and world.project(d.project_code).team == team]
    milestones = []
    for d in decided:
        project = world.project(d.project_code)
        name = project.name if world.hard else f"{project.code} ({project.name})"
        milestones.append(
            f"At the {meeting} on {day.isoformat()}, run {d.run_id} was selected as the release checkpoint of "
            f"{name}; the release is due by {d.release_deadline.isoformat()}."
        )
    if not decided:
        milestones.append(f"No release checkpoint of the team's projects was selected at the {meeting}.")
    bullets("Milestones", milestones + filler.items("done", team.lower(), 3))
    table(
        "GPU spend",
        ("Month", "GPU spend (USD, preliminary)"),
        [
            (f"{MONTH_NAMES[int(month[5:]) - 1]} 2026", _whole_dollars(report.gpu_spend_reported_usd[month]))
            for month in quarter_months(quarter)
        ],
        intro="Preliminary monthly GPU spend of the team's projects from the monthly finance close (late-booked usage "
        "is not included):",
    )
    bullets(
        "Risks and next quarter", [filler.paragraph(f"report:{team.lower()}"), *filler.items("risk", team.lower(), 3)]
    )
    deck.save(str(_target(path)))
    normalize_zip(path)
    return path


def _render_onboarding(world: World, path: Path) -> Path:
    filler = Filler(world.seed, "onboarding")
    doc = _new_docx("Onboarding guide")
    doc.add_paragraph(
        f"Welcome to the {ORG_NAME}. This guide explains how the lab is organised, where documents and data live, "
        "and what to do in your first weeks."
    )
    doc.add_heading("Teams", level=1)
    _docx_table(
        doc,
        ("Team", "Lead", "Wiki page"),
        [(t, world.person(world.team(t).lead_id).name, team_wiki_path(t)) for t in TEAMS],
    )
    doc.add_paragraph(f"Projects, their codes and the names people use for them are listed in {PROJECT_INDEX_MD}.")
    doc.add_heading("Where things live", level=1)
    policies = [COMPUTE_POLICY_PDF, *(travel_policy_path(world, p.version) for p in world.travel_policies)]
    _docx_bullets(
        doc,
        (
            f"Run records and evaluation results: {EXPERIMENTS_DB}",
            f"GPU rates: {RATE_CARD_XLSX} and the pricing memo {PRICING_MEMO_PDF}",
            f"Project budgets: {BUDGETS_XLSX}",
            f"Expenses and exchange rates: {EXPENSES_CSV} and {FX_CSV}",
            f"People directory: {DIRECTORY_CSV}",
            f"Policies: {', '.join(policies)} and {DATA_RETENTION_PDF}",
            "Meeting minutes: meetings/, quarterly reports: reports/, weekly notes: notes/weekly/",
            "Runbooks: runbooks/, charts: charts/, dashboard screenshots: screens/",
            *(
                (
                    f"Burst-partition usage statements (e-mails of the cloud provider): {BURST_DIR}/",
                    f"Interactive-partition runs: the '{INTERACTIVE_HEADING}' tables of the weekly notes",
                    f"Expenses of the London office: {LONDON_EXPENSES_XLSX}",
                    "Quarterly team reports are slide decks (reports/*.pptx)",
                )
                if world.multi_source
                else ()
            ),
        ),
    )
    doc.add_heading("Your first weeks", level=1)
    for text in filler.paragraphs("ops", 2):
        doc.add_paragraph(text)
    _docx_bullets(doc, filler.items("next", "ops", 5))
    doc.add_heading("Working on the cluster", level=1)
    doc.add_paragraph(f"Read the compute usage policy ({COMPUTE_POLICY_PDF}) before you launch your first job.")
    for text in filler.paragraphs("platform", 2):
        doc.add_paragraph(text)
    doc.add_heading("Good habits", level=1)
    _docx_bullets(doc, filler.items("rule", "policy", 5))
    return _save_docx(doc, path)


# ------------------------------------------------------------------------------------------------------ Markdown


def _write_md(path: Path, lines: Sequence[str]) -> Path:
    with _target(path).open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines).rstrip("\n") + "\n")
    return path


def _md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows] + [""]


def _render_project_index(world: World, path: Path) -> Path:
    rows = [(p.code, p.name, "; ".join(p.aliases), p.team, world.person(p.lead_id).name) for p in world.projects]
    lines = [
        "# Project index",
        "",
        "One row per project of the lab. Aliases are the names people use for a project in meetings and notes.",
        "",
        *_md_table(("Code", "Official name", "Aliases", "Team", "Lead"), rows),
    ]
    return _write_md(path, lines)


_TEAM_MISSIONS = {
    "Speech": "The Speech team builds the lab's speech and audio models and the tooling around them.",
    "Vision": "The Vision team builds the lab's computer vision models and the tooling around them.",
    "Language": "The Language team builds the lab's language models and assistants and the tooling around them.",
    "Platform": "The Platform team runs the shared GPU cluster and the internal tooling of the lab.",
}


def _render_team_wiki(world: World, team: str, path: Path) -> Path:
    """Members, responsibilities, projects (with start dates) and the headcount statement of a team."""
    source = team_wiki_path(team)
    filler = Filler(world.seed, f"wiki:{team}")
    lead = world.person(world.team(team).lead_id)
    members = world.team_members(team)
    lines = [
        f"# {team} team",
        "",
        f"Last updated: {WIKI_UPDATED.isoformat()}",
        "",
        f"Team lead: {lead.name} ({lead.email})",
        "",
        "## Responsibilities",
        "",
        _TEAM_MISSIONS[team],
        "",
        *[line for text in filler.paragraphs(team.lower(), 2) for line in (text, "")],
        "## Members",
        "",
        *_md_table(("Name", "Role", "Email", "Office"), [(p.name, p.role, p.email, p.office) for p in members]),
        "## Projects",
        "",
    ]
    rows = [
        (
            p.code,
            p.name,
            p.status,
            world.person(p.lead_id).name,
            _stated(world, "start_date", p.code, source, p.start_date) or "-",
        )
        for p in _team_projects(world, team)
    ]
    lines += _md_table(("Code", "Project", "Status", "Lead", "Start date"), rows)
    planned = _stated(world, "planned_headcount_2027", team, source, world.team(team).planned_headcount_2027)
    lines += ["## Headcount", "", f"The {team} team currently has {len(members)} members."]
    if planned is not None:
        lines.append(f"Approved headcount for 2027: {planned}.")
    lines += ["", "## How we work", "", filler.paragraph(team.lower()), ""]
    lines += [f"- {item}" for item in filler.items("next", team.lower(), 4)]
    return _write_md(path, lines)


def _render_runbooks(world: World, files: Path) -> list[Path]:
    paths = []
    for slug, title, topic in RUNBOOKS:
        filler = Filler(world.seed, f"runbook:{slug}")
        lines = [f"# {title}", "", "Owner: Platform team", "", "## Purpose", "", filler.paragraph(topic), ""]
        if slug == "experiment_database":
            lines += _experiment_db_section(world)
        lines += ["## Before you start", ""] + [f"- {item}" for item in filler.items("step", topic, 4)] + [""]
        lines += ["## Procedure", ""]
        lines += [f"{i}. {item}" for i, item in enumerate(filler.items("step", topic, 7), start=1)] + [""]
        lines += ["## Troubleshooting", ""]
        lines += [line for text in filler.paragraphs(topic, 4) for line in (text, "")]
        lines += ["## Escalation", "", filler.paragraph("ops"), ""]
        paths.append(_write_md(files / f"runbooks/{slug}.md", lines))
    return paths


def _experiment_db_section(world: World) -> list[str]:
    lines = [
        "## Tables",
        "",
        f"The database {EXPERIMENTS_DB} (SQLite) has these tables:",
        "",
        "- `people`: person_id, name, team, role, email, start_date.",
        "- `runs`: run_id, project_code, owner_id (a person_id), gpu_type, num_gpus, start_ts, end_ts (UTC), "
        "gpu_hours, status (completed, failed, cancelled or running), approval_id"
        + (", retracted." if world.hard else "."),
        "- `eval_results`: run_id, benchmark, metric, value (one row per benchmark a completed run was evaluated on).",
    ]
    if world.hard:
        lines += [
            f"- `{LEGACY_TABLE}`: the same columns as `runs`, with gpu_minutes instead of gpu_hours.",
            "",
            LEGACY_RULE,
            RETRACTED_RULE,
        ]
    lines += ["", GPU_HOURS_RULE, ""]
    if world.multi_source:
        lines += [BURST_RULE, INTERACTIVE_RULE, ""]
    return lines


def _render_weekly_notes(world: World, files: Path) -> list[Path]:
    if world.multi_source:
        return [
            _weekly_note_multi_source(world, team, week, files / weekly_note_path(week, team))
            for team in TEAMS
            for week in range(FIRST_WEEK, LAST_WEEK + 1)
        ]
    paths = []
    for team in TEAMS:
        rng = random.Random(f"halcyon:{world.seed}:weeks:{team}")
        weeks = sorted(rng.sample(range(FIRST_WEEK, LAST_WEEK + 1), WEEKLY_NOTES_PER_TEAM))
        paths += [_weekly_note(world, team, week, files / weekly_note_path(week, team)) for week in weeks]
    return paths


_STATUS_PHRASES = {"completed": "completed", "failed": "failed", "cancelled": "was cancelled",
                   "running": "is still running"}  # fmt: skip


def _weekly_note(world: World, team: str, week: int, path: Path) -> Path:
    """Mostly filler, plus facts of the week: up to two runs of the team's projects, model reviews and events."""
    rng = random.Random(f"halcyon:{world.seed}:note:{team}:{week}")
    filler = Filler(world.seed, f"note:{team}:{week}")
    topic = team.lower()
    monday = date.fromisocalendar(2026, week, 1)
    sunday = monday + timedelta(days=6)
    author = rng.choice(world.team_members(team))
    codes = {p.code for p in _team_projects(world, team)}
    runs = [r for r in world.counted_runs() if r.project_code in codes and monday <= r.start_ts.date() <= sunday]
    facts = [_run_fact(world, run, rng) for run in rng.sample(runs, min(2, len(runs)))]
    for meeting, day, _ in MODEL_REVIEWS:
        if monday <= day <= sunday:
            facts.append(
                f"The {meeting} took place on {day.isoformat()}; the decisions are in "
                f"{minutes_path(day, 'model_review')}."
            )
    for name, city, _, first, last, focus in EVENTS:
        if focus == team and first <= sunday and last >= monday:
            facts.append(f"{name} in {city} runs from {first.isoformat()} to {last.isoformat()}.")
    lines = [
        f"# {team} team - weekly notes, 2026-W{week:02d}",
        "",
        f"Week of {monday.isoformat()}. Author: {author.name}",
        "",
        "## Highlights",
        "",
        *[f"- {item}" for item in facts + filler.items("done", topic, 3)],
        "",
        "## Progress",
        "",
        *[line for text in filler.paragraphs(topic, 6) for line in (text, "")],
        "## Risks and blockers",
        "",
        *[line for text in filler.paragraphs(topic, 2) for line in (text, "")],
        "## Next week",
        "",
        *[f"- {item}" for item in filler.items("next", topic, 4)],
    ]
    return _write_md(path, lines)


def _weekly_note_multi_source(world: World, team: str, week: int, path: Path) -> Path:
    """Every week of every team: facts of the week, the interactive runs of the team's projects, and shorter filler."""
    rng = random.Random(f"halcyon:{world.seed}:note:{team}:{week}")
    filler = Filler(world.seed, f"note:{team}:{week}")
    topic = team.lower()
    monday = date.fromisocalendar(2026, week, 1)
    sunday = monday + timedelta(days=6)
    author = rng.choice(world.team_members(team))
    codes = {p.code for p in _team_projects(world, team)}
    week_runs = [r for r in world.counted_runs() if r.project_code in codes and monday <= r.start_ts.date() <= sunday]
    facts = [_run_fact(world, run, rng) for run in rng.sample(week_runs, min(2, len(week_runs)))]
    for meeting, day, _ in MODEL_REVIEWS:
        if monday <= day <= sunday:
            facts.append(
                f"The {meeting} took place on {day.isoformat()}; the decisions are in "
                f"{minutes_path(day, 'model_review')}."
            )
    for name, city, _, first, last, focus in EVENTS:
        if focus == team and first <= sunday and last >= monday:
            facts.append(f"{name} in {city} runs from {first.isoformat()} to {last.isoformat()}.")
    interactive = [r for r in week_runs if r.partition == "interactive"]
    lines = [
        f"# {team} team - weekly notes, 2026-W{week:02d}",
        "",
        f"Week of {monday.isoformat()}. Author: {author.name}",
        "",
        "## Highlights",
        "",
        *[f"- {item}" for item in facts + filler.items("done", topic, 1)],
        "",
        f"## {INTERACTIVE_HEADING}",
        "",
    ]
    if interactive:
        lines += ["Runs of the team's projects on the interactive partition that started this week:", ""]
        lines += _md_table(INTERACTIVE_COLUMNS, [_interactive_row(world, r) for r in interactive])
    else:
        lines += ["No run of the team's projects started on the interactive partition this week.", ""]
    lines += [
        "## Progress",
        "",
        filler.paragraph(topic),
        "",
        "## Next week",
        "",
        *[f"- {item}" for item in filler.items("next", topic, 2)],
    ]
    return _write_md(path, lines)


def _interactive_row(world: World, run: Run) -> list[str]:
    return [
        run.run_id,
        run.project_code,
        world.person(run.owner_id).name,
        run.gpu_type,
        str(run.num_gpus),
        iso_utc(run.start_ts),
        "-" if run.end_ts is None else iso_utc(run.end_ts),
        "-" if run.gpu_hours is None else f"{run.gpu_hours:.2f}",
        run.status,
    ]


def burst_statement_path(month: str) -> str:
    return f"{BURST_DIR}/{month}_burst_usage_statement.eml"


def _render_burst_statements(world: World, files: Path) -> list[Path]:
    """One plain-text e-mail per month listing the month's burst-partition runs as CSV lines in the body."""
    paths = []
    for number in range(1, len(MONTH_NAMES) + 1):
        month = f"2026-{number:02d}"
        runs = [r for r in world.counted_runs() if r.partition == "burst" and month_of(r.start_ts.date()) == month]
        last_day = (date(2026, number + 1, 1) if number < 12 else date(2027, 1, 1)) - timedelta(days=1)
        sent = datetime(last_day.year, last_day.month, last_day.day, 23, 30, tzinfo=UTC)
        name = f"{MONTH_NAMES[number - 1]} 2026"
        rows = [",".join(BURST_COLUMNS)]
        for run in runs:
            rows.append(",".join((
                run.run_id, run.project_code, world.person(run.owner_id).email, run.gpu_type, str(run.num_gpus),
                iso_utc(run.start_ts), "" if run.end_ts is None else iso_utc(run.end_ts),
                "" if run.gpu_hours is None else f"{run.gpu_hours:.2f}", run.status, run.approval_id or "",
            )))  # fmt: skip
        body = [
            "Dear Halcyon Finance team,",
            "",
            (
                f"Below is the usage statement of your burst partition for {name} ({len(runs)} runs). It lists every "
                "job that started on the partition during the month, with its owner, GPU type, number of GPUs, start "
                "and end time (UTC), usage in GPU-hours and final status. Jobs that are still running at the end of "
                "the month have no end time and no usage yet, and later statements do not repeat them."
            ),
            "",
            *rows,
            "",
            (
                "Usage is charged at the internal rates of your rate card, as agreed in the partition contract. Reply "
                "to this message if a line looks wrong."
            ),
            "",
            "Kind regards,",
            "Nimbus Cloud billing",
        ]
        header = [
            f"From: {BURST_SENDER}",
            f"To: Halcyon Finance <finance@{world.people[0].email.split('@')[1]}>",
            f"Date: {format_datetime(sent)}",
            f"Subject: Burst partition usage statement - {name}",
            f"Message-ID: <burst-{month}@nimbus-cloud.example>",
            "MIME-Version: 1.0",
            'Content-Type: text/plain; charset="us-ascii"',
            "Content-Transfer-Encoding: 7bit",
        ]
        path = _target(files / burst_statement_path(month))
        path.write_bytes(("\n".join(header + [""] + body) + "\n").encode("ascii"))
        paths.append(path)
    return paths


def _run_fact(world: World, run: Run, rng: random.Random) -> str:
    project = world.project(run.project_code)
    text = (
        f"Run {run.run_id} on {_project_ref(world, project, rng)} {_STATUS_PHRASES[run.status]} "
        f"({run.num_gpus} x {run.gpu_type})."
    )
    if run.status == "completed":
        value = world.eval_value(run.run_id, project.headline_benchmark)
        metric = BENCHMARK_SPECS[project.headline_benchmark][0]
        text += f" It scored {value} {metric} on {project.headline_benchmark}."
    return text


# -------------------------------------------------------------------------------------------------------- images

CHART_DPI = 150
SPEND_FIGSIZE = (9, 13.5)  # inches, portrait: 1350 x 2025 px
SPEND_LABEL_POINTS = 12
JPEG_QUALITY = 85
_RC = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11, "path.simplify": True}


def spend_chart_figure(entry: dict[str, Any]) -> Figure:
    """Grouped horizontal bars of monthly GPU spend: one group per month (top to bottom), one bar per team.

    Every bar carries a horizontal label "<team> $<amount>" at its end, on the bar's own row, in a
    `SPEND_LABEL_POINTS` font; the figure is portrait so that the labels stay large when a viewer scales the short
    side down, and the x range leaves room for the longest label.
    """
    with matplotlib.rc_context(_RC):
        fig = Figure(figsize=SPEND_FIGSIZE, dpi=CHART_DPI)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        series = entry["series"]
        height = 0.8 / len(series)
        peak = max(float(v) for line in series for v in line["values"])
        for i, line in enumerate(series):
            offset = (i - (len(series) - 1) / 2) * height
            ys = [m + offset for m in range(len(entry["months"]))]
            bars = ax.barh(ys, [float(v) for v in line["values"]], 0.9 * height, label=line["team"])
            ax.bar_label(bars, labels=line["labels"], padding=4, fontsize=SPEND_LABEL_POINTS)
        ax.set_yticks(range(len(entry["months"])), entry["month_labels"], fontsize=12)
        ax.invert_yaxis()
        ax.margins(y=0.01)
        ax.tick_params(axis="x", labelsize=10)
        ax.set_xlim(0, peak * 1.6)
        ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
        ax.set_xlabel("USD")
        ax.grid(axis="x", alpha=0.3)
        fig.suptitle(entry["title"], fontsize=13)
        fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.97), ncols=len(series), fontsize=12, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def eval_curve_figure(entry: dict[str, Any]) -> Figure:
    """Headline metric of a project's checkpoints, one labelled point per run."""
    with matplotlib.rc_context(_RC):
        fig = Figure(figsize=(9, 5), dpi=CHART_DPI)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        points = entry["points"]
        xs = list(range(len(points)))
        ys = [float(p["value"]) for p in points]
        ax.plot(xs, ys, marker="o")
        for x, y, point in zip(xs, ys, points, strict=True):
            ax.annotate(point["value"], (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.set_xticks(xs, [p["run_id"] for p in points], rotation=30)
        better = "lower" if entry["lower_is_better"] else "higher"
        ax.set_ylabel(f"{entry['metric']} on {entry['benchmark']} ({better} is better)")
        ax.set_xlabel("checkpoint (run)")
        ax.set_title(entry["title"])
        ax.margins(y=0.2)
        fig.tight_layout()
    return fig


def okr_figure(entry: dict[str, Any]) -> Figure:
    """A dashboard screenshot: a title bar and the OKR table."""
    with matplotlib.rc_context(_RC):
        fig = Figure(figsize=(12, 4.6), dpi=CHART_DPI)
        FigureCanvasAgg(fig)
        fig.patch.set_facecolor("#f4f6f8")
        fig.text(0.02, 0.95, entry["title"], fontsize=14, weight="bold", va="top")
        fig.text(0.02, 0.895, entry["subtitle"], fontsize=9, color="#555555", va="top")
        ax = fig.add_axes((0.02, 0.02, 0.96, 0.82))
        ax.axis("off")
        table = ax.table(
            cellText=entry["rows"],
            colLabels=entry["columns"],
            colWidths=[0.1, 0.17, 0.43, 0.16, 0.14],
            cellLoc="left",
            colLoc="left",
            loc="upper center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.45)
        for (row, _), cell in table.get_celld().items():
            cell.set_edgecolor("#c8ccd0")
            cell.set_facecolor("#dfe5ea" if row == 0 else "white")
    return fig


def save_png(fig: Figure, path: Path) -> Path:
    with matplotlib.rc_context(_RC):
        fig.savefig(_target(path), format="png", dpi=CHART_DPI, metadata={"Software": None})
    return path


def save_jpg(fig: Figure, path: Path) -> Path:
    """Render through PNG and save with Pillow at a fixed quality; Pillow adds no EXIF unless asked to."""
    buffer = BytesIO()
    with matplotlib.rc_context(_RC):
        fig.savefig(buffer, format="png", dpi=CHART_DPI, metadata={"Software": None})
    buffer.seek(0)
    with Image.open(buffer) as image:
        image.convert("RGB").save(_target(path), format="JPEG", quality=JPEG_QUALITY, optimize=False)
    return path


def _render_images(world: World, files: Path, charts: dict[str, Any]) -> list[Path]:
    spend = _spend_entry(world)
    curves = _eval_curve_entries(world)
    okr = _okr_entry(world)
    charts.update(monthly_gpu_spend_by_team=spend, eval_curves=curves, okr_dashboard_q3=okr)
    paths = [save_png(spend_chart_figure(spend), files / spend["file"])]
    paths += [save_png(eval_curve_figure(entry), files / entry["file"]) for entry in curves]
    paths.append(save_jpg(okr_figure(okr), files / okr["file"]))
    return paths


def _spend_entry(world: World) -> dict[str, Any]:
    """Monthly GPU spend per team (`World.team_gpu_spend`: billable, counted runs of the team's projects)."""
    months = [f"2026-{m:02d}" for m in range(1, len(MONTH_NAMES) + 1)]
    series = []
    for team in TEAMS:
        values = [world.team_gpu_spend(team, month) for month in months]
        series.append(
            {
                "team": team,
                "values": [str(v) for v in values],
                "labels": [f"{team} ${_whole_dollars(v)}" for v in values],
            }
        )
    return {
        "file": SPEND_CHART_PNG,
        "title": "Monthly GPU spend by team, January-October 2026 (USD, all billable runs)",
        "months": months,
        "month_labels": list(MONTH_NAMES),
        "series": series,
    }


def _eval_curve_entries(world: World, points: int = 8) -> list[dict[str, Any]]:
    """One chart per two real projects: the headline metric of up to `points` completed runs spread over the year."""
    rng = random.Random(f"halcyon:{world.seed}:eval_curves")
    real = world.real_projects()
    chosen = {p.code for p in rng.sample(real, len(real) // 2)}
    entries = []
    for project in (p for p in real if p.code in chosen):
        benchmark = project.headline_benchmark
        metric, lower_is_better, _ = BENCHMARK_SPECS[benchmark]
        done = [r for r in world.counted_runs() if r.project_code == project.code and r.status == "completed"]
        count = min(points, len(done))
        picked = [done[round(i * (len(done) - 1) / (count - 1))] for i in range(count)] if count > 1 else done
        entries.append(
            {
                "file": eval_curve_path(project.code),
                "title": f"{project.code} {project.name}: {benchmark} by checkpoint",
                "project_code": project.code,
                "benchmark": benchmark,
                "metric": metric,
                "lower_is_better": lower_is_better,
                "points": [{"run_id": r.run_id, "value": str(world.eval_value(r.run_id, benchmark))} for r in picked],
            }
        )
    return entries


_OKR_CAPABILITY = {
    "Speech": ("Newly transcribed audio clips", ("30k", "40k", "50k")),
    "Vision": ("Newly labelled images", ("20k", "25k", "30k")),
    "Language": ("Human preference ratings collected", ("4k", "6k", "8k")),
    "Platform": ("Median queue wait for interactive jobs", ("< 10 min", "< 15 min")),
}
_OKR_STATUSES = ("on track", "at risk", "done")


def _okr_entry(world: World) -> dict[str, Any]:
    """Q3 OKR targets per team; this content exists only in the dashboard screenshot."""
    rng = random.Random(f"halcyon:{world.seed}:okr")
    rows = []
    for team in TEAMS:
        projects = [p for p in world.real_projects() if p.team == team]
        project = rng.choice(projects)
        benchmark = project.headline_benchmark
        metric, lower_is_better, _ = BENCHMARK_SPECS[benchmark]
        q2 = [
            world.eval_value(r.run_id, benchmark)
            for r in world.counted_runs()
            if r.project_code == project.code and r.status == "completed" and quarter_of(r.start_ts.date()) == "Q2"
        ]
        if not q2:
            raise AssertionError(f"no completed Q2 run of {project.code} to set its Q3 OKR target from")
        best = min(q2) if lower_is_better else max(q2)
        places = Decimal("0.1") if metric == "latency_ms" else _CENT
        if lower_is_better:
            target = f"<= {(best * Decimal('0.95')).quantize(places, rounding=ROUND_HALF_UP)}"
        else:
            target = f">= {min(best * Decimal('1.02'), Decimal('99.5')).quantize(places, rounding=ROUND_HALF_UP)}"
        rows.append(
            [team, "Model quality", f"{project.name}: {metric} on {benchmark}", target, rng.choice(_OKR_STATUSES)]
        )
        project = rng.choice(projects)
        rows.append([team, "Reliable releases", f"{project.name}: release readiness review held", "by 2026-09-30",
                     rng.choice(_OKR_STATUSES)])  # fmt: skip
        label, choices = _OKR_CAPABILITY[team]
        rows.append([team, "Capabilities", label, rng.choice(choices), rng.choice(_OKR_STATUSES)])
    return {
        "file": OKR_SCREEN_JPG,
        "title": "Halcyon OKR tracker - Q3 2026 targets",
        "subtitle": "Snapshot of the team OKR board (targets set at the start of Q3)",
        "columns": ["Team", "Objective", "Key result", "Q3 target", "Status"],
        "rows": rows,
    }
