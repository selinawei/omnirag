"""Sufficiency reflection and abstention (proposal 5.3, self-reflection loop; ALGORITHM §3 item 3, hypothesis H1).

`reflect(question, draft, ctx, expected_evidence=None) -> Sufficiency` judges whether the evidence behind a draft
answer suffices to answer the question. Rules decide what they can first, because a three-way model judgment is least
reliable in its middle class:

- `no_evidence` (decisive, `not_in_data`): the draft cites no evidence id that resolves in the store. Planner sub-task
  labels (`[n1]`, `[Sub-task 2]`) are not citations: they are stripped before the ids are read (so `[n1, sql:...]`
  still cites the sql id), and a draft citing only labels is sent back to cite the ids behind them.
- `empty_sql` (candidate only, `not_in_data`): every SQL result the draft relies on (its cited `sql:` ids, else every
  `sql:` id of the question) is empty (no rows, or only NULL cells: an aggregate over no rows) or aggregates zero
  matching rows (`COUNT(*) = 0`). Never decisive: "no project ran in August" can be the answer. When the statements
  citing those results assert absence ("none", "no", "zero", "did not", ...), the empty result supports the answer
  and the rule does not fire.
- `out_of_range` (`out_of_range`): every period the question names explicitly lies ENTIRELY outside the date coverage
  (card profiles, all date columns) of the sources the draft cites (or, without citations, of every source with date
  coverage). Decisive only when NO source in the store covers any of the periods and every cited source has date
  coverage. When an uncited source covers the period, the hit is a candidate whose gap names that source; when a
  cited document has no date coverage, a candidate too. A partly covered period is not out of range. Periods are
  parsed conservatively (`parse_periods`): a question with a year-like number that is not clearly a year is not
  judged.
- `conflict` (candidate only, `conflict`): two numbers of the same kind and unit in one line of the draft, cited to
  different sources, for the same period and the same (or an unnamed) metric, differ by more than
  `reflect.conflict_rel_tol`. Only the model check can confirm a conflict.
- `conflict_stated` (candidate only, `conflict`): the draft itself says that sources disagree ("the sources
  conflict", "reported differently", "a discrepancy") yet answers. F_core: such drafts kept one of the values.
- `substitution` (`not_in_data`): the draft says a named entity (a project, team, person, company, product or
  codename, with its name quoted or capitalised) was not found or does not exist, and answers on an explicit
  reinterpretation ("assuming it means ...", "if the question refers to ..."). An answer for a similar-named entity is
  not an answer for the one asked about (F_core: such drafts were kept). A measure the answer computes or defines (a
  ratio, a margin, the reading of a financial term) is not a named entity and never fires the rule. Decisive only when
  none of the name's distinctive words appears in the cited evidence; otherwise a candidate for the model check (the
  evidence may hold the entity under a longer or shorter name). The gather round lets the agent check the exact name.

Without a decisive rule hit, one structured call (role `reflect`, thinking off: reasoning fine-tuning lowers
abstention) gets the question, the draft, the cited evidence texts, the planner's expected evidence and the candidate
notes, and returns `{sufficient, missing[], conflict, time_scope_ok, reason_code}`. A cited `sql:` result is shown
whole (`reflect.full_sql_evidence`, freeze-8 R2): its row_count and lineage first, its rows up to
`reflect.sql_evidence_chars`, and any rows beyond named as elided for display only, so a display cut is never read as
a gap (freeze-7: right drafts abstained on "the evidence is truncated"). A failed or unusable reply keeps
the draft (fail open: reflection must not turn answers into abstentions because it broke; verification still runs).

`run_reflection(...)` is the pipeline stage. An insufficient verdict with rounds (`limits.reflection_rounds`) and step
budget left appends a user message naming the gaps ("Gather evidence for: ...") and continues the SAME loop
conversation with the remaining steps. After the last round the decision is:
- sufficient -> keep the draft;
- insufficient with `reason_code` `none` -> keep the draft as a PARTIAL answer: the core of the question is answered
  and only parts are missing (the answer states them). Partial answers are not abstentions;
- insufficient with a reason code (`not_in_data | conflict | out_of_range`: the core cannot be answered) -> abstain:
  "Cannot determine: <reason phrase> — <why>", where <why> is plain language for the user (`RuleHit.user`, the
  model's `missing`), never the rule's trace detail.
A draft that already abstains is kept as it is (the agent judged the evidence insufficient itself) unless
`reflect.recheck_abstentions` is on. Each check is a `reflect` trace span with the rule hits and the model verdict.
"""

from __future__ import annotations

import calendar
import datetime as dt
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from omnirag.agent.loop import LoopResult, add_usage, clean_text, run_loop
from omnirag.agent.tools import ToolContext
from omnirag.answer import CITE_GROUP_RE, cited_ids, parse_abstention, split_claims
from omnirag.config import ConfigError
from omnirag.llm import LLMError, thinking_kwargs
from omnirag.llm.client import parse_arguments
from omnirag.store import Store
from omnirag.store.evidence import parse_evidence_id
from omnirag.store.render import render_evidence
from omnirag.tools import ToolSpec
from omnirag.verify.claims import extract_mentions, period_scope, strip_citations
from omnirag.verify.numeric import entity_mismatch

ROLE = "reflect"
REASON_CODES = ("none", "not_in_data", "conflict", "out_of_range")
REASON_PHRASES = {
    "not_in_data": "not in the data",
    "conflict": "sources conflict",
    "out_of_range": "outside the data's time range",
}
NOT_FOUND = "I could not find this in the indexed sources"
MAX_GAPS = 8  # gap items named in one gather message
GAP_CHARS = 300  # per gap item

REFLECT_SYSTEM = """You check, before an answer is shown, whether the evidence it cites is sufficient to answer the \
question. Judge only from the evidence shown below, not from your own knowledge. Notes from automatic checks are \
candidates to confirm or reject against the evidence, not facts.

Return JSON:
- sufficient: true when the cited evidence supports a complete answer to every part of the question (every entity, \
period and quantity asked); false otherwise.
- missing: the specific facts still needed, each phrased as something to look up (e.g. "GPU cost of the speech \
project in August 2024"); [] when sufficient.
- conflict: true when two sources give different values for the same quantity (same entity, metric and period) and \
the evidence does not say which one is right (a newer date settles it only when a source says the newer value \
replaces the older); values for different entities, metrics or periods are not a conflict. A draft that itself \
reports such a disagreement and then picks a value has reason_code "conflict".
- time_scope_ok: false when the question asks about a period the evidence does not cover, or when the draft answers \
for a different period than the one asked (e.g. it computed a period defined from the data, such as "after the last \
recorded month", from only part of the data); true otherwise.
- reason_code: why the CORE of the question cannot be answered: "not_in_data" (the facts it needs are not in the \
evidence), "conflict" (sources disagree on the core value), "out_of_range" (the period asked about lies outside the \
data's time range), or "none" when the core is answered, even if some parts are missing. A partial answer that \
answers the main question and states what is missing has reason_code "none". When the evidence shows that a project, \
person, team or document named in the question does not exist in the sources, the core cannot be answered: \
sufficient false and reason_code "not_in_data", even if the draft answers 0, none or N/A for it, or answers for a \
similar-named entity instead. A measure the draft computes or defines from stated items (a ratio, a margin) is not \
missing. An entity that exists but has no matching records (an empty set, such as zero matching \
rows) is a real answer."""

REFLECT_USER = """Question: {question}
{expected}
Draft answer:
{draft}

Cited evidence:
{evidence}
{notes}"""

REFLECT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "sufficiency",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "sufficient": {"type": "boolean"},
                "missing": {"type": "array", "items": {"type": "string"}},
                "conflict": {"type": "boolean"},
                "time_scope_ok": {"type": "boolean"},
                "reason_code": {"type": "string", "enum": list(REASON_CODES)},
            },
            "required": ["sufficient", "missing", "conflict", "time_scope_ok", "reason_code"],
            "additionalProperties": False,
        },
    },
}

GATHER_MSG = """Before this answer is final: a check found the evidence above insufficient. Gather evidence for:
{gaps}
Use the tools to look for exactly these gaps (read the relevant source cards for table and column names, values and \
date coverage). Then write the complete answer again in the required format, citing only ids from tool results. If \
the sources answer only part of the question, answer that part and state precisely what is missing; if they cannot \
answer its core, start the answer with "Cannot determine:"."""


# --- results ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RuleHit:
    rule: str  # no_evidence | empty_sql | out_of_range | conflict | conflict_stated | substitution
    decisive: bool  # decides the verdict without the model check
    reason_code: str  # the abstention reason this rule points to
    detail: str  # what the rule found, for the trace and as a note to the model check
    gap: str  # what to gather in the next round
    data: dict = field(default_factory=dict)
    user: str = ""  # plain-language reason for the user, used in the abstention text


@dataclass
class Sufficiency:
    sufficient: bool
    missing: list[str]
    reason_code: str  # one of REASON_CODES ("none" when sufficient or only parts are missing)
    rule_hits: list[RuleHit]
    conflict: bool = False
    time_scope_ok: bool = True
    decided_by: str = "llm"  # rules | llm | error (the check failed: the draft is kept)
    verdict: dict | None = None  # the model's reply as parsed
    note: str | None = None  # why the model check could not decide

    def trace(self) -> dict[str, Any]:
        out = asdict(self)
        out["rule_hits"] = [asdict(h) for h in self.rule_hits]
        return out


@dataclass
class Reflection:
    """The reflection stage's result: the final loop state and the answer to keep."""

    draft: LoopResult  # the loop result, with gather rounds merged in (steps include the reflect events)
    answer: str  # the draft text, or the abstention text when `abstained`
    outcome: str  # sufficient | partial | abstained | agent_abstained | kept (the check failed) | off
    rounds: int = 0  # gather rounds run
    sufficiency: Sufficiency | None = None  # the last verdict (None when nothing was checked)
    abstained: bool = False  # abstained by reflection
    abstain_reason: str | None = None


# --- periods ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Period:
    """A period the question names: a date interval (an open end is None), the months of any year (a yearless
    month, quarter or half), or `always` (resolved against the data itself: relative or open-ended yearless)."""

    text: str
    lo: dt.date | None = None
    hi: dt.date | None = None
    months: frozenset[int] = frozenset()
    always: bool = False

    def overlaps(self, lo: dt.date, hi: dt.date) -> bool:
        if self.always:
            return True
        if self.months:
            y, m = lo.year, lo.month
            for _ in range(12):  # 12 consecutive calendar months contain every month
                if (y, m) > (hi.year, hi.month):
                    return False
                if m in self.months:
                    return True
                y, m = (y + 1, 1) if m == 12 else (y, m + 1)
            return False
        return (self.lo is None or self.lo <= hi) and (self.hi is None or self.hi >= lo)

    def describe(self) -> str:
        if self.always:
            return self.text
        if self.months:
            names = ", ".join(calendar.month_name[m] for m in sorted(self.months))
            return f"{self.text} ({names} of any year)"
        lo, hi = self.lo.isoformat() if self.lo else "", self.hi.isoformat() if self.hi else ""
        return f"{self.text} ({lo} to {hi})" if lo != hi else f"{self.text} ({lo})"


_MON = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|" \
       r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"  # fmt: skip
_MONTH_NUM = {m[:3].lower(): i for i, m in enumerate(calendar.month_name) if m}
_ORDINAL = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
_ZH_NUM = {"一": 1, "二": 2, "三": 3, "四": 4}
_FY = r"(?:(FY\s*'?)(\d{4}|\d{2})|'(\d{2})|(\d{4}))"  # FY2024 / FY24 / '24 / 2024 after a quarter or half
_QUARTER_WORD = (
    rf"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:fiscal\s+)?quarter\b(?:,?\s+(?:of\s+)?(?:the\s+)?{_FY}\b)?"
)

# (kind, pattern): every match is a candidate atom; overlapping candidates keep the earliest, then the longest.
_ATOMS: list[tuple[str, re.Pattern]] = [
    ("iso_day", re.compile(r"(?<![\d/-])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d-])")),
    ("iso_month", re.compile(r"(?<![\d/-])(\d{4})-(0[1-9]|1[0-2])(?![\d-])")),
    ("slash_ymd", re.compile(r"(?<![\d/])(\d{4})/(\d{1,2})(?:/(\d{1,2}))?(?![\d/])")),
    ("slash_mdy", re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4})(?![\d/])")),
    ("mon_day", re.compile(rf"\b({_MON})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}})\b)?", re.IGNORECASE)),
    (
        "day_mon",
        re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MON})\b\.?(?:,?\s+(\d{{4}})\b)?", re.IGNORECASE),
    ),
    ("mon", re.compile(rf"\b({_MON})\b\.?(?:,?\s+(?:of\s+)?(\d{{4}})\b)?", re.IGNORECASE)),
    ("quarter", re.compile(rf"\bQ([1-4])\b(?:\s*,?\s*(?:of\s+)?{_FY}\b)?", re.IGNORECASE)),
    ("year_quarter", re.compile(r"(?<![\d.,$])(\d{4})\s*-?\s*Q([1-4])\b", re.IGNORECASE)),
    ("quarter_word", re.compile(_QUARTER_WORD, re.IGNORECASE)),
    (
        "half_word",
        re.compile(rf"\b(first|second|1st|2nd)\s+half\b(?:,?\s+(?:of\s+)?(?:the\s+)?{_FY}\b)?", re.IGNORECASE),
    ),
    ("half", re.compile(r"\bH([12])\b(?:\s*,?\s*(\d{4})\b)?")),
    ("year_half", re.compile(r"(?<![\d.,$])(\d{4})\s*-?\s*H([12])\b")),
    ("fy", re.compile(r"\bFY\s*'?(\d{4}|\d{2})\b", re.IGNORECASE)),
    ("zh_month_range", re.compile(r"(?:(\d{4})\s*年\s*)?(\d{1,2})\s*(?:到|至|-|–|—|~)\s*(\d{1,2})\s*月")),
    ("zh_month", re.compile(r"(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月(?:\s*(\d{1,2})\s*[日号])?")),
    ("zh_quarter", re.compile(r"(?:(\d{4})\s*年\s*)?第?([一二三四1-4])\s*季度")),
    ("zh_half", re.compile(r"(?:(\d{4})\s*年\s*)?(上|下)半年")),
    ("zh_year", re.compile(r"(\d{4})\s*年")),
    ("year_range", re.compile(r"(?<![\w$€£¥￥#.,/])((?:19|20)\d{2})\s*[-–—~]\s*((?:19|20)?\d{2})(?![\w%]|[.,/]\d)")),
    ("year", re.compile(r"(?<![\w$€£¥￥#.,/])((?:19|20)\d{2})(?![\w%]|[.,/]\d)")),
]
_YEARLIKE = re.compile(r"(?<![\d.,])(?:19|20)\d{2}(?![\d])")
_RELATIVE = re.compile(
    r"\b(?:(?:last|past|previous|prior|this|current|next|coming|recent)\s+(?:\d+\s+|few\s+|several\s+|two\s+|three\s+|"
    r"six\s+|twelve\s+)?(?:days?|weeks?|months?|quarters?|years?|half|halves|fiscal\s+years?|periods?)|"
    r"year[- ]to[- ]date|ytd|to\s+date|so\s+far|latest|most\s+recent|recently|currently|today|yesterday)\b|"
    r"最近|近期|今年|去年|明年|本月|上个?月|本季度|上个?季度|本年|近\s*\d+\s*个?月",
    re.IGNORECASE,
)


# Words that may precede / follow a bare year ("in 2019?", "2019 and 2020", "the 2024 budget").
def _wordset(words: str) -> frozenset[str]:
    return frozenset(words.split())


_YEAR_PREV = (
    _wordset(
        "in during for of since from to until till before after between through thru by and or year years fy fiscal "
        "calendar the early late mid vs versus around circa as than within throughout across end start beginning "
        "compare comparing compared q1 q2 q3 q4 h1 h2 quarter half"
    )
    | frozenset(_MONTH_NUM)
    | frozenset(m.lower() for m in calendar.month_name if m)
)
_YEAR_NEXT = _wordset(
    "and or to through thru until till vs versus compared with for in on at by from of than as how what which who "
    "when where why was were is are did do does has had have will would q1 q2 q3 q4 h1 h2 fiscal financial calendar "
    "year annual quarter half budget plan report forecast review roadmap"
)
_TEMPORAL_PREP = _wordset(
    "in during since from until till before after of through to between and early late mid end start beginning for by"
)
_RANGE_CONN = re.compile(r"^\s*(?:-|–|—|~|to|through|thru|until|till|至|到)\s*$", re.IGNORECASE)
_BETWEEN = re.compile(r"\bbetween\s+(?:the\s+)?$", re.IGNORECASE)
_OPEN_END = re.compile(
    r"\b(since|after|from|starting(?:\s+(?:in|from|on))?|beginning(?:\s+(?:in|of|on))?|post)\s+(?:the\s+)?"
    r"(?:(?:start|beginning|end)\s+of\s+)?$",
    re.IGNORECASE,
)
_OPEN_START = re.compile(
    r"\b(before|prior\s+to|until|till|up\s+to|through|pre)\s+(?:the\s+)?(?:(?:start|beginning|end)\s+of\s+)?$",
    re.IGNORECASE,
)
_ZH_OPEN_END = re.compile(r"^\s*(?:以来|之后|以后|起|开始)")
_ZH_OPEN_START = re.compile(r"^\s*(?:之前|以前)")


@dataclass
class _Atom:
    start: int
    end: int
    year: int | None
    m1: int
    m2: int
    d1: int | None = None
    d2: int | None = None
    fiscal: bool = False


def _yy(two_or_four: str) -> int:
    y = int(two_or_four)
    return y if y >= 100 else 2000 + y


def _fy_year(g: tuple) -> tuple[int | None, bool]:
    """(year, fiscal) from the four `_FY` groups (FY prefix, FY year, 'YY, YYYY)."""
    fy_prefix, fy_year, short, full = g
    if fy_year:
        return _yy(fy_year), bool(fy_prefix)
    if short:
        return _yy(short), False
    return (int(full), False) if full else (None, False)


def _real(y: int, m: int, d: int | None = None) -> bool:
    try:
        dt.date(y, m, d or 1)
    except ValueError:
        return False
    return 1900 <= y <= 2100


def _words_before(text: str, pos: int) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", text[max(0, pos - 40) : pos].lower())


def _next_word_ok(text: str, end: int) -> bool:
    m = re.match(r"\s*([A-Za-z]+)", text[end:])
    return not m or m.group(1).lower() in _YEAR_NEXT


def _year_context_ok(text: str, start: int, end: int) -> bool:
    """A bare four-digit number reads as a year: preceded by a temporal word (or nothing) and not followed by a word
    other than a few function words (`2048 tokens`, `2000 GPUs`, `$2000` are not years)."""
    before = text[:start].rstrip()
    if before and before[-1] in "$€£¥￥#":
        return False
    words = _words_before(text, start)
    if before and before[-1].isalnum() and (not words or words[-1] not in _YEAR_PREV):
        return False
    return _next_word_ok(text, end)


def _month_word_ok(text: str, m: re.Match, word: str) -> bool:
    """A month name alone reads as a month after a temporal preposition, or capitalised (not `may` / `march`)."""
    words = _words_before(text, m.start())
    if words and words[-1] in _TEMPORAL_PREP:
        return True
    return word[:1].isupper() and len(word) > 3 and word.lower() not in ("may", "march")


def _atom(kind: str, m: re.Match, text: str) -> _Atom | None:
    g = m.groups()
    s, e = m.start(), m.end()
    if kind == "iso_day":
        y, mo, d = int(g[0]), int(g[1]), int(g[2])
        return _Atom(s, e, y, mo, mo, d, d) if _real(y, mo, d) else None
    if kind == "iso_month":
        return _Atom(s, e, int(g[0]), int(g[1]), int(g[1]))
    if kind == "slash_ymd":
        y, mo, d = int(g[0]), int(g[1]), int(g[2]) if g[2] else None
        return _Atom(s, e, y, mo, mo, d, d) if _real(y, mo, d) else None
    if kind == "slash_mdy":  # M/D/Y or D/M/Y: only the year is certain
        return _Atom(s, e, int(g[2]), 1, 12) if _real(int(g[2]), 1) else None
    if kind in ("mon_day", "day_mon"):
        word, d, y = (g[0], int(g[1]), g[2]) if kind == "mon_day" else (g[1], int(g[0]), g[2])
        mo = _MONTH_NUM[word[:3].lower()]
        if y is None and word.lower() in ("may", "march", "mar") and not word[:1].isupper():
            return None
        if not (1 <= d <= 31):
            return None
        return _Atom(s, e, int(y) if y else None, mo, mo, d, d)
    if kind == "mon":
        word, y = g[0], g[1]
        mo = _MONTH_NUM[word[:3].lower()]
        if y is None and not _month_word_ok(text, m, word):
            return None
        return _Atom(s, e, int(y) if y else None, mo, mo)
    if kind == "quarter":
        q = int(g[0])
        y, fiscal = _fy_year(g[1:5])
        return _Atom(s, e, y, 3 * q - 2, 3 * q, fiscal=fiscal)
    if kind == "year_quarter":
        q = int(g[1])
        return _Atom(s, e, int(g[0]), 3 * q - 2, 3 * q)
    if kind == "quarter_word":
        q = _ORDINAL[g[0].lower()]
        y, fiscal = _fy_year(g[1:5])
        return _Atom(s, e, y, 3 * q - 2, 3 * q, fiscal=fiscal or "fiscal" in m.group(0).lower())
    if kind == "half_word":
        h = _ORDINAL[g[0].lower()]
        y, fiscal = _fy_year(g[1:5])
        return _Atom(s, e, y, 6 * h - 5, 6 * h, fiscal=fiscal)
    if kind == "half":
        h = int(g[0])
        return _Atom(s, e, int(g[1]) if g[1] else None, 6 * h - 5, 6 * h)
    if kind == "year_half":
        h = int(g[1])
        return _Atom(s, e, int(g[0]), 6 * h - 5, 6 * h)
    if kind == "fy":
        return _Atom(s, e, _yy(g[0]), 1, 12, fiscal=True)
    if kind == "zh_month_range":
        a, b = int(g[1]), int(g[2])
        if not (1 <= a <= 12 and 1 <= b <= 12):
            return None
        return _Atom(s, e, int(g[0]) if g[0] else None, a, b) if a <= b else None
    if kind == "zh_month":
        mo, d = int(g[1]), int(g[2]) if g[2] else None
        if not 1 <= mo <= 12 or (d is not None and not 1 <= d <= 31):
            return None
        return _Atom(s, e, int(g[0]) if g[0] else None, mo, mo, d, d)
    if kind == "zh_quarter":
        q = _ZH_NUM.get(g[1]) or int(g[1])
        return _Atom(s, e, int(g[0]) if g[0] else None, 3 * q - 2, 3 * q)
    if kind == "zh_half":
        h = 1 if g[1] == "上" else 2
        return _Atom(s, e, int(g[0]) if g[0] else None, 6 * h - 5, 6 * h)
    if kind == "zh_year":
        return _Atom(s, e, int(g[0]), 1, 12)
    if kind == "year":
        if not _year_context_ok(text, s, e):
            return None
        return _Atom(s, e, int(g[0]), 1, 12)
    return None


def _atoms(text: str) -> list[_Atom]:
    found: list[_Atom] = []
    for kind, pattern in _ATOMS:
        for m in pattern.finditer(text):
            if kind == "year_range":  # `2019-2021`, `2023–24`: two year atoms joined by the range symbol
                y1, y2 = int(m.group(1)), _yy(m.group(2)) if len(m.group(2)) == 2 else int(m.group(2))
                if y1 < y2 and _next_word_ok(text, m.end()):
                    found += [_Atom(m.start(1), m.end(1), y1, 1, 12), _Atom(m.start(2), m.end(2), y2, 1, 12)]
                continue
            a = _atom(kind, m, text)
            if a is not None and (a.year is None or 1900 <= a.year <= 2100):
                found.append(a)
    found.sort(key=lambda a: (a.start, -(a.end - a.start)))
    kept: list[_Atom] = []
    for a in found:
        if kept and a.start < kept[-1].end:
            continue
        kept.append(a)
    return kept


def _bounds(a: _Atom) -> tuple[dt.date, dt.date]:
    assert a.year is not None
    if a.fiscal:  # a fiscal year may start in the previous calendar year: take both
        return dt.date(a.year - 1, 1, 1), dt.date(a.year, 12, 31)
    lo = dt.date(a.year, a.m1, a.d1 or 1)
    hi = dt.date(a.year, a.m2, a.d2 or calendar.monthrange(a.year, a.m2)[1])
    return lo, hi


def _months(m1: int, m2: int) -> frozenset[int]:
    if m1 <= m2:
        return frozenset(range(m1, m2 + 1))
    return frozenset([*range(m1, 13), *range(1, m2 + 1)])


def parse_periods(question: str) -> list[Period] | None:
    """The periods `question` names explicitly; [] when it names none; None when it cannot be parsed with
    confidence (a year-like number that is not clearly a year, e.g. `2048 tokens`), so no rule judges it.

    Handles years, ISO dates and months, `2024/03/15`, month names with or without day and year, quarters (`Q3 2026`,
    `2026 Q3`, `third quarter of 2026`, `第三季度`), halves (`first half of 2025`, `H1 2025`, `上半年`), fiscal years
    (widened to two calendar years), Chinese `2024年3月` / `6到9月`; ranges (`June–September 2026`, `from 2019 to 2021`,
    `between 2024-06-01 and 2024-07-15`), open ends (`since July 2026`, `before 2020`, `after Q2 2024`, `2024年以来`).
    A yearless month, quarter or half takes the question's only explicit year, else stands for those months of any
    year; relative phrases (`last quarter`, `latest`, `so far`) and open-ended yearless ones (`since July`) resolve
    against the data and are never out of range.
    """
    text = question or ""
    atoms = _atoms(text)
    for m in _YEARLIKE.finditer(text):
        if not any(a.start <= m.start() and m.end() <= a.end for a in atoms):
            return None
    years = {a.year for a in atoms if a.year is not None and not a.fiscal}
    only_year = next(iter(years)) if len(years) == 1 else None
    periods: list[Period] = [Period(m.group(0), always=True) for m in _RELATIVE.finditer(text)]
    i = 0
    while i < len(atoms):
        a = atoms[i]
        b = atoms[i + 1] if i + 1 < len(atoms) else None
        gap = text[a.end : b.start] if b else ""
        if b and (_RANGE_CONN.match(gap) or (re.fullmatch(r"\s*and\s*", gap) and _BETWEEN.search(text[: a.start]))):
            periods.append(_range(text[a.start : b.end], a, b, only_year))
            i += 2
            continue
        periods.append(_single(text, a, only_year))
        i += 1
    return periods


def _range(span: str, a: _Atom, b: _Atom, only_year: int | None) -> Period:
    if a.year is None and b.year is None and only_year is not None:
        b.year = only_year
    if a.year is None and b.year is not None:
        a.year = b.year if a.m1 <= b.m1 else b.year - 1
    elif b.year is None and a.year is not None:
        b.year = a.year if b.m1 >= a.m1 else a.year + 1
    if a.year is None or b.year is None:
        return Period(span, months=_months(a.m1, b.m2))
    lo, hi = min(_bounds(a)[0], _bounds(b)[0]), max(_bounds(a)[1], _bounds(b)[1])
    return Period(span, lo, hi)


def _single(text: str, a: _Atom, only_year: int | None) -> Period:
    span = text[a.start : a.end]
    before, after = text[max(0, a.start - 40) : a.start], text[a.end : a.end + 6]
    open_end, open_start = _OPEN_END.search(before), _OPEN_START.search(before)
    if _ZH_OPEN_END.match(after):
        open_end = open_end or True
    if _ZH_OPEN_START.match(after):
        open_start = open_start or True
    if a.year is None and only_year is not None and not a.fiscal:
        a.year = only_year
    if a.year is None:
        if open_end or open_start:
            return Period(span, always=True)
        return Period(span, months=_months(a.m1, a.m2))
    lo, hi = _bounds(a)
    if open_end:
        after_word = open_end is not True and open_end.group(1).lower() == "after"
        return Period(span, hi + dt.timedelta(days=1) if after_word else lo, None)
    if open_start:
        before_word = open_start is not True and open_start.group(1).lower() in ("before", "prior to", "pre")
        return Period(span, None, lo - dt.timedelta(days=1) if before_word else hi)
    return Period(span, lo, hi)


# --- evidence, sources and coverage -------------------------------------------------------------------------------
def _date(v: Any) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(v)[:10])
    except (TypeError, ValueError):
        return None


def _span_of(columns: list[dict]) -> tuple[dt.date, dt.date] | None:
    """The span of every date column (widest: the conservative choice for the out-of-range rule)."""
    lows = [d for c in columns if c.get("is_date") and (d := _date(c.get("min")))]
    highs = [d for c in columns if c.get("is_date") and (d := _date(c.get("max")))]
    return (min(lows), max(highs)) if lows and highs else None


def _incidental(table: dict) -> bool:
    return bool((table.get("date_coverage") or {}).get("incidental"))


class _Sources:
    """Evidence id -> (source, table) units and their date coverage, from the store and the card profiles."""

    def __init__(self, store: Store):
        self.store = store
        self._tables = {t.table_name: t.source_id for t in store.list_tables()}
        self._profiles: dict[str, dict] = {}

    def profile(self, source_id: str) -> dict:
        if source_id not in self._profiles:
            card = self.store.get_card(source_id)
            self._profiles[source_id] = card.profile if card is not None else {}
        return self._profiles[source_id]

    def _sql_tables(self, payload: dict) -> list[str]:
        named = list((payload.get("lineage_counts") or {}) or (payload.get("lineage") or {}))
        if named:
            return [t for t in named if t in self._tables]
        sql = str(payload.get("sql") or "")
        return [t for t in self._tables if re.search(rf"(?<![\w]){re.escape(t)}(?![\w])", sql, re.IGNORECASE)]

    def units(self, evidence_id: str) -> list[tuple[str, str | None]]:
        """(source_id, table or None) behind one evidence id ([] for calc and unknown ids)."""
        try:
            ref = parse_evidence_id(evidence_id)
        except ValueError:
            return []
        if ref.kind == "row":
            table = ref.parts[0]
            return [(self._tables[table], table)] if table in self._tables else []
        if ref.kind in ("chunk", "page", "sec", "img"):
            return [(ref.parts[0], None)]
        if ref.kind == "sql":
            try:
                payload = self.store.resolve(evidence_id).data
            except (KeyError, ValueError):
                return []
            return [(self._tables[t], t) for t in self._sql_tables(payload)]
        return []

    def coverage(self, unit: tuple[str, str | None]) -> tuple[dt.date, dt.date] | None:
        """The unit's date span; None for a table whose dates the card marks incidental (freeze-9 F1: a signing
        date or a lawsuit list in a report is not the period the report covers)."""
        source_id, table = unit
        tables = self.profile(source_id).get("tables") or {}
        if table is not None:
            t = tables.get(table) or {}
            return None if _incidental(t) else _span_of(t.get("columns") or [])
        spans = [s for t in tables.values() if not _incidental(t) and (s := _span_of(t.get("columns") or []))]
        if spans:
            return min(s[0] for s in spans), max(s[1] for s in spans)
        cov = self.profile(source_id).get("date_coverage") or {}
        lo, hi = _date(cov.get("min")), _date(cov.get("max"))
        return (lo, hi) if lo and hi else None

    def uncertain(self, unit: tuple[str, str | None]) -> bool:
        """The unit's coverage comes from a table of a prose document (freeze-9 F1): a hint, never a reason to
        abstain on its own."""
        source_id, table = unit
        p = self.profile(source_id)
        if table is not None:
            return bool(((p.get("tables") or {}).get(table) or {}).get("date_coverage", {}).get("uncertain"))
        return bool((p.get("date_coverage") or {}).get("uncertain"))

    def all_with_coverage(self) -> dict[tuple[str, str | None], tuple[dt.date, dt.date]]:
        """Every unit of the store with date coverage: each dated table, or a source with only source-level coverage."""
        out: dict[tuple[str, str | None], tuple[dt.date, dt.date]] = {}
        for s in self.store.list_sources(archived=False):  # earlier versions of files are not the data's range
            tables = self.profile(s.source_id).get("tables") or {}
            dated = {(s.source_id, t): c for t in tables if (c := self.coverage((s.source_id, t)))}
            if not dated and (c := self.coverage((s.source_id, None))):
                dated = {(s.source_id, None): c}
            out.update(dated)
        return out

    def name(self, unit: tuple[str, str | None]) -> str:
        """A unit as users know it: the file (and the table when the file has several)."""
        source_id, table = unit
        try:
            rel = self.store.get_source(source_id).relpath
        except KeyError:
            rel = source_id
        tables = self.profile(source_id).get("tables") or {}
        return f"{rel} (table {table})" if table is not None and len(tables) > 1 else rel


def _resolves(store: Store, evidence_id: str) -> bool:
    try:
        store.resolve(evidence_id)
    except (KeyError, ValueError):
        return False
    return True


def _sql_emptiness(store: Store, evidence_id: str) -> str | None:
    """`empty` (no rows, or only NULL cells), `zero_rows` (an aggregate over zero matching rows) or None."""
    try:
        data = store.resolve(evidence_id).data
    except (KeyError, ValueError):
        return None
    rows = data.get("rows") or []
    if not data.get("row_count") or all(v is None for r in rows for v in r):
        return "empty"
    counts = data.get("lineage_counts") or {}
    if counts and not any(counts.values()):
        return "zero_rows"
    return None


# --- rules --------------------------------------------------------------------------------------------------------
def _fmt_cov(cov: tuple[dt.date, dt.date]) -> str:
    return f"{cov[0].isoformat()} to {cov[1].isoformat()}"


_BRACKET_RE = re.compile(r"[\[【]([^\[\]【】\n]*)[\]】]")
_SUBTASK_WORD_RE = re.compile(r"\bsub[-\s]?tasks?\s+(\d{1,2})\b", re.IGNORECASE)
_LABEL_RE = re.compile(r"^(?:n|subtask)\d{1,2}$", re.IGNORECASE)
_SPLIT_RE = re.compile(r"[,;，；\s]+")


def strip_subtask_labels(text: str) -> tuple[str, list[str]]:
    """(`text` without planner sub-task labels inside citation brackets, the labels removed). `[n1]` and
    `[Sub-task 2]` go; `[n1, sql:abc]` becomes `[sql:abc]`; brackets without a label are left as they are."""
    labels: list[str] = []

    def fix(m: re.Match) -> str:
        inner = _SUBTASK_WORD_RE.sub(lambda w: f"subtask{w.group(1)}", m.group(1))
        tokens = [t for t in _SPLIT_RE.split(inner) if t]
        found = [t for t in tokens if _LABEL_RE.match(t)]
        if not found:
            return m.group(0)
        labels.extend(found)
        rest = [t for t in tokens if not _LABEL_RE.match(t)]
        return "[" + ", ".join(rest) + "]" if rest else ""

    return _BRACKET_RE.sub(fix, text or ""), labels


def _rule_no_evidence(ctx: ToolContext, cited: list[str], labels: list[str] | None = None) -> RuleHit | None:
    if cited:
        return None
    with ctx.lock:
        gathered = len(ctx.evidence)
    detail = (
        "the draft cites no evidence id from the tool results"
        if gathered
        else "no tool returned evidence for this question"
    )
    gap = "evidence for every fact the answer states (the draft cites no evidence id from the tool results)"
    if labels:
        shown = ", ".join(dict.fromkeys(labels[:6]))
        detail += f"; it cites sub-task labels instead ({shown})"
        gap = (f"the evidence ids behind the sub-task labels the draft cites ({shown}): cite the evidence ids shown in "
               "the findings, never sub-task labels")  # fmt: skip
    return RuleHit("no_evidence", True, "not_in_data", detail, gap,
                   {"gathered": gathered, "labels": list(labels or [])}, NOT_FOUND)  # fmt: skip


_ABSENCE = re.compile(
    r"\b(?:no|none|nothing|nobody|zero|never|neither|not\s+any|without|did\s+not|didn['’]t|does\s+not|doesn['’]t|"
    r"do\s+not|don['’]t)\b|(?<![\d.,])0(?![\d.,])|没有|无|零|未",
    re.IGNORECASE,
)


def asserts_absence(text: str) -> bool:
    """The statement says something does not exist or did not happen (`None`, `no project ran`, `zero runs`)."""
    return bool(_ABSENCE.search(strip_citations(text)))


def _rule_empty_sql(ctx: ToolContext, text: str, cited: list[str]) -> RuleHit | None:
    cited_sql = [i for i in cited if i.startswith("sql:")]
    with ctx.lock:
        log_sql = [i for i in ctx.evidence if i.startswith("sql:")]
    target = cited_sql or log_sql
    if not target:
        return None
    states = [_sql_emptiness(ctx.store, i) for i in target]
    if any(s is None for s in states):
        return None
    # an empty result supports an answer that asserts absence ("None of the projects ran in August [sql:...]")
    statements = [c.text for c in split_claims(text) if set(c.evidence_ids) & set(cited_sql)] or [text]
    if any(asserts_absence(st) for st in statements):
        return None
    all_empty = all(s == "empty" for s in states)
    which = "cited SQL result" if cited_sql else "SQL result of this question"
    detail = (f"every {which} is empty (no rows or only NULL values): {', '.join(target[:6])}" if all_empty
              else f"every {which} aggregates zero matching rows: {', '.join(target[:6])}")  # fmt: skip
    gap = (
        "the records the SQL queries looked for (the queries matched no rows: check the table and column names and "
        "the filter values against the source card's distinct values and date coverage)"
    )
    return RuleHit("empty_sql", False, "not_in_data", detail, gap, {"ids": target, "states": states},
                   "the records I queried contain no matching entries")  # fmt: skip


def _unit_key(unit: tuple[str, str | None]) -> str:
    return unit[0] + (f".{unit[1]}" if unit[1] else "")


def _rule_out_of_range(question: str, cited: list[str], sources: _Sources) -> RuleHit | None:
    periods = parse_periods(question)
    if not periods:
        return None

    def overlaps(cov: tuple[dt.date, dt.date]) -> bool:
        return any(p.overlaps(*cov) for p in periods)

    store = sources.all_with_coverage()
    units: list[tuple[str, str | None]] = []
    for i in cited:
        units += [u for u in sources.units(i) if u not in units]
    basis = "cited" if units else "store"
    covs = {u: sources.coverage(u) for u in units} if units else dict(store)
    # freeze-9 F1: coverage from dates in a prose document's table is a hint, never a basis: it is left out of
    # `known` (so it alone never fires the rule) and, when it reaches the period, the rule does not fire at all
    uncertain = {u: c for u, c in covs.items() if c and sources.uncertain(u)}
    known = {u: c for u, c in covs.items() if c and u not in uncertain}
    if not known or any(overlaps(c) for c in (*known.values(), *uncertain.values())):
        return None
    covering = {u: c for u, c in store.items() if u not in known and overlaps(c)}  # uncited units covering the period
    asked = "; ".join(p.describe() for p in periods)
    covered = "; ".join(f"{_unit_key(u)}: {_fmt_cov(c)}" for u, c in known.items())
    data = {"periods": [p.describe() for p in periods], "basis": basis,
            "coverage": {_unit_key(u): _fmt_cov(c) for u, c in known.items()},
            "covering": {_unit_key(u): _fmt_cov(c) for u, c in covering.items()}}  # fmt: skip
    if covering:  # another source has the period: send the agent there, never abstain on this basis
        names = "; ".join(f"{sources.name(u)} [{_unit_key(u)}] covers {_fmt_cov(c)}" for u, c in covering.items())
        detail = f"the question asks about {asked}; the cited sources cover only {covered}, but {names}"
        gap = (
            f"data for {asked} from the source that covers it: {names} (the sources cited so far cover only {covered})"
        )
        return RuleHit("out_of_range", False, "out_of_range", detail, gap, data)
    decisive = len(known) == len(covs)  # an uncertain unit counts as one without coverage
    detail = f"the question asks about {asked}, but the relevant sources cover only {covered}; no source in the " \
             "store covers that period"  # fmt: skip
    if uncertain:  # freeze-9 F1: dates of a document's table are a hint, not the document's period
        detail += (" (" + ", ".join(_unit_key(u) for u in uncertain) + " has only dates in a document's table, "
                   "which may not be the period the document reports on: check its text first)")
    elif not decisive:
        detail += " (other cited sources have no date coverage to compare)"
    gap = f"data for {asked}: the sources used so far cover only {covered}; look for a source covering that period"
    spans = "; ".join(f"{_fmt_cov(c)} ({sources.name(u)})" for u, c in known.items())
    user = f"the question asks about {', '.join(p.text for p in periods)}, but the available data covers only {spans}"
    return RuleHit("out_of_range", decisive, "out_of_range", detail, gap, data, user)


_CITE_GROUP = CITE_GROUP_RE
_LABEL_STOP = _wordset(
    "the and was were is are of for in on at by to with from according per says say said states stated reports "
    "reported lists listed shows shown gives given record records sheet table memo document report source sources "
    "while whereas but however also than vs versus which that this its their there value values figure figures "
    "number amount total data file another other one both"
)


# A contrast or a source attribution before the second value ("..., but the memo gives $5,200") marks a second
# reading of the same quantity even when the words around the two values differ.
_SAME_QUANTITY = re.compile(
    r"\b(?:but|however|whereas|although|though|yet|instead|in contrast|differ\w*|conflict\w*|contradict\w*|"
    r"disagree\w*|inconsisten\w*|discrepan\w*|according to|states?|says|reports?|gives|lists|records|puts|claims|"
    r"mentions)\b|但|然而|不一致|矛盾|另一",
    re.IGNORECASE,
)


def _labels(segment: str) -> frozenset[str]:
    words = re.findall(r"[A-Za-z]{3,}", _CITE_GROUP.sub(" ", segment).lower())
    return frozenset(w for w in words if w not in _LABEL_STOP)


def _same_quantity(seg_a: str, seg_b: str) -> bool:
    """The words before two values name the same quantity: one names nothing, one's words include the other's, or
    the second is introduced by a contrast or an attribution. Different words without such a marker (`the speech
    project spent $4,000 and the vision project $1,000`) are different entities or metrics."""
    la, lb = _labels(seg_a), _labels(seg_b)
    return not la or not lb or la <= lb or lb <= la or bool(_SAME_QUANTITY.search(_CITE_GROUP.sub(" ", seg_b)))


def _rule_conflict(text: str, sources: _Sources, tol: float) -> RuleHit | None:
    pairs: list[dict] = []
    for line in (text or "").splitlines():
        mentions = extract_mentions(line)
        items = []
        prev_end = 0
        for k, m in enumerate(mentions):
            nxt = mentions[k + 1].start if k + 1 < len(mentions) else len(line)
            after = [g.group(0) for g in _CITE_GROUP.finditer(line[m.end : nxt])]
            before = [g.group(0) for g in _CITE_GROUP.finditer(line[prev_end : m.start])]
            ids = cited_ids(" ".join(after or before))
            srcs = {u[0] for i in ids for u in sources.units(i)}
            segment = line[prev_end : m.start]
            items.append((m, ids, srcs, segment))
            prev_end = m.end
        for x in range(len(items)):
            for y in range(x + 1, len(items)):
                (ma, ia, sa, ga), (mb, ib, sb, gb) = items[x], items[y]
                if not (sa and sb) or sa & sb or (ma.kind, ma.unit) != (mb.kind, mb.unit):
                    continue
                big = max(abs(ma.value), abs(mb.value))
                if big == 0 or abs(ma.value - mb.value) / big <= tol:
                    continue
                pa, pb = period_scope(ga), period_scope(gb)
                if any(pa) and any(pb) and pa != pb:
                    continue  # different periods
                if not _same_quantity(ga, gb):
                    continue  # different metrics or entities
                pairs.append({"a": ma.raw, "a_ids": ia, "b": mb.raw, "b_ids": ib})
    if not pairs:
        return None
    shown = "; ".join(f"{p['a']} [{', '.join(p['a_ids'])}] vs {p['b']} [{', '.join(p['b_ids'])}]" for p in pairs[:4])
    detail = f"possible conflict: values cited to different sources differ: {shown}"
    gap = f"which value is right where sources disagree ({shown}): look for a newer version, a correction or a " \
          "definition that explains the difference"  # fmt: skip
    return RuleHit(
        "conflict", False, "conflict", detail, gap, {"pairs": pairs}, f"the sources give different values: {shown}"
    )


_STATED_CONFLICT = re.compile(
    r"\bsources?\s+(?:conflict|disagree|differ|contradict)\w*|\breported\s+differently\b|\bdiscrepanc(?:y|ies)\b|"
    r"\b(?:conflicting|inconsistent|contradictory|differing)\s+(?:values?|figures?|numbers?|dates?|information|sources?|"
    r"data|reports?)\b|\bdo(?:es)?\s+not\s+agree\b|来源不一致|相互矛盾",
    re.IGNORECASE,
)
_NOT_FOUND = re.compile(
    r"\b(?:does|do|did)\s+not\s+(?:exist|appear)\b|\b(?:doesn['’]t|don['’]t|didn['’]t)\s+(?:exist|appear)\b|"
    r"\bno\s+[\w-]+(?:\s+[\w-]+)?\s+(?:named|called|titled)\b|\bnot\s+(?:found|listed|present|mentioned)\s+(?:in|among)\b|"
    r"\bthere\s+is\s+no\s+[\w\s-]{0,40}?(?:named|called)\b|不存在|没有名为",
    re.IGNORECASE,
)
# The kinds of named entity the rule is about; a name must sit next to one (a metric or a term never fires the rule).
_ENTITY_KIND = (r"(?i:projects?|teams?|persons?|people|employees?|staff|members?|companies|company|customers?|clients?|"
                r"vendors?|suppliers?|products?|code\s?names?|initiatives?|departments?|programs?|programmes?)")  # fmt: skip
_NAME = r"(?:[\"“‘'「]([^\"”’'」\n]{2,60})[\"”’'」]|([A-Z0-9][\w-]*(?:\s+[A-Z0-9][\w-]*){0,5}))"  # quoted or Capitalised
_NAME_RES = (  # each searched on its own, so one cannot consume another's match
    re.compile(r"\b" + _ENTITY_KIND + r"\s+(?:(?i:named|called|titled)\s+)?" + _NAME),  # the project "X", no team called X
    re.compile(_NAME + r"\s+" + _ENTITY_KIND + r"\b"),  # the X project
    re.compile(r"(?:项目|团队|公司|产品|客户|名为)\s*[“\"「]([^”\"」\n]{1,60})[”\"」]"),
)
_DETERMINER = re.compile(r"^(?:(?:The|A|An|This|That|These|Those|Its|Their|Our)\b\s*)+")
_REINTERPRET = re.compile(
    r"\bassum(?:e|ing)\b[^.\n]{0,80}\b(?:intended|meant|refers?|means?|same)\b|\bif\s+(?:the\s+question|you)\s+"
    r"(?:refers?|means?|meant|intends?)\b|\bclosest\s+(?:match|equivalent)\b|假设.{0,20}(?:指|即)",
    re.IGNORECASE,
)
_NEGATED = re.compile(r"\b(?:no|not|never|without|nor)\b(?:\s+\w+){0,3}\s*$|没有$|无$", re.IGNORECASE)


def _sentences_of(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?。！？])\s+|\n+", strip_citations(text)) if x.strip()]


def _states_conflict(sentence: str) -> bool:
    """The sentence says sources disagree, not that they do not ("the reports show no discrepancy")."""
    return any(not _NEGATED.search(sentence[: m.start()]) for m in _STATED_CONFLICT.finditer(sentence))


def _rule_conflict_stated(text: str) -> RuleHit | None:
    """The draft says the sources disagree but still answers (an abstaining draft is never reflected on)."""
    said = [x for x in _sentences_of(text) if _states_conflict(x)]
    if not said:
        return None
    detail = f'possible conflict: the draft itself says the sources disagree ("{said[0][:200]}") but gives an answer'
    gap = ("whether any source states which of the disagreeing values governs (a correction, a newer version that "
           "replaces the older, an effective date); if none does, the answer is \"Cannot determine: sources conflict\"")  # fmt: skip
    return RuleHit("conflict_stated", False, "conflict", detail, gap, {"sentence": said[0][:300]},
                   "the sources give different values for what the question asks and none says which one governs")  # fmt: skip


def missing_entity_name(sentence: str) -> str | None:
    """The name of the entity a not-found sentence is about ("The project "X" does not exist", "no team called X"),
    or None when the sentence names no entity of a kind in `_ENTITY_KIND` (a metric or a term is not one)."""
    if not _NOT_FOUND.search(sentence):
        return None
    quoted, plain = [], []
    for rx in _NAME_RES:
        for m in rx.finditer(sentence):
            groups = m.groups()
            if len(groups) == 1:  # the CJK pattern: a quoted name
                quoted.append(groups[0].strip())
            else:
                quoted += [groups[0].strip()] if groups[0] else []
                plain += [_DETERMINER.sub("", groups[1]).strip()] if groups[1] else []
    names = [x for x in [*quoted, *plain] if x and not re.fullmatch(_ENTITY_KIND, x)]
    return names[0] if names else None


def _rule_substitution(text: str, ctx: ToolContext, cited: list[str]) -> RuleHit | None:
    """The draft says a named entity was not found and answers on a reinterpretation of it; decisive when none of the
    name's distinctive words is in the cited evidence."""
    sentences = _sentences_of(text)
    named = [(x, n) for x in sentences if (n := missing_entity_name(x))]
    hedges = [x for x in sentences if _REINTERPRET.search(x)]
    if not (named and hedges):
        return None
    missing, name = named[0]
    evidence = "\n".join(render_evidence(ctx.store, i, ctx.config.reflect.max_evidence_chars) for i in cited)
    decisive = entity_mismatch(name, evidence)  # no distinctive word of the name anywhere in the cited evidence
    detail = (f'the draft says "{missing[:200]}" and then answers on a reinterpretation ("{hedges[0][:200]}"): an '
              "answer for a similar-named entity does not answer the question")  # fmt: skip
    gap = ("whether the entity the question names exists in the sources under exactly that name (search for it and "
           "check the source cards); if it does not, the answer is \"Cannot determine: not in the data\", without "
           "answering for another entity")  # fmt: skip
    return RuleHit("substitution", decisive, "not_in_data", detail, gap, {"missing": missing[:300], "name": name,
                   "reinterpretation": hedges[0][:300]}, missing[:300])  # fmt: skip


def rule_hits(question: str, text: str, ctx: ToolContext) -> list[RuleHit]:
    """Every deterministic rule that fires for this draft (see the module docstring)."""
    sources = _Sources(ctx.store)
    text, labels = strip_subtask_labels(text)
    cited = [i for i in cited_ids(text) if _resolves(ctx.store, i)]
    hits = [
        _rule_no_evidence(ctx, cited, labels),
        _rule_empty_sql(ctx, text, cited),
        _rule_out_of_range(question, cited, sources),
        _rule_conflict(text, sources, ctx.config.reflect.conflict_rel_tol),
        _rule_conflict_stated(text),
        _rule_substitution(text, ctx, cited),
    ]
    return [h for h in hits if h is not None]


# --- the structured check -----------------------------------------------------------------------------------------
SQL_DISPLAY_NOTE = ("Query results show their row_count first; it is authoritative. Rows elided for display "
                    "(\"rows elided for display only\") are not missing evidence: a figure computed by that query "
                    "covers all row_count rows.")  # fmt: skip


def sql_evidence_text(store: Store, evidence_id: str, limit: int) -> str | None:
    """A cited `sql:` result for the reflect prompt (freeze-8 R2), or None for any other id: its query, then a header
    with the authoritative row_count and the lineage, then the columns and as many rows as fit in `limit` characters;
    rows beyond it (or beyond the rows the evidence keeps) are named as elided for display only. The header is never
    cut. Freeze-7 cut the stored text (row_count last) at 1,500 characters and the reflection read the cut as missing
    rows (core_easy-01, -25: right drafts turned into abstentions)."""
    if not evidence_id.startswith("sql:"):
        return None
    try:
        ev = store.resolve(evidence_id)
    except (KeyError, ValueError):
        return None
    p = ev.data
    cols, rows = p.get("columns", []) or [], p.get("rows", []) or []
    total = int(p.get("row_count", len(rows)) or 0)
    head = [f"SQL: {p.get('sql', '')}", f"row_count: {total} (authoritative: every figure computed by this query "
                                         f"covers all {total} rows)"]  # fmt: skip
    counts = p.get("lineage_counts") or {}
    if counts:
        head.append("lineage: " + ", ".join(f"{t}={n} rows" for t, n in counts.items()))
    if p.get("lineage_note"):
        head.append(f"lineage note: {p['lineage_note']}")
    head.append(" | ".join(map(str, cols)))
    text = "\n".join(head)
    shown = 0
    for row in rows:
        line = " | ".join("" if v is None else str(v) for v in row)
        if len(text) + 1 + len(line) > limit:
            break
        text += "\n" + line
        shown += 1
    if shown < total:
        text += (f"\n(rows {shown + 1}-{total} elided for display only: the result has {total} rows, the row_count "
                 "above is authoritative, and this cut is not missing evidence)")  # fmt: skip
    return text


def evidence_block(store: Store, ids: list[str], per_id: int, total: int, *, sql_chars: int | None = None) -> str:
    """The cited evidence texts, each cut at `per_id` characters, all of them at about `total` characters. With
    `sql_chars` (`reflect.full_sql_evidence`), a `sql:` result is shown by `sql_evidence_text` at up to `sql_chars`
    characters instead (its header always whole)."""
    parts, used = [], 0
    for n, i in enumerate(ids):
        if used >= total:
            parts.append(f"({len(ids) - n} more cited ids not shown: {', '.join(ids[n : n + 10])})")
            break
        body = sql_evidence_text(store, i, min(sql_chars, total - used)) if sql_chars else None
        if body is None:
            body = render_evidence(store, i, min(per_id, total - used))
        used += len(body)
        parts.append(f"[{i}]\n{body}")
    return "\n\n".join(parts) if parts else "(none)"


def _prompt(question: str, text: str, ctx: ToolContext, hits: list[RuleHit], expected: list[str] | None) -> str:
    s = ctx.config.reflect
    cited = cited_ids(strip_subtask_labels(text)[0])
    exp = ""
    if expected:
        exp = "\nEvidence the plan expects:\n" + "\n".join(f"- {e}" for e in expected if str(e).strip()) + "\n"
    notes = ""
    if hits:
        notes = "\nAutomatic checks (candidates to confirm against the evidence):\n" + "\n".join(
            f"- {h.detail}" for h in hits
        )
    sql_chars = s.sql_evidence_chars if s.full_sql_evidence else None
    evidence = evidence_block(ctx.store, cited, s.evidence_chars, s.max_evidence_chars, sql_chars=sql_chars)
    if sql_chars and any(i.startswith("sql:") for i in cited):
        evidence = f"{evidence}\n\n({SQL_DISPLAY_NOTE})"
    return REFLECT_USER.format(
        question=question.strip(),
        expected=exp,
        draft=text.strip(),
        evidence=evidence,
        notes=notes,
    ).rstrip()


def _llm_check(question: str, text: str, ctx: ToolContext, hits: list[RuleHit],
               expected: list[str] | None) -> Sufficiency:  # fmt: skip
    s = ctx.config.reflect
    messages = [{"role": "system", "content": REFLECT_SYSTEM},
                {"role": "user", "content": _prompt(question, text, ctx, hits, expected)}]  # fmt: skip
    try:
        res = ctx.llm.chat(
            ROLE,
            messages,
            response_format=REFLECT_FORMAT,
            temperature=0,
            max_tokens=s.max_tokens,
            component="reflect",
            extra_body=thinking_kwargs(s.thinking),
        )
    except LLMError as e:
        return Sufficiency(True, [], "none", hits, decided_by="error",
                           note=f"reflect call failed ({type(e).__name__}): draft kept")  # fmt: skip
    data, problem = parse_arguments(clean_text(res.content))
    if not isinstance(data, dict) or not isinstance(data.get("sufficient"), bool):
        return Sufficiency(True, [], "none", hits, decided_by="error", verdict=data,
                           note=f"unusable reflect reply ({problem or 'no boolean sufficient'}): draft kept")  # fmt: skip
    raw_missing = data.get("missing") if isinstance(data.get("missing"), list) else []
    missing = [str(x).strip()[:GAP_CHARS] for x in raw_missing if str(x).strip()]
    code = str(data.get("reason_code") or "none").strip().lower()
    code = code if code in REASON_CODES else "none"
    sufficient = data["sufficient"]
    return Sufficiency(
        sufficient=sufficient,
        missing=[] if sufficient else missing,
        reason_code="none" if sufficient else code,
        rule_hits=hits,
        conflict=data.get("conflict") is True,
        time_scope_ok=data.get("time_scope_ok") is not False,
        decided_by="llm",
        verdict=data,
    )


def _from_rules(hits: list[RuleHit]) -> Sufficiency:
    decisive = [h for h in hits if h.decisive]
    codes = {h.reason_code for h in decisive}
    code = next(c for c in ("out_of_range", "conflict", "not_in_data") if c in codes)
    return Sufficiency(False, [h.gap for h in decisive], code, hits, conflict=False,
                       time_scope_ok="out_of_range" not in codes, decided_by="rules")  # fmt: skip


def reflect(
    question: str,
    draft: LoopResult,
    ctx: ToolContext,
    expected_evidence: list[str] | None = None,
    *,
    round_no: int = 0,
) -> Sufficiency:
    """Judge whether the evidence the draft cites suffices to answer `question`: rules first, then one structured
    check (role `reflect`). `expected_evidence` is the evidence a planner expects (its nodes' `needs_evidence`).
    Records one `reflect` trace span."""
    text = draft.text or ""
    span_input = {"question": question, "round": round_no, "draft": text, "expected_evidence": expected_evidence}
    with ctx.tracer.span("reflect", "step", name=f"reflect:{round_no}", input=span_input) as span:
        hits = rule_hits(question, text, ctx)
        if any(h.decisive for h in hits):
            out = _from_rules(hits)
        else:
            out = _llm_check(question, text, ctx, hits, expected_evidence)
        span.set_output(out.trace())
    return out


# --- the pipeline stage -------------------------------------------------------------------------------------------
def gather_message(s: Sufficiency) -> str:
    """The user message that sends the loop back for the gaps of `s`."""
    gaps = list(s.missing) or [h.gap for h in s.rule_hits]
    gaps = gaps or ["the facts the question asks for that the cited evidence does not support"]
    seen: list[str] = []
    for g in gaps:
        g = g.strip()[:GAP_CHARS]
        if g and g not in seen:
            seen.append(g)
    return GATHER_MSG.format(gaps="\n".join(f"- {g}" for g in seen[:MAX_GAPS]))


def abstention_text(s: Sufficiency) -> str:
    """`Cannot determine: <reason phrase> — <why>` for an insufficient verdict with a reason code. <why> is plain
    language for the user: a decisive rule's `user` text, the conflicting values, or the model's `missing` items;
    never the rules' trace details (which name drafts, evidence ids and tables)."""
    code = s.reason_code if s.reason_code in REASON_PHRASES else "not_in_data"
    hits = [h for h in s.rule_hits if h.reason_code == code and h.user]
    decisive = [h for h in hits if h.decisive]
    if decisive:
        why = decisive[0].user
    elif code == "conflict" and hits:
        why = hits[0].user + (("; " + "; ".join(s.missing)) if s.missing else "")
    elif s.missing:
        lead = {"not_in_data": "the sources do not contain", "out_of_range": "the data's time range does not include",
                "conflict": "the sources disagree on"}[code]  # fmt: skip
        why = f"{lead}: " + "; ".join(s.missing)
    elif hits:
        why = hits[0].user
    else:
        why = {"not_in_data": NOT_FOUND,
               "out_of_range": "the period asked about lies outside the data's time range",
               "conflict": "the sources give different values and none says which is right"}[code]  # fmt: skip
    why = " ".join(why.split()).rstrip(".")
    return f"Cannot determine: {REASON_PHRASES[code]} — {why}."


def _event(agent: str, turn: int, round_no: int, s: Sufficiency) -> dict:
    return {"agent": agent, "turn": turn, "event": "reflect", "round": round_no, "sufficient": s.sufficient,
            "reason_code": s.reason_code, "missing": s.missing, "rules": [h.rule for h in s.rule_hits],
            "decided_by": s.decided_by}  # fmt: skip


def _merge(done: LoopResult, more: LoopResult, steps: list[dict], agent: str, round_no: int) -> LoopResult:
    """`done` continued by `more` (the same conversation): steps renumbered after `done`'s turns."""
    for st in more.steps:
        if st.get("agent") == agent and isinstance(st.get("turn"), int):
            st = {**st, "turn": st["turn"] + done.turns, "round": round_no}
        steps.append(st)
    ids = list(done.evidence_ids) + [i for i in more.evidence_ids if i not in done.evidence_ids]
    usage = dict(done.usage)
    add_usage(usage, more.usage)
    return LoopResult(more.text, steps, ids, usage, done.turns + more.turns, done.tool_calls + more.tool_calls,
                      more.forced, more.messages)  # fmt: skip


def check_role(ctx: ToolContext) -> None:
    try:
        ctx.config.endpoint_for(ROLE)
    except KeyError as e:
        raise ConfigError(f"reflection needs role '{ROLE}': {e.args[0]}") from None


def run_reflection(
    question: str,
    draft: LoopResult,
    ctx: ToolContext,
    tools: list[ToolSpec],
    *,
    max_steps: int,
    expected_evidence: list[str] | None = None,
    agent: str = "main",
) -> Reflection:
    """Reflect on `draft` (the result of the loop run with `tools` and step budget `max_steps`); send the loop back
    for the gaps while rounds and steps are left; then keep the draft, keep it as a partial answer, or abstain."""
    check_role(ctx)
    settings = ctx.config.reflect
    max_rounds = int(ctx.config.limits["reflection_rounds"])
    current = LoopResult(draft.text, list(draft.steps), list(draft.evidence_ids), dict(draft.usage), draft.turns,
                         draft.tool_calls, draft.forced, draft.messages)  # fmt: skip
    if parse_abstention(current.text)[0] and not settings.recheck_abstentions:
        with ctx.tracer.span("reflect", "step", name="reflect:0", input={"question": question, "round": 0,
                             "draft": current.text}) as span:  # fmt: skip
            span.set_output({"skipped": "the draft abstains"})
        current.steps.append({"agent": agent, "turn": current.turns, "event": "reflection", "outcome": "agent_abstained",
                              "rounds": 0})  # fmt: skip
        return Reflection(current, current.text, "agent_abstained")
    rounds = 0
    while True:
        verdict = reflect(question, current, ctx, expected_evidence, round_no=rounds)
        current.steps.append(_event(agent, current.turns, rounds, verdict))
        left = max_steps - current.turns
        if verdict.sufficient or rounds >= max_rounds or left <= 0:
            break
        rounds += 1
        messages = [*current.messages, {"role": "assistant", "content": current.text},
                    {"role": "user", "content": gather_message(verdict)}]  # fmt: skip
        more = run_loop(messages, tools, ctx, left, agent=agent, prior_tool_calls=current.tool_calls)
        if not more.text.strip():  # nothing new: keep the previous draft and decide on it
            more.text = current.text
            current = _merge(current, more, current.steps, agent, rounds)
            break
        current = _merge(current, more, current.steps, agent, rounds)
        if parse_abstention(current.text)[0] and not settings.recheck_abstentions:
            current.steps.append({"agent": agent, "turn": current.turns, "event": "reflection",
                                  "outcome": "agent_abstained", "rounds": rounds})  # fmt: skip
            return Reflection(current, current.text, "agent_abstained", rounds, verdict)
    if verdict.sufficient:
        outcome = "kept" if verdict.decided_by == "error" else "sufficient"
    elif verdict.reason_code == "none":
        outcome = "partial"
    else:
        outcome = "abstained"
    final = {"agent": agent, "turn": current.turns, "event": "reflection", "outcome": outcome, "rounds": rounds}
    if outcome == "abstained":
        final["reason"] = verdict.reason_code
    current.steps.append(final)
    if outcome == "abstained":
        return Reflection(current, abstention_text(verdict), outcome, rounds, verdict, True, verdict.reason_code)
    return Reflection(current, current.text, outcome, rounds, verdict)


__all__ = [
    "GATHER_MSG",
    "REFLECT_FORMAT",
    "REFLECT_SYSTEM",
    "Period",
    "Reflection",
    "RuleHit",
    "Sufficiency",
    "abstention_text",
    "gather_message",
    "parse_periods",
    "reflect",
    "rule_hits",
    "run_reflection",
    "strip_subtask_labels",
]
