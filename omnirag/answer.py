"""Answer types (`Claim`, `QAResult`) and parsing of answer text: inline citations, claims and abstention."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from omnirag.store.evidence import parse_evidence_id

ABSTAIN_REASONS = ("not_in_data", "conflict", "out_of_range", "unverifiable")  # unverifiable: set by verification
CLAIM_STATUSES = ("unchecked", "verified", "revised", "removed", "failed_kept")  # failed_kept: a lead that failed,
# kept with an inline "(could not be verified)" flag (verification never deletes the lead sentence)

# The citation patterns, defined once (the agent loop, planner, reflection, verification and the scorer use these).
ID_PREFIXES = ("row", "chunk", "page", "sec", "img", "sql", "calc")
_PREFIXES = ID_PREFIXES
# One bracket group (ASCII or full-width brackets) whose content starts with an evidence-id prefix.
CITE_GROUP = r"[\[【]\s*(?:" + "|".join(ID_PREFIXES) + r"):[^\[\]【】\n]*[\]】]"
CITE_GROUP_RE = re.compile(CITE_GROUP)
_GROUP, _GROUP_RE = CITE_GROUP, CITE_GROUP_RE
# An id-like token anywhere in text: a lowercase prefix, ':' and a body that does not end in ':' ("row:t:3" in
# "see row:t:3:" is "row:t:3"); "page: 3" (a space after the colon) is not one.
ID_TOKEN_RE = re.compile(r"\b(?:" + "|".join(ID_PREFIXES) + r"):[A-Za-z0-9_:]*[A-Za-z0-9_]")
_TOKEN_SPLIT = re.compile(r"[,;，；\s]+")
# A sentence ends at . ! ? followed by whitespace or the end (so 1.5 and v2.0 do not split) or at a CJK stop;
# citations right after the stop stay with that sentence.
_SENT_END = re.compile(r"(?:[.!?](?:\s*" + _GROUP + r")*(?=\s|$)|[。！？](?:\s*" + _GROUP + r")*)")
# A stop after these is not a sentence end ("e.g. the A100", "vs. last year", "U.S. sales").
_ABBREV = re.compile(
    r"(?:\b(?:e\.g|i\.e|vs|cf|approx|incl|esp|mr|mrs|ms|dr|fig|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)"
    r"|\b[A-Za-z](?:\.[A-Za-z])+)$",
    re.IGNORECASE,
)
_BULLET = re.compile(r"^(?:[-*+•]|\d{1,3}[.)])\s+")
_TABLE_SEP = re.compile(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?$")
_SETEXT = re.compile(r"^(?:-{3,}|={3,})$")
_BOLD_HEADING = re.compile(r"^(?:\*\*|__)[^*_\n]+(?:\*\*|__)\s*[:：]?$")  # **Summary**, **Details:**
_CONTENT = re.compile(r"[^\W_]")

# Abstention: only the answer's lead (its first line with content, after an optional "Answer:" label) counts.
_LABEL = r"(?:(?:final\s+)?answer|response|result|答案|回答|结论)"
_LABEL_ONLY = re.compile(r"^[\W_]*" + _LABEL + r"[\W_]*$", re.IGNORECASE)
_LABEL_PREFIX = re.compile(r"^[\W_]*" + _LABEL + r"\s*[:：][\W_]*", re.IGNORECASE)
_LEAD_ABSTAIN = re.compile(
    r"^[\W_]*(?:i\s+)?(?:cannot|can['’]t|can not)\s+determine\b|^[\W_]*我?(?:无法|不能)确定", re.IGNORECASE
)
_FIRST_SENTENCE_ABSTAIN = re.compile(
    r"\b(?:cannot|can['’]t|can not)\s+be\s+determined\b|无法确定|不能确定|无法判断", re.IGNORECASE
)
# A first sentence saying a named entity does not exist abstains too: "X does not exist (in the sources)", "there is
# no such team (in the data)", "no such project exists". Not: missing facts ("the Q3 figure is not in the data"), empty
# sets ("there were no such incidents in 2024", "no such expenses were filed") and a sentence that goes on after the
# absence clause (";", ", but", ", and" or a value: "a separate budget does not exist; all spend comes from ...").
_IN_SOURCES = r"(?:\s+in\s+the\s+(?:available\s+|indexed\s+)?(?:data|sources|records|files|documents))?"
_ENTITY_ABSENT = re.compile(
    r"\b(?:does|do|did)\s+not\s+exist\b|\b(?:doesn|don|didn)['’]t\s+exist\b"
    r"|\bthere\s+(?:is|are|was|were)\s+no\s+such\s+[^\W\d_]+" + _IN_SOURCES + r"\s*[.!。]?\s*$"
    r"|\bno\s+such\s+[^\W\d_]+\s+exists?\b|不存在",
    re.IGNORECASE,
)
_GOES_ON = re.compile(r"[;；]|,\s*(?:but|and)\b|[\d$€£¥]")
_FIRST_STOP = re.compile(r"[.!?](?=\s|$)|[。！？]")
_CANONICAL_REASONS = (
    ("not_in_data", re.compile(r"not in the data", re.IGNORECASE)),
    ("conflict", re.compile(r"sources conflict", re.IGNORECASE)),
    ("out_of_range", re.compile(r"outside the data['’]s time range", re.IGNORECASE)),
    ("unverifiable", re.compile(r"could not be verified against the sources", re.IGNORECASE)),
)
_FUZZY_REASONS = (
    ("conflict", re.compile(r"conflict|contradict|disagree|inconsistent|冲突|矛盾|不一致", re.IGNORECASE)),
    (
        "out_of_range",
        re.compile(
            r"time range|out(?:side)? of (?:the )?(?:data['’]?s? )?(?:time )?range|outside the data|not covered by the "
            r"data['’]?s? (?:period|dates)|时间范围|超出|范围之外",
            re.IGNORECASE,
        ),
    ),
    (
        "not_in_data",
        re.compile(
            r"not in (?:the )?data|no (?:such )?data|not (?:found|available|present)|数据中没有|不在数据|没有",
            re.IGNORECASE,
        ),
    ),
)


@dataclass
class Claim:
    text: str  # exact substring of the answer (bullet marker and surrounding whitespace removed)
    evidence_ids: list[str]
    status: str = "unchecked"  # one of CLAIM_STATUSES
    notes: list[str] = field(default_factory=list)
    # verification results (omnirag/verify), empty when verification is off
    numbers: list[dict] = field(default_factory=list)  # per number: draft, outcome, recomputed value/unit/ids, reason
    verifier_evidence_ids: list[str] = field(default_factory=list)  # ids the independent verifier's tools produced
    text_check: dict | None = None  # {"verdict": supported | partial | unsupported | error, "quote", "reason"}
    original: str | None = None  # the draft text of a revised claim


@dataclass
class QAResult:
    question: str
    answer: str
    claims: list[Claim]
    abstained: bool
    abstain_reason: str | None  # one of ABSTAIN_REASONS when abstained
    evidence: dict[str, str]  # cited id -> rendered evidence text (bounded)
    steps: list[dict]  # tool calls and loop events, in order (sub-agent steps carry their agent label)
    usage: dict[str, float]  # prompt_tokens, completion_tokens, cost_usd, gpu_s
    latency_s: float
    mode: str
    config_fingerprint: str
    trace_path: str | None
    plan: dict | None = None  # the planner stage: route, reason, nodes with status/findings (None: planner off)
    # draft-vs-final claim counts of verification (omnirag/verify `Verification.summary`; None: verification off)
    verification_summary: dict | None = None
    # the answer text before verification (None: verification off or did not run)
    draft_answer: str | None = None
    # confirmed-memory proposals {text, kind, quote, qid, conversation_id} of an interactive turn (omnirag/memory.py);
    # always empty from `OmniRAG.answer` itself (batch / evaluation), filled by the interactive entries
    memory_proposals: list[dict] = field(default_factory=list)
    # ranking feedback of the question's retrieval against its verified citations (omnirag/feedback.py summary;
    # None: components.feedback_log off). Self-supervised: no gold data.
    retrieval_feedback: dict | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> QAResult:
        return cls(**{**d, "claims": [Claim(**c) for c in d.get("claims", [])]})


# --- citations -------------------------------------------------------------------------------------------------
def citation_tokens(text: str) -> list[str]:
    """Every id-like token inside citation brackets, in order of appearance, deduplicated (valid or not)."""
    out: list[str] = []
    for m in _GROUP_RE.finditer(text or ""):
        for tok in _TOKEN_SPLIT.split(m.group(0)[1:-1]):
            tok = tok.strip()
            if tok.split(":", 1)[0] in _PREFIXES and tok not in out:
                out.append(tok)
    return out


def _valid(token: str) -> bool:
    try:
        parse_evidence_id(token)
    except ValueError:
        return False
    return True


def cited_ids(text: str) -> list[str]:
    """Well-formed evidence ids cited inline as `[<evidence_id>]`, in order of appearance, deduplicated."""
    return [t for t in citation_tokens(text) if _valid(t)]


# --- claims ----------------------------------------------------------------------------------------------------
def _sentences(line: str) -> list[tuple[int, int]]:
    """(start, end) spans of the sentences of one line."""
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _SENT_END.finditer(line):
        if line[m.start()] == "." and _ABBREV.search(line[: m.start()]):
            continue
        spans.append((start, m.end()))
        start = m.end()
    spans.append((start, len(line)))
    return spans


def split_claims(text: str) -> list[Claim]:
    """Split an answer into claims: sentences of paragraphs and bullets, and table data rows, each with its ids.

    Headings (`#`, setext, whole-line bold such as `**Summary**`), table header and separator rows, label lines ending
    in ':' without citations and pieces without any letter or digit are not claims (the ids of such a piece go to
    the claim before it); stops after abbreviations ("e.g.", "vs.", "U.S.") do not split.
    """
    claims: list[Claim] = []
    lines = (text or "").splitlines()
    in_table = False
    for i, raw in enumerate(lines):
        line = raw.strip()
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if not line:
            in_table = False
            continue
        if _TABLE_SEP.match(line):
            in_table = True
            continue
        if line.startswith("#") or ("|" in line and nxt and _TABLE_SEP.match(nxt)):
            continue  # heading, or table header row
        if _SETEXT.match(nxt) and not cited_ids(line):
            continue  # setext heading
        if line.startswith("|") or (in_table and "|" in line):
            pieces = [line.strip("|").strip()]
        else:
            in_table = False
            line = _BULLET.sub("", line)
            if _BOLD_HEADING.match(line) and not cited_ids(line):
                continue
            pieces = [line[a:b].strip() for a, b in _sentences(line)]
        for piece in pieces:
            if not piece:
                continue
            ids = cited_ids(piece)
            if not _CONTENT.search(_GROUP_RE.sub("", piece)):  # only citations and punctuation
                if claims:
                    claims[-1].evidence_ids.extend(x for x in ids if x not in claims[-1].evidence_ids)
                continue
            if not ids and piece.endswith((":", "：")):
                continue
            claims.append(Claim(piece, ids))
    return claims


# --- abstention ------------------------------------------------------------------------------------------------
def _lead(text: str) -> str:
    """The answer's first line with content, without heading marks and without a leading `Answer:` label."""
    for raw in (text or "").splitlines():
        line = raw.strip().lstrip("#>").strip()
        if not _CONTENT.search(line) or _LABEL_ONLY.match(line):
            continue  # blank, a rule, or a label alone on its line ("**Answer:**", "## Answer")
        m = _LABEL_PREFIX.match(line)
        return line[m.end() :] if m else line
    return ""


def _reason(lead: str) -> str:
    head = lead[:300]
    for patterns in (_CANONICAL_REASONS, _FUZZY_REASONS):
        best: tuple[int, str] | None = None
        for reason, pattern in patterns:
            found = pattern.search(head)
            if found and (best is None or found.start() < best[0]):
                best = (found.start(), reason)
        if best:
            return best[1]
    return "not_in_data"


def parse_abstention(text: str) -> tuple[bool, str | None]:
    """(abstained, reason) when the answer's lead abstains: it starts with `Cannot determine` (also "I cannot / can't
    determine", `无法确定`), after an optional label such as `**Answer:**`, or its first sentence says "cannot be
    determined" / 无法确定. A mention later in the answer is not an abstention. The reason is the earliest canonical
    phrase ("not in the data", "sources conflict", "outside the data's time range") of the lead line, else the
    earliest fuzzy match, else `not_in_data`. A first sentence that says a named entity does not exist and stops there
    ("Project X does not exist in the available data.", "There is no such team in the sources.") is an abstention
    with `not_in_data`; missing facts ("the Q3 figure is not in the data"), empty sets ("there were no runs in
    August", "no such expenses were filed") and a sentence that goes on after the absence clause are not."""
    lead = _lead(text)
    if not lead:
        return False, None
    stop = _FIRST_STOP.search(lead)
    first = lead[: stop.end()] if stop else lead
    if _LEAD_ABSTAIN.match(lead) or _FIRST_SENTENCE_ABSTAIN.search(first):
        return True, _reason(lead)
    bare = " ".join(_GROUP_RE.sub("", first).split())
    m = _ENTITY_ABSENT.search(bare)
    if m and not _GOES_ON.search(bare[m.end() :]):
        return True, "not_in_data"
    return False, None


# --- limitation statements -------------------------------------------------------------------------------------------
_SOURCES = r"(?:data|dataset|database|sources?|records?|tables?|documents?|files?|notes|reports?|logs?|spreadsheets?)"
# Phrases that clearly state an absence from the sources (not "VAT is not included" or "the policy does not cover").
_LIMITATION = re.compile(
    r"\bnot (?:recorded|reported|listed|documented|mentioned|specified|stated|tracked)\b"
    r"|\b(?:the |these |those )?" + _SOURCES + r"\b[^.;:]{0,40}?\b(?:does|do|did)(?: not|n['’]t) "
    r"(?:contain|include|mention|record|list|cover|specify|state|show|report|have|say)\b"
    r"|\b(?:I|we) could(?: not|n['’]t) (?:find|locate|identify)\b"
    r"|\bcould(?: not|n['’]t) (?:find|locate|identify)\b[^.;]{0,80}?\b(?:in|from|among) (?:the |these |any )?"
    + _SOURCES + r"\b"
    r"|\bthere (?:is|are|was|were) no (?:records?|data|mention|information|entry|entries)\b"
    r"|\bno (?:records?|data|mention|information|entry|entries)\b[^.;]{0,40}?\b(?:in|from) (?:the |these |any )?"
    + _SOURCES + r"\b"
    r"|\bmissing from (?:the |these )?" + _SOURCES + r"\b"
    r"|(?:数据|资料|记录|文档|表)中?(?:没有|未|不包含|缺少|缺失)|未(?:记录|提及|找到|列出|说明)|无法找到",
    re.IGNORECASE,
)


def is_limitation(text: str) -> bool:
    """A statement of what the data lacks or where sources disagree: an abstention lead, the abstention reason
    phrases ("not in the data", "sources conflict", "outside the data's time range" and their fuzzy forms), or
    "not recorded", "does not contain", "could not find", "is missing" and similar."""
    t = text or ""
    if _LEAD_ABSTAIN.match(t) or _FIRST_SENTENCE_ABSTAIN.search(t) or _LIMITATION.search(t):
        return True
    return any(p.search(t) for _, p in (*_CANONICAL_REASONS, *_FUZZY_REASONS))
