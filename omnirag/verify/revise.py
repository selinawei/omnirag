"""Revise or delete failed claims, and re-assemble the final answer from the kept claims.

A failed claim gets one revision call per round (role `answer`, no tools) with the concrete discrepancy: the
recomputed value with the verifier's evidence ids, or the text verifier's verdict, reason and quote, plus the rendered
evidence (without SQL). The reply is one replacement sentence (or table row) with inline citations, or `DELETE`.

The reviser runs with `verify.revise_thinking` (default off: it is an edit task). A revision whose content words are
mostly new (`revision_overlap` below `verify.min_revision_overlap`) is rejected: it rewrote the claim into another
statement (E1 dev: a cost bullet replaced by a copy of the lead).

Re-assembly edits the draft in place, line by line: kept claims stay as written, revised claims are replaced, removed
claims are cut together with the citations that trailed them. Lines left empty, tables left without rows, headings
and label lines left without content are dropped, numbered lists are renumbered and blank runs collapsed. A heading or
label line ("**Supporting details:**") that was not the draft's first line never becomes the answer's first line.
"""

from __future__ import annotations

import re

from omnirag.agent import ToolContext
from omnirag.agent.loop import clean_text
from omnirag.answer import CITE_GROUP, Claim
from omnirag.llm import LLMError, thinking_kwargs
from omnirag.verify.claims import strip_citations
from omnirag.verify.text import evidence_block

DELETE = "DELETE"
ABSTAIN_TEXT = (
    "Cannot determine: the draft answer could not be verified against the sources (every statement failed "
    "verification)."
)
LEAD_ABSTAIN_TEXT = (
    "Cannot determine: the draft answer could not be verified against the sources (independent recomputations "
    "contradict its main statement)."
)
LEAD_FLAG = "(could not be verified)"
# `verify.flag_style: footer` (freeze-8 F2): a flagged claim keeps its text; this note marks it, and one number-free
# line after the answer says which kind of statement could not be verified (no ids or numbers: scorers that read the
# answer's lead, numbers or listed ids see the answer as drafted).
FLAG_NOTE = "flagged: could not be verified (named in the answer's verification notes)"
FOOTER_HEAD = "Verification notes:"
_FOOTER_RE = re.compile(r"\n*" + re.escape(FOOTER_HEAD) + r"[^\n]*\s*$")


def footer(lead: bool, others: bool) -> str:
    """The verification-notes line for a flagged lead and/or flagged other statements ("" for neither)."""
    what = " and ".join(w for w, on in (("the main statement", lead), ("some supporting details", others)) if on)
    return f"{FOOTER_HEAD} could not be independently verified against the sources: {what}." if what else ""


def split_footer(answer: str) -> tuple[str, str]:
    """(answer without its verification-notes line, that line or "")."""
    m = _FOOTER_RE.search(answer or "")
    return (answer, "") if m is None else (answer[: m.start()].rstrip(), m.group(0).strip())


def is_flagged(claim: object) -> bool:
    """A claim (a `Claim` or its dict) that verification kept with a could-not-be-verified flag (either style)."""
    get = claim.get if isinstance(claim, dict) else (lambda k, d=None: getattr(claim, k, d))
    return LEAD_FLAG in str(get("text", "") or "") or FLAG_NOTE in (get("notes", []) or [])

REVISE_SYSTEM = """You correct one statement of an answer that failed verification. Use only the evidence below and \
the problem the verifier found.
- Write the corrected statement in the same language and style as the original: {form}.
- Cite every fact inline with its evidence id in square brackets, exactly as shown below, e.g. [sql:0123456789ab].
- Keep only what the evidence supports and drop the rest; do not add new topics.
- Follow what each problem says: use a recomputed value only where the problem tells you to.
- If nothing in the statement can be supported by the evidence, reply exactly: DELETE
Reply with the corrected statement only."""

FORMS = {
    "sentence": "one sentence",
    "row": 'one table row with the same cells in the same order, separated by " | "',
}

REVISE_USER = """Question: {question}

Statement: {statement}

Problem found by the verifier:
{problems}

Evidence:
{evidence}"""

_CITE = CITE_GROUP
_TRAIL_CITES = re.compile(r"(?:[ \t]*" + _CITE + r")+")
_ITEM = re.compile(r"^(\s*)((?:[-*+•]|\d{1,3}[.)])\s+)?(.*)$")
_NUMBERED = re.compile(r"^(\s*)(\d{1,3})([.)])(\s+.*)$")
_BOLD_HEADING = re.compile(r"(?:\*\*|__)[^*_\n]+(?:\*\*|__)\s*[:：]?")
_EMPTY = re.compile(r"[\s.,;:!?。，；：！？]*")
_PUNCT = r"[\s.,;:!?。，；：！？]"
_ONLY_CITES = re.compile(r"(?:" + _CITE + "|" + _PUNCT + r")*")
_CITE_LINE = re.compile(
    r"\s*(?:(?:[-*+•]|\d{1,3}[.)])\s+)?(?:" + _PUNCT + r")*" + _CITE + r"(?:" + _CITE + "|" + _PUNCT + r")*"
)
_SENT_INSIDE = re.compile(r"[.!?。！？](?:[ \t]*" + _CITE + r")*[ \t]+\S")
_LEAD_LABEL = re.compile(r"^(?:corrected statement|revised statement|statement|corrected|revised)\s*[:：]\s*",
                         re.IGNORECASE)  # fmt: skip


# --- revision ---------------------------------------------------------------------------------------------------
def revise_claim(
    question: str, statement: str, problems: list[str], evidence_ids: list[str], form: str, ctx: ToolContext
) -> str | None:
    """One revision call; the replacement text, or None for DELETE, an empty reply or a failed call."""
    settings = ctx.config.verify
    user = REVISE_USER.format(
        question=question.strip(),
        statement=statement,
        problems="\n".join(f"- {p}" for p in problems) or "- (no detail)",
        evidence=evidence_block(ctx.store, evidence_ids, settings.evidence_chars) or "(none)",
    )
    system = REVISE_SYSTEM.replace("{form}", FORMS.get(form, FORMS["sentence"]))
    try:
        res = ctx.llm.chat(
            "answer",
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            max_tokens=settings.max_tokens,
            component="verify:revise",
            extra_body=thinking_kwargs(settings.revise_thinking),
        )
    except LLMError:
        return None
    text = " ".join(line.strip() for line in clean_text(res.content).splitlines() if line.strip())
    text = _LEAD_LABEL.sub("", text).strip()
    text = _ITEM.match(text).group(3).strip() if form != "row" else text
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
        text = text[1:-1].strip()
    if form == "row":
        text = text.strip().strip("|").strip()
    if not text or text.rstrip(".").strip().upper() == DELETE:
        return None
    word = re.compile(r"\b" + DELETE + r"\b")
    if re.search(r"\b" + DELETE + r"[\s.!]*$", text) or (word.search(text) and not word.search(statement)):
        return None  # a reply that ends with DELETE ("Transaction 6716 DELETE"), or adds the word, is a deletion
    return text


_WORD = re.compile(r"[a-z][a-z0-9]*(?:[-'][a-z0-9]+)*|[\u4e00-\u9fff]{2,}")
_FUNCTION_WORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "is", "are", "was",
    "were", "be", "been", "being", "this", "that", "these", "those", "it", "its", "their", "there", "which", "who",
    "whom", "whose", "what", "than", "then", "so", "not", "no", "nor", "but", "if", "into", "onto", "over", "under",
    "per", "each", "all", "any", "both", "either", "neither", "total",
})  # fmt: skip


def content_words(text: str) -> set[str]:
    """Lower-case words of `text` without citations, numbers and function words (letters with digits count: `a100`)."""
    return {w for w in _WORD.findall(strip_citations(text).lower()) if w not in _FUNCTION_WORDS}


def revision_overlap(original: str, revision: str) -> float:
    """Share of the revision's content words that the original also has (1.0 when the revision has none): low when
    the reviser replaced the claim by a different statement rather than correcting it."""
    new = content_words(revision)
    return 1.0 if not new else len(new & content_words(original)) / len(new)


def flag_text(text: str, flag: str = LEAD_FLAG) -> str:
    """`text` with `flag` inserted before its trailing citations and final punctuation (`The count is 23 [sql:x].`
    -> `The count is 23 (could not be verified) [sql:x].`)."""
    m = re.search(r"(?:\s*(?:" + _CITE + r"|[.!?。！？]))*\s*$", text)
    head, tail = text[: m.start()], text[m.start() :]
    return f"{head.rstrip()} {flag}{tail}" if head.strip() else f"{text} {flag}"


def attach_ids(text: str, ids: list[str]) -> str:
    """`text` with `[id]` citations inserted before its final punctuation (or at the end)."""
    cites = " ".join(f"[{i}]" for i in ids)
    m = re.search(r"[.!?。！？]+\s*$", text)
    if not cites:
        return text
    return f"{text[: m.start()].rstrip()} {cites}{text[m.start():]}" if m else f"{text.rstrip()} {cites}"


# --- re-assembly ------------------------------------------------------------------------------------------------
def locate(answer: str, claims: list[Claim]) -> list[tuple[int, int] | None]:
    """The span of each claim in `answer` (claims are exact substrings, in order); None if not found."""
    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for c in claims:
        i = answer.find(c.text, cursor) if c.text else -1
        if i < 0 and c.text:
            i = answer.find(c.text)
        if i < 0:
            spans.append(None)
            continue
        spans.append((i, i + len(c.text)))
        cursor = i + len(c.text)
    return spans


def form_of(answer: str, span: tuple[int, int] | None) -> str:
    """`row` for a claim inside a markdown table row, else `sentence`."""
    if span is None:
        return "sentence"
    start = answer.rfind("\n", 0, span[0]) + 1
    return "row" if answer[start : span[0]].lstrip().startswith("|") else "sentence"


def _tidy_line(original: str, line: str) -> str | None:
    """An edited line with its spacing repaired (indentation and list marker as in the original line), or None when
    nothing but a marker, pipes or punctuation is left."""
    if original.lstrip().startswith("|"):
        return None if re.fullmatch(r"\s*\|[\s|]*", line) else line
    indent, marker, _ = _ITEM.match(original).groups()
    head = indent + (marker or "")
    rest = re.sub(r"[ \t]{2,}", " ", line.removeprefix(head)).strip()
    if _EMPTY.fullmatch(rest):
        return None
    return head + rest


def _heading_level(line: str) -> int:
    """1-6 for `#` headings, 7 for a whole-line bold heading (`**Details**`), 0 otherwise."""
    m = re.match(r"\s*(#{1,6})\s", line)
    if m:
        return len(m.group(1))
    return 7 if _BOLD_HEADING.fullmatch(line.strip()) else 0


def _is_label(line: str) -> bool:
    """A label line ending in ':' that holds nothing else (a line with a sentence before the label is content)."""
    s = line.strip()
    if not s or s.startswith(("|", "#")) or not s.endswith((":", "：")) or _heading_level(line):
        return False
    return not _SENT_INSIDE.search(s)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _next(lines: list[str], i: int) -> str | None:
    for line in lines[i + 1 :]:
        if line.strip():
            return line
    return None


def _structure(lines: list[str]) -> list[str]:
    # tables left with a header and separator only
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            block = lines[i:j]
            sep = len(block) >= 2 and re.fullmatch(r"\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*", block[1])
            if not (sep and len(block) == 2):
                out += block
            i = j
            continue
        out.append(lines[i])
        i += 1
    # headings and label lines left without content (bottom up, so that emptied parents go too)
    for i in range(len(out) - 1, -1, -1):
        line = out[i]
        nxt = _next(out, i)
        level = _heading_level(line)
        if level:
            if nxt is None or 0 < _heading_level(nxt) <= level:
                out[i] = ""
        elif _is_label(line):
            item = _ITEM.match(line).group(2) is not None
            dangling = nxt is None or _heading_level(nxt) > 0 or _is_label(nxt) and _indent(nxt) <= _indent(line)
            if item and nxt is not None and _ITEM.match(nxt).group(2) and _indent(nxt) <= _indent(line):
                dangling = True
            if dangling:
                out[i] = ""
    # renumber numbered items that follow each other at the same indentation
    expected: dict[int, int] = {}
    for i, line in enumerate(out):
        m = _NUMBERED.match(line)
        if not line.strip():
            expected = {}
            continue
        if not m:
            expected = {k: v for k, v in expected.items() if k < _indent(line)}
            continue
        ind = len(m.group(1))
        n = expected.get(ind, int(m.group(2)))
        out[i] = f"{m.group(1)}{n}{m.group(3)}{m.group(4)}"
        expected = {k: v for k, v in expected.items() if k <= ind}
        expected[ind] = n + 1
    # blank runs
    final: list[str] = []
    for line in out:
        if not line.strip() and (not final or not final[-1].strip()):
            continue
        final.append(line)
    while final and not final[-1].strip():
        final.pop()
    return final


def _orphan_lines(lines: list[str], by_line: dict[int, list[tuple[int, int, str]]]) -> set[int]:
    """Citation-only lines that belonged to a removed claim: `split_claims` gives a content-free piece's ids to the
    claim before it, so when that claim (the last on its line) is removed, the following citation-only lines go too."""
    drop: set[int] = set()
    for k, items in by_line.items():
        _, b, new = max(items)
        if new or not _ONLY_CITES.fullmatch(lines[k][b:]):
            continue  # the last claim of the line is kept, or more content follows it on the line
        j = k + 1
        while j < len(lines) and (not lines[j].strip() or _CITE_LINE.fullmatch(lines[j])):
            if lines[j].strip():
                drop.add(j)
            j += 1
    return drop


def assemble(answer: str, edits: list[tuple[tuple[int, int], str]]) -> str:
    """Apply `(span, replacement)` edits ('' removes the claim, the citations right after it and citation-only lines
    that followed it) to the draft and tidy the result."""
    if not edits:
        return answer
    lines = answer.split("\n")
    starts, pos = [], 0
    for line in lines:
        starts.append(pos)
        pos += len(line) + 1
    by_line: dict[int, list[tuple[int, int, str]]] = {}
    loose: list[tuple[int, int, str]] = []
    for (a, b), new in edits:
        idx = max(k for k, s in enumerate(starts) if s <= a)
        if b <= starts[idx] + len(lines[idx]):
            by_line.setdefault(idx, []).append((a - starts[idx], b - starts[idx], new))
        else:
            loose.append((a, b, new))
    if loose:  # a claim spanning lines (not produced by split_claims): plain replacement, no line tidying
        text = answer
        for a, b, new in sorted(loose, reverse=True):
            text = text[:a] + new + text[b:]
        return text.strip()
    out: list[str] = []
    orphans = _orphan_lines(lines, by_line)
    first = next((k for k, x in enumerate(lines) if x.strip()), -1)
    lead = None  # the draft's first line as it stands after the edits (None: removed)
    for k, line in enumerate(lines):
        if k in orphans:
            continue
        if k not in by_line:
            out.append(line)
            lead = line if k == first else lead
            continue
        original = line
        for a, b, new in sorted(by_line[k], reverse=True):
            m = _TRAIL_CITES.match(line, b)
            end = m.end() if m else b
            line = line[:a] + new + line[end:]
        tidy = _tidy_line(original, line)
        if tidy is not None:
            out.append(tidy)
            lead = tidy if k == first else lead
    final = _structure(out)
    while final and final[0] != lead and (_heading_level(final[0]) or _is_label(final[0])):
        final.pop(0)  # never promote a heading or label line ("Supporting details:") to the answer's first line
        while final and not final[0].strip():
            final.pop(0)
    return "\n".join(final).strip()
