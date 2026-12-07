"""Text check of one claim against its cited evidence (role `verifier_text`, a different model family).

The claim (citations removed) and the rendered texts of its cited evidence ids go to the text verifier, which returns
JSON `{verdict: supported | partial | unsupported | contradicted, quote, reason}` (MiniCheck-style grounding check). A
claim with no citations, or whose cited ids are not in the store, is `unsupported` without a model call; a failed or
unusable reply gives the verdict `error` (the claim then stays unchecked rather than failing).

`contradicted` is its own verdict because only a contradiction may change the answer: evidence that is silent on a
claim (`unsupported`, `partial`) leaves it in the answer with an inline flag, while evidence that states something
else for the same fact sends it to the reviser (F-core diagnosis: correct list items were deleted because the
evidence ids cited elsewhere in the list were not the item's own, so the check found "no evidence").

Evidence is rendered without SQL text: a `sql:` id shows its result (columns, rows, row counts) but neither its
query nor expression column headers, so no verifier ever sees the draft's queries (SYSTEM_DESIGN §6).
"""

from __future__ import annotations

import re

from omnirag.agent import ToolContext
from omnirag.agent.loop import clean_text
from omnirag.llm import LLMError, thinking_kwargs
from omnirag.llm.client import parse_arguments
from omnirag.memory import is_memory_id
from omnirag.store import Store
from omnirag.store.render import UNRESOLVED
from omnirag.store.render import render_evidence as _render
from omnirag.verify.claims import strip_citations

VERDICTS = ("supported", "partial", "unsupported", "contradicted")
NOT_SUPPORTED = ("partial", "unsupported")  # silent evidence: the claim is kept, flagged
NOT_FOUND = UNRESOLVED

TEXT_SYSTEM = """You check one statement of an answer against the evidence it cites. Judge only against the evidence \
below, not your own knowledge.
- supported: every fact in the statement (names, numbers, dates, units, comparisons, conclusions) is stated in the \
evidence or follows directly from it. Numbers rounded to fewer digits, and arithmetic shown in the evidence, count as \
stated.
- partial: some of the statement is supported and the rest is not stated in the evidence.
- unsupported: the evidence does not state the statement's facts (it is silent or too incomplete to tell).
- contradicted: the evidence states something different for a fact of the statement (another value, name, date, \
unit or conclusion). Use this only when the evidence itself says otherwise, not when it is silent.
Reply with JSON only: {"verdict": "supported" | "partial" | "unsupported" | "contradicted", "quote": the shortest \
passage of the evidence that supports or contradicts the statement ("" if none), "reason": one sentence naming what is \
not supported or what contradicts it ("" when supported)}."""

# Added to TEXT_SYSTEM only when the claim cites a confirmed-memory item (omnirag/memory.py).
MEMORY_NOTE = """
Evidence shown as "user-confirmed memory" is a statement the user made in an earlier conversation and confirmed, not \
a document: judge whether the statement matches what the user said."""

TEXT_USER = """Question (context only): {question}

Statement: {statement}{position}

Evidence:
{evidence}"""

# Added after the statement when it is one item of a list or table (round 7: a correct item `- 1052` was judged
# "partial" because "the statement only provides one of the five values").
POSITION_NOTE = """

Where it stands: {position} The other entries are separate statements, checked on their own: judge only whether this \
entry's own facts are supported; it does not need to state the other entries."""

TEXT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "text_verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": list(VERDICTS)},
                "quote": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["verdict", "quote", "reason"],
            "additionalProperties": False,
        },
    },
}


def render_evidence(store: Store, evidence_id: str, limit: int) -> str:
    """Readable text of one evidence id for a verifier or the reviser (no SQL), cut at `limit` characters."""
    return _render(store, evidence_id, limit, without_sql=True)


def evidence_block(store: Store, ids: list[str], limit: int) -> str:
    return "\n\n".join(f"[{i}]\n{render_evidence(store, i, limit)}" for i in ids)


# The second, independent text check of a `contradicted` verdict (`verify.text_guard`, freeze-8 F1): the same verdict
# definitions, without the first check's verdict or reason, and told to read tables row by row (B7 OOLONG: "least
# common" read against a `label | count` table in which the named label had the smallest count).
CONFIRM_NOTE = """
Read every row of a table before judging. For a comparison or ranking (most, least, highest, more than), compare the \
values of all the rows involved. Answer contradicted only when you can quote the evidence that states otherwise."""


def evidence_cut(store: Store, ids: list[str], limit: int) -> list[str]:
    """The ids whose rendered text is longer than `limit` (the check saw them cut)."""
    return [i for i in ids if len(render_evidence(store, i, limit + 1)) > limit]


def check_text(question: str, claim: str, evidence_ids: list[str], ctx: ToolContext, role: str = "verifier_text",
               position: str = "", confirm: bool = False) -> dict:  # fmt: skip
    """`{"verdict", "quote", "reason"}` for one claim; verdict `error` when the verifier call failed. `position`: where
    the claim stands when it is one item of a list or table ("it is item 2 of 5 of a list in the answer, introduced
    by ..."), "" otherwise. `confirm`: the second, independent check of a contradiction (`CONFIRM_NOTE`). A verdict
    from a model call also gives `evidence_cut`: the ids the check saw cut at `verify.evidence_chars`."""
    if not evidence_ids:
        return {"verdict": "unsupported", "quote": "", "reason": "the statement cites no evidence"}
    settings = ctx.config.verify
    found = [i for i in evidence_ids if render_evidence(ctx.store, i, 1) != NOT_FOUND]
    if not found:
        return {"verdict": "unsupported", "quote": "", "reason": "none of the cited evidence ids is in the store"}
    user = TEXT_USER.format(question=question.strip(), statement=strip_citations(claim),
                            position=POSITION_NOTE.format(position=position) if position else "",
                            evidence=evidence_block(ctx.store, evidence_ids, settings.evidence_chars))  # fmt: skip
    system = TEXT_SYSTEM + (MEMORY_NOTE if any(is_memory_id(i) for i in found) else "")  # the core prompt otherwise
    system += CONFIRM_NOTE if confirm else ""
    try:
        res = ctx.llm.chat(
            role,
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=TEXT_FORMAT,
            temperature=0,
            max_tokens=settings.max_tokens,
            component="verify:text",
            extra_body=thinking_kwargs(settings.text_thinking),
        )
    except LLMError as e:
        return {"verdict": "error", "quote": "", "reason": f"text verifier call failed: {e}"}
    data, _ = parse_arguments(clean_text(res.content))  # a leaked <think>…</think> prefix does not void the JSON
    verdict = str((data or {}).get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        return {"verdict": "error", "quote": "", "reason": "the text verifier's reply was not a valid verdict"}
    return {"verdict": verdict, "quote": str(data.get("quote") or ""), "reason": str(data.get("reason") or ""),
            "evidence_cut": evidence_cut(ctx.store, evidence_ids, settings.evidence_chars)}


# --- comparison claims (freeze-8 F1 (ii)) ----------------------------------------------------------------------------
COMPARISON_WORDS = re.compile(
    r"\b(?:least|most|fewest|highest|lowest|largest|smallest|biggest|greatest|maximum|minimum|rarest|commonest|"
    r"more|less|fewer|greater|higher|lower|larger|smaller|exceeds?|outnumbers?|top|bottom)\b|最多|最少|最高|最低|多于|少于",
    re.IGNORECASE,
)
RELATIONS = ("max", "min", "greater_than", "less_than")

COMPARE_SYSTEM = """You read the values that one statement compares, from the evidence below. Do not judge the \
statement; only extract.
Reply with JSON only: {"subject": the entity (a row label, exactly as written in the evidence) that the statement \
says is the most/least/highest/lowest or more/less than another, "relation": "max" (the subject has the largest value \
of the quantity compared: most, highest, most common, largest) | "min" (the smallest: least, lowest, least common, \
fewest) | "greater_than" | "less_than" (the subject compared with one other entity), "other": the entity the subject \
is compared with ("" for max and min), "values": [{"label": each row's label exactly as in the evidence, "value": that \
row's number for the quantity compared}] for EVERY row of the evidence table}."""

COMPARE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "comparison_values",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "subject": {"type": "string"},
                "relation": {"type": "string", "enum": list(RELATIONS)},
                "other": {"type": "string"},
                "values": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"label": {"type": "string"}, "value": {"type": "number"}},
                        "required": ["label", "value"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["subject", "relation", "other", "values"],
            "additionalProperties": False,
        },
    },
}


def is_comparison(claim: str) -> bool:
    """The statement compares or ranks entities (`least common`, `more than`, `the highest`)."""
    return bool(COMPARISON_WORDS.search(strip_citations(claim)))


def _norm(label: object) -> str:
    return " ".join(str(label).lower().split()).strip("'\"`*")


def _table(store: Store, ids: list[str]) -> tuple[str, list[tuple[list[str], list[float]]]] | None:
    """The one cited multi-row `sql:` result whose stored rows are all its rows: (id, [(text cells, numbers)])."""
    for i in ids:
        if not i.startswith("sql:"):
            continue
        try:
            ev = store.resolve(i)
        except (KeyError, ValueError):
            continue
        rows = ev.data.get("rows") or []
        if len(rows) < 2 or int(ev.data.get("row_count", len(rows)) or 0) != len(rows):
            continue
        out = []
        for r in rows:
            texts, nums = [], []
            for c in r if isinstance(r, list | tuple) else []:
                if isinstance(c, bool) or c is None:
                    continue
                if isinstance(c, int | float):
                    nums.append(float(c))
                else:
                    try:
                        nums.append(float(str(c).replace(",", "").strip()))
                    except ValueError:
                        texts.append(_norm(c))
            out.append((texts, nums))
        return i, out
    return None


def compare_claim(question: str, claim: str, evidence_ids: list[str], ctx: ToolContext, role: str) -> dict | None:
    """Freeze-8 F1 (ii): for a comparison/superlative statement over a cited multi-row `sql:` result, the verifier
    extracts the subject, the relation and every row's value (one structured call, `COMPARE_FORMAT`), and code decides.
    Every extracted (label, value) must be a row of the cited result (its text cell and one of its numbers) and every
    row must be covered; otherwise None (not decidable here). Returns `{"holds": bool, "id", "subject", "relation",
    "other", "values", "reason"}`."""
    if not is_comparison(claim):
        return None
    found = _table(ctx.store, evidence_ids)
    if found is None:
        return None
    sid, rows = found
    settings = ctx.config.verify
    user = TEXT_USER.format(question=question.strip(), statement=strip_citations(claim), position="",
                            evidence=evidence_block(ctx.store, [sid], settings.evidence_chars))  # fmt: skip
    try:
        res = ctx.llm.chat(role, [{"role": "system", "content": COMPARE_SYSTEM}, {"role": "user", "content": user}],
                           response_format=COMPARE_FORMAT, temperature=0, max_tokens=settings.max_tokens,
                           component="verify:text", extra_body=thinking_kwargs(settings.text_thinking))  # fmt: skip
    except LLMError:
        return None
    data, _ = parse_arguments(clean_text(res.content))
    if not isinstance(data, dict) or data.get("relation") not in RELATIONS or not isinstance(data.get("values"), list):
        return None
    values: dict[str, float] = {}
    used: set[int] = set()
    for item in data["values"]:
        if not isinstance(item, dict) or isinstance(item.get("value"), bool):
            return None
        try:
            label, value = _norm(item.get("label", "")), float(item.get("value"))
        except (TypeError, ValueError):
            return None
        row = next((k for k, (texts, nums) in enumerate(rows) if k not in used and label in texts
                    and any(abs(n - value) <= 1e-9 * max(1.0, abs(n)) for n in nums)), None)  # fmt: skip
        if row is None:
            return None  # a value that is not a row of the cited result: the extraction is not trusted
        used.add(row)
        values[label] = value
    if len(used) != len(rows):
        return None  # not every row was read: a max/min over part of the table decides nothing
    subject, other, rel = _norm(data.get("subject", "")), _norm(data.get("other", "")), data["relation"]
    if subject not in values or (rel in ("greater_than", "less_than") and other not in values):
        return None
    v = values[subject]
    holds = {"max": v >= max(values.values()), "min": v <= min(values.values()),
             "greater_than": rel == "greater_than" and other in values and v > values[other],
             "less_than": rel == "less_than" and other in values and v < values[other]}[rel]  # fmt: skip
    shown = ", ".join(f"{k} {fmt_value(x)}" for k, x in values.items())
    return {"holds": holds, "id": sid, "subject": subject, "relation": rel, "other": other, "values": values,
            "reason": f"values of [{sid}] compared in code ({rel} for {subject!r}{' vs ' + repr(other) if other else ''}"
                      f"): {shown}"}  # fmt: skip


def fmt_value(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:g}"
