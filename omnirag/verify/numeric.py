"""Independent recomputation of the numbers of one claim (ALGORITHM §3.2, hypothesis H3).

The claim is rewritten with placeholders (`<N1>`, `<N2>` ...) and given, with the original question, to a verifier
agent (role `verifier_num`) with its own fresh tool context and the tools `read_source_card, run_sql, calculate,
search, read_source`, for at most `limits.verifier_steps` steps. Of the draft it sees at most what
`verify.draft_context` allows (default `neighbors`: the claim's heading and previous sentence, numbers hidden, to
resolve references; `none`: nothing; `full`: the whole draft with numbers hidden); never the draft's numbers, SQL,
evidence or reasoning. The loop runs with `verify.loop_thinking` / `verify.max_tokens`, not the answer agent's
settings. Its final structured answer (`verify.json_thinking`, `response_format` JSON schema) gives each placeholder's
value, unit, period, entity and evidence ids, which `compare` checks against the draft: `match | mismatch |
unverifiable` per number (a mismatch is of kind `value`, `unit`, `period` or `entity`).

The statement keeps its units visible (`<N1> EUR → <N2> USD`) and each placeholder gets a role hint from the wording
around it ("source amount, before the conversion shown", "an amount per unit", "result of the calculation shown"),
never a value. `recompute_joint` checks several statements of one scope (the same section of the answer) in one loop
with one placeholder namespace, so the sources they share are read once (`verify.joint_max_statements`; the caller
uses it only to pre-fill its per-statement recompute cache). `replay_values` reads the stored results of the draft's own cited `sql:`/`calc:` ids (deterministic
code, no model sees them) so that a value mismatch can be confirmed without a second recompute.

An item of a list or table also gets its position (`position_note`: "item 2 of 5 of a list ... entry 2 of that
order, not entry 1"): a bare item such as `- <N1>` does not say which entry it is (round 7: every item of a ranked
list was recomputed as the list's first entry). `result_rows` / `quoted_rows` tell which rows of a cited multi-row
result such an item quotes (deterministic, like the replay).
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any

from omnirag.agent import ToolContext, build_tools, run_loop
from omnirag.agent.loop import clean_text
from omnirag.agent.prompts import ROW_RULE, tables_note
from omnirag.config import Config
from omnirag.ingest.cards import cards_for_prompt
from omnirag.llm import LLMError, thinking_kwargs
from omnirag.llm.client import parse_arguments
from omnirag.memory import memory_active
from omnirag.store import Store
from omnirag.verify.claims import (
    Mention,
    Unit,
    currencies_compatible,
    extract_mentions,
    hint,
    months_of,
    parse_value,
    quarters_of,
    strip_citations,
    years_of,
)

VERIFIER_TOOLS = frozenset({"read_source_card", "run_sql", "calculate", "search", "read_source"})
FALLBACK_IDS = 8  # ids taken from the verifier's own tool results when its JSON lists none

NUMERIC_SYSTEM = """You are the independent number checker of OmniRAG. Another agent answered a question about one \
team's files. One or more statements of its answer are shown below with every number replaced by a placeholder (<N1>, \
<N2>, ...). Compute the value of each placeholder yourself from the sources, with your tools. You cannot see the other \
agent's numbers, queries or reasoning, and you must not guess them: a value counts only if it comes from your own \
tool results.

How to work:
- Take the scope from the statement and the question: which entity, which period, which filters, which unit.
- For values over records (counts, sums, averages, rankings, latest values), read the table's card with \
read_source_card, then use run_sql. For values stated in documents, use search and read_source.
- Apply every rule the sources state (prices or rates that change on a date, exceptions, unit conversions): look for \
such rules in the cards and documents before computing.
{row_rule}- Use calculate for every arithmetic step.
- If the sources do not determine a value, say so; never invent one.

When you are done, state each placeholder's value at full precision with its unit, period and entity, and the \
evidence ids ([sql:...], [calc:...], [row:...], [chunk:...] ...) of the tool results it comes from.

Sources (id [kind]: description (dates: coverage)):
{sources}""".replace("{row_rule}", ROW_RULE)  # the agent's row-exclusion rule (cards carry the documented rules)

CONTEXT_LABELS = {
    "neighbors": 'Nearby text of the answer, numbers hidden (only to resolve references such as "it" or "this project"):',
    "full": "Answer, with every number hidden (context only):",
}


def placeholder_lines(mentions: list[Mention], role_hints: list[str] | None = None) -> str:
    """One line per placeholder: its kind and unit (`a money amount in EUR`) and its role in the statement."""
    names = [f"N{i}" for i in range(1, len(mentions) + 1)]
    role_hints = role_hints or [""] * len(mentions)
    return "\n".join(f"- {n}: {hint(m)}" + (f"; role: {r}" if r else "")
                     for n, m, r in zip(names, mentions, role_hints, strict=True))  # fmt: skip


def numeric_user(question: str, statement: str, placeholders: str, context: str, mode: str,
                 position: str = "") -> str:  # fmt: skip
    """The verifier's task: the question, the draft context allowed by `verify.draft_context`, the masked statement,
    its position in its list or table (`position_note`; "" for a statement that is not an item) and the placeholder
    hints."""
    parts = [f"Question: {question.strip()}"]
    if context.strip() and mode in CONTEXT_LABELS:
        parts.append(f"{CONTEXT_LABELS[mode]}\n{context.strip()}")
    parts.append(f"Statement to check:\n{statement}")
    if position:
        parts.append(f"Position of the statement: {position}")
    parts.append(f"Placeholders:\n{placeholders}")
    return "\n\n".join(parts)


def position_note(what: str, k: int, n: int, where: str) -> str:
    """Where an entry stands in its list or table (`what` item | row, `where` list | table): a statement such as
    `- <N1>` under "The 5 lowest incomes are:" does not say which entry it is, so without this the verifier recomputes
    the first entry of the list for every item (round-7 diagnosis)."""
    other = ", not entry 1" if k > 1 else ""
    return (f"it is {what} {k} of {n} of a {where} in the answer (in the answer's order). If the {where} ranks or "
            f"sorts its entries (highest, lowest, most common, first, latest ...), the statement is about entry {k} of "
            f"that order{other}: compute the value(s) of entry {k} only.")  # fmt: skip


JOINT_NOTE = ("These statements share one scope (the same section of the answer): read the sources they need once, "
              "one query may give several values, and you may call several tools in one turn.")  # fmt: skip


def renumber(statement: str, offset: int) -> str:
    """`statement` with each placeholder `<Nk>` renamed `<N{k+offset}>` (statements of a joint recompute share one
    placeholder namespace)."""
    return re.sub(r"<N(\d+)>", lambda m: f"<N{int(m.group(1)) + offset}>", statement)


def joint_user(question: str, statements: list[str], placeholders: str, contexts: list[str], mode: str) -> str:
    """The task of a joint recompute: the question, the union of the statements' draft contexts (lines in order, each
    once), the numbered masked statements (placeholders already renumbered) and all placeholder hints."""
    parts = [f"Question: {question.strip()}"]
    lines = list(dict.fromkeys(x for c in contexts for x in c.strip().splitlines() if x.strip()))
    if lines and mode in CONTEXT_LABELS:
        parts.append(f"{CONTEXT_LABELS[mode]}\n" + "\n".join(lines))
    listed = "\n".join(f"{k}. {st}" for k, st in enumerate(statements, 1))
    parts += [f"Statements to check:\n{listed}\n{JOINT_NOTE}", f"Placeholders:\n{placeholders}"]
    return "\n\n".join(parts)


NUMERIC_JSON = """Now return your values as JSON only, one entry per placeholder: {{"placeholders": {{"N1": {{"value": \
number or null, "unit": "...", "period": "...", "entity": "...", "evidence_ids": ["..."]}}, ...}}}} for {names}.
- value: the number at full precision, without thousands separators, currency symbols or scale words (1200000, not \
"1.2M"); a percentage as a percent number (12.5 for 12.5%); null if your tool results do not determine it.
- unit: the currency code (USD, EUR, ...), "%", "percentage points", or the thing counted or measured (e.g. "runs", \
"hours").
- period and entity: the time span and the entity (project, team, item, ...) your value covers; "" if none applies.
- evidence_ids: the ids of your tool results the value comes from."""

_STOP = frozenset({
    "the", "and", "for", "all", "any", "total", "overall", "sum", "with", "from", "per", "each", "every", "data",
    "dataset", "table", "tables", "records", "record", "rows", "row", "value", "values", "amount", "number", "count",
    "average", "mean", "entity", "period", "none", "not", "applicable", "whole", "across", "this", "that", "these",
    "those", "its", "their",
    # generic entity and measure words: an overlap on these alone does not show the same entity
    "project", "projects", "team", "teams", "department", "company", "group", "groups", "product", "products",
    "program", "initiative", "client", "clients", "customer", "customers", "cluster", "clusters", "service",
    "services", "system", "systems", "gpu", "gpus", "cost", "costs", "spend", "spending", "revenue", "price", "prices",
    "experiment", "experiments", "run", "runs", "month", "months", "year", "years", "quarter", "quarters",
})  # fmt: skip


def loop_config(config: Config) -> Config:
    """The config of the verifier's tool context: its loop runs with `verify.loop_thinking` and `verify.max_tokens`
    (read by `run_loop` from `agent.*`), not with the answer agent's `agent.thinking` / `agent.max_tokens`."""
    s = config.verify
    agent = config.agent.model_copy(update={"thinking": s.loop_thinking, "max_tokens": s.max_tokens})
    return config.model_copy(update={"agent": agent})


def response_format(names: list[str]) -> dict:
    item = {
        "type": "object",
        "properties": {
            "value": {"type": ["number", "null"]},
            "unit": {"type": "string"},
            "period": {"type": "string"},
            "entity": {"type": "string"},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["value", "unit", "period", "entity", "evidence_ids"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {
            "placeholders": {
                "type": "object",
                "properties": {n: item for n in names},
                "required": names,
                "additionalProperties": False,
            }
        },
        "required": ["placeholders"],
        "additionalProperties": False,
    }
    return {"type": "json_schema", "json_schema": {"name": "recomputed_values", "strict": True, "schema": schema}}


# --- comparison -------------------------------------------------------------------------------------------------
def fmt(v: float) -> str:
    """A number for notes and prompts: integers without decimals, others with up to 6 significant decimals."""
    if float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,.6f}".rstrip("0").rstrip(".")


def _unit_conflict(m: Mention, u: Unit) -> str | None:
    if m.kind == "money":
        if u.currency and not currencies_compatible(m.unit, u.currency):
            return f"unit: the statement gives {m.unit}, the recomputation {u.currency}"
        if u.percent:
            return "unit: the statement gives a money amount, the recomputation a percentage"
        return None
    if m.kind == "percent":
        if u.currency:
            return f"unit: the statement gives a percentage, the recomputation a money amount ({u.currency})"
        return None
    if u.currency:
        return f"unit: the statement gives a plain number, the recomputation a money amount ({u.currency})"
    if u.percent and m.unit != "x":
        return "unit: the statement gives a plain number, the recomputation a percentage"
    return None


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", re.sub(r"[_\-/]", " ", text.lower()))
    out = [w for w in words if w not in _STOP and (len(w) >= 3 or any(c.isdigit() for c in w))]
    out += re.findall(r"[一-鿿]{2,}", text)
    return out


def entity_mismatch(entity: str, scope: str) -> bool:
    """True when the recomputed entity names something distinctive (not only generic words such as "project" or
    "cost") and none of it (no word, no CJK pair) appears in the scope text (statement, whole draft, question)."""
    toks = _tokens(entity or "")
    if not toks:
        return False
    low = re.sub(r"[_\-/]", " ", scope.lower())
    for t in toks:
        if re.fullmatch(r"[一-鿿]+", t):
            if any(t[i : i + 2] in scope for i in range(len(t) - 1)):
                return False
        elif t in low:
            return False
    return True


def _close(c: float, m: Mention, rel_tol: float, count_rel_tol: float) -> bool:
    d = m.value
    tol = count_rel_tol if m.kind == "count" else rel_tol
    if abs(c - d) <= tol * max(abs(c), abs(d)) + 1e-12:
        return True
    half = 0.5 * 10.0 ** (-m.decimals) * m.scale  # equal after rounding to the draft's written precision
    return abs(c - d) <= half * (1 + 1e-9)


def compare(
    m: Mention,
    placeholder: str,
    rec: Any,
    produced: list[str],
    *,
    rel_tol: float,
    count_rel_tol: float,
    years: set[int],
    quarters: set[int],
    scope: str,
    months: set[int] | None = None,
    unit_written: bool = True,
) -> dict:
    """Check one draft number against the verifier's entry: `outcome` match | mismatch | unverifiable, `reason`,
    and the `recomputed` entry (value normalised to base units, unit, period, entity, the verifier's evidence ids).

    `years`, `quarters`, `months`: the statement's period (its own, else its enclosing label's, else the question's);
    a recomputation over a period that is not inside it is a `period` mismatch (a July sub-bullet against a
    July-September total). `scope`: the statement, its enclosing labels and the question; a different value for an
    entity none of it names is an `entity` mismatch (a scope disagreement), not a `value` one. `unit_written=False`: the
    statement writes nothing after a plain number (`Region B: 5,120 [sql:...]`), so a recomputed money amount or
    percentage of the same value is a match with a note, not a unit mismatch (F_core: a correct table cell was removed
    for "plain number vs USD"; round 7: a list of `- 25` items under a "...Percent... values" lead-in removed for "plain
    number vs %"); `109 runs` against 109 USD stays a unit mismatch."""
    out = {"placeholder": placeholder, "draft": m.raw, "draft_value": m.value, "kind": m.kind, "unit": m.unit,
           "outcome": "unverifiable", "mismatch": None, "recomputed": None, "reason": ""}  # fmt: skip
    if not isinstance(rec, dict):
        out["reason"] = "the verifier returned no entry for this number"
        return out
    unit_text = str(rec.get("unit") or "")
    raw_value = rec.get("value")
    v, u = parse_value(raw_value, unit_text)
    listed = rec.get("evidence_ids") if isinstance(rec.get("evidence_ids"), list) else []
    listed = [str(i).strip().strip("[]【】").strip() for i in listed]
    ids = [i for i in dict.fromkeys(listed) if i in produced]
    if not ids and produced:
        ids = produced[-FALLBACK_IDS:]  # the verifier forgot to list them: its own tool results back the value
    period, entity = str(rec.get("period") or ""), str(rec.get("entity") or "")
    out["recomputed"] = {"value": v, "unit": unit_text, "period": period, "entity": entity, "evidence_ids": ids}
    if v is None:
        out["reason"] = "the verifier could not determine this number from the sources"
        return out
    if not ids:
        out["reason"] = "the verifier's value is not backed by any tool result of its own"
        return out
    out["outcome"], out["mismatch"] = "mismatch", "unit"
    conflict = _unit_conflict(m, u)
    unstated = conflict is not None and not unit_written and m.kind in ("count", "number") and not m.unit \
        and (bool(u.currency) or u.percent == "%")  # fmt: skip
    if conflict and not unstated:
        out["reason"] = conflict
        return out
    out["mismatch"] = "period"
    p_years, p_quarters = years_of(period), quarters_of(period)
    if years and p_years and not years & p_years:
        out["reason"] = (f"period: the statement covers {', '.join(map(str, sorted(years)))}, the recomputation "
                         f"{period}")  # fmt: skip
        return out
    if quarters and p_quarters and not quarters & p_quarters and (not years or not p_years or years & p_years):
        out["reason"] = (
            f"period: the statement covers Q{', Q'.join(map(str, sorted(quarters)))}, the recomputation {period}"
        )
        return out
    other_entity = entity_mismatch(entity, scope)
    candidates: list[tuple[float, str]] = [(v, "")]
    numeric_input = isinstance(raw_value, int | float) and not isinstance(raw_value, bool)
    if numeric_input and not u.explicit_scale and m.scale != 1.0:
        candidates.append((v * m.scale, "the verifier's value read at the statement's scale"))
    if m.kind == "percent" and u.percent is None:
        candidates.append((v * 100, "a fraction read as a percentage"))
    if not m.signed:
        candidates += [(abs(c), (note + "; " if note else "") + "sign given in words") for c, note in candidates
                       if c < 0]  # fmt: skip
    for c, note in candidates:
        if _close(c, m, rel_tol, count_rel_tol):
            if unstated:
                note = (note + "; " if note else "") + f"the statement writes no unit, the recomputation {u.currency or '%'}"
            if other_entity:  # same value and period: a lexical disagreement on the entity is only a note
                note = (note + "; " if note else "") + f"the recomputation names the entity {entity!r}"
            out["outcome"], out["mismatch"], out["reason"] = "match", None, note
            out["recomputed"]["value"] = c
            return out
    if unstated:  # another value: the unit disagreement is reported as before
        out["mismatch"], out["reason"] = "unit", conflict
        return out
    p_months = months_of(period)  # a different value over another span (a July line, a July-September total)
    if months and p_months and not p_months <= months:
        out["reason"] = (f"period: the statement covers {_month_names(months)}, the recomputation {period} "
                         f"(recomputed {fmt(v)}{' ' + unit_text if unit_text else ''}, the statement says {m.raw})")  # fmt: skip
        return out
    out["mismatch"] = "value"
    out["reason"] = f"value: recomputed {fmt(v)}{' ' + unit_text if unit_text else ''}, the statement says {m.raw}"
    if other_entity:
        out["mismatch"] = "entity"
        out["reason"] = f"entity: the recomputation is for {entity}, which the statement's scope does not name ("
        out["reason"] += f"recomputed {fmt(v)}{' ' + unit_text if unit_text else ''}, the statement says {m.raw})"
    return out


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _month_names(months: set[int]) -> str:
    return ", ".join(_MONTHS[m - 1] for m in sorted(months))


def agree(a: dict, b: dict, rel_tol: float) -> bool:
    """Two recomputations of one number agree: the same kind of mismatch and the same value (within `rel_tol`)."""
    ra, rb = a.get("recomputed") or {}, b.get("recomputed") or {}
    va, vb = ra.get("value"), rb.get("value")
    if a.get("mismatch") != b.get("mismatch") or va is None or vb is None:
        return False
    return abs(va - vb) <= rel_tol * max(abs(va), abs(vb)) + 1e-9


def replay_values(store: Store, ids: list[str]) -> list[float]:
    """The deterministic replay of a claim's cited results: the value of its one cited scalar result, else [].

    Only a claim that cites exactly one `sql:`/`calc:` id in the store, whose result is a single number (a calc, or a
    one-row one-number query result), is replayed: then its number is a quotation of that value. A claim citing a
    table of rows or several results may have derived its number from them (a sum of two months), so a cell that
    happens to equal a recomputed value says nothing. The ids are content hashes of query and result, so re-running the
    query on the same index gives the stored result; reading it is the replay. Nothing here goes to a model."""
    results = []
    for i in ids:
        if not i.startswith(("sql:", "calc:")):
            continue
        try:
            results.append(store.resolve(i))
        except (KeyError, ValueError):
            continue
    if len(results) != 1:
        return []
    ev = results[0]
    rows = ev.data.get("rows") or []
    cells = [ev.data.get("value")] if ev.kind == "calc" else (list(rows[0]) if len(rows) == 1 else [])
    out: list[float] = []
    for c in cells:
        if isinstance(c, bool) or c is None:
            continue
        if isinstance(c, int | float):
            out.append(float(c))
        elif isinstance(c, str):
            try:
                out.append(float(c.replace(",", "").strip()))
            except ValueError:
                continue
    return out if len(out) == 1 else []


def states(m: Mention, value: float, rel_tol: float, count_rel_tol: float) -> bool:
    """`value` (a recomputed value, a result cell) is the number `m` states: equal at `m`'s written precision, also
    read at its written scale (a cell of 40 for "$40K" in a "$<N1>K" statement)."""
    return _close(value, m, rel_tol, count_rel_tol) or (m.scale != 1.0 and _close(value * m.scale, m, rel_tol,
                                                                                     count_rel_tol))  # fmt: skip


def _cell_number(c: object) -> float | None:
    if isinstance(c, bool) or c is None:
        return None
    if isinstance(c, int | float):
        return float(c)
    try:
        return float(str(c).replace(",", "").strip())
    except ValueError:
        return None


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[一-鿿]", strip_citations(text).lower())


Row = tuple[list[float], list[str]]  # one result row: its numbers (numeric cells, numbers in text cells), its text cells


def result_rows(store: Store, evidence_id: str) -> list[Row]:
    """The rows of a cited `sql:` result with two or more rows (a ranked list read off one query result), else [] (a
    one-number result is the scalar replay's case, `replay_values`). Deterministic, no model sees anything."""
    if not evidence_id.startswith("sql:"):
        return []
    try:
        ev = store.resolve(evidence_id)
    except (KeyError, ValueError):
        return []
    rows = ev.data.get("rows") or []
    if len(rows) < 2:
        return []
    out: list[Row] = []
    for row in rows:
        numbers: list[float] = []
        texts: list[str] = []
        for c in row if isinstance(row, list | tuple) else []:
            v = _cell_number(c)
            if v is not None:
                numbers.append(v)
            elif isinstance(c, str) and c.strip():
                texts.append(c)
                numbers += [x.value for x in extract_mentions(c)]
        out.append((numbers, texts))
    return out


def quoted_rows(rows: list[Row], mentions: list[Mention], text: str, rel_tol: float, count_rel_tol: float) -> list[int]:
    """The indices of the rows that an entry of a list or table (`text`, asserting `mentions`) quotes: every asserted
    number is a distinct number of the row (a numeric cell, or a number written in a text cell such as "$40K -
    $60K"), and every text cell of the row is written in the entry (its words, case-insensitive). `- **34** (77
    employees)` quotes the row (34, 77); `Region A: 5,120` does not quote the row ("Region B", 5120)."""
    if not mentions:
        return []
    words = set(_words(text))
    out = []
    for r, (numbers, texts) in enumerate(rows):
        if not all(set(_words(t)) <= words for t in texts):
            continue
        free = list(numbers)
        for m in mentions:
            hit = next((k for k, v in enumerate(free) if states(m, v, rel_tol, count_rel_tol)), None)
            if hit is None:
                break
            free.pop(hit)
        else:
            out.append(r)
    return out


SCALE_SHIFTS = (1e3, 1e-3, 1e6, 1e-6, 1e9, 1e-9, 100.0, 0.01)


def scale_shifted(m: Mention, value: float, rel_tol: float, count_rel_tol: float) -> bool:
    """`value` equals the draft number `m` times 10^±3, 10^±6, 10^±9 or ×100/÷100: a unit or scale reading (a
    "USD k" cell of 7.5 for "$7,500", a fraction for a percentage), not evidence that the draft's value is wrong.
    Compared within `rel_tol` only (not the draft's written precision); a draft value of 0 is never scale-shifted
    (every value times a factor would be "within half a unit" of "$0", so a wrong 0 could never be confirmed)."""
    d = m.value
    if d == 0:
        return False
    return any(abs(value * f - d) <= rel_tol * max(abs(value * f), abs(d)) for f in SCALE_SHIFTS)


def replay_confirms(m: Mention, n: dict, values: list[float], rel_tol: float, count_rel_tol: float) -> bool:
    """The draft's own cited results contradict the draft number `m` and give the recomputed value: none of `values`
    equals `m` (at its written precision, also read at its written scale, or shifted by a power of ten / ×100), and one
    equals the recomputed value. A scale-shifted cell is left to agreement: replay and recompute read the same raw cell
    and share its unit blind spot."""
    rec = (n.get("recomputed") or {}).get("value")
    if rec is None or not values:
        return False
    if any(_close(v, m, rel_tol, count_rel_tol) or (m.scale != 1.0 and _close(v * m.scale, m, rel_tol, count_rel_tol))
           or scale_shifted(m, v, rel_tol, count_rel_tol) for v in values):  # fmt: skip
        return False
    return any(abs(v - rec) <= rel_tol * max(abs(v), abs(rec)) + 1e-9 for v in values)


# --- the verifier agent -----------------------------------------------------------------------------------------
def _entries(content: str | None) -> dict:
    data, _ = parse_arguments(clean_text(content))  # reasoning leaked as <think>…</think> does not void the JSON
    if not isinstance(data, dict):
        return {}
    inner = data.get("placeholders") if isinstance(data.get("placeholders"), dict) else data
    return {str(k).strip().strip("<>").upper(): v for k, v in inner.items()}


def recompute(
    question: str,
    statement: str,
    context: str,
    mentions: list[Mention],
    ctx: ToolContext,
    *,
    label: str,
    role_hints: list[str] | None = None,
    position: str = "",
) -> tuple[dict, list[str], list[dict], str | None]:
    """Run the verifier agent on the masked statement (`context`: the draft text allowed by `verify.draft_context`;
    `role_hints`: each placeholder's role from the statement's wording; `position`: the statement's place in its list
    or table, `position_note`). Returns (entries by placeholder name, evidence ids its own tool calls produced, its
    steps, error message or None). `LLMError` becomes the error message; `BudgetExceeded` propagates."""
    placeholders = placeholder_lines(mentions, role_hints)
    user = numeric_user(question, statement, placeholders, context, ctx.config.verify.draft_context, position)
    return _verifier_run(user, len(mentions), ctx, label)


def recompute_joint(
    question: str,
    parts: list[tuple[str, str, list[Mention], list[str]]],
    ctx: ToolContext,
    *,
    label: str,
) -> tuple[dict, list[str], list[dict], str | None]:
    """One verifier run for several statements of the same scope (`parts`: masked statement, draft context, mentions,
    role hints each). Placeholders are numbered across the statements (the second statement's `<N1>` is `<N{1 +
    len(first mentions)}>`); the entries come back under those names. The isolation is the same as `recompute`: every
    statement is masked, the verifier sees no draft number."""
    statements, contexts, mentions, hints, offset = [], [], [], [], 0
    for statement, context, ms, hs in parts:
        statements.append(renumber(statement, offset))
        contexts.append(context)
        mentions += ms
        hints += hs or [""] * len(ms)
        offset += len(ms)
    user = joint_user(question, statements, placeholder_lines(mentions, hints), contexts,
                      ctx.config.verify.draft_context)  # fmt: skip
    return _verifier_run(user, len(mentions), ctx, label)


def _verifier_run(user: str, count: int, ctx: ToolContext, label: str) -> tuple[dict, list[str], list[dict], str | None]:
    """The verifier's tool loop on task `user` with `count` placeholders, then its structured final answer."""
    names = [f"N{i}" for i in range(1, count + 1)]
    ctx = dataclasses.replace(ctx, config=loop_config(ctx.config))
    settings = ctx.config.verify
    tools = build_tools(ctx, set(VERIFIER_TOOLS))
    sources = cards_for_prompt(ctx.store, memory_overrides=False, memory=memory_active(ctx.config)).strip()
    messages = [
        {"role": "system", "content": NUMERIC_SYSTEM.replace("{sources}", sources or "(no sources ingested)")
                                    + tables_note(ctx.config)},
        {"role": "user", "content": user},
    ]  # fmt: skip
    steps: list[dict] = []
    try:
        loop = run_loop(messages, tools, ctx, int(ctx.config.limits["verifier_steps"]), role="verifier_num",
                        agent=label, component="verify:numeric")  # fmt: skip
        steps = loop.steps
        final = [*loop.messages, *([{"role": "assistant", "content": loop.text}] if loop.text else [])]
        final.append({"role": "user", "content": NUMERIC_JSON.format(names=", ".join(names))})
        res = ctx.llm.chat(
            "verifier_num",
            final,
            response_format=response_format(names),
            temperature=0,
            max_tokens=settings.max_tokens,
            component="verify:numeric",
            extra_body=thinking_kwargs(settings.json_thinking),
        )
    except LLMError as e:
        with ctx.lock:
            produced = list(ctx.evidence)
        return {}, produced, steps, f"verifier call failed: {e}"
    with ctx.lock:
        produced = list(ctx.evidence)
    entries = _entries(res.content)
    return entries, produced, steps, None if entries else "the verifier's final answer was not valid JSON"
