"""Answer verification (proposal 5.4, ALGORITHM §3.2 and H3): recompute every number, check every sentence.

`verify(question, answer_text, claims, ctx_factory) -> Verification`. Isolation by signature (SYSTEM_DESIGN §6): the
verifier gets the question, the draft answer (text and the cited ids of its claims) and `ctx_factory()`, which gives
a fresh `ToolContext` (store, index, config, LLM client, tracer) with an empty evidence log. It never receives agent
messages, reasoning or SQL; evidence shown to any model here is rendered without SQL (`text.render_evidence`).

Per claim:
- numbers (`claims.extract_mentions`, except numbers the question itself states with the same kind and unit) are
  recomputed by an isolated verifier agent (`numeric.recompute`) and compared (`numeric.compare`): `match | mismatch
  | unverifiable`. The verifier sees the statement with its units visible and a role hint per placeholder, and of the
  draft only what `verify.draft_context` allows (default `neighbors`: the claim's enclosing heading, label and parent
  bullet lines, a table row's header and the previous sentence, numbers hidden), so it is not anchored to the draft's
  reading of the question (ALGORITHM §6). The statement's period for `compare` is its own, else its enclosing
  label's, else the question's: a sub-bullet is a narrower scope than the question;
- the claim is checked against its cited evidence by the text verifier (`text.check_text`).

Correctness rules (E1 dev analysis, experiments/E1_first_dev/ANALYSIS.md §7):
- a missing citation is not a failure (F1): an uncited claim whose numbers all matched gets the verifier's ids that
  produced the match plus the ids of its own bullets or paragraph attached deterministically (no reviser call, no
  recheck; note `cited_by_verifier`); an uncited claim is otherwise text-checked against those ids, else the ids its
  list cites (sibling items, the lead-in line, the sentence right after the list: a draft often cites a whole list
  once), else the draft's ids, and gets them attached when they support it;
- only a confirmed contradiction changes the answer (F-core diagnosis, BIRD lists cut to their cited items): a claim
  is revised or removed only when a number mismatch is confirmed (agreement or replay; `single` only with
  `verify.require_agreement: false`) or the text check says the evidence `contradicted` it. A claim the check merely
  found no support for (`unsupported` / `partial`) stays in the answer with the inline flag "(could not be verified)",
  status `unchecked` (unless every number of it matched independently: then it stays unflagged);
- a numeric mismatch fails a claim only when confirmed (F2, `verify.require_agreement`): the draft's own cited
  `sql:`/`calc:` results give the recomputed value and not the draft's (`verify.replay`), or a second independent
  recompute agrees with the first (`verify.max_recomputes`). A second recompute that matches the draft makes the
  number a match; one that disagrees otherwise leaves it unconfirmed (`unverifiable`, the claim is kept). Only an
  agreed value mismatch tells the reviser to use the recomputed value;
- a `contradicted` text verdict is confirmed before it acts (`verify.text_guard`, freeze-8 R3/F1, `_Verifier._guard`):
  never on evidence the check saw cut; a comparison or superlative over a cited multi-row `sql:` result is decided by
  code over values the verifier extracts (`text.compare_claim`); anything else needs a second, independent text check
  that agrees. Unconfirmed, the claim is kept and flagged. A confirmed one still never rewrites a number the
  recomputation did not contradict: such a revision is refused and the draft claim kept flagged;
- a revision's numbers that it did not change keep their round-0 outcome (a recheck never overturns a match), and a
  revision that shares less than `verify.min_revision_overlap` of its content words with the original is rejected
  (F9): the claim keeps its round-0 result;
- the lead (the first claim) is never deleted: when it fails it is kept with the inline flag "(could not be
  verified)" and status `failed_kept`, or, with `verify.lead_failure: abstain` and agreeing recomputes contradicting
  it, the answer abstains. Re-assembly never promotes a label line to the first line;
- entries of a list or table (round 7: `- 1009 [sql:x]\n- 1051 [sql:x]` under "The 5 lowest incomes are:"; every
  item was recomputed as the list's first entry, two recomputes agreed, the items were removed or rewritten into
  copies of item 1): the recompute and the text check are told the entry's position ("item 2 of 5 of a list ... entry
  2 of that order, not entry 1"; it is part of the recompute cache key; entries never join a joint loop). On a
  claim's first check (never a revision's recheck), after the replay (which it never overrides), an entry whose
  masked statement is the same as another entry's (`alike`: its words, numbers hidden, are all in that entry) leaves a
  mismatch unconfirmed (`unverifiable`, kept, `other_entry_disputes`) when it is entry k > 1 and the recompute gives
  exactly an earlier such entry's numbers or the list's length. Otherwise agreement decides as for any claim: a value
  in no row, a value picked at the wrong rank, a misordered list are confirmed. An alike entry that quotes its own row
  of its cited multi-row `sql:` result at its place (row k for entry k, or rows that increase along the list:
  `_Verifier.quote`) has a `contradicted` text verdict only flag it. A revision of an entry into another entry's
  numbers (and no word of its own) is refused (`revisions_duplicate`): a named or labelled (not alike) entry is kept
  `unchecked` when the confirmed recomputed values are that entry's numbers (the recompute checked it); otherwise,
  and always for an alike entry, the revision counts as failed (round-0 result; removed after the last round);
- an entry of a list or table whose recomputation picked another row of its cited result tied with the entry's own
  row at the list's boundary (same other values; that row in no entry) is a match (`verify.tie_aware_lists`, freeze-8
  F6, `_Verifier._tied`): runs after the replay, before agreement, on a claim's first check;
- where a kept claim is flagged (`verify.flag_style`, freeze-8 F2): `footer` (default) leaves the sentence as drafted,
  records `revise.FLAG_NOTE` in its notes (its status says the rest) and appends one number-free "Verification
  notes:" line after the answer; `inline` writes "(could not be verified)" into the sentence (freeze-7);
- identical recomputes (the same masked statement, context and position) run once per answer
  (`verify.dedupe_recomputes`);
- with `verify.joint_max_statements` > 1 (default 1: off; a value swapped between two placeholders of one joint loop
  can pass as a match, and the joint loops run before every per-claim check), numeric claims of one scope (the same
  enclosing heading, label and parent lines: one section, list or table) are recomputed together in one verifier
  loop. The joint loop only pre-fills the
  per-statement recompute cache, with the statements whose every placeholder it determined from its own listed tool
  results; the rest get their own loop as before. Confirmation is unchanged: replay, and agreement rechecks that are
  one independent loop per claim (never cached, never joint).

A claim fails on a confirmed number mismatch or a `contradicted` text verdict. Failed claims get up to
`verify.max_revise_rounds` revision calls with the concrete discrepancy, each revision verified once more (a revision
is accepted only when nothing contradicts it and the text check does not find it unsupported); still failing ->
removed (the lead: `failed_kept`). Outcome per claim (`Claim.status`): `verified` (every number matched,
text supported), `unchecked` (nothing failed but something could not be checked: an unverifiable or unconfirmed
number, a text-verifier error, numbers beyond `verify.max_numeric_claims`; kept with a note, so a weak verifier does
not gut the answer), `revised`, `removed`, `failed_kept`. Limitation statements (what the sources lack,
`answer.is_limitation`) without any asserted number are not checked, revised or removed: they stay `unchecked` with
the note "limitation statement". A limitation statement with numbers ("The cost was $9,200 but August is not
recorded") is verified normally, except that its text verdict alone does not fail it (the caveat is not in the cited
evidence): its numbers decide. All claims removed -> abstain with reason `unverifiable`. `Verification.summary` gives
draft-vs-final claim counts (`QAResult.verification_summary`). Trace components: `verify` (whole stage),
`verify:numeric`, `verify:text`, `verify:revise`.
"""

from __future__ import annotations

import copy
import logging
import re
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from omnirag.agent import ToolContext
from omnirag.answer import Claim, cited_ids, is_limitation, parse_abstention
from omnirag.config import Config, ConfigError
from omnirag.trace import Tracer
from omnirag.verify.claims import (
    Mention,
    currencies_compatible,
    extract_mentions,
    mask,
    months_of,
    period_scope,
    roles,
    strip_citations,
)
from omnirag.verify.numeric import (
    agree,
    compare,
    fmt,
    position_note,
    quoted_rows,
    recompute,
    recompute_joint,
    replay_confirms,
    replay_values,
    result_rows,
    scale_shifted,
    states,
)
from omnirag.verify.revise import (
    ABSTAIN_TEXT,
    FLAG_NOTE,
    LEAD_ABSTAIN_TEXT,
    LEAD_FLAG,
    assemble,
    attach_ids,
    flag_text,
    footer,
    form_of,
    is_flagged,
    locate,
    revise_claim,
    revision_overlap,
)
from omnirag.verify.text import NOT_SUPPORTED, check_text, compare_claim, is_comparison, render_evidence

ROLES = ("verifier_num", "verifier_text", "answer")
FAILED_VERDICTS = ("contradicted",)  # the only text verdict that fails a claim (silent evidence only flags it)
MAX_REVISE_EVIDENCE = 12  # evidence ids shown to the reviser
UNVERIFIABLE = "unverifiable"
LIMITATION_NOTE = "limitation statement (what the data lacks): not checked, never revised or removed"
CITED_BY_VERIFIER = "cited_by_verifier"
FAILED_KEPT_NOTE = f"failed_kept: the lead sentence is never deleted; kept with the flag {LEAD_FLAG}"
FLAGGED_NOTE = (f"kept with the flag {LEAD_FLAG}: the check found no evidence for it and nothing contradicts it "
                "(only a confirmed contradiction removes or rewrites a claim)")  # fmt: skip
STATUSES = ("verified", "revised", "removed", "unchecked", "failed_kept")
DUPLICATE_NOTE = ("kept as drafted, unchecked: the revision would have restated another entry of its list or table "
                  "(a duplicate shows that the recomputation checked that other entry, not this one)")  # fmt: skip
PROTECTED_NOTE = ("kept as drafted and flagged: the confirmed text contradiction would have rewritten a number that the "
                  "independent recomputation did not contradict")  # fmt: skip
_BOLD = re.compile(r"(?:\*\*|__)[^*_\n]+(?:\*\*|__)\s*[:：]?")
_TABLE_SEP = re.compile(r"\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?")
_LIST_ITEM = re.compile(r"^(?:[-*+•]|\d{1,3}[.)])\s+")
_log = logging.getLogger(__name__)
_warned: set[tuple[str, str]] = set()


@dataclass
class Verification:
    answer: str  # the re-assembled answer (kept and revised claims), or the abstention
    claims: list[Claim]  # every claim of the draft in order, with status, notes and per-number results
    abstained: bool = False
    abstain_reason: str | None = None  # "unverifiable" when every claim was removed or the lead was contradicted
    steps: list[dict] = field(default_factory=list)  # verifier tool calls (agent "verifier[i]") and verify events
    skipped: str | None = None  # why nothing was checked (empty draft, abstention, no claims)
    error: str | None = None  # verification could not run (a configuration error): the draft is kept, unchecked
    warning: str | None = None  # e.g. the text verifier shares the answer model's family
    summary: dict = field(default_factory=dict)  # draft-vs-final claim counts (QAResult.verification_summary)

    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(STATUSES, 0)
        for c in self.claims:
            out[c.status] = out.get(c.status, 0) + 1
        return out


@dataclass
class _Check:
    """One verification pass over one claim text."""

    numbers: list[dict] = field(default_factory=list)
    verifier_ids: list[str] = field(default_factory=list)
    text: dict | None = None
    steps: list[dict] = field(default_factory=list)
    caveat: bool = False  # the sentence also states a limitation: its text verdict alone does not fail it
    borrowed: bool = False  # the text check used ids the claim does not cite itself (its list's or the draft's)
    attached: list[str] = field(default_factory=list)  # ids attached to an uncited claim (cited_by_verifier)

    @property
    def failed(self) -> bool:
        """A contradiction: a number mismatch that survived confirmation (an unconfirmed one is `unverifiable` by now)
        or the text verdict `contradicted`. Only a failed claim is revised or removed."""
        return any(n["outcome"] == "mismatch" for n in self.numbers) or (
            self.text is not None and self.text["verdict"] in FAILED_VERDICTS and not self.caveat
        )

    @property
    def unsupported(self) -> bool:
        """Not failed, but the text check found no support (`partial` / `unsupported`) and the numbers do not vouch
        for it (not all of them matched an independent recompute): the claim is kept with the inline flag."""
        vouched = bool(self.numbers) and all(n["outcome"] == "match" for n in self.numbers)
        verdict = (self.text or {}).get("verdict")
        return not self.failed and verdict in NOT_SUPPORTED and not self.caveat and not vouched

    @property
    def complete(self) -> bool:
        numbers = all(n["outcome"] == "match" for n in self.numbers)
        text = (self.text or {}).get("verdict") == "supported" or (self.text is None and bool(self.attached))
        return numbers and text

    @property
    def contradicted(self) -> bool:
        """A number is contradicted by agreeing evidence: two recomputes, or a recompute and the cited results."""
        return any(n["outcome"] == "mismatch" and n.get("confirmed") in ("agreement", "replay") for n in self.numbers)

    def matched_ids(self) -> list[str]:
        out: list[str] = []
        for n in self.numbers:
            if n["outcome"] == "match":
                out += [i for i in (n["recomputed"] or {}).get("evidence_ids", []) if i not in out]
        return out

    def problems(self) -> list[str]:
        """The concrete discrepancies for the reviser. Only a value mismatch confirmed by two agreeing recomputes (or
        by the claim's own cited results) tells it to use the recomputed value; a unit, period or entity (scope)
        mismatch tells it about the disagreement instead."""
        out = []
        for n in self.numbers:
            if n["outcome"] != "mismatch":
                continue
            r = n["recomputed"] or {}
            ids = " ".join(f"[{i}]" for i in r.get("evidence_ids", []))
            scope = "; ".join(f"{k}: {r[k]}" for k in ("period", "entity") if r.get(k))
            value = fmt(r["value"]) + (f" {r['unit']}" if r.get("unit") else "") if r.get("value") is not None else "?"
            found = value + (f" ({scope})" if scope else "") + (f" from {ids}" if ids else "")
            if n.get("mismatch") == "value" and n.get("confirmed") == "replay":
                own = " ".join(f"[{i}]" for i in n.get("replay_ids", []))
                out.append(f"{n['draft']} is not what the statement's own cited evidence {own} gives: it gives {value}, "
                           f"and an independent recomputation agrees ({n['reason']}). Correct the number to the value "
                           "the cited evidence gives, and cite it.")  # fmt: skip
            elif n.get("mismatch") == "value":
                agreed = " (two independent recomputations agree)" if n.get("confirmed") == "agreement" else ""
                out.append(f"{n['draft']} does not match the independent recomputation{agreed}: {found} "
                           f"({n['reason']}). Use the recomputed value if the evidence supports it, and cite that "
                           "evidence.")  # fmt: skip
            else:
                what = {"unit": "unit", "entity": "entity"}.get(n.get("mismatch"), "period")
                out.append(f"{n['draft']}: the statement's {what} does not match the independent recomputation "
                           f"({n['reason']}; it found {found}). Give the {what} the evidence supports, or drop the "
                           "number; do not move the recomputed value into a different scope.")  # fmt: skip
        t = self.text or {}
        if t.get("verdict") in (*FAILED_VERDICTS, *NOT_SUPPORTED):  # not-supported: context for a number failure
            line = ("the cited evidence contradicts the statement" if t["verdict"] in FAILED_VERDICTS
                    else f"the cited evidence does not fully support the statement ({t['verdict']})")  # fmt: skip
            line += f": {t['reason']}" if t.get("reason") else ""
            line += f' Evidence says: "{t["quote"]}"' if t.get("quote") else ""
            out.append(line)
        return out

    def notes(self) -> list[str]:
        out = []
        for n in self.numbers:
            if n["outcome"] == "match":
                if n["reason"]:
                    out.append(f"{n['draft']}: matches the recomputation ({n['reason']})")
            elif n["outcome"] == "mismatch":
                how = {"agreement": "two recomputations agree", "replay": "the cited results agree"}.get(
                    n.get("confirmed") or ""
                )
                out.append(f"{n['draft']}: mismatch ({n['reason']})" + (f"; confirmed: {how}" if how else ""))
            else:
                out.append(f"{n['draft']}: not recomputed ({n['reason']})")
        t = self.text or {}
        if t.get("verdict") and t["verdict"] != "supported":
            out.append(f"text check: {t['verdict']}" + (f" ({t['reason']})" if t.get("reason") else ""))
            if self.caveat and t["verdict"] in (*FAILED_VERDICTS, *NOT_SUPPORTED):
                out.append("not a failure: the sentence states a limitation, so its numbers decide")
        return out


def _check_roles(ctx: ToolContext) -> None:
    for role in ROLES:
        try:
            ctx.config.endpoint_for(role)
        except KeyError as e:
            raise ConfigError(f"verification needs role '{role}': {e.args[0]}") from None


def _family_warning(config: Config, role: str = "verifier_text", log: bool = True) -> str | None:
    """A warning when the text check's endpoint (role `role`) shares the answer model's family (proposal 5.4 asks for
    another model); logged once per endpoint pair and process, recorded on every verify span."""
    (a_name, a), (t_name, t) = config.endpoint_for("answer"), config.endpoint_for(role)
    if a.family != t.family:
        return None
    msg = (f"{role} ({t_name}) has the same model family as answer ({a_name}): {a.family}; "
           "the text check is not independent")  # fmt: skip
    if log and (a_name, t_name) not in _warned:
        _warned.add((a_name, t_name))
        _log.warning(msg)
    return msg


def _text_fallback_note(config: Config, role: str) -> str | None:
    """The fallback message when the text check runs on `role` instead of `verifier_text` (its key is unset); logged
    once per process (stderr for the CLI and eval)."""
    if role == "verifier_text":
        return None
    name, ep = config.endpoint_for("verifier_text")
    msg = (f"verifier_text ({name}) needs {ep.api_key_env}, which is not set: the text check uses role '{role}' "
           "(same model family, not independent)")  # fmt: skip
    if ("text_fallback", role) not in _warned:
        _warned.add(("text_fallback", role))
        _log.warning(msg)
    return msg


def _same_number(m: Mention, q: Mention) -> bool:
    if abs(m.value - q.value) > 1e-9 * max(1.0, abs(q.value)):
        return False
    if m.kind == "money" or q.kind == "money":
        return m.kind == q.kind and currencies_compatible(m.unit, q.unit)
    if m.kind == "percent" or q.kind == "percent":
        return m.kind == q.kind and m.unit == q.unit
    return m.unit == q.unit  # counts and plain numbers ("3" and "3.0")


def _given(mentions: list[Mention], question: str) -> list[Mention]:
    """The mentions the claim asserts: a number the question itself states with the same kind and unit (a threshold,
    a scope) is not recomputed; "top 3" in the question does not exempt "$3"."""
    asked = extract_mentions(question)
    return [m for m in mentions if not any(_same_number(m, q) for q in asked)]


def _unchanged(mentions: list[Mention], prior: list[dict]) -> dict[int, dict]:
    """Mentions of a revision that a round-0 result covers (same value, kind and unit, each result used once): their
    index -> a copy of that result (a recheck does not recompute them, so it cannot overturn a round-0 match)."""
    out: dict[int, dict] = {}
    used: set[int] = set()
    for k, m in enumerate(mentions):
        for j, n in enumerate(prior):
            if j in used or n.get("kind") != m.kind:
                continue
            same_unit = currencies_compatible(n.get("unit", ""), m.unit) if m.kind == "money" else n.get("unit") == m.unit
            if same_unit and abs(n["draft_value"] - m.value) <= 1e-9 * max(1.0, abs(m.value)):
                kept = copy.deepcopy(n)
                kept["draft"], kept["kept_from_round_0"] = m.raw, True
                out[k] = kept
                used.add(j)
                break
    return out


_AFTER_NUMBER = re.compile(r"\s*(?:\*\*|__)?\s*(?:[A-Za-z\u4e00-\u9fff]|\()")


def _unit_written(text: str, m: Mention) -> bool:
    """Whether a word follows the number in the claim (`109 runs`, `3 GPUs`): its unit. A plain number at the end of a
    clause or before a citation (`Region B: 5,120 [sql:...]`) states none."""
    return bool(_AFTER_NUMBER.match(text, m.end))


def _parallel(tracer: Tracer, fn: Callable, items: list, workers: int) -> list:
    if workers <= 1 or len(items) <= 1:
        return [fn(*it) for it in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        futures = [tracer.submit(pool, fn, *it) for it in items]
    return [f.result() for f in futures]


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _heading_line(s: str) -> bool:
    """A heading (`#`, whole-line bold) or a label line ending in ':' (stripped `s`; citations allowed)."""
    return s.startswith("#") or bool(_BOLD.fullmatch(s)) or (s.endswith((":", "：")) and not s.startswith("|"))


def _enclosing(answer: str, pos: int) -> list[str]:
    """The lines that set the scope of the claim at `pos`, outermost first: the nearest heading or label line above,
    the list items it is nested under and the paragraph line its list hangs from. Lines with citations count too (a
    sub-bullet under `**July 2026 (11 runs):** $1,940.95 [calc:...]` is about July)."""
    above = answer[:pos].split("\n")
    own = above[-1]
    level, in_item = _indent(own), bool(_LIST_ITEM.match(own.strip()))
    out: list[str] = []
    for line in reversed(above[:-1]):
        s = line.strip()
        if not s or s.startswith("|"):
            continue
        if _heading_line(s):
            out.append(s)
            break
        ind, item = _indent(line), bool(_LIST_ITEM.match(s))
        if ind < level:
            out.append(s)
            level, in_item = ind, item
        elif in_item and not item and ind <= level:
            out.append(s)
            level, in_item = ind, False
    return [_LIST_ITEM.sub("", x.lstrip("#").strip()) for x in reversed(out)]


def _owned_lines(lines: list[str], k: int) -> list[int]:
    """Line `k` and the lines it owns: an item's deeper-indented children; a paragraph's following list (with its
    children), up to the next heading, paragraph or table."""
    base = lines[k]
    ind, item = _indent(base), bool(_LIST_ITEM.match(base.strip()))
    out = [k]
    for j in range(k + 1, len(lines)):
        s = lines[j].strip()
        if not s:
            continue
        child = _indent(lines[j]) > ind
        if not (child or (not item and _LIST_ITEM.match(s) and not _heading_line(s))):
            break
        out.append(j)
    return out


def _list_lines(lines: list[str], k: int) -> list[int]:
    """For a list item at line `k`: its sibling items (and their children), the line the list hangs from (a lead-in
    paragraph or label, or the parent item of a nested list) and the paragraph right after the list (not a heading or
    label line, which starts the next section). A draft often cites a whole list once, on its last item or in the
    sentence after it ("- A\n- B\n\nThese are the only two [sql:...]"), so an uncited item is checked against those
    ids. [] for a line that is not a list item."""
    if not _LIST_ITEM.match(lines[k].strip()):
        return []
    ind = _indent(lines[k])
    out: list[int] = []
    for step in (-1, 1):
        j = k + step
        while 0 <= j < len(lines):
            s = lines[j].strip()
            if not s:
                j += step
                continue
            if _indent(lines[j]) > ind or (_indent(lines[j]) == ind and _LIST_ITEM.match(s)):
                out.append(j)  # a sibling item or a child of one
                j += step
                continue
            if _LIST_ITEM.match(s):
                if step < 0 and _indent(lines[j]) < ind:
                    out.append(j)  # the parent item of a nested list
                break
            if not (s.startswith(("|", "#")) or (step > 0 and _heading_line(s))):
                out.append(j)  # the lead-in line above, the sentence after the list below
            break
    return sorted(out)


def _group_lines(lines: list[str], k: int) -> tuple[str, list[int], list[int], str] | None:
    """For a list item or table data row at line `k`: (`list` | `table`, the item lines of its list or the data rows of
    its table in order, the lines whose citations the group shares, the lead line: the list's lead-in or parent line,
    the table's header). None for any other line or a group of one."""
    s = lines[k].strip()
    if _LIST_ITEM.match(s):
        ind = _indent(lines[k])
        around = _list_lines(lines, k)
        items = sorted([j for j in around if _indent(lines[j]) == ind and _LIST_ITEM.match(lines[j].strip())] + [k])
        lead = next((lines[j].strip() for j in around if j < items[0]), "")
        return ("list", items, sorted({*around, k}), lead) if len(items) > 1 else None
    if "|" not in s:
        return None
    piped = s.startswith("|")  # a table without outer pipes (`a | b`) counts only under its separator row

    def row(j: int) -> bool:
        t = lines[j].strip()
        return t.startswith("|") if piped else "|" in t

    a, b = k, k
    while a > 0 and row(a - 1):
        a -= 1
    while b + 1 < len(lines) and row(b + 1):
        b += 1
    rows, header = list(range(a, b + 1)), ""
    if len(rows) >= 2 and _TABLE_SEP.fullmatch(lines[rows[1]].strip()):
        header, rows = lines[rows[0]].strip(), rows[2:]
    elif not piped:
        return None
    if k not in rows or len(rows) < 2:
        return None
    after = next((j for j in range(b + 1, len(lines)) if lines[j].strip()), None)
    shared = rows + ([after] if after is not None and not _heading_line(lines[after].strip()) else [])
    return "table", rows, shared, header


def _item_text(line: str) -> str:
    """A list item or table row line without its marker or outer pipes."""
    s = line.strip()
    return _LIST_ITEM.sub("", s) if _LIST_ITEM.match(s) else s.strip("|").strip()


@dataclass
class _Group:
    """The list or table (two or more entries) that one claim is an entry of."""

    kind: str  # list | table
    position: int  # 1-based, in the answer's order
    size: int
    lead: str  # the lead-in line (or parent item) of a list, the header row of a table; citations removed
    others: list[tuple[int, list[Mention], set[str], str]]  # the other entries: (position, asserted numbers, `words`,
    # text without marker)
    ids: list[str]  # ids cited by the entries, the lead-in line and the line after the list or table

    @property
    def what(self) -> str:
        return "item" if self.kind == "list" else "row"

    @property
    def where(self) -> str:
        return self.kind

    def note(self) -> str:
        """The position line of the numeric verifier (numbers of the lead line are not shown to it)."""
        return position_note(self.what, self.position, self.size, self.where)

    def text_note(self) -> str:
        """The position line of the text check (which sees the claim's numbers anyway)."""
        lead = f' introduced by "{self.lead}"' if self.lead else ""
        return f"it is {self.what} {self.position} of {self.size} of a {self.where} in the answer{lead}."


def _same_values(a: list[Mention], b: list[Mention]) -> bool:
    return len(a) == len(b) and all(abs(x.value - y.value) <= 1e-9 * max(1.0, abs(y.value)) for x, y in zip(a, b))


def _unconfirm(n: dict, why: str) -> None:
    """Turn a mismatch into an unconfirmed one (`unverifiable`, the claim is kept) for reason `why`."""
    n["unconfirmed"], n["outcome"], n["mismatch"] = n["mismatch"], "unverifiable", None
    n["reason"] = f"unconfirmed mismatch ({n['reason']}); {why}"
    n["other_entry"] = True


@dataclass
class _Quote:
    """The row of a cited multi-row result that an entry of a list or table quotes, at its place in the list."""

    evidence_id: str
    row: int  # 0-based index of the quoted row


def _table_header(answer: str, pos: int) -> str:
    block = []
    for line in reversed(answer[:pos].split("\n")[:-1]):
        if not line.strip().startswith("|"):
            break
        block.append(line.strip())
    block.reverse()
    return block[0] if len(block) >= 2 and _TABLE_SEP.fullmatch(block[1]) else ""


def _key(*parts: str) -> str:
    """A normalised cache key: lower case, no markdown emphasis, punctuation runs and whitespace collapsed."""
    out = []
    for p in parts:
        t = re.sub(r"\*\*|__|`", "", p.lower())
        out.append(re.sub(r"\s+", " ", re.sub(r"[.,;:!?。，；：！？]+(?=\s|$)", "", t)).strip())
    return "\x1f".join(out)


class _Verifier:
    def __init__(self, question: str, ctx_factory: Callable[[], ToolContext], probe: ToolContext, context: str = ""):
        self.given = question  # numbers stated here are not recomputed (the current question only)
        self.question = question + context  # what the verifier models see: the question and the earlier user turns
        self.ctx_factory = ctx_factory
        self.tracer = probe.tracer
        self.store = probe.store
        self.settings = probe.config.verify
        self.contexts: list[str] = []
        self.enclosing: list[list[str]] = []
        self.context_ids: list[list[str]] = []
        self.nearby_ids: list[list[str]] = []  # an uncited claim's text-check ids beyond its own lines
        self.groups: list[_Group | None] = []  # the list or table each claim is an entry of
        self.scope_text = self.question
        self._cache: dict[str, tuple[dict, list[str]]] = {}
        self._lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self.stats: Counter = Counter()
        self.text_role = "verifier_text"  # the role of the text check (the fallback role without verifier_text's key)

    def count(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.stats[key] += n

    def hide(self, text: str) -> str:
        """`text` with every asserted number replaced by `<#>` and no citations."""
        return mask(text, _given(extract_mentions(text), self.given), other="<#>")

    def set_draft(self, answer: str, claims: list[Claim], spans: list[tuple[int, int] | None]) -> None:
        """Per claim: the draft context for the numeric verifier (`verify.draft_context`), the enclosing lines (period
        and entity scope for `compare`, never sent with numbers), the ids cited by its own bullets or paragraph
        (attached when it cites nothing and the verifier confirms it) and, for the text check of an uncited claim
        whose own lines cite nothing, the ids its list cites, else the draft's first `verify.max_attached_ids` ids."""
        self.scope_text = strip_citations(answer) + "\n" + self.question
        mode = self.settings.draft_context
        lines = answer.split("\n")
        starts, pos = [], 0
        for line in lines:
            starts.append(pos)
            pos += len(line) + 1
        draft_ids = list(dict.fromkeys(i for c in claims for i in c.evidence_ids))[: self.settings.max_attached_ids]
        for i, span in enumerate(spans):
            enclosing = _enclosing(answer, span[0]) if span is not None else []
            self.enclosing.append(enclosing)
            if span is None:
                self.context_ids.append([])
                self.nearby_ids.append(draft_ids)
                self.groups.append(None)
            else:
                k = max(j for j, s in enumerate(starts) if s <= span[0])
                self.context_ids.append(cited_ids("\n".join(lines[j] for j in _owned_lines(lines, k))))
                listed = cited_ids("\n".join(lines[j] for j in _list_lines(lines, k)))
                self.nearby_ids.append(listed or draft_ids)
                self.groups.append(self._group(lines, k))
            if mode == "full":
                self.contexts.append(self.hide(answer))
                continue
            if mode == "none":
                self.contexts.append("")
                continue
            parts = list(enclosing)
            parts += [_table_header(answer, span[0])] if span is not None and form_of(answer, span) == "row" else []
            prev = claims[i - 1].text if i > 0 else ""
            if prev and not any(strip_citations(prev) in strip_citations(p) for p in enclosing):
                parts.append(prev)
            self.contexts.append("\n".join(self.hide(p) for p in parts if p.strip()))

    def _group(self, lines: list[str], k: int) -> _Group | None:
        found = _group_lines(lines, k)
        if found is None:
            return None
        kind, items, shared, lead = found
        others = [(p, _given(extract_mentions(_item_text(lines[j])), self.given), self.words(_item_text(lines[j])),
                   _item_text(lines[j])) for p, j in enumerate(items, 1) if j != k]  # fmt: skip
        return _Group(kind, items.index(k) + 1, len(items), strip_citations(lead), others,
                      cited_ids("\n".join(lines[j] for j in shared)))  # fmt: skip

    def words(self, text: str) -> set[str]:
        """The words of `text` as the numeric verifier sees it (asserted numbers hidden, dates and labels kept)."""
        return set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", self.hide(text).lower()))

    def group(self, index: int) -> _Group | None:
        return self.groups[index] if index < len(self.groups) else None

    def scope(self, index: int, text: str) -> tuple[set[int], set[int], set[int], str]:
        """(years, quarters, months, entity scope text) of a claim: the period of the first of the claim, its
        enclosing lines (nearest first) and the question that names one; the entity scope is the claim, its enclosing
        lines and the question."""
        enclosing = self.enclosing[index] if index < len(self.enclosing) else []
        layers = [strip_citations(text), *(strip_citations(x) for x in reversed(enclosing)), self.question]
        years: set[int] = set()
        quarters: set[int] = set()
        months: set[int] = set()
        for layer in layers:
            years, quarters = period_scope(layer)
            months = months_of(layer)
            if years or quarters or months:
                break
        return years, quarters, months, "\n".join(layers)

    def _run(self, statement: str, context: str, mentions: list[Mention], hints: list[str],
             label: str, position: str = "") -> tuple[dict, list[str], list[dict], str | None]:  # fmt: skip
        self.count("recomputes")
        return recompute(self.question, statement, context, mentions, self.ctx_factory(), label=label,
                         role_hints=hints, position=position)  # fmt: skip

    @staticmethod
    def _cache_key(statement: str, context: str, mentions: list[Mention], hints: list[str], position: str = "") -> str:
        """The masked statement, its context, position (two items of one list are different statements even when
        both read `<N1>`), role hints and the placeholders' kinds and units."""
        return _key(statement, context, *([position] if position else []), *hints, *(m.kind + m.unit for m in mentions))

    def _forget(self, key: str) -> None:
        """Drop a cached recompute that later recomputes disputed (a recheck of the same statement starts fresh)."""
        with self._lock:
            self._cache.pop(key, None)

    def _recompute(self, statement: str, context: str, mentions: list[Mention], hints: list[str], label: str,
                   *, cached: bool, position: str = "") -> tuple[dict, list[str], list[dict], str | None]:  # fmt: skip
        """One recompute; with `cached` (and `verify.dedupe_recomputes`) the same masked statement, context, position
        and hints are recomputed once per answer. Agreement rechecks are never cached (they must be independent)."""
        if not (cached and self.settings.dedupe_recomputes):
            return self._run(statement, context, mentions, hints, label, position)
        key = self._cache_key(statement, context, mentions, hints, position)
        with self._lock:
            lock = self._key_locks.setdefault(key, threading.Lock())
        with lock:
            if key in self._cache:
                self.count("cached_recomputes")
                entries, produced = self._cache[key]
                return copy.deepcopy(entries), list(produced), [{"agent": "verify", "event": "recompute_cached",
                                                                  "label": label}], None  # fmt: skip
            entries, produced, steps, error = self._run(statement, context, mentions, hints, label, position)
            if error is None:
                self._cache[key] = (copy.deepcopy(entries), list(produced))
            return entries, produced, steps, error

    def prefetch(self, items: list[tuple[int, str]]) -> list[dict]:
        """Joint recomputes for `items` (index, claim text of the claims that will be recomputed): the claims are
        grouped by their enclosing lines (one section, list or table), each group cut into batches of at most
        `verify.joint_max_statements`, and each batch of two or more distinct statements runs one verifier loop whose
        values pre-fill the recompute cache. Returns the loops' steps."""
        cap = self.settings.joint_max_statements
        if cap <= 1 or not self.settings.dedupe_recomputes:
            return []
        groups: dict[str, list[tuple]] = {}
        seen: set[str] = set()
        for i, text in items:
            mentions = _given(extract_mentions(text), self.given)
            if not mentions:
                continue
            statement = mask(text, mentions, keep_units=True, hidden=[])
            context = self.contexts[i] if i < len(self.contexts) else ""
            hints = roles(text, mentions)
            if self.group(i) is not None:
                continue  # an entry of a list or table: its own loop, told its position (a joint loop is not)
            key = self._cache_key(statement, context, mentions, hints)
            if key in seen:
                continue  # the same statement again: its own cached recompute serves both
            seen.add(key)
            enclosing = self.enclosing[i] if i < len(self.enclosing) else []
            scope = _key(*enclosing) if enclosing else f"\x00claim{i}"  # top-level sentences share no section
            groups.setdefault(scope, []).append((i, statement, context, mentions, hints, key))
        batches = [g[k : k + cap] for g in groups.values() for k in range(0, len(g), cap)]
        batches = [(b,) for b in batches if len(b) > 1]
        return [step for steps in _parallel(self.tracer, self._joint, batches, self.settings.max_parallel)
                for step in steps]  # fmt: skip

    def _joint(self, batch: list[tuple]) -> list[dict]:
        """One joint verifier loop for `batch`; caches each statement whose every placeholder got a value backed by an
        evidence id the loop itself produced (no fallback ids: a joint loop's ids must be attributable)."""
        label = "verifier[" + ",".join(str(b[0]) for b in batch) + "]"
        self.count("recomputes")
        self.count("joint_recomputes")
        with self.tracer.span("verify:numeric", "step", name=f"joint{label[8:]}",
                              input={"statements": [b[1] for b in batch]}) as span:  # fmt: skip
            entries, produced, steps, error = recompute_joint(
                self.question, [(b[1], b[2], b[3], b[4]) for b in batch], self.ctx_factory(), label=label
            )
            cached = []
            offset = 0
            for i, _, _, mentions, _, key in batch:
                names = [f"N{k}" for k in range(offset + 1, offset + len(mentions) + 1)]
                offset += len(mentions)
                if error:
                    continue
                sub = {f"N{k}": entries.get(n) for k, n in enumerate(names, 1)}
                if not all(_backed(e, produced) for e in sub.values()):
                    continue  # left to its own loop
                with self._lock:
                    self._cache.setdefault(key, (copy.deepcopy(sub), list(produced)))
                cached.append(i)
            self.count("joint_statements", len(cached))
            span.set_output({"cached_claims": cached, "error": error})
        return [*steps, {"agent": "verify", "event": "joint_recompute", "claims": [b[0] for b in batch],
                         "cached": cached}]  # fmt: skip

    def alike(self, index: int, text: str) -> list[tuple[int, list[Mention]]]:
        """The other entries of the claim's list or table that its masked statement cannot tell apart from it: its
        words, numbers hidden, are all in that entry (`**<#>** (<#> employees)` beside `**<#>** (<#> employees)`; not
        `Region C: <#> runs` beside `Region B: <#> runs`, nor `2024-07 | <#>` beside `2024-06 | <#>`)."""
        g = self.group(index)
        if g is None:
            return []
        words = self.words(text)
        return [(pos, numbers) for pos, numbers, other, _ in g.others if words <= other]

    def quote(self, index: int, text: str, mentions: list[Mention], evidence_ids: list[str]) -> _Quote | None:
        """The row of its own cited multi-row `sql:` result (or, when it cites nothing, its list's) that an entry
        quotes at its place: the row at its position (row k for entry k), or any row it quotes when the quoted rows of
        all the entries of its list strictly increase in the list's order (a list that skips rows of the result, or a
        result with repeated values). An entry that quotes a row out of order (a misordered list, a value picked at
        the wrong rank) quotes nothing here."""
        g = self.group(index)
        if g is None or not mentions:
            return None
        s = self.settings
        own = [i for i in evidence_ids if i.startswith("sql:")]
        for i in own or ([] if evidence_ids else g.ids):
            rows = result_rows(self.store, i)
            mine = quoted_rows(rows, mentions, text, s.rel_tol, s.count_rel_tol)
            if not mine:
                continue
            if g.position - 1 in mine:
                return _Quote(i, g.position - 1)
            entries = sorted([(g.position, mine)] + [(pos, quoted_rows(rows, ms, t, s.rel_tol, s.count_rel_tol))
                                                     for pos, ms, _, t in g.others if ms])  # fmt: skip
            last, at = -1, None
            for pos, found in entries:
                nxt = min((r for r in found if r > last), default=None)
                if nxt is None:
                    break
                last, at = nxt, nxt if pos == g.position else at
            else:
                return _Quote(i, at)
        return None

    def _tied(self, index: int, text: str, todo: list[Mention], k: int, n: dict, evidence_ids: list[str]) -> str | None:
        """Why number `k` of an entry of a list or table counts as a match although the recomputation gave another
        value (freeze-8 F6, B7 DataBench-031: item "36 (69 employees)" removed because both recomputes picked 31, also
        at 69 employees), else None. Deterministic, over the entry's cited multi-row `sql:` result (or its list's when
        it cites nothing): the entry quotes row r; another row r' holds the recomputed value where r holds the draft's
        and has the same other numbers (a tie); r' is quoted by no entry of the list (the tie is at the boundary: the
        list took one of the tied rows); and r has the same other numbers as the list's last entry's row."""
        g = self.group(index)
        v = (n.get("recomputed") or {}).get("value")
        if g is None or n.get("mismatch") not in ("value", "entity") or v is None:
            return None
        s = self.settings
        own = [i for i in evidence_ids if i.startswith("sql:")]
        last = next(((ms, t) for pos, ms, _, t in g.others if pos == g.size), None)

        def rest(row: list[float], value: float) -> list[float] | None:
            nums = list(row)
            hit = next((j for j, x in enumerate(nums) if abs(x - value) <= 1e-9 * max(1.0, abs(value))), None)
            return None if hit is None else sorted(nums[:hit] + nums[hit + 1 :])

        for i in own or ([] if evidence_ids else [x for x in g.ids if x.startswith("sql:")]):
            rows = result_rows(self.store, i)
            mine = quoted_rows(rows, todo, text, s.rel_tol, s.count_rel_tol)
            if not mine:
                continue
            taken = {r for _, ms, _, t in g.others if ms for r in quoted_rows(rows, ms, t, s.rel_tol, s.count_rel_tol)}
            cell = next((c for c in rows[mine[0]][0] if states(todo[k], c, s.rel_tol, s.count_rel_tol)), None)
            key = rest(rows[mine[0]][0], cell) if cell is not None else None
            if not key:
                continue  # no other value to tie on (a one-number row): another row is simply another value
            if last is not None:
                last_rows = quoted_rows(rows, last[0], last[1], s.rel_tol, s.count_rel_tol)
                if not last_rows or not any(
                        sorted(rows[r][0]) == sorted([*key, c]) for r in last_rows for c in rows[r][0]):  # fmt: skip
                    continue  # the entry does not tie with the list's last entry: not at the boundary
            for r, (nums, _) in enumerate(rows):
                if r in mine or r in taken:
                    continue
                if rest(nums, v) == key:
                    return (f"tied at the {g.where}'s boundary: row {r + 1} of [{i}] gives {fmt(v)} with the same "
                            f"other values as this {g.what}'s row {mine[0] + 1}; either tied row is a right answer")  # fmt: skip
        return None

    def _other_entry(self, index: int, text: str, todo: list[Mention], results: list[dict],
                     open_: list[int]) -> dict[int, str]:  # fmt: skip
        """The mismatches (index into `todo` -> reason) of an entry of a list or table that are left unconfirmed
        because its recomputation most likely checked another entry (round 7: every item of a ranked list recomputed
        as its first entry, or as the list's length). Runs after the replay (it never overrides a replay
        confirmation), on the first check of a claim only (never on a revision's recheck), and only for an entry that
        its masked statement cannot tell apart from another entry (`alike`): entry k > 1 whose recomputation gives
        exactly the numbers of an earlier such entry, or the list's length (every open mismatch). Anything else goes to
        agreement as any claim: a value in no row of the cited result, a value picked at the wrong rank, a misordered
        list (its first wrong entry), a later entry's value."""
        g = self.group(index)
        alike = self.alike(index, text)
        if g is None or not alike or not open_:
            return {}
        s = self.settings
        found = [(n.get("recomputed") or {}).get("value") for n in results]
        if g.position > 1 and any(v is not None for v in found):
            for pos, numbers in alike:
                if pos < g.position and len(numbers) == len(todo) and all(
                        v is None or states(m, v, s.rel_tol, s.count_rel_tol) for v, m in zip(found, numbers, strict=True)):  # fmt: skip
                    why = (f"the recomputation gives the number(s) that {g.what} {pos} of the {g.where} states: it "
                           "checked that entry, not this one")  # fmt: skip
                    return dict.fromkeys(open_, why)
            if all(v is None or abs(v - g.size) < 1e-9 for v in found):
                why = f"the recomputation gives the number of entries of the {g.where} ({g.size}), not this entry"
                return dict.fromkeys(open_, why)
        return {}

    def _numbers(self, index: int, text: str, todo: list[Mention], hidden: list[Mention], evidence_ids: list[str],
                 numeric: bool, label: str, chk: _Check, first: bool = True) -> list[dict]:  # fmt: skip
        """Recompute and compare `todo` (the other mentions in `hidden` are shown as `<#>`), then confirm each
        mismatch (replay of the cited results, further independent recomputes). On a claim's `first` check, the
        mismatches of an entry of a list or table that the recomputation most likely took for another entry are left
        unconfirmed after the replay (`_other_entry`)."""
        if not todo:
            return []
        s = self.settings
        names = [f"N{i}" for i in range(1, len(todo) + 1)]
        statement = mask(text, todo, keep_units=True, hidden=hidden)
        hints = roles(text, todo)
        context = self.contexts[index] if index < len(self.contexts) else ""
        g = self.group(index)
        position = g.note() if g is not None else ""
        years, quarters, months, scope = self.scope(index, text)

        def judge(entries: dict, produced: list[str], error: str | None) -> list[dict]:
            out = []
            for name, m in zip(names, todo, strict=True):
                n = compare(m, name, entries.get(name), produced, rel_tol=s.rel_tol, count_rel_tol=s.count_rel_tol,
                            years=years, quarters=quarters, months=months, scope=scope,
                            unit_written=_unit_written(text, m))  # fmt: skip
                if n["outcome"] == "unverifiable" and error:
                    n["reason"] = error
                out.append(n)
            return out

        if numeric:
            entries, produced, steps, error = self._recompute(statement, context, todo, hints, label, cached=True,
                                                              position=position)  # fmt: skip
            chk.steps += steps
        else:
            entries, produced, error = {}, [], "beyond verify.max_numeric_claims"
        results = judge(entries, produced, error)
        open_ = [k for k, n in enumerate(results) if n["outcome"] == "mismatch"]
        disputed = False  # a later recompute overruled the first one (cached for rechecks of this statement)
        if open_ and s.require_agreement and s.replay:
            values = replay_values(self.store, evidence_ids)
            for k in list(open_):
                n = results[k]
                if n["mismatch"] == "value" and replay_confirms(todo[k], n, values, s.rel_tol, s.count_rel_tol):
                    n["confirmed"] = "replay"
                    n["replay_ids"] = [i for i in evidence_ids if i.startswith(("sql:", "calc:"))]
                    open_.remove(k)
                    self.count("confirmed_by_replay")
        if open_ and first and s.tie_aware_lists:  # F6: a row tied with the entry's own at the list boundary
            for k in list(open_):
                why = self._tied(index, text, todo, k, results[k], evidence_ids)
                if why:
                    n = results[k]
                    n["tied"], n["outcome"], n["mismatch"] = n["mismatch"], "match", None
                    n["reason"] = f"{why} (the recomputation: {n['reason']})"
                    open_.remove(k)
                    self.count("tied_entries")
        whys = self._other_entry(index, text, todo, results, open_) if first and open_ else {}
        for k, why in whys.items():  # never a replay-confirmed one; no further recompute for these
            _unconfirm(results[k], why)
            open_.remove(k)
        if whys:
            disputed = True
            self.count("other_entry_disputes")
        if open_ and not s.require_agreement:
            for k in open_:
                results[k]["confirmed"] = "single"
            return results

        def shifted(k: int, n: dict) -> bool:  # a recomputed value a power of ten (or x100) off the draft: a unit reading
            value = (n.get("recomputed") or {}).get("value")
            return value is not None and scale_shifted(todo[k], value, s.rel_tol, s.count_rel_tol)

        seen: dict[int, list[dict]] = {k: [results[k]] for k in open_}  # every mismatching recompute of number k
        tiebreak_ok = first and (index == 0 or s.tiebreak_scope == "all")  # F3: tie-breaks on a claim's first check
        round_ = 2
        while open_ and numeric and round_ <= s.max_recomputes:
            tiebreak = round_ >= 3
            todo_k = [k for k in open_ if len(seen[k]) >= 2] if tiebreak else list(open_)  # two values that disagree
            if tiebreak and (not tiebreak_ok or not todo_k):
                break
            entries2, produced2, steps2, error2 = self._recompute(statement, context, todo, hints,
                                                                  f"{label}.{round_}", cached=False,
                                                                  position=position)  # fmt: skip
            chk.steps += steps2
            again = judge(entries2, produced2, error2)
            if tiebreak:
                self.count("tiebreak_recomputes")
            for k in todo_k:
                first, new = results[k], again[k]
                first.setdefault("rechecks", []).append({"outcome": new["outcome"], "mismatch": new["mismatch"],
                                                         "recomputed": new["recomputed"]})  # fmt: skip
                if new["outcome"] == "match" and tiebreak:  # draft, X, Y: one vote each, no majority
                    first["tiebreak"] = "no majority: the tie-break recomputation matched the draft"
                    continue
                if new["outcome"] == "match":
                    note = f"a later recomputation matched (the first disagreed: {first['reason']})"
                    new["reason"] = f"{new['reason']}; {note}" if new["reason"] else note
                    earlier = {"outcome": first["outcome"], "mismatch": first["mismatch"], "recomputed": first["recomputed"]}
                    new["rechecks"], new["matched_on_recheck"] = [earlier, *first["rechecks"][:-1]], True
                    disputed = True
                    results[k] = new
                    open_.remove(k)
                    self.count("matched_on_recheck")
                    continue
                if new["outcome"] != "mismatch":
                    continue
                pair = next((e for e in seen[k] if agree(e, new, s.rel_tol)), None)  # any two recomputes agree
                seen[k].append(new)
                if pair is None:
                    continue
                if shifted(k, pair):
                    first["scale_shifted"] = True  # agreeing on a unit misreading: never confirmed
                    continue
                pair["confirmed"], pair["rechecks"] = "agreement", first["rechecks"]
                if tiebreak:
                    pair["tiebreak"] = "majority of 3: the tie-break recomputation agrees with an earlier one"
                    self.count("confirmed_by_tiebreak")
                disputed = disputed or pair is not first
                results[k] = pair
                open_.remove(k)
                self.count("confirmed_by_agreement")
            round_ += 1
        for k in open_:  # a single recompute disagrees and nothing confirms it: unconfirmed, the claim is kept
            n = results[k]
            n["unconfirmed"], n["outcome"], n["mismatch"] = n["mismatch"], "unverifiable", None
            values = [fmt(r["recomputed"]["value"]) for r in n.get("rechecks", [])
                      if (r.get("recomputed") or {}).get("value") is not None]  # fmt: skip
            n["reason"] = (f"unconfirmed mismatch ({n['reason']}); "
                           + (f"later recomputations gave {', '.join(values)}" if len(values) > 1 else
                              f"a second recomputation gave {', '.join(values)}" if values else
                              "no second recomputation confirmed it")
                           + ("; the recomputed value is the statement's scaled by a power of ten (a unit reading)"
                              if n.get("scale_shifted") else ""))  # fmt: skip
            self.count("unconfirmed_mismatches")
            disputed = True
        if disputed and numeric:
            self._forget(self._cache_key(statement, context, todo, hints, position))
        return results

    def check(self, index: int, text: str, evidence_ids: list[str], numeric: bool, label: str,
              prior: _Check | None = None) -> _Check:  # fmt: skip
        """Check one claim text. `prior` (a recheck of a revision): numbers the revision did not change keep that
        check's outcome and are not recomputed."""
        chk = _Check(caveat=is_limitation(strip_citations(text)))
        mentions = _given(extract_mentions(text), self.given)
        g = self.group(index)
        first = prior is None  # the list-entry rules never apply to a revision's recheck
        quote = self.quote(index, text, mentions, evidence_ids) if first else None
        if mentions:
            kept = _unchanged(mentions, prior.numbers) if prior is not None else {}
            todo = [m for k, m in enumerate(mentions) if k not in kept]
            hidden = [m for k, m in enumerate(mentions) if k in kept]
            with self.tracer.span("verify:numeric", "step", name=f"claim[{index}]",
                                  input={"statement": mask(text, todo, keep_units=True, hidden=hidden),
                                         "numbers": len(todo), "kept_from_round_0": len(kept)}) as span:  # fmt: skip
                fresh = iter(self._numbers(index, text, todo, hidden, evidence_ids, numeric, label, chk, first))
                chk.numbers = [kept[k] if k in kept else next(fresh) for k in range(len(mentions))]
                for n in chk.numbers:
                    for i in (n["recomputed"] or {}).get("evidence_ids", []):
                        if i not in chk.verifier_ids:
                            chk.verifier_ids.append(i)
                span.set_output({"numbers": [{k: n.get(k) for k in ("placeholder", "draft", "outcome", "reason",
                                                                      "confirmed")} for n in chk.numbers],
                                 "verifier_evidence_ids": chk.verifier_ids})  # fmt: skip
        if evidence_ids:
            ids = evidence_ids
        else:  # uncited: the verifier's matched ids and the ids of the claim's own bullets or paragraph (F1)
            own = self.context_ids[index] if index < len(self.context_ids) else []
            ids = list(dict.fromkeys([*chk.matched_ids(), *own]))[: self.settings.max_attached_ids]
            if chk.numbers and ids and all(n["outcome"] == "match" for n in chk.numbers):
                chk.attached = ids  # every number matched: cited deterministically, no text call, no recheck
                return chk
            if not ids:  # nothing of its own: the ids its list cites, else the draft's (the text check decides)
                ids = self.nearby_ids[index] if index < len(self.nearby_ids) else []
                chk.borrowed = bool(ids)
        with self.tracer.span("verify:text", "step", name=f"claim[{index}]",
                              input={"statement": text, "evidence_ids": ids, "cited": bool(evidence_ids),
                                     "borrowed": chk.borrowed}) as span:  # fmt: skip
            chk.text = check_text(self.question, text, ids, self.ctx_factory(), self.text_role,
                                  position=g.text_note() if g is not None else "")  # fmt: skip
            if quote is not None and chk.text["verdict"] in FAILED_VERDICTS and self.alike(index, text):
                # an entry told apart from another only by its numbers, whose numbers and text cells are its row of its
                # cited result at its place (deterministic): a contradiction the text check reads into that same
                # result only flags it (round 7: `118.60` vs a cell of 118.6)
                chk.text = {**chk.text, "verdict": "unsupported", "quoted_verdict": chk.text["verdict"],
                            "reason": (f"the {g.what} quotes row {quote.row + 1} of its cited result "
                                       f"[{quote.evidence_id}]; the text check said: "
                                       + (chk.text.get("reason") or "contradicted"))}  # fmt: skip
            elif chk.borrowed and chk.text["verdict"] in FAILED_VERDICTS:
                # borrowed evidence may simply be another query's result (an item it does not list is not wrong):
                # a contradiction there only flags the claim, never removes or rewrites it (round-6 review I3)
                chk.text = {**chk.text, "verdict": "unsupported", "borrowed_verdict": chk.text["verdict"],
                            "reason": ("judged against evidence the claim does not cite: "
                                       + (chk.text.get("reason") or "contradicted"))}  # fmt: skip
            if self.settings.text_guard and chk.text["verdict"] in FAILED_VERDICTS and not chk.caveat:
                chk.text = self._guard(index, text, ids, mentions, chk, g)
            span.set_output(chk.text)
        if not evidence_ids and ids and chk.text["verdict"] == "supported":
            chk.attached = self._quoted(ids, chk.text.get("quote", "")) if chk.borrowed else ids
        return chk

    def _guard(self, index: int, text: str, ids: list[str], mentions: list[Mention], chk: _Check,
               g: _Group | None) -> dict:  # fmt: skip
        """Freeze-8 R3/F1 (`verify.text_guard`): confirm a `contradicted` text verdict before it may revise or remove
        the claim, as a number mismatch is confirmed. Unconfirmed, it becomes `unsupported` (the claim is kept and
        flagged) with `unconfirmed_verdict` and the reason. In order:
        - a claim with a confirmed number mismatch fails on its numbers anyway (the verdict is context for the
          reviser);
        - evidence the check saw cut (`verify.evidence_chars`): a contradiction from part of the evidence is not one;
        - (ii) a comparison or superlative over a cited multi-row `sql:` result, when the first check's reason or
          quote is about the comparison: the values are extracted and compared in code (`compare_claim`). A refuted
          comparison confirms the contradiction; a comparison that holds (B7 OOLONG-007, -084, -100: "least common"
          contradicted against a `label | count` table that supports it) still needs the second check below not to
          dispute anything else (a second contradiction about the comparison itself loses to code) and not to find
          part of it unsupported;
        - (i) otherwise a second, independent text check (`verify.text_confirm_role`, no sight of the first verdict)
          must say `contradicted` too.
        A confirmed text contradiction still never rewrites a number the recomputation did not contradict: the reviser's
        result is refused then (`_rewrites_protected`; core_hard-14#1: "13 failed runs" revised to 10 from one of its
        two cited results)."""
        t = chk.text or {}
        first = {k: t.get(k) for k in ("verdict", "reason", "quote")}

        def unconfirmed(why: str, **extra) -> dict:
            self.count("text_contradictions_unconfirmed")
            return {**t, **extra, "verdict": "unsupported", "unconfirmed_verdict": "contradicted",
                    "reason": f"{why}; the text check said: {t.get('reason') or 'contradicted'}"}  # fmt: skip

        if any(n["outcome"] == "mismatch" for n in chk.numbers):
            return t  # fails on its confirmed numbers; the text verdict is context for the reviser
        if t.get("evidence_cut"):
            return unconfirmed("the check saw cited evidence cut for length (" + ", ".join(t["evidence_cut"][:4])
                               + "): a contradiction from part of the evidence is not confirmed")  # fmt: skip
        ctx = self.ctx_factory()
        role = self.settings.text_confirm_role or self.text_role
        # (ii) only when the first check's reason or quote is about the comparison itself ("speech is the more common"):
        # a contradiction of another part of the statement ("... and was cancelled") is never settled by the numbers
        about = is_comparison(f"{t.get('reason') or ''} {t.get('quote') or ''}")
        compared = compare_claim(self.question, text, ids, ctx, role) if about else None
        if compared is not None:
            self.count("text_comparisons")
            if not compared["holds"]:
                self.count("text_contradictions_confirmed")
                return {**t, "confirmed_by": "code_comparison", "compared": compared,
                        "reason": f"{t.get('reason') or 'contradicted'}; {compared['reason']}"}  # fmt: skip
        second = check_text(self.question, text, ids, ctx, role, position=g.text_note() if g is not None else "",
                            confirm=True)  # fmt: skip
        self.count("text_rechecks")
        extra = {"compared": compared} if compared is not None else {}
        second_about = is_comparison(f"{second.get('reason') or ''} {second.get('quote') or ''}")
        if second["verdict"] in FAILED_VERDICTS and not (compared is not None and second_about):
            # a contradiction of something other than the comparison stands even when the comparison held
            self.count("text_contradictions_confirmed")
            return {**t, **extra, "confirmed_by": "second_text_check", "second_check": second}
        if compared is not None and (second["verdict"] == "supported" or second["verdict"] in FAILED_VERDICTS):
            # the comparison holds in code and nothing else fails (both checks misread the comparison: code wins)
            self.count("text_contradictions_unconfirmed")
            return {"verdict": "supported", "quote": second.get("quote", ""), "reason": compared["reason"],
                    "compared": compared, "unconfirmed_verdict": "contradicted", "first_check": first,
                    "second_check": second}  # fmt: skip
        return unconfirmed(f"a second, independent text check did not confirm it ({second['verdict']})"
                           + ("; the comparison holds in code" if compared is not None else ""),
                           second_check=second, **extra)  # fmt: skip

    def _quoted(self, ids: list[str], quote: str) -> list[str]:
        """Of borrowed ids, the ones whose evidence holds the verifier's quote (all of them when none or no quote):
        a claim supported by one of a draft's results is not cited with all of them."""
        q = " ".join(quote.split()).lower()
        if not q:
            return ids
        hits = [i for i in ids
                if q in " ".join(render_evidence(self.store, i, self.settings.evidence_chars).split()).lower()]  # fmt: skip
        return hits or ids

    def revise(self, index: int, claim: Claim, chk: _Check, form: str, numeric: bool,
               draft_ids: list[str]) -> tuple[Claim, list[dict]]:  # fmt: skip
        """Revise a failed claim (up to max_revise_rounds), re-verifying each revision; the final claim and steps.
        A removed claim carries the last version that was judged (its text, ids and results) and the draft text in
        `original` when that version is a revision. A rejected revision (F9) leaves the draft claim and its round-0
        result."""
        text, ids, steps = claim.text, list(claim.evidence_ids), []
        round0 = chk
        history = [f"failed: {'; '.join(chk.problems())}"]
        for round_ in range(1, self.settings.max_revise_rounds + 1):
            pool = [*ids, *chk.verifier_ids, *([] if ids else draft_ids)]
            evidence = list(dict.fromkeys(pool))[:MAX_REVISE_EVIDENCE]
            problems = chk.problems()
            with self.tracer.span("verify:revise", "step", name=f"claim[{index}] round {round_}",
                                  input={"statement": text, "problems": problems, "evidence_ids": evidence}) as span:  # fmt: skip
                new = revise_claim(self.question, text, problems, evidence, form, self.ctx_factory())
                span.set_output({"revised": new})
            self.count("reviser_calls")
            if new is None:
                history.append("the reviser could not support the statement")
                steps.append({"agent": "verify", "event": "revise", "claim": index, "round": round_, "deleted": True})
                break
            overlap = revision_overlap(claim.text, new)
            if overlap < self.settings.min_revision_overlap:
                history.append(f"revision rejected ({new}): {overlap:.0%} of its content words are in the original "
                               f"(below verify.min_revision_overlap {self.settings.min_revision_overlap:g}); the claim "
                               "keeps its round-0 result")  # fmt: skip
                steps.append({"agent": "verify", "event": "revise", "claim": index, "round": round_,
                              "rejected": True, "overlap": round(overlap, 3)})  # fmt: skip
                self.count("revisions_rejected")
                text, ids, chk = claim.text, list(claim.evidence_ids), round0
                break
            protected = self._rewrites_protected(claim.text, round0, new)
            if protected:  # freeze-8 R3: a text verdict never rewrites a number the recomputation did not contradict
                steps.append({"agent": "verify", "event": "revise", "claim": index, "round": round_,
                              "protected_numbers": protected})  # fmt: skip
                self.count("revisions_protected")
                return self._keep_flagged(claim, round0, [*history, f"revision refused ({new}): it rewrites "
                                          f"{', '.join(protected)}, which the recomputation did not contradict"]), steps  # fmt: skip
            dup = self._duplicate(index, claim.text, new)
            if dup:  # never revise an entry into a copy of another entry of its list or table
                why, numbers = dup
                steps.append({"agent": "verify", "event": "revise", "claim": index, "round": round_, "duplicate": True})
                self.count("revisions_duplicate")
                # a named or labelled entry (not `alike`) whose agreed recomputation is the copied entry's own numbers:
                # the recomputation checked that entry. An alike entry's copy (a misordered list corrected into a
                # duplicate) is a failed revision like any other copy.
                if not self.alike(index, claim.text) and self._confirms_copy(round0, numbers):
                    return self._keep_draft(claim, round0, [*history, f"revision refused ({new}): {why}"]), steps
                history.append(f"revision refused ({new}): {why}; the claim keeps its round-0 result")
                text, ids, chk = claim.text, list(claim.evidence_ids), round0
                continue
            new_ids = cited_ids(new)
            chk2 = self.check(index, new, new_ids, numeric, f"verifier[{index}.r{round_}]", prior=round0)
            steps += chk2.steps
            passed = not chk2.failed and not chk2.unsupported  # a revision must be supported, not only uncontradicted
            steps.append({"agent": "verify", "event": "revise", "claim": index, "round": round_, "passed": passed})
            if passed:
                done = Claim(new, new_ids, "revised", [*history, f"revised from: {claim.text}", *chk2.notes()])
                _attach(done, chk2, original=claim.text)
                return done, steps
            history.append(f"revision {round_} ({new}) failed: {'; '.join(chk2.problems())}")
            text, ids, chk = new, new_ids, chk2
        removed = Claim(text, ids, "removed", [*history, "removed"])
        _attach(removed, chk, original=claim.text if text != claim.text else None)
        return removed, steps

    def _rewrites_protected(self, original: str, round0: _Check, new: str) -> list[str]:
        """With `verify.text_guard`: the draft numbers of `original` that `new` drops or changes although the round-0
        recomputation did not confirm a mismatch for them (matched, unconfirmed or not recomputed). [] otherwise."""
        if not self.settings.text_guard:
            return []
        before = _given(extract_mentions(original), self.given)
        if len(before) != len(round0.numbers):
            return []
        after = _given(extract_mentions(new), self.given)
        left = list(after)
        out = []
        for m, n in zip(before, round0.numbers, strict=True):
            if n["outcome"] == "mismatch":
                continue
            hit = next((k for k, a in enumerate(left) if _same_number(a, m)), None)
            if hit is None:
                out.append(m.raw)
            else:
                left.pop(hit)
        return out

    def _keep_flagged(self, claim: Claim, round0: _Check, notes: list[str]) -> Claim:
        """The draft claim kept (status `unchecked`, flagged) after a refused revision; its round-0 results."""
        kept = Claim(self.flag(claim.text), list(claim.evidence_ids), "unchecked", [*notes, PROTECTED_NOTE])
        kept.numbers, kept.verifier_evidence_ids, kept.text_check = round0.numbers, list(round0.verifier_ids), round0.text
        kept.original = claim.text if kept.text != claim.text else None
        return self.mark(kept)

    def flag(self, text: str) -> str:
        """`text` as a kept claim that could not be verified shows it: with the inline flag (`verify.flag_style:
        inline`), else unchanged (the footer names it; `mark` records it in the claim's notes)."""
        return flag_text(text) if self.settings.flag_style == "inline" else text

    def mark(self, claim: Claim) -> Claim:
        """Record a footer-style flag in `claim.notes` (`FLAG_NOTE`; the inline flag is in the text) and return it."""
        if self.settings.flag_style == "footer" and FLAG_NOTE not in claim.notes:
            claim.notes.append(FLAG_NOTE)
        return claim

    def _duplicate(self, index: int, original: str, new: str) -> tuple[str, list[Mention]] | None:
        """Why revision `new` of an entry of a list or table restates another entry, with that entry's numbers (None if
        it does not): it changes the entry's numbers into exactly the numbers of another entry and adds no word that
        entry lacks (`34 (77 employees)` -> `35 (78 employees)`, the first item; `Region C: 95 runs` beside `Region B:
        95 runs` is a tie, not a copy)."""
        g = self.group(index)
        if g is None:
            return None
        before = _given(extract_mentions(original), self.given)
        after = _given(extract_mentions(new), self.given)
        if not after or _same_values(after, before):
            return None
        words = self.words(new)
        for pos, numbers, other, _ in g.others:
            if words <= other and _same_values(after, numbers):
                return f"it restates {g.what} {pos} of the {g.where}", numbers
        return None

    def _confirms_copy(self, round0: _Check, numbers: list[Mention]) -> bool:
        """The confirmed mismatches of `round0` recomputed exactly the duplicated entry's `numbers` (at the same
        places): the recomputation itself checked that entry, so a copy of it says nothing about this one. A copy the
        recomputation did not give (another value, or a text contradiction only) is a failed revision instead."""
        s = self.settings
        if len(round0.numbers) != len(numbers):
            return False
        wrong = [(n, m) for n, m in zip(round0.numbers, numbers, strict=True) if n["outcome"] == "mismatch"]
        return bool(wrong) and all((n.get("recomputed") or {}).get("value") is not None
                                   and states(m, n["recomputed"]["value"], s.rel_tol, s.count_rel_tol)
                                   for n, m in wrong)  # fmt: skip

    def _keep_draft(self, claim: Claim, round0: _Check, notes: list[str]) -> Claim:
        """The draft entry, kept `unchecked` after a refused revision whose copy the confirmed recomputation itself
        gave: its mismatches become unconfirmed; a text contradiction (which stands) keeps the inline flag."""
        numbers = copy.deepcopy(round0.numbers)
        for n in numbers:
            if n["outcome"] == "mismatch":
                _unconfirm(n, "its revision restated another entry of the list or table")
        t = round0.text or {}
        flagged = t.get("verdict") in FAILED_VERDICTS and not round0.caveat
        kept = Claim(self.flag(claim.text) if flagged else claim.text, list(claim.evidence_ids), "unchecked",
                     [*notes, DUPLICATE_NOTE])  # fmt: skip
        kept.numbers, kept.verifier_evidence_ids, kept.text_check = numbers, list(round0.verifier_ids), round0.text
        kept.original = claim.text if flagged and kept.text != claim.text else None
        return self.mark(kept) if flagged else kept


def _backed(entry: object, produced: list[str]) -> bool:
    """A joint-loop entry with a value and at least one evidence id among the loop's own tool results."""
    if not isinstance(entry, dict) or entry.get("value") is None:
        return False
    listed = entry.get("evidence_ids") if isinstance(entry.get("evidence_ids"), list) else []
    return any(str(i).strip().strip("[]【】").strip() in produced for i in listed)


def _attach(claim: Claim, chk: _Check, original: str | None) -> None:
    """Record one check's per-number results, verifier evidence ids and text verdict on the claim."""
    claim.numbers = chk.numbers
    claim.verifier_evidence_ids = chk.verifier_ids
    claim.text_check = chk.text
    claim.original = original


def verify(
    question: str, answer_text: str, claims: list[Claim], ctx_factory: Callable[[], ToolContext], *,
    context: str = "",
) -> Verification:  # fmt: skip
    """Verify the draft `answer_text` (whose claims are `claims`, e.g. `split_claims(answer_text)`).

    `context` (e.g. `omnirag.pipeline.history_context`: the conversation's earlier user turns) is appended to the
    question the verifier models see, as context only: a number is "given" (not recomputed) only when the current
    `question` states it; a number from an earlier turn ("was Q2 revenue $4.2M?" then "and Q3?") is still checked.

    A ConfigError (a role without an endpoint or key; `OmniRAG` checks keys up front, so this is a last resort) never
    escapes after the agent ran: the draft is kept with every claim `unchecked` and the failure recorded."""
    try:
        return _verify(question, answer_text, claims, ctx_factory, context)
    except ConfigError as e:
        msg = f"verification could not run: {e}"
        _log.error(msg)
        kept = [copy.deepcopy(c) for c in claims]
        for c in kept:
            c.status, c.notes = "unchecked", [*c.notes, msg]
        return Verification(answer_text, kept, error=msg, summary={"error": msg},
                            steps=[{"agent": "verify", "event": "verification_failed", "error": msg}])  # fmt: skip


def _summary(draft: list[Claim], final: list[Claim], counts: dict[str, int], stats: Counter, abstained: bool,
             text_role: str, independent: bool) -> dict:  # fmt: skip
    """Draft-vs-final claim counts: what verification added (citations, fixes) and took away (removals)."""
    kept = [c for c in final if c.status != "removed"]
    numbers = Counter()
    for c in final:
        for n in c.numbers:
            key = "unconfirmed" if n.get("unconfirmed") else n["outcome"]
            numbers[key] += 1
            numbers["kept_from_round_0"] += int(bool(n.get("kept_from_round_0")))
            numbers["matched_on_recheck"] += int(bool(n.get("matched_on_recheck")))
    return {
        "draft": {"claims": len(draft), "cited": sum(bool(c.evidence_ids) for c in draft),
                  "uncited": sum(not c.evidence_ids for c in draft)},
        "final": {"claims": 0 if abstained else len(kept),
                  "cited": 0 if abstained else sum(bool(c.evidence_ids) for c in kept)},
        "statuses": counts,
        "cited_by_verifier": sum(CITED_BY_VERIFIER in c.notes for c in final),
        "text_changed": sum(c.status == "revised" for c in final),
        "lead": final[0].status if final else None,
        # numbers whose first recompute disagreed and a later one matched the draft (reported beside `verified`)
        "matched_on_recheck": numbers.get("matched_on_recheck", 0),
        "numbers": {k: numbers.get(k, 0) for k in ("match", "mismatch", "unconfirmed", "unverifiable",
                                                    "kept_from_round_0", "matched_on_recheck")},
        "work": {k: stats.get(k, 0) for k in ("recomputes", "cached_recomputes", "joint_recomputes", "joint_statements",
                                              "confirmed_by_replay", "tiebreak_recomputes", "confirmed_by_tiebreak", "tied_entries",
                                              "confirmed_by_agreement", "matched_on_recheck", "unconfirmed_mismatches",
                                              "reviser_calls", "revisions_rejected", "other_entry_disputes",
                                              "revisions_duplicate", "revisions_protected", "text_rechecks",
                                              "text_comparisons",
                                              "text_contradictions_confirmed", "text_contradictions_unconfirmed")},
        "abstained": abstained,
        "text_check_role": text_role,  # the role the text check actually called
        "text_check_independent": independent,  # false: it shares the answer model's family (also on a fallback)
    }  # fmt: skip


def _verify(
    question: str, answer_text: str, claims: list[Claim], ctx_factory: Callable[[], ToolContext], context: str = ""
) -> Verification:
    claims = [copy.deepcopy(c) for c in claims]
    draft = [copy.deepcopy(c) for c in claims]
    skipped = ("empty answer" if not (answer_text or "").strip() else "the draft abstains"
               if parse_abstention(answer_text)[0] else "no claims" if not claims else None)  # fmt: skip
    if skipped:
        ctx = ctx_factory()
        role = {}
        if ctx is not None:  # the role is known: report it (nothing was checked, so no fallback span or warning)
            text_role = ctx.config.text_check_role()
            role = {"text_check_role": text_role,
                    "text_check_independent": _family_warning(ctx.config, text_role, log=False) is None}  # fmt: skip
        return Verification(answer_text, claims, skipped=skipped, summary={"skipped": skipped, **role})
    probe = ctx_factory()
    _check_roles(probe)
    text_role = probe.config.text_check_role()
    fallback = _text_fallback_note(probe.config, text_role)
    warning = _family_warning(probe.config, text_role, log=fallback is None)  # the fallback note is the one warning
    v = _Verifier(question, ctx_factory, probe, context)
    v.text_role = text_role
    settings = probe.config.verify
    spans = locate(answer_text, claims)
    forms = [form_of(answer_text, s) for s in spans]
    v.set_draft(answer_text, claims, spans)
    draft_ids = list(dict.fromkeys(i for c in claims for i in c.evidence_ids))
    # exempt: limitation statements that assert no number (a number given by the question does not count)
    limitation = [is_limitation(strip_citations(c.text)) and not _given(extract_mentions(c.text), question)
                  for c in claims]  # fmt: skip
    numeric_allowed, budget = [], settings.max_numeric_claims
    for c, lim in zip(claims, limitation, strict=True):
        has = not lim and bool(_given(extract_mentions(c.text), question))
        numeric_allowed.append(not has or budget > 0)
        budget -= int(has)
    steps: list[dict] = []
    with probe.tracer.span("verify", "step", name="verify",
                           input={"question": v.question, "answer": answer_text, "claims": len(claims)}) as span:  # fmt: skip
        if warning:
            span.set_meta(warning=warning)
        if fallback:
            with probe.tracer.span("verify.text_fallback", "step", name="text_fallback",
                                   input={"from_role": "verifier_text", "to_role": text_role}) as fb:  # fmt: skip
                fb.set_output({"note": fallback})
        todo = [i for i, lim in enumerate(limitation) if not lim]
        if settings.joint_max_statements > 1:  # off by default: then nothing runs before the per-claim checks
            steps += v.prefetch([(i, claims[i].text) for i in todo if numeric_allowed[i]])
        checks = dict(zip(todo, _parallel(v.tracer, v.check, [(i, claims[i].text, claims[i].evidence_ids,
                                                                  numeric_allowed[i], f"verifier[{i}]") for i in todo],
                                          settings.max_parallel), strict=True))  # fmt: skip
        final: list[Claim] = list(claims)
        failed = []
        for i, c in enumerate(claims):
            if limitation[i]:
                c.status, c.notes = "unchecked", [*c.notes, LIMITATION_NOTE]
                continue
            chk = checks[i]
            steps += chk.steps
            if chk.failed:
                failed.append(i)
                continue
            c.status = "verified" if chk.complete else "unchecked"
            c.notes = [*c.notes, *chk.notes()]
            _attach(c, chk, original=None)
            if chk.attached:  # F1: an uncited claim the verifier confirmed gets its citations, no reviser call
                c.original, c.text = c.text, attach_ids(c.text, chk.attached)
                c.evidence_ids = list(chk.attached)
                c.notes.append(CITED_BY_VERIFIER)
                steps.append({"agent": "verify", "event": CITED_BY_VERIFIER, "claim": i, "ids": list(chk.attached)})
            elif chk.unsupported:  # no evidence either way: kept, flagged (never revised or removed)
                flagged = v.flag(c.text)
                c.original, c.text = (c.text, flagged) if flagged != c.text else (None, c.text)
                c.notes.append(FLAGGED_NOTE)
                v.mark(c)
                steps.append({"agent": "verify", "event": "flagged", "claim": i})
        revised = _parallel(v.tracer, v.revise, [(i, claims[i], checks[i], forms[i], numeric_allowed[i], draft_ids)
                                                 for i in failed], settings.max_parallel)  # fmt: skip
        for i, (claim, rsteps) in zip(failed, revised, strict=True):
            final[i] = claim
            steps += rsteps
        lead_abstain = False
        if not limitation[0] and final[0].status == "removed":  # the lead is never deleted
            if settings.lead_failure == "abstain" and checks[0].contradicted:
                lead_abstain = True
                steps.append({"agent": "verify", "event": "lead_contradicted", "claim": 0})
            else:
                kept_lead = Claim(v.flag(draft[0].text), list(draft[0].evidence_ids), "failed_kept",
                                  [*(n for n in final[0].notes if n != "removed"), FAILED_KEPT_NOTE])  # fmt: skip
                _attach(kept_lead, checks[0], original=draft[0].text if kept_lead.text != draft[0].text else None)
                v.mark(kept_lead)
                final[0] = kept_lead
                steps.append({"agent": "verify", "event": "lead_kept", "claim": 0})
        kept = [c for c in final if c.status != "removed"]
        if lead_abstain:
            text = LEAD_ABSTAIN_TEXT
        elif not kept:
            text = ABSTAIN_TEXT
        elif all(s is not None for s in spans):
            changed = [(s, "" if c.status == "removed" else c.text) for c, d, s in zip(final, draft, spans, strict=True)
                       if c.status == "removed" or c.text != d.text]  # fmt: skip
            text = assemble(answer_text, changed)
        else:  # claims that are not substrings of the draft: the answer is the kept claims, one per line
            text = "\n".join(c.text for c in kept)
        if kept and not lead_abstain and settings.flag_style == "footer":
            notes = footer(is_flagged(final[0]) and final[0].status != "removed",
                           any(is_flagged(c) for c in final[1:] if c.status != "removed"))  # fmt: skip
            text = f"{text}\n\n{notes}" if notes else text
        result = Verification(text, final, warning=warning)
        if lead_abstain or not kept:
            result.abstained, result.abstain_reason = True, UNVERIFIABLE
        counts = result.counts()
        result.summary = _summary(draft, final, counts, v.stats, result.abstained, text_role, warning is None)
        summary = {"agent": "verify", "event": "verification", **counts, "abstained": result.abstained}
        steps.append({**summary, "warning": warning} if warning else summary)
        result.steps = steps
        span.set_output({"answer": result.answer, **counts, "abstained": result.abstained,
                         "summary": result.summary})  # fmt: skip
    return result


__all__ = ["Verification", "verify"]
