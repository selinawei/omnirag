"""Verify-and-retry (freeze-8 F4, `verify.retry_hint`): which verified answers get one more agent pass, the line that
pass gets, and the rule that decides whether its answer replaces the first one.

Trigger: the lead's first number is UNCONFIRMED: it was recomputed, the recomputes disagreed with the draft, and
nothing confirmed a mismatch (they disagreed with each other, or a tie-break gave no majority). A number the verifier
could never determine (no value from any recompute), a confirmed mismatch the reviser could not fix (`failed_kept`),
a matched number and a number beyond the recompute cap do not trigger. Of the freeze-7 core errors, the calculation
slips (core_easy-17, -03, core_hard-04, -10) had such a lead and were right in another repeat.

The retry's line is the fact only (`GUIDED_HINT`): it never carries the verifier's recomputed values, because the
acceptance rule uses the same recompute path, and a retry steered to those values would be accepted circularly. The
compute-matched control (`unguided`) gets a neutral line of about the same length (`UNGUIDED_HINT`), so it is not a
temperature-0 replay of the first pass.

Acceptance (`accept`): the retry's draft is verified from scratch (a new verifier: no recompute of the first pass is
reused), its lead's first number matched a recompute of that verification (not a value kept from an earlier round),
the lead was not revised, and the number differs from the first draft's. Otherwise the first answer stays.
"""

from __future__ import annotations

from omnirag.answer import Claim

BEYOND_CAP = "beyond verify.max_numeric_claims"
LIMITATION = "limitation statement"

GUIDED_HINT = ("Before this answer is final: your lead number could not be confirmed by independent recomputation. "
               "Re-check the filters, the period and the units, then answer again in the required format.")  # fmt: skip
UNGUIDED_HINT = ("Before this answer is final: re-check your work carefully before answering, then answer again in the "
                 "required format.")  # fmt: skip


def _lead_number(claims: list[Claim]) -> tuple[Claim, dict] | None:
    if not claims:
        return None
    lead = claims[0]
    if any(n.startswith(LIMITATION) for n in lead.notes) or not lead.numbers:
        return None
    return lead, lead.numbers[0]


def retry_trigger(claims: list[Claim]) -> dict | None:
    """`{"why": "unconfirmed", "draft", "status"}` when the lead's first number is an unconfirmed mismatch, else None."""
    found = _lead_number(claims)
    if found is None:
        return None
    lead, n = found
    if n.get("outcome") != "unverifiable" or not n.get("unconfirmed") or BEYOND_CAP in str(n.get("reason") or ""):
        return None
    return {"why": "unconfirmed", "draft": n.get("draft"), "status": lead.status}


def retry_hint(mode: str) -> str | None:
    """The line after the question in the retry pass: the fact only (guided) or a neutral line (unguided)."""
    return {"guided": GUIDED_HINT, "unguided": UNGUIDED_HINT}.get(mode)


def lead_value(claims: list[Claim]) -> float | None:
    found = _lead_number(claims)
    return None if found is None else found[1].get("draft_value")


def accept(first: list[Claim], retry: list[Claim]) -> tuple[bool, str]:
    """Whether the retry's verified claims replace the first answer, and why (see the module docstring)."""
    found = _lead_number(retry)
    if found is None:
        return False, "the retry's lead states no checkable number"
    lead, n = found
    if n.get("outcome") != "match" or lead.status not in ("verified", "unchecked"):
        return False, "the retry's lead number is not matched by a recompute"
    if n.get("kept_from_round_0"):
        return False, "the retry's lead number was not recomputed after the retry"
    old, new = lead_value(first), n.get("draft_value")
    if old is not None and new is not None and abs(old - new) <= 1e-9 * max(1.0, abs(old)):
        return False, "the retry's lead number is the first draft's"
    return True, "the retry's lead number differs from the first draft's and matches a fresh recompute"


def lead_matched(claims: list[Claim]) -> bool:
    """The lead's first number matched an independent recompute."""
    found = _lead_number(claims)
    return found is not None and found[1].get("outcome") == "match" and found[0].status not in ("removed", "failed_kept")


__all__ = ["GUIDED_HINT", "UNGUIDED_HINT", "accept", "lead_matched", "lead_value", "retry_hint", "retry_trigger"]
