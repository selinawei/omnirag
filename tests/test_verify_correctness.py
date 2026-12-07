"""Verification correctness (Task 22; experiments/E1_first_dev/ANALYSIS.md §2, §5, §7: F1, F2, F3, F7, F9).

The drafts mirror the E1 dev failures (dev-08, 15, 16, 17, 19) in shape: their wording comes from the run's draft
claims, the evidence is the fake store of `tests.test_verify.make_env` (no gold answers). Offline: every model is the
scripted fake transport.
"""

import json
import re
from types import SimpleNamespace

import pytest

from omnirag.agent import build_tools, run_loop
from omnirag.answer import QAResult, split_claims
from omnirag.config import ConfigError, load_config
from omnirag.llm import fake_text, fake_tool_calls
from omnirag.tools import calculate, run_sql
from omnirag.verify import CITED_BY_VERIFIER, verify
from omnirag.verify.claims import extract_mentions, months_of, roles
from omnirag.verify.numeric import replay_confirms, replay_values
from omnirag.verify.revise import assemble, attach_ids, flag_text, locate, revision_overlap
from tests.conftest import FIXTURE_CONFIG
from tests.test_verify import (  # noqa: F401  (keys: the autouse API-key fixture)
    DRAFT_FRAGMENT,
    DRAFT_SQL,
    QUESTION,
    SQL_ID,
    keys,
    make_env,
    recompute_script,
    revise_to,
    run_verify,
    tool_text,
    verdict,
)

JUNE_SQL = "SELECT cost FROM runs WHERE project = 'speech' AND month = '2024-06'"
JULY_SQL = "SELECT cost FROM runs WHERE project = 'speech' AND month = '2024-07'"
GOOD = (8495.01, "USD", "2024-06 to 2024-07", "speech project")


def compared(subject, relation, other="", **values):
    """The verifier's extraction of a comparison (`verify.text.compare_claim`): every row's label and value."""
    return fake_text(json.dumps({"subject": subject, "relation": relation, "other": other,
                                 "values": [{"label": k, "value": v} for k, v in values.items()]}))


@pytest.fixture
def env(tmp_path):
    e = make_env(tmp_path)
    e.june = run_sql(e.store, JUNE_SQL).evidence_ids[0]
    e.july = run_sql(e.store, JULY_SQL).evidence_ids[0]
    return e


def numeric_users(env):
    """The user message of each verifier run (taken from its final JSON call, one per run)."""
    return [c["messages"][1]["content"] for c in env.router.calls["numeric"] if c.get("response_format")]


# --- F1: a missing citation is not a failure ------------------------------------------------------------------
def test_uncited_correct_lead_gets_citations_without_reviser(env):
    """dev-15/16-like: the lead states the answer without a citation, its number matches: the verifier's ids and the
    ids of the lead's own bullets are attached; no reviser call, no recheck, no text call for the lead."""
    lead = "The speech project's GPU cost in June-July 2024 was $8,495.01."
    draft = f"{lead}\n\n- June 2024: $4,000.00 [{env.june}]\n- July 2024: $4,495.01 [{env.july}]"
    env.router.queues["numeric"] += (recompute_script(GOOD) + recompute_script((4000, "USD", "2024-06", "speech"))
                                     + recompute_script((4495.01, "USD", "2024-07", "speech")))  # fmt: skip
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    v = run_verify(env, draft)
    c0 = v.claims[0]
    own = SQL_ID.findall(tool_text(env.router.calls["numeric"][2]))  # the lead's verifier ids
    assert c0.status == "verified" and CITED_BY_VERIFIER in c0.notes and c0.original == lead
    assert c0.evidence_ids == [*own, env.june, env.july] and c0.text_check is None
    assert v.answer.splitlines()[0] == f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{own[0]}] " \
        f"[{env.june}] [{env.july}]."  # fmt: skip
    assert not env.router.calls["revise"] and len(env.router.calls["text"]) == 2  # the two bullets only
    assert len(env.router.calls["numeric"]) == 9  # three recomputes, none repeated
    assert [c.status for c in v.claims] == ["verified"] * 3 and not v.abstained
    assert v.summary["cited_by_verifier"] == 1 and v.summary["draft"]["uncited"] == 1
    assert v.summary["final"]["cited"] == 3 and v.summary["lead"] == "verified"
    assert {"agent": "verify", "event": CITED_BY_VERIFIER, "claim": 0, "ids": c0.evidence_ids} in v.steps


def test_uncited_lead_before_a_label_keeps_first_position(env):
    """dev-15/19-like: the lead is followed by a 'Supporting details:' label and bullets; it keeps first position
    (only the verifier's own ids are attached: the label ends the lead's paragraph)."""
    question = "How many speech-project runs in June-July 2024 cost at least $4,000?"
    lead = "2 runs of the speech project cost at least $4,000 in June-July 2024."
    draft = (f"{lead} The 2 runs were:\n\n**Supporting details:**\n\n- June 2024: $4,000.00 [{env.june}]\n"
             f"- July 2024: $4,495.01 [{env.july}]")  # fmt: skip
    env.router.queues["numeric"] += recompute_script((2, "runs", "2024-06 to 2024-07", "speech project"),
                                                     query="SELECT COUNT(*) FROM runs WHERE cost >= 4000")  # fmt: skip
    env.router.queues["numeric"] += recompute_script((4495.01, "USD", "2024-07", "speech"))
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    v = verify(question, draft, split_claims(draft), env.factory)
    c0 = v.claims[0]
    assert c0.status == "verified" and CITED_BY_VERIFIER in c0.notes and len(c0.evidence_ids) == 1
    assert v.answer.startswith(f"2 runs of the speech project cost at least $4,000 in June-July 2024 [{c0.evidence_ids[0]}].")
    assert "$4,000" not in numeric_users(env)[0].split("Placeholders:")[1]  # given by the question: not recomputed
    assert not env.router.calls["revise"]


def test_uncited_text_lead_supported_by_its_bullets(env):
    """dev-08-like lead (ids, no numbers): checked against its own bullets' evidence, cited when supported; an
    uncited item is checked against the ids its list cites and, when they do not support it, kept with the inline
    flag (never sent to the reviser: nothing contradicts it)."""
    lead = "The speech project's runs were in June and July 2024."
    other = "- The vision project was cancelled."
    draft = f"{lead}\n- **June:** run R-1 [{env.june}]\n- **July:** run R-2 [{env.july}]\n{other}"
    env.router.queues["text"] += [verdict("supported"), verdict("supported"), verdict("supported"),
                                  verdict("unsupported", "the runs do not mention the vision project")]  # fmt: skip
    v = run_verify(env, draft)
    c0 = v.claims[0]
    assert c0.status == "verified" and c0.evidence_ids == [env.june, env.july] and CITED_BY_VERIFIER in c0.notes
    first_text = env.router.calls["text"][0]["messages"][1]["content"]
    assert f"[{env.june}]" in first_text and f"[{env.july}]" in first_text
    last_text = env.router.calls["text"][3]["messages"][1]["content"]
    assert f"[{env.june}]" in last_text and f"[{env.july}]" in last_text  # its list's ids
    kept = v.claims[3]
    assert kept.status == "unchecked" and kept.text == "The vision project was cancelled (could not be verified)."
    assert not env.router.calls["revise"]
    assert v.answer.splitlines()[0] == f"The speech project's runs were in June and July 2024 [{env.june}] [{env.july}]."
    assert v.answer.splitlines()[-1] == "- The vision project was cancelled (could not be verified)."


# --- only a confirmed contradiction changes the answer (F-core diagnosis: correct list items were deleted) --------
def test_list_cited_once_keeps_every_item(env):
    """A list whose last item carries the citation for the whole list: the uncited items are checked against that
    id and cited when it supports them; an item it does not support stays in, flagged; nothing is revised or removed."""
    draft = (f"The speech project's runs used these GPU types:\n\n- A100\n- H100\n- H200 [{env.chunk}]")
    env.router.queues["text"] += [verdict("supported"), verdict("unsupported", "only H200 is named"),
                                  verdict("supported")]  # fmt: skip
    v = run_verify(env, draft)
    assert [c.status for c in v.claims] == ["verified", "unchecked", "verified"]
    for call in env.router.calls["text"]:
        assert f"[{env.chunk}]" in call["messages"][1]["content"]
    assert not env.router.calls["revise"] and not v.abstained
    assert v.answer == (f"The speech project's runs used these GPU types:\n\n- A100 [{env.chunk}]\n"
                        f"- H100 (could not be verified)\n- H200 [{env.chunk}]")  # fmt: skip
    assert v.summary["statuses"]["removed"] == 0 and v.summary["final"]["claims"] == 3


def test_contradiction_from_borrowed_evidence_only_flags(env):
    """An uncited item judged against its list's citation (another query's result, perhaps): `contradicted` there
    flags the item, it is never revised or removed. The item that cites the evidence itself still fails on it."""
    draft = (f"The project used these GPU types:\n\n- A100\n- H200 [{env.chunk}]")
    env.router.queues["text"] += [verdict("contradicted", "the notes name only H200"), verdict("supported")]
    v = run_verify(env, draft)
    first = v.claims[0]
    assert first.status == "unchecked" and first.text == "A100 (could not be verified)"
    assert first.text_check["verdict"] == "unsupported" and first.text_check["borrowed_verdict"] == "contradicted"
    assert not env.router.calls["revise"] and "- A100 (could not be verified)" in v.answer


def test_borrowed_ids_attached_only_where_the_quote_is(env):
    """A claim supported by one of the draft's results gets that id, not every id the draft cites."""
    draft = f"The speech project moved to new GPUs.\n\nIts June-July 2024 cost is in the runs [{env.draft_id}] [{env.chunk}]."
    env.router.queues["text"] += [verdict("supported", quote="moved to H200 GPUs"), verdict("supported")]
    v = run_verify(env, draft)
    assert v.claims[0].evidence_ids == [env.chunk] and CITED_BY_VERIFIER in v.claims[0].notes


def test_list_context_includes_the_parent_item_not_the_next_label():
    from omnirag.verify import _list_lines

    lines = ["Costs:", f"- Compute [sql:{'a' * 12}]", "  - GPU hours", "  - CPU hours", "", "**Notes:**", "x"]
    assert _list_lines(lines, 2) == [1, 3]  # nested item: its sibling and its parent item
    assert _list_lines(lines, 1) == [0, 2, 3]  # the lead-in label above; the next section's label is not included


def test_list_cited_by_the_sentence_after_it(env):
    """The ids for a list may sit in the sentence right after it ("These are the only two ... [sql:...]")."""
    draft = f"The project runs were in:\n\n- **June** (2024)\n- **July** (2024)\n\nThese are the only two months [{env.draft_id}]."
    env.router.queues["text"] += [verdict("supported"), verdict("supported"), verdict("supported")]
    v = run_verify(env, draft)
    assert [c.status for c in v.claims] == ["verified", "verified", "verified"]
    assert f"[{env.draft_id}]" in env.router.calls["text"][0]["messages"][1]["content"]
    assert v.answer.splitlines()[2] == f"- **June** (2024) [{env.draft_id}]" and not env.router.calls["revise"]


def test_unsupported_claim_is_flagged_not_removed(env):
    """A cited claim the text check finds unsupported (silent evidence) is kept with the inline flag; the lead too
    (status unchecked, not failed_kept); no reviser call."""
    draft = f"The speech project moved to H200 GPUs [{env.chunk}].\n- The move was approved by the board [{env.chunk}]."
    env.router.queues["text"] += [verdict("partial", "the notes do not say when"),
                                  verdict("unsupported", "no approval is mentioned")]  # fmt: skip
    v = run_verify(env, draft)
    assert [c.status for c in v.claims] == ["unchecked", "unchecked"] and not env.router.calls["revise"]
    assert v.answer == (f"The speech project moved to H200 GPUs (could not be verified) [{env.chunk}].\n"
                        f"- The move was approved by the board (could not be verified) [{env.chunk}].")  # fmt: skip
    assert any("only a confirmed contradiction" in n for n in v.claims[1].notes)
    assert v.summary["lead"] == "unchecked" and not v.abstained


def test_matched_numbers_vouch_for_an_unsupported_text(env):
    """Every number matched an independent recompute: a silent text check leaves the claim unflagged (unchecked)."""
    draft = f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{env.chunk}]."
    env.router.queues["numeric"] += recompute_script(GOOD)
    env.router.queues["text"] += [verdict("unsupported", "the notes give no cost")]
    v = run_verify(env, draft)
    (c,) = v.claims
    assert c.status == "unchecked" and v.answer == draft and not env.router.calls["revise"]


def test_unconfirmed_mismatch_and_text_error_keep_the_claim(env):
    """A number only one recompute disputes (the second agrees with neither) and an unusable text reply: kept."""
    draft = f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{env.chunk}]."
    env.router.queues["numeric"] += recompute_script((9000, "USD", "2024", "speech")) + recompute_script(
        (7000, "USD", "2024", "speech"))  # fmt: skip
    env.router.queues["text"] += [fake_text("not json")]
    v = run_verify(env, draft)
    (c,) = v.claims
    assert c.status == "unchecked" and c.numbers[0]["outcome"] == "unverifiable" and v.answer == draft
    assert not env.router.calls["revise"]


def test_plain_number_without_unit_matches_a_money_recompute_of_the_same_value(env):
    """A table cell written as a plain number (`Region B: 5,120`) states no unit: a recomputed 5,120 USD matches it
    (with a note); a number with its unit word (`109 runs`) against money stays a unit mismatch, and so does another
    value."""
    from omnirag.verify.numeric import compare

    def judge(text, value, unit_written):
        m = extract_mentions(text)[0]
        rec = {"value": value, "unit": "USD", "period": "", "entity": "", "evidence_ids": ["sql:aaaaaaaaaaaa"]}
        return compare(m, "N1", rec, ["sql:aaaaaaaaaaaa"], rel_tol=0.005, count_rel_tol=0.0, years=set(),
                       quarters=set(), scope="", unit_written=unit_written)  # fmt: skip

    ok = judge("Region B: 5,120", 5120, False)
    assert ok["outcome"] == "match" and "writes no unit" in ok["reason"]
    assert judge("It ran 109 runs.", 109, True)["mismatch"] == "unit"
    assert judge("Region B: 5,120", 5300, False)["mismatch"] == "unit"
    draft = f"Revenue by region:\n- South: 4,000 [{env.chunk}]"
    env.router.queues["numeric"] += recompute_script((4000, "USD", "2024-06", "speech"))
    env.router.queues["text"] += [verdict("supported")]
    v = run_verify(env, draft)
    assert v.claims[0].status == "verified" and v.answer == draft and not env.router.calls["revise"]


def test_day_ranges_are_periods_not_numbers():
    """`March 3–5, 2024` is a period: the second day is not a (negative) number to recompute."""
    assert extract_mentions("The data covers March 3–5, 2024 [sql:aaaaaaaaaaaa].") == []
    assert extract_mentions("Runs on 3-5 May cost $1,200.")[0].raw == "$1,200"
    assert len(extract_mentions("Runs on 3-5 May cost $1,200.")) == 1
    assert [m.raw for m in extract_mentions("Costs were $3-5M in March 2024.")] == ["$3", "5M"]


# --- F3: claim scope ---------------------------------------------------------------------------------------------
def test_conversion_line_roles_and_units(env):
    """dev-08: `X EUR → Y USD` holds a source amount and a converted amount; the verifier sees the units and roles
    (never the values), so it does not read the converted amount as the cap."""
    question = "Which registrations paid in February-March 2026 cost more than the cap? Give their expense ids."
    line = f"**EXP-0302**: 1,040.01 EUR → 1,112.60 USD (Feb 24) [{env.june}] [{env.july}]"
    draft = f"The registrations above the cap are **EXP-0301 and EXP-0302**.\n- {line}"
    env.router.queues["numeric"] += recompute_script((1040.01, "EUR", "2026-02-24", "EXP-0302"),
                                                     (1112.60, "USD", "2026-02-24", "EXP-0302"))  # fmt: skip
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    v = verify(question, draft, split_claims(draft), env.factory)
    (user,) = numeric_users(env)
    assert "Statement to check:\n**EXP-0302**: <N1> EUR → <N2> USD (Feb 24)" in user
    assert "- N1: a money amount in EUR; role: source amount, before the conversion shown" in user
    assert "- N2: a money amount in USD; role: converted amount, the result of the conversion shown" in user
    assert "1,040" not in user and "1,112" not in user and "1040" not in user
    assert [c.status for c in v.claims] == ["verified", "verified"] and not env.router.calls["revise"]
    assert "EXP-0301 and EXP-0302" in v.answer and line in v.answer


def test_sub_bullet_scope_is_its_parent_label(env):
    """dev-17: a sub-bullet under a cited `**July 2024 (1 run):** $…` line is about July. The parent line (numbers
    hidden) is context, and a recomputation over June-July is a period mismatch, not a value to adopt. A second
    recompute over July matches, so the claim is verified and nothing is rewritten."""
    sub = f"H200 GPU cost: $4,495.01 [{env.july}]"
    draft = (f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{env.draft_id}].\n\n**Cost by month:**\n"
             f"- **July 2024 (1 run):** $4,495.01 [{env.july}]\n  - {sub}")  # fmt: skip
    env.router.queues["numeric"] += recompute_script(GOOD)
    env.router.queues["numeric"] += recompute_script((1, "runs", "2024-07", "speech"), (4495.01, "USD", "2024-07", ""))
    env.router.queues["numeric"] += recompute_script((8495.01, "USD", "2024-06 to 2024-07", "speech project"))
    env.router.queues["numeric"] += recompute_script((4495.01, "USD", "July 2024", "speech project H200"))
    env.router.queues["text"] += [verdict("supported")] * 3
    v = run_verify(env, draft)
    user = numeric_users(env)[2]
    assert "**Cost by month:**\n**July 2024 (<#> run):** <#>\n\nStatement" in user and "4,495" not in user
    c = v.claims[2]
    n = c.numbers[0]
    assert n["outcome"] == "match" and "a later recomputation matched" in n["reason"] and n["matched_on_recheck"]
    assert n["rechecks"][0]["mismatch"] == "period" and c.status == "verified" and not env.router.calls["revise"]
    assert v.answer.endswith(f"  - {sub}") and v.summary["work"]["matched_on_recheck"] == 1
    assert v.summary["matched_on_recheck"] == 1 and v.summary["numbers"]["matched_on_recheck"] == 1


def test_compare_months_scope():
    assert cmp("$4,495.01", 8495.01, "USD", period="2024-06-01 to 2024-07-31", years={2024})["mismatch"] == "value"
    r = cmp("$4,495.01", 8495.01, "USD", period="2024-06-01 to 2024-07-31", years={2024}, months={7})
    assert r["mismatch"] == "period" and "Jul" in r["reason"]
    assert cmp("$4,495.01", 4495.01, "USD", period="2024-06 to 2024-07", years={2024}, months={7})["outcome"] == "match"
    assert cmp("$4,495.01", 4000, "USD", period="2024-07-16", years={2024}, months={6, 7})["mismatch"] == "value"


def cmp(draft, value, unit="", period="", entity="", years=(), months=None):
    from omnirag.verify.numeric import compare

    m = extract_mentions(draft)[0]
    rec = {"value": value, "unit": unit, "period": period, "entity": entity, "evidence_ids": ["sql:aaaaaaaaaaaa"]}
    return compare(m, "N1", rec, ["sql:aaaaaaaaaaaa"], rel_tol=0.005, count_rel_tol=0.0, years=set(years),
                   quarters=set(), months=months, scope="speech project")  # fmt: skip


@pytest.mark.parametrize(
    ("text", "months"),
    [
        ("2026-07-01 to 2026-09-30", {7, 8, 9}),
        ("2026-07-01 to 2026-10-01", {7, 8, 9}),  # an exclusive end on the 1st
        ("July 2026 (11 runs)", {7}),
        ("Q3 2026", {7, 8, 9}),
        ("Jan-Feb 2026", {1, 2}),
        ("from July through September", {7, 8, 9}),
        ("2026-02-01..2026-03-31", {2, 3}),
        ("December 2025 to February 2026", {12, 1, 2}),
        ("6 到 9 月", {6, 7, 8, 9}),
        ("first half of 2026", set()),
        ("you may see it", set()),
        ("EXP-0076: 110.74 USD (Per diem - New York, 2026-03-16)", {3}),
    ],
)
def test_months_of(text, months):
    assert months_of(text) == months


def test_roles_from_wording():
    text = "A100: $995.30 (Jan-Feb: $744.56 + March: $250.74); budget $7,500 - $6,984.90 = $515.10; cap USD 85.00 per day"
    got = dict(zip([m.raw for m in extract_mentions(text)], roles(text, extract_mentions(text)), strict=True))
    assert got["$744.56"] == "a part of the sum shown" and got["$515.10"] == "result of the calculation shown"
    assert got["$6,984.90"].startswith("a minuend") and got["USD 85.00"].startswith("an amount per unit")
    text = "1,003.10 EUR (1,073.12 USD)"
    assert roles(text, extract_mentions(text)) == ["source amount, before the conversion shown",
                                                   "converted amount, the result of the conversion shown"]  # fmt: skip


# --- F2: removal needs agreement; rechecks cannot flip a match -------------------------------------------------
def test_single_disagreeing_recompute_does_not_remove(env):
    """dev-19-like: the first recompute disagrees, a second one disagrees with it too: unconfirmed, the claim is
    kept (unchecked) and the reviser is not called."""
    draft = f"The speech project moved to H200 GPUs [{env.chunk}].\n- Its June-July 2024 GPU cost was $8,495.01 [{env.chunk}]."
    env.router.queues["numeric"] += recompute_script((4495.01, "USD", "2024", "speech"))
    env.router.queues["numeric"] += recompute_script((1000.0, "USD", "2024", "speech"))
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    v = run_verify(env, draft)
    c = v.claims[1]
    n = c.numbers[0]
    assert c.status == "unchecked" and n["outcome"] == "unverifiable" and n["unconfirmed"] == "value"
    assert "unconfirmed mismatch" in n["reason"] and "a second recomputation gave 1,000" in n["reason"]
    assert not env.router.calls["revise"] and v.answer == draft
    assert v.summary["numbers"]["unconfirmed"] == 1 and v.summary["work"]["recomputes"] == 2


def test_two_agreeing_recomputes_revise_a_wrong_number(env):
    """A real wrong number (cited evidence that cannot be replayed): two independent recomputes agree, so the claim
    is revised and the reviser is told to use the recomputed value."""
    claim = f"Its June-July 2024 GPU cost was $9,200.00 [{env.chunk}]."
    draft = f"The speech project moved to H200 GPUs [{env.chunk}].\n- {claim}"
    env.router.queues["numeric"] += recompute_script(GOOD) + recompute_script(GOOD)
    env.router.queues["text"] += [verdict("supported"), verdict("unsupported", "no cost in the notes"),
                                  verdict("supported")]  # fmt: skip
    env.router.queues["revise"] += [revise_to("Its June-July 2024 GPU cost was $8,495.01 [{vid}].",
                                              exclude=[env.chunk])]  # fmt: skip
    v = run_verify(env, draft)
    c = v.claims[1]
    assert c.status == "revised" and c.original == claim and c.numbers[0]["outcome"] == "match"
    problem = env.router.calls["revise"][0]["messages"][-1]["content"]
    assert "does not match the independent recomputation (two independent recomputations agree): 8,495.01" in problem
    assert "Use the recomputed value" in problem
    assert "(two independent recomputations agree)" in c.notes[0]
    assert v.answer.endswith(f"- Its June-July 2024 GPU cost was $8,495.01 [{c.evidence_ids[0]}].")
    assert v.summary["work"]["confirmed_by_agreement"] == 1


def test_noisy_recheck_cannot_flip_a_round_0_match(tmp_path):
    """A claim whose number matched on round 0 is revised for its text; the revision keeps the number, so the
    recheck does not recompute it (a noisy recompute is queued and never used) and the claim is revised, not
    removed. (freeze-7 text rule: one contradicted verdict decides.)"""
    env = make_env(tmp_path, ["verify.text_guard=false"])
    draft = f"The speech project's GPU cost in June-July 2024 was $8,495.01 on H200 GPUs [{env.draft_id}]."
    env.router.queues["numeric"] += recompute_script(GOOD)
    noisy = recompute_script((31464.89, "USD", "2024", "speech"))
    env.router.queues["numeric"] += noisy
    env.router.queues["text"] += [verdict("contradicted", "the evidence names another GPU type"), verdict("supported")]
    env.router.queues["revise"] += [fake_text(f"The speech project's GPU cost in June-July 2024 was $8,495.01 "
                                              f"[{env.draft_id}].")]  # fmt: skip
    v = run_verify(env, draft)
    (c,) = v.claims
    assert c.status == "revised" and c.numbers[0]["outcome"] == "match" and c.numbers[0]["kept_from_round_0"]
    assert len(env.router.calls["numeric"]) == 3 and env.router.queues["numeric"] == noisy
    assert v.summary["numbers"]["kept_from_round_0"] == 1


def test_changed_number_is_rechecked_alone(env):
    """A revision that changes one number: only that number is recomputed, the unchanged one is hidden as <#>."""
    draft = f"The speech project ran 3 jobs costing $9,200.00 in June-July 2024 [{env.chunk}]."
    env.router.queues["numeric"] += recompute_script((3, "jobs", "2024", "speech"), GOOD)
    env.router.queues["numeric"] += recompute_script((3, "jobs", "2024", "speech"), GOOD)  # agreement
    env.router.queues["numeric"] += recompute_script(GOOD)  # the recheck: N1 only
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    env.router.queues["revise"] += [revise_to("The speech project ran 3 jobs costing $8,495.01 in June-July 2024 "
                                              "[{vid}].", exclude=[env.chunk])]  # fmt: skip
    v = run_verify(env, draft)
    (c,) = v.claims
    recheck = numeric_users(env)[2]
    assert "ran <#> jobs costing $<N1> in June-July 2024" in recheck and "<N2>" not in recheck
    assert c.status == "revised" and [n["outcome"] for n in c.numbers] == ["match", "match"]
    assert c.numbers[0]["kept_from_round_0"] and not c.numbers[1].get("kept_from_round_0")


def test_replay_values_and_confirmation(env):
    assert replay_values(env.store, [env.draft_id, env.chunk, "sql:ffffffffffff"]) == [8495.01]
    calc = calculate(env.store, "4000 + 4495.01")
    assert replay_values(env.store, calc.evidence_ids) == [8495.01]
    # several results, or a table of rows: the number may be derived from them, so nothing is replayed
    assert replay_values(env.store, [env.june, env.july]) == []
    rows = run_sql(env.store, "SELECT month, cost FROM runs WHERE project = 'speech'").evidence_ids
    assert replay_values(env.store, rows) == []
    m = extract_mentions("$9,200.00")[0]
    n = {"recomputed": {"value": 8495.01}}
    assert replay_confirms(m, n, [8495.01], 0.005, 0.0)
    assert not replay_confirms(m, n, [9200.0, 8495.01], 0.005, 0.0)  # the cited results also give the draft value
    assert not replay_confirms(m, {"recomputed": {"value": 7000.0}}, [8495.01], 0.005, 0.0)
    k = extract_mentions("9.0 USD k")[0]
    assert not replay_confirms(k, {"recomputed": {"value": 15500.0}}, [9.0], 0.005, 0.0)  # read at its scale


def test_require_agreement_off_is_the_old_single_recompute(tmp_path):
    env = make_env(tmp_path, ["verify.require_agreement=false"])
    draft = f"The speech project moved to H200 GPUs [{env.chunk}].\n- Its June-July 2024 GPU cost was $9,200.00 [{env.chunk}]."
    env.router.queues["numeric"] += recompute_script(GOOD)
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    env.router.queues["revise"] += [fake_text("DELETE")]
    v = run_verify(env, draft)
    assert v.claims[1].status == "removed" and v.claims[1].numbers[0]["confirmed"] == "single"
    assert len(env.router.calls["numeric"]) == 3


# --- F9: reviser guardrail ------------------------------------------------------------------------------------------
def test_revision_that_rewrites_the_claim_is_rejected(env):
    """dev-15/dev-11: the reviser replaced a bullet by a copy of the lead; such a revision is rejected without a
    recheck and the claim keeps its round-0 result (a confirmed failure: removed)."""
    lead = f"The speech project moved to H200 GPUs [{env.chunk}]."
    draft = f"{lead}\n- Its June-July 2024 GPU cost was $9,200.00 [{env.chunk}]."
    env.router.queues["numeric"] += recompute_script(GOOD) + recompute_script(GOOD)
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    env.router.queues["revise"] += [fake_text(lead)]
    v = run_verify(env, draft)
    c = v.claims[1]
    assert c.status == "removed" and c.text == f"Its June-July 2024 GPU cost was $9,200.00 [{env.chunk}]."
    assert any(n.startswith("revision rejected") for n in c.notes) and c.original is None
    assert len(env.router.calls["text"]) == 2 and len(env.router.calls["numeric"]) == 6  # no recheck
    assert v.answer == lead and v.summary["work"]["revisions_rejected"] == 1
    assert {"agent": "verify", "event": "revise", "claim": 1, "round": 1, "rejected": True, "overlap": 0.0} in v.steps


def test_revision_overlap():
    assert revision_overlap("L40S: $2,197.22 (Jan-Feb: $2,167.79 + March: $29.43)",
                            "Project Ibis has $515.10 left of its Q1 2026 GPU budget [calc:a3410c2bda9a].") == 0  # fmt: skip
    assert revision_overlap("ranging from 42.18 to 80.00 USD [sql:03681b4a00ee].",
                            "ranging from 42.18 to 79.42 USD [sql:3148b12a223c].") == 1  # fmt: skip
    assert revision_overlap("**Q1 2026 Budget:** $7,500 (7.5k)", "The remaining Q1 2026 GPU budget is 515.0955 USD") < 0.5
    assert revision_overlap("The plan and its budget were approved.", "The plan was approved.") == 1
    assert revision_overlap("Anything.", "$5 [sql:aaaaaaaaaaaa]") == 1  # no content words: nothing new


# --- lead protection and re-assembly ----------------------------------------------------------------------------------
def test_label_line_is_never_promoted_to_first_position():
    ans = "The total is $5 [sql:aaaaaaaaaaaa].\n\n**Supporting details:**\n\n- June: $2 [sql:bbbbbbbbbbbb]"
    spans = locate(ans, split_claims(ans))
    assert assemble(ans, [(spans[0], "")]) == "- June: $2 [sql:bbbbbbbbbbbb]"
    headed = "## Answer\nThe total is $5 [sql:aaaaaaaaaaaa].\n- June: $2 [sql:bbbbbbbbbbbb]"
    spans = locate(headed, split_claims(headed))
    assert assemble(headed, [(spans[1], "")]) == "## Answer\nThe total is $5 [sql:aaaaaaaaaaaa]."  # a draft heading stays


def test_flag_and_attach_text():
    assert flag_text("The count is 23 [sql:aaaaaaaaaaaa].") == "The count is 23 (could not be verified) [sql:aaaaaaaaaaaa]."
    assert flag_text("The count is **23**") == "The count is **23** (could not be verified)"
    assert attach_ids("7 lines exceed the cap.", ["sql:aaaaaaaaaaaa"]) == "7 lines exceed the cap [sql:aaaaaaaaaaaa]."
    assert attach_ids("are **EXP-1, EXP-2**", ["sql:aaaaaaaaaaaa"]) == "are **EXP-1, EXP-2** [sql:aaaaaaaaaaaa]"


def test_text_failure_of_the_lead_is_flagged_never_abstains(tmp_path):
    """With lead_failure=abstain only agreeing recomputes contradicting the lead abstain; a text failure flags it."""
    env = make_env(tmp_path, ["verify.lead_failure=abstain"])
    lead = f"The speech project moved to B200 GPUs [{env.chunk}]."
    draft = f"{lead}\n- It cost $8,495.01 in June-July 2024 [{env.draft_id}]."
    env.router.queues["text"] += [verdict("contradicted", "the notes say H200"), verdict("contradicted", "H200"),
                                  verdict("supported")]  # fmt: skip
    env.router.queues["numeric"] += recompute_script(GOOD)
    env.router.queues["revise"] += [fake_text("DELETE")]
    v = run_verify(env, draft)
    assert not v.abstained and v.claims[0].status == "failed_kept"
    assert v.answer.splitlines()[0] == f"The speech project moved to B200 GPUs (could not be verified) [{env.chunk}]."


# --- F7: cost ---------------------------------------------------------------------------------------------------------
def joint_env(tmp_path):
    e = make_env(tmp_path, ["verify.joint_max_statements=4"])
    e.june = run_sql(e.store, JUNE_SQL).evidence_ids[0]
    e.july = run_sql(e.store, JULY_SQL).evidence_ids[0]
    return e


def test_joint_recompute_of_one_section(tmp_path):
    """Numeric claims under one label are recomputed in one verifier loop (one placeholder namespace, numbers still
    hidden); each claim's check then reads its values from the recompute cache."""
    env = joint_env(tmp_path)
    draft = f"**June-July 2024 costs:**\nJune 2024: $4,000.00 [{env.june}]\nJuly 2024: $4,495.01 [{env.july}]"
    env.router.queues["numeric"] += recompute_script((4000, "USD", "2024-06", "speech"),
                                                     (4495.01, "USD", "2024-07", "speech"))  # fmt: skip
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    v = run_verify(env, draft)
    assert [c.status for c in v.claims] == ["verified", "verified"]
    assert len(env.router.calls["numeric"]) == 3  # one loop (tool turn, note) and one JSON call for both claims
    (user,) = numeric_users(env)
    assert "Statements to check:\n1. June 2024: $<N1>\n2. July 2024: $<N2>" in user
    assert "4,000" not in user and "4,495" not in user and "4495" not in user
    schema = env.router.calls["numeric"][-1]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["placeholders"]["required"] == ["N1", "N2"]
    assert v.summary["work"]["joint_recomputes"] == 1 and v.summary["work"]["joint_statements"] == 2
    assert v.summary["work"]["cached_recomputes"] == 2 and v.summary["work"]["recomputes"] == 1
    assert {"agent": "verify", "event": "joint_recompute", "claims": [0, 1], "cached": [0, 1]} in v.steps


def test_joint_recompute_leaves_undetermined_claims_to_their_own_loop(tmp_path):
    """A statement the joint loop did not determine gets its own loop, as without joint recompute."""
    env = joint_env(tmp_path)
    draft = f"**June-July 2024 costs:**\nJune 2024: $4,000.00 [{env.june}]\nJuly 2024: $4,495.01 [{env.july}]"
    env.router.queues["numeric"] += recompute_script((4000, "USD", "2024-06", "speech"), (None, "USD", "", ""))
    env.router.queues["numeric"] += recompute_script((4495.01, "USD", "2024-07", "speech"), query=JULY_SQL)
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    v = run_verify(env, draft)
    assert [c.status for c in v.claims] == ["verified", "verified"] and len(env.router.calls["numeric"]) == 6
    single = numeric_users(env)[1]
    assert "Statement to check:\nJuly 2024: $<N1>" in single
    assert v.summary["work"]["joint_statements"] == 1 and v.summary["work"]["recomputes"] == 2


def test_joint_mismatch_is_confirmed_by_an_independent_single_recompute(tmp_path):
    """A mismatch from the joint loop is confirmed (or not) by a separate loop for that claim alone: agreement
    rechecks are never joint or cached."""
    env = joint_env(tmp_path)
    draft = f"**June-July 2024 costs:**\nJune 2024: $4,100.00 [{env.chunk}]\nJuly 2024: $4,495.01 [{env.july}]"
    env.router.queues["numeric"] += recompute_script((4000, "USD", "2024-06", "speech"),
                                                     (4495.01, "USD", "2024-07", "speech"))  # fmt: skip
    env.router.queues["numeric"] += recompute_script((4000, "USD", "2024-06", "speech"), query=JUNE_SQL)  # agreement
    env.router.queues["text"] += [verdict("supported"), verdict("supported"), verdict("supported")]
    env.router.queues["revise"] += [revise_to("June 2024: $4,000.00 [{vid}]", exclude=[env.chunk])]
    v = run_verify(env, draft)
    recheck = numeric_users(env)[1]
    assert "Statement to check:\nJune 2024: $<N1>" in recheck and "Statements to check" not in recheck
    june = v.claims[0]
    assert june.status == "revised" and june.numbers[0]["outcome"] == "match"
    assert v.summary["work"]["confirmed_by_agreement"] == 1



def test_joint_recompute_is_off_by_default_and_claims_are_checked_concurrently(tmp_path, monkeypatch):
    """Default `joint_max_statements: 1`: no joint pre-pass runs, so `max_parallel` claims are checked at once (each
    check here waits until all three are running)."""
    import threading
    from pathlib import Path

    from omnirag import verify as verify_mod

    default = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    assert default.verify.joint_max_statements == 1 and default.verify.max_parallel == 6
    env = make_env(tmp_path, ["verify.max_parallel=3"])
    barrier = threading.Barrier(3, timeout=5)
    monkeypatch.setattr(verify_mod._Verifier, "prefetch", lambda *a: pytest.fail("prefetch ran with joint off"))

    def check(self, index, text, evidence_ids, numeric, label, prior=None):
        barrier.wait()  # times out unless the three checks run concurrently
        return verify_mod._Check(text={"verdict": "supported", "quote": "", "reason": ""})

    monkeypatch.setattr(verify_mod._Verifier, "check", check)
    draft = f"- A cost $1 [{env.chunk}].\n- B cost $2 [{env.chunk}].\n- C cost $3 [{env.chunk}]."
    v = run_verify(env, draft)
    assert [c.status for c in v.claims] == ["verified"] * 3


def test_identical_recomputes_run_once_per_answer(tmp_path):
    draft_tpl = "## June-July\n- The speech project's GPU cost was $8,495.01 [{a}].\n\n## Summary\n" \
                "- The speech project's GPU cost was $8,495.01 [{b}]."  # fmt: skip
    env = make_env(tmp_path, ["verify.draft_context=none"])
    draft = draft_tpl.format(a=env.draft_id, b=env.chunk)
    env.router.queues["numeric"] += recompute_script(GOOD)
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    v = run_verify(env, draft)
    assert [c.status for c in v.claims] == ["verified", "verified"] and len(env.router.calls["numeric"]) == 3
    assert v.summary["work"] == {**v.summary["work"], "recomputes": 1, "cached_recomputes": 1}
    assert {"agent": "verify", "event": "recompute_cached", "label": "verifier[1]"} in v.steps

    env = make_env(tmp_path / "b", ["verify.draft_context=none", "verify.dedupe_recomputes=false"])
    env.router.queues["numeric"] += recompute_script(GOOD) + recompute_script(GOOD)
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    run_verify(env, draft_tpl.format(a=env.draft_id, b=env.chunk))
    assert len(env.router.calls["numeric"]) == 6


def test_reviser_thinking_is_off_by_default(env):
    draft = f"The speech project moved to H200 GPUs [{env.chunk}].\n- Its June-July 2024 GPU cost was $9,200.00 [{env.chunk}]."
    env.router.queues["numeric"] += recompute_script(GOOD) + recompute_script(GOOD)
    env.router.queues["text"] += [verdict("supported")] * 3
    env.router.queues["revise"] += [revise_to("Its June-July 2024 GPU cost was $8,495.01 [{vid}].", exclude=[env.chunk])]
    run_verify(env, draft)
    assert env.router.calls["revise"][0]["chat_template_kwargs"] == {"enable_thinking": False}  # revise_thinking
    assert env.router.calls["numeric"][0]["chat_template_kwargs"] == {"enable_thinking": False}  # loop_thinking false


# --- config -------------------------------------------------------------------------------------------------------------
def test_verification_correctness_settings(load):
    d = load_config().verify
    assert (d.require_agreement, d.max_recomputes, d.replay, d.lead_failure, d.min_revision_overlap) == (
        True, 3, True, "flag", 0.5
    )  # fmt: skip
    assert (d.tiebreak_scope, d.text_guard, d.flag_style) == ("lead", True, "footer")  # freeze-8 defaults
    assert (d.loop_thinking, d.revise_thinking, d.max_attached_ids, d.dedupe_recomputes) == (False, False, 6, True)
    assert load_config().limits["verifier_steps"] == 6
    f = load_config(FIXTURE_CONFIG).verify
    assert (f.require_agreement, f.max_recomputes, f.lead_failure, f.min_revision_overlap, f.loop_thinking) == (
        True, 2, "flag", 0.5, False
    )  # fmt: skip
    cfg = load(overrides=["verify.lead_failure=abstain", "verify.max_recomputes=3", "verify.min_revision_overlap=0"])
    assert (cfg.verify.lead_failure, cfg.verify.max_recomputes, cfg.verify.min_revision_overlap) == ("abstain", 3, 0)
    for bad in ("verify.lead_failure=delete", "verify.max_recomputes=0", "verify.min_revision_overlap=1.5",
                "verify.max_attached_ids=0"):  # fmt: skip
        with pytest.raises(ConfigError):
            load(overrides=[bad])


# --- isolation, extended -------------------------------------------------------------------------------------------------
def test_isolation_holds_on_the_new_paths(env):
    """Citation attach, agreement rechecks, replay, parent-line context and the reviser: no verifier model sees the
    agent's messages, its SQL, the draft's numbers (numeric verifier) or the draft's evidence ids (numeric verifier)."""
    ctx = env.factory()
    tools = build_tools(ctx, {"run_sql", "search", "read_source", "read_source_card", "calculate"})
    marker = "AGENT-SYSTEM-PROMPT-7f3a"

    def write_draft(payload):
        sid = SQL_ID.search(tool_text(payload)).group(0)
        return fake_text(f"The speech project's GPU cost in June-July 2024 was $8,495.01.\n\n**By project:**\n"
                         f"- **Speech (June-July 2024):** $8,495.01 [{sid}]\n  - It ran 3 jobs [{sid}].")  # fmt: skip

    env.router.queues["agent"] += [fake_tool_calls([("run_sql", {"query": DRAFT_SQL})]), write_draft]
    loop = run_loop([{"role": "system", "content": marker}, {"role": "user", "content": QUESTION}], tools, ctx, 4)
    assert DRAFT_SQL in json.dumps(loop.messages)

    env.router.queues["numeric"] += recompute_script(GOOD)  # the uncited lead: matched -> cited by the verifier
    env.router.queues["numeric"] += recompute_script(GOOD)  # the label line
    env.router.queues["numeric"] += recompute_script((2, "jobs", "2024", "speech"))  # sub-bullet: mismatch ...
    env.router.queues["numeric"] += recompute_script((2, "jobs", "2024", "speech"))  # ... confirmed by agreement
    # the revision's recheck reuses the first recompute (same masked statement): no further run
    env.router.queues["text"] += [verdict("supported")] * 3
    env.router.queues["revise"] += [revise_to("It ran 2 jobs [{vid}].", exclude=[env.draft_id])]
    v = verify(QUESTION, loop.text, split_claims(loop.text), env.factory)
    assert [c.status for c in v.claims] == ["verified", "verified", "revised"]
    assert CITED_BY_VERIFIER in v.claims[0].notes
    sent = env.router.verifier_payloads()
    for payload in sent:
        dumped = json.dumps(payload, ensure_ascii=False)
        assert DRAFT_SQL not in dumped and DRAFT_FRAGMENT not in dumped and marker not in dumped
    numeric = [c["messages"][1]["content"] for c in env.router.calls["numeric"]]
    assert all(env.draft_id not in u and "8,495.01" not in u and "3 jobs" not in u for u in numeric)
    assert "Speech (June-July 2024):** <#>" in numeric_users(env)[2]  # the parent line, numbers hidden
    assert len(numeric_users(env)) == 4 and v.summary["work"]["cached_recomputes"] == 1


def test_pipeline_reports_verification_summary(tmp_path):
    from tests.test_verify import draft_agent, rag_with

    root = tmp_path / "corpus"
    root.mkdir()
    (root / "runs.csv").write_text("project,month,cost\nspeech,2024-06,4000.0\nspeech,2024-07,4495.01\n")
    rag, router = rag_with(tmp_path, root, ["components.verification=true"])
    draft_agent(router, "$8,495.01")
    router.queues["numeric"] += recompute_script(GOOD)
    router.queues["text"] += [verdict("supported")]
    res = rag.answer(QUESTION, qid="q1")
    s = res.verification_summary
    assert s["draft"] == {"claims": 1, "cited": 1, "uncited": 0} and s["statuses"]["verified"] == 1
    assert s["final"] == {"claims": 1, "cited": 1} and s["numbers"]["match"] == 1 and not s["abstained"]
    again = QAResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert again.verification_summary == s

    rag, router = rag_with(tmp_path / "off", root, ["components.verification=false"])
    draft_agent(router, "$8,495.01")
    assert rag.answer(QUESTION).verification_summary is None
    skipped = verify(QUESTION, "Cannot determine: not in the data.", [], lambda: None)
    assert skipped.summary == {"skipped": "the draft abstains"}


def test_numeric_verifier_applies_the_row_exclusion_rule(env):
    """The verifier gets the agent's generic row-exclusion rule (no config, no draft content), so it checks the cards'
    documented exclusions instead of repeating the agent's blind spot (ANALYSIS.md §5, correlated errors)."""
    from omnirag.agent.prompts import ROW_RULE

    env.router.queues["numeric"] += recompute_script(GOOD)
    env.router.queues["text"] += [verdict("supported")]
    run_verify(env, f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{env.draft_id}].")
    system = env.router.calls["numeric"][0]["messages"][0]["content"]
    assert ROW_RULE.strip() in system and "{row_rule}" not in system


USD_K_SQL = "SELECT 7.5 AS budget_usd_k FROM runs WHERE project = 'vision'"  # one cell from a "USD k" column


def test_replay_never_confirms_a_scale_shifted_value(env):
    """Review finding: the draft says "$7,500 [sql:x]" and sql:x is the single cell 7.5 of a USD-k column. Replay and
    recompute read the same raw cell, so neither replay nor two agreeing 7.5 recomputes confirm a mismatch: the claim
    stays unconfirmed and the correct $7,500 survives, unrevised."""
    sid = run_sql(env.store, USD_K_SQL).evidence_ids[0]
    assert replay_values(env.store, [sid]) == [7.5]
    m = extract_mentions("$7,500")[0]
    assert not replay_confirms(m, {"recomputed": {"value": 7.5}}, [7.5], 0.005, 0.0)
    for shift in (7.5e-3, 7.5e6, 750_000.0, 75.0):  # 10^-6, 10^3 and x100 / /100 off the draft
        assert not replay_confirms(m, {"recomputed": {"value": 1.0}}, [shift], 0.005, 0.0)
    lead = f"The speech project moved to H200 GPUs [{env.chunk}]."
    claim = f"The vision project's Q3 budget is $7,500 [{sid}]."
    raw = (7.5, "USD", "", "vision project")
    env.router.queues["numeric"] += recompute_script(raw, query=USD_K_SQL) + recompute_script(raw, query=USD_K_SQL)
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    v = run_verify(env, f"{lead}\n- {claim}")
    c = v.claims[1]
    n = c.numbers[0]
    assert c.status == "unchecked" and n["outcome"] == "unverifiable" and n["unconfirmed"] == "value"
    assert n["scale_shifted"] and "a unit reading" in n["reason"] and "confirmed" not in n
    assert not env.router.calls["revise"] and v.answer == f"{lead}\n- {claim}"
    assert v.summary["work"]["confirmed_by_replay"] == 0 and v.summary["work"]["confirmed_by_agreement"] == 0


def test_agreement_is_any_two_recomputes(tmp_path):
    """With max_recomputes 3 (tie-breaks on every claim), R1 disagrees with R2 but R2 and R3 agree: confirmed by
    agreement on R2/R3's value."""
    env = make_env(tmp_path, ["verify.max_recomputes=3", "verify.tiebreak_scope=all"])
    draft = f"The speech project moved to H200 GPUs [{env.chunk}].\n- Its June-July 2024 GPU cost was $9,200.00 [{env.chunk}]."
    env.router.queues["numeric"] += recompute_script((1000.0, "USD", "2024", "speech"))
    env.router.queues["numeric"] += recompute_script(GOOD) + recompute_script(GOOD)
    env.router.queues["numeric"] += recompute_script(GOOD)  # the revision's recheck: R1 was outvoted, not reused
    env.router.queues["text"] += [verdict("supported"), verdict("supported"), verdict("supported")]
    env.router.queues["revise"] += [revise_to("Its June-July 2024 GPU cost was $8,495.01 [{vid}].", exclude=[env.chunk])]
    v = run_verify(env, draft)
    problem = env.router.calls["revise"][0]["messages"][-1]["content"]
    assert "(two independent recomputations agree): 8,495.01" in problem and "1,000" not in problem.split("Evidence:")[0]
    assert v.claims[1].status == "revised" and v.summary["work"]["confirmed_by_agreement"] == 1
    assert v.summary["work"]["recomputes"] == 4 and v.summary["work"]["cached_recomputes"] == 0

    env = make_env(tmp_path / "b", ["verify.max_recomputes=3", "verify.tiebreak_scope=all"])  # three values: never
    env.router.queues["numeric"] += recompute_script((1000.0, "USD", "2024", "speech"))
    env.router.queues["numeric"] += recompute_script(GOOD) + recompute_script((5000.0, "USD", "2024", "speech"))
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    v = run_verify(env, draft.replace("$9,200.00", "$9,300.00"))
    assert v.claims[1].status == "unchecked" and not env.router.calls["revise"]


def test_zero_drafts_are_never_scale_shifted(env):
    """Re-review: a draft of 0 must stay correctable (dev-12 answered "$0")."""
    from omnirag.verify.numeric import scale_shifted

    zero = extract_mentions("$0")[0]
    assert not any(scale_shifted(zero, v, 0.005, 0.0) for v in (12.0, 4000.0, 2.5e6, 0.0))
    assert scale_shifted(extract_mentions("$7,500")[0], 7.5, 0.005, 0.0)
    assert not scale_shifted(extract_mentions("$7,500")[0], 7.6, 0.005, 0.0)  # 1.3 % off: outside rel_tol

    # "0 runs" with two recomputes agreeing on 12: confirmed and revised
    lead = f"The speech project moved to H200 GPUs [{env.chunk}]."
    draft = f"{lead}\n- The vision project ran 0 runs in June-July 2024 [{env.chunk}]."
    twelve = (12, "runs", "2024", "vision project")
    env.router.queues["numeric"] += recompute_script(twelve) + recompute_script(twelve)
    env.router.queues["text"] += [verdict("supported"), verdict("supported"), verdict("supported")]
    env.router.queues["revise"] += [revise_to("The vision project ran 12 runs in June-July 2024 [{vid}].",
                                              exclude=[env.chunk])]  # fmt: skip
    v = run_verify(env, draft)
    c = v.claims[1]
    assert c.status == "revised" and "12 runs" in c.text and v.summary["work"]["confirmed_by_agreement"] == 1

    # "$0" whose one cited scalar result is 4000 and the recompute agrees: confirmed by the replay
    sid = run_sql(env.store, JUNE_SQL).evidence_ids[0]
    assert replay_confirms(zero, {"recomputed": {"value": 4000.0}}, replay_values(env.store, [sid]), 0.005, 0.0)
    # and the USD-k case is still not confirmed
    assert not replay_confirms(extract_mentions("$7,500")[0], {"recomputed": {"value": 7.5}}, [7.5], 0.005, 0.0)


# --- round 7: entries of a list or table (a bare `- <N1>` does not say which entry it is) -------------------------
RANKED_SQL = "SELECT cost FROM runs ORDER BY cost DESC"  # three rows: 4495.01, 4000.0, 1000.0
RANKED_Q = "What were the three highest monthly GPU costs?"
LEAD_IN = "The three highest monthly GPU costs were:"
TOP = (4495.01, "USD", "", "runs")  # what a recompute that ignores the item's position returns for every item


def ranked(env, *items, cite="each"):
    """A ranked list of `items` read off one multi-row result: each item cites it, or one citation follows the list."""
    sid = run_sql(env.store, RANKED_SQL).evidence_ids[0]
    if cite == "each":
        body = "\n".join(f"- {x} [{sid}]" for x in items)
    else:
        body = "\n".join(f"- {x}" for x in items) + f"\n\n[{sid}]"
    return sid, f"{LEAD_IN}\n\n{body}"


def text_users(env):
    return [c["messages"][1]["content"] for c in env.router.calls["text"]]


@pytest.mark.parametrize("cite", ["each", "once"])
def test_ranked_list_citing_one_result_keeps_every_item(env, cite):
    """Items 2 and 3 of a ranked list recomputed as entry 1 (the masked statements `- $<N1>` are identical): the
    recompute gave an earlier item's number, so the disagreement confirms nothing (no second recompute), and nothing
    is removed or revised. Each item's recompute is told its position, and is not shared with the other items."""
    _, draft = ranked(env, "$4,495.01", "$4,000.00", "$1,000.00", cite=cite)
    env.router.queues["numeric"] += recompute_script(TOP) + recompute_script(TOP) + recompute_script(TOP)
    env.router.queues["text"] += [verdict("supported")] * 3
    v = verify(RANKED_Q, draft, split_claims(draft), env.factory)
    assert [c.status for c in v.claims] == ["verified", "unchecked", "unchecked"]
    assert not env.router.calls["revise"] and v.summary["statuses"]["removed"] == 0
    assert strip_cites(v.answer) == strip_cites(draft)
    assert len(env.router.calls["numeric"]) == 9  # one recompute per item: no agreement recheck, none cached
    assert v.summary["work"]["other_entry_disputes"] == 2 and v.summary["work"]["cached_recomputes"] == 0
    for c in v.claims[1:]:
        n = c.numbers[0]
        assert n["outcome"] == "unverifiable" and n["unconfirmed"] == "value"
        assert "item 1 of the list states" in n["reason"]
    users = numeric_users(env)
    assert "Position of the statement: it is item 2 of 3 of a list" in users[1] and "entry 2 of that order" in users[1]
    assert "item 3 of 3" in users[2] and "item 1 of 3" in users[0]
    assert all("Where it stands: it is item" in u and LEAD_IN in u for u in text_users(env))


def strip_cites(text):
    return re.sub(r"\s*\[[a-z]+:[^\]]+\]", "", text).strip()


def test_entry_recomputed_as_a_later_entry_goes_to_agreement(env):
    """Only an earlier entry's numbers (or the list length) mark a recompute as aimed at another entry: item 1, whose
    two recomputes agree on item 2's number, is confirmed like any claim (the lead: kept with the flag)."""
    _, draft = ranked(env, "$4,495.01", "$4,000.00", "$1,000.00")
    second = (4000.0, "USD", "", "runs")
    env.router.queues["numeric"] += (recompute_script(second) * 3 + recompute_script((1000.0, "USD", "", "runs")))
    env.router.queues["text"] += [verdict("supported")] * 3
    env.router.queues["revise"] += [fake_text("DELETE")]
    v = verify(RANKED_Q, draft, split_claims(draft), env.factory)
    assert [c.status for c in v.claims] == ["failed_kept", "verified", "verified"]
    assert v.summary["work"]["confirmed_by_agreement"] == 1 and v.summary["work"]["other_entry_disputes"] == 0


def test_items_with_their_own_citations_keep_values_another_item_states(env):
    """Items that cite their own one-row results (not a shared table): a recompute of item 2 that returns item 1's
    value checked item 1 (the masked statements are the same), so it is not confirmed and item 2 stays as drafted."""
    draft = f"{LEAD_IN}\n\n- $4,495.01 [{env.july}]\n- $4,000.00 [{env.june}]"
    env.router.queues["numeric"] += recompute_script(TOP) + recompute_script(TOP)
    env.router.queues["text"] += [verdict("supported")] * 2
    v = verify(RANKED_Q, draft, split_claims(draft), env.factory)
    assert [c.status for c in v.claims] == ["verified", "unchecked"] and v.answer == draft
    assert "item 1 of the list states" in v.claims[1].numbers[0]["reason"]
    assert not env.router.calls["revise"] and len(env.router.calls["numeric"]) == 6


def test_named_items_are_confirmed_as_any_claim(env):
    """`June 2024: $<N1>` and `July 2024: $<N1>` are told apart by their words: a value another item states is a
    real disagreement there, confirmed by agreement and revised as before."""
    draft = f"Monthly costs:\n\n- July 2024: $4,495.01 [{env.july}]\n- June 2024: $4,100.00 [{env.chunk}]"
    env.router.queues["numeric"] += recompute_script((4495.01, "USD", "2024-07", "speech"))
    env.router.queues["numeric"] += recompute_script((4000, "USD", "2024-06", "speech")) * 2
    env.router.queues["text"] += [verdict("supported")] * 3
    env.router.queues["revise"] += [revise_to("June 2024: $4,000.00 [{vid}]", exclude=[env.chunk])]
    v = run_verify(env, draft)
    assert v.claims[1].status == "revised" and "$4,000.00" in v.claims[1].text
    assert v.summary["work"]["other_entry_disputes"] == 0


@pytest.mark.parametrize(("reply", "status", "line"), [
    ("$1,000.00 [{vid}]", "revised", "- $1,000.00 [{sid}]"),  # corrected to its own entry: accepted
    ("DELETE", "removed", None),
    ("$1,000.00 DELETE", "removed", None),  # a reply that ends with DELETE is a deletion
])  # fmt: skip
def test_really_wrong_item_is_still_corrected(env, reply, status, line):
    """Item 3 states a value that is in no row of the cited result, and two recomputes agree on another value that no
    other item states: a confirmed mismatch, revised or removed exactly as before."""
    _, draft = ranked(env, "$4,495.01", "$4,000.00", "$1,200.00")
    third = (1000.0, "USD", "", "runs")
    env.router.queues["numeric"] += (recompute_script(TOP) + recompute_script((4000.0, "USD", "", "runs"))
                                     + recompute_script(third) + recompute_script(third, query=RANKED_SQL)
                                     + recompute_script(third, query=RANKED_SQL))  # the revision's recheck  # fmt: skip
    env.router.queues["text"] += [verdict("supported")] * 4
    env.router.queues["revise"] += [revise_to(reply, exclude=[env.chunk])
                                    if "{vid}" in reply else fake_text(reply)]  # fmt: skip
    v = verify(RANKED_Q, draft, split_claims(draft), env.factory)
    c = v.claims[2]
    assert c.status == status and v.summary["work"]["confirmed_by_agreement"] == 1
    assert v.summary["work"]["other_entry_disputes"] == 0 and v.summary["work"]["revisions_duplicate"] == 0
    if line is None:
        assert "$1,200.00" not in v.answer and v.answer.count("\n- ") == 2
    else:
        assert v.answer.splitlines()[-1].startswith("- $1,000.00 [")
        assert "item 3 of 3" in numeric_users(env)[-1]  # the recheck of the revision keeps the position


def test_reviser_reply_with_delete_inside_is_a_deletion_only_when_it_adds_the_word(env):
    """M1: a reply is a deletion when it ends with DELETE, or contains the word while the statement does not; a
    statement about a DELETE job may keep the word."""
    from omnirag.verify.revise import revise_claim

    statement = "The nightly DELETE job removed 3 rows."
    env.router.queues["revise"] += [fake_text("The nightly DELETE job removed 4 rows."),
                                    fake_text("The job removed 4 rows. DELETE"),
                                    fake_text("DELETE this: the job removed 4 rows.")]  # fmt: skip
    assert revise_claim("Q?", statement, ["4 rows"], [], "sentence", env.factory()) == \
        "The nightly DELETE job removed 4 rows."  # fmt: skip
    assert revise_claim("Q?", statement, ["4 rows"], [], "sentence", env.factory()) is None
    assert revise_claim("Q?", "The job removed 3 rows.", ["4 rows"], [], "sentence", env.factory()) is None


def test_revision_into_another_item_is_a_failed_revision(env):
    """A confirmed mismatch (two recomputes agree on 1,000) whose revision restates item 2 (`$4,000.00`), a value
    the recomputation did not give: the copy is refused like a rewritten claim, and the item, wrong, is removed."""
    sid, draft = ranked(env, "$4,495.01", "$4,000.00", "$1,200.00")
    third = (1000.0, "USD", "", "runs")
    env.router.queues["numeric"] += (recompute_script(TOP) + recompute_script((4000.0, "USD", "", "runs"))
                                     + recompute_script(third) + recompute_script(third, query=RANKED_SQL))  # fmt: skip
    env.router.queues["text"] += [verdict("supported")] * 3
    env.router.queues["revise"] += [fake_text(f"$4,000.00 [{sid}]")]
    v = verify(RANKED_Q, draft, split_claims(draft), env.factory)
    c = v.claims[2]
    assert c.status == "removed" and "$1,200.00" not in v.answer and v.answer.count("\n- ") == 2
    assert c.numbers[0]["outcome"] == "mismatch" and c.numbers[0]["confirmed"] == "agreement"
    assert any("revision refused" in x and "item 2 of the list" in x for x in c.notes)
    assert v.summary["work"]["revisions_duplicate"] == 1 and len(env.router.calls["numeric"]) == 12  # no recheck


def test_revision_into_the_entry_the_recompute_checked_keeps_the_draft(env):
    """C2: two recomputes of the June item both give the July item's cost (confirmed: the items are told apart by
    their words), and the reviser copies the July item. The agreed value is that entry's own number, so the
    recomputation checked it: the June item is kept as drafted, unchecked."""
    draft = (f"Monthly costs:\n\n- Speech project, July 2024: $4,495.01 [{env.july}]\n"
             f"- Speech project, June 2024: $4,000.00 [{env.june}]")  # fmt: skip
    env.router.queues["numeric"] += recompute_script(TOP) * 3
    env.router.queues["text"] += [verdict("supported")] * 2
    env.router.queues["revise"] += [fake_text(f"Speech project, July 2024: $4,495.01 [{env.july}]")]
    v = run_verify(env, draft)
    c = v.claims[1]
    assert c.status == "unchecked" and v.answer == draft and c.numbers[0]["outcome"] == "unverifiable"
    assert v.summary["work"]["confirmed_by_agreement"] == 1 and v.summary["work"]["revisions_duplicate"] == 1


H200 = "The speech project moved to H200 GPUs [{chunk}]."  # a numberless lead, so list items can be removed


def two_item_list(env, sql, lead_in, *items):
    sid = run_sql(env.store, sql).evidence_ids[0]
    body = "\n".join(f"- {x} [{sid}]" for x in items)
    return sid, f"{H200.format(chunk=env.chunk)}\n\n{lead_in}\n\n{body}"


def test_value_picked_at_the_wrong_rank_of_an_unsorted_result_is_caught(env):
    """C1: item 2 quotes row 3 of an unsorted result (rows 4,000 / 4,495.01 / 1,000; the quoted rows increase, so it
    counts as quoted), but two recomputes agree on 4,000, a row no entry quotes and no item states: confirmed."""
    _, draft = two_item_list(env, "SELECT cost FROM runs", "The two highest monthly GPU costs were:",
                             "$4,495.01", "$1,000.00")  # fmt: skip
    env.router.queues["numeric"] += recompute_script(TOP) + recompute_script((4000.0, "USD", "", "runs")) * 2
    env.router.queues["text"] += [verdict("supported")] * 3
    env.router.queues["revise"] += [fake_text("DELETE")]
    v = verify("What were the two highest monthly GPU costs?", draft, split_claims(draft), env.factory)
    assert v.claims[2].status == "removed" and v.claims[2].numbers[0]["confirmed"] == "agreement"
    assert "$1,000.00" not in v.answer and v.summary["work"]["other_entry_disputes"] == 0


def test_misordered_list_is_caught(env):
    """C1/N1: `4,495.01 / 1,000 / 4,000` read off a result sorted `4,495.01 / 4,000 / 1,000`: two recomputes of item
    2 agree on 4,000, and the reviser does as told and writes `$4,000.00`, a copy of item 3. Item 2 is alike (only its
    number tells it apart), so the copy is a failed revision: the wrong item is removed, not kept as drafted. (Item 3,
    recomputed as item 2's 1,000, an earlier entry, stays unchecked.)"""
    sid, draft = two_item_list(env, RANKED_SQL, LEAD_IN, "$4,495.01", "$1,000.00", "$4,000.00")
    second = (4000.0, "USD", "", "runs")
    env.router.queues["numeric"] += (recompute_script(TOP) + recompute_script(second) * 2
                                     + recompute_script((1000.0, "USD", "", "runs")))  # fmt: skip
    env.router.queues["text"] += [verdict("supported")] * 4
    env.router.queues["revise"] += [fake_text(f"$4,000.00 [{sid}]")]
    v = verify(RANKED_Q, draft, split_claims(draft), env.factory)
    assert [c.status for c in v.claims] == ["verified", "verified", "removed", "unchecked"]
    assert v.claims[2].numbers[0]["confirmed"] == "agreement" and v.summary["work"]["revisions_duplicate"] == 1
    assert f"- $1,000.00 [{sid}]" not in v.answer and v.answer.count("$4,000.00") == 1


def test_wrong_query_item_whose_agreed_value_is_in_no_row_is_caught(env):
    """C1: a list read off the wrong query (one project only) quotes its rows at their places, but item 1's two
    recomputes agree on 1,000, which is in no row and no item states: confirmed and removed."""
    _, draft = two_item_list(env, "SELECT cost FROM runs WHERE project = 'speech' ORDER BY cost ASC",
                             "The two lowest monthly GPU costs were:", "$4,000.00", "$4,495.01")  # fmt: skip
    first = (1000.0, "USD", "", "runs")
    env.router.queues["numeric"] += recompute_script(first) * 2 + recompute_script((4000.0, "USD", "", "runs"))
    env.router.queues["text"] += [verdict("supported")] * 3
    env.router.queues["revise"] += [fake_text("DELETE")]
    v = verify("What were the two lowest monthly GPU costs?", draft, split_claims(draft), env.factory)
    assert v.claims[1].status == "removed" and v.claims[1].numbers[0]["confirmed"] == "agreement"


def test_list_entries_stay_out_of_joint_loops(tmp_path):
    """I2: a joint loop does not see positions, so list entries never join one; each gets its own loop."""
    env = joint_env(tmp_path)
    _, draft = ranked(env, "$4,495.01", "$4,000.00", "$1,000.00")
    env.router.queues["numeric"] += (recompute_script(TOP) + recompute_script((4000.0, "USD", "", "runs"))
                                     + recompute_script((1000.0, "USD", "", "runs")))  # fmt: skip
    env.router.queues["text"] += [verdict("supported")] * 3
    v = verify(RANKED_Q, draft, split_claims(draft), env.factory)
    assert [c.status for c in v.claims] == ["verified"] * 3
    assert v.summary["work"]["joint_recomputes"] == 0
    users = numeric_users(env)
    assert len(users) == 3 and all("Statements to check" not in u and "Position of the statement" in u for u in users)


def test_quoted_item_contradicted_by_the_text_check_is_flagged_not_removed(env):
    """The text check calls an item that is its row of its cited result `contradicted` (it read `$1,000.00` against
    a cell of 1000.0), and its recompute checked entry 1: the deterministic quotation wins, the item is kept with the
    inline flag, never revised."""
    sid, draft = ranked(env, "$4,495.01", "$4,000.00", "$1,000.00")
    env.router.queues["numeric"] += (recompute_script(TOP) + recompute_script((4000.0, "USD", "", "runs"))
                                     + recompute_script(TOP))  # fmt: skip
    env.router.queues["text"] += [verdict("supported"), verdict("supported"),
                                  verdict("contradicted", reason="the evidence says 1000.0, not 1,000.00")]  # fmt: skip
    v = verify(RANKED_Q, draft, split_claims(draft), env.factory)
    c = v.claims[2]
    assert c.status == "unchecked" and c.text_check["verdict"] == "unsupported"
    assert c.text_check["quoted_verdict"] == "contradicted" and c.text == f"$1,000.00 (could not be verified) [{sid}]"
    assert not env.router.calls["revise"] and len(env.router.calls["numeric"]) == 9


def test_named_entry_with_a_rank_word_contradicted_is_still_revised(env):
    """I3: `vision: $1,000.00, the highest project` quotes its row at its place, but its words set it apart from the
    other entry: the text check's contradiction (it is not the highest) stands, and the reviser corrects it."""
    sql = "SELECT project, SUM(cost) FROM runs GROUP BY project ORDER BY 2 DESC"
    sid = run_sql(env.store, sql).evidence_ids[0]
    draft = f"Total cost per project:\n\n- speech: $8,495.01 [{sid}]\n- vision: $1,000.00, the highest project [{sid}]"
    env.router.queues["numeric"] += (recompute_script((8495.01, "USD", "", "speech"))
                                     + recompute_script((1000.0, "USD", "", "vision")))  # fmt: skip
    env.router.queues["text"] += [verdict("supported"), verdict("contradicted", reason="speech is the highest"),
                                  verdict("supported")]  # fmt: skip
    env.router.queues["compare"] += [compared("vision", "max", speech=8495.01, vision=1000.0)]  # code: not the highest
    env.router.queues["revise"] += [fake_text(f"vision: $1,000.00, the lowest project [{sid}]")]
    v = run_verify(env, draft)
    c = v.claims[1]
    assert c.status == "revised" and "lowest" in c.text and "quoted_verdict" not in (v.claims[1].text_check or {})
    assert c.numbers[0]["outcome"] == "match"  # the revision kept the matched number


def test_table_rows_quoting_one_result_are_kept(env):
    """Rows of a table read off one result, cited once after the table, whose masked statements are the same
    (`speech | <#>`): a row recomputed as the other row is kept, and the recompute is told it is row 2."""
    sql = "SELECT project, cost FROM runs WHERE project = 'speech' ORDER BY cost DESC"
    sid = run_sql(env.store, sql).evidence_ids[0]
    draft = f"Speech project costs, highest first:\n\n| Project | Cost |\n|---|---|\n| speech | 4,495.01 |\n" \
            f"| speech | 4,000.00 |\n\n[{sid}]"  # fmt: skip
    env.router.queues["numeric"] += recompute_script(TOP) + recompute_script(TOP)
    env.router.queues["text"] += [verdict("supported")] * 2
    v = run_verify(env, draft)
    assert [c.status for c in v.claims] == ["verified", "unchecked"] and not env.router.calls["revise"]
    assert "row 1 of the table states" in v.claims[1].numbers[0]["reason"]
    assert "it is row 2 of 2 of a table" in numeric_users(env)[1]


def test_table_row_revised_into_the_row_the_recompute_checked_keeps_the_draft(env):
    """C2, table form: rows told apart by a date (`2024-06 | <#>`) are checked as any claim; two recomputes that both
    give the July row's cost confirm a mismatch, and the reviser copies the July row. The agreed value is that row's
    own number: the copy is refused and the June row stays as drafted."""
    sql = "SELECT month, cost FROM runs WHERE project = 'speech' ORDER BY cost DESC"
    sid = run_sql(env.store, sql).evidence_ids[0]
    draft = f"Speech project costs, highest first:\n\n| Month | Cost |\n|---|---|\n| 2024-07 | 4,495.01 |\n" \
            f"| 2024-06 | 4,000.00 |\n\n[{sid}]"  # fmt: skip
    env.router.queues["numeric"] += recompute_script(TOP) * 3
    env.router.queues["text"] += [verdict("supported")] * 2
    env.router.queues["revise"] += [fake_text(f"2024-07 | 4,495.01 [{sid}]")]
    v = run_verify(env, draft)
    assert [c.status for c in v.claims] == ["verified", "unchecked"] and "\n| 2024-06 | 4,000.00 |\n" in v.answer
    assert v.claims[1].text == "2024-06 | 4,000.00" and v.claims[1].evidence_ids == [sid]
    assert v.summary["work"]["confirmed_by_agreement"] == 1 and v.summary["work"]["revisions_duplicate"] == 1


def test_quoted_rows_need_every_number_and_text_cell():
    """`quoted_rows`: every asserted number in one row, and the row's text cells written in the item."""
    from omnirag.verify.numeric import quoted_rows, result_rows

    class Store:
        def resolve(self, i):
            rows = {"sql:aaaaaaaaaaaa": [["North", 120, 7], ["South", 95, 3]], "sql:bbbbbbbbbbbb": [[5]]}[i]
            return SimpleNamespace(kind="sql", data={"rows": rows})

    rows = result_rows(Store(), "sql:aaaaaaaaaaaa")

    def q(text):
        return quoted_rows(rows, extract_mentions(text), text, 0.005, 0.0)

    assert q("South: 95 runs (3 failed)") == [1] and q("North: 120 runs") == [0]
    assert q("North: 95 runs") == []  # 95 is South's
    assert q("South: 96 runs") == []  # not in the result
    assert result_rows(Store(), "sql:bbbbbbbbbbbb") == []  # a one-row result is the scalar replay's case


def test_tables_without_outer_pipes_are_groups():
    """M3: `a | b` rows under a separator row form a table of their own (entries with positions)."""
    from omnirag.verify import _group_lines

    lines = ["Costs:", "", "Month | Cost", "---|---", "2024-07 | 4,495.01", "2024-06 | 4,000.00", "", "Done."]
    kind, rows, shared, header = _group_lines(lines, 5)
    assert (kind, rows, header) == ("table", [4, 5], "Month | Cost") and 7 in shared
    assert _group_lines(["a | b", "c | d"], 0) is None  # no separator row: not a table


def test_plain_number_without_unit_matches_a_percentage_recompute_of_the_same_value():
    """`- 25` under a lead-in naming a percent column: a recomputed 25 % is the same number (match, with a note);
    `25 runs` against 25 % stays a unit mismatch."""
    from omnirag.verify.numeric import compare

    def judge(text, unit_written):
        m = extract_mentions(text)[0]
        rec = {"value": 25, "unit": "%", "period": "", "entity": "", "evidence_ids": ["sql:aaaaaaaaaaaa"]}
        return compare(m, "N1", rec, ["sql:aaaaaaaaaaaa"], rel_tol=0.005, count_rel_tol=0.0, years=set(),
                       quarters=set(), scope="", unit_written=unit_written)  # fmt: skip

    ok = judge("25", False)
    assert ok["outcome"] == "match" and "writes no unit, the recomputation %" in ok["reason"]
    assert judge("25 runs", True)["mismatch"] == "unit"


# --- freeze-8 R3/F1: a text contradiction acts only when confirmed --------------------------------------------------
COUNT_SQL = "SELECT project, COUNT(*) AS runs FROM runs GROUP BY project"


def test_superlative_over_a_count_table_is_compared_in_code(env):
    """B7 OOLONG-084-like: "vision is the least common project" against a `project | runs` table (speech 2, vision 1);
    the text check misreads it as contradicted, the extracted values compared in code support it: verified, kept."""
    sid = run_sql(env.store, COUNT_SQL).evidence_ids[0]
    draft = f"The least common project in the runs is vision [{sid}]."
    env.router.queues["text"] += [verdict("contradicted", "speech is the less common one"), verdict("supported")]
    env.router.queues["compare"] += [compared("vision", "min", speech=2, vision=1)]
    v = run_verify(env, draft)
    (c,) = v.claims
    assert c.status == "verified" and v.answer == draft and not env.router.calls["revise"]
    assert c.text_check["verdict"] == "supported" and c.text_check["unconfirmed_verdict"] == "contradicted"
    assert c.text_check["compared"]["values"] == {"speech": 2.0, "vision": 1.0} and len(env.router.calls["text"]) == 2
    assert v.summary["work"]["text_comparisons"] == 1


def test_superlative_that_code_refutes_is_revised(env):
    sid = run_sql(env.store, COUNT_SQL).evidence_ids[0]
    draft = f"The most common project in the runs is vision [{sid}]."
    env.router.queues["text"] += [verdict("contradicted", "speech has more runs"), verdict("supported")]
    env.router.queues["compare"] += [compared("vision", "max", speech=2, vision=1)]
    env.router.queues["revise"] += [fake_text(f"The most common project in the runs is speech [{sid}].")]
    v = run_verify(env, draft)
    (c,) = v.claims
    assert c.status == "revised" and "speech" in c.text and c.notes
    assert v.summary["work"]["text_contradictions_confirmed"] == 1


def test_extracted_values_not_in_the_result_fall_back_to_a_second_check(env):
    """An extraction whose value is no row of the cited result is not trusted; the second text check disagrees with
    the first, so the contradiction is unconfirmed: the claim is kept (flagged), never revised."""
    sid = run_sql(env.store, COUNT_SQL).evidence_ids[0]
    draft = f"The least common project in the runs is vision [{sid}]."
    env.router.queues["text"] += [verdict("contradicted", "misread"), verdict("supported")]
    env.router.queues["compare"] += [compared("vision", "min", speech=2, vision=7)]
    v = run_verify(env, draft)
    (c,) = v.claims
    assert c.status == "unchecked" and not env.router.calls["revise"] and len(env.router.calls["text"]) == 2
    assert c.text_check["unconfirmed_verdict"] == "contradicted" and c.text_check["second_check"]["verdict"] == "supported"
    first, second = (c["messages"][0]["content"] for c in env.router.calls["text"])
    assert "Read every row" in second and "Read every row" not in first and "misread" not in second


def test_contradiction_from_cut_evidence_is_not_acted_on(tmp_path):
    env = make_env(tmp_path, ["verify.evidence_chars=40"])
    draft = f"The speech project moved to B200 GPUs [{env.chunk}]."
    env.router.queues["text"] += [verdict("contradicted", "the notes say H200")]
    v = run_verify(env, draft)
    (c,) = v.claims
    assert c.status == "unchecked" and not env.router.calls["revise"] and len(env.router.calls["text"]) == 1
    assert "cut for length" in c.text_check["reason"] and c.text_check["evidence_cut"] == [env.chunk]


def test_text_contradiction_never_rewrites_an_uncontradicted_number(env):
    """core_hard-14#1-like: "2 runs" cites two results; the recomputes disagree (unconfirmed), two text checks call it
    contradicted, and the reviser rewrites the count from one of the results: refused, the draft is kept flagged."""
    draft = f"The speech project had 2 runs in June-July 2024 [{env.june}] [{env.july}]."
    env.router.queues["numeric"] += (recompute_script((1, "runs", "2024-06 to 2024-07", "speech"))
                                     + recompute_script((3, "runs", "2024-06 to 2024-07", "speech")))  # fmt: skip
    env.router.queues["text"] += [verdict("contradicted", "the evidence shows 1 run"), verdict("contradicted", "1 run")]
    env.router.queues["revise"] += [fake_text(f"The speech project had 1 run in June-July 2024 [{env.june}].")]
    v = run_verify(env, draft)
    (c,) = v.claims
    assert c.status == "unchecked" and c.numbers[0]["outcome"] == "unverifiable" and c.numbers[0]["unconfirmed"]
    assert "2 runs" in v.answer and "1 run " not in v.answer and v.summary["work"]["revisions_protected"] == 1
    assert any("which the recomputation did not contradict" in n for n in c.notes)


# --- freeze-8 F3: a third recompute breaks a tie between two disagreeing ones (majority of 3) ----------------------
def tiebreak_env(tmp_path, *more):
    return make_env(tmp_path, ["verify.max_recomputes=3", *more])


LEAD_WRONG = "The speech project's GPU cost in June-July 2024 was $8,100.00 [{a}] [{b}]."


def test_tiebreak_confirms_when_the_third_agrees_with_one(tmp_path):
    """core_hard-10#3-like: r1 gives the right value, r2 another one; r3 agrees with r1: confirmed, revised."""
    env = tiebreak_env(tmp_path)
    june, july = (run_sql(env.store, q).evidence_ids[0] for q in (JUNE_SQL, JULY_SQL))
    draft = LEAD_WRONG.format(a=june, b=july)
    env.router.queues["numeric"] += (recompute_script(GOOD) + recompute_script((4000.0, "USD", "2024-06", "speech"))
                                     + recompute_script((8495.0, "USD", "2024-06 to 2024-07", "speech")))  # fmt: skip
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    env.router.queues["revise"] += [revise_to("The speech project's GPU cost in June-July 2024 was $8,495.01 [{vid}].",
                                              exclude=[june, july])]  # fmt: skip
    v = run_verify(env, draft)
    (c,) = v.claims
    assert c.status == "revised" and "$8,495.01" in c.text
    assert v.summary["work"]["recomputes"] == 3 and v.summary["work"]["confirmed_by_tiebreak"] == 1  # recheck: cached
    assert "two independent recomputations agree" in env.router.calls["revise"][0]["messages"][1]["content"]


def test_tiebreak_matching_the_draft_is_no_majority(tmp_path):
    env = tiebreak_env(tmp_path)
    june, july = (run_sql(env.store, q).evidence_ids[0] for q in (JUNE_SQL, JULY_SQL))
    draft = LEAD_WRONG.format(a=june, b=july)
    env.router.queues["numeric"] += (recompute_script(GOOD) + recompute_script((4000.0, "USD", "2024-06", "speech"))
                                     + recompute_script((8100.0, "USD", "2024-06 to 2024-07", "speech")))  # fmt: skip
    env.router.queues["text"] += [verdict("supported")]
    v = run_verify(env, draft)
    (c,) = v.claims
    n = c.numbers[0]
    assert c.status == "unchecked" and n["outcome"] == "unverifiable" and n["unconfirmed"] == "value"
    assert n["tiebreak"].startswith("no majority") and "later recomputations gave 4,000, 8,100" in n["reason"]
    assert not env.router.calls["revise"] and v.summary["work"]["tiebreak_recomputes"] == 1


def test_tiebreak_runs_for_the_lead_only_and_not_after_a_missing_value(tmp_path):
    env = tiebreak_env(tmp_path)
    draft = f"The speech project moved to H200 GPUs [{env.chunk}].\n- Its June-July 2024 GPU cost was $8,100.00 [{env.chunk}]."
    env.router.queues["numeric"] += (recompute_script(GOOD) + recompute_script((4000.0, "USD", "2024-06", "speech")))
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    v = run_verify(env, draft)
    assert v.claims[1].numbers[0]["unconfirmed"] and v.summary["work"]["recomputes"] == 2  # not the lead: no 3rd

    env = tiebreak_env(tmp_path / "b")
    draft = f"The speech project's GPU cost in June-July 2024 was $8,100.00 [{env.chunk}]."
    env.router.queues["numeric"] += (recompute_script(GOOD) + recompute_script((None, "USD", "", "speech")))
    env.router.queues["text"] += [verdict("supported")]
    v = run_verify(env, draft)
    assert v.claims[0].numbers[0]["unconfirmed"] and v.summary["work"]["recomputes"] == 2  # no 2nd value: no tie

    env = tiebreak_env(tmp_path / "c", "verify.tiebreak_scope=all")
    draft = f"The speech project moved to H200 GPUs [{env.chunk}].\n- Its June-July 2024 GPU cost was $8,100.00 [{env.chunk}]."
    env.router.queues["numeric"] += (recompute_script(GOOD) + recompute_script((4000.0, "USD", "2024-06", "speech"))
                                     + recompute_script((7000.0, "USD", "2024", "speech")))  # fmt: skip
    env.router.queues["text"] += [verdict("supported"), verdict("supported")]
    v = run_verify(env, draft)
    assert v.claims[1].numbers[0]["unconfirmed"] and v.summary["work"]["tiebreak_recomputes"] == 1


# --- freeze-8 F6: a row tied with the entry's own at the list boundary is a match -----------------------------------
def dept_env(tmp_path, *more):
    from omnirag.store import ColumnSpec

    env = make_env(tmp_path, list(more))
    f = tmp_path / "depts.csv"
    f.write_text("d")
    sid = env.store.add_source("depts.csv", f, "csv", "p")
    env.store.add_table(sid, None, "csv", [ColumnSpec("dept", "INTEGER"), ColumnSpec("employees", "INTEGER")],
                        [(12, 90), (36, 69), (31, 69), (5, 40)])  # fmt: skip
    env.ranked = run_sql(env.store, "SELECT dept, employees FROM depts ORDER BY employees DESC").evidence_ids[0]
    return env


TOP2_Q = "Which 2 departments have the most employees?"


def test_entry_tied_at_the_list_boundary_is_a_match(tmp_path):
    """B7 DataBench-031-like: "36 (69 employees)" is the 2nd of 2; both recomputes pick 31, also at 69 employees,
    which no entry lists: a tie at the boundary, kept as a match (no agreement recompute, no revision)."""
    env = dept_env(tmp_path)
    draft = f"The two largest departments:\n\n- **12** (90 employees)\n- **36** (69 employees)\n\n[{env.ranked}]"
    env.router.queues["numeric"] += recompute_script((12, "", "", "dept 12"), (90, "employees", "", ""))
    env.router.queues["numeric"] += recompute_script((31, "", "", "dept 31"), (69, "employees", "", ""))
    env.router.queues["text"] += [verdict("supported")] * 3
    v = verify(TOP2_Q, draft, split_claims(draft), env.factory)
    entry = v.claims[-1]
    assert entry.status == "verified" and entry.numbers[0]["outcome"] == "match" and entry.numbers[0]["tied"] in ("value", "entity")
    assert "tied at the list's boundary" in entry.numbers[0]["reason"] and not env.router.calls["revise"]
    assert v.summary["work"]["tied_entries"] == 1 and v.summary["work"]["recomputes"] == 2 and "36" in v.answer


def test_tie_not_at_the_boundary_goes_to_agreement(tmp_path):
    """The list skips 31 (69) but lists 5 (40) after 36: the 31/36 tie is not at the boundary; agreement decides."""
    env = dept_env(tmp_path)
    draft = (f"The three largest departments:\n\n- **12** (90 employees)\n- **36** (69 employees)\n- **5** (40 employees)"
             f"\n\n[{env.ranked}]")  # fmt: skip
    env.router.queues["numeric"] += recompute_script((12, "", "", ""), (90, "employees", "", ""))
    env.router.queues["numeric"] += recompute_script((31, "", "", ""), (69, "employees", "", ""))
    env.router.queues["numeric"] += recompute_script((31, "", "", ""), (69, "employees", "", ""))  # agreement
    env.router.queues["numeric"] += recompute_script((36, "", "", ""), (69, "employees", "", ""))
    env.router.queues["text"] += [verdict("supported")] * 4
    env.router.queues["revise"] += [fake_text("DELETE")]
    v = verify("Which 3 departments have the most employees?", draft, split_claims(draft), env.factory)
    assert v.claims[2].numbers[0].get("tied") is None and v.summary["work"]["tied_entries"] == 0


def test_tie_rule_off_restores_freeze7(tmp_path):
    env = dept_env(tmp_path, "verify.tie_aware_lists=false")
    draft = f"The two largest departments:\n\n- **12** (90 employees)\n- **36** (69 employees)\n\n[{env.ranked}]"
    env.router.queues["numeric"] += recompute_script((12, "", "", ""), (90, "employees", "", ""))
    env.router.queues["numeric"] += recompute_script((31, "", "", ""), (69, "employees", "", ""))
    env.router.queues["numeric"] += recompute_script((31, "", "", ""), (69, "employees", "", ""))
    env.router.queues["text"] += [verdict("supported")] * 3
    env.router.queues["revise"] += [fake_text("DELETE")]
    v = verify(TOP2_Q, draft, split_claims(draft), env.factory)
    assert v.claims[-1].status == "removed" and v.summary["work"]["tied_entries"] == 0



MIXED = "The least common project in the runs is vision, which was cancelled [{sid}]."


def test_mixed_claim_contradiction_elsewhere_is_not_settled_by_the_comparison(env):
    """review F1: "least common ... and was cancelled". The first check contradicts the cancellation (not the
    comparison): no code comparison runs, the second check decides (it agrees: revised)."""
    sid = run_sql(env.store, COUNT_SQL).evidence_ids[0]
    env.router.queues["text"] += [verdict("contradicted", "nothing says vision was cancelled; its runs continue"),
                                  verdict("contradicted", "vision was not cancelled"), verdict("supported")]  # fmt: skip
    env.router.queues["revise"] += [fake_text(f"The least common project in the runs is vision [{sid}].")]
    v = run_verify(env, MIXED.format(sid=sid))
    (c,) = v.claims
    assert c.status == "revised" and "cancelled" not in c.text and not env.router.calls["compare"]


def test_mixed_claim_whose_comparison_holds_still_needs_the_second_check(env):
    """The first check's reason is about the comparison, and the comparison holds in code, but the second check
    finds the other part contradicted: the contradiction stands (code never masks it)."""
    sid = run_sql(env.store, COUNT_SQL).evidence_ids[0]
    env.router.queues["text"] += [verdict("contradicted", "speech is the less common project"),
                                  verdict("contradicted", "vision was not cancelled"), verdict("supported")]  # fmt: skip
    env.router.queues["compare"] += [compared("vision", "min", speech=2, vision=1)]
    env.router.queues["revise"] += [fake_text(f"The least common project in the runs is vision [{sid}].")]
    v = run_verify(env, MIXED.format(sid=sid))
    (c,) = v.claims
    assert c.status == "revised" and len(env.router.calls["compare"]) == 1
    assert v.summary["work"]["text_contradictions_confirmed"] == 1


def test_comparison_holds_but_second_check_is_partial_keeps_the_claim_flagged(env):
    sid = run_sql(env.store, COUNT_SQL).evidence_ids[0]
    env.router.queues["text"] += [verdict("contradicted", "speech is the less common project"),
                                  verdict("partial", "the cancellation is not stated")]  # fmt: skip
    env.router.queues["compare"] += [compared("vision", "min", speech=2, vision=1)]
    v = run_verify(env, MIXED.format(sid=sid))
    (c,) = v.claims
    assert c.status == "unchecked" and c.text_check["verdict"] == "unsupported" and not env.router.calls["revise"]
    assert "the comparison holds in code" in c.text_check["reason"] and c.text_check["compared"]["holds"]



def test_correct_superlative_misread_by_both_text_checks_is_kept_by_code(env):
    """review: both text checks dispute the comparison itself ("speech is less common"); the values compared in
    code support "vision is the least common": code wins, verified, never revised."""
    sid = run_sql(env.store, COUNT_SQL).evidence_ids[0]
    draft = f"The least common project in the runs is vision [{sid}]."
    env.router.queues["text"] += [verdict("contradicted", "speech is the less common one"),
                                  verdict("contradicted", "speech has fewer runs, so it is the least common")]  # fmt: skip
    env.router.queues["compare"] += [compared("vision", "min", speech=2, vision=1)]
    v = run_verify(env, draft)
    (c,) = v.claims
    assert c.status == "verified" and c.text_check["verdict"] == "supported" and not env.router.calls["revise"]
    assert c.text_check["second_check"]["verdict"] == "contradicted" and v.answer == draft
