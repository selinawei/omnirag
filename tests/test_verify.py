import inspect
import json
import re
from types import SimpleNamespace

import pytest

from omnirag.agent import ToolContext, build_tools, run_loop
from omnirag.answer import QAResult, is_limitation, parse_abstention, split_claims
from omnirag.config import ConfigError, load_config
from omnirag.llm import FakeTransport, LLMClient, fake_error, fake_text, fake_tool_calls
from omnirag.pipeline import OmniRAG
from omnirag.retrieve import HybridIndex
from omnirag.store import ChunkSpec, ColumnSpec, Store
from omnirag.tools import run_sql
from omnirag.trace import Tracer
from omnirag.verify import _given, verify
from omnirag.verify.claims import extract_mentions, hint, mask, parse_unit
from omnirag.verify.numeric import VERIFIER_TOOLS, compare
from omnirag.verify.revise import LEAD_ABSTAIN_TEXT, assemble, locate
from omnirag.verify.text import render_evidence
from tests.conftest import FIXTURE_CONFIG

DRAFT_SQL = "SELECT SUM(cost) AS total FROM runs WHERE project = 'speech' AND month BETWEEN '2024-06' AND '2024-07'"
DRAFT_FRAGMENT = "BETWEEN '2024-06' AND '2024-07'"
VERIFIER_SQL = "SELECT SUM(cost) FROM runs WHERE project = 'speech'"
QUESTION = "What was the speech project's GPU cost in June-July 2024?"
CARD = {"short": "GPU runs with monthly cost in USD", "caveats": [], "example_queries": []}
SQL_ID = re.compile(r"sql:[0-9a-f]{12}")


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


class Router:
    """Fake model that routes each call by stage and answers from that stage's script, in order."""

    STAGES = ("numeric", "text", "compare", "revise", "agent")

    def __init__(self):
        self.queues = {s: [] for s in self.STAGES}
        self.calls = {s: [] for s in self.STAGES}
        self.transport = FakeTransport(self._respond)

    @staticmethod
    def stage(payload):
        rf = ((payload.get("response_format") or {}).get("json_schema") or {}).get("name")
        first = payload["messages"][0]
        system = first["content"] if first["role"] == "system" else ""
        if rf == "source_card":
            return "card"
        if rf == "recomputed_values" or system.startswith("You are the independent number checker"):
            return "numeric"
        if rf == "text_verdict":
            return "text"
        if rf == "comparison_values":
            return "compare"
        if system.startswith("You correct one statement"):
            return "revise"
        return "agent"

    def _respond(self, endpoint, payload):
        st = self.stage(payload)
        if st == "card":
            return fake_text(json.dumps(CARD))
        self.calls[st].append(payload)
        if not self.queues[st]:
            raise AssertionError(f"no scripted response left for stage {st}")
        r = self.queues[st].pop(0)
        return r(payload) if callable(r) else r

    def verifier_payloads(self):
        return self.calls["numeric"] + self.calls["text"] + self.calls["revise"]


def tool_text(payload):
    return "\n".join(m["content"] or "" for m in payload["messages"] if m["role"] == "tool")


def values(*entries, ids=None):
    """The numeric verifier's final JSON; entries are (value, unit, period, entity); ids default to the sql ids its
    own tool calls returned."""

    def respond(payload):
        own = ids if ids is not None else sorted(set(SQL_ID.findall(tool_text(payload))))
        ph = {f"N{i}": {"value": v, "unit": u, "period": p, "entity": e, "evidence_ids": own}
              for i, (v, u, p, e) in enumerate(entries, 1)}  # fmt: skip
        return fake_text(json.dumps({"placeholders": ph}))

    return respond


def recompute_script(*entries, query=VERIFIER_SQL):
    """One verifier run: a SQL call, a short note, the JSON."""
    return [fake_tool_calls([("run_sql", {"query": query})]), fake_text("Values computed."), values(*entries)]


def verdict(v, reason="", quote=""):
    return fake_text(json.dumps({"verdict": v, "quote": quote, "reason": reason}))


def revise_to(template, exclude=()):
    """A revision citing the last evidence id of the revise prompt that is not in `exclude` as {vid}."""

    def respond(payload):
        evidence = payload["messages"][-1]["content"].split("Evidence:", 1)[1]
        ids = [i for i in re.findall(r"^\[([^\]]+)\]$", evidence, re.MULTILINE) if i not in exclude]
        return fake_text(template.format(vid=ids[-1]))

    return respond


def make_env(tmp_path, overrides=()):
    router = Router()
    config = load_config(FIXTURE_CONFIG, list(overrides))
    tracer = Tracer.null()
    llm = LLMClient(config, tracer, transport=router.transport)
    store = Store.create(tmp_path / "index")
    f = tmp_path / "runs.csv"
    f.write_text("x")
    sid = store.add_source("runs.csv", f, "csv", "p")
    store.add_table(sid, None, "csv", [ColumnSpec("project", "TEXT"), ColumnSpec("month", "TEXT"),
                                       ColumnSpec("cost", "REAL", "USD")],
                    [("speech", "2024-06", 4000.0), ("speech", "2024-07", 4495.01), ("vision", "2024-06", 1000.0)])  # fmt: skip
    store.set_card(sid, "GPU runs with monthly cost in USD", "CARD: table runs(project, month, cost USD)", {})
    g = tmp_path / "notes.md"
    g.write_text("y")
    did = store.add_source("notes.md", g, "markdown", "p")
    (chunk,) = store.add_chunks(did, [ChunkSpec("The speech project moved to H200 GPUs in July 2024.", 1, "Plan")])
    store.set_card(did, "Project notes", "CARD: notes", {})
    index = HybridIndex.build(store, llm, config, tracer)
    draft_id = run_sql(store, DRAFT_SQL).evidence_ids[0]

    def factory():
        return ToolContext(store, index, config, llm, tracer)

    return SimpleNamespace(router=router, config=config, tracer=tracer, store=store, factory=factory, chunk=chunk,
                           draft_id=draft_id)  # fmt: skip


@pytest.fixture
def env(tmp_path):
    return make_env(tmp_path)


def run_verify(env, answer, question=QUESTION):
    return verify(question, answer, split_claims(answer), env.factory)


# --- numeric mentions and placeholders --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$1.2M", [(1_200_000, "money", "USD")]),
        ("1,200,000", [(1_200_000, "count", "")]),
        ("12%", [(12, "percent", "%")]),
        ("350 USD k", [(350_000, "money", "USD")]),
        ("USD 2.5bn", [(2_500_000_000, "money", "USD")]),
        ("3.5 million dollars", [(3_500_000, "money", "USD")]),
        ("a change of -5%", [(-5, "percent", "%")]),
        ("rose 2 percentage points", [(2, "percent", "pp")]),
        ("3–5M users", [(3_000_000, "count", ""), (5_000_000, "count", "")]),
        ("$3-5", [(3, "money", "USD"), (5, "money", "USD")]),
        ("10 to 12%", [(10, "percent", "%"), (12, "percent", "%")]),
        ("1.5x faster", [(1.5, "number", "x")]),
        ("成本为8495.01美元，增长 1.2万元", [(8495.01, "money", "USD"), (12_000, "money", "CNY")]),
        ("In 2024, on 2024-03-15 at 10:30, from March 15 to 15 June, Q3 FY24, 6 到 9 月", []),
        ("The H100 and GPT-4 on page 4 of Team 3, version 3.12.1, the 3rd run, #12", []),
        ("Cost was high [sql:0123456789ab] [chunk:notes_md:c3]", []),
        # `to` joins only bare or same-kind numbers; nothing is copied onto a side that has its own unit
        ("costs fell 12% to $3.4M", [(12, "percent", "%"), (3_400_000, "money", "USD")]),
        ("decreased by 5% to $4,000", [(5, "percent", "%"), (4000, "money", "USD")]),
        ("grew 8% to 1,204 runs", [(8, "percent", "%"), (1204, "count", "")]),
        ("rose from 3 to $5M", [(3_000_000, "money", "USD"), (5_000_000, "money", "USD")]),
        ("$1.2M-$1.5M", [(1_200_000, "money", "USD"), (1_500_000, "money", "USD")]),
        ("costs $5 - 12% off", [(5, "money", "USD"), (12, "percent", "%")]),
        ("-5% change", [(-5, "percent", "%")]),  # a sign at the very start
        ("2023–24, and in 2023 to 4,000 runs", [(4000, "count", "")]),
        # model names and product identifiers
        ("Llama-3.1-8B, Qwen2.5-72B-Instruct, an RTX 4090, Llama 3.1 70B, a 7B model, Python 3.12", []),
        ("H200, R-00835, GPT-4, A100-80GB, the 10-K", []),
        ("5M users and a USD 4090 fee", [(5_000_000, "count", ""), (4090, "money", "USD")]),
    ],
)
def test_extract_mentions(text, expected):
    got = [(m.value, m.kind, m.unit) for m in extract_mentions(text)]
    assert len(got) == len(expected)
    for (v, k, u), (ev, ek, eu) in zip(got, expected, strict=True):
        assert v == pytest.approx(ev) and k == ek and u == eu


def test_placeholder_rewriting():
    text = "Revenue reached $1.2M in 2024, up 12% on 109 deals [sql:0123456789ab]."
    ms = extract_mentions(text)
    assert [m.raw for m in ms] == ["$1.2M", "12%", "109"]
    assert (ms[0].scale, ms[0].decimals, ms[1].decimals) == (1e6, 1, 0)
    assert mask(text, ms) == "Revenue reached <N1> in 2024, up <N2> on <N3> deals."
    assert mask(text, ms, other="<#>") == "Revenue reached <#> in 2024, up <#> on <#> deals."
    assert [hint(m) for m in ms] == ["a money amount in USD", "a percentage", "a count or other whole number"]
    # units stay visible: only the digits (and a sign) are hidden
    assert mask(text, ms, keep_units=True) == "Revenue reached $<N1>M in 2024, up <N2>% on <N3> deals."
    line = "EXP-0052: 1,040.01 EUR → 1,112.60 USD and -5% [sql:0123456789ab]"
    ms = extract_mentions(line)
    assert mask(line, ms, keep_units=True) == "EXP-0052: <N1> EUR → <N2> USD and <N3>%"
    assert mask(line, ms[1:2], keep_units=True, hidden=[ms[0], ms[2]]) == "EXP-0052: <#> EUR → <N1> USD and <#>%"
    u = parse_unit("USD k")
    assert (u.currency, u.scale, u.explicit_scale) == ("USD", 1e3, True)
    assert parse_unit("percentage points").percent == "pp" and parse_unit("ratio").fraction


# --- comparison -------------------------------------------------------------------------------------------------
OWN = "sql:aaaaaaaaaaaa"


def cmp(draft, value, unit="", period="", entity="", ids=(OWN,), produced=(OWN,), years=(), scope="speech project"):
    m = extract_mentions(draft)[0]
    rec = {"value": value, "unit": unit, "period": period, "entity": entity, "evidence_ids": list(ids)}
    return compare(m, "N1", rec, list(produced), rel_tol=0.005, count_rel_tol=0.0, years=set(years), quarters=set(),
                   scope=scope)  # fmt: skip


@pytest.mark.parametrize(
    ("draft", "value", "unit", "outcome"),
    [
        ("$8,500", 8495.01, "USD", "match"),  # within the relative tolerance
        ("$1.2M", 1_234_567, "USD", "match"),  # equal at the precision the draft wrote
        ("$1.2M", 1.2, "USD million", "match"),  # unit scale normalised
        ("$1.2M", 1.2, "USD", "match"),  # value read at the statement's scale
        ("350 USD k", 350_000, "USD", "match"),
        ("12%", 0.12, "ratio", "match"),  # fraction read as a percentage
        ("12.5%", 12.46, "%", "match"),
        ("costs fell 5%", -5, "%", "match"),  # direction given in words
        ("$8,495.01", 9200, "USD", "mismatch"),
        ("$1.2M", 1_300_000, "USD", "mismatch"),
        ("109 runs", 110, "runs", "mismatch"),
        ("1,000 runs", 1004, "runs", "mismatch"),  # counts: no relative tolerance
        ("$5,000", 5000, "EUR", "mismatch"),  # currency
        ("12%", 12, "USD", "mismatch"),  # percentage vs money
        ("109 runs", 109, "USD", "mismatch"),  # count vs money
        ("$5,000", None, "USD", "unverifiable"),
        ("$5,000", "not found", "USD", "unverifiable"),
    ],
)
def test_compare_tolerance_and_units(draft, value, unit, outcome):
    r = cmp(draft, value, unit)
    assert r["outcome"] == outcome, r
    if outcome == "mismatch":
        assert r["reason"]


def test_compare_period_entity_and_grounding():
    assert cmp("$5,000", 5000, "USD", period="2023", years={2024})["reason"].startswith("period")
    assert cmp("$5,000", 5000, "USD", period="2024-06 to 2024-07", years={2024})["outcome"] == "match"
    assert cmp("$5,000", 5000, "USD", period="FY2024", years={2024})["outcome"] == "match"
    r = cmp("$5,000", 5000, "USD", entity="vision project")  # same value and period: only a note
    assert r["outcome"] == "match" and "vision project" in r["reason"]
    r = cmp("$5,000", 4000, "USD", entity="vision project")  # another entity: a scope disagreement, not a value
    assert r["mismatch"] == "entity" and "the recomputation is for vision project" in r["reason"]
    assert cmp("$5,000", 5000, "USD", entity="Speech_Project")["reason"] == ""
    assert cmp("$5,000", 5000, "USD", period="2023", years={2024})["mismatch"] == "period"
    assert cmp("$5,000", 5000, "EUR")["mismatch"] == "unit"
    r = cmp("$5,000", 5000, "USD", ids=(), produced=())
    assert r["outcome"] == "unverifiable" and "tool result" in r["reason"]  # a value without its own evidence
    r = cmp("$5,000", 5000, "USD", ids=("sql:bbbbbbbbbbbb",))  # unknown id listed: its own results back the value
    assert r["outcome"] == "match" and r["recomputed"]["evidence_ids"] == [OWN]
    r = cmp("$1.2M", 1_300_000, "USD")
    assert r["recomputed"]["value"] == 1_300_000 and "1,300,000" in r["reason"]


# --- verify(): numbers --------------------------------------------------------------------------------------------
def test_correct_number_kept(env):
    draft = f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{env.draft_id}]."
    env.router.queues["numeric"] += recompute_script((8495.01, "USD", "2024-06 to 2024-07", "speech project"))
    env.router.queues["text"] += [verdict("supported")]
    v = run_verify(env, draft)
    assert v.answer == draft and not v.abstained
    (c,) = v.claims
    assert c.status == "verified" and c.numbers[0]["outcome"] == "match"
    own = SQL_ID.findall(tool_text(env.router.calls["numeric"][-1]))
    assert c.verifier_evidence_ids == own and own != [env.draft_id]
    assert c.text_check["verdict"] == "supported" and not env.router.calls["revise"]
    user = env.router.calls["numeric"][0]["messages"][1]["content"]
    assert "Statement to check:\nThe speech project's GPU cost in June-July 2024 was $<N1>." in user
    assert "- N1: a money amount in USD" in user and "8,495" not in user and "8495" not in user
    assert v.steps[-1] == {"agent": "verify", "event": "verification", "verified": 1, "revised": 0, "removed": 0,
                           "unchecked": 0, "failed_kept": 0, "abstained": False}  # fmt: skip
    assert any(s.get("agent") == "verifier[0]" and s.get("tool") == "run_sql" for s in v.steps)


def test_injected_wrong_number_caught_then_revised(env):
    claim = f"The speech project's GPU cost in June-July 2024 was $9,200.00 [{env.draft_id}]."
    draft = f"## Cost\n{claim}"
    good = (8495.01, "USD", "2024-06 to 2024-07", "speech project")
    env.router.queues["numeric"] += recompute_script(good) + recompute_script(good)
    env.router.queues["text"] += [verdict("unsupported", "the evidence gives 8495.01"), verdict("supported")]
    env.router.queues["revise"] += [
        revise_to("The speech project's GPU cost in June-July 2024 was $8,495.01 [{vid}].", exclude=[env.draft_id])
    ]
    v = run_verify(env, draft)
    (c,) = v.claims
    vid = c.evidence_ids[0]
    assert c.status == "revised" and c.original == claim and vid != env.draft_id and SQL_ID.fullmatch(vid)
    assert v.answer == f"## Cost\nThe speech project's GPU cost in June-July 2024 was $8,495.01 [{vid}]."
    assert c.numbers[0]["outcome"] == "match" and any(n.startswith("failed: $9,200.00") for n in c.notes)
    revise_user = env.router.calls["revise"][0]["messages"][-1]["content"]
    # confirmed by the replay: the draft's own cited result gives 8495.01, as the recomputation does
    assert f"$9,200.00 is not what the statement's own cited evidence [{env.draft_id}] gives: it gives 8,495.01 USD" in (
        revise_user
    )  # fmt: skip
    # the revision's masked statement is the draft's: its recompute is reused (verify.dedupe_recomputes)
    assert len(env.router.calls["numeric"]) == 3 and v.summary["work"]["cached_recomputes"] == 1
    assert f"[{vid}]" in revise_user and "the evidence gives 8495.01" in revise_user
    components = {r["component"] for r in env.tracer.records()}
    assert {"verify", "verify:numeric", "verify:text", "verify:revise"} <= components


def test_revise_then_delete(env):
    text_claim = f"The speech project moved to H200 GPUs [{env.chunk}]."
    draft = f"{text_claim}\n- Its June-July 2024 GPU cost was $9,200.00 [{env.draft_id}]."
    good = (8495.01, "USD", "2024-06 to 2024-07", "speech project")
    env.router.queues["numeric"] += recompute_script(good) + recompute_script(good)
    env.router.queues["text"] += [verdict("supported"), verdict("supported"), verdict("supported")]
    env.router.queues["revise"] += [fake_text(f"Its June-July 2024 GPU cost was $9,100.00 [{env.draft_id}].")]
    v = run_verify(env, draft)
    assert [c.status for c in v.claims] == ["verified", "removed"]
    assert v.answer == text_claim and not v.abstained
    removed = v.claims[1]  # the version finally judged, with its results; the draft text in `original`
    assert removed.text == f"Its June-July 2024 GPU cost was $9,100.00 [{env.draft_id}]."
    assert removed.original == f"Its June-July 2024 GPU cost was $9,200.00 [{env.draft_id}]."
    assert removed.numbers[0]["draft"] == "$9,100.00" and removed.numbers[0]["outcome"] == "mismatch"
    assert any(n.startswith("revision 1") for n in removed.notes) and removed.notes[-1] == "removed"


def test_failing_lead_is_flagged_or_abstains(tmp_path):
    """The lead is never deleted: a confirmed wrong lead the reviser cannot fix is kept with an inline flag
    (`failed_kept`), or with `verify.lead_failure: abstain` the answer abstains."""
    env = make_env(tmp_path)
    draft = f"The speech project's GPU cost in June-July 2024 was $9,200.00 [{env.draft_id}]."
    env.router.queues["numeric"] += recompute_script((8495.01, "USD", "2024", "speech project"))
    env.router.queues["text"] += [verdict("supported")]
    env.router.queues["revise"] += [fake_text("DELETE")]
    v = run_verify(env, draft)
    (c,) = v.claims
    assert not v.abstained and c.status == "failed_kept" and c.numbers[0]["confirmed"] == "replay"
    assert v.answer == f"The speech project's GPU cost in June-July 2024 was $9,200.00 (could not be verified) [{env.draft_id}]."
    assert "the reviser could not support the statement" in c.notes and c.notes[-1].startswith("failed_kept")
    assert parse_abstention(v.answer) == (False, None) and v.summary["lead"] == "failed_kept"

    env = make_env(tmp_path / "b", ["verify.lead_failure=abstain"])
    env.router.queues["numeric"] += recompute_script((8495.01, "USD", "2024", "speech project"))
    env.router.queues["text"] += [verdict("supported")]
    env.router.queues["revise"] += [fake_text("DELETE")]
    v = run_verify(env, draft)
    assert v.abstained and v.abstain_reason == "unverifiable" and v.answer == LEAD_ABSTAIN_TEXT
    assert parse_abstention(v.answer) == (True, "unverifiable") and v.claims[0].status == "removed"


def test_unverifiable_numbers_keep_the_claim(env):
    draft = f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{env.draft_id}]."
    # no tool call: a value the verifier did not compute itself does not count
    env.router.queues["numeric"] += [fake_text("I could not find it."), values((8495.01, "USD", "", ""), ids=[])]
    env.router.queues["text"] += [verdict("supported")]
    v = run_verify(env, draft)
    (c,) = v.claims
    assert v.answer == draft and c.status == "unchecked" and c.numbers[0]["outcome"] == "unverifiable"
    assert any("not recomputed" in n for n in c.notes)
    env.router.queues["numeric"] += [fake_error(400, "bad request")]  # a failed verifier call: also unchecked
    env.router.queues["text"] += [verdict("supported")]
    v = run_verify(env, draft)
    assert v.claims[0].status == "unchecked" and "verifier call failed" in v.claims[0].numbers[0]["reason"]


def test_numbers_stated_by_the_question_are_not_recomputed(env):
    question = "Did the speech project spend more than $5,000 in June-July 2024?"
    draft = f"Yes: $8,495.01, more than $5,000 [{env.draft_id}]."
    env.router.queues["numeric"] += recompute_script((8495.01, "USD", "2024", "speech project"))
    env.router.queues["text"] += [verdict("supported")]
    v = run_verify(env, draft, question=question)
    assert v.claims[0].status == "verified" and len(v.claims[0].numbers) == 1
    user = env.router.calls["numeric"][0]["messages"][1]["content"]
    assert "Yes: $<N1>, more than $5,000." in user and "<N2>" not in user
    schema = env.router.calls["numeric"][-1]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["placeholders"]["required"] == ["N1"]


def test_numbers_of_earlier_turns_are_recomputed_not_given(env):
    """"Was Q2 revenue $4.2M?" then "And Q3?": the answer's number is the one the user asked about earlier; only the
    current question's numbers are given, earlier turns are context for the verifier models."""
    from omnirag.pipeline import history_context

    earlier = history_context([{"role": "user", "content": "Was the speech project's June 2024 GPU cost $4,000?"}], 500)
    draft = f"The speech project's July 2024 GPU cost was $4,000 [{env.draft_id}]."
    env.router.queues["numeric"] += recompute_script((4495.01, "USD", "2024-07", "speech project"))
    env.router.queues["text"] += [verdict("supported")]
    env.router.queues["revise"] += [revise_to("The speech project's July 2024 GPU cost was $4,495.01 [{vid}].")]
    env.router.queues["numeric"] += recompute_script((4495.01, "USD", "2024-07", "speech project"))
    env.router.queues["text"] += [verdict("supported")]
    v = verify("And in July?", draft, split_claims(draft), env.factory, context=earlier)
    first = v.claims[0]
    assert first.status == "revised" and "$4,495.01" in first.text  # $4,000 was recomputed: a mismatch, revised
    user = env.router.calls["numeric"][0]["messages"][1]["content"]
    assert "<N1>" in user and "And in July?" in user and "- Was the speech project's June 2024 GPU cost" in user
    text_prompt = json.dumps(env.router.calls["text"][0]["messages"])
    assert "Earlier questions in this conversation" in text_prompt


# --- verify(): text claims ----------------------------------------------------------------------------------------
def test_text_verdicts(env):
    """Only `contradicted` sends a claim to the reviser; `unsupported` / `partial` keep it with the inline flag; an
    unusable reply leaves it unchecked; an uncited list item is checked against the ids its list cites."""
    c = env.chunk
    draft = "\n".join([
        f"- The speech project moved to H200 GPUs [{c}].",
        "- The vision project was cancelled.",
        f"- The notes describe a migration plan and its budget [{c}].",
        f"- The plan was approved [{c}].",
        f"- The speech project moved to B200 GPUs [{c}].",
    ])  # fmt: skip
    env.router.queues["text"] += [
        verdict("supported", quote="moved to H200 GPUs"),
        verdict("unsupported", reason="the notes do not mention the vision project"),
        verdict("partial", reason="the budget is not mentioned"),
        fake_text("not json"),  # unusable reply: the claim stays unchecked
        verdict("contradicted", reason="the notes say H200", quote="moved to H200 GPUs"),
        verdict("contradicted", reason="H200, not B200"),  # the second, independent check confirms it (text_guard)
        verdict("supported"),  # the revised fifth claim
    ]
    env.router.queues["revise"] += [fake_text(f"The speech project moved to H200 GPUs [{c}].")]
    v = run_verify(env, draft)
    assert [x.status for x in v.claims] == ["verified", "unchecked", "unchecked", "unchecked", "revised"]
    assert len(env.router.calls["text"]) == 7 and len(env.router.calls["revise"]) == 1
    assert v.claims[4].notes and v.summary["work"]["text_contradictions_confirmed"] == 1
    uncited = env.router.calls["text"][1]["messages"][1]["content"]
    assert f"[{c}]" in uncited  # the uncited item is checked against the evidence its list cites
    assert v.claims[1].text_check["verdict"] == "unsupported" and v.claims[1].original == "The vision project was cancelled."
    assert v.claims[0].text_check["quote"] == "moved to H200 GPUs"
    assert v.answer == "\n".join([
        f"- The speech project moved to H200 GPUs [{c}].",
        "- The vision project was cancelled (could not be verified).",
        f"- The notes describe a migration plan and its budget (could not be verified) [{c}].",
        f"- The plan was approved [{c}].",
        f"- The speech project moved to H200 GPUs [{c}].",
    ])  # fmt: skip
    assert {"agent": "verify", "event": "flagged", "claim": 2} in v.steps
    first = env.router.calls["text"][0]
    assert first["response_format"]["json_schema"]["name"] == "text_verdict"
    assert "contradicted" in first["response_format"]["json_schema"]["schema"]["properties"]["verdict"]["enum"]
    assert "chat_template_kwargs" not in first  # course_api is an API endpoint: template kwargs are dropped
    meta = [r["meta"] for r in env.tracer.records() if r["component"] == "verify:text" and r["kind"] == "llm"]
    assert meta[0]["dropped_chat_template_kwargs"] == {"enable_thinking": False}
    user = first["messages"][1]["content"]
    assert "Statement: The speech project moved to H200 GPUs." in user
    assert f"[{c}]\nnotes.md, page 1, section Plan\nThe speech project moved to H200 GPUs in July 2024." in user
    problem = env.router.calls["revise"][0]["messages"][-1]["content"]
    assert "the cited evidence contradicts the statement: the notes say H200" in problem


def test_render_evidence_hides_sql(env):
    expr_id = run_sql(env.store, VERIFIER_SQL).evidence_ids[0]
    text = render_evidence(env.store, expr_id, 2000)
    assert "SELECT" not in text and "column_1" in text and "8495.01" in text and "computed from: runs 2 rows" in text
    text = render_evidence(env.store, env.draft_id, 2000)
    assert DRAFT_FRAGMENT not in text and "total" in text and "8495.01" in text
    assert render_evidence(env.store, "sql:ffffffffffff", 100) == "(unresolved: this evidence id is not in the store)"


# --- isolation ----------------------------------------------------------------------------------------------------
def test_verifier_isolation(env):
    params = inspect.signature(verify).parameters
    assert list(params) == ["question", "answer_text", "claims", "ctx_factory", "context"]
    assert params["context"].annotation in (str, "str")  # earlier user turns as text: no agent messages or SQL
    # the draft comes from an agent run whose tool call carries a distinctive SQL string
    ctx = env.factory()
    tools = build_tools(ctx, {"run_sql", "search", "read_source", "read_source_card", "calculate"})

    def write_draft(payload):
        sid = SQL_ID.search(tool_text(payload)).group(0)
        return fake_text(f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{sid}].")

    env.router.queues["agent"] += [fake_tool_calls([("run_sql", {"query": DRAFT_SQL})]), write_draft]
    loop = run_loop([{"role": "system", "content": "agent"}, {"role": "user", "content": QUESTION}], tools, ctx, 4)
    assert DRAFT_SQL in json.dumps(loop.messages) and loop.text.endswith(f"[{env.draft_id}].")

    env.router.queues["numeric"] += recompute_script((8495.01, "USD", "2024", "speech project"))
    env.router.queues["text"] += [verdict("supported")]
    v = verify(QUESTION, loop.text, split_claims(loop.text), env.factory)
    assert v.claims[0].status == "verified"
    sent = env.router.verifier_payloads()
    assert sent and len(sent) == len(env.router.calls["numeric"]) + 1
    for payload in sent:
        dumped = json.dumps(payload, ensure_ascii=False)
        assert DRAFT_SQL not in dumped and DRAFT_FRAGMENT not in dumped
    numeric = json.dumps(env.router.calls["numeric"], ensure_ascii=False)
    assert env.draft_id not in numeric and "8,495.01" not in numeric  # neither the draft's evidence nor its number
    assert {t["function"]["name"] for t in env.router.calls["numeric"][0]["tools"]} == VERIFIER_TOOLS
    assert env.router.calls["numeric"][-1]["chat_template_kwargs"] == {"enable_thinking": False}


# --- skips, config, re-assembly --------------------------------------------------------------------------------------
def test_skips_abstention_and_empty_answers(env):
    for text in ("Cannot determine: not in the data.", "", "## Heading only"):
        v = verify(QUESTION, text, split_claims(text), env.factory)
        assert v.answer == text and v.skipped and not v.abstained
    assert not env.router.verifier_payloads()


def test_missing_role_is_a_recorded_verification_failure(env):
    """A ConfigError inside verification (OmniRAG's key preflight makes it unreachable) never escapes after the agent
    ran: the draft is kept, every claim unchecked, and the failure recorded."""
    del env.config.roles["local"]["verifier_text"]
    text = f"The speech project moved to H200 GPUs [{env.chunk}]."
    v = run_verify(env, text)
    assert v.answer == text and not v.abstained and "verifier_text" in v.error
    assert [c.status for c in v.claims] == ["unchecked"] and "verifier_text" in v.claims[0].notes[-1]
    assert v.steps == [{"agent": "verify", "event": "verification_failed", "error": v.error}]


def test_missing_key_after_the_agent_ran_is_recorded_not_raised(env, monkeypatch):
    monkeypatch.delenv("CS2680_API_KEY")  # verifier_text's key disappears after OmniRAG's preflight
    env.config.verify.text_fallback_role = None
    v = run_verify(env, f"The speech project moved to H200 GPUs [{env.chunk}].")
    assert not v.abstained and "CS2680_API_KEY" in v.error and [c.status for c in v.claims] == ["unchecked"]


def test_verify_settings(load):
    default = load_config().verify
    assert (default.rel_tol, default.max_revise_rounds, default.json_thinking, default.text_thinking) == (
        0.005, 1, False, False
    )  # fmt: skip
    assert load_config().limits["verifier_steps"] == 6
    cfg = load(overrides=["verify.rel_tol=0.01", "verify.max_revise_rounds=0"])
    assert cfg.verify.rel_tol == 0.01 and cfg.verify.max_revise_rounds == 0 and cfg.verify.max_parallel == 1
    assert cfg.limits["verifier_steps"] == 4
    with pytest.raises(ConfigError):
        load(overrides=["verify.unknown_key=1"])
    with pytest.raises(ConfigError):
        load(overrides=["verify.rel_tol=-1"])


def test_reassembly_keeps_structure():
    lines = [
        "## Summary",
        "The project cost $8 [sql:aaaaaaaaaaaa]. It ran 109 runs [sql:bbbbbbbbbbbb].",
        "",
        "**Breakdown**",
        "1. June: $4 [sql:aaaaaaaaaaaa]",
        "2. July: $4 [sql:aaaaaaaaaaaa]",
        "3. August: $0 [sql:aaaaaaaaaaaa]",
        "",
        "**Notes**",
        "| month | cost |",
        "| --- | --- |",
        "| June | $4 [sql:aaaaaaaaaaaa] |",
    ]  # fmt: skip
    ans = "\n".join(lines)
    claims = split_claims(ans)
    spans = locate(ans, claims)
    assert [c.text for c in claims][:3] == ["The project cost $8 [sql:aaaaaaaaaaaa].",
                                            "It ran 109 runs [sql:bbbbbbbbbbbb].", "June: $4 [sql:aaaaaaaaaaaa]"]  # fmt: skip
    out = assemble(ans, [(spans[0], ""), (spans[3], ""), (spans[5], "June | $5 [sql:cccccccccccc]")])
    expected = [
        "## Summary",
        "It ran 109 runs [sql:bbbbbbbbbbbb].",
        "",
        "**Breakdown**",
        "1. June: $4 [sql:aaaaaaaaaaaa]",
        "2. August: $0 [sql:aaaaaaaaaaaa]",
        "",
        "**Notes**",
        "| month | cost |",
        "| --- | --- |",
        "| June | $5 [sql:cccccccccccc] |",
    ]  # fmt: skip
    assert out == "\n".join(expected)
    out = assemble(ans, [(spans[i], "") for i in (2, 3, 4, 5)])  # the list and the table emptied
    assert out == "## Summary\nThe project cost $8 [sql:aaaaaaaaaaaa]. It ran 109 runs [sql:bbbbbbbbbbbb]."


# --- pipeline -------------------------------------------------------------------------------------------------------
@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "runs.csv").write_text(
        "project,month,cost\nspeech,2024-06,4000.0\nspeech,2024-07,4495.01\nvision,2024-06,1000.0\n"
    )
    (root / "notes.md").write_text("# Plan\n\nThe speech project moved to H200 GPUs in July 2024.\n")
    return root


def rag_with(tmp_path, corpus, overrides):
    router = Router()
    config = load_config(FIXTURE_CONFIG, ["components.reflection=false", *overrides])  # reflection: test_reflect.py
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=router.transport)
    rag.ingest(corpus)
    return rag, router


def draft_agent(router, cost):
    def write(payload):
        sid = SQL_ID.search(tool_text(payload)).group(0)
        return fake_text(f"The speech project's GPU cost in June-July 2024 was {cost} [{sid}].")

    router.queues["agent"] += [fake_tool_calls([("run_sql", {"query": DRAFT_SQL})]), write]


def test_pipeline_runs_verification(tmp_path, corpus):
    rag, router = rag_with(tmp_path, corpus, ["components.verification=true"])
    draft_agent(router, "$9,200.00")
    good = (8495.01, "USD", "2024-06 to 2024-07", "speech project")
    router.queues["numeric"] += recompute_script(good) + recompute_script(good)
    router.queues["text"] += [verdict("unsupported", "the result is 8495.01"), verdict("supported")]
    router.queues["revise"] += [revise_to("The speech project's GPU cost in June-July 2024 was $8,495.01 [{vid}].")]
    res = rag.answer(QUESTION, qid="q1")
    (c,) = res.claims
    vid = c.evidence_ids[0]
    assert c.status == "revised" and "$9,200.00" in c.original
    assert res.answer == f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{vid}]."
    assert list(res.evidence) == [vid] and "8495.01" in res.evidence[vid] and not res.abstained
    assert any(s.get("event") == "verification" and s["revised"] == 1 for s in res.steps)
    assert all(DRAFT_FRAGMENT not in json.dumps(p) for p in router.verifier_payloads())
    records = [json.loads(line) for line in (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
    assert {"verify", "verify:numeric", "verify:text", "verify:revise"} <= {
        r["component"] for r in records if r["qid"] == "q1"
    }
    again = QAResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert again.claims[0].numbers == c.numbers and again.claims[0].original == c.original


def test_pipeline_verification_toggle_and_abstain(tmp_path, corpus):
    rag, router = rag_with(tmp_path, corpus, ["components.verification=false"])
    draft_agent(router, "$9,200.00")
    res = rag.answer(QUESTION)
    assert "$9,200.00" in res.answer and res.claims[0].status == "unchecked" and not router.verifier_payloads()

    rag, router = rag_with(tmp_path / "b", corpus, ["components.verification=true", "verify.max_revise_rounds=0",
                                                    "verify.lead_failure=abstain"])  # fmt: skip
    draft_agent(router, "$9,200.00")
    router.queues["numeric"] += recompute_script((8495.01, "USD", "2024", "speech project"))
    router.queues["text"] += [verdict("supported")]
    res = rag.answer(QUESTION)
    assert res.abstained and res.abstain_reason == "unverifiable" and res.answer == LEAD_ABSTAIN_TEXT
    assert res.evidence == {} and res.claims[0].status == "removed" and not router.calls["revise"]


# --- fix round 1 ------------------------------------------------------------------------------------------------------
def test_limitation_statements_are_kept_unchecked(env):
    claim = f"The speech project moved to H200 GPUs [{env.chunk}]."
    draft = f"{claim}\n- GPU costs for August 2024 are not recorded in the data.\n- The notes do not contain a budget."
    env.router.queues["text"] += [verdict("supported")]
    v = run_verify(env, draft)
    assert [c.status for c in v.claims] == ["verified", "unchecked", "unchecked"]
    assert v.answer == draft and not env.router.calls["revise"] and len(env.router.calls["text"]) == 1
    assert all(c.notes[-1].startswith("limitation statement") for c in v.claims[1:])
    assert not env.router.calls["numeric"]  # "August 2024" holds no number to recompute; nothing else was checked


def test_think_prefix_does_not_void_json(env):
    draft = f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{env.draft_id}]."
    script = recompute_script((8495.01, "USD", "2024", "speech project"))

    def think_then(payload):
        reply = script[2](payload)
        reply["choices"][0]["message"]["content"] = "<think>checking N1</think>" + reply["choices"][0]["message"][
            "content"]  # fmt: skip
        return reply

    env.router.queues["numeric"] += [script[0], script[1], think_then]
    env.router.queues["text"] += [fake_text('<think>the evidence shows 8495.01</think>{"verdict": "supported", '
                                            '"quote": "8495.01", "reason": ""}')]  # fmt: skip
    v = run_verify(env, draft)
    assert v.claims[0].status == "verified" and v.claims[0].text_check["quote"] == "8495.01"


def numeric_user_message(env):
    return env.router.calls["numeric"][0]["messages"][1]["content"]


@pytest.mark.parametrize("mode", ["none", "neighbors", "full"])
def test_draft_context_modes(tmp_path, mode):
    env = make_env(tmp_path, [f"verify.draft_context={mode}"])
    first = f"The speech project moved to H200 GPUs in 2024 [{env.chunk}]."
    claim = f"It cost $8,495.01 in June-July 2024 [{env.draft_id}]."
    later = f"The vision project ran 3 jobs [{env.draft_id}]."
    draft = f"## Speech project\n{first} {claim}\n\n{later}"
    good = (8495.01, "USD", "2024", "speech project")
    env.router.queues["numeric"] += recompute_script(good) + recompute_script((3, "jobs", "", "vision project"))
    env.router.queues["text"] += [verdict("supported")] * 3
    run_verify(env, draft)
    user = numeric_user_message(env)
    statement = "Statement to check:\nIt cost $<N1> in June-July 2024.\n\nPlaceholders:\n- N1: a money amount in USD"
    if mode == "none":  # only the question and the claim
        assert user == f"Question: {QUESTION}\n\n{statement}"
    elif mode == "neighbors":  # the claim's heading and the previous sentence, for references such as "it"
        assert user == (f"Question: {QUESTION}\n\nNearby text of the answer, numbers hidden (only to resolve "
                        'references such as "it" or "this project"):\nSpeech project\nThe speech project moved to '
                        f"H200 GPUs in 2024.\n\n{statement}")  # fmt: skip
    else:  # the whole draft, numbers hidden
        context = user.split("Statement to check:")[0]
        assert "The vision project ran <#> jobs." in context and "8,495" not in user and "$" not in context
    assert "vision" not in user or mode == "full"


def test_verifier_loop_uses_its_own_settings(tmp_path):
    overrides = ["agent.thinking=true", "agent.max_tokens=999", "verify.max_tokens=77"]
    env = make_env(tmp_path, [*overrides, "verify.loop_thinking=null"])
    draft = f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{env.draft_id}]."
    env.router.queues["numeric"] += recompute_script((8495.01, "USD", "2024", "speech project"))
    env.router.queues["text"] += [verdict("supported")]
    run_verify(env, draft)
    *loop_calls, final = env.router.calls["numeric"]
    assert all("chat_template_kwargs" not in c and c["max_tokens"] == 77 for c in loop_calls)  # loop_thinking: null
    assert final["chat_template_kwargs"] == {"enable_thinking": False} and final["max_tokens"] == 77

    env = make_env(tmp_path / "b", [*overrides, "verify.loop_thinking=false"])
    env.router.queues["numeric"] += recompute_script((8495.01, "USD", "2024", "speech project"))
    env.router.queues["text"] += [verdict("supported")]
    run_verify(env, f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{env.draft_id}].")
    assert env.router.calls["numeric"][0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_given_numbers_match_kind_and_unit():
    claim = extract_mentions("The top 3 projects; the speech project cost $3 and 12% more, over 3 runs")
    kept = _given(claim, "Which are the top 3 projects, and did any grow more than 12 runs?")
    assert [m.raw for m in kept] == ["$3", "12%"]  # "3" (a count) and nothing else is stated by the question


def test_scope_mismatch_is_not_turned_into_the_recomputed_value(env):
    draft = f"The speech project's GPU cost in 2024 was $8,495.01 [{env.draft_id}]."
    wrong_year = (8495.01, "USD", "2023", "speech project")
    env.router.queues["numeric"] += recompute_script(wrong_year) + recompute_script(wrong_year)  # the 2nd agrees
    env.router.queues["text"] += [verdict("supported")]
    env.router.queues["revise"] += [fake_text("DELETE")]
    v = run_verify(env, draft)
    n = v.claims[0].numbers[0]
    assert n["mismatch"] == "period" and n["confirmed"] == "agreement" and v.claims[0].status == "failed_kept"
    problem = env.router.calls["revise"][0]["messages"][-1]["content"]
    assert "the statement's period does not match the independent recomputation" in problem
    assert "Use the recomputed value" not in problem and "do not move the recomputed value" in problem
    assert "use a recomputed value only where the problem tells you to" in env.router.calls["revise"][0]["messages"][
        0]["content"]  # fmt: skip


def test_family_warning(tmp_path):
    env = make_env(tmp_path, ["roles.local.verifier_text=local_answer"])
    env.router.queues["text"] += [verdict("supported")]
    v = run_verify(env, f"The speech project moved to H200 GPUs [{env.chunk}].")
    assert v.warning and "same model family" in v.warning and v.steps[-1]["warning"] == v.warning
    span = next(r for r in env.tracer.records() if r["component"] == "verify" and r["kind"] == "step")
    assert span["meta"]["warning"] == v.warning
    env = make_env(tmp_path / "b")
    env.router.queues["text"] += [verdict("supported")]
    assert run_verify(env, f"The speech project moved to H200 GPUs [{env.chunk}].").warning is None


def test_reassembly_drops_orphan_citation_lines():
    ans = "Total was $9 [sql:aaaaaaaaaaaa].\n[sql:bbbbbbbbbbbb]\n\nNext claim [chunk:x_md:c0].\n- A [sql:aaaaaaaaaaaa]."
    claims = split_claims(ans)
    assert claims[0].evidence_ids == ["sql:aaaaaaaaaaaa", "sql:bbbbbbbbbbbb"]  # the next-line ids belong to claim 0
    spans = locate(ans, claims)
    assert assemble(ans, [(spans[0], "")]) == "Next claim [chunk:x_md:c0].\n- A [sql:aaaaaaaaaaaa]."
    two = "A [sql:aaaaaaaaaaaa]. B [sql:aaaaaaaaaaaa].\n[sql:bbbbbbbbbbbb]"
    claims = split_claims(two)
    spans = locate(two, claims)
    assert assemble(two, [(spans[0], "")]) == "B [sql:aaaaaaaaaaaa].\n[sql:bbbbbbbbbbbb]"  # B keeps its ids
    assert assemble(two, [(spans[1], "")]) == "A [sql:aaaaaaaaaaaa]."


# --- fix round 2 ------------------------------------------------------------------------------------------------------
def test_limitation_sentences_with_numbers_are_verified(env):
    caveat_text = "but August 2024 is not recorded in the data"
    wrong = f"The speech project's GPU cost in June-July 2024 was $9,200.00 {caveat_text} [{env.draft_id}]."
    right = f"Total is 5 but the notes do not contain a budget [{env.chunk}]."
    pure = "The notes do not contain a budget."
    good = (8495.01, "USD", "2024-06 to 2024-07", "speech project")
    env.router.queues["numeric"] += (recompute_script(good) + recompute_script((5, "runs", "", ""))
                                     + recompute_script(good))  # fmt: skip
    caveat = verdict("partial", "August is not in the evidence")
    env.router.queues["text"] += [caveat, caveat, caveat]
    fixed = "The speech project's GPU cost in June-July 2024 was $8,495.01 " + caveat_text + " [{vid}]."
    env.router.queues["revise"] += [revise_to(fixed, exclude=[env.draft_id])]
    v = run_verify(env, "\n".join([f"- {wrong}", f"- {right}", f"- {pure}"]))
    first, second, third = v.claims
    # the wrong number in a caveat sentence is caught; the revision's numbers verify and the caveat does not fail it
    assert first.status == "revised" and first.original == wrong and first.numbers[0]["outcome"] == "match"
    assert any(n.startswith("failed: $9,200.00 is not what the statement's own cited evidence") for n in first.notes)
    # a correct number keeps the sentence although the text verifier calls the caveat unsupported
    assert second.status == "unchecked" and second.numbers[0]["outcome"] == "match"
    assert "not a failure: the sentence states a limitation, so its numbers decide" in second.notes
    assert third.status == "unchecked" and third.notes[-1].startswith("limitation statement")  # no number: exempt
    assert len(env.router.calls["text"]) == 3 and len(env.router.calls["revise"]) == 1
    assert f"- {right}" in v.answer and f"- {pure}" in v.answer and "$8,495.01 but August" in v.answer


@pytest.mark.parametrize(
    ("text", "limitation"),
    [
        ("GPU costs for August 2024 are not recorded in the data.", True),
        ("The notes do not contain a budget.", True),
        ("The sources do not mention a vendor.", True),
        ("I could not find the vendor.", True),
        ("I looked, but could not find a vendor in the documents.", True),
        ("There is no record of an H200 order.", True),
        ("No data after June in the runs table.", True),
        ("数据中没有8月的记录。", True),
        ("VAT is not included in the price.", False),
        ("The policy does not cover travel.", False),
        ("Some data is missing.", False),
        ("预算缺少 20%。", False),
        ("Costs rose 12% in Q3.", False),
    ],
)
def test_limitation_phrases(text, limitation):
    assert is_limitation(text) is limitation


# --- freeze-8 F2: the flag goes to a verification-notes footer ------------------------------------------------------
def test_footer_flags_keep_the_lead_sentence_as_drafted(tmp_path):
    from omnirag.verify.revise import FLAG_NOTE, footer, is_flagged, split_footer

    env = make_env(tmp_path, ["verify.flag_style=footer"])
    lead = f"The speech project's GPU cost in June-July 2024 was $9,200.00 [{env.draft_id}]."
    draft = f"{lead}\n- The notes describe a migration plan and its budget [{env.chunk}]."
    env.router.queues["numeric"] += recompute_script((8495.01, "USD", "2024", "speech project"))
    env.router.queues["text"] += [verdict("supported"), verdict("partial", reason="no budget")]
    env.router.queues["revise"] += [fake_text("DELETE")]
    v = run_verify(env, draft)
    lead_c, item = v.claims
    assert lead_c.status == "failed_kept" and lead_c.text == lead and lead_c.original is None
    assert item.status == "unchecked" and item.text.endswith(f"budget [{env.chunk}].") and FLAG_NOTE in item.notes
    assert is_flagged(lead_c) and is_flagged(item.__dict__) and "(could not be verified)" not in v.answer
    body, notes = split_footer(v.answer)
    assert body == draft and notes == footer(True, True)
    assert notes == ("Verification notes: could not be independently verified against the sources: the main "
                     "statement and some supporting details.")  # fmt: skip
    assert not re.search(r"\d", notes) and parse_abstention(v.answer) == (False, None)


def test_footer_absent_when_nothing_is_flagged_and_split_footer_is_a_no_op(tmp_path):
    from omnirag.verify.revise import split_footer

    env = make_env(tmp_path, ["verify.flag_style=footer"])
    draft = f"The speech project moved to H200 GPUs [{env.chunk}]."
    env.router.queues["text"] += [verdict("supported")]
    v = run_verify(env, draft)
    assert v.answer == draft and split_footer(draft) == (draft, "")
    assert split_footer("A [x].\n\nVerification notes: could not be ... details.") == ("A [x].", "Verification notes: could not be ... details.")


# --- freeze-8 F4: verify-and-retry ---------------------------------------------------------------------------------
RETRY = ["components.verification=true", "verify.replay=false"]  # no replay: the unconfirmed lead needs two recomputes
DISAGREE = ((8495.01, "USD", "2024-06 to 2024-07", "speech project"), (4000.0, "USD", "2024-06", "speech project"))


def agent_users(router):
    """The question message of each main-agent pass (the loop extends one message list per pass in place)."""
    passes = list({id(p["messages"]): p["messages"] for p in router.calls["agent"]}.values())
    return [next(m["content"] for m in msgs if m["role"] == "user") for msgs in passes]


def unconfirmed_first_pass(router, cost="$9,100.00"):
    draft_agent(router, cost)
    router.queues["numeric"] += recompute_script(DISAGREE[0]) + recompute_script(DISAGREE[1])
    router.queues["text"] += [verdict("supported")]


def test_guided_retry_is_told_only_the_fact_and_is_accepted_on_a_fresh_match(tmp_path, corpus):
    from omnirag.verify.retry import GUIDED_HINT

    rag, router = rag_with(tmp_path, corpus, [*RETRY, "verify.retry_hint=guided"])
    unconfirmed_first_pass(router)
    draft_agent(router, "$8,495.01")  # the retry
    router.queues["numeric"] += recompute_script(DISAGREE[0])  # a fresh recompute of the retry's lead
    router.queues["text"] += [verdict("supported")]
    res = rag.answer(QUESTION, qid="q1")
    assert "$8,495.01" in res.answer and "$9,100.00" not in res.answer and res.claims[0].status == "verified"
    retry = res.verification_summary["retry"]
    assert retry["accepted"] and retry["mode"] == "guided" and retry["trigger"]["why"] == "unconfirmed"
    assert retry["fresh_recomputes"] == 1 and "$9,100.00" in res.draft_answer and "$8,495.01" in retry["retry_draft"]
    first, second = agent_users(router)
    assert first == QUESTION and second == f"{QUESTION}\n\n{GUIDED_HINT}"
    assert "8,495.01" not in second and "4,000" not in second and "9,100" not in second  # the fact only
    assert any(s.get("event") == "verify_retry_done" and s["accepted"] for s in res.steps)


def test_retry_with_the_same_lead_number_keeps_the_first_answer(tmp_path, corpus):
    rag, router = rag_with(tmp_path, corpus, [*RETRY, "verify.retry_hint=guided"])
    unconfirmed_first_pass(router)
    draft_agent(router, "$9,100.00")  # the same number again; a recompute that (wrongly) matches it is not enough
    router.queues["numeric"] += recompute_script((9100.0, "USD", "2024-06 to 2024-07", "speech project"))
    router.queues["text"] += [verdict("supported")]
    res = rag.answer(QUESTION)
    retry = res.verification_summary["retry"]
    assert not retry["accepted"] and "is the first draft's" in retry["reason"] and res.claims[0].status == "unchecked"


def test_retry_whose_lead_is_still_unmatched_keeps_the_first_answer(tmp_path, corpus):
    rag, router = rag_with(tmp_path, corpus, [*RETRY, "verify.retry_hint=guided"])
    unconfirmed_first_pass(router)
    draft_agent(router, "$7,000.00")
    router.queues["numeric"] += (recompute_script((8495.01, "USD", "2024", "speech project"))
                                 + recompute_script((1000.0, "USD", "2024", "speech project")))  # fmt: skip
    router.queues["text"] += [verdict("supported")]
    res = rag.answer(QUESTION)
    assert "$9,100.00" in res.answer and "$7,000.00" not in res.answer
    retry = res.verification_summary["retry"]
    assert not retry["accepted"] and "first answer stays" in retry["reason"] and "$7,000.00" in retry["retry_draft"]


def test_unguided_retry_gets_a_neutral_line_and_off_never_retries(tmp_path, corpus):
    from omnirag.verify.retry import GUIDED_HINT, UNGUIDED_HINT

    rag, router = rag_with(tmp_path, corpus, [*RETRY, "verify.retry_hint=unguided"])
    unconfirmed_first_pass(router)
    draft_agent(router, "$8,495.01")
    router.queues["numeric"] += recompute_script(DISAGREE[0])
    router.queues["text"] += [verdict("supported")]
    res = rag.answer(QUESTION)
    assert agent_users(router) == [QUESTION, f"{QUESTION}\n\n{UNGUIDED_HINT}"]
    assert res.verification_summary["retry"]["accepted"] and "confirm" not in UNGUIDED_HINT
    assert abs(len(UNGUIDED_HINT) - len(GUIDED_HINT)) < 0.4 * len(GUIDED_HINT)  # about the same length

    rag, router = rag_with(tmp_path / "b", corpus, [*RETRY, "verify.retry_hint=off"])
    unconfirmed_first_pass(router)
    res = rag.answer(QUESTION)
    assert len(agent_users(router)) == 1 and "retry" not in res.verification_summary


def test_retry_trigger_and_acceptance_rules():
    from omnirag.answer import Claim
    from omnirag.verify.retry import accept, retry_hint, retry_trigger

    def lead(outcome, status="unchecked", value=5.0, **n):
        c = Claim(f"Cost was ${value:g} [sql:aaaaaaaaaaaa].", ["sql:aaaaaaaaaaaa"], status)
        c.numbers = [{"draft": f"${value:g}", "draft_value": value, "outcome": outcome,
                      "recomputed": n.pop("rec", None), "reason": n.pop("reason", ""), **n}]  # fmt: skip
        return [c]

    assert retry_trigger(lead("match", "verified")) is None
    assert retry_trigger(lead("unverifiable", unconfirmed="value", rec={"value": 7.0})) == {
        "why": "unconfirmed", "draft": "$5", "status": "unchecked"}  # fmt: skip
    assert retry_trigger(lead("unverifiable")) is None  # never determined: not recomputable, no retry
    assert retry_trigger(lead("mismatch", "failed_kept", rec={"value": 7.0}, confirmed="agreement")) is None
    assert retry_trigger(lead("unverifiable", unconfirmed="value", reason="beyond verify.max_numeric_claims")) is None
    assert retry_trigger([Claim("No number here.", [])]) is None
    assert "recomput" in retry_hint("guided") and retry_hint("off") is None
    first = lead("unverifiable", unconfirmed="value")
    assert accept(first, lead("match", "verified", value=7.0))[0]
    assert not accept(first, lead("match", "verified", value=5.0))[0]  # the same number
    assert not accept(first, lead("match", "revised", value=7.0))[0]
    assert not accept(first, lead("match", "verified", value=7.0, kept_from_round_0=True))[0]
    assert not accept(first, lead("unverifiable", value=7.0))[0]
