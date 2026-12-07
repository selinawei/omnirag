import copy
import datetime as dt
import json
import re
from types import SimpleNamespace

import pytest

from omnirag import pipeline as pipeline_mod
from omnirag.agent import build_tools, execute
from omnirag.agent.loop import LoopResult, empty_usage
from omnirag.agent.prompts import UNGROUNDED_MSG
from omnirag.agent.reflect import (
    GATHER_MSG,
    MAX_GAPS,
    REFLECT_SYSTEM,
    Period,
    RuleHit,
    Sufficiency,
    abstention_text,
    evidence_block,
    gather_message,
    parse_periods,
    reflect,
)
from omnirag.config import ConfigError, load_config
from omnirag.llm import FakeTransport, fake_error, fake_text, fake_tool_calls
from omnirag.pipeline import BASE_TOOLS, OmniRAG
from tests.conftest import FIXTURE_CONFIG

D = dt.date
CARD = {"short": "GPU runs with their dates and cost", "caveats": [], "example_queries": []}
CHUNK = "chunk:notes_md:c0"
SQL_ID = re.compile(r"sql:[0-9a-f]{12}")
COVERAGE = "runs_csv.runs: 2024-06-03 to 2024-07-15"
IN_2024 = (D(2024, 1, 1), D(2024, 12, 31))
FENCED = (
    "```json\n"
    + json.dumps(
        {"sufficient": False, "missing": ["y"], "conflict": False, "time_scope_ok": True, "reason_code": "not_in_data"}
    )
    + "\n```"
)


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


class Router:
    """Fake model: card calls get a card, reflect calls (`sufficiency` schema) and agent calls follow their scripts."""

    def __init__(self):
        self.queues = {"agent": [], "reflect": []}
        self.calls = {"agent": [], "reflect": []}
        self.transport = FakeTransport(self._respond)

    @staticmethod
    def stage(payload):
        name = ((payload.get("response_format") or {}).get("json_schema") or {}).get("name")
        if name == "source_card":
            return "card"
        if name == "sufficiency":
            return "reflect"
        if "response_format" in payload:
            raise AssertionError(f"unexpected structured call {name}")
        return "agent"

    def _respond(self, endpoint, payload):
        st = self.stage(payload)
        if st == "card":
            return fake_text(json.dumps(CARD))
        self.calls[st].append(copy.deepcopy(payload))  # the loop extends the same message list later
        if not self.queues[st]:
            raise AssertionError(f"no scripted response left for stage {st}")
        r = self.queues[st].pop(0)
        return r(payload) if callable(r) else r


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("reflect")
    corpus = root / "corpus"
    corpus.mkdir()
    (corpus / "runs.csv").write_text(
        "project,date,cost\nspeech,2024-06-03,4000.0\nspeech,2024-07-15,4495.01\nvision,2024-06-20,1000.0\n"
    )
    (corpus / "notes.md").write_text(
        "# Plan\n\nThe speech project moved to H200 GPUs in July 2024. "
        "The planning memo puts the speech project June GPU cost at $5,200.\n"
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OMNIRAG_LOCAL_KEY", "k-local")
        rag = OmniRAG(load_config(FIXTURE_CONFIG), root / "index", run_dir=root / "run", transport=Router().transport)
        rag.ingest(corpus)
    return root / "index"


def make(tmp_path, index_dir, overrides=()):
    router = Router()
    # the agent stage alone (no planner, no verification): reflection is what these tests exercise
    config = load_config(FIXTURE_CONFIG, ["components.verification=false", "components.planner=false", *overrides])
    return OmniRAG(config, index_dir, run_dir=tmp_path / "run", transport=router.transport), router


@pytest.fixture
def env(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir)
    ctx = rag.new_context()
    build_tools(ctx, set(BASE_TOOLS))
    return SimpleNamespace(rag=rag, router=router, ctx=ctx)


def sql(ctx, query):
    r = execute(ctx, "run_sql", {"query": query})
    assert r.error is None, r.error
    return r.evidence_ids[0]


def draft(text):
    return LoopResult(text, [], [], empty_usage())


def verdict(sufficient, missing=(), reason="none", conflict=False, time_ok=True):
    return fake_text(json.dumps({"sufficient": sufficient, "missing": list(missing), "conflict": conflict,
                                 "time_scope_ok": time_ok, "reason_code": reason}))  # fmt: skip


def tool_text(payload):
    return "\n".join(m["content"] or "" for m in payload["messages"] if m["role"] == "tool")


def answer_with(template):
    """An agent reply filling {chunk} and {sql} with the last such ids its tool results showed."""

    def respond(payload):
        t = tool_text(payload)
        sqls = SQL_ID.findall(t)
        return fake_text(template.format(chunk=CHUNK, sql=sqls[-1] if sqls else ""))

    return respond


def user_prompt(payload):
    return payload["messages"][1]["content"]


def spans(rag, component, kind=None, qid=None):
    return [r for r in rag.tracer.records() if r["component"] == component and (kind is None or r["kind"] == kind)
            and (qid is None or r["qid"] == qid)]  # fmt: skip


# --- configuration --------------------------------------------------------------------------------------------------
def test_reflect_settings(load):
    cfg = load()
    assert cfg.reflect.thinking is False and cfg.reflect.conflict_rel_tol == 0.01
    assert not cfg.reflect.recheck_abstentions and cfg.limits["reflection_rounds"] == 2
    assert load(overrides=["reflect.conflict_rel_tol=0.05"]).reflect.conflict_rel_tol == 0.05
    with pytest.raises(ConfigError):
        load(overrides=["reflect.unknown_key=1"])
    with pytest.raises(ConfigError):
        load(overrides=["reflect.evidence_chars=0"])
    prod = load_config()  # configs/default.yaml carries the section
    assert prod.reflect.thinking is False and prod.components["reflection"] is True


# --- periods --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What did the speech project spend on GPUs in 2019?", [(D(2019, 1, 1), D(2019, 12, 31))]),
        ("What was revenue in Q3 2026?", [(D(2026, 7, 1), D(2026, 9, 30))]),
        ("2026 Q3 revenue?", [(D(2026, 7, 1), D(2026, 9, 30))]),
        ("Revenue in the third quarter of 2026?", [(D(2026, 7, 1), D(2026, 9, 30))]),
        ("Costs from June–September 2026?", [(D(2026, 6, 1), D(2026, 9, 30))]),
        ("Costs from June to September 2026?", [(D(2026, 6, 1), D(2026, 9, 30))]),
        ("Spend from November to February 2025?", [(D(2024, 11, 1), D(2025, 2, 28))]),
        ("Spend between 2024-06-01 and 2024-07-15?", [(D(2024, 6, 1), D(2024, 7, 15))]),
        ("What happened on 2024-06-03?", [(D(2024, 6, 3), D(2024, 6, 3))]),
        ("Costs in 2024-06?", [(D(2024, 6, 1), D(2024, 6, 30))]),
        ("June 15, 2024 outage?", [(D(2024, 6, 15), D(2024, 6, 15))]),
        ("Spend in the first half of 2025?", [(D(2025, 1, 1), D(2025, 6, 30))]),
        ("H2 2025 spend?", [(D(2025, 7, 1), D(2025, 12, 31))]),
        ("Costs since July 2026?", [(D(2026, 7, 1), None)]),
        ("Costs before 2020?", [(None, D(2019, 12, 31))]),
        ("Costs after Q2 2024?", [(D(2024, 7, 1), None)]),
        ("Costs in FY2024?", [(D(2023, 1, 1), D(2024, 12, 31))]),  # a fiscal year is widened
        ("Costs from 2019 to 2021?", [(D(2019, 1, 1), D(2021, 12, 31))]),
        ("costs 2019-2021?", [(D(2019, 1, 1), D(2021, 12, 31))]),
        ("Compare 2019 and 2024", [(D(2019, 1, 1), D(2019, 12, 31)), (D(2024, 1, 1), D(2024, 12, 31))]),
        ("In 2024, compare June and July", [IN_2024, (D(2024, 6, 1), D(2024, 6, 30)), (D(2024, 7, 1), D(2024, 7, 31))]),
        ("2024年3月的成本？", [(D(2024, 3, 1), D(2024, 3, 31))]),
        ("2024年第三季度的收入？", [(D(2024, 7, 1), D(2024, 9, 30))]),
        ("2023年以来的成本？", [(D(2023, 1, 1), None)]),
        ("Costs in July?", [{7}]),  # a yearless month: July of any year
        ("Report for Q3?", [{7, 8, 9}]),
        ("语音项目 6 到 9 月已完成实验的 GPU 成本？", [{6, 7, 8, 9}]),
        ("How much since July?", ["always"]),  # open-ended and yearless: resolved against the data
        ("What is the latest cost?", ["always"]),
        ("Costs in the last 3 months?", ["always"]),
        ("Which cluster costs more?", []),
        ("May I ask what the costs were?", []),
        ("How many runs used 2048 tokens?", None),  # not clearly a year: not judged
        ("Total spend for $2000 or more?", None),
        ("2023 vs 2024 costs?", None),
    ],
)
def test_parse_periods(question, expected):
    got = parse_periods(question)
    if expected is None:
        assert got is None
        return
    assert ["always" if p.always else set(p.months) if p.months else (p.lo, p.hi) for p in got] == expected


def test_period_overlap():
    lo, hi = D(2024, 6, 3), D(2024, 7, 15)
    assert Period("x", D(2024, 7, 1), D(2024, 9, 30)).overlaps(lo, hi)  # partly covered is not out of range
    assert not Period("x", D(2019, 1, 1), D(2019, 12, 31)).overlaps(lo, hi)
    assert Period("x", None, D(2024, 6, 3)).overlaps(lo, hi) and not Period("x", D(2024, 7, 16)).overlaps(lo, hi)
    assert Period("x", months=frozenset({7})).overlaps(lo, hi)
    assert not Period("x", months=frozenset({8, 9})).overlaps(lo, hi)
    assert Period("x", months=frozenset({1})).overlaps(D(2023, 6, 1), D(2024, 6, 1))  # across a year end
    assert Period("x", always=True).overlaps(lo, hi)


# --- rules ----------------------------------------------------------------------------------------------------------
def test_rule_no_evidence(env):
    s = reflect("How much did the speech project spend?", draft("It spent a lot."), env.ctx)
    assert not s.sufficient and s.reason_code == "not_in_data" and s.decided_by == "rules"
    (hit,) = s.rule_hits
    assert hit.rule == "no_evidence" and hit.decisive and hit.data["gathered"] == 0
    assert hit.user == "I could not find this in the indexed sources"
    assert abstention_text(s) == "Cannot determine: not in the data — I could not find this in the indexed sources."
    assert s.missing == [hit.gap] and not env.router.calls["reflect"]  # rules decided: no model call
    sql(env.ctx, "SELECT SUM(cost) FROM runs")
    s = reflect("How much?", draft("It spent $9 [sql:0123456789ab]."), env.ctx)  # an id that does not resolve
    assert [h.rule for h in s.rule_hits] == ["no_evidence"] and s.rule_hits[0].data["gathered"] == 1
    assert reflect("How much?", draft(""), env.ctx).rule_hits[0].rule == "no_evidence"


def test_rule_empty_sql(env):
    ctx, q = env.ctx, env.router.queues["reflect"]
    none = sql(ctx, "SELECT cost FROM runs WHERE project = 'nlp'")
    null = sql(ctx, "SELECT SUM(cost) FROM runs WHERE project = 'nlp'")  # one row of NULL: no matching rows
    count = sql(ctx, "SELECT COUNT(*) FROM runs WHERE project = 'nlp'")  # zero matching rows

    # never decisive: an empty result asserting a value is a candidate for the model check
    for eid, state in ((none, "empty"), (null, "empty"), (count, "zero_rows")):
        q.append(verdict(False, ["the nlp project's GPU cost"], "not_in_data"))
        s = reflect("What did the nlp project spend?", draft(f"The nlp project spent $4,000 [{eid}]."), ctx)
        assert s.decided_by == "llm" and s.reason_code == "not_in_data" and s.missing == ["the nlp project's GPU cost"]
        assert [(h.rule, h.decisive, h.data["states"]) for h in s.rule_hits] == [("empty_sql", False, [state])]
    assert "is empty (no rows or only NULL values)" in user_prompt(env.router.calls["reflect"][0])
    assert "aggregates zero matching rows" in user_prompt(env.router.calls["reflect"][2])

    # an answer asserting absence is supported by the empty result: no rule hit, the model check decides
    for text in (f"None [{none}].", f"No project ran in August [{none}].", f"The nlp project spent nothing [{null}].",
                 f"It had 0 runs [{count}].", f"Zero runs [{count}].", f"The nlp project did not run [{none}].",
                 f"nlp 项目没有运行 [{none}]。"):  # fmt: skip
        q.append(verdict(True))
        s = reflect("Which projects ran in the first week of July 2024?", draft(text), ctx)
        assert s.sufficient and s.rule_hits == [] and s.decided_by == "llm", text

    # absence elsewhere in the draft does not excuse a statement that cites the empty result with a value
    q.append(verdict(True))
    s = reflect("Spend?", draft(f"No delays. The nlp project spent $4,000 [{none}]."), ctx)
    assert [h.rule for h in s.rule_hits] == ["empty_sql"]

    # a draft citing documents only: the question's empty SQL results make a candidate
    q.append(verdict(True))
    s = reflect("Where did the nlp work go?", draft(f"It moved to H200 GPUs [{CHUNK}]."), ctx)
    assert s.sufficient and [(h.rule, h.decisive) for h in s.rule_hits] == [("empty_sql", False)]


def test_rule_out_of_range(env):
    ctx, q = env.ctx, env.router.queues["reflect"]
    total = sql(ctx, "SELECT SUM(cost) FROM runs WHERE project = 'speech'")
    s = reflect("What did the speech project spend on GPUs in 2019?", draft(f"It spent $8,495.01 [{total}]."), ctx)
    assert s.decided_by == "rules" and s.reason_code == "out_of_range" and not s.time_scope_ok
    (hit,) = s.rule_hits
    assert hit.decisive and hit.data["basis"] == "cited" and hit.data["coverage"] == {"runs_csv.runs":
                                                                                         "2024-06-03 to 2024-07-15"}  # fmt: skip
    assert hit.detail == (f"the question asks about 2019 (2019-01-01 to 2019-12-31), but the relevant sources cover "
                          f"only {COVERAGE}; no source in the store covers that period")  # fmt: skip
    assert hit.user == "the question asks about 2019, but the available data covers only 2024-06-03 to 2024-07-15 " \
                       "(runs.csv)"  # fmt: skip

    # partly covered: not out of range (the answer must give the covered part and say what is missing)
    q.append(verdict(False, ["GPU cost for August and September 2024"]))
    s = reflect("What did the speech project spend from June to September 2024?", draft(f"$8,495.01 [{total}]."), ctx)
    assert s.decided_by == "llm" and s.rule_hits == [] and s.reason_code == "none"

    # a cited document has no date coverage: only a candidate
    q.append(verdict(False, ["GPU cost in 2019"], "out_of_range", time_ok=False))
    text = f"It spent $8,495.01 [{total}] and moved to H200 GPUs [{CHUNK}]."
    s = reflect("What did the speech project spend in 2019?", draft(text), ctx)
    assert [(h.rule, h.decisive) for h in s.rule_hits] == [("out_of_range", False)]
    assert s.decided_by == "llm" and s.reason_code == "out_of_range" and not s.time_scope_ok
    assert "(other cited sources have no date coverage to compare)" in user_prompt(env.router.calls["reflect"][-1])

    # a period that cannot be parsed with confidence is not judged
    q.append(verdict(True))
    s = reflect("How many runs used 2048 tokens?", draft(f"Three [{total}]."), ctx)
    assert s.sufficient and s.rule_hits == []

    # no citations: every source with date coverage in the store is relevant; the period rule names the reason
    s = reflect("What did the speech project spend in 2019?", draft("There is no 2019 data."), ctx)
    assert s.reason_code == "out_of_range" and {h.rule for h in s.rule_hits} == {"no_evidence", "out_of_range"}
    assert next(h for h in s.rule_hits if h.rule == "out_of_range").data["basis"] == "store"
    assert abstention_text(s) == ("Cannot determine: outside the data's time range — the question asks about 2019, "
                                  "but the available data covers only 2024-06-03 to 2024-07-15 (runs.csv).")  # fmt: skip


def test_out_of_range_is_decided_store_wide(tmp_path):
    """Citing a table that lacks the period is not decisive when another source of the store covers it."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "runs.csv").write_text("project,date,cost\nspeech,2024-06-03,4000.0\nspeech,2024-07-15,4495.01\n")
    (corpus / "old_runs.csv").write_text("project,date,cost\nspeech,2019-03-01,900.0\nspeech,2019-05-01,1100.0\n")
    rag, router = make(tmp_path, tmp_path / "index")
    rag.ingest(corpus)
    ctx = rag.new_context()
    build_tools(ctx, set(BASE_TOOLS))
    recent = sql(ctx, "SELECT SUM(cost) FROM runs WHERE project = 'speech'")

    router.queues["reflect"].append(verdict(False, ["GPU cost in 2019"], "none"))
    s = reflect("What did the speech project spend in 2019?", draft(f"It spent $8,495.01 [{recent}]."), ctx)
    (hit,) = s.rule_hits
    assert hit.rule == "out_of_range" and not hit.decisive and s.decided_by == "llm" and s.reason_code == "none"
    assert hit.data["covering"] == {"old_runs_csv.old_runs": "2019-03-01 to 2019-05-01"}
    assert hit.gap.startswith("data for 2019 (2019-01-01 to 2019-12-31) from the source that covers it: old_runs.csv "
                              "[old_runs_csv.old_runs] covers 2019-03-01 to 2019-05-01")  # fmt: skip
    assert "old_runs.csv [old_runs_csv.old_runs] covers 2019-03-01 to 2019-05-01" in gather_message(
        Sufficiency(False, [], "out_of_range", [hit]))  # fmt: skip

    # no citations: a source covers 2019, so the period is not out of range at all
    s = reflect("What did the speech project spend in 2019?", draft("No 2019 data."), ctx)
    assert [h.rule for h in s.rule_hits] == ["no_evidence"] and s.reason_code == "not_in_data"

    # a period no source covers stays decisive
    s = reflect("What did the speech project spend in 2015?", draft(f"It spent $8,495.01 [{recent}]."), ctx)
    assert s.decided_by == "rules" and s.reason_code == "out_of_range" and s.rule_hits[0].data["covering"] == {}


def test_rule_conflict(env):
    ctx, q = env.ctx, env.router.queues["reflect"]
    june = sql(ctx, "SELECT cost FROM runs WHERE project = 'speech' AND date LIKE '2024-06%'")
    question = "What was the speech project's June 2024 GPU cost?"
    text = f"The speech project's June 2024 GPU cost was $4,000 [{june}], but the planning memo gives $5,200 [{CHUNK}]."
    q.append(verdict(False, ["which June 2024 GPU cost is right"], "conflict", conflict=True))
    s = reflect(question, draft(text), ctx)
    (hit,) = s.rule_hits
    assert hit.rule == "conflict" and not hit.decisive  # only the model check confirms a conflict
    assert hit.data["pairs"] == [{"a": "$4,000", "a_ids": [june], "b": "$5,200", "b_ids": [CHUNK]}]
    assert s.decided_by == "llm" and s.conflict and s.reason_code == "conflict"
    assert f"possible conflict: values cited to different sources differ: $4,000 [{june}] vs $5,200 [{CHUNK}]" in (
        user_prompt(env.router.calls["reflect"][0]))  # fmt: skip

    def conflicts(answer):
        q.append(verdict(True))
        return [h for h in reflect(question, draft(answer), ctx).rule_hits if h.rule == "conflict"]

    assert not conflicts(f"The speech project spent $4,000 [{june}] and the vision project $1,000 [{CHUNK}].")
    assert not conflicts(f"June cost $4,000 [{june}], but the memo gives $4,020 [{CHUNK}].")  # within 1 %
    assert not conflicts(f"In 2024 it cost $4,000 [{june}], but in 2023 the memo gives $5,200 [{CHUNK}].")
    assert not conflicts(f"It cost $4,000 [{june}], but another query gave $5,200 [{june}].")  # same source
    assert not conflicts(f"It cost $4,000 [{june}], but the memo gives 52% [{CHUNK}].")  # different units


SUBSTITUTED = (f'The project "Heron Ledger Sync" does not exist in the sources; the closest project is the speech '
               f"project [{CHUNK}]. Assuming the intended project is that one, its GPU cost was $8,495.01 [{{sql}}].")


def test_rule_substitution_is_decisive_when_the_name_is_nowhere_in_the_evidence(env):
    """A draft that says a named project does not exist and answers for another one on an explicit reinterpretation:
    with no word of the name in the cited evidence, the rule decides (no model check): not in the data."""
    ctx = env.ctx
    total = sql(ctx, "SELECT SUM(cost) FROM runs WHERE project = 'speech'")
    question = "What was the GPU cost of project Heron Ledger Sync?"
    s = reflect(question, draft(SUBSTITUTED.format(sql=total)), ctx)
    hit = next(h for h in s.rule_hits if h.rule == "substitution")
    assert hit.decisive and hit.data["name"] == "Heron Ledger Sync"
    assert s.decided_by == "rules" and s.reason_code == "not_in_data" and not s.sufficient
    assert not env.router.calls["reflect"]
    assert abstention_text(s).startswith('Cannot determine: not in the data — The project "Heron Ledger Sync" '
                                         "does not exist in the sources")  # fmt: skip
    assert "under exactly that name" in gather_message(s)


def test_rule_substitution_is_a_candidate_when_the_name_is_in_the_evidence(env):
    """A word of the name is in the cited evidence (the entity may be there under a longer name): the model check
    decides, with the rule's note."""
    ctx = env.ctx
    total = sql(ctx, "SELECT SUM(cost) FROM runs WHERE project = 'speech'")
    text = (f'The project "Speech Archive" does not exist in the sources [{CHUNK}]. Assuming the intended project is the '
            f"speech project, its GPU cost was $8,495.01 [{total}].")  # fmt: skip
    env.router.queues["reflect"].append(verdict(False, ["a project named Speech Archive"], "not_in_data"))
    s = reflect("What was the GPU cost of project Speech Archive?", draft(text), ctx)
    hit = next(h for h in s.rule_hits if h.rule == "substitution")
    assert not hit.decisive and s.decided_by == "llm" and s.reason_code == "not_in_data"
    assert "answers on a reinterpretation" in user_prompt(env.router.calls["reflect"][0])


@pytest.mark.parametrize(
    "text",
    [
        "The speech project's GPU cost was $8,495.01 [{sql}].",
        "No runs failed in June 2024 [{sql}]; assuming the fiscal year is the calendar year, that is Q2.",
        "There is no separate budget table, so the cost comes from the runs: $8,495.01 [{sql}].",
        # derived measures: computing a metric the sources do not print is the normal case, not a substitution
        ("Operating margin is not mentioned in the filing, so it is interpreted as operating income divided by net "
         "sales: 12.3% [{sql}]."),
        "Fixed asset turnover is not listed in the report; it is likely meant as revenue / net PP&E = 3.2 [{sql}].",
        ("The metric \"cost per run\" is not mentioned in the notes; assuming it means total cost divided by runs, it "
         "is $2,831.67 [{sql}]."),
    ],
)
def test_rule_substitution_needs_a_named_entity_and_a_reinterpretation(env, text):
    ctx = env.ctx
    total = sql(ctx, "SELECT SUM(cost) FROM runs WHERE project = 'speech'")
    env.router.queues["reflect"].append(verdict(True))
    s = reflect("What was the speech project's GPU cost?", draft(text.format(sql=total)), ctx)
    assert not any(h.rule == "substitution" for h in s.rule_hits) and s.sufficient


def test_rule_conflict_stated_ignores_negations(env):
    from omnirag.agent.reflect import _rule_conflict_stated

    assert _rule_conflict_stated("The two reports show no discrepancy in the June cost.") is None
    assert _rule_conflict_stated("The sources do not conflict.") is None
    assert _rule_conflict_stated("The sources conflict on the June cost.") is not None


def test_rule_conflict_stated_is_a_candidate(env):
    """A draft that itself reports disagreeing sources and still answers: a conflict candidate for the model check."""
    ctx, q = env.ctx, env.router.queues["reflect"]
    june = sql(ctx, "SELECT cost FROM runs WHERE project = 'speech' AND date LIKE '2024-06%'")
    text = (f"The speech project's June 2024 GPU cost is reported differently across sources:\n- $4,000 in the runs "
            f"[{june}]\n- $5,200 in the planning memo [{CHUNK}]")  # fmt: skip
    q.append(verdict(False, ["which June 2024 GPU cost governs"], "conflict", conflict=True))
    s = reflect("What was the speech project's June 2024 GPU cost?", draft(text), ctx)
    hit = next(h for h in s.rule_hits if h.rule == "conflict_stated")
    assert not hit.decisive and s.decided_by == "llm" and s.reason_code == "conflict"
    assert "the draft itself says the sources disagree" in user_prompt(env.router.calls["reflect"][0])
    assert abstention_text(s).startswith("Cannot determine: sources conflict — the sources give different values")


def test_substituting_draft_abstains_after_the_gather_round(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir, ["limits.reflection_rounds=1"])
    router.queues["agent"] += [
        fake_tool_calls([("run_sql", {"query": "SELECT SUM(cost) FROM runs WHERE project = 'speech'"}),
                         ("search", {"query": "speech project H200"})]),
        answer_with(SUBSTITUTED),
        fake_tool_calls([("search", {"query": "Heron Ledger Sync"})]),
        answer_with(SUBSTITUTED),
    ]
    res = rag.answer("What was the GPU cost of project Heron Ledger Sync?")
    assert res.abstained and res.abstain_reason == "not_in_data" and not router.calls["reflect"]
    gather = router.calls["agent"][2]["messages"][-1]["content"]
    assert "exists in the sources under exactly that name" in gather


# --- the structured check -------------------------------------------------------------------------------------------
def test_llm_check_payload_and_trace(env):
    total = sql(env.ctx, "SELECT SUM(cost) FROM runs WHERE project = 'speech'")
    env.router.queues["reflect"].append(verdict(True, ["ignored when sufficient"], "not_in_data"))
    s = reflect("What did the speech project spend on GPUs?", draft(f"It spent $8,495.01 [{total}]."), env.ctx,
                ["monthly GPU cost of the speech project"], round_no=1)  # fmt: skip
    assert s.sufficient and s.decided_by == "llm" and s.missing == [] and s.reason_code == "none" and s.rule_hits == []
    (p,) = env.router.calls["reflect"]
    assert p["response_format"]["json_schema"]["name"] == "sufficiency" and p["temperature"] == 0
    assert p["response_format"]["json_schema"]["schema"]["required"] == ["sufficient", "missing", "conflict",
                                                                          "time_scope_ok", "reason_code"]  # fmt: skip
    assert p["chat_template_kwargs"] == {"enable_thinking": False}  # thinking off (a local endpoint)
    assert p["messages"][0]["content"] == REFLECT_SYSTEM and "tools" not in p
    user = user_prompt(p)
    assert user.startswith("Question: What did the speech project spend on GPUs?\n")
    assert "Evidence the plan expects:\n- monthly GPU cost of the speech project\n" in user
    assert f"Draft answer:\nIt spent $8,495.01 [{total}].\n" in user
    assert f"Cited evidence:\n[{total}]\nSQL: SELECT SUM(cost) FROM runs WHERE project = 'speech'" in user
    assert "8495.01" in user and "Automatic checks" not in user
    (step,) = spans(env.rag, "reflect", "step")
    assert step["name"] == "reflect:1" and step["input"]["round"] == 1
    assert step["output"]["sufficient"] is True and step["output"]["verdict"]["reason_code"] == "not_in_data"
    assert step["output"]["rule_hits"] == [] and step["output"]["decided_by"] == "llm"
    assert len(spans(env.rag, "reflect", "llm")) == 1


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (verdict(False, [" August 2024 ", ""], "none"), (False, ["August 2024"], "none", "llm")),
        (verdict(False, [], "out_of_range", time_ok=False), (False, [], "out_of_range", "llm")),
        (verdict(False, ["x"], "bogus"), (False, ["x"], "none", "llm")),  # unknown code: keep as partial
        (fake_text(FENCED), (False, ["y"], "not_in_data", "llm")),  # a fenced reply is repaired
        (fake_text("<think>hmm</think>not json"), (True, [], "none", "error")),  # fail open: the draft is kept
        (fake_text(json.dumps({"missing": []})), (True, [], "none", "error")),
        (fake_error(400, "model not loaded"), (True, [], "none", "error")),
    ],
)
def test_llm_verdict_parsing(env, reply, expected):
    env.router.queues["reflect"].append(reply)
    s = reflect("Spend?", draft(f"It moved to H200 GPUs [{CHUNK}]."), env.ctx)
    assert (s.sufficient, s.missing, s.reason_code, s.decided_by) == expected
    assert (s.note is not None) == (expected[3] == "error")


def test_evidence_block_is_bounded(env):
    total = sql(env.ctx, "SELECT SUM(cost) FROM runs WHERE project = 'speech'")
    block = evidence_block(env.ctx.store, [CHUNK, total, "sql:0123456789ab"], 20, 30)
    assert block.startswith(f"[{CHUNK}]\n") and block.split("\n\n")[0].endswith(" ...")  # cut at its share
    assert f"[{total}]\n" in block and "(1 more cited ids not shown: sql:0123456789ab)" in block
    assert evidence_block(env.ctx.store, ["sql:0123456789ab"], 100, 100) == (
        "[sql:0123456789ab]\n(unresolved: this evidence id is not in the store)")  # fmt: skip
    assert evidence_block(env.ctx.store, [], 100, 100) == "(none)"


def _long_sql(store, n=37):
    """A stored sql: result of `n` expense rows (the shape of core_easy-01: 37 FX-converted lines), longer than the
    1,500 characters freeze-7 showed the reflection."""
    rows = [[f"EXP-{k:04d}", "2026-08-%02d" % (k % 28 + 1), "Travel to the regional office for the quarterly review",
             round(100 + 7.31 * k, 2), "EUR"] for k in range(1, n + 1)]  # fmt: skip
    payload = {"sql": "SELECT id, date, description, amount, currency FROM expenses", "rows": rows, "row_count": n,
               "columns": ["id", "date", "description", "amount", "currency"], "truncated_at_cap": False,
               "lineage": {"expenses": list(range(1, n + 1))}, "lineage_counts": {"expenses": n},
               "lineage_exact": True, "lineage_note": None}  # fmt: skip
    return store.register_evidence("sql", payload)


def test_reflection_sees_the_whole_sql_result_with_row_count_first(env):
    """freeze-8 R2: a 37-row result is shown whole (row_count and lineage before the rows), with the note that
    row_count is authoritative; freeze-7 cut it after ~25 rows and the reflection called the evidence truncated."""
    sid = _long_sql(env.ctx.store)
    env.router.queues["reflect"].append(verdict(True))
    reflect("What is the total of the travel expenses in USD?", draft(f"The total is $11,685.48 [{sid}]."), env.ctx)
    user = user_prompt(env.router.calls["reflect"][0])
    block = user.split("Cited evidence:\n", 1)[1]
    assert block.startswith(f"[{sid}]\nSQL: SELECT id") and "\nrow_count: 37 (authoritative" in block
    assert block.index("row_count: 37") < block.index("EXP-0001") and "lineage: expenses=37 rows" in block
    assert all(f"EXP-{k:04d}" in block for k in range(1, 38)) and "elided" not in block.split("(Query results")[0]
    assert "row_count first; it is authoritative" in user


def test_reflection_sql_rows_beyond_the_cap_are_elided_for_display_only(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir, ["reflect.sql_evidence_chars=900"])
    ctx = rag.new_context()
    sid = _long_sql(ctx.store)
    router.queues["reflect"].append(verdict(True))
    reflect("Total of the travel expenses?", draft(f"The total is $11,685.48 [{sid}]."), ctx)
    block = user_prompt(router.calls["reflect"][0]).split("Cited evidence:\n", 1)[1]
    shown = [k for k in range(1, 38) if f"EXP-{k:04d}" in block]
    assert shown == list(range(1, len(shown) + 1)) and 0 < len(shown) < 37
    assert f"(rows {len(shown) + 1}-37 elided for display only: the result has 37 rows" in block
    assert "row_count: 37 (authoritative" in block  # the header is never cut


def test_reflection_freeze7_rendering_is_kept_behind_the_switch(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir, ["reflect.full_sql_evidence=false"])
    ctx = rag.new_context()
    sid = _long_sql(ctx.store)
    router.queues["reflect"].append(verdict(True))
    reflect("Total of the travel expenses?", draft(f"The total is $11,685.48 [{sid}]."), ctx)
    user = user_prompt(router.calls["reflect"][0])
    assert "EXP-0037" not in user and "row_count: 37" not in user and "authoritative" not in user
    assert user.split("Cited evidence:\n", 1)[1].split("\n\n")[0].endswith(" ...")


# --- messages -------------------------------------------------------------------------------------------------------
def test_gather_message_and_abstention_text():
    hit = RuleHit("out_of_range", True, "out_of_range", "runs_csv.runs: the draft cites sql:0123456789ab",
                  "data for 2019", user="the question asks about 2019, but the sources cover 2024")  # fmt: skip
    msg = gather_message(Sufficiency(False, ["a", "a", " b "], "none", []))
    assert msg == GATHER_MSG.format(gaps="- a\n- b") and msg.startswith("Before this answer is final")
    assert "Gather evidence for:\n- a\n- b\n" in msg
    assert gather_message(Sufficiency(False, [], "out_of_range", [hit])).count("- data for 2019") == 1
    assert "- the facts the question asks for" in gather_message(Sufficiency(False, [], "none", []))
    many = gather_message(Sufficiency(False, [f"gap {i}" for i in range(20)], "none", []))
    assert many.count("\n- gap") == MAX_GAPS

    assert abstention_text(Sufficiency(False, [hit.gap], "out_of_range", [hit], decided_by="rules")) == (
        "Cannot determine: outside the data's time range — the question asks about 2019, but the sources cover 2024."
    )
    assert abstention_text(Sufficiency(False, ["the hiring budget", "head count"], "not_in_data", [])) == (
        "Cannot determine: not in the data — the sources do not contain: the hiring budget; head count."
    )
    assert abstention_text(Sufficiency(False, [], "conflict", [])) == (
        "Cannot determine: sources conflict — the sources give different values and none says which is right."
    )
    assert abstention_text(Sufficiency(False, [], "not_in_data", [])) == (
        "Cannot determine: not in the data — I could not find this in the indexed sources.")  # fmt: skip
    internal = RuleHit("no_evidence", True, "not_in_data", "the draft cites no evidence id from the tool results", "g")
    text = abstention_text(Sufficiency(False, ["g"], "not_in_data", [internal], decided_by="rules"))
    assert "draft" not in text and "evidence id" not in text  # trace details never reach the user


# --- the pipeline stage ---------------------------------------------------------------------------------------------
def test_targeted_round_continues_the_same_loop(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir, ["limits.main_turns=4"])
    first = f"The speech project moved to H200 GPUs in July 2024 [{CHUNK}]."
    final = f"The speech project moved to H200 GPUs in July 2024 [{CHUNK}] and spent $8,495.01 on GPUs [{{sql}}]."
    router.queues["agent"] += [
        fake_tool_calls([("search", {"query": "speech project H200 GPUs"})]),
        answer_with(first),
        fake_tool_calls([("run_sql", {"query": "SELECT SUM(cost) FROM runs WHERE project = 'speech'"})]),
        answer_with(final),
    ]
    router.queues["reflect"] += [verdict(False, ["total GPU cost of the speech project"]), verdict(True)]
    res = rag.answer("When did the speech project move to H200, and what did it spend on GPUs?", qid="q1")
    sid = SQL_ID.search(res.answer).group(0)
    assert res.answer == final.format(sql=sid) and not res.abstained and set(res.evidence) == {CHUNK, sid}

    third = router.calls["agent"][2]  # the round: the same conversation plus the draft and the gaps
    assert third["messages"][:-2] == router.calls["agent"][1]["messages"]
    assert third["messages"][-2] == {"role": "assistant", "content": first}
    gather = third["messages"][-1]
    assert gather["role"] == "user" and gather["content"].startswith("Before this answer is final")
    assert "Gather evidence for:\n- total GPU cost of the speech project\n" in gather["content"]
    assert {t["function"]["name"] for t in third["tools"]} >= {"run_sql", "search"}  # tools still offered
    assert tool_text(router.calls["agent"][3]).endswith("steps left: 2")  # 4 turns - 1 (draft) - 1 (round)

    tools = [(s["tool"], s["turn"], s.get("round")) for s in res.steps if "tool" in s]
    assert tools == [("search", 1, None), ("run_sql", 2, 1)]  # turns numbered across the rounds
    events = [s for s in res.steps if s.get("event") in ("reflect", "reflection")]
    assert [(e["event"], e.get("round"), e.get("sufficient")) for e in events] == [
        ("reflect", 0, False), ("reflect", 1, True), ("reflection", None, None)]  # fmt: skip
    assert events[0]["missing"] == ["total GPU cost of the speech project"] and events[0]["decided_by"] == "llm"
    assert events[-1] == {"agent": "main", "turn": 2, "event": "reflection", "outcome": "sufficient", "rounds": 1}

    steps = spans(rag, "reflect", "step", qid="q1")
    assert [s["name"] for s in steps] == ["reflect:0", "reflect:1"]
    assert steps[0]["output"]["verdict"]["sufficient"] is False and steps[0]["output"]["rule_hits"] == []
    assert len(spans(rag, "agent", "step", qid="q1")) == 2  # the first loop and its continuation


def test_insufficient_after_rounds_abstains_without_verification(tmp_path, index_dir, monkeypatch):
    verified = []
    monkeypatch.setattr(pipeline_mod, "verify", lambda *a, **k: verified.append(a))
    rag, router = make(tmp_path, index_dir, ["components.verification=true", "limits.reflection_rounds=1"])
    text = f"The speech project moved to H200 GPUs [{CHUNK}]."
    router.queues["agent"] += [
        fake_tool_calls([("search", {"query": "speech project hiring budget"})]),
        fake_text(text),
        fake_tool_calls([("search", {"query": "hiring plan headcount budget"})]),
        fake_text(text),
    ]
    missing = ["the speech project's 2024 hiring budget"]
    router.queues["reflect"] += [verdict(False, missing, "not_in_data"), verdict(False, missing, "not_in_data")]
    res = rag.answer("What was the speech project's hiring budget?")
    assert res.abstained and res.abstain_reason == "not_in_data"
    assert res.answer == "Cannot determine: not in the data — the sources do not contain: the speech project's 2024 " \
                         "hiring budget."  # fmt: skip
    assert not verified and res.evidence == {} and len(router.calls["reflect"]) == 2
    assert res.steps[-1] == {"agent": "main", "turn": 2, "event": "reflection", "outcome": "abstained", "rounds": 1,
                             "reason": "not_in_data"}  # fmt: skip


def test_out_of_range_abstention_decided_by_rules(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir, ["limits.reflection_rounds=1"])
    router.queues["agent"] += [
        fake_tool_calls([("run_sql", {"query": "SELECT SUM(cost) FROM runs WHERE project = 'speech'"})]),
        answer_with("The speech project spent $8,495.01 on GPUs [{sql}]."),
        fake_tool_calls([("read_source_card", {"source": "runs_csv"})]),
        answer_with("The speech project spent $8,495.01 on GPUs [{sql}]."),
    ]
    res = rag.answer("What did the speech project spend on GPUs in 2019?")
    assert res.abstained and res.abstain_reason == "out_of_range" and not router.calls["reflect"]
    assert res.answer == ("Cannot determine: outside the data's time range — the question asks about 2019, but the "
                          "available data covers only 2024-06-03 to 2024-07-15 (runs.csv).")  # fmt: skip
    gather = router.calls["agent"][2]["messages"][-1]["content"]
    assert "- data for 2019 (2019-01-01 to 2019-12-31): the sources used so far cover only" in gather


def test_empty_result_answer_is_checked_not_abstained(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir)
    router.queues["agent"] += [
        fake_tool_calls(
            [
                (
                    "run_sql",
                    {"query": "SELECT DISTINCT project FROM runs WHERE date BETWEEN '2024-07-01' AND '2024-07-07'"},
                )
            ]
        ),
        answer_with("None of the projects ran in the first week of July 2024 [{sql}]."),
    ]
    router.queues["reflect"] += [verdict(True)]
    res = rag.answer("Which projects ran in the first week of July 2024?")
    assert not res.abstained and res.answer.startswith("None of the projects ran in the first week of July 2024 [sql:")
    (call,) = router.calls["reflect"]  # the model check decided, with no empty-result note
    assert "Automatic checks" not in user_prompt(call) and res.steps[-1]["outcome"] == "sufficient"


def test_conflict_abstention(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir, ["limits.reflection_rounds=0"])
    router.queues["agent"] += [
        fake_tool_calls([("run_sql", {"query": "SELECT cost FROM runs WHERE project = 'speech' AND "
                                               "date LIKE '2024-06%'"}), ("search", {"query": "June GPU cost"})]),
        answer_with("The June 2024 GPU cost was $4,000 [{sql}], but the planning memo gives $5,200 [{chunk}]."),
    ]  # fmt: skip
    router.queues["reflect"] += [verdict(False, ["which June 2024 cost is authoritative"], "conflict", conflict=True)]
    res = rag.answer("What was the speech project's June 2024 GPU cost?")
    sid = next(s["evidence_ids"][0] for s in res.steps if s.get("tool") == "run_sql")
    assert res.abstained and res.abstain_reason == "conflict"
    assert res.answer == (f"Cannot determine: sources conflict — the sources give different values: $4,000 [{sid}] "
                          f"vs $5,200 [{CHUNK}]; which June 2024 cost is authoritative.")  # fmt: skip
    assert set(res.evidence) == {sid, CHUNK}  # the conflicting evidence stays cited


def test_partial_answer_is_kept(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir, ["limits.reflection_rounds=1"])
    partial = "June-July 2024: $8,495.01 [{sql}]. August and September 2024 are not in the data."
    router.queues["agent"] += [
        fake_tool_calls([("run_sql", {"query": "SELECT SUM(cost) FROM runs WHERE project = 'speech'"})]),
        answer_with(partial),
        fake_tool_calls([("search", {"query": "speech GPU cost August September 2024"})]),
        answer_with(partial),
    ]
    gaps = ["GPU cost for August and September 2024"]
    router.queues["reflect"] += [verdict(False, gaps, "none", time_ok=False), verdict(False, gaps, "none")]
    res = rag.answer("What did the speech project spend on GPUs from June to September 2024?")
    assert not res.abstained and res.answer.startswith("June-July 2024: $8,495.01 [sql:")
    assert res.steps[-1]["outcome"] == "partial" and res.steps[-1]["rounds"] == 1


def test_round_reply_citing_earlier_results_is_not_sent_back(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir, ["limits.reflection_rounds=1"])
    text = f"The speech project moved to H200 GPUs in July 2024 [{CHUNK}]."
    router.queues["agent"] += [fake_tool_calls([("search", {"query": "speech H200"})]), fake_text(text),
                               fake_text(text)]  # the round answers from the results it already has  # fmt: skip
    router.queues["reflect"] += [verdict(False, ["the exact date"]), verdict(False, ["the exact date"])]
    res = rag.answer("When did the speech project move to H200?")
    assert res.answer == text and len(router.calls["agent"]) == 3
    assert all(m["content"] != UNGROUNDED_MSG for m in router.calls["agent"][-1]["messages"])
    assert not any(s.get("event") == "guard" for s in res.steps)


def test_no_steps_left_decides_at_once(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir, ["limits.main_turns=1"])
    router.queues["agent"] += [fake_tool_calls([("search", {"query": "speech hiring"})]),
                               fake_text(f"Hiring moved to H200 [{CHUNK}].")]  # fmt: skip
    router.queues["reflect"] += [verdict(False, ["the hiring budget"], "not_in_data")]
    res = rag.answer("What was the hiring budget?")
    assert res.abstained and len(router.calls["agent"]) == 2 and len(router.calls["reflect"]) == 1
    assert res.steps[-1]["rounds"] == 0


def test_empty_round_keeps_the_previous_draft(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir, ["limits.reflection_rounds=2"])
    text = f"The speech project moved to H200 GPUs [{CHUNK}]."
    router.queues["agent"] += [fake_tool_calls([("search", {"query": "speech H200"})]), fake_text(text),
                               fake_text(""), fake_text(""), fake_text("")]  # empty, forced final, re-ask  # fmt: skip
    router.queues["reflect"] += [verdict(False, ["the month"])]
    res = rag.answer("When did the speech project move to H200?")
    assert res.answer == text and not res.abstained and res.steps[-1]["outcome"] == "partial"
    assert len(router.calls["reflect"]) == 1


def test_agent_abstention_is_kept(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir)
    router.queues["agent"] += [fake_tool_calls([("search", {"query": "hiring budget"})]),
                               fake_text("Cannot determine: not in the data. No source mentions hiring.")]  # fmt: skip
    res = rag.answer("What was the hiring budget?", qid="qa")
    assert res.abstained and res.abstain_reason == "not_in_data" and not router.calls["reflect"]
    assert res.answer.startswith("Cannot determine: not in the data. No source")
    assert res.steps[-1]["outcome"] == "agent_abstained"
    (step,) = spans(rag, "reflect", "step", qid="qa")
    assert step["output"] == {"skipped": "the draft abstains"}

    rag, router = make(tmp_path / "b", index_dir, ["reflect.recheck_abstentions=true", "limits.reflection_rounds=0"])
    router.queues["agent"] += [fake_text("Cannot determine: outside the data's time range.")]
    res = rag.answer("What did the speech project spend in 2019?")
    assert res.abstained and res.abstain_reason == "out_of_range" and res.answer.startswith(
        "Cannot determine: outside the data's time range — the question asks about 2019")  # fmt: skip


def test_reflection_toggle_off(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir, ["components.reflection=false"])
    router.queues["agent"] += [fake_tool_calls([("search", {"query": "speech H200"})]),
                               fake_text("It spent a lot.")]  # fmt: skip
    res = rag.answer("What did the speech project spend?", qid="qoff")
    assert res.answer == "It spent a lot." and not res.abstained and not router.calls["reflect"]
    assert not spans(rag, "reflect") and not any(s.get("event") in ("reflect", "reflection") for s in res.steps)


def test_missing_reflect_role_is_config_error(tmp_path, index_dir):
    rag, router = make(tmp_path, index_dir)
    del rag.config.roles["local"]["reflect"]
    router.queues["agent"] += [fake_text("It spent a lot.")]
    with pytest.raises(ConfigError, match="role 'reflect' has no endpoint"):  # answer() checks keys before any work
        rag.answer("What did the speech project spend?")
    assert len(router.queues["agent"]) == 1  # the agent never ran

