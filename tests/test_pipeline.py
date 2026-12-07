import copy
import functools
import json
import re
from pathlib import Path

import pytest

from omnirag import cli
from omnirag.agent.prompts import UNGROUNDED_MSG
from omnirag.config import ConfigError, load_config
from omnirag.ingest.cards import build_cards
from omnirag.ingest.pipeline import ingest
from omnirag.llm import FakeTransport, fake_error, fake_text, fake_tool_calls
from omnirag.pipeline import UNRESOLVED, OmniRAG, history_messages
from omnirag.retrieve import IndexMismatchError
from tests.conftest import FIXTURE_CONFIG

CARD = {"short": "GPU runs with their hourly cost", "caveats": ["cost is USD per hour"], "example_queries": []}


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


class Model:
    """Fake endpoint: card calls (response_format) get a card; agent calls follow `script` in order."""

    def __init__(self, *script):
        self.script = list(script)
        self.transport = FakeTransport(self._respond)
        self.agent_calls: list[dict] = []
        self.card_calls = 0

    def _respond(self, endpoint, payload):
        if "response_format" in payload:
            self.card_calls += 1
            return fake_text(json.dumps(CARD))
        self.agent_calls.append(copy.deepcopy(payload))
        r = self.script.pop(0)
        return r(payload) if callable(r) else r


def cite_first_chunk(prefix=""):
    def respond(payload):
        tool = [m for m in payload["messages"] if m["role"] == "tool"][-1]["content"]
        eid = re.search(r"\[(chunk:[^\]]+)\]", tool).group(1)
        return fake_text(f"{prefix}The H100 cluster costs more per hour [{eid}].")

    return respond


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "notes.md").write_text(
        "# Pricing\n\nThe H100 cluster costs more per hour than the A100 cluster.\n\n"
        "# Migration\n\nMigration of the billing database finishes in March.\n"
    )
    (root / "runs.csv").write_text("gpu,cost\nH100,10.5\nA100,7.0\n")
    return root


# These tests script the agent stage only; the verification and reflection stages are tested in tests/test_verify.py
# and tests/test_reflect.py.
AGENT_ONLY = ["components.verification=false", "components.reflection=false"]


def make_rag(tmp_path, model, overrides=()):
    config = load_config(FIXTURE_CONFIG, [*AGENT_ONLY, *overrides])
    return OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)


@pytest.fixture
def rag(tmp_path, corpus):
    model = Model()
    r = make_rag(tmp_path, model)
    r.ingest(corpus)
    return r, model


def test_ingest_builds_cards_and_index(tmp_path, corpus, rag):
    r, model = rag
    sources = r.store.list_sources()
    assert {s.relpath for s in sources} == {"notes.md", "runs.csv"}
    assert all(r.store.get_card(s.source_id) is not None for s in sources) and model.card_calls == 2
    assert (tmp_path / "index" / "retrieval" / "meta.json").is_file() and r.index.rows
    embeds = len(model.transport.embed_calls)
    r2 = make_rag(tmp_path, model)
    report = r2.ingest(corpus)  # unchanged corpus: no new cards, index loaded rather than rebuilt
    assert {f.status for f in report.files} == {"unchanged"}
    assert model.card_calls == 2 and len(model.transport.embed_calls) == embeds


def test_answer_end_to_end(rag):
    r, model = rag
    model.script += [fake_tool_calls([("search", {"query": "H100 cluster cost per hour"})]), cite_first_chunk()]
    res = r.answer("Which cluster costs more?", qid="q1")
    assert res.answer.startswith("The H100 cluster costs more per hour [chunk:notes_md:c")
    eid = next(iter(res.evidence))
    assert "H100 cluster costs more" in res.evidence[eid] and res.claims[0].evidence_ids == [eid]
    assert not res.abstained and res.abstain_reason is None and res.mode == "fast"
    assert res.config_fingerprint == r.config.fingerprint() and res.latency_s > 0
    assert [s["tool"] for s in res.steps] == ["search"]
    system = model.agent_calls[0]["messages"][0]["content"]
    assert "notes_md [document]" in system and "runs_csv [table]: GPU runs with their hourly cost" in system
    assert {t["function"]["name"] for t in model.agent_calls[0]["tools"]} >= {"search", "run_sql", "research"}
    records = [json.loads(line) for line in Path(res.trace_path).read_text().splitlines()]
    mine = [x for x in records if x["qid"] == "q1"]
    assert {x["component"] for x in mine} >= {"answer", "agent", "tool:search", "retrieve"}  # embed bound to q1
    assert res.usage["completion_tokens"] == 10 and res.usage["prompt_tokens"] > 20  # 2 chats + query embed


def test_history_and_follow_up(rag):
    r, model = rag
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(11)]
    history += [{"role": "tool", "content": "x"}, {"role": "user", "content": ""}]
    model.script += [
        fake_text("It costs 10.5 [sql:0123456789ab]."),  # answered from memory: sent back by the guard
        fake_tool_calls([("search", {"query": "H100 cluster cost"})]),
        cite_first_chunk(),
    ]
    res = r.answer("And the H100?", history=history)
    sent = model.agent_calls[0]["messages"]
    assert [m["content"] for m in sent[1:-1]] == [f"m{i}" for i in range(3, 11)]  # last 8 user/assistant turns
    assert sent[-1] == {"role": "user", "content": "And the H100?"}
    assert model.agent_calls[1]["messages"][-1]["content"] == UNGROUNDED_MSG
    assert res.evidence and "sql:0123456789ab" not in res.answer
    assert history_messages(history, 0) == []


def test_thorough_mode_rewrites(rag):
    r, model = rag
    model.script += [
        fake_tool_calls([("search", {"query": "H100 cluster cost"})]),
        cite_first_chunk("Let me answer. "),
        cite_first_chunk(),  # the self-check removes the narration
    ]
    res = r.answer("Which cluster costs more?", mode="thorough")
    assert res.answer.startswith("The H100") and res.mode == "thorough"
    assert {"agent": "main", "event": "self_check", "revised": True} in res.steps
    assert "tools" not in model.agent_calls[-1] and "reply with exactly: OK" in model.agent_calls[-1]["messages"][-1][
        "content"]  # fmt: skip


def test_components_thorough_and_ok(tmp_path, corpus):
    model = Model()
    r = make_rag(tmp_path, model, ["components.thorough=true"])
    r.ingest(corpus)
    model.script += [fake_tool_calls([("search", {"query": "H100"})]), cite_first_chunk(), fake_text("OK")]
    res = r.answer("Which cluster costs more?")
    assert res.mode == "thorough" and res.answer.startswith("The H100")
    assert {"agent": "main", "event": "self_check", "revised": False} in res.steps


def test_thorough_self_check_overflow_keeps_draft(rag):
    r, model = rag
    model.script += [
        fake_tool_calls([("search", {"query": "H100 cluster cost"})]),
        cite_first_chunk(),
        fake_error(400, "This model's maximum context length is 32768 tokens"),
    ]
    res = r.answer("Which cluster costs more?", mode="thorough")
    assert res.answer.startswith("The H100 cluster costs more per hour [chunk:") and res.evidence
    event = next(s for s in res.steps if s.get("event") == "self_check")
    assert event["revised"] is False and "ContextTooLong" in event["note"]


def test_stale_index_is_detected_and_rebuilt(tmp_path, corpus, rag):
    r, model = rag
    (corpus / "extra.md").write_text("# Extra\n\nThe A100 cluster is retired in June.\n")
    ingest(corpus, r.store, r.config, r.llm, r.tracer)  # an earlier run that stopped before the index build
    build_cards(r.store, r.llm, r.tracer)
    with pytest.raises(IndexMismatchError, match="run ingest again"):
        _ = make_rag(tmp_path, model).index
    r2 = make_rag(tmp_path, model)
    report = r2.ingest(corpus)
    assert {f.status for f in report.files} == {"unchanged"}
    assert "extra_md" in {row["source_id"] for row in r2.index.rows}
    assert make_rag(tmp_path, model).index.rows  # the rebuilt index loads


def test_abstention_and_unresolved_evidence(rag):
    r, model = rag
    model.script += [
        fake_tool_calls([("run_sql", {"query": "SELECT gpu, cost FROM runs"})]),
        fake_text("Cannot determine: outside the data's time range: the runs table has no dates."),
    ]
    res = r.answer("What did the H100 cost in 2019?")
    assert res.abstained and res.abstain_reason == "out_of_range" and res.evidence == {}
    model.script += [
        fake_tool_calls([("search", {"query": "H100"})]),
        fake_text("H100 [chunk:notes_md:c99]."),
        fake_text("H100 [chunk:notes_md:c99]."),  # kept after the one re-ask
    ]
    res = r.answer("H100?")
    assert res.evidence == {"chunk:notes_md:c99": UNRESOLVED}


def test_subagents_disabled_hides_research(tmp_path, corpus):
    model = Model()
    r = make_rag(tmp_path, model, ["components.subagents=false"])
    r.ingest(corpus)
    model.script += [fake_text("Cannot determine: not in the data.")]
    res = r.answer("Anything?")
    assert "research" not in {t["function"]["name"] for t in model.agent_calls[0]["tools"]}
    assert "Use research" not in model.agent_calls[0]["messages"][0]["content"]
    assert res.abstained and res.abstain_reason == "not_in_data"


def test_bad_mode_and_missing_index(tmp_path):
    r = make_rag(tmp_path, Model())
    with pytest.raises(ValueError):
        r.answer("q", mode="slow")
    with pytest.raises(FileNotFoundError):
        r.answer("q")


def test_cli_smoke(tmp_path, corpus, monkeypatch, capsys):
    model = Model(fake_tool_calls([("search", {"query": "H100 cluster cost"})]), cite_first_chunk())
    monkeypatch.setattr(cli, "OmniRAG", functools.partial(OmniRAG, transport=model.transport))
    idx, runs = str(tmp_path / "index"), f"paths.runs_dir={tmp_path / 'runs'}"
    common = ["--config", str(FIXTURE_CONFIG), "--set", runs, *(x for o in AGENT_ONLY for x in ("--set", o))]
    assert cli.main(["ingest", "--set", "limits.main_turns=4", str(corpus), "--index", idx, *common]) == 0
    out = capsys.readouterr().out
    assert '"ingested": 2' in out and "cards: 2" in out

    ask = ["ask", "Which cluster costs more?", "--index", idx, "-v", *common, "--set", "limits.main_turns=4"]
    assert cli.main(ask) == 0
    out = capsys.readouterr().out
    assert "-> main turn 1: search(" in out and "The H100 cluster costs more per hour" in out
    assert "evidence:" in out and "1 tool calls, fast mode" in out
    trace = re.search(r"trace: (\S+)", out).group(1)

    assert cli.main(["trace", trace]) == 0
    out = capsys.readouterr().out
    assert "answer [step]" in out and "agent [llm]" in out and "tool:search [tool]" in out

    assert cli.main(["ask", "q", "--index", str(tmp_path / "none"), *common]) == 1
    assert "omnirag: error:" in capsys.readouterr().err


def test_cli_set_is_repeatable_and_keeps_positionals():
    args = cli.build_parser().parse_args(["ingest", "--set", "a.b=1", "corpus", "--index", "i", "--set", "c=2"])
    assert args.root == "corpus" and args.set == ["a.b=1", "c=2"]
    args = cli.build_parser().parse_args(["ask", "--set", "limits.main_turns=4", "Why?", "--index", "i"])
    assert args.question == "Why?" and args.set == ["limits.main_turns=4"]


# --- key preflight (final review S1) ------------------------------------------------------------------------------
def test_missing_key_fails_before_any_work_naming_role_endpoint_and_variable(tmp_path, corpus, monkeypatch):
    monkeypatch.delenv("CS2680_API_KEY")  # verifier_text -> course_api
    model = Model()
    config = load_config(FIXTURE_CONFIG, ["verify.text_fallback_role=null"])  # no fallback: a missing key is an error
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)
    rag.ingest(corpus)  # ingestion needs only the ingestion roles' keys (not the verifier's)
    calls = len(model.transport.calls)
    with pytest.raises(ConfigError) as err:
        rag.answer("Which cluster costs more?")
    msg = str(err.value)
    assert "verifier_text" in msg and "course_api" in msg and "CS2680_API_KEY" in msg
    assert len(model.transport.calls) == calls and not model.agent_calls  # no model work for the answer
    # verification off: the verifier's key is not needed
    OmniRAG(load_config(FIXTURE_CONFIG, ["components.verification=false"]), tmp_path / "index",
            run_dir=tmp_path / "run", transport=model.transport).preflight(answering=True)  # fmt: skip


def test_ingest_checks_the_ingestion_roles_before_any_work(tmp_path, corpus, monkeypatch):
    model = Model()
    rag = make_rag(tmp_path, model, ["roles.local.vision=course_api"])
    monkeypatch.delenv("CS2680_API_KEY")
    with pytest.raises(ConfigError, match="role 'vision' -> endpoint 'course_api' needs environment variable "
                                          "CS2680_API_KEY"):  # fmt: skip
        rag.ingest(corpus)
    assert not model.transport.calls and not model.transport.embed_calls and not (tmp_path / "index").exists()


def test_roles_in_use_follow_the_components():
    cfg = load_config(FIXTURE_CONFIG, ["components.planner=true"])
    assert cfg.roles_in_use() == ["embed", "answer", "router", "planner", "reflect", "verifier_num", "verifier_text"]
    off = load_config(FIXTURE_CONFIG, ["components.agentic=false", "components.verification=false"])
    assert off.roles_in_use() == ["embed", "answer"]
    assert cfg.roles_in_use(answering=False, ingestion=True) == ["embed", "vision", "planner", "answer"]
    nopg = load_config(FIXTURE_CONFIG, ["components.parsergen=false", "cards.role=answer"])
    assert nopg.roles_in_use(answering=False, ingestion=True) == ["embed", "vision", "answer"]


def test_fallback_card_is_degraded_and_written_again_on_the_next_ingest(tmp_path, corpus):
    state = {"fail": True}

    def respond(endpoint, payload):
        if state["fail"]:
            raise fake_error(400, "card model unavailable")
        return fake_text(json.dumps(CARD))

    transport = FakeTransport(respond)
    config = load_config(FIXTURE_CONFIG, AGENT_ONLY)
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=transport)
    rag.ingest(corpus)
    metas = {s.relpath: s.meta for s in rag.store.list_sources()}
    assert all("card model unavailable" in m["degraded"]["card"] for m in metas.values())
    assert all(c.profile["card"]["fallback"] for c in rag.store.list_cards())
    state["fail"] = False
    embeds = len(transport.embed_calls)
    report = rag.ingest(corpus)
    assert {f.status for f in report.files} == {"unchanged"}
    assert not any(c.profile["card"]["fallback"] for c in rag.store.list_cards())
    assert all("degraded" not in s.meta for s in rag.store.list_sources())
    assert len(transport.embed_calls) == embeds  # the index is reused: cards do not change it


def test_fallback_card_retries_are_bounded_and_skipped_without_reprocessing(tmp_path, corpus):
    transport = FakeTransport(lambda endpoint, payload: fake_error(400, "card model unavailable"))
    rag = OmniRAG(load_config(FIXTURE_CONFIG, AGENT_ONLY), tmp_path / "index", run_dir=tmp_path / "run",
                  transport=transport)  # fmt: skip
    rag.ingest(corpus)
    n = len(transport.calls)  # one card call per source

    def retries():
        return sorted(s.meta.get("degraded_retries", 0) for s in rag.store.list_sources())

    rag.ingest(corpus, reprocess_degraded=False)  # a stable index: fallback cards are kept as they are
    assert len(transport.calls) == n and retries() == [0, 0]
    for k in (1, 2):
        rag.ingest(corpus)
        assert len(transport.calls) == n * (k + 1) and retries() == [k, k]
    rag.ingest(corpus)  # ingest.max_degraded_retries = 2: no more automatic retries
    assert len(transport.calls) == 3 * n
    rag.ingest(corpus, retry_degraded=True)
    assert len(transport.calls) == 4 * n and retries() == [3, 3]


def test_question_usage_comes_from_running_totals_without_kept_records(tmp_path, corpus):
    model = Model(fake_tool_calls([("search", {"query": "H100"})]), cite_first_chunk())
    rag = make_rag(tmp_path, model, ["trace.keep_records=false"])
    rag.ingest(corpus)
    assert not rag.tracer.keeps_records and load_config().trace.keep_records is False
    res = rag.answer("Which GPU costs more?", qid="q1")
    # two fake chat calls of 10 / 5 tokens, plus the query embedding's tokens
    assert res.usage["prompt_tokens"] > 20 and res.usage["completion_tokens"] == 10
    assert rag.tracer._sink.records == []
