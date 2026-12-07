"""Overlay profiles (configs/*.yaml), the --profile CLI flag, single-shot mode and the two_paths switch end to end."""

import copy
import json
import re

import pytest
import yaml

from omnirag import cli
from omnirag.agent.planner import make_plan
from omnirag.agent.prompts import NO_TABLES_NOTE
from omnirag.agent.singleshot import drop_citations
from omnirag.config import CONFIGS_DIR, DEFAULT_CONFIG, ConfigError, load_config
from omnirag.llm import FakeTransport, fake_text
from omnirag.pipeline import OmniRAG
from omnirag.retrieve import IndexMismatchError
from tests.conftest import FIXTURE_CONFIG

PROFILES = {
    "ablation_no_two_paths": {"two_paths": False},
    "ablation_no_agentic": {"agentic": False},
    "ablation_no_verification": {"verification": False},
    "ablation_no_parsergen": {"parsergen": False},
}

CARD = {"short": "GPU runs with their hourly cost", "caveats": [], "example_queries": []}


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k-or-0123456789")


# --- profiles ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,flips", PROFILES.items())
def test_ablation_profile_flips_exactly_its_switch(name, flips):
    base, cfg = load_config(DEFAULT_CONFIG), load_config(DEFAULT_CONFIG, profiles=[name])
    assert {k for k in cfg.components if cfg.components[k] != base.components[k]} == set(flips)
    assert all(cfg.components[k] is v for k, v in flips.items())
    dump = lambda c: {k: v for k, v in c.model_dump().items() if k != "components"}
    assert dump(cfg) == dump(base)  # nothing but components changes


def test_api_mode_profile_selects_the_openrouter_roles():
    cfg = load_config(DEFAULT_CONFIG, profiles=["api_mode"])
    assert cfg.mode == "api" and cfg.components == load_config(DEFAULT_CONFIG).components
    for role in ("answer", "router", "planner", "reflect", "verifier_num"):
        name, ep = cfg.endpoint_for(role)
        assert (name, ep.model) == ("openrouter_answer", "openai/gpt-6-luna")
        assert (ep.base_url, ep.api_key_env, ep.kind) == ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "api")
    name, ep = cfg.endpoint_for("verifier_text")
    assert (name, ep.model) == ("openrouter_verifier", "google/gemini-2.5-flash-lite")
    assert cfg.endpoints["openrouter_judge"].model == "anthropic/claude-haiku-5.5"
    assert cfg.endpoints["openrouter_fullread"].model == "openai/gpt-6-luna"
    assert cfg.endpoints["openrouter_answer"].price_in_per_m > 0
    assert load_config(DEFAULT_CONFIG).endpoint_for("answer")[0] == "local_answer"  # the default stays local


def test_profile_files_are_thin_overlays():
    for name in [*PROFILES, "api_mode"]:
        data = yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text())
        assert set(data) <= {"mode", "components"} and "endpoints" not in data and "roles" not in data


def test_profiles_apply_in_order_and_overrides_come_last():
    cfg = load_config(
        DEFAULT_CONFIG, ["limits.main_turns=3"], ["api_mode", "ablation_no_agentic", "ablation_no_agentic"]
    )
    assert cfg.mode == "api" and cfg.components["agentic"] is False and cfg.limits["main_turns"] == 3
    cfg = load_config(DEFAULT_CONFIG, ["components.agentic=true"], ["ablation_no_agentic"])
    assert cfg.components["agentic"] is True
    two = load_config(DEFAULT_CONFIG, profiles=["ablation_no_agentic", "ablation_no_verification"])
    assert (two.components["agentic"], two.components["verification"]) == (False, False)
    assert two.components["two_paths"] is True  # untouched keys keep their values (deep merge)


def test_profiles_deep_merge_mappings(tmp_path, monkeypatch):
    monkeypatch.setattr("omnirag.config.CONFIGS_DIR", tmp_path)
    (tmp_path / "deep.yaml").write_text(
        "limits: {main_turns: 4}\nverify: {rel_tol: 0.1}\nendpoints:\n  local_answer: {max_concurrency: 2}\n"
    )
    cfg = load_config(DEFAULT_CONFIG, profiles=["deep"])
    base = load_config(DEFAULT_CONFIG)
    assert cfg.limits["main_turns"] == 4 and cfg.limits["subagent_steps"] == base.limits["subagent_steps"]
    assert cfg.verify.rel_tol == 0.1 and cfg.verify.max_parallel == base.verify.max_parallel
    ep = cfg.endpoints["local_answer"]
    assert ep.max_concurrency == 2 and ep.model == base.endpoints["local_answer"].model


@pytest.mark.parametrize(
    "body",
    ["components: {bogus: true}\n", "limits: {no_such_limit: 1}\n", "bogus_section: 1\n", "verify: {nope: 1}\n",
     "roles: {api: {made_up_role: openrouter_answer}}\n", "endpoints: {local_answer: {nope: 1}}\n",
     "- a\n- b\n", "components: [unclosed\n"],
)  # fmt: skip
def test_unknown_keys_and_bad_files_are_config_errors(tmp_path, monkeypatch, body):
    monkeypatch.setattr("omnirag.config.CONFIGS_DIR", tmp_path)
    (tmp_path / "bad.yaml").write_text(body)
    with pytest.raises(ConfigError):
        load_config(DEFAULT_CONFIG, profiles=["bad"])


def test_unknown_profile_name_is_a_config_error_naming_the_available_ones():
    with pytest.raises(ConfigError, match="unknown profile 'nope'.*api_mode"):
        load_config(DEFAULT_CONFIG, profiles=["nope"])
    for bad in ("../default", "a/b", ""):
        with pytest.raises(ConfigError, match="invalid profile name"):
            load_config(DEFAULT_CONFIG, profiles=[bad])
    assert load_config(DEFAULT_CONFIG, profiles=["api_mode.yaml"]).mode == "api"


def test_profiles_also_overlay_the_test_fixture_config():
    cfg = load_config(FIXTURE_CONFIG, profiles=["ablation_no_agentic"])
    assert cfg.components["agentic"] is False and cfg.components["planner"] is False


def test_cli_profile_flag_is_repeatable_and_loaded_by_every_command():
    parser = cli.build_parser()
    for argv in (["ask", "q", "--index", "i"], ["ingest", "d", "--index", "i"], ["serve", "--index", "i"]):
        args = parser.parse_args([*argv, "--profile", "api_mode", "--profile", "ablation_no_agentic"])
        assert args.profile == ["api_mode", "ablation_no_agentic"]
        cfg = cli._load(args)
        assert cfg.mode == "api" and cfg.components["agentic"] is False
    assert parser.parse_args(["ask", "q", "--index", "i"]).profile == []


def test_cli_unknown_profile_exits_with_an_error(capsys):
    assert cli.main(["ask", "q", "--index", "nowhere", "--profile", "nope"]) == 1
    assert "unknown profile" in capsys.readouterr().err


# --- single-shot mode ----------------------------------------------------------------------------------------------
class Model:
    """Fake endpoint: cards for response_format calls; every other chat call is an agent-role call."""

    def __init__(self, *script):
        self.script = list(script)
        self.transport = FakeTransport(self._respond)
        self.agent_calls: list[dict] = []

    def _respond(self, endpoint, payload):
        if "response_format" in payload:
            return fake_text(json.dumps(CARD))
        self.agent_calls.append(copy.deepcopy(payload))
        r = self.script.pop(0)
        return r(payload) if callable(r) else r


def first_passage_id(payload):
    text = "\n".join(m["content"] for m in payload["messages"] if m["role"] in ("user", "tool"))
    return re.search(r"^\[(chunk:notes_md:[^\]]+)\]", text, re.MULTILINE).group(1)


def cite_passage(payload):
    eid = first_passage_id(payload)
    return fake_text(f"The H100 cluster costs more per hour [{eid}].")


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


def make_rag(tmp_path, model, overrides=(), corpus=None):
    config = load_config(FIXTURE_CONFIG, ["components.verification=false", *overrides], ["ablation_no_agentic"])
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)
    if corpus is not None:
        rag.ingest(corpus)
    return rag


def test_single_shot_is_one_search_and_one_tool_free_call(tmp_path, corpus):
    model = Model(cite_passage)
    rag = make_rag(tmp_path, model, ["retrieval.top_k=3"], corpus)
    res = rag.answer("Which cluster costs more per hour?", qid="q1")
    assert len(model.agent_calls) == 1  # no planner, no loop turns, no reflection
    payload = model.agent_calls[0]
    assert "tools" not in payload and "tool_choice" not in payload
    system, user = (m["content"] for m in payload["messages"])
    assert "notes_md [document]" in system and "runs_csv [table]: GPU runs with their hourly cost" in system
    assert "no tools" in system and "retrieved passages" in system and "tool results" not in system
    assert user.startswith("Which cluster costs more per hour?\n\nRetrieved passages")
    shown = re.findall(r"^\[((?:chunk|row):[^\]]+)\]", user, re.MULTILINE)
    assert 1 <= len(shown) <= 3 and "read_source" not in user
    # a normal QAResult
    eid = next(iter(res.evidence))
    assert res.answer == f"The H100 cluster costs more per hour [{eid}]." and eid in shown
    assert "H100 cluster costs more" in res.evidence[eid] and res.claims[0].evidence_ids == [eid]
    assert not res.abstained and res.mode == "fast" and res.config_fingerprint == rag.config.fingerprint()
    assert [(s["tool"], s["args"]) for s in res.steps if "tool" in s] == [("search", {"query": "Which cluster costs more per hour?"})]
    assert res.steps[0]["evidence_ids"] == shown
    assert res.usage["completion_tokens"] == 5
    records = [json.loads(line) for line in (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
    mine = {r["component"] for r in records if r["qid"] == "q1"}
    assert {"answer", "agent", "tool:search", "retrieve"} <= mine and not any(c.startswith("planner") for c in mine)


def test_single_shot_top_k_comes_from_retrieval_config(tmp_path, corpus):
    counts = []
    for k in (1, 4):
        model = Model(lambda p: fake_text("x"))
        rag = make_rag(tmp_path / f"k{k}", model, [f"retrieval.top_k={k}"], corpus)
        rag.answer("cluster billing database cost migration")
        counts.append(
            len(re.findall(r"^\[(?:chunk|row):", model.agent_calls[0]["messages"][-1]["content"], re.MULTILINE))
        )
    assert counts[0] == 1 and counts[1] > 1


def test_single_shot_history_precedes_the_question(tmp_path, corpus):
    model = Model(cite_passage)
    rag = make_rag(tmp_path, model, corpus=corpus)
    history = [{"role": "user", "content": "earlier q"}, {"role": "assistant", "content": "earlier a"}]
    rag.answer("Which cluster costs more per hour?", history=history)
    msgs = model.agent_calls[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"] and msgs[1]["content"] == "earlier q"


def test_single_shot_unknown_citation_ids_are_sent_back_once_then_dropped(tmp_path, corpus):
    def first(payload):
        eid = first_passage_id(payload)
        return fake_text(
            f"The H100 costs more [{eid}] [chunk:invented:c9]. Rates are listed [sql:0123456789ab, {eid}]."
        )

    model = Model(first, first)  # the retry repeats the same mistake
    rag = make_rag(tmp_path, model, corpus=corpus)
    res = rag.answer("Which cluster costs more per hour?")
    assert len(model.agent_calls) == 2
    retry = model.agent_calls[1]["messages"]
    assert "chunk:invented:c9" in retry[-1]["content"] and "sql:0123456789ab" in retry[-1]["content"]
    assert "invented" not in res.answer and "sql:0123456789ab" not in res.answer
    assert list(res.evidence) == [next(iter(res.evidence))] and res.answer.count("[chunk:notes_md:") == 2
    assert [s.get("event") for s in res.steps if "event" in s] == ["single_shot", "guard", "dropped_citations"]


def test_single_shot_unknown_ids_fixed_by_the_retry(tmp_path, corpus):
    def bad(payload):
        return fake_text("It costs more [chunk:invented:c9].")

    model = Model(bad, cite_passage)
    rag = make_rag(tmp_path, model, corpus=corpus)
    res = rag.answer("Which cluster costs more per hour?")
    assert len(model.agent_calls) == 2 and "H100 cluster" in res.answer
    assert [s.get("reason") for s in res.steps if s.get("reason")] == ["unknown_ids"]


def test_single_shot_with_no_matching_passages_says_so(tmp_path):
    model = Model(lambda p: fake_text("Cannot determine: not in the data. Nothing was found."))
    rag = make_rag(tmp_path, model)
    from omnirag.store import Store

    Store.create(tmp_path / "index")
    from omnirag.retrieve import HybridIndex

    rag.store  # noqa: B018 - opens the empty store
    rag._index = HybridIndex.build(rag.store, rag.llm, rag.config, rag.tracer)
    res = rag.answer("anything?")
    assert "(no passages matched the question)" in model.agent_calls[0]["messages"][-1]["content"]
    assert "read_source_card" not in model.agent_calls[0]["messages"][-1]["content"]
    assert res.abstained and res.steps[0]["evidence_ids"] == []


def test_drop_citations():
    assert drop_citations("A [x:1]. B [row:t:1, chunk:a:1].", ["x:1", "row:t:1"]) == "A. B [chunk:a:1]."
    assert drop_citations("A [row:t:1]", ["row:t:1"]) == "A"


def test_single_shot_still_verifies_but_skips_planner_research_reflection(tmp_path, corpus, monkeypatch):
    calls = []

    def fake_verify(question, text, claims, new_context, *, context=""):
        calls.append((question, text))
        from omnirag.verify import Verification

        return Verification(answer=text + " [checked]", claims=claims, steps=[{"event": "verification"}])

    monkeypatch.setattr("omnirag.pipeline.verify", fake_verify)
    model = Model(cite_passage)
    config = load_config(
        FIXTURE_CONFIG,
        [
            "components.verification=true",
            "components.reflection=true",
            "components.planner=true",
            "components.subagents=true",
        ],
        ["ablation_no_agentic"],
    )
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)
    rag.ingest(corpus)
    res = rag.answer("Which cluster costs more per hour?", mode="thorough")
    assert len(model.agent_calls) == 1  # planner router/plan, tool loop, reflection and self-check all skipped
    assert calls and calls[0][1].startswith("The H100") and res.answer.endswith("[checked]")
    assert res.plan is None and {"event": "verification"} in res.steps


def test_agentic_default_is_unchanged_by_the_single_shot_branch(tmp_path, corpus):
    from omnirag.llm import fake_tool_calls

    model = Model(fake_tool_calls([("search", {"query": "H100"})]), cite_passage)
    config = load_config(FIXTURE_CONFIG, ["components.verification=false", "components.reflection=false"])
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)
    rag.ingest(corpus)
    res = rag.answer("Which cluster costs more per hour?")
    assert len(model.agent_calls) == 2 and "tools" in model.agent_calls[0]
    assert [s["tool"] for s in res.steps] == ["search"]


# --- two_paths end to end ------------------------------------------------------------------------------------------
def tool_names(payload):
    return {t["function"]["name"] for t in payload.get("tools", [])}


def test_two_paths_off_ingests_row_text_and_the_agent_loses_run_sql(tmp_path, corpus):
    from omnirag.llm import fake_tool_calls

    config = load_config(
        FIXTURE_CONFIG, ["components.verification=false", "components.reflection=false"], ["ablation_no_two_paths"]
    )
    model = Model(
        fake_tool_calls([("run_sql", {"query": "SELECT 1"}), ("search", {"query": "H100 cost"})]), cite_passage
    )
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)
    rag.ingest(corpus)
    assert rag.store.list_tables() == []  # ingestion: records are row text chunks only
    assert any("gpu=H100; cost=10.5" in c.text for c in rag.store.iter_chunks())
    res = rag.answer("Which cluster costs more per hour?")
    first = model.agent_calls[0]
    assert tool_names(first) == {"search", "read_source", "read_source_card", "calculate", "research"}
    assert first["messages"][0]["content"].endswith(NO_TABLES_NOTE)
    tool_steps = {s["tool"]: s for s in res.steps if "tool" in s}
    assert "unknown tool 'run_sql'" in tool_steps["run_sql"]["error"]  # even a model that tries it is told no
    assert "search" in tool_steps


def test_two_paths_on_keeps_run_sql_and_the_prompt_without_the_note(tmp_path, corpus):
    from omnirag.llm import fake_tool_calls

    config = load_config(FIXTURE_CONFIG, ["components.verification=false", "components.reflection=false"])
    model = Model(fake_tool_calls([("search", {"query": "H100"})]), cite_passage)
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)
    rag.ingest(corpus)
    rag.answer("Which cluster costs more per hour?")
    assert "run_sql" in tool_names(model.agent_calls[0])
    assert NO_TABLES_NOTE not in model.agent_calls[0]["messages"][0]["content"]
    assert rag.store.list_tables()


def test_two_paths_off_research_subagent_and_verifier_tools_drop_run_sql(tmp_path, corpus):
    from omnirag.agent import ToolContext, build_tools
    from omnirag.agent.prompts import researcher_prompt
    from omnirag.agent.research import RESEARCH_TOOLS
    from omnirag.verify.numeric import VERIFIER_TOOLS

    model = Model()
    config = load_config(FIXTURE_CONFIG, profiles=["ablation_no_two_paths"])
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)
    rag.ingest(corpus)
    ctx: ToolContext = rag.new_context()
    for tools in (RESEARCH_TOOLS, VERIFIER_TOOLS):
        assert "run_sql" not in {t.name for t in build_tools(ctx, set(tools))} and "run_sql" not in ctx.allowed
    assert researcher_prompt(config, "").endswith(NO_TABLES_NOTE)


# --- fix round 1 ---------------------------------------------------------------------------------------------------


def two_paths_cfg(*profiles):
    return load_config(FIXTURE_CONFIG, ["components.verification=false", "components.reflection=false"], profiles)


def ingest_with(tmp_path, corpus, *profiles):
    rag = OmniRAG(two_paths_cfg(*profiles), tmp_path / "index", run_dir=tmp_path / "run", transport=Model().transport)
    rag.ingest(corpus)
    return rag


@pytest.mark.parametrize(
    "built,asked,setting",
    [([], "ablation_no_two_paths", "two_paths"), (["ablation_no_two_paths"], None, "two_paths"),
     ([], "ablation_no_parsergen", "parsergen"), (["ablation_no_parsergen"], None, "parsergen")],
)  # fmt: skip
def test_index_records_ingest_components_and_rejects_a_mismatch(tmp_path, corpus, built, asked, setting):
    rag = ingest_with(tmp_path, corpus, *built)
    stored = json.loads(rag.store.get_meta("ingest_components"))
    assert stored == {"two_paths": setting != "two_paths" or not built, "parsergen": setting != "parsergen" or not built}
    profiles = [asked] if asked else []
    other = OmniRAG(two_paths_cfg(*profiles), tmp_path / "index", run_dir=tmp_path / "r2", transport=Model().transport)
    with pytest.raises(IndexMismatchError, match=rf"components\.{setting}=.*separate index directory"):
        other.answer("q")  # ask / serve load the store
    with pytest.raises(IndexMismatchError, match=setting):
        other.ingest(corpus)  # incremental re-ingest
    with pytest.raises(IndexMismatchError):  # the failed ingest did not bind a store: later use still fails
        other.store  # noqa: B018
    same = OmniRAG(two_paths_cfg(*built), tmp_path / "index", run_dir=tmp_path / "r3", transport=Model().transport)
    same.ingest(corpus)  # the matching configuration still works, unchanged
    assert same.store.list_sources()


def test_legacy_index_without_the_record_counts_as_defaults(tmp_path, corpus, caplog):
    rag = ingest_with(tmp_path, corpus)
    with rag.store._write_lock:
        rag.store._omni().execute("DELETE FROM meta WHERE key='ingest_components'")
        rag.store._omni().commit()
    with caplog.at_level("WARNING"):
        ok = OmniRAG(two_paths_cfg(), tmp_path / "index", run_dir=tmp_path / "r2", transport=Model().transport)
        assert ok.store.list_sources()
    assert "no ingest-time component record" in caplog.text
    off = OmniRAG(two_paths_cfg("ablation_no_two_paths"), tmp_path / "index", run_dir=tmp_path / "r3",
                  transport=Model().transport)  # fmt: skip
    with pytest.raises(IndexMismatchError, match="components.two_paths=true"):
        off.store  # noqa: B018
    ok.ingest(corpus)  # matching re-ingest records the defaults
    assert json.loads(ok.store.get_meta("ingest_components")) == {"two_paths": True, "parsergen": True}


def test_single_shot_uses_retrieval_top_k_uncapped_and_records_it(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    for i in range(14):
        (root / f"d{i}.md").write_text(f"# T{i}\n\nGPU cluster report number {i} about cost per hour.\n")
    model = Model(lambda p: fake_text("x"))
    rag = make_rag(tmp_path, model, ["retrieval.top_k=13", "agent.search_max_k=3"], root)
    res = rag.answer("GPU cluster report cost per hour", qid="q1")
    user = model.agent_calls[0]["messages"][-1]["content"]
    assert len(re.findall(r"^\[chunk:", user, re.MULTILINE)) == 13  # above search_max_k=3 and the tool's 10
    (event,) = [s for s in res.steps if s.get("event") == "single_shot"]
    assert event["retrieval"] == {"k": 13, "hits": 13}
    records = [json.loads(line) for line in (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
    (tool,) = [r for r in records if r["qid"] == "q1" and r["component"] == "tool:search"]
    assert tool["input"]["k"] == 13 and tool["output"]["k"] == 13 and tool["output"]["hits"] == 13


def test_two_paths_off_planner_and_numeric_verifier_prompts_carry_the_note(tmp_path, corpus):
    from omnirag.verify.claims import extract_mentions
    from omnirag.verify.numeric import recompute

    systems: list[str] = []

    def record(endpoint, payload):
        if "input" in payload:
            return fake_text("{}")
        systems.append(payload["messages"][0]["content"])
        return fake_text("{}")

    def run(profiles):
        transport = FakeTransport(lambda e, p: fake_text(json.dumps(CARD)) if not systems_enabled[0] else record(e, p))
        cfg = load_config(FIXTURE_CONFIG, profiles=profiles)
        rag = OmniRAG(cfg, tmp_path / f"i{len(profiles)}", run_dir=tmp_path / f"r{len(profiles)}", transport=transport)
        rag.ingest(corpus)
        systems_enabled[0] = True
        systems.clear()
        make_plan("q", rag.new_context(), "- s [document]: d")
        recompute("q", "It cost <N1>.", "", extract_mentions("It cost 10 USD."), rag.new_context(), label="t")
        systems_enabled[0] = False
        return list(systems)

    systems_enabled = [False]
    off = run(["ablation_no_two_paths"])
    assert len(off) >= 2 and all(x.endswith(NO_TABLES_NOTE) for x in off)
    on = run([])
    assert len(on) >= 2 and all(NO_TABLES_NOTE not in x for x in on)
