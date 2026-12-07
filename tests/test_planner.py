import copy
import json
import re
import threading
import time

import pytest

from omnirag.agent.planner import validate_plan
from omnirag.config import ConfigError, load_config
from omnirag.llm import BudgetExceeded, FakeTransport, fake_text, fake_tool_calls
from omnirag.pipeline import OmniRAG
from tests.conftest import FIXTURE_CONFIG

CARD = {"short": "GPU runs with their hourly cost", "caveats": [], "example_queries": []}
SUFFICIENT = {"sufficient": True, "missing": [], "conflict": False, "time_scope_ok": True, "reason_code": "none"}
OFF = ["components.verification=false", "components.reflection=false", "components.planner=true"]


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


def node(nid, goal="look it up", needs=("a fact",), deps=(), hint="search"):
    return {"id": nid, "goal": goal, "needs_evidence": list(needs), "tool_hint": hint, "depends_on": list(deps)}


def chunk_id(payload):
    """The first chunk id shown in the last tool result (or, with none, in the planner findings message)."""
    msgs = [m for m in payload["messages"] if m["role"] == "tool"] or payload["messages"][-1:]
    return re.search(r"\[(chunk:[^\]]+)\]", msgs[-1]["content"]).group(1)


def cite(prefix):
    def respond(payload):
        return fake_text(f"{prefix} [{chunk_id(payload)}]")

    return respond


SEARCH = lambda: fake_tool_calls([("search", {"query": "H100 cluster cost per hour"})])


class Model:
    """Fake endpoints: structured calls by schema name; agent calls by agent (`main` or `node:<id>`) from queues."""

    def __init__(self, route=None, plan=None, queues=None, reflect=SUFFICIENT):
        self.route, self.plan, self.reflect = route, plan, reflect
        self.queues = {k: list(v) for k, v in (queues or {}).items()}
        self.calls: list[tuple[str, dict]] = []
        self.lock = threading.Lock()
        self.live = self.max_live = 0
        self.delay = 0.0
        self.starts: list[str] = []
        self.transport = FakeTransport(self._respond)

    def _respond(self, endpoint, payload):
        fmt = payload.get("response_format")
        name = fmt["json_schema"]["name"] if fmt else None
        with self.lock:
            self.calls.append((name or "agent", copy.deepcopy(payload)))
        if name == "route":
            return self._reply(self.route)
        if name == "plan":
            return self._reply(self.plan)
        if name == "sufficiency":
            with self.lock:
                reply = self.reflect.pop(0) if isinstance(self.reflect, list) else self.reflect
            return self._reply(reply)
        if name is not None:
            return fake_text(json.dumps(CARD))  # source cards
        system, user = payload["messages"][0]["content"], payload["messages"][1]["content"]
        agent = "main"
        if "executing one node of a plan" in system:
            agent = "node:" + re.search(r"Your node (\S+):", user).group(1)
        with self.lock:
            first = not any(m["role"] == "tool" for m in payload["messages"])
            if agent != "main" and first:
                self.starts.append(agent)
                self.live += 1
                self.max_live = max(self.max_live, self.live)
        if self.delay and agent != "main":
            time.sleep(self.delay)
        with self.lock:
            assert self.queues[agent], f'no scripted reply left for {agent}: {payload["messages"][-1]}'
            r = self.queues[agent].pop(0)
            if agent != "main" and not r_is_tool(r):
                self.live -= 1
        return r(payload) if callable(r) else r

    @staticmethod
    def _reply(body):
        if isinstance(body, str):
            return fake_text(body)
        return fake_text(json.dumps(body))

    def agent_payloads(self, which):
        return [p for n, p in self.calls if n == "agent" and (which in p["messages"][0]["content"])]


def r_is_tool(r):
    return not callable(r) and bool(r.get("choices", [{}])[0].get("message", {}).get("tool_calls"))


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


def make(tmp_path, corpus, model, overrides=()):
    config = load_config(FIXTURE_CONFIG, [*OFF, *overrides])
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)
    rag.ingest(corpus)
    return rag


def complex_route():
    return {"complexity": "complex", "reason": "serial dependency"}


def two_node_model(**kw):
    plan = {"nodes": [node("n1", "find the rule", ["the pricing rule"]),
                      node("n2", "apply the rule", ["rows of runs"], ["n1"], "run_sql")]}  # fmt: skip
    queues = {
        "node:n1": [SEARCH(), cite("n1 found the pricing rule")],
        "node:n2": [SEARCH(), cite("n2 applied it")],
        "main": [cite("The H100 costs more")],
    }
    return Model(complex_route(), plan, queues, **kw)


def test_simple_route_goes_to_the_main_loop(tmp_path, corpus):
    model = Model(
        {"complexity": "simple", "reason": "one lookup"}, queues={"main": [SEARCH(), cite("The H100 costs more")]}
    )
    res = make(tmp_path, corpus, model).answer("Which costs more?", qid="q1")
    assert [n for n, _ in model.calls if n in ("route", "plan")] == ["route"]
    assert res.plan == {"route": "simple", "reason": "one lookup", "note": None, "nodes": [], "dropped": []}
    assert res.answer.startswith("The H100 costs more [chunk:") and not res.abstained
    route_payload = next(p for n, p in model.calls if n == "route")
    assert (
        route_payload["chat_template_kwargs"] == {"enable_thinking": False}
        or "chat_template_kwargs" not in route_payload
    )


def test_complex_runs_nodes_then_main_synthesises_with_node_evidence(tmp_path, corpus):
    model = two_node_model()
    rag = make(tmp_path, corpus, model)
    res = rag.answer("Find the rule and apply it", qid="q1")
    assert [s.get("agent") for s in res.steps if s.get("tool")] == ["node:n1", "node:n2"]
    plan = res.plan
    assert plan["route"] == "complex" and [n["status"] for n in plan["nodes"]] == ["done", "done"]
    node_ids = plan["nodes"][0]["evidence_ids"]
    assert node_ids and all(i.startswith("chunk:") for i in node_ids)
    # the main loop made no tool call of its own; its answer cites a node id and is not sent back by the guards
    main_calls = model.agent_payloads("You are OmniRAG, a research assistant")
    assert len(main_calls) == 1
    findings = main_calls[0]["messages"][-1]["content"]
    assert "n1 found the pricing rule" in findings and "n2 applied it" in findings and node_ids[0] in findings
    assert res.answer.startswith("The H100 costs more [chunk:") and list(res.evidence) == [cite_id(res.answer)]
    assert not any(s.get("event") == "guard" for s in res.steps)
    names = {r["name"] for r in map(json.loads, (tmp_path / "run" / "trace.jsonl").read_text().splitlines())}
    assert {"planner:route", "planner:plan", "planner:node:n1", "planner:node:n2"} <= names


def cite_id(text):
    return re.search(r"\[(chunk:[^\]]+)\]", text).group(1)


def test_node_spans_are_parents_of_their_loop_spans(tmp_path, corpus):
    model = two_node_model()
    make(tmp_path, corpus, model).answer("q", qid="q1")
    recs = [json.loads(x) for x in (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
    by_id = {r["span_id"]: r for r in recs}
    for nid in ("n1", "n2"):
        loop = next(r for r in recs if r["name"] == f"loop:node:{nid}")
        assert by_id[loop["parent_id"]]["name"] == f"planner:node:{nid}"


def test_dependency_handoff_and_order(tmp_path, corpus):
    model = two_node_model()
    make(tmp_path, corpus, model).answer("q", qid="q1")
    assert model.starts == ["node:n1", "node:n2"]  # n2 waits for n1 although a slot is free
    n2 = model.agent_payloads("executing one node")
    user = next(p for p in n2 if "Your node n2:" in p["messages"][1]["content"])["messages"][1]["content"]
    assert "Findings of the nodes you depend on" in user and "n1 found the pricing rule [chunk:" in user
    assert "Evidence needed: rows of runs" in user and "Suggested first tool: run_sql" in user
    n1 = next(p for p in n2 if "Your node n1:" in p["messages"][1]["content"])["messages"][1]["content"]
    assert "depend on" not in n1


def test_parallel_cap(tmp_path, corpus):
    nodes = [node(f"n{i}") for i in range(1, 5)]
    queues = {f"node:n{i}": [SEARCH(), cite(f"finding {i}")] for i in range(1, 5)}
    queues["main"] = [cite("done")]
    model = Model(complex_route(), {"nodes": nodes}, queues)
    model.delay = 0.15
    make(tmp_path, corpus, model, ["limits.plan_concurrency=2"]).answer("q", qid="q1")
    assert model.max_live == 2
    model2 = Model(complex_route(), {"nodes": nodes}, {**{k: list(v) for k, v in queues.items()}})
    model2.queues = {k: list(v) for k, v in queues.items()}
    model2.queues["main"] = [cite("done")]
    model2.delay = 0.15
    make(tmp_path / "b", corpus, model2, ["limits.plan_concurrency=1"]).answer("q", qid="q1")
    assert model2.max_live == 1


def test_failed_node_is_reported_not_fatal(tmp_path, corpus):
    def boom(payload):
        raise RuntimeError("tool crashed")

    plan = {"nodes": [node("n1"), node("n2", deps=["n1"])]}
    queues = {"node:n1": [boom], "node:n2": [SEARCH(), cite("n2 went on")], "main": [cite("partial answer")]}
    model = Model(complex_route(), plan, queues)
    res = make(tmp_path, corpus, model).answer("q", qid="q1")
    assert [n["status"] for n in res.plan["nodes"]] == ["failed", "done"]
    assert "RuntimeError" in res.plan["nodes"][0]["error"]
    n2_user = next(
        p for p in model.agent_payloads("executing one node") if "Your node n2:" in p["messages"][1]["content"]
    )
    assert "FAILED" in n2_user["messages"][1]["content"]
    main = model.agent_payloads("You are OmniRAG, a research assistant")[0]["messages"][-1]["content"]
    assert "FAILED" in main and "n2 went on" in main
    assert res.answer.startswith("partial answer")


def test_empty_node_reply_is_a_failure(tmp_path, corpus):
    # empty reply, forced final call (empty), one re-ask (empty) -> no findings
    queues = {"node:n1": [fake_text("   "), fake_text(""), fake_text("")], "main": [fake_text("x")]}
    model = Model(complex_route(), {"nodes": [node("n1")]}, queues)
    res = make(tmp_path, corpus, model).answer("q", qid="q1")
    assert res.plan["nodes"][0]["status"] == "failed" and res.plan["nodes"][0]["error"] == "no findings"


def test_main_loop_may_still_call_tools_after_synthesis(tmp_path, corpus):
    model = two_node_model()
    model.queues["main"] = [SEARCH(), cite("checked")]
    res = make(tmp_path, corpus, model).answer("q", qid="q1")
    assert [s["agent"] for s in res.steps if s.get("tool")] == ["node:n1", "node:n2", "main"]
    assert res.answer.startswith("checked [chunk:")


def test_expected_evidence_reaches_reflection(tmp_path, corpus):
    model = two_node_model()
    res = make(tmp_path, corpus, model, ["components.reflection=true"]).answer("q", qid="q1")
    reflect = next(p for n, p in model.calls if n == "sufficiency")
    user = reflect["messages"][-1]["content"]
    assert "Evidence the plan expects" in user and "- the pricing rule" in user and "- rows of runs" in user
    assert not res.abstained


def test_toggle_off_has_no_router(tmp_path, corpus):
    model = Model(queues={"main": [SEARCH(), cite("The H100 costs more")]})
    res = make(tmp_path, corpus, model, ["components.planner=false"]).answer("q", qid="q1")
    assert not any(n in ("route", "plan") for n, _ in model.calls) and res.plan is None


@pytest.mark.parametrize("reply", ["not json at all", {"complexity": "maybe", "reason": "?"}, {"reason": "x"}])
def test_malformed_router_falls_back_to_simple(tmp_path, corpus, reply):
    model = Model(reply, queues={"main": [SEARCH(), cite("The H100 costs more")]})
    res = make(tmp_path, corpus, model).answer("q", qid="q1")
    assert res.plan["route"] == "simple" and res.plan["note"] and res.plan["nodes"] == []
    assert res.answer.startswith("The H100 costs more") and not any(n == "plan" for n, _ in model.calls)


@pytest.mark.parametrize("plan", ["{{broken", {"nodes": []}, {"nodes": [{"id": "a"}]}, {"oops": 1}])
def test_malformed_or_empty_plan_falls_back_to_simple(tmp_path, corpus, plan):
    model = Model(complex_route(), plan, {"main": [SEARCH(), cite("The H100 costs more")]})
    res = make(tmp_path, corpus, model).answer("q", qid="q1")
    assert res.plan["route"] == "simple" and res.plan["reason"] == "serial dependency" and res.plan["note"]
    assert res.answer.startswith("The H100 costs more")
    assert not any("executing one node" in p["messages"][0]["content"] for n, p in model.calls if n == "agent")


def test_validate_plan_drops_bad_edges_and_caps_nodes():
    data = {"nodes": [node("a", deps=["b", "zzz", "a"]), node("b", deps=["a"]), node("c", deps=["b"]),
                      node("c", "dup"), {"id": "e", "goal": ""}, node("d"), node("e2"), node("f")]}  # fmt: skip
    nodes, dropped = validate_plan(data, 5)
    assert [n.id for n in nodes] == ["a", "b", "c", "d", "e2"]
    assert {n.id: n.depends_on for n in nodes} == {"a": ["b"], "b": [], "c": ["b"], "d": [], "e2": []} or {
        n.id: n.depends_on for n in nodes
    } == {"a": [], "b": ["a"], "c": ["b"], "d": [], "e2": []}
    text = " ".join(dropped)
    assert "unknown node" in text and "itself" in text and "cycle" in text and "duplicate" in text
    assert "without a goal" in text and "beyond the limit" in text


def test_cyclic_plan_still_runs(tmp_path, corpus):
    plan = {"nodes": [node("n1", deps=["n2"]), node("n2", deps=["n1"])]}
    queues = {"node:n1": [SEARCH(), cite("one")], "node:n2": [SEARCH(), cite("two")], "main": [cite("done")]}
    res = make(tmp_path, corpus, Model(complex_route(), plan, queues)).answer("q", qid="q1")
    assert [n["status"] for n in res.plan["nodes"]] == ["done", "done"]
    assert any("cycle" in d for d in res.plan["dropped"])


def test_missing_role_is_a_config_error(tmp_path, corpus):
    model = Model()
    rag = make(tmp_path, corpus, model)
    del rag.config.roles[rag.config.mode]["planner"]
    with pytest.raises(ConfigError, match="planner"):
        rag.answer("q")


def test_planner_settings_are_typed():
    cfg = load_config(FIXTURE_CONFIG, ["planner.max_nodes=3"])
    assert cfg.planner.max_nodes == 3 and cfg.planner.thinking is False and cfg.planner.node_words == 300
    with pytest.raises(ConfigError):
        load_config(FIXTURE_CONFIG, ["planner.bogus=1"])
    assert load_config("configs/default.yaml").planner.max_nodes == 5


# --- fix round 1 ------------------------------------------------------------------------------------------------------
HISTORY = [
    {"role": "user", "content": "What does the H100 cluster cost per hour?"},
    {"role": "assistant", "content": "The H100 cluster costs 10.5 USD per hour."},
]


def test_history_reaches_planner_and_nodes(tmp_path, corpus):
    model = two_node_model()
    res = make(tmp_path, corpus, model).answer("and for the A100?", history=HISTORY, qid="q1")
    plan_payload = next(p for n, p in model.calls if n == "plan")
    assert "Earlier conversation" in plan_payload["messages"][1]["content"]
    assert "The H100 cluster costs 10.5 USD per hour." in plan_payload["messages"][1]["content"]
    for p in model.agent_payloads("executing one node"):
        user = p["messages"][1]["content"]
        assert "Earlier conversation" in user and "H100 cluster" in user
    assert res.plan["route"] == "complex"
    # no history: no empty context block
    model2 = two_node_model()
    make(tmp_path / "b", corpus, model2).answer("q", qid="q2")
    assert "Earlier conversation" not in next(p for n, p in model2.calls if n == "plan")["messages"][1]["content"]


def test_unknown_and_cut_ids_are_removed_from_findings(tmp_path, corpus):
    def messy(payload):
        return fake_text(f"real [{chunk_id(payload)}], fake [chunk:bogus:c9], group [sql:0123456789ab], cut [chunk:notes_md:c")

    queues = {"node:n1": [SEARCH(), messy, messy], "main": [fake_text("done")]}
    model = Model(complex_route(), {"nodes": [node("n1")]}, queues)
    res = make(tmp_path, corpus, model).answer("q", qid="q1")
    findings = res.plan["nodes"][0]["findings"]
    assert "chunk:bogus" not in findings and "0123456789ab" not in findings and "[unverified id removed]" in findings
    assert findings.count("unverified id removed") == 3 and "real [chunk:" in findings
    main = model.agent_payloads("You are OmniRAG, a research assistant")[0]["messages"][-1]["content"]
    assert "chunk:bogus" not in main and "unverified id removed" in main


def test_budget_exceeded_stops_the_plan(tmp_path, corpus):
    def broke(payload):
        raise BudgetExceeded("budget gone")

    nodes = [node("n1"), node("n2"), node("n3")]
    queues = {"node:n1": [broke], "node:n2": [SEARCH(), cite("two")], "node:n3": [SEARCH(), cite("three")], "main": []}
    model = Model(complex_route(), {"nodes": nodes}, queues)
    rag = make(tmp_path, corpus, model, ["limits.plan_concurrency=1"])
    with pytest.raises(BudgetExceeded):
        rag.answer("q", qid="q1")
    assert model.starts == ["node:n1"]  # the remaining nodes were not launched


def test_node_setup_failure_is_isolated(tmp_path, corpus, monkeypatch):
    from omnirag.agent.tools import ToolContext

    def no_child(self, allowed):
        raise RuntimeError("child context broke")

    monkeypatch.setattr(ToolContext, "child", no_child)
    model = Model(complex_route(), {"nodes": [node("n1"), node("n2")]}, {"main": [fake_text("answer from nothing")]})
    res = make(tmp_path, corpus, model).answer("q", qid="q1")
    assert [n["status"] for n in res.plan["nodes"]] == ["failed", "failed"]
    assert all("child context broke" in n["error"] for n in res.plan["nodes"])
    assert res.answer == "answer from nothing"


# --- planner + reflection + verification end to end ------------------------------------------------------------------
def test_end_to_end_with_reflection_and_verification(tmp_path, corpus_e2e):
    from tests.test_verify import DRAFT_SQL, QUESTION, recompute_script
    from tests.test_verify import Router as VRouter
    from tests.test_verify import verdict as text_verdict

    sql_re = re.compile(r"sql:[0-9a-f]{12}")
    chunk_re = re.compile(r"chunk:[A-Za-z0-9_:]+")
    vr = VRouter()

    def tools_text(payload):
        return "\n".join(m["content"] or "" for m in payload["messages"] if m["role"] == "tool")

    def n2_final(payload):
        return fake_text(f"Total GPU cost 8495.01 USD [{sql_re.search(tools_text(payload)).group(0)}]")

    def n1_final(payload):
        return fake_text(f"The speech project moved to H200 in July 2024 [{chunk_re.search(tools_text(payload)).group(0)}]")

    def draft(payload):  # from the synthesis message alone (the main loop has called no tool yet)
        sid = sql_re.search(payload["messages"][-1]["content"]).group(0)
        return fake_text(f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{sid}].")

    def final(payload):
        sid = sql_re.search(json.dumps(payload["messages"][1:])).group(0)
        cid = chunk_re.search(tools_text(payload)).group(0)
        return fake_text(f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{sid}], after it moved to H200 [{cid}].")

    plan = {"nodes": [node("n1", "when did it move", ["the H200 move date"], hint="search"),
                      node("n2", "sum the cost", ["cost rows of runs"], ["n1"], "run_sql")]}  # fmt: skip
    queues = {
        "node:n1": [fake_tool_calls([("search", {"query": "speech project H200"})]), n1_final],
        "node:n2": [fake_tool_calls([("run_sql", {"query": DRAFT_SQL})]), n2_final],
        "main": [draft, fake_tool_calls([("search", {"query": "speech project H200 GPUs"})]), final],
    }
    insufficient = {"sufficient": False, "missing": ["when the speech project moved to H200"], "conflict": False,
                    "time_scope_ok": True, "reason_code": "not_in_data"}  # fmt: skip

    class E2E(Model):
        def _respond(self, endpoint, payload):
            stage = VRouter.stage(payload)
            if stage in ("numeric", "text", "revise"):
                with self.lock:
                    self.calls.append((stage, copy.deepcopy(payload)))
                    r = vr.queues[stage].pop(0)
                return r(payload) if callable(r) else r
            return super()._respond(endpoint, payload)

    good = (8495.01, "USD", "2024-06 to 2024-07", "speech project")
    vr.queues["numeric"] += recompute_script(good)
    vr.queues["text"] += [text_verdict("supported")] * 2
    model = E2E(complex_route(), plan, queues, reflect=[insufficient, SUFFICIENT])
    config = load_config(FIXTURE_CONFIG, ["components.planner=true", "components.reflection=true",
                                          "components.verification=true"])  # fmt: skip
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)
    rag.ingest(corpus_e2e)
    res = rag.answer(QUESTION, qid="q1")

    assert res.plan["route"] == "complex" and [n["status"] for n in res.plan["nodes"]] == ["done", "done"]
    node_sql = next(i for i in res.plan["nodes"][1]["evidence_ids"] if i.startswith("sql:"))
    reflects = [p for n, p in model.calls if n == "sufficiency"]
    assert len(reflects) == 2 and "- the H200 move date" in reflects[0]["messages"][-1]["content"]
    events = [(s["event"], s.get("round"), s.get("sufficient")) for s in res.steps if s.get("event") in ("reflect", "reflection")]
    assert events[:2] == [("reflect", 0, False), ("reflect", 1, True)]
    assert not res.abstained and node_sql in res.answer and node_sql in res.evidence
    assert res.claims and all(c.status == "verified" for c in res.claims)
    # the claim's node-produced sql id was resolved by the verifier's fresh context, which never saw the agent messages
    numeric = [p for n, p in model.calls if n == "numeric"]
    assert numeric and all("synthesis" not in json.dumps(p) and "sub-tasks" not in json.dumps(p) for p in numeric)
    assert any(s.get("event") == "verification" and s["verified"] == len(res.claims) for s in res.steps)
    names = {json.loads(x)["name"] for x in (tmp_path / "run" / "trace.jsonl").read_text().splitlines()}
    assert {"planner:route", "planner:plan", "planner:node:n1", "reflect:0", "reflect:1"} <= names


@pytest.fixture
def corpus_e2e(tmp_path):
    root = tmp_path / "corpus_e2e"
    root.mkdir()
    (root / "runs.csv").write_text("project,month,cost\nspeech,2024-06,4000.0\nspeech,2024-07,4495.01\nvision,2024-06,1000.0\n")
    (root / "notes.md").write_text("# Plan\n\nThe speech project moved to H200 GPUs in July 2024.\n")
    return root
