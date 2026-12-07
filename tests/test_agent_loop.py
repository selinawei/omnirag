import json
import re
import threading

import pytest

from omnirag.agent import ToolContext, build_tools, register_tool, run_loop, self_check
from omnirag.agent import tools as tools_mod
from omnirag.agent.loop import COMPACTED_NOTE
from omnirag.agent.prompts import (
    BUDGET_MSG,
    CONTEXT_MSG,
    NO_PROGRESS_MSG,
    UNGROUNDED_MSG,
    researcher_prompt,
    system_prompt,
)
from omnirag.agent.research import cap_words
from omnirag.answer import Claim, QAResult, cited_ids, parse_abstention, split_claims
from omnirag.config import ConfigError, load_config
from omnirag.llm import ContextTooLong, FakeTransport, LLMClient, fake_error, fake_text, fake_tool_calls
from omnirag.retrieve import HybridIndex
from omnirag.store import ChunkSpec, ColumnSpec, Store
from omnirag.tools import ToolResult, ToolSpec
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG

BASE = {"run_sql", "search", "read_source", "read_source_card", "calculate"}


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


class Script:
    """Scripted fake model: each entry is a response dict or a callable(payload) -> response dict."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.transport = FakeTransport(self._next)

    def _next(self, endpoint, payload):
        if not self.responses:
            raise AssertionError("script exhausted")
        r = self.responses.pop(0)
        return r(payload) if callable(r) else r

    @property
    def calls(self):
        return [c for c in self.transport.calls]


def make_ctx(tmp_path, script, overrides=()):
    config = load_config(FIXTURE_CONFIG, list(overrides))
    tracer = Tracer.null()
    llm = LLMClient(config, tracer, transport=script.transport)
    store = Store.create(tmp_path / "index")
    f = tmp_path / "report.md"
    f.write_text("x")
    sid = store.add_source("report.md", f, "markdown", "p")
    store.add_chunks(sid, [
        ChunkSpec("The H100 cluster costs more per hour than the A100 cluster", 1, "Pricing"),
        ChunkSpec("Migration of the billing database finishes in March", 2, "Migration"),
    ])  # fmt: skip
    g = tmp_path / "runs.csv"
    g.write_text("y")
    tid = store.add_source("runs.csv", g, "csv", "p")
    store.add_table(tid, None, "csv", [ColumnSpec("gpu", "TEXT"), ColumnSpec("cost", "REAL")],
                    [("H100", 10.5), ("A100", 7.0)])  # fmt: skip
    store.set_card(tid, "GPU runs with hourly cost", "CARD BODY", {"kind": "table"})
    index = HybridIndex.build(store, llm, config, tracer)
    return ToolContext(store, index, config, llm, tracer)


def last_tool_id(payload, prefix="calc"):
    tool_msgs = [m for m in payload["messages"] if m["role"] == "tool"]
    return re.search(rf"({prefix}:[0-9a-z_:]+)", tool_msgs[-1]["content"]).group(1)


def user_messages(payload):
    return [m["content"] for m in payload["messages"] if m["role"] == "user"]


@pytest.fixture
def wait_tool():
    barrier = threading.Barrier(2, timeout=5)

    def factory(ctx):
        def fn(tag):
            barrier.wait()  # both calls of the turn must be running at once, or this times out
            return ToolResult(content=f"ok {tag}", evidence_ids=[f"calc:{tag * 12}"])

        params = {"type": "object", "properties": {"tag": {"type": "string"}}, "required": ["tag"]}
        return ToolSpec("wait", "test tool", params, fn)

    register_tool("wait", factory)
    yield
    tools_mod.TOOL_FACTORIES.pop("wait", None)


# --- loop --------------------------------------------------------------------------------------------------------
def test_parallel_tool_calls(tmp_path, wait_tool):
    s = Script(fake_tool_calls([("wait", {"tag": "a"}), ("wait", {"tag": "b"})]), fake_text("Done."))
    ctx = make_ctx(tmp_path, s)
    msgs = [{"role": "user", "content": "q"}]
    r = run_loop(msgs, build_tools(ctx, {"wait"}), ctx, 4)
    assert r.text == "Done." and r.turns == 1 and r.tool_calls == 2
    tool_msgs = [m for m in s.calls[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_0", "call_1"]
    assert tool_msgs[0]["content"].startswith("ok a") and tool_msgs[1]["content"].startswith("ok b")
    assert r.evidence_ids == ["calc:aaaaaaaaaaaa", "calc:bbbbbbbbbbbb"]
    spans = ctx.tracer.records()
    loop_span = next(x for x in spans if x["name"] == "loop:main")
    assert {x["parent_id"] for x in spans if x["kind"] == "tool"} == {loop_span["span_id"]}
    assert [st["tool"] for st in r.steps] == ["wait", "wait"]


def test_forced_final_call_at_budget(tmp_path):
    s = Script(
        fake_tool_calls([("calculate", {"expressions": {"a": "1+1"}})]),
        fake_tool_calls([("calculate", {"expressions": {"b": "2+2"}})]),
        fake_text("The sums are 2 and 4."),
    )
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 2)
    assert r.forced == "budget" and r.turns == 2 and r.text == "The sums are 2 and 4."
    assert "tools" in s.calls[0] and "tools" in s.calls[1] and "tools" not in s.calls[2]
    assert user_messages(s.calls[2])[-1] == BUDGET_MSG
    tool_msgs = [m["content"] for m in s.calls[2]["messages"] if m["role"] == "tool"]
    assert tool_msgs[0].endswith("steps left: 1") and tool_msgs[1].endswith("steps left: 0")
    assert any(st.get("event") == "forced_final" and st["reason"] == "budget" for st in r.steps)


def test_show_budget_off(tmp_path):
    s = Script(fake_tool_calls([("calculate", {"expressions": {"a": "1+1"}})]), fake_text("2."))
    ctx = make_ctx(tmp_path, s, ["limits.show_budget=0"])
    run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 3)
    assert "steps left" not in next(m for m in s.calls[1]["messages"] if m["role"] == "tool")["content"]


def test_no_progress_forces_final_call(tmp_path):
    same = fake_tool_calls([("calculate", {"expressions": {"a": "1+1"}})])
    s = Script(same, same, same, fake_text("It is 2."))
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 10)
    assert r.forced == "no_progress" and r.turns == 3 and len(s.calls) == 4
    assert "tools" not in s.calls[3] and user_messages(s.calls[3])[-1] == NO_PROGRESS_MSG


def test_malformed_arguments_become_error_result(tmp_path):
    s = Script(fake_tool_calls([("calculate", '{"expressions": {"a": "1+1"')]), fake_text("Unknown."))
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 3)
    tool_msg = next(m for m in s.calls[1]["messages"] if m["role"] == "tool")["content"]
    assert tool_msg.startswith("error: could not parse the arguments of calculate") and "expects" in tool_msg
    assert r.steps[0]["error"] and r.text == "Unknown."
    assert [x for x in ctx.tracer.records() if x["kind"] == "tool"]  # still a tool span


def test_guard_reasks_ungrounded_answer(tmp_path):
    s = Script(
        fake_text("Revenue was 5 [sql:0123456789ab]."),
        fake_tool_calls([("calculate", {"expressions": {"x": "2+3"}})]),
        lambda p: fake_text(f"Revenue was 5 [{last_tool_id(p)}]."),
    )
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 5)
    assert user_messages(s.calls[1])[-1] == UNGROUNDED_MSG and "tools" in s.calls[1]
    assert r.text.startswith("Revenue was 5 [calc:") and len(s.calls) == 3
    assert {"agent": "main", "turn": 0, "event": "guard", "reason": "ungrounded"} in r.steps


def test_guard_reasks_unknown_ids_once(tmp_path):
    s = Script(
        fake_tool_calls([("calculate", {"expressions": {"a": "2*3"}})]),
        lambda p: fake_text(f"It is 6 [{last_tool_id(p)}] and 7 [chunk:nope_md:c9] [sql:zz]."),
        lambda p: fake_text(f"It is 6 [{last_tool_id(p)}] and 7 [chunk:nope_md:c9]."),
    )
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 5)
    msg = user_messages(s.calls[2])[-1]
    calc_id = ctx.evidence[0]
    assert "[chunk:nope_md:c9], [sql:zz]" in msg and calc_id not in msg
    assert len(s.calls) == 3 and "[chunk:nope_md:c9]" in r.text  # listed back once, then accepted
    assert sum(1 for st in r.steps if st.get("reason") == "unknown_ids") == 1


def test_guards_fire_once_each(tmp_path):
    cite = fake_text("Revenue was 5 [sql:0123456789ab].")
    s = Script(cite, cite, cite)
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 5)
    assert len(s.calls) == 3 and r.text == "Revenue was 5 [sql:0123456789ab]."
    assert [st["reason"] for st in r.steps] == ["ungrounded", "unknown_ids"]


def test_empty_reply_gets_one_final_call(tmp_path):
    s = Script(fake_text(""), fake_text("Final."))
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 5)
    assert r.forced == "empty" and r.text == "Final." and "tools" not in s.calls[1]


def test_thinking_flag_and_reasoning_stripped(tmp_path):
    s = Script(fake_text("<think>hmm</think>\nAnswer."), fake_text("Answer."))
    ctx = make_ctx(tmp_path, s)
    assert run_loop([{"role": "user", "content": "q"}], [], ctx, 3).text == "Answer."
    assert "chat_template_kwargs" not in s.calls[0] and s.calls[0]["temperature"] == 0
    ctx2 = make_ctx(tmp_path / "b", s, ["agent.thinking=false"])
    run_loop([{"role": "user", "content": "q"}], [], ctx2, 3)
    assert s.calls[1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_self_check_ok_and_rewrite(tmp_path):
    s = Script(fake_text("OK"), fake_text("Corrected answer [calc:0123456789ab]."))
    ctx = make_ctx(tmp_path, s)
    ctx.log_evidence(["calc:0123456789ab"])
    msgs = [{"role": "user", "content": "q"}]
    assert self_check(msgs, "Draft.", ctx)[:2] == ("Draft.", False)
    text, revised, usage, note = self_check(msgs, "Draft.", ctx)
    assert revised and text == "Corrected answer [calc:0123456789ab]." and usage["prompt_tokens"] == 10 and not note
    sent = s.calls[1]["messages"]
    assert sent[-2] == {"role": "assistant", "content": "Draft."} and "reply with exactly: OK" in sent[-1]["content"]
    assert "tools" not in s.calls[1]
    spans = [x for x in ctx.tracer.records() if x["component"] == "self_check" and x["kind"] == "step"]
    assert spans[-1]["output"]["revised"] is True


def test_self_check_keeps_grounded_draft(tmp_path):
    draft = "It is 6 [calc:0123456789ab]."
    s = Script(
        fake_text("OK - everything is supported."),
        fake_text("**OK.**"),
        fake_text("It is 7 [calc:0123456789ab] [chunk:nope_md:c4]."),  # cites an id never produced
        fake_text("It is 6."),  # drops every citation of a cited draft
        fake_text("Okay, here is the corrected answer: It is 6 [calc:0123456789ab] exactly."),
        fake_error(400, "This model's maximum context length is 32768 tokens"),
    )
    ctx = make_ctx(tmp_path, s)
    ctx.log_evidence(["calc:0123456789ab"])
    msgs = [{"role": "user", "content": "q"}]
    r = self_check(msgs, draft, ctx)
    assert r[:2] == (draft, False) and r.note is None
    assert self_check(msgs, draft, ctx)[:2] == (draft, False)
    r = self_check(msgs, draft, ctx)
    assert r[:2] == (draft, False) and "chunk:nope_md:c4" in r.note
    r = self_check(msgs, draft, ctx)
    assert r[:2] == (draft, False) and "drops every citation" in r.note
    r = self_check(msgs, draft, ctx)  # "Okay" is not "OK": a grounded rewrite is accepted
    assert r.revised and r.text.startswith("Okay, here is")
    r = self_check(msgs, draft, ctx)
    assert r[:2] == (draft, False) and "ContextTooLong" in r.note
    abstain = "Cannot determine: not in the data."
    s.responses.append(fake_text("The H100 costs more."))
    assert self_check(msgs, abstain, ctx).revised  # an uncited draft may be rewritten without citations


# --- progress, context overflow -------------------------------------------------------------------------------------
def test_card_then_sql_error_then_fix_is_progress(tmp_path):
    s = Script(
        fake_tool_calls([("read_source_card", {"source": "runs_csv"})]),
        fake_tool_calls([("run_sql", {"query": "SELECT gpu, price FROM runs"})]),
        fake_tool_calls([("run_sql", {"query": "SELECT gpu, cost FROM runs ORDER BY cost DESC"})]),
        lambda p: fake_text(f"The H100 costs most [{last_tool_id(p, 'sql')}]."),
    )
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 10)
    assert r.forced is None and r.turns == 3 and r.text.startswith("The H100 costs most [sql:")
    sql_error = [m["content"] for m in s.calls[2]["messages"] if m["role"] == "tool"][-1]
    assert sql_error.startswith("error:") and "columns of runs" in sql_error


def test_failing_again_is_stale(tmp_path):
    s = Script(
        fake_tool_calls([("run_sql", {"query": "SELECT a FROM runs"})]),  # first failure: still progress
        fake_tool_calls([("run_sql", {"query": "SELECT b FROM runs"})]),  # fails again: stale 1
        fake_tool_calls([("run_sql", {"query": "SELECT c FROM runs"})]),  # stale 2 -> forced final call
        fake_text("No data."),
    )
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 10)
    assert r.forced == "no_progress" and r.turns == 3 and "tools" not in s.calls[3]

    same = fake_tool_calls([("calculate", {"expressions": {"a": "1+1"}})])
    s2 = Script(same, same, fake_text("2."))
    ctx2 = make_ctx(tmp_path / "b", s2, ["limits.no_progress_turns=1"])
    r2 = run_loop([{"role": "user", "content": "q"}], build_tools(ctx2, BASE), ctx2, 10)
    assert r2.forced == "no_progress" and r2.turns == 2


def test_context_overflow_compacts_and_forces_final(tmp_path):
    overflow = fake_error(400, "This model's maximum context length is 32768 tokens")
    s = Script(
        fake_tool_calls([("search", {"query": "H100 cluster"})]),
        fake_tool_calls([("calculate", {"expressions": {"a": "10.5 - 7"}})]),
        overflow,
        fake_text("The H100 costs 3.5 more [chunk:report_md:c0]."),
    )
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 10)
    assert r.forced == "context" and r.text.startswith("The H100 costs 3.5 more")
    final = s.calls[3]
    assert "tools" not in final and user_messages(final)[-1] == CONTEXT_MSG
    tool_msgs = [m["content"] for m in final["messages"] if m["role"] == "tool"]
    assert tool_msgs[0].endswith(COMPACTED_NOTE) and "[chunk:report_md:c0]" in tool_msgs[0]
    assert "costs more per hour" not in tool_msgs[0]  # passage text dropped, header and id lines kept
    assert not tool_msgs[1].endswith(COMPACTED_NOTE)  # the last turn stays whole
    assert {"agent": "main", "turn": 2, "event": "forced_final", "reason": "context", "compacted": 1} in r.steps

    s2 = Script(fake_tool_calls([("calculate", {"expressions": {"a": "1+1"}})]), overflow, overflow)
    ctx2 = make_ctx(tmp_path / "b", s2)
    with pytest.raises(ContextTooLong):
        run_loop([{"role": "user", "content": "q"}], build_tools(ctx2, BASE), ctx2, 10)
    assert "tools" not in s2.calls[2]  # the second overflow came from the final call without tools


@pytest.fixture
def big_tools():
    """Registers tools `name` that return `text` under one evidence id; yields the registering function."""
    names = []

    def add(name, text):
        def factory(ctx):
            return ToolSpec(name, "returns a long text", {"type": "object", "properties": {}},
                            lambda: ToolResult(content=f"[chunk:{name}:c0]\n{text}", evidence_ids=[f"chunk:{name}:c0"]))  # fmt: skip

        register_tool(name, factory)
        names.append(name)
        return name

    yield add
    for n in names:
        tools_mod.TOOL_FACTORIES.pop(n, None)


def test_tool_results_are_cut_before_they_enter_the_conversation(tmp_path, big_tools):
    from omnirag.agent.loop import cap_result

    assert cap_result("short", 100) == "short"
    cut = cap_result("a line\n" * 100, 300)
    assert len(cut) < 500 and "cut at" in cut and "of 700 characters" in cut and cut.startswith("a line\n")
    s = Script(fake_tool_calls([("huge", {})]), fake_text("done [chunk:huge:c0]."))
    ctx = make_ctx(tmp_path, s, ["agent.tool_result_max_chars=2000"])
    big_tools("huge", "x " * 50000)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, {"huge"}), ctx, 5)
    (tool,) = [m["content"] for m in s.calls[1]["messages"] if m["role"] == "tool"]
    assert len(tool) < 2400 and "to fit the context window" in tool and r.text.startswith("done")


TABLE_ROWS = "\n".join(f"Machinery and tooling, net | | {12000 + i:,} | | | | {11000 + i:,} |" for i in range(300))
SQL_JSON = json.dumps({"columns": ["date", "project", "cost"],
                       "rows": [[f"2024-06-{1 + i % 28:02d}", "speech", 4000.25 + i] for i in range(400)]})  # fmt: skip
TRUE_CHARS_PER_TOKEN = 1.8  # the fake server's tokenizer: dense, like table rows and SQL JSON under Qwen3


def served(reply):
    """A scripted reply whose usage.prompt_tokens is what the fake server's tokenizer counts in the request."""
    from omnirag.agent.loop import prompt_chars

    def respond(payload):
        r = reply(payload) if callable(reply) else reply
        tokens = int(prompt_chars(payload["messages"], payload.get("tools")) / TRUE_CHARS_PER_TOKEN)
        r["usage"] = {**r.get("usage", {}), "prompt_tokens": tokens, "total_tokens": tokens}
        return r

    return respond


def test_context_guard_keeps_real_prompt_tokens_under_the_window(tmp_path, big_tools):
    """Table rows and SQL JSON tokenize at under 2 characters per token. The guard estimates at 1.5 until the server
    reports usage, then calibrates from it, so no call's real prompt exceeds the window minus the output cap; old tool
    results are compacted or dropped oldest first and their evidence ids survive."""
    from omnirag.agent.loop import DROPPED_NOTE, prompt_chars

    s = Script(
        served(fake_tool_calls([("t1", {})])),
        served(fake_tool_calls([("t2", {})])),
        served(fake_tool_calls([("t3", {})])),
        served(fake_text("answer [chunk:t3:c0].")),
    )
    window, out = 20000, 2000
    ctx = make_ctx(tmp_path, s, [f"endpoints.local_answer.context_tokens={window}", f"agent.max_tokens={out}",
                                 "agent.tool_result_max_chars=30000"])  # fmt: skip
    big_tools("t1", TABLE_ROWS[:14000])
    big_tools("t2", SQL_JSON[:14000])
    big_tools("t3", TABLE_ROWS[:14000])
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, {"t1", "t2", "t3"}), ctx, 5)
    assert r.text.startswith("answer") and r.forced is None
    for call in s.calls:
        real = prompt_chars(call["messages"], call.get("tools")) / TRUE_CHARS_PER_TOKEN
        assert real <= window - out, real
    last = [m["content"] for m in s.calls[3]["messages"] if m["role"] == "tool"]
    assert last[0].endswith(COMPACTED_NOTE) or DROPPED_NOTE in last[0]
    assert "[chunk:t1:c0]" in last[0]  # the evidence id survives shortening
    assert last[2].startswith("[chunk:t3:c0]") and len(last[2]) > 10000  # the newest result is whole
    guard = [x for x in r.steps if x.get("event") == "context_guard"]
    assert guard and all(g["after"] <= g["budget"] < g["estimate"] for g in guard) and guard[-1]["calibrated"]


def test_calibrated_estimate_counts_new_content_densely():
    """After a prose-heavy call (4 characters per token), rows added since are still counted at 1.5 characters per
    token, not at the prose ratio; without usage everything is counted at 1.5."""
    from omnirag.agent.loop import CHARS_PER_TOKEN, Calibration, estimate_tokens, prompt_chars

    prose = [{"role": "user", "content": "word " * 2000}]
    calib = Calibration()
    assert estimate_tokens(prose, None, calib) >= prompt_chars(prose) / CHARS_PER_TOKEN
    calib.update(prompt_chars(prose), prompt_chars(prose) // 4)
    grown = [*prose, {"role": "tool", "content": TABLE_ROWS[:9000]}]
    added = prompt_chars(grown) - prompt_chars(prose)
    assert estimate_tokens(grown, None, calib) >= prompt_chars(prose) // 4 + added / CHARS_PER_TOKEN - 1
    calib.update(1000, 0)  # a reply without usage leaves the calibration as it was
    assert calib.tokens == prompt_chars(prose) // 4


def test_no_guard_without_a_stated_window(tmp_path, big_tools):
    s = Script(fake_tool_calls([("a", {})]), fake_text("answer."))
    ctx = make_ctx(tmp_path, s)
    assert ctx.config.endpoint_for("answer")[1].context_tokens is None
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, {big_tools("a", "word " * 3000)}), ctx, 5)
    assert not any(x.get("event") == "context_guard" for x in r.steps)


def test_long_card_is_read_in_parts_with_a_note_for_document_tables(tmp_path):
    s = Script()
    ctx = make_ctx(tmp_path, s, ["agent.card_max_chars=500"])
    f = tmp_path / "annual.pdf"
    f.write_text("z")
    sid = ctx.store.add_source("annual.pdf", f, "pdf", "p")
    ctx.store.add_chunks(sid, [ChunkSpec("Balance sheet narrative", 3, "Statements")])
    for k in range(3):
        ctx.store.add_table(sid, None, f"pdf:p3:t{k}", [ColumnSpec("item", "TEXT")], [("x",)])
    ctx.store.set_card(sid, "Annual report", "TABLES " + "t" * 1200, {"kind": "table"})
    build_tools(ctx, BASE)
    first = tools_mod.execute(ctx, "read_source_card", {"source": sid})
    assert "This document's 3 tables were extracted from its pages" in first.content
    assert "card part 1 of 3" in first.content and len(first.content) < 1100
    third = tools_mod.execute(ctx, "read_source_card", {"source": sid, "part": 3})
    assert "card part" not in third.content and "extracted from its pages" not in third.content
    assert tools_mod.execute(ctx, "read_source_card", {"source": sid, "part": 4}).error
    plain = tools_mod.execute(ctx, "read_source_card", {"source": "runs_csv"})
    assert "extracted from its pages" not in plain.content and "CARD BODY" in plain.content


# --- research sub-agent ------------------------------------------------------------------------------------------
def test_research_subagent_fresh_context(tmp_path):
    s = Script(
        fake_tool_calls([("research", {"task": "Compare GPU prices", "sources": ["report_md"]})]),
        fake_tool_calls([("search", {"query": "H100 cluster costs"})]),  # sub-agent
        fake_text("The H100 cluster costs more than the A100 [chunk:report_md:c0]."),  # sub-agent findings
        fake_text("H100 is more expensive [chunk:report_md:c0]."),
    )
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE | {"research"}), ctx, 5)
    sub_first = s.calls[1]
    assert [m["role"] for m in sub_first["messages"]] == ["system", "user"]
    assert "research sub-agent" in sub_first["messages"][0]["content"]
    assert "runs_csv [table]: GPU runs with hourly cost" in sub_first["messages"][0]["content"]
    assert "Scope: sources report_md" in sub_first["messages"][1]["content"]
    assert {t["function"]["name"] for t in sub_first["tools"]} == BASE  # no recursion
    main_tool = next(m for m in s.calls[3]["messages"] if m["role"] == "tool")["content"]
    assert main_tool.startswith("findings of research[1]") and "[chunk:report_md:c0]" in main_tool
    assert r.text == "H100 is more expensive [chunk:report_md:c0]." and ctx.research_calls == 1
    assert [(st["agent"], st.get("tool")) for st in r.steps] == [("main", "research"), ("research[1]", "search")]
    assert r.steps[0]["evidence_ids"] == ["chunk:report_md:c0"]
    assert r.usage["prompt_tokens"] == 40  # 2 main + 2 sub-agent calls
    assert "search" in ctx.allowed and "research" in ctx.allowed  # the parent context is untouched


def test_research_findings_word_cap(tmp_path):
    assert cap_words("one two\nthree four", 3) == "one two\nthree ... [findings cut at the word limit]"
    assert cap_words("one two", 3) == "one two"
    s = Script(
        fake_tool_calls([("research", {"task": "GPU prices"})]),
        fake_text("alpha beta gamma delta epsilon zeta eta theta"),
        fake_text("Nothing."),
    )
    ctx = make_ctx(tmp_path, s, ["limits.research_max_words=5"])
    run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE | {"research"}), ctx, 5)
    assert "at most 5 words" in s.calls[1]["messages"][0]["content"]
    tool_msg = next(m for m in s.calls[2]["messages"] if m["role"] == "tool")["content"]
    assert "alpha beta gamma delta epsilon ... [findings cut" in tool_msg and "zeta" not in tool_msg
    assert "at most 5 words" in build_tools(ctx, {"research"})[0].description


def test_research_cap_and_disabled(tmp_path):
    s = Script(
        fake_tool_calls([("research", {"task": "a"}), ("research", {"task": "b"})]),
        fake_text("Nothing found on the topic."),  # the one sub-agent that runs
        fake_text("No answer."),
    )
    ctx = make_ctx(tmp_path, s, ["limits.max_research_calls=1"])
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE | {"research"}), ctx, 5)
    tool_msgs = [m["content"] for m in s.calls[2]["messages"] if m["role"] == "tool"]
    assert sum("research limit (1 calls per question) reached" in t for t in tool_msgs) == 1
    assert sum(t.startswith("findings of research[1]") for t in tool_msgs) == 1
    assert r.text == "No answer." and len(s.calls) == 3

    s2 = Script(fake_tool_calls([("research", {"task": "a"})]), fake_text("No."))
    ctx2 = make_ctx(tmp_path / "b", s2, ["components.subagents=false"])
    run_loop([{"role": "user", "content": "q"}], build_tools(ctx2, BASE | {"research"}), ctx2, 5)
    assert "research is disabled" in next(m for m in s2.calls[1]["messages"] if m["role"] == "tool")["content"]
    assert ctx2.research_calls == 0


# --- prompts -----------------------------------------------------------------------------------------------------
def test_system_prompt_parts_and_variants(tmp_path):
    cfg = load_config(FIXTURE_CONFIG)
    cards = "- runs_csv [table]: GPU runs {braces kept}"
    p = system_prompt(cfg, cards, BASE | {"research"})
    assert cards in p and "Use research only for broad reading" in p
    assert "stop searching that angle" in p and "Use calculate for every arithmetic step" in p
    assert '"Cannot determine:"' in p and "outside the data's time range" in p and "language of the question" in p
    assert "answer that part with citations and state precisely what is missing" in p
    assert "only when the core question cannot be answered" in p
    assert "at most 300 words" in researcher_prompt(cfg, cards)
    assert "Use research" not in system_prompt(cfg, cards, BASE)
    assert "{" + "sources}" not in researcher_prompt(cfg, cards)
    minimal = system_prompt(load_config(FIXTURE_CONFIG, ["prompts.variant=minimal"]), cards, BASE)
    assert cards in minimal and "stop searching that angle" not in minimal and "Cannot determine" in minimal
    with pytest.raises(ConfigError, match="default, minimal"):
        system_prompt(load_config(FIXTURE_CONFIG, ["prompts.variant=nope"]), cards, BASE)


def test_agent_and_prompt_settings_defaults():
    cfg = load_config(FIXTURE_CONFIG)
    assert cfg.agent.thinking is None and cfg.agent.max_tokens == 16384 and cfg.prompts.variant == "default"
    assert load_config(FIXTURE_CONFIG, ["agent.thinking=true"]).agent.thinking is True
    with pytest.raises(ConfigError):
        load_config(FIXTURE_CONFIG, ["prompts.bogus=1"])
    assert load_config().prompts.variant == "default"  # production default.yaml carries the section


# --- answer parsing ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, expected",
    [
        ("Cannot determine: not in the data — no 2025 records.", (True, "not_in_data")),
        ("**Cannot determine:** sources conflict: the memo says 5, the table 7.", (True, "conflict")),
        ("cannot determine: outside the data's time range (records end in 2024).", (True, "out_of_range")),
        ("Cannot determine: the files never mention it.", (True, "not_in_data")),
        ("无法确定：超出数据的时间范围。", (True, "out_of_range")),
        ("无法确定：来源冲突。", (True, "conflict")),
        ("Revenue was 5. We cannot determine: more.", (False, None)),
        ("", (False, None)),
        ("**Answer:** Cannot determine: sources conflict (memo 5, table 7).", (True, "conflict")),
        ("## Answer\n\nCannot determine: not in the data.", (True, "not_in_data")),
        ("I cannot determine the 2019 cost: outside the data’s time range.", (True, "out_of_range")),
        ("I can’t determine it: the sources conflict.", (True, "conflict")),
        ("The H100 cost in 2019 cannot be determined from the files.", (True, "not_in_data")),
        ("Cannot determine: the files are inconsistent on dates, in short not in the data.", (True, "not_in_data")),
        ("2019年的成本无法确定：超出数据的时间范围。", (True, "out_of_range")),
        ("我无法确定：数据中没有记录。", (True, "not_in_data")),
        ("Revenue was 5 [sql:0123456789ab]. The cause cannot be determined from the data.", (False, None)),
        ("H100 costs more [chunk:a_md:c1].\nCannot determine: why it costs more.", (False, None)),
    ],
)
def test_parse_abstention(text, expected):
    assert parse_abstention(text) == expected


def test_cited_ids_formats():
    text = "A [sql:0123456789ab, chunk:a_md:c1] B 【page:a_pdf:3】 [chunk:bad] [see note] [calc:0123456789ab]."
    assert cited_ids(text) == ["sql:0123456789ab", "chunk:a_md:c1", "page:a_pdf:3", "calc:0123456789ab"]


def test_split_claims_with_ids():
    text = (
        "# Summary\n"
        "Revenue grew 12.5% in 2024 [sql:0123456789ab]. Costs fell [chunk:a_md:c1]; see below.\n"
        "Details:\n"
        "- The H100 costs $10.5/h [row:runs:1]\n"
        "- Migration ends in March. [sec:a_md:2]\n"
        "\n"
        "| team | budget |\n"
        "| --- | ---: |\n"
        "| infra | 5 [sql:0123456789ab] |\n"
        "[calc:0123456789ab]\n"
        "利润增长了。成本下降了【chunk:a_md:c2】。"
    )
    claims = split_claims(text)
    assert [(c.text, c.evidence_ids) for c in claims] == [
        ("Revenue grew 12.5% in 2024 [sql:0123456789ab].", ["sql:0123456789ab"]),
        ("Costs fell [chunk:a_md:c1]; see below.", ["chunk:a_md:c1"]),
        ("The H100 costs $10.5/h [row:runs:1]", ["row:runs:1"]),
        ("Migration ends in March. [sec:a_md:2]", ["sec:a_md:2"]),
        ("infra | 5 [sql:0123456789ab]", ["sql:0123456789ab", "calc:0123456789ab"]),
        ("利润增长了。", []),
        ("成本下降了【chunk:a_md:c2】。", ["chunk:a_md:c2"]),
    ]
    assert all(c.status == "unchecked" and c.text in text for c in claims)


def test_split_claims_skips_headings_tables_and_abbreviations():
    text = (
        "**Summary**\n"
        "The H100 costs more, e.g. for training [chunk:a_md:c1]. It ran vs. the A100 in the U.S. lab [row:runs:1].\n"
        "**Details:**\n"
        "Pricing\n"
        "-------\n"
        "gpu | cost\n"
        "--- | ---\n"
        "H100 | 10.5 [row:runs:1]\n"
        "\n"
        "— [sql:0123456789ab]\n"
        "...\n"
        "- **Bold claim** with a number 5 [calc:0123456789ab]."
    )
    assert [(c.text, c.evidence_ids) for c in split_claims(text)] == [
        ("The H100 costs more, e.g. for training [chunk:a_md:c1].", ["chunk:a_md:c1"]),
        ("It ran vs. the A100 in the U.S. lab [row:runs:1].", ["row:runs:1"]),
        ("H100 | 10.5 [row:runs:1]", ["row:runs:1", "sql:0123456789ab"]),
        ("**Bold claim** with a number 5 [calc:0123456789ab].", ["calc:0123456789ab"]),
    ]


def test_qaresult_round_trip():
    r = QAResult("q", "a [calc:0123456789ab]", [Claim("a [calc:0123456789ab]", ["calc:0123456789ab"])], False,
                 None, {"calc:0123456789ab": "1+1 = 2"}, [], {"prompt_tokens": 1}, 0.5, "fast", "abc", None)  # fmt: skip
    d = r.to_dict()
    assert d["claims"][0]["status"] == "unchecked" and QAResult.from_dict(d) == r


# --- bounded output and the forced final reply (final review S2, S3) ---------------------------------------------
def _length(content):
    r = fake_text(content)
    r["choices"][0]["finish_reason"] = "length"
    return r


def test_answer_loop_calls_are_bounded_by_agent_max_tokens(tmp_path):
    s = Script(fake_text("Done."))
    ctx = make_ctx(tmp_path, s)
    run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 4)
    assert s.calls[0]["max_tokens"] == 16384
    defaults = load_config()  # production values: every answering-path call is bounded
    assert (defaults.agent.max_tokens, defaults.planner.max_tokens, defaults.reflect.max_tokens,
            defaults.verify.max_tokens, defaults.cards.max_tokens, defaults.parsergen.max_tokens) == (
        16384, 4096, 4096, 8192, 2048, 8192)  # fmt: skip


def test_budget_forced_final_call_runs_with_thinking_off(tmp_path):
    s = Script(fake_tool_calls([("search", {"query": "H100"})]), fake_text("The H100 costs more."))
    ctx = make_ctx(tmp_path, s, ["agent.thinking=true"])
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 1)
    assert r.forced == "budget" and r.text == "The H100 costs more."
    assert s.calls[0]["chat_template_kwargs"] == {"enable_thinking": True} and "tools" in s.calls[0]
    assert s.calls[1]["chat_template_kwargs"] == {"enable_thinking": False} and "tools" not in s.calls[1]


def test_empty_forced_final_reply_is_asked_again_once(tmp_path):
    s = Script(fake_tool_calls([("search", {"query": "H100"})]), fake_text(""), fake_text("The H100 costs more."))
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 1)
    assert r.text == "The H100 costs more." and len(s.calls) == 3
    assert any(st.get("event") == "reask" and st["reason"] == "empty_final" for st in r.steps)
    assert "tools" not in s.calls[2] and s.calls[2]["chat_template_kwargs"] == {"enable_thinking": False}

    s = Script(fake_tool_calls([("search", {"query": "H100"})]), fake_text(""), fake_text(""))
    ctx = make_ctx(tmp_path / "b", s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 1)
    assert r.text == "" and len(s.calls) == 3  # asked once more, not forever


def test_reply_cut_inside_reasoning_counts_as_empty(tmp_path):
    s = Script(_length("<think>let me think " + "very " * 50), fake_text("The H100 costs more."))
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 4)
    assert r.forced == "empty" and r.text == "The H100 costs more."


@pytest.mark.parametrize(
    "raw, expected",
    [
        (("The H100 costs more.\n<tool_call>\n<function=search>\n<parameter=query>x</parameter>\n</function>\n"
          "</tool_call>"), "The H100 costs more."),
        ("The H100 costs more. <function=run_sql><parameter=sql>SELECT 1", "The H100 costs more."),
        ("<tool_call>{\"name\": \"search\"}</tool_call>", ""),
        ("Plain answer about a function of time.", "Plain answer about a function of time."),
    ],
)
def test_raw_tool_call_markup_is_stripped_from_the_final_text(raw, expected):
    from omnirag.agent.loop import strip_tool_markup

    assert strip_tool_markup(raw) == expected


def test_final_answer_written_as_tool_markup_only_is_treated_as_empty(tmp_path):
    s = Script(fake_text("<tool_call>\n<function=search>\n<parameter=query>H100</parameter>\n</function>\n</tool_call>"),
               fake_text("The H100 costs more."))  # fmt: skip
    ctx = make_ctx(tmp_path, s)
    r = run_loop([{"role": "user", "content": "q"}], build_tools(ctx, BASE), ctx, 4)
    assert r.forced == "empty" and r.text == "The H100 costs more."
