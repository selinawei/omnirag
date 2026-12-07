import threading
import time

import pytest

from omnirag.config import load_config
from omnirag.llm import (
    BudgetExceeded,
    ContextTooLong,
    FakeTransport,
    LLMClient,
    LLMError,
    fake_error,
    fake_text,
    fake_tool_calls,
)
from omnirag.llm.client import CostMeter
from omnirag.llm.fake import embed_text
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG

MSG = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "local-key-value")
    monkeypatch.setenv("CS2680_API_KEY", "course-key-0123456789")


def make(script, mode="local", overrides=(), tracer=None, **kw):
    cfg = load_config(FIXTURE_CONFIG, overrides=[f"mode={mode}", *overrides])
    sleeps = []
    tr = tracer or Tracer.null()
    client = LLMClient(cfg, tr, transport=FakeTransport(script), sleep=sleeps.append, **kw)
    return client, sleeps, tr


def test_429_retry_then_success():
    c, sleeps, _ = make([fake_error(429, "slow", retry_after=3.0), fake_error(429, "slow"), fake_text("ok")])
    assert c.chat("answer", MSG).content == "ok"
    assert len(sleeps) == 2 and 3.0 <= sleeps[0] <= 4.0 and sleeps[0] != 3.0 and 1 <= sleeps[1] <= 6


def test_5xx_budget_exhausted():
    c, sleeps, _ = make(lambda ep, p: (_ for _ in ()).throw(fake_error(503, "down")))
    with pytest.raises(LLMError, match="still failing"):
        c.chat("answer", MSG)
    assert 600 - 80 <= sum(sleeps) <= 600
    assert sleeps[0] <= 2.4 and max(sleeps) <= 72


def test_connection_error_retried():
    c, sleeps, _ = make([fake_error(None, "timeout"), fake_text("ok")])
    assert c.chat("answer", MSG).content == "ok" and len(sleeps) == 1


def test_context_too_long_and_other_4xx():
    c, sleeps, _ = make([fake_error(400, "This model's maximum context length is 8192 tokens")])
    with pytest.raises(ContextTooLong):
        c.chat("answer", MSG)
    c, sleeps, _ = make([fake_error(401, "bad key")])
    with pytest.raises(LLMError) as ei:
        c.chat("answer", MSG)
    assert not isinstance(ei.value, ContextTooLong) and sleeps == []


def test_tool_call_parsing_and_repair():
    c, _, _ = make([fake_tool_calls([
        ("sql", {"q": "select 1"}),
        ("fenced", '```json\n{"a": 1,}\n```'),
        ("broken", "{not json"),
    ])])
    r = c.chat("answer", MSG)
    assert r.finish_reason == "tool_calls"
    assert r.tool_calls[0].parsed == {"q": "select 1"} and r.tool_calls[0].parse_error is None
    assert r.tool_calls[1].parsed == {"a": 1}
    assert r.tool_calls[2].parsed is None and r.tool_calls[2].parse_error


def test_payload_and_reasoning():
    c, _, _ = make([fake_text("x", reasoning="thinking")],
                   overrides=['endpoints.local_answer.extra_body={"top_k": 5, "a": 1}'])
    r = c.chat("answer", MSG, temperature=0.0, extra_body={"a": 2})
    p = c.transport.calls[0]
    assert p["model"] == "omni-answer" and p["temperature"] == 0.0 and p["top_k"] == 5 and p["a"] == 2
    assert "tools" not in p and "max_tokens" not in p
    assert r.reasoning == "thinking"


def test_cost_with_cached_tokens():
    c, _, tr = make(
        [fake_text("x", usage={"prompt_tokens": 1000, "completion_tokens": 500, "cached_tokens": 400})],
        mode="api",
        overrides=["endpoints.course_api.price_in_per_m=2", "endpoints.course_api.price_out_per_m=10",
                   "endpoints.course_api.price_cached_in_per_m=0.5"],
    )
    r = c.chat("answer", MSG, component="agent")
    expected = (600 * 2 + 400 * 0.5 + 500 * 10) / 1e6
    assert r.cost_usd == pytest.approx(expected) and r.usage.cached_tokens == 400
    assert c.cost_meter.spent == pytest.approx(expected)
    assert tr.totals()["by_component"]["agent"]["cost_usd"] == pytest.approx(expected)


def test_local_cost_zero_and_gpu_seconds():
    def slow(ep, payload):
        time.sleep(0.002)
        return fake_text("x")

    c, _, tr = make(slow)
    r = c.chat("answer", MSG)
    assert r.cost_usd == 0.0 and r.latency_s > 0
    assert tr.totals()["gpu_s"] > 0 and tr.totals()["cost_usd"] == 0.0


def test_budget_exceeded_before_call():
    c, _, _ = make([fake_text("a"), fake_text("b")], mode="api", cost_meter=CostMeter(0.001),
                   overrides=["endpoints.course_api.price_in_per_m=1000"])
    c.chat("answer", MSG)  # 10 prompt tokens * $1000/M = $0.01 >= cap
    with pytest.raises(BudgetExceeded, match="cap"):
        c.chat("answer", MSG)
    assert len(c.transport.calls) == 1


def test_semaphore_limits_concurrency():
    state = {"now": 0, "max": 0}
    lock = threading.Lock()

    def script(ep, payload):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
        time.sleep(0.005)
        with lock:
            state["now"] -= 1
        return fake_text("ok")

    c, _, _ = make(script, overrides=["endpoints.local_answer.max_concurrency=3"])
    threads = [threading.Thread(target=c.chat, args=("answer", MSG)) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(c.transport.calls) == 20 and 1 < state["max"] <= 3


def test_embeddings_deterministic_batched_and_similar():
    c, _, tr = make([])
    texts = ["the red fox jumps", "a red fox", "quarterly revenue table"] + [f"t{i}" for i in range(70)]
    v1 = c.embed(texts)
    assert v1 == c.embed(texts) and len(v1) == 73 and len(v1[0]) == 64
    assert [len(p["input"]) for p in c.transport.embed_calls[:2]] == [64, 9]
    assert len([r for r in tr.records() if r["component"] == "embed"]) == 4

    def cos(a, b):
        return sum(x * y for x, y in zip(a, b))

    assert cos(v1[0], v1[1]) > 0.3 > cos(v1[0], v1[2]) - 0.3 and cos(v1[0], v1[2]) == 0.0
    assert embed_text("Red FOX") == embed_text("red fox")


def test_api_key_never_in_trace(tmp_path):
    tr = Tracer(tmp_path, "r", keep_records=True)  # created before the client; key registered by the client
    leak = lambda ep, p: fake_text("echo course-key-0123456789")
    c, _, _ = make(leak, mode="api", tracer=tr)
    r = c.chat("answer", MSG)
    c.embed(["x"])
    assert "course-key-0123456789" in r.content  # the caller sees the raw result
    text = (tmp_path / "trace.jsonl").read_text()
    assert "course-key-0123456789" not in text and "[REDACTED]" in text
    llm = tr.records()[0]
    assert llm["kind"] == "llm" and llm["input"]["messages"] == MSG and llm["input"]["endpoint"] == "course_api"


def test_error_messages_redact_key():
    key = "course-key-0123456789"
    c, _, _ = make([fake_error(401, f"invalid key {key}")], mode="api")
    with pytest.raises(LLMError) as ei:
        c.chat("answer", MSG)
    assert key not in str(ei.value) and "[REDACTED]" in str(ei.value)
    c, _, _ = make([fake_error(400, f"maximum context length exceeded for {key}")], mode="api")
    with pytest.raises(ContextTooLong) as ei:
        c.chat("answer", MSG)
    assert key not in str(ei.value)


def test_billed_response_that_fails_parsing_is_still_charged():
    prices = ["endpoints.course_api.price_in_per_m=1000", "endpoints.course_api.price_out_per_m=1000"]
    bad_chat = {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 0}}
    c, _, _ = make([bad_chat], mode="api", overrides=prices)
    with pytest.raises(LLMError, match="malformed"):
        c.chat("answer", MSG)
    assert c.cost_meter.spent == pytest.approx(0.1)

    no_data = {"usage": {"prompt_tokens": 50}}
    cfg_over = prices + ["endpoints.course_embed.price_in_per_m=1000"]
    c, _, _ = make([], mode="api", overrides=cfg_over)
    c.transport.embed = lambda ep, k, p: no_data
    with pytest.raises(LLMError, match="malformed"):
        c.embed(["x"])
    assert c.cost_meter.spent == pytest.approx(0.05)

    c, _, _ = make([], mode="api", overrides=cfg_over)
    c.transport.embed = lambda ep, k, p: {"data": [], "usage": {"prompt_tokens": 10}}
    with pytest.raises(LLMError, match="0 vectors"):
        c.embed(["x"])
    assert c.cost_meter.spent == pytest.approx(0.01)


def test_empty_tool_arguments_are_empty_dict():
    c, _, _ = make([fake_tool_calls([("noargs", ""), ("ws", "  \n")])])
    for tc in c.chat("answer", MSG).tool_calls:
        assert tc.parsed == {} and tc.parse_error is None


def test_template_kwargs_reach_only_endpoints_that_accept_them():
    body = {"chat_template_kwargs": {"enable_thinking": False}}
    c, _, tr = make([fake_text("ok"), fake_text("ok")])
    c.chat("answer", MSG, extra_body=body)  # local endpoint: sent
    c.chat("verifier_text", MSG, extra_body=body)  # API endpoint: dropped, noted in the span meta
    local, api = c.transport.calls
    assert local["chat_template_kwargs"] == {"enable_thinking": False} and "chat_template_kwargs" not in api
    metas = [r["meta"] for r in tr.records()]
    assert "dropped_chat_template_kwargs" not in metas[0]
    assert metas[1]["dropped_chat_template_kwargs"] == {"enable_thinking": False}
    flipped = ["endpoints.course_api.template_kwargs=true", "endpoints.local_answer.template_kwargs=false",
               "endpoints.local_answer.extra_body={chat_template_kwargs: {enable_thinking: true}}"]  # fmt: skip
    c, _, _ = make([fake_text("ok"), fake_text("ok")], overrides=flipped)
    c.chat("verifier_text", MSG, extra_body=body)
    c.chat("answer", MSG)  # an endpoint's own extra_body is filtered too
    api, local = c.transport.calls
    assert api["chat_template_kwargs"] == {"enable_thinking": False} and "chat_template_kwargs" not in local
