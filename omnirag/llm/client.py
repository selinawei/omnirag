"""LLM client: role resolution, concurrency limits, retries, tool-call parsing, cost and tracing."""

from __future__ import annotations

import json
import random
import re
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import urlparse

from omnirag.config import Config, Endpoint
from omnirag.llm.transport import OpenAITransport, Transport, TransportError
from omnirag.llm.types import BudgetExceeded, ChatResult, ContextTooLong, EndpointDown, LLMError, ToolCall, Usage
from omnirag.trace import Tracer

EMBED_BATCH = 64
RETRY_BUDGET_S = 600.0  # wall-clock seconds one call may spend on attempts and backoff before it fails
ENDPOINT_DOWN_RE = re.compile(r"endpoint '[^']+' is down:")  # an EndpointDown message (also inside error strings)

# Process-wide endpoint health ("down" latch), shared by every LLMClient of the process (the evaluation builds one per
# corpus and repetition): (endpoint name, base URL) -> [consecutive strikes, down until (clock time)].
_HEALTH: dict[tuple[str, str], list[float]] = {}
_HEALTH_LOCK = threading.Lock()


def endpoint_health() -> dict[tuple[str, str], tuple[int, float]]:
    """A copy of the process-wide latch state: (endpoint name, base URL) -> (strikes, down until)."""
    with _HEALTH_LOCK:
        return {k: (int(v[0]), float(v[1])) for k, v in _HEALTH.items()}


def reset_endpoint_health() -> None:
    """Forget every strike and latch (tests; a process that knows its endpoints were restarted)."""
    with _HEALTH_LOCK:
        _HEALTH.clear()


def latched_endpoints(endpoints: Iterable[tuple[str, str]], now: float | None = None) -> list[str]:
    """Names of the given (endpoint name, base URL) pairs that are latched down now (`now` defaults to
    `time.monotonic()`, the clock of a client built without a test clock)."""
    t = time.monotonic() if now is None else now
    with _HEALTH_LOCK:
        return [n for n, b in dict.fromkeys(endpoints) if (n, b) in _HEALTH and _HEALTH[(n, b)][1] > t]


def is_endpoint_down(error: str | None) -> bool:
    """`error` (an exception message or a recorded error string) says an endpoint is latched down."""
    return bool(error) and ENDPOINT_DOWN_RE.search(str(error)) is not None
_CONTEXT_RE = re.compile(r"context[ _]length|maximum context|context window|too many tokens", re.IGNORECASE)


class CostMeter:
    """Thread-safe running spend against a USD cap."""

    def __init__(self, cap_usd: float) -> None:
        self.cap_usd = cap_usd
        self._spent = 0.0
        self._lock = threading.Lock()

    @property
    def spent(self) -> float:
        with self._lock:
            return self._spent

    def charge(self, usd: float) -> None:
        with self._lock:
            self._spent += usd

    def check(self) -> None:
        spent = self.spent
        if spent >= self.cap_usd:
            raise BudgetExceeded(f"budget exceeded: spent ${spent:.4f} of cap ${self.cap_usd:.4f}")


def _repair_json(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"^```[A-Za-z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return re.sub(r",\s*([}\]])", r"\1", text)


def parse_arguments(raw: str) -> tuple[dict | None, str | None]:
    """Parse tool-call arguments; one repair attempt; never raises."""
    if not raw or not raw.strip():
        return {}, None  # a tool without parameters
    last_err = ""
    for candidate in (raw, _repair_json(raw)):
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError) as exc:
            last_err = str(exc)
            continue
        if isinstance(value, dict):
            return value, None
        return None, f"arguments are not a JSON object: {type(value).__name__}"
    return None, f"invalid JSON arguments: {last_err}"


def clean_text(content: str | None) -> str:
    """Model text without reasoning that leaked into `content` (`<think>…</think>`)."""
    text = content or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def thinking_kwargs(flag: bool | None) -> dict | None:
    """`extra_body` switching a model's thinking on or off through `chat_template_kwargs` (None keeps the model
    default). The client drops it for endpoints that do not accept template kwargs (`Endpoint.template_kwargs`)."""
    return None if flag is None else {"chat_template_kwargs": {"enable_thinking": flag}}


class LLMClient:
    def __init__(
        self,
        config: Config,
        tracer: Tracer,
        cost_meter: CostMeter | None = None,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.tracer = tracer
        self.cost_meter = cost_meter if cost_meter is not None else CostMeter(config.budget.run_usd_cap)
        self.transport: Transport = transport if transport is not None else OpenAITransport()
        self._sleep = sleep
        self._clock = clock
        self._rng = random.Random()
        limits: dict[str, int] = {}
        for ep in config.endpoints.values():
            host = urlparse(ep.base_url).netloc
            limits[host] = min(limits.get(host, ep.max_concurrency), ep.max_concurrency)
        self._semaphores = {h: threading.BoundedSemaphore(n) for h, n in limits.items()}

    # ------------------------------------------------------------------ public API

    def chat(
        self,
        role: str,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        response_format: dict | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        component: str | None = None,
        extra_body: dict | None = None,
    ) -> ChatResult:
        name, ep = self.config.endpoint_for(role)
        key = self._key(name)
        payload: dict[str, Any] = {"model": ep.model, "messages": messages}
        for k, v in (
            ("tools", tools),
            ("tool_choice", tool_choice),
            ("response_format", response_format),
            ("temperature", temperature),
            ("max_tokens", max_tokens),
        ):
            if v is not None:
                payload[k] = v
        payload.update(ep.extra_body)
        payload.update(extra_body or {})
        dropped = None
        if "chat_template_kwargs" in payload and not ep.accepts_template_kwargs():
            dropped = payload.pop("chat_template_kwargs")  # API endpoints reject or ignore vLLM/SGLang template switches
        span_input = {
            "role": role,
            "endpoint": name,
            "model": ep.model,
            "messages": messages,
            "tools": [t.get("function", {}).get("name") for t in tools or []],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "tool_choice": tool_choice,
            "response_format": response_format,
        }
        with self.tracer.span(component or role, "llm", name=name, input=span_input) as span:
            if dropped is not None:
                span.set_meta(dropped_chat_template_kwargs=dropped)
            raw, latency = self._request(name, ep, key, self.transport.chat, payload, self._chat_cost)
            usage = self._usage(raw)
            span.add_usage(
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.cached_tokens,
                cost_usd=self._chat_cost(raw, ep),
                gpu_s=latency if ep.kind == "local" else 0.0,
            )
            try:
                result = self._parse_chat(raw, name, ep, latency)
            except LLMError:
                raise
            except (KeyError, IndexError, TypeError, AttributeError, ValueError):
                raise LLMError(f"endpoint '{name}' returned a malformed chat response") from None
            span.set_output(
                {
                    "content": result.content,
                    "tool_calls": [
                        {"id": t.id, "name": t.name, "arguments": t.arguments, "parse_error": t.parse_error}
                        for t in result.tool_calls
                    ],
                    "reasoning": result.reasoning,
                    "finish_reason": result.finish_reason,
                }
            )
        return result

    def embed(self, texts: list[str], *, role: str = "embed", component: str | None = None) -> list[list[float]]:
        name, ep = self.config.endpoint_for(role)
        key = self._key(name)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            batch = texts[start : start + EMBED_BATCH]
            payload = {"model": ep.model, "input": batch, **ep.extra_body}
            span_input = {"role": role, "endpoint": name, "model": ep.model, "n_texts": len(batch), "texts": batch}
            with self.tracer.span(component or role, "llm", name=name, input=span_input) as span:
                raw, latency = self._request(name, ep, key, self.transport.embed, payload, self._embed_cost)
                span.add_usage(
                    self._embed_tokens(raw), 0, 0, cost_usd=self._embed_cost(raw, ep),
                    gpu_s=latency if ep.kind == "local" else 0.0,
                )
                try:
                    data = sorted(raw["data"], key=lambda d: d.get("index", 0))
                    batch_vectors = [d["embedding"] for d in data]
                except (KeyError, TypeError, AttributeError):
                    raise LLMError(f"embedding endpoint '{name}' returned a malformed response") from None
                if len(data) != len(batch):
                    raise LLMError(f"embedding endpoint '{name}' returned {len(data)} vectors for {len(batch)} inputs")
                vectors.extend(batch_vectors)
                span.set_output({"n_vectors": len(data), "dim": len(data[0]["embedding"]) if data else 0})
        return vectors

    # ------------------------------------------------------------------ internals

    def _key(self, endpoint_name: str) -> str:
        key = self.config.api_key(endpoint_name)
        self.tracer.add_secret(key)  # before the first request that uses it
        return key

    @staticmethod
    def _cost(ep: Endpoint, prompt: int, cached: int, completion: int) -> float:
        if ep.kind != "api":
            return 0.0
        cached_price = ep.price_in_per_m if ep.price_cached_in_per_m is None else ep.price_cached_in_per_m
        uncached = max(prompt - cached, 0)
        return (uncached * ep.price_in_per_m + cached * cached_price + completion * ep.price_out_per_m) / 1e6

    def _request(
        self, name: str, ep: Endpoint, key: str, call: Callable, payload: dict, cost_of: Callable[[dict, Endpoint], float]
    ) -> tuple[dict, float]:
        """Send with concurrency limit and retries. Returns (response, latency of the successful attempt).

        The retry budget (`RETRY_BUDGET_S`) is wall-clock time from the call's start (`clock`; at least the backoff
        slept, so a fake no-op sleep still ends): attempts that hang until a read timeout count, so a hung server costs
        one budget per call, not one per attempt."""
        sem = self._semaphores[urlparse(ep.base_url).netloc]
        start = self._clock()
        waited = 0.0
        attempt = 0
        self._check_up(name, ep)  # once, before the first attempt: a call that started keeps its whole retry budget
        while True:
            if ep.kind == "api":
                self.cost_meter.check()
            try:
                with sem:
                    t0 = time.perf_counter()
                    raw = call(ep, key, payload)
                    latency = time.perf_counter() - t0
                self._mark(name, ep, ok=True)
                if not isinstance(raw, dict):
                    raise LLMError(f"endpoint '{name}' returned a JSON {type(raw).__name__}, not an object")
                if ep.kind == "api":
                    self.cost_meter.charge(cost_of(raw, ep))  # billed as soon as the call succeeded
                return raw, latency
            except TransportError as exc:
                if exc.status == 400 and _CONTEXT_RE.search(exc.message):
                    raise ContextTooLong(self.tracer.redact(f"endpoint '{name}': {exc.message[:300]}")) from None
                if exc.status is not None and exc.status != 429 and exc.status < 500:
                    raise LLMError(
                        self.tracer.redact(f"endpoint '{name}' returned {exc.status}: {exc.message[:300]}")
                    ) from None
                if exc.status == 429:
                    delay = (
                        exc.retry_after + self._rng.uniform(0, 1)
                        if exc.retry_after is not None
                        else self._rng.uniform(1, 6)
                    )
                else:
                    delay = min(2.0 ** (attempt + 1), 60.0) * self._rng.uniform(0.8, 1.2)
                attempt += 1
                elapsed = max(self._clock() - start, waited)
                if elapsed + delay > RETRY_BUDGET_S:
                    if exc.status != 429:  # rate limiting is the endpoint working: it never latches
                        self._mark(name, ep, ok=False)  # one strike per call that ran out of its retry budget
                    raise LLMError(
                        self.tracer.redact(
                            f"endpoint '{name}' still failing after {attempt} attempts "
                            f"({elapsed:.0f}s): {exc.message[:200]}"
                        )
                    ) from None
                waited += delay
                self._sleep(delay)

    def _check_up(self, name: str, ep: Endpoint) -> None:
        """EndpointDown at once while endpoint `name` is latched down: `llm.down_after_failures` consecutive calls
        (strikes) ran out of their retry budget (connection errors, timeouts or 5xx; a final 429 is not a strike); it
        stays down for `llm.down_cooldown_s`. The state is process-wide (`_HEALTH`, by endpoint name and base URL), so
        every client of the process shares it. Checked only before a call's first attempt; a strike is a whole
        exhausted call, never one failed attempt, so an outage shorter than the retry budget (a tunnel reconnecting,
        a server restarting) never latches the endpoint."""
        with _HEALTH_LOCK:
            strikes, until = _HEALTH.get((name, ep.base_url), (0, 0.0))
        left = until - self._clock()
        if left > 0:
            raise EndpointDown(f"endpoint '{name}' is down: {int(strikes)} consecutive calls ran out of retries; not "
                               f"called for another {left:.0f}s (llm.down_cooldown_s)")  # fmt: skip

    def _mark(self, name: str, ep: Endpoint, *, ok: bool) -> None:
        """A response resets the strikes of the endpoint; `ok=False` adds one strike (an exhausted call)."""
        s = self.config.llm
        with _HEALTH_LOCK:
            if ok:
                _HEALTH.pop((name, ep.base_url), None)
                return
            h = _HEALTH.setdefault((name, ep.base_url), [0, 0.0])
            h[0] += 1
            if h[0] >= s.down_after_failures:
                h[1] = self._clock() + s.down_cooldown_s

    def _chat_cost(self, raw: dict, ep: Endpoint) -> float:
        usage = self._usage(raw)
        return self._cost(ep, usage.prompt_tokens, usage.cached_tokens, usage.completion_tokens)

    @staticmethod
    def _embed_tokens(raw: dict) -> int:
        usage = raw.get("usage") if isinstance(raw, dict) else None
        return int((usage or {}).get("prompt_tokens") or 0)

    def _embed_cost(self, raw: dict, ep: Endpoint) -> float:
        return self._cost(ep, self._embed_tokens(raw), 0, 0)

    @staticmethod
    def _usage(raw: dict) -> Usage:
        u = raw.get("usage") or {}
        details = u.get("prompt_tokens_details") or {}
        return Usage(
            int(u.get("prompt_tokens") or 0),
            int(u.get("completion_tokens") or 0),
            int(details.get("cached_tokens") or 0),
        )

    def _parse_chat(self, raw: dict, name: str, ep: Endpoint, latency: float) -> ChatResult:
        try:
            choice = raw["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"endpoint '{name}' returned a malformed chat response") from None
        tool_calls = []
        for i, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            args = fn.get("arguments") or ""
            if not isinstance(args, str):
                args = json.dumps(args)
            parsed, err = parse_arguments(args)
            tool_calls.append(ToolCall(tc.get("id") or f"call_{i}", fn.get("name") or "", args, parsed, err))
        usage = self._usage(raw)
        return ChatResult(
            content=message.get("content"),
            tool_calls=tool_calls,
            reasoning=message.get("reasoning_content") or message.get("reasoning"),
            finish_reason=choice.get("finish_reason"),
            usage=usage,
            model=raw.get("model") or ep.model,
            endpoint=name,
            latency_s=latency,
            cost_usd=self._cost(ep, usage.prompt_tokens, usage.cached_tokens, usage.completion_tokens),
            raw=raw,
        )
