"""Result and error types shared by the LLM client, transports and callers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class LLMError(Exception):
    """A model call failed permanently."""


class EndpointDown(LLMError):
    """The endpoint is latched down (`llm.down_after_failures` exhausted calls): failed without a request."""


class ContextTooLong(LLMError):
    """The request exceeded the model's context window (never retried)."""


class BudgetExceeded(Exception):
    """The run's spend cap has been reached."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str
    parsed: dict | None = None
    parse_error: str | None = None


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class ChatResult:
    content: str | None
    tool_calls: list[ToolCall]
    reasoning: str | None
    finish_reason: str | None
    usage: Usage
    model: str
    endpoint: str
    latency_s: float
    cost_usd: float
    raw: dict[str, Any] = field(default_factory=dict)
