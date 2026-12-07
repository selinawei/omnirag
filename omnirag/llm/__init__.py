"""OpenAI-compatible LLM client with tracing, cost metering and a fake transport for tests."""

from omnirag.llm.client import (
    CostMeter,
    LLMClient,
    endpoint_health,
    is_endpoint_down,
    latched_endpoints,
    reset_endpoint_health,
    thinking_kwargs,
)
from omnirag.llm.fake import FakeTransport, fake_error, fake_text, fake_tool_calls
from omnirag.llm.transport import OpenAITransport, Transport, TransportError
from omnirag.llm.types import BudgetExceeded, ChatResult, ContextTooLong, EndpointDown, LLMError, ToolCall, Usage

__all__ = [
    "BudgetExceeded", "ChatResult", "ContextTooLong", "CostMeter", "EndpointDown", "FakeTransport", "LLMClient",
    "LLMError", "OpenAITransport", "ToolCall", "Transport", "TransportError", "Usage", "endpoint_health",
    "fake_error", "fake_text", "fake_tool_calls", "is_endpoint_down", "latched_endpoints",
    "reset_endpoint_health", "thinking_kwargs",
]
