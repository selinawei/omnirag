"""Scriptable in-memory transport for tests (no network)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import threading
from collections.abc import Callable
from typing import Any

from omnirag.config import Endpoint
from omnirag.llm.transport import TransportError

EMBED_DIM = 64


def _usage(usage: dict | None) -> dict:
    u = {"prompt_tokens": 10, "completion_tokens": 5}
    u.update(usage or {})
    cached = u.pop("cached_tokens", None)
    if cached is not None:
        u["prompt_tokens_details"] = {"cached_tokens": cached}
    return u


def fake_text(content: str, usage: dict | None = None, reasoning: str | None = None) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": _usage(usage)}


def fake_tool_calls(calls: list[tuple[str, dict | str]], usage: dict | None = None) -> dict:
    tool_calls = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)},
        }
        for i, (name, args) in enumerate(calls)
    ]
    message = {"role": "assistant", "content": None, "tool_calls": tool_calls}
    return {"choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}], "usage": _usage(usage)}


def fake_error(status: int | None, message: str, retry_after: float | None = None) -> TransportError:
    """Returned in a script; FakeTransport raises it instead of returning it."""
    return TransportError(status, message, retry_after)


def embed_text(text: str) -> list[float]:
    """Deterministic unit vector from hashed lowercase word tokens."""
    vec = [0.0] * EMBED_DIM
    for word in re.findall(r"\w+", text.lower()):
        vec[int.from_bytes(hashlib.md5(word.encode()).digest()[:4], "big") % EMBED_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        vec[0], norm = 1.0, 1.0
    return [v / norm for v in vec]


class FakeTransport:
    """script: a list of responses consumed in order, or a callable (endpoint, payload) -> response."""

    def __init__(self, script: list | Callable[[Endpoint, dict], Any] | None = None) -> None:
        self._script = script
        self._lock = threading.Lock()
        self.calls: list[dict] = []
        self.embed_calls: list[dict] = []

    def chat(self, endpoint: Endpoint, api_key: str, payload: dict) -> dict:
        with self._lock:
            self.calls.append(copy.deepcopy(payload))
            if callable(self._script):
                script = self._script
                response = None
            else:
                if not self._script:
                    raise AssertionError("FakeTransport script exhausted")
                script = None
                response = self._script.pop(0)
        if script is not None:
            response = script(endpoint, payload)
        if isinstance(response, Exception):
            raise response
        return response

    def embed(self, endpoint: Endpoint, api_key: str, payload: dict) -> dict:
        texts = payload["input"]
        with self._lock:
            self.embed_calls.append(copy.deepcopy(payload))
        data = [{"index": i, "embedding": embed_text(t)} for i, t in enumerate(texts)]
        tokens = sum(len(re.findall(r"\w+", t)) for t in texts)
        return {"data": data, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}
