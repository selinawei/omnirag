"""Shared plumbing of the off-the-shelf RAG framework baselines (LlamaIndex, LightRAG).

The frameworks run their own pipelines, but every model call they make goes through OmniRAG's `LLMClient` (role
`answer` for chat, role `embed` for embeddings), so the calls are traced in `<run_dir>/trace.jsonl`, capped per host
like every other system, and use the same local model, decoding (temperature 0) and thinking switch
(`agent.thinking`) as the BM25 baseline. Per question, the chat calls are collected in a `QuestionCalls` and summed
into the result's `usage`.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval.systems.base import System, SystemOutput
from omnirag.llm import BudgetExceeded, ContextTooLong, LLMClient, LLMError
from omnirag.llm.types import ChatResult
from omnirag.trace import Tracer


def missing_extra(package: str, extra: str) -> ImportError:
    return ImportError(f"{package} is not installed: install the optional baselines with `uv sync --extra {extra}` "
                       f"(or `uv run --extra {extra} python -m eval.run ...`)")  # fmt: skip


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def content_key(settings: dict[str, Any], files: list[tuple[str, str]]) -> str:
    """Hash of the settings and of every (relpath, text): the cache key of a prepared index."""
    body = {"settings": settings, "files": [[rel, sha(text)] for rel, text in files]}
    return sha(json.dumps(body, sort_keys=True))[:12]


@dataclass
class QuestionCalls:
    """The chat calls made for one question (in call order) and the tracer they are recorded under."""

    tracer: Tracer
    results: list[ChatResult] = field(default_factory=list)
    components: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, component: str, res: ChatResult) -> None:
        with self.lock:
            self.results.append(res)
            self.components.append(component)

    def usage(self, local: bool) -> dict[str, float]:
        return {
            "prompt_tokens": sum(r.usage.prompt_tokens for r in self.results),
            "completion_tokens": sum(r.usage.completion_tokens for r in self.results),
            "cost_usd": sum(r.cost_usd for r in self.results),
            "gpu_s": sum(r.latency_s for r in self.results) if local else 0.0,
        }

    def details(self) -> dict[str, Any]:
        return {
            "llm_calls": len(self.results),
            "llm_call_components": list(self.components),
            "finish_reasons": [r.finish_reason for r in self.results],
            "cached_tokens": sum(r.usage.cached_tokens for r in self.results),
            "model": self.results[-1].model if self.results else None,
        }


def error_chain(exc: BaseException) -> list[BaseException]:
    """`exc` and the exceptions it was raised from (frameworks wrap the client's errors)."""
    out: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and cur not in out and len(out) < 20:
        out.append(cur)
        cur = cur.__cause__ or cur.__context__
    return out


def classify(exc: BaseException) -> str | None:
    """The result `error` for an exception raised while a framework answered: `context_overflow: ...` (deterministic:
    the model rejected the prompt as too long; the system cannot take this input) or `<Type>: ...` for a failed model
    call (transient, retried on resume). BudgetExceeded is re-raised (the runner stops). None: a failure inside the
    framework itself (e.g. it could not parse the model's output), which is the system's own failure and is recorded
    as an empty answer with `details.system_failure`, not as an error."""
    chain = error_chain(exc)
    for e in chain:
        if isinstance(e, BudgetExceeded):
            raise e
    for e in chain:
        if isinstance(e, ContextTooLong):
            return f"context_overflow: {e}"
    for e in chain:
        if isinstance(e, (LLMError, OSError)):
            return f"{type(e).__name__}: {e}"
    return None


class FrameworkSystem(System):
    """A traced LLM client writing `<run_dir>/trace.jsonl` and the per-question call bookkeeping; subclasses wire it
    into a framework's LLM and embedding interfaces."""

    role = "answer"

    def __init__(self, config: Any, run_dir: str | Path, index_root: str | Path | None = None, *,
                 transport: Any = None, cost_meter: Any = None) -> None:  # fmt: skip
        self.config = config
        self.run_dir = Path(run_dir)
        self.index_root = Path(index_root) if index_root is not None else self.run_dir
        self.tracer = Tracer(self.run_dir, self.run_dir.name, keep_records=config.trace.keep_records)
        self.llm = LLMClient(config, self.tracer, cost_meter=cost_meter, transport=transport)
        self.trace_path = str(self.run_dir / "trace.jsonl")
        self.roles = ("answer", "embed")
        self.local = config.endpoint_for(self.role)[1].kind == "local"

    def spent_usd(self) -> float:
        return float(self.tracer.totals()["cost_usd"])

    def chat(self, messages: list[dict], *, tracer: Tracer | None = None, component: str, extra_body: dict | None,
             response_format: dict | None = None, max_tokens: int | None = None) -> ChatResult:  # fmt: skip
        """One chat call of the framework, decoded like the BM25 baseline (temperature 0)."""
        client = self.llm
        if tracer is not None and tracer is not self.tracer:
            import copy

            client = copy.copy(self.llm)
            client.tracer = tracer
        return client.chat(
            self.role, messages, temperature=0, component=component, extra_body=extra_body,
            response_format=response_format,
            max_tokens=max_tokens if max_tokens is not None else self.config.agent.max_tokens,
        )  # fmt: skip

    def embed(self, texts: list[str], *, query: bool, component: str) -> list[list[float]]:
        """Embeddings from the `embed` role; a query gets the embedding model's query instruction (as OmniRAG's
        retrieval does), and every input is cut at `retrieval.embed_max_chars` (the embed server's limit)."""
        r = self.config.retrieval
        limit = int(r["embed_max_chars"])
        prefix = str(r.get("query_instruction") or "") if query else ""
        return self.llm.embed([(prefix + t)[:limit] for t in texts], component=component)

    def output(self, *, text: str, calls: QuestionCalls, t0: float, details: dict[str, Any],
               abstained: bool, reason: str | None, claims: list[dict],
               evidence_ids: list[str]) -> SystemOutput:  # fmt: skip
        return SystemOutput(
            answer=text, claims=claims, abstained=abstained, abstain_reason=reason, evidence_ids=evidence_ids,
            usage=calls.usage(self.local), latency_s=round(time.perf_counter() - t0, 3), trace_path=self.trace_path,
            details={**calls.details(), **details},
        )  # fmt: skip

    def failed(self, error: str, calls: QuestionCalls, t0: float, details: dict[str, Any]) -> SystemOutput:
        return SystemOutput(answer="", error=error, usage=calls.usage(self.local),
                            latency_s=round(time.perf_counter() - t0, 3), trace_path=self.trace_path,
                            details={**calls.details(), **details})  # fmt: skip
