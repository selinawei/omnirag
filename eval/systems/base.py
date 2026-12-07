"""The system interface of the evaluation and the output record every system returns."""

from __future__ import annotations

import copy
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from eval.sets import Question
from omnirag.agent.loop import clean_text, thinking_body
from omnirag.agent.prompts import answer_format
from omnirag.answer import Claim, cited_ids, parse_abstention, split_claims
from omnirag.llm import BudgetExceeded, ContextTooLong, LLMClient, LLMError
from omnirag.trace import Tracer


def empty_usage() -> dict[str, float]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "gpu_s": 0.0}


@dataclass
class SystemOutput:
    """One answered question. `claims` are dicts (`text`, `evidence_ids`, `status`, ...), `usage` has prompt_tokens,
    completion_tokens, cost_usd and gpu_s. `details` is system specific (QAResult fields for OmniRAG, `truncated` for
    the full-read baseline) and is merged at the top level of the result file."""

    answer: str
    claims: list[dict] = field(default_factory=list)
    abstained: bool = False
    abstain_reason: str | None = None
    evidence_ids: list[str] = field(default_factory=list)
    usage: dict[str, float] = field(default_factory=empty_usage)
    latency_s: float = 0.0
    trace_path: str | None = None
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class System(ABC):
    """`prepare(corpus_dir)` runs once per corpus (ingest or build, cached); `answer(q)` answers one question."""

    name: str = "system"
    roles: tuple[str, ...] = ()  # model roles the system uses (recorded in the manifest)

    @abstractmethod
    def prepare(self, corpus_dir: Path) -> None: ...

    @abstractmethod
    def answer(self, q: Question) -> SystemOutput: ...

    def prepare_run(self, corpus_dir: Path, *, first: bool) -> None:
        """`prepare` as the runner calls it. `first`: the label's first successful preparation of this corpus by
        this system (later repetitions and resumed invocations get False, so a system can keep what it prepared
        unchanged within a label). Default: `prepare`."""
        self.prepare(corpus_dir)

    def manifest_info(self) -> dict[str, Any]:
        """System specific facts for the manifest (e.g. the index directories)."""
        return {}

    def spent_usd(self) -> float | None:
        """Cost recorded so far by this system's own tracer (ingestion, errored and partial questions included);
        None when the system does not track it (the runner then sums the usage of the outputs)."""
        return None


def render_prompt(template: str) -> str:
    """A baseline prompt with `{answer_format}` filled by OmniRAG's answer-format rules without the citation rule (a
    baseline that cites says how in its own prompt)."""
    return template.replace("{answer_format}", answer_format(cited=False))


class ContextOverflow(Exception):
    """The prompt is over the configured input limit; no call is made. `details` goes into the result."""

    def __init__(self, details: dict[str, Any]) -> None:
        super().__init__("context_overflow")
        self.details = details


class SingleCallSystem(System):
    """Shared plumbing of the baselines: a traced LLM client writing `<run_dir>/trace.jsonl`, one call per question,
    decoded like OmniRAG's answer calls (temperature 0, `agent.thinking`, `<think>` stripped)."""

    role = "answer"

    def __init__(self, config: Any, run_dir: str | Path, *, transport: Any = None, cost_meter: Any = None) -> None:
        self.config = config
        self.run_dir = Path(run_dir)
        self.tracer = Tracer(self.run_dir, self.run_dir.name, keep_records=config.trace.keep_records)
        self.llm = LLMClient(config, self.tracer, cost_meter=cost_meter, transport=transport)
        self.trace_path = str(self.run_dir / "trace.jsonl")
        self.roles = (self.role,)

    def build_messages(self, q: Question, tracer: Tracer) -> tuple[list[dict], dict[str, Any]]:
        """(chat messages, details recorded with the result) for one question; may raise ContextOverflow."""
        raise NotImplementedError

    def max_tokens(self) -> int | None:
        return self.config.agent.max_tokens

    def extra_body(self, q: Question) -> dict | None:
        """Extra request fields of the call for `q`: the answer model's thinking switch (`agent.thinking`)."""
        return thinking_body(self.config)

    def spent_usd(self) -> float:
        return float(self.tracer.totals()["cost_usd"])

    def answer(self, q: Question) -> SystemOutput:
        t0 = time.perf_counter()
        tracer = self.tracer.for_question(q.id)

        def failed(error: str, details: dict[str, Any] | None = None) -> SystemOutput:
            return SystemOutput(
                answer="", error=error, latency_s=round(time.perf_counter() - t0, 3), trace_path=self.trace_path,
                details=details or {},
            )  # fmt: skip

        try:
            llm = copy.copy(self.llm)
            llm.tracer = tracer
            with tracer.span("answer", "step", name=self.name, input={"question": q.question}) as span:
                messages, details = self.build_messages(q, tracer)
                res = llm.chat(
                    self.role, messages, temperature=0, max_tokens=self.max_tokens(), component=self.role,
                    extra_body=self.extra_body(q),
                )  # fmt: skip
                span.set_output({"answer": res.content, "finish_reason": res.finish_reason})
        except BudgetExceeded:
            raise
        except ContextOverflow as exc:
            return failed("context_overflow", exc.details)
        except ContextTooLong as exc:
            return failed(f"context_overflow: {exc}")
        except (LLMError, OSError, ValueError, KeyError) as exc:
            return failed(f"{type(exc).__name__}: {exc}")
        text = clean_text(res.content)
        abstained, reason = parse_abstention(text)
        usage = {
            "prompt_tokens": res.usage.prompt_tokens,
            "completion_tokens": res.usage.completion_tokens,
            "cost_usd": res.cost_usd,
            "gpu_s": res.latency_s if self.config.endpoint_for(self.role)[1].kind == "local" else 0.0,
        }
        details = {**details, "model": res.model, "finish_reason": res.finish_reason,
                   "cached_tokens": res.usage.cached_tokens}  # fmt: skip
        return SystemOutput(
            answer=text,
            claims=[{"text": c.text, "evidence_ids": c.evidence_ids, "status": c.status} for c in self.claims_of(text)],
            abstained=abstained,
            abstain_reason=reason,
            evidence_ids=self.evidence_ids(text, details),
            usage=usage,
            latency_s=round(time.perf_counter() - t0, 3),
            trace_path=self.trace_path,
            details=details,
        )

    def claims_of(self, text: str) -> list[Claim]:
        return split_claims(text)

    def evidence_ids(self, text: str, details: dict[str, Any]) -> list[str]:
        return cited_ids(text)
