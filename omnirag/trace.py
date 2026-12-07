"""Structured tracing: nested spans written as JSON lines, with secret redaction and cost/token totals."""

from __future__ import annotations

import base64
import binascii
import contextvars
import hashlib
import json
import re
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, Future
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_CURRENT_SPAN: contextvars.ContextVar[str | None] = contextvars.ContextVar("omnirag_current_span", default=None)

_BEARER = re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+")
_SK_KEY = re.compile(r"sk-[A-Za-z0-9_-]{16,}")
REDACTED = "[REDACTED]"
_DATA_URL = re.compile(r"data:([\w.+/-]+);base64,([A-Za-z0-9+/]*=*)")
KINDS = ("llm", "tool", "step")


def _data_url_marker(m: re.Match) -> str:
    try:
        data = base64.b64decode(m[2], validate=True)
    except (binascii.Error, ValueError):
        data = m[2].encode()
    return f"data:{m[1]};sha256={hashlib.sha256(data).hexdigest()};bytes={len(data)}"


def compact_data_urls(text: str) -> str:
    """Replace each `data:<mime>;base64,<...>` URL with `data:<mime>;sha256=<hex>;bytes=<n>` (trace copies only)."""
    return _DATA_URL.sub(_data_url_marker, text) if ";base64," in text else text


USAGE_KEYS = ("cost_usd", "gpu_s", "prompt_tokens", "completion_tokens", "cached_tokens")


def _blank() -> dict:
    return dict.fromkeys(USAGE_KEYS, 0) | {"cost_usd": 0.0, "gpu_s": 0.0}


class _Sink:
    """State shared by a tracer and its for_question() views: file, lock, running totals, secrets, subscribers, and
    (only when `keep_records`) every record in memory."""

    def __init__(self, run_dir: Path | None, secrets: Iterable[str], keep_records: bool) -> None:
        self.path = Path(run_dir) / "trace.jsonl" if run_dir is not None else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.keep_records = keep_records
        self.records: list[dict] = []
        self.overall = _blank()
        self.by_component: dict[str, dict] = defaultdict(_blank)
        self.by_qid: dict[str | None, dict] = defaultdict(_blank)
        self.secrets: list[str] = []
        self.subscribers: list[Callable[[dict], None]] = []
        for s in secrets:
            self.add_secret(s)

    def add_secret(self, value: str) -> None:
        if not value or value == "EMPTY":
            return
        with self.lock:
            if value not in self.secrets:
                self.secrets.append(value)
                self.secrets.sort(key=len, reverse=True)

    def redact(self, text: str) -> str:
        with self.lock:
            secrets = list(self.secrets)
        for s in secrets:
            text = text.replace(s, REDACTED)
        text = _BEARER.sub(REDACTED, text)
        return _SK_KEY.sub(REDACTED, text)

    def clean(self, value: Any) -> Any:
        """Convert to JSON-safe data (repr for unknown types) with every string redacted and data URLs compacted."""
        if isinstance(value, str):
            return self.redact(compact_data_urls(value))
        if value is None or isinstance(value, bool | int | float):
            return value
        if isinstance(value, dict):
            return {self.redact(str(k)): self.clean(v) for k, v in value.items()}
        if isinstance(value, list | tuple | set | frozenset):
            return [self.clean(v) for v in value]
        return self.redact(repr(value))


class Span:
    """Mutable handle yielded by Tracer.span(); filled in by the instrumented code."""

    def __init__(self, span_id: str, parent_id: str | None, meta: dict | None) -> None:
        self.span_id = span_id
        self.parent_id = parent_id
        self.output: Any = None
        self.meta: dict = dict(meta or {})
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.cost_usd = 0.0
        self.gpu_s = 0.0

    def set_output(self, output: Any) -> None:
        self.output = output

    def add_usage(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        cost_usd: float = 0.0,
        gpu_s: float = 0.0,
    ) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.cached_tokens += cached_tokens
        self.cost_usd += cost_usd
        self.gpu_s += gpu_s

    def set_meta(self, **kv: Any) -> None:
        self.meta.update(kv)


class Tracer:
    """Spans of a run, appended to `<run_dir>/trace.jsonl`. Token, cost and GPU totals are kept as running sums (per
    component and per question), so a long run does not hold its trace in memory: the records themselves are kept
    only with `keep_records` (default: only an in-memory tracer, `run_dir=None` / `Tracer.null()`; the pipeline sets
    it from `trace.keep_records`, on for tests that inspect spans)."""

    def __init__(
        self, run_dir: Path | None, run_id: str, qid: str | None = None, secrets: Iterable[str] = (),
        keep_records: bool | None = None,
    ) -> None:  # fmt: skip
        self._sink = _Sink(run_dir, secrets, run_dir is None if keep_records is None else keep_records)
        self.run_id = run_id
        self.qid = qid

    @classmethod
    def null(cls) -> Tracer:
        """A tracer that records in memory only and never writes."""
        return cls(None, "null")

    def for_question(self, qid: str) -> Tracer:
        view = Tracer.__new__(Tracer)
        view._sink = self._sink
        view.run_id = self.run_id
        view.qid = qid
        return view

    def add_secret(self, value: str) -> None:
        """Register a value that must never appear in the trace (empty and "EMPTY" are ignored)."""
        self._sink.add_secret(value)

    def redact(self, text: str) -> str:
        """Redact registered secrets and key-shaped strings (for text that leaves the process, e.g. errors)."""
        return self._sink.redact(text)

    def subscribe(self, callback: Callable[[dict], None]) -> Callable[[], None]:
        """Call `callback(record)` after each span record is written, by this tracer or any view sharing its sink
        (so every question of the run); returns a function that unsubscribes.

        The callback runs on the thread that closed the span, outside the tracer's lock, and gets its own copy of the
        (redacted) record. An exception raised by a callback is swallowed: observers never break the traced code.
        """
        sink = self._sink
        with sink.lock:
            sink.subscribers.append(callback)

        def unsubscribe() -> None:
            with sink.lock:
                if callback in sink.subscribers:
                    sink.subscribers.remove(callback)

        return unsubscribe

    @contextmanager
    def span(
        self, component: str, kind: str, name: str = "", input: Any = None, meta: dict | None = None
    ) -> Iterator[Span]:
        if kind not in KINDS:
            raise ValueError(f"span kind must be one of {KINDS}, got '{kind}'")
        span = Span(uuid.uuid4().hex[:12], _CURRENT_SPAN.get(), meta)
        token = _CURRENT_SPAN.set(span.span_id)
        t_start = time.time()
        t0 = time.perf_counter()
        error: dict | None = None
        try:
            yield span
        except BaseException as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            _CURRENT_SPAN.reset(token)
            self._write(span, component, kind, name, input, t_start, time.perf_counter() - t0, error)

    def _write(
        self, span: Span, component: str, kind: str, name: str, input: Any, t_start: float, latency: float,
        error: dict | None,
    ) -> None:
        sink = self._sink
        record = sink.clean(
            {
                "run_id": self.run_id,
                "qid": self.qid,
                "span_id": span.span_id,
                "parent_id": span.parent_id,
                "component": component,
                "kind": kind,
                "name": name,
                "t_start": t_start,
                "latency_s": latency,
                "input": input,
                "output": span.output,
                "usage": {
                    "prompt_tokens": span.prompt_tokens,
                    "completion_tokens": span.completion_tokens,
                    "cached_tokens": span.cached_tokens,
                },
                "cost_usd": span.cost_usd,
                "gpu_s": span.gpu_s,
                "meta": span.meta,
                "error": error,
            }
        )
        line = json.dumps(record, ensure_ascii=False)
        usage = {"cost_usd": span.cost_usd, "gpu_s": span.gpu_s, "prompt_tokens": span.prompt_tokens,
                 "completion_tokens": span.completion_tokens, "cached_tokens": span.cached_tokens}  # fmt: skip
        with sink.lock:
            for bucket in (sink.overall, sink.by_component[component], sink.by_qid[self.qid]):
                for k, v in usage.items():
                    bucket[k] += v
            if sink.keep_records:
                sink.records.append(record)
            if sink.path is not None:
                with sink.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            subscribers = list(sink.subscribers)
        for callback in subscribers:
            try:
                callback(json.loads(line))
            except Exception:  # noqa: BLE001, S110 - an observer must not break the traced code
                pass

    def submit(self, executor: Executor, fn, *args, **kwargs) -> Future:
        """Run fn in the executor with the current span context, so nested spans keep their parent."""
        ctx = contextvars.copy_context()
        return executor.submit(ctx.run, fn, *args, **kwargs)

    @property
    def keeps_records(self) -> bool:
        return self._sink.keep_records

    def records(self) -> list[dict]:
        """Every record written so far; only for a tracer that keeps them (RuntimeError otherwise: read the file)."""
        if not self._sink.keep_records:
            raise RuntimeError("this tracer does not keep its records in memory (trace.keep_records is off); read "
                               f"{self._sink.path}")  # fmt: skip
        with self._sink.lock:
            return list(self._sink.records)

    def totals(self) -> dict:
        """Running totals of the whole run: cost_usd, gpu_s and token counts, overall and `by_component`."""
        with self._sink.lock:
            return {**self._sink.overall, "by_component": {c: dict(v) for c, v in self._sink.by_component.items()}}

    def question_totals(self, qid: str) -> dict:
        """Running totals of the spans recorded for `qid` (any view of this run)."""
        with self._sink.lock:
            return dict(self._sink.by_qid[qid]) if qid in self._sink.by_qid else _blank()
