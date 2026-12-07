"""HTTP API and web UI (SYSTEM_DESIGN §6): `create_app(rag) -> FastAPI`, run by `omnirag serve`.

POST /api/chat        {question, history, mode, stream, conversation_id?}: the `QAResult` as JSON (plus `qid`, `run_id`;
                      `memory_proposals` from the user's turns when `components.memory` is on); with
                      `stream: true` an SSE stream instead: one `step` event per trace span of the question as it
                      finishes, then `answer` (answer text, claims, abstention, evidence), then `meta` (qid, run id,
                      steps, usage, latency, mode, config fingerprint, trace path); `error` replaces both on failure.
POST /api/ingest      {path}: ingest a directory on the server (off unless `allow_ingest=True`)
GET  /api/info        run id, index name, components, current sources (for the header of the UI; memory not counted)
GET  /api/sources     every file with its stored versions (current and earlier; omnirag/versions.py)
GET  /api/versions/{source}[?from_version=&to_version=]  the diff of two versions of the file of `source` (a source
                      id of any version): summary and the first changes with the evidence ids of both sides
GET  /api/memory                   the confirmed memory items (omnirag/memory.py)
POST /api/memory                   confirm a memory proposal {text, kind, quote, qid?, conversation_id?, resolution?,
                                   conflicts?}: `{status: stored | conflict | discarded, ...}`; a conflict stores
                                   nothing and lists the conflicting passages (resolution keep_new | keep_existing |
                                   keep_both, with their ids as `conflicts`)
DELETE /api/memory/{id}            delete one memory item (the id then resolves to a "deleted memory" record)
                                   (POST and DELETE: loopback-only servers, else only with `allow_memory_writes`;
                                   POST needs `components.memory` on, GET and DELETE work with it off too)
GET  /api/evidence/{id}            resolved evidence: rendered text, structured data and the source path
GET  /api/image/{source_id}/{name} a kept image; only files under `<index_dir>/images/` are served
GET  /api/runs                     runs under the runs directory that have a trace.jsonl, newest first
GET  /api/trace/{run_id}[?qid=Q]   one run's span records (long strings cut) and the names and sizes of its saved
                                   results (`*.json`); with `qid`, that question's records and its saved result
                                   (compacted). Run id `_current` is the server's own run.
GET  /                             the UI (`ui/index.html`, assets under `/ui/`)

The pipeline is synchronous: a streamed answer runs in a worker thread and its spans reach the stream through
`Tracer.subscribe`. Every answered question is also saved as `<run dir>/<qid>.json` next to the trace, so the replay
tab can show the answer of a live question. Trace and image endpoints only read inside their directories.

Safe defaults: only Host headers naming the loopback interface are accepted (DNS rebinding), ingestion is off, and
every response carries a Content-Security-Policy that allows only same-origin scripts, styles and connections.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import anyio
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from omnirag.answer import QAResult
from omnirag.config import Config, ConfigError
from omnirag.llm import BudgetExceeded, LLMError
from omnirag.memory import RESOLUTIONS, MemoryNotFound, MemoryRequestError, memory_active
from omnirag.pipeline import MODES
from omnirag.retrieve import IndexMismatchError
from omnirag.store import Store
from omnirag.store.evidence import parse_evidence_id
from omnirag.store.schema import SourceInfo
from omnirag.store.store import IMAGES_DIR, MEMORY_FORMAT
from omnirag.trace import Tracer
from omnirag.versions import get_diff

UI_DIR = Path(__file__).resolve().parent.parent / "ui"
CURRENT_RUN = "_current"  # run id of the server's own trace (a real run directory cannot start with "_")
STREAM_CHARS = 1200  # longest string kept in a streamed span
# An SSE comment is sent after this many idle seconds: it keeps proxies open, and a send to a client that has gone
# away ends the stream (servers speaking ASGI 2.4 report a disconnect only through a failing send).
HEARTBEAT_S = 15.0
TRACE_CHARS = 4000  # longest string kept in a span returned by /api/trace
LIST_ITEMS = 60  # longest list kept in a span
MAX_RECORDS = 50_000  # spans returned by one /api/trace call
MAX_RESULT_FILES = 500  # result files listed per run
MAX_RESULT_BYTES = 5 * 1024 * 1024  # larger result files are not read
MAX_SCAN_BYTES = 64 * 1024 * 1024  # bytes read while looking for one question's result
RESULT_ITEMS = 1000  # longest list kept in a returned result (claims, steps)
LINEAGE_IDS = 50  # row ids per table returned with `sql:` evidence (the counts stay exact)
VERSION_CHANGES = 200  # changes returned by /api/versions (the summary counts all of them)
CHANGE_CHARS = 1000  # old/new text per change returned by /api/versions
RUN_DEPTH = 4  # how deep /api/runs looks for trace.jsonl below the runs directory
MAX_RUNS = 200
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
               ".webp": "image/webp", ".bmp": "image/bmp"}  # fmt: skip  (no SVG: it can carry script)
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")  # bind addresses that only this machine can reach
# Host headers of a loopback server. Starlette keeps the brackets of an IPv6 literal ("[::1]:8000" -> "[::1]").
LOCAL_HOST_HEADERS = ("127.0.0.1", "localhost", "[::1]")
CSP = "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'self'"
_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")  # one path segment of a run id: no "..", no dot files
_SOURCE_ID = re.compile(r"^[a-z0-9_]+$")


class Pipeline(Protocol):
    """What the server needs from `OmniRAG` (tests pass a fake)."""

    config: Config
    index_dir: Path
    tracer: Tracer
    trace_path: Path

    @property
    def store(self) -> Store: ...

    def answer(
        self, question: str, history: list[dict] | None = None, mode: str = "fast", *, qid: str | None = None
    ) -> QAResult: ...

    def ingest(self, root: str | Path) -> Any: ...


class Turn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=20_000)
    history: list[Turn] = Field(default_factory=list)
    mode: str = "fast"
    stream: bool = False
    conversation_id: str | None = Field(default=None, max_length=100)  # recorded with confirmed memory items

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be empty")
        return v

    @field_validator("mode")
    @classmethod
    def _known_mode(cls, v: str) -> str:
        if v not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        return v


class IngestRequest(BaseModel):
    path: str = Field(min_length=1)


class MemoryRequest(BaseModel):
    """A memory proposal to confirm, with the user's resolution of a conflict reported earlier."""

    text: str = Field(min_length=1, max_length=1000)
    kind: str = "fact"
    quote: str = Field(default="", max_length=2000)
    qid: str | None = Field(default=None, max_length=200)
    conversation_id: str | None = Field(default=None, max_length=200)
    resolution: str | None = None
    conflicts: list[str] | None = Field(default=None, max_length=50)

    @field_validator("resolution")
    @classmethod
    def _known_resolution(cls, v: str | None) -> str | None:
        if v is not None and v not in RESOLUTIONS:
            raise ValueError(f"resolution must be one of {RESOLUTIONS}")
        return v


# --- span compaction -------------------------------------------------------------------------------------------
def compact(value: Any, chars: int, items: int = LIST_ITEMS) -> Any:
    """`value` with strings cut at `chars` characters and lists at `items` items (a note says how much was cut)."""
    if isinstance(value, str):
        return value if len(value) <= chars else value[:chars] + f" ... [{len(value) - chars} more chars]"
    if isinstance(value, dict):
        return {k: compact(v, chars, items) for k, v in value.items()}
    if isinstance(value, list):
        out = [compact(v, chars, items) for v in value[:items]]
        if len(value) > items:
            out.append(f"... [{len(value) - items} more items]")
        return out
    return value


def span_view(record: dict, chars: int) -> dict:
    """A trace record for the UI: a model call's message list becomes its count and last message; strings are cut."""
    r = dict(record)
    inp = r.get("input")
    if r.get("kind") == "llm" and isinstance(inp, dict):
        inp = dict(inp)
        if isinstance(inp.get("messages"), list):
            msgs = inp["messages"]
            inp["messages"] = {"count": len(msgs), "last": msgs[-1] if msgs else None}
        if isinstance(inp.get("texts"), list):
            inp["texts"] = {"count": len(inp["texts"])}
        r["input"] = inp
    r["input"] = compact(r.get("input"), chars)
    r["output"] = compact(r.get("output"), chars)
    r["meta"] = compact(r.get("meta"), chars)
    return r


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


# --- safe paths ------------------------------------------------------------------------------------------------
def _inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except (OSError, RuntimeError):
        return False


def run_dir_for(runs_dir: Path, run_id: str) -> Path | None:
    """The directory of `run_id` (a relative path of plain segments) under `runs_dir`, or None if it is not safe."""
    parts = run_id.split("/")
    if not run_id or len(parts) > RUN_DEPTH or not all(_SEGMENT.match(p) for p in parts):
        return None
    path = runs_dir.joinpath(*parts)
    return path if _inside(path, runs_dir) else None


def image_path(index_dir: Path, source_id: str, name: str) -> Path | None:
    """`<index_dir>/images/<source_id>/<name>` when it is an existing raster image inside that directory."""
    if not _SOURCE_ID.match(source_id) or not name or name.startswith(".") or "/" in name or "\\" in name:
        return None
    if "\x00" in name or Path(name).suffix.lower() not in IMAGE_TYPES:
        return None
    root = index_dir / IMAGES_DIR
    path = root / source_id / name
    return path if _inside(path, root) and path.is_file() else None


# --- traces and saved results ----------------------------------------------------------------------------------
def read_trace(path: Path, qid: str | None = None, chars: int = TRACE_CHARS) -> dict:
    """Span records of a trace file (optionally one question's) and a summary of each question in it."""
    records: list[dict] = []
    questions: dict[Any, dict] = {}
    skipped = 0
    truncated = False
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                if not isinstance(r, dict):
                    skipped += 1
                    continue
                q = r.get("qid")
                info = questions.setdefault(q, {"qid": q, "question": None, "spans": 0, "t_start": r.get("t_start")})
                info["spans"] += 1
                inp = r.get("input")
                if r.get("component") == "answer" and isinstance(inp, dict) and info["question"] is None:
                    info["question"] = compact(inp.get("question"), 300)
                if qid is not None and q != qid:
                    continue
                if len(records) >= MAX_RECORDS:
                    truncated = True
                    continue
                records.append(span_view(r, chars))
    return {"questions": list(questions.values()), "records": records, "skipped_lines": skipped,
            "truncated": truncated}  # fmt: skip


def result_files(run_dir: Path) -> list[dict]:
    """The `*.json` files of a run directory (name, qid = file stem, size), without reading them."""
    out: list[dict] = []
    if not run_dir.is_dir():
        return out
    for p in sorted(run_dir.glob("*.json"))[:MAX_RESULT_FILES]:
        try:
            if p.is_file() and _inside(p, run_dir):
                out.append({"file": p.name, "qid": p.stem, "size_bytes": p.stat().st_size})
        except OSError:
            continue
    return out


def _load_result(path: Path, run_dir: Path) -> dict | None:
    """A saved answer (a JSON object with `answer` and `claims`) inside `run_dir`, or None."""
    try:
        if not path.is_file() or not _inside(path, run_dir) or path.stat().st_size > MAX_RESULT_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and "answer" in data and "claims" in data else None


def saved_results(run_dir: Path, qid: str, question: str | None = None, chars: int = TRACE_CHARS) -> list[dict]:
    """The saved answer of one question, compacted: `<qid>.json`, else the first `*.json` whose `qid` (or question)
    matches. At most MAX_SCAN_BYTES are read while searching; an empty list when nothing matches."""
    if not run_dir.is_dir():
        return []
    found: tuple[Path, dict] | None = None
    if _SEGMENT.match(qid):
        direct = run_dir / f"{qid}.json"
        data = _load_result(direct, run_dir)
        if data is not None and data.get("qid", qid) == qid:
            found = (direct, data)
    if found is None:
        budget = MAX_SCAN_BYTES
        for p in sorted(run_dir.glob("*.json"))[:MAX_RESULT_FILES]:
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if size > MAX_RESULT_BYTES or size > budget:
                continue
            budget -= size
            data = _load_result(p, run_dir)
            same_question = question is not None and data is not None and data.get("question") == question
            if data is not None and (data.get("qid") == qid or same_question):
                found = (p, data)
                break
    if found is None:
        return []
    path, data = found
    return [{"file": path.name, **compact(data, chars, RESULT_ITEMS)}]


def list_runs(runs_dir: Path, current: Path | None) -> list[dict]:
    """Directories under `runs_dir` (at most RUN_DEPTH deep, no dot directories) holding a trace.jsonl."""
    runs: list[dict] = []
    if not runs_dir.is_dir():
        return runs
    root = runs_dir.resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        depth = len(d.relative_to(root).parts)
        dirnames[:] = sorted(n for n in dirnames if _SEGMENT.match(n)) if depth < RUN_DEPTH else []
        if depth == 0 or "trace.jsonl" not in filenames:
            continue
        trace = d / "trace.jsonl"
        try:
            st = trace.stat()
        except OSError:
            continue
        runs.append({"run_id": d.relative_to(root).as_posix(), "mtime": st.st_mtime, "size_bytes": st.st_size,
                     "current": current is not None and d == current})  # fmt: skip
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs[:MAX_RUNS]


class EventStream(StreamingResponse):
    """A StreamingResponse that always closes its async generator (also when the client goes away), so the
    generator's cleanup, e.g. unsubscribing from the tracer, never waits for garbage collection."""

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            close = getattr(self.body_iterator, "aclose", None)
            if close is not None:
                with anyio.CancelScope(shield=True):
                    await close()


class SecurityHeaders:
    """Pure ASGI middleware (it does not buffer the SSE stream): adds the CSP and `nosniff` to every response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", [])
                           if k.lower() not in (b"content-security-policy", b"x-content-type-options")]  # fmt: skip
                headers += [(b"content-security-policy", CSP.encode()), (b"x-content-type-options", b"nosniff")]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


# --- evidence --------------------------------------------------------------------------------------------------
def relative_paths(value: Any, root: Path) -> Any:
    """`value` with every string that is an absolute path inside `root` made relative to it (posix form)."""
    prefixes = {str(root.absolute()), str(root.resolve())}
    if isinstance(value, str):
        for prefix in prefixes:
            if value == prefix:
                return "."
            if value.startswith(prefix + os.sep):
                return Path(value[len(prefix) + 1 :]).as_posix()
        return value
    if isinstance(value, dict):
        return {k: relative_paths(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [relative_paths(v, root) for v in value]
    return value


def evidence_view(store: Store, evidence_id: str) -> dict:
    """`store.resolve(evidence_id)` for the UI: kind, text, data (sql lineage ids capped, no absolute paths into the
    index directory), source path."""
    ev = store.resolve(evidence_id)
    data = relative_paths(dict(ev.data), store.index_dir)
    if ev.kind == "sql" and isinstance(data.get("lineage"), dict):
        data["lineage"] = {t: list(rids)[:LINEAGE_IDS] for t, rids in data["lineage"].items()}
    source = None
    if ev.source_id:
        try:
            source = store.get_source(ev.source_id).relpath
        except KeyError:
            source = None
    if ev.kind == "img":
        data["image_urls"] = [
            f"/api/image/{ev.source_id}/{Path(p).name}" for p in data.get("images", []) if isinstance(p, str)
        ]
    return {"id": ev.id, "kind": ev.kind, "source_id": ev.source_id, "source": source, "text": ev.text,
            "data": data}  # fmt: skip


def _version_view(s: SourceInfo) -> dict:
    return {"source_id": s.source_id, "version": s.version, "current": s.current, "superseded_at": s.superseded_at,
            "successor": s.successor, "format": s.format}  # fmt: skip


def sources_view(store: Store) -> list[dict]:
    """Every file (by relpath) with its versions, oldest first; `current` is the current version's id (None: the
    file was removed and only earlier versions are kept)."""
    files: dict[str, list] = {}
    for s in store.list_sources():
        if s.format == MEMORY_FORMAT:
            continue  # confirmed memory has its own panel (/api/memory)
        files.setdefault(s.relpath, []).append(s)
    out = []
    for rel in sorted(files):
        vs = sorted(files[rel], key=lambda s: s.version)
        cur = next((s.source_id for s in vs if s.current), None)
        out.append({"relpath": rel, "current": cur, "versions": [_version_view(s) for s in vs]})
    return out


def versions_view(store: Store, config: Config, source: str, from_version: int | None = None,
                  to_version: int | None = None) -> dict:  # fmt: skip
    """The versions of the file of `source` and the diff of two of them (default: the last two); KeyError for an
    unknown source, ValueError for versions that are not stored."""
    rel = store.get_source(source).relpath
    vs = store.versions_of(rel)
    by_v = {s.version: s for s in vs}
    out: dict[str, Any] = {"relpath": rel, "versions": [_version_view(s) for s in vs], "diff": None}
    if len(vs) < 2:
        return out
    to_v = to_version if to_version is not None else vs[-1].version
    from_v = from_version if from_version is not None else max((v for v in by_v if v < to_v), default=0)
    if from_v not in by_v or to_v not in by_v or from_v == to_v:
        raise ValueError(f"versions {from_v} and {to_v} of {rel} are not two stored versions")
    diff = get_diff(store, by_v[from_v].source_id, by_v[to_v].source_id, config)
    changes = [{**c, "old_text": c["old_text"][:CHANGE_CHARS], "new_text": c["new_text"][:CHANGE_CHARS]}
               for c in diff["changes"][:VERSION_CHANGES]]  # fmt: skip
    out["diff"] = {"from_source": diff["from_source"], "to_source": diff["to_source"], "from_version": from_v,
                   "to_version": to_v, "summary": diff["summary"], "changes": changes}  # fmt: skip
    return out


# --- errors ----------------------------------------------------------------------------------------------------
def error_info(exc: BaseException, tracer: Tracer) -> tuple[int, str]:
    """HTTP status and a redacted message for a failed question (requests are validated before the pipeline runs,
    so anything raised inside it is the server's problem, not the client's)."""
    if isinstance(exc, FileNotFoundError | IndexMismatchError):
        status = 409  # no index yet, or an index that no longer matches the store
    elif isinstance(exc, LLMError | BudgetExceeded | ConfigError):
        status = 502
    else:
        status = 500
    return status, tracer.redact(f"{type(exc).__name__}: {exc}")


def _result_parts(result: QAResult, qid: str, run_id: str) -> tuple[dict, dict]:
    """(answer event, meta event): together they are the QAResult plus `qid` and `run_id`."""
    d = result.to_dict()
    answer_keys = ("question", "answer", "claims", "abstained", "abstain_reason", "evidence")
    answer = {k: d[k] for k in answer_keys}
    meta = {"qid": qid, "run_id": run_id, **{k: v for k, v in d.items() if k not in answer_keys}}
    return answer, meta


# --- the app ---------------------------------------------------------------------------------------------------
def create_app(
    rag: Pipeline,
    *,
    runs_dir: str | Path | None = None,
    ui_dir: str | Path | None = None,
    allow_ingest: bool = False,
    allowed_hosts: Sequence[str] | None = LOCAL_HOST_HEADERS,
    allow_memory_writes: bool | None = None,
) -> FastAPI:
    """The API and UI over `rag`.

    `runs_dir` (default `config.paths.runs_dir`) is where /api/runs and /api/trace look. `allow_ingest` enables
    /api/ingest (off by default). `allow_memory_writes` enables POST and DELETE /api/memory (GET stays open); None
    (default) enables them only for a loopback-only server (every `allowed_hosts` name a loopback name), so a server
    reachable from the network never lets others write the memory unless asked to (`omnirag serve
    --allow-remote-memory`). `allowed_hosts` lists the accepted Host header names (default: the loopback names,
    which blocks DNS rebinding against a local server; IPv6 literals in brackets, e.g. "[::1]"); None accepts any.
    A pipeline with `preflight` (OmniRAG) has its keys checked first: answering and verification, plus ingestion
    with `allow_ingest` (ConfigError before the app exists).
    """
    check = getattr(rag, "preflight", None)
    proposes = callable(getattr(rag, "propose_memory", None)) and memory_active(rag.config)
    if callable(check):
        if proposes:  # the memory role too (proposals after each answer, conflict checks)
            check(answering=True, ingestion=allow_ingest, memory=True)
        else:
            check(answering=True, ingestion=allow_ingest)
    if allow_memory_writes is None:
        allow_memory_writes = allowed_hosts is not None and all(is_loopback(h.strip("[]")) for h in allowed_hosts)
    runs_root = Path(runs_dir if runs_dir is not None else rag.config.paths.runs_dir)
    ui_root = Path(ui_dir) if ui_dir is not None else UI_DIR
    run_dir = Path(rag.trace_path).parent
    run_id = rag.tracer.run_id
    ingest_lock = getattr(rag, "ingest_lock", None) or threading.Lock()  # shared with `omnirag watch` in-process
    app = FastAPI(title="OmniRAG", docs_url=None, redoc_url=None)
    app.add_middleware(SecurityHeaders)
    if allowed_hosts is not None:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))  # outermost: checked first

    def save_result(qid: str, result: QAResult) -> None:
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            payload = {"qid": qid, "run_id": run_id, **result.to_dict()}
            (run_dir / f"{qid}.json").write_text(json.dumps(payload, ensure_ascii=False, default=str), "utf-8")
        except OSError:
            pass  # the answer still reaches the client; replay then shows the trace only

    def answer(question: str, history: list[dict], mode: str, qid: str, conversation_id: str | None = None) -> QAResult:
        result = rag.answer(question, history, mode, qid=qid)
        if proposes:  # interactive entry: memory proposals from the user's turns (never inside rag.answer)
            try:
                result.memory_proposals = rag.propose_memory(question, history, qid=qid,
                                                             conversation_id=conversation_id)  # fmt: skip
            except Exception as e:  # noqa: BLE001 - e.g. BudgetExceeded: a finished answer is never lost to a proposal
                result.memory_proposals = []
                _, message = error_info(e, rag.tracer)
                with rag.tracer.for_question(qid).span("memory", "step", name="memory:failed") as span:
                    span.set_output({"proposals": [], "error": message})
        save_result(qid, result)
        return result

    # ---------------------------------------------------------------- chat
    @app.post("/api/chat")
    async def chat(req: ChatRequest):
        history = [t.model_dump() for t in req.history]
        qid = f"q-{uuid.uuid4().hex[:10]}"
        if req.stream:
            return EventStream(
                stream_answer(req.question, history, req.mode, qid, req.conversation_id),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            result = await run_in_threadpool(answer, req.question, history, req.mode, qid, req.conversation_id)
        except Exception as e:  # noqa: BLE001 - every failure becomes a JSON error with a redacted message
            status, message = error_info(e, rag.tracer)
            return JSONResponse({"detail": message}, status_code=status)
        a, m = _result_parts(result, qid, run_id)
        return {**a, **m}

    async def stream_answer(question: str, history: list[dict], mode: str, qid: str,
                            conversation_id: str | None = None) -> AsyncIterator[str]:  # fmt: skip
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def post(item: tuple[str, Any]) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                pass  # the event loop is gone (server shutting down)

        def on_record(record: dict) -> None:
            if record.get("qid") == qid:
                post(("step", span_view(record, STREAM_CHARS)))

        def work() -> None:
            try:
                post(("done", answer(question, history, mode, qid, conversation_id)))
            except Exception as e:  # noqa: BLE001 - reported to the client as an `error` event
                status, message = error_info(e, rag.tracer)
                post(("error", {"status": status, "message": message}))

        unsubscribe: Callable[[], None] = rag.tracer.subscribe(on_record)
        # a plain thread: if the client goes away, the question still finishes and is saved
        threading.Thread(target=work, name=f"omnirag-{qid}", daemon=True).start()
        try:
            while True:
                try:
                    kind, data = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_S)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if kind == "step":
                    yield sse("step", data)
                elif kind == "done":
                    a, m = _result_parts(data, qid, run_id)
                    yield sse("answer", a)
                    yield sse("meta", m)
                    return
                else:
                    yield sse("error", data)
                    return
        finally:
            unsubscribe()

    # ---------------------------------------------------------------- ingest
    @app.post("/api/ingest")
    def ingest(req: IngestRequest):
        if not allow_ingest:
            raise HTTPException(403, "ingestion through the API is disabled on this server")
        root = Path(req.path).expanduser()
        if not root.is_dir():
            raise HTTPException(400, f"not a directory on the server: {req.path}")
        if not ingest_lock.acquire(blocking=False):
            raise HTTPException(409, "an ingestion is already running")
        try:
            report = rag.ingest(root)
        except Exception as e:  # noqa: BLE001
            status, message = error_info(e, rag.tracer)
            raise HTTPException(status, message) from None
        finally:
            ingest_lock.release()
        files = [{"relpath": f.relpath, "status": f.status, "source_id": f.source_id, "reason": f.reason,
                  "warnings": f.warnings, "degraded": getattr(f, "degraded", {})} for f in report.files]  # fmt: skip
        return {"summary": report.summary(), "files": files, "warnings": list(getattr(report, "warnings", []))}

    # ---------------------------------------------------------------- info, evidence, images
    @app.get("/api/info")
    def info():
        sources: list[dict] = []
        has_index = False
        try:
            store = rag.store
            sources = [{"source_id": s.source_id, "relpath": s.relpath, "format": s.format}
                       for s in store.list_sources(archived=False) if s.format != MEMORY_FORMAT]  # fmt: skip
            has_index = True
        except (FileNotFoundError, ValueError):
            pass
        return {"run_id": run_id, "current_run": CURRENT_RUN, "index": Path(rag.index_dir).name, "has_index": has_index,
                "modes": list(MODES), "components": dict(rag.config.components), "ingest": allow_ingest,
                "sources": sources, "memory_writes": bool(allow_memory_writes)}  # fmt: skip

    @app.get("/api/sources")
    def sources():
        try:
            store = rag.store
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(409, f"no index: {e}") from None
        return {"files": sources_view(store)}

    @app.get("/api/versions/{source}")
    def versions(source: str, from_version: int | None = None, to_version: int | None = None):
        if not _SOURCE_ID.match(source):
            raise HTTPException(400, f"malformed source id: {source!r}")
        try:
            store = rag.store
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(409, f"no index: {e}") from None
        try:
            return versions_view(store, rag.config, source, from_version, to_version)
        except KeyError:
            raise HTTPException(404, f"unknown source: {source}") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    # ---------------------------------------------------------------- confirmed memory
    def memory_pipeline(write: bool = False, confirm: bool = False):
        """Listing and deleting are always allowed (the user can view and delete memories at any time); confirming
        needs `components.memory` on. Writes (confirm, delete) need a loopback server or `allow_memory_writes`."""
        if not callable(getattr(rag, "confirm_memory", None)):
            raise HTTPException(404, "this server has no memory")
        if confirm and not memory_active(rag.config):
            raise HTTPException(403, "confirmed memory is off (components.memory=false)")
        if write and not allow_memory_writes:
            raise HTTPException(403, "memory writes are disabled on a server reachable from the network "
                                     "(omnirag serve --allow-remote-memory)")  # fmt: skip

    def memory_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except MemoryRequestError as e:
            raise HTTPException(400, str(e)) from None
        except MemoryNotFound as e:
            raise HTTPException(404, f"unknown memory item: {e.args[0] if e.args else ''}") from None
        except Exception as e:  # noqa: BLE001 - a redacted message, like /api/chat
            status, message = error_info(e, rag.tracer)
            raise HTTPException(status, message) from None

    @app.get("/api/memory")
    def memory_list():
        memory_pipeline()
        return {"items": memory_call(rag.memory_items)}

    @app.post("/api/memory")
    def memory_confirm(req: MemoryRequest):
        memory_pipeline(write=True, confirm=True)
        proposal = req.model_dump(exclude={"resolution", "conflicts"})
        return memory_call(rag.confirm_memory, proposal, req.resolution, req.conflicts)

    @app.delete("/api/memory/{evidence_id}")
    def memory_delete(evidence_id: str):
        memory_pipeline(write=True)
        try:
            parse_evidence_id(evidence_id)
        except ValueError:
            raise HTTPException(400, f"malformed evidence id: {evidence_id!r}") from None
        return memory_call(rag.delete_memory, evidence_id)

    @app.get("/api/evidence/{evidence_id}")
    def evidence(evidence_id: str):
        try:
            parse_evidence_id(evidence_id)
        except ValueError:
            raise HTTPException(400, f"malformed evidence id: {evidence_id!r}") from None
        try:
            store = rag.store
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(409, f"no index: {e}") from None
        try:
            return evidence_view(store, evidence_id)
        except (KeyError, ValueError):
            raise HTTPException(404, f"evidence not found: {evidence_id}") from None

    @app.get("/api/image/{source_id}/{name}")
    def image(source_id: str, name: str):
        path = image_path(Path(rag.index_dir), source_id, name)
        if path is None:
            raise HTTPException(404, "image not found")
        return FileResponse(path, media_type=IMAGE_TYPES[path.suffix.lower()],
                            headers={"X-Content-Type-Options": "nosniff"})  # fmt: skip

    # ---------------------------------------------------------------- runs and traces
    @app.get("/api/runs")
    def runs():
        current = run_dir.resolve() if run_dir.exists() else None
        return {"current_run": CURRENT_RUN, "run_id": run_id, "runs": list_runs(runs_root, current)}

    @app.get("/api/trace/{trace_run:path}")
    def trace(trace_run: str, qid: str | None = None):
        directory = run_dir if trace_run == CURRENT_RUN else run_dir_for(runs_root, trace_run)
        trace_file = directory / "trace.jsonl" if directory is not None else None
        if trace_file is None or (trace_run != CURRENT_RUN and not trace_file.is_file()):
            raise HTTPException(404, f"no trace for run {trace_run!r}")
        if trace_file.exists() and not _inside(trace_file, directory):
            raise HTTPException(404, f"no trace for run {trace_run!r}")  # a symlink out of the run directory
        body = read_trace(trace_file, qid)
        results: list[dict] = []
        if qid is not None:  # one question's saved answer; without qid only the listing (results can be large)
            question = next((q["question"] for q in body["questions"] if q["qid"] == qid), None)
            results = saved_results(directory, qid, question)
        return {"run_id": trace_run, **body, "results": results, "result_files": result_files(directory)}

    # ---------------------------------------------------------------- UI
    @app.get("/", include_in_schema=False)
    def index():
        page = ui_root / "index.html"
        if not page.is_file():
            raise HTTPException(404, "the UI is not installed (ui/index.html is missing)")
        return FileResponse(page, headers={"Cache-Control": "no-cache"})

    if ui_root.is_dir():
        app.mount("/ui", StaticFiles(directory=ui_root), name="ui")
    return app


def is_loopback(host: str) -> bool:
    return host in LOOPBACK_HOSTS or host.startswith("127.")


__all__ = ["CSP", "CURRENT_RUN", "LOCAL_HOST_HEADERS", "Pipeline", "SecurityHeaders", "compact", "create_app",
           "evidence_view", "image_path", "is_loopback", "list_runs", "read_trace", "relative_paths", "result_files",
           "run_dir_for", "saved_results", "sources_view", "span_view", "versions_view"]  # fmt: skip
