"""Baseline 1: RAGFlow v1.0.0 through its HTTP API (stack: ops/m1_ragflow.sh, settings: `baselines.ragflow`).

RAGFlow runs with the same local Qwen and the same embedding endpoint as OmniRAG (registered by
ops/ragflow/bootstrap.py), so the comparison isolates the system design. Per corpus, `prepare` creates one dataset
(reused across repetitions and runs while the corpus files and ingest settings are unchanged), uploads every file,
parses and waits, and creates one chat assistant. A file RAGFlow rejects at upload or fails to parse is recorded as
unsupported; with `unsupported: convert` our own text conversion of it (eval/systems/text.py) is uploaded as
`<name>.txt` as well. Every result lists both. `answer` asks the chat assistant (the native completion endpoint,
which reports the model usage of the whole turn, or the OpenAI-compatible one with `reference: true`) and maps the
answer's `[ID:n]` markers to the reference chunks: claims cite RAGFlow chunk ids, and `evidence_texts` holds
id -> {doc, file, text} for every reference chunk. The stored answer and claim texts have the markers removed (the
original is `raw_answer`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import httpx

from eval.corpus_gen.util import corpus_files
from eval.sets import Question
from eval.systems.base import System, SystemOutput, empty_usage, render_prompt
from eval.systems.text import read_file_text
from omnirag.agent.loop import clean_text
from omnirag.answer import Claim, parse_abstention, split_claims
from omnirag.config import ConfigError, RagflowSettings
from omnirag.trace import Tracer

AGENTIC_LEVEL = 5  # RAGFlow v1.0.0: the reasoning level that runs the smart-reasoning agent; others run naive
DONE = frozenset({"COMPLETED", "DONE"})
FAILED = frozenset({"FAILED", "FAIL", "STOPPED", "CANCEL", "CANCELED", "CANCELLED"})
_UNSUPPORTED_MSG = re.compile(r"not (?:been )?supported|unsupported", re.IGNORECASE)

# Citation markers: [ID:3], [ID: 3], 【ID:3】, [ID:3, ID:4], [ID:3, 4]; RAGFlow 0.x wrote ##3$$. The parenthesis form
# (ID:3) counts only when every number in it is a returned reference (prose such as "(ID: 2024)" stays prose).
_CITE_GROUP = re.compile(r"[\[【]\s*ID\s*[:：]\s*\d+(?:\s*[,，;]\s*(?:ID\s*[:：]\s*)?\d+)*\s*[\]】]")
_PAREN_GROUP = re.compile(r"[(（]\s*ID\s*[:：]\s*\d+(?:\s*[,，;]\s*(?:ID\s*[:：]\s*)?\d+)*\s*[)）]")
_LEGACY = re.compile(r"##(\d+)\$\$")
_ENCODED = re.compile(r"chunk:ragflowref:c(\d+)")
_MARKER = re.compile(r"[ \t]*\[chunk:ragflowref:c\d+\]")
_CONTEXT_ERROR = re.compile(
    r"context[ _-]?(?:length|window)|maximum context|max_model_len|too many tokens|prompt is too long|"
    r"input (?:tokens|length) exceed",
    re.IGNORECASE,
)


class RagflowError(Exception):
    """A RAGFlow API call failed (HTTP error, non-zero `code`, malformed reply)."""


def _encode(text: str, refs: Iterable[int] = ()) -> str:
    """Citation markers as well-formed evidence ids (`[chunk:ragflowref:cn]`) for the shared claim splitter; `refs`
    are the reference indices returned (they decide whether a parenthesis group is a marker)."""
    valid = set(refs)

    def enc(m: re.Match) -> str:
        return " ".join(f"[chunk:ragflowref:c{n}]" for n in re.findall(r"\d+", m.group(0)))

    def paren(m: re.Match) -> str:
        nums = [int(n) for n in re.findall(r"\d+", m.group(0))]
        return enc(m) if all(n in valid for n in nums) else m.group(0)

    text = _LEGACY.sub(lambda m: f"[chunk:ragflowref:c{m.group(1)}]", text)
    return _PAREN_GROUP.sub(paren, _CITE_GROUP.sub(enc, text))


def marker_indices(text: str, refs: Iterable[int] = ()) -> list[int]:
    """The reference indices the answer cites, in order of first appearance."""
    return list(dict.fromkeys(int(n) for n in _ENCODED.findall(_encode(text, refs))))


def strip_markers(text: str, refs: Iterable[int] = ()) -> str:
    """`text` without its citation markers (and the space before each). The scorer's number extraction reads the
    answer and would take the n of `[ID:n]` for a value; the ids live on the claims, the original in `raw_answer`."""
    return _MARKER.sub("", _encode(text, refs))


def claims_with_refs(text: str, ref_ids: dict[int, str]) -> list[Claim]:
    """Claims of `text` (markers removed from their text, see strip_markers); each cites the RAGFlow chunk ids its
    markers point to (`ragflow_ref:<n>` for a marker with no reference chunk, which stays unresolvable downstream)."""
    claims = split_claims(_encode(text, ref_ids))
    for c in claims:
        c.text = _MARKER.sub("", c.text)
        ids = [int(m.group(1)) for i in c.evidence_ids if (m := _ENCODED.fullmatch(i))]
        c.evidence_ids = list(dict.fromkeys(ref_ids.get(n, f"ragflow_ref:{n}") for n in ids))
    return claims


def reference_chunks(ref: Any) -> dict[int, dict]:
    """Marker index -> chunk dict, from the chat endpoint's list or the agent endpoint's {"chunks": {...}}."""
    if isinstance(ref, dict):
        ref = ref.get("chunks", {})
    if isinstance(ref, list):
        return {i: c for i, c in enumerate(ref) if isinstance(c, dict)}
    if isinstance(ref, dict):
        return {int(k): c for k, c in ref.items() if str(k).isdigit() and isinstance(c, dict)}
    return {}


def doc_state(doc: dict) -> str:
    """done | failed | pending for one document of the list endpoint (`ingestion_status`, or the older `run`)."""
    status = str(doc.get("ingestion_status") or doc.get("run") or "").upper()
    if status in DONE:
        return "done"
    progress = doc.get("progress")
    if status in FAILED or (isinstance(progress, int | float) and progress < 0):
        return "failed"
    return "pending"


def needs_parse(doc: dict) -> bool:
    """A document whose parsing was never started (no ingestion task)."""
    return str(doc.get("ingestion_status") or doc.get("run") or "UNSTART").upper() == "UNSTART"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


@contextmanager
def ingest_lock(path: Path, wait_s: float, poll_s: float) -> Iterator[None]:
    """Exclusive "ingesting" marker for one dataset name (a file created with O_EXCL beside the ingest reports).
    Another run's live lock is waited for up to `wait_s`, then RagflowError; a lock left by a dead process on this
    host is removed. The holder never deletes anything, so a waiting run cannot destroy an ingest in progress."""
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_s
    while True:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            break
        except FileExistsError:
            try:
                holder = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                holder = {}  # being written right now, or unreadable: treat as live
            pid, host = holder.get("pid"), holder.get("host")
            if isinstance(pid, int) and host == socket.gethostname() and not _pid_alive(pid):
                path.unlink(missing_ok=True)  # stale: its process is gone
                continue
            if time.monotonic() > deadline:
                raise RagflowError(
                    f"dataset is being ingested by another run (pid {pid} on {host}, since {holder.get('started')}); "
                    f"waited {wait_s:.0f} s. Rerun when it has finished, or delete {path} if that run is gone"
                ) from None
            time.sleep(poll_s)
    with os.fdopen(fd, "w") as fh:
        json.dump({"pid": os.getpid(), "host": socket.gethostname(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, fh)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def flat_name(rel: str) -> str:
    """Upload name of a corpus file: its relative path with `/` as `__` (RAGFlow keeps only a file name)."""
    return rel.replace("/", "__")


class RagflowClient:
    """The few RAGFlow v1.0.0 endpoints the baseline uses. Every reply is the envelope {code, message, data}."""

    def __init__(self, base_url: str, api_key: str, timeout: float, transport: httpx.BaseTransport | None = None):
        self.http = httpx.Client(base_url=base_url.rstrip("/"), headers={"Authorization": f"Bearer {api_key}"},
                                 timeout=timeout, transport=transport)  # fmt: skip

    def call(self, method: str, path: str, *, ok_codes: tuple[int, ...] = (0,), **kw: Any) -> dict:
        try:
            resp = self.http.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise RagflowError(f"{method} {path}: {type(exc).__name__}: {exc}") from exc
        try:
            body = resp.json()
        except ValueError:
            raise RagflowError(f"{method} {path}: HTTP {resp.status_code}, not JSON: {resp.text[:200]}") from None
        if not isinstance(body, dict):
            raise RagflowError(f"{method} {path}: HTTP {resp.status_code}, unexpected reply {str(body)[:200]}")
        if "code" in body and body.get("code") not in ok_codes:
            raise RagflowError(f"{method} {path}: code {body.get('code')}: {body.get('message')}")
        if resp.status_code >= 400 and "choices" not in body:
            raise RagflowError(f"{method} {path}: HTTP {resp.status_code}: {str(body)[:200]}")
        return body

    def health(self) -> dict:
        return self.call("GET", "/api/v1/system/healthz")

    @staticmethod
    def _items(data: Any, *keys: str) -> list[dict]:
        if isinstance(data, dict):
            for k in keys:
                if isinstance(data.get(k), list):
                    return data[k]
            return []
        return data if isinstance(data, list) else []

    def find_dataset(self, name: str) -> dict | None:
        body = self.call("GET", "/api/v1/datasets", params={"name": name, "page": 1, "page_size": 100},
                         ok_codes=(0, 102, 108))  # fmt: skip
        found = [d for d in self._items(body.get("data"), "datasets", "items") if d.get("name") == name]
        return found[0] if found else None

    def create_dataset(self, body: dict) -> dict:
        return self.call("POST", "/api/v1/datasets", json=body)["data"]

    def delete_dataset(self, dataset_id: str) -> None:
        self.call("DELETE", "/api/v1/datasets", json={"ids": [dataset_id]})

    def upload(self, dataset_id: str, name: str, content: bytes) -> tuple[dict | None, str | None]:
        """(document, None) on success; (None, message) when RAGFlow rejects the file type."""
        try:
            body = self.call("POST", f"/api/v1/datasets/{dataset_id}/documents",
                             files={"file": (name, content, "application/octet-stream")})  # fmt: skip
        except RagflowError as exc:
            if _UNSUPPORTED_MSG.search(str(exc)):
                return None, str(exc).split(": code ", 1)[-1]
            raise
        docs = self._items(body.get("data"), "docs")
        if not docs:
            raise RagflowError(f"upload {name}: no document in the reply")
        return docs[0], None

    def documents(self, dataset_id: str) -> list[dict]:
        out: list[dict] = []
        page = 1
        while True:
            body = self.call("GET", f"/api/v1/datasets/{dataset_id}/documents", params={"page": page, "page_size": 100})
            data = body.get("data") or {}
            docs = self._items(data, "docs")
            out += docs
            total = data.get("total") if isinstance(data, dict) else None
            if len(docs) < 100 or (isinstance(total, int) and len(out) >= total):
                return out
            page += 1

    def parse(self, dataset_id: str, document_ids: list[str]) -> None:
        self.call("POST", f"/api/v1/datasets/{dataset_id}/chunks", json={"document_ids": document_ids})

    def find_chat(self, name: str) -> dict | None:
        body = self.call("GET", "/api/v1/chats", params={"name": name, "page": 1, "page_size": 100},
                         ok_codes=(0, 102, 108))  # fmt: skip
        found = [c for c in self._items(body.get("data"), "chats", "items") if c.get("name") == name]
        return found[0] if found else None

    def create_chat(self, body: dict) -> dict:
        return self.call("POST", "/api/v1/chats", json=body)["data"]

    def update_chat(self, chat_id: str, body: dict) -> None:
        self.call("PUT", f"/api/v1/chats/{chat_id}", json=body)

    def agentic_defaults(self, chat_id: str) -> str:
        """RAGFlow's own agentic template text (the smart-reasoning defaults, before any override)."""
        data = self.call("GET", f"/api/v1/chats/{chat_id}/agentic-rag").get("data") or {}
        content = ((data.get("defaults") or {}).get("content")) if isinstance(data, dict) else None
        if not content:
            raise RagflowError("agentic-rag settings have no default template content")
        return content

    def complete(self, chat_id: str, body: dict, timeout: float) -> dict:
        """The OpenAI-compatible endpoint: {choices: [{message: {content, reference: [chunk, ...]}}], usage}."""
        return self.call("POST", f"/api/v1/openai/{chat_id}/chat/completions", json=body, timeout=timeout)

    def converse(self, body: dict, timeout: float) -> dict:
        """The native endpoint: {code, data: {answer, reference: {chunks: [...]}, usage, elapsed_ms}}."""
        return self.call("POST", "/api/v1/chat/completions", json=body, timeout=timeout).get("data") or {}


def _sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


class RagflowSystem(System):
    """RAGFlow over one dataset per corpus. `mode` is the system: `naive` (system name `ragflow`, Baseline 1, RAGFlow's
    default: retrieve then answer) or `agentic` (system name `ragflow_agentic`: the Agentic thinking mode, reasoning
    level 5, a secondary row). Both share the datasets; each mode has its own chat assistant."""

    name = "ragflow"
    roles = ("answer",)  # RAGFlow calls the local answer model itself (registered as its chat model)

    def __init__(self, config: Any, run_dir: str | Path, index_root: str | Path | None = None, *,
                 mode: Literal["naive", "agentic"] = "naive",
                 transport: httpx.BaseTransport | None = None) -> None:  # fmt: skip
        if mode not in ("naive", "agentic"):
            raise ValueError(f"RAGFlow mode must be naive or agentic, got {mode!r}")
        self.mode = mode
        self.name = "ragflow_agentic" if mode == "agentic" else "ragflow"
        self.config = config
        self.s: RagflowSettings = config.baselines.ragflow
        self.run_dir = Path(run_dir)
        self.cache_dir = Path(index_root) / "ragflow" if index_root is not None else self.run_dir / "ragflow"
        self.tracer = Tracer(self.run_dir, self.run_dir.name, keep_records=config.trace.keep_records)
        self.trace_path = str(self.run_dir / "trace.jsonl")
        key = os.environ.get(self.s.api_key_env)
        if not key:
            raise ConfigError(f"environment variable {self.s.api_key_env} (RAGFlow API key) is not set")
        self.tracer.add_secret(key)
        for secret in serve_keys(config):
            self.tracer.add_secret(secret)  # the model key RAGFlow holds; never in a result or trace
        if config.agent.thinking is not None and not self.s.allow_thinking_mismatch:
            raise ConfigError(
                f"agent.thinking={config.agent.thinking} cannot be matched by RAGFlow (it sends enable_thinking only "
                f"for model names containing 'qwen3'; ours is {self.s.chat_model.split('@')[0]!r}). Serve a second "
                "--served-model-name containing 'qwen3' and register it (ops/ragflow/README.md), or set "
                "baselines.ragflow.allow_thinking_mismatch=true to run with the model default"
            )
        self.client = RagflowClient(self.s.base_url, key, self.s.request_timeout_s, transport=transport)
        health = self.client.health()  # an unreachable stack fails the run loudly instead of failing every corpus
        if health.get("status") not in (None, "ok"):
            raise RagflowError(f"RAGFlow is not healthy: {health}")
        self._corpora: dict[str, dict] = {}

    # ------------------------------------------------------------------------------------------- ingestion
    def ingest_settings(self) -> dict:
        s = self.s
        return {"parser_id": s.parser_id, "embedding_model": s.embedding_model, "language": s.language,
                "unsupported": s.unsupported}  # fmt: skip

    def dataset_name(self, corpus: str, files: list[tuple[str, Path]]) -> str:
        content = [[rel, _sha(p.read_bytes())] for rel, p in files]
        digest = _sha(json.dumps({"settings": self.ingest_settings(), "files": content}, sort_keys=True))
        return f"{self.s.dataset_prefix}_{corpus}_{self.s.unsupported}_{digest[:10]}"

    def prepare(self, corpus_dir: Path) -> None:
        corpus_dir = Path(corpus_dir)
        corpus = corpus_dir.parent.name
        files = [(p.relative_to(corpus_dir).as_posix(), p) for p in corpus_files(corpus_dir)]
        name = self.dataset_name(corpus, files)
        report_path = self.cache_dir / f"{name}.json"
        with self.tracer.span("prepare", "step", name="ragflow", input={"corpus": corpus, "dataset": name}) as span:
            try:
                report = self._complete_report(name, report_path)
                if report is None:
                    lock = self.cache_dir / f"{name}.ingesting"
                    with ingest_lock(lock, self.s.parse_timeout_s, self.s.poll_interval_s):
                        report = self._complete_report(name, report_path)  # another run may have finished it
                        if report is None:
                            report = self._ingest(name, corpus, files, report_path)
                report["chat_id"], report["agentic_template_sha"] = self._ensure_chat(name, report["dataset_id"])
            except RagflowError as exc:
                raise RagflowError(self.tracer.redact(str(exc))) from None
            span.set_output({k: report[k] for k in ("dataset_id", "chat_id", "counts")})
        self._corpora[corpus] = report

    @staticmethod
    def _read_report(path: Path) -> dict:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return report if isinstance(report, dict) else {}

    def _complete_report(self, name: str, path: Path) -> dict | None:
        """The report of a finished ingestion whose dataset still exists, else None. Nothing is ever deleted: an
        unfinished dataset is resumed by `_ingest`."""
        report = self._read_report(path)
        if not report.get("complete"):
            return None
        existing = self.client.find_dataset(name)
        if existing is None or existing.get("id") != report.get("dataset_id"):
            return None
        report["reused"] = True
        return report

    def _ingest(self, name: str, corpus: str, files: list[tuple[str, Path]], report_path: Path) -> dict:
        """Create the dataset, or resume an unfinished one (after a crash or a parse timeout): files already in it are
        neither uploaded again nor re-parsed while their parsing runs; only missing files are uploaded and only
        never-started documents are parsed."""
        s = self.s
        t0 = time.perf_counter()
        existing = self.client.find_dataset(name)
        if existing is None:
            existing = self.client.create_dataset({"name": name, "parse_type": 1, "parser_id": s.parser_id,
                                                   "language": s.language, "embedding_model": s.embedding_model})  # fmt: skip
        dataset_id = existing["id"]
        prior = self._read_report(report_path)
        prior_rejected = ({u["file"]: u for u in prior.get("unsupported", []) if u.get("stage") == "upload"}
                          if prior.get("dataset_id") == dataset_id else {})  # fmt: skip
        originals = {flat_name(rel): rel for rel, _ in files}
        conversions = {flat_name(rel) + ".txt": rel for rel, _ in files}
        docs: dict[str, dict] = {}  # document id -> {file, name, converted}
        present: set[str] = set()
        for d in self.client.documents(dataset_id):
            dname = str(d.get("name") or "")
            if dname in originals:
                docs[d["id"]] = {"file": originals[dname], "name": dname, "converted": False}
            elif dname in conversions:
                docs[d["id"]] = {"file": conversions[dname], "name": dname, "converted": True}
            present.add(dname)
        unsupported: list[dict] = []
        for rel, path in files:
            if flat_name(rel) in present:
                continue
            if rel in prior_rejected:
                unsupported.append(prior_rejected[rel])
                continue
            doc, reason = self.client.upload(dataset_id, flat_name(rel), path.read_bytes())
            if doc is None:
                unsupported.append({"file": rel, "stage": "upload", "reason": reason})
            else:
                docs[doc["id"]] = {"file": rel, "name": doc.get("name") or flat_name(rel), "converted": False}
        partial = {"dataset": name, "dataset_id": dataset_id, "complete": False, "unsupported": unsupported}
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(partial, indent=1), encoding="utf-8")  # upload rejections survive a resume
        states = self._parse_and_wait(dataset_id, [i for i, d in docs.items() if not d["converted"]])
        for doc_id, st in states.items():
            if st["state"] == "failed":
                unsupported.append({"file": docs[doc_id]["file"], "stage": "parse", "reason": st["message"]})
        converted: list[dict] = []
        if s.unsupported == "convert" and unsupported:
            have = {d["file"]: i for i, d in docs.items() if d["converted"]}
            by_rel = dict(files)
            for u in unsupported:
                rel = u["file"]
                if rel in have:
                    continue
                try:
                    text, _ = read_file_text(by_rel[rel])
                except Exception as exc:  # noqa: BLE001 - our converter has no reader for it either
                    converted.append({"file": rel, "ok": False, "reason": f"{type(exc).__name__}: {str(exc)[:200]}"})
                    continue
                if not text.strip():
                    converted.append({"file": rel, "ok": False, "reason": "no text"})
                    continue
                doc, reason = self.client.upload(dataset_id, flat_name(rel) + ".txt", text.encode("utf-8"))
                if doc is None:
                    converted.append({"file": rel, "ok": False, "reason": reason})
                    continue
                docs[doc["id"]] = {"file": rel, "name": doc.get("name") or flat_name(rel) + ".txt", "converted": True}
            conv_ids = [i for i, d in docs.items() if d["converted"]]
            conv_states = self._parse_and_wait(dataset_id, conv_ids)
            for doc_id in conv_ids:
                st = conv_states[doc_id]
                ok = st["state"] == "done"
                converted.append({"file": docs[doc_id]["file"], "ok": ok, "chunks": st["chunks"],
                                  **({} if ok else {"reason": st["message"]})})  # fmt: skip
            states.update(conv_states)
        for doc_id, st in states.items():
            docs[doc_id].update(state=st["state"], chunks=st["chunks"])
        report = {
            "dataset": name, "dataset_id": dataset_id, "corpus": corpus, "complete": True, "reused": False,
            "settings": self.ingest_settings(), "documents": docs, "unsupported": unsupported, "converted": converted,
            "formats": format_table(files, docs, unsupported), "counts": counts(files, docs, unsupported, converted),
            "ingest_s": round(time.perf_counter() - t0, 1),
        }  # fmt: skip
        report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        return report

    def _parse_and_wait(self, dataset_id: str, doc_ids: list[str]) -> dict[str, dict]:
        """Parse `doc_ids` and wait until each is done or failed: id -> {state, chunks, message}."""
        if not doc_ids:
            return {}
        wanted = set(doc_ids)
        start = [d["id"] for d in self.client.documents(dataset_id) if d.get("id") in wanted and needs_parse(d)]
        if start:
            self.client.parse(dataset_id, start)  # documents already parsing (a resumed ingest) are only waited for
        deadline = time.monotonic() + self.s.parse_timeout_s
        while True:
            current = {d["id"]: d for d in self.client.documents(dataset_id) if d.get("id") in wanted}
            states = {
                i: {"state": doc_state(d), "chunks": int(d.get("chunk_count") or 0),
                    "message": str(d.get("progress_msg") or (d.get("latest_ingestion_event") or {}).get("message")
                                   or "")[-300:]}
                for i, d in current.items()
            }  # fmt: skip
            pending = [i for i in doc_ids if states.get(i, {}).get("state", "pending") == "pending"]
            if not pending:
                return states
            if time.monotonic() > deadline:
                raise RagflowError(f"parsing not finished after {self.s.parse_timeout_s:.0f} s: {len(pending)} of "
                                   f"{len(doc_ids)} documents pending (the dataset is kept; a rerun resumes "
                                   "waiting)")  # fmt: skip
            time.sleep(self.s.poll_interval_s)

    # ------------------------------------------------------------------------------------------- chat assistant
    def chat_body(self, name: str, dataset_id: str, agentic_content: str | None = None) -> dict:
        s = self.s
        llm_setting: dict[str, Any] = {
            "temperature": s.temperature,
            "top_p": s.top_p,
            "presence_penalty": s.presence_penalty,
            "frequency_penalty": s.frequency_penalty,
        }
        if self.config.agent.max_tokens is not None:
            llm_setting["max_tokens"] = self.config.agent.max_tokens
        if self.config.agent.thinking is not None:
            llm_setting["thinking"] = self.config.agent.thinking
        prompt_config: dict[str, Any] = {
            "system": render_prompt(s.naive_prompt), "parameters": [{"key": "knowledge", "optional": False}],
            "empty_response": s.empty_response, "prologue": "", "quote": True, "refine_multiturn": False,
            "reasoning": AGENTIC_LEVEL if self.mode == "agentic" else 0,
        }  # fmt: skip
        if agentic_content is not None:
            prompt_config["agentic_rag"] = {"content": agentic_content}
        return {"name": name, "dataset_ids": [dataset_id], "llm_id": s.chat_model, "llm_setting": llm_setting,
                "prompt_config": prompt_config, "similarity_threshold": s.similarity_threshold,
                "keywords_similarity_weight": s.keywords_similarity_weight, "top_n": s.top_n, "top_k": s.top_k,
                "rerank_id": ""}  # fmt: skip

    def _ensure_chat(self, dataset_name: str, dataset_id: str) -> tuple[str, str | None]:
        """(chat id, sha of the agentic template in use). The assistant is (re)configured from the config every time:
        PUT replaces its whole configuration. In agentic mode RAGFlow's own template gets `agentic_rules` appended."""
        name = f"{dataset_name}_{self.mode}"
        existing = self.client.find_chat(name)
        body = self.chat_body(name, dataset_id)
        if existing is None:
            chat_id = self.client.create_chat(body)["id"]
        else:
            chat_id = existing["id"]
            self.client.update_chat(chat_id, body)
        if self.mode != "agentic":
            return chat_id, None
        content = self.client.agentic_defaults(chat_id) + render_prompt(self.s.agentic_rules)
        self.client.update_chat(chat_id, self.chat_body(name, dataset_id, content))
        return chat_id, _sha(content)[:12]

    # ------------------------------------------------------------------------------------------- answering
    def answer(self, q: Question) -> SystemOutput:
        t0 = time.perf_counter()
        tracer = self.tracer.for_question(q.id)
        report = self._corpora[q.corpus]
        base = {"ragflow": {"dataset_id": report["dataset_id"], "chat_id": report["chat_id"], "mode": self.mode,
                            "unsupported_mode": self.s.unsupported},
                "unsupported_files": report["unsupported"], "converted_files": report["converted"]}  # fmt: skip
        messages = [{"role": "user", "content": q.question}]
        try:
            with tracer.span("answer", "step", name=self.name, input={"question": q.question}) as span:
                if self.s.endpoint == "native":
                    body: dict[str, Any] = {"chat_id": report["chat_id"], "messages": messages, "stream": False,
                                            "store_history_messages": False}  # fmt: skip
                    data = self.client.converse(body, self.s.request_timeout_s)
                    raw, ref, u = str(data.get("answer") or ""), data.get("reference"), data.get("usage") or {}
                else:
                    body = {"model": "model", "messages": messages, "stream": False, "extra_body": {"reference": True},
                            "temperature": self.s.temperature, "top_p": self.s.top_p}  # fmt: skip
                    if self.mode == "agentic":
                        body["reasoning"] = AGENTIC_LEVEL
                    resp = self.client.complete(report["chat_id"], body, self.s.request_timeout_s)
                    msg = ((resp.get("choices") or [{}])[0] or {}).get("message") or {}
                    raw, ref, u = str(msg.get("content") or ""), msg.get("reference"), resp.get("usage") or {}
                span.set_output({"answer": raw, "references": len(reference_chunks(ref)), "usage": u})
        except RagflowError as exc:
            return self._failed(str(exc), tracer, round(time.perf_counter() - t0, 3), base)
        latency = round(time.perf_counter() - t0, 3)
        text = clean_text(raw)
        if text.startswith("**ERROR**"):
            return self._failed(text[:500], tracer, latency, base)
        refs = reference_chunks(ref)
        details = {**base, **self.evidence_details(text, refs)}
        # agentic mode returns only the chunks the answer cites: an answer that cites nothing comes back without the
        # context it was written from (not "nothing retrieved"); in naive mode the reference is the whole retrieval
        details["context_captured"] = bool(refs) or self.mode == "naive"
        ref_ids = {n: str(c.get("id")) for n, c in refs.items() if c.get("id")}
        claims = claims_with_refs(text, ref_ids)
        text = strip_markers(text, refs)
        abstained, reason = parse_abstention(text)
        usage = {**empty_usage(), "prompt_tokens": int(u.get("prompt_tokens") or 0),
                 "completion_tokens": int(u.get("completion_tokens") or 0), "gpu_s": latency}  # fmt: skip
        details["usage_note"] = (
            "tokens: the model usage RAGFlow recorded for the turn (all agent steps)" if self.s.endpoint == "native"
            else "tokens: RAGFlow's tokenizer over the question and the answer only, not the model calls"
        ) + "; gpu_s: the request's wall clock (retrieval included), an upper bound"  # fmt: skip
        if raw.strip() != text:
            details["raw_answer"] = raw
        return SystemOutput(
            answer=text,
            claims=[{"text": c.text, "evidence_ids": c.evidence_ids, "status": c.status} for c in claims],
            abstained=abstained,
            abstain_reason=reason,
            evidence_ids=list(dict.fromkeys(i for c in claims for i in c.evidence_ids)),
            usage=usage,
            latency_s=latency,
            trace_path=self.trace_path,
            details=details,
        )

    def _failed(self, message: str, tracer: Tracer, latency: float, details: dict) -> SystemOutput:
        """An error result; a context-length failure is `context_overflow` (deterministic, never retried)."""
        message = tracer.redact(message)
        kind = "context_overflow" if _CONTEXT_ERROR.search(message) else "RagflowError"
        return SystemOutput(answer="", error=f"{kind}: {message}", latency_s=latency, trace_path=self.trace_path,
                            details=details)  # fmt: skip

    def evidence_details(self, text: str, refs: dict[int, dict]) -> dict:
        """`evidence_texts` (chunk id -> doc, file, text, cited) for every reference chunk, `retrieved`, and the
        markers that point to no reference chunk."""
        report_docs = {}
        for report in self._corpora.values():
            report_docs.update(report["documents"])
        cited_idx = marker_indices(text, refs)
        evidence: dict[str, dict] = {}
        retrieved: list[dict] = []
        for n, c in sorted(refs.items()):
            cid = str(c.get("id") or f"ragflow_ref:{n}")
            doc = report_docs.get(str(c.get("document_id") or ""), {})
            rel = doc.get("file") or str(c.get("document_name") or "").replace("__", "/").removesuffix(".txt") or None
            evidence[cid] = {"ref": n, "doc": c.get("document_name"), "document_id": c.get("document_id"), "file": rel,
                             "text": str(c.get("content") or ""), "cited": n in cited_idx,
                             "converted": bool(doc.get("converted"))}  # fmt: skip
            retrieved.append({"chunk_id": cid, "relpath": rel, "score": c.get("similarity"), "cited": n in cited_idx})
        return {"evidence_texts": evidence, "retrieved": retrieved,
                "unresolved_markers": [n for n in cited_idx if n not in refs]}  # fmt: skip

    # ------------------------------------------------------------------------------------------- manifest
    def manifest_info(self) -> dict[str, Any]:
        return {
            "ragflow": {
                "base_url": self.s.base_url, "mode": self.mode, "unsupported": self.s.unsupported,
                "chat_model": self.s.chat_model, "embedding_model": self.s.embedding_model,
                "thinking_parity": self.config.agent.thinking is None,  # RAGFlow cannot pass enable_thinking here
                "allow_thinking_mismatch": self.s.allow_thinking_mismatch, "endpoint": self.s.endpoint,
                "corpora": {c: {k: r.get(k) for k in ("dataset", "dataset_id", "chat_id", "reused", "counts", "formats",
                                                       "unsupported", "converted", "agentic_template_sha", "ingest_s")}
                            for c, r in self._corpora.items()},
            }
        }  # fmt: skip


def serve_keys(config: Any) -> list[str]:
    """The local answer model's key as this machine knows it (the endpoint's env var, ~/fp/.local_key), for redaction."""
    keys: list[str] = []
    try:
        name, _ = config.endpoint_for("answer")
        keys.append(config.api_key(name))
    except (ConfigError, KeyError):
        pass
    try:
        keys.append((Path.home() / "fp" / ".local_key").read_text(encoding="utf-8").strip())
    except OSError:
        pass
    return [k for k in keys if k and k != "EMPTY"]


def format_table(files: list[tuple[str, Path]], docs: dict[str, dict], unsupported: list[dict]) -> dict[str, dict]:
    """Per file suffix: files, rejected at upload, failed parsing, parsed (with chunks), parsed but empty."""
    table: dict[str, dict] = {}
    rejected = {u["file"] for u in unsupported if u["stage"] == "upload"}
    originals = {d["file"]: d for d in docs.values() if not d["converted"]}
    for rel, _ in files:
        row = table.setdefault(Path(rel).suffix.lower().lstrip(".") or "(none)",
                               {"files": 0, "rejected": 0, "failed": 0, "parsed": 0, "empty": 0})  # fmt: skip
        row["files"] += 1
        d = originals.get(rel)
        if rel in rejected or d is None:
            row["rejected"] += 1
        elif d.get("state") == "failed":
            row["failed"] += 1
        elif d.get("chunks"):
            row["parsed"] += 1
        else:
            row["empty"] += 1
    return table


def counts(files: list, docs: dict[str, dict], unsupported: list[dict], converted: list[dict]) -> dict[str, int]:
    return {
        "files": len(files),
        "unsupported": len(unsupported),
        "converted": sum(1 for c in converted if c.get("ok")),
        "documents": len(docs),
        "chunks": sum(int(d.get("chunks") or 0) for d in docs.values()),
    }
