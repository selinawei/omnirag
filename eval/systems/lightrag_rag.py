"""LightRAG baseline (extra `lightrag`, pip lightrag-hku): graph RAG over the same local model and embeddings.

Ingest: the readable corpus files (the same text extraction as the BM25 baseline, eval/systems/text.py) are inserted
as one LightRAG document each (`ainsert`, LightRAG's fixed-token chunking, entity/relation extraction with one
gleaning pass, its default local file storages: JSON KV, NanoVectorDB, NetworkX). The index lives under
`<index_root>/lightrag/<workspace>` with one workspace per corpus content and settings, so a corpus is indexed once
and reused by every question, repetition and label. A document LightRAG failed to process (a model error during
extraction) is deleted and inserted again on the next preparation; preparation fails until every document is
processed. Extraction makes many model calls (about two per chunk); their tokens and time are recorded per corpus
(manifest `lightrag.corpora.<c>.ingest`).

Query: `aquery_llm(question, QueryParam(mode=hybrid))` with LightRAG's default retrieval and context budgets; the
answer-format rules are its `user_prompt` (the "Additional Instructions" of its answer prompt); no reranker is
configured, so reranking is off. LightRAG's "no context" reply is an abstention.

Model calls go through OmniRAG's LLM client (eval/systems/framework.py): LightRAG's `llm_model_func` sends the system
prompt, history and prompt unchanged to the `answer` role (temperature 0, `agent.max_tokens`; `response_format`
passed through for its JSON keyword extraction). Thinking: extraction at ingest uses `baselines.lightrag.
ingest_thinking` (off: structured output), the query calls use `agent.thinking` like the other baselines. Calls run
on one asyncio loop thread per process (LightRAG's storages and locks are bound to the loop that made them); a
question's calls are attributed to it by its text (LightRAG's keyword and answer prompts contain the question
verbatim; calls that match no question in flight are counted as unattributed in the manifest). Embedding calls at
query time are traced but not part of a question's usage.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from eval.sets import Question
from eval.systems.base import SystemOutput, render_prompt
from eval.systems.framework import FrameworkSystem, QuestionCalls, classify, content_key, missing_extra, sha
from eval.systems.text import corpus_texts
from omnirag.agent.loop import clean_text, thinking_body
from omnirag.answer import parse_abstention, split_claims
from omnirag.llm.client import thinking_kwargs

EVIDENCE_CHARS = 2000
_REF = re.compile(r"\[(\d+)\]")

_LOOP_LOCK = threading.Lock()
_LOOP: asyncio.AbstractEventLoop | None = None
# workspace dir -> (LightRAG, Router): LightRAG keeps process-wide shared storage per workspace, so a workspace is
# opened once per process and later systems (another repetition) reuse it through the router
_RAGS: dict[str, tuple[Any, Router]] = {}


class Router:
    """The model functions given to a LightRAG instance; they call the system that currently owns the instance.
    They are closures, not bound methods: LightRAG deep-copies its configuration (functions are copied as is)."""

    def __init__(self, owner: LightRAGSystem) -> None:
        self.owner = owner
        router = self

        async def llm(prompt: str, system_prompt: str | None = None, history_messages: list | None = None,
                      **kw: Any) -> str:  # fmt: skip
            return await router.owner.lr_chat(prompt, system_prompt, history_messages, kw)

        async def embed(texts: list[str], context: str | None = None, **kw: Any) -> Any:
            return await router.owner.lr_embed(list(texts), query=context == "query")

        self.llm = llm
        self.embed = embed


def event_loop() -> asyncio.AbstractEventLoop:
    """The process's LightRAG loop (a daemon thread running forever)."""
    global _LOOP
    with _LOOP_LOCK:
        if _LOOP is None or _LOOP.is_closed():
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, name="lightrag-loop", daemon=True).start()
            _LOOP = loop
        return _LOOP


def run(coro: Any) -> Any:
    """Run a coroutine on the LightRAG loop from any thread and wait for it."""
    return asyncio.run_coroutine_threadsafe(coro, event_loop()).result()


def _lightrag() -> Any:
    os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")  # LightRAG loads ./.env at import: never read our secrets
    try:
        import lightrag
    except ImportError:
        raise missing_extra("lightrag-hku", "lightrag") from None
    logging.getLogger("lightrag").setLevel(logging.WARNING)
    return lightrag


def _status(rec: Any) -> tuple[str, str | None]:
    status = getattr(rec, "status", None) if not isinstance(rec, dict) else rec.get("status")
    error = getattr(rec, "error_msg", None) if not isinstance(rec, dict) else rec.get("error_msg")
    return str(getattr(status, "value", status)), error


def flat_path(rel: str) -> str:
    """LightRAG treats two documents with the same file name as duplicates: the relpath with `/` as `__`."""
    return rel.replace("/", "__")


class LightRAGSystem(FrameworkSystem):
    name = "lightrag"

    def __init__(self, config: Any, run_dir: str | Path, index_root: str | Path | None = None, *,
                 tokenizer: Any = None, **kw: Any) -> None:  # fmt: skip
        super().__init__(config, run_dir, index_root, **kw)
        self.lightrag = _lightrag()
        self.s = config.baselines.lightrag
        self.tokenizer = tokenizer  # None: LightRAG's default (tiktoken gpt-4o-mini; tests pass an offline one)
        self.rules = render_prompt(self.s.answer_rules)
        self.cache_dir = self.index_root / "lightrag"
        self._lock = threading.Lock()
        self._inflight: dict[str, list[QuestionCalls]] = {}
        self._ingesting = False
        self._ingest_acc: dict[str, float] = {}
        self._unattributed = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._dim: int | None = None
        self._corpora: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------------------------------- model calls
    def _match(self, prompt: str, system_prompt: str | None) -> QuestionCalls | None:
        """The in-flight question whose text the call's prompt contains (the longest such text)."""
        with self._lock:
            best = None
            for text in self._inflight:
                hit = text and (text in prompt or (system_prompt and text in system_prompt))
                if hit and (best is None or len(text) > len(best)):
                    best = text
            return self._inflight[best][0] if best is not None else None

    async def lr_chat(self, prompt: str, system_prompt: str | None, history: list | None, kw: dict) -> str:
        stage = kw.pop("omni_stage", None) or ("ingest" if self._ingesting else "query")
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages += [{"role": m["role"], "content": m["content"]} for m in history or []]
        messages.append({"role": "user", "content": prompt})
        calls = None if stage == "ingest" else self._match(prompt, system_prompt)
        extra = thinking_kwargs(self.s.ingest_thinking) if stage == "ingest" else thinking_body(self.config)
        res = await asyncio.to_thread(
            self.chat, messages, tracer=calls.tracer if calls else None, component=f"lightrag_{stage}",
            extra_body=extra, response_format=kw.get("response_format"),
        )  # fmt: skip
        if calls is not None:
            calls.add(f"lightrag_{stage}", res)
        else:
            with self._lock:
                acc = self._ingest_acc if stage == "ingest" else self._unattributed
                acc["llm_calls"] = acc.get("llm_calls", 0) + 1
                acc["prompt_tokens"] = acc.get("prompt_tokens", 0) + res.usage.prompt_tokens
                acc["completion_tokens"] = acc.get("completion_tokens", 0) + res.usage.completion_tokens
                if stage == "ingest":
                    acc["gpu_s"] = acc.get("gpu_s", 0.0) + (res.latency_s if self.local else 0.0)
        return clean_text(res.content)

    async def lr_embed(self, texts: list[str], *, query: bool) -> Any:
        import numpy as np

        vectors = await asyncio.to_thread(self.embed, texts, query=query, component="lightrag_embed")
        return np.asarray(vectors, dtype=np.float32)

    # ------------------------------------------------------------------------------------------- ingestion
    def settings(self) -> dict[str, Any]:
        return {"chunk_token_size": self.s.chunk_token_size, "chunk_overlap_token_size": self.s.chunk_overlap_token_size,
                "ingest_thinking": self.s.ingest_thinking, "llm_model": self.config.endpoint_for(self.role)[1].model,
                "embed_model": self.config.endpoint_for("embed")[1].model,
                "lightrag": getattr(self.lightrag, "__version__", "unknown")}  # fmt: skip

    def _instance(self, workspace: str) -> Any:
        key = str(self.cache_dir / workspace)
        if key in _RAGS:
            rag, router = _RAGS[key]
            router.owner = self
            return rag
        from lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc

        if self._dim is None:
            self._dim = len(self.embed(["dimension probe"], query=False, component="lightrag_embed_probe")[0])
        router = Router(self)
        ep, embed_ep = self.config.endpoint_for(self.role)[1], self.config.endpoint_for("embed")[1]
        stage = {"extract": "ingest", "keyword": "keyword", "query": "answer"}
        kwargs: dict[str, Any] = {
            "working_dir": str(self.cache_dir), "workspace": workspace,
            "llm_model_func": router.llm, "llm_model_name": ep.model,
            "llm_model_max_async": self.s.max_async or ep.max_concurrency,
            "role_llm_configs": {role: {"kwargs": {"omni_stage": s}} for role, s in stage.items()},
            "embedding_func": EmbeddingFunc(embedding_dim=self._dim, max_token_size=8192, func=router.embed),
            "embedding_func_max_async": embed_ep.max_concurrency,
            "chunk_token_size": self.s.chunk_token_size, "chunk_overlap_token_size": self.s.chunk_overlap_token_size,
            "enable_llm_cache": False,  # answers are never served from a cache (each question is a real call)
            "enable_llm_cache_for_entity_extract": True,  # a re-ingest after a failure reuses finished extractions
            "default_llm_timeout": self.s.llm_timeout_s, "default_embedding_timeout": self.s.embedding_timeout_s,
        }  # fmt: skip
        if self.tokenizer is not None:
            kwargs["tokenizer"] = self.tokenizer
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        rag = LightRAG(**kwargs)
        run(rag.initialize_storages())
        _RAGS[key] = (rag, router)
        return rag

    def prepare(self, corpus_dir: Path) -> None:
        corpus_dir = Path(corpus_dir)
        corpus = corpus_dir.parent.name
        t0 = time.perf_counter()
        files, notes, raw = corpus_texts(corpus_dir)
        key = content_key(self.settings(), files)
        workspace = re.sub(r"[^0-9A-Za-z_]", "_", f"{corpus}_{key}")
        done_path = self.cache_dir / workspace / "omnirag_done.json"
        docs, seen, dupes = [], {}, []
        for rel, text in files:
            if not text.strip():
                continue
            h = sha(text)
            if h in seen:  # LightRAG rejects a second document with the same content
                dupes.append({"file": rel, "note": f"same content as {seen[h]}: inserted once"})
                continue
            seen[h] = rel
            docs.append({"id": f"doc-{sha(rel)[:32]}", "file": rel, "flat": flat_path(rel), "text": text})
        rag = self._instance(workspace)
        reused = done_path.exists()
        if reused:
            done = json.loads(done_path.read_text(encoding="utf-8"))
        else:
            done = self._ingest(rag, docs)
            done.update(files=len(docs), notes=notes + dupes, raw_text_files=raw)
            done_path.parent.mkdir(parents=True, exist_ok=True)
            done_path.write_text(json.dumps(done, indent=1, default=str), encoding="utf-8")
        self._corpora[corpus] = {"rag": rag, "workspace": workspace, "reused": reused, "done": done,
                                 "by_flat": {d["flat"]: d["file"] for d in docs},
                                 "prepare_s": round(time.perf_counter() - t0, 3)}  # fmt: skip

    def _ingest(self, rag: Any, docs: list[dict]) -> dict[str, Any]:
        t0 = time.perf_counter()
        before = self.tracer.totals()
        with self._lock:
            self._ingest_acc = {}
        self._ingesting = True
        try:
            run(self._ingest_async(rag, docs))
        finally:
            self._ingesting = False
        after = self.tracer.totals()
        with self._lock:
            acc = dict(self._ingest_acc)
        return {
            "ingest": {
                "s": round(time.perf_counter() - t0, 3), "llm_calls": int(acc.get("llm_calls", 0)),
                "llm_prompt_tokens": int(acc.get("prompt_tokens", 0)),
                "llm_completion_tokens": int(acc.get("completion_tokens", 0)),
                "gpu_s": round(acc.get("gpu_s", 0.0), 3),
                "all_prompt_tokens": after["prompt_tokens"] - before["prompt_tokens"],  # embeddings included
                "cost_usd": after["cost_usd"] - before["cost_usd"],
            }
        }  # fmt: skip

    @staticmethod
    async def _ingest_async(rag: Any, docs: list[dict]) -> None:
        ids = [d["id"] for d in docs]
        processed = set()
        for doc_id, rec in (await rag.aget_docs_by_ids(ids)).items():
            status, _ = _status(rec)
            if status == "processed":
                processed.add(doc_id)
            else:  # failed or interrupted earlier: LightRAG does not retry it on insert, so it is inserted again
                await rag.adelete_by_doc_id(doc_id)
        todo = [d for d in docs if d["id"] not in processed]
        if todo:
            await rag.ainsert(input=[d["text"] for d in todo], ids=[d["id"] for d in todo],
                              file_paths=[d["flat"] for d in todo])  # fmt: skip
        final = await rag.aget_docs_by_ids(ids)
        bad = {}
        for d in docs:
            status, error = _status(final[d["id"]]) if d["id"] in final else ("missing", None)
            if status != "processed":
                bad[d["file"]] = f"{status}: {(error or '')[:200]}"
        if bad:
            raise RuntimeError(f"LightRAG did not process {len(bad)} of {len(docs)} documents: "
                               + "; ".join(f"{k} ({v})" for k, v in list(bad.items())[:5]))  # fmt: skip

    # ------------------------------------------------------------------------------------------- answering
    def answer(self, q: Question) -> SystemOutput:
        from lightrag import QueryParam

        t0 = time.perf_counter()
        calls = QuestionCalls(self.tracer.for_question(q.id))
        corpus = self._corpora[q.corpus]
        details: dict[str, Any] = {"mode": self.s.mode, "skipped_files": corpus["done"].get("notes", []),
                                   "raw_text_files": corpus["done"].get("raw_text_files", [])}  # fmt: skip
        text_key = q.question.strip()
        with self._lock:
            self._inflight.setdefault(text_key, []).append(calls)
        try:
            param = QueryParam(mode=self.s.mode, user_prompt=self.rules, enable_rerank=False)
            with calls.tracer.span("answer", "step", name=self.name, input={"question": q.question}) as span:
                result = run(corpus["rag"].aquery_llm(q.question, param=param))
                span.set_output({"status": result.get("status"), "message": result.get("message")})
        except Exception as exc:  # noqa: BLE001 - classified: model errors vs LightRAG's own failures
            error = classify(exc)
            if error is not None:
                return self.failed(error, calls, t0, details)
            details["system_failure"] = f"{type(exc).__name__}: {str(exc)[:500]}"
            return self.output(text="", calls=calls, t0=t0, details=details, abstained=False, reason=None, claims=[],
                               evidence_ids=[])  # fmt: skip
        finally:
            with self._lock:
                lst = self._inflight.get(text_key, [])
                if calls in lst:
                    lst.remove(calls)
                if not lst:
                    self._inflight.pop(text_key, None)
        content = ((result.get("llm_response") or {}).get("content")) or ""
        text = clean_text(content if isinstance(content, str) else str(content))
        status = result.get("status")
        details.update(self.evidence_details(result, corpus["by_flat"], text))
        details["status"] = status
        if status != "success":
            details["failure"] = {"message": result.get("message"), **(result.get("metadata") or {})}
        no_context = status != "success" and (result.get("metadata") or {}).get("failure_reason") == "no_results"
        abstained, reason = (True, "not_in_data") if no_context else parse_abstention(text)
        claims = [{"text": c.text, "evidence_ids": c.evidence_ids, "status": c.status} for c in split_claims(text)]
        return self.output(text=text, calls=calls, t0=t0, details=details, abstained=abstained, reason=reason,
                           claims=claims, evidence_ids=details.pop("cited_files"))  # fmt: skip

    @staticmethod
    def evidence_details(result: dict, by_flat: dict[str, str], text: str) -> dict[str, Any]:
        data = result.get("data") or {}

        def rel(flat: Any) -> Any:
            return by_flat.get(flat, flat)

        retrieved, evidence = [], {}
        for c in data.get("chunks") or []:
            f = rel(c.get("file_path"))
            retrieved.append({"chunk_id": c.get("chunk_id"), "relpath": f, "reference_id": c.get("reference_id")})
            evidence[f"C{len(evidence) + 1}"] = {"id": c.get("chunk_id"), "file": f,
                                                 "text": str(c.get("content") or "")[:EVIDENCE_CHARS]}  # fmt: skip
        refs = {str(r.get("reference_id")): rel(r.get("file_path")) for r in data.get("references") or []}
        cited = [refs[n] for n in dict.fromkeys(_REF.findall(text)) if n in refs]
        meta = result.get("metadata") or {}
        return {
            "retrieved": retrieved, "evidence": evidence, "cited_files": list(dict.fromkeys(cited)),
            "graph": {"entities": len(data.get("entities") or []), "relations": len(data.get("relationships") or []),
                      "keywords": meta.get("keywords")},
        }  # fmt: skip

    # ------------------------------------------------------------------------------------------- manifest
    def manifest_info(self) -> dict[str, Any]:
        defaults = {}
        for c in self._corpora.values():
            rag = c["rag"]
            defaults = {k: getattr(rag, k, None) for k in ("top_k", "chunk_top_k", "max_entity_tokens",
                        "max_relation_tokens", "max_total_tokens", "entity_extract_max_gleaning",
                        "llm_model_max_async", "embedding_func_max_async")}  # fmt: skip
            break
        return {
            "lightrag": {
                "settings": self.settings(), "mode": self.s.mode, "rerank": False, "defaults": defaults,
                "max_tokens": self.config.agent.max_tokens, "thinking": self.config.agent.thinking,
                "cache_dir": str(self.cache_dir), "unattributed_query_calls": dict(self._unattributed),
                "corpora": {k: {"workspace": c["workspace"], "reused": c["reused"], "files": c["done"].get("files"),
                                "ingest": c["done"].get("ingest"), "prepare_s": c["prepare_s"]}
                            for k, c in self._corpora.items()},
            }
        }  # fmt: skip
