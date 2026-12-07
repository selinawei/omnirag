"""LlamaIndex baselines (extra `llamaindex`): an off-the-shelf LlamaIndex setup over the same local model and embeddings.

- `llamaindex_vector`: every readable corpus file (the same text extraction as the BM25 baseline, eval/systems/text.py)
  becomes a `Document`; `SentenceSplitter` chunks, `VectorStoreIndex` embeds them with the `embed` role, and
  `index.as_query_engine(similarity_top_k=k)` answers with LlamaIndex's default compact synthesis.
- `llamaindex_sql`: the tabular files (csv/tsv, xlsx sheets, parquet, json lines / json record arrays, sqlite/db tables)
  are loaded with pandas into one SQLite file, opened read-only, and queried by `NLSQLTableQueryEngine` (one
  text-to-SQL call, the SQL run, one synthesis call; LlamaIndex's defaults, SQL errors go to the synthesis as
  LlamaIndex does, no retries of ours). The other files go into a `VectorStoreIndex` as above. When the corpus has both,
  LlamaIndex's `RouterQueryEngine` with `LLMSingleSelector` picks one engine per question; with only tables (or only
  text) that engine answers directly.

Every model call goes through OmniRAG's LLM client (eval/systems/framework.py): a LlamaIndex `CustomLLM` sends the chat
messages unchanged to the `answer` role (temperature 0, `agent.thinking`, `agent.max_tokens`), a `BaseEmbedding`
calls the `embed` role. Answer-format parity: the synthesis and refine templates are LlamaIndex's defaults with the
answer-format rules (`baselines.llamaindex.answer_rules`) appended to the system message. A prompt the model rejects
as too long is `context_overflow` (deterministic, as for the other systems); a failure inside LlamaIndex (e.g. a
selector reply it cannot parse) is the system's answer failing: an empty answer with `details.system_failure`.

The index is built once per corpus content and settings under `<index_root>/llamaindex/` and reused.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Literal

from eval.corpus_gen.util import corpus_files
from eval.sets import Question
from eval.systems.base import SystemOutput, render_prompt
from eval.systems.framework import FrameworkSystem, QuestionCalls, classify, content_key, missing_extra, sha
from eval.systems.text import corpus_texts
from omnirag.agent.loop import clean_text, thinking_body
from omnirag.answer import parse_abstention, split_claims

TABLE_SUFFIXES = frozenset({".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".jsonl", ".ndjson", ".json", ".db", ".sqlite",
                            ".sqlite3"})  # fmt: skip
EVIDENCE_CHARS = 2000
_TOOL_SQL = (
    "Useful for questions about records stored in the team's tables (spreadsheets, CSV files and databases): it "
    "translates the question into a SQL query over these tables and runs it. Tables: {tables}"
)
_TOOL_TEXT = (
    "Useful for questions answered by the text of the team's documents (reports, notes, e-mails, PDFs and other "
    "files): it retrieves the most relevant passages. Files: {files}"
)


def _escape(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


def table_name(stem: str, taken: set[str]) -> str:
    """A SQL identifier from a file (and sheet/table) name: lowercase letters, digits and `_`, unique."""
    base = re.sub(r"[^0-9a-z]+", "_", stem.lower()).strip("_") or "table"
    if base[0].isdigit():
        base = f"t_{base}"
    name, n = base, 2
    while name in taken:
        name, n = f"{base}_{n}", n + 1
    taken.add(name)
    return name


def read_frames(path: Path) -> list[tuple[str | None, Any]]:
    """[(sheet or table name or None, DataFrame)] of one tabular file; raises when it is not a table."""
    import pandas as pd

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return [(None, pd.read_csv(path))]
    if suffix == ".tsv":
        return [(None, pd.read_csv(path, sep="\t"))]
    if suffix in (".xlsx", ".xls"):
        return [(str(s), df) for s, df in pd.read_excel(path, sheet_name=None).items() if not df.empty]
    if suffix == ".parquet":
        return [(None, pd.read_parquet(path))]
    if suffix in (".jsonl", ".ndjson"):
        return [(None, pd.read_json(path, lines=True))]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not (isinstance(data, list) and data and all(isinstance(r, dict) for r in data)):
            raise ValueError("not an array of records")
        return [(None, pd.DataFrame(data))]
    if suffix in (".db", ".sqlite", ".sqlite3"):
        con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid")]
            return [(t, pd.read_sql_query(f'SELECT * FROM "{t}"', con)) for t in names]
        finally:
            con.close()
    raise ValueError(f"no table reader for {suffix}")


def load_tables(corpus_dir: Path, db_path: Path) -> tuple[list[dict], set[str], list[dict]]:
    """Write every tabular file of the corpus into the SQLite file `db_path`: ([{table, file, sheet, rows, columns}],
    relpaths loaded as tables, notes of tabular files that could not be read as tables (they stay text))."""
    root = Path(corpus_dir)
    tables: list[dict] = []
    loaded: set[str] = set()
    notes: list[dict] = []
    taken: set[str] = set()
    con = sqlite3.connect(db_path)
    try:
        for path in (p for p in corpus_files(root) if p.suffix.lower() in TABLE_SUFFIXES):
            rel = path.relative_to(root).as_posix()
            try:
                frames = read_frames(path)
            except Exception as exc:  # noqa: BLE001 - not a table: the file goes to the vector index as text
                notes.append({"file": rel, "note": f"not loaded as a table: {type(exc).__name__}: {str(exc)[:200]}"})
                continue
            if not frames:
                notes.append({"file": rel, "note": "not loaded as a table: no rows"})
                continue
            for sheet, df in frames:
                df = df.copy()
                df.columns = [str(c) for c in df.columns]
                for col in df.columns:  # nested values (json records) as text
                    if df[col].map(lambda v: isinstance(v, (dict, list))).any():
                        df[col] = df[col].map(lambda v: json.dumps(v) if isinstance(v, (dict, list)) else v)
                name = table_name(path.stem if sheet is None else f"{path.stem}_{sheet}", taken)
                df.to_sql(name, con, index=False)
                tables.append({"table": name, "file": rel, "sheet": sheet, "rows": len(df),
                               "columns": len(df.columns)})  # fmt: skip
            loaded.add(rel)
        con.commit()
    finally:
        con.close()
    return tables, loaded, notes


_ADAPTERS: dict[str, Any] = {}


def adapters() -> dict[str, Any]:
    """The LlamaIndex LLM and embedding classes that call OmniRAG's client (defined on first use: lazy import)."""
    if _ADAPTERS:
        return _ADAPTERS
    try:
        from llama_index.core.base.embeddings.base import BaseEmbedding
        from llama_index.core.llms import (
            ChatMessage,
            ChatResponse,
            CompletionResponse,
            CustomLLM,
            LLMMetadata,
            MessageRole,
        )
        from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
    except ImportError:
        raise missing_extra("llama-index-core", "llamaindex") from None
    from pydantic import PrivateAttr

    class OmniLLM(CustomLLM):
        """The `answer` role as a LlamaIndex chat model (messages sent unchanged)."""

        context_window: int = 65536
        num_output: int = 16384
        model_name: str = "omni-answer"
        _owner: Any = PrivateAttr()

        def __init__(self, owner: Any, **kw: Any) -> None:
            super().__init__(**kw)
            self._owner = owner

        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(context_window=self.context_window, num_output=self.num_output, is_chat_model=True,
                               model_name=self.model_name)  # fmt: skip

        @llm_chat_callback()
        def chat(self, messages: Any, **kwargs: Any) -> ChatResponse:
            text = self._owner.li_chat([{"role": m.role.value, "content": m.content or ""} for m in messages])
            return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=text))

        @llm_completion_callback()
        def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
            return CompletionResponse(text=self._owner.li_chat([{"role": "user", "content": prompt}]))

        def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> Any:
            raise NotImplementedError("streaming is not used by the baseline")

    class OmniEmbedding(BaseEmbedding):
        """The `embed` role as a LlamaIndex embedding model (queries get the embedding model's query instruction)."""

        _owner: Any = PrivateAttr()

        def __init__(self, owner: Any, **kw: Any) -> None:
            super().__init__(**kw)
            self._owner = owner

        def _get_query_embedding(self, query: str) -> list[float]:
            return self._owner.li_embed([query], query=True)[0]

        async def _aget_query_embedding(self, query: str) -> list[float]:
            return self._get_query_embedding(query)

        def _get_text_embedding(self, text: str) -> list[float]:
            return self._owner.li_embed([text], query=False)[0]

        def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
            return self._owner.li_embed(list(texts), query=False)

    _ADAPTERS.update(OmniLLM=OmniLLM, OmniEmbedding=OmniEmbedding)
    return _ADAPTERS


class LlamaIndexSystem(FrameworkSystem):
    """`mode="vector"` -> llamaindex_vector, `mode="sql"` -> llamaindex_sql (module docstring)."""

    def __init__(self, config: Any, run_dir: str | Path, index_root: str | Path | None = None, *,
                 mode: Literal["vector", "sql"] = "vector", **kw: Any) -> None:  # fmt: skip
        if mode not in ("vector", "sql"):
            raise ValueError(f"LlamaIndex mode must be vector or sql, got {mode!r}")
        super().__init__(config, run_dir, index_root, **kw)
        self.mode = mode
        self.name = f"llamaindex_{mode}"
        self.s = config.baselines.llamaindex
        a = adapters()
        ep = config.endpoint_for(self.role)[1]
        self.context_window = int(self.s.context_window or ep.context_tokens or 65536)
        self.li_llm = a["OmniLLM"](self, context_window=self.context_window,
                                   num_output=int(config.agent.max_tokens or 4096), model_name=ep.model)  # fmt: skip
        self.li_embed_model = a["OmniEmbedding"](self, model_name=config.endpoint_for("embed")[1].model,
                                                 embed_batch_size=32)  # fmt: skip
        self.cache_dir = self.index_root / "llamaindex"
        self._local = threading.local()
        self._corpora: dict[str, dict[str, Any]] = {}
        rules = _escape(render_prompt(self.s.answer_rules))
        self._prompts = self._build_prompts(rules)

    # ------------------------------------------------------------------------------------------- model calls
    def _calls(self) -> QuestionCalls | None:
        return getattr(self._local, "calls", None)

    def li_chat(self, messages: list[dict]) -> str:
        calls = self._calls()
        res = self.chat(messages, tracer=calls.tracer if calls else None, component=self.name,
                        extra_body=thinking_body(self.config))  # fmt: skip
        if calls is not None:
            calls.add(self.name, res)
        return clean_text(res.content)

    def li_embed(self, texts: list[str], *, query: bool) -> list[list[float]]:
        return self.embed(texts, query=query, component=f"{self.name}_embed")

    # ------------------------------------------------------------------------------------------- prompts
    @staticmethod
    def _build_prompts(rules: str) -> dict[str, Any]:
        from llama_index.core.indices.struct_store.sql_query import DEFAULT_RESPONSE_SYNTHESIS_PROMPT_TMPL_V2
        from llama_index.core.llms import ChatMessage, MessageRole
        from llama_index.core.prompts import ChatPromptTemplate
        from llama_index.core.prompts.chat_prompts import (
            CHAT_REFINE_PROMPT_TMPL_MSGS,
            TEXT_QA_PROMPT_TMPL_MSGS,
            TEXT_QA_SYSTEM_PROMPT,
        )
        from llama_index.core.prompts.default_prompts import DEFAULT_REFINE_PROMPT_TMPL

        def system(text: str) -> Any:
            return ChatMessage(role=MessageRole.SYSTEM, content=text)

        qa_system = f"{TEXT_QA_SYSTEM_PROMPT.content}\n\n{rules}"
        return {
            "text_qa": ChatPromptTemplate([system(qa_system), TEXT_QA_PROMPT_TMPL_MSGS[1]]),
            "refine": ChatPromptTemplate([system(rules), *CHAT_REFINE_PROMPT_TMPL_MSGS]),
            # NLSQLTableQueryEngine checks its prompts' variables (in order) against its non-chat defaults
            "sql_refine": ChatPromptTemplate([system(rules), ChatMessage(role=MessageRole.USER,
                                                                         content=DEFAULT_REFINE_PROMPT_TMPL)]),
            "sql_synthesis": ChatPromptTemplate([
                system(rules), ChatMessage(role=MessageRole.USER, content=DEFAULT_RESPONSE_SYNTHESIS_PROMPT_TMPL_V2)
            ]),
        }  # fmt: skip

    # ------------------------------------------------------------------------------------------- ingestion
    def settings(self) -> dict[str, Any]:
        return {"chunk_size": self.s.chunk_size, "chunk_overlap": self.s.chunk_overlap,
                "embed_model": self.config.endpoint_for("embed")[1].model, "mode": self.mode}  # fmt: skip

    def prepare(self, corpus_dir: Path) -> None:
        corpus_dir = Path(corpus_dir)
        corpus = corpus_dir.parent.name
        t0 = time.perf_counter()
        files, notes, raw = corpus_texts(corpus_dir)
        settings = self.settings()
        if self.mode == "sql":  # tables are read from the files' bytes (a parquet file has no text)
            settings["table_files"] = [
                [p.relative_to(corpus_dir).as_posix(), sha(p.read_bytes())]
                for p in corpus_files(corpus_dir)
                if p.suffix.lower() in TABLE_SUFFIXES
            ]
        key = content_key(settings, files)
        target = self.cache_dir / f"{corpus}_{self.mode}_{key}"
        meta_path = target / "meta.json"
        reused = meta_path.exists()
        if not reused:
            self._build(corpus_dir, files, notes, raw, target)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        engine, info = self._engine(target, meta)
        self._corpora[corpus] = {"engine": engine, "meta": meta, "dir": str(target), "reused": reused,
                                 "prepare_s": round(time.perf_counter() - t0, 3), **info}  # fmt: skip

    def _build(self, corpus_dir: Path, files: list[tuple[str, str]], notes: list[dict], raw: list[str],
               target: Path) -> None:  # fmt: skip
        """Build the index into a temporary directory and move it into place (a killed build is never reused)."""
        from llama_index.core import Document, VectorStoreIndex
        from llama_index.core.node_parser import SentenceSplitter

        tmp = target.with_name(target.name + f".{os.getpid()}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        t0 = time.perf_counter()
        before = self.tracer.totals()
        tables: list[dict] = []
        as_tables: set[str] = set()
        table_notes: list[dict] = []
        if self.mode == "sql":
            tables, as_tables, table_notes = load_tables(corpus_dir, tmp / "tables.sqlite")
        docs = [Document(text=text, metadata={"file_name": rel}, id_=f"file:{rel}")
                for rel, text in files if text.strip() and rel not in as_tables]  # fmt: skip
        nodes = SentenceSplitter(
            chunk_size=self.s.chunk_size, chunk_overlap=self.s.chunk_overlap
        ).get_nodes_from_documents(docs)
        if nodes:
            index = VectorStoreIndex(nodes, embed_model=self.li_embed_model)
            index.storage_context.persist(persist_dir=str(tmp / "vector"))
        after = self.tracer.totals()
        meta = {
            "settings": self.settings(), "text_files": [d.metadata["file_name"] for d in docs], "chunks": len(nodes),
            "tables": tables, "table_files": sorted(as_tables), "notes": notes + table_notes, "raw_text_files": raw,
            "ingest": {"s": round(time.perf_counter() - t0, 3),
                       "embed_tokens": after["prompt_tokens"] - before["prompt_tokens"],
                       "gpu_s": round(after.get("gpu_s", 0.0) - before.get("gpu_s", 0.0), 3), "llm_calls": 0},
        }  # fmt: skip
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        shutil.rmtree(target, ignore_errors=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, target)

    def _engine(self, target: Path, meta: dict) -> tuple[Any, dict[str, Any]]:
        from llama_index.core import SQLDatabase, StorageContext, load_index_from_storage
        from llama_index.core.query_engine import NLSQLTableQueryEngine, RouterQueryEngine
        from llama_index.core.selectors import LLMSingleSelector
        from llama_index.core.tools import QueryEngineTool
        from sqlalchemy import create_engine

        vector = None
        if meta["chunks"]:
            storage = StorageContext.from_defaults(persist_dir=str(target / "vector"))
            index = load_index_from_storage(storage, embed_model=self.li_embed_model)
            vector = index.as_query_engine(llm=self.li_llm, similarity_top_k=self.s.top_k,
                                           text_qa_template=self._prompts["text_qa"],
                                           refine_template=self._prompts["refine"])  # fmt: skip
        sql = None
        if meta["tables"]:
            db = (target / "tables.sqlite").resolve()
            engine = create_engine(f"sqlite:///file:{db}?mode=ro&uri=true")  # read-only: generated SQL cannot write
            sql = NLSQLTableQueryEngine(
                sql_database=SQLDatabase(engine), llm=self.li_llm, embed_model=self.li_embed_model,
                response_synthesis_prompt=self._prompts["sql_synthesis"],
                refine_synthesis_prompt=self._prompts["sql_refine"],
            )  # fmt: skip
        if vector is not None and sql is not None:
            names = [t["table"] for t in meta["tables"]]
            tools = [
                QueryEngineTool.from_defaults(sql, name="sql_tables", description=_TOOL_SQL.format(
                    tables=", ".join(names[:50]) + (" ..." if len(names) > 50 else ""))),
                QueryEngineTool.from_defaults(vector, name="text_documents", description=_TOOL_TEXT.format(
                    files=", ".join(meta["text_files"][:50]) + (" ..." if len(meta["text_files"]) > 50 else ""))),
            ]  # fmt: skip
            router = RouterQueryEngine(selector=LLMSingleSelector.from_defaults(llm=self.li_llm),
                                       query_engine_tools=tools, llm=self.li_llm)  # fmt: skip
            return router, {"kind": "router(sql_tables, text_documents)"}
        if sql is not None:
            return sql, {"kind": "sql_tables"}
        if vector is not None:
            return vector, {"kind": "text_documents"}
        return None, {"kind": "none"}

    # ------------------------------------------------------------------------------------------- answering
    def answer(self, q: Question) -> SystemOutput:
        t0 = time.perf_counter()
        calls = QuestionCalls(self.tracer.for_question(q.id))
        corpus = self._corpora[q.corpus]
        details: dict[str, Any] = {"engine": corpus["kind"], "skipped_files": corpus["meta"]["notes"],
                                   "raw_text_files": corpus["meta"]["raw_text_files"]}  # fmt: skip
        engine = corpus["engine"]
        if engine is None:  # nothing readable in the corpus
            return self.output(text="Empty Response", calls=calls, t0=t0, details=details, abstained=False, reason=None,
                               claims=[], evidence_ids=[])  # fmt: skip
        self._local.calls = calls
        try:
            with calls.tracer.span("answer", "step", name=self.name, input={"question": q.question}) as span:
                response = engine.query(q.question)
                span.set_output({"answer": str(response.response)})
        except Exception as exc:  # noqa: BLE001 - classified: model errors vs LlamaIndex's own failures
            error = classify(exc)
            if error is not None:
                return self.failed(error, calls, t0, details)
            details["system_failure"] = f"{type(exc).__name__}: {str(exc)[:500]}"
            return self.output(text="", calls=calls, t0=t0, details=details, abstained=False, reason=None, claims=[],
                               evidence_ids=[])  # fmt: skip
        finally:
            self._local.calls = None
        text = clean_text(str(response.response or ""))
        details.update(self.evidence_details(response, corpus["meta"]))
        abstained, reason = parse_abstention(text)
        claims = [{"text": c.text, "evidence_ids": c.evidence_ids, "status": c.status} for c in split_claims(text)]
        files = list(dict.fromkeys(r["relpath"] for r in details["retrieved"] if r.get("relpath")))
        return self.output(text=text, calls=calls, t0=t0, details=details, abstained=abstained, reason=reason,
                           claims=claims, evidence_ids=files)  # fmt: skip

    def evidence_details(self, response: Any, meta: dict) -> dict[str, Any]:
        """`retrieved` (relpath per source node), `evidence` (S1.. -> {id, file, text}), the SQL query and route."""
        md = dict(response.metadata or {})
        sql_query = md.get("sql_query")
        sql_files = []
        if sql_query:
            used = {t["table"] for t in meta["tables"]
                    if re.search(rf"\b{re.escape(t['table'])}\b", sql_query, re.IGNORECASE)}  # fmt: skip
            sql_files = list(dict.fromkeys(t["file"] for t in meta["tables"] if t["table"] in used))
        retrieved, evidence = [], {}
        for n, node in enumerate(response.source_nodes or [], 1):
            nmd = node.node.metadata or {}
            file = nmd.get("file_name")
            text = node.node.get_content()
            if file is None and ("sql_query" in nmd or sql_query):
                files = sql_files or [None]
                for f in files:
                    retrieved.append({"chunk_id": f"sql:{n}", "relpath": f, "score": node.score})
                evidence[f"S{n}"] = {"id": f"sql:{n}", "file": sql_files[0] if sql_files else None,
                                     "text": text[:EVIDENCE_CHARS]}  # fmt: skip
                continue
            retrieved.append({"chunk_id": node.node.node_id, "relpath": file, "score": node.score})
            evidence[f"S{n}"] = {"id": node.node.node_id, "file": file, "text": text[:EVIDENCE_CHARS]}
        out: dict[str, Any] = {"retrieved": retrieved, "evidence": evidence}
        if sql_query is not None:
            out["sql_query"] = sql_query
        sel = md.get("selector_result")
        if sel is not None:
            try:
                out["route"] = [{"index": s.index, "reason": s.reason} for s in sel.selections]
            except AttributeError:
                out["route"] = str(sel)
        return out

    # ------------------------------------------------------------------------------------------- manifest
    def manifest_info(self) -> dict[str, Any]:
        return {
            self.name: {
                "mode": self.mode, "settings": self.settings(), "top_k": self.s.top_k,
                "context_window": self.context_window, "max_tokens": self.config.agent.max_tokens,
                "thinking": self.config.agent.thinking,
                "corpora": {c: {"dir": r["dir"], "reused": r["reused"], "engine": r["kind"],
                                "chunks": r["meta"]["chunks"], "tables": len(r["meta"]["tables"]),
                                "ingest": r["meta"]["ingest"], "prepare_s": r["prepare_s"]}
                            for c, r in self._corpora.items()},
            }
        }  # fmt: skip
