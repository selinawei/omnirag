"""Hybrid retrieval index: BM25 (bm25s) + dense (LLMClient.embed) fused by weighted reciprocal rank fusion.

Persisted as <index_dir>/retrieval/{chunks.jsonl, embeddings.npy, meta.json}; held in memory with NumPy.
BM25 is rebuilt from chunks.jsonl at load (cheap for this corpus scale), so no pickled state is stored.

`build` is incremental: the dense rows of chunks already embedded (same chunk id and same embedded text, same
embedding model) are taken from the persisted index, so only chunks of added or changed sources are embedded; rows of
removed sources drop out. BM25 statistics (IDF, document lengths) are corpus-wide, so its matrix is recomputed from the
rows (no model call). Earlier versions of files (omnirag/versions.py) stay indexed; `search` leaves them out with
`exclude_source_ids`.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import bm25s
import numpy as np

from omnirag.config import Config
from omnirag.llm import LLMClient
from omnirag.store import Store
from omnirag.trace import Tracer

RETRIEVAL_DIR = "retrieval"
MAX_K = 10
METHODS = ("hybrid", "bm25", "dense")
_STOP = frozenset(
    (
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    )
)
_TOKEN = re.compile(r"[a-z0-9]+")
_QUERY_CACHE = 256


class IndexMismatchError(Exception):
    """The persisted index was built with a different embedding model or dimension."""


@dataclass(frozen=True)
class Hit:
    evidence_id: str
    chunk_id: str
    source_id: str
    relpath: str
    page: int | None
    section: str | None
    kind: str
    score: float
    text: str
    raw_score: float | None = None  # BM25 score or cosine for single-method search; None for hybrid
    # 1-based ranks of the chunk among the filtered candidates by BM25 score (None: no query term matched or BM25 not
    # used) and by cosine (None: dense not used); the fused rank is the hit's position (ranking feedback, F5.5)
    bm25_rank: int | None = None
    dense_rank: int | None = None


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _header(relpath: str, section: str | None, page: int | None) -> str:
    return f"{relpath} | {section or ''} | p.{page if page is not None else ''}"


def embed_input(row: dict, max_chars: int) -> str:
    """The text embedded for a chunk row: header + chunk text, cut to `max_chars` characters (the stored text stays
    whole). The one definition for the full build, the incremental reuse check and the persisted rows."""
    return (_header(row["relpath"], row["section"], row["page"]) + "\n" + row["text"])[:max_chars]


def _normalize(m: np.ndarray) -> np.ndarray:
    if m.size == 0:
        return m
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1.0, n)


class HybridIndex:
    def __init__(self, rows: list[dict], embeddings: np.ndarray, llm: LLMClient, config: Config, tracer: Tracer):
        self.rows = rows  # one dict per chunk: chunk_id, source_id, relpath, format, page, section, kind, text
        self.embeddings = embeddings
        self.llm, self.config, self.tracer = llm, config, tracer
        self.n_truncated = 0  # embed inputs cut to `retrieval.embed_max_chars` by the build that made this index
        self._qcache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._qlock = threading.Lock()
        self._bm25: bm25s.BM25 | None = None
        self._vocab: set[str] = set()
        docs = [tokenize(_header(r["relpath"], r["section"], r["page"]) + " " + r["text"]) for r in rows]
        if any(docs):
            self._bm25 = bm25s.BM25()
            self._bm25.index(docs, show_progress=False)
            self._vocab = {t for d in docs for t in d}

    # ------------------------------------------------------------------ build / load

    @staticmethod
    def _dir(index_dir: Path) -> Path:
        return Path(index_dir) / RETRIEVAL_DIR

    @classmethod
    def _previous(cls, index_dir: Path, model: str, max_chars: int) -> dict[str, tuple[str, np.ndarray]]:
        """chunk id -> (embedded text, vector) of the persisted index, if it was built with `model` and is
        consistent; {} otherwise."""
        d = cls._dir(index_dir)
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            if meta.get("model") != model or meta.get("embed_max_chars") != max_chars:
                return {}  # other model, or vectors made from texts cut at another length
            emb = np.load(d / "embeddings.npy")
            with open(d / "chunks.jsonl", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        except (OSError, ValueError, KeyError):
            return {}
        if not rows or emb.ndim != 2 or emb.shape[0] != len(rows):
            return {}
        return {r["chunk_id"]: (embed_input(r, max_chars), emb[i])
                for i, r in enumerate(rows)}  # fmt: skip

    @classmethod
    def build(
        cls, store: Store, llm: LLMClient, config: Config, tracer: Tracer, *, reuse: bool = True
    ) -> HybridIndex:
        """Index every chunk of the store; with `reuse`, vectors of the persisted index are kept for chunks whose
        embedded text is unchanged and only the others are embedded (module docstring)."""
        sources = {s.source_id: s for s in store.list_sources()}
        rows = []
        for c in store.iter_chunks():
            s = sources[c.source_id]
            rows.append(
                {
                    "chunk_id": c.chunk_id, "source_id": c.source_id, "relpath": s.relpath, "format": s.format,
                    "page": c.page, "section": c.section, "kind": c.kind, "text": c.text,
                }
            )  # fmt: skip
        max_chars = int(config.retrieval["embed_max_chars"])
        full = [embed_input(r, 1 << 62) for r in rows]
        texts = [embed_input(r, max_chars) for r in rows]
        n_truncated = sum(len(a) > len(b) for a, b in zip(full, texts, strict=True))
        if n_truncated:  # a safety net: the splitting at ingestion should keep inputs under the cap
            with tracer.span("index", "step", name="embed_cap", meta={"embed_max_chars": max_chars}) as span:
                span.set_output({"truncated": n_truncated, "of": len(rows)})
        _, ep = config.endpoint_for("embed")
        prev = cls._previous(store.index_dir, ep.model, max_chars) if reuse and texts else {}
        kept = {i: prev[r["chunk_id"]][1] for i, r in enumerate(rows)
                if r["chunk_id"] in prev and prev[r["chunk_id"]][0] == texts[i]}  # fmt: skip
        if kept and len({v.shape[0] for v in kept.values()}) != 1:
            kept = {}
        todo = [i for i in range(len(rows)) if i not in kept]
        if not kept:  # a full build: one embed call over every text, exactly as without reuse
            vecs = llm.embed(texts, role="embed", component="index") if texts else []
            emb = _normalize(np.asarray(vecs, dtype=np.float32)) if rows else np.zeros((0, 0), dtype=np.float32)
        else:
            new = llm.embed([texts[i] for i in todo], role="embed", component="index") if todo else []
            new_emb = _normalize(np.asarray(new, dtype=np.float32)) if todo else None
            dim = next(iter(kept.values())).shape[0]
            if new_emb is not None and new_emb.shape[1] != dim:  # the endpoint changed its dimension: embed all
                vecs = llm.embed(texts, role="embed", component="index")
                emb = _normalize(np.asarray(vecs, dtype=np.float32))
            else:
                emb = np.zeros((len(rows), dim), dtype=np.float32)
                for i, v in kept.items():
                    emb[i] = v
                for k, i in enumerate(todo):
                    emb[i] = new_emb[k]  # type: ignore[index]
        d = cls._dir(store.index_dir)
        d.mkdir(parents=True, exist_ok=True)
        # each file is written to a temp file and renamed into place (a reader never sees a half-written file);
        # meta.json goes last: a server reloads when its mtime changes (OmniRAG.index), so after all three
        tmp = {name: d / f".{name}.tmp" for name in ("chunks.jsonl", "embeddings.npy", "meta.json")}
        with open(tmp["chunks.jsonl"], "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        with open(tmp["embeddings.npy"], "wb") as f:  # a file object: np.save adds no ".npy" suffix
            np.save(f, emb)
        tmp["meta.json"].write_text(
            json.dumps({"model": ep.model, "dim": int(emb.shape[1]) if len(rows) else 0, "n_chunks": len(rows),
                        "embed_max_chars": max_chars}),
            encoding="utf-8",
        )
        for name in ("embeddings.npy", "chunks.jsonl", "meta.json"):
            os.replace(tmp[name], d / name)
        index = cls(rows, emb, llm, config, tracer)
        index.n_truncated = n_truncated
        return index

    @classmethod
    def load(cls, index_dir: Path, llm: LLMClient, config: Config, tracer: Tracer) -> HybridIndex:
        d = cls._dir(index_dir)
        for name in ("meta.json", "chunks.jsonl", "embeddings.npy"):
            if not (d / name).is_file():
                raise IndexMismatchError(f"retrieval index is missing {d / name}; build the index (ingest) first")
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        _, ep = config.endpoint_for("embed")
        if meta["model"] != ep.model:
            raise IndexMismatchError(
                f"retrieval index was built with embedding model '{meta['model']}' but the configured embed "
                f"endpoint uses '{ep.model}'; rebuild the index"
            )
        emb = np.load(d / "embeddings.npy")
        with open(d / "chunks.jsonl", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if len(rows) != meta["n_chunks"] or emb.shape[0] != len(rows):
            raise IndexMismatchError("retrieval index files are inconsistent; rebuild the index")
        if rows and (emb.ndim != 2 or emb.shape[1] != meta["dim"]):
            raise IndexMismatchError(
                f"retrieval index embeddings have dimension {emb.shape[-1]} but meta.json says {meta['dim']}; "
                "rebuild the index"
            )
        return cls(rows, emb, llm, config, tracer)

    # ------------------------------------------------------------------ search

    def _query_vec(self, query: str) -> np.ndarray:
        instruction = str(self.config.retrieval["query_instruction"])
        key = instruction + query
        with self._qlock:
            vec = self._qcache.get(key)
            if vec is not None:
                self._qcache.move_to_end(key)
        if vec is None:  # embed outside the lock; a duplicate concurrent embed is harmless
            vec = _normalize(np.asarray(self.llm.embed([key], role="embed", component="retrieve"), dtype=np.float32))[0]
            with self._qlock:
                self._qcache[key] = vec
                self._qcache.move_to_end(key)
                while len(self._qcache) > _QUERY_CACHE:
                    self._qcache.popitem(last=False)
        if vec.shape[0] != self.embeddings.shape[1]:
            raise IndexMismatchError(
                f"query embedding has dimension {vec.shape[0]} but the index has {self.embeddings.shape[1]}; "
                "the embed model changed, rebuild the index"
            )
        return vec

    def _bm25_scores(self, query: str) -> np.ndarray:
        n = len(self.rows)
        toks = [t for t in tokenize(query) if t in self._vocab]
        if self._bm25 is None or not toks:
            return np.zeros(n, dtype=np.float32)
        return np.asarray(self._bm25.get_scores(toks), dtype=np.float32)

    def search(
        self,
        query: str,
        k: int | None = None,
        source_ids: list[str] | None = None,
        kinds: list[str] | None = None,
        formats: list[str] | None = None,
        method: str = "hybrid",
        max_k: int = MAX_K,
        exclude_source_ids: set[str] | None = None,
    ) -> list[Hit]:
        """Top `k` chunks for `query`, restricted to `source_ids` / `kinds` / `formats` when given;
        `exclude_source_ids` (earlier versions of files) are left out."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if not self.rows or not query or not query.strip():
            return []
        k = min(int(k if k is not None else self.config.retrieval["top_k"]), max_k)  # max_k: safety cap
        if k <= 0:
            return []
        idx = self._candidates(source_ids, kinds, formats, exclude_source_ids)
        if idx.size == 0:
            return []
        fused, raw, bm25_rank, dense_rank = self._fuse(query, idx, method, embed=True)
        order = np.argsort(-fused, kind="stable")[:k]
        hits = []
        for pos in order:
            if fused[pos] <= 0:
                continue
            r = self.rows[idx[pos]]
            hits.append(
                Hit(
                    r["chunk_id"], r["chunk_id"], r["source_id"], r["relpath"], r["page"], r["section"], r["kind"], float(fused[pos]), r["text"],
                    None if raw is None else float(raw[pos]),
                    int(bm25_rank[pos]) or None if bm25_rank is not None else None,
                    int(dense_rank[pos]) or None if dense_rank is not None else None,
                )
            )  # fmt: skip
        return hits

    def _candidates(
        self, source_ids: list[str] | None, kinds: list[str] | None, formats: list[str] | None,
        exclude_source_ids: set[str] | None,
    ) -> np.ndarray:  # fmt: skip
        """Row positions passing the filters, ascending (chunk order -> stable tie-break)."""
        mask = np.ones(len(self.rows), dtype=bool)
        for key, allowed in (("source_id", source_ids), ("kind", kinds), ("format", formats)):
            if allowed is not None:
                allowed_set = set(allowed)
                mask &= np.fromiter((r[key] in allowed_set for r in self.rows), dtype=bool, count=len(self.rows))
        if exclude_source_ids:
            mask &= np.fromiter((r["source_id"] not in exclude_source_ids for r in self.rows), dtype=bool,
                                count=len(self.rows))  # fmt: skip
        return np.flatnonzero(mask)

    def _fuse(
        self, query: str, idx: np.ndarray, method: str, *, embed: bool
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """(fused score, single-method raw score or None, BM25 rank, dense rank) per candidate position; a rank of 0
        means no rank (no BM25 term match). `embed=False` uses only a cached query vector: without one the dense rank
        and the fused score of a method that needs it are None (no model call)."""
        rrf_k = float(self.config.retrieval["rrf_k"])
        w = {"bm25": 1.0, "dense": 1.0}  # weights apply to fusion only
        if method == "hybrid":
            w = {"bm25": float(self.config.retrieval["w_bm25"]),
                 "dense": float(self.config.retrieval["w_dense"])}  # fmt: skip
        fused: np.ndarray | None = np.zeros(idx.size)
        raw = bm25_rank = dense_rank = None
        if method in ("hybrid", "bm25"):
            s = self._bm25_scores(query)[idx]
            raw = s if method != "hybrid" else None
            order = np.argsort(-s, kind="stable")
            bm25_rank = np.zeros(idx.size, dtype=np.int64)
            for rank, pos in enumerate(order, 1):
                if s[pos] > 0:
                    fused[pos] += w["bm25"] / (rrf_k + rank)
                    bm25_rank[pos] = rank
        if method in ("hybrid", "dense"):
            vec = self._query_vec(query) if embed else self._cached_query_vec(query)
            if vec is None:
                return None, None, bm25_rank, None
            s = self.embeddings[idx] @ vec
            raw = s if method != "hybrid" else None
            order = np.argsort(-s, kind="stable")
            dense_rank = np.zeros(idx.size, dtype=np.int64)
            for rank, pos in enumerate(order, 1):
                fused[pos] += w["dense"] / (rrf_k + rank)
                dense_rank[pos] = rank
        return fused, raw, bm25_rank, dense_rank

    def _cached_query_vec(self, query: str) -> np.ndarray | None:
        key = str(self.config.retrieval["query_instruction"]) + query
        with self._qlock:
            vec = self._qcache.get(key)
        return vec if vec is not None and vec.shape[0] == self.embeddings.shape[1] else None

    def rank_of(
        self, query: str, chunk_ids: list[str], *, source_ids: list[str] | None = None, kinds: list[str] | None = None,
        exclude_source_ids: set[str] | None = None,
    ) -> dict[str, dict]:  # fmt: skip
        """Where `chunk_ids` rank for a hybrid `query` under the given filters, over all candidates (not only the top
        k): `{chunk_id: {"fused", "bm25", "dense"}}` with 1-based ranks; None where a chunk is not a candidate (unknown
        id or filtered out: also `"candidate": False`), has no BM25 term match, or the query vector is no longer cached
        (no model call is made). The ranking feedback (omnirag/feedback.py) uses it for verified evidence a search
        missed."""
        out = {c: {"fused": None, "bm25": None, "dense": None, "candidate": False} for c in chunk_ids}
        if not self.rows or not query or not str(query).strip() or not chunk_ids:
            return out
        idx = self._candidates(source_ids, kinds, None, exclude_source_ids)
        where = {self.rows[i]["chunk_id"]: pos for pos, i in enumerate(idx) if self.rows[i]["chunk_id"] in out}
        if not where:
            return out
        fused, _, bm25_rank, dense_rank = self._fuse(str(query), idx, "hybrid", embed=False)
        fused_rank = None
        if fused is not None:
            order = np.argsort(-fused, kind="stable")
            fused_rank = np.zeros(idx.size, dtype=np.int64)
            fused_rank[order] = np.arange(1, idx.size + 1)
        for cid, pos in where.items():
            out[cid] = {
                "fused": int(fused_rank[pos]) if fused_rank is not None and fused[pos] > 0 else None,
                "bm25": int(bm25_rank[pos]) or None if bm25_rank is not None else None,
                "dense": int(dense_rank[pos]) if dense_rank is not None else None,
                "candidate": True,
            }
        return out
