"""Plain-RAG baseline: BM25 top-k chunks of the corpus text, one call with the local answer model (role `answer`).

The chunks are the top-k that fit the answer model's context window. A chunk is 300 whitespace words and a CSV row
without spaces is one word, so on a wide table one chunk holds hundreds of rows (up to ~30K characters) and five of
them can exceed the window; when the model rejects the prompt as too long, the lowest-ranked chunk is left out and the
call is made again. A prompt that fits is sent unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from eval.sets import Question
from eval.systems.base import SingleCallSystem, SystemOutput, render_prompt
from eval.systems.text import corpus_texts
from omnirag.answer import Claim, split_claims
from omnirag.ingest.chunker import chunk
from omnirag.ingest.contract import ParsedText
from omnirag.retrieve import HybridIndex
from omnirag.trace import Tracer

_P_GROUP = re.compile(r"\[\s*P\d+(?:[,;\s]+P\d+)*\s*\]")
_P_ID = re.compile(r"P(\d+)")
_ENCODED = re.compile(r"chunk:p(\d+):c0")


def claims_with_passage_ids(text: str) -> list[Claim]:
    """Claims of `text` with the passage labels they cite (`P1`) as evidence ids. Labels are encoded as well-formed
    evidence ids for the shared sentence splitter and decoded again; a label that is not among the retrieved passages
    is kept as it is (it stays unresolvable downstream)."""
    encoded = _P_GROUP.sub(lambda m: _P_ID.sub(lambda p: f"chunk:p{p.group(1)}:c0", m.group(0)), text)
    claims = split_claims(encoded)
    for c in claims:
        c.text = _ENCODED.sub(lambda m: f"P{m.group(1)}", c.text)
        c.evidence_ids = [_ENCODED.sub(lambda m: f"P{m.group(1)}", i) for i in c.evidence_ids]
    return claims


def build_rows(corpus_dir: Path, words: int, overlap: int) -> tuple[list[dict], list[dict], list[str]]:
    """(chunk rows, notes of the files left out, files read as raw text)."""
    files, notes, raw = corpus_texts(Path(corpus_dir))
    rows: list[dict] = []
    for rel, text in files:
        for i, spec in enumerate(chunk([ParsedText(text)], words, overlap)):
            rows.append(
                {"chunk_id": f"bm25:{rel}#{i}", "source_id": rel, "relpath": rel, "format": Path(rel).suffix.lstrip("."),
                 "page": None, "section": None, "kind": "text", "text": spec.text}
            )  # fmt: skip
    return rows, notes, raw


class BM25RAGSystem(SingleCallSystem):
    name = "bm25rag"
    role = "answer"

    def __init__(self, config: Any, run_dir: str | Path, **kw: Any) -> None:
        super().__init__(config, run_dir, **kw)
        self._indexes: dict[str, tuple[HybridIndex, list[dict], list[str]]] = {}
        self._keep: dict[str, int] = {}  # question id -> chunks kept while a too-long prompt is being shortened

    def prepare(self, corpus_dir: Path) -> None:
        r = self.config.retrieval
        rows, notes, raw = build_rows(Path(corpus_dir), int(r["chunk_words"]), int(r["overlap_words"]))
        emb = np.zeros((len(rows), 1), dtype=np.float32)  # no dense part: only method="bm25" is ever used
        index = HybridIndex(rows, emb, self.llm, self.config, self.tracer)
        self._indexes[Path(corpus_dir).parent.name] = (index, notes, raw)

    def build_messages(self, q: Question, tracer: Tracer) -> tuple[list[dict], dict[str, Any]]:
        index, notes, raw = self._indexes[q.corpus]
        k = self.config.baselines.bm25_top_k
        keep = self._keep.get(q.id, k)
        with tracer.span("retrieve", "tool", name="bm25", input={"query": q.question, "k": k, "keep": keep}) as span:
            hits = index.search(q.question, k=k, method="bm25")[:keep]
            span.set_output({"evidence_ids": [h.chunk_id for h in hits], "scores": [h.raw_score for h in hits]})
        excerpts = "\n\n".join(f"[P{n}] {h.relpath}\n{h.text}" for n, h in enumerate(hits, 1))
        evidence = {f"P{n}": {"id": h.chunk_id, "file": h.relpath, "text": h.text} for n, h in enumerate(hits, 1)}
        user = f"Excerpts:\n{excerpts or '(none found)'}\n\nQuestion: {q.question}"
        retrieved = [{"chunk_id": h.chunk_id, "relpath": h.relpath, "score": h.raw_score} for h in hits]
        system = render_prompt(self.config.baselines.bm25_prompt)
        details = {"retrieved": retrieved, "evidence": evidence, "skipped_files": notes, "raw_text_files": raw}
        if keep < k:
            details["left_out_for_context"] = k - keep
        return [{"role": "system", "content": system}, {"role": "user", "content": user}], details

    def answer(self, q: Question) -> SystemOutput:
        """One call with the top-k chunks; while the model rejects the prompt as too long, one call with one chunk
        fewer (the module docstring). The latency counts every call."""
        rejected_s = 0.0
        try:
            for keep in range(self.config.baselines.bm25_top_k, 0, -1):
                self._keep[q.id] = keep
                out = super().answer(q)
                if keep == 1 or not (out.error or "").startswith("context_overflow"):
                    break
                rejected_s += out.latency_s
        finally:
            self._keep.pop(q.id, None)
        out.latency_s = round(out.latency_s + rejected_s, 3)
        return out

    def claims_of(self, text: str) -> list[Claim]:
        return claims_with_passage_ids(text)

    def evidence_ids(self, text: str, details: dict[str, Any]) -> list[str]:
        """The passage labels the answer cites, in order (labels that are not retrieved passages included)."""
        return list(dict.fromkeys(i for c in claims_with_passage_ids(text) for i in c.evidence_ids))
