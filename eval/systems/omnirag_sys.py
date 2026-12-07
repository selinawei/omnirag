"""OmniRAG under evaluation: the full pipeline over an index per corpus, traced into the run directory."""

from __future__ import annotations

import fcntl
import hashlib
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from eval.sets import Question
from eval.systems.base import System, SystemOutput, empty_usage
from omnirag.answer import QAResult
from omnirag.config import Config
from omnirag.ingest.degraded import degraded
from omnirag.ingest.fingerprint import index_dir_for, ingest_fingerprint
from omnirag.llm import BudgetExceeded, ContextTooLong, CostMeter, LLMClient, LLMError
from omnirag.pipeline import OmniRAG
from omnirag.retrieve import IndexMismatchError
from omnirag.store.store import MEMORY_FORMAT
from omnirag.trace import Tracer

ROLES = ("answer", "router", "planner", "reflect", "verifier_num", "verifier_text", "vision", "embed")


@contextmanager
def index_lock(index_dir: Path):
    """Exclusive cross-process lock (flock on `<index_dir>/.prepare.lock`) so two runs never ingest the same index at
    once; released when the block ends."""
    index_dir.mkdir(parents=True, exist_ok=True)
    with open(index_dir / ".prepare.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def check_no_memory(rag: OmniRAG) -> None:
    """ValueError when the index holds confirmed memory (items a user confirmed in interactive use): evaluation
    answers over the corpus only, so such an index must not be used (Global Constraints: core evaluation unchanged)."""
    items = [s for s in rag.store.list_sources() if s.format == MEMORY_FORMAT]
    if items:
        raise ValueError(f"the index {rag.index_dir} holds confirmed memory (source {items[0].source_id!r}, from "
                         "interactive use); evaluation needs an index without memory: delete the items (omnirag "
                         "memory delete) or use another index")  # fmt: skip


class OmniRAGSystem(System):
    """One OmniRAG per corpus (index `<index_root>/<corpus>@<ingest fingerprint>`, ingested by `prepare`; ingestion is incremental, so an
    up-to-date index is reused), all sharing one tracer (`<run_dir>/trace.jsonl`) and one cost meter.

    The result of a question carries the QAResult fields (what the web UI's replay reads) plus `route`, `plan`,
    per-claim `verification` statuses and `usage`.
    """

    name = "omnirag"
    roles = ROLES

    def __init__(self, config: Config, run_dir: str | Path, index_root: str | Path, *, transport: Any = None) -> None:
        self.config = config
        self.run_dir = Path(run_dir)
        self.index_root = Path(index_root)
        self.transport = transport
        self.tracer = Tracer(self.run_dir, self.run_dir.name, keep_records=config.trace.keep_records)
        self.cost_meter = CostMeter(config.budget.run_usd_cap)
        self.trace_path = str(self.run_dir / "trace.jsonl")
        self._rags: dict[str, OmniRAG] = {}
        self._lock = threading.Lock()

    def _rag(self, corpus: str) -> OmniRAG:
        with self._lock:
            if corpus not in self._rags:
                rag = OmniRAG(
                    self.config,
                    index_dir_for(self.index_root, corpus, self.config),
                    run_dir=self.run_dir,
                    transport=self.transport,
                )
                rag.tracer = self.tracer  # one trace.jsonl and one meter for the whole run directory
                rag.llm = LLMClient(self.config, self.tracer, cost_meter=self.cost_meter, transport=self.transport)
                self._rags[corpus] = rag
            return self._rags[corpus]

    def prepare(self, corpus_dir: Path, *, reprocess_degraded: bool = True) -> None:
        rag = self._rag(Path(corpus_dir).parent.name)
        with index_lock(rag.index_dir):
            rag.ingest(corpus_dir, reprocess_degraded=reprocess_degraded)
            check_no_memory(rag)

    def prepare_run(self, corpus_dir: Path, *, first: bool) -> None:
        """Degraded sources are re-processed only on the label's first preparation of the corpus; later repetitions
        ingest without it, so every repetition of a label answers over the same index."""
        self.prepare(corpus_dir, reprocess_degraded=first)

    def index_contents(self) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, str]]]]:
        """Per corpus: (the index's sources: `{"n": count, "ids_sha256": hash of the sorted source ids}` — the runner
        compares them across repetitions; its degraded sources: `{source_id: {kind: reason}}`)."""
        sources_info: dict[str, dict[str, Any]] = {}
        degraded_info: dict[str, dict[str, dict[str, str]]] = {}
        for corpus, rag in sorted(self._rags.items()):
            try:
                sources = rag.store.list_sources()
            except (OSError, ValueError, IndexMismatchError):  # not prepared (a failed preparation): nothing to record
                continue
            ids = sorted(s.source_id for s in sources)
            sources_info[corpus] = {"n": len(ids),
                                    "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]}  # fmt: skip
            degraded_info[corpus] = {s.source_id: d for s in sources if (d := degraded(s.meta))}
        return sources_info, degraded_info

    def spent_usd(self) -> float:
        return float(self.tracer.totals()["cost_usd"])

    def manifest_info(self) -> dict[str, Any]:
        sources, degraded_info = self.index_contents()
        return {"ingest_fingerprint": ingest_fingerprint(self.config),
                "indexes": {c: str(r.index_dir) for c, r in sorted(self._rags.items())},
                "sources": sources, "degraded": degraded_info}  # fmt: skip

    def answer(self, q: Question) -> SystemOutput:
        try:
            res = self._rag(q.corpus).answer(q.question, qid=q.id)
        except BudgetExceeded:
            raise
        except ContextTooLong as exc:  # deterministic, like the baselines' overflow: kept by resume, not retried
            return SystemOutput(answer="", error=f"context_overflow: {exc}", trace_path=self.trace_path,
                                usage=empty_usage())  # fmt: skip
        except (LLMError, OSError, ValueError, KeyError) as exc:
            return SystemOutput(answer="", error=f"{type(exc).__name__}: {exc}", trace_path=self.trace_path,
                                usage=empty_usage())  # fmt: skip
        return output_from_result(res)


def output_from_result(res: QAResult) -> SystemOutput:
    d = res.to_dict()
    plan = d.get("plan") or {}
    return SystemOutput(
        answer=res.answer,
        claims=d["claims"],
        abstained=res.abstained,
        abstain_reason=res.abstain_reason,
        evidence_ids=list(res.evidence),
        usage=res.usage,
        latency_s=res.latency_s,
        trace_path=res.trace_path,
        details={
            **{k: v for k, v in d.items() if k not in ("answer", "claims", "abstained", "abstain_reason", "usage",
                                                      "latency_s", "trace_path")},
            "route": plan.get("route"),
            "plan_summary": {"route": plan.get("route"), "reason": plan.get("reason"),
                             "nodes": [{k: n.get(k) for k in ("id", "status")} for n in plan.get("nodes", [])]},
            "claim_statuses": [{"text": c["text"], "status": c["status"]} for c in d["claims"]],
        },
    )  # fmt: skip
