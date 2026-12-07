"""Ranking feedback (proposal 5.5): retrieval as a ranking problem, judged by the answer's own verified citations.

For each answered question (`components.feedback_log`, on by default) the pipeline logs every tool call of the
question's agent run (`ToolContext.tool_log`: main loop, planner nodes and research sub-agents; not the verifier's own
calls) and, once verification is done, computes against the set of evidence ids cited by claims whose final status is
`verified` or `revised` (a revision that then passed verification):

- per `search` call: its ranked result ids with their fused / BM25 / dense ranks; hit@k (a verified-cited id in the top
  k), the reciprocal rank of the first verified-cited id, nDCG@k with binary relevance = verified-cited, and the
  verified-cited ids this call missed that came from other calls (or from verification), each with the rank this
  call's query gave it over the whole index (`HybridIndex.rank_of`; no model call). The cutoff k is
  `feedback.k`, fixed so that configurations with another `retrieval.top_k` compare.
- per `run_sql` call: its `sql:` id and the lineage row ids (`row:<table>:<rid>`, capped), and which were cited.
- per `read_source` call: the target (arguments) and the ids it produced, and which were cited.

nDCG@k's ideal DCG counts every searchable relevant id of the question (up to k), including ones a call's own
`sources` / `kinds` filters excluded, so a narrowly filtered call scores below 1 even when it ranked all relevant ids it
could see first (their ranks in `missed` then have `"candidate": false`).

Relevance for ranking is limited to ids a search can return (chunks of the index); a question answered from SQL alone
has no searchable relevant id and its search metrics are None (not measurable), never 0. Without verification (or
when nothing passed it) there is no relevance signal and every metric is None.

The full record is appended to `<run_dir>/feedback.jsonl`; `summary` is the compact `QAResult.retrieval_feedback`.
The signal is self-supervised: no gold data is read here (omnirag/ never reads eval/). Recording only: nothing here
changes answers, prompts or tool lists.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from omnirag.answer import Claim
from omnirag.store.evidence import row_id

FEEDBACK_FILE = "feedback.jsonl"
VERIFIED_STATUSES = ("verified", "revised")  # final statuses whose citations count as relevant
MAX_RESULT_IDS = 50  # ranked ids of one search call written to the record
MAX_MISSED_SUMMARY = 20  # missed fused ranks listed in the compact summary

_FILE_LOCKS: dict[str, threading.Lock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def verified_cited(claims: list[Claim]) -> list[str]:
    """Evidence ids cited by claims whose final status is verified (or revised, i.e. revised and then verified), in
    order of first appearance."""
    out: list[str] = []
    for c in claims:
        if c.status in VERIFIED_STATUSES:
            out += [i for i in c.evidence_ids if i not in out]
    return out


def ranking_metrics(ranked: list[str], relevant: set[str], k: int) -> dict[str, Any]:
    """hit@k, reciprocal rank (first relevant id anywhere in `ranked`) and nDCG@k with binary relevance; all None when
    `relevant` is empty (nothing this call could have found)."""
    if not relevant:
        return {"hit_at_k": None, "rr": None, "ndcg_at_k": None}
    first = next((i for i, x in enumerate(ranked, 1) if x in relevant), None)
    dcg = sum(1.0 / math.log2(i + 1) for i, x in enumerate(ranked[:k], 1) if x in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return {
        "hit_at_k": any(x in relevant for x in ranked[:k]),
        "rr": round(1.0 / first, 4) if first else 0.0,
        "ndcg_at_k": round(dcg / ideal, 4) if ideal else None,
    }


def _origins(calls: list[dict], lineage_cap: int) -> tuple[dict[str, int], list[dict]]:
    """(evidence id -> index of the first call that produced it, the run_sql call records)."""
    origin: dict[str, int] = {}
    sql_calls: list[dict] = []
    for n, call in enumerate(calls):
        for i in call.get("evidence_ids") or []:
            origin.setdefault(i, n)
        if call["tool"] == "run_sql" and not call.get("error"):
            data = call.get("data") or {}
            rows = [row_id(t, rid) for t, rids in (data.get("lineage") or {}).items() for rid in rids]
            for r in rows:
                origin.setdefault(r, n)
            sql_calls.append({"call": n, "evidence_id": data.get("evidence_id"), "lineage_ids": rows[:lineage_cap],
                              "lineage_rows": sum((data.get("lineage_counts") or {}).values()),
                              "lineage_exact": data.get("lineage_exact")})  # fmt: skip
    return origin, sql_calls


def build_record(
    qid: str, question: str, calls: list[dict], claims: list[Claim], index: Any, *, k: int, lineage_cap: int = 50,
    max_missed: int = 20,
) -> dict:  # fmt: skip
    """The feedback record of one answered question (see the module docstring). `calls` is the question's tool log,
    `index` the retrieval index the searches used (only `rows` and `rank_of` are read)."""
    relevant = verified_cited(claims)
    rel = set(relevant)
    indexed = {r["chunk_id"] for r in getattr(index, "rows", [])}
    searchable = [i for i in relevant if i in indexed]
    origin, sql_calls = _origins(calls, lineage_cap)
    searches: list[dict] = []
    reads: list[dict] = []
    for n, call in enumerate(calls):
        data = call.get("data") or {}
        if call["tool"] == "read_source" and not call.get("error"):
            ids = list(call.get("evidence_ids") or [])
            reads.append({"call": n, "target": call.get("args"), "evidence_ids": ids[:MAX_RESULT_IDS],
                          "cited": [i for i in ids if i in rel]})  # fmt: skip
        if call["tool"] != "search" or call.get("error"):
            continue
        ranks = data.get("ranks") or []
        ranked = [r["id"] for r in ranks]
        rec: dict[str, Any] = {"call": n, "query": data.get("query", (call.get("args") or {}).get("query")),
                               "k": data.get("k"), "results": ranks[:MAX_RESULT_IDS],
                               "cited": [i for i in ranked if i in rel],
                               **ranking_metrics(ranked, set(searchable), k)}  # fmt: skip
        missed = [i for i in searchable if i not in ranked][:max_missed]
        positions: dict[str, dict] = {}
        if missed and rec["query"] and hasattr(index, "rank_of"):
            f = data.get("filters") or {}
            try:
                positions = index.rank_of(str(rec["query"]), missed, source_ids=f.get("source_ids"),
                                          kinds=f.get("kinds"), exclude_source_ids=set(f.get("exclude_source_ids") or ()))  # fmt: skip
            except Exception:  # noqa: BLE001 - feedback never breaks an answer; the ranks stay unknown
                positions = {}
        rec["missed"] = [{"id": i, "from": _from(calls, origin.get(i)),
                          **{key: (positions.get(i) or {}).get(key) for key in ("fused", "bm25", "dense")},
                          "candidate": (positions.get(i) or {}).get("candidate")} for i in missed]  # fmt: skip
        searches.append(rec)
    by_tool: dict[str, int] = {}
    for i in relevant:
        t = _from(calls, origin.get(i))
        by_tool[t] = by_tool.get(t, 0) + 1
    return {"qid": qid, "question": question, "k": k, "verified_ids": relevant, "searchable_verified_ids": searchable,
            "verified_by_tool": by_tool, "searches": searches, "sql": [
                {**s, "cited": [i for i in [s["evidence_id"], *s["lineage_ids"]] if i in rel]} for s in sql_calls],
            "reads": reads}  # fmt: skip


def _from(calls: list[dict], n: int | None) -> str:
    """The tool that produced an id, or "verify" for an id no logged call produced (the verifier attached it)."""
    return calls[n]["tool"] if n is not None else "verify"


def _mean(values: list) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def summary(record: dict) -> dict:
    """The compact `QAResult.retrieval_feedback`: counts and per-question means over the measurable search calls."""
    s = record["searches"]
    measured = [x for x in s if x["hit_at_k"] is not None]
    missed = sorted(m["fused"] for x in s for m in x["missed"] if m.get("fused") is not None)
    return {
        "k": record["k"],
        "verified_ids": len(record["verified_ids"]),
        "searchable_verified_ids": len(record["searchable_verified_ids"]),
        "verified_by_tool": record["verified_by_tool"],
        "search_calls": len(s),
        "measured_search_calls": len(measured),
        "sql_calls": len(record["sql"]),
        "read_calls": len(record["reads"]),
        "hit_at_k": _mean([float(x["hit_at_k"]) for x in measured]),
        "mrr": _mean([x["rr"] for x in measured]),
        "ndcg_at_k": _mean([x["ndcg_at_k"] for x in measured]),
        "any_hit_at_k": any(x["hit_at_k"] for x in measured) if measured else None,
        "missed": sum(len(x["missed"]) for x in s),
        "missed_fused_ranks": missed[:MAX_MISSED_SUMMARY],
    }


def append(run_dir: str | Path, record: dict, redact: Callable[[str], str] | None = None) -> Path:
    """Append `record` as one JSON line to `<run_dir>/feedback.jsonl` (thread-safe within the process); `redact`
    (the tracer's) removes registered secrets and key-shaped strings, as in the trace."""
    path = Path(run_dir) / FEEDBACK_FILE
    line = json.dumps(record, ensure_ascii=False, default=str)
    line = redact(line) if redact is not None else line
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.setdefault(str(path.resolve()), threading.Lock())
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return path
