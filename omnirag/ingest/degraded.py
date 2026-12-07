"""Degraded ingestion: what a stored source lacks because a model call, the sandbox or the parser checks failed.

Recorded in the source meta under `degraded` as `{kind: reason}`:
- `card`: the source card was written without the model (fallback card); rebuilt on the next ingest;
- `parsergen`: no generated parser, the file was stored as plain text; reason `sandbox_unavailable` or `llm_error`
  (transient: retried on the next ingest even when the file is unchanged), `checks_failed` or `error` (an unexpected
  exception of the parser generator; both permanent: retried only with `retry_degraded`, e.g.
  `omnirag ingest --retry-degraded`); or `partial`: the generated parser was salvaged (omnirag/parsergen: it failed
  only on coverage, at `parsergen.salvage_min_coverage` or more), so the source holds its tables and the file's
  plain text; also retried only with `retry_degraded` (or at the end of the same ingest, when a full parser for its
  format was registered later);
- `images`: some of the file's images could not be described; the file is re-processed on the next ingest (images
  already described come from the vision cache).

Automatic retries are bounded: the source meta counts them (`degraded_retries`, carried from one stored version of
an unchanged file to the next and dropped once nothing is degraded); after `ingest.max_degraded_retries` the source is
kept as it is until `retry_degraded`. A caller that needs a stable index (the evaluation's later repetitions) passes
`reprocess_degraded=False` to ingestion: nothing unchanged is re-processed then.
"""

from __future__ import annotations

from omnirag.store.store import Store

DEGRADED_KEY = "degraded"
CARD, PARSERGEN, IMAGES = "card", "parsergen", "images"
SANDBOX_UNAVAILABLE, LLM_ERROR, CHECKS_FAILED, ERROR = "sandbox_unavailable", "llm_error", "checks_failed", "error"
RETRIED_PARSERGEN = frozenset({SANDBOX_UNAVAILABLE, LLM_ERROR})  # transient: retried automatically
OUTCOME_KEY = "parsergen_outcome"  # Detection.meta: why the parser generator produced no parser (a reason above)
RETRIES_KEY = "degraded_retries"  # source meta: automatic re-processings of this degraded source so far


def degraded(meta: dict | None) -> dict[str, str]:
    d = (meta or {}).get(DEGRADED_KEY)
    return {str(k): str(v) for k, v in d.items()} if isinstance(d, dict) else {}


def retries(meta: dict | None) -> int:
    try:
        return int((meta or {}).get(RETRIES_KEY) or 0)
    except (TypeError, ValueError):
        return 0


def retry_due(meta: dict | None, retry_degraded: bool, max_retries: int | None) -> bool:
    """An automatic retry is still allowed (fewer than `max_retries` so far; None: unbounded); `retry_degraded`
    always allows one."""
    return retry_degraded or max_retries is None or retries(meta) < max_retries


def reparse_reason(
    meta: dict | None, retry_degraded: bool = False, sandbox_down: bool = False, max_retries: int | None = None
) -> str | None:
    """Why an unchanged file must be parsed again (None: keep it). `sandbox_down`: the sandbox failed its preflight in
    this run, so a source degraded by an unavailable sandbox is kept as it is until the sandbox is back.
    `max_retries` (`ingest.max_degraded_retries`): automatic retries already made stop further ones."""
    d = degraded(meta)
    if not retry_due(meta, retry_degraded, max_retries):
        return None
    reasons = []
    pg = d.get(PARSERGEN)
    if pg and (retry_degraded or pg in RETRIED_PARSERGEN) and not (pg == SANDBOX_UNAVAILABLE and sandbox_down):
        reasons.append(f"parsergen: {pg}")
    if d.get(IMAGES):
        reasons.append(f"images: {d[IMAGES]}")
    return "; ".join(reasons) or None


def card_degraded(meta: dict | None) -> bool:
    return CARD in degraded(meta)


def mark(store: Store, source_id: str, kind: str, reason: str | None) -> None:
    """Set (or with None clear) one degraded kind of a stored source; a source that is gone is ignored."""
    try:
        current = degraded(store.get_source(source_id).meta)
    except KeyError:
        return
    if reason is None and kind not in current:
        return
    if reason is None:
        current.pop(kind, None)
    else:
        current[kind] = reason
    updates: dict = {DEGRADED_KEY: current or None}
    if not current:
        updates[RETRIES_KEY] = None  # nothing degraded any more: the retry count goes too
    store.update_source_meta(source_id, updates)


def count_retry(store: Store, source_id: str) -> None:
    """One more automatic retry of a stored degraded source (e.g. its fallback card written again)."""
    try:
        n = retries(store.get_source(source_id).meta)
    except KeyError:
        return
    store.update_source_meta(source_id, {RETRIES_KEY: n + 1})


__all__ = [
    "CARD", "CHECKS_FAILED", "DEGRADED_KEY", "ERROR", "IMAGES", "LLM_ERROR", "OUTCOME_KEY", "PARSERGEN",
    "RETRIED_PARSERGEN", "RETRIES_KEY", "SANDBOX_UNAVAILABLE", "card_degraded", "count_retry", "degraded", "mark",
    "reparse_reason", "retries", "retry_due",
]  # fmt: skip
