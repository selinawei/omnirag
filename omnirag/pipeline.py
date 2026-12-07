"""The OmniRAG orchestrator (v1): ingestion end to end, and question answering through the agent loop.

`answer` runs the stages in order; later tasks insert stages behind `components.*` (planner before the loop,
reflection and verification after it). Each question gets its own tracer view (`tracer.for_question(qid)`), and the
LLM client and retrieval index are re-bound to it, so every span of the question carries its qid.
"""

from __future__ import annotations

import copy
import json
import logging
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path

from omnirag import feedback as fb
from omnirag import memory as mem
from omnirag.agent import ToolContext, build_tools, run_loop, self_check
from omnirag.agent.direct import run_direct_read, select_sources
from omnirag.agent.loop import LoopResult, add_usage, empty_usage
from omnirag.agent.planner import PlanRun, run_planner
from omnirag.agent.prompts import prompt_set, system_prompt
from omnirag.agent.reflect import run_reflection
from omnirag.agent.research import research_enabled
from omnirag.agent.singleshot import run_single_shot
from omnirag.answer import QAResult, cited_ids, parse_abstention, split_claims
from omnirag.config import Config, ConfigError
from omnirag.ingest import degraded as dg
from omnirag.ingest.cards import build_cards, cards_for_prompt
from omnirag.ingest.fingerprint import FINGERPRINT_KEY, SETTINGS_KEY, drift, ingest_fingerprint, ingest_settings
from omnirag.ingest.pipeline import IngestReport, UnknownHandler, ingest
from omnirag.llm import LLMClient, Transport
from omnirag.parsergen import make_unknown_handler
from omnirag.retrieve import HybridIndex, IndexMismatchError
from omnirag.retrieve.index import RETRIEVAL_DIR
from omnirag.store import Store
from omnirag.store.render import UNRESOLVED, render_evidence
from omnirag.store.store import OMNI_FILE
from omnirag.tools import ToolSpec
from omnirag.trace import Tracer
from omnirag.verify import verify
from omnirag.verify.retry import accept, retry_hint, retry_trigger
from omnirag.versions import versions_active

MODES = ("fast", "thorough")
BASE_TOOLS = frozenset({"search", "read_source", "read_source_card", "run_sql", "calculate"})


INGEST_COMPONENTS = ("two_paths", "parsergen")  # switches that shape what ingestion stores
INGEST_META_KEY = "ingest_components"
log = logging.getLogger(__name__)


def check_ingest_components(store: Store, config: Config, *, record: bool = False) -> str | None:
    """The index was built with the components the config now asks for, else `IndexMismatchError`; returns a warning
    (also logged) when the rest of the ingestion fingerprint drifted (omnirag/ingest/fingerprint.py), else None.

    The ingest-time switches (`INGEST_COMPONENTS`) are stored in the store meta by `ingest`. A store without that
    record (built before it existed) counts as built with the defaults (all on) and is logged. `record=True` (ingest)
    writes the records (switches, fingerprint and its settings) once the check passes, if the index has none yet.
    """
    raw = store.get_meta(INGEST_META_KEY)
    if raw is None:
        built = dict.fromkeys(INGEST_COMPONENTS, True)
        if store.list_sources():
            log.warning("index %s has no ingest-time component record; assuming the defaults (all on)", store.index_dir)
    else:
        built = {**dict.fromkeys(INGEST_COMPONENTS, True), **json.loads(raw)}
    for name in INGEST_COMPONENTS:
        want = bool(config.components[name])
        if built[name] != want and (raw is not None or store.list_sources()):
            raise IndexMismatchError(
                f"the index at {store.index_dir} was ingested with components.{name}={str(built[name]).lower()} but "
                f"this configuration has components.{name}={str(want).lower()}; ingest into a separate index "
                "directory for this configuration"
            )
    if record and raw is None:
        store.set_meta(INGEST_META_KEY, json.dumps({n: bool(config.components[n]) for n in INGEST_COMPONENTS}))
    current, fp = ingest_settings(config), ingest_fingerprint(config)
    recorded_fp = store.get_meta(FINGERPRINT_KEY)
    if recorded_fp is None:
        if record:
            store.set_meta(FINGERPRINT_KEY, fp)
            store.set_meta(SETTINGS_KEY, json.dumps(current, sort_keys=True, default=str))
        return None
    if recorded_fp == fp:
        return None
    try:
        changed = drift(json.loads(store.get_meta(SETTINGS_KEY) or "{}"), current)
    except ValueError:
        changed = []
    warning = (f"the index at {store.index_dir} was built with ingestion fingerprint {recorded_fp}, this configuration "
               f"has {fp} ({', '.join(changed[:8]) or 'settings differ'}); sources ingested earlier keep the old "
               "settings: ingest into a separate index directory to apply them")  # fmt: skip
    log.warning(warning)
    return warning


INGEST_LOCK_FILE = ".ingest.lock"


@contextmanager
def ingest_file_lock(index_dir: Path) -> Iterator[None]:
    """An exclusive lock on `<index_dir>/.ingest.lock` for one ingestion (blocking): `omnirag ingest`, the server's
    /api/ingest and `omnirag watch` on one index never write it at the same time. No-op where `fcntl` is missing."""
    try:
        import fcntl
    except ImportError:  # pragma: no cover - not POSIX
        yield
        return
    with open(Path(index_dir) / INGEST_LOCK_FILE, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def history_messages(history: list[dict] | None, n: int) -> list[dict]:
    """The last `n` user/assistant turns of `history` with non-empty text content."""
    prior = [
        {"role": m["role"], "content": m["content"]}
        for m in history or []
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str) and m["content"].strip()
    ]  # fmt: skip
    return prior[-n:] if n > 0 else []


def history_context(prior: list[dict], chars: int) -> str:
    """The conversation's earlier user turns (text only, each cut at `chars`; isolation: no assistant replies, agent
    messages or SQL) as text appended to the question for reflection and verification, so a follow-up such as "and in
    Q3?" is checked in its context; "" without earlier user turns."""
    users = [" ".join(str(m["content"]).split())[:chars] for m in prior if m.get("role") == "user"]
    if not users:
        return ""
    return "\n\nEarlier questions in this conversation (context for this follow-up):\n" + "\n".join(
        f"- {u}" for u in users
    )


def question_with_history(question: str, prior: list[dict], chars: int) -> str:
    """The question for reflection: the question, then `history_context` (verification gets the two apart, so only the
    current question's numbers count as given)."""
    return question + history_context(prior, chars)


def question_usage(tracer: Tracer, qid: str) -> dict[str, float]:
    """Tokens, cost and GPU seconds of every span recorded for `qid` (the tracer's running per-question totals)."""
    t = tracer.question_totals(qid)
    return {**empty_usage(), **{k: t[k] for k in ("prompt_tokens", "completion_tokens", "cost_usd", "gpu_s")}}


def index_matches_store(index: HybridIndex, store: Store) -> bool:
    """True when the index holds exactly the store's chunks (so the same source ids)."""
    return {r["chunk_id"] for r in index.rows} == {c.chunk_id for c in store.iter_chunks()}


class OmniRAG:
    """`OmniRAG(config, index_dir).answer(question, history=None, mode="fast") -> QAResult`.

    `run_dir` holds the run's `trace.jsonl` (default `<paths.runs_dir>/<timestamp>-<id>`); `transport` replaces the
    HTTP transport (tests). Keys are checked per operation (`preflight`, `Config.preflight`): `ingest` resolves the
    endpoint and API key of the ingestion roles, `answer` those of the answering roles (agent stages and verifiers),
    each before any model work, so a missing key is a ConfigError up front, never a failure in the middle of an
    answer, and ingesting never needs the verifier's key. `omnirag serve` checks both up front.
    """

    def __init__(
        self,
        config: Config,
        index_dir: str | Path,
        *,
        run_dir: str | Path | None = None,
        transport: Transport | None = None,
        migrate: bool = True,
    ) -> None:
        prompt_set(config)  # an unknown prompts.variant fails here, not at the first question
        self.config = config
        self.index_dir = Path(index_dir)
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        run_dir = Path(run_dir) if run_dir is not None else Path(config.paths.runs_dir) / run_id
        self.tracer = Tracer(run_dir, run_id, keep_records=config.trace.keep_records)
        self.run_dir = run_dir  # trace.jsonl and (components.feedback_log) feedback.jsonl
        self.trace_path = run_dir / "trace.jsonl"
        self.llm = LLMClient(config, self.tracer, transport=transport)
        self._store: Store | None = None
        self._index: HybridIndex | None = None
        self._index_stamp: float | None = None  # mtime of the loaded index's meta.json (rebuilt elsewhere: reload)
        self._lock = threading.Lock()
        self.ingest_lock = threading.Lock()  # one ingestion at a time in this process (server, `omnirag watch`)
        self.migrate = migrate  # False: an older store is opened as it is, read only (Store.open)

    def preflight(self, *, answering: bool = True, ingestion: bool = False, memory: bool = False) -> None:
        """ConfigError naming every role of the operation without an endpoint or API key (before any model work);
        `memory`: also the `memory` role of the interactive entries (when `components.memory` is on)."""
        what = " and ".join(w for w, on in (("answering", answering), ("ingestion", ingestion), ("memory", memory))
                            if on)  # fmt: skip
        roles = self.config.roles_in_use(answering=answering, ingestion=ingestion, memory=memory)
        self.config.preflight(roles, f"OmniRAG {what}")

    # ------------------------------------------------------------------ resources

    @property
    def store(self) -> Store:
        with self._lock:
            if self._store is None:
                store = Store.open(self.index_dir, migrate=self.migrate)
                check_ingest_components(store, self.config)
                self._store = store
            return self._store

    def _stamp(self) -> float | None:
        try:
            return (self.index_dir / RETRIEVAL_DIR / "meta.json").stat().st_mtime
        except OSError:
            return None

    @property
    def index(self) -> HybridIndex:
        """The retrieval index; loaded again when another process (e.g. `omnirag watch`) rebuilt it since."""
        store = self.store  # a missing store is reported before a missing index
        with self._lock:
            if self._index is not None and self._index_stamp is not None and self._stamp() != self._index_stamp:
                self._index = None
            if self._index is None:
                stamp = self._stamp()
                index = HybridIndex.load(store.index_dir, self.llm, self.config, self.tracer)
                if not index_matches_store(index, store):
                    raise IndexMismatchError(
                        "the retrieval index does not match the store (sources changed since it was built); "
                        "run ingest again"
                    )
                self._index, self._index_stamp = index, stamp
            return self._index

    def _llm_for(self, tracer: Tracer) -> LLMClient:
        """The shared client (transport, concurrency limits, cost meter) recording into `tracer`."""
        llm = copy.copy(self.llm)
        llm.tracer = tracer
        return llm

    def new_context(self, tracer: Tracer | None = None) -> ToolContext:
        """A fresh per-question tool context whose model calls and searches record into `tracer`."""
        tracer = tracer or self.tracer
        llm = self._llm_for(tracer)
        index = copy.copy(self.index)  # shares rows, embeddings, BM25 and the query cache
        index.llm, index.tracer = llm, tracer
        return ToolContext(self.store, index, self.config, llm, tracer)

    # ------------------------------------------------------------------ ingestion

    def ingest(
        self, root: str | Path, *, unknown_handler: UnknownHandler | None = None, retry_degraded: bool = False,
        reprocess_degraded: bool = True, paths: Iterable[str] | None = None, removed: Iterable[str] = (),
    ) -> IngestReport:  # fmt: skip
        """Ingest `root` (parse, store, read images), write cards for new or changed sources, build the index.

        `paths` limits the run to those relpaths and `removed` archives (or deletes) the named files that are gone
        (`omnirag watch`; omnirag/ingest/pipeline.py). The index update is incremental: only chunks of added or
        changed sources are embedded (`HybridIndex.build`). The run holds the index directory's ingest file lock, so
        ingestions of one index by several processes run one after the other.

        Formats without a built-in parser go to parser generation (`components.parsergen`; omnirag/parsergen) unless
        `unknown_handler` is given. Degraded sources (omnirag/ingest/degraded.py) are re-processed even when their
        file is unchanged: a fallback card is written again, a file whose images could not be described or whose
        parser generation hit an unavailable sandbox or a model error is parsed again, each at most
        `ingest.max_degraded_retries` times (counted in the source meta); a generated parser that failed its checks
        (or raised), and a source out of automatic retries, only with `retry_degraded`. `reprocess_degraded=False`
        keeps every unchanged source as stored (fallback cards included), so the index does not change between the
        evaluation's repetitions; new, changed and failed files are still ingested.
        """
        self.preflight(answering=False, ingestion=True)
        tracer = self.tracer.for_question("ingest")
        llm = self._llm_for(tracer)
        with self._lock:
            if self._store is None:
                exists = (self.index_dir / OMNI_FILE).exists()
                opened = Store.open(self.index_dir) if exists else Store.create(self.index_dir)
                check_ingest_components(opened, self.config, record=True)  # a mismatch leaves the store unbound
                self._store = opened
            store = self._store
        drift_warning = check_ingest_components(store, self.config, record=True)
        if unknown_handler is None:
            unknown_handler = make_unknown_handler(self.config, llm, tracer, store.index_dir)
        with ingest_file_lock(store.index_dir):
            return self._ingest(store, Path(root), llm, tracer, unknown_handler, retry_degraded, reprocess_degraded,
                                paths, removed, drift_warning)  # fmt: skip

    def _ingest(
        self, store: Store, root: Path, llm: LLMClient, tracer: Tracer, unknown_handler: UnknownHandler | None,
        retry_degraded: bool, reprocess_degraded: bool, paths: Iterable[str] | None, removed: Iterable[str],
        drift_warning: str | None,
    ) -> IngestReport:  # fmt: skip
        report = ingest(root, store, self.config, llm, tracer, unknown_handler=unknown_handler,
                        retry_degraded=retry_degraded, reprocess_degraded=reprocess_degraded, paths=paths,
                        removed=removed)  # fmt: skip
        if drift_warning:
            report.warnings.append(drift_warning)
        changed = {f.source_id for f in report.files if f.status in ("ingested", "updated") and f.source_id}
        sources = store.list_sources()
        no_card = {s.source_id for s in sources if store.get_card(s.source_id) is None}
        fallback_cards = set()  # written again (the index is unaffected), within the automatic retry limit
        if reprocess_degraded or retry_degraded:
            limit = self.config.ingest.max_degraded_retries
            fallback_cards = {s.source_id for s in sources if s.source_id not in changed and dg.card_degraded(s.meta)
                              and dg.retry_due(s.meta, retry_degraded, limit) and s.current}  # fmt: skip
            for sid in fallback_cards:
                dg.count_retry(store, sid)
        if changed | no_card | fallback_cards:
            build_cards(store, llm, tracer, only=changed | no_card | fallback_cards)
        index = None
        if not changed and not no_card:
            try:
                index = HybridIndex.load(store.index_dir, self.llm, self.config, self.tracer)
            except IndexMismatchError:
                index = None
            if index is not None and not index_matches_store(index, store):
                index = None  # e.g. a source removed after a failed re-ingest, or an interrupted earlier build
        if index is None:
            index = HybridIndex.build(store, llm, self.config, tracer)  # incremental: unchanged chunks keep vectors
            index.llm, index.tracer = self.llm, self.tracer
            if index.n_truncated:
                report.embed_truncated = index.n_truncated
                report.warnings.append(f"{index.n_truncated} chunk(s) embedded truncated to "
                                       f"{self.config.retrieval['embed_max_chars']} characters")
        with self._lock:
            self._index, self._index_stamp = index, self._stamp()
        return report

    # ------------------------------------------------------------------ answering

    def answer(
        self, question: str, history: list[dict] | None = None, mode: str = "fast", *, qid: str | None = None
    ) -> QAResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.preflight(answering=True)  # every key the answer needs, before any model work
        t0 = time.perf_counter()
        qid = qid or f"q-{uuid.uuid4().hex[:10]}"
        tracer = self.tracer.for_question(qid)
        thorough = mode == "thorough" or bool(self.config.components["thorough"])
        mode = "thorough" if thorough else mode
        prior = history_messages(history, int(self.config.limits["max_history_messages"]))
        span_input = {"question": question, "mode": mode, "history_messages": len(prior)}
        earlier = history_context(prior, self.config.agent.history_chars)
        with tracer.span("answer", "step", name="answer", input=span_input) as span:
            ctx = self.new_context(tracer)
            if self.config.components["feedback_log"]:
                ctx.tool_log = []  # recording only (omnirag/feedback.py): the calls run exactly as without it
            agentic = bool(self.config.components["agentic"])
            plan, text, steps, abstained, reflection = self._compose(ctx, question, prior, earlier, thorough)
            verification = None
            if text and not abstained and self.config.components["verification"]:
                # isolated: only the question, the draft and fresh tool contexts (no agent messages, SQL or reasoning)
                draft_text = text
                verification = verify(question, text, split_claims(text), lambda: self.new_context(tracer),
                                      context=earlier)  # numbers of earlier turns are checked, not given
                retry = self._retry(verification, ctx, tracer, question, prior, earlier, thorough) if agentic else None
                if retry is not None and retry.get("accepted"):
                    plan, verification = retry.pop("plan"), retry.pop("verification")
                    steps = [*steps, *retry.pop("steps")]
                else:
                    steps = [*steps, *(retry.pop("steps") if retry else [])]
                    retry = {k: v for k, v in (retry or {}).items() if k not in ("plan", "verification")} or None
                text, steps = verification.answer, steps + verification.steps
                if retry is not None:
                    verification.summary = {**(verification.summary or {}), "retry": retry}
            result = self._result(question, text, steps, mode, ctx)
            result.plan = plan.record() if plan else None
            if abstained:
                result.abstained, result.abstain_reason = True, reflection.abstain_reason
            if verification is not None:
                result.draft_answer = None if verification.skipped or verification.error else draft_text
                result.claims = verification.claims  # removed claims included, with per-claim results
                result.verification_summary = verification.summary or None  # draft-vs-final claim counts
                if verification.abstained:
                    result.abstained, result.abstain_reason = True, verification.abstain_reason
            span.set_output({"answer": text, "abstained": result.abstained, "cited": list(result.evidence)})
        result.usage = question_usage(self.tracer, qid)
        result.latency_s = round(time.perf_counter() - t0, 3)
        if ctx.tool_log is not None:  # after the latency: recording does not count as answering time
            result.retrieval_feedback = self._feedback(qid, question, ctx, result)
        return result

    def _compose(self, ctx: ToolContext, question: str, prior: list[dict], earlier: str, thorough: bool,
                 hint: str | None = None) -> tuple[PlanRun | None, str, list[dict], bool, object]:  # fmt: skip
        """One agent pass before verification: plan, draft (with `hint` after the question: a retry), reflection and
        the thorough self-check. Returns (plan, text, steps, abstained by reflection, reflection)."""
        agentic = bool(self.config.components["agentic"])
        reflection = None
        route = select_sources(question, ctx)[0] if agentic and hint is None else None  # R4: a retry takes the tools
        if route is not None:  # small input: its sources read whole in one call (no planner, no tool loop)
            plan, draft = None, run_direct_read(question, ctx, route, prior)
        elif agentic:
            plan = self._plan(ctx, question, prior)
            draft = self._draft(ctx, question, prior, plan, hint)
        if agentic:
            if self.config.components["reflection"]:
                # rules + one structured check; gaps go back to the same loop; still insufficient -> abstain
                reflection = run_reflection(
                    question + earlier,
                    draft,
                    ctx,
                    self._tools(ctx)[1],
                    max_steps=self._main_turns(),
                    expected_evidence=plan.expected_evidence if plan else None,
                )
                draft = reflection.draft
        else:
            # ablation: one retrieval + one tool-free answer call; planner, research and reflection need tools
            # and do not run; verification still checks the answer below
            plan, draft = None, run_single_shot(question, ctx, prior)
        text, steps = (reflection.answer if reflection else draft.text), list(draft.steps)
        abstained = reflection is not None and reflection.abstained  # no self-check or verification then
        if thorough and agentic and text and not abstained:
            check = self_check(draft.messages, text, ctx)
            text = check.text
            event = {"agent": "main", "event": "self_check", "revised": check.revised}
            steps.append({**event, "note": check.note} if check.note else event)
        return plan, text, steps, abstained, reflection

    def _retry(self, verification, ctx: ToolContext, tracer: Tracer, question: str, prior: list[dict], earlier: str,
               thorough: bool) -> dict | None:  # fmt: skip
        """Verify-and-retry (`verify.retry_hint`, freeze-8 F4; omnirag/verify/retry.py): when the verified lead's first
        number is an unconfirmed mismatch, one more agent pass (guided: "your lead number could not be confirmed"
        after the question, never the recomputed values; unguided: a neutral line of the same length), verified from
        scratch by a new verifier; it is accepted only when its lead number then matches one of those fresh
        recomputes and differs from the first draft's (`retry.accept`).
        Returns None (no retry), or the record `{mode, trigger, accepted, reason, retry_draft, steps[, plan,
        verification]}` (plan and verification of an accepted retry)."""
        mode = self.config.verify.retry_hint
        if mode == "off" or verification.abstained or verification.skipped or verification.error:
            return None
        trigger = retry_trigger(verification.claims)
        if trigger is None:
            return None
        hint = retry_hint(mode)
        with tracer.span("verify.retry", "step", name="retry", input={"mode": mode, "trigger": trigger,
                                                                        "hint": hint}) as span:  # fmt: skip
            ctx2 = self.new_context(tracer)
            ctx2.tool_log = ctx.tool_log  # ranking feedback records the retry's tool calls too
            plan2, text2, steps2, abstained2, _ = self._compose(ctx2, question, prior, earlier, thorough, hint)
            out = {"mode": mode, "trigger": trigger, "accepted": False, "retry_draft": text2 or None}
            steps = [{"agent": "main", "event": "verify_retry", "mode": mode, "trigger": trigger["why"]},
                     *({**st, "retry": True} for st in steps2)]  # fmt: skip
            if not text2 or abstained2 or parse_abstention(text2)[0]:
                out["reason"] = "the retry abstained or gave no answer"
            else:
                # a new verifier: its recompute cache is empty, so the lead is recomputed after the retry
                v2 = verify(question, text2, split_claims(text2), lambda: self.new_context(tracer), context=earlier)
                ok, why = (False, "the retry's verification abstained") if v2.abstained else accept(
                    verification.claims, v2.claims)  # fmt: skip
                out["fresh_recomputes"] = (v2.summary.get("work") or {}).get("recomputes")
                if ok:
                    out.update(accepted=True, reason=why, plan=plan2,
                               verification=v2)  # fmt: skip (its verification steps are added by the caller)
                else:
                    out["reason"] = f"{why}: the first answer stays"
                    steps += [{**st, "retry": True} for st in v2.steps]
            steps.append({"agent": "main", "event": "verify_retry_done", "accepted": out["accepted"],
                          "reason": out["reason"]})  # fmt: skip
            span.set_output({k: v for k, v in out.items() if k not in ("plan", "verification")})
            out["steps"] = steps
        return out

    # ------------------------------------------------------------------ confirmed memory (omnirag/memory.py)

    def propose_memory(
        self, question: str, history: list[dict] | None = None, *, qid: str | None = None,
        conversation_id: str | None = None,
    ) -> list[dict]:  # fmt: skip
        """Memory proposals from the user's turns of an interactive conversation (REST/UI chat, `omnirag ask
        --propose-memory`); [] when `components.memory` is off. `answer` never calls this."""
        if not mem.memory_active(self.config):
            return []
        self.preflight(answering=False, memory=True)
        tracer = self.tracer.for_question(qid) if qid else self.tracer.for_question("memory")
        return mem.propose(question, history, self.new_context(tracer), qid=qid, conversation_id=conversation_id)

    def memory_items(self) -> list[dict]:
        return mem.list_items(self.store)

    def _memory_on(self) -> None:
        if not mem.memory_active(self.config):
            raise ConfigError("confirmed memory is off in this configuration (components.memory=false)")

    def confirm_memory(self, proposal: dict, resolution: str | None = None, conflicts: list[str] | None = None) -> dict:
        """Confirm a proposal: stored, or a conflict to resolve (`mem.confirm`); the index is updated in place."""
        self._memory_on()
        self.preflight(answering=False, memory=True)
        ctx = self.new_context(self.tracer.for_question("memory"))
        return mem.confirm(proposal, ctx, self._memory_write, resolution=resolution, conflicts=conflicts)

    def delete_memory(self, evidence_id: str) -> dict:
        """Delete one memory item from the store and the index (its id then resolves to "deleted memory"). Allowed
        with `components.memory` off too: the user can view and delete memories at any time."""
        self._memory_write(lambda store: mem.delete_item(store, evidence_id))
        return {"status": "deleted", "evidence_id": evidence_id}

    def _memory_write(self, fn, undo=None):
        """`fn(store)` under the ingestion locks (this process's and the index directory's file lock), then the
        retrieval index is updated incrementally (only a new item is embedded) and swapped in. When that update fails
        (e.g. the embedding endpoint is down), `undo(store, out)` takes the write back (a stored item is not kept
        without its index entry, so a retry cannot duplicate it) and the error is raised."""
        store = self.store
        self.index  # noqa: B018 - a missing or mismatched index is reported before anything is written
        tracer = self.tracer.for_question("memory")

        def sync() -> None:
            current = self._index
            if current is None or not index_matches_store(current, store):
                index = HybridIndex.build(store, self._llm_for(tracer), self.config, tracer)
                index.llm, index.tracer = self.llm, self.tracer
                with self._lock:
                    self._index, self._index_stamp = index, self._stamp()

        with self.ingest_lock, ingest_file_lock(store.index_dir):
            try:
                out = fn(store)
            except BaseException:
                sync()  # also after a failed write, so the index never lags the store
                raise
            try:
                sync()
            except BaseException:
                if undo is not None:
                    undo(store, out)
                    with suppress(Exception):  # e.g. only deletions left: no embedding needed
                        sync()
                raise
            return out

    def _main_turns(self) -> int:
        return int(self.config.limits["main_turns"])

    def _tools(self, ctx: ToolContext) -> tuple[set[str], list[ToolSpec]]:
        """The main loop's tool names and specs (also fixes which tools `ctx` accepts)."""
        allowed = set(BASE_TOOLS) | ({"research"} if research_enabled(ctx) else set())
        if versions_active(self.config, ctx.store):  # the index holds earlier versions of files
            allowed.add("compare_versions")
        specs = build_tools(ctx, allowed)  # drops run_sql when components.two_paths is off
        return set(ctx.allowed or allowed), specs

    def _plan(self, ctx: ToolContext, question: str, prior: list[dict]) -> PlanRun | None:
        """The planner stage (router, then task DAG for complex questions); None when `components.planner` is off."""
        if not self.config.components["planner"]:
            return None
        return run_planner(question, ctx, prior)

    def _draft(self, ctx: ToolContext, question: str, prior: list[dict], plan: PlanRun | None = None,
               hint: str | None = None) -> LoopResult:  # fmt: skip
        """The main agent loop over the question (and the conversation so far); after a plan it synthesises from the
        nodes' findings, which enter as one context message, and may still call tools. `hint` (a verify-and-retry
        pass) follows the question in its user message."""
        allowed, tools = self._tools(ctx)
        cards = cards_for_prompt(self.store, "compare_versions" in allowed, memory=mem.memory_active(self.config))
        system = system_prompt(self.config, cards, allowed)
        user = f"{question}\n\n{hint}" if hint else question
        messages = [{"role": "system", "content": system}, *prior, {"role": "user", "content": user}]
        findings = plan.message() if plan else None
        if findings is None:
            return run_loop(messages, tools, ctx, self._main_turns(), agent="main")
        messages.append({"role": "user", "content": findings})
        draft = run_loop(messages, tools, ctx, self._main_turns(), agent="main", prior_tool_calls=plan.tool_calls)
        draft.steps = [*plan.steps, *draft.steps]
        draft.tool_calls += plan.tool_calls  # the nodes' calls ground the answer (guard, reflection rounds)
        draft.evidence_ids = [*plan.evidence_ids, *(i for i in draft.evidence_ids if i not in plan.evidence_ids)]
        add_usage(draft.usage, plan.usage)
        return draft

    def _feedback(self, qid: str, question: str, ctx: ToolContext, result: QAResult) -> dict | None:
        """The ranking feedback of an answered question (omnirag/feedback.py): appended to `<run_dir>/feedback.jsonl`,
        summary returned for `QAResult.retrieval_feedback`. A failure here is logged and never touches the answer."""
        s = self.config.feedback
        try:
            with ctx.lock:
                calls = list(ctx.tool_log or [])
            record = fb.build_record(qid, question, calls, result.claims, ctx.index, k=s.k,
                                     lineage_cap=s.max_lineage_ids, max_missed=s.max_missed)  # fmt: skip
            fb.append(self.run_dir, record, redact=self.tracer.redact)
            return fb.summary(record)
        except Exception as e:  # noqa: BLE001 - recording must not break answering
            log.warning("ranking feedback for %s failed: %s: %s", qid, type(e).__name__, e)
            return None

    def _result(self, question: str, text: str, steps: list[dict], mode: str, ctx: ToolContext) -> QAResult:
        abstained, reason = parse_abstention(text)
        limit = self.config.agent.evidence_chars
        evidence = {i: render_evidence(ctx.store, i, limit) for i in cited_ids(text)}
        return QAResult(
            question=question,
            answer=text,
            claims=split_claims(text),
            abstained=abstained,
            abstain_reason=reason,
            evidence=evidence,
            steps=steps,
            usage=empty_usage(),
            latency_s=0.0,
            mode=mode,
            config_fingerprint=self.config.fingerprint(),
            trace_path=str(self.trace_path),
        )


__all__ = ["MODES", "UNRESOLVED", "OmniRAG", "history_context", "history_messages", "index_matches_store", "question_usage", "question_with_history",
           "render_evidence"]
