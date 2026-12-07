"""Confirmed memory (proposal §5.5): facts the user confirmed, stored in the unified index and cited like any chunk.

Proposals. After an interactive answer (REST/UI chat, `omnirag ask --propose-memory`; never inside
`OmniRAG.answer`), one structured call of role `memory` reads only the user's turns of the conversation (the model's
answers are never shown to it) and proposes at most `memory.max_proposals` items `{text, kind, quote}`. Deterministic
filters then drop an item whose kind is unknown, whose `quote` is not a verbatim span of a user turn (whitespace
collapsed, case ignored, at least `memory.min_quote_chars` long), whose quote shares no content word with its text, or
that is already remembered (same normalised text, or a word overlap of at least
`memory.dedupe_overlap` with a stored item over the BM25 tokens). Nothing is stored without confirmation.

Confirmation. `confirm` first retrieves the top `memory.conflict_k` related chunks from memory and from the corpus
(current versions) and one structured call classifies each as conflicts | consistent | unrelated. A conflict returns
`{status: "conflict", new, existing: [{evidence_id, text, source}]}` and stores nothing; the user resolves it with
`keep_new` (store; a conflicting memory item is deleted, a conflicting corpus passage stays and the new item records
`overrides`, which the prompts' source list states), `keep_existing` (discard) or `keep_both` (store, marked
`disputed_with`). A stored item is one chunk (`kind="memory"`, section = its kind) of the built-in source `memory`
(omnirag/store/store.py), embedded and searchable, cited as `chunk:memory:c<n>`.

Deletion removes the chunk from the store and the index; its id keeps resolving, to a "deleted memory" record. The
memory source (and its line in the prompts) exists only while it holds at least one item, so with an empty memory
prompts and tool lists are exactly the core ones.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from omnirag.config import Config
from omnirag.llm import LLMError, thinking_kwargs
from omnirag.llm.client import clean_text, parse_arguments
from omnirag.retrieve.index import tokenize
from omnirag.store import ChunkSpec, Store
from omnirag.store import evidence as ev
from omnirag.store.store import MEMORY_FORMAT, MEMORY_LEDGER, MEMORY_RELPATH, MEMORY_SOURCE, memory_header

if TYPE_CHECKING:
    from omnirag.agent import ToolContext

ROLE = "memory"
COMPONENT = "memory"
KINDS = ("fact", "preference", "correction")
RELATIONS = ("conflicts", "consistent", "unrelated")
RESOLUTIONS = ("keep_new", "keep_existing", "keep_both")
MEMORY_CARD = "facts the user confirmed in earlier conversations"
PASSAGE_CHARS = 1000  # per related passage shown to the conflict call
EXISTING_CHARS = 500  # per conflicting passage returned to the user
MAX_TEXT_CHARS = 1000  # a memory item's text
MAX_QUOTE_CHARS = 2000

PROPOSE_SYSTEM = """You pick information worth remembering from a user's messages to a research assistant that \
answers questions about the user's team files. You see only the user's messages.

Propose at most {n} items that will be useful in later conversations: durable facts the user states about \
themselves, their team or their work (fact), how they want answers given (preference), or corrections of \
something they say is wrong (correction). A question on its own is not a fact; do not guess or infer beyond what \
the user wrote. If nothing is worth keeping, return no items.

Each item: "text" - one short self-contained sentence in the third person (e.g. "The user's team reports costs in \
EUR."); "kind" - fact, preference or correction; "quote" - the exact words of one user message that state it, \
copied character for character.
Reply with JSON only: {{"items": [{{"text": ..., "kind": ..., "quote": ...}}]}}."""

PROPOSE_USER = "The user's messages in this conversation, oldest first:\n\n{turns}"

CONFLICT_SYSTEM = """A user wants a new statement remembered. Compare it with each passage below (earlier memory \
items the user confirmed, and passages of the team's files) and classify each passage:
- conflicts: it states something incompatible with the new statement about the same thing (a different value, \
date, name or rule for the same subject);
- consistent: it says the same or agrees with it;
- unrelated: it is about something else.
Reply with JSON only: {"items": [{"evidence_id": ..., "relation": "conflicts" | "consistent" | "unrelated"}]}, one \
item per passage."""

CONFLICT_USER = "New statement: {text}\n\nPassages:\n\n{passages}"


def _schema(name: str, item: dict, required: list[str]) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"items": {"type": "array", "items": {
                    "type": "object", "properties": item, "required": required, "additionalProperties": False,
                }}},
                "required": ["items"],
                "additionalProperties": False,
            },
        },
    }  # fmt: skip


PROPOSE_FORMAT = _schema(
    "memory_proposals",
    {"text": {"type": "string"}, "kind": {"type": "string", "enum": list(KINDS)}, "quote": {"type": "string"}},
    ["text", "kind", "quote"],
)
CONFLICT_FORMAT = _schema(
    "memory_conflicts",
    {"evidence_id": {"type": "string"}, "relation": {"type": "string", "enum": list(RELATIONS)}},
    ["evidence_id", "relation"],
)


class MemoryRequestError(ValueError):
    """An invalid proposal, resolution or memory id (the REST API answers 400)."""


class MemoryNotFound(KeyError):
    """No stored memory item has this id (never stored, or already deleted; the REST API answers 404)."""


# --- helpers ---------------------------------------------------------------------------------------------------
def memory_active(config: Config) -> bool:
    return bool(config.components.get("memory", False))


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _collapse(text: str) -> str:
    return " ".join(str(text).split())


def normalise(text: str) -> str:
    """Lowercase words only: the "same text" test of the duplicate filter."""
    return " ".join(re.findall(r"\w+", str(text).lower()))


def overlap(a: str, b: str) -> float:
    """Jaccard overlap of the BM25 tokens of two texts (stop words removed); 0.0 when either has none."""
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def is_memory_id(evidence_id: str) -> bool:
    try:
        ref = ev.parse_evidence_id(evidence_id)
    except ValueError:
        return False
    return ref.kind == "chunk" and ref.parts[0] == MEMORY_SOURCE


def user_turns(question: str, history: list[dict] | None, config: Config) -> list[str]:
    """The user's turns of the conversation (earlier ones within `limits.max_history_messages`, then the question),
    each cut at `memory.turn_chars`. Assistant turns are never included."""
    from omnirag.pipeline import history_messages

    prior = history_messages(history, int(config.limits["max_history_messages"]))
    turns = [str(m["content"]) for m in prior if m["role"] == "user"] + [question]
    cap = config.memory.turn_chars
    return [t[:cap] for t in turns if t and t.strip()]


def _bare_quote(quote: str) -> str:
    return _collapse(quote).strip("\"'“”‘’ ")


def quote_in_turns(quote: str, turns: list[str], min_chars: int) -> bool:
    """The quote (whitespace collapsed, surrounding quote marks removed, case ignored) is a verbatim span of one user
    turn and at least `min_chars` long."""
    q = _bare_quote(quote).lower()
    if len(q) < min_chars:
        return False
    return any(q in _collapse(t).lower() for t in turns)


def quote_supports(text: str, quote: str) -> bool:
    """The quote shares at least one content word (a BM25 token: no stop word) with the item's text."""
    return bool(set(tokenize(text)) & set(tokenize(quote)))


# --- the memory source -----------------------------------------------------------------------------------------
def _memory_source(store: Store):
    try:
        src = store.get_source(MEMORY_SOURCE)
    except KeyError:
        return None
    if src.format != MEMORY_FORMAT:
        raise MemoryRequestError(f"source id {MEMORY_SOURCE!r} is taken by a corpus file ({src.relpath}); memory is "
                           "unavailable in this index")  # fmt: skip
    return src


def has_memory(store: Store) -> bool:
    """At least one memory item is stored."""
    try:
        src = _memory_source(store)
    except MemoryRequestError:
        return False
    return src is not None and any(True for _ in store.iter_chunks(MEMORY_SOURCE))


def list_items(store: Store) -> list[dict]:
    """Every stored memory item, oldest first."""
    try:
        src = _memory_source(store)
    except MemoryRequestError:
        return []
    if src is None:
        return []
    meta = src.meta.get("items") or {}
    out = []
    for c in store.iter_chunks(MEMORY_SOURCE):
        item = meta.get(c.chunk_id) or {}
        out.append({
            "evidence_id": c.chunk_id, "text": c.text, "kind": item.get("kind", c.section),
            "created_at": item.get("created_at"), "quote": item.get("quote", ""), "qid": item.get("qid"),
            "conversation_id": item.get("conversation_id"), "overrides": list(item.get("overrides") or []),
            "disputed_with": list(item.get("disputed_with") or []),
        })  # fmt: skip
    return out


def _current_chunk(store: Store, evidence_id: str, archived: set[str]) -> bool:
    """The corpus chunk is stored and belongs to a current source (not an earlier version of its file)."""
    try:
        return store.get_chunk(evidence_id).source_id not in archived
    except KeyError:
        return False


def card_lines(store: Store, overrides: bool = True) -> list[str]:
    """The memory source's lines in the prompts' source list ([] without memory items): the card line, then, when an
    item overrides corpus passages (resolution keep_new) and `overrides` (answer-side prompts; never a verifier's),
    which ones (only passages still stored in a current source: one of an archived earlier version is left out)."""
    items = list_items(store)
    if not items:
        return []
    lines = [f"- {MEMORY_SOURCE}: {MEMORY_CARD}"]
    over = []
    if overrides:
        archived = store.archived_source_ids()  # a passage of an earlier version of its file is not current: dropped
        for i in items:
            ids = [o for o in i["overrides"] if _current_chunk(store, o, archived)]
            if ids:
                over.append(f"{', '.join(ids)} (by {i['evidence_id']})")
    if over:
        lines.append("  user-confirmed memory overrides these passages (the user corrected them; prefer the memory "
                     "item and say so): " + "; ".join(over))  # fmt: skip
    return lines


def _ensure_source(store: Store) -> None:
    if _memory_source(store) is not None:
        return
    store.add_builtin_source(MEMORY_SOURCE, MEMORY_RELPATH, MEMORY_FORMAT, title="Confirmed memory",
                             meta={"items": {}})  # fmt: skip
    body = (f"# {MEMORY_SOURCE} (memory)\n\n{MEMORY_CARD}.\n\nEach item is one statement the user made in an "
            "earlier conversation and confirmed; it is a user statement, not a document. Cite an item with its "
            "chunk id.")  # fmt: skip
    store.set_card(MEMORY_SOURCE, MEMORY_CARD, body, {"source_id": MEMORY_SOURCE, "kind": "memory",
                                                       "format": MEMORY_FORMAT})  # fmt: skip


def _set_ledger(store: Store, ledger: dict) -> None:
    store.set_meta(MEMORY_LEDGER, json.dumps(ledger, sort_keys=True))


def _live_memory(store: Store, ids: list[str]) -> list[str]:
    """The memory ids among `ids` whose item is still stored (a deleted one is skipped, not an error)."""
    out = []
    for i in ids:
        try:
            store.get_chunk(i)
        except KeyError:
            continue
        out.append(i)
    return out


def store_item(store: Store, p: dict, *, overrides: list[str] = (), disputed_with: list[str] = (),
               delete: list[str] = ()) -> tuple[str, list[str]]:  # fmt: skip
    """Write one confirmed item and delete the memory items it replaces; returns (its evidence id, the ids deleted).
    Everything is checked before the first write (run under the caller's locks): memory items to delete that are gone
    meanwhile are skipped, so a write never fails half-way. The index is updated by the caller
    (`OmniRAG.confirm_memory`)."""
    if not all(is_memory_id(i) for i in delete):
        raise MemoryRequestError("only memory items can be deleted by a resolution")
    delete = _live_memory(store, list(dict.fromkeys(delete)))
    _ensure_source(store)
    ledger = store.memory_ledger()
    [cid] = store.add_chunks(MEMORY_SOURCE, [ChunkSpec(p["text"], section=p["kind"], kind="memory")],
                             min_ord=ledger["next_ord"])  # fmt: skip
    ledger["next_ord"] = ev.parse_evidence_id(cid).parts[1] + 1
    _set_ledger(store, ledger)
    item: dict[str, Any] = {"created_at": _now(), "kind": p["kind"], "quote": p["quote"], "qid": p.get("qid"),
                            "conversation_id": p.get("conversation_id")}  # fmt: skip
    if overrides:
        item["overrides"] = list(overrides)
    if disputed_with:
        item["disputed_with"] = list(disputed_with)
    items = dict(store.get_source(MEMORY_SOURCE).meta.get("items") or {})
    items[cid] = item
    store.update_source_meta(MEMORY_SOURCE, {"items": items})
    for old in delete:
        delete_item(store, old)
    return cid, delete


def delete_item(store: Store, evidence_id: str) -> None:
    """Delete one memory item: its chunk goes, its id resolves to a "deleted memory" record from now on (the
    tombstone is written first). The memory source goes with its last item. KeyError if unknown."""
    if not is_memory_id(evidence_id):
        raise MemoryRequestError(f"not a memory id: {evidence_id!r}")
    if _memory_source(store) is None:
        raise MemoryNotFound(evidence_id)
    try:
        store.get_chunk(evidence_id)
    except KeyError:
        raise MemoryNotFound(evidence_id) from None  # unknown, or already deleted
    items = dict(store.get_source(MEMORY_SOURCE).meta.get("items") or {})
    item = items.pop(evidence_id, {})
    ledger = store.memory_ledger()
    ledger["deleted"][evidence_id] = {"deleted_at": _now(), "created_at": item.get("created_at"),
                                      "kind": item.get("kind")}  # fmt: skip
    ledger["next_ord"] = max(ledger["next_ord"], ev.parse_evidence_id(evidence_id).parts[1] + 1)
    _set_ledger(store, ledger)
    store.remove_chunk(evidence_id)
    if any(True for _ in store.iter_chunks(MEMORY_SOURCE)):
        store.update_source_meta(MEMORY_SOURCE, {"items": items})
    else:
        store.remove_source(MEMORY_SOURCE)  # empty memory: prompts and tools are the core ones again


def unstore_item(store: Store, evidence_id: str) -> None:
    """Undo `store_item` of an item whose index update failed: its chunk and metadata go without a tombstone (it was
    never in the index, so never cited); the ledger keeps its ord, so the id is not reused. The memory source goes
    with its last item."""
    try:
        store.remove_chunk(evidence_id)
    except KeyError:
        return
    if not any(True for _ in store.iter_chunks(MEMORY_SOURCE)):
        store.remove_source(MEMORY_SOURCE)
        return
    items = dict(store.get_source(MEMORY_SOURCE).meta.get("items") or {})
    items.pop(evidence_id, None)
    store.update_source_meta(MEMORY_SOURCE, {"items": items})


# --- proposals -------------------------------------------------------------------------------------------------
def _structured(ctx: ToolContext, system: str, user: str, fmt: dict, name: str) -> list:
    """One structured call of role `memory`; the reply's `items` list. LLMError when the call fails; [] for an
    unusable reply."""
    s = ctx.config.memory
    res = ctx.llm.chat(ROLE, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                       response_format=fmt, temperature=0, max_tokens=s.max_tokens, component=f"{COMPONENT}:{name}",
                       extra_body=thinking_kwargs(s.thinking))  # fmt: skip
    data, _ = parse_arguments(clean_text(res.content))
    items = (data or {}).get("items") if isinstance(data, dict) else None
    return items if isinstance(items, list) else []


def filter_proposals(raw: list, turns: list[str], store: Store, config: Config) -> tuple[list[dict], list[dict]]:
    """(kept items, dropped items with a reason): the deterministic checks of the module docstring."""
    s = config.memory
    known = list_items(store)
    kept: list[dict] = []
    dropped: list[dict] = []
    for r in raw:
        if not isinstance(r, dict):
            continue
        text = _collapse(r.get("text") or "")[:MAX_TEXT_CHARS]
        kind = str(r.get("kind") or "").strip().lower()
        quote = _collapse(r.get("quote") or "")[:MAX_QUOTE_CHARS]
        item = {"text": text, "kind": kind, "quote": quote}
        reason = None
        if not text or kind not in KINDS:
            reason = "empty text or unknown kind"
        elif not quote_in_turns(quote, turns, s.min_quote_chars):
            reason = "quote is not in a user turn"
        elif not quote_supports(text, quote):
            reason = "quote shares no word with the text"
        elif any(normalise(text) == normalise(o["text"]) or overlap(text, o["text"]) >= s.dedupe_overlap
                 for o in [*known, *kept]):  # fmt: skip
            reason = "already in memory"
        if reason:
            dropped.append({**item, "reason": reason})
        elif len(kept) < s.max_proposals:
            kept.append(item)
    return kept, dropped


def propose(question: str, history: list[dict] | None, ctx: ToolContext, *, qid: str | None = None,
            conversation_id: str | None = None) -> list[dict]:  # fmt: skip
    """Memory proposals for one interactive turn ([] when `components.memory` is off or nothing qualifies); a failed
    call gives [] (recorded in the span)."""
    s = ctx.config.memory
    if not memory_active(ctx.config) or s.max_proposals <= 0:
        return []
    turns = user_turns(question, history, ctx.config)
    with ctx.tracer.span(COMPONENT, "step", name="memory:propose", input={"user_turns": len(turns)}) as span:
        listing = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(turns, 1))
        try:
            raw = _structured(ctx, PROPOSE_SYSTEM.format(n=s.max_proposals), PROPOSE_USER.format(turns=listing),
                              PROPOSE_FORMAT, "propose")  # fmt: skip
        except LLMError as e:
            span.set_output({"proposals": [], "error": f"{type(e).__name__}: {e}"})
            return []
        kept, dropped = filter_proposals(raw, turns, ctx.store, ctx.config)
        out = [{**k, "qid": qid, "conversation_id": conversation_id} for k in kept]
        span.set_output({"proposals": out, "dropped": dropped})
    return out


# --- confirmation ----------------------------------------------------------------------------------------------
def validate(proposal: Any, min_quote_chars: int = 1) -> dict:
    """A proposal as stored: text, kind, quote, qid, conversation_id (MemoryRequestError when malformed or its quote,
    the user's own words it rests on, is shorter than `min_quote_chars`)."""
    if not isinstance(proposal, dict):
        raise MemoryRequestError("a memory proposal is a JSON object with text, kind and quote")
    text = _collapse(proposal.get("text") or "")
    kind = str(proposal.get("kind") or "fact").strip().lower()
    quote = _collapse(proposal.get("quote") or "")
    if not text:
        raise MemoryRequestError("a memory proposal needs a non-empty text")
    if len(text) > MAX_TEXT_CHARS or len(quote) > MAX_QUOTE_CHARS:
        raise MemoryRequestError(
            f"memory text is limited to {MAX_TEXT_CHARS} characters, its quote to {MAX_QUOTE_CHARS}"
        )
    if kind not in KINDS:
        raise MemoryRequestError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
    if len(_bare_quote(quote)) < min_quote_chars:
        raise MemoryRequestError(f"a memory item needs the user's own words as its quote (at least {min_quote_chars} "
                                 "characters)")  # fmt: skip
    origin = {k: (str(proposal[k])[:200] if proposal.get(k) is not None else None) for k in ("qid", "conversation_id")}
    return {"text": text, "kind": kind, "quote": quote, **origin}


def related(p: dict, ctx: ToolContext) -> list:
    """The top `memory.conflict_k` hits for the new item's text from memory and, separately, from the corpus (current
    versions only)."""
    k = ctx.config.memory.conflict_k
    hits = []
    if has_memory(ctx.store):
        hits += ctx.index.search(p["text"], k=k, source_ids=[MEMORY_SOURCE], max_k=k)
    exclude = ctx.store.archived_source_ids() | {MEMORY_SOURCE}
    hits += ctx.index.search(p["text"], k=k, exclude_source_ids=exclude, max_k=k)
    return hits


def classify(p: dict, hits: list, ctx: ToolContext) -> list[dict]:
    """The hits the `memory` model classifies as conflicting with the new item: `[{evidence_id, text, source}]`."""
    if not hits:
        return []
    by_id = {h.evidence_id: h for h in hits}
    with ctx.tracer.span(COMPONENT, "step", name="memory:conflicts", input={"text": p["text"],
                         "related": list(by_id)}) as span:  # fmt: skip
        passages = "\n\n".join(f"[{h.evidence_id}] "
                               f"({'user-confirmed memory' if h.source_id == MEMORY_SOURCE else h.relpath})\n"
                               f"{h.text[:PASSAGE_CHARS]}" for h in by_id.values())  # fmt: skip
        raw = _structured(ctx, CONFLICT_SYSTEM, CONFLICT_USER.format(text=p["text"], passages=passages),
                          CONFLICT_FORMAT, "conflicts")  # fmt: skip
        ids = []
        for r in raw:
            hit = isinstance(r, dict) and r.get("relation") == "conflicts" and r.get("evidence_id") in by_id
            if hit and r["evidence_id"] not in ids:
                ids.append(r["evidence_id"])
        out = [{"evidence_id": i, "text": by_id[i].text[:EXISTING_CHARS],
                "source": "memory" if by_id[i].source_id == MEMORY_SOURCE else by_id[i].relpath} for i in ids]  # fmt: skip
        span.set_output({"conflicts": ids})
    return out


def _conflict_ids(conflicts: Any, store: Store) -> list[str]:
    """The conflicting ids the client sends back with its resolution, checked before anything is written: `chunk:`
    ids only (memory items or corpus passages). A memory item deleted meanwhile is dropped (nothing left to resolve
    against); any other id must be a stored chunk."""
    if not isinstance(conflicts, list) or not all(isinstance(c, str) for c in conflicts):
        raise MemoryRequestError("conflicts must be a list of evidence ids")
    out = []
    for c in dict.fromkeys(conflicts):
        try:
            kind = ev.parse_evidence_id(c).kind
        except ValueError:
            kind = None
        if kind != "chunk":
            raise MemoryRequestError(f"conflicts must be chunk ids (memory items or passages), got {c!r}")
        try:
            store.get_chunk(c)
        except KeyError:
            if is_memory_id(c):
                continue  # deleted since the conflict was reported
            raise MemoryRequestError(f"unknown evidence id in conflicts: {c!r}") from None
        out.append(c)
    return out


Writer = Callable[..., Any]  # write(fn, undo=None): fn(store) under the locks; undo(store, out) if the index fails


def confirm(proposal: Any, ctx: ToolContext, write: Writer, *, resolution: str | None = None,
            conflicts: Any = None) -> dict:  # fmt: skip
    """Confirm a proposal (module docstring). `write(fn)` runs `fn(store)` under the ingestion locks and updates the
    index. Without `resolution` a conflict is returned and nothing is stored; with one, the conflicting ids are the
    `conflicts` the client sends back (from the conflict response), else they are classified again. Without a
    resolution, an item whose normalised text is already stored is not stored again (`duplicate: true`, the stored
    item returned), so a retry or a double submit cannot duplicate it; a resolution is the user's explicit choice."""
    p = validate(proposal, ctx.config.memory.min_quote_chars)
    if resolution is not None and resolution not in RESOLUTIONS:
        raise MemoryRequestError(f"resolution must be one of {', '.join(RESOLUTIONS)}, got {resolution!r}")
    if resolution == "keep_existing":
        return {"status": "discarded", "new": p}
    same = next((i for i in list_items(ctx.store) if normalise(i["text"]) == normalise(p["text"])), None)
    if same is not None and resolution is None:
        return {"status": "stored", "evidence_id": same["evidence_id"], "resolution": resolution, "deleted": [],
                "item": same, "duplicate": True}  # fmt: skip
    if resolution is not None and conflicts is not None:
        ids = _conflict_ids(conflicts, ctx.store)
        existing = []
    else:
        existing = classify(p, related(p, ctx), ctx)
        ids = [e["evidence_id"] for e in existing]
        if resolution is None and existing:
            return {"status": "conflict", "new": p, "existing": existing}
    mem = [i for i in ids if is_memory_id(i)]
    corpus = [i for i in ids if not is_memory_id(i)]
    if resolution == "keep_new":
        kw: dict = {"overrides": corpus, "delete": mem}
    elif resolution == "keep_both":
        kw = {"disputed_with": ids}
    else:
        kw = {}
    cid, deleted = write(lambda store: store_item(store, p, **kw), undo=lambda store, out: unstore_item(store, out[0]))
    return {"status": "stored", "evidence_id": cid, "resolution": resolution, "deleted": deleted,
            "item": next((i for i in list_items(ctx.store) if i["evidence_id"] == cid), None)}  # fmt: skip


def render_item(item: dict) -> str:
    """One item as text (CLI): `[chunk:memory:c0] fact: text (user-confirmed memory, <date>, from: '<quote>')`."""
    extra = "".join(f"; {k}: {', '.join(item[k])}" for k in ("overrides", "disputed_with") if item.get(k))
    return f"[{item['evidence_id']}] {item['kind']}: {item['text']} ({memory_header(item)}{extra})"


__all__ = [
    "COMPONENT", "CONFLICT_FORMAT", "KINDS", "MEMORY_CARD", "PROPOSE_FORMAT", "RELATIONS", "RESOLUTIONS", "ROLE",
    "MemoryNotFound", "MemoryRequestError", "card_lines", "classify", "confirm", "delete_item", "filter_proposals", "has_memory",
    "is_memory_id", "list_items", "memory_active", "normalise", "overlap", "propose", "quote_in_turns", "quote_supports", "related",
    "render_item", "store_item", "unstore_item", "user_turns", "validate",
]  # fmt: skip
