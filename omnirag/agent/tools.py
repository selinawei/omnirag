"""Agent-facing tools: run_sql, search, read_source, read_source_card, calculate, compare_versions.

Every tool returns a `ToolResult` whose `content` is the string the model reads, with evidence ids first and
prominent. `execute` never raises and records one `kind="tool"` trace span per call. Further tools (e.g. `research`)
plug in through `register_tool`.

Earlier versions of files (omnirag/versions.py) are left out of default routing: `search` skips their chunks and
the source listings in error messages name current sources only. When the index holds an earlier version (and
`components.versions` is on), `search` gains `include_versions` and `compare_versions` is offered; otherwise both
tool specs are exactly the core ones. Archived sources and tables stay readable by id or name.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from omnirag.config import Config
from omnirag.llm import LLMClient
from omnirag.memory import memory_active
from omnirag.retrieve import HybridIndex
from omnirag.store import Store, unions
from omnirag.store import evidence as ev
from omnirag.store.store import MEMORY_FORMAT, MEMORY_SOURCE
from omnirag.tools import ToolResult, ToolSpec, calculate, run_sql
from omnirag.trace import Tracer
from omnirag.versions import (
    archived_table_notes,
    change_lines,
    get_diff,
    summary_line,
    version_label,
    versions_active,
)

KINDS = ("text", "image_caption", "ocr", "table_text")
MAX_LISTED_IDS = 30
MAX_OUTLINE = 40
PASSAGE_CHARS = 1500  # per search passage


@dataclass
class ToolContext:
    """Per-question state shared by the tools of one agent run (tool calls of a turn run in parallel threads)."""

    store: Store
    index: HybridIndex
    config: Config
    llm: LLMClient
    tracer: Tracer
    seen: set[str] = field(default_factory=set)  # chunk ids already returned by search
    evidence: list[str] = field(default_factory=list)  # evidence ids produced so far, in first-seen order
    allowed: set[str] | None = None  # set by build_tools on this context only; None = every registered tool
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    counters: list[int] = field(default_factory=lambda: [0], repr=False)  # [research_calls], shared with children
    # every tool call of the question ({tool, args, evidence_ids, error, data}), shared with children; None = not
    # logged. Read by the ranking feedback (omnirag/feedback.py, `components.feedback_log`); recording only.
    tool_log: list[dict] | None = field(default=None, repr=False)

    @property
    def research_calls(self) -> int:
        return self.counters[0]

    def bump_research(self) -> int:
        """Count one research call (question-wide, thread-safe) and return the new total."""
        with self.lock:
            self.counters[0] += 1
            return self.counters[0]

    def child(self, allowed: set[str]) -> ToolContext:
        """A derived context for a sub-agent: own `allowed` and `seen`; shares store, index, config, llm, tracer,
        the question-level evidence log, the lock and the counters."""
        return ToolContext(
            self.store, self.index, self.config, self.llm, self.tracer,
            seen=set(), evidence=self.evidence, allowed=set(allowed), lock=self.lock, counters=self.counters,
            tool_log=self.tool_log,
        )  # fmt: skip

    def log_evidence(self, ids: list[str]) -> None:
        with self.lock:
            known = set(self.evidence)
            for i in ids:
                if i not in known:
                    self.evidence.append(i)
                    known.add(i)


# --- argument checking -----------------------------------------------------------------------------------------
_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "integer": (int,), "array": (list,), "object": (dict,),
}  # fmt: skip


def _coerce_int(v: Any) -> int | None:
    """Integers pass; digit strings (optional sign) and integral floats are coerced; anything else is None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if v.is_integer() else None
    if isinstance(v, str):
        t = v.strip()
        if t[:1] in "+-":
            t = t[1:]
        if t.isascii() and t.isdigit():
            return int(v.strip())
    return None


def _check_args(spec: ToolSpec, args: Any) -> tuple[str | None, Any]:
    """Return (problem, args): a message naming the expected parameters when `args` do not fit the spec, else
    None with integer parameters coerced."""
    props = spec.parameters.get("properties", {})
    required = spec.parameters.get("required", [])
    expected = ", ".join(f"{k}{'' if k in required else ' (optional)'}" for k in props)
    if not isinstance(args, dict):
        return f"arguments must be a JSON object; {spec.name} expects: {expected}", args
    missing = [k for k in required if args.get(k) in (None, "", [], {})]
    if missing:
        return f"missing required argument(s) {', '.join(missing)}; {spec.name} expects: {expected}", args
    unknown = [k for k in args if k not in props]
    if unknown:
        return f"unknown argument(s) {', '.join(unknown)}; {spec.name} expects: {expected}", args
    out = dict(args)
    for k, v in args.items():
        want = props[k].get("type")
        if v is None or want is None:
            continue
        if want == "integer":
            n = _coerce_int(v)
            if n is None:
                return f"argument {k} must be of type integer; {spec.name} expects: {expected}", args
            out[k] = n
            continue
        if want == "boolean":  # only offered by version tools (core tools have no boolean parameters)
            if isinstance(v, str) and v.strip().lower() in ("true", "false"):
                v = out[k] = v.strip().lower() == "true"
            if not isinstance(v, bool):
                return f"argument {k} must be of type boolean; {spec.name} expects: {expected}", args
            continue
        types = _TYPES.get(want, ())
        if isinstance(v, bool) or not isinstance(v, types):
            if want == "array" and isinstance(v, str):
                continue  # a single id is accepted where a list is expected
            return f"argument {k} must be of type {want}; {spec.name} expects: {expected}", args
    return None, out


def _str_list(v: Any) -> list[str]:
    return [v] if isinstance(v, str) else [str(x) for x in v]


def _listing(ids: list[str]) -> str:
    shown = ", ".join(ids[:MAX_LISTED_IDS])
    return shown + (f", ... ({len(ids) - MAX_LISTED_IDS} more)" if len(ids) > MAX_LISTED_IDS else "")


# --- tools ------------------------------------------------------------------------------------------------------
def _run_sql(ctx: ToolContext, query: str) -> ToolResult:
    res = run_sql(
        ctx.store,
        query,
        timeout_s=ctx.config.limits["sql_timeout_s"],
        max_rows_model=ctx.config.limits["sql_max_rows_model"],
        style=str(ctx.config.retrieval["result_style"]),
    )
    if res.error is None and isinstance(query, str):  # a table of an earlier version answered: say so
        notes = archived_table_notes(ctx.store, query)  # [] without earlier versions: the core result as it was
        notes += unions.table_notes(ctx.store, _read_tables(ctx, query, res))  # freeze-9 L1: [] without unions
        if notes:
            res.content += "\n" + "\n".join(notes)
    return res


def _read_tables(ctx: ToolContext, query: str, res: ToolResult) -> list[str]:
    """The data tables and union views a query names (by word match against the known names)."""
    if not unions.load(ctx.store):
        return []
    names = [t.table_name for t in ctx.store.list_tables(archived=False)] + list(unions.view_members(ctx.store))
    return [n for n in names if re.search(rf"(?<![\w]){re.escape(n)}(?![\w])", query, re.IGNORECASE)]


def hidden_memory(ctx: ToolContext) -> set[str]:
    """{the memory source} while `components.memory` is off and memory items are stored (the tools then see no
    memory: not searched, not listed, not readable), else empty."""
    if memory_active(ctx.config):
        return set()
    try:
        fmt = ctx.store.get_source(MEMORY_SOURCE).format
    except KeyError:
        return set()
    return {MEMORY_SOURCE} if fmt == MEMORY_FORMAT else set()


def _current_ids(ctx: ToolContext) -> list[str]:
    hidden = hidden_memory(ctx)
    return [s.source_id for s in ctx.store.list_sources(archived=False) if s.source_id not in hidden]


def _search(
    ctx: ToolContext, query: str, sources: Any = None, kinds: Any = None, k: int | None = None,
    include_versions: Any = None,
) -> ToolResult:  # fmt: skip
    max_k = ctx.config.agent.search_max_k
    source_ids = _str_list(sources) if sources else None
    archived = ctx.store.archived_source_ids()
    hidden = hidden_memory(ctx)
    exclude = None
    if source_ids:
        known = {s.source_id: s for s in ctx.store.list_sources() if s.source_id not in hidden}
        bad = [s for s in source_ids if s not in known]
        if bad:
            return ToolResult.failure(
                f"unknown source id(s) {', '.join(bad)}; valid source ids: {_listing(_current_ids(ctx))}"
            )
        if include_versions and archived:  # every version of the named files
            rels = {known[s].relpath for s in source_ids}
            source_ids = [s.source_id for s in known.values() if s.relpath in rels]
    if archived and not include_versions:
        exclude = archived - set(source_ids or ())  # an earlier version named explicitly is searched
    if hidden:  # memory switched off: its items are never searched
        exclude = (exclude or set()) | hidden
    kind_list = _str_list(kinds) if kinds else None
    if kind_list:
        bad = [x for x in kind_list if x not in KINDS]
        if bad:
            return ToolResult.failure(f"unknown kind(s) {', '.join(bad)}; valid kinds: {', '.join(KINDS)}")
    k = max(1, min(int(k), max_k)) if k is not None else min(int(ctx.config.retrieval["top_k"]), max_k)
    hits = ctx.index.search(query, k=k, source_ids=source_ids, kinds=kind_list, max_k=max_k, exclude_source_ids=exclude)
    res = render_hits(ctx, hits)
    if getattr(ctx, "tool_log", None) is not None:  # for the ranking feedback: rank missed evidence for this call
        res.data.update(query=query, k=k, filters={"source_ids": source_ids, "kinds": kind_list,
                                                   "exclude_source_ids": sorted(exclude or ())})  # fmt: skip
    return res


def render_hits(ctx: ToolContext, hits: list) -> ToolResult:
    """Search hits as the `search` tool shows them: `[evidence_id] location (kind)` and the passage text."""
    if not hits:
        return ToolResult(
            content="no passages matched; try different keywords, drop the sources/kinds filter, or check "
            "read_source_card / run_sql for tabular data",
            data={"hits": []},
        )
    parts: list[str] = []
    ids: list[str] = []
    stubs = 0
    archived = ctx.store.archived_source_ids()
    for h in hits:
        with ctx.lock:
            repeat = h.chunk_id in ctx.seen
            ctx.seen.add(h.chunk_id)
        ids.append(h.evidence_id)
        if repeat:
            stubs += 1
            parts.append(f"[{h.evidence_id}] (already returned: {h.evidence_id})")
            continue
        loc = ", ".join(
            [h.relpath]
            + ([f"page {h.page}"] if h.page is not None else [])
            + ([f"section {h.section}"] if h.section else [])
        )
        if h.source_id == MEMORY_SOURCE:  # a statement the user confirmed (omnirag/memory.py), not a document
            try:
                loc = ctx.store.resolve(h.evidence_id).text.split("\n", 1)[0]
            except (KeyError, ValueError):
                pass
        if h.source_id in archived:  # an earlier version of the file
            try:
                loc += f" [earlier version {version_label(ctx.store.get_source(h.source_id))}]"
            except KeyError:
                pass
        text = (
            h.text
            if len(h.text) <= PASSAGE_CHARS
            else h.text[:PASSAGE_CHARS] + " ... [passage cut; read_source for the rest]"
        )
        parts.append(f"[{h.evidence_id}] {loc} ({h.kind})\n{text}")
    content = f"{len(hits)} passage(s); cite as [evidence_id].\n\n" + "\n\n".join(parts)
    if stubs == len(hits):
        content += "\n\nall passages already returned; rephrase the query, change filters, or use read_source"
    ranks = [{"id": h.evidence_id, "fused": i, "bm25": h.bm25_rank, "dense": h.dense_rank}
             for i, h in enumerate(hits, 1)]  # fmt: skip
    return ToolResult(content=content, evidence_ids=ids, data={"hits": [h.chunk_id for h in hits], "ranks": ranks})


def _is_tabular(ctx: ToolContext, source_id: str) -> bool:
    return bool(ctx.store.list_tables(source_id)) and not any(
        c.kind == "text" for c in ctx.store.iter_chunks(source_id)
    )


def _card_text(ctx: ToolContext, source_id: str) -> str:
    card = ctx.store.get_card(source_id)
    if card is not None:
        return card.body
    lines = [f"{source_id}: no card available; tables:"]
    for t in ctx.store.list_tables(source_id):
        lines.append(f"- {t.table_name}: " + ", ".join(c.name for c in t.columns))
    return "\n".join(lines)


def _unknown_source(ctx: ToolContext, source: str) -> ToolResult:
    return ToolResult.failure(f"unknown source id {source!r}; valid source ids: {_listing(_current_ids(ctx))}")


DOC_TABLES_NOTE = ("This document's {n} tables were extracted from its pages; their table names do not say what they "
                   "hold. To find a line item, search for its wording (sources=[\"{source}\"]) and read_source the "
                   "page of the hit: the page text shows the table with its row and column labels.")  # fmt: skip


def _read_source_card(ctx: ToolContext, source: str, part: int | None = None) -> ToolResult:
    """The source's card, in windows of `agent.card_max_chars` (F_core: a 10-K's card of 100+ extracted tables was
    157k characters and overflowed the context). A document whose tables were extracted from its pages gets a note
    first: its table fragments are found through search and the page text, not through their names."""
    try:
        ctx.store.get_source(source)
    except KeyError:
        return _unknown_source(ctx, source)
    if source in hidden_memory(ctx):
        return _unknown_source(ctx, source)
    if part is not None and (isinstance(part, bool) or not isinstance(part, int)):
        return ToolResult.failure("part must be an integer")
    text = _card_text(ctx, source)
    limit = ctx.config.agent.card_max_chars
    n = max(1, -(-len(text) // limit))
    if err := _part_error(part, n):
        return err
    part = part or 1
    body = text[(part - 1) * limit : part * limit]
    if part < n:
        body += (f"\n... [card part {part} of {n}; call read_source_card again with part={part + 1} for the rest, "
                 "or search this source for what you need]")  # fmt: skip
    tables = ctx.store.list_tables(source)
    note = ""
    if tables and not _is_tabular(ctx, source) and part == 1:
        note = DOC_TABLES_NOTE.format(n=len(tables), source=source) + "\n"
    head = f"source card for {source} (describes columns and caveats; not citable, query with run_sql):"
    return ToolResult(content=f"{head}\n{note}{body}", data={"source": source})


def _window(ctx: ToolContext, text: str, part: int | None) -> tuple[str, int, int, int]:
    """(window text, part, n_parts, start offset) of `text` at the configured character cap."""
    limit = ctx.config.agent.read_source_max_chars
    n = max(1, -(-len(text) // limit))
    part = part or 1
    return text[(part - 1) * limit : part * limit], part, n, (part - 1) * limit


def _part_error(part: int | None, n: int) -> ToolResult | None:
    if part is not None and not 1 <= part <= n:
        return ToolResult.failure(f"part must be between 1 and {n}; got {part}")
    return None


def _next_part(part: int, n: int, hint: str) -> str:
    if part >= n:
        return ""
    return f"\n... [part {part} of {n}; call read_source again with part={part + 1} for the rest, or {hint}]"


def _read_source(
    ctx: ToolContext, source: str, page: Any = None, section: Any = None, part: int | None = None
) -> ToolResult:
    try:
        info = ctx.store.get_source(source)
    except KeyError:
        return _unknown_source(ctx, source)
    if source in hidden_memory(ctx):
        return _unknown_source(ctx, source)
    if _is_tabular(ctx, source):
        note = "tabular source: showing its card; use run_sql for rows"
        body, part, n, _ = _window(ctx, _card_text(ctx, source), part)
        if err := _part_error(part, n):
            return err
        body += _next_part(part, n, "use run_sql to fetch specific rows")
        return ToolResult(content=f"{info.relpath} ({note})\n{body}", data={"source": source, "tabular": True})
    chunks = list(ctx.store.iter_chunks(source))
    pages = sorted({c.page for c in chunks if c.page is not None})
    sections: list[str] = []
    for c in chunks:
        if c.section and c.section not in sections:
            sections.append(c.section)
    if info.format == MEMORY_FORMAT:  # memory items have no page/section anchors: listed by their own chunk ids
        pages, sections = [], []
    if page is not None and section is not None:
        return ToolResult.failure("pass either page or section, not both")

    eid: str | None = None
    if page is not None:
        if isinstance(page, bool) or not isinstance(page, int):
            return ToolResult.failure("page must be an integer")
        if page not in pages:
            avail = f"{pages[0]}-{pages[-1]}" if pages else "none"
            return ToolResult.failure(f"{source} has no page {page}; available pages: {avail}")
        eid = ev.page_id(source, page)
    elif section is not None:
        idx = None
        if isinstance(section, int) and not isinstance(section, bool):
            idx = section
        else:
            s = str(section).strip()
            if s.startswith("sec:") and s.rsplit(":", 1)[-1].isdigit():
                idx = int(s.rsplit(":", 1)[-1])
            elif s in sections:
                idx = sections.index(s)
            else:
                low = [x.lower() for x in sections]
                idx = low.index(s.lower()) if s.lower() in low else None
        if idx is None or not 0 <= idx < len(sections):
            return ToolResult.failure(
                f"{source} has no section {section!r}; sections: "
                + "; ".join(f"{ev.sec_id(source, i)} {n}" for i, n in enumerate(sections[:MAX_OUTLINE]))
            )
        eid = ev.sec_id(source, idx)
    elif pages:
        eid = ev.page_id(source, pages[0])
    elif sections:
        eid = ev.sec_id(source, 0)

    if eid is None:  # no page or section anchors: fall back to the chunks themselves
        lines = [f"[{c.chunk_id}] {c.text}" for c in chunks]
        text = "\n".join(lines)
        body, part, n, start = _window(ctx, text, part)
        if err := _part_error(part, n):
            return err
        ids, pos = [], 0
        for c, line in zip(chunks, lines, strict=True):  # only chunks whose text overlaps the window
            if pos < start + len(body) and pos + len(line) > start:
                ids.append(c.chunk_id)
            pos += len(line) + 1
        body += _next_part(part, n, "use search with this source to find the part you need")
        head = f"{info.relpath}" + (f" (part {part} of {n})" if n > 1 else "")
        return ToolResult(content=f"{head}\n{body}", evidence_ids=ids, data={"source": source})

    text = ctx.store.resolve(eid).text
    hint = "use search with this source"
    body, part, n, _ = _window(ctx, text, part)
    if err := _part_error(part, n):
        return err
    out = [f"[{eid}]" + (f" (part {part} of {n})" if n > 1 else ""), body + _next_part(part, n, hint)]
    if page is None and section is None:
        if pages:
            out.append(f"\nshowing the first page. pages available: {pages[0]}-{pages[-1]} ({len(pages)} pages)")
        if sections:
            outline = "; ".join(f"{ev.sec_id(source, i)} {n_}" for i, n_ in enumerate(sections[:MAX_OUTLINE]))
            more = f"; ... ({len(sections) - MAX_OUTLINE} more)" if len(sections) > MAX_OUTLINE else ""
            out.append("sections: " + outline + more)
    return ToolResult(content="\n".join(out), evidence_ids=[eid], data={"source": source, "evidence_id": eid})


def _calculate(ctx: ToolContext, expressions: Any) -> ToolResult:
    cap = ctx.config.agent.calc_max_expressions
    if not isinstance(expressions, dict) or not expressions:
        return ToolResult.failure(
            'expressions must be an object of named expressions, e.g. {"growth_pct": "(5 - 4) / 4 * 100"}'
        )
    if len(expressions) > cap:
        return ToolResult.failure(f"at most {cap} expressions per call; got {len(expressions)}")
    lines: list[str] = []
    ids: list[str] = []
    values: dict[str, Any] = {}
    errors = 0
    for name, expr in expressions.items():
        try:
            if not isinstance(expr, str):
                raise TypeError(f"expression must be a string, got {type(expr).__name__}")
            r = calculate(ctx.store, expr)
        except Exception as e:  # noqa: BLE001 - one bad expression must not discard the others
            r = ToolResult.failure(f"{type(e).__name__}: {e}")
        if r.error:
            errors += 1
            lines.append(f"{name}: error: {r.error}")
            continue
        eid = r.data["evidence_id"]
        ids.append(eid)
        values[name] = r.data["value"]
        lines.append(f"[{eid}] {name} = {r.data['expression']} = {r.data['value']}")
    return ToolResult(
        content="\n".join(lines),
        evidence_ids=ids,
        data={"values": values},
        error=f"{errors} of {len(expressions)} expressions failed" if errors == len(expressions) else None,
    )


def _compare_versions(
    ctx: ToolContext, source: str, from_version: int | None = None, to_version: int | None = None,
    max_changes: int | None = None,
) -> ToolResult:  # fmt: skip
    """The changes between two stored versions of one file, with evidence ids of both sides."""
    vs = ctx.config.versions
    try:
        relpath = ctx.store.get_source(source).relpath
    except KeyError:
        relpath = source  # a relpath is accepted too
    versions = ctx.store.versions_of(relpath)
    if not versions:
        return _unknown_source(ctx, source)
    by_v = {s.version: s for s in versions}
    listing = "; ".join(f"{version_label(s)} {s.source_id}" for s in versions)
    if len(versions) < 2:
        return ToolResult.failure(f"{relpath} has a single stored version ({listing}); nothing to compare")
    to_v = to_version if to_version is not None else versions[-1].version
    from_v = from_version if from_version is not None else max((v for v in by_v if v < to_v), default=0)
    if from_v not in by_v or to_v not in by_v or from_v == to_v:
        return ToolResult.failure(f"pass two different stored versions of {relpath}; versions: {listing}")
    old, new = by_v[from_v], by_v[to_v]
    diff = get_diff(ctx.store, old.source_id, new.source_id, ctx.config)
    n = max(1, min(int(max_changes if max_changes is not None else vs.max_changes), vs.max_changes_cap))
    head = (f"{relpath}: v{old.version} [{old.source_id}] -> v{new.version} [{new.source_id}]; "
            f"{summary_line(diff['summary'])}. Cite the ids of both versions as shown.")  # fmt: skip
    lines = [head, "versions: " + listing]
    for s in (old, new):
        tables = [t.table_name for t in ctx.store.list_tables(s.source_id)]
        if tables:
            lines.append(f"tables of v{s.version} (query with run_sql): {', '.join(tables)}")
    for t in diff["summary"].get("tables") or []:
        if t.get("columns_added") or t.get("columns_removed"):
            lines.append(f"columns of {t['table_new']}: added {', '.join(t['columns_added']) or '-'}; removed "
                         f"{', '.join(t['columns_removed']) or '-'}")  # fmt: skip
    ids: list[str] = []
    shown = diff["changes"][:n]
    for i, ch in enumerate(shown, 1):
        block = change_lines(ch, vs.change_chars)
        lines.append(f"{i}. {block[0]}")
        lines.extend(block[1:])
        ids.extend(e for e in [*ch["old_ids"], *ch["new_ids"]] if e not in ids)
    total = diff["summary"]["changes"]
    if total > len(shown):
        lines.append(f"... {total - len(shown)} more change(s); pass max_changes (at most {vs.max_changes_cap}), or "
                     "run_sql / search include_versions=true for the rest")  # fmt: skip
    if not total:
        lines.append("no changes in the stored content")
    data = {"relpath": relpath, "from": old.source_id, "to": new.source_id, "summary": diff["summary"]}
    return ToolResult(content="\n".join(lines), evidence_ids=ids, data=data)


# --- registry ---------------------------------------------------------------------------------------------------
def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required}


_SOURCES_DESC = "Optional list of source ids to restrict to (ids as shown in the source list or in earlier results)."


def _spec_run_sql(ctx: ToolContext) -> ToolSpec:
    return ToolSpec(
        "run_sql",
        "Run one read-only SQLite SELECT (or WITH ... SELECT) over the data tables described by the source cards. "
        "Returns columns and rows and a [sql:...] evidence id to cite. Use it for any number, count, sum, ranking "
        "or filter over tabular data; never estimate such values from text passages. Not for documents.",
        _obj({"query": {"type": "string", "description": "A single SELECT statement; use table and column names "
                                                         "exactly as in the source card."}}, ["query"]),
        lambda query: _run_sql(ctx, query),
    )  # fmt: skip


def _spec_search(ctx: ToolContext) -> ToolSpec:
    props = {
        "query": {"type": "string", "description": "What to look for, phrased like the expected text."},
        "sources": {"type": "array", "items": {"type": "string"}, "description": _SOURCES_DESC},
        "kinds": {"type": "array", "items": {"type": "string", "enum": list(KINDS)},
                  "description": "Optional passage kinds to restrict to."},
        "k": {"type": "integer", "description": f"Passages to return (default {ctx.config.retrieval['top_k']}, max {ctx.config.agent.search_max_k})."},
    }  # fmt: skip
    if versions_active(ctx.config, ctx.store):  # only with earlier versions in the index: core spec otherwise
        props["include_versions"] = {"type": "boolean", "description": "Also search earlier versions of files "
                                     "(default false: current versions only)."}  # fmt: skip
    return ToolSpec(
        "search",
        "Hybrid keyword + semantic search over document passages (text, image captions, OCR, table descriptions). "
        "Returns the top passages, each headed by its [chunk:...] evidence id and location. Phrase the query like "
        "the text you expect to find, with the distinctive names, terms and numbers. A passage already returned "
        "earlier is shown as a stub with its id. Not for counting or aggregating rows: use run_sql.",
        _obj(props, ["query"]),
        lambda query, sources=None, kinds=None, k=None, include_versions=None: _search(
            ctx, query, sources, kinds, k, include_versions
        ),
    )  # fmt: skip


def _spec_read_source(ctx: ToolContext) -> ToolSpec:
    return ToolSpec(
        "read_source",
        "Read the full text of one page or section of a document, e.g. to see a whole table or argument that "
        "search only showed in part. Returns the text under its [page:...] or [sec:...] evidence id. Without "
        "page/section it returns the first page plus an outline of the available pages and sections. For a "
        "tabular source it returns the source card (use run_sql for the rows).",
        _obj(
            {
                "source": {"type": "string", "description": "Source id."},
                "page": {"type": "integer", "description": "1-based page number."},
                "section": {"type": "string", "description": "Section name or sec: id from the outline."},
                "part": {"type": "integer", "description": "1-based window of a long page/section (default 1)."},
            },
            ["source"],
        ),
        lambda source, page=None, section=None, part=None: _read_source(ctx, source, page, section, part),
    )  # fmt: skip


def _spec_read_source_card(ctx: ToolContext) -> ToolSpec:
    return ToolSpec(
        "read_source_card",
        "Read the card of one source: its tables, columns with units, value coverage, caveats and example SQL. "
        "Read it before writing run_sql against that source. The card is guidance, not citable evidence. A long "
        "card comes in parts.",
        _obj({"source": {"type": "string", "description": "Source id."},
              "part": {"type": "integer", "description": "1-based part of a long card (default 1)."}}, ["source"]),
        lambda source, part=None: _read_source_card(ctx, source, part),
    )


def _spec_calculate(ctx: ToolContext) -> ToolSpec:
    return ToolSpec(
        "calculate",
        "Evaluate named arithmetic expressions exactly (decimal arithmetic). Supports + - * / // ** %, "
        "parentheses, abs, round, min, max, sum, mean, sqrt. Write plain numbers without thousands separators. "
        "Each expression returns its own [calc:...] evidence id. Use it for every derived number "
        "(growth, ratio, difference, percentage) instead of computing mentally.",
        _obj(
            {"expressions": {"type": "object", "additionalProperties": {"type": "string"},
                             "description": 'e.g. {"growth_pct": "(402836 - 350018) / 350018 * 100"}'}},
            ["expressions"],
        ),
        lambda expressions: _calculate(ctx, expressions),
    )  # fmt: skip


def _spec_compare_versions(ctx: ToolContext) -> ToolSpec:
    vs = ctx.config.versions
    return ToolSpec(
        "compare_versions",
        "Compare two stored versions of one file: the paragraphs and table rows that were added, removed or "
        "modified, each with the evidence ids of both versions ([chunk:...] / [row:...]) to cite, and the table "
        "names of each version (earlier versions' tables can be queried with run_sql). Use it for questions about "
        "what changed in a file.",
        _obj(
            {
                "source": {"type": "string", "description": "Source id of any version of the file (or its path)."},
                "from_version": {"type": "integer", "description": "Older version number (default: the one before "
                                 "to_version)."},
                "to_version": {"type": "integer", "description": "Newer version number (default: the latest)."},
                "max_changes": {"type": "integer", "description": f"Changes to show (default {vs.max_changes}, max "
                                f"{vs.max_changes_cap})."},
            },
            ["source"],
        ),
        lambda source, from_version=None, to_version=None, max_changes=None: _compare_versions(
            ctx, source, from_version, to_version, max_changes
        ),
    )  # fmt: skip


TOOL_FACTORIES: dict[str, Callable[[ToolContext], ToolSpec]] = {
    "run_sql": _spec_run_sql,
    "search": _spec_search,
    "read_source": _spec_read_source,
    "read_source_card": _spec_read_source_card,
    "calculate": _spec_calculate,
    "compare_versions": _spec_compare_versions,
}


def register_tool(name: str, factory: Callable[[ToolContext], ToolSpec]) -> None:
    """Add a tool (e.g. `research`); `factory(ctx)` returns its spec."""
    TOOL_FACTORIES[name] = factory


def build_tools(ctx: ToolContext, allowed: set[str]) -> list[ToolSpec]:
    """Specs for the registered tools in `allowed`; also fixes which tools `execute` accepts for this context."""
    allowed = set(allowed)
    if not ctx.config.components["two_paths"]:
        allowed.discard("run_sql")  # structure-aware ingestion is off: there are no SQL tables to query
    ctx.allowed = allowed
    return [f(ctx) for name, f in TOOL_FACTORIES.items() if name in allowed]


def execute(ctx: ToolContext, name: str, args: Any) -> ToolResult:
    """Run one tool call. Never raises: every problem becomes an error result the model can read."""
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            pass  # reported below as malformed arguments
    with ctx.tracer.span(f"tool:{name}", "tool", name, input=args) as span:
        try:
            names = [n for n in TOOL_FACTORIES if ctx.allowed is None or n in ctx.allowed]
            if name not in names:
                result = ToolResult.failure(f"unknown tool {name!r}; available tools: {', '.join(names)}")
            else:
                spec = TOOL_FACTORIES[name](ctx)
                problem, args = _check_args(spec, args)
                result = ToolResult.failure(problem) if problem else spec.fn(**args)
        except Exception as e:  # noqa: BLE001 - tool failures must reach the model, not crash the loop
            result = ToolResult.failure(f"{name} failed: {type(e).__name__}: {e}")
        if result.evidence_ids:
            ctx.log_evidence(result.evidence_ids)
        if ctx.tool_log is not None:
            with ctx.lock:
                ctx.tool_log.append({"tool": name, "args": args, "evidence_ids": list(result.evidence_ids),
                                     "error": result.error, "data": result.data})  # fmt: skip
        span.set_output({"content": result.content, "evidence_ids": result.evidence_ids, "error": result.error})
    return result
