"""Small-input route (freeze-8 R4, `agent.direct_read`): read a small question's sources whole instead of through tools.

Why: on TAT-QA a question names its own two files (a 6-row table and a paragraph, about 650 tokens), and the RAG
baselines with the same local model answer all of them from the raw text, while the structured path (table -> SQL, the
agent loop) lost a row to the header detector and spent 17-51 tool calls on 4-row lookups (replan 01 §2-§3). The
route is the "structure when scale requires it" half of the design: it is taken only when reading is clearly enough.

Rule (`select_sources`), size AND shape:
- the question's sources are the current files it names (by file name, else by file stem: "excerpt tatqa_x" names
  tatqa_x.xlsx and tatqa_x.docx), else the whole collection when the collection itself is that small;
- at most `agent.direct_max_sources` of them, each at most `agent.direct_max_source_tokens` by the agent loop's own
  `estimate_tokens` over its rendered text (an image counts `IMAGE_TOKENS`);
- no table in the whole collection has more than `agent.direct_max_table_rows` rows: a collection of record tables
  is where counting and aggregation need SQL (OOLONG-32K fits the window, yet the SQL path scores 0.96 there against
  0.40-0.68 for full-read models), so the route never applies to it, whatever the question names.

The sources are rendered with their evidence ids (`render_source`: each text chunk as `[chunk:...]`, each table row
of a spreadsheet or CSV as `[row:...]` with the column names, each image as `[img:...]` with its caption and OCR text
and, with `agent.direct_images`, the picture itself) and go into one answer call (`run_direct_read`, role `answer`,
no tools) that cites those ids. Reflection and verification then run as for any draft; a reflection gather round may
still use the tools.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from pathlib import Path

from omnirag.agent.loop import LoopResult, _chat, _chat_usage, add_usage, clean_text, empty_usage, estimate_tokens
from omnirag.agent.prompts import SINGLE_SHOT_UNKNOWN_IDS_MSG, answer_format
from omnirag.agent.singleshot import drop_citations
from omnirag.agent.tools import ToolContext
from omnirag.answer import citation_tokens
from omnirag.store import Store
from omnirag.store.store import MEMORY_FORMAT, quote_ident

IMAGE_TOKENS = 1500  # an attached image, as the full-read baseline estimates it (eval/systems/fullread.py)
TABULAR_FORMATS = frozenset({"csv", "tsv", "xlsx", "sqlite"})  # their text chunks only describe the table: rows from SQL

DIRECT_SYSTEM = """You are OmniRAG, a research assistant that answers questions about one team's files. The sources \
the question is about are small, so they are given to you in full in the user message, each passage and table row \
with its evidence id. Answer using ONLY these sources.

How to work:
- Read the whole of each source: every table row and every paragraph. A table's first column usually names the line \
item; its other columns are the periods or measures in the header.
- Do arithmetic step by step and write the formula (differences, changes, averages, sums, percentages). Keep the \
units and the scale of the source; do not add a scale (thousands, millions) the source does not state.
- The question may describe what it asks loosely; answer what it asks with the closest quantity the sources state, \
and say how you read it when that is not literal.

""" + answer_format().replace("exactly as the tool results show it", "exactly as the sources show it").replace(
    "appear in tool results for this question", "appear in the sources below"
)

DIRECT_USER = "{question}\n\nSources (complete; cite as [evidence_id]):\n\n{sources}"


@dataclass
class Route:
    """The sources of a small-input question and how they were picked."""

    source_ids: list[str]
    how: str  # named | collection
    tokens: dict[str, int]  # estimated tokens per source


@dataclass
class Rendered:
    text: str
    ids: list[str]
    images: list[Path]


def _current(store: Store) -> list:
    return [s for s in store.list_sources(archived=False) if s.format != MEMORY_FORMAT]


def _named(question: str, sources: list) -> list:
    q = question.lower()
    by_name = [s for s in sources if Path(s.relpath).name.lower() in q]
    if by_name:
        stems = {Path(s.relpath).stem.lower() for s in by_name}
        return [s for s in sources if Path(s.relpath).stem.lower() in stems]  # the excerpt's other files too
    return [s for s in sources if re.search(r"(?<![\w.])" + re.escape(Path(s.relpath).stem.lower()) + r"(?![\w])", q)
            and len(Path(s.relpath).stem) >= 6]  # fmt: skip


def render_source(store: Store, source_id: str, with_images: bool = True) -> Rendered:
    """One source as the direct-read call sees it: its text chunks with their ids, its table rows (spreadsheets, CSV:
    their chunks only describe the table) with row ids and column names, an image's caption/OCR text under its
    `img:` id, and the kept image files."""
    src = store.get_source(source_id)
    lines, ids, images = [f"### {src.relpath}"], [], []
    tabular = src.format in TABULAR_FORMATS
    if src.format == "image":
        try:
            ev = store.resolve(f"img:{source_id}")
            body = "\n".join(x for x in ev.text.splitlines()[1:] if not x.startswith("image file: "))
            lines.append(f"[img:{source_id}] {body}".rstrip())
            ids.append(f"img:{source_id}")
            if with_images:
                images += [store.index_dir / p for p in ev.data.get("images", [])]
        except (KeyError, ValueError):
            pass
    else:
        for c in store.iter_chunks(source_id):
            if tabular and c.kind == "table_text":
                lines.append(c.text)  # "columns ...; N rows; title: ..." (no id: the rows below are the evidence)
                continue
            lines.append(f"[{c.chunk_id}] {c.text}")
            ids.append(c.chunk_id)
    if tabular:
        for t in store.list_tables(source_id):
            cols = [c.name for c in t.columns]
            units = {c.name: c.unit for c in t.columns if c.unit}
            head = f"table {t.table_name}: " + " | ".join(f"{c} ({units[c]})" if c in units else c for c in cols)
            lines.append(head)
            rids = [r[0] for r in store._records().execute(f"SELECT _rid FROM {quote_ident(t.table_name)} ORDER BY _rid")]
            for r in store.get_rows(t.table_name, rids):
                rid = f"row:{t.table_name}:{r['_rid']}"
                lines.append(f"[{rid}] " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols))
                ids.append(rid)
    return Rendered("\n".join(lines), ids, [p for p in images if p.is_file()])


def _tokens(r: Rendered) -> int:
    return estimate_tokens([{"role": "user", "content": r.text}]) + IMAGE_TOKENS * len(r.images)


def select_sources(question: str, ctx: ToolContext) -> tuple[Route | None, str]:
    """(the route, why) when the question qualifies for the small-input route, else (None, why not)."""
    s = ctx.config.agent
    if not s.direct_read or not ctx.config.components["agentic"]:
        return None, "off"
    store = ctx.store
    big = [t for t in store.list_tables(archived=False) if t.n_rows > s.direct_max_table_rows]
    if big:
        return None, f"a table of the collection has {big[0].n_rows} rows (> {s.direct_max_table_rows}): {big[0].table_name}"
    sources = _current(store)
    named = _named(question, sources)
    picked, how = (named, "named") if named else (sources, "collection")
    if not picked or len(picked) > s.direct_max_sources:
        return None, f"{len(picked)} {how} sources (limit {s.direct_max_sources})"
    tokens = {x.source_id: _tokens(render_source(store, x.source_id, s.direct_images)) for x in picked}
    over = [k for k, v in tokens.items() if v > s.direct_max_source_tokens]
    if over:
        return None, f"source {over[0]} is about {tokens[over[0]]} tokens (> {s.direct_max_source_tokens})"
    return Route([x.source_id for x in picked], how, tokens), how


def _image_part(path: Path, max_side: int) -> dict:
    from omnirag.ingest.vision import _encode

    mime, payload = _encode(path.read_bytes(), max_side)
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"}}


def run_direct_read(question: str, ctx: ToolContext, route: Route, prior: list[dict] | None = None) -> LoopResult:
    """One answer call over the whole rendered sources of `route` (no tools); citations limited to their ids (an
    answer citing other ids is sent back once, ids still unknown are removed), as in single-shot mode."""
    usage = empty_usage()
    with ctx.tracer.span("agent", "step", name="direct_read",
                         input={"question": question, "sources": route.source_ids, "how": route.how}) as span:  # fmt: skip
        parts = [render_source(ctx.store, sid, ctx.config.agent.direct_images) for sid in route.source_ids]
        shown = [i for p in parts for i in p.ids]
        ctx.log_evidence(shown)
        text_part = DIRECT_USER.format(question=question, sources="\n\n".join(p.text for p in parts))
        images = [im for p in parts for im in p.images]
        content: str | list = text_part
        if images:
            content = [*(_image_part(im, ctx.config.ingest.vision_max_side) for im in images),
                       {"type": "text", "text": text_part}]  # fmt: skip
        messages = [{"role": "system", "content": DIRECT_SYSTEM}, *(prior or []), {"role": "user", "content": content}]
        steps: list[dict] = [{"agent": "main", "event": "direct_read", "sources": list(route.source_ids),
                              "how": route.how, "tokens": dict(route.tokens), "images": len(images)}]  # fmt: skip
        reply = _chat(ctx, "answer", messages, None, "agent")
        add_usage(usage, _chat_usage(ctx, "answer", reply))
        text = clean_text(reply.content)
        unknown = [c for c in citation_tokens(text) if c not in shown]
        if unknown:
            listed = ", ".join(f"[{u}]" for u in unknown)
            steps.append({"agent": "main", "turn": 1, "event": "guard", "reason": "unknown_ids", "ids": unknown})
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": SINGLE_SHOT_UNKNOWN_IDS_MSG.format(ids=listed).replace(
                             "retrieved passages", "sources")}]  # fmt: skip
            reply = _chat(ctx, "answer", messages, None, "agent")
            add_usage(usage, _chat_usage(ctx, "answer", reply))
            text = clean_text(reply.content)
            still = [c for c in citation_tokens(text) if c not in shown]
            if still:
                text = drop_citations(text, still)
                steps.append({"agent": "main", "turn": 1, "event": "dropped_citations", "ids": still})
        span.set_output({"evidence_ids": shown, "text": text})
    return LoopResult(text, steps, shown, usage, turns=0, tool_calls=0, messages=messages)


__all__ = ["DIRECT_SYSTEM", "Route", "render_source", "run_direct_read", "select_sources"]
