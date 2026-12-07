"""Single-shot (non-agentic) answering: `components.agentic = false` (ablation 2).

One hybrid search with the question (k = `retrieval.top_k`, uncapped; the effective k is in the trace and in a
`single_shot` step of `QAResult.steps`; rendered exactly as the `search` tool renders
hits) and the source-card listing go into one answer call without tools. Citations are still required, in the
`[<evidence_id>]` format, and only ids shown in the retrieved passages are allowed: an answer citing other ids is
sent back once, and ids still unknown afterwards are removed. The result is a `LoopResult`, so reflection-free
verification and evaluation treat it like an agent draft. The planner, research sub-agents and reflection need tools
and do not run in this mode (see `OmniRAG.answer`).
"""

from __future__ import annotations

import re

from omnirag.agent.loop import LoopResult, _chat, _chat_usage, add_usage, clean_text, empty_usage
from omnirag.agent.prompts import (
    SINGLE_SHOT_NO_PASSAGES,
    SINGLE_SHOT_UNKNOWN_IDS_MSG,
    SINGLE_SHOT_USER,
    single_shot_prompt,
)
from omnirag.agent.tools import ToolContext, hidden_memory, render_hits
from omnirag.answer import citation_tokens
from omnirag.ingest.cards import cards_for_prompt
from omnirag.memory import memory_active

_CUT_HINT = " ... [passage cut; read_source for the rest]"  # the search tool's note names a tool that is not offered


def drop_citations(text: str, ids: list[str]) -> str:
    """`text` without the citation tokens `ids` (a bracket group left empty goes with them)."""
    for i in ids:
        tok = re.escape(i)
        text = re.sub(rf"[ \t]*[\[【]\s*{tok}\s*[\]】]", "", text)  # a group holding only this id
        text = re.sub(rf"(?<=[\[【,;\s]){tok}\s*[,;]?\s*(?=[^\]】\n]*[\]】])", "", text)  # one id of several
    return text


def run_single_shot(question: str, ctx: ToolContext, prior: list[dict] | None = None) -> LoopResult:
    """Retrieve once, answer once. `prior`: earlier conversation turns (context, not evidence)."""
    usage = empty_usage()
    with ctx.tracer.span("agent", "step", name="single_shot", input={"question": question}) as span:
        query = {"query": question}
        k = int(ctx.config.retrieval["top_k"])  # exactly retrieval.top_k: neither the tool's nor the index's cap
        with ctx.tracer.span("tool:search", "tool", "search", input={**query, "k": k}) as tool_span:
            # current versions only (omnirag/versions.py), no memory while it is off; None without either
            hits = ctx.index.search(question, k=k, max_k=max(k, 1),
                                    exclude_source_ids=(ctx.store.archived_source_ids() | hidden_memory(ctx)) or None)  # fmt: skip
            res = render_hits(ctx, hits)
            ctx.log_evidence(res.evidence_ids)
            tool_span.set_output({"content": res.content, "evidence_ids": res.evidence_ids, "k": k, "hits": len(hits)})
        shown = list(res.evidence_ids)
        passages = res.content.replace(_CUT_HINT, " ... [passage cut]") if shown else SINGLE_SHOT_NO_PASSAGES
        steps: list[dict] = [
            {"agent": "main", "turn": 1, "tool": "search", "args": query, "evidence_ids": shown, "error": res.error},
            {"agent": "main", "event": "single_shot", "retrieval": {"k": k, "hits": len(hits)}},
        ]
        cards = cards_for_prompt(ctx.store, memory=memory_active(ctx.config))
        messages = [
            {"role": "system", "content": single_shot_prompt(ctx.config, cards)},
            *(prior or []),
            {"role": "user", "content": SINGLE_SHOT_USER.format(question=question, passages=passages)},
        ]
        reply = _chat(ctx, "answer", messages, None, "agent")
        add_usage(usage, _chat_usage(ctx, "answer", reply))
        text = clean_text(reply.content)
        unknown = [c for c in citation_tokens(text) if c not in shown]
        if unknown:
            listed = ", ".join(f"[{u}]" for u in unknown)
            steps.append({"agent": "main", "turn": 1, "event": "guard", "reason": "unknown_ids", "ids": unknown})
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": SINGLE_SHOT_UNKNOWN_IDS_MSG.format(ids=listed)},
            ]
            reply = _chat(ctx, "answer", messages, None, "agent")
            add_usage(usage, _chat_usage(ctx, "answer", reply))
            text = clean_text(reply.content)
            still = [c for c in citation_tokens(text) if c not in shown]
            if still:
                text = drop_citations(text, still)
                steps.append({"agent": "main", "turn": 1, "event": "dropped_citations", "ids": still})
        span.set_output({"evidence_ids": shown, "text": text, "k": k})
    return LoopResult(text, steps, shown, usage, turns=1, tool_calls=1, messages=messages)
