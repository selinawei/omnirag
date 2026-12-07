"""The `research` tool: a sub-agent with a fresh context for broad, multi-source reading (Fireworks pattern).

It runs the agent loop on its own conversation (researcher prompt + the task) with the tools `search, read_source,
read_source_card, run_sql, calculate` for at most `limits.subagent_steps` steps, and only its findings (at most
`limits.research_max_words` words, default 300, with evidence ids) return to the caller. Capped at `limits.max_research_calls` per question; unavailable when
`components.subagents` is false. Registered through `register_tool` when `omnirag.agent` is imported.
"""

from __future__ import annotations

import re
from typing import Any

from omnirag.agent.loop import run_loop
from omnirag.agent.prompts import research_max_words, researcher_prompt
from omnirag.agent.tools import ToolContext, build_tools, hidden_memory, register_tool
from omnirag.answer import cited_ids
from omnirag.ingest.cards import cards_for_prompt
from omnirag.memory import memory_active
from omnirag.tools import ToolResult, ToolSpec

RESEARCH_TOOLS = frozenset({"search", "read_source", "read_source_card", "run_sql", "calculate"})
_WORD = re.compile(r"\S+")


def research_enabled(ctx: ToolContext) -> bool:
    return bool(ctx.config.components["subagents"])


def cap_words(text: str, n: int) -> str:
    """`text` cut after its n-th word (layout kept), with a note when something was cut."""
    words = list(_WORD.finditer(text))
    if len(words) <= n:
        return text
    return text[: words[n - 1].end()] + " ... [findings cut at the word limit]" if n > 0 else ""


def run_research(ctx: ToolContext, task: str, sources: Any = None) -> ToolResult:
    if not research_enabled(ctx):
        return ToolResult.failure("research is disabled in this configuration; use the other tools directly")
    if not isinstance(task, str) or not task.strip():
        return ToolResult.failure("task must be a non-empty instruction")
    source_ids = [sources] if isinstance(sources, str) else [str(s) for s in sources or []]
    if source_ids:
        hidden = hidden_memory(ctx)  # memory switched off: not a source
        valid = [s.source_id for s in ctx.store.list_sources() if s.source_id not in hidden]
        bad = [s for s in source_ids if s not in valid]
        if bad:
            current = [s.source_id for s in ctx.store.list_sources(archived=False)  # earlier versions not listed
                       if s.source_id not in hidden]  # fmt: skip
            return ToolResult.failure(f"unknown source id(s) {', '.join(bad)}; valid source ids: {', '.join(current)}")
    cap = int(ctx.config.limits["max_research_calls"])
    n = ctx.bump_research()
    if n > cap:
        return ToolResult.failure(
            f"research limit ({cap} calls per question) reached; answer from the findings you have"
        )

    label = f"research[{n}]"
    child = ctx.child(allowed=set(RESEARCH_TOOLS))
    specs = build_tools(child, set(RESEARCH_TOOLS))
    user = f"Task: {task.strip()}"
    if source_ids:
        user += (
            f"\nScope: sources {', '.join(source_ids)}. Pass them as the sources filter of search and read them with "
            "read_source; use other sources only if these lack something the task needs."
        )
    messages = [
        {"role": "system", "content": researcher_prompt(ctx.config, cards_for_prompt(ctx.store, memory=memory_active(ctx.config)))},
        {"role": "user", "content": user},
    ]
    sub = run_loop(
        messages, specs, child, int(ctx.config.limits["subagent_steps"]), agent=label, component="research"
    )
    findings = cap_words(sub.text, research_max_words(ctx.config)) or "(no findings)"
    with ctx.lock:
        known = set(ctx.evidence)
    cited = [i for i in cited_ids(findings) if i in known]
    content = f"findings of {label} (cite their evidence ids directly):\n{findings}"
    data = {"agent": label, "steps": sub.steps, "usage": sub.usage, "turns": sub.turns,
            "evidence_ids": sub.evidence_ids}  # fmt: skip
    return ToolResult(content=content, evidence_ids=cited, data=data)


def _spec_research(ctx: ToolContext) -> ToolSpec:
    steps = ctx.config.limits["subagent_steps"]
    words = research_max_words(ctx.config)
    return ToolSpec(
        "research",
        "Delegate one focused reading task to a research sub-agent with its own fresh context and the tools search, "
        f"read_source, read_source_card, run_sql and calculate (up to {steps} steps). It reads in depth and returns "
        f"at most {words} words of findings with evidence ids that you can cite directly. Use it only for broad reading "
        "across several sources or long documents; call it several times in the same turn to run the calls in "
        "parallel (e.g. one per source or per sub-question). Not for simple lookups: call the tools directly.",
        {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Specific instruction, e.g. 'List the risks the "
                                                          "migration plan names for the billing database'."},
                "sources": {"type": "array", "items": {"type": "string"},
                            "description": "Optional source ids to focus on (ids as shown in the source list)."},
            },
            "required": ["task"],
        },
        lambda task, sources=None: run_research(ctx, task, sources),
    )  # fmt: skip


register_tool("research", _spec_research)
