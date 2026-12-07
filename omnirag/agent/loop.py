"""The agent loop (Fireworks agentic-RAG pattern) and the thorough-mode self-check.

`run_loop` lets the model call tools until it writes a final answer:
- the tool calls of one turn run in parallel (`tracer.submit`, so their spans keep the loop as parent);
- after each turn's tool results a short `steps left: n` line is appended (`limits.show_budget`);
- at the step budget, after `limits.no_progress_turns` consecutive stale turns, or after an empty reply, one final
  call is made without tools and with thinking off (a reasoning model that thinks through its whole output budget
  writes no answer); an empty final reply is asked for once more. Raw tool-call markup a model writes into its text
  (`<tool_call>`, `<function=`) is removed from the final answer, and a reply cut at `max_tokens` inside its
  reasoning counts as empty. A turn is stale when it adds no new evidence id and every call in it either repeats an
  earlier (tool, arguments) pair of this loop or fails again (an error from a tool that already failed in this loop);
  so a first card read or a first SQL error followed by a corrected query is progress;
- context guard (F_core: a 157k-character source card overflowed the 65536-token window and the question ended in an
  error): every tool result is cut at `agent.tool_result_max_chars` with a note before it enters the conversation,
  and before each call whose endpoint states `context_tokens` the conversation is estimated against that window minus
  the call's output cap (`Calibration`: the previous call's real `usage.prompt_tokens` for what that call sent, plus
  `CHARS_PER_TOKEN` 1.5 for every character added since; 1.5 throughout before any usage is known, since the Qwen3
  tokenizer gives ~1.6 characters per token for SQL-result JSON and CJK, ~2 for table rows, ~4 for English prose);
  over it, tool results are compacted to their header and evidence-id lines oldest first, then dropped to a one-line
  note oldest first (the newest result last), until it fits;
- a call that overflows the context window anyway (`ContextTooLong`) while tools are offered compacts older tool
  results to their header and evidence-id lines and makes one final call without tools; a second overflow is raised;
- malformed tool arguments come back to the model as an error result;
- grounding guard: a final answer that cites evidence ids although no tool was called in this loop (or earlier in
  the same conversation, `prior_tool_calls`) is sent back once; ids cited but never produced for this question are
  listed back to the model once.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from omnirag.agent.prompts import (
    BUDGET_MSG,
    CONTEXT_MSG,
    EMPTY_MSG,
    NO_PROGRESS_MSG,
    STEPS_LEFT,
    UNGROUNDED_MSG,
    UNKNOWN_IDS_MSG,
    verify_prompt,
)
from omnirag.agent.tools import ToolContext, execute
from omnirag.answer import ID_TOKEN_RE, citation_tokens, parse_abstention
from omnirag.config import Config
from omnirag.llm import ChatResult, ContextTooLong, LLMError, ToolCall, thinking_kwargs
from omnirag.llm.client import clean_text
from omnirag.tools import ToolResult, ToolSpec

_OK_RE = re.compile(r"^\W*ok\b", re.IGNORECASE)  # a self-check verdict "OK", "**OK.**", "OK - all supported"
_ID_IN_LINE = ID_TOKEN_RE
COMPACT_LINE_CHARS = 300  # per kept line of a compacted tool result
COMPACTED_NOTE = "[compacted to fit the context window: content dropped, header and evidence ids kept]"
DROPPED_NOTE = "[dropped to fit the context window]"
CUT_NOTE = ("[cut at {n} of {total} characters to fit the context window: ask for less (a page, section or part, a "
            "narrower search, a more specific query)]")  # fmt: skip
CHARS_PER_TOKEN = 1.5  # uncalibrated context estimate: below every measured content type (SQL JSON ~1.6, CJK ~1.5)
CONTEXT_MARGIN = 0.05  # share of the window kept free for the chat template and estimate error
MAX_DROPPED_IDS = 20  # evidence ids named in a dropped tool result's note
_TOOL_MARKUP = re.compile(
    r"<tool_call>.*?(?:</tool_call>|\Z)|<function=[^>]*>.*?(?:</function>|\Z)|</?tool_call>|</function>", re.DOTALL
)


@dataclass
class LoopResult:
    text: str  # the final answer (or sub-agent findings)
    steps: list[dict]  # tool calls ({"agent", "turn", "tool", "args", "evidence_ids", "error"}) and loop events
    evidence_ids: list[str]  # ids returned by this loop's tool calls, first-seen order
    usage: dict[str, float]  # prompt_tokens, completion_tokens, cost_usd, gpu_s of this loop (and its sub-agents)
    turns: int = 0  # tool turns used (at most max_steps)
    tool_calls: int = 0
    forced: str | None = None  # why a final call without tools was made: budget | no_progress | empty | context
    messages: list[dict] = field(default_factory=list)  # the conversation up to (not including) `text`


def thinking_body(config: Config) -> dict | None:
    """`extra_body` for answer-model calls: None keeps the model default (`agent.thinking: null`)."""
    return thinking_kwargs(config.agent.thinking)


def empty_usage() -> dict[str, float]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "gpu_s": 0.0}


def add_usage(total: dict[str, float], part: dict[str, Any]) -> None:
    for k in total:
        total[k] += part.get(k, 0) or 0


def _chat_usage(ctx: ToolContext, role: str, res: ChatResult) -> dict[str, float]:
    local = ctx.config.endpoint_for(role)[1].kind == "local"
    return {
        "prompt_tokens": res.usage.prompt_tokens,
        "completion_tokens": res.usage.completion_tokens,
        "cost_usd": res.cost_usd,
        "gpu_s": res.latency_s if local else 0.0,
    }


def strip_tool_markup(text: str) -> str:
    """`text` without tool calls a model wrote as text (`<tool_call>…</tool_call>`, `<function=…>…</function>`, an
    unterminated one to the end, stray closing tags)."""
    return _TOOL_MARKUP.sub("", text).strip()


def final_text(res: ChatResult) -> str:
    """The answer text of a reply: reasoning and tool-call markup removed; empty when the reply was cut at
    `max_tokens` (`finish_reason=length`) inside its reasoning."""
    raw = res.content or ""
    if res.finish_reason == "length" and "<think>" in raw and "</think>" not in raw:
        return ""
    return strip_tool_markup(clean_text(raw))


AGENT_MAX_TOKENS = "agent"  # run_loop default: the output cap is `agent.max_tokens`


def _chat(
    ctx: ToolContext, role: str, messages: list[dict], tools: list[dict] | None, component: str,
    *, thinking_off: bool = False, max_tokens: int | None | str = AGENT_MAX_TOKENS,
) -> ChatResult:  # fmt: skip
    return ctx.llm.chat(
        role,
        messages,
        tools=tools,
        tool_choice="auto" if tools else None,
        temperature=0,
        max_tokens=ctx.config.agent.max_tokens if max_tokens == AGENT_MAX_TOKENS else max_tokens,
        component=component,
        extra_body=thinking_kwargs(False) if thinking_off else thinking_body(ctx.config),
    )


def _assistant_with_calls(res: ChatResult) -> dict:
    return {
        "role": "assistant",
        "content": res.content or "",
        "tool_calls": [
            {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
            for tc in res.tool_calls
        ],
    }


def _run_call(ctx: ToolContext, tc: ToolCall) -> ToolResult:
    if tc.parse_error is None:
        return execute(ctx, tc.name, tc.parsed if tc.parsed is not None else {})
    r = execute(ctx, tc.name, tc.arguments)  # still one tool span; its error names the expected parameters
    return ToolResult.failure(
        f"could not parse the arguments of {tc.name} ({tc.parse_error}); send one JSON object. {r.error or ''}".strip()
    )


def _call_key(tc: ToolCall) -> str:
    args = json.dumps(tc.parsed, sort_keys=True, default=str) if tc.parse_error is None else tc.arguments
    return f"{tc.name}\x00{args}"


def _compact(content: str) -> str:
    lines = content.splitlines()
    kept = lines[:1] + [line for line in lines[1:] if _ID_IN_LINE.search(line)]
    kept = [line if len(line) <= COMPACT_LINE_CHARS else line[:COMPACT_LINE_CHARS] + " ..." for line in kept]
    return "\n".join([*kept, COMPACTED_NOTE])


def cap_result(content: str, limit: int) -> str:
    """`content` cut at `limit` characters (at a line break when one is near) with a note saying how to ask for
    less; unchanged when it fits."""
    if len(content) <= limit:
        return content
    cut = content.rfind("\n", int(limit * 0.8), limit)
    head = content[: cut if cut > 0 else limit]
    return head.rstrip() + "\n" + CUT_NOTE.format(n=len(head), total=len(content))


def prompt_chars(messages: list[dict], tools: list[dict] | None = None) -> int:
    """Characters a call sends: message contents, tool calls (plus a small per-message overhead) and tool schemas."""
    chars = sum(len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or "")) + 16 for m in messages)
    return chars + (len(json.dumps(tools)) if tools else 0)


@dataclass
class Calibration:
    """What the previous call sent (characters) and what the server counted (`usage.prompt_tokens`)."""

    chars: int = 0
    tokens: int = 0

    def update(self, chars: int, tokens: int | None) -> None:
        if tokens and tokens > 0:
            self.chars, self.tokens = chars, int(tokens)


def estimate_tokens(messages: list[dict], tools: list[dict] | None = None, calib: Calibration | None = None) -> int:
    """Prompt tokens of `messages` (and the tool schemas). Uncalibrated: characters / `CHARS_PER_TOKEN`. Calibrated by
    the previous call: the larger of (a) characters at that call's own characters-per-token ratio and (b) its real
    token count plus every character added since at `CHARS_PER_TOKEN`, so content unlike the earlier conversation
    (rows of numbers after prose) is never estimated at the prose ratio."""
    chars = prompt_chars(messages, tools)
    if calib is None or not calib.tokens:
        return int(chars / CHARS_PER_TOKEN) + 1
    ratio = calib.chars / calib.tokens
    return max(int(chars / ratio) + 1, calib.tokens + int(max(0, chars - calib.chars) / CHARS_PER_TOKEN))


def prompt_budget(ctx: ToolContext, role: str, max_tokens: int | None) -> int | None:
    """Prompt tokens a call of `role` may use: the endpoint's `context_tokens` minus the output cap and a margin; None
    when the endpoint does not state its window."""
    window = ctx.config.endpoint_for(role)[1].context_tokens
    if not window:
        return None
    return int(window * (1 - CONTEXT_MARGIN)) - (max_tokens or 0)


def _drop(content: str) -> str:
    lines = content.splitlines()
    ids = list(dict.fromkeys(i for line in lines[1:] for i in _ID_IN_LINE.findall(line)))
    head = (lines[0][:COMPACT_LINE_CHARS] if lines else "").strip()
    named = f" evidence ids: {', '.join(ids[:MAX_DROPPED_IDS])}" + (" ..." if len(ids) > MAX_DROPPED_IDS else "")
    return f"{head} {DROPPED_NOTE}" + (named if ids else "")


def fit_context(messages: list[dict], budget: int, tools: list[dict] | None = None,
                calib: Calibration | None = None) -> dict | None:  # fmt: skip
    """Shorten tool results (oldest first: compacted, then dropped) until `messages` fit `budget` estimated tokens.
    Returns what was done (for the loop's steps), or None when they already fit."""
    before = estimate_tokens(messages, tools, calib)
    if before <= budget:
        return None
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    done = {"compacted": 0, "dropped": 0}
    for step, shorten in (("compacted", _compact), ("dropped", _drop)):
        for i in tool_idx:
            if estimate_tokens(messages, tools, calib) <= budget:
                break
            content = str(messages[i].get("content") or "")
            if DROPPED_NOTE in content or (step == "compacted" and content.endswith(COMPACTED_NOTE)):
                continue
            messages[i] = {**messages[i], "content": shorten(content)}
            done[step] += 1
    return {**done, "estimate": before, "after": estimate_tokens(messages, tools, calib), "budget": budget,
            "calibrated": bool(calib and calib.tokens)}


def compact_tool_results(messages: list[dict]) -> int:
    """Shorten the tool results of every turn but the last (all of them if there is one turn) to their first line
    and the lines naming evidence ids. Returns the number of messages shortened."""
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    turn_starts = [i for i, m in enumerate(messages) if m.get("role") == "assistant" and m.get("tool_calls")]
    older = [i for i in tool_idx if turn_starts and i < turn_starts[-1]] or tool_idx
    n = 0
    for i in older:
        content = str(messages[i].get("content") or "")
        if not content.endswith(COMPACTED_NOTE):
            messages[i] = {**messages[i], "content": _compact(content)}
            n += 1
    return n


def _run_calls(ctx: ToolContext, calls: list[ToolCall]) -> list[ToolResult]:
    if len(calls) == 1:
        return [_run_call(ctx, calls[0])]
    workers = min(len(calls), ctx.config.agent.max_parallel_tools)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [ctx.tracer.submit(pool, _run_call, ctx, tc) for tc in calls]
    out = []
    for tc, f in zip(calls, futures, strict=True):
        try:
            out.append(f.result())
        except Exception as e:  # noqa: BLE001 - execute never raises; this is a last resort
            out.append(ToolResult.failure(f"{tc.name} failed: {type(e).__name__}: {e}"))
    return out


def run_loop(
    messages: list[dict],
    tools: list[ToolSpec],
    ctx: ToolContext,
    max_steps: int,
    *,
    role: str = "answer",
    agent: str = "main",
    component: str = "agent",
    guard: bool = True,
    prior_tool_calls: int = 0,
    max_tokens: int | None | str = AGENT_MAX_TOKENS,
) -> LoopResult:
    """Run the tool-calling loop on `messages` (extended in place) with at most `max_steps` tool turns.

    `prior_tool_calls`: tool calls already made earlier in this same conversation (a loop continued after
    reflection); they count for the grounding guard, so an answer citing their results is not sent back.
    `max_tokens`: output cap of every call of this loop (default `agent.max_tokens`; planner nodes pass
    `planner.node_max_tokens`)."""
    specs = [t.to_openai() for t in tools]
    show_budget = bool(ctx.config.limits["show_budget"])
    no_progress_turns = int(ctx.config.limits["no_progress_turns"])
    steps: list[dict] = []
    loop_ids: list[str] = []
    seen_calls: set[str] = set()  # (tool, arguments) keys called in this loop
    failed_tools: set[str] = set()  # tools that returned an error in this loop
    usage = empty_usage()
    turns = calls = stale = 0
    forced: str | None = None
    asked: set[str] = set()
    text = ""
    cap = ctx.config.agent.tool_result_max_chars
    out_cap = ctx.config.agent.max_tokens if max_tokens == AGENT_MAX_TOKENS else max_tokens
    budget = prompt_budget(ctx, role, out_cap)
    calib = Calibration()

    def force(reason: str, message: str) -> None:
        nonlocal forced
        forced = reason
        messages.append({"role": "user", "content": message})
        steps.append({"agent": agent, "turn": turns, "event": "forced_final", "reason": reason})

    span_input = {"agent": agent, "max_steps": max_steps, "tools": [t.name for t in tools]}
    with ctx.tracer.span(component, "step", name=f"loop:{agent}", input=span_input) as span:
        while True:
            if specs and forced is None and turns >= max_steps:
                force("budget", BUDGET_MSG)
            offer = bool(specs) and forced is None
            sent_tools = specs if offer else None
            if budget is not None and (fit := fit_context(messages, budget, sent_tools, calib)):
                steps.append({"agent": agent, "turn": turns, "event": "context_guard", **fit})
            sent_chars = prompt_chars(messages, sent_tools)
            try:
                res = _chat(ctx, role, messages, specs if offer else None, component, thinking_off=forced is not None,
                            max_tokens=max_tokens)
            except ContextTooLong:
                if not offer:
                    raise
                shortened = compact_tool_results(messages)
                force("context", CONTEXT_MSG)
                steps[-1]["compacted"] = shortened
                continue
            add_usage(usage, _chat_usage(ctx, role, res))
            calib.update(sent_chars, res.usage.prompt_tokens)

            if res.tool_calls and offer:
                turns += 1
                calls += len(res.tool_calls)
                messages.append(_assistant_with_calls(res))
                results = _run_calls(ctx, res.tool_calls)
                progress = False
                for tc, r in zip(res.tool_calls, results, strict=True):
                    args = tc.parsed if tc.parse_error is None else tc.arguments
                    steps.append({"agent": agent, "turn": turns, "tool": tc.name, "args": args,
                                  "evidence_ids": list(r.evidence_ids), "error": r.error})  # fmt: skip
                    sub_steps = r.data.get("steps") if isinstance(r.data, dict) else None
                    if isinstance(sub_steps, list):
                        steps.extend(sub_steps)
                    if isinstance(r.data, dict) and isinstance(r.data.get("usage"), dict):
                        add_usage(usage, r.data["usage"])
                    for i in r.evidence_ids:
                        if i not in loop_ids:
                            loop_ids.append(i)
                            progress = True
                    key = _call_key(tc)
                    repeat = key in seen_calls
                    seen_calls.add(key)
                    fails_again = r.error is not None and tc.name in failed_tools
                    if r.error is not None:
                        failed_tools.add(tc.name)
                    if not repeat and not fails_again:
                        progress = True  # a new call that did not fail again (e.g. a first card read)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": cap_result(r.content, cap)})
                if show_budget:
                    messages[-1]["content"] += "\n\n" + STEPS_LEFT.format(n=max(max_steps - turns, 0))
                stale = 0 if progress else stale + 1
                if stale >= no_progress_turns and turns < max_steps:
                    force("no_progress", NO_PROGRESS_MSG)
                continue

            text = final_text(res)
            if not text and forced is None and specs:
                force("empty", EMPTY_MSG)
                continue
            if not text and forced is not None and "empty_final" not in asked:
                asked.add("empty_final")  # the forced final reply was empty too: ask once more
                messages.append({"role": "user", "content": EMPTY_MSG})
                steps.append({"agent": agent, "turn": turns, "event": "reask", "reason": "empty_final",
                              "finish_reason": res.finish_reason})  # fmt: skip
                continue
            if guard and text:
                cited = citation_tokens(text)
                grounded = calls + prior_tool_calls > 0
                if cited and not grounded and offer and turns < max_steps and "ungrounded" not in asked:
                    asked.add("ungrounded")
                    messages += [{"role": "assistant", "content": text}, {"role": "user", "content": UNGROUNDED_MSG}]
                    steps.append({"agent": agent, "turn": turns, "event": "guard", "reason": "ungrounded"})
                    continue
                with ctx.lock:
                    known = set(ctx.evidence)
                unknown = [c for c in cited if c not in known and c not in loop_ids]
                if unknown and "unknown_ids" not in asked:
                    asked.add("unknown_ids")
                    listed = ", ".join(f"[{u}]" for u in unknown)
                    messages += [
                        {"role": "assistant", "content": text},
                        {"role": "user", "content": UNKNOWN_IDS_MSG.format(ids=listed)},
                    ]
                    steps.append({"agent": agent, "turn": turns, "event": "guard", "reason": "unknown_ids",
                                  "ids": unknown})  # fmt: skip
                    continue
            break
        span.set_output({"turns": turns, "tool_calls": calls, "forced": forced, "evidence_ids": loop_ids,
                         "text": text})  # fmt: skip
    return LoopResult(text, steps, loop_ids, usage, turns, calls, forced, messages)


class SelfCheck(NamedTuple):
    text: str  # the answer to use: the draft, or the corrected answer when `revised`
    revised: bool
    usage: dict[str, float]
    note: str | None = None  # why a rewrite was rejected or the check could not run


def _rewrite_problem(draft: str, rewrite: str, ctx: ToolContext) -> str | None:
    """Why a self-check rewrite must not replace the draft, or None when it may."""
    cited = citation_tokens(rewrite)
    with ctx.lock:
        known = set(ctx.evidence)
    unknown = [c for c in cited if c not in known]
    if unknown:
        return "rewrite rejected: it cites ids never produced for this question: " + ", ".join(unknown[:5])
    if not cited and citation_tokens(draft) and not parse_abstention(draft)[0]:
        return "rewrite rejected: it drops every citation of the draft"
    return None


def self_check(messages: list[dict], draft: str, ctx: ToolContext, *, role: str = "answer") -> SelfCheck:
    """Thorough mode: check the draft against the tool results in the same context (cheap with prompt caching).

    The draft is kept when the model replies OK (a reply starting with "OK" and citing nothing, or an empty reply),
    when the call fails (e.g. the context overflows), and when the rewrite cites ids never produced for this question
    or drops every citation of a cited, non-abstaining draft; otherwise the rewrite replaces it.
    """
    msgs = [*messages, {"role": "assistant", "content": draft}, {"role": "user", "content": verify_prompt(ctx.config)}]
    with ctx.tracer.span("self_check", "step", name="self_check", input={"draft": draft}) as span:
        try:
            res = _chat(ctx, role, msgs, None, "self_check")
        except LLMError as e:
            out = SelfCheck(draft, False, empty_usage(), f"self-check failed ({type(e).__name__}); draft kept")
            span.set_output({"revised": False, "note": out.note})
            return out
        usage = _chat_usage(ctx, role, res)
        verdict = clean_text(res.content)
        if not verdict or (_OK_RE.match(verdict) and not citation_tokens(verdict)):
            out = SelfCheck(draft, False, usage)
        else:
            note = _rewrite_problem(draft, verdict, ctx)
            out = SelfCheck(draft, False, usage, note) if note else SelfCheck(verdict, True, usage)
        span.set_output({"verdict": verdict, "revised": out.revised, "note": out.note})
    return out
