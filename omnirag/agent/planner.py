"""The planner: a router, then (for complex questions) a task DAG whose nodes run as sub-loops (proposal 5.3).

1. Router (role `router`, one structured call, thinking off): `{complexity: simple | complex, reason}`. Simple goes
   straight to the main loop.
2. Planner (role `planner`, structured, thinking off): `{nodes: [{id, goal, needs_evidence, tool_hint, depends_on}]}`,
   at most `planner.max_nodes` nodes. Unknown dependencies and edges that would close a cycle are dropped.
3. Executor: nodes run in dependency order, independent ones in parallel up to `limits.plan_concurrency`. Each node is
   an agent loop on a child context (tools `search, read_source, read_source_card, run_sql, calculate`, no `research`)
   for at most `limits.node_steps` steps (each call capped at `planner.node_max_tokens`); it gets its goal, the
   evidence it needs and the findings of its dependencies and returns at most `planner.node_words` words with evidence
   ids. A failed node is reported, not fatal.
4. The main loop then synthesises: the findings enter as one context message (nodes labelled "Sub-task k", never a
   bracketed id that could be copied as a citation; the message restates the lead and citation rules) and the main
   loop may still call tools.
   The evidence log is shared, so node evidence ids are citable. The nodes' `needs_evidence` feed reflection.

Anything malformed (router or planner reply, empty plan) falls back to the simple path and records why.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

from omnirag.agent.loop import LoopResult, add_usage, clean_text, empty_usage, run_loop
from omnirag.agent.prompts import FINDINGS_RULE, ROW_RULE, tables_note
from omnirag.agent.research import RESEARCH_TOOLS, cap_words
from omnirag.agent.tools import ToolContext, build_tools
from omnirag.answer import ID_TOKEN_RE, cited_ids
from omnirag.config import ConfigError
from omnirag.ingest.cards import cards_for_prompt
from omnirag.llm import BudgetExceeded, LLMError, thinking_kwargs
from omnirag.llm.client import parse_arguments
from omnirag.memory import memory_active

ROUTER_ROLE = "router"
PLANNER_ROLE = "planner"
NODE_TOOLS = frozenset(RESEARCH_TOOLS)
COMPONENT = "planner"

ROUTER_SYSTEM = """You route questions about one team's files (documents, spreadsheets, databases, images) before \
an agent answers them. Decide whether the question is:
- "simple": one lookup, one calculation, or one source answers it; a capable agent can just do it directly;
- "complex": it needs several distinct pieces of evidence that depend on each other or come from different sources \
(e.g. first find a name or rule in a document, then use it to query a table, then combine the results), or it compares \
or aggregates across several sources, entities or periods.
When unsure, choose "simple". Reply with JSON only: {"complexity": "simple" | "complex", "reason": "<one sentence>"}."""

ROUTER_USER = """Question: {question}
{context}
Sources (id [kind]: description (dates: coverage)):
{sources}"""

PLANNER_SYSTEM = """You plan how to answer a complex question about one team's files (sources listed below). Split \
it into at most {max_nodes} sub-tasks (nodes). For every node give:
- id: a short unique id such as "n1";
- goal: one specific, self-contained instruction for a sub-agent that can search, read sources, read table cards, \
run SQL and calculate. Copy the question's qualifiers verbatim into every goal they apply to (which entities, any \
status, period, unit or filter, and words such as "any" or "all"): never narrow, widen or add a filter the question \
does not state. A node reports facts and never the final answer: it does not conclude a total, a zero or "none" \
for the whole question;
- needs_evidence: the evidence this node must find, one short phrase per item (e.g. "the price-change rule and its \
effective date", "rows of table experiments for the voice project"); this is what the final answer will be checked \
against;
- tool_hint: the best tool to start with (search, read_source, read_source_card, run_sql or calculate), or "";
- depends_on: ids of nodes whose findings this node needs first (use this only for real serial dependencies, e.g. a \
project codename found in one node is needed to filter the rows of another); independent nodes must not depend on \
each other, so they can run in parallel.
Use as few nodes as the question needs. Do not add a final "combine" node: the answer is written afterwards from the \
findings. Reply with JSON only: {"nodes": [{"id", "goal", "needs_evidence", "tool_hint", "depends_on"}]}.

Sources (id [kind]: description (dates: coverage)):
{sources}"""

NODE_SYSTEM = """You are a sub-agent of OmniRAG executing one node of a plan to answer a question about one team's \
files (sources listed below). Do only your node's goal. Use search (several differently worded queries, phrased like \
the text you expect to find) and read_source for documents; for records and anything countable read the table's card \
with read_source_card, then use run_sql; use calculate for every arithmetic step.
{row_rule}If 2-3 searches in a row add nothing new, stop and report what you found.
{findings_rule}
Return concise findings (at most {max_words} words): the facts that meet the node's goal, each cited inline with its \
evidence id in square brackets exactly as the tool results show it (e.g. [chunk:report_pdf:c3], [sql:0123456789ab]); \
give exact names, values and units that later nodes may need; say explicitly what you could not find. No \
introduction or conclusion. Write in the language of the question.

Sources (id [kind]: description (dates: coverage)):
{sources}""".replace("{row_rule}", ROW_RULE).replace("{findings_rule}", FINDINGS_RULE)

NODE_USER = """Overall question (context only): {question}
{context}
Your node {id}: {goal}
Evidence needed: {needs}
Suggested first tool: {hint}
{deps}"""

SYNTHESIS_MSG = """The question was split into sub-tasks that sub-agents have already worked on. Their findings \
follow; the evidence ids in square brackets inside them are citable directly.

{findings}

Answer the original question now from these findings, in the answer format of the system prompt:
- The first sentence is the direct answer to the question, with its own citations; no heading or label (such as \
"Supporting details") comes before it. Supporting detail follows.
- Cite evidence ids only, exactly as the findings or tool results show them; never cite sub-task labels or numbers.
- The findings are facts, not the answer: decide the answer yourself from the question as asked.
You may still call tools to check a finding, fill a gap or read a failed sub-task's topic yourself; cite only ids \
shown in the findings or in tool results for this question."""

ROUTE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "route",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "complexity": {"type": "string", "enum": ["simple", "complex"]},
                "reason": {"type": "string"},
            },
            "required": ["complexity", "reason"],
            "additionalProperties": False,
        },
    },
}


def plan_format(max_nodes: int) -> dict:
    node = {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "goal": {"type": "string"},
            "needs_evidence": {"type": "array", "items": {"type": "string"}},
            "tool_hint": {"type": "string"},
            "depends_on": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["id", "goal", "needs_evidence", "tool_hint", "depends_on"],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "plan",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"nodes": {"type": "array", "items": node, "maxItems": max_nodes}},
                "required": ["nodes"],
                "additionalProperties": False,
            },
        },
    }


@dataclass
class PlanNode:
    id: str
    goal: str
    needs_evidence: list[str] = field(default_factory=list)
    tool_hint: str = ""
    depends_on: list[str] = field(default_factory=list)


@dataclass
class NodeResult:
    id: str
    status: str  # done | failed
    findings: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    error: str | None = None
    steps: list[dict] = field(default_factory=list)
    usage: dict[str, float] = field(default_factory=empty_usage)
    turns: int = 0
    tool_calls: int = 0


@dataclass
class PlanRun:
    """What the planner stage decided and found; `simple` means the main loop runs on the question alone."""

    simple: bool = True
    reason: str = ""  # the router's reason
    note: str | None = None  # why the simple path was taken although planning was on (a fallback), else None
    nodes: list[PlanNode] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)  # edges and nodes removed while validating the plan
    results: dict[str, NodeResult] = field(default_factory=dict)

    @property
    def expected_evidence(self) -> list[str]:
        return [e for n in self.nodes for e in n.needs_evidence]

    @property
    def steps(self) -> list[dict]:
        return [s for n in self.nodes if n.id in self.results for s in self.results[n.id].steps]

    @property
    def evidence_ids(self) -> list[str]:
        out: list[str] = []
        for n in self.nodes:
            for i in self.results[n.id].evidence_ids if n.id in self.results else []:
                if i not in out:
                    out.append(i)
        return out

    @property
    def tool_calls(self) -> int:
        return sum(r.tool_calls for r in self.results.values())

    @property
    def usage(self) -> dict[str, float]:
        total = empty_usage()
        for r in self.results.values():
            add_usage(total, r.usage)
        return total

    def message(self) -> str | None:
        """The single context message carrying every node's findings (None on the simple path)."""
        if self.simple or not self.nodes:
            return None
        parts = []
        for k, n in enumerate(self.nodes, start=1):
            r = self.results.get(n.id)
            head = f"Sub-task {k}: {n.goal}"  # never "[n1]": a bracketed label gets copied as a citation
            if r is None or r.status != "done":
                why = r.error if r and r.error else "not run"
                parts.append(f"{head}\nFAILED ({why}); no findings.")
            else:
                parts.append(f"{head}\n{r.findings}")
        return SYNTHESIS_MSG.format(findings="\n\n".join(parts))

    def record(self) -> dict[str, Any]:
        """The plan as stored on the QAResult (JSON-ready)."""
        nodes = []
        for n in self.nodes:
            r = self.results.get(n.id)
            nodes.append({
                "id": n.id, "goal": n.goal, "needs_evidence": list(n.needs_evidence), "tool_hint": n.tool_hint,
                "depends_on": list(n.depends_on), "status": r.status if r else "not_run",
                "findings": r.findings if r else "", "evidence_ids": list(r.evidence_ids) if r else [],
                "error": r.error if r else None, "turns": r.turns if r else 0,
            })  # fmt: skip
        return {"route": "simple" if self.simple else "complex", "reason": self.reason, "note": self.note,
                "nodes": nodes, "dropped": list(self.dropped)}  # fmt: skip


# --- router and planner calls ---------------------------------------------------------------------------------------
def check_roles(ctx: ToolContext) -> None:
    for role in (ROUTER_ROLE, PLANNER_ROLE):
        try:
            ctx.config.endpoint_for(role)
        except KeyError as e:
            raise ConfigError(f"the planner needs role '{role}': {e.args[0]}") from None


def _structured(ctx: ToolContext, role: str, system: str, user: str, fmt: dict) -> tuple[Any, str | None]:
    """One structured call; returns (parsed JSON or None, problem)."""
    s = ctx.config.planner
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        res = ctx.llm.chat(role, messages, response_format=fmt, temperature=0, max_tokens=s.max_tokens,
                           component=COMPONENT, extra_body=thinking_kwargs(s.thinking))  # fmt: skip
    except LLMError as e:
        return None, f"{role} call failed ({type(e).__name__})"
    data, problem = parse_arguments(clean_text(res.content))
    return (data, None) if isinstance(data, dict) else (None, f"unusable {role} reply ({problem or 'not an object'})")


def _context(prior: list[dict]) -> str:
    lines = [f"- {m['role']}: {str(m['content'])[:300]}" for m in prior[-2:]]
    return ("\nEarlier conversation (context for follow-ups):\n" + "\n".join(lines) + "\n") if lines else ""


def route(question: str, ctx: ToolContext, prior: list[dict], cards: str) -> tuple[str, str, str | None]:
    """(complexity, reason, note); `note` is set when the reply was unusable and "simple" was assumed."""
    with ctx.tracer.span(COMPONENT, "step", name="planner:route", input={"question": question}) as span:
        user = ROUTER_USER.format(question=question.strip(), context=_context(prior), sources=cards.strip() or "(none)")
        data, problem = _structured(ctx, ROUTER_ROLE, ROUTER_SYSTEM, user, ROUTE_FORMAT)
        complexity = str(data.get("complexity", "")).strip().lower() if data else ""
        if complexity not in ("simple", "complex"):
            out = ("simple", "", problem or "router reply has no valid complexity; simple path used")
        else:
            out = (complexity, str(data.get("reason") or "").strip(), None)
        span.set_output({"complexity": out[0], "reason": out[1], "note": out[2]})
    return out


def _as_list(v: Any) -> list[str]:
    if isinstance(v, str):
        v = [v]
    return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []


def _reaches(deps: dict[str, list[str]], start: str, target: str) -> bool:
    """True when `target` is `start` or a (transitive) dependency of it."""
    stack, seen = [start], set()
    while stack:
        n = stack.pop()
        if n == target:
            return True
        if n not in seen:
            seen.add(n)
            stack.extend(deps.get(n, []))
    return False


def validate_plan(data: dict, max_nodes: int) -> tuple[list[PlanNode], list[str]]:
    """Nodes from the planner's reply: at most `max_nodes`, unique ids, goals required, only known dependencies and
    no cycle (an edge that would close one is dropped). Returns (nodes, what was dropped)."""
    dropped: list[str] = []
    raw = data.get("nodes") if isinstance(data.get("nodes"), list) else []
    nodes: list[PlanNode] = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("goal") or "").strip():
            dropped.append("node without a goal")
            continue
        if len(nodes) >= max_nodes:
            dropped.append(f"node beyond the limit of {max_nodes}")
            continue
        nid = str(item.get("id") or "").strip() or f"n{len(nodes) + 1}"
        if any(n.id == nid for n in nodes):
            dropped.append(f"duplicate node id {nid}")
            continue
        hint = str(item.get("tool_hint") or "").strip()
        nodes.append(PlanNode(nid, str(item["goal"]).strip(), _as_list(item.get("needs_evidence")),
                              hint if hint in NODE_TOOLS else "", _as_list(item.get("depends_on"))))  # fmt: skip
    known = {n.id for n in nodes}
    deps: dict[str, list[str]] = {}
    for n in nodes:
        kept: list[str] = []
        for d in dict.fromkeys(n.depends_on):
            if d not in known or d == n.id:
                dropped.append(
                    f"dependency {n.id} -> {d} (unknown node)" if d != n.id else f"dependency {n.id} -> itself"
                )
            elif _reaches(deps, d, n.id):
                dropped.append(f"dependency {n.id} -> {d} (would close a cycle)")
            else:
                kept.append(d)
                deps[n.id] = kept
        n.depends_on = kept
        deps[n.id] = kept
    return nodes, dropped


def make_plan(question: str, ctx: ToolContext, cards: str, prior: list[dict] | None = None) -> tuple[list[PlanNode], list[str], str | None]:
    """(nodes, dropped, note); `note` is set when no usable plan came back."""
    s = ctx.config.planner
    with ctx.tracer.span(COMPONENT, "step", name="planner:plan", input={"question": question}) as span:
        system = PLANNER_SYSTEM.replace("{max_nodes}", str(s.max_nodes)).replace("{sources}", cards.strip() or "(none)")
        system += tables_note(ctx.config)
        user = f"Question: {question.strip()}\n{_context(prior or [])}".rstrip()
        data, problem = _structured(ctx, PLANNER_ROLE, system, user, plan_format(s.max_nodes))
        nodes, dropped, note = [], [], problem
        if data is not None:
            nodes, dropped = validate_plan(data, s.max_nodes)
            if not nodes:
                note = "the planner returned no usable nodes; simple path used"
        span.set_output({"nodes": [vars(n) for n in nodes], "dropped": dropped, "note": note})
    return nodes, dropped, note


# --- execution ------------------------------------------------------------------------------------------------------
def _node_user(
    question: str, node: PlanNode, deps: list[tuple[PlanNode, NodeResult]], prior: list[dict] | None = None,
    positions: dict[str, int] | None = None,
) -> str:  # fmt: skip
    """The node's user message; a dependency is labelled "Sub-task k" by its 1-based position in the plan (as in the
    synthesis message; `positions`, else its order among the dependencies)."""
    dep_text = ""
    if deps:
        blocks = []
        for k, (d, r) in enumerate(deps, start=1):
            body = r.findings if r.status == "done" else f"FAILED ({r.error or 'no findings'}); no findings."
            blocks.append(f"Sub-task {(positions or {}).get(d.id, k)}: {d.goal}\n{body}")
        dep_text = "\nFindings of the nodes you depend on (use their values; their evidence ids are citable):\n" + (
            "\n\n".join(blocks)
        )
    return NODE_USER.format(
        question=question.strip(), context=_context(prior or []), id=node.id, goal=node.goal,
        needs="; ".join(node.needs_evidence) or "(not specified)", hint=node.tool_hint or "(your choice)", deps=dep_text,
    ).rstrip()  # fmt: skip


_ID_TOKEN = ID_TOKEN_RE  # case-sensitive; "page: 3" and a trailing ':' are not part of an id
REMOVED = "unverified id removed"


def strip_unknown_ids(text: str, known: set[str]) -> str:
    """`text` with every id-like token that is not in the evidence log (unknown or cut off) replaced by a marker, so
    the main loop is never told to cite it."""
    return _ID_TOKEN.sub(lambda m: m.group(0) if m.group(0) in known else REMOVED, text)


def run_node(question: str, node: PlanNode, deps: list[tuple[PlanNode, NodeResult]], ctx: ToolContext,
             cards: str, prior: list[dict] | None = None,
             positions: dict[str, int] | None = None) -> NodeResult:  # fmt: skip
    """One node as a sub-loop on a child context; any failure is the node's result (only BudgetExceeded propagates)."""
    s = ctx.config.planner
    label = f"node:{node.id}"
    span_input = {"id": node.id, "goal": node.goal, "needs_evidence": node.needs_evidence,
                  "depends_on": node.depends_on}  # fmt: skip
    with ctx.tracer.span(COMPONENT, "step", name=f"planner:node:{node.id}", input=span_input) as span:
        try:
            child = ctx.child(allowed=set(NODE_TOOLS))
            specs = build_tools(child, set(NODE_TOOLS))
            system = NODE_SYSTEM.replace("{max_words}", str(s.node_words)).replace("{sources}", cards.strip() or "(none)")
            system += tables_note(ctx.config)
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": _node_user(question, node, deps, prior, positions)}]  # fmt: skip
            sub: LoopResult = run_loop(messages, specs, child, int(ctx.config.limits["node_steps"]),
                                       agent=label, component=COMPONENT, max_tokens=s.node_max_tokens)  # fmt: skip
        except BudgetExceeded:
            raise  # the question's budget is gone: stop the plan instead of recording a failed node
        except Exception as e:  # noqa: BLE001 - a failed node is reported, not fatal
            out = NodeResult(node.id, "failed", error=f"{type(e).__name__}: {e}")
        else:
            findings = cap_words(sub.text, s.node_words)
            with ctx.lock:
                known = set(ctx.evidence)
            findings = strip_unknown_ids(findings, known)
            out = NodeResult(node.id, "done" if findings.strip() else "failed", findings,
                             [i for i in sub.evidence_ids if i in known], None if findings.strip() else "no findings",
                             sub.steps, sub.usage, sub.turns, sub.tool_calls)  # fmt: skip
            out.findings = findings.strip()
            # ids a node cites must come from tool results of this question; the loop's unknown-id guard checks that
            out.evidence_ids += [i for i in cited_ids(out.findings) if i in known and i not in out.evidence_ids]
        span.set_output({"status": out.status, "error": out.error, "findings": out.findings,
                         "evidence_ids": out.evidence_ids})  # fmt: skip
    return out


def execute_plan(
    question: str, nodes: list[PlanNode], ctx: ToolContext, cards: str, prior: list[dict] | None = None
) -> dict[str, NodeResult]:
    """Run the nodes in dependency order, up to `limits.plan_concurrency` at a time."""
    cap = max(1, int(ctx.config.limits["plan_concurrency"]))
    by_id = {n.id: n for n in nodes}
    positions = {n.id: k for k, n in enumerate(nodes, start=1)}  # "Sub-task k" labels, as in the synthesis message
    results: dict[str, NodeResult] = {}
    pending = [n.id for n in nodes]
    running: dict[Future, str] = {}
    with ThreadPoolExecutor(max_workers=cap) as pool:
        while pending or running:
            for nid in list(pending):
                if len(running) >= cap:
                    break
                node = by_id[nid]
                if all(d in results for d in node.depends_on):
                    pending.remove(nid)
                    deps = [(by_id[d], results[d]) for d in node.depends_on]
                    running[ctx.tracer.submit(pool, run_node, question, node, deps, ctx, cards, prior, positions)] = nid
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in done:
                results[running.pop(f)] = f.result()
    return results


def run_planner(question: str, ctx: ToolContext, prior: list[dict] | None = None) -> PlanRun:
    """The planner stage: route, plan and execute. Falls back to the simple path (with the reason) on any problem."""
    check_roles(ctx)
    prior = prior or []
    cards = cards_for_prompt(ctx.store, memory=memory_active(ctx.config))
    complexity, reason, note = route(question, ctx, prior, cards)
    if complexity == "simple":
        return PlanRun(True, reason, note)
    nodes, dropped, note = make_plan(question, ctx, cards, prior)
    if not nodes:
        return PlanRun(True, reason, note, [], dropped)
    return PlanRun(False, reason, None, nodes, dropped, execute_plan(question, nodes, ctx, cards, prior))


__all__ = ["NodeResult", "PlanNode", "PlanRun", "execute_plan", "make_plan", "route", "run_node", "run_planner",
           "validate_plan"]  # fmt: skip
