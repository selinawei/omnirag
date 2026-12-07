"""Command line: `omnirag ingest`, `omnirag watch`, `omnirag ask`, `omnirag trace`, `omnirag serve`.

omnirag ingest <dir> --index <dir> [--retry-degraded] [--config F] [--profile P]... [--set k=v]...
omnirag watch <dir> --index <dir> [--interval S] [--config F] [--profile P]... [--set k=v]...
omnirag ask "<question>" --index <dir> [--mode fast|thorough] [-v] [--propose-memory] [--config F] [--profile P]...
    [--set k=v]...
omnirag memory list|confirm '<proposal json>' [--resolution R]|delete <id> --index <dir> [--config F] ...
omnirag trace <trace.jsonl> [--qid Q]
omnirag serve --index <dir> [--port 8000] [--host 127.0.0.1] [--allow-ingest] [--allow-remote-memory] [--config F]
    [--profile P]... [--set k=v]...
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from omnirag import memory as mem
from omnirag.config import ConfigError, load_config
from omnirag.llm import BudgetExceeded, LLMError
from omnirag.pipeline import MODES, OmniRAG
from omnirag.retrieve import IndexMismatchError

ARG_CHARS = 120  # tool arguments shown per step / span


def _short(value: Any, n: int = ARG_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def _load(args: argparse.Namespace):
    return load_config(args.config, args.set, args.profile)


# --- ingest ----------------------------------------------------------------------------------------------------
def cmd_ingest(args: argparse.Namespace) -> int:
    rag = OmniRAG(_load(args), args.index)  # `ingest` checks the ingestion roles' keys only (not the verifier's)
    report = rag.ingest(args.root, retry_degraded=args.retry_degraded)
    for w in report.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    for f in report.files:
        if f.status in ("failed", "skipped"):
            print(f"  {f.status}: {f.relpath}: {f.reason}")
        for w in f.warnings:
            print(f"  warning: {f.relpath}: {w}")
    degraded = {s.relpath: s.meta["degraded"] for s in rag.store.list_sources() if s.meta.get("degraded")}
    for rel, what in degraded.items():
        print(f"  degraded: {rel}: " + "; ".join(f"{k}: {v}" for k, v in what.items()))
    summary = report.summary()
    print(json.dumps({**summary, "seconds": round(summary["seconds"], 2)}))
    print(f"sources: {len(rag.store.list_sources())}, cards: {len(rag.store.list_cards())}, "
          f"indexed chunks: {len(rag.index.rows)}")  # fmt: skip
    print(f"index: {rag.index_dir}\ntrace: {rag.trace_path}")
    return 0


# --- watch -----------------------------------------------------------------------------------------------------
def cmd_watch(args: argparse.Namespace) -> int:
    from omnirag.ingest.watch import Watcher, watch_ingest_fn

    rag = OmniRAG(_load(args), args.index)
    interval = float(args.interval if args.interval is not None else rag.config.versions.watch_interval_s)
    if interval <= 0:
        raise ConfigError(f"--interval must be positive, got {interval:g}")
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    rag.preflight(answering=False, ingestion=True)
    print(f"watching {root} every {interval:g} s into {rag.index_dir} (Ctrl+C to stop)", flush=True)
    watcher = Watcher(root, watch_ingest_fn(rag, root), exclude=rag.index_dir,
                      log=lambda line: print(line, flush=True))  # fmt: skip
    try:
        watcher.run(interval)
    except KeyboardInterrupt:
        print("stopped")
    return 0


# --- ask -------------------------------------------------------------------------------------------------------
def _step_line(s: dict) -> str:
    who = f"{s.get('agent', 'main')}" + (f" turn {s['turn']}" if s.get("turn") is not None else "")
    if "tool" in s:
        out = f"  -> {who}: {s['tool']}({_short(s.get('args'))})"
        if s.get("error"):
            return out + f" ! {_short(s['error'], 80)}"
        ids = s.get("evidence_ids") or []
        return out + (f" -> {', '.join(ids[:6])}" + (f" (+{len(ids) - 6})" if len(ids) > 6 else "") if ids else "")
    extra = {k: v for k, v in s.items() if k not in ("agent", "turn", "event")}
    return f"  .. {who}: {s.get('event')} {_short(extra) if extra else ''}".rstrip()


def cmd_ask(args: argparse.Namespace) -> int:
    rag = OmniRAG(_load(args), args.index)
    propose = bool(getattr(args, "propose_memory", False))
    rag.preflight(answering=True, memory=propose)  # answering and verification keys (also checked by `answer`)
    qid = f"q-{uuid.uuid4().hex[:10]}"
    r = rag.answer(args.question, mode=args.mode, qid=qid)
    if args.verbose:
        for s in r.steps:
            print(_step_line(s))
    print(f"\n{r.answer}\n")
    if r.abstained:
        print(f"[abstained: {r.abstain_reason}]")
    if args.verbose and r.evidence:
        print("evidence:")
        for eid, text in r.evidence.items():
            print(f"  [{eid}] {_short(text, 160)}")
    u = r.usage
    tools = sum(1 for s in r.steps if "tool" in s)
    print(f"[{r.latency_s:.1f}s, {int(u['prompt_tokens'])} in / {int(u['completion_tokens'])} out tokens, "
          f"${u['cost_usd']:.4f}, {u['gpu_s']:.1f} GPU s, {tools} tool calls, {r.mode} mode]")  # fmt: skip
    print(f"trace: {r.trace_path}")
    if propose:
        try:
            _propose(rag, args.question, qid)
        except Exception as e:  # noqa: BLE001 - the answer above is already printed; a proposal failure is reported
            print(f"memory: proposals failed: {rag.tracer.redact(f'{type(e).__name__}: {e}')}", file=sys.stderr)
    return 0


def _ask_user(prompt: str, choices: dict[str, str], default: str) -> str:
    """One answer from the terminal: the value of the first letter typed (default on empty input or end of input)."""
    try:
        reply = input(prompt).strip().lower()
    except EOFError:
        return choices[default]
    return choices.get(reply[:1], choices[default])


def _propose(rag: OmniRAG, question: str, qid: str) -> None:
    """`ask --propose-memory`: print the proposals; on a terminal, ask y/n per item and confirm the accepted ones
    (a conflict asks which side wins)."""
    if not mem.memory_active(rag.config):
        print("memory: off in this configuration (components.memory=false)")
        return
    proposals = rag.propose_memory(question, qid=qid)
    if not proposals:
        print("memory: nothing to remember")
        return
    interactive = sys.stdin.isatty()
    for p in proposals:
        print(f"memory proposal ({p['kind']}): {p['text']}\n  from: \"{p['quote']}\"")
        if not interactive:
            print(f"  confirm with: omnirag memory confirm {shlex.quote(json.dumps(p, ensure_ascii=False))} --index ...")
            continue
        if _ask_user("  remember this? [y/N] ", {"y": "y", "n": "n"}, "n") != "y":
            continue
        _confirm_print(rag, p, None, interactive)


def _confirm_print(rag: OmniRAG, proposal: dict, resolution: str | None, interactive: bool) -> int:
    out = rag.confirm_memory(proposal, resolution)
    if out["status"] == "conflict":
        print("  conflicts with:")
        for e in out["existing"]:
            print(f"    [{e['evidence_id']}] ({e['source']}) {_short(e['text'], 160)}")
        if not interactive:
            print("  nothing stored; confirm again with --resolution keep_new | keep_existing | keep_both")
            return 2
        choice = _ask_user("  keep [n]ew, keep [e]xisting or keep [b]oth? [e] ",
                           {"n": "keep_new", "e": "keep_existing", "b": "keep_both"}, "e")  # fmt: skip
        out = rag.confirm_memory(proposal, choice, [e["evidence_id"] for e in out["existing"]])
    if out["status"] == "stored":
        deleted = f" (deleted {', '.join(out['deleted'])})" if out.get("deleted") else ""
        print(f"  remembered as [{out['evidence_id']}]{deleted}")
    else:
        print("  not stored (kept the existing information)")
    return 0


# --- memory ----------------------------------------------------------------------------------------------------
def cmd_memory(args: argparse.Namespace) -> int:
    rag = OmniRAG(_load(args), args.index)
    if args.action == "list":
        items = rag.memory_items()
        for item in items:
            print(mem.render_item(item))
        print(f"{len(items)} memory item(s)")
        return 0
    if args.action == "delete":
        if not args.value:
            raise mem.MemoryRequestError("usage: omnirag memory delete <chunk:memory:c<n>> --index <dir>")
        rag.delete_memory(args.value)
        print(f"deleted {args.value}")
        return 0
    try:
        proposal = json.loads(args.value or "")
    except ValueError as e:
        raise mem.MemoryRequestError(f"the proposal must be JSON ({e})") from None
    return _confirm_print(rag, proposal, args.resolution, sys.stdin.isatty() and args.resolution is None)


# --- trace -----------------------------------------------------------------------------------------------------
def _span_line(r: dict) -> str:
    component, kind = r.get("component", "?"), r.get("kind", "?")
    parts = [f"{component} [{kind}]"]
    if r.get("name") and r["name"] != component:
        parts.append(str(r["name"]))
    parts.append(f"{r.get('latency_s', 0.0):.2f}s")
    u = r.get("usage") or {}
    if u.get("prompt_tokens") or u.get("completion_tokens"):
        parts.append(f"{u.get('prompt_tokens', 0)} in / {u.get('completion_tokens', 0)} out")
    if r.get("cost_usd"):
        parts.append(f"${r['cost_usd']:.4f}")
    if kind == "tool":
        parts.append(_short(r.get("input"), 80))
        out = r.get("output") or {}
        if isinstance(out, dict) and out.get("evidence_ids"):
            parts.append("-> " + ", ".join(out["evidence_ids"][:5]))
        if isinstance(out, dict) and out.get("error"):
            parts.append("! " + _short(out["error"], 80))
    err = r.get("error")
    if isinstance(err, dict):
        parts.append(f"ERROR {err.get('type')}: {_short(err.get('message', ''), 80)}")
    return "  ".join(parts)


def _show_tree(children: dict[Any, list[dict]], parent: Any, depth: int) -> None:
    for r in sorted(children.get(parent, []), key=lambda x: x.get("t_start", 0.0)):
        print("  " * depth + _span_line(r))
        if r.get("span_id"):
            _show_tree(children, r["span_id"], depth + 1)


def cmd_trace(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.is_file():
        raise FileNotFoundError(f"no trace file at {path}")
    records = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"  (line {n} is not JSON; skipped)")
    by_q: dict[Any, list[dict]] = defaultdict(list)
    for r in records:
        if args.qid is None or r.get("qid") == args.qid:
            by_q[r.get("qid")].append(r)
    for qid, recs in by_q.items():
        ids = {r.get("span_id") for r in recs} - {None}
        children: dict[Any, list[dict]] = defaultdict(list)
        for r in recs:
            children[r.get("parent_id") if r.get("parent_id") in ids else None].append(r)

        tok_in = sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in recs)
        tok_out = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in recs)
        cost = sum(r.get("cost_usd", 0.0) for r in recs)
        gpu = sum(r.get("gpu_s", 0.0) for r in recs)
        print(f"== {qid or '(no question)'}: {len(recs)} spans, {tok_in} in / {tok_out} out tokens, ${cost:.4f}, "
              f"{gpu:.1f} GPU s")  # fmt: skip
        _show_tree(children, None, 1)
    if not by_q:
        print("no spans" + (f" for qid {args.qid}" if args.qid else ""))
    return 0


# --- serve -----------------------------------------------------------------------------------------------------
def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from omnirag.server import LOCAL_HOST_HEADERS, create_app, is_loopback

    rag = OmniRAG(_load(args), args.index)
    local = is_loopback(args.host)
    # Host headers: the loopback names and the bound address (an IPv6 literal in brackets). Serving to the network,
    # the names clients use are unknown, so the check is off there (and so is ingestion).
    bound = f"[{args.host}]" if ":" in args.host else args.host
    hosts = sorted({*LOCAL_HOST_HEADERS, bound}) if local else None
    if args.allow_ingest and not local:
        print("note: --allow-ingest is ignored when serving on a non-loopback address")
    # create_app checks the keys first (answering and verification; ingestion too with --allow-ingest)
    if args.allow_remote_memory and not local:
        print("warning: --allow-remote-memory: anyone who can reach the server can add and delete memory items")
    app = create_app(rag, allow_ingest=bool(args.allow_ingest) and local, allowed_hosts=hosts,
                     allow_memory_writes=local or bool(args.allow_remote_memory))  # fmt: skip
    try:
        print(f"index: {rag.index_dir} ({len(rag.store.list_sources())} sources, {len(rag.index.rows)} chunks)")
    except (FileNotFoundError, ValueError, IndexMismatchError) as e:
        print(f"index: {rag.index_dir} is not usable yet ({e}); ingest a directory first")
    if not local:
        print(f"warning: serving on {args.host}: anyone who can reach it can ask questions and read the evidence; "
              "/api/ingest is disabled")  # fmt: skip
    print(f"trace: {rag.trace_path}\nOmniRAG UI: http://{args.host}:{args.port}/")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


# --- entry point -----------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="config YAML (default: configs/default.yaml)")
    common.add_argument("--profile", action="append", default=[], metavar="NAME",
                        help="overlay configs/NAME.yaml on the config, repeatable, applied in order "
                             "(e.g. --profile api_mode --profile ablation_no_agentic; single-shot, "
                             "ablation_no_agentic, ignores thorough mode)")  # fmt: skip
    common.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="dotted config override, repeatable, e.g. --set limits.main_turns=6")  # fmt: skip
    parser = argparse.ArgumentParser(prog="omnirag", description="OmniRAG: agentic RAG over a team's files")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", parents=[common], help="ingest a directory and build the index")
    p.add_argument("root", help="directory of files to ingest")
    p.add_argument("--index", required=True, help="index directory (created if missing)")
    p.add_argument("--retry-degraded", action="store_true",
                   help="also re-process degraded sources that are not retried automatically: a generated parser "
                        "that failed its checks or raised, and sources out of automatic retries "
                        "(ingest.max_degraded_retries)")  # fmt: skip
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("watch", parents=[common],
                       help="keep the index up to date with a directory (poll, debounce, ingest what changed)")
    p.add_argument("root", help="directory to watch")
    p.add_argument("--index", required=True, help="index directory (created if missing)")
    p.add_argument("--interval", type=float, default=None, metavar="S",
                   help="poll interval in seconds (default versions.watch_interval_s); a file must keep its size and "
                        "mtime this long before it is ingested")  # fmt: skip
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("ask", parents=[common], help="answer one question")
    p.add_argument("question")
    p.add_argument("--index", required=True, help="index directory built by `omnirag ingest`")
    p.add_argument("--mode", choices=MODES, default="fast",
                   help="fast (default) or thorough (adds a self-check; ignored by the single-shot ablation profile)")
    p.add_argument("-v", "--verbose", action="store_true", help="print the agent's steps and the cited evidence")
    p.add_argument("--propose-memory", action="store_true",
                   help="after the answer, propose facts from the question worth remembering (components.memory); on "
                        "a terminal, ask y/n per item and store the confirmed ones")  # fmt: skip
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("memory", parents=[common], help="list, confirm or delete confirmed memory items")
    p.add_argument("action", choices=("list", "confirm", "delete"))
    p.add_argument("value", nargs="?", help="confirm: the proposal as JSON ({text, kind, quote}); delete: the item id")
    p.add_argument("--index", required=True, help="index directory built by `omnirag ingest`")
    p.add_argument("--resolution", choices=mem.RESOLUTIONS, default=None,
                   help="how to resolve a conflict reported by an earlier confirm")  # fmt: skip
    p.set_defaults(func=cmd_memory)

    p = sub.add_parser("trace", help="print a trace file as a span tree")
    p.add_argument("path", help="trace.jsonl")
    p.add_argument("--qid", help="only this question")
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser("serve", parents=[common], help="serve the web UI and the REST API")
    p.add_argument("--index", required=True, help="index directory built by `omnirag ingest` (or via the UI)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1: this machine only)")
    p.add_argument("--allow-ingest", action="store_true",
                   help="enable POST /api/ingest (ingest a server directory; loopback addresses only)")  # fmt: skip
    p.add_argument("--allow-remote-memory", action="store_true",
                   help="allow adding and deleting memory items (POST/DELETE /api/memory) when serving on a "
                        "non-loopback address (off by default there; always on for loopback)")  # fmt: skip
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, FileNotFoundError, FileExistsError, NotADirectoryError, IndexMismatchError, LLMError,
            BudgetExceeded, mem.MemoryRequestError) as e:  # fmt: skip
        print(f"omnirag: error: {e}", file=sys.stderr)
        return 1
    except mem.MemoryNotFound as e:  # an unknown memory item id
        print(f"omnirag: error: unknown memory item: {e.args[0] if e.args else ''}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
