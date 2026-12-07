"""Run systems over question sets and save every output; scoring is `eval/score.py`.

    python -m eval.run --set core_easy --system omnirag --profile default --repeats 3 --concurrency 1 --label L

Writes `runs/<label>/<system>/<rep>/<qid>.json` (beside the system's `trace.jsonl`) and `runs/<label>/manifest.json`.
A rerun with the same label skips the questions that already have a result without error (a context overflow is
final; every other error, a failed corpus preparation included, is retried). A label resumes only with the same
config fingerprint, profiles and code (content hashes of omnirag/, eval/ code and questions, configs/, and the dirty
flag of those trees; the commit is recorded, not compared), else `--force-mixed`. Before any work the API key of every
role the chosen systems call is checked. A label prepares each corpus once per system and repetition; only its first
preparation of a corpus may change what was prepared before (OmniRAG re-processes degraded sources then), later ones
keep it, so the repetitions of a label answer over the same index (manifest `prepared`). The run stops cleanly,
keeping finished results, when its spend reaches `budget.run_usd_cap` (status `stopped`); a run in which any result
is a transient error ends `complete_with_errors` and the command exits non-zero. Deterministic errors
(`context_overflow`: the system cannot take the input) are counted apart (`deterministic_error_results`) and leave
the run `complete`.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from eval.sets import ROOT, Question, corpus_dir, load_set, questions_dir, resolve_set_names
from eval.systems import SYSTEM_NAMES, System, SystemOutput
from omnirag.config import Config, ConfigError, load_config
from omnirag.llm import BudgetExceeded, is_endpoint_down, latched_endpoints

# questions in flight at once (the default stays 1). Model calls in flight are capped separately, per model host, by
# the LLM client at the smallest `endpoints.<name>.max_concurrency` of that host (local_answer: 8 = vLLM
# --max-num-seqs); a throughput run above 8 raises both: --override endpoints.local_answer.max_concurrency=N and
# MAX_NUM_SEQS=N bash ops/gpu.sh serve qwen36_vllm (see ops/throughput.sh)
MAX_CONCURRENCY = 32
VERIFY_REPLAY = "omnirag_verify"  # eval/replay_verify.py: OmniRAG's verifier over another run's answers
# framework baselines: (top-level package, pyproject extra that installs it)
FRAMEWORK_EXTRAS = {"llamaindex_vector": ("llama_index.core", "llamaindex"),
                    "llamaindex_sql": ("llama_index.core", "llamaindex"), "lightrag": ("lightrag", "lightrag")}  # fmt: skip


def installed(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except ModuleNotFoundError:  # the parent of a dotted name is missing
        return False
SystemFactory = Callable[[str, Config, Path, Path], System]  # (name, config, run dir, index root) -> System


def default_factory(name: str, config: Config, run_dir: Path, index_root: Path) -> System:
    if name == "omnirag":
        from eval.systems.omnirag_sys import OmniRAGSystem

        return OmniRAGSystem(config, run_dir, index_root)
    if name == "fullread":
        from eval.systems.fullread import FullReadSystem

        return FullReadSystem(config, run_dir)
    if name == "bm25rag":
        from eval.systems.bm25rag import BM25RAGSystem

        return BM25RAGSystem(config, run_dir)
    if name in ("ragflow", "ragflow_agentic"):
        from eval.systems.ragflow import RagflowSystem

        return RagflowSystem(config, run_dir, index_root, mode="agentic" if name == "ragflow_agentic" else "naive")
    if name in ("llamaindex_vector", "llamaindex_sql"):
        from eval.systems.llamaindex_rag import LlamaIndexSystem

        return LlamaIndexSystem(config, run_dir, index_root, mode="sql" if name == "llamaindex_sql" else "vector")
    if name == "lightrag":
        from eval.systems.lightrag_rag import LightRAGSystem

        return LightRAGSystem(config, run_dir, index_root)
    raise ValueError(f"unknown system {name!r} (one of {', '.join(SYSTEM_NAMES)})")


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def git_commit(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10, check=False
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)  # a killed run never leaves a half-written result that resume would trust


def read_result(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# the same input fails the same way: never retried (a replay's source answer that is missing or an error, too)
DETERMINISTIC_ERRORS = ("context_overflow", "source_missing", "source_error")


def is_deterministic_error(error: Any) -> bool:
    """An error the same input always reproduces (a context overflow): a property of the system, not of the run."""
    return bool(error) and str(error).startswith(DETERMINISTIC_ERRORS)


def is_finished(path: Path) -> bool:
    """A result that resume keeps: no error, or a deterministic one (retrying a context overflow cannot change it);
    other errors, a failed corpus preparation included (a stack or endpoint that was down), are retried."""
    data = read_result(path)
    if data is None:
        return False
    error = data.get("error")
    return not error or is_deterministic_error(error)


def result_record(q: Question, system: str, rep: int, label: str, out: SystemOutput) -> dict[str, Any]:
    """The result file: the system's details and the SystemOutput fields at the top level (for OmniRAG that makes it a
    QAResult dict as the web UI's replay reads it), then the identity keys, which always win."""
    d = out.to_dict()
    details = d.pop("details")
    identity = {"qid": q.id, "set": q.set, "corpus": q.corpus, "question": q.question, "system": system, "rep": rep,
                "label": label}  # fmt: skip
    return {**details, **d, **identity}


def index_drift(systems_info: dict[str, Any], name: str) -> dict[str, dict[str, Any]]:
    """Corpora whose prepared sources (`systems_info["<name>/<rep>"]["sources"]`: count and id hash) differ between the
    repetitions of system `name`: {corpus: {rep: sources}}; empty when every repetition saw the same index."""
    by_corpus: dict[str, dict[str, Any]] = {}
    for key, info in systems_info.items():
        system, _, rep = key.rpartition("/")
        if system != name or not isinstance(info, dict):
            continue
        for corpus, sources in (info.get("sources") or {}).items():
            by_corpus.setdefault(corpus, {})[rep] = sources
    return {c: reps for c, reps in sorted(by_corpus.items())
            if len({json.dumps(v, sort_keys=True) for v in reps.values()}) > 1}  # fmt: skip


ENDPOINT_DOWN_DURING_ANSWER = "endpoint_down_during_answer"  # transient: the question is retried on resume


def system_endpoints(name: str, config: Config) -> list[tuple[str, str]]:
    """(endpoint name, base URL) of every role the system calls through our LLM client (the latch keys)."""
    out = []
    for role in system_roles(name, config):
        try:
            ep_name, ep = config.endpoint_for(role)
        except KeyError:
            continue
        out.append((ep_name, ep.base_url))
    return list(dict.fromkeys(out))


def endpoint_down_reason(error: str) -> str:
    return (f"a model endpoint is down ({error[:300]}); the run stopped: resume with the same label once it is back "
            "(error results are retried)")  # fmt: skip


class RunMismatch(Exception):
    """A resumed label was started with a different config fingerprint, commit or profile list."""


def split_profiles(values: Sequence[str]) -> list[str]:
    """Profile names from repeated and comma-separated `--profile` values; `default` means no overlay."""
    names = [n.strip() for v in values for n in v.split(",") if n.strip() and n.strip() != "default"]
    return list(dict.fromkeys(names))


CODE_TREES = ("omnirag", "eval", "configs")  # what a resumed label must share (with the config and profiles)


def git_dirty(root: Path, paths: Sequence[str] = ()) -> bool:
    """Tracked files with uncommitted changes (under `paths` when given)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", *paths], cwd=root,
                             capture_output=True, text=True, timeout=30, check=False)  # fmt: skip
        return bool(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def _tree_files(root: Path, tree: str) -> list[str]:
    """Files of one code tree, relative to `root`: git's tracked files, else every file (no repository). In eval/,
    the code and the question sets (eval/data/), not the answer keys or generated outputs."""
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--", tree], cwd=root, capture_output=True, timeout=30,
                             check=False)  # fmt: skip
        files = [f for f in out.stdout.decode().split("\0") if f] if out.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        files = []
    if not files:
        files = [p.relative_to(root).as_posix() for p in sorted((root / tree).rglob("*")) if p.is_file()]
    files = [f for f in files if "__pycache__" not in f]
    if tree == "eval":
        files = [f for f in files if f.endswith((".py", ".yaml")) or f.startswith("eval/data/")]
    return sorted(files)


def code_trees(root: Path = ROOT) -> dict[str, str]:
    """Content hash (12 hex) of each code tree in the working tree (uncommitted edits included)."""
    out = {}
    for tree in CODE_TREES:
        h = hashlib.sha256()
        for rel in _tree_files(root, tree):
            try:
                digest = hashlib.sha256((root / rel).read_bytes()).hexdigest()
            except OSError:
                digest = "missing"
            h.update(f"{rel}\0{digest}\n".encode())
        out[tree] = h.hexdigest()[:12]
    return out


def file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def input_digests(sets: str, questions: list[Question], root: Path) -> dict[str, dict[str, str | None]]:
    """sha256 of the question files and of the corpus MANIFEST.json files this invocation uses."""
    corpora = dict.fromkeys(q.corpus for q in questions)
    return {
        "question_files": {n: file_sha256(questions_dir(root) / f"{n}.jsonl") for n in resolve_set_names(sets)},
        "corpus_manifests": {c: file_sha256(corpus_dir(c, root).parent / "MANIFEST.json") for c in corpora},
    }


def system_roles(name: str, config: Config) -> list[str]:
    """The model roles a system calls through our LLM client (RAGFlow calls the model itself)."""
    if name == "omnirag":
        return config.roles_in_use(answering=True, ingestion=True)
    if name == VERIFY_REPLAY:  # verification over an existing index: answering roles, no ingestion
        return config.roles_in_use(answering=True, ingestion=False)
    framework = ["answer", "embed"]  # LlamaIndex and LightRAG call both through our client
    return {"fullread": ["fullread"], "bm25rag": ["answer"], "llamaindex_vector": framework,
            "llamaindex_sql": framework, "lightrag": framework}.get(name, [])  # fmt: skip


def llm_slots(config: Config, roles: Sequence[str]) -> dict[str, int]:
    """Model calls the LLM client lets in flight per host for these roles: the smallest `max_concurrency` of the
    endpoints on that host (as `omnirag.llm.LLMClient` builds its per-host semaphores)."""
    limits: dict[str, int] = {}
    for ep in config.endpoints.values():
        host = urlparse(ep.base_url).netloc
        limits[host] = min(limits.get(host, ep.max_concurrency), ep.max_concurrency)
    out: dict[str, int] = {}
    for role in dict.fromkeys(roles):
        try:
            host = urlparse(config.endpoint_for(role)[1].base_url).netloc
        except KeyError:
            continue
        out[host] = limits[host]
    return out


def preflight(systems: Sequence[str], config: Config) -> None:
    """Every key the run needs, before any work (OmniRAG's preflight, per system): one ConfigError naming each gap."""
    problems = []
    for name in systems:
        try:
            config.preflight(system_roles(name, config), f"system {name}")
        except ConfigError as exc:
            problems.append(str(exc))
        package, extra = FRAMEWORK_EXTRAS.get(name, (None, None))
        if package is not None and not installed(package):
            problems.append(f"system {name} cannot run: its framework is not installed (uv sync --extra {extra}, or "
                            f"uv run --extra {extra} python -m eval.run ...)")  # fmt: skip
        if name.startswith("ragflow") and not os.environ.get(config.baselines.ragflow.api_key_env):
            problems.append(f"system {name} cannot run: environment variable {config.baselines.ragflow.api_key_env} "
                            "(RAGFlow API key) is not set")  # fmt: skip
    if problems:
        raise ConfigError("; ".join(problems))


def served_models(config: Config, roles: Sequence[str], timeout_s: float = 5.0) -> dict[str, Any]:
    """Best effort: the model ids each endpoint serves (`GET <base_url>/models`), by endpoint name; an error string
    when it cannot be read. Never raises."""
    import httpx

    out: dict[str, Any] = {}
    for role in dict.fromkeys(roles):
        try:
            name, ep = config.endpoint_for(role)
        except KeyError:
            continue
        if name in out:
            continue
        try:
            r = httpx.get(ep.base_url.rstrip("/") + "/models", timeout=timeout_s,
                          headers={"Authorization": f"Bearer {config.api_key(name)}"})  # fmt: skip
            r.raise_for_status()
            out[name] = sorted(str(m.get("id")) for m in r.json().get("data", []) if isinstance(m, dict))
        except Exception as exc:  # noqa: BLE001 - recorded, never fatal
            out[name] = f"unavailable: {type(exc).__name__}"
    return out


def run_eval(
    *,
    label: str,
    sets: str,
    systems: Sequence[str],
    config: Config,
    profiles: Sequence[str] = (),
    custom_config: bool = False,
    repeats: int = 1,
    concurrency: int = 1,
    runs_dir: Path | None = None,
    index_root: Path | None = None,
    root: Path = ROOT,
    limit: int | None = None,
    corpora: Sequence[str] | None = None,
    qids: Sequence[str] | None = None,
    hardware: str | None = None,
    force_mixed: bool = False,
    factory: SystemFactory = default_factory,
    log: Callable[[str], None] = print,
    check_keys: bool = True,
    model_probe: Callable[[Config, Sequence[str]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run `systems` over `sets` for `repeats` repetitions; returns the manifest.

    `check_keys`: the keys of every role the systems call are checked before any work (`preflight`). `model_probe`
    (the CLI passes `served_models`): records the model ids the endpoints serve; None records nothing."""
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError(f"concurrency must be between 1 and {MAX_CONCURRENCY}, got {concurrency}")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if check_keys:
        preflight(systems, config)
    questions = load_set(sets, root)
    if corpora:  # only these corpora of the sets (a model run on part of a benchmark, e.g. the sizes it can hold)
        unknown = set(corpora) - {q.corpus for q in questions}
        if unknown:
            raise ValueError(f"--corpora names corpora not in {sets}: {sorted(unknown)}")
        questions = [q for q in questions if q.corpus in set(corpora)]
    if qids is not None:  # only these questions of the sets (a replay: the questions its source answered)
        questions = [q for q in questions if q.id in set(qids)]
    if limit is not None:
        questions = questions[:limit]
    runs = Path(runs_dir if runs_dir is not None else root / config.paths.runs_dir)
    index_root = Path(index_root if index_root is not None else root / config.paths.index_dir)
    run_root = runs / label
    manifest_path = run_root / "manifest.json"
    prior = read_result(manifest_path) or {}
    cap = config.budget.run_usd_cap
    profile_list = list(profiles)
    profile_name = "custom" if custom_config else (",".join(profile_list) or "default")
    commit = git_commit(ROOT)
    fingerprint = config.fingerprint()
    trees, dirty = code_trees(ROOT), git_dirty(ROOT, CODE_TREES)
    mixed = bool(prior.get("mixed"))
    if prior:
        old_trees = prior.get("code_trees") or {}
        diffs = [
            f"{what}: {old} -> {new}"
            for what, old, new in (
                ("config_fingerprint", prior.get("config_fingerprint"), fingerprint),
                *((f"code_trees.{t}", old_trees.get(t), trees[t]) for t in CODE_TREES),
                ("dirty_tree", prior.get("dirty_tree"), dirty),
                ("profiles", prior.get("profiles"), profile_list),
                ("profile", prior.get("profile"), profile_name),
            )
            if old != new
        ]
        if diffs and not force_mixed:
            raise RunMismatch(
                f"label {label!r} has results from a different setup ({'; '.join(diffs)}); use a new label or "
                "--force-mixed"
            )
        mixed = mixed or bool(diffs)
    spent = float(prior.get("spent_usd", 0.0))  # the cap counts everything spent under this label
    started = now()
    roles = list(dict.fromkeys(r for name in systems for r in system_roles(name, config)))
    slots = llm_slots(config, roles)
    if slots and concurrency > min(slots.values()):
        log(f"note: {concurrency} questions in flight share {min(slots.values())} model-call slots on "
            f"{min(slots, key=slots.get)} (endpoints.<name>.max_concurrency); raise it with --override to match the "
            "server's --max-num-seqs")  # fmt: skip
    invocation = {
        "sets": sets, "corpora": sorted(corpora) if corpora else None, "qids": len(qids) if qids is not None else None, "systems": list(systems), "profiles": profile_list, "profile": profile_name, "repeats": repeats,
        "concurrency": concurrency, "config_fingerprint": fingerprint, "commit": commit, "code_trees": trees,
        "dirty_tree": dirty, "started_at": started, "ended_at": None, "status": "running", "stop_reason": None,
        "llm_slots": slots,
        **input_digests(sets, questions, root),
        "served_models": model_probe(config, roles) if model_probe is not None else None,
    }  # fmt: skip
    question_ids = list(dict.fromkeys([*prior.get("question_ids", []), *(q.id for q in questions)]))
    manifest: dict[str, Any] = {
        "label": label,
        "commit": commit,
        "code_trees": trees,
        "dirty_tree": dirty,
        "config_fingerprint": fingerprint,
        "components": dict(config.components),
        "profiles": profile_list,
        "profile": profile_name,
        "mixed": mixed,
        "mode": config.mode,
        "models": {role: config.endpoint_for(role)[1].model for role in sorted(config.roles[config.mode])},
        "hardware": hardware or os.environ.get("OMNIRAG_HARDWARE") or "unspecified",
        "budget_cap_usd": cap,
        "started_at": prior.get("started_at", started),
        "ended_at": None,
        "status": "running",
        "stop_reason": None,
        "spent_usd": spent,
        "questions": len(question_ids),
        "question_ids": question_ids,
        "systems_info": dict(prior.get("systems_info", {})),
        # system -> corpus -> the label's first successful preparation (later ones keep the prepared data unchanged)
        "prepared": {k: dict(v) for k, v in prior.get("prepared", {}).items()},
        # detected, not prevented: the prepared sources (count, id hash) of one system differ between repetitions
        "index_drift": bool(prior.get("index_drift", False)),
        "index_drift_reps": dict(prior.get("index_drift_reps", {})),
        "invocations": [*prior.get("invocations", []), invocation],
    }  # fmt: skip

    def save() -> None:
        manifest.update(status=invocation["status"], stop_reason=invocation["stop_reason"],
                        ended_at=invocation["ended_at"])  # fmt: skip
        write_json(manifest_path, manifest)

    save()
    lock = threading.Lock()
    stop: dict[str, str | None] = {"reason": None}
    counts = {"done": 0, "skipped": 0, "errors": 0}
    seen_spend: dict[tuple[str, int], float] = {}  # (system name, rep) -> cost already added to the manifest

    def charge(system: System, name: str, rep: int, out: SystemOutput | None) -> None:
        """Add what `system` spent since the last call (its tracer: ingestion, errored and partial questions
        included); without a tracer, the cost in the output's usage."""
        with lock:
            total = system.spent_usd()
            if total is None:
                manifest["spent_usd"] += float(out.usage.get("cost_usd", 0.0)) if out else 0.0
            else:
                manifest["spent_usd"] += total - seen_spend.get((name, rep), 0.0)
                seen_spend[(name, rep)] = total

    def spent_now() -> float:
        with lock:
            return float(manifest["spent_usd"])

    def run_one(system: System, name: str, rep: int, rep_dir: Path, q: Question) -> None:
        if stop["reason"]:
            return
        if spent_now() >= cap:
            stop_with(f"budget cap reached: spent ${spent_now():.4f} of ${cap:.2f} (budget.run_usd_cap)")
            return
        try:
            out = system.answer(q)
        except BudgetExceeded as exc:
            charge(system, name, rep, None)
            stop_with(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - a failing question is recorded, the run goes on
            out = SystemOutput(answer="", error=f"{type(exc).__name__}: {exc}")
        down = latched_endpoints(system_endpoints(name, config))
        if down and not is_endpoint_down(out.error):
            # an endpoint latched while this question ran: the system may have absorbed the failures (e.g. claims
            # left unchecked by a dead verifier), so the answer is not kept; the question is retried on resume
            stop_with(f"endpoint {', '.join(down)} down after {q.id}")
            out = SystemOutput(answer="", error=ENDPOINT_DOWN_DURING_ANSWER, usage=out.usage, latency_s=out.latency_s,
                               trace_path=out.trace_path, details={"down_endpoints": down})  # fmt: skip
        write_json(rep_dir / f"{q.id}.json", result_record(q, name, rep, label, out))
        charge(system, name, rep, out)
        with lock:
            counts["errors" if out.error else "done"] += 1
            save()
        log(f"[{name}/{rep}] {q.id} {'ERROR ' + out.error if out.error else f'{out.latency_s:.1f}s'}")
        if is_endpoint_down(out.error):  # every later question would fail fast too: stop, resume once it is back
            stop_with(endpoint_down_reason(out.error))

    def stop_with(reason: str) -> None:
        with lock:
            stop["reason"] = stop["reason"] or reason

    try:
        for name in systems:
            for rep in range(1, repeats + 1):
                if stop["reason"]:
                    break
                rep_dir = run_root / name / str(rep)
                todo = [q for q in questions if not is_finished(rep_dir / f"{q.id}.json")]
                counts["skipped"] += len(questions) - len(todo)
                if not todo:
                    continue
                rep_dir.mkdir(parents=True, exist_ok=True)
                system = factory(name, config, rep_dir, index_root)
                runnable: list[Question] = []
                for corpus in dict.fromkeys(q.corpus for q in todo):
                    first = corpus not in manifest["prepared"].get(name, {})
                    try:
                        system.prepare_run(corpus_dir(corpus, root), first=first)
                        runnable += [q for q in todo if q.corpus == corpus]
                        if first:
                            manifest["prepared"].setdefault(name, {})[corpus] = {"rep": rep, "at": now()}
                    except BudgetExceeded as exc:
                        stop_with(str(exc))
                        break
                    except Exception as exc:  # noqa: BLE001 - this corpus fails, the others still run
                        reason = f"prepare_failed: {type(exc).__name__}: {exc}"
                        for q in (q for q in todo if q.corpus == corpus):
                            out = SystemOutput(answer="", error=reason)
                            write_json(rep_dir / f"{q.id}.json", result_record(q, name, rep, label, out))
                            counts["errors"] += 1
                        log(f"[{name}/{rep}] corpus {corpus}: {reason}")
                        if is_endpoint_down(reason):
                            stop_with(endpoint_down_reason(reason))
                            break
                    finally:
                        charge(system, name, rep, None)
                if stop["reason"]:
                    break
                runnable = [q for q in todo if q in runnable]  # question order
                if runnable and "answering_started_epoch" not in invocation:
                    # the first question starts now: startup, model probe and corpus preparation are over
                    # (ops/throughput.sh opens its measurement window here)
                    invocation["answering_started_epoch"] = round(time.time(), 3)
                    invocation["answering_started_at"] = now()
                    with lock:
                        save()
                if concurrency == 1:
                    for q in runnable:
                        run_one(system, name, rep, rep_dir, q)
                else:
                    with ThreadPoolExecutor(concurrency) as pool:
                        list(pool.map(functools.partial(run_one, system, name, rep, rep_dir), runnable))
                extra = system.manifest_info()
                if extra:
                    manifest["systems_info"][f"{name}/{rep}"] = extra
                    drift = index_drift(manifest["systems_info"], name)
                    if drift and drift != manifest["index_drift_reps"].get(name):
                        log(f"WARNING: [{name}] the prepared sources differ between repetitions of label {label!r}: "
                            + "; ".join(f"{c}: reps {', '.join(sorted(r))}" for c, r in drift.items()))  # fmt: skip
                    if drift:
                        manifest["index_drift"] = True
                        manifest["index_drift_reps"][name] = drift
        found = [(read_result(run_root / name / str(rep) / f"{q.id}.json") or {}).get("error")
                 for name in systems for rep in range(1, repeats + 1) for q in questions]  # fmt: skip
        errors = [e for e in found if e and not is_deterministic_error(e)]  # transient: a rerun may fix them
        invocation["error_results"] = len(errors)
        invocation["deterministic_error_results"] = sum(1 for e in found if is_deterministic_error(e))
        invocation["status"] = "stopped" if stop["reason"] else "complete_with_errors" if errors else "complete"
        invocation["stop_reason"] = stop["reason"]
    except BaseException as exc:  # leave an honest manifest behind, then fail loudly
        invocation["status"] = "failed"
        invocation["stop_reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        invocation["ended_at"] = now()
        invocation.update(counts)
        save()
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m eval.run", description=__doc__.split("\n\n")[0])
    p.add_argument("--set", required=True, dest="sets",
                   help="question set: a name, a comma list, or `core` (= core_easy,core_hard,core_public)")  # fmt: skip
    p.add_argument("--system", default="omnirag", help=f"comma list of: {', '.join(SYSTEM_NAMES)}")
    p.add_argument("--profile", action="append", default=[],
                   help="overlay configs/<name>.yaml on the default config; repeatable or a comma list")  # fmt: skip
    p.add_argument("--config", help="base config YAML path instead of configs/default.yaml (profile `custom`)")
    p.add_argument("--force-mixed", action="store_true",
                   help="resume a label whose config fingerprint, commit or profiles differ (recorded as mixed)")  # fmt: skip
    p.add_argument("--override", action="append", default=[], dest="overrides", metavar="KEY=VALUE",
                   help="dotted config override, repeatable")  # fmt: skip
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=1,
                   help=f"questions in flight, 1 to {MAX_CONCURRENCY} (default 1). Model calls per host stay capped at "
                        "endpoints.<name>.max_concurrency (local_answer: 8); raise it with --override "
                        "endpoints.local_answer.max_concurrency=N together with the server's --max-num-seqs")  # fmt: skip
    p.add_argument("--label", required=True, help="run label: output goes to runs/<label>/")
    p.add_argument("--runs-dir", help="default: paths.runs_dir of the config")
    p.add_argument("--limit", type=int, help="only the first N questions (smoke tests)")
    p.add_argument("--corpora", help="comma list: only the questions on these corpora (e.g. the sizes a model holds)")
    p.add_argument("--hardware", help="hardware note for the manifest (default: $OMNIRAG_HARDWARE, else unspecified)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profiles = split_profiles(args.profile)
    try:
        config = load_config(args.config, args.overrides, profiles=profiles)
    except ConfigError as exc:
        print(f"eval.run: {exc}", file=sys.stderr)
        return 2
    systems = [s.strip() for s in args.system.split(",") if s.strip()]
    for s in systems:
        if s not in SYSTEM_NAMES:
            print(f"eval.run: unknown system {s!r} (one of {', '.join(SYSTEM_NAMES)})", file=sys.stderr)
            return 2
    try:
        manifest = run_eval(
            label=args.label, sets=args.sets, systems=systems, config=config, profiles=profiles,
            custom_config=bool(args.config), force_mixed=args.force_mixed, repeats=args.repeats,
            concurrency=args.concurrency, runs_dir=Path(args.runs_dir) if args.runs_dir else None,
            limit=args.limit, hardware=args.hardware, model_probe=served_models,
            corpora=[c for c in (args.corpora or "").split(",") if c.strip()] or None,
        )  # fmt: skip
    except (RunMismatch, ConfigError) as exc:
        print(f"eval.run: {exc}", file=sys.stderr)
        return 2
    last = manifest["invocations"][-1]
    errors, final = last.get("error_results", 0), last.get("deterministic_error_results", 0)
    print(f"{manifest['status']}: spent ${manifest['spent_usd']:.4f}" + (f" ({manifest['stop_reason']})"
          if manifest["stop_reason"] else "") + (f"; {errors} error results (retried on a rerun)" if errors else "")
          + (f"; {final} deterministic error results (e.g. context_overflow; final)" if final else ""))  # fmt: skip
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
