"""Dev-set self-optimization from ranking feedback (proposal 5.5).

    python -m eval.optimize --set dev --rounds 3 --budget-usd 5 --out experiments/opt_<label>/ [--no-judge]
        [--profile P] [--config PATH] [--override KEY=VALUE] [--allow-reingest] [--concurrency 1] [--limit N]

Only the development sets may be optimised on: `--set` must name `dev`, `dev_public` and/or `dev_formats` (a hard
check; `core*` and `allformat` stay held out). The run label is the `--out` directory name without its `opt_` prefix
(or `--label`).

Each round:
1. the current configuration (the base config + profiles + overrides + the patches accepted so far) is run on the set
   by the existing runner (`eval.run.run_eval`, label `opt_<label>_<config fingerprint>_<set digest>`, so a rerun of
   the command resumes every run where it stopped) and scored by the existing scorer (`eval.score.score_label`;
   `--no-judge` allowed). A configuration already evaluated by this optimisation (`state.json`) is not run again
   while the code is the same (`state.json` keeps the code tree hashes and dirty flag of each evaluation; other code
   stops the optimisation like a `RunMismatch`: start a new `--out`);
2. the metrics are aggregated: accuracy (`eval.report.per_question_means`), mean latency, false support (removed +
   failed_kept claims / all draft claims, from each result's `verification_summary`), abstention precision / recall /
   F1 (`eval.report.abstention_pr`; F1 = 2PR/(P+R), with P = 1 when nothing abstained) and the ranking feedback of the
   answers (`QAResult.retrieval_feedback`, omnirag/feedback.py: hit@k, MRR, nDCG@k, missed verified evidence and the
   rank it had);
3. the `optimizer` role (a config role; the local answer model by default) gets these metrics, short summaries of the
   failed questions (question, final answer, claim statuses, abstention reason, the correct/incorrect bit; never a
   gold answer) and the patches tried so far, and proposes ONE patch as JSON `{"patch": {key: value}, "rationale":
   "..."}` restricted to the keys and ranges of `eval/optimize_space.yaml` (re-ingest keys only with
   `--allow-reingest`). An invalid patch (key outside the space, wrong type, out of range, no change, already tried,
   a config that does not load) is sent back once with the problems; a second invalid reply ends the optimisation;
4. the patched configuration is evaluated the same way and **accepted only if** accuracy does not drop, false support
   does not rise, abstention F1 does not drop by more than one question (the lowest F1 one more abstention error would
   give), the same number of questions was scored (a judge failure must not shrink the denominator), and accuracy
   strictly improves (ties: lower mean latency). Otherwise it is reverted.

Outputs in `--out`: `history.jsonl` (per round: patch, rationale, metrics before/after, decision and reasons, spend so
far), `state.json` (the set, the cumulative spend and the metrics of every evaluated configuration: what a rerun
resumes from), `overlay.yaml` (the working accepted overlay, rewritten every round), `REPORT.md` (table of rounds) and
`trace.jsonl` (the optimizer's model calls). Only when the optimisation is finished (all rounds done, or no valid
patch) is the overlay copied to `configs/optimized_<label>.yaml` (use it with `--profile optimized_<label>`): configs/
is one of the code trees a resumable runner label must share, so nothing is written there while the optimisation can
still be resumed. Rerunning the same command continues from `history.jsonl` up to `--rounds` rounds in total; a rerun
with another `--set` / `--limit` is refused.

Budget: `--budget-usd` covers the runs, the judge and the optimizer's calls of every invocation with this `--out` (the
spend is kept in `state.json`). It is checked before each run, each scoring and each proposal; every run's
`budget.run_usd_cap` is the constant min(`budget.run_usd_cap`, `--budget-usd`) (a constant, so the config fingerprint
and therefore the run label stay the same on resume; the runner applies it to the label's cumulative spend). The total
can therefore exceed `--budget-usd` by at most what one step started below it spends: one run (at most that cap), or
one scoring (at most `judge.usd_cap`), or one proposal (at most two optimizer calls). A run that does not end
`complete` (budget, endpoint down, error results), a runner label from another setup (`RunMismatch`, e.g. after the
code or configs/ changed) or a failed scoring (judge budget, missing key) stops the optimisation with the reason;
rerun the command to resume it.

Verification is never tunable: the space loader refuses verification keys (`verify.*`, `components.verification`,
`limits.verifier_*`), and an accepted patch never touches them. Note: the numeric verifier searches with the same
`search` tool as the answer agent, so retrieval keys of the space (e.g. `retrieval.top_k`, `retrieval.rrf_k`,
`agent.search_max_k`) also change what the verifier's searches return; REPORT.md says so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from eval.report import abstention_pr, per_question_means
from eval.run import CODE_TREES, RunMismatch, code_trees, git_dirty
from eval.sets import ROOT, resolve_set_names
from omnirag.config import CONFIGS_DIR, Config, ConfigError, load_config
from omnirag.llm import BudgetExceeded, LLMClient, LLMError, thinking_kwargs
from omnirag.llm.client import clean_text, parse_arguments
from omnirag.trace import Tracer

ALLOWED_SETS = ("dev", "dev_public", "dev_formats")
RETRIEVAL_NOTE = (
    "Note: retrieval keys in the search space (`retrieval.*`, `agent.search_max_k`) also affect the numeric "
    "verifier's searches (it uses the same `search` tool); its own settings are never tuned."
)
SPACE_PATH = ROOT / "eval" / "optimize_space.yaml"
ROLE = "optimizer"
FORBIDDEN_PREFIXES = ("verify.", "components.verification", "limits.verifier_", "roles.", "endpoints.", "budget.",
                      "judge.", "paths.", "mode", "trace.", "optimizer.", "feedback.", "components.feedback_log")  # fmt: skip
TYPES = ("int", "float", "bool", "choice")
EPS = 1e-9
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
PATCH_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "optimizer_patch",
        "strict": False,  # the patch is a free-form mapping; the whitelist check below is what binds it
        "schema": {
            "type": "object",
            "properties": {"patch": {"type": "object"}, "rationale": {"type": "string"}},
            "required": ["patch", "rationale"],
        },
    },
}
SYSTEM = """You tune the configuration of OmniRAG, a retrieval-augmented question-answering system, on its development \
set. Propose exactly ONE patch per reply: at most {max_keys} configuration keys from the search space, each within its \
range and different from its current value.

The patch is evaluated on the development set and kept only if accuracy does not drop, false support (draft claims \
that verification removed or could not verify, share of all draft claims) does not rise, abstention F1 does not drop \
by more than one question, and accuracy strictly improves (ties: lower mean latency). Verification settings are not \
tunable.

Retrieval metrics are self-supervised: an evidence id counts as relevant when a claim citing it passed verification. \
hit@k: a relevant id in a search call's top k; MRR: mean reciprocal rank of the first relevant id; nDCG@k with binary \
relevance; missed: relevant ids a search call did not return, with the rank the call's query gave them over the whole \
index (a rank just above retrieval.top_k suggests a larger top_k; a low BM25 or dense rank suggests reweighting).

Reply with JSON only: {{"patch": {{"<key>": <value>}}, "rationale": "<one sentence citing the metrics>"}}"""


class OptimizeError(Exception):
    """A refused optimisation: a held-out set, an invalid search space or label."""


# ---------------------------------------------------------------------------------------------- search space
@dataclass(frozen=True)
class Space:
    keys: dict[str, dict]
    max_keys: int


def check_sets(spec: str) -> list[str]:
    """The set names of `spec`; OptimizeError unless every one is a development set (evaluation sets stay held out)."""
    try:
        names = resolve_set_names(spec)
    except ValueError as exc:
        raise OptimizeError(str(exc)) from None
    bad = [n for n in names if n not in ALLOWED_SETS]
    if bad:
        raise OptimizeError(f"the optimizer runs on development sets only ({', '.join(ALLOWED_SETS)}); refused: "
                            f"{', '.join(bad)} (evaluation questions stay held out)")  # fmt: skip
    return names


def forbidden(key: str) -> bool:
    return key == "mode" or any(key == p.rstrip(".") or key.startswith(p) for p in FORBIDDEN_PREFIXES)


def load_space(path: str | Path = SPACE_PATH) -> Space:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("keys"), dict) or not data["keys"]:
        raise OptimizeError(f"{path}: expected a mapping with a non-empty `keys` mapping")
    keys: dict[str, dict] = {}
    for key, spec in data["keys"].items():
        if forbidden(key):
            raise OptimizeError(f"{path}: {key} may not be optimised (verification, roles, budget and the like are "
                                "fixed)")  # fmt: skip
        if not isinstance(spec, dict) or spec.get("type") not in TYPES or "." not in key:
            raise OptimizeError(f"{path}: {key}: needs a dotted key and a type of {', '.join(TYPES)}")
        if spec["type"] in ("int", "float") and not ("min" in spec and "max" in spec):
            raise OptimizeError(f"{path}: {key}: a numeric key needs min and max")
        if spec["type"] == "choice" and not spec.get("values"):
            raise OptimizeError(f"{path}: {key}: a choice key needs values")
        keys[key] = dict(spec)
    return Space(keys, int(data.get("max_keys_per_patch", 3)))


def config_value(config: Config, key: str) -> Any:
    section, name = key.split(".", 1)
    obj = getattr(config, section)
    return obj[name] if isinstance(obj, dict) else getattr(obj, name)


def as_overrides(overlay: dict[str, Any]) -> list[str]:
    return [f"{k}={json.dumps(v)}" for k, v in sorted(overlay.items())]


def nested(overlay: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in sorted(overlay.items()):
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return out


def _type_ok(spec: dict, value: Any) -> str | None:
    t = spec["type"]
    if t == "bool":
        return None if isinstance(value, bool) else "must be true or false"
    if t == "choice":
        return None if value in spec["values"] else f"must be one of {', '.join(map(str, spec['values']))}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        return f"must be a{'n integer' if t == 'int' else ' number'}"
    if t == "int" and not (isinstance(value, int) or float(value).is_integer()):
        return "must be an integer"
    if not spec["min"] <= value <= spec["max"]:
        return f"must be between {spec['min']} and {spec['max']}"
    return None


def validate_patch(
    reply: Any, space: Space, current: Config, overlay: dict[str, Any], load: Callable[[dict[str, Any]], Config], *,
    allow_reingest: bool, tried: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str, list[str]]:  # fmt: skip
    """(patch with normalised values, rationale, problems): the whitelist, type and range checks; a patch must change
    something, must not repeat a tried patch on the same overlay, and the patched config must load."""
    if not isinstance(reply, dict) or not isinstance(reply.get("patch"), dict):
        return None, "", ['the reply must be a JSON object {"patch": {...}, "rationale": "..."}']
    raw, rationale = reply["patch"], " ".join(str(reply.get("rationale") or "").split())[:500]
    problems: list[str] = []
    if not raw:
        problems.append("the patch is empty")
    if len(raw) > space.max_keys:
        problems.append(f"the patch sets {len(raw)} keys; at most {space.max_keys}")
    if not rationale:
        problems.append("the rationale is missing")
    patch: dict[str, Any] = {}
    for key, value in raw.items():
        spec = space.keys.get(key)
        if spec is None or forbidden(key):
            problems.append(f"{key} is not in the search space")
            continue
        if spec.get("reingest") and not allow_reingest:
            problems.append(f"{key} needs re-ingestion, which this run does not allow (--allow-reingest)")
            continue
        bad = _type_ok(spec, value)
        if bad:
            problems.append(f"{key} {bad} (got {value!r})")
            continue
        value = int(value) if spec["type"] == "int" else float(value) if spec["type"] == "float" else value
        if value == config_value(current, key):
            problems.append(f"{key} is already {value!r}")
            continue
        patch[key] = value
    if problems:
        return None, rationale, problems
    candidate = {**overlay, **patch}
    if any(t == candidate for t in tried):
        return None, rationale, ["this configuration was already evaluated; propose a different patch"]
    try:
        cfg = load(candidate)
    except ConfigError as exc:
        return None, rationale, [f"the patched configuration does not load: {exc}"]
    if int(cfg.retrieval["top_k"]) > cfg.agent.search_max_k:
        problems.append(f"retrieval.top_k {cfg.retrieval['top_k']} exceeds agent.search_max_k {cfg.agent.search_max_k}")
    if float(cfg.retrieval["w_bm25"]) <= 0 and float(cfg.retrieval["w_dense"]) <= 0:
        problems.append("retrieval.w_bm25 and retrieval.w_dense cannot both be 0")
    if int(cfg.retrieval["overlap_words"]) >= int(cfg.retrieval["chunk_words"]):
        problems.append("retrieval.overlap_words must be below retrieval.chunk_words")
    return (None if problems else patch), rationale, problems


# ---------------------------------------------------------------------------------------------- metrics
def _f1(tp: int, said: int, recalled: int, n_gold: int) -> float | None:
    if n_gold == 0:
        return None
    p = tp / said if said else 1.0  # nothing abstained: no false abstention
    r = recalled / n_gold
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def abstention(records: list[dict]) -> dict[str, Any]:
    """Abstention precision and recall as the report computes them, their F1, and `f1_floor`: the lowest F1 one more
    abstention error (a recalled unanswerable question missed, or one more abstention on an answerable one) gives."""
    pr = abstention_pr(records)
    said = sum(1 for x in records if x["abstained"])
    tp = sum(1 for x in records if x["abstained"] and x["gold_type"] == "abstain")
    gold = [x for x in records if x["gold_type"] == "abstain" and x.get("correct") is not None]
    recalled = sum(1 for x in gold if x["correct"])
    f1 = _f1(tp, said, recalled, len(gold))
    floors = [_f1(tp, said + 1, recalled, len(gold))]
    if recalled:
        floors.append(_f1(tp, said, recalled - 1, len(gold)))
        if tp:
            floors.append(_f1(tp - 1, said - 1, recalled - 1, len(gold)))
    floors = [f for f in floors if f is not None]
    return {"abstain_precision": pr["abstain_precision"], "abstain_recall": pr["abstain_recall"],
            "abstain_f1": None if f1 is None else round(f1, 4),
            "abstain_f1_floor": round(min(floors), 4) if f1 is not None and floors else None,
            "abstentions": said, "unanswerable": len(gold)}  # fmt: skip


def false_support(records: list[dict]) -> dict[str, Any]:
    removed = failed = draft = 0
    for x in records:
        s = x.get("verification_summary")
        if not isinstance(s, dict) or "draft" not in s:
            continue
        st = s.get("statuses") or {}
        removed += int(st.get("removed", 0))
        failed += int(st.get("failed_kept", 0))
        draft += int((s.get("draft") or {}).get("claims", 0))
    return {"false_support": round((removed + failed) / draft, 4) if draft else None, "removed": removed,
            "failed_kept": failed, "draft_claims": draft}  # fmt: skip


def _mean(vals: list) -> float | None:
    v = [float(x) for x in vals if x is not None]
    return round(statistics.fmean(v), 4) if v else None


def feedback_metrics(results: list[dict], failed: set[str] | None = None) -> dict[str, Any]:
    """The answers' ranking feedback (`retrieval_feedback`) over the set: means of the per-question hit@k, MRR and
    nDCG@k, questions without any verified citation, and where the missed verified evidence ranked."""
    fbs = [(r.get("qid"), r["retrieval_feedback"]) for r in results if isinstance(r.get("retrieval_feedback"), dict)]
    ranks = [x for _, f in fbs for x in f.get("missed_fused_ranks") or []]
    by_tool: Counter = Counter()
    for _, f in fbs:
        by_tool.update(f.get("verified_by_tool") or {})
    buckets = {"1-10": 0, "11-20": 0, "21-50": 0, ">50": 0}
    for r in ranks:
        buckets["1-10" if r <= 10 else "11-20" if r <= 20 else "21-50" if r <= 50 else ">50"] += 1
    out = {
        "questions_with_feedback": len(fbs),
        "questions_without_verified_ids": sum(1 for _, f in fbs if not f.get("verified_ids")),
        "hit_at_k": _mean([f.get("hit_at_k") for _, f in fbs]),
        "mrr": _mean([f.get("mrr") for _, f in fbs]),
        "ndcg_at_k": _mean([f.get("ndcg_at_k") for _, f in fbs]),
        "k": next((f.get("k") for _, f in fbs), None),
        "search_calls_per_q": _mean([f.get("search_calls") for _, f in fbs]),
        "sql_calls_per_q": _mean([f.get("sql_calls") for _, f in fbs]),
        "missed_verified": sum(int(f.get("missed") or 0) for _, f in fbs),
        "missed_fused_rank_buckets": buckets,
        "verified_ids_by_tool": dict(by_tool),
    }
    if failed is not None:
        out["hit_at_k_failed_questions"] = _mean([f.get("hit_at_k") for q, f in fbs if q in failed])
    return out


def set_metrics(records: list[dict], results: list[dict]) -> dict[str, Any]:
    """The acceptance metrics of one evaluated configuration (from scorer records) plus the ranking feedback (from the
    result files)."""
    acc = per_question_means(records)
    ok = [x for x in records if not x.get("error")]
    failed = {str(x["qid"]) for x in records if x.get("correct") is False or x.get("error")}
    return {
        "accuracy": round(statistics.fmean(acc.values()), 4) if acc else None,
        "questions": len(acc),
        "results": len(records),
        "errors": len(records) - len(ok),
        "latency_mean_s": _mean([x.get("latency_s") for x in ok]),
        **false_support(records),
        **abstention(records),
        "feedback": feedback_metrics(results, failed),
    }


def decide(before: dict, after: dict) -> tuple[bool, list[str]]:
    """The acceptance rule (module docstring): (accepted, reasons)."""
    reasons: list[str] = []
    n0, n1 = before.get("questions"), after.get("questions")
    if n0 is not None and n1 is not None and n0 != n1:
        reasons.append(f"scored question count changed ({n0} -> {n1}); accuracies are not comparable")
    a0, a1 = before.get("accuracy") or 0.0, after.get("accuracy") or 0.0
    if a1 < a0 - EPS:
        reasons.append(f"accuracy dropped ({a0:.4f} -> {a1:.4f})")
    f0, f1 = before.get("false_support"), after.get("false_support")
    if f1 is not None and f1 > (f0 or 0.0) + EPS:
        reasons.append(f"false support rose ({f0} -> {f1})")
    floor, g1 = before.get("abstain_f1_floor"), after.get("abstain_f1")
    if before.get("abstain_f1") is not None and (g1 or 0.0) < floor - EPS:
        reasons.append(f"abstention F1 dropped by more than one question ({before['abstain_f1']} -> {g1}, floor "
                       f"{floor})")  # fmt: skip
    l0, l1 = before.get("latency_mean_s"), after.get("latency_mean_s")
    better = a1 > a0 + EPS or (abs(a1 - a0) <= EPS and l0 is not None and l1 is not None and l1 < l0 - EPS)
    if not better:
        reasons.append(f"accuracy did not strictly improve ({a0:.4f} -> {a1:.4f}; latency {l0} -> {l1})")
    return not reasons, reasons or [f"accuracy {a0:.4f} -> {a1:.4f}, latency {l0} -> {l1}"]


# ---------------------------------------------------------------------------------------------- prompt
def failed_summaries(records: list[dict], results: list[dict], limit: int, chars: int) -> list[dict]:
    """The failed questions as the optimizer sees them: system output only (question, final answer, abstention,
    claim statuses, retrieval feedback) and the correct/incorrect bit. No scorer field other than `correct` is read,
    so no gold answer, gold type or reason reaches the prompt."""
    by_key = {(str(r.get("qid")), r.get("rep")): r for r in results}
    out: list[dict] = []
    seen: set[str] = set()
    for x in records:
        qid = str(x["qid"])
        if qid in seen or not (x.get("correct") is False or x.get("error")):
            continue
        seen.add(qid)
        r = by_key.get((qid, x.get("rep"))) or next((v for (q, _), v in by_key.items() if q == qid), {})
        statuses = Counter(c.get("status") for c in r.get("claims") or [] if isinstance(c, dict))
        fb = r.get("retrieval_feedback") or {}
        out.append({
            "qid": qid, "correct": False, "question": r.get("question"),
            "answer": str(r.get("answer") or "")[:chars], "abstained": bool(r.get("abstained")),
            "abstain_reason": r.get("abstain_reason"), "error": (str(r.get("error"))[:200] if r.get("error") else None),
            "claim_statuses": dict(statuses), "latency_s": r.get("latency_s"),
            "retrieval": {k: fb.get(k) for k in ("verified_ids", "search_calls", "sql_calls", "hit_at_k", "mrr",
                                                  "missed", "missed_fused_ranks") if k in fb},
        })  # fmt: skip
        if len(out) >= limit:
            break
    return out


def _public(metrics: dict) -> dict:
    """The metrics shown to the optimizer (aggregates only)."""
    return {k: v for k, v in metrics.items() if k != "abstain_f1_floor"}


def build_messages(
    space: Space, current: Config, metrics: dict, failed: list[dict], tried: list[dict], allow_reingest: bool
) -> list[dict]:
    rows = []
    for key, spec in space.keys.items():
        if spec.get("reingest") and not allow_reingest:
            continue
        rng = (f"one of {spec['values']}" if spec["type"] == "choice" else "true/false" if spec["type"] == "bool"
               else f"{spec['type']} in [{spec['min']}, {spec['max']}]")  # fmt: skip
        rows.append(f"- {key} = {json.dumps(config_value(current, key))} ({rng})")
    history = [{"patch": t["patch"], "decision": t["decision"],
                "accuracy": [t.get("before", {}).get("accuracy"), t.get("after", {}).get("accuracy")]}
               for t in tried]  # fmt: skip
    user = "\n\n".join([
        "Search space (key = current value (allowed)):\n" + "\n".join(rows),
        "Metrics of the current configuration on the development set:\n" + json.dumps(_public(metrics), indent=1),
        "Failed questions (system output only):\n" + json.dumps(failed, ensure_ascii=False, indent=1),
        "Patches tried so far:\n" + (json.dumps(history, indent=1) if history else "none"),
        "Propose one patch.",
    ])  # fmt: skip
    return [{"role": "system", "content": SYSTEM.format(max_keys=space.max_keys)}, {"role": "user", "content": user}]


def ask(llm: LLMClient, messages: list[dict], config: Config) -> tuple[Any, str]:
    s = config.optimizer
    res = llm.chat(ROLE, messages, response_format=PATCH_FORMAT, temperature=0, max_tokens=s.max_tokens,
                   component=ROLE, extra_body=thinking_kwargs(s.thinking))  # fmt: skip
    text = clean_text(res.content or "")
    data, _ = parse_arguments(text)
    return data, text


# ---------------------------------------------------------------------------------------------- outputs
def read_history(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_history(path: Path, entry: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def write_overlay(path: Path, overlay: dict[str, Any], header: dict[str, Any]) -> None:
    lines = [f"# Accepted overlay of eval/optimize.py, label {header['label']} (dev sets {header['sets']}).",
             (f"# Base: config {header['config']}, profiles {header['profiles'] or 'none'}, overrides "
              f"{header['overrides'] or 'none'}. Use: --profile {path.stem}")]  # fmt: skip
    body = yaml.safe_dump(nested(overlay), sort_keys=True) if overlay else "{}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n" + body, encoding="utf-8")


def _fmt(before: dict | None, after: dict | None, key: str) -> str:
    b, a = (before or {}).get(key), (after or {}).get(key)
    return f"{b} → {a}" if after else f"{b}"


def write_report(path: Path, label: str, sets: str, baseline: dict | None, history: list[dict], result: dict) -> None:
    out = [f"# Optimizer report: {label}", "",
           f"- sets: {sets}; rounds: {len(history)}; spent: ${result['spent_usd']:.4f} of ${result['budget_usd']:.2f}",
           f"- stopped: {result['stop_reason'] or 'all rounds done'}",
           f"- accepted overlay: `{result['overlay_path']}` {json.dumps(result['overlay'])}",
           f"- {RETRIEVAL_NOTE}"]  # fmt: skip
    if baseline:
        out.append(f"- start of this invocation: accuracy {baseline.get('accuracy')}, latency {baseline.get('latency_mean_s')} s, "
                   f"false support {baseline.get('false_support')}, abstention F1 {baseline.get('abstain_f1')}")  # fmt: skip
    out += ["", "| round | patch | rationale | accuracy | latency (s) | false support | abstention F1 | decision |",
            "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for h in history:
        b, a = h.get("before"), h.get("after")
        why = "; ".join(h.get("reasons") or h.get("problems") or [])
        out.append("| " + " | ".join([
            str(h["round"]), f"`{json.dumps(h.get('patch'))}`", (h.get("rationale") or "").replace("|", "/"),
            _fmt(b, a, "accuracy"), _fmt(b, a, "latency_mean_s"), _fmt(b, a, "false_support"),
            _fmt(b, a, "abstain_f1"), f"{h['decision']}" + (f": {why}" if why else "").replace("|", "/"),
        ]) + " |")  # fmt: skip
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------- the loop
RunFn = Callable[[str, Config], dict]  # (run label, config) -> runner manifest (status, spent_usd)
ScoreFn = Callable[[str, Config], dict]  # (run label, config) -> {"records": scorer records, "cost_usd": judge spend}
ResultsFn = Callable[[str], list[dict]]  # run label -> the result files (system outputs, gold-free)


def label_from_out(out_dir: Path) -> str:
    return out_dir.name.removeprefix("opt_") or out_dir.name


def optimize(
    *, sets: str, rounds: int, budget_usd: float, out_dir: str | Path, label: str | None = None,
    config_path: str | Path | None = None, profiles: Sequence[str] = (), overrides: Sequence[str] = (),
    allow_reingest: bool = False, use_judge: bool = True, concurrency: int = 1, limit: int | None = None,
    runs_dir: str | Path | None = None, configs_dir: str | Path = CONFIGS_DIR, space_path: str | Path = SPACE_PATH,
    run_fn: RunFn | None = None, score_fn: ScoreFn | None = None, results_fn: ResultsFn | None = None,
    transport: Any = None, log: Callable[[str], None] = print,
) -> dict:  # fmt: skip
    """Run the optimisation loop (module docstring); returns a summary (overlay, history, spend, stop reason).
    `run_fn` / `score_fn` / `results_fn` replace the runner, the scorer and the result reader (tests)."""
    check_sets(sets)
    if rounds < 0 or budget_usd <= 0:
        raise OptimizeError("--rounds must be >= 0 and --budget-usd > 0")
    out = Path(out_dir)
    label = label or label_from_out(out)
    if not _LABEL.match(label):
        raise OptimizeError(f"invalid label {label!r}")
    space = load_space(space_path)
    base_cfg = load_config(config_path, list(overrides), profiles=list(profiles))
    base_cfg.preflight([ROLE], "eval.optimize")  # a missing role or key is a ConfigError before any work
    cap = min(base_cfg.budget.run_usd_cap, budget_usd)

    def load(overlay: dict[str, Any]) -> Config:
        return load_config(config_path, [*overrides, *as_overrides(overlay), f"budget.run_usd_cap={cap}"],
                           profiles=list(profiles))  # fmt: skip

    code = code_state()  # compared with the code each cached metric was measured with
    runs = Path(runs_dir) if runs_dir else ROOT / base_cfg.paths.runs_dir
    run_fn = run_fn or _default_run(sets, list(profiles), bool(config_path), concurrency, limit, runs, log)
    score_fn = score_fn or _default_score(runs, use_judge)
    results_fn = results_fn or _default_results(runs)
    out.mkdir(parents=True, exist_ok=True)
    history_path, state_path = out / "history.jsonl", out / "state.json"
    work_overlay, overlay_path = out / "overlay.yaml", Path(configs_dir) / f"optimized_{label}.yaml"
    scope = {"sets": ",".join(resolve_set_names(sets)), "limit": limit}
    digest = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()[:6]
    state = read_state(state_path)
    if state.get("scope") not in (None, scope):
        raise OptimizeError(f"{out} was optimised on {state['scope']}, this command asks for {scope}; use another "
                            "--out (the history and its runs belong to that question set)")  # fmt: skip
    state["scope"] = scope
    evaluated: dict[str, dict] = state.setdefault("evaluated", {})  # run label -> {metrics, outcomes}
    prior = state.setdefault("spent_usd", {"runs": 0.0, "judge": 0.0, "optimizer": 0.0})
    history = read_history(history_path)
    overlay: dict[str, Any] = {}
    for h in history:
        if h.get("decision") == "accept":
            overlay = dict(h["overlay_after"])
    tried = [h for h in history if h.get("patch")]
    tracer = Tracer(out, f"optimize-{label}")
    llm = LLMClient(base_cfg, tracer, transport=transport)
    spent = {"runs": float(prior.get("runs", 0.0)), "judge": float(prior.get("judge", 0.0))}
    optimizer_before = float(prior.get("optimizer", 0.0))  # earlier invocations' optimizer calls
    header = {"label": label, "sets": sets, "config": str(config_path or "configs/default.yaml"),
              "profiles": list(profiles), "overrides": list(overrides)}  # fmt: skip

    def total() -> float:
        return spent["runs"] + spent["judge"] + optimizer_before + float(tracer.totals()["cost_usd"])

    def save_state() -> None:
        state["spent_usd"] = {**spent, "optimizer": optimizer_before + float(tracer.totals()["cost_usd"]),
                              "total": round(total(), 6)}  # fmt: skip
        write_state(state_path, state)

    def evaluate(ov: dict[str, Any]) -> tuple[dict | None, str, str | None]:
        """(metrics, run label, stop reason); a configuration evaluated before (state.json) is not run again."""
        cfg = load(ov)
        run_label = f"opt_{label}_{cfg.fingerprint()}_{digest}"
        if run_label in evaluated:  # cached metrics count only for the code they were measured with
            entry = evaluated[run_label]
            recorded = entry.get("code") or code_of_manifest(runs / run_label / "manifest.json")
            if recorded != code:
                return None, run_label, (f"run {run_label} cannot resume: its cached metrics in state.json were "
                                         f"measured with other code ({code_diffs(recorded, code)}). The runner label belongs to another "
                                         "setup (code or configs/ changed since); restore it, or start a new "
                                         "--out")  # fmt: skip
            return entry["metrics"], run_label, None
        if total() >= budget_usd:
            return None, run_label, f"budget reached before run {run_label}: ${total():.4f} of ${budget_usd:.2f}"
        manifest_path = runs / run_label / "manifest.json"
        before, manifest = _spent_before(manifest_path), None
        try:
            manifest = run_fn(run_label, cfg)
        except RunMismatch as exc:
            return None, run_label, (f"run {run_label} cannot resume: {exc}. The runner label belongs to another "
                                     "setup (code or configs/ changed since); restore it, or start a new --out")  # fmt: skip
        except (BudgetExceeded, ConfigError, LLMError) as exc:
            return None, run_label, f"run {run_label} failed: {type(exc).__name__}: {exc}; rerun to resume"
        finally:  # the label's cumulative spend: from its manifest (also after a failure), else the returned one
            now = _spent_before(manifest_path) if manifest_path.is_file() else (manifest or {}).get("spent_usd", 0.0)
            spent["runs"] += max(0.0, float(now) - before)
            save_state()
        if manifest.get("status") != "complete":
            return None, run_label, (f"run {run_label} ended {manifest.get('status')} ({manifest.get('stop_reason')});"
                                     " rerun the command to resume it")  # fmt: skip
        if total() >= budget_usd:
            return None, run_label, f"budget reached before scoring {run_label}: ${total():.4f} of ${budget_usd:.2f}"
        try:
            scored = score_fn(run_label, cfg)
        except (BudgetExceeded, ConfigError, LLMError) as exc:
            return None, run_label, (f"scoring {run_label} failed: {type(exc).__name__}: {exc}; rerun to resume (the "
                                     "run's results are kept, judge replies are cached)")  # fmt: skip
        spent["judge"] += float(scored.get("cost_usd") or 0.0)
        metrics = set_metrics(scored["records"], results_fn(run_label))
        outcomes = [{k: x.get(k) for k in ("qid", "rep", "correct", "error")} for x in scored["records"]]
        evaluated[run_label] = {"metrics": metrics, "outcomes": outcomes,  # outcome bits only, no gold field
                                "code": code}  # what the metrics were measured with  # fmt: skip
        save_state()
        return metrics, run_label, None

    def finish(stop_reason: str | None, baseline: dict | None, *, final: bool) -> dict:
        write_overlay(work_overlay, overlay, header)
        if final:  # nothing left to resume: configs/ may change now
            write_overlay(overlay_path, overlay, header)
        save_state()
        result = {"label": label, "overlay": overlay, "stop_reason": stop_reason,
                  "overlay_path": str(overlay_path if final else work_overlay), "final": final,
                  "spent_usd": round(total(), 6), "budget_usd": budget_usd, "history": read_history(history_path)}  # fmt: skip
        write_report(out / "REPORT.md", label, sets, baseline, result["history"], result)
        log(f"eval.optimize: {stop_reason or 'all rounds done'}; overlay {json.dumps(overlay)} -> "
            f"{result['overlay_path']}")  # fmt: skip
        return result

    current, cur_label, stop = evaluate(overlay)
    baseline = current
    if stop:
        return finish(stop, None, final=False)
    for rnd in range(len(history) + 1, rounds + 1):
        if total() >= budget_usd:
            return finish(f"budget reached: ${total():.4f} of ${budget_usd:.2f}", baseline, final=False)
        cur_cfg = load(overlay)
        s = cur_cfg.optimizer
        failed = failed_summaries(evaluated[cur_label]["outcomes"], results_fn(cur_label), s.max_failed_questions,
                                  s.answer_chars)  # fmt: skip
        messages = build_messages(space, cur_cfg, current, failed, tried, allow_reingest)
        patch, rationale, problems, replies = None, "", [], []
        for attempt in range(2):
            try:
                reply, text = ask(llm, messages, cur_cfg)
            except LLMError as exc:
                return finish(f"optimizer call failed: {exc}; rerun to resume", baseline, final=False)
            finally:
                save_state()
            replies.append(text[:2000])
            patch, rationale, problems = validate_patch(reply, space, cur_cfg, overlay, load,
                                                        allow_reingest=allow_reingest,
                                                        tried=[t["overlay_after_candidate"] for t in tried])  # fmt: skip
            if patch is not None:
                break
            if attempt == 0:
                log(f"round {rnd}: invalid patch ({'; '.join(problems)}); asking once more")
                messages = [*messages, {"role": "assistant", "content": text},
                            {"role": "user", "content": "That patch is invalid: " + "; ".join(problems)
                             + ". Reply with one corrected patch as JSON only."}]  # fmt: skip
        if patch is None:
            entry = {"round": rnd, "decision": "invalid", "patch": None, "rationale": rationale,
                     "problems": problems, "replies": replies, "before": current, "after": None,
                     "spent_usd": round(total(), 6)}  # fmt: skip
            append_history(history_path, entry)
            return finish(f"round {rnd}: the optimizer proposed no valid patch twice", baseline, final=True)
        candidate = {**overlay, **patch}
        after, run_label, stop = evaluate(candidate)
        if stop:
            return finish(stop, baseline, final=False)
        accepted, reasons = decide(current, after)
        entry = {"round": rnd, "patch": patch, "rationale": rationale, "decision": "accept" if accepted else "revert",
                 "reasons": reasons, "before": current, "after": after, "run_label_before": cur_label,
                 "run_label_after": run_label, "overlay_before": overlay, "overlay_after_candidate": candidate,
                 "overlay_after": candidate if accepted else overlay, "spent_usd": round(total(), 6)}  # fmt: skip
        append_history(history_path, entry)
        tried.append(entry)
        log(f"round {rnd}: {json.dumps(patch)} -> {entry['decision']} ({'; '.join(reasons)})")
        if accepted:
            overlay, current, cur_label = candidate, after, run_label
        write_overlay(work_overlay, overlay, header)
    return finish(None, baseline, final=True)


def code_state() -> dict[str, Any]:
    """The code a run label is tied to (as `eval.run` records it in a manifest): tree hashes and the dirty flag."""
    return {"code_trees": code_trees(ROOT), "dirty_tree": git_dirty(ROOT, CODE_TREES)}


def code_diffs(recorded: dict[str, Any] | None, code: dict[str, Any]) -> str:
    """What differs between two `code_state()` values, in `RunMismatch` style."""
    if not recorded:
        return "no code recorded"
    old_trees, new_trees = recorded.get("code_trees") or {}, code.get("code_trees") or {}
    diffs = [f"code_trees.{t}: {old_trees.get(t)} -> {new_trees.get(t)}"
             for t in sorted(set(old_trees) | set(new_trees)) if old_trees.get(t) != new_trees.get(t)]  # fmt: skip
    if recorded.get("dirty_tree") != code.get("dirty_tree"):
        diffs.append(f"dirty_tree: {recorded.get('dirty_tree')} -> {code.get('dirty_tree')}")
    return "; ".join(diffs)


def code_of_manifest(path: Path) -> dict[str, Any] | None:
    """`code_state()` as recorded in a run label's manifest (older state.json entries have none of their own)."""
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(m, dict) or "code_trees" not in m:
        return None
    return {"code_trees": m.get("code_trees"), "dirty_tree": m.get("dirty_tree")}


def read_state(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_state(path: Path, state: dict) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _spent_before(manifest_path: Path) -> float:
    try:
        return float(json.loads(manifest_path.read_text(encoding="utf-8")).get("spent_usd", 0.0))
    except (OSError, ValueError):
        return 0.0


def _default_run(sets: str, profiles: list[str], custom: bool, concurrency: int, limit: int | None, runs: Path,
                 log: Callable[[str], None]) -> RunFn:  # fmt: skip
    from eval.run import run_eval, served_models

    def run(label: str, config: Config) -> dict:
        return run_eval(label=label, sets=sets, systems=["omnirag"], config=config, profiles=profiles,
                        custom_config=custom, concurrency=concurrency, runs_dir=runs, limit=limit, log=log,
                        model_probe=served_models)  # fmt: skip

    return run


def _default_score(runs: Path, use_judge: bool) -> ScoreFn:
    from eval.judge import Judge
    from eval.score import load_scoring, score_label

    def score(label: str, config: Config) -> dict:
        settings = load_scoring()
        judge = Judge(config, runs / label, settings) if use_judge else None
        scored = score_label(label, runs_dir=runs, config=config, judge=judge, settings=settings)
        return {"records": scored["records"], "cost_usd": float((scored.get("judge") or {}).get("cost_usd", 0.0))}

    return score


def _default_results(runs: Path) -> ResultsFn:
    def results(label: str) -> list[dict]:
        root = runs / label / "omnirag"
        out = []
        for f in sorted(root.glob("*/*.json")) if root.is_dir() else []:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(d, dict) and "qid" in d:
                out.append(d)
        return out

    return results


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.optimize", description=__doc__.split("\n\n")[0])
    p.add_argument("--set", required=True, dest="sets", help=f"development set(s): {', '.join(ALLOWED_SETS)}")
    p.add_argument("--rounds", type=int, required=True, help="rounds in total (a rerun continues the history)")
    p.add_argument("--budget-usd", type=float, required=True, help="spend cap: runs + judge + optimizer calls")
    p.add_argument("--out", required=True, help="output directory, e.g. experiments/opt_<label>/")
    p.add_argument("--label", help="default: the --out directory name without its opt_ prefix")
    p.add_argument("--config", help="base config YAML (default configs/default.yaml)")
    p.add_argument("--profile", action="append", default=[], help="overlay profile, repeatable")
    p.add_argument("--override", action="append", default=[], dest="overrides", metavar="KEY=VALUE")
    p.add_argument("--allow-reingest", action="store_true", help="allow chunk_words / overlap_words (new indexes)")
    p.add_argument("--no-judge", action="store_true", help="score without the judge (text answers need it)")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--limit", type=int, help="only the first N questions (smoke tests)")
    p.add_argument("--runs-dir", help="default: paths.runs_dir of the config")
    args = p.parse_args(argv)
    from eval.run import split_profiles

    try:
        result = optimize(sets=args.sets, rounds=args.rounds, budget_usd=args.budget_usd, out_dir=args.out,
                          label=args.label, config_path=args.config, profiles=split_profiles(args.profile),
                          overrides=args.overrides, allow_reingest=args.allow_reingest, use_judge=not args.no_judge,
                          concurrency=args.concurrency, limit=args.limit, runs_dir=args.runs_dir)  # fmt: skip
    except (OptimizeError, ConfigError) as exc:
        print(f"eval.optimize: {exc}", file=sys.stderr)
        return 2
    print(f"spent ${result['spent_usd']:.4f}; report {Path(args.out) / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
