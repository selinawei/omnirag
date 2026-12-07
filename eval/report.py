"""Tables and raw data from scored runs.

    python -m eval.report --label L [--ablations L2,L3] [--no-judge]

Writes `analysis/<label>/`: table1_core, table2_allformat (held-out all-format set per format, text-readable vs
container/binary groups, per difficulty; the dev formats as their own group), table3_ablations (on the question ids
every label shares; the parser-generation ablation in its own all-format block), comparisons, process (CSV + Markdown
each) and `raw.json` (every scored record, judge usage and the scoring settings). Error results count as wrong in
accuracy, are left out of the process means (latency, cost, recall) and are counted per system (`errors`, split into
`errors_deterministic`, e.g. context_overflow, and `errors_transient`). Re-running
is free: judge calls are cached under `runs/<label>/judge_cache/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval.judge import Judge
from eval.run import is_deterministic_error
from eval.score import ROOT, STATUSES, load_scoring, score_label
from eval.stats import bootstrap_diff, bootstrap_mean, cluster_ratio, mcnemar_p, run_variance
from omnirag.config import Config, ConfigError, load_config
from omnirag.llm import BudgetExceeded


def r(x: Any, n: int = 4) -> Any:
    return round(x, n) if isinstance(x, float) and not math.isnan(x) else (None if isinstance(x, float) else x)


def usable(rows: list[dict]) -> list[dict]:
    """Rows with a verdict: a judge failure (`correct` None) is excluded from accuracy and counted separately."""
    return [x for x in rows if x.get("correct") is not None]


def per_question_means(rows: list[dict], key: str = "correct") -> dict[str, float]:
    d: dict[str, list[float]] = defaultdict(list)
    for x in usable(rows):
        d[x["qid"]].append(1.0 if x[key] else 0.0)
    return {q: statistics.fmean(v) for q, v in d.items()}


def accuracy_fields(rows: list[dict], settings: dict, prefix: str = "") -> dict:
    """Accuracy = mean over questions of the per-question mean over repeats; CI = percentile bootstrap over questions
    (fixed seed). `n` counts questions, `n_results` result files."""
    st = settings["stats"]
    p, s = per_question_means(rows), per_question_means(rows, "correct_secondary")
    m, lo, hi = bootstrap_mean(list(p.values()), resamples=int(st["bootstrap_resamples"]),
                               seed=int(st["bootstrap_seed"]), confidence=float(st["confidence"]))  # fmt: skip
    return {f"{prefix}n": len(p), f"{prefix}n_results": len(usable(rows)), f"{prefix}accuracy": r(m),
            f"{prefix}acc_ci_lo": r(lo), f"{prefix}acc_ci_hi": r(hi),
            f"{prefix}accuracy_secondary": r(statistics.fmean(s.values())) if s else None,
            f"{prefix}judge_unusable_answers": sum(1 for x in rows if x.get("judge_unusable")),
            f"{prefix}judge_needed": sum(1 for x in rows if x.get("needs_judge"))}  # fmt: skip


def abstention_pr(rows: list[dict]) -> dict:
    """Precision: abstentions on questions whose gold is an abstention / all abstentions. Recall follows the conflict
    ruling (the scorer's `correct` on abstention golds): a conflict gold is recalled by an abstention or by an answer
    that reports both values and flags the conflict; judge failures are left out."""
    said = [x for x in rows if x["abstained"]]
    gold = [x for x in rows if x["gold_type"] == "abstain" and x.get("correct") is not None]
    tp = sum(1 for x in said if x["gold_type"] == "abstain")
    reason = [x for x in gold if x["abstained"]]
    return {
        "abstain_precision": r(tp / len(said)) if said else None,
        "abstain_recall": r(sum(1 for x in gold if x["correct"]) / len(gold)) if gold else None,
        "abstain_reason_agreement": r(sum(1 for x in reason if x.get("reason_match")) / len(reason)) if reason else None,
    }  # fmt: skip


def cluster_rate(rows: list[dict], fn: Any, settings: dict) -> tuple[float | None, float | None, float | None, int]:
    """Ratio of sums with a cluster bootstrap by qid; fn(row) -> (numerator, denominator)."""
    st = settings["stats"]
    by_q: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for x in rows:
        n, d = fn(x)
        by_q[x["qid"]][0] += n
        by_q[x["qid"]][1] += d
    total = int(sum(v[1] for v in by_q.values()))
    p, lo, hi = cluster_ratio([tuple(v) for v in by_q.values()], resamples=int(st["bootstrap_resamples"]),
                              seed=int(st["bootstrap_seed"]), confidence=float(st["confidence"]))  # fmt: skip
    return r(p), r(lo), r(hi), total


_VERDICTS = ("supported", "not_supported")


def _judged_counts(claims: list[dict], status: str | None = None) -> tuple[int, int]:
    j = [c for c in claims if c["verdict"] in _VERDICTS and (status is None or c["status"] == status)]
    return sum(1 for c in j if c["verdict"] == "not_supported"), len(j)


def false_support(rows: list[dict], settings: dict) -> dict:
    """Claim-level rates (cluster bootstrap by qid):
    false_support_cited = unsupported / judged cited claims; ..._verified restricts to status verified;
    grounded_unsupported = unsupported / judged factual claims (cited or not) against the saved context;
    citation_coverage = cited factual claims / factual claims. Judge failures leave the denominators and are counted.
    A system with no saved context (full-read) is the reference: its rates are None."""
    cited = cluster_rate(rows, lambda x: _judged_counts(x["cited"]), settings)
    ver = cluster_rate(rows, lambda x: _judged_counts(x["cited"], "verified"), settings)
    gro = cluster_rate(rows, lambda x: _judged_counts(x.get("grounded", [])), settings)
    cov = cluster_rate(rows, lambda x: (x.get("n_cited_factual", 0), x.get("n_factual", 0)), settings)
    reference = bool(rows) and not any(x.get("has_context") or x["cited"] for x in rows)
    if reference:
        cov = (None, None, None, cov[3])  # no citations by design: coverage is N/A, not 0
    return {
        "system_role": "reference (no citations)" if reference else "",
        "cited_claims_judged": cited[3], "false_support_cited": cited[0], "fs_cited_ci_lo": cited[1],
        "fs_cited_ci_hi": cited[2], "verified_claims_judged": ver[3], "false_support_verified": ver[0],
        "fs_verified_ci_lo": ver[1], "fs_verified_ci_hi": ver[2], "grounded_claims_judged": gro[3],
        "grounded_unsupported": gro[0], "grounded_ci_lo": gro[1], "grounded_ci_hi": gro[2],
        "factual_claims": cov[3], "citation_coverage": cov[0], "cov_ci_lo": cov[1], "cov_ci_hi": cov[2],
        "judge_unusable_claims": sum(1 for x in rows for c in [*x["cited"], *x.get("grounded", [])]
                                     if c["verdict"] == "error"),
        "claims_unjudgeable": sum(x["unjudgeable_claims"] for x in rows),
        "unresolvable_ids": sum(len(x["unresolvable_ids"]) for x in rows),
    }  # fmt: skip


def process_fields(rows: list[dict]) -> dict:
    """Process means over the results without an error (an error result's latency, cost and recall describe the
    failure, not the system); `errors` counts the others, split into `errors_deterministic` (a context overflow: the
    system cannot take the input, every run) and `errors_transient` (anything a rerun may fix). `cost_usd_total` is
    everything spent."""
    ok = [x for x in rows if not x["error"]]
    deterministic = sum(1 for x in rows if is_deterministic_error(x["error"]))

    def mean(key: str) -> Any:
        v = [x[key] for x in ok if x.get(key) is not None]
        return r(statistics.fmean(v)) if v else None

    lat = sorted(x["latency_s"] for x in ok)
    tally = {s: sum(x["status_tally"].get(s, 0) for x in rows) for s in STATUSES}
    routes = {k: sum(1 for x in rows if x["route"] == k) for k in ("simple", "complex")}
    return {
        "cost_usd_total": r(sum(x["cost_usd"] for x in rows), 6), "cost_usd_per_q": mean("cost_usd"),
        "latency_mean_s": mean("latency_s"), "latency_p50_s": r(statistics.median(lat)) if lat else None,
        "gpu_s_per_q": mean("gpu_s"), "tokens_per_q": mean("tokens"), "tool_calls_per_q": mean("tool_calls"),
        "steps_per_q": mean("steps"), "file_recall": mean("file_recall"),
        "routing_ok": mean("routing_ok") if any(x["routing_ok"] is not None for x in ok) else None,
        "route_simple": routes["simple"], "route_complex": routes["complex"],
        **{f"claims_{k}": v for k, v in tally.items()}, "errors": len(rows) - len(ok),
        "errors_deterministic": deterministic, "errors_transient": len(rows) - len(ok) - deterministic,
        "process_n": len(ok), **verification_process(rows),
    }  # fmt: skip


VER_SUMS = ("ver_draft_claims", "ver_draft_cited", "ver_final_claims", "ver_final_cited", "ver_cited_by_verifier",
            "ver_text_changed", "ver_matched_on_recheck", "ver_numbers_match", "ver_numbers_mismatch",
            "ver_numbers_unconfirmed", "ver_numbers_unverifiable", "ver_numbers_kept_from_round_0")


def verification_process(rows: list[dict]) -> dict:
    """Sums of the verification summaries over the results that have one (n/a, None, for a system or an older run
    without any): claims before and after, claims the verifier cited, number outcomes, and the verifier's work."""
    have = [x for x in rows if x.get("verification_summary")]
    if not have:
        return {"verified_results": 0, **dict.fromkeys(VER_SUMS)}
    out: dict[str, Any] = {"verified_results": len(have)}
    for k in (*VER_SUMS, *sorted({k for x in have for k in x if k.startswith("ver_work_")})):
        out[k] = sum(x.get(k) or 0 for x in have)
    return out


def money_fields(rows: list[dict]) -> dict:
    m = [x for x in usable(rows) if x.get("money")]
    return {"money_n": len(m), "money_strict": r(sum(x["correct"] for x in m) / len(m)) if m else None,
            "money_gold_tol": r(sum(x["correct_secondary"] for x in m) / len(m)) if m else None}  # fmt: skip


def scoring_flags(rows: list[dict]) -> dict:
    """How often the scorer's special rules fired (so a reader can see how much they matter)."""
    return {"ambiguous_numbers": sum(1 for x in rows if x.get("ambiguous")),
            "sign_by_wording": sum(1 for x in rows if x.get("sign_by_wording")),
            "percent_as_fraction": sum(1 for x in rows if x.get("percent_as_fraction")),
            "absence_unflagged": sum(1 for x in rows if x.get("absence_unflagged"))}  # fmt: skip


def absence_notes(records: list[dict], settings: dict) -> list[str]:
    """Answers whose lead asserts that the asked item does not exist while the system did not abstain: the system's
    abstention flag missed them. Scored as the answers they are (the flag is the system's); counted so it shows."""
    hits = [x for x in records if x.get("absence_unflagged")]
    if not hits:
        return []
    phrases = ", ".join(f'"{p}"' for p in settings.get("absence_phrases", []))
    qids = ", ".join(sorted({f"{x['system']}:{x['qid']}" for x in hits}))
    note = (
        f"{len(hits)} answer(s) assert non-existence in their lead ({phrases}) but did not abstain "
        f"(abstained = false): {qids}. Scored by the system's abstention flag as given; column absence_unflagged."
    )
    return [note]


def by_system(records: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for x in records:
        out[x["system"]].append(x)
    return dict(sorted(out.items()))


def rep_variance(rows: list[dict]) -> dict:
    reps: dict[int, list[bool]] = defaultdict(list)
    for x in usable(rows):
        reps[x["rep"]].append(bool(x["correct"]))
    v = run_variance([sum(b) / len(b) for b in reps.values()])
    return {"reps": v["n"], "rep_acc_sd": r(v["sd"]) if v["n"] else None,
            "rep_acc_min": r(v["min"]) if v["n"] else None, "rep_acc_max": r(v["max"]) if v["n"] else None}  # fmt: skip


NOTES = {
    "accuracy": "Accuracy: mean over questions of the per-question mean over repeats; CI: percentile bootstrap over "
    "questions (resamples and seed in eval/scoring.yaml). n = questions; judge failures are excluded "
    "and counted (judge_unusable_*).",
    "rates": "false_support_*, grounded_unsupported, citation_coverage: ratio of claim counts summed over repeats; "
    "CI: cluster bootstrap by question id (claims and repeats of a question are one cluster). Full-read is "
    "the reference: no citations, so these are N/A.",
    "draft": "Draft vs final: the answer before verification and after it, scored by the same scorer, settings and "
    "judge, on the same questions and repeats (n_draft). wrong_to_right: verification fixed the answer; "
    "right_to_wrong: it broke it. McNemar: exact, on per-repeat pairs. n/a where no verification summary or draft "
    "was saved (older runs). The draft text is read from the question's trace.",
    "paired": "Paired comparison: accuracy difference with a paired bootstrap over questions (per-question mean "
    "over repeats); McNemar exact test on per-repeat pairs (same qid and rep) pooled over questions "
    "(repeats of one question are not independent, so p is optimistic when repeats > 1).",
}


def context_fields(rows: list[dict]) -> dict:
    """Answers whose context the system did not return (RAGFlow agentic answers that cite nothing): file_recall and
    grounded_unsupported are over the captured answers only, and these answers are n/a for both (never 0)."""
    n = sum(1 for x in rows if x.get("context_captured") is False)
    note = f"file_recall, grounded_unsupported: captured answers only; n/a for {n} uncaptured answers" if n else ""
    return {"context_uncaptured": n, "context_note": note}


def uncaptured_notes(rows: list[dict]) -> list[str]:
    return [f"{x['system']}: {x['context_note']}." for x in rows if x.get("context_uncaptured")]


def ragflow_notes(records: list[dict], manifest: dict, sets: set) -> list[str]:
    """Per RAGFlow system: the files RAGFlow could not ingest (unsupported) and our text conversions it got instead
    (`unsupported: convert`), over the corpora of these sets (from the run manifest)."""
    notes = []
    info = manifest.get("systems_info") or {}
    for system in sorted({x["system"] for x in records if x["system"].startswith("ragflow") and x["set"] in sets}):
        corpora = sorted({x["corpus"] for x in records if x["system"] == system and x["set"] in sets})
        rf = next((v.get("ragflow") for k, v in sorted(info.items()) if k.split("/")[0] == system), None) or {}
        counts = [((rf.get("corpora") or {}).get(c) or {}).get("counts") or {} for c in corpora]
        if not any(counts):
            notes.append(f"{system}: no RAGFlow ingestion counts in the run manifest.")
            continue
        total = {k: sum(int(c.get(k) or 0) for c in counts) for k in ("files", "unsupported", "converted")}
        notes.append(f"{system}: {total['unsupported']} of {total['files']} corpus files were not ingested by RAGFlow "
                     f"(unsupported); {total['converted']} of them were uploaded as our text conversion "
                     f"(unsupported: {rf.get('unsupported', '?')}), over {len(corpora)} corpora.")  # fmt: skip
    return notes


def table1(records: list[dict], settings: dict) -> list[dict]:
    core = set(settings["tables"]["core_sets"])
    rows = []
    for system, rs in by_system([x for x in records if x["set"] in core]).items():
        rows.append({"system": system, **accuracy_fields(rs, settings), **money_fields(rs), **rep_variance(rs),
                     **false_support(rs, settings), **abstention_pr(rs), **scoring_flags(rs),
                     **process_fields(rs), **context_fields(rs)})  # fmt: skip
    return rows


def table2(records: list[dict], settings: dict) -> list[dict]:
    """Held-out all-format sets (`tables.allformat_sets`): overall, text-readable vs container/binary, per format and
    per difficulty. The dev formats (`tables.allformat_dev_sets`) are their own group, never in the held-out rows."""
    sets = set(settings["tables"]["allformat_sets"])
    dev_sets = set(settings["tables"].get("allformat_dev_sets", []))
    readable = settings["format_text_readable"]
    rows = []

    def row(system: str, group: str, name: str, sub: list[dict], tr: Any = "") -> None:
        if sub:
            rows.append({"system": system, "group": group, "name": name, "text_readable_without_parser": tr,
                         **accuracy_fields(sub, settings)})  # fmt: skip

    for system, rs in by_system([x for x in records if x["set"] in sets]).items():
        row(system, "overall", "all", rs)
        for flag, name in ((True, "text-readable"), (False, "container/binary")):
            row(system, "summary", name, [x for x in rs if readable.get(x["format"]) is flag], flag)
        for fmt in sorted({x["format"] for x in rs if x["format"]}):
            row(system, "format", fmt, [x for x in rs if x["format"] == fmt], readable.get(fmt, "unmapped"))
        for d in sorted({x["difficulty"] for x in rs if x["difficulty"]}):
            row(system, "difficulty", d, [x for x in rs if x["difficulty"] == d])
    for system, rs in by_system([x for x in records if x["set"] in dev_sets]).items():
        row(system, "dev_formats", "all", rs)
        for fmt in sorted({x["format"] for x in rs if x["format"]}):
            row(system, "dev_formats", fmt, [x for x in rs if x["format"] == fmt], readable.get(fmt, "unmapped"))
    return rows


def rep_pairs(rows: list[dict]) -> dict[tuple[str, int], bool]:
    return {(x["qid"], x["rep"]): bool(x["correct"]) for x in usable(rows)}


def paired(a_rows: list[dict], b_rows: list[dict], settings: dict) -> dict | None:
    """Accuracy difference a - b (paired bootstrap over questions) and exact McNemar over per-rep pairs."""
    st = settings["stats"]
    pa, pb = per_question_means(a_rows), per_question_means(b_rows)
    qids = sorted(set(pa) & set(pb))
    if not qids:
        return None
    d, lo, hi = bootstrap_diff([pa[q] for q in qids], [pb[q] for q in qids], resamples=int(st["bootstrap_resamples"]),
                               seed=int(st["bootstrap_seed"]), confidence=float(st["confidence"]))  # fmt: skip
    ra, rb = rep_pairs(a_rows), rep_pairs(b_rows)
    keys = sorted(set(ra) & set(rb))
    a_only = sum(1 for k in keys if ra[k] and not rb[k])
    b_only = sum(1 for k in keys if rb[k] and not ra[k])
    return {"questions": len(qids), "pairs": len(keys), "diff": r(d), "ci_lo": r(lo), "ci_hi": r(hi),
            "a_only": a_only, "b_only": b_only, "p": r(mcnemar_p(a_only, b_only))}  # fmt: skip


def compare(records: list[dict], settings: dict, base: str = "omnirag") -> list[dict]:
    core = set(settings["tables"]["core_sets"])
    systems = by_system([x for x in records if x["set"] in core])
    out = []
    for name, rs in systems.items():
        if base not in systems or name == base:
            continue
        c = paired(systems[base], rs, settings)
        if c:
            out.append({"a": base, "b": name, "questions": c["questions"], "rep_pairs": c["pairs"],
                        "acc_diff_a_minus_b": c["diff"], "ci_lo": c["ci_lo"], "ci_hi": c["ci_hi"],
                        "mcnemar_a_only": c["a_only"], "mcnemar_b_only": c["b_only"], "mcnemar_p": c["p"]})  # fmt: skip
    return out


def draft_final_rows(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(final rows, draft rows) over the results where both are scored: the draft rows carry the draft's verdict
    under `correct`, so every accuracy and paired function applies to them unchanged."""
    both = [x for x in rows if x.get("draft_correct") is not None and x.get("correct") is not None]
    drafts = [{**x, "correct": x["draft_correct"], "correct_secondary": x["draft_correct_secondary"]} for x in both]
    return both, drafts


def verification_table(records: list[dict], settings: dict) -> list[dict]:
    """What verification adds: per system (and set), accuracy of the draft vs the final answer on the same questions
    and repeats, the paired bootstrap difference, the exact McNemar test on per-repeat pairs, and the transitions
    (wrong_to_right = verification fixed the answer, right_to_wrong = it broke it). n/a (n_draft 0) for a system
    or run that saved no verification summary or draft."""
    out = []
    for system, rs in by_system(records).items():
        groups = [("all", rs), *((f"set:{k}", [x for x in rs if x["set"] == k]) for k in sorted({str(x["set"]) for x in rs}))]
        for name, sub in groups:
            final, draft = draft_final_rows(sub)
            row: dict[str, Any] = {"system": system, "group": name, "results": len(sub), "n_draft": len(final)}
            tr = [x.get("draft_transition") for x in final]
            if not final:
                out.append({**row, "accuracy_draft": None, "accuracy_final": None, "diff_final_minus_draft": None,
                            "ci_lo": None, "ci_hi": None, "wrong_to_right": 0, "right_to_wrong": 0, "same": 0,
                            "mcnemar_p": None, "draft_needs_judge": 0})  # fmt: skip
                continue
            c = paired(final, draft, settings)
            d, f = accuracy_fields(draft, settings), accuracy_fields(final, settings)
            out.append({**row, "accuracy_draft": d["accuracy"], "draft_ci_lo": d["acc_ci_lo"],
                        "draft_ci_hi": d["acc_ci_hi"], "accuracy_final": f["accuracy"], "final_ci_lo": f["acc_ci_lo"],
                        "final_ci_hi": f["acc_ci_hi"],
                        "n_questions": c["questions"] if c else 0, "diff_final_minus_draft": c["diff"] if c else None,
                        "ci_lo": c["ci_lo"] if c else None, "ci_hi": c["ci_hi"] if c else None,
                        "wrong_to_right": tr.count("wrong_to_right"), "right_to_wrong": tr.count("right_to_wrong"),
                        "same": tr.count("same"), "mcnemar_p": c["p"] if c else None,
                        "draft_needs_judge": sum(1 for x in final if x.get("draft_needs_judge"))})  # fmt: skip
    return out


def transition_rows(records: list[dict]) -> list[dict]:
    """Per result where the draft and final verdicts differ: which way the answer moved."""
    return [{"system": x["system"], "set": x["set"], "qid": x["qid"], "rep": x["rep"],
             "transition": x["draft_transition"], "draft_source": x.get("draft_source"),
             "draft_method": x.get("draft_method"), "final_method": x.get("method")}
            for x in records if x.get("draft_transition") in ("wrong_to_right", "right_to_wrong")]  # fmt: skip


def is_parsergen_ablation(data: dict) -> bool:
    """A label run without parser generation (its manifest's components, else its profiles)."""
    m = data.get("manifest") or {}
    components = m.get("components") or {}
    if "parsergen" in components:
        return components["parsergen"] is False
    return "ablation_no_parsergen" in (m.get("profiles") or [])


def _block(scored: dict[str, dict], labels: list[str], sets: set, settings: dict, block: str, system: str) -> list[dict]:
    """Rows of one Table 3 block: each label's OmniRAG rows on `sets`, restricted to the question ids every label of
    the block has, paired against the first label (the reference)."""
    per = {lab: [x for x in scored[lab]["records"] if x["system"] == system and x["set"] in sets] for lab in labels}
    per = {lab: rs for lab, rs in per.items() if rs}
    if not per:
        return []
    shared = set.intersection(*({x["qid"] for x in rs} for rs in per.values()))
    rows, ref = [], None
    for label, rs in per.items():
        rs = [x for x in rs if x["qid"] in shared]
        row = {"block": block, "label": label, "shared_questions": len(shared), **accuracy_fields(rs, settings),
               **false_support(rs, settings), **process_fields(rs)}  # fmt: skip
        if ref is None:
            ref = rs
        else:
            c = paired(rs, ref, settings)
            if c:
                row.update(diff_vs_ref=c["diff"], diff_ci_lo=c["ci_lo"], diff_ci_hi=c["ci_hi"], mcnemar_p=c["p"])
        rows.append(row)
    return rows


def table3(scored: dict[str, dict], settings: dict, system: str = "omnirag") -> list[dict]:
    """Ablations, one block per question set, the first label the reference. `core`: every label's OmniRAG core
    accuracy; `allformat (parsergen)`: the parser-generation ablation against the reference on the held-out
    all-format set. Within a block every row is over the question ids all its labels share."""
    labels = list(scored)
    core = set(settings["tables"]["core_sets"])
    allformat = set(settings["tables"]["allformat_sets"])
    pg = [lab for lab in labels[1:] if is_parsergen_ablation(scored[lab])]
    rows = _block(scored, labels, core, settings, "core", system)
    if pg:
        rows += _block(scored, [labels[0], *pg], allformat, settings, "allformat (parsergen)", system)
    return rows


JUDGE_METHODS = ("text_judge", "list_judge", "number_ambiguous", "conflict_judge")


def judge_failures(records: list[dict], settings: dict) -> tuple[list[dict], list[str]]:
    """Judge failures per system and set, and loud warnings for systems above `failure_warn_rate`."""
    limit = float(settings.get("judge", {}).get("failure_warn_rate", 0.05))
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for x in records:
        groups[(x["system"], str(x["set"]))].append(x)
    rows, totals = [], defaultdict(lambda: [0, 0])
    for (system, sset), rs in sorted(groups.items()):
        ans_items = sum(1 for x in rs if x.get("method") in JUDGE_METHODS or x.get("judge_unusable"))
        claim_items = sum(1 for x in rs for c in [*x["cited"], *x.get("grounded", [])] if c["verdict"] is not None)
        bad_a = sum(1 for x in rs if x.get("judge_unusable"))
        bad_c = sum(1 for x in rs for c in [*x["cited"], *x.get("grounded", [])] if c["verdict"] == "error")
        items = ans_items + claim_items
        rows.append({"system": system, "set": sset, "judge_items": items, "judge_unusable_answers": bad_a,
                     "judge_unusable_claims": bad_c, "failure_rate": r((bad_a + bad_c) / items) if items else None})  # fmt: skip
        totals[system][0] += bad_a + bad_c
        totals[system][1] += items
    warnings = [
        f"WARNING: judge failed on {bad}/{n} items ({bad / n:.1%}) for system {sy}; its accuracy and claim "
        f"rates exclude them"
        for sy, (bad, n) in totals.items()
        if n and bad / n > limit
    ]
    return rows, warnings


def write_table(out_dir: Path, name: str, rows: list[dict], notes: list[str] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with (out_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in rows:
        lines.append("| " + " | ".join("" if row.get(c) is None else str(row.get(c)) for c in cols) + " |")
    text = "\n".join(lines) + "\n" if rows else "(no rows)\n"
    if notes:
        text += "\n" + "\n".join(f"Note: {n}" for n in notes) + "\n"
    (out_dir / f"{name}.md").write_text(text, encoding="utf-8")


TABLE_NOTES = {"table1_core": ["accuracy", "rates"], "table2_allformat": ["accuracy"],
               "table3_ablations": ["accuracy", "rates", "paired"], "comparisons": ["paired"],
               "verification": ["draft"]}  # fmt: skip


NO_JUDGE_NOTE = ("Scored without the judge (--no-judge): accuracy is a lower bound. Answers that need the judge "
                 "(long text, non-id lists, hedged numbers, conflict answers that do not abstain) count as wrong; "
                 "judge_needed counts them per row. Claim-support rates are not computed.")  # fmt: skip


def build(scored: dict[str, dict], label: str, settings: dict) -> dict[str, list[dict]]:
    recs = scored[label]["records"]
    return {"table1_core": table1(recs, settings), "table2_allformat": table2(recs, settings),
            "table3_ablations": table3(scored, settings), "comparisons": compare(recs, settings),
            "verification": verification_table(recs, settings)}  # fmt: skip


def write_all(
    label: str, *, config_path: str | Path | None = None, config: Config | None = None, runs_dir: str | Path | None = None,
    out_dir: str | Path | None = None, ablations: list[str] | None = None, use_judge: bool = True,
    root: Path = ROOT, settings: dict | None = None, transport: Any = None,
) -> dict:  # fmt: skip
    settings = settings or load_scoring()
    config = config or load_config(config_path or root / "configs" / "default.yaml")
    runs = Path(runs_dir) if runs_dir else root / config.paths.runs_dir
    out = Path(out_dir) if out_dir else root / "analysis" / label
    scored: dict[str, dict] = {}
    for lab in [label, *(ablations or [])]:
        judge = Judge(config, runs / lab, settings, transport=transport) if use_judge else None
        scored[lab] = score_label(lab, runs_dir=runs, root=root, config=config, judge=judge, settings=settings)
    tables = build(scored, label, settings)
    recs, manifest, t = scored[label]["records"], scored[label]["manifest"], settings["tables"]
    for name, rows in tables.items():
        extra = ([] if use_judge else [NO_JUDGE_NOTE]) + absence_notes(recs, settings)
        if name == "table1_core":
            extra += uncaptured_notes(rows) + ragflow_notes(recs, manifest, set(t["core_sets"]))
        if name == "table2_allformat":
            extra += ragflow_notes(recs, manifest, {*t["allformat_sets"], *t.get("allformat_dev_sets", [])})
        write_table(out, name, rows, [NOTES[k] for k in TABLE_NOTES[name]] + extra)
    process = [{"system": s, **process_fields(rs)} for s, rs in by_system(scored[label]["records"]).items()]
    write_table(out, "process", process)
    write_table(out, "verification_transitions", transition_rows(recs))
    fail_rows, warnings = judge_failures(scored[label]["records"], settings)
    write_table(out, "judge_failures", fail_rows)
    for w in warnings + absence_notes(recs, settings):
        print("!" * 8, w, file=sys.stderr)
    raw = {**scored[label], "settings": settings, "tables": tables, "judge_failures": fail_rows, "warnings": warnings,
           "notes": NOTES, "scoring_notes": absence_notes(recs, settings), "judge_used": use_judge,
           "ablation_judge": {k: v["judge"] for k, v in scored.items() if k != label}}  # fmt: skip
    (out / "raw.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return raw


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.report")
    p.add_argument("--label", required=True)
    p.add_argument("--ablations", default="", help="comma list of other run labels for Table 3 (first = reference)")
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--runs-dir")
    p.add_argument("--no-judge", action="store_true")
    a = p.parse_args(argv)
    try:
        raw = write_all(a.label, config_path=a.config, runs_dir=a.runs_dir, use_judge=not a.no_judge,
                        ablations=[x for x in a.ablations.split(",") if x])  # fmt: skip
    except (ConfigError, BudgetExceeded) as exc:
        print(f"eval.report: {exc}", file=sys.stderr)
        return 2
    j = raw.get("judge") or {}
    print(f"wrote analysis/{a.label}/ (judge spend ${j.get('cost_usd', 0):.4f}, {j.get('calls', 0)} calls, "
          f"{j.get('cache_hits', 0)} cached)")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
