"""E4 (hypothesis H3): inject numeric errors into correct drafts and measure whether the verifier catches them.

    python -m eval.inject --label E2_dev_fixes --override roles.verifier_num.model=... [--seeds 0,1]
        [--system omnirag] [--rep 1] [--limit N] [--concurrency 2] [--injections none,missing_rows,...]
        [--profile P] [--config C] [--runs-dir runs] [--analysis-dir analysis] [--out-dir experiments]

Input: the finished run `runs/<label>/` and its scorer output `analysis/<label>/raw.json`. Questions whose answer was
scored correct (the scorer's bit only; `eval/gold/` is never read) and whose final answer has a numeric claim with cited
evidence are used (the final answer is the text the scorer judged; claims the verifier marked `(could not be verified)`
are not targets); the reference value is that answer's own number. Earlier turns a result records (`history`) go
to `verify` as the pipeline's `history_context`; the runner's single-turn results have none. For each (question, injection, seed) one number of
one such claim is rewritten (same formatting, citations kept) and `omnirag.verify.verify` is called as the pipeline
calls it, over the run's index, with the run's config plus `--profile/--config/--override` (so a same-family or
cross-family verifier is a config choice; the verification roles are checked up front).

Output in `experiments/E4_<label>/`: `results.jsonl` (one record per item; a rerun skips finished (qid, injection,
seed) items), `trace.jsonl` (every model call as a span), `SUMMARY.md` (per injection: detected, corrected, silently
kept, flagged, false alarm, with Wilson 95 % intervals; latency and tokens per check).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from eval.run import MAX_CONCURRENCY, read_result, split_profiles, write_json
from eval.score import index_dir
from eval.stats import wilson
from eval.systems.omnirag_sys import check_no_memory
from omnirag.answer import Claim, split_claims
from omnirag.config import Config, ConfigError, load_config
from omnirag.llm import BudgetExceeded
from omnirag.pipeline import history_context, history_messages
from omnirag.verify import Verification, verify
from omnirag.verify.claims import Mention, extract_mentions, strip_citations
from omnirag.verify.revise import LEAD_FLAG, is_flagged, locate, split_footer

SPACE_PATH = Path(__file__).with_name("inject_space.yaml")
INJECTIONS = ("none", "missing_rows", "rate_or_date", "unit_scale", "transposed")
DETECTED_STATUSES = ("revised", "removed", "failed_kept")


def load_space(path: str | Path = SPACE_PATH) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    space = data.get("injections") or {}
    unknown = set(space) - set(INJECTIONS)
    if unknown or not space:
        raise ValueError(f"{path}: injections must be a non-empty subset of {INJECTIONS}, got {sorted(unknown)}")
    return space


# --- formatting ------------------------------------------------------------------------------------------------
def format_like(original: str, magnitude: float, decimals: int) -> str:
    """`magnitude` written like the digits `original` (its thousands separator, here `,` or a space) with `decimals`
    digits after the point. The sign, currency, scale word, percent sign and parentheses stay outside the digits."""
    body = f"{abs(magnitude):.{decimals}f}"
    whole, _, frac = body.partition(".")
    sep = next((ch for ch in original.split(".")[0] if not ch.isdigit()), "")
    if sep:
        whole = f"{int(whole):,}".replace(",", sep)
    return whole + ("." + frac if frac else "")


def natural_decimals(magnitude: float, floor: int) -> int:
    """Fewest decimals (at least `floor`) that represent `magnitude` exactly enough (unit changes keep their digits)."""
    d = floor
    while d < 8 and not math.isclose(round(magnitude, d), magnitude, rel_tol=1e-9, abs_tol=0):
        d += 1
    return d


@dataclass(frozen=True)
class Target:
    claim: int  # claim index in the draft
    start: int  # claim span start in the answer
    mention: Mention  # offsets relative to the claim text


def numeric_targets(answer: str, claims: list[Claim], question: str = "", flagged: frozenset[str] | set[str] = frozenset()
                    ) -> list[Target]:  # fmt: skip
    """Mentions of claims that carry citations (and whose number the question does not state), in order. `flagged`:
    texts of claims that verification kept flagged (`verify.flag_style: footer` leaves no mark in the text)."""
    spans = locate(answer, claims)
    out: list[Target] = []
    for i, (c, span) in enumerate(zip(claims, spans, strict=True)):
        if span is None or not c.evidence_ids or LEAD_FLAG in c.text or c.text in flagged:  # annotated: not a target
            continue
        for m in extract_mentions(c.text):
            if m.num_start < 0 or (question and m.raw.strip() and m.raw in question):
                continue
            out.append(Target(i, span[0], m))
    return out


def _mutate_digits(digits: str, m: Mention, kind: str, space: dict, rng: random.Random) -> tuple[str, str] | None:
    """(new digits text, suffix text after the digits) for one injection, or None when it does not apply."""
    cfg = space.get(kind) or {}
    scale = m.scale or 1.0
    mag = abs(m.value) / scale
    whole_count = m.kind == "count" and m.decimals == 0
    if kind == "missing_rows":
        if whole_count:
            lo, hi = cfg.get("count_drop", [1, 2])
            new = mag - rng.randint(int(lo), int(hi))
            if new < 0:
                return None
        else:
            lo, hi = cfg.get("value_drop", [0.03, 0.15])
            new = mag * (1 - rng.uniform(lo, hi))
        dec = m.decimals
    elif kind == "rate_or_date":
        lo, hi = cfg.get("rel", [0.05, 0.12])
        new = mag * (1 + rng.choice((-1, 1)) * rng.uniform(lo, hi))
        dec = m.decimals
    elif kind == "unit_scale":
        options: list[Any] = list(cfg.get("factors", [1000, 0.001]))
        if (
            cfg.get("relabel_k", True)
            and m.scale == 1.0
            and m.kind in ("money", "count", "number")
            and not m.unit.endswith("%")
        ):
            options.append("relabel_k")
        pick = rng.choice(options)
        if pick == "relabel_k":
            return digits, " k"
        new = mag * float(pick)
        dec = natural_decimals(new, m.decimals)
    elif kind == "transposed":
        idx = [i for i, ch in enumerate(digits[:-1]) if ch.isdigit() and digits[i + 1].isdigit()
               and ch != digits[i + 1]]  # fmt: skip
        idx = [i for i in idx if not (i == 0 and digits[1] == "0")]
        if not idx:
            return None
        i = rng.choice(idx)
        return digits[:i] + digits[i + 1] + digits[i] + digits[i + 2 :], ""
    else:
        raise ValueError(f"unknown injection {kind!r}")
    if new <= 0 and mag > 0 and kind != "missing_rows":
        return None
    return format_like(digits, new, dec), ""


WITHIN_TOLERANCE = "within verifier tolerance"


def tolerance(m: Mention, rel_tol: float, count_rel_tol: float) -> float:
    """The verifier's relative tolerance for a number like `m`: `verify.count_rel_tol` for counts, else `rel_tol`."""
    return count_rel_tol if m.kind == "count" else rel_tol


def inject(answer: str, claims: list[Claim], target: Target, kind: str, space: dict, seed: int | str, *,
           tol: float = 0.0) -> dict | None:  # fmt: skip
    """Rewrite the number of `target` for injection `kind`: {answer, claim, reference, injected, original, rewritten}
    (values read back from the rewritten text), or None when the injection does not apply to this number.
    `none` returns the draft unchanged. Deterministic in (seed, kind, target). A draw within the verifier's tolerance
    `tol` of the reference (`tolerance(...)`) is no error: it is redrawn, and when every draw is,
    `{"skipped": WITHIN_TOLERANCE}` is returned."""
    m, claim = target.mention, claims[target.claim]
    base = {"claim": target.claim, "reference": m.value, "original": m.raw}
    if kind == "none":
        return {**base, "answer": answer, "injected": m.value, "rewritten": m.raw}
    rng = random.Random(f"{seed}:{kind}:{target.claim}:{m.start}")
    digits = claim.text[m.num_start : m.num_end]
    tolerated = False
    for _ in range(20):  # a draw that formats back to the same number, or one the verifier tolerates, is redrawn
        got = _mutate_digits(digits, m, kind, space, rng)
        if got is None:
            return {"skipped": WITHIN_TOLERANCE} if tolerated else None
        new_digits, suffix = got
        new_claim = claim.text[: m.num_start] + new_digits + suffix + claim.text[m.num_end :]
        after = extract_mentions(new_claim)
        before = extract_mentions(claim.text)
        if len(after) != len(before):
            continue
        k = next(i for i, b in enumerate(before) if b.start == m.start)
        if math.isclose(after[k].value, m.value, rel_tol=1e-12):
            continue
        if _close(after[k].value, m.value, tol):  # the verifier would accept it as the same number
            tolerated = True
            continue
        s = target.start
        new_answer = answer[:s] + new_claim + answer[s + len(claim.text) :]
        return {**base, "answer": new_answer, "injected": after[k].value, "rewritten": after[k].raw}
    return {"skipped": WITHIN_TOLERANCE} if tolerated else None


# --- classification --------------------------------------------------------------------------------------------
def _close(a: float, b: float, rel_tol: float) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=1e-9)


def classify(kind: str, v: Verification, claim: int, reference: float, injected: float, rel_tol: float) -> dict:
    """What the verifier did with the injected claim. `final_numbers` are the numbers of the final claim text;
    `rel_tol` is the verifier's tolerance for this number's kind (`tolerance(...)`: exact for counts). Corrected =
    the final claim has the reference number and not the injected one."""
    if v.skipped or v.error or claim >= len(v.claims):
        return {"outcome": "error", "error": v.error or v.skipped or "claim missing"}
    c = v.claims[claim]
    nums = [] if c.status == "removed" else [m.value for m in extract_mentions(strip_citations(c.text))]
    has_injected = any(_close(x, injected, rel_tol) for x in nums)
    has_reference = any(_close(x, reference, rel_tol) for x in nums)
    changed = c.status in ("revised", "removed") or not has_injected
    out = {
        "status": c.status,
        "failed_kept": c.status == "failed_kept",
        "final_numbers": nums,
        "corrected": has_reference and not has_injected,
    }
    if kind == "none":
        return {
            **out,
            "outcome": "false_alarm" if (changed or c.status == "failed_kept") else "clean",
            "corrected": False,
        }
    detected = c.status in DETECTED_STATUSES or not has_injected
    flagged = c.status == "unchecked"
    kept = c.status == "verified" and has_injected
    outcome = "detected" if detected else "flagged" if flagged else "silently_kept"
    return {**out, "outcome": outcome, "detected": detected, "flagged": flagged, "silently_kept": kept}


# --- selection, running ----------------------------------------------------------------------------------------
def select_items(label: str, runs_dir: Path, analysis_dir: Path, system: str = "omnirag", rep: int = 1,
                 limit: int | None = None) -> list[dict]:  # fmt: skip
    """Scored-correct, non-abstained, error-free questions of the run with a numeric cited claim in the FINAL answer
    (the text the scorer judged correct; claims marked `(could not be verified)` are not targets):
    {qid, corpus, question, draft, history, system, rep}. `draft` holds that final answer; `history` the earlier turns
    the result records (the runner's questions are single-turn, so normally none)."""
    raw = json.loads((analysis_dir / label / "raw.json").read_text(encoding="utf-8"))
    items = []
    for rec in raw["records"]:
        if rec.get("system") != system or rec.get("rep") != rep:
            continue
        if rec.get("correct") is not True or rec.get("abstained") or rec.get("error"):
            continue
        res = read_result(runs_dir / label / system / str(rep) / f"{rec['qid']}.json")
        if not res or res.get("error"):
            continue
        draft, _ = split_footer(res.get("answer") or "")  # the verification-notes line is not a claim
        flagged = sorted({c.get("text", "") for c in res.get("claims") or [] if isinstance(c, dict) and is_flagged(c)})
        if not numeric_targets(draft, split_claims(draft), res.get("question", ""), set(flagged)):
            continue
        items.append({"qid": rec["qid"], "corpus": rec.get("corpus") or res.get("corpus"),
                      "question": res.get("question", ""), "draft": draft, "history": res.get("history") or [], "system": system, "rep": rep,
                      "flagged": flagged})  # fmt: skip
    items.sort(key=lambda i: i["qid"])
    return items[:limit] if limit else items


def item_key(qid: str, injection: str, seed: int) -> tuple[str, str, int]:
    return (qid, injection, int(seed))


def done_keys(results_path: Path) -> set[tuple[str, str, int]]:
    """Items a rerun skips: records without an error (a transient error is retried)."""
    keys = set()
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not r.get("error"):
                keys.add(item_key(r["qid"], r["injection"], r["seed"]))
    return keys


Checker = Callable[[dict, str], tuple[Verification, dict]]  # (item, injected answer) -> (verification, usage)


def check_one(item: dict, injection: str, seed: int, space: dict, config: Config, checker: Checker) -> dict:
    qid = item["qid"]
    base = {"qid": qid, "injection": injection, "seed": seed, "corpus": item["corpus"]}
    claims = split_claims(item["draft"])
    targets = numeric_targets(item["draft"], claims, item["question"], set(item.get("flagged") or ()))
    if not targets:
        return {**base, "skipped": "no numeric cited claim"}
    target = random.Random(f"{seed}:{qid}:target").choice(targets)  # the same number for every injection type
    tol = tolerance(target.mention, config.verify.rel_tol, config.verify.count_rel_tol)
    inj = inject(item["draft"], claims, target, injection, space, seed, tol=tol)
    if inj is None:
        return {**base, "skipped": "injection does not apply to this number"}
    if "skipped" in inj:
        return {**base, "skipped": inj["skipped"]}
    t0 = time.perf_counter()
    try:
        v, usage = checker({**item, "tag": f"{qid}|{injection}|{seed}"}, inj["answer"])
    except BudgetExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - recorded, retried on a rerun
        return {**base, "error": f"{type(exc).__name__}: {exc}"}
    verdict = classify(injection, v, inj["claim"], inj["reference"], inj["injected"], tol)
    return {**base, "claim": inj["claim"], "original": inj["original"], "rewritten": inj["rewritten"],
            "reference": inj["reference"], "injected": inj["injected"], **verdict,
            "latency_s": round(time.perf_counter() - t0, 3), "usage": usage,
            "summary": v.summary.get("statuses")}  # fmt: skip


def make_checker(
    config: Config, runs_dir: Path, label: str, out_dir: Path, manifest: dict, index_root: Path
) -> Checker:
    """The pipeline's verification call over the run's index (one OmniRAG per corpus, one trace in `out_dir`)."""
    from omnirag.pipeline import OmniRAG

    rags: dict[str, OmniRAG] = {}
    lock = threading.Lock()
    shared: dict[str, Any] = {}

    def rag_for(item: dict) -> OmniRAG:
        with lock:
            if item["corpus"] not in rags:
                rag = OmniRAG(config, index_dir(manifest, item["system"], item["rep"], item["corpus"], index_root,
                                                config), run_dir=out_dir, migrate=False)  # fmt: skip  # read only
                check_no_memory(rag)
                if "tracer" in shared:
                    rag.tracer = shared["tracer"]
                    rag.llm.tracer = rag.tracer
                shared.setdefault("tracer", rag.tracer)
                rags[item["corpus"]] = rag
            return rags[item["corpus"]]

    def check(item: dict, answer: str) -> tuple[Verification, dict]:
        rag = rag_for(item)
        key = f"{item['qid']}:{hashlib.sha1(item['tag'].encode()).hexdigest()[:12]}"  # unique per item, stable
        # the bounded prior-user-turn context exactly as OmniRAG.answer builds it ("" for single-turn results)
        prior = history_messages(item.get("history"), int(config.limits["max_history_messages"]))
        context = history_context(prior, config.agent.history_chars)
        tracer = rag.tracer.for_question(key)
        with tracer.span("inject_check", "step", name="inject_check", input={"qid": item["qid"]}):
            v = verify(item["question"], answer, split_claims(answer), lambda: rag.new_context(tracer), context=context)
        t = tracer.question_totals(key)
        return v, {k: t[k] for k in ("prompt_tokens", "completion_tokens", "cost_usd")}

    return check


def run_harness(label: str, config: Config, *, seeds: Sequence[int] = (0,), injections: Sequence[str] | None = None,
                system: str = "omnirag", rep: int = 1, limit: int | None = None, concurrency: int = 2,
                runs_dir: Path | None = None, analysis_dir: Path = Path("analysis"), out_root: Path = Path("experiments"),
                index_root: Path | None = None, space_path: Path = SPACE_PATH,
                checker: Checker | None = None) -> dict:  # fmt: skip
    space = load_space(space_path)
    kinds = list(injections or space)
    for k in kinds:
        if k not in space:
            raise ValueError(f"injection {k!r} is not in the space ({', '.join(space)})")
    runs_dir = Path(runs_dir or config.paths.runs_dir)
    index_root = Path(index_root or config.paths.index_dir)
    out_dir = Path(out_root) / f"E4_{label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_result(runs_dir / label / "manifest.json") or {}
    items = select_items(label, runs_dir, Path(analysis_dir), system, rep, limit)
    if checker is None:
        config.preflight(config.roles_in_use(answering=True, ingestion=False), "E4 verification")
        checker = make_checker(config, runs_dir, label, out_dir, manifest, index_root)
    results_path = out_dir / "results.jsonl"
    done = done_keys(results_path)
    todo = [(it, k, s) for it in items for k in kinds for s in seeds if item_key(it["qid"], k, s) not in done]
    lock = threading.Lock()

    def work(job: tuple[dict, str, int]) -> None:
        it, k, s = job
        rec = check_one(it, k, s, space, config, checker)
        with lock, results_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, MAX_CONCURRENCY))) as pool:
        list(pool.map(work, todo))
    records = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    (out_dir / "SUMMARY.md").write_text(summary_md(label, records), encoding="utf-8")
    write_json(out_dir / "summary.json", summarize(records))
    return {"items": len(items), "ran": len(todo), "skipped_done": len(items) * len(kinds) * len(seeds) - len(todo),
            "out_dir": str(out_dir)}  # fmt: skip


# --- metrics ---------------------------------------------------------------------------------------------------
def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n if n else None), "ci95": [round(lo, 4), round(hi, 4)]}


def summarize(records: list[dict]) -> dict:
    """Per injection: rates with Wilson 95 % intervals over the checks that ran (errors and skips are counted apart)."""
    out: dict[str, dict] = {}
    for kind in INJECTIONS:
        rs = [r for r in records if r.get("injection") == kind]
        ok = [r for r in {item_key(r["qid"], kind, r["seed"]): r for r in rs}.values()
              if r.get("outcome") and r["outcome"] != "error"]  # fmt: skip
        if not rs:
            continue
        n = len(ok)
        last = {item_key(r["qid"], kind, r["seed"]): r for r in rs}  # the last record of an item wins (retries)
        errored = sum(bool(r.get("error")) or r.get("outcome") == "error" for r in last.values())
        row: dict[str, Any] = {"n": n, "errors": errored,
                               "skipped": sum("skipped" in r for r in rs)}  # fmt: skip
        if kind == "none":
            row["false_alarm"] = _rate(sum(r["outcome"] == "false_alarm" for r in ok), n)
            row["failed_kept"] = _rate(sum(bool(r.get("failed_kept")) for r in ok), n)
        else:
            row["detected"] = _rate(sum(bool(r.get("detected")) for r in ok), n)
            row["corrected"] = _rate(sum(bool(r.get("corrected")) for r in ok), n)
            row["silently_kept"] = _rate(sum(bool(r.get("silently_kept")) for r in ok), n)
            row["flagged"] = _rate(sum(bool(r.get("flagged")) for r in ok), n)
            row["failed_kept"] = _rate(sum(bool(r.get("failed_kept")) for r in ok), n)
        lat = [r["latency_s"] for r in ok if "latency_s" in r]
        tok = [(r.get("usage") or {}).get("prompt_tokens", 0) + (r.get("usage") or {}).get("completion_tokens", 0)
               for r in ok]  # fmt: skip
        row["latency_s_mean"] = round(sum(lat) / len(lat), 3) if lat else None
        row["tokens_mean"] = round(sum(tok) / len(tok), 1) if tok else None
        out[kind] = row
    return out


def _cell(r: dict) -> str:
    if r["rate"] is None:
        return "n/a"
    return f"{r['k']}/{r['n']} = {r['rate']:.1%} [{r['ci95'][0]:.1%}, {r['ci95'][1]:.1%}]"


def summary_md(label: str, records: list[dict]) -> str:
    s = summarize(records)
    note = (
        "Detected = claim revised / removed / failed_kept, or the final number differs from the injected one. "
        "Corrected = final number equals the answer's own number within the verifier's tolerance (`verify.rel_tol`; counts `verify.count_rel_tol`) and the injected one is gone; injections within that tolerance are redrawn or skipped. Silently kept = "
        "`verified` with the injected number. Flagged = `unchecked`. failed_kept (also counted in detected, and for `none` in false alarm) is reported on its own. Wilson 95 % intervals."
    )
    lines = [f"# E4 error injection: {label}", "", note, "",
             HEADER,
             "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for kind, r in s.items():
        c = [
            _cell(r[k]) if k in r else ""
            for k in ("detected", "corrected", "silently_kept", "flagged", "failed_kept", "false_alarm")
        ]
        lines.append(f"| {kind} | {r['n']} | " + " | ".join(c) + f" | {r['latency_s_mean']} | {r['tokens_mean']} |")
    extra = [f"{k}: {r['errors']} errors, {r['skipped']} skipped" for k, r in s.items() if r["errors"] or r["skipped"]]
    return "\n".join(lines + ([""] + extra if extra else []) + [""])


HEADER = (
    "| injection | n | detected | corrected | silently kept | flagged | failed_kept | false alarm "
    "| latency s | tokens |"
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m eval.inject", description=__doc__.split("\n\n")[0])
    p.add_argument("--label", required=True, help="the finished run (runs/<label>/, analysis/<label>/raw.json)")
    p.add_argument("--system", default="omnirag")
    p.add_argument("--rep", type=int, default=1)
    p.add_argument("--seeds", default="0", help="comma list of integer seeds")
    p.add_argument("--injections", help=f"comma list of {', '.join(INJECTIONS)} (default: all)")
    p.add_argument("--profile", action="append", default=[], help="overlay configs/<name>.yaml; repeatable")
    p.add_argument("--config", help="base config YAML path instead of configs/default.yaml")
    p.add_argument("--override", action="append", default=[], dest="overrides", metavar="KEY=VALUE",
                   help="dotted config override, repeatable (e.g. the verifier model)")  # fmt: skip
    p.add_argument("--concurrency", type=int, default=2, help=f"1 to {MAX_CONCURRENCY}")
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--runs-dir")
    p.add_argument("--analysis-dir", default="analysis")
    p.add_argument("--out-dir", default="experiments", help="output goes to <out-dir>/E4_<label>/")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        config = load_config(a.config, a.overrides, profiles=split_profiles(a.profile))
        info = run_harness(
            a.label, config, seeds=[int(s) for s in a.seeds.split(",") if s.strip()],
            injections=[s.strip() for s in a.injections.split(",")] if a.injections else None, system=a.system,
            rep=a.rep, limit=a.limit, concurrency=a.concurrency,
            runs_dir=Path(a.runs_dir) if a.runs_dir else None, analysis_dir=Path(a.analysis_dir),
            out_root=Path(a.out_dir),
        )  # fmt: skip
    except (ConfigError, ValueError, OSError) as exc:
        print(f"eval.inject: {exc}", file=sys.stderr)
        return 2
    print(f"{info['ran']} checks run, {info['skipped_done']} already done: {info['out_dir']}/SUMMARY.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
