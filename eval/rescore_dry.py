"""Dry-run rescoring: what a scorer change does to every saved verdict, without a single judge call.

    python -m eval.rescore_dry [--label L ...] [--base-rev REV] [--analysis-dir analysis] [--runs-dir runs]
        [--out report.md] [--json flips.json]

For every label with `analysis/<label>/raw.json` (or the `--label`s given), each scored record is rescored twice on
the same inputs: with the scorer at `--base-rev` (`git show REV:eval/score.py`, default: the commit before scorer fix
R1) and with the scorer of the working tree. Both use the current `eval/scoring.yaml` and gold. Inputs are the result
files `runs/<label>/<system>/<rep>/<qid>.json` (question, answer, draft); a record without a result file is rescored
from `raw.json` (its answer) and the question file, its draft then not rescored.

Judge-decided verdicts are never re-asked. Each scorer is given a cache-only judge: a request found in the label's
judge cache (`runs/<label>/judge_cache/`, the key `eval/judge.py` uses) is answered from it; any other request is a
miss. A verdict is then:
  * deterministic, when the scorer asked no judge;
  * unchanged, when the new scorer asks exactly the requests the base scorer asked (the recorded verdict stands);
  * read from the cache, when the requests differ and every new one is cached;
  * `needs_judge`, when a new request is not cached: listed, never guessed.
A flip is a base -> new change of the primary verdict (`correct`) of the final answer or of the draft. Records whose
recorded verdict (raw.json) differs from the base scorer's are counted apart as `stale` (scored by an older scorer).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

from eval import score as new_score
from eval.judge import Judge
from eval.sets import ROOT
from omnirag.config import load_config
from omnirag.llm import LLMError

BASE_REV = "cae0729"  # the last commit before scorer fix R1 (committed-list ids, reading tolerance)
JUDGED = ("text_judge", "list_judge", "number_ambiguous", "conflict_judge")


# ---------------------------------------------------------------------------------------------- judges
class CacheJudge(Judge):
    """The evaluation judge answering only from a label's judge cache: a miss is recorded and graded unusable (score
    None), never sent. Every request (method and arguments) is recorded in order."""

    def __init__(self, cache_dir: Path, model: str, temperature: float) -> None:
        self.cache_dir = Path(cache_dir)
        self.model = model
        self.temperature = temperature
        self.retries = 0
        self.stats = {"calls": 0, "cache_hits": 0, "cost_usd": 0.0, "cached_cost_usd": 0.0, "malformed": 0,
                      "llm_errors": 0}  # fmt: skip
        self._lock = threading.Lock()
        self.requests: list[tuple] = []
        self.misses = 0

    def _complete(self, messages: list[dict]) -> tuple[str, dict | None]:
        path = self.cache_dir / f"{self._key(messages)}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))["content"], None
        except (OSError, ValueError, KeyError):
            self.misses += 1
            raise LLMError("not in the judge cache") from None

    def _save(self, messages: list[dict], record: dict) -> None:  # never writes
        return None

    def grade_answer(self, question: str, reference: str, answer: str, rules: str = "") -> dict:
        self.requests.append(("grade", question, reference, answer, rules))
        return super().grade_answer(question, reference, answer, rules)

    def flags_conflict(self, question: str, note: str, answer: str) -> dict:
        self.requests.append(("conflict", question, note, answer))
        return super().flags_conflict(question, note, answer)

    def claim_support(self, claim: str, evidence: str, label: str = "Cited evidence") -> dict:
        raise AssertionError("the dry run scores correctness only")

    def reset(self) -> None:
        self.requests, self.misses = [], 0


def load_base_scorer(rev: str = BASE_REV, root: Path = ROOT) -> ModuleType:
    """`eval/score.py` as of git revision `rev`, imported as a separate module."""
    src = subprocess.run(["git", "show", f"{rev}:eval/score.py"], cwd=root, capture_output=True, text=True,
                         check=True).stdout  # fmt: skip
    tmp = Path(tempfile.mkdtemp(prefix="score_base_")) / "score_base.py"
    tmp.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("eval._score_base", tmp)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module while the file executes
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------- inputs
def load_questions(root: Path = ROOT) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted((Path(root) / "eval" / "data" / "questions").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out[str(d["id"])] = str(d.get("question", ""))
    return out


def result_input(raw_rec: dict, run_root: Path, questions: dict[str, str]) -> tuple[dict, bool]:
    """(the result record to score, whether it is the saved result file). Without the file: the raw.json record
    with its question from the question files."""
    path = run_root / str(raw_rec.get("system")) / str(raw_rec.get("rep")) / f"{raw_rec['qid']}.json"
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(d, dict) and d.get("qid") == raw_rec["qid"]:
            d.setdefault("system", raw_rec.get("system"))
            return d, True
    except (OSError, ValueError):
        pass
    rec = {k: raw_rec.get(k) for k in ("qid", "system", "rep", "answer", "abstained", "abstain_reason", "error")}
    rec["question"] = questions.get(str(raw_rec["qid"]), "")
    return rec, False


# ---------------------------------------------------------------------------------------------- one record
def _verdict(res: dict, judge: CacheJudge) -> tuple[bool | None, str]:
    """(primary verdict, how it was reached): `det` (no judge), `cached`, or `miss`."""
    if not judge.requests:
        return res.get("correct"), "det"
    return (res.get("correct"), "cached") if judge.misses == 0 else (None, "miss")


def compare(base_res: dict, base_req: list, base_how: str, new_res: dict, new_req: list, new_how: str,
            recorded: bool | None) -> tuple[bool | None, bool | None, str]:  # fmt: skip
    """(base verdict, new verdict, status). The base verdict is the recorded one when the base scorer needed an
    uncached judge request (raw.json holds that judge's grade); the new verdict is unchanged when the new scorer asks
    exactly the base scorer's requests, else it must be deterministic or cached (`needs_judge` otherwise)."""
    base_v = base_res.get("correct") if base_how != "miss" else recorded
    if new_how == "det":
        return base_v, new_res.get("correct"), "det"
    if new_req == base_req:
        return base_v, (new_res.get("correct") if new_how == "cached" else base_v), "same_judge_request"
    if new_how == "cached":
        return base_v, new_res.get("correct"), "cached"
    return base_v, None, "needs_judge"


def rescore_record(raw_rec: dict, rec: dict, gold: dict, settings: dict, base: ModuleType, judge: CacheJudge,
                   run_root: Path, with_draft: bool) -> list[dict]:  # fmt: skip
    """The final-answer row and (when there is a draft to score) the draft row of one record."""
    rows = []
    judge.reset()
    b = base.score_answer(rec, gold, settings, judge)
    b_req, b_how = list(judge.requests), _verdict(b, judge)[1]
    judge.reset()
    n = new_score.score_answer(rec, gold, settings, judge)
    n_req, n_how = list(judge.requests), _verdict(n, judge)[1]
    bv, nv, status = compare(b, b_req, b_how, n, n_req, n_how, raw_rec.get("correct"))
    rows.append({"kind": "final", "base": bv, "new": nv, "status": status, "recorded": raw_rec.get("correct"),
                 "base_method": b.get("method"), "new_method": n.get("method"), "list_scope": n.get("list_scope"),
                 "reading_tolerance": n.get("reading_tolerance"), "answer": rec.get("answer") or ""})  # fmt: skip
    if with_draft:
        judge.reset()
        bd = base.score_draft(rec, gold, settings, judge, run_root)
        bd_req, bd_how = list(judge.requests), _verdict({"correct": bd["draft_correct"]}, judge)[1]
        judge.reset()
        nd = new_score.score_draft(rec, gold, settings, judge, run_root)
        nd_req, nd_how = list(judge.requests), _verdict({"correct": nd["draft_correct"]}, judge)[1]
        if bd["draft_source"] is not None or nd["draft_source"] is not None:
            bv, nv, status = compare({"correct": bd["draft_correct"]}, bd_req, bd_how, {"correct": nd["draft_correct"]},
                                     nd_req, nd_how, raw_rec.get("draft_correct"))  # fmt: skip
            rows.append({"kind": "draft", "base": bv, "new": nv, "status": status,
                         "recorded": raw_rec.get("draft_correct"), "base_method": bd["draft_method"],
                         "new_method": nd["draft_method"], "list_scope": None, "reading_tolerance": None,
                         "answer": nd.get("draft_answer") or ""})  # fmt: skip
    for r in rows:
        r.update(qid=raw_rec["qid"], system=raw_rec.get("system"), rep=raw_rec.get("rep"))
    return rows


# ---------------------------------------------------------------------------------------------- labels
def labels_in(analysis_dir: Path) -> list[str]:
    return sorted(p.parent.name for p in Path(analysis_dir).glob("*/raw.json"))


def rescore_label(label: str, *, analysis_dir: Path, runs_dir: Path, gold: dict, settings: dict, base: ModuleType,
                  questions: dict[str, str], model: str) -> dict:  # fmt: skip
    raw = json.loads((Path(analysis_dir) / label / "raw.json").read_text(encoding="utf-8"))
    run_root = Path(runs_dir) / label
    judge = CacheJudge(run_root / "judge_cache", model, float(settings.get("judge", {}).get("temperature", 0)))
    rows: list[dict] = []
    from_file = 0
    for raw_rec in raw.get("records", []):
        g = gold.get(str(raw_rec.get("qid")))
        if g is None:
            continue
        rec, is_file = result_input(raw_rec, run_root, questions)
        from_file += is_file
        rows += rescore_record(raw_rec, rec, g, settings, base, judge, run_root, with_draft=is_file)
    return {"label": label, "records": len(raw.get("records", [])), "from_result_files": from_file, "rows": rows}


def flips(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["new"] is not None and r["base"] is not None and r["new"] != r["base"]]


def direction(r: dict) -> str:
    return "wrong->right" if r["new"] else "right->wrong"


def _lead(text: str, n: int = 160) -> str:
    s = " ".join(str(text).split())
    return (s[:n] + "...") if len(s) > n else s


SCOPES = ("label", "lead", "lead_paragraph", "list_after_lead", "heading_list", "leading_list", "whole")


def scope_table(results: list[dict]) -> list[str]:
    """Where the new scorer found the committed id list, per label and system (final answers scored by list_set):
    `whole` = no committed list found, every id of the text counts (the pre-R1 reading)."""
    by: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for res in results:
        for r in res["rows"]:
            if r["kind"] == "final" and r["new_method"] == "list_set" and r.get("list_scope"):
                by[(res["label"], r["system"])][r["list_scope"]] += 1
    lines = ["", "## Committed-list scope per label and system (id lists, final answers)", "",
             ("`whole` = no committed list found: every id of the answer counts, as before R1. A style-neutral "
              "scorer should leave few rows in `whole` for any system."), "",
             "| label | system | rows | " + " | ".join(SCOPES) + " |", "|---|---|---|" + "---|" * len(SCOPES)]  # fmt: skip
    total: dict[str, Counter] = defaultdict(Counter)
    for (label, system), c in sorted(by.items()):
        lines.append(f"| {label} | {system} | {sum(c.values())} | " + " | ".join(str(c[k]) for k in SCOPES) + " |")
        total[system].update(c)
    for system, c in sorted(total.items()):
        lines.append(f"| **all** | **{system}** | {sum(c.values())} | " + " | ".join(str(c[k]) for k in SCOPES)
                     + " |")  # fmt: skip
    return lines


def report_md(results: list[dict], base_rev: str) -> str:
    total = sum(len(r["rows"]) for r in results)
    all_flips = [(res["label"], f) for res in results for f in flips(res["rows"])]
    needs = [(res["label"], r) for res in results for r in res["rows"] if r["status"] == "needs_judge"]
    stale = [(res["label"], r) for res in results for r in res["rows"]
             if r["kind"] == "final" and r["recorded"] is not None and r["base"] is not None
             and r["base"] != r["recorded"]]  # fmt: skip
    lines = [
        "# 31 R1 scorer fix: dry-run flips",
        "",
        (
            f"Generated by `python -m eval.rescore_dry` (base scorer: `eval/score.py` at `{base_rev}`; new scorer: "
            "this branch). No judge was called: judge-decided verdicts come from each label's judge cache or are "
            "listed as needing a new judge call."
        ),
        "",
        f"- labels: {len(results)}; scored rows (final answers + drafts): {total}",
        (
            f"- flips base -> new: {len(all_flips)} "
            f"({sum(direction(f) == 'wrong->right' for _, f in all_flips)} wrong->right, "
            f"{sum(direction(f) == 'right->wrong' for _, f in all_flips)} right->wrong)"
        ),
        f"- rows needing a new judge call: {len(needs)}",
        (
            f"- stale final verdicts (raw.json differs from the base scorer on the same input, i.e. scored by an older "
            f"scorer): {len(stale)}"
        ),
        "",
        "## Flips by label, system and direction",
        "",
        "| label | system | final W->R | final R->W | draft W->R | draft R->W | needs judge |",
        "|---|---|---|---|---|---|---|",
    ]
    for res in results:
        by: dict[str, Counter] = defaultdict(Counter)
        for r in flips(res["rows"]):
            by[r["system"]][(r["kind"], direction(r))] += 1
        for r in res["rows"]:
            if r["status"] == "needs_judge":
                by[r["system"]]["needs"] += 1
        for system, c in sorted(by.items()):
            lines.append(f"| {res['label']} | {system} | {c[('final', 'wrong->right')]} | "
                         f"{c[('final', 'right->wrong')]} | {c[('draft', 'wrong->right')]} | "
                         f"{c[('draft', 'right->wrong')]} | {c['needs']} |")  # fmt: skip
    if not all_flips and not needs:
        lines.append("| (none) | | | | | | |")
    by_q: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for label, r in all_flips:
        by_q[(r["qid"], r["new_method"])][(label.split("_")[0], r["system"], r["kind"])] += 1
    lines += ["", "## Flips by question (label family, system, final/draft: count)", "",
              "| qid | method | flips |", "|---|---|---|"]  # fmt: skip
    for (qid, method), c in sorted(by_q.items()):
        cells = ", ".join(f"{fam}/{system}/{kind}: {n}" for (fam, system, kind), n in sorted(c.items()))
        lines.append(f"| {qid} | {method} | {cells} |")
    lines += scope_table(results)
    lines += ["", "## Every flip", "",
              "| label | system | rep | qid | kind | old -> new | method (base -> new) | list scope | answer (start) |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for label, r in sorted(all_flips, key=lambda x: (x[1]["qid"], x[0], x[1]["system"], x[1]["rep"], x[1]["kind"])):
        lines.append(f"| {label} | {r['system']} | {r['rep']} | {r['qid']} | {r['kind']} | {direction(r)} | "
                     f"{r['base_method']} -> {r['new_method']} | {r['list_scope'] or ''} | "
                     f"{_lead(r['answer']).replace('|', '/')} |")  # fmt: skip
    lines += ["", "## Rows needing a new judge call", ""]
    if needs:
        lines += ["| label | system | rep | qid | kind | method (base -> new) |", "|---|---|---|---|---|---|"]
        for label, r in needs:
            lines.append(f"| {label} | {r['system']} | {r['rep']} | {r['qid']} | {r['kind']} | "
                         f"{r['base_method']} -> {r['new_method']} |")  # fmt: skip
    else:
        lines.append("None.")
    lines += ["", "## Stale verdicts (not caused by R1)", ""]
    by_label = Counter(label for label, _ in stale)
    if by_label:
        lines.append(
            "Recorded verdict differs from the base scorer on the same input; the label was scored by an "
            "older scorer. Rescoring the label with `eval.score` would change these regardless of R1."
        )
        lines += ["", "| label | rows |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(by_label.items())]
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def run(labels: Sequence[str] | None = None, *, analysis_dir: Path = ROOT / "analysis", runs_dir: Path = ROOT / "runs",
        base_rev: str = BASE_REV, root: Path = ROOT, log=print) -> list[dict]:  # fmt: skip
    settings = new_score.load_scoring()
    gold = new_score.load_gold(root)
    questions = load_questions(root)
    base = load_base_scorer(base_rev, root)
    model = load_config().endpoint_for("judge")[1].model
    out = []
    for label in labels or labels_in(analysis_dir):
        res = rescore_label(label, analysis_dir=analysis_dir, runs_dir=runs_dir, gold=gold, settings=settings,
                            base=base, questions=questions, model=model)  # fmt: skip
        f = flips(res["rows"])
        log(f"{label}: {len(res['rows'])} rows, {len(f)} flips, "
            f"{sum(r['status'] == 'needs_judge' for r in res['rows'])} need the judge")  # fmt: skip
        out.append(res)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.rescore_dry", description=__doc__.split("\n\n")[0])
    p.add_argument("--label", action="append", default=[], help="a label of analysis/ (repeatable; default: all)")
    p.add_argument("--analysis-dir", default=str(ROOT / "analysis"))
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--base-rev", default=BASE_REV, help="git revision of the base scorer (default: before R1)")
    p.add_argument("--out", help="write the markdown report here (default: print it)")
    p.add_argument("--json", help="also write every flip and needs-judge row as JSON")
    a = p.parse_args(argv)
    results = run(a.label or None, analysis_dir=Path(a.analysis_dir), runs_dir=Path(a.runs_dir), base_rev=a.base_rev,
                  log=lambda s: print(s, file=sys.stderr))  # fmt: skip
    md = report_md(results, a.base_rev)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
    else:
        print(md)
    if a.json:
        keep = [{"label": res["label"], **r} for res in results for r in res["rows"]
                if r["status"] == "needs_judge" or r in flips(res["rows"])]  # fmt: skip
        Path(a.json).write_text(json.dumps(keep, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
