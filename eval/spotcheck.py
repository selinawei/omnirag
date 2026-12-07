"""Human spot-check of the claim judge.

    python -m eval.spotcheck --label L            # writes analysis/<label>/spotcheck.csv (+ spotcheck_key.csv)
    python -m eval.spotcheck --label L --score    # reads the two annotators' columns, prints kappa and agreement

The sheet carries the claim and the rendered cited evidence only; the judge's verdicts and the system that wrote each
claim are in the separate key file, so annotators see neither. Sample: every claim the judge flagged `not_supported` (a random subset if there are more
than the sample size), filled up with randomly drawn `supported` claims; the seed is in `eval/scoring.yaml`.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from eval.score import ROOT, load_scoring
from eval.stats import cohen_kappa

LABELS = ("supported", "not_supported")
SHEET = ["id", "qid", "claim", "cited_evidence", "annotator_a", "annotator_b"]  # blinded: no system, no verdict
KEY = ["id", "system", "judge_verdict", "verification_status", "judge_quote"]


def sample_claims(records: list[dict], size: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pool = [{**c, "system": x["system"], "rep": x["rep"]} for x in records for c in x["cited"]
            if c["verdict"] in LABELS]  # fmt: skip
    pool.sort(key=lambda c: (c["system"], c["rep"], str(c["qid"]), c["text"]))  # deterministic before sampling
    seen: set[tuple] = set()  # the same claim in several repeats is one item: keep the first repeat
    unique = []
    for c in pool:
        key = (c["system"], str(c["qid"]), c["text"], c["evidence_text"])
        if key not in seen:
            seen.add(key)
            unique.append(c)
    pool = unique
    flagged = [c for c in pool if c["verdict"] == "not_supported"]
    ok = [c for c in pool if c["verdict"] == "supported"]
    take = rng.sample(flagged, size) if len(flagged) > size else list(flagged)
    take += rng.sample(ok, min(size - len(take), len(ok)))
    rng.shuffle(take)
    return take


def write_sheet(label: str, *, out_dir: Path | None = None, settings: dict | None = None, root: Path = ROOT) -> Path:
    settings = settings or load_scoring()
    out = Path(out_dir) if out_dir else root / "analysis" / label
    raw = json.loads((out / "raw.json").read_text(encoding="utf-8"))
    sp = settings["spotcheck"]
    rows = sample_claims(raw["records"], int(sp["size"]), int(sp["seed"]))
    with (out / "spotcheck.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(SHEET)
        for i, c in enumerate(rows, 1):
            w.writerow([i, c["qid"], c["text"], c["evidence_text"], "", ""])
    with (out / "spotcheck_key.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(KEY)
        for i, c in enumerate(rows, 1):
            w.writerow([i, c["system"], c["verdict"], c["status"], c["quote"]])
    return out / "spotcheck.csv"


def _norm(v: str) -> str:
    v = (v or "").strip().lower().replace(" ", "_").replace("-", "_")
    return {"s": "supported", "y": "supported", "n": "not_supported", "ns": "not_supported"}.get(v, v)


def score_sheet(label: str, *, out_dir: Path | None = None, root: Path = ROOT) -> dict:
    out = Path(out_dir) if out_dir else root / "analysis" / label
    sheet = list(csv.DictReader((out / "spotcheck.csv").open(encoding="utf-8")))
    key_rows = list(csv.DictReader((out / "spotcheck_key.csv").open(encoding="utf-8")))
    key = {r["id"]: r["judge_verdict"] for r in key_rows}
    rows = [(_norm(r["annotator_a"]), _norm(r["annotator_b"]), key[r["id"]]) for r in sheet]
    done = [x for x in rows if x[0] in LABELS and x[1] in LABELS]
    a, b, j = [x[0] for x in done], [x[1] for x in done], [x[2] for x in done]
    consensus = [(x[0], x[2]) for x in done if x[0] == x[1]]

    def agree(p: list, q: list) -> float | None:
        return sum(1 for u, v in zip(p, q) if u == v) / len(p) if p else None

    def stratum(items: list[tuple]) -> dict:
        return {"n": len(items), "judge_agreement_with_consensus": agree([c[0] for c in items], [c[1] for c in items])}

    by_verdict = {v: stratum([c for c in consensus if c[1] == v]) for v in LABELS}
    systems = {r["id"]: r.get("system", "") for r in key_rows}
    by_system = {sy: stratum([(_norm(x["annotator_a"]), key[x["id"]]) for x in sheet if systems[x["id"]] == sy
                              and _norm(x["annotator_a"]) == _norm(x["annotator_b"]) in LABELS])
                 for sy in sorted(set(systems.values()))}  # fmt: skip
    return {
        "by_judge_verdict": by_verdict, "by_system": by_system, "sampled": len(rows), "annotated_by_both": len(done),
        "annotator_agreement": agree(a, b), "kappa_annotators": cohen_kappa(a, b) if done else None,
        "judge_agreement_with_a": agree(a, j), "judge_agreement_with_b": agree(b, j),
        "kappa_judge_a": cohen_kappa(a, j) if done else None, "kappa_judge_b": cohen_kappa(b, j) if done else None,
        "annotators_agree_n": len(consensus),
        "judge_agreement_with_consensus": agree([c[0] for c in consensus], [c[1] for c in consensus]),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.spotcheck")
    p.add_argument("--label", required=True)
    p.add_argument("--score", action="store_true")
    a = p.parse_args(argv)
    if a.score:
        print(json.dumps(score_sheet(a.label), indent=1))
    else:
        print(write_sheet(a.label))
    return 0


if __name__ == "__main__":
    sys.exit(main())
