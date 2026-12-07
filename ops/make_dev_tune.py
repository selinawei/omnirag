"""Tuning questions for the round-6 fixes (RUNS.md "Round 6"): a fresh draw of questions on the dev world.

The questions come from the generator's own templates on the dev world (seed 303, the corpus `dev` that is already
ingested), from a separate sampling stream (the set name `dev_tune` seeds it), so none of them is a test question and
none repeats a dev question. They carry `corpus: dev`, so they run on the existing dev index. The unanswerable
templates are drawn more often than in `dev` because the fixes target abstention.

    uv run python ops/make_dev_tune.py      # writes eval/data/questions/dev_tune.jsonl and eval/gold/dev_tune.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

from eval.corpus_gen.questions import QuestionSet, set_records, to_jsonl
from eval.corpus_gen.world import build_world

ROOT = Path(__file__).resolve().parent.parent
QSET = QuestionSet("dev_tune", 303, "hard", 16, {"U1": 4, "U2": 3, "U3": 4}, "mixed", 1)


def main() -> None:
    world = build_world(QSET.seed, QSET.difficulty)
    questions, gold = set_records(world, QSET)
    dev_texts = {json.loads(l)["question"] for l in (ROOT / "eval/data/questions/dev.jsonl").read_text().splitlines() if l}
    keep = [i for i, q in enumerate(questions) if q["question"] not in dev_texts]
    questions = [dict(questions[i], corpus="dev") for i in keep]
    gold = [gold[i] for i in keep]
    (ROOT / "eval/data/questions/dev_tune.jsonl").write_text(to_jsonl(questions), encoding="utf-8")
    (ROOT / "eval/gold/dev_tune.jsonl").write_text(to_jsonl(gold), encoding="utf-8")
    print(f"{len(questions)} questions ({len(set_records(world, QSET)[0]) - len(questions)} dropped as repeats of dev)")


if __name__ == "__main__":
    main()
