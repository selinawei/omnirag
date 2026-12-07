"""Offline tests of the public dev samples (eval/public/devsamples.py): the committed tatqa_dev / chartqa_dev sets
are well formed, one corpus per question, and share no excerpt or chart with core_public / dev_public."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.public import devsamples as ds

ROOT = Path(__file__).resolve().parent.parent


def _read(kind: str, name: str) -> list[dict]:
    d = "eval/data/questions" if kind == "q" else "eval/gold"
    return [json.loads(x) for x in (ROOT / d / f"{name}.jsonl").read_text().splitlines() if x.strip()]


def test_committed_sets_are_well_formed() -> None:
    assert ds.check(corpora_dir=None) == []
    assert len(_read("q", ds.TATQA_SET)) == ds.N_TATQA and len(_read("q", ds.CHARTQA_SET)) == ds.N_CHARTQA


@pytest.mark.parametrize(("set_name", "dataset", "key", "split"), [
    (ds.TATQA_SET, "tatqa", "context_uid", "dev"), (ds.CHARTQA_SET, "chartqa", "imgname", "val_human")])  # fmt: skip
def test_one_corpus_per_question_and_disjoint_from_public_sets(set_name, dataset, key, split) -> None:
    questions, gold = _read("q", set_name), _read("g", set_name)
    corpora = [q["corpus"] for q in questions]
    assert len(set(corpora)) == len(corpora) and all(c.startswith(f"public_{dataset}_") for c in corpora)
    assert all(g["template"] == dataset and g["params"]["split"] == split for g in gold)
    assert all(g["answer"]["type"] == "number" for g in gold)
    assert not {g["params"][key] for g in gold} & ds.used()[dataset]


def test_corpus_names() -> None:
    assert ds.chartqa_corpus("multi_col_892.png") == "public_chartqa_multi_col_892"
    assert ds.tatqa_corpus({"table": {"uid": "5edfd497-aaaa"}}) == "public_tatqa_5edfd497"
