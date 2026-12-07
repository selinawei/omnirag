"""Offline tests of the OfficeQA builder (eval/bench/officeqa.py) and the ported reward.py: selection rules on
synthetic rows, gold forms, final-answer extraction and OfficeQA's own scoring examples. No access to the gated
dataset is needed."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.bench import officeqa as oq
from eval.bench import officeqa_reward as reward


@pytest.mark.parametrize(("gt", "pred", "tol", "score"), [
    ("123.45", "123.45", 0.01, 1.0),  # the README examples
    ("$7,046,001.98", "$7,046,001.98", 0.0, 1.0),
    ("[Massachusetts, 0.866]", "Massachusetts, with a ratio of 0.866", 0.0, 1.0),
    ("543 million", "The total was 543 million.\nSee table 3.", 0.0, 0.0),  # two lines fail the direct-answer guard
    ("[Massachusetts, 0.866]", "[Massachusetts, 0.866]", 0.0, 1.0),
    ("543 million", "543.1 million", 0.0, 0.0),  # the paper's 0.0% example
    ("543 million", "543.1 million", 0.001, 1.0),
    ("March 1977", "April 1977", 0.0, 0.0),
    ("March 1977", "March 1977", 0.0, 1.0),
    ("12.5", "<FINAL_ANSWER>12.5</FINAL_ANSWER>", 0.0, 1.0),
])  # fmt: skip
def test_reward_port(gt: str, pred: str, tol: float, score: float) -> None:
    assert reward.score_answer(gt, pred, tol) == score


def test_gold_forms() -> None:
    assert oq.value_form("543 million") == {"type": "number", "value": 543, "unit": "million", "rel_tol": 0}
    assert oq.value_form("1.5 billion")["value"] == 1_500_000_000
    assert oq.value_form("12.5%")["unit"] == "%"
    assert oq.value_form("(1,234)")["value"] == -1234
    assert oq.value_form("March 1977") == {"type": "text", "value": "March 1977"}
    g = oq.gold_answer("$23,918,635")
    assert g["reward"] == {"scorer": "officeqa", "ground_truth": "$23,918,635", "tolerance": 0.0,
                           "secondary_tolerance": 0.01}  # fmt: skip


def test_final_answer_and_reward_for_answer() -> None:
    gold = {"answer": oq.gold_answer("543 million")}
    prose = "Adding the two lines gives 543 million in fiscal 2010.\n\n**Answer:** 543 million"
    assert oq.final_answer(prose) == "543 million" and oq.reward_for_answer(prose, gold) == 1.0
    assert oq.reward_for_answer("Answer: 543.1 million", gold) == 0.0
    assert oq.reward_for_answer("Answer: 543.1 million", gold, 0.01) == 1.0
    assert oq.final_answer("x <FINAL_ANSWER>7</FINAL_ANSWER>") == "7"
    assert oq.final_answer("The debt rose [doc:ab12].\nAnswer: 543 million [P3]") == "543 million"


@pytest.mark.parametrize(("answer", "primary", "secondary"), [
    ("Summing the two tables gives 543 million.\n\nAnswer: 543 million", True, True),
    ("Answer: 543.1 million", False, True),  # 0.02 % off: wrong at 0.0 %, right at 1 %
    ("Answer: 560 million", False, False),
    ("Answer: 543 million or 544 million", False, False),  # two numbers fail the direct-answer guard
])  # fmt: skip
def test_score_py_uses_the_officeqa_reward(answer: str, primary: bool, secondary: bool) -> None:
    import yaml

    from eval.score import score_answer

    settings = yaml.safe_load((Path(__file__).resolve().parent.parent / "eval/scoring.yaml").read_text())
    gold = {"id": "officeqa_test-001", "answer": oq.gold_answer("543 million")}
    r = score_answer({"question": "q", "answer": answer}, gold, settings)
    assert (r["correct"], r["correct_secondary"], r["method"]) == (primary, secondary, "officeqa_reward")
    assert score_answer({"question": "q", "answer": "", "abstained": True}, gold, settings)["correct"] is False


def _row(uid: str, files: str, question: str = "What was the total public debt outstanding?", answer: str = "1") -> dict:
    return {"uid": uid, "question": question, "answer": answer, "source_docs": "", "source_files": files,
            "difficulty": "easy"}  # fmt: skip


def test_exclusion_rules() -> None:
    ok = "treasury_bulletin_2010_03.txt"
    assert oq.exclusion(_row("a", ok)) is None
    assert "4 source" in oq.exclusion(_row("a", "; ".join(f"treasury_bulletin_2010_0{m}.txt" for m in range(1, 5))))
    assert "before 1980" in oq.exclusion(_row("a", f"{ok}; treasury_bulletin_1975_06.txt"))
    assert oq.exclusion(_row("a", f"{ok}; treasury_bulletin_1985_06.txt")) is None
    assert oq.exclusion(_row("UID0010", ok)).startswith("audit drop: external value")
    external = _row("a", ok, "Convert the total to euros at the historical exchange rate.")
    assert oq.exclusion(external) is None and oq.audit_flags(external) == ["external-value cue 'exchange rate'"]
    assert "parsed" in oq.exclusion(_row("a", ok), available={"treasury_bulletin_2011_03.txt"})
    assert oq.exclusion(_row("a", ok, answer=" ")) == "empty answer"


def test_selection_is_seeded_and_dev_takes_only_unshared_bulletins(monkeypatch) -> None:
    monkeypatch.setattr(oq, "N_DEV", 3)
    monkeypatch.setattr(oq, "N_TEST", 30)
    rows = [_row(f"q{k:03d}", f"treasury_bulletin_{2000 + k % 8}_03.txt") for k in range(24)]  # shared bulletins
    rows += [_row(f"s{k}", f"treasury_bulletin_2015_{k + 1:02d}.txt") for k in range(5)]  # one question each
    rows.append(_row("old", "treasury_bulletin_1975_03.txt"))
    sel = oq.select(rows)
    assert sel == oq.select(list(reversed(rows)))
    dev_files = {f for r in sel[oq.DEV] for f in oq.source_files(r["source_files"])}
    assert len(sel[oq.DEV]) == 3 and all(r["uid"].startswith("s") for r in sel[oq.DEV])
    assert len(sel[oq.TEST]) == 24 + 2
    assert not any(set(oq.source_files(r["source_files"])) & dev_files for r in sel[oq.TEST])
    assert "old" not in {r["uid"] for s in sel.values() for r in s}


def test_build_without_access_stops_with_instructions(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(oq, "has_access", lambda: False)
    with pytest.raises(RuntimeError, match="request it|Request it"):
        oq.build(tmp_path, tmp_path)


def test_question_keeps_text_and_adds_the_answer_line() -> None:
    q = oq.question_text(_row("a", "treasury_bulletin_2010_03.txt", "What  was X?"))
    assert q.startswith("What was X?") and q.endswith(oq.FORMAT)
    assert oq.corpus_name(["treasury_bulletin_2011_06.txt", "treasury_bulletin_2010_03.txt"]) == \
        "officeqa_2010_03__2011_06"


def test_committed_sets() -> None:
    import json

    from eval.bench.common import check_set

    root = Path(__file__).resolve().parent.parent
    files: dict[str, set[str]] = {}
    for name, n in ((oq.TEST, 75), (oq.DEV, 10)):
        assert check_set(name, oq.BENCH, corpora_dir=None) == []
        gold = [json.loads(x) for x in (root / "eval/gold" / f"{name}.jsonl").read_text().splitlines() if x.strip()]
        assert len(gold) == n and all(g["answer"]["reward"]["scorer"] == "officeqa" for g in gold)
        files[name] = {f for g in gold for f in g["params"]["source_files"]}
        assert all(oq.bulletin_year(f) >= oq.MIN_YEAR for f in files[name])
    assert not files[oq.TEST] & files[oq.DEV]
    used = {g["params"]["source_id"] for name in oq.SETS
            for g in map(json.loads, (root / "eval/gold" / f"{name}.jsonl").read_text().splitlines())}  # fmt: skip
    assert not used & set(oq.AUDIT_DROPS) and "UID0019" in used  # dev-007's rates are printed in its bulletin
