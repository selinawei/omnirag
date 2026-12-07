"""Offline tests of the added benchmarks (eval/bench): OOLONG conversion, DataBench gold, set writing and checks,
the committed set files, and the scorer's absolute tolerance."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from eval.bench import databench, oolong
from eval.bench.common import BenchItem, check_set, write_manifest, write_set
from eval.score import score_answer

ROOT = Path(__file__).resolve().parent.parent

CONTEXT = """The following lines contain 3 sentences, one per line. Each sentence makes a single claim.

Date: Oct 29, 2022 || User: 70347 || Instance: A claim, with a comma || Label: False
Date: Jul 18, 2023 || User: 82097 || Instance: Another "quoted" claim || Label: True
Date: Jul 19, 2023 || User: 70347 || Instance: Third || Label: True
Recall: the preceding lines contain 3 sentences."""


def test_oolong_context_to_csv_keeps_every_record() -> None:
    records, description = oolong.parse_context(CONTEXT)
    assert [r["User"] for r in records] == ["70347", "82097", "70347"]
    assert description.startswith("The following lines contain 3") and description.endswith("contain 3 sentences.")
    back = list(csv.DictReader(io.StringIO(oolong.records_csv(records))))
    assert back == records


def test_oolong_unparsed_record_line_raises() -> None:
    with pytest.raises(ValueError):
        oolong.parse_context("Date: Oct 29, 2022 || User: x || Instance: y")


def test_oolong_gold_answers() -> None:
    assert oolong.gold_answer("ANSWER_TYPE.NUMERIC", "[1366]") == {"type": "number", "value": 1366, "unit": "",
                                                                    "rel_tol": 0}  # fmt: skip
    assert oolong.gold_answer("ANSWER_TYPE.LABEL", "['True']") == {"type": "text", "value": "True"}
    tie = oolong.gold_answer("ANSWER_TYPE.LABEL", "['incorrect', 'correct']")
    assert tie == {"type": "text", "value": "incorrect", "aliases": ["correct"]}
    assert oolong.gold_answer("ANSWER_TYPE.USER", "[45152]")["value"] == "45152"
    assert oolong.gold_answer("ANSWER_TYPE.COMPARISON", "['less common than']")["value"] == "less common than"
    d = oolong.gold_answer("ANSWER_TYPE.DATE", "[datetime.date(2023, 1, 3)]")
    assert d["value"] == "01/03/2023" and "2023-01-03" in d["aliases"] and "January 3, 2023" in d["aliases"]
    m = oolong.gold_answer("ANSWER_TYPE.MONTH_YEAR", "['February 2022']")
    assert m["value"] == "February 2022" and "2022-02" in m["aliases"]
    with pytest.raises(ValueError):
        oolong.gold_answer("ANSWER_TYPE.NUMERIC", "[1, 2]")


def test_oolong_question_rewrite() -> None:
    q = "In the above data, which user is represented most often? Give your final answer in the form 'User: [X]'."
    assert oolong.rewrite_question(q).startswith("In the data, which user")
    assert oolong.rewrite_question("Is it in the above data?") == "Is it in the data?"


def test_databench_gold_answers() -> None:
    assert databench.gold_answer("boolean", "True") == {"type": "text", "value": "True", "aliases": ["yes"]}
    assert databench.gold_answer("boolean", "false")["aliases"] == ["no"]
    assert databench.gold_answer("category", "'US Airways'")["value"] == "US Airways"
    n = databench.gold_answer("number", "36.92")
    assert n["value"] == 36.92 and n["abs_tol"] == databench.NUMBER_ABS_TOL
    assert databench.gold_answer("list[category]", "[Andre Drummond, Nikola Vucevic]")["value"] == [
        "Andre Drummond", "Nikola Vucevic"]  # fmt: skip
    assert databench.gold_answer("list[category]", "['Private', 'Govt_job']")["value"] == ["Private", "Govt_job"]
    assert databench.gold_answer("list[number]", "[1.0, 2.5]")["value"] == ["1", "2.5"]
    assert databench.gold_answer("list[number]", "[1.0]")["committed_list"] is True
    with pytest.raises(databench.NullItem):
        databench.gold_answer("list[category]", "['', 'Los Angeles']")


def _item(corpus: str, value: float = 3) -> BenchItem:
    return BenchItem(corpus=corpus, question="How many?", answer={"type": "number", "value": value, "unit": "",
                     "rel_tol": 0}, note="n", params={"source_id": "x"}, template="toy", difficulty="small")  # fmt: skip


def test_write_and_check_set(tmp_path: Path) -> None:
    corpora = tmp_path / "corpora"
    (corpora / "toy_a" / "files").mkdir(parents=True)
    (corpora / "toy_a" / "files" / "t.csv").write_text("a\n1\n")
    write_manifest(corpora / "toy_a", "toy_a", "toy", {"license": "test"})
    write_set("bench_toy", [_item("toy_a"), _item("toy_a", 4)], tmp_path / "q", tmp_path / "g")
    assert check_set("bench_toy", "toy", tmp_path / "q", tmp_path / "g", corpora) == []
    first = json.loads((tmp_path / "q" / "bench_toy.jsonl").read_text().splitlines()[0])
    assert first == {"id": "bench_toy-001", "set": "bench_toy", "corpus": "toy_a", "question": "How many?"}
    (corpora / "toy_a" / "files" / "t.csv").write_text("a\n2\n")  # tampered after the manifest
    assert any("sha256" in p for p in check_set("bench_toy", "toy", tmp_path / "q", tmp_path / "g", corpora))
    write_set("bench_toy", [_item("toy_missing")], tmp_path / "q", tmp_path / "g")
    assert any("not built" in p for p in check_set("bench_toy", "toy", tmp_path / "q", tmp_path / "g", corpora))


@pytest.mark.parametrize("mod", [oolong, databench])
def test_committed_sets_are_consistent(mod) -> None:
    assert check_set(mod.SET_NAME, mod.BENCH, corpora_dir=None) == []
    questions = [
        json.loads(x) for x in (ROOT / "eval/data/questions" / f"{mod.SET_NAME}.jsonl").read_text().splitlines()
    ]
    gold_text = (ROOT / "eval/gold" / f"{mod.SET_NAME}.jsonl").read_text()
    assert len(questions) == (150 if mod is oolong else 195)
    assert all(q["corpus"].startswith(mod.BENCH + "_") for q in questions)
    assert "answer" not in json.dumps(questions[0]).lower().split('"question"')[0]  # gold stays out of questions
    assert gold_text.count('"template": "' + mod.BENCH + '"') == len(questions)


SETTINGS_KEYS = ("strict_money_rel_tol",)


def _settings() -> dict:
    import yaml

    return yaml.safe_load((ROOT / "eval/scoring.yaml").read_text())


@pytest.mark.parametrize(("answer", "ok"), [("The average age is 36.92.", True), ("About 36.924 years.", True),
                                            ("It is 36.9.", False), ("36.93", False)])  # fmt: skip
def test_abs_tol_number(answer: str, ok: bool) -> None:
    gold = {"id": "x", "answer": {"type": "number", "value": 36.92, "unit": "", "rel_tol": 0, "abs_tol": 0.005}}
    out = score_answer({"question": "What is the average age?", "answer": answer}, gold, _settings())
    assert out["correct"] is ok


def test_without_abs_tol_scoring_is_unchanged() -> None:
    gold = {"id": "x", "answer": {"type": "number", "value": 36.92, "unit": "", "rel_tol": 0}}
    out = score_answer({"question": "What is the average age?", "answer": "About 36.924 years."}, gold, _settings())
    assert out["correct"] is False


def _seen_judge(tmp_path: Path, seen: list) -> object:
    from eval.judge import Judge
    from omnirag.config import load_config
    from omnirag.llm import FakeTransport, fake_text

    def script(ep, payload):
        seen.append(payload["messages"][-1]["content"])
        return fake_text(json.dumps({"score": 1, "reason": "r"}))

    return Judge(load_config(ROOT / "tests" / "fixtures" / "config.yaml"), tmp_path / "J", _settings(),
                 transport=FakeTransport(script))  # fmt: skip


def test_judge_sees_the_other_accepted_answers_and_the_committed_list_rule(tmp_path: Path) -> None:
    seen: list = []
    judge = _seen_judge(tmp_path, seen)
    tie = {"id": "x", "answer": oolong.gold_answer("ANSWER_TYPE.LABEL", "['incorrect', 'correct']")}
    long = "Counting every record, the label that appears most often in the data is correct, with 41 of them."
    assert score_answer({"question": "Which label is most common?", "answer": long}, tie, _settings(), judge)["correct"]
    assert "Reference answer: incorrect (also accepted: correct)" in seen[-1]
    lst = {"id": "y", "answer": databench.gold_answer("list[category]", "['a', 'b']")}
    score_answer({"question": "Which two?", "answer": "a and b; c is third."}, lst, _settings(), judge)
    assert "Rule: Grade only the list the answer gives" in seen[-1]
    plain = {"id": "z", "answer": {"type": "list", "value": ["a", "b"]}}
    score_answer({"question": "Which two?", "answer": "a and b; c is third."}, plain, _settings(), judge)
    assert "Rule:" not in seen[-1]  # lists without the flag keep the strict rule only
