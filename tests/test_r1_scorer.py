"""Scorer fix R1: committed-list scoring and reading tolerances, on real answers of every system (offline).

The fixture `tests/fixtures/r1_list_answers.json` holds answers copied verbatim from `analysis/<label>/raw.json`:
full-read Sonnet/Haiku/Luna/GPT-5 mini, RAGFlow, BM25 and OmniRAG, on the A8 list questions core_easy-24,
core_hard-02, core_hard-03 and core_hard-16 (01_failure_analysis.md §1), plus DataBench list answers.
"""

import json
from pathlib import Path

import pytest

from eval import rescore_dry
from eval.judge import ANSWER_SYSTEM, Judge
from eval.score import (
    ROOT,
    committed_segment,
    contains_phrase,
    load_gold,
    load_scoring,
    number_references,
    primary_tolerance,
    score_answer,
)
from omnirag.config import load_config
from omnirag.llm import FakeTransport, fake_text
from tests.conftest import FIXTURE_CONFIG

S = load_scoring()
FIX = json.loads((Path(__file__).parent / "fixtures" / "r1_list_answers.json").read_text(encoding="utf-8"))
GOLD = load_gold(ROOT)


def out(answer, question="Q?"):
    return {"question": question, "answer": answer, "abstained": False}


def glist(items):
    return {"id": "g", "answer": {"type": "list", "value": list(items)}}


# --- committed id lists on real answers ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", FIX["id_lists"], ids=lambda c: f"{c['label']}-{c['rep']}-{c['qid']}")
def test_real_list_answers_score_the_committed_list(case):
    r = score_answer(out(case["answer"]), glist(case["gold"]), S)
    assert r["method"] == "list_set"
    assert r["correct"] is case["expect_correct"], (case["who"], r["list_found"])
    assert r["list_scope"] == case["expect_scope"]


def test_fixture_covers_every_system_style_and_the_named_questions():
    who = {c["who"].split(" (")[0] for c in FIX["id_lists"]}
    for name in ("Sonnet full-read", "Haiku full-read", "Luna full-read", "GPT-5 mini full-read", "RAGFlow", "BM25",
                 "OmniRAG freeze-7"):  # fmt: skip
        assert name in who
    assert {"core_easy-24", "core_hard-02", "core_hard-03"} <= {c["qid"] for c in FIX["id_lists"]}
    # the flips the fix makes are the ones the failure analysis named: right lead, extra ids in supporting detail
    flips = {(c["who"], c["qid"]) for c in FIX["id_lists"] if c["expect_correct"] and not c["recorded_correct"]}
    assert ("Sonnet full-read", "core_easy-24") in flips and ("OmniRAG freeze-7", "core_hard-02") in flips


def test_supporting_ids_do_not_reduce_precision():
    gold = glist(["EXP-0026", "EXP-0034", "EXP-0063"])
    ans = ("The lines over the cap are EXP-0026, EXP-0034 and EXP-0063.\n\n- The remaining lines (EXP-0017, EXP-0028) "
           "fall below the cap.")  # fmt: skip
    r = score_answer(out(ans), gold, S)
    assert r["correct"] and r["precision"] == 1.0 and r["recall"] == 1.0 and r["list_scope"] == "lead"
    # a wrong committed list stays wrong even when the right ids appear in the detail
    r = score_answer(out("Only EXP-0026 exceeds the cap.\n\n- EXP-0034 and EXP-0063 need FX rates."), gold, S)
    assert not r["correct"] and r["list_found"] == ["EXP-0026"]


def test_intro_sentence_with_a_bullet_or_numbered_list_commits_to_the_list():
    gold = glist(["R-1", "R-2"])
    for ans in ("The runs are:\n\n- R-1\n- R-2\n\nR-3 had an approval.",
                "Two runs qualify:\n1. R-1 (800 h)\n2. R-2 (700 h)\n\nOther runs such as R-3 were approved.",
                "Two runs qualify.\n\n| Run | Hours |\n|---|---|\n| R-1 | 800 |\n| R-2 | 700 |\n\nR-3 was approved."):  # fmt: skip
        r = score_answer(out(ans), gold, S)
        # a short "The runs are:" line reads as a label line, so the answer opens with the list: same ids
        assert r["correct"] and r["list_scope"] in ("list_after_lead", "leading_list"), ans
    # a heading between the lead and the list: the heading-introduced list is the committed answer
    r = score_answer(out("Two runs qualify.\n\n**Runs:**\n- R-1\n- R-2\n\nR-3 was approved."), gold, S)
    assert r["list_scope"] == "heading_list" and r["correct"]
    r = score_answer(out("Two runs qualify.\n\n### Over the threshold\n\n| Run | h |\n|---|---|\n| R-1 | 8 |\n| R-2 | 7 |"),
                     gold, S)  # fmt: skip
    assert r["list_scope"] == "heading_list" and r["correct"]


def test_a_list_split_over_the_first_two_lead_sentences():
    gold = glist(["R-1", "R-2", "R-3"])
    r = score_answer(out("The runs over the threshold are R-1 and R-2. R-3 also qualifies.\n\n- R-9 was approved."),
                     gold, S)  # fmt: skip
    assert r["list_scope"] == "lead" and r["correct"]
    # a second sentence that sets items apart is not part of the list
    gold2 = glist(["R-1", "R-2"])
    for second in ("R-3 fell below the threshold.", "The remaining runs (R-3, R-4) were approved.",
                   "R-3 did not need sign-off."):  # fmt: skip
        r = score_answer(out(f"The runs over the threshold are R-1 and R-2. {second}"), gold2, S)
        assert r["correct"] and r["list_found"] == ["R-1", "R-2"], second


def test_label_answer_wins_and_a_bare_label_reads_what_follows():
    gold = glist(["EXP-1", "EXP-2"])
    r = score_answer(out("1. Policy: cap 100 (EXP-9 is exempt).\n\nFinal answer: EXP-1 and EXP-2."), gold, S)
    assert r["correct"] and r["list_scope"] == "label"
    r = score_answer(out("Notes on EXP-9.\n\n**Answer:**\n\n- EXP-1\n- EXP-2\n\nEXP-9 is exempt."), gold, S)
    assert r["correct"] and r["list_scope"] == "label"


def test_answer_opening_with_lists_split_by_subheadings():
    gold = glist(["R-1", "R-2", "R-3"])
    ans = "- **R-1**: 800 h\n- **R-2**: 700 h\n\n**Archive runs** (`legacy`):\n- **R-3**: 600 h\n\n[sql:abc] [sql:def]"
    r = score_answer(out(ans), gold, S)
    assert r["correct"] and r["list_scope"] == "leading_list"


def test_non_breaking_hyphens_in_ids_are_read():
    r = score_answer(out("The lines over the cap are EXP‑1 and EXP‑2."), glist(["EXP-1", "EXP-2"]), S)
    assert r["correct"]


def test_no_committed_ids_falls_back_to_every_id():
    gold = glist(["EXP-1"])
    r = score_answer(out("The cap was not exceeded.\n\nSee the table.\n\nEXP-1 was close."), gold, S)
    assert r["list_scope"] == "whole" and r["correct"]


@pytest.mark.parametrize("case", FIX["databench"], ids=lambda c: f"{c['label']}-{c['qid']}")
def test_committed_segment_on_real_databench_list_answers(case):
    """The extractor is generic: on DataBench list answers of every system (scored by the judge, not by list_set) the
    committed segment holds the committed items and none of the supporting-detail values."""
    vocab = [str(v) for v in case["gold"]] + case["not_committed"]
    seg, scope = committed_segment(case["answer"], lambda s: any(contains_phrase(s, v) for v in vocab))
    assert scope in ("lead", "list_after_lead")
    named = [str(v) for v in case["gold"] if contains_phrase(case["answer"], str(v))]
    assert named and all(contains_phrase(seg, v) for v in named)
    assert not any(contains_phrase(seg, v) for v in case["not_committed"])


# --- reading tolerance (chart golds) -----------------------------------------------------------------------------
def test_chart_reading_gold_uses_its_own_tolerance_on_the_primary_score():
    easy20, hard13 = GOLD["core_easy-20"], GOLD["core_hard-13"]
    assert primary_tolerance(easy20, S) == (0.02, True, True)
    for gold, ans in ((easy20, "The July spend exceeds the preliminary figure by 272 USD."),
                      (hard13, "The chart exceeds the report by $200.")):  # fmt: skip
        r = score_answer(out(ans), gold, S)
        assert r["correct"] and r["correct_secondary"] and r["reading_tolerance"]
    # an ordinary money gold keeps the strict primary tolerance (0.39 % off: wrong, right at the gold 0.5 %)
    easy03 = GOLD["core_easy-03"]
    assert primary_tolerance(easy03, S) == (0.001, True, False)
    r = score_answer(out("The remaining budget is $856.46."), easy03, S)
    assert r["correct"] is False and r["correct_secondary"] is True and not r["reading_tolerance"]
    # no image evidence, no reading tolerance: the setting names the suffixes
    assert not primary_tolerance(easy20, {**S, "reading_tolerance_evidence": []})[2]
    # an image among the evidence does not widen an ordinary tolerance: the gold itself must carry the wide one
    ordinary = {"id": "x", "answer": {"type": "number", "value": 200.36, "unit": "USD", "rel_tol": 0.005},
                "evidence": [{"file": "charts/spend.png"}, {"file": "reports/q3.docx"}]}  # fmt: skip
    assert primary_tolerance(ordinary, S) == (0.001, True, False)
    assert score_answer(out("The difference is $200."), ordinary, S)["correct"] is False


def test_reading_tolerance_applies_to_exactly_the_chart_golds():
    """core_hard-13 and core_hard-19 (and every A7 gold): chart value minus the report's preliminary figure; the docx
    evidence holds the whole-thousand report figure only, the chart value comes from the image."""
    hits = sorted(g for g, rec in GOLD.items() if rec["answer"]["type"] == "number" and primary_tolerance(rec, S)[2])
    assert {"core_hard-13", "core_hard-19", "core_easy-20"} <= set(hits)
    assert all(GOLD[g].get("template") == "A7" and GOLD[g]["answer"]["rel_tol"] == 0.02 for g in hits)
    assert len(hits) == sum(1 for rec in GOLD.values() if rec.get("template") == "A7")


def judge_seeing(tmp_path, scores):
    """A judge on a fake transport: replies with `scores` in order (the last repeats); records the user messages."""
    seen: list[str] = []

    def script(ep, payload):
        seen.append(payload["messages"][-1]["content"])
        return fake_text(json.dumps({"score": scores[min(len(seen), len(scores)) - 1], "reason": "r"}))

    cfg = load_config(FIXTURE_CONFIG)
    return Judge(cfg, tmp_path / "J", S, transport=FakeTransport(script)), seen


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


def test_judge_reference_states_the_primary_tolerance(tmp_path):
    hedge = "It is either $200 or $2,200 depending on the reading."
    # chart gold: one call, the gold's 2 % (the reference is unchanged, so the judge cache still holds it)
    j, seen = judge_seeing(tmp_path / "a", [1.0])
    r = score_answer(out(hedge), GOLD["core_hard-13"], S, j)
    assert r["method"] == "number_ambiguous" and r["correct"] and len(seen) == 1
    assert "(relative tolerance 0.02)" in seen[0]
    # ordinary money gold: the secondary call (gold 0.5 %) first, then the primary call (strict 0.1 %)
    j, seen = judge_seeing(tmp_path / "b", [1.0, 0.0])
    r = score_answer(out("Either $856.46 or $850.00."), GOLD["core_easy-03"], S, j)
    assert len(seen) == 2 and "(relative tolerance 0.005)" in seen[0] and "(relative tolerance 0.001)" in seen[1]
    assert r["correct"] is False and r["correct_secondary"] is True
    assert number_references(GOLD["core_hard-13"], S)[0] == number_references(GOLD["core_hard-13"], S)[1]


# --- the dry-run rescoring tool ----------------------------------------------------------------------------------
def test_cache_judge_answers_only_from_the_cache(tmp_path):
    cj = rescore_dry.CacheJudge(tmp_path, "m", 0.0)
    g = cj.grade_answer("Q", "ref", "ans")
    assert g["score"] is None and cj.misses == 1 and cj.requests == [("grade", "Q", "ref", "ans", "")]
    msgs = [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": "Question: Q\n\nReference answer: ref\n\nAnswer to grade:\nans"},
    ]
    (tmp_path / f"{cj._key(msgs)}.json").write_text(json.dumps({"content": '{"score": 1, "reason": "ok"}'}))
    cj.reset()
    assert cj.grade_answer("Q", "ref", "ans")["score"] == 1.0 and cj.misses == 0
    assert not list(tmp_path.glob("*.tmp"))  # never writes


def test_compare_statuses():
    base = {"correct": False}
    # deterministic new verdict
    assert rescore_dry.compare(base, [], "det", {"correct": True}, [], "det", False) == (False, True, "det")
    # same judge request: unchanged even when the cache misses (the recorded verdict stands)
    req = [("grade", "q", "r", "a", "")]
    assert rescore_dry.compare(base, req, "miss", {"correct": None}, req, "miss", True) == (
        True,
        True,
        "same_judge_request",
    )
    # a new request not in the cache: needs the judge, never guessed
    assert rescore_dry.compare(base, req, "cached", {"correct": None}, req + [("x",)], "miss", False)[2] == \
        "needs_judge"  # fmt: skip


def test_dry_run_on_a_toy_label(tmp_path):
    try:
        base = rescore_dry.load_base_scorer()
    except Exception:  # noqa: BLE001 - a checkout without the base revision
        pytest.skip("base revision not available")
    label = "L"
    ans = ("The conference registrations over the cap are EXP-0043, EXP-0047, and EXP-0057.\n\n- The remaining "
           "registrations (EXP-0038 and EXP-0042) fell below the cap.")  # fmt: skip
    rec = {"qid": "core_hard-02", "system": "fullread", "rep": 1, "question": "Which?", "answer": ans,
           "abstained": False, "error": None}  # fmt: skip
    raw = {"records": [{**rec, "correct": False, "draft_correct": None}]}
    (tmp_path / "analysis" / label).mkdir(parents=True)
    (tmp_path / "analysis" / label / "raw.json").write_text(json.dumps(raw))
    d = tmp_path / "runs" / label / "fullread" / "1"
    d.mkdir(parents=True)
    (d / "core_hard-02.json").write_text(json.dumps(rec))
    res = rescore_dry.rescore_label(label, analysis_dir=tmp_path / "analysis", runs_dir=tmp_path / "runs", gold=GOLD,
                                    settings=S, base=base, questions={}, model="m")  # fmt: skip
    f = rescore_dry.flips(res["rows"])
    assert len(f) == 1 and f[0]["kind"] == "final" and rescore_dry.direction(f[0]) == "wrong->right"
    md = rescore_dry.report_md([res], "BASE")
    assert "| L | fullread | 1 | 0 | 0 | 0 | 0 |" in md and "core_hard-02" in md
