"""Scoring, judge, statistics, reports and spot-check (offline: fake LLM transport, toy runs and toy gold)."""

import csv
import hashlib
import json
import math

import pytest

from eval import figures, report, spotcheck
from eval.judge import Judge, parse_json_object
from eval.score import (
    ROOT,
    extract_numbers,
    load_gold,
    load_scoring,
    score_answer,
    score_label,
)
from eval.stats import bootstrap_diff, bootstrap_mean, cohen_kappa, mcnemar_exact, run_variance, wilson
from omnirag.config import load_config
from omnirag.llm import FakeTransport, fake_text
from tests.conftest import FIXTURE_CONFIG

S = load_scoring()


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


@pytest.fixture
def config():
    return load_config(FIXTURE_CONFIG)


def gnum(value, unit="", tol=0.005):
    return {"id": "g", "answer": {"type": "number", "value": value, "unit": unit, "rel_tol": tol}}


def out(answer, **kw):
    return {"question": "Q?", "answer": answer, "abstained": False, **kw}


# --- numbers ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "value", "mult"),
    [("$1.2B", 1.2, 1e9), ("1,234.5", 1234.5, 1.0), ("12.5%", 12.5, 1.0), ("USD 4,935k", 4935.0, 1e3),
     ("-$187,739", -187739.0, 1.0), ("2026-04", 2026.0, 1.0), ("about 273 million", 273.0, 1e6)],
)  # fmt: skip
def test_extract_numbers(text, value, mult):
    first = extract_numbers(text)[0]
    assert (first["value"], first["mult"]) == (value, mult)
    if text == "12.5%":
        assert first["percent"]
    if text == "2026-04":
        assert [c["value"] for c in extract_numbers(text)] == [2026.0, 4.0]  # the dash is not a minus


def test_unit_normalised_number_matching():
    assert score_answer(out("Total is $4.935 million."), gnum(4935, "USD k"), S)["correct"]
    assert score_answer(out("USD 4,935k"), gnum(4935, "USD k"), S)["correct"]
    assert score_answer(out("4935"), gnum(4935, "USD k"), S)["correct"]
    assert score_answer(out("The share is 12.5%"), gnum(12.5, "percent", 0.01), S)["correct"]
    assert score_answer(out("About 273 million [row:t:1]"), gnum(273, "million", 0.01), S)["correct"]
    assert score_answer(out("$1.2B"), gnum(1200, "USD million", 0.01), S)["correct"]
    assert not score_answer(out("The total is 13.0"), gnum(12.5, "percent", 0.01), S)["correct"]
    assert score_answer(out("-187,739"), gnum(-187739, "", 0.01), S)["correct"]
    assert not score_answer(out("187,739"), gnum(-187739, "", 0.01), S)["correct"]


def test_counts_are_exact_and_short_suffix_is_not_a_scale_for_physical_units():
    assert score_answer(out("3 runs"), gnum(3, "runs", 0), S)["correct"]
    assert not score_answer(out("4 runs"), gnum(3, "runs", 0), S)["correct"]
    assert score_answer(out("The route was 4.5 m long"), gnum(4.5, "m", 0.01), S)["correct"]  # "m" is metres here


def test_citations_and_ids_do_not_leak_numbers():
    r = score_answer(out("The total is 12 [row:t_1:3507]. Run R-00698."), gnum(3507, "", 0), S)
    assert not r["correct"]


def test_lead_sentence_decides_when_it_has_numbers():
    ans = "The total is 10.\nEarlier I computed 99 and 5."
    assert score_answer(out(ans), gnum(10, "", 0), S)["correct"]
    assert not score_answer(out(ans), gnum(99, "", 0), S)["correct"]
    assert score_answer(out("Computed as follows\n- 99 rows"), gnum(99, "", 0), S)["correct"]  # no number in the lead


def test_money_strict_primary_and_gold_tolerance_secondary():
    gold = gnum(11685.48, "USD", 0.005)
    r = score_answer(out("$11,710"), gold, S)  # 0.21% off
    assert r["money"] and r["correct"] is False and r["correct_secondary"] is True
    r = score_answer(out("$11,686"), gold, S)
    assert r["correct"] and r["correct_secondary"]
    non_money = score_answer(out("12.55"), gnum(12.5, "ratio", 0.005), S)  # 0.4% off: gold tolerance for both
    assert not non_money["money"] and non_money["correct"] and non_money["correct_secondary"]


def test_strict_tolerance_comes_from_the_settings_file():
    assert S["strict_money_rel_tol"] == 0.001 and "USD" in S["money_units"]
    loose = {**S, "strict_money_rel_tol": 0.01}
    assert score_answer(out("$11,710"), gnum(11685.48, "USD", 0.005), loose)["correct"]


# --- text, list, abstain ----------------------------------------------------------------------------------------
def test_text_match_aliases_and_judge_fallback(config):
    gold = {"id": "g", "answer": {"type": "text", "value": "Rafael Duarte", "aliases": ["Rafael"]}}
    assert score_answer(out("It was Rafael Duarte."), gold, S)["method"] == "text_match"
    assert score_answer(out("Rafael sent it"), gold, S)["correct"]
    assert not score_answer(out("Someone else"), gold, S)["correct"]  # no judge: not matched is wrong


def test_list_scoring_sets_and_text_lists():
    gold = {"id": "g", "answer": {"type": "list", "value": ["EXP-0026", "EXP-0034"]}}
    assert score_answer(out("EXP-0026 and EXP-0034"), gold, S)["correct"]
    r = score_answer(out("EXP-0026, EXP-0034 and EXP-0099"), gold, S)
    assert not r["correct"] and r["recall"] == 1.0 and r["precision"] == pytest.approx(2 / 3)
    r = score_answer(out("EXP-0026"), gold, S)
    assert not r["correct"] and r["recall"] == 0.5 and r["precision"] == 1.0
    tg = {"id": "g", "answer": {"type": "list", "value": ["Flight", "Gliding"]}}
    assert score_answer(out("Flight and gliding"), tg, S)["correct"]  # no judge: recall decides


def test_abstention_matrix():
    abst = {"id": "g", "answer": {"type": "abstain", "reason": "not_in_data"}}
    r = score_answer(out("Cannot determine", abstained=True, abstain_reason="out_of_range"), abst, S)
    assert r["correct"] and r["reason_match"] is False
    assert score_answer(out("Cannot determine", abstained=True, abstain_reason="not_in_data"), abst, S)["reason_match"]
    assert not score_answer(out("It is 5"), abst, S)["correct"]
    num = gnum(5, "", 0)
    assert not score_answer(out("Cannot determine", abstained=True), num, S)["correct"]
    assert score_answer(out("Cannot determine", abstained=True), num, S)["method"] == "abstained_on_answerable"
    assert not score_answer({"question": "Q", "answer": "", "error": "boom"}, abst, S)["correct"]


def test_conflict_gold_accepts_flagged_conflict_via_judge(config, tmp_path):
    gold = {"id": "g", "note": "start 2025-08-02 (wiki) vs 2025-08-23 (report)",
            "answer": {"type": "abstain", "reason": "conflict"}}  # fmt: skip
    seen = []

    def script(ep, payload):
        seen.append(payload["messages"][-1]["content"])
        ok = "2025-08-02" in seen[-1] and "2025-08-23" in payload["messages"][-1]["content"]
        return fake_text(json.dumps({"flags_conflict": True, "reports_both_values": ok, "reason": "r"}))

    judge = Judge(config, tmp_path / "L", S, transport=FakeTransport(script))
    both = out("The wiki says 2025-08-02 but the report says 2025-08-23: they conflict.")
    r = score_answer(both, gold, S, judge)
    assert r["correct"] and r["conflict_flagged"] and r["method"] == "conflict_judge"
    # the judge's note holds the conflict values, so an answer that names only one value is graded by the judge too
    assert "Conflict note" in seen[0]
    r2 = score_answer(out("It is 2025-08-02"), gold, S, None)
    assert not r2["correct"]  # no judge, not abstained


# --- judge --------------------------------------------------------------------------------------------------------
def test_parse_json_object_variants():
    assert parse_json_object('```json\n{"score": 1}\n```') == {"score": 1}
    assert parse_json_object('Sure. {"score": 0.5, "reason": "x"} done') == {"score": 0.5, "reason": "x"}
    assert parse_json_object("nope") is None and parse_json_object(None) is None


def test_judge_retries_malformed_json_then_succeeds_and_caches(config, tmp_path):
    t = FakeTransport([fake_text("not json"), fake_text('{"score": 7}'), fake_text('{"score": 0.5, "reason": "ok"}')])
    judge = Judge(config, tmp_path / "L", S, transport=t)
    g = judge.grade_answer("Q?", "ref", "ans")
    assert g["score"] == 0.5 and len(t.calls) == 3 and judge.stats["malformed"] == 2
    assert all(c["temperature"] == 0 for c in t.calls)
    # the valid reply is cached under the first prompt too: a re-run is free and makes no call
    again = Judge(config, tmp_path / "L", S, transport=FakeTransport([]))
    assert again.grade_answer("Q?", "ref", "ans")["score"] == 0.5
    assert again.stats["calls"] == 0 and again.stats["cache_hits"] == 1
    assert list((tmp_path / "L" / "judge_cache").glob("*.json"))
    assert (tmp_path / "L" / "judge" / "trace.jsonl").exists()  # traced


def test_judge_gives_up_after_retries(config, tmp_path):
    judge = Judge(config, tmp_path / "L", S, transport=FakeTransport(lambda e, p: fake_text("garbage")))
    assert judge.grade_answer("Q", "r", "a")["score"] is None
    assert judge.claim_support("c", "e")["verdict"] == "error"


def test_claim_judge_never_sees_gold_and_counts_cost(config, tmp_path):
    seen = []

    def script(ep, payload):
        seen.append(json.dumps(payload["messages"]))
        return fake_text(
            '{"verdict": "not_supported", "quote": ""}', usage={"prompt_tokens": 10, "completion_tokens": 2}
        )

    judge = Judge(config, tmp_path / "L", S, transport=FakeTransport(script))
    j = judge.claim_support("Total is 5", "row 1: total=4")
    assert j["verdict"] == "not_supported" and "Reference" not in seen[0] and "gold" not in seen[0].lower()
    assert judge.stats["calls"] == 1


# --- statistics ------------------------------------------------------------------------------------------------
def test_wilson_known_values():
    lo, hi = wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)
    assert wilson(0, 0) == (0.0, 1.0)
    lo, hi = wilson(81, 263)  # textbook example
    assert lo == pytest.approx(0.2553, abs=1e-3) and hi == pytest.approx(0.3662, abs=1e-3)


def test_mcnemar_exact_known_values():
    a = [True] * 8 + [False] * 2 + [True] * 10
    b = [False] * 8 + [True] * 2 + [True] * 10
    r = mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"]) == (8, 2) and r["p"] == pytest.approx(0.109375)
    assert mcnemar_exact([True] * 5, [False] * 5)["p"] == pytest.approx(0.0625)
    assert mcnemar_exact([True, False], [True, False])["p"] == 1.0
    assert mcnemar_exact([True] * 10 + [False], [False] * 10 + [True])["p"] == pytest.approx(0.01171875 * 1.0, abs=0.01)


def test_bootstrap_is_seeded_and_paired():
    a, b = [1, 1, 1, 0, 1, 1, 0, 1], [0, 1, 0, 0, 1, 0, 0, 1]
    d1 = bootstrap_diff(a, b, resamples=2000, seed=7)
    assert d1 == bootstrap_diff(a, b, resamples=2000, seed=7) and d1[0] == pytest.approx(0.375)
    assert d1[1] <= d1[0] <= d1[2] and d1[1] > -0.1
    m, lo, hi = bootstrap_mean([1, 0, 1, 1], resamples=1000, seed=1)
    assert m == 0.75 and 0 < lo <= m <= hi <= 1
    with pytest.raises(ValueError):
        bootstrap_diff([1], [1, 0])
    assert math.isnan(bootstrap_diff([], [])[0])


def test_kappa_and_run_variance():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert cohen_kappa(list("aabb"), list("abab")) == pytest.approx(0.0)
    assert cohen_kappa(list("aaab"), list("aaba")) == pytest.approx(-0.3333, abs=1e-3)
    v = run_variance([0.5, 0.7, 0.6])
    assert v["mean"] == pytest.approx(0.6) and v["sd"] == pytest.approx(0.1)


# --- gold access ------------------------------------------------------------------------------------------------
def test_real_gold_loads_with_extra_keys_and_scores_every_type():
    gold = load_gold(ROOT)
    records = sum(1 for p in (ROOT / "eval" / "gold").glob("*.jsonl") for x in p.read_text().splitlines() if x.strip())
    assert len(gold) == records >= 172 + 26 + 345  # ids unique across files; generated + dev_tune + bench sets
    assert {"format", "requires", "recompute"} <= {k for g in gold.values() for k in g}
    for g in gold.values():  # every gold record parses and scores (a wrong answer, no judge) without raising
        score_answer(out("Cannot determine"), g, S)
        score_answer(out("42"), g, S)


def test_only_score_py_reads_gold_files():
    for name in ("judge", "report", "figures", "spotcheck", "stats"):
        src = (ROOT / "eval" / f"{name}.py").read_text()
        assert '"gold"' not in src and "gold/" not in src.replace("scores gold", ""), name


def test_table2_format_mapping_lives_in_the_settings_file():
    m = S["format_text_readable"]
    assert all(m[f] for f in ("eml", "ipynb", "gpx", "health", "ics", "vcf", "srt", "bib"))
    assert not any(m[f] for f in ("parquet", "slack", "pptx", "epub"))
    allf = {g["format"] for g in load_gold(ROOT).values() if "format" in g}
    assert allf <= set(m)


# --- report on a toy run ------------------------------------------------------------------------------------------
def write_toy(root):
    gdir = root / "eval" / "gold"
    gdir.mkdir(parents=True)
    rows = [
        {"id": "t1", "answer": {"type": "number", "value": 100, "unit": "USD", "rel_tol": 0.005}, "evidence":
         [{"file": "a.csv", "locator": "x"}], "difficulty": "easy"},
        {"id": "t2", "answer": {"type": "abstain", "reason": "not_in_data"}, "evidence": [], "difficulty": "hard"},
        {"id": "t3", "answer": {"type": "text", "value": "Cirrus", "aliases": []}, "evidence": [], "format": "pptx",
         "difficulty": "easy"},
        {"id": "t4", "answer": {"type": "number", "value": 4, "unit": "messages", "rel_tol": 0}, "evidence": [],
         "format": "eml", "difficulty": "hard", "requires": ["x"]},
    ]  # fmt: skip
    (gdir / "toy.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (gdir / "toyfmt.jsonl").write_text("")
    return rows


def put(runs, system, rep, qid, set_, **kw):
    d = runs / "L" / system / str(rep)
    d.mkdir(parents=True, exist_ok=True)
    rec = {"qid": qid, "set": set_, "corpus": "c1", "question": "Q?", "system": system, "rep": rep, "answer": "",
           "claims": [], "abstained": False, "abstain_reason": None, "evidence_ids": [], "steps": [],
           "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.01, "gpu_s": 1.0},
           "latency_s": 2.0, "error": None, **kw}  # fmt: skip
    (d / f"{qid}.json").write_text(json.dumps(rec))


@pytest.fixture
def toy(tmp_path, config):
    root = tmp_path / "repo"
    write_toy(root)
    runs = tmp_path / "runs"
    claims = [{"text": "Total is $100.", "evidence_ids": ["row:t:1"], "status": "verified"},
              {"text": "Also 7.", "evidence_ids": ["row:t:2"], "status": "verified"},
              {"text": "Plain.", "evidence_ids": [], "status": "unchecked"},
              {"text": "Gone.", "evidence_ids": ["row:t:3"], "status": "removed"}]  # fmt: skip
    ev = {"row:t:1": "t row 1: total=100", "row:t:2": "t row 2: total=9"}
    plan = {"route": "complex", "nodes": []}
    for rep in (1, 2):
        put(runs, "omnirag", rep, "t1", "toy", answer="Total is $100.", claims=claims, evidence=ev, plan=plan,
            steps=[{"tool": "run_sql", "evidence_ids": []}])  # fmt: skip
        put(runs, "omnirag", rep, "t2", "toy", answer="Cannot determine: not in the data.", abstained=True,
            abstain_reason="not_in_data", plan={"route": "simple", "nodes": []})  # fmt: skip
        put(runs, "bm25rag", rep, "t1", "toy", answer="$150", retrieved=[{"relpath": "a.csv", "chunk_id": "bm25:a#0"}])
        put(runs, "bm25rag", rep, "t2", "toy", answer="It is 5.")
        put(runs, "omnirag", rep, "t3", "toyfmt", answer="Cirrus")
    put(runs, "omnirag", 1, "t4", "toyfmt", answer="4 messages")
    put(runs, "bm25rag", 1, "t4", "toyfmt", answer="5")
    put(runs, "bm25rag", 1, "t3", "toyfmt", answer="Zephyr")
    (runs / "L" / "manifest.json").write_text(json.dumps({"label": "L"}))
    return root, runs


def judge_script(ep, payload):
    user = payload["messages"][-1]["content"]
    if "Claim:" in user:
        if "Retrieved context" in user:  # the context-grounded check: only the claim "Also 7." is unsupported
            bad = "Claim: Also 7" in user
        else:
            bad = "total=9" in user
        return fake_text(json.dumps({"verdict": "not_supported" if bad else "supported", "quote": "q"}))
    return fake_text('{"score": 0, "reason": "wrong"}')


def run_report(toy, config, **kw):
    root, runs = toy
    settings = {**S, "tables": {**S["tables"], "core_sets": ["toy"], "allformat_sets": ["toyfmt"]}}
    return report.write_all("L", config=config, runs_dir=runs, out_dir=root / "analysis" / "L", root=root,
                            settings=settings, transport=FakeTransport(judge_script), **kw)  # fmt: skip


def test_report_on_a_toy_run(toy, config):
    root, _ = toy
    raw = run_report(toy, config)
    out = root / "analysis" / "L"
    for n in ("table1_core", "table2_allformat", "table3_ablations", "comparisons", "process"):
        assert (out / f"{n}.csv").exists() and (out / f"{n}.md").exists()
    assert (out / "raw.json").exists()
    t1 = {r["system"]: r for r in raw["tables"]["table1_core"]}
    om, bm = t1["omnirag"], t1["bm25rag"]
    assert om["accuracy"] == 1.0 and om["n"] == 2 and om["n_results"] == 4 and bm["accuracy"] == 0.0
    assert om["route_complex"] == 2 and om["route_simple"] == 2
    assert om["claims_verified"] == 4 and om["claims_removed"] == 2 and om["claims_unchecked"] == 2
    assert om["cited_claims_judged"] == 4 and om["false_support_cited"] == 0.5  # "Also 7." vs total=9
    assert om["verified_claims_judged"] == 4 and om["false_support_verified"] == 0.5
    assert om["factual_claims"] == 6 and om["citation_coverage"] == pytest.approx(0.6667, abs=1e-4)  # 2 of 3 per rep
    assert om["grounded_claims_judged"] == 6 and om["grounded_unsupported"] == pytest.approx(0.3333, abs=1e-4)
    assert om["fs_cited_ci_lo"] is not None and om["acc_ci_lo"] is not None
    assert om["abstain_precision"] == 1.0 and om["abstain_recall"] == 1.0 and om["abstain_reason_agreement"] == 1.0
    assert bm["abstain_recall"] == 0.0 and bm["abstain_precision"] is None
    assert om["money_strict"] == 1.0 and bm["money_strict"] == 0.0 and bm["file_recall"] == 1.0
    assert om["reps"] == 2 and om["rep_acc_sd"] == 0.0 and om["tool_calls_per_q"] == 0.5
    assert raw["tables"]["comparisons"][0]["b"] == "bm25rag"
    assert 0 < raw["tables"]["comparisons"][0]["mcnemar_p"] <= 1


def test_table2_per_format_groups_and_difficulty(toy, config):
    raw = run_report(toy, config)
    t2 = [r for r in raw["tables"]["table2_allformat"] if r["system"] == "omnirag"]
    by = {(r["group"], r["name"]): r for r in t2}
    assert by[("format", "pptx")]["text_readable_without_parser"] is False
    assert by[("format", "eml")]["text_readable_without_parser"] is True
    assert by[("summary", "text-readable")]["n"] == 1 and by[("summary", "container/binary")]["n"] == 1
    assert ("difficulty", "easy") in by and ("difficulty", "hard") in by and by[("overall", "all")]["n"] == 2
    bm = {(r["group"], r["name"]): r for r in raw["tables"]["table2_allformat"] if r["system"] == "bm25rag"}
    assert bm[("format", "pptx")]["accuracy"] == 0.0


def test_rescoring_is_free_and_deterministic(toy, config):
    root, runs = toy
    first = run_report(toy, config)
    t = FakeTransport([])  # any call would exhaust the script
    settings = {**S, "tables": {**S["tables"], "core_sets": ["toy"], "allformat_sets": ["toyfmt"]}}
    second = report.write_all("L", config=config, runs_dir=runs, out_dir=root / "analysis" / "L", root=root,
                              settings=settings, transport=t)  # fmt: skip
    assert t.calls == [] and second["tables"] == first["tables"] and second["judge"]["calls"] == 0


def test_unresolvable_ids_are_reported_not_supported_silently(tmp_path, config):
    root = tmp_path / "repo"
    write_toy(root)
    runs = tmp_path / "runs"
    put(runs, "bm25rag", 1, "t1", "toy", answer="$100",
        claims=[{"text": "A.", "evidence_ids": ["bm25:a.csv#0"], "status": "unchecked"}])  # fmt: skip
    data = score_label("L", runs_dir=runs, root=root, config=config,
                       judge=Judge(config, runs / "L", S, transport=FakeTransport(lambda e, p: fake_text("x"))))  # fmt: skip
    rec = data["records"][0]
    assert rec["unresolvable_ids"] == ["bm25:a.csv#0"] and rec["cited"][0]["verdict"] is None
    fs = report.false_support(data["records"], S)
    assert fs["cited_claims_judged"] == 0 and fs["unresolvable_ids"] == 1 and fs["claims_unjudgeable"] == 1


def test_table3_ablation_rows_pair_against_reference(toy, config):
    _, runs = toy
    for rep in (1, 2):  # a second label where omnirag gets t1 wrong
        d = runs / "L2" / "omnirag" / str(rep)
        d.mkdir(parents=True)
        for qid, ans in (("t1", "$300"), ("t2", "It is 5.")):
            rec = json.loads((runs / "L" / "omnirag" / str(rep) / f"{qid}.json").read_text())
            rec.update(answer=ans, abstained=False)
            (d / f"{qid}.json").write_text(json.dumps(rec))
    raw = run_report(toy, config, ablations=["L2"])
    rows = raw["tables"]["table3_ablations"]
    assert [r["label"] for r in rows] == ["L", "L2"] and rows[1]["diff_vs_ref"] == -1.0 and "mcnemar_p" in rows[1]


# --- spot-check and figure ----------------------------------------------------------------------------------------
def test_spotcheck_sample_sheet_and_kappa(toy, config):
    root, _ = toy
    run_report(toy, config)
    settings = {**S, "spotcheck": {"size": 5, "seed": 1}}
    path = spotcheck.write_sheet("L", out_dir=root / "analysis" / "L", settings=settings)
    rows = list(csv.DictReader(path.open()))
    # the same two cited claims appear in both repeats: deduplicated across reps, so two items
    assert len(rows) == 2 and set(rows[0]) == set(spotcheck.SHEET)
    assert "judge" not in "".join(rows[0].keys()).lower()  # annotators never see the verdicts
    key = list(csv.DictReader((root / "analysis" / "L" / "spotcheck_key.csv").open()))
    assert sum(1 for k in key if k["judge_verdict"] == "not_supported") == 1  # the flagged claim is in the sample
    assert (
        path.read_text() == spotcheck.write_sheet("L", out_dir=root / "analysis" / "L", settings=settings).read_text()
    )
    for r, (a, b) in zip(rows, [("supported", "supported"), ("not_supported", "not_supported")]):
        r["annotator_a"], r["annotator_b"] = a, b
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=spotcheck.SHEET)
        w.writeheader()
        w.writerows(rows)
    sc = spotcheck.score_sheet("L", out_dir=root / "analysis" / "L")
    assert sc["annotated_by_both"] == 2 and sc["annotator_agreement"] == 1.0 and sc["kappa_annotators"] == 1.0
    assert set(sc["by_judge_verdict"]) == {"supported", "not_supported"} and sc["by_system"]["omnirag"]["n"] == 2
    by = {r["id"]: r for r in rows}
    verdict = {k["id"]: k["judge_verdict"] for k in key}
    ok = {i for i, v in verdict.items() if by[i]["annotator_a"] == v}
    assert sc["judge_agreement_with_consensus"] == len(ok) / 2


def test_figure1_renders_png_and_pdf(tmp_path):
    rows = [{"system": "ragflow", "accuracy": 0.4, "acc_ci_lo": 0.3, "acc_ci_hi": 0.5, "false_support_cited": None},
            {"system": "omnirag", "accuracy": 0.7, "acc_ci_lo": 0.6, "acc_ci_hi": 0.78, "false_support_cited": 0.05,
             "fs_cited_ci_lo": 0.02, "fs_cited_ci_hi": 0.1},
            {"system": "fullread", "accuracy": 0.6, "acc_ci_lo": 0.5, "acc_ci_hi": 0.69, "false_support_cited": 0.1,
             "fs_cited_ci_lo": 0.05, "fs_cited_ci_hi": 0.19}]  # fmt: skip
    paths = figures.figure1(rows, tmp_path / "figure1")
    assert [p.suffix for p in paths] == [".png", ".pdf"] and all(p.stat().st_size > 1000 for p in paths)


# =============================== fix round 1 =========================================================================
def qout(answer, question="Q?", **kw):
    return {"question": question, "answer": answer, "abstained": False, **kw}


def scripted_judge(config, tmp_path, score=0.0, seen=None):
    def script(ep, payload):
        if seen is not None:
            seen.append(payload["messages"][-1]["content"])
        return fake_text(json.dumps({"score": score, "reason": "r"}))

    return Judge(config, tmp_path / "J", S, transport=FakeTransport(script))


def test_c1_first_number_of_a_multi_value_lead_is_not_enough(config, tmp_path):
    ans = "The total is $9,100; earlier I considered $11,685.48."
    r = score_answer(qout(ans), gnum(11685.48, "USD", 0.005), S)
    assert r["correct"] is False and r["method"] == "number_ambiguous_nojudge" and r["ambiguous"]
    seen: list = []
    j = scripted_judge(config, tmp_path, 0.0, seen)
    r = score_answer(qout(ans), gnum(11685.48, "USD", 0.005), S, j)
    assert r["correct"] is False and r["method"] == "number_ambiguous"
    assert "Several candidate values, or hedging between values, = 0" in seen[0] and "Ignore length" in seen[0]
    # a judge that grades it 1 makes it correct (the judge decides)
    assert score_answer(qout(ans), gnum(11685.48, "USD", 0.005), S, scripted_judge(config, tmp_path / "one", 1.0))[
        "correct"
    ]


def test_c1_hedge_without_lead_number_is_ambiguous_not_any_number():
    ans = "I am not sure how to read this.\nIt could be 5 or 7 depending on the date."
    r = score_answer(qout(ans), gnum(5, "", 0), S)
    assert r["ambiguous"] and r["correct"] is False  # not "any number matches"
    assert not score_answer(qout("Hard to say.\nMaybe 5."), gnum(7, "", 0), S)["correct"]
    assert score_answer(qout("Hard to say.\nMaybe 5."), gnum(5, "", 0), S)["correct"]  # a single body candidate


@pytest.mark.parametrize("text", ["Q2 was strong", "FY2016 revenue", "see tatqa_ee44", "id abc12 and x_9", "v2.0"])
def test_c1_left_boundary_blocks_embedded_numbers(text):
    assert extract_numbers(text) == [] or [c["value"] for c in extract_numbers(text)] == [0.0]


def test_c1_answer_label_wins_over_earlier_numbers():
    ans = "I checked the 12 rows and found two sources.\nThe answer is 3."
    assert score_answer(qout(ans), gnum(3, "", 0), S)["correct"]
    assert score_answer(qout("Total 100 earlier\nAnswer: 7"), gnum(7, "", 0), S)["correct"]
    assert not score_answer(qout("Total 100 earlier\nAnswer: 7"), gnum(100, "", 0), S)["correct"]
    assert score_answer(qout("Working...\n**Final answer:** 42"), gnum(42, "", 0), S)["correct"]


def test_c1_numbers_of_the_question_are_dropped():
    q = "In 2016 how many rows had status open?"
    assert score_answer(qout("In 2016 there were 12 open rows.", q), gnum(12, "", 0), S)["correct"]
    # (a gold equal to a question number is the one case the filter yields: see test_r2_gold_equal_to_a_question_number)
    # the answer only restates a number of the question: kept
    assert score_answer(qout("3", "How many of the 3 runs failed?"), gnum(3, "", 0), S)["correct"]


def test_c1_abbreviations_do_not_split_the_lead_sentence():
    assert score_answer(qout("Approx. 5 runs were done. Then 9 more."), gnum(5, "runs", 0), S)["correct"]
    assert score_answer(qout("U.S. revenue was 42 in total. Other: 7."), gnum(42, "", 0), S)["correct"]
    assert not score_answer(qout("U.S. revenue was 42 in total. Other: 7."), gnum(7, "", 0), S)["correct"]


def test_i1_label_does_not_eat_the_minus_sign():
    assert score_answer(qout("Answer: -187,739"), gnum(-187739, "", 0.01), S)["correct"]
    assert not score_answer(qout("Answer: -187,739"), gnum(187739, "", 0.01), S)["correct"]
    assert score_answer(qout("**Answer:** −0.117 mV"), gnum(-0.117, "mV", 0.01), S)["correct"]
    assert score_answer(qout("answer: **-5**"), gnum(-5, "", 0), S)["correct"]


def test_i2_signed_answers():
    g = gnum(-187739, "", 0.01)
    assert extract_numbers("(187,739)")[0]["value"] == -187739.0 and extract_numbers("(3)")[0]["value"] == 3.0
    assert score_answer(qout("Net change was (187,739)."), g, S)["correct"]
    r = score_answer(qout("Net income decreased by $187,739."), g, S)
    assert r["correct"] and r["sign_by_wording"]
    assert score_answer(qout("Revenue fell by 187,739."), g, S)["sign_by_wording"]
    assert not score_answer(qout("Net income was 187,739."), g, S)["correct"]  # magnitude without a decrease word


def test_minor_percent_fraction_scientific_and_scales():
    g = gnum(17.52, "percent", 0.01)
    r = score_answer(qout("The ratio is 0.1752."), g, S)
    assert r["correct"] and r["percent_as_fraction"]
    assert not score_answer(qout("The ratio is 0.1752%."), g, S)["correct"]  # a % sign says what it is
    assert (
        not score_answer(qout("The ratio is 1.752"), g, S)["correct"] and not score_answer(qout("0.5"), g, S)["correct"]
    )
    assert extract_numbers("2.35e-2")[0]["value"] == pytest.approx(0.0235)
    assert (extract_numbers("1.2mn")[0]["value"], extract_numbers("1.2mn")[0]["mult"]) == (1.2, 1e6)
    assert extract_numbers("3 bn")[0]["mult"] == 1e9
    assert score_answer(qout("$1.2mn"), gnum(1200, "USD k", 0.01), S)["correct"]


def test_i5_text_containment_needs_short_answer_and_no_negation(config, tmp_path):
    alice = {"id": "g", "answer": {"type": "text", "value": "Alice", "aliases": []}}
    bob = {"id": "g", "answer": {"type": "text", "value": "Bob", "aliases": []}}
    ans = "It is not Alice; the owner is Bob."
    assert not score_answer(qout(ans), alice, S)["correct"]  # no judge: negated, not matched
    assert score_answer(qout(ans), alice, S)["method"] == "text_nojudge"
    assert score_answer(qout(ans), bob, S)["correct"]
    seen: list = []
    r = score_answer(qout(ans), alice, S, scripted_judge(config, tmp_path, 0.0, seen))
    assert r["method"] == "text_judge" and r["correct"] is False and seen
    long = "The records of the quarterly review meeting indicate that the owner of the project is Alice for now."
    assert score_answer(qout(long), alice, S)["method"] == "text_nojudge"  # more than 12 tokens: judge
    assert score_answer(qout("Alice"), alice, S)["correct"]


def test_i4_unusable_judge_is_excluded_and_counted_not_wrong(config, tmp_path):
    j = Judge(config, tmp_path / "J", S, transport=FakeTransport(lambda e, p: fake_text("garbage")))
    r = score_answer(qout("something else"), {"id": "g", "answer": {"type": "text", "value": "Cirrus"}}, S, j)
    assert r["correct"] is None and r["judge_unusable"]
    rows = [{**r, "qid": "a", "rep": 1, "cited": [], "unjudgeable_claims": 0, "unresolvable_ids": []},
            {"qid": "b", "rep": 1, "correct": True, "correct_secondary": True, "cited": [], "unjudgeable_claims": 0,
             "unresolvable_ids": []}]  # fmt: skip
    f = report.accuracy_fields(rows, S)
    assert f["n"] == 1 and f["accuracy"] == 1.0 and f["judge_unusable_answers"] == 1


def test_i4_failures_over_five_percent_warn_loudly(toy, config, capsys):
    root, runs = toy
    settings = {**S, "tables": {**S["tables"], "core_sets": ["toy"], "allformat_sets": ["toyfmt"]}}
    raw = report.write_all("L", config=config, runs_dir=runs, out_dir=root / "analysis" / "L", root=root,
                           settings=settings, transport=FakeTransport(lambda e, p: fake_text("garbage")))  # fmt: skip
    assert any("WARNING" in w and "omnirag" in w for w in raw["warnings"])
    assert "WARNING: judge failed" in capsys.readouterr().err
    assert {r["system"]: r for r in raw["tables"]["table1_core"]}["omnirag"]["judge_unusable_claims"] > 0
    assert (root / "analysis" / "L" / "judge_failures.csv").exists()
    ok = run_report(toy, config)  # a working judge: no warning
    assert ok["warnings"] == []


def test_judge_counts_llm_errors_apart_from_malformed(config, tmp_path):
    from omnirag.llm import LLMError

    j = Judge(config, tmp_path / "J", S, transport=FakeTransport([]))

    def boom(messages):
        raise LLMError("down")

    j._complete = boom
    assert j.grade_answer("Q", "r", "a")["score"] is None
    assert j.stats["llm_errors"] == 3 and j.stats["malformed"] == 0


def baseline_rec(**kw):
    ev = {"P1": {"id": "bm25:a.csv#0", "file": "a.csv", "text": "Total revenue was 100 in 2025."},
          "P2": {"id": "bm25:b.csv#3", "file": "b.csv", "text": "Costs were 40."}}  # fmt: skip
    claims = [{"text": "Revenue was 100 [P1].", "evidence_ids": ["P1"], "status": "unchecked"},
              {"text": "Costs were 90.", "evidence_ids": [], "status": "unchecked"},
              {"text": "Margin was 60 [P2].", "evidence_ids": ["P2", "P9"], "status": "unchecked"}]  # fmt: skip
    return {
        "qid": "q1",
        "set": "toy",
        "corpus": "c1",
        "system": "bm25rag",
        "rep": 1,
        "answer": "x",
        "claims": claims,
        "evidence": ev,
        "abstained": False,
        **kw,
    }


def test_c2_baseline_claims_use_the_saved_context_never_the_omnirag_store(config, tmp_path):
    from eval.score import claim_records

    seen: list = []

    def script(ep, payload):
        user = payload["messages"][-1]["content"]
        seen.append(user)
        bad = "Costs were 90" in user or "Margin was 60" in user
        return fake_text(json.dumps({"verdict": "not_supported" if bad else "supported", "quote": ""}))

    j = Judge(config, tmp_path / "J", S, transport=FakeTransport(script))

    class NoStore:  # any store use for a baseline would blow up
        def __getattr__(self, name):
            raise AssertionError("baseline ids went through the OmniRAG store")

    rec = baseline_rec()
    c = claim_records(rec, NoStore(), j, S, 40)
    assert [x["evidence_ids"] for x in c["cited"]] == [["P1"], ["P2", "P9"]]
    assert c["cited"][0]["verdict"] == "supported" and "Total revenue was 100" in c["cited"][0]["evidence_text"]
    assert c["cited"][1]["unresolvable_ids"] == ["P9"] and "Costs were 40" in c["cited"][1]["evidence_text"]
    assert c["n_factual"] == 3 and c["n_cited_factual"] == 2 and c["has_context"]
    # the grounded check sees ALL factual claims, cited or not, against the whole saved context
    assert [g["verdict"] for g in c["grounded"]] == ["supported", "not_supported", "not_supported"]
    grounded_prompts = [u for u in seen if "Retrieved context" in u]
    assert len(grounded_prompts) == 3 and all("Costs were 40" in u and "Total revenue" in u for u in grounded_prompts)
    assert "Claim: Margin" not in next(u for u in seen if "Cited evidence" in u)


def test_c2_evidence_values_may_be_strings_and_ragflow_evidence_texts(config, tmp_path):
    from eval.score import claim_records, context_map

    rec = {"qid": "q", "system": "ragflow", "answer": "x", "abstained": False,
           "evidence_texts": {"rf1": {"text": "alpha 5", "file": "f.md"}, "rf2": "beta 6"},
           "claims": [{"text": "Alpha is 5.", "evidence_ids": ["rf1"], "status": "unchecked"},
                      {"text": "Beta is 6.", "evidence_ids": ["rf2"], "status": "unchecked"}]}  # fmt: skip
    assert context_map(rec) == {"rf1": {"text": "alpha 5", "file": "f.md"}, "rf2": {"text": "beta 6", "file": None}}
    j = Judge(config, tmp_path / "J", S, transport=FakeTransport(
        lambda e, p: fake_text('{"verdict": "supported", "quote": ""}')))  # fmt: skip
    c = claim_records(rec, None, j, S, 40)
    assert [x["verdict"] for x in c["cited"]] == ["supported", "supported"] and c["unresolvable_ids"] == []
    from eval.score import retrieved_files

    assert retrieved_files(rec, None) == {"f.md"}


def test_c2_fullread_is_a_reference_without_citation_rates(config, tmp_path):
    rec = {"qid": "q", "system": "fullread", "answer": "The total is 5.", "abstained": False,
           "claims": [{"text": "The total is 5.", "evidence_ids": [], "status": "unchecked"}]}  # fmt: skip
    from eval.score import claim_records

    j = Judge(config, tmp_path / "J", S, transport=FakeTransport([]))  # never called
    c = claim_records(rec, None, j, S, 40)
    assert c["cited"] == [] and c["grounded"] == [] and not c["has_context"] and c["n_factual"] == 1
    row = {"qid": "q", "rep": 1, "correct": True, "correct_secondary": True, "unjudgeable_claims": 0,
           "unresolvable_ids": [], **c}  # fmt: skip
    fs = report.false_support([row], S)
    assert fs["system_role"].startswith("reference") and fs["false_support_cited"] is None
    assert fs["grounded_unsupported"] is None and fs["citation_coverage"] is None and fs["cov_ci_lo"] is None


def test_c2_abstaining_results_have_no_factual_claims():
    from eval.score import claim_records

    c = claim_records({**baseline_rec(), "abstained": True}, None, None, S, 40)
    assert c["n_factual"] == 0 and c["cited"] == []


def test_i3_cluster_bootstrap_and_question_level_accuracy_ci():
    from eval.stats import cluster_ratio

    p, lo, hi = cluster_ratio([(1, 2), (0, 3), (2, 2), (0, 0)], resamples=2000, seed=3)
    assert p == pytest.approx(3 / 7) and lo <= p <= hi
    assert (p, lo, hi) == cluster_ratio([(1, 2), (0, 3), (2, 2), (0, 0)], resamples=2000, seed=3)
    assert math.isnan(cluster_ratio([(0, 0)])[0]) and math.isnan(cluster_ratio([])[0])
    # three repeats of the same 10 questions do not tighten the CI: n counts questions
    rows1 = [{"qid": f"q{i}", "rep": 1, "correct": i < 6, "correct_secondary": i < 6} for i in range(10)]
    rows3 = [{**x, "rep": k} for x in rows1 for k in (1, 2, 3)]
    a, b = report.accuracy_fields(rows1, S), report.accuracy_fields(rows3, S)
    assert a["n"] == b["n"] == 10 and b["n_results"] == 30
    assert (a["acc_ci_lo"], a["acc_ci_hi"]) == (b["acc_ci_lo"], b["acc_ci_hi"])


def test_i3_footnotes_state_the_ci_method(toy, config):
    run_report(toy, config)
    md = (toy[0] / "analysis" / "L" / "table1_core.md").read_text()
    assert "percentile bootstrap over questions" in md and "cluster bootstrap by question id" in md


def test_mcnemar_uses_per_rep_pairs():
    a = [{"qid": "q1", "rep": r, "correct": True} for r in (1, 2, 3)] + [{"qid": "q2", "rep": 1, "correct": True}]
    b = [{"qid": "q1", "rep": r, "correct": False} for r in (1, 2, 3)] + [{"qid": "q2", "rep": 1, "correct": True}]
    c = report.paired(a, b, S)
    assert c["pairs"] == 4 and (c["a_only"], c["b_only"]) == (3, 0) and c["p"] == pytest.approx(0.25)


def test_scoring_yaml_has_no_dead_keys():
    text = (ROOT / "eval" / "scoring.yaml").read_text()
    src = "".join((ROOT / "eval" / n).read_text() for n in ("score.py", "report.py", "judge.py", "spotcheck.py"))
    assert "ablation_label_hint" not in text
    for key in (
        "percent_units",
        "partial_counts_as_correct",
        "text_match_max_tokens",
        "failure_warn_rate",
        "max_context_chars",
        "money_units",
        "strict_money_rel_tol",
        "number_words",
        "absence_phrases",
        "explicit_units",
        "unit_dimensions",
    ):
        assert key in text and key in src, key


def test_partial_grade_counts_only_when_the_setting_says_so(config, tmp_path):
    gold = {"id": "g", "answer": {"type": "text", "value": "Cirrus"}}
    j = scripted_judge(config, tmp_path, 0.5)
    assert score_answer(qout("a long different answer " * 2), gold, S, j)["correct"] is False
    loose = {**S, "partial_counts_as_correct": True}
    j2 = scripted_judge(config, tmp_path / "x", 0.5)
    r = score_answer(qout("a long different answer " * 2), gold, loose, j2)
    assert r["correct"] is True and r["score"] == 0.5


def test_judge_spend_is_in_the_score_output(toy, config):
    raw = run_report(toy, config)
    assert raw["judge"]["calls"] > 0 and "cost_usd" in raw["judge"] and "cached_cost_usd" in raw["judge"]


def test_figure1_title_takes_n_from_the_data_and_has_a_grounded_panel(tmp_path, monkeypatch):
    titles = []
    import matplotlib.figure as mf

    orig = mf.Figure.suptitle
    monkeypatch.setattr(mf.Figure, "suptitle", lambda self, t, **k: (titles.append(t), orig(self, t, **k))[1])
    rows = [{"system": "omnirag", "n": 37, "accuracy": 0.7, "acc_ci_lo": 0.6, "acc_ci_hi": 0.8,
             "false_support_cited": 0.05, "fs_cited_ci_lo": 0.02, "fs_cited_ci_hi": 0.1,
             "grounded_unsupported": 0.1, "grounded_ci_lo": 0.05, "grounded_ci_hi": 0.2},
            {"system": "fullread", "n": 37, "accuracy": 0.6, "acc_ci_lo": 0.5, "acc_ci_hi": 0.7,
             "false_support_cited": None, "grounded_unsupported": None}]  # fmt: skip
    figures.figure1(rows, tmp_path / "f")
    assert "37 questions" in titles[0] and "100" not in titles[0]


def test_every_real_gold_number_scores_correct_for_its_own_value():
    for g in load_gold(ROOT).values():
        a = g["answer"]
        if a.get("reward"):  # scored by the benchmark's own reward function: its ground truth must score correct
            r = score_answer(qout(f"Working shown above.\nAnswer: {a['reward']['ground_truth']}", "Q?"), g, S)
            assert r["correct"] and r["method"] == "officeqa_reward", (g["id"], r)
            continue
        if a["type"] != "number":
            continue
        v = a["value"]
        text = f"The answer is {v:,}" if abs(v) >= 1000 else f"The answer is {v}"
        r = score_answer(qout(text, "Question without numbers?"), g, S)
        assert r["correct"], (g["id"], text, r)


def test_r2_ragflow_doc_key_is_the_file_and_recall_is_not_zero():
    from eval.score import process_metrics, retrieved_files

    rec = {"system": "ragflow", "answer": "x", "evidence_texts": {"c1": {"doc": "a.csv", "text": "t"}}}
    assert retrieved_files(rec, None) == {"a.csv"}
    gold = {"evidence": [{"file": "a.csv", "locator": "x"}]}
    pm = process_metrics(rec, gold, None)
    assert pm["file_recall"] == 1.0 and pm["routing_ok"] is True


def test_r2_mid_line_answer_label_counts():
    assert score_answer(qout("The value is 5. Answer: 7"), gnum(7, "", 0), S)["correct"]
    assert not score_answer(qout("The value is 5. Answer: 7"), gnum(5, "", 0), S)["correct"]


def test_r2_percent_scale_units_in_the_settings():
    pu = S["percent_units"]
    assert {"percent", "%", "accuracy", "WER"} <= set(pu)
    r = score_answer(qout("The accuracy is 0.8704."), gnum(87.04, "accuracy", 0.005), S)
    assert r["correct"] and r["percent_as_fraction"]
    assert score_answer(qout("WER was 4.02"), gnum(4.02, "WER", 0.005), S)["correct"]


def test_r2_gold_equal_to_a_question_number_still_scores():
    q = "Which year had higher revenue, 2023 or 2024?"
    g = gnum(2024, "", 0)
    assert score_answer(qout("2024, with revenue of $5.2M.", q), g, S)["correct"]
    assert not score_answer(qout("2023, with revenue of $5.2M.", q), g, S)["correct"]


def test_r3_uncaptured_context_is_na_and_counted_not_zero(tmp_path, config):
    """RAGFlow agentic answers that cite nothing return no context: recall and the grounded check are n/a for them
    (None, counted per system), never 0 and never a silent drop."""
    from eval.score import claim_records, process_metrics

    claim = {"text": "Alpha is 5.", "evidence_ids": [], "status": "unchecked"}
    rec = {"qid": "q", "system": "ragflow", "answer": "Alpha is 5.", "abstained": False, "evidence_texts": {},
           "retrieved": [], "context_captured": False, "claims": [claim]}  # fmt: skip
    gold = {"evidence": [{"file": "a.csv", "locator": "x"}]}
    pm = process_metrics(rec, gold, None)
    assert pm["file_recall"] is None and pm["routing_ok"] is None and pm["retrieved_files"] is None
    assert pm["context_captured"] is False
    j = Judge(config, tmp_path / "J", S, transport=FakeTransport([]))  # no grounded judging: any call would fail
    c = claim_records(rec, None, j, S, 40)
    assert c["grounded"] == [] and c["grounded_na_claims"] == 1 and c["has_context"] and c["n_factual"] == 1
    captured = {**rec, "context_captured": True}
    assert process_metrics(captured, gold, None)["file_recall"] == 0.0  # a captured empty retrieval is a real 0
    assert claim_records(captured, None, j, S, 40)["grounded_na_claims"] == 0

    root = tmp_path / "repo"
    write_toy(root)
    runs = tmp_path / "runs"
    put(runs, "ragflow", 1, "t1", "toy", answer="$100", context_captured=False)
    put(runs, "ragflow", 1, "t2", "toy", answer="It is 5.", context_captured=True,
        evidence_texts={"c1": {"text": "It is 5.", "file": "a.csv"}})  # fmt: skip
    put(runs, "bm25rag", 1, "t1", "toy", answer="$100")
    data = score_label("L", runs_dir=runs, root=root, config=config, judge=None)
    assert data["context_uncaptured"]["ragflow"] == {"answers": 1, "of": 2, "factual_claims_not_grounded": 0}
    assert data["context_uncaptured"]["bm25rag"]["answers"] == 0
    rows = {r["qid"]: r for r in data["records"] if r["system"] == "ragflow"}
    assert rows["t1"]["file_recall"] is None and rows["t1"]["retrieved_files"] is None
    assert rows["t2"]["retrieved_files"] == ["a.csv"] and rows["t2"]["context_captured"] is True


def test_r3_table1_shows_uncaptured_context_counts_with_a_footnote(toy, config):
    root, runs = toy
    claim = [{"text": "Total is $100.", "evidence_ids": ["c1"], "status": "unchecked"}]
    put(runs, "ragflow", 1, "t1", "toy", answer="Total is $100.", claims=claim, context_captured=True,
        evidence_texts={"c1": {"text": "t row 1: total=100", "file": "a.csv"}})  # fmt: skip
    put(runs, "ragflow", 2, "t1", "toy", answer="Total is $100.", context_captured=False,
        claims=[{"text": "Total is $100.", "evidence_ids": [], "status": "unchecked"}])  # fmt: skip
    raw = run_report(toy, config)
    rows = {r["system"]: r for r in raw["tables"]["table1_core"]}
    rf = rows["ragflow"]
    assert rf["context_uncaptured"] == 1 and "n/a for 1 uncaptured answers" in rf["context_note"]
    assert rf["file_recall"] == 1.0  # over the captured answer only: the uncaptured one is n/a, not a 0
    assert rf["grounded_claims_judged"] == 1  # only the captured answer's claim is judged against context
    assert rows["omnirag"]["context_uncaptured"] == 0 and rows["omnirag"]["context_note"] == ""
    md = (root / "analysis" / "L" / "table1_core.md").read_text()
    assert "Note: ragflow: file_recall, grounded_unsupported: captured answers only; n/a for 1 uncaptured answers." in md
    assert "Note: omnirag:" not in md and raw["context_uncaptured"]["ragflow"]["answers"] == 1


# =============================== final review =======================================================================
def test_e1_scorer_resolves_evidence_through_the_runs_index(tmp_path, config):
    from omnirag.ingest.fingerprint import index_dir_for
    from omnirag.store import ColumnSpec, Store

    root = tmp_path / "repo"
    write_toy(root)
    index_root = tmp_path / "index"

    def build(path):
        store = Store.create(path)
        f = tmp_path / "a.csv"
        f.write_text("total\n100\n")
        sid = store.add_source("a.csv", f, "csv", "tabular")
        store.add_table(sid, None, "csv", [ColumnSpec("total", "REAL")], [(100.0,)])
        return f"row:{store.list_tables(sid)[0].table_name}:1"

    rid = build(index_dir_for(index_root, "c1", config))  # where the runner puts an OmniRAG index
    runs = tmp_path / "runs"
    claims = [{"text": "Total is $100.", "evidence_ids": [rid], "status": "verified"}]
    put(runs, "omnirag", 1, "t1", "toy", answer=f"Total is $100 [{rid}].", claims=claims, evidence_ids=[rid])
    (runs / "L" / "manifest.json").write_text(json.dumps({"label": "L"}))
    (rec,) = score_label("L", runs_dir=runs, root=root, config=config, index_root=index_root)["records"]
    assert rec["file_recall"] == 1.0 and rec["retrieved_files"] == ["a.csv"] and rec["unresolvable_ids"] == []
    # the manifest's recorded index wins over the helper
    other = tmp_path / "elsewhere" / "c1@custom"
    rid2 = build(other)
    claims = [{"text": "Total is $100.", "evidence_ids": [rid2], "status": "verified"}]
    put(runs, "omnirag", 1, "t1", "toy", answer=f"Total is $100 [{rid2}].", claims=claims, evidence_ids=[rid2])
    (runs / "L" / "manifest.json").write_text(json.dumps(
        {"label": "L", "systems_info": {"omnirag/1": {"indexes": {"c1": str(other)}}}}))  # fmt: skip
    (rec,) = score_label("L", runs_dir=runs, root=root, config=config, index_root=index_root)["records"]
    assert rec["file_recall"] == 1.0


def test_e2_figure1_order_is_ragflow_omnirag_fullread_and_says_bootstrap():
    assert figures.ORDER == ("ragflow", "omnirag", "fullread") and "bm25rag" not in figures.NAMES
    assert "RAGFlow naive" in figures.NAMES["ragflow"]
    assert "Wilson" not in figures.__doc__ and "bootstrap" in figures.__doc__


def test_e5_error_rows_are_left_out_of_process_means_and_counted():
    def row(err, lat, cost, recall):
        return {"error": err, "latency_s": lat, "cost_usd": cost, "file_recall": recall, "gpu_s": 0.0, "tokens": 1,
                "tool_calls": 0, "steps": 0, "routing_ok": None, "route": None, "status_tally": {}}  # fmt: skip

    f = report.process_fields([row(None, 2.0, 0.1, 1.0), row("RuntimeError: boom", 600.0, 0.0, 0.0)])
    assert f["latency_mean_s"] == 2.0 and f["cost_usd_per_q"] == 0.1 and f["file_recall"] == 1.0
    assert f["errors"] == 1 and f["process_n"] == 1 and f["cost_usd_total"] == 0.1
    assert f["errors_transient"] == 1 and f["errors_deterministic"] == 0


def test_report_counts_deterministic_and_transient_errors_apart():
    def row(err):
        return {"error": err, "latency_s": 1.0, "cost_usd": 0.0, "file_recall": None, "gpu_s": 0.0, "tokens": 1,
                "tool_calls": 0, "steps": 0, "routing_ok": None, "route": None, "status_tally": {}}  # fmt: skip

    f = report.process_fields([row(None), row("context_overflow"), row("context_overflow: endpoint 400"),
                               row("LLMError: endpoint 'local_answer' is down")])  # fmt: skip
    assert (f["errors"], f["errors_deterministic"], f["errors_transient"], f["process_n"]) == (3, 2, 1, 1)


def test_e6_dev_formats_are_their_own_group(toy, config):
    root, runs = toy
    put(runs, "omnirag", 1, "t4", "toydev", answer="4 messages")  # replaces the held-out t4 with a dev-set result
    settings = {**S, "tables": {**S["tables"], "core_sets": ["toy"], "allformat_sets": ["toyfmt"],
                                "allformat_dev_sets": ["toydev"]}}  # fmt: skip
    raw = report.write_all("L", config=config, runs_dir=runs, out_dir=root / "analysis" / "L", root=root,
                           settings=settings, transport=FakeTransport(judge_script))  # fmt: skip
    om = {(r["group"], r["name"]): r for r in raw["tables"]["table2_allformat"] if r["system"] == "omnirag"}
    assert om[("overall", "all")]["n"] == 1 and ("summary", "text-readable") not in om  # held out: t3 (pptx) only
    assert om[("dev_formats", "all")]["n"] == 1 and om[("dev_formats", "eml")]["n"] == 1
    assert ("format", "eml") not in om  # the dev result is never in the held-out rows
    assert S["tables"]["allformat_sets"] == ["allformat"] and S["tables"]["allformat_dev_sets"] == ["dev_formats"]


def _copy_label(runs, src, dst, qids, edit=None, manifest=None):
    for rep in (1, 2):
        d = runs / dst / "omnirag" / str(rep)
        d.mkdir(parents=True, exist_ok=True)
        for qid in qids:
            f = runs / src / "omnirag" / str(rep) / f"{qid}.json"
            if f.exists():
                rec = json.loads(f.read_text())
                rec.update((edit or {}).get(qid, {}))
                (d / f"{qid}.json").write_text(json.dumps(rec))
    (runs / dst / "manifest.json").write_text(json.dumps(manifest or {"label": dst}))


def test_e7_table3_uses_shared_qids_and_a_parsergen_block(toy, config):
    _, runs = toy
    _copy_label(runs, "L", "L2", ["t1"], {"t1": {"answer": "$300"}})  # L2 has only t1, and gets it wrong
    _copy_label(runs, "L", "L3", ["t3", "t4"], {"t3": {"answer": "no idea"}},
                manifest={"label": "L3", "components": {"parsergen": False}})  # fmt: skip
    raw = run_report(toy, config, ablations=["L2", "L3"])
    rows = {(r["block"], r["label"]): r for r in raw["tables"]["table3_ablations"]}
    assert set(rows) == {("core", "L"), ("core", "L2"), ("allformat (parsergen)", "L"), ("allformat (parsergen)", "L3")}
    assert rows[("core", "L")]["shared_questions"] == 1 and rows[("core", "L")]["n"] == 1  # t2 is not shared
    assert rows[("core", "L2")]["diff_vs_ref"] == -1.0
    pg = rows[("allformat (parsergen)", "L3")]
    assert pg["shared_questions"] == 2 and rows[("allformat (parsergen)", "L")]["n"] == 2 and "diff_vs_ref" in pg
    assert report.is_parsergen_ablation({"manifest": {"profiles": ["ablation_no_parsergen"]}})


def test_judge_fails_fast_pointing_to_no_judge(config, tmp_path, monkeypatch):
    from omnirag.config import ConfigError

    monkeypatch.delenv("CS2680_API_KEY")
    with pytest.raises(ConfigError, match="--no-judge"):
        Judge(config, tmp_path / "L", S, transport=FakeTransport([]))


def test_judge_spend_cap_stops_scoring(tmp_path):
    from omnirag.llm import BudgetExceeded

    cfg = load_config(FIXTURE_CONFIG, ["endpoints.course_api.price_in_per_m=1000000", "judge.usd_cap=5"])
    judge = Judge(cfg, tmp_path / "L", S, transport=FakeTransport(lambda e, p: fake_text('{"score": 1}')))
    assert judge.grade_answer("Q1", "r", "a")["score"] == 1.0  # $10: over the cap after this call
    with pytest.raises(BudgetExceeded, match="judge spend cap reached.*judge.usd_cap"):
        judge.grade_answer("Q2", "r", "a")


def test_judge_calls_run_in_a_thread_pool(toy, config):
    import threading
    import time

    state = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def slow(ep, payload):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.05)
        with lock:
            state["now"] -= 1
        return judge_script(ep, payload)

    root, runs = toy
    settings = {**S, "tables": {**S["tables"], "core_sets": ["toy"], "allformat_sets": ["toyfmt"]}}
    raw = report.write_all("L", config=config, runs_dir=runs, out_dir=root / "analysis" / "L", root=root,
                           settings=settings, transport=FakeTransport(slow))  # fmt: skip
    assert 1 < state["peak"] <= config.judge.max_parallel
    first = [(x["qid"], x["system"], x["rep"]) for x in raw["records"]]
    assert first == sorted(first, key=lambda k: first.index(k))  # result order is kept
    serial = load_config(FIXTURE_CONFIG, ["judge.max_parallel=1"])
    again = report.write_all("L", config=serial, runs_dir=runs, out_dir=root / "analysis" / "L", root=root,
                             settings=settings, transport=FakeTransport([]))  # cached: same tables  # fmt: skip
    assert again["tables"] == raw["tables"]


def test_no_judge_tables_say_lower_bound_and_count_judge_items(toy, config):
    root, runs = toy
    put(runs, "omnirag", 1, "t3", "toyfmt", answer="It is probably the Cirrus model, as the slides on page two say.")
    raw = run_report(toy, config, use_judge=False)
    t2 = {(r["system"], r["group"], r["name"]): r for r in raw["tables"]["table2_allformat"]}
    assert t2[("omnirag", "overall", "all")]["judge_needed"] == 1
    md = (root / "analysis" / "L" / "table1_core.md").read_text()
    assert "accuracy is a lower bound" in md and raw["judge_used"] is False
    assert "lower bound" not in (root / "analysis" / "L" / "process.md").read_text()


def test_abstain_recall_follows_the_conflict_ruling():
    rows = [{"abstained": False, "gold_type": "abstain", "correct": True},  # conflict reported and flagged
            {"abstained": True, "gold_type": "abstain", "correct": True},
            {"abstained": False, "gold_type": "abstain", "correct": False},
            {"abstained": False, "gold_type": "abstain", "correct": None},  # judge failed: left out
            {"abstained": True, "gold_type": "number", "correct": False}]  # fmt: skip
    pr = report.abstention_pr(rows)
    assert pr["abstain_recall"] == pytest.approx(2 / 3, abs=1e-4) and pr["abstain_precision"] == 0.5


def test_spotcheck_sheet_is_blinded_to_the_system(toy, config):
    root, _ = toy
    run_report(toy, config)
    path = spotcheck.write_sheet("L", out_dir=root / "analysis" / "L", settings={**S, "spotcheck": {"size": 5, "seed": 1}})
    assert "system" not in path.read_text().splitlines()[0] and "omnirag" not in path.read_text()
    key = list(csv.DictReader((root / "analysis" / "L" / "spotcheck_key.csv").open()))
    assert {k["system"] for k in key} == {"omnirag"} and list(key[0]) == spotcheck.KEY


def test_ragflow_unsupported_and_converted_counts_are_table_notes(toy, config):
    root, runs = toy
    for system in ("ragflow", "ragflow_agentic"):
        put(runs, system, 1, "t1", "toy", answer="$100", context_captured=True)
    corpora = {"c1": {"counts": {"files": 10, "unsupported": 3, "converted": 2}}}
    (runs / "L" / "manifest.json").write_text(json.dumps({"label": "L", "systems_info": {
        "ragflow/1": {"ragflow": {"unsupported": "convert", "corpora": corpora}},
        "ragflow_agentic/1": {"ragflow": {"unsupported": "record", "corpora": corpora}}}}))  # fmt: skip
    raw = run_report(toy, config)
    md = (root / "analysis" / "L" / "table1_core.md").read_text()
    assert "ragflow: 3 of 10 corpus files were not ingested by RAGFlow (unsupported); 2 of them were uploaded" in md
    assert "ragflow_agentic: 3 of 10" in md and "(unsupported: record)" in md
    assert raw["gold_sha256"]["toy.jsonl"] == hashlib.sha256((root / "eval/gold/toy.jsonl").read_bytes()).hexdigest()


# =============================== Task 21: scorer fixes from live dev answers (E1_dev_v2) ===========================
# The real answers below are verbatim from runs/E1_dev_v2 (question, answer, gold of eval/gold/dev.jsonl).
DEV09_Q = "By how much does the Vision team's June GPU spend in the chart exceed the figure in its Q2 report?"
DEV09_A = ("The Vision team's June GPU spend in the chart ($7,242) exceeds the Q2 report figure ($6,900) by **$342** "
           "[sql:7d893b912f56] [sql:27b419aa7554].")  # fmt: skip
DEV18_Q = "By how much does the Speech team's July GPU spend in the chart exceed the figure in its Q3 report?"
DEV18_A = """The Speech team's July GPU spend in the chart ($5,126) exceeds the figure in its Q3 report ($4,600) by **$526** [calc:fb49008d5da4].

- Chart (charts__monthly_gpu_spend_by_team_png): $5,126 [sql:072307af5223]
- Q3 Report (reports__2026_q3_speech_report_docx): $4,600 [sql:0e46fe99c6fb]"""
DEV11_Q = (
    "In Q2, how many recorded runs needed sign-off under the compute policy but went ahead without an approval id?"
)
DEV11_A = """Two recorded runs in Q2 2026 exceeded the 512 GPU-hour approval threshold defined in the compute usage policy but proceeded without a valid approval ID [page:policies__compute_usage_policy_pdf:1] [sql:552e08fd83d2] [sql:6157507afae6]. 

Of the 12 runs that exceeded the threshold during the quarter, the two lacking sign-off were:
- 2 recorded runs needed sign-off under the compute policy but went ahead without an approval id [sql:552e08fd83d2].
- **R-00775** (SPC-ORCA project, 526.4 GPU-hours) [sql:7b5cbb0a9c39] [sql:6157507afae6]."""
DEV07_Q = "How much did the Speech team spend on conference registrations from January through March, in US dollars?"
DEV07_A = """The Speech team spent $5,878.95 USD on conference registrations from January through March 2026 [sql:227374910de2][calc:a4a924a2d0aa].

The breakdown is:

- **February 2026**: Bastian Lindqvist — $1,149.43 USD (Registration - MLSys Practitioners Meetup 2026) [sql:f99220aa05ed]
- **March 2026**: Tessa Takahashi — €601.39 EUR ≈ $628.51 USD (Registration - EuroSpeech Forum 2026) [sql:f99220aa05ed] [calc:1f679cf88d8d]"""
DEV15_Q = ("How much of its Q1 2026 GPU budget does project Ibis Contract Summarizer have left, that is, its Q1 budget "
           "minus the cost of all its billable runs (status completed, failed or cancelled) that started in Q1 2026, "
           "in USD?")  # fmt: skip
DEV15_A = """**Supporting details:**

- **Q1 2026 Billable Runs:** 40 runs total (25 from Jan-Feb 2026 [sql:b356f5df765b] + 15 from March 2026 [sql:21a27f4b0cd2]) with status completed, failed, or cancelled
- **Total Q1 2026 Billable Cost:** $6,984.90 [calc:74e1e9bf877e]
  - Project Ibis Contract Summarizer has $515.10 left of its Q1 2026 GPU budget [calc:a3410c2bda9a].
- **Remaining Budget:** $7,500 - $6,984.90 = $515.10 [calc:a3410c2bda9a]"""
DEV16_Q = ("Applying the travel policy edition in force on each expense date, how many per-diem expense lines dated in "
           "March 2026 exceed the per-diem cap once converted to USD at the FX rate of the expense month?")  # fmt: skip
DEV16_A = """- The original travel policy (effective 2026-01-01) was in force for March 2026, setting the per-diem cap at USD 85.00 per day [sql:67d9b6f05821] [sql:49e1299d70ad].
- All 20 per-diem expense lines in March 2026 were originally in USD, so no FX conversion was required [sql:03681b4a00ee].
- 7 of these lines exceeded the $85 cap:
  - EXP-0076: 110.74 USD (Per diem - New York, 2026-03-16) [sql:d5fb7756e6c1].
  - EXP-0102: 126.44 USD (Per diem - Austin, 2026-03-19) [sql:0c8d16b69459][sql:03681b4a00ee]
- The remaining 13 per-diem lines were at or below the $85 cap, ranging from 42.18 to 79.42 USD [sql:3148b12a223c]."""
DEV19_Q = ("In the first half of the year, how many recorded runs needed sign-off under the compute policy but went ahead "
           "without an approval id?")  # fmt: skip
DEV19_A = """Under the compute usage policy, any experiment exceeding 512 GPU-hours requires an approval ID [sql:bcfdfb1b1c23]. The 3 violations were:
- 1 run in the Jan–Feb legacy table (R-00150, 37032 GPU-minutes) [sql:1a10fa794097]
- 2 runs in the Mar–Jun main table (R-00745 at 718.0 hours and R-00775 at 526.4 hours) [sql:230772c3f78f]"""
DEV12_A = """The project "Orca Data Pipeline" does not exist in the available data [chunk:wiki__project_index_md:c1]. The project index contains only 12 projects.

Since no such project exists in the sources, the total GPU cost is **$0** (project not found in data)."""


@pytest.mark.parametrize(
    ("question", "answer", "gold", "cand"),
    [(DEV09_Q, DEV09_A, gnum(342.29, "USD", 0.02), 342.0), (DEV18_Q, DEV18_A, gnum(526.35, "USD", 0.02), 526.0)],
)  # fmt: skip
def test_t21_aside_parentheses_are_not_negatives_and_the_bold_number_is_the_answer(question, answer, gold, cand):
    r = score_answer(qout(answer, question), gold, S)
    assert r["correct"] is True and r["ambiguous"] is False
    assert r["candidates"] == [cand] and r["signal"] == "bold"
    assert [c["value"] for c in extract_numbers("in the chart ($7,242) exceeds the report ($6,900)")] == [7242, 6900]


def test_t21_genuine_accounting_negatives_still_read_negative():
    g = gnum(-187739, "", 0.01)
    for text in ("(187,739)", "Answer: (187,739)", "**Answer:** ($187,739)", "Net loss: (187,739)",
                 "Net change was (187,739)."):  # fmt: skip
        r = score_answer(qout(text), g, S)
        assert r["correct"] and r["candidates"] == [-187739.0], text
    assert not score_answer(qout("(187,739)"), gnum(187739, "", 0.01), S)["correct"]
    # an aside amount in prose is positive: no false negative sign
    assert extract_numbers("The deficit (187,739) was large")[0]["value"] == 187739.0


def test_t21_spelled_out_count_at_the_start_of_the_lead():
    r = score_answer(qout(DEV11_A, DEV11_Q), gnum(2, "runs", 0), S)
    assert r["correct"] is True and r["candidates"] == [2.0] and r["signal"] == "counted_noun"
    assert score_answer(qout("Seven.", "How many runs?"), gnum(7, "runs", 0), S)["correct"]
    assert score_answer(qout("There were a dozen runs in May."), gnum(12, "runs", 0), S)["correct"]


def test_t21_number_words_only_for_counts_and_only_at_the_start_or_before_the_noun():
    # never for money
    r = score_answer(qout("Two vendors were paid $5 in total."), gnum(2, "USD", 0.005), S)
    assert not r["correct"] and r["candidates"] == [5.0]
    # a count gold, but the word is neither at the start nor before the counted noun
    r = score_answer(qout("After review, two remained."), gnum(2, "runs", 0), S)
    assert not r["correct"]
    assert score_answer(qout("Answer: two"), gnum(2, "runs", 0), S)["correct"]  # the start of a labelled answer
    # without a unit (no counted noun) a gold is not a count: no word reading
    assert not score_answer(qout("Two."), gnum(2, "", 0), S)["correct"]
    # the range comes from eval/scoring.yaml
    assert S["number_words"]["max"] == 20 and S["number_words"]["dozen"] is True
    narrow = {**S, "number_words": {"max": 5, "dozen": False}}
    assert score_answer(qout("Five runs failed."), gnum(5, "runs", 0), narrow)["correct"]
    assert not score_answer(qout("Seven runs failed."), gnum(7, "runs", 0), narrow)["correct"]
    assert not score_answer(qout("A dozen runs failed."), gnum(12, "runs", 0), narrow)["correct"]


def test_t21_dates_and_citation_ids_do_not_make_the_lead_ambiguous():
    r = score_answer(qout(DEV07_A, DEV07_Q), gnum(5878.95, "USD", 0.005), S)
    assert r["correct"] is True and r["ambiguous"] is False and r["candidates"] == [5878.95]
    for text in ("The spend was $1,200 in Q3 2026.", "The spend was $1,200 from Feb 4, 2026 to 2026-03-31.",
                 "The spend was $1,200 [doc:20261234] [x:99, y:7].", "As of 4 March 2026 the spend was $1,200."):  # fmt: skip
        r = score_answer(qout(text), gnum(1200, "USD", 0.005), S)
        assert r["correct"] and not r["ambiguous"], text
    # a day number followed by a word is not a date: the count stays a candidate
    assert score_answer(qout("In March 7 runs failed."), gnum(7, "runs", 0), S)["correct"]
    # a gold that is a year keeps year numbers
    assert score_answer(qout("The project started in 2024."), gnum(2024, "", 0), S)["correct"]
    # a lead made only of a date falls back to the unmasked number rather than none
    assert score_answer(qout("2026"), gnum(2026, "", 0), S)["correct"]


def test_t21_heading_lead_is_skipped_but_a_buried_answer_is_not_rescued():
    # dev-15: the heading line is skipped; the first content line is a breakdown with several values -> judge
    r = score_answer(qout(DEV15_A, DEV15_Q), gnum(515.1, "USD", 0.005), S)
    assert r["matched_in"] == "lead" and r["ambiguous"] and r["correct"] is False and r["candidates"] == [40.0]
    assert r["method"] == "number_ambiguous_nojudge"
    assert score_answer(qout("### Result\n\nThe total is 42 runs."), gnum(42, "runs", 0), S)["correct"]
    assert score_answer(qout("**Summary:**\nThe total is 42."), gnum(42, "", 0), S)["correct"]
    # a heading that carries the number is the answer, not skipped
    assert score_answer(qout("### 42 runs\nother 7"), gnum(42, "runs", 0), S)["correct"]


@pytest.mark.parametrize(
    ("question", "answer", "gold"),
    [(DEV16_Q, DEV16_A, gnum(7, "expense lines", 0)), (DEV19_Q, DEV19_A, gnum(3, "runs", 0))],
)  # fmt: skip
def test_t21_threshold_first_count_answers_go_to_the_judge_not_wrong(question, answer, gold, config, tmp_path):
    r = score_answer(qout(answer, question), gold, S)
    assert r["ambiguous"] and r["matched_in"] == "lead+body_count" and r["method"] == "number_ambiguous_nojudge"
    assert r["correct"] is False and r["needs_judge"]
    assert score_answer(qout(answer, question), gold, S, scripted_judge(config, tmp_path, 1.0))["correct"] is True


def test_t21_counted_noun_patterns():
    q = "How many per-diem expense lines exceed the cap?"
    g = gnum(7, "expense lines", 0)
    for text in ("The cap is $85 and 7 of these lines exceeded it.", "Exceeding the $85 cap: 7 per-diem expense lines.",
                 "7 lines exceeded the $85 cap."):  # fmt: skip
        r = score_answer(qout(text, q), g, S)
        assert r["correct"] and r["signal"] == "counted_noun", text
    g3 = gnum(3, "runs", 0)
    assert score_answer(qout("The policy threshold is 512 GPU-hours; the 3 runs were R-1, R-2, R-3."), g3, S)["correct"]
    # "3 of the 12 runs": the total 12 is a competing bare number, so the judge decides (fix round 1)
    assert score_answer(qout("3 of the 12 runs failed."), g3, S)["ambiguous"]
    # a count answer that leads with the number keeps its verdict even when the body breaks it down
    assert score_answer(qout("**21** runs failed.\n- 5 runs on X\n- 16 runs on Y"), gnum(21, "runs", 0), S)["correct"]


def test_t21_restated_total_is_not_the_count():
    # "Of 12 runs, 3 failed": 12 is the total the count is taken from, never a correct answer by restatement
    for text in ("Of 12 runs, 3 failed.", "Out of the 12 runs, 3 failed.", "3 of the 12 runs failed."):
        r = score_answer(qout(text, "How many runs failed?"), gnum(12, "runs", 0), S)
        assert r["correct"] is not True, text
    r = score_answer(qout("Of 12 runs, 3 failed.", "How many runs failed?"), gnum(12, "runs", 0), S)
    assert r["ambiguous"] and r["method"] == "number_ambiguous_nojudge"


def test_t21_hedges_between_values_stay_ambiguous():
    g = gnum(342.29, "USD", 0.02)
    for text in ("It is either $342 or $526.", "It is either **$342** or **$526**.", "Between $300 and $342."):
        r = score_answer(qout(text), g, S)
        assert r["ambiguous"] and r["correct"] is False, text
    r = score_answer(qout("Either 2 runs or 3 runs failed."), gnum(2, "runs", 0), S)
    assert r["ambiguous"] and r["correct"] is False


def test_t21_year_in_the_lead_does_not_hide_a_wrong_value():
    # dev-13: "Q3 2026" made the lead ambiguous; now the (wrong) bolded value is scored
    a = ("The code review assistant (project LNG-PLOVER) has **$1,521.89** of its Q3 2026 GPU budget remaining "
         "[sql:552d79ee5e51][calc:ef1403258ff1].")  # fmt: skip
    r = score_answer(qout(a, "How much of its Q3 GPU budget does the code review assistant have left?"),
                     gnum(1667.96, "USD", 0.005), S)  # fmt: skip
    assert r["correct"] is False and not r["ambiguous"] and r["candidates"] == [1521.89]


def test_t21_non_existence_lead_without_abstention_is_counted_in_the_report(toy, config):
    from eval.score import absence_unflagged

    assert absence_unflagged({"answer": DEV12_A, "abstained": False}, S)
    assert not absence_unflagged({"answer": DEV12_A, "abstained": True}, S)
    assert not absence_unflagged({"answer": "The total is $100.", "abstained": False}, S)
    root, runs = toy
    put(runs, "omnirag", 1, "t1", "toy", answer=DEV12_A)
    raw = run_report(toy, config, use_judge=False)
    t1 = {r["system"]: r for r in raw["tables"]["table1_core"]}
    assert t1["omnirag"]["absence_unflagged"] == 1 and t1["bm25rag"]["absence_unflagged"] == 0
    md = (root / "analysis" / "L" / "table1_core.md").read_text()
    assert "1 answer(s) assert non-existence in their lead" in md and "omnirag:t1" in md
    assert raw["scoring_notes"] and "does not exist" in raw["scoring_notes"][0]
    # the abstention flag still decides correctness: the answer is scored as an answer ($0 is wrong)
    rec = next(x for x in raw["records"] if x["system"] == "omnirag" and x["qid"] == "t1" and x["rep"] == 1)
    assert rec["absence_unflagged"] and rec["correct"] is False


def test_t21_score_cli_has_an_output_dir(toy, config, monkeypatch):
    from eval import score

    root, runs = toy
    seen = {}
    monkeypatch.setattr(report, "write_all", lambda label, **kw: seen.update(kw) or {"judge": None})
    assert score.main(["--label", "L", "--no-judge", "--runs-dir", str(runs), "--out-dir", str(root / "x")]) == 0
    assert seen["out_dir"] == str(root / "x") and seen["use_judge"] is False


def test_score_cli_applies_config_overrides(toy, monkeypatch, capsys):
    from eval import score

    root, runs = toy
    seen = {}
    monkeypatch.setattr(report, "write_all", lambda label, **kw: seen.update(kw) or {"judge": None})
    argv = ["--label", "L", "--no-judge", "--runs-dir", str(runs), "--config", str(FIXTURE_CONFIG),
            "--override", "judge.usd_cap=7.5", "--override", "endpoints.course_api.model=judge-x"]
    assert score.main(argv) == 0
    cfg = seen["config"]
    assert cfg.judge.usd_cap == 7.5 and cfg.endpoints["course_api"].model == "judge-x"
    assert score.main(["--label", "L", "--no-judge", "--config", str(FIXTURE_CONFIG), "--override", "judge.bogus=1"]) == 2
    assert "eval.score:" in capsys.readouterr().err


# --- Task 21 fix round 1: bold and counted-noun signals never override competing values (when in doubt: judge) ---
def _amb(text, gold, question="Q?"):
    r = score_answer(qout(text, question), gold, S)
    return r["ambiguous"] is True and r["correct"] is False and r["method"] == "number_ambiguous_nojudge"


def _amb_raw(text, gold):
    from eval.score import score_number

    return score_number(text, gold, S, "")["correct"] is None


@pytest.mark.parametrize(
    ("text", "gold"),
    [("The answer is **$4.2M** (or **$5.0M** per the wiki).", gnum(5.0, "USD million", 0.01)),
     ("The answer is **$4.2M** (or **$5.0M** per the wiki).", gnum(4.2, "USD million", 0.01)),
     ("Answer: **$4.2M** or **$5.0M**.", gnum(5.0, "USD million", 0.01)),
     ("Answer: **$4.2M** or **$5.0M**.", gnum(4.2, "USD million", 0.01)),
     ("**Answer:** **$4.2M** or **$5.0M**.", gnum(5.0, "USD million", 0.01)),
     ("**Answer:** **$4.2M** or **$5.0M**.", gnum(4.2, "USD million", 0.01)),
     ("The answer is **21** runs (the wiki says **22** runs).", gnum(21, "runs", 0)),
     ("The answer is **21** runs (the wiki says **22** runs).", gnum(22, "runs", 0))],
)  # fmt: skip
def test_t21f_c1_label_keeps_bold_and_two_bold_values_are_ambiguous(text, gold):
    assert _amb_raw(text, gold) and _amb(text, gold)


def test_t21f_c1_label_markup_still_reads_single_values():
    from eval.score import labelled_answer

    assert labelled_answer("The answer is **$4.2M** (or **$5.0M** per the wiki).").startswith("**$4.2M**")
    assert labelled_answer("**Answer:** **$4.2M** or **$5.0M**.").startswith("**$4.2M**")
    assert score_answer(qout("**Answer:** **42**"), gnum(42, "", 0), S)["correct"]
    assert score_answer(qout("Answer: **$342**"), gnum(342.29, "USD", 0.02), S)["correct"]


@pytest.mark.parametrize(
    ("text", "gold"),
    [("It was not 5 runs; it was 6.", 5), ("There were 6 failures instead of the reported 5 runs.", 5),
     ("Of these, 3 failed; 2 runs were later retried.", 2), ("Not 5 runs but 6 runs.", 5),
     ("6, rather than the 5 runs listed in the wiki.", 5), ("3 failed, and 2 runs were retried.", 2),
     ("12 runs were checked; 3 failed.", 12), ("Three, according to the table; the wiki lists 5 runs.", 5)],
)  # fmt: skip
def test_t21f_c2_counted_noun_never_overrides_a_competing_value(text, gold):
    assert _amb(text, gnum(gold, "runs", 0)), text


def test_t21f_c2_counted_noun_resolves_only_against_dates_years_and_other_units():
    # E1_dev_localverify dev-11 (verbatim): the bold is contrasted ("but"), the counted-noun rule still resolves it
    a = ("In Q2 2026, **2** recorded runs exceeded the 512 GPU-hour sign-off threshold under the compute policy but "
         "proceeded without an approval id [sql:932826a00bf6].")  # fmt: skip
    r = score_answer(qout(a, DEV11_Q), gnum(2, "runs", 0), S)
    assert r["correct"] and r["signal"] == "counted_noun"
    assert score_answer(qout(DEV11_A, DEV11_Q), gnum(2, "runs", 0), S)["correct"]  # 512 GPU-hour is another unit
    assert score_answer(qout("In Q2 2026, 3 runs used $512 and 40 GPU-hours."), gnum(3, "runs", 0), S)["correct"]
    assert score_answer(qout("7 lines exceeded the 85% cap."), gnum(7, "expense lines", 0), S)["correct"]


def test_t21f_i2_bold_with_a_contrast_is_ambiguous():
    for text in ("Revenue was $4.2M, though another estimate says **$5.0M**.",
                 "Revenue was **$4.2M**, though another estimate says $5.0M.",
                 "Revenue was **$4.2M**, but the wiki says $5.0M.", "It was **21** runs, or possibly 22 runs."):  # fmt: skip
        for v, unit, tol in ((5.0, "USD million", 0.01), (4.2, "USD million", 0.01), (21, "runs", 0), (22, "runs", 0)):
            if ("runs" in text) == (unit == "runs"):
                assert _amb(text, gnum(v, unit, tol)), (text, v)


def test_t21f_i1_a_committed_first_sentence_is_the_answer():
    assert score_answer(qout("The count is 23. Of these, 22 runs were completed."), gnum(23, "runs", 0), S)["correct"]
    r = score_answer(qout("The count is 23. Of these, 22 runs were completed."), gnum(22, "runs", 0), S)
    assert r["correct"] is False and not r["ambiguous"]
    assert score_answer(qout("The count is 23.\n\nBreakdown: 20 runs on A and 3 runs on B."), gnum(23, "runs", 0), S)[
        "correct"
    ]
    # a first sentence with a second value is not a commitment
    assert _amb("The count is 23, or 24. Of these, 22 runs were completed.", gnum(23, "runs", 0))
    # no "by X" rule: the aside amount keeps the lead ambiguous
    assert _amb("The chart ($7,242) exceeds the table by $342.29.", gnum(342.29, "USD", 0.01))


def test_t21f_minors_bold_year_and_year_heading():
    assert score_answer(qout("Per the **2026** report, 5 runs failed."), gnum(5, "runs", 0), S)["correct"]
    assert score_answer(qout("### Results for 2026\n\n7 runs failed."), gnum(7, "runs", 0), S)["correct"]
    assert score_answer(qout("### Results for Q3 2026\n\n7 runs failed."), gnum(7, "runs", 0), S)["correct"]
    # known limitation kept from the old scorer: "total (...)" reads as a value position, so it is negative
    assert extract_numbers("The total ($1,234.00) was reported.")[0]["value"] == -1234.0


# --- Task 21 fix round 2: same-dimension values compete; correction markers block commitment ----------------------
@pytest.mark.parametrize(
    ("text", "value", "unit"),
    [("The trip took 2 weeks, though the wiki says 10 days.", 2, "weeks"),
     ("It took 45 minutes, or 1 hour per the wiki.", 45, "minutes"),
     ("The job ran 12 hours, though the log shows 14 hrs.", 12, "hours"),
     ("They drove 26 miles, though the map says 30 mi.", 26, "miles"),
     ("There is no data on 5 runs.", 5, "runs"),
     ("Except for 5 runs, all passed.", 5, "runs")],
)  # fmt: skip
def test_t21f2_same_dimension_values_and_negators_compete(text, value, unit):
    assert _amb(text, gnum(value, unit, 0)), text
    if unit != "runs":  # with the gold's own tolerance (not a count gold) too
        assert _amb(text, gnum(value, unit, 0.01)), text


def test_t21f2_other_dimension_and_single_values_still_resolve():
    assert score_answer(qout(DEV11_A, DEV11_Q), gnum(2, "runs", 0), S)["correct"]
    lv = ("In Q2 2026, **2** recorded runs exceeded the 512 GPU-hour sign-off threshold under the compute policy but "
          "proceeded without an approval id [sql:932826a00bf6].")  # fmt: skip
    assert score_answer(qout(lv, DEV11_Q), gnum(2, "runs", 0), S)["correct"]
    assert score_answer(qout("3 runs used 512 GPU-hours."), gnum(3, "runs", 0), S)["correct"]
    assert score_answer(qout("The roster has 6 weeks with Dana as primary."), gnum(6, "weeks", 0), S)["correct"]
    assert score_answer(qout("6 weeks."), gnum(6, "weeks", 0), S)["correct"]
    assert S["unit_dimensions"]["time"] and "weeks" in S["unit_dimensions"]["time"]


@pytest.mark.parametrize(
    "text",
    ["The count is 23. Actually, it is 22 runs.", "The count is 23. However, only 22 runs are valid.",
     "The count is 23.\n\nCorrection: the count is 22.", "There were 23 runs. Wait, that's wrong: there were 22 runs."],
)  # fmt: skip
def test_t21f2_correction_markers_block_commitment(text):
    for v in (22, 23):
        assert _amb(text, gnum(v, "runs", 0)), (text, v)


def test_t21f2_plain_lead_without_correction_marker_is_unchanged():
    assert score_answer(qout("The count is 23. Of these, 22 runs were completed."), gnum(23, "runs", 0), S)["correct"]
    assert score_answer(qout("The count is 23.\n\nBreakdown: 20 runs on A and 3 runs on B."), gnum(23, "runs", 0), S)[
        "correct"
    ]


# --- Task 24: verification statuses, summary and draft-vs-final accuracy --------------------------------------------
def _summary(draft_claims=2, **kw):
    return {"draft": {"claims": draft_claims, "cited": 1, "uncited": 1}, "final": {"claims": 1, "cited": 1},
            "statuses": {}, "cited_by_verifier": 2, "text_changed": 1, "lead": "revised", "matched_on_recheck": 1,
            "numbers": {"match": 3, "mismatch": 1, "unconfirmed": 0, "unverifiable": 2, "kept_from_round_0": 0,
                        "matched_on_recheck": 1},
            "work": {"recomputes": 4, "reviser_calls": 1}, "abstained": False, **kw}  # fmt: skip


def _span(qid, answer, claims=2):
    return json.dumps({"run_id": "1", "qid": qid, "component": "verify", "kind": "step", "name": "verify",
                       "input": {"question": "Q?", "answer": answer, "claims": claims}}) + "\n"  # fmt: skip


@pytest.fixture
def ver(toy, config):
    _root, runs = toy
    ok = [{"text": "Total is $100.", "evidence_ids": [], "status": "failed_kept"}]
    # t1: draft wrong ($150) -> final right ($100); the draft is in the trace (the record's trace_path is stale)
    put(runs, "omnirag", 1, "t1", "toy", answer="Total is $100.", claims=ok, verification_summary=_summary(),
        trace_path="/gone/trace.jsonl")  # fmt: skip
    # t4: draft right -> final wrong; t3: draft carried in the record itself, unchanged
    put(runs, "omnirag", 1, "t4", "toyfmt", answer="5", verification_summary=_summary(), trace_path="/gone/t.jsonl")
    put(runs, "omnirag", 1, "t3", "toyfmt", answer="Cirrus", draft_answer="Cirrus", verification_summary=_summary())
    # t2: the draft abstained, verification skipped: the draft is the answer
    put(runs, "omnirag", 1, "t2", "toy", answer="Cannot determine.", abstained=True, abstain_reason="not_in_data",
        verification_summary={"skipped": "the draft abstains"})  # fmt: skip
    (runs / "L" / "omnirag" / "1" / "trace.jsonl").write_text(
        _span("t1", "Total is $150.") + _span("t4", "4 messages") + _span("t4", "stale", claims=9))
    (runs / "L" / "omnirag" / "2").joinpath("t1.json").unlink()  # one rep left: pairs line up
    for q in ("t2", "t3"):
        (runs / "L" / "omnirag" / "2" / f"{q}.json").unlink()
    return toy


def test_t24_failed_kept_is_a_status_and_the_summary_is_read(ver, config):
    root, runs = ver
    recs = {(x["system"], x["qid"]): x for x in score_label("L", runs_dir=runs, root=root, config=config,
                                                            settings=S)["records"]}  # fmt: skip
    t1 = recs[("omnirag", "t1")]
    assert t1["status_tally"]["failed_kept"] == 1 and sum(t1["status_tally"].values()) == 1
    assert t1["ver_cited_by_verifier"] == 2 and t1["ver_matched_on_recheck"] == 1 and t1["ver_numbers_match"] == 3
    assert t1["ver_draft_claims"] == 2 and t1["ver_work_recomputes"] == 4
    assert recs[("bm25rag", "t1")]["ver_cited_by_verifier"] is None  # no summary: n/a, not 0
    f = report.process_fields([x for x in recs.values() if x["system"] == "omnirag"])
    assert f["claims_failed_kept"] == 1 and f["ver_cited_by_verifier"] == 6 and f["verified_results"] == 4
    assert report.process_fields([recs[("bm25rag", "t1")]])["ver_cited_by_verifier"] is None


def test_t24_draft_is_scored_with_the_final_scorer_and_transitions_reported(ver, config):
    root, runs = ver
    recs = {(x["system"], x["qid"]): x for x in score_label("L", runs_dir=runs, root=root, config=config,
                                                            settings=S)["records"]}  # fmt: skip
    t1, t4, t3, t2 = (recs[("omnirag", q)] for q in ("t1", "t4", "t3", "t2"))
    assert (t1["draft_source"], t1["draft_correct"], t1["correct"], t1["draft_transition"]) == \
        ("trace", False, True, "wrong_to_right")  # fmt: skip
    assert (t4["draft_correct"], t4["correct"], t4["draft_transition"]) == (True, False, "right_to_wrong")
    assert t4["draft_answer"] == "4 messages"  # the last verify span of the qid whose claim count matches is NOT "stale"
    assert (t3["draft_source"], t3["draft_transition"]) == ("record", "same")
    assert (t2["draft_source"], t2["draft_correct"], t2["draft_method"]) == ("same_as_final", True, "abstain")
    assert recs[("bm25rag", "t1")]["draft_correct"] is None and recs[("bm25rag", "t1")]["draft_transition"] is None
    # the draft goes through exactly the strict scorer: $150 vs gold 100 is wrong
    assert score_answer({"question": "Q?", "answer": "Total is $150."}, load_gold(root)["t1"], S)["correct"] is False


def test_t24_verification_table_pairs_draft_with_final(ver, config):
    root, runs = ver
    raw = report.write_all("L", config=config, runs_dir=runs, out_dir=root / "analysis" / "L", root=root,
                           settings={**S, "tables": {**S["tables"], "core_sets": ["toy"], "allformat_sets": ["toyfmt"]}},
                           use_judge=False)  # fmt: skip
    rows = {(x["system"], x["group"]): x for x in raw["tables"]["verification"]}
    om = rows[("omnirag", "all")]
    assert om["n_draft"] == 4 and om["wrong_to_right"] == 1 and om["right_to_wrong"] == 1 and om["same"] == 2
    assert om["accuracy_draft"] == 0.75 and om["accuracy_final"] == 0.75 and om["mcnemar_p"] == 1.0
    bm = rows[("bm25rag", "all")]
    assert bm["n_draft"] == 0 and bm["accuracy_draft"] is None and bm["mcnemar_p"] is None  # n/a, no crash
    trans = list(csv.DictReader((root / "analysis" / "L" / "verification_transitions.csv").open()))
    assert {(t["qid"], t["transition"]) for t in trans} == {("t1", "wrong_to_right"), ("t4", "right_to_wrong")}


def test_t24_a_trace_of_another_attempt_is_not_the_draft(ver, config):
    root, runs = ver
    (runs / "L" / "omnirag" / "1" / "trace.jsonl").write_text(_span("t1", "Total is $100.", claims=7))
    recs = {x["qid"]: x for x in score_label("L", runs_dir=runs, root=root, config=config,
                                             settings=S)["records"] if x["system"] == "omnirag"}  # fmt: skip
    assert recs["t1"]["draft_correct"] is None  # claim count 7 != summary's 2: n/a
