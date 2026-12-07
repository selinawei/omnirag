"""Task 28: the dev-set optimizer (eval/optimize.py) with a fake runner, scorer and optimizer model: held-out sets are
refused, patches are checked against the search space (re-asked once), the acceptance rule, the outputs, and no gold
answer text ever reaches the optimizer's prompt."""

import json
from pathlib import Path

import pytest
import yaml

from eval import optimize as opt
from omnirag.config import ConfigError, OptimizerSettings, load_config
from omnirag.llm import FakeTransport, fake_text
from tests.conftest import FIXTURE_CONFIG

GOLD = "GOLD-SECRET-ANSWER"


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


def record(qid, correct, *, latency=2.0, gold_type="number", abstained=False, removed=0, failed=0, draft=4):
    """A scorer record, gold fields included (as the real scorer writes them)."""
    return {"qid": qid, "set": "dev", "system": "omnirag", "rep": 1, "correct": correct, "correct_secondary": correct,
            "gold_type": gold_type, "gold_reason": f"{GOLD}-reason", "unit": "USD", "gold_answer": f"{GOLD}-{qid}",
            "judge_reason": f"the gold says {GOLD}", "abstained": abstained, "abstain_reason": None, "error": None,
            "answer": f"answer {qid}", "latency_s": latency,
            "verification_summary": {"draft": {"claims": draft}, "statuses": {"verified": draft - removed - failed,
                                                                              "removed": removed, "failed_kept": failed}}}  # fmt: skip


def result(qid, hit=0.5):
    return {"qid": qid, "rep": 1, "question": f"What is the cost of project {qid}?", "answer": f"answer {qid}",
            "abstained": False, "abstain_reason": None, "latency_s": 2.0,
            "claims": [{"text": "x", "status": "verified"}, {"text": "y", "status": "removed"}],
            "retrieval_feedback": {"k": 5, "verified_ids": 1, "search_calls": 2, "sql_calls": 1, "hit_at_k": hit,
                                   "mrr": hit, "ndcg_at_k": hit, "missed": 1, "missed_fused_ranks": [12],
                                   "verified_by_tool": {"search": 1}}}  # fmt: skip


def scenario(cfg):
    """Accuracy and latency by configuration (fixture top_k 8): top_k 9 helps; w_bm25 hurts; rrf_k 30 ties faster; main_turns 12 ties
    slower; search_max_k 12 improves but raises false support."""
    n_ok, latency, removed = 2, 2.0, 0
    r = cfg.retrieval
    if r["top_k"] == 9:
        n_ok += 1
    if float(r["w_bm25"]) != 1.0:
        n_ok -= 1
    if r["rrf_k"] == 30:
        latency = 1.0
    if cfg.limits["main_turns"] == 12:
        latency = 3.0
    if cfg.agent.search_max_k == 12:
        n_ok, removed = n_ok + 1, 2
    return [record(f"d{i}", i < n_ok, latency=latency, removed=removed if i == 0 else 0) for i in range(4)]


class Fakes:
    def __init__(self, replies, scenario=scenario, status="complete", cost=0.1):
        self.transport = FakeTransport([fake_text(json.dumps(r)) if isinstance(r, dict) else fake_text(r)
                                        for r in replies])  # fmt: skip
        self.scenario, self.status, self.cost = scenario, status, cost
        self.runs: list[tuple[str, dict]] = []
        self.configs: dict[str, object] = {}
        self.raise_on_run: Exception | None = None
        self.raise_on_score: Exception | None = None

    def run(self, label, cfg):
        if self.raise_on_run is not None:
            raise self.raise_on_run
        self.runs.append((label, {"top_k": cfg.retrieval["top_k"], "w_bm25": cfg.retrieval["w_bm25"]}))
        self.configs[label] = cfg
        return {
            "status": self.status,
            "spent_usd": self.cost,
            "stop_reason": None if self.status == "complete" else "x",
        }

    def score(self, label, cfg):
        if self.raise_on_score is not None:
            raise self.raise_on_score
        return {"records": self.scenario(cfg), "cost_usd": 0.0}

    def results(self, label):
        return [result(f"d{i}") for i in range(4)]

    def prompts(self):
        return ["\n".join(m["content"] for m in c["messages"]) for c in self.transport.calls]


def run_opt(tmp_path, fakes, rounds=2, **kw):
    args = {"sets": "dev", "rounds": rounds, "budget_usd": 10.0, "out_dir": tmp_path / "experiments" / "opt_t1",
            "config_path": FIXTURE_CONFIG, "runs_dir": tmp_path / "runs", "configs_dir": tmp_path / "configs",
            "run_fn": fakes.run, "score_fn": fakes.score, "results_fn": fakes.results, "transport": fakes.transport,
            "log": lambda m: None}  # fmt: skip
    return opt.optimize(**{**args, **kw})


def patch(p, why="hit@k is 0.5 and missed verified ids rank 12, just past top_k 8"):
    return {"patch": p, "rationale": why}


# --- held-out sets -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sets", ["core", "core_easy", "core_hard", "core_public", "allformat", "dev,core_hard"])
def test_refuses_held_out_sets(tmp_path, sets):
    fakes = Fakes([])
    with pytest.raises(opt.OptimizeError, match="development sets only"):
        run_opt(tmp_path, fakes, sets=sets)
    assert not fakes.runs and not fakes.transport.calls


def test_cli_refuses_core_with_exit_2(tmp_path, capsys):
    assert opt.main(["--set", "core", "--rounds", "1", "--budget-usd", "1", "--out", str(tmp_path / "o")]) == 2
    assert "development sets only" in capsys.readouterr().err


def test_dev_sets_pass_the_check():
    assert opt.check_sets("dev,dev_public,dev_formats") == ["dev", "dev_public", "dev_formats"]


# --- the search space and patch validation --------------------------------------------------------------------------
def test_space_lists_the_brief_keys_and_no_verification():
    space = opt.load_space()
    assert set(space.keys) == {
        "retrieval.top_k", "retrieval.chunk_words", "retrieval.overlap_words", "retrieval.w_bm25", "retrieval.w_dense",
        "retrieval.rrf_k", "agent.search_max_k", "limits.main_turns", "limits.node_steps", "limits.plan_concurrency",
        "limits.subagent_steps", "limits.reflection_rounds", "prompts.variant", "components.subagents"}  # fmt: skip
    assert space.keys["retrieval.chunk_words"]["reingest"] and space.keys["retrieval.overlap_words"]["reingest"]
    cfg = load_config()
    for key in space.keys:  # every key exists in the production config
        opt.config_value(cfg, key)


@pytest.mark.parametrize(
    "key",
    ["verify.rel_tol", "components.verification", "roles.local.answer", "budget.run_usd_cap", "limits.verifier_steps"],
)
def test_space_refuses_fixed_keys(tmp_path, key):
    path = tmp_path / "space.yaml"
    path.write_text(yaml.safe_dump({"keys": {key: {"type": "float", "min": 0, "max": 1}}}))
    with pytest.raises(opt.OptimizeError, match="may not be optimised"):
        opt.load_space(path)


def check(p, allow_reingest=False, tried=(), overrides=()):
    cfg = load_config(FIXTURE_CONFIG, list(overrides))

    def load(ov):
        return load_config(FIXTURE_CONFIG, [*overrides, *opt.as_overrides(ov)])

    return opt.validate_patch(patch(p), opt.load_space(), cfg, {}, load, allow_reingest=allow_reingest,
                              tried=list(tried))  # fmt: skip


@pytest.mark.parametrize(("p", "problem"), [
    ({"verify.rel_tol": 0.1}, "verify.rel_tol is not in the search space"),
    ({"limits.verifier_steps": 8}, "limits.verifier_steps is not in the search space"),
    ({"components.verification": False}, "is not in the search space"),
    ({"retrieval.query_instruction": "x"}, "is not in the search space"),
    ({"retrieval.top_k": 50}, "must be between 2 and 20"),
    ({"retrieval.top_k": 1}, "must be between 2 and 20"),
    ({"retrieval.top_k": "9"}, "must be an integer"),
    ({"retrieval.top_k": 8.5}, "must be an integer"),
    ({"retrieval.top_k": True}, "must be an integer"),
    ({"retrieval.w_bm25": 4.0}, "must be between 0.0 and 3.0"),
    ({"components.subagents": "no"}, "must be true or false"),
    ({"prompts.variant": "verbose"}, "must be one of default, minimal"),
    ({"retrieval.chunk_words": 400}, "needs re-ingestion"),
    ({"retrieval.rrf_k": 60}, "is already 60"),
    ({"retrieval.top_k": 9, "limits.main_turns": 12, "retrieval.rrf_k": 30, "limits.node_steps": 4}, "at most 3"),
    ({}, "the patch is empty"),
    ({"retrieval.top_k": 12}, "exceeds agent.search_max_k 10"),
    ({"retrieval.w_bm25": 0.0, "retrieval.w_dense": 0.0}, "cannot both be 0"),
])  # fmt: skip
def test_patch_validation_rejects(p, problem):
    got, _, problems = check(p)
    assert got is None and any(problem in x for x in problems), problems


def test_patch_validation_accepts_and_normalises():
    got, why, problems = check({"retrieval.top_k": 9.0, "retrieval.w_dense": 2, "components.subagents": False})
    assert problems == [] and got == {"retrieval.top_k": 9, "retrieval.w_dense": 2.0, "components.subagents": False}
    assert isinstance(got["retrieval.top_k"], int) and why.startswith("hit@k")
    assert check({"retrieval.chunk_words": 400}, allow_reingest=True)[0] == {"retrieval.chunk_words": 400}
    assert check({"retrieval.top_k": 9}, tried=[{"retrieval.top_k": 9}])[2] == [
        "this configuration was already evaluated; propose a different patch"]  # fmt: skip
    assert check({"retrieval.top_k": 9}, tried=[{"retrieval.top_k": 9}])[0] is None
    bad, _, problems = opt.validate_patch("not json", opt.load_space(), load_config(FIXTURE_CONFIG), {},
                                          lambda ov: None, allow_reingest=False, tried=[])  # fmt: skip
    assert bad is None and "JSON object" in problems[0]


# --- metrics and the acceptance rule --------------------------------------------------------------------------------
def metrics(acc, latency=2.0, fs=0.0, f1=None, floor=None, n=4):
    return {
        "questions": n,
        "accuracy": acc,
        "latency_mean_s": latency,
        "false_support": fs,
        "abstain_f1": f1,
        "abstain_f1_floor": floor,
    }


@pytest.mark.parametrize(("before", "after", "accepted", "why"), [
    (metrics(0.5, n=4), metrics(0.67, n=3), False, "scored question count changed"),  # a judge failure shrank it
    (metrics(0.5), metrics(0.75), True, "accuracy 0.5000 -> 0.7500"),
    (metrics(0.5, 2.0), metrics(0.5, 1.5), True, "latency 2.0 -> 1.5"),  # tie broken by latency
    (metrics(0.5, 2.0), metrics(0.5, 2.0), False, "did not strictly improve"),  # tie, same latency
    (metrics(0.5, 2.0), metrics(0.5, 2.5), False, "did not strictly improve"),  # tie, slower
    (metrics(0.75), metrics(0.5, 0.1), False, "accuracy dropped"),  # regression, even when faster
    (metrics(0.5, fs=0.1), metrics(0.75, fs=0.2), False, "false support rose"),
    (metrics(0.5, f1=0.8, floor=0.7), metrics(0.75, f1=0.6), False, "abstention F1 dropped by more than one question"),
    (metrics(0.5, f1=0.8, floor=0.7), metrics(0.75, f1=0.7), True, "accuracy"),  # one question's worth: allowed
])  # fmt: skip
def test_acceptance_rule(before, after, accepted, why):
    ok, reasons = opt.decide(before, after)
    assert ok is accepted and any(why in r for r in reasons), reasons


def test_set_metrics_false_support_and_abstention_f1():
    recs = [record("a", True, removed=1, failed=1, draft=4), record("b", False, draft=4),
            record("u1", True, gold_type="abstain", abstained=True), record("u2", False, gold_type="abstain"),
            record("c", False, abstained=True)]  # fmt: skip
    m = opt.set_metrics(recs, [result("a", 1.0), result("b", 0.0)])
    assert m["accuracy"] == 0.4 and m["false_support"] == round(2 / 20, 4) and m["draft_claims"] == 20
    # precision 1/2 (u1 right, c wrong), recall 1/2 -> F1 0.5; one more error: recall 0 -> 0, or precision 1/3 -> 0.4
    assert m["abstain_precision"] == 0.5 and m["abstain_recall"] == 0.5 and m["abstain_f1"] == 0.5
    assert m["abstain_f1_floor"] == 0.0
    assert m["feedback"]["hit_at_k"] == 0.5 and m["feedback"]["hit_at_k_failed_questions"] == 0.0
    assert m["feedback"]["missed_fused_rank_buckets"]["11-20"] == 2
    assert opt.set_metrics([record("a", True)], [])["abstain_f1"] is None  # no unanswerable question: no constraint


# --- the loop -------------------------------------------------------------------------------------------------------
def test_accepts_improvements_reverts_regressions_and_writes_outputs(tmp_path):
    fakes = Fakes([patch({"retrieval.top_k": 9}), patch({"retrieval.w_bm25": 1.5}, "bm25 ranks are low")])
    res = run_opt(tmp_path, fakes, rounds=2)
    assert res["overlay"] == {"retrieval.top_k": 9} and res["stop_reason"] is None
    # baseline (fixture top_k 8), round 1 candidate, round 2 candidate on top of the accepted overlay
    assert [r[1] for r in fakes.runs] == [{"top_k": 8, "w_bm25": 1.0}, {"top_k": 9, "w_bm25": 1.0},
                                          {"top_k": 9, "w_bm25": 1.5}]  # fmt: skip
    labels = [r[0] for r in fakes.runs]
    assert len(labels) == 3 and len(set(labels)) == 3 and all(x.startswith("opt_t1_") for x in labels)
    out = tmp_path / "experiments" / "opt_t1"
    history = [json.loads(x) for x in (out / "history.jsonl").read_text().splitlines()]
    assert [(h["round"], h["patch"], h["decision"]) for h in history] == [
        (1, {"retrieval.top_k": 9}, "accept"), (2, {"retrieval.w_bm25": 1.5}, "revert")]  # fmt: skip
    assert history[0]["before"]["accuracy"] == 0.5 and history[0]["after"]["accuracy"] == 0.75
    assert history[1]["reasons"][0].startswith("accuracy dropped") and history[1]["rationale"] == "bm25 ranks are low"
    overlay = tmp_path / "configs" / "optimized_t1.yaml"
    assert yaml.safe_load(overlay.read_text()) == {"retrieval": {"top_k": 9}}
    merged = load_config(FIXTURE_CONFIG, opt.as_overrides(res["overlay"]))
    assert merged.retrieval["top_k"] == 9 and merged.verify == load_config(FIXTURE_CONFIG).verify
    report = (out / "REPORT.md").read_text()
    assert "| round | patch |" in report and "accept" in report and "revert" in report and "0.5 → 0.75" in report
    assert all(cfg.budget.run_usd_cap == 10.0 for cfg in fakes.configs.values())  # min(fixture cap, budget)
    assert len(fakes.transport.calls) == 2 and all(c["temperature"] == 0 for c in fakes.transport.calls)


def test_tie_with_lower_latency_is_accepted_and_slower_tie_is_reverted(tmp_path):
    fakes = Fakes([patch({"limits.main_turns": 12}), patch({"retrieval.rrf_k": 30})])
    res = run_opt(tmp_path, fakes, rounds=2)
    assert res["overlay"] == {"retrieval.rrf_k": 30}
    hist = res["history"]
    assert [h["decision"] for h in hist] == ["revert", "accept"]


def test_false_support_rise_is_reverted_even_when_accuracy_improves(tmp_path):
    fakes = Fakes([patch({"agent.search_max_k": 12})])
    res = run_opt(tmp_path, fakes, rounds=1)
    (h,) = res["history"]
    assert h["after"]["accuracy"] > h["before"]["accuracy"] and h["decision"] == "revert"
    assert any("false support rose" in r for r in h["reasons"]) and res["overlay"] == {}


def test_invalid_patch_is_reasked_once(tmp_path):
    fakes = Fakes([patch({"verify.rel_tol": 0.5}), patch({"retrieval.top_k": 9})])
    res = run_opt(tmp_path, fakes, rounds=1)
    assert res["overlay"] == {"retrieval.top_k": 9} and len(fakes.transport.calls) == 2
    second = fakes.transport.calls[1]["messages"]
    assert second[-2]["role"] == "assistant" and "verify.rel_tol is not in the search space" in second[-1]["content"]


def test_two_invalid_patches_stop_the_optimisation(tmp_path):
    fakes = Fakes([patch({"retrieval.top_k": 99}), "not json at all"])
    res = run_opt(tmp_path, fakes, rounds=3)
    assert "no valid patch twice" in res["stop_reason"] and res["overlay"] == {}
    assert len(fakes.runs) == 1 and len(fakes.transport.calls) == 2  # only the baseline ran
    (h,) = res["history"]
    assert h["decision"] == "invalid" and h["problems"]
    assert yaml.safe_load((tmp_path / "configs" / "optimized_t1.yaml").read_text()) == {}


def test_gold_text_never_reaches_the_optimizer_prompt(tmp_path):
    fakes = Fakes([patch({"retrieval.top_k": 9}), patch({"retrieval.rrf_k": 30})])
    run_opt(tmp_path, fakes, rounds=2)
    prompts = fakes.prompts()
    assert len(prompts) == 2
    for p in prompts:
        assert GOLD not in p and "gold" not in p.lower()
        assert "What is the cost of project d3?" in p and '"correct": false' in p  # questions + correct bits allowed
        assert "hit@k" in p and '"hit_at_k": 0.5' in p  # the ranking feedback is in it


def test_resume_continues_from_history(tmp_path):
    run_opt(tmp_path, Fakes([patch({"retrieval.top_k": 9})]), rounds=1)
    fakes = Fakes([patch({"retrieval.rrf_k": 30})])
    res = run_opt(tmp_path, fakes, rounds=2)
    assert [h["round"] for h in res["history"]] == [1, 2] and len(fakes.transport.calls) == 1
    assert fakes.runs[0][1]["top_k"] == 9  # the accepted overlay is the starting point
    assert res["overlay"] == {"retrieval.top_k": 9, "retrieval.rrf_k": 30}
    assert run_opt(tmp_path, Fakes([]), rounds=2)["history"] == res["history"]  # nothing left to do


def test_budget_and_incomplete_runs_stop_cleanly(tmp_path):
    fakes = Fakes([patch({"retrieval.top_k": 9})], cost=5.0)
    res = run_opt(tmp_path, fakes, rounds=3, budget_usd=4.0)
    assert res["stop_reason"].startswith("budget reached") and len(fakes.runs) == 1 and not fakes.transport.calls
    fakes = Fakes([], status="stopped")
    res = run_opt(tmp_path / "b", fakes, rounds=1)
    assert "ended stopped" in res["stop_reason"] and "rerun the command" in res["stop_reason"]


def test_missing_optimizer_role_is_a_config_error(tmp_path):
    text = FIXTURE_CONFIG.read_text().replace("    optimizer: local_answer\n", "")
    path = tmp_path / "config.yaml"
    path.write_text(text)
    fakes = Fakes([])
    with pytest.raises(ConfigError, match="role 'optimizer' has no endpoint in mode 'local'"):
        run_opt(tmp_path, fakes, config_path=path)
    assert not fakes.runs


def test_optimizer_settings_and_role_in_default_config():
    cfg = load_config()
    assert cfg.optimizer == OptimizerSettings() and cfg.roles["local"]["optimizer"] == cfg.roles["local"]["answer"]
    assert "optimizer" in cfg.roles["api"]
    with pytest.raises(ConfigError):
        load_config(FIXTURE_CONFIG, ["optimizer.max_failed_questions=-1"])


def test_label_comes_from_the_out_directory():
    assert opt.label_from_out(Path("experiments/opt_round1")) == "round1"
    assert opt.label_from_out(Path("experiments/plain")) == "plain"


def test_optimizer_never_imported_by_omnirag():
    root = Path(__file__).resolve().parents[1] / "omnirag"
    assert not any("eval" in line and "import" in line and "from eval" in line
                   for f in root.rglob("*.py") for line in f.read_text().splitlines())  # fmt: skip


# --- review fixes: resume, budget across invocations, held state ------------------------------------------------------
def out_dir(tmp_path):
    return tmp_path / "experiments" / "opt_t1"


def test_budget_carries_over_between_invocations(tmp_path):
    run_opt(tmp_path, Fakes([patch({"retrieval.top_k": 9})], cost=3.0), rounds=1)  # baseline + one candidate: $6
    state = json.loads((out_dir(tmp_path) / "state.json").read_text())
    assert state["spent_usd"]["runs"] == 6.0 and state["spent_usd"]["total"] == 6.0
    assert json.loads((out_dir(tmp_path) / "history.jsonl").read_text())["spent_usd"] == 6.0
    fakes = Fakes([patch({"retrieval.rrf_k": 30})], cost=3.0)
    res = run_opt(tmp_path, fakes, rounds=3, budget_usd=6.0)
    assert res["stop_reason"].startswith("budget reached") and res["spent_usd"] == 6.0
    assert not fakes.runs and not fakes.transport.calls  # the baseline is not run again, nothing new starts


def test_baseline_is_not_reevaluated_on_resume(tmp_path):
    run_opt(tmp_path, Fakes([patch({"retrieval.top_k": 9})]), rounds=1)
    fakes = Fakes([patch({"retrieval.rrf_k": 30})])
    run_opt(tmp_path, fakes, rounds=2)
    assert len(fakes.runs) == 1 and fakes.runs[0][1]["top_k"] == 9  # only round 2's candidate ran


def test_run_mismatch_and_scoring_errors_stop_cleanly(tmp_path):
    from eval.run import RunMismatch
    from omnirag.llm import BudgetExceeded

    fakes = Fakes([])
    fakes.raise_on_run = RunMismatch("label 'x' has results from a different setup (code_trees.configs: a -> b)")
    res = run_opt(tmp_path, fakes, rounds=1)
    assert "cannot resume" in res["stop_reason"] and "different setup" in res["stop_reason"]
    fakes = Fakes([])
    fakes.raise_on_score = BudgetExceeded("judge spend cap reached")
    res = run_opt(tmp_path / "b", fakes, rounds=1)
    assert res["stop_reason"].startswith("scoring opt_t1_") and "judge spend cap" in res["stop_reason"]
    assert not (tmp_path / "configs" / "optimized_t1.yaml").exists()  # resumable: configs/ untouched


def test_configs_overlay_is_written_only_when_finished(tmp_path):
    def scenario_then_stop(cfg):
        if cfg.retrieval["rrf_k"] == 30:
            raise_budget()
        return scenario(cfg)

    def raise_budget():
        from omnirag.llm import BudgetExceeded

        raise BudgetExceeded("judge spend cap reached")

    fakes = Fakes([patch({"retrieval.top_k": 9}), patch({"retrieval.rrf_k": 30})], scenario=scenario_then_stop)
    res = run_opt(tmp_path, fakes, rounds=2)
    assert res["final"] is False and res["overlay"] == {"retrieval.top_k": 9}
    assert not (tmp_path / "configs" / "optimized_t1.yaml").exists()
    assert yaml.safe_load((out_dir(tmp_path) / "overlay.yaml").read_text()) == {"retrieval": {"top_k": 9}}
    fakes = Fakes([patch({"retrieval.rrf_k": 30})])  # the rerun redoes round 2 (its proposal was not recorded)
    res = run_opt(tmp_path, fakes, rounds=2)
    assert res["final"] is True and res["overlay"] == {"retrieval.top_k": 9, "retrieval.rrf_k": 30}
    assert yaml.safe_load((tmp_path / "configs" / "optimized_t1.yaml").read_text()) == {
        "retrieval": {"rrf_k": 30, "top_k": 9}
    }


def test_set_spec_is_part_of_the_run_and_a_mismatch_is_refused(tmp_path):
    a, b = Fakes([]), Fakes([])
    run_opt(tmp_path / "a", a, rounds=0)
    run_opt(tmp_path / "b", b, rounds=0, limit=2)
    assert a.runs[0][0] != b.runs[0][0]  # same config, another question scope: another runner label
    with pytest.raises(opt.OptimizeError, match="was optimised on"):
        run_opt(tmp_path / "a", Fakes([]), rounds=1, sets="dev_public")


def test_cached_metrics_of_other_code_stop_the_optimisation(tmp_path, monkeypatch):
    run_opt(tmp_path, Fakes([patch({"retrieval.top_k": 9})]), rounds=1)
    state = json.loads((out_dir(tmp_path) / "state.json").read_text())
    now = opt.code_state()
    assert all(e["code"] == now for e in state["evaluated"].values())  # recorded with every evaluation
    fakes = Fakes([patch({"retrieval.rrf_k": 30})])
    other = {**now, "code_trees": {**now["code_trees"], "omnirag": "000000000000"}}
    monkeypatch.setattr(opt, "code_state", lambda: other)
    res = run_opt(tmp_path, fakes, rounds=2)
    assert "cannot resume" in res["stop_reason"] and "start a new --out" in res["stop_reason"]
    assert "code_trees.omnirag: " in res["stop_reason"] and "-> 000000000000" in res["stop_reason"]
    assert not fakes.runs and not fakes.transport.calls
    monkeypatch.setattr(opt, "code_state", lambda: now)  # an entry without code: the label's manifest decides
    for e in state["evaluated"].values():
        del e["code"]
    (out_dir(tmp_path) / "state.json").write_text(json.dumps(state))
    res = run_opt(tmp_path, Fakes([]), rounds=2)
    assert "cannot resume" in res["stop_reason"] and "no code recorded" in res["stop_reason"]
    for label in state["evaluated"]:  # as the runner writes them
        (tmp_path / "runs" / label).mkdir(parents=True)
        (tmp_path / "runs" / label / "manifest.json").write_text(json.dumps({"label": label, **now}))
        assert opt.code_of_manifest(tmp_path / "runs" / label / "manifest.json") == now
    fakes = Fakes([patch({"retrieval.rrf_k": 30})])
    res = run_opt(tmp_path, fakes, rounds=2)  # the manifest's code is this code: the cached metrics count
    assert res["stop_reason"] is None and len(fakes.runs) == 1  # only round 2's candidate ran
