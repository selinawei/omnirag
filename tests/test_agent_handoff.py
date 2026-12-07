"""Agent-side fixes of the first dev run: synthesis hand-off (F5), entity-absence abstention (F6), planner node goals
(F8), the row-exclusion prompt line (F4) and the node output cap (F7)."""

import pytest

from omnirag.agent.planner import NODE_SYSTEM, PLANNER_SYSTEM, NodeResult, PlanNode, PlanRun, _node_user
from omnirag.agent.prompts import ROW_RULE, SYSTEM_DEFAULT, answer_format, researcher_prompt, system_prompt
from omnirag.agent.reflect import REFLECT_SYSTEM, reflect, strip_subtask_labels
from omnirag.answer import parse_abstention
from omnirag.config import load_config
from tests.conftest import FIXTURE_CONFIG
from tests.test_planner import corpus, make, two_node_model  # noqa: F401 - corpus is a fixture
from tests.test_reflect import draft, env, index_dir, sql, verdict  # noqa: F401 - env and index_dir are fixtures


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


# --- F6: entities that do not exist ---------------------------------------------------------------------------------
# the stored dev-12 answer of the first dev run (runs/E1_dev_v2/omnirag/1/dev-12.json; runs/ is not in git)
DEV12 = (
    'The project "Orca Data Pipeline" does not exist in the available data [chunk:wiki__project_index_md:c1]. The '
    "project index ([chunk:wiki__project_index_md:c1]) and experiments database ([sql:1c2de7db818e]) contain only 12 "
    'projects, none of which is named "Orca Data Pipeline." The only projects with "Orca" in their names are:\n\n'
    'Since no such project exists in the sources, the total GPU cost for completed runs of "Orca Data Pipeline" '
    "starting in Q2 2026 is **$0** (project not found in data)."
)


@pytest.mark.parametrize(
    "text",
    [
        "Project X does not exist in the sources.",
        DEV12,
        "**Answer:** There is no such team in the sources.",
        "No such project exists in the data [chunk:a_md:c0].",
        "That person doesn't exist in the directory.",
        "该项目不存在。",
    ],
)
def test_entity_absence_in_the_first_sentence_abstains(text):
    assert parse_abstention(text) == (True, "not_in_data")


@pytest.mark.parametrize(
    "text",
    [
        "There were no runs in August [sql:0123456789ab].",
        "None of the projects ran in Q3 [sql:0123456789ab].",
        "The team had 0 failed runs [sql:0123456789ab].",
        "No expense exceeded the cap [sql:0123456789ab].",
        "Spend was $500 [sql:0123456789ab]. A project named Heron does not exist in the data.",  # not the first sentence
        # missing facts, not missing entities
        "The Q2 total is $5,000; the Q3 figure is not in the data [sql:0123456789ab].",
        "The Q3 revenue is not in the data, but Q2 revenue was $4.1M [chunk:a_md:c0].",
        "Revenue was $5M in 2023; segment detail is not found in the available sources.",
        # empty sets
        "There were no such incidents in 2024.",
        "No such expenses were filed in March [sql:0123456789ab].",
        # the sentence goes on after the absence clause
        "A separate dev budget does not exist; all spend comes from the shared pool of $40k [chunk:a_md:c0].",
        "There is no such column; the closest is amount_usd, which totals $12,400 [sql:0123456789ab]",
        "The project does not exist in the data, so its total cost is $0 [sql:0123456789ab].",
    ],
)
def test_missing_facts_empty_sets_and_answers_that_go_on_do_not_abstain(text):
    assert parse_abstention(text) == (False, None)


def test_abstention_rule_names_missing_entities_in_every_prompt():
    for text in (answer_format(), answer_format(cited=False), SYSTEM_DEFAULT):
        assert "named in the question does not exist in the sources" in text
        assert "never 0, none or N/A" in text and "empty set" in text
    assert "does not exist in the sources" in REFLECT_SYSTEM and 'reason_code "not_in_data"' in REFLECT_SYSTEM


def test_abstention_checks_are_in_the_agent_prompts_only():
    """F_core abstention errors: the checks (named entity, conflicting sources, data coverage, raw source before
    "not in the data") are in the main agent's prompt; sub-agents get the findings rule; the shared answer format
    (also the baselines' prompt) is unchanged."""
    from omnirag.agent.prompts import ABSTAIN_CHECKS, FINDINGS_RULE

    config = load_config(FIXTURE_CONFIG)
    main = system_prompt(config, "- s [table]: x", {"search"})
    assert ABSTAIN_CHECKS in main and "{abstain_checks}" not in SYSTEM_DEFAULT
    for phrase in ("never answer for a similar-named one", "none says which one governs", "establish the data's coverage",
                   "never extrapolate", "read the raw source", "is not missing"):  # fmt: skip
        assert phrase in main
    assert "or measure" not in main
    for text in (answer_format(), answer_format(cited=False)):
        assert ABSTAIN_CHECKS not in text and "similar-named" not in text
    assert FINDINGS_RULE in NODE_SYSTEM and FINDINGS_RULE in researcher_prompt(config, "")
    assert "{findings_rule}" not in NODE_SYSTEM + researcher_prompt(config, "")
    assert "similar-named entity instead" in REFLECT_SYSTEM and 'reason_code "conflict"' in REFLECT_SYSTEM
    assert "draft answers for a different period" in REFLECT_SYSTEM


# --- F4: the row-exclusion line ------------------------------------------------------------------------------------
def test_row_rule_is_in_the_main_research_and_node_prompts():
    config = load_config(FIXTURE_CONFIG)
    assert ROW_RULE in system_prompt(config, "- s [table]: x", {"search"})
    assert "apply only exclusions that a caveat or document explicitly states" in researcher_prompt(config, "")
    assert ROW_RULE in NODE_SYSTEM and "{row_rule}" not in NODE_SYSTEM + SYSTEM_DEFAULT


# --- F5: synthesis hand-off ----------------------------------------------------------------------------------------
def test_synthesis_message_labels_sub_tasks_and_restates_the_lead_and_citation_rules():
    nodes = [PlanNode("n1", "find the rule"), PlanNode("n2", "apply the rule", depends_on=["n1"])]
    run = PlanRun(False, "serial", None, nodes, [], {
        "n1": NodeResult("n1", "done", "The rule is X [chunk:a_md:c0]."),
        "n2": NodeResult("n2", "failed", error="timeout"),
    })  # fmt: skip
    msg = run.message()
    assert "Sub-task 1: find the rule\nThe rule is X [chunk:a_md:c0]." in msg
    assert "Sub-task 2: apply the rule\nFAILED (timeout)" in msg
    assert "[n1]" not in msg and "[n2]" not in msg
    assert "never cite sub-task labels" in msg and "Cite evidence ids only" in msg
    assert "The first sentence is the direct answer to the question, with its own citations" in msg
    assert '"Supporting details"' in msg
    user = _node_user("q", nodes[1], [(nodes[0], run.results["n1"])], positions={"n1": 1, "n2": 2})
    assert "Sub-task 1: find the rule" in user and "[n1]" not in user and "Sub-task n1" not in user


def test_dependency_findings_use_the_same_sub_task_numbers_as_synthesis(tmp_path, corpus):  # noqa: F811
    model = two_node_model()
    make(tmp_path, corpus, model).answer("Find the rule and apply it", qid="q1")
    n2 = next(p for p in model.agent_payloads("executing one node") if "Your node n2:" in p["messages"][1]["content"])
    assert "Sub-task 1: find the rule\nn1 found the pricing rule [chunk:" in n2["messages"][1]["content"]


def test_planner_goals_copy_the_qualifiers_and_nodes_never_conclude():
    assert "Copy the question's qualifiers verbatim" in PLANNER_SYSTEM
    assert "never narrow, widen or add a filter" in PLANNER_SYSTEM
    assert "A node reports facts and never the final answer" in PLANNER_SYSTEM


# --- reflection: sub-task labels are not citations -----------------------------------------------------------------
def test_strip_subtask_labels():
    text = "A [n1]. B [n2, sql:0123456789ab]. C [Sub-task 3]. D [see note] [chunk:a_md:c0]."
    clean, labels = strip_subtask_labels(text)
    assert clean == "A . B [sql:0123456789ab]. C . D [see note] [chunk:a_md:c0]."
    assert labels == ["n1", "n2", "subtask3"]
    assert strip_subtask_labels("no labels [x1]") == ("no labels [x1]", [])


def test_label_only_draft_is_sent_back_to_cite_the_ids(env):  # noqa: F811
    s = reflect("How much?", draft("It spent $9 [n1] [n2]."), env.ctx)
    (hit,) = s.rule_hits
    assert hit.rule == "no_evidence" and hit.data["labels"] == ["n1", "n2"]
    assert "never sub-task labels" in hit.gap and "(n1, n2)" in hit.gap
    sid = sql(env.ctx, "SELECT SUM(cost) FROM runs")
    env.router.queues["reflect"].append(verdict(True))
    s = reflect("How much?", draft(f"It spent $9,495.01 [n1, {sid}]."), env.ctx)
    assert s.sufficient and s.rule_hits == []
    assert sid in env.router.calls["reflect"][-1]["messages"][1]["content"]  # its evidence is shown


# --- F7: node output cap -------------------------------------------------------------------------------------------
def test_node_calls_are_capped_at_planner_node_max_tokens(tmp_path, corpus):  # noqa: F811
    for override, want in (((), 8192), (("planner.node_max_tokens=1234",), 1234)):
        model = two_node_model()
        make(tmp_path / str(want), corpus, model, override).answer("Find the rule and apply it", qid="q1")
        nodes = model.agent_payloads("executing one node of a plan")
        main = model.agent_payloads("You are OmniRAG, a research assistant")
        assert nodes and {p["max_tokens"] for p in nodes} == {want}
        assert main and {p["max_tokens"] for p in main} == {16384}  # agent.max_tokens is unchanged


def test_node_max_tokens_is_in_both_configs():
    for cfg in (load_config(), load_config(FIXTURE_CONFIG)):
        assert cfg.planner.node_max_tokens == 8192 and cfg.agent.max_tokens == 16384
