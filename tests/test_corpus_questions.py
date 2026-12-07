import json
import random
import re
from collections import Counter
from decimal import Decimal

import pytest

from eval.corpus_gen import build_world, render_docs, render_structured
from eval.corpus_gen import recompute as recompute_module
from eval.corpus_gen.__main__ import main
from eval.corpus_gen.build import (
    GOLD_DIR,
    MANIFEST,
    QUESTIONS_DIR,
    build_corpus,
    corpus_staleness,
    file_hashes,
    world_of,
)
from eval.corpus_gen.questions import (
    ABSTAIN_REASONS,
    ANSWERABLE,
    SETS,
    TEMPLATES,
    UNANSWERABLE,
    leaks_answer,
    make_question,
    set_records,
    to_jsonl,
)
from eval.corpus_gen.recompute import (
    APPROVAL_RE,
    BILLABLE_RE,
    EXCEPTION_RE,
    PER_DIEM_RE,
    RATE_CHANGE_RE,
    Corpus,
    RecomputeError,
    agrees,
    check_abstain,
    recompute,
    verify_set,
)
from eval.corpus_gen.render_docs import (
    APPROVAL_RULE,
    BILLABLE_RULE,
    H200_EXCEPTION_SENTENCE,
    PER_DIEM_SENTENCE,
    RATE_CHANGE_SENTENCE,
)
from eval.corpus_gen.util import corpus_files, estimate_tokens
from eval.corpus_gen.world import TEAMS

QUESTION_KEYS = {"id", "set", "corpus", "question"}
GOLD_KEYS = {"id", "template", "difficulty", "answer", "evidence", "recompute", "note", "params"}
SMALL_SEED = 7  # a world of neither set, so templates are exercised beyond the committed sets
PERIOD_TOKENS = ("2025", "2027", "November", "December")  # year/month words outside the data period


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def committed(set_name):
    return read_jsonl(QUESTIONS_DIR / f"{set_name}.jsonl"), read_jsonl(GOLD_DIR / f"{set_name}.jsonl")


@pytest.fixture(scope="module")
def corpora(tmp_path_factory):
    """The corpora of every set, built once into a temporary directory."""
    out = tmp_path_factory.mktemp("corpora")
    for name in SETS:
        build_corpus(name, out)
    return out


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """(world, rendered corpus root) of a small seed in both difficulties."""
    out = {}
    for difficulty in ("easy", "hard"):
        world = build_world(SMALL_SEED, difficulty)
        root = tmp_path_factory.mktemp(f"small-{difficulty}")
        render_structured(world, root)
        render_docs(world, root)
        out[difficulty] = (world, root)
    return out


# ------------------------------------------------------------------------------------------------------ templates


@pytest.mark.parametrize("difficulty", ["easy", "hard"])
@pytest.mark.parametrize("phrasing", ["easy", "hard"])
@pytest.mark.parametrize("template", [*ANSWERABLE, *UNANSWERABLE])
def test_every_template_yields_a_question_and_gold_that_recomputes(small, difficulty, phrasing, template):
    world, root = small[difficulty]
    q = make_question(world, template, phrasing)
    assert q.template == template and q.difficulty == phrasing and "?" in q.question
    assert not leaks_answer(q.question, q.answer)
    with Corpus(root) as corpus:
        if template in UNANSWERABLE:
            assert q.answer == {"type": "abstain", "reason": ABSTAIN_REASONS[template]}
            assert check_abstain(corpus, template, q.params) is None
        else:
            assert len({e["file"] for e in q.evidence}) >= 2
            assert all((root / "files" / e["file"]).is_file() and e["locator"] for e in q.evidence)
            assert q.recompute == ("source-data" if template == "A7" else "independent")
            assert agrees(q.answer, recompute(corpus, {"template": template, "params": q.params}))


def test_hard_phrasing_never_says_finished_and_a1_says_completed():
    world = build_world(SMALL_SEED, "hard")
    for phrasing in ("easy", "hard"):
        for seed in range(5):
            text = make_question(world, "A1", phrasing, seed).question
            assert "completed" in text and "finished" not in text


def test_a9_codename_names_exactly_one_project():
    for seed in (202, 303, SMALL_SEED):
        world = build_world(seed, "hard")
        for project in world.real_projects():
            word = project.code.split("-")[1]
            others = [p for p in world.projects if p is not project and word.lower() in (p.code + p.name).lower()]
            for qseed in range(6):
                q = make_question(world, "A9", "hard", qseed)
                if f"codenamed {word} " in q.question:
                    assert not others


def test_a2_names_the_team_only_through_a_project(small):
    world, root = small["hard"]
    q = make_question(world, "A2", "hard")
    assert not any(team in q.question for team in TEAMS) and "on any project" in q.question
    with Corpus(root) as corpus:
        corpus.__dict__["projects"] = []  # without the project index the team cannot be named
        with pytest.raises(RecomputeError):
            recompute(corpus, {"template": "A2", "params": q.params})


def test_u3_rejects_a_period_that_the_data_partly_covers(small, monkeypatch):
    _, root = small["hard"]
    params = {"kind": "spend", "anchor": "two_after_last_run", "months": ["2026-11", "2026-12"], "team": "Vision"}
    with Corpus(root) as corpus:
        assert check_abstain(corpus, "U3", params) is None
        monkeypatch.setattr(recompute_module, "_anchor_months", lambda c, anchor: ["2026-10", "2026-11"])
        partly = {**params, "months": ["2026-10", "2026-11"]}
        assert "cover" in check_abstain(corpus, "U3", partly)


def test_a5_report_evidence_says_when_the_minutes_are_needed():
    branches = set()
    for seed in (202, 303):
        world = build_world(seed, "hard")
        for decision in world.decisions:
            for phrasing in ("easy", "hard"):
                q = TEMPLATES["A5"].make(world, {"decision": decision}, phrasing, random.Random(0))
                report = next(e["locator"] for e in q.evidence if e["file"].startswith("reports/"))
                same = [e for e in world.evals_of(decision.run_id) if e.metric == decision.metric]
                needs_minutes = phrasing == "hard" and len(same) > 1
                assert "run id only" in report and ("not enough alone" in report) == needs_minutes
                branches.add(needs_minutes)
    assert branches == {True, False}


def test_leaks_answer_matches_number_tokens_only():
    number = {"type": "number", "value": 3, "unit": "runs", "rel_tol": 0}
    assert leaks_answer("Were 3 runs late?", number)
    assert not leaks_answer("How many runs failed in Q3 2026?", number)
    assert leaks_answer("Is it 1,234.50?", {"type": "number", "value": 1234.5, "unit": "USD", "rel_tol": 0.005})
    assert leaks_answer("Was R-00012 one?", {"type": "list", "value": ["R-00012"]})


# ---------------------------------------------------------------------------------------------------------- sets


@pytest.mark.parametrize("name", list(SETS))
def test_committed_files_equal_the_generator_output(name):
    questions, gold = set_records(world_of(name), SETS[name])
    assert (QUESTIONS_DIR / f"{name}.jsonl").read_text(encoding="utf-8") == to_jsonl(questions)
    assert (GOLD_DIR / f"{name}.jsonl").read_text(encoding="utf-8") == to_jsonl(gold)


@pytest.mark.parametrize("name", list(SETS))
def test_question_files_contain_no_answer_fields(name):
    questions, gold = committed(name)
    for q, g in zip(questions, gold, strict=True):
        assert set(q) == QUESTION_KEYS
        assert q["id"] == g["id"] and q["set"] == q["corpus"] == name
        assert set(g) == GOLD_KEYS


@pytest.mark.parametrize("name", list(SETS))
def test_set_sizes_and_composition(name):
    qset = SETS[name]
    questions, gold = committed(name)
    expected_size = {"core_easy": 30, "core_hard": 30, "dev": 20, "core_large": 60, "core_large_dev": 20}[name]
    assert len(questions) == len(gold) == qset.size == expected_size
    assert [q["id"] for q in questions] == [f"{name}-{i:02d}" for i in range(1, expected_size + 1)]
    templates = Counter(g["template"] for g in gold)
    answerable = sum(templates[t] for t in ANSWERABLE)
    assert answerable == {"core_easy": 22, "core_hard": 22, "dev": 15, "core_large": 44, "core_large_dev": 15}[name]
    assert len(gold) - answerable == {"core_easy": 8, "core_hard": 8, "dev": 5, "core_large": 16,
                                      "core_large_dev": 5}[name]  # fmt: skip
    assert all(templates[t] >= qset.min_per_template for t in ANSWERABLE)
    assert all(templates[t] >= 1 for t in UNANSWERABLE)
    phrasings = Counter(g["difficulty"] for g in gold)
    if qset.phrasing == "mixed":
        assert phrasings == {"easy": expected_size // 2, "hard": expected_size // 2}
    else:
        assert phrasings == {qset.phrasing: expected_size}
    conflicts = [json.dumps(g["params"], sort_keys=True) for g in gold if g["template"] == "U2"]
    assert len(conflicts) == len(set(conflicts))  # each conflicting fact at most once
    assert len({q["question"] for q in questions}) == len(questions)


@pytest.mark.parametrize("name", list(SETS))
def test_gold_answers_are_well_formed(name):
    _, gold = committed(name)
    for g in gold:
        answer = g["answer"]
        if g["template"] in UNANSWERABLE:
            assert answer == {"type": "abstain", "reason": ABSTAIN_REASONS[g["template"]]}
            continue
        assert len({e["file"] for e in g["evidence"]}) >= 2
        if answer["type"] == "list":
            assert answer["value"] == sorted(set(answer["value"])) and answer["value"]
            continue
        assert answer["type"] == "number" and answer["unit"]
        if g["template"] == "A7":
            assert answer["rel_tol"] == 0.02 and g["recompute"] == "source-data"
        elif isinstance(answer["value"], int):
            assert answer["rel_tol"] == 0
        else:
            assert answer["rel_tol"] == 0.005 and g["recompute"] == "independent"
        if answer["unit"] == "USD":
            assert Decimal(str(answer["value"])) == Decimal(str(answer["value"])).quantize(Decimal("0.01"))


@pytest.mark.parametrize("name", list(SETS))
def test_template_specific_rules(name):
    questions, gold = committed(name)
    world = world_of(name)
    for q, g in zip(questions, gold, strict=True):
        text, template, params = q["question"], g["template"], g["params"]
        if template == "U3":  # entirely outside 2026-01..2026-10
            assert params["months"] and all(not "2026-01" <= m <= "2026-10" for m in params["months"])
        if template == "A2":
            assert "project" in params and not any(team in text for team in TEAMS)
        if template == "A9":
            assert "on any project" in text
        if template == "A7":
            assert g["answer"]["value"] >= 50
        if template == "A5":
            minutes = next(e["locator"] for e in g["evidence"] if e["file"].startswith("meetings/"))
            run_id = re.search(r"R-\d+", minutes)[0]
            report = next(e["locator"] for e in g["evidence"] if e["file"].startswith("reports/"))
            same_metric = [e for e in world.evals_of(run_id) if e.metric == params["metric"]]
            assert "run id only" in report
            assert ("not enough alone" in report) == (g["difficulty"] == "hard" and len(same_metric) > 1)


@pytest.mark.parametrize("name", list(SETS))
def test_period_words_do_not_separate_answerable_from_unanswerable(name):
    """No year/month token outside the data period (nor all of them together, nor the 'recorded run' anchor of the
    relative periods) flags only unanswerable questions, and some period questions carry none of them."""
    questions, gold = committed(name)
    unanswerable = {g["id"] for g in gold if g["answer"]["type"] == "abstain"}

    def flagged(*patterns):
        return {q["id"] for q in questions if any(re.search(p, q["question"]) for p in patterns)}

    words = [rf"\b{token}\b" for token in PERIOD_TOKENS]
    for patterns in [[w] for w in words] + [words, ["recorded run"]]:
        hits = flagged(*patterns)
        assert not hits or not hits <= unanswerable, (patterns, hits)
    assert len(flagged(*words) - unanswerable) >= 2
    period_questions = {g["id"] for g in gold if g["template"] in ("U2", "U3")}
    assert period_questions - flagged(*words)


@pytest.mark.parametrize("name", list(SETS))
def test_a_question_naming_another_year_states_the_year_of_its_own_period(name):
    """A year other than 2026 in the text (e.g. a project's 2025 start) must not leave the asked period's year open:
    the question also says 2026, unless the asked period is that other year itself (an out-of-range U3 period)."""
    questions, gold = committed(name)
    for q, g in zip(questions, gold, strict=True):
        other_years = set(re.findall(r"\b(20\d\d)\b", q["question"])) - {"2026"}
        if not other_years:
            continue
        own_years = {m[:4] for m in g["params"].get("months", [])}
        if g["template"] == "U3" and other_years <= own_years:
            continue
        assert re.search(r"\b2026\b", q["question"]), q["id"]


@pytest.mark.parametrize("name", list(SETS))
def test_no_question_text_contains_its_gold_value(name):
    questions, gold = committed(name)
    for q, g in zip(questions, gold, strict=True):
        assert not leaks_answer(q["question"], g["answer"]), q["id"]


# -------------------------------------------------------------------------------------------- corpora and verify


@pytest.mark.parametrize("name", list(SETS))
def test_verify_reports_zero_mismatches(corpora, name):
    assert verify_set(name, corpora) == []


@pytest.mark.parametrize("name", list(SETS))
def test_evidence_files_exist_in_the_corpus(corpora, name):
    _, gold = committed(name)
    for g in gold:
        for evidence in g["evidence"]:
            assert (corpora / name / "files" / evidence["file"]).is_file(), (g["id"], evidence["file"])


def test_verify_detects_wrong_gold(corpora, tmp_path):
    _, gold = committed("core_hard")
    by_template = {}
    for g in gold:
        by_template.setdefault(g["template"], g)
    by_template["A1"]["answer"]["value"] = round(by_template["A1"]["answer"]["value"] + 0.01, 2)  # one cent off
    by_template["A2"]["answer"]["value"] += 1
    by_template["U2"]["params"] = {"kind": "headcount", "team": "Nowhere"}
    (tmp_path / "core_hard.jsonl").write_text(to_jsonl(gold), encoding="utf-8")
    mismatches = verify_set("core_hard", corpora, gold_dir=tmp_path)
    assert {m.qid for m in mismatches} == {by_template[t]["id"] for t in ("A1", "A2", "U2")}


def test_manifest_lists_every_corpus_file(corpora):
    for name in SETS:
        root = corpora / name
        manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        files = corpus_files(root / "files")
        assert manifest["set"] == name and manifest["seed"] == SETS[name].seed
        assert [entry["path"] for entry in manifest["files"]] == [
            p.relative_to(root / "files").as_posix() for p in files
        ]
        low, high = (110, 130) if SETS[name].scale == "base" else (220, 245)
        assert low <= manifest["file_count"] == len(files) <= high
        assert manifest["total_tokens"] == estimate_tokens(root / "files")
        hashes = file_hashes(root / "files")
        assert all(hashes[entry["path"]] == entry["sha256"] for entry in manifest["files"])
        assert not any(entry["path"].startswith("_gen") for entry in manifest["files"])
        assert (root / "_gen" / "charts.json").is_file()


def test_determinism_of_a_rebuild(corpora, tmp_path):
    build_corpus("dev", tmp_path)
    assert file_hashes(tmp_path / "dev") == file_hashes(corpora / "dev")


def test_cli_verify_and_build(corpora, capsys):
    assert main(["verify", "--set", "dev", "--out", str(corpora)]) == 0
    assert "dev: 20 questions, 0 mismatches" in capsys.readouterr().out


def test_cli_build_elsewhere_keeps_committed_files_and_verify_rebuilds_stale_corpora(tmp_path, capsys):
    committed_bytes = {p: p.read_bytes() for d in (QUESTIONS_DIR, GOLD_DIR) for p in sorted(d.glob("*.jsonl"))}
    assert main(["build", "--set", "dev", "--out", str(tmp_path)]) == 0
    assert "questions and gold not written" in capsys.readouterr().out
    assert {p: p.read_bytes() for p in committed_bytes} == committed_bytes
    assert not list(tmp_path.rglob("*.jsonl"))
    assert corpus_staleness("dev", tmp_path / "dev") is None
    assert corpus_staleness("core_easy", tmp_path / "dev") is not None  # another set's seed
    (tmp_path / "dev" / "files" / "wiki" / "project_index.md").write_text("# edited\n", encoding="utf-8")
    assert "differ" in corpus_staleness("dev", tmp_path / "dev")
    assert main(["verify", "--set", "dev", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "rebuilding" in out and "dev: 20 questions, 0 mismatches" in out
    assert corpus_staleness("dev", tmp_path / "dev") is None


# ----------------------------------------------------------------------------------------- policy sentence regexes


def test_policy_regexes_read_the_sentence_constants():
    assert RATE_CHANGE_RE.search(" ".join(RATE_CHANGE_SENTENCE.split()))["date"] == "2026-08-01"
    match = EXCEPTION_RE.search("1 " + H200_EXCEPTION_SENTENCE.format(rate="3.49"))
    assert (match["gpu"], match["rate"], match["date"]) == ("H200", "3.49", "2026-08-01")
    assert APPROVAL_RE.search(APPROVAL_RULE.format(threshold=512))["threshold"] == "512"
    assert PER_DIEM_RE.search(PER_DIEM_SENTENCE.format(cap="75.00"))["cap"] == "75.00"
    assert BILLABLE_RE.search(BILLABLE_RULE)["statuses"] == "completed, failed or cancelled"
