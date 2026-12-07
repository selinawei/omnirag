"""Task 25: local-mode completeness. The text check falls back to a configured role when verifier_text's API key is unset
(reported, never silent), the result carries the draft and the verification summary, and the UI shows a note."""

import json
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

from omnirag.answer import QAResult
from omnirag.config import ConfigError, load_config
from omnirag.llm import fake_text
from tests.conftest import FIXTURE_CONFIG
from tests.test_verify import QUESTION, draft_agent, keys, rag_with, recompute_script, verdict  # noqa: F401
from tests.test_verify_correctness import GOOD

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "runs.csv").write_text("project,month,cost\nspeech,2024-06,4000.0\nspeech,2024-07,4495.01\n")
    return root


def spans(rag, component):
    return [r for r in rag.tracer.records() if r.get("component") == component]


def answer_once(rag, router):
    draft_agent(router, "$8,495.01")
    router.queues["numeric"] += recompute_script(GOOD)
    router.queues["text"] += [verdict("supported")]
    return rag.answer(QUESTION, qid="q1")


def test_missing_key_uses_the_fallback_role_and_reports_it(tmp_path, corpus, monkeypatch, caplog):
    rag, router = rag_with(tmp_path, corpus, ["components.verification=true"])
    monkeypatch.delenv("CS2680_API_KEY")  # verifier_text -> course_api; answer, verifier_num -> local
    with caplog.at_level("WARNING"):
        res = answer_once(rag, router)
    s = res.verification_summary
    assert s["text_check_independent"] is False and s["text_check_role"] == "answer"
    assert s["statuses"]["verified"] == 1 and not res.abstained  # the run completed on the local model
    (fb,) = spans(rag, "verify.text_fallback")
    assert (
        fb["input"] == {"from_role": "verifier_text", "to_role": "answer"} and "CS2680_API_KEY" in fb["output"]["note"]
    )
    assert any("text check uses role 'answer'" in r.getMessage() for r in caplog.records)
    assert "k-course" not in json.dumps(rag.tracer.records())


def test_key_present_changes_nothing(tmp_path, corpus):
    rag, router = rag_with(tmp_path, corpus, ["components.verification=true"])
    res = answer_once(rag, router)
    s = res.verification_summary
    assert s["text_check_independent"] is True and s["text_check_role"] == "verifier_text"
    assert not spans(rag, "verify.text_fallback")


def test_same_family_checker_is_not_independent_without_a_fallback(tmp_path, corpus):
    rag, router = rag_with(tmp_path, corpus, ["components.verification=true", "roles.local.verifier_text=local_answer"])
    s = answer_once(rag, router).verification_summary
    assert s["text_check_independent"] is False and s["text_check_role"] == "verifier_text"
    assert not spans(rag, "verify.text_fallback")


def test_no_fallback_and_missing_key_is_a_config_error(tmp_path, corpus, monkeypatch):
    rag, router = rag_with(tmp_path, corpus, ["components.verification=true", "verify.text_fallback_role=null"])
    monkeypatch.delenv("CS2680_API_KEY")
    with pytest.raises(ConfigError, match="role 'verifier_text' -> endpoint 'course_api' needs environment variable"):
        rag.answer(QUESTION)
    assert not router.calls["agent"]


def test_preflight_roles_follow_the_fallback(monkeypatch):
    cfg = load_config(FIXTURE_CONFIG)
    assert cfg.text_check_role() == "verifier_text" and "verifier_text" in cfg.roles_in_use()
    monkeypatch.delenv("CS2680_API_KEY")
    assert cfg.text_check_role() == "answer" and "verifier_text" not in cfg.roles_in_use()
    assert load_config(FIXTURE_CONFIG, ["verify.text_fallback_role=null"]).text_check_role() == "verifier_text"
    with pytest.raises(ConfigError, match="role 'nope' has no endpoint"):
        bad = load_config(FIXTURE_CONFIG, ["verify.text_fallback_role=nope"])
        bad.preflight(bad.roles_in_use())
    assert cfg.verify.text_fallback_role == "answer" and load_config().verify.text_fallback_role == "answer"


def test_draft_answer_is_in_the_result_when_verification_ran(tmp_path, corpus):
    rag, router = rag_with(tmp_path, corpus, ["components.verification=true"])
    res = answer_once(rag, router)
    assert res.draft_answer == "The speech project's GPU cost in June-July 2024 was $8,495.01 [" + \
        next(iter(res.evidence)) + "]."  # fmt: skip
    assert QAResult.from_dict(json.loads(json.dumps(res.to_dict()))).draft_answer == res.draft_answer
    from eval.systems.omnirag_sys import output_from_result

    details = output_from_result(res).details
    assert details["draft_answer"] == res.draft_answer and details["verification_summary"] == res.verification_summary


def test_draft_answer_is_none_without_verification(tmp_path, corpus):
    rag, router = rag_with(tmp_path, corpus, ["components.verification=false"])
    draft_agent(router, "$8,495.01")
    res = rag.answer(QUESTION)
    assert res.draft_answer is None and res.verification_summary is None


def test_scorer_prefers_the_result_draft_and_falls_back_to_the_trace(tmp_path):
    from eval.score import draft_answer

    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        json.dumps(
            {
                "qid": "q1",
                "component": "verify",
                "kind": "step",
                "name": "verify",
                "input": {"question": "Q", "answer": "from the trace", "claims": 1},
            }
        )
        + "\n"
    )
    old = {"qid": "q1", "answer": "final", "trace_path": str(trace), "verification_summary": {"draft": {"claims": 1}}}
    assert draft_answer(old) == ("from the trace", "trace")  # an old run: only the trace has the draft
    assert draft_answer({**old, "draft_answer": "from the result"}) == ("from the result", "record")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_ui_note_renders_only_without_an_independent_checker():
    src = (ROOT / "ui" / "app.js").read_text()
    fn = re.search(r"^function textCheckNote\b.*?^}$", src, re.DOTALL | re.MULTILINE).group(0)
    script = fn + textwrap.dedent("""
        const out = [
          textCheckNote({ verification_summary: { text_check_independent: false } }),
          textCheckNote({ verification_summary: { text_check_independent: true } }),
          textCheckNote({ verification_summary: null }),
          textCheckNote({}),
        ];
        console.log(JSON.stringify(out));
    """)
    run = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(run.stdout) == [
        "text check: same model family (no independent checker configured)",
        None,
        None,
        None,
    ]
    assert "textCheckNote(result)" in src and "text-check-note" in (ROOT / "ui" / "style.css").read_text()


def test_fallback_logs_exactly_one_warning_per_process(tmp_path, corpus, monkeypatch, caplog):
    from omnirag.verify import _warned

    _warned.clear()
    rag, router = rag_with(tmp_path, corpus, ["components.verification=true"])
    monkeypatch.delenv("CS2680_API_KEY")
    with caplog.at_level("WARNING"):
        answer_once(rag, router)
        answer_once(rag, router)
    assert len([r for r in caplog.records if r.name.startswith("omnirag")]) == 1
    assert len(spans(rag, "verify.text_fallback")) == 2  # one span per question


def test_skipped_verification_has_no_draft_but_reports_the_role(tmp_path, corpus):
    from omnirag.verify import verify

    rag, router = rag_with(tmp_path, corpus, ["components.verification=true"])
    router.queues["agent"] += [fake_text("Cannot determine: not in the data.")]
    res = rag.answer(QUESTION)
    assert res.draft_answer is None
    assert res.verification_summary == {"skipped": "the draft abstains", "text_check_role": "verifier_text",
                                        "text_check_independent": True}  # fmt: skip
    assert verify(QUESTION, "x", [], lambda: None).summary == {"skipped": "no claims"}
