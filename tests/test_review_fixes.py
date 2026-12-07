"""Final whole-branch review: the cheap system fixes (M1-M9, T11)."""

import json
from types import SimpleNamespace

import pytest
import yaml

from omnirag.agent import tools as tools_mod
from omnirag.agent.planner import REMOVED, strip_unknown_ids
from omnirag.config import (
    DEFAULT_COMPONENTS,
    DEFAULT_CONFIG,
    DEFAULT_LIMITS,
    DEFAULT_RETRIEVAL,
    ConfigError,
    load_config,
)
from omnirag.ingest.fingerprint import FINGERPRINT_KEY, SETTINGS_KEY, ingest_fingerprint
from omnirag.llm import FakeTransport, LLMClient, LLMError, endpoint_health, fake_error, fake_text
from omnirag.pipeline import OmniRAG, question_with_history
from omnirag.retrieve import IndexMismatchError
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


CARD = {"short": "GPU runs with their hourly cost", "caveats": [], "example_queries": []}


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "notes.md").write_text("# Pricing\n\nThe H100 cluster costs more per hour than the A100 cluster.\n")
    (root / "runs.csv").write_text("gpu,cost\nH100,10.5\nA100,7.0\n")
    return root


def card_transport():
    return FakeTransport(lambda ep, payload: fake_text(json.dumps(CARD)))


# --- M1 -----------------------------------------------------------------------------------------------------------
def test_search_tool_passes_agent_search_max_k_to_the_index():
    seen = {}

    class Index:
        def search(self, query, **kw):
            seen.update(kw)
            return []

    ctx = SimpleNamespace(config=load_config(FIXTURE_CONFIG, ["agent.search_max_k=15"]), index=Index(),
                          store=SimpleNamespace(archived_source_ids=set))  # no earlier versions
    tools_mod._search(ctx, "gpu cost", k=14)
    assert seen["k"] == 14 and seen["max_k"] == 15  # the index's own cap (10) no longer cuts it


# --- M2 -----------------------------------------------------------------------------------------------------------
def test_question_with_history_adds_prior_user_turns_only():
    prior = [{"role": "user", "content": "What did the speech team spend in Q2?"},
             {"role": "assistant", "content": "SECRET draft with SELECT * FROM runs"},
             {"role": "user", "content": "x" * 900}]  # fmt: skip
    q = question_with_history("And in Q3?", prior, 500)
    assert q.startswith("And in Q3?\n\nEarlier questions in this conversation")
    assert "- What did the speech team spend in Q2?" in q and "SECRET" not in q and "SELECT" not in q
    assert "x" * 500 in q and "x" * 501 not in q
    assert question_with_history("Q?", [], 500) == "Q?"


def test_reflection_and_verification_see_the_earlier_user_turns(tmp_path, corpus, monkeypatch):
    import omnirag.pipeline as pl
    from omnirag.verify import Verification

    seen = {}

    def fake_reflection(question, draft, *a, **kw):
        seen["reflect"] = question
        return SimpleNamespace(draft=draft, answer=draft.text, abstained=False, abstain_reason=None)

    def fake_verify(question, text, claims, factory, *, context=""):
        seen["verify"] = question + context
        seen["verify_given"] = question
        return Verification(text, claims)

    monkeypatch.setattr(pl, "run_reflection", fake_reflection)
    monkeypatch.setattr(pl, "verify", fake_verify)

    def respond(ep, payload):
        if "response_format" in payload:
            return fake_text(json.dumps(CARD))
        return fake_text("The H100 costs more.")

    rag = OmniRAG(load_config(FIXTURE_CONFIG), tmp_path / "index", run_dir=tmp_path / "run",
                  transport=FakeTransport(respond))  # fmt: skip
    rag.ingest(corpus)
    history = [{"role": "user", "content": "Which GPU is cheaper?"}, {"role": "assistant", "content": "The A100."}]
    res = rag.answer("And the other one?", history=history)
    assert res.question == "And the other one?"
    for stage in ("reflect", "verify"):
        assert seen[stage].startswith("And the other one?") and "- Which GPU is cheaper?" in seen[stage]
        assert "The A100." not in seen[stage]
    assert seen["verify_given"] == "And the other one?"  # only the current question's numbers are given


# --- M3 -----------------------------------------------------------------------------------------------------------
def test_ingest_records_the_fingerprint_and_a_drift_is_warned(tmp_path, corpus, caplog):
    config = load_config(FIXTURE_CONFIG)
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=card_transport())
    assert rag.ingest(corpus).warnings == []
    assert rag.store.get_meta(FINGERPRINT_KEY) == ingest_fingerprint(config)
    assert json.loads(rag.store.get_meta(SETTINGS_KEY))["chunking"] == {"chunk_words": 300, "overlap_words": 50, "embed_max_chars": 7500}
    chunked = load_config(FIXTURE_CONFIG, ["retrieval.chunk_words=100"])
    with caplog.at_level("WARNING"):
        _ = OmniRAG(chunked, tmp_path / "index", run_dir=tmp_path / "r2", transport=card_transport()).store
    assert "retrieval" not in caplog.text and "chunking.chunk_words" in caplog.text
    report = OmniRAG(chunked, tmp_path / "index", run_dir=tmp_path / "r3", transport=card_transport()).ingest(corpus)
    assert any("chunking.chunk_words" in w for w in report.warnings)
    no_two = load_config(FIXTURE_CONFIG, ["components.two_paths=false"])
    with pytest.raises(IndexMismatchError, match="two_paths"):
        _ = OmniRAG(no_two, tmp_path / "index", run_dir=tmp_path / "r4", transport=card_transport()).store
    # an answer-time change is no drift at all
    caplog.clear()
    with caplog.at_level("WARNING"):
        _ = OmniRAG(load_config(FIXTURE_CONFIG, ["roles.local.judge=local_answer"]), tmp_path / "index",
                    run_dir=tmp_path / "r5", transport=card_transport()).store  # fmt: skip
    assert "fingerprint" not in caplog.text


def test_eval_runner_and_scorer_share_the_omnirag_helper():
    import eval.systems.omnirag_sys as sysmod
    from omnirag.ingest import fingerprint

    assert sysmod.ingest_fingerprint is fingerprint.ingest_fingerprint
    assert sysmod.index_dir_for is fingerprint.index_dir_for


# --- M4 -----------------------------------------------------------------------------------------------------------
def test_free_form_sections_have_one_source_of_defaults():
    data = yaml.safe_load(DEFAULT_CONFIG.read_text())
    assert data["components"] == DEFAULT_COMPONENTS
    assert data["limits"] == DEFAULT_LIMITS
    assert data["retrieval"] == DEFAULT_RETRIEVAL


def test_missing_keys_take_the_defaults_and_unknown_keys_are_errors(tmp_path):
    data = yaml.safe_load(FIXTURE_CONFIG.read_text())
    del data["limits"]["main_turns"], data["components"]["planner"], data["retrieval"]["top_k"]
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data))
    cfg = load_config(path)
    assert (cfg.limits["main_turns"], cfg.components["planner"], cfg.retrieval["top_k"]) == (10, True, 6)
    data["limits"]["main_turn"] = 4  # a typo
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match="unknown limits key"):
        load_config(path)


# --- M5, M6 -------------------------------------------------------------------------------------------------------
def test_endpoint_down_latch_fails_fast_then_recovers():
    now = {"t": 0.0, "down": True}

    def respond(ep, payload):
        if now["down"] and ep.model == "omni-answer":
            raise fake_error(None, "connect refused")
        return fake_text("other" if now["down"] else "back")

    transport = FakeTransport(respond)
    llm = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=transport, sleep=lambda s: None,
                    clock=lambda: now["t"])  # fmt: skip
    for _ in range(3):  # each call uses its whole retry budget: one strike per exhausted call
        with pytest.raises(LLMError, match="still failing after"):
            llm.chat("answer", [{"role": "user", "content": "q"}])
    calls = len(transport.calls)
    assert calls > 3 * 5
    with pytest.raises(LLMError, match="is down: 3 consecutive calls ran out of retries"):
        llm.chat("reflect", [{"role": "user", "content": "q"}])  # same endpoint (local_answer): no call
    assert len(transport.calls) == calls
    assert llm.chat("verifier_text", [{"role": "user", "content": "q"}]).content == "other"  # course_api is up
    now["t"], now["down"] = 61.0, False  # llm.down_cooldown_s = 60
    assert llm.chat("answer", [{"role": "user", "content": "q"}]).content == "back"
    assert endpoint_health() == {}


def test_http_errors_do_not_trip_the_latch():
    transport = FakeTransport([fake_error(400, "bad request")] * 4 + [fake_text("ok")])
    llm = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=transport, sleep=lambda s: None)
    for _ in range(4):
        with pytest.raises(LLMError, match="returned 400"):
            llm.chat("answer", [{"role": "user", "content": "q"}])
    assert llm.chat("answer", [{"role": "user", "content": "q"}]).content == "ok"


def test_non_object_json_response_is_an_llm_error():
    llm = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=FakeTransport([["not", "an", "object"]]))
    with pytest.raises(LLMError, match="returned a JSON list, not an object"):
        llm.chat("answer", [{"role": "user", "content": "q"}])


# --- M7 -----------------------------------------------------------------------------------------------------------
def test_citation_patterns_and_evidence_rendering_are_defined_once():
    import eval.score
    import omnirag.agent.loop
    import omnirag.agent.planner
    import omnirag.agent.reflect
    import omnirag.pipeline
    import omnirag.verify.claims
    import omnirag.verify.revise
    from omnirag import answer
    from omnirag.store import render

    assert omnirag.verify.claims._CITE_RE is answer.CITE_GROUP_RE is omnirag.agent.reflect._CITE_GROUP
    assert omnirag.verify.revise._CITE == answer.CITE_GROUP
    assert omnirag.agent.loop._ID_IN_LINE is answer.ID_TOKEN_RE is omnirag.agent.planner._ID_TOKEN
    assert omnirag.pipeline.render_evidence is render.render_evidence is omnirag.agent.reflect.render_evidence
    assert eval.score.render_evidence is render.render_evidence and eval.score.UNRESOLVED == render.UNRESOLVED


def test_cards_parse_through_the_shared_json_reader(tmp_path):
    from omnirag.ingest.cards import write_card
    from omnirag.store import Store

    store = Store.create(tmp_path / "index")
    f = tmp_path / "memo.md"
    f.write_text("y")
    sid = store.add_source("memo.md", f, "markdown", "markdown", title="GPU memo")
    reply = "<think>plan the card</think>```json\n" + json.dumps({**CARD, "short": "A GPU memo."}) + "\n```"
    llm = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=FakeTransport([fake_text(reply)]))
    card = write_card(store, sid, llm, Tracer.null())
    assert card.short == "A GPU memo." and card.profile["card"]["fallback"] is False


# --- M8 -----------------------------------------------------------------------------------------------------------
def test_vision_and_parser_writer_thinking_are_configuration(tmp_path):
    from PIL import Image

    from omnirag.ingest.vision import describe_image
    from omnirag.parsergen.probe import probe_file
    from omnirag.parsergen.writer import write_parser

    reading = {"caption": "a chart", "ocr_text": "", "data_table": None}
    img = tmp_path / "a.png"
    Image.new("RGB", (20, 20), (200, 30, 30)).save(img)
    for overrides, expected in (((), {"enable_thinking": False}), (("vision.thinking=null",), None)):
        t = FakeTransport([fake_text(json.dumps(reading))])
        describe_image(img, LLMClient(load_config(FIXTURE_CONFIG, overrides), Tracer.null(), transport=t), Tracer.null())
        assert t.calls[0].get("chat_template_kwargs") == expected
    sample = tmp_path / "x.wxl"
    sample.write_text("STATION Oslo\n2024-01-01 3.5\n")
    for overrides, expected in (((), {"enable_thinking": False}), (("parsergen.thinking=true",), {"enable_thinking": True})):
        cfg = load_config(FIXTURE_CONFIG, overrides)
        t = FakeTransport([fake_text("no code")])
        write_parser(LLMClient(cfg, Tracer.null(), transport=t), cfg.parsergen, probe_file(sample), [])
        assert t.calls[0]["chat_template_kwargs"] == expected
    assert load_config().vision.thinking is False and load_config().parsergen.thinking is False


# --- M9 -----------------------------------------------------------------------------------------------------------
def test_csp_forbids_framing_and_base_tag_hijacking():
    from omnirag.server import CSP

    assert "frame-ancestors 'none'" in CSP and "base-uri 'self'" in CSP and "default-src 'self'" in CSP


# --- T11 ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text, expected",
    [
        ("see row:runs:3 and row:runs:9", f"see row:runs:3 and {REMOVED}"),
        ("Row:runs:9 is prose", "Row:runs:9 is prose"),  # case-sensitive: not an id
        ("cited row:runs:9: done", f"cited {REMOVED}: done"),  # a trailing ':' is not part of the id
        ("cited row:runs:3: done", "cited row:runs:3: done"),
        ("on page: 3 of the memo", "on page: 3 of the memo"),  # a bare label stays
        ("prefix only row: here", "prefix only row: here"),
    ],
)
def test_strip_unknown_ids(text, expected):
    assert strip_unknown_ids(text, {"row:runs:3"}) == expected
