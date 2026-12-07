"""Verification replay (eval/replay_verify.py): OmniRAG's verifier over another run's answers (offline, fake LLM)."""

import json
from pathlib import Path

import pytest

from eval import replay_verify as rv
from eval.run import VERIFY_REPLAY, is_deterministic_error, read_result, write_json
from eval.score import score_label
from eval.sets import corpus_dir
from eval.systems.omnirag_sys import OmniRAGSystem, index_dir_for
from omnirag.config import load_config
from omnirag.llm import FakeTransport, fake_text
from tests.conftest import FIXTURE_CONFIG

CARD = {"short": "notes", "caveats": [], "example_queries": []}


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


@pytest.fixture
def root(tmp_path):
    files = tmp_path / "data" / "corpora" / "c1" / "files"
    files.mkdir(parents=True)
    (files / "notes.md").write_text("# Pricing\n\nThe H100 cluster is the most expensive cluster.\n")
    qdir = tmp_path / "eval" / "data" / "questions"
    qdir.mkdir(parents=True)
    rows = [{"id": f"s3-{i}", "set": "s3", "corpus": "c1", "question": q}
            for i, q in enumerate(["Which cluster is the most expensive?", "Who approved run 7?",
                                   "Which cluster is the cheapest?"], 1)]  # fmt: skip
    (qdir / "s3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    gold = tmp_path / "eval" / "gold"
    gold.mkdir(parents=True)
    golds = [{"id": "s3-1", "answer": {"type": "text", "value": "H100"}},
             {"id": "s3-2", "answer": {"type": "abstain", "reason": "not_in_data"}},
             {"id": "s3-3", "answer": {"type": "text", "value": "A100"}}]  # fmt: skip
    (gold / "s3.jsonl").write_text("".join(json.dumps(g) + "\n" for g in golds))
    return tmp_path


def write_source(root: Path, label: str, system: str, results: dict[str, dict], manifest: dict | None = None) -> None:
    d = root / "runs" / label / system / "1"
    for qid, rec in results.items():
        write_json(d / f"{qid}.json", {"qid": qid, "system": system, "rep": 1, "corpus": "c1", "error": None,
                                       "abstained": False, **rec})  # fmt: skip
    write_json(root / "runs" / label / "manifest.json",
               manifest or {"label": label, "commit": "abc", "config_fingerprint": "fp",
                            "invocations": [{"sets": "s3", "corpora": None}]})  # fmt: skip


def verifier_transport():
    """Cards for the ingest; every other call is a supporting text verdict (the replay's answers carry no number)."""
    seen: list[dict] = []

    def respond(endpoint, payload):
        seen.append(payload)
        text = json.dumps(payload.get("messages", []))
        if "response_format" in payload and "example_queries" in text:
            return fake_text(json.dumps(CARD))
        return fake_text(json.dumps({"verdict": "supported", "quote": "The H100 cluster is the most expensive cluster.",
                                     "reason": "stated"}))  # fmt: skip

    t = FakeTransport(respond)
    t.seen = seen
    return t


def prepared(root, config, transport):
    """An OmniRAG index of corpus c1 at the current config's location (the replay never ingests)."""
    OmniRAGSystem(config, root / "runs" / "_prep" / "omnirag" / "1", root / "data" / "index",
                  transport=transport).prepare(corpus_dir("c1", root))  # fmt: skip
    assert (index_dir_for(root / "data" / "index", "c1", config) / "retrieval" / "meta.json").is_file()


def test_strip_foreign_citations():
    assert rv.strip_foreign_citations("Herd 3 grazes [P1] [P2, P5].") == "Herd 3 grazes."
    assert rv.strip_foreign_citations("False is more common [ID:1][ID:2].") == "False is more common."
    assert rv.strip_foreign_citations("Cost was 5 [sql:0123456789ab].") == "Cost was 5 [sql:0123456789ab]."


def test_source_text_fields(root):
    write_source(root, "OM", "omnirag", {
        "s3-1": {"answer": "Final.", "draft_answer": "Draft text.", "verification_summary": {"draft": {"claims": 1}}},
        "s3-2": {"answer": "Cannot determine: not in the data.", "abstained": True, "verification_summary": None},
        "s3-3": {"answer": "Final 3.", "verification_summary": {"draft": {"claims": 1}}},
    })  # fmt: skip
    src = rv.Source(root / "runs", "OM")
    assert src.system == "omnirag" and src.field == "draft" and src.sets() == "s3"
    assert src.text(src.result("s3-1")) == ("Draft text.", False, "draft(record)")
    assert src.text(src.result("s3-2"))[1] is True  # abstained before verification: the abstention is the draft
    assert src.text(src.result("s3-3"))[0] is None  # no draft anywhere (no record field, no trace)
    assert rv.Source(root / "runs", "OM", field="answer").text(src.result("s3-1"))[0] == "Final."
    write_source(root, "RF", "ragflow", {"s3-1": {"answer": "A."}})
    assert rv.Source(root / "runs", "RF").field == "answer"
    with pytest.raises(ValueError, match="needs an OmniRAG source"):
        rv.VerifyReplaySystem(load_config(FIXTURE_CONFIG), root / "x", root / "data" / "index",
                              rv.Source(root / "runs", "RF"), "source")  # fmt: skip


def test_replay_of_baseline_answers_writes_a_scoreable_label(root):
    config = load_config(FIXTURE_CONFIG)
    transport = verifier_transport()
    prepared(root, config, transport)
    write_source(root, "B_src_ragflow", "ragflow", {
        "s3-1": {"question": "Which cluster is the most expensive?", "answer": "The H100 cluster [P1]."},
        "s3-2": {"question": "Who approved run 7?", "answer": "Cannot determine: not in the data.", "abstained": True,
                 "abstain_reason": "not_in_data"},
        "s3-3": {"question": "Which cluster is the cheapest?", "answer": "", "error": "ReadTimeout: x"},
    })  # fmt: skip
    m = rv.replay(source_label="B_src_ragflow", label="VA", config=config, runs_dir=root / "runs",
                  index_root=root / "data" / "index", transport=transport, log=lambda s: None, root=root)  # fmt: skip
    assert m["status"] == "complete", m
    assert m["replay_of"]["source_label"] == "B_src_ragflow" and m["replay_of"]["source_system"] == "ragflow"
    assert m["replay_of"]["index_mode"] == "current" and m["replay_of"]["source_field"] == "answer"
    assert m["systems_info"][f"{VERIFY_REPLAY}/1"]["replay"]["source_label"] == "B_src_ragflow"
    d = root / "runs" / "VA" / VERIFY_REPLAY / "1"
    r1, r2, r3 = (read_result(d / f"s3-{i}.json") for i in (1, 2, 3))
    assert r1["draft_answer"] == "The H100 cluster [P1]." and r1["verification_summary"]["draft"]["claims"] == 1
    assert "[P1]" not in r1["answer"] and "H100" in r1["answer"] and r1["source_label"] == "B_src_ragflow"
    assert r2["abstained"] and r2["verification_summary"] == {"skipped": "source abstained"}
    assert r3["error"].startswith("source_error:") and is_deterministic_error(r3["error"])
    # the verifier was handed the text without the foreign marker
    assert not any("[P1]" in json.dumps(p.get("messages", [])) for p in transport.seen)

    scored = score_label("VA", runs_dir=root / "runs", root=root, config=config, judge=None)
    by = {r["qid"]: r for r in scored["records"]}
    assert by["s3-1"]["draft_source"] == "record" and by["s3-1"]["draft_correct"] is True
    assert by["s3-1"]["correct"] is True and by["s3-1"]["draft_transition"] == "same"
    assert by["s3-2"]["correct"] is True and by["s3-2"]["draft_source"] == "same_as_final"
    assert by["s3-3"]["correct"] is False and by["s3-3"]["draft_correct"] is False  # both sides wrong, same n

    # resume: nothing is redone (the source error is final), the replay record is kept
    n = len(transport.seen)
    m2 = rv.replay(source_label="B_src_ragflow", label="VA", config=config, runs_dir=root / "runs",
                   index_root=root / "data" / "index", transport=transport, log=lambda s: None, root=root)  # fmt: skip
    assert len(transport.seen) == n and m2["invocations"][-1]["skipped"] == 3 and m2["replay_of"]


def test_missing_index_fails_the_corpus_without_ingesting(root):
    config = load_config(FIXTURE_CONFIG)
    write_source(root, "B_src_bm25", "bm25rag", {"s3-1": {"answer": "H100 [P1]."}})
    m = rv.replay(source_label="B_src_bm25", label="VB", config=config, runs_dir=root / "runs",
                  index_root=root / "data" / "index", transport=verifier_transport(), log=lambda s: None, root=root)  # fmt: skip
    rec = read_result(root / "runs" / "VB" / VERIFY_REPLAY / "1" / "s3-1.json")
    assert rec["error"].startswith("prepare_failed") and m["status"] == "complete_with_errors"
    assert not (index_dir_for(root / "data" / "index", "c1", config) / "retrieval").exists()


def test_verification_off_is_refused(root):
    write_source(root, "S", "ragflow", {"s3-1": {"answer": "x"}})
    config = load_config(FIXTURE_CONFIG, ["components.verification=false"])
    with pytest.raises(Exception, match="verification is off"):
        rv.replay(source_label="S", label="V", config=config, runs_dir=root / "runs", log=lambda s: None, root=root)


def test_two_invocation_source_replays_every_answered_question(root):
    """Source = a full run plus a retry of one corpus: the replay takes the questions from the source's result files,
    not from the last invocation (which named only the retried corpus)."""
    files = root / "data" / "corpora" / "c2" / "files"
    files.mkdir(parents=True)
    (files / "notes.md").write_text("# Teams\n\nThe speech team owns the A100 cluster.\n")
    qfile = root / "eval" / "data" / "questions" / "s3.jsonl"
    qfile.write_text(qfile.read_text() + json.dumps({"id": "s3-4", "set": "s3", "corpus": "c2",
                                                     "question": "Which team owns the A100 cluster?"}) + "\n")  # fmt: skip
    config = load_config(FIXTURE_CONFIG)
    transport = verifier_transport()
    prepared(root, config, transport)
    OmniRAGSystem(config, root / "runs" / "_prep" / "omnirag" / "1", root / "data" / "index",
                  transport=transport).prepare(corpus_dir("c2", root))  # fmt: skip
    results = {"s3-1": {"answer": "The H100 cluster."}, "s3-4": {"answer": "The speech team.", "corpus": "c2"}}
    write_source(root, "TWO", "ragflow", results, manifest={
        "label": "TWO", "commit": "abc", "config_fingerprint": "fp",
        "invocations": [{"sets": "s3", "corpora": None}, {"sets": "s3", "corpora": ["c1"]}]})  # fmt: skip
    src = rv.Source(root / "runs", "TWO")
    assert src.qids() == ["s3-1", "s3-4"] and src.corpora() is None
    m = rv.replay(source_label="TWO", label="V2", config=config, runs_dir=root / "runs",
                  index_root=root / "data" / "index", transport=transport, log=lambda s: None, root=root)  # fmt: skip
    d = root / "runs" / "V2" / VERIFY_REPLAY / "1"
    assert sorted(p.stem for p in d.glob("s3-*.json")) == ["s3-1", "s3-4"]  # s3-2, s3-3: never answered by the source
    assert m["status"] == "complete" and m["invocations"][-1]["qids"] == 2
    # corpora union: None once any invocation ran every corpus, else the union
    src.manifest = {"invocations": [{"corpora": ["c2"]}, {"corpora": ["c1"]}]}
    assert src.corpora() == ["c2", "c1"]
