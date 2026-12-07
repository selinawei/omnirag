"""Evaluation runner, question sets and system adapters (offline: fake systems and the fake LLM transport)."""

import copy
import json
import re
import threading
from pathlib import Path
from typing import ClassVar

import pytest

from eval import run as eval_run
from eval.run import run_eval
from eval.sets import ROOT, Question, corpus_dir, load_set
from eval.systems import SYSTEM_NAMES, SystemOutput
from eval.systems.base import System
from eval.systems.bm25rag import BM25RAGSystem
from eval.systems.fullread import FullReadSystem
from eval.systems.omnirag_sys import (
    OmniRAGSystem,
    index_dir_for,
    index_lock,
    ingest_fingerprint,
    output_from_result,
)
from omnirag.answer import Claim, QAResult
from omnirag.config import load_config
from omnirag.llm import BudgetExceeded, EndpointDown, FakeTransport, fake_error, fake_text
from omnirag.server import result_files, saved_results
from tests.conftest import FIXTURE_CONFIG


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


@pytest.fixture
def config():
    return load_config(FIXTURE_CONFIG)


def write_set(root: Path, name: str, n: int, corpus: str = "c1") -> None:
    d = root / "eval" / "data" / "questions"
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"{name}-{i}", "set": name, "corpus": corpus, "question": f"Question {name} {i}?"}
            for i in range(1, n + 1)]  # fmt: skip
    (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def root(tmp_path):
    files = tmp_path / "data" / "corpora" / "c1" / "files"
    files.mkdir(parents=True)
    (files / "notes.md").write_text("# Pricing\n\nThe H100 cluster costs 10.5 dollars per hour.\n")
    (files / "runs.csv").write_text("gpu,cost\nH100,10.5\nA100,7.0\n")
    write_set(tmp_path, "s1", 4)
    write_set(tmp_path, "s2", 2)
    return tmp_path


class FakeSystem(System):
    name = "fake"
    calls: ClassVar[list[str]] = []  # shared across instances: every answered qid in order
    cost = 0.0
    fail: ClassVar[set[str]] = set()
    prepared: ClassVar[list[str]] = []

    def __init__(self, config, run_dir, index_root):
        self.run_dir = run_dir

    def prepare(self, corpus_dir):
        FakeSystem.prepared.append(Path(corpus_dir).parent.name)

    def answer(self, q):
        FakeSystem.calls.append(q.id)
        if q.id in FakeSystem.fail:
            raise RuntimeError("boom")
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "cost_usd": FakeSystem.cost, "gpu_s": 0.0}
        return SystemOutput(answer=f"answer to {q.id}", usage=usage, latency_s=0.1)


@pytest.fixture(autouse=True)
def reset_fake():
    FakeSystem.calls, FakeSystem.cost, FakeSystem.fail, FakeSystem.prepared = [], 0.0, set(), []


def fake_factory(name, config, run_dir, index_root):
    return FakeSystem(config, run_dir, index_root)


def go(root, config, **kw):
    args = {"label": "L", "sets": "s1", "systems": ["fake"], "config": config, "runs_dir": root / "runs", "root": root,
            "factory": fake_factory, "log": lambda s: None}  # fmt: skip
    return run_eval(**{**args, **kw})


# --- sets ------------------------------------------------------------------------------------------------------
def test_load_set_comma_list_alias_and_corpus_dir(root):
    assert [q.id for q in load_set("s1", root)] == ["s1-1", "s1-2", "s1-3", "s1-4"]
    both = load_set("s1,s2", root)
    assert [q.id for q in both][-2:] == ["s2-1", "s2-2"] and both[0] == Question("s1-1", "s1", "c1", "Question s1 1?")
    assert corpus_dir("c1", root) == root / "data" / "corpora" / "c1" / "files"
    with pytest.raises(FileNotFoundError):
        load_set("nope", root)


def test_core_alias_and_duplicate_ids(root):
    for n in ("core_easy", "core_hard", "core_public"):
        write_set(root, n, 1)
    assert [q.set for q in load_set("core", root)] == ["core_easy", "core_hard", "core_public"]
    write_set(root, "dup", 1)
    (root / "eval/data/questions/dup.jsonl").write_text(
        json.dumps({"id": "s1-1", "set": "dup", "corpus": "c1", "question": "x"}) + "\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_set("s1,dup", root)


def test_real_sets_load_with_unique_ids():
    qs = load_set("core")
    assert len(qs) == 100 and len({q.id for q in qs}) == 100
    assert all(set(vars(q)) == {"id", "set", "corpus", "question"} for q in qs)


def test_runner_modules_never_reference_gold():
    files = [ROOT / "eval" / "sets.py", ROOT / "eval" / "run.py", *(ROOT / "eval" / "systems").glob("*.py")]
    assert len(files) >= 6
    for f in files:
        assert not re.search(r"gold", f.read_text(), re.IGNORECASE), f


# --- runner ----------------------------------------------------------------------------------------------------
def test_concurrency_one_preserves_order_and_writes_results(root, config):
    manifest = go(root, config, sets="s1,s2", repeats=2)
    assert FakeSystem.calls == ["s1-1", "s1-2", "s1-3", "s1-4", "s2-1", "s2-2"] * 2
    assert manifest["status"] == "complete"
    out = json.loads((root / "runs/L/fake/2/s2-1.json").read_text())
    assert out["qid"] == "s2-1" and out["system"] == "fake" and out["rep"] == 2 and out["answer"] == "answer to s2-1"
    assert out["error"] is None and out["usage"]["prompt_tokens"] == 1 and out["corpus"] == "c1"
    assert FakeSystem.prepared == ["c1", "c1"]  # prepare once per corpus per repetition


def test_resume_skips_finished_and_retries_errors(root, config):
    FakeSystem.fail = {"s1-2"}
    go(root, config)
    assert json.loads((root / "runs/L/fake/1/s1-2.json").read_text())["error"].startswith("RuntimeError")
    FakeSystem.calls.clear()
    FakeSystem.fail = set()
    manifest = go(root, config)
    assert FakeSystem.calls == ["s1-2"]
    assert manifest["status"] == "complete" and len(manifest["invocations"]) == 2
    assert json.loads((root / "runs/L/fake/1/s1-2.json").read_text())["error"] is None
    FakeSystem.calls.clear()
    go(root, config)
    assert FakeSystem.calls == [] and FakeSystem.prepared.count("c1") == 2  # nothing left: no prepare either


def test_manifest_fields(root, config):
    m = go(root, config, repeats=1, concurrency=2, hardware="M1 Pro + L4 GPU job")
    on_disk = json.loads((root / "runs/L/manifest.json").read_text())
    assert on_disk["label"] == "L" and on_disk["hardware"] == "M1 Pro + L4 GPU job"
    assert on_disk["config_fingerprint"] == config.fingerprint() and on_disk["mode"] == "local"
    assert on_disk["models"]["answer"] == "omni-answer" and on_disk["models"]["fullread"] == "standard"
    assert on_disk["commit"] and on_disk["started_at"] and on_disk["ended_at"] and on_disk["status"] == "complete"
    inv = on_disk["invocations"][0]
    assert inv["systems"] == ["fake"] and inv["concurrency"] == 2 and inv["done"] == 4 and m["questions"] == 4


def test_budget_cap_stops_cleanly_and_keeps_results(root):
    config = load_config(FIXTURE_CONFIG, ["budget.run_usd_cap=1.0"])
    FakeSystem.cost = 0.6
    m = go(root, config)
    assert FakeSystem.calls == ["s1-1", "s1-2"] and m["status"] == "stopped" and "budget" in m["stop_reason"]
    assert (root / "runs/L/fake/1/s1-2.json").is_file() and not (root / "runs/L/fake/1/s1-3.json").exists()
    assert m["spent_usd"] == pytest.approx(1.2)
    assert json.loads((root / "runs/L/manifest.json").read_text())["status"] == "stopped"


def test_budget_exceeded_raised_by_system_stops_run(root, config):
    class Broke(FakeSystem):
        def answer(self, q):
            if q.id == "s1-2":
                raise BudgetExceeded("budget exceeded: spent $2 of cap $2")
            return super().answer(q)

    m = go(root, config, factory=lambda n, *a: Broke(*a))
    assert m["status"] == "stopped" and "budget exceeded" in m["stop_reason"]
    assert (root / "runs/L/fake/1/s1-1.json").is_file() and not (root / "runs/L/fake/1/s1-2.json").exists()


def test_concurrency_bounds_and_parallel_run(root, config):
    for bad in (0, eval_run.MAX_CONCURRENCY + 1):
        with pytest.raises(ValueError):
            go(root, config, concurrency=bad)
    assert eval_run.MAX_CONCURRENCY == 32
    assert eval_run.build_parser().parse_args(["--set", "s", "--label", "L"]).concurrency == 1  # default unchanged
    seen, peak, lock = set(), [0, 0], threading.Lock()

    class Slow(FakeSystem):
        def answer(self, q):
            with lock:
                peak[0] += 1
                peak[1] = max(peak[1], peak[0])
            threading.Event().wait(0.05)
            with lock:
                peak[0] -= 1
                seen.add(q.id)
            return super().answer(q)

    go(root, config, concurrency=4, factory=lambda n, *a: Slow(*a))
    assert seen == {"s1-1", "s1-2", "s1-3", "s1-4"} and 1 < peak[1] <= 4


def test_llm_slots_follow_the_endpoint_override(root):
    """Model calls in flight per host: the LLM client's semaphore, raised only by the endpoint override."""
    base = load_config(FIXTURE_CONFIG)
    raised = load_config(FIXTURE_CONFIG, ["endpoints.local_answer.max_concurrency=16"])
    assert eval_run.llm_slots(base, ["answer"]) == {"127.0.0.1:30000": base.endpoints["local_answer"].max_concurrency}
    assert eval_run.llm_slots(raised, ["answer"]) == {"127.0.0.1:30000": 16}
    from omnirag.llm import LLMClient
    from omnirag.trace import Tracer

    assert LLMClient(raised, Tracer.null())._semaphores["127.0.0.1:30000"]._initial_value == 16
    lines: list[str] = []
    m = go(root, raised, concurrency=32, log=lines.append)
    assert m["invocations"][-1]["concurrency"] == 32 and "llm_slots" in m["invocations"][-1]


def test_answering_start_is_recorded_after_corpus_preparation(root, config):
    """ops/throughput.sh opens its window at answering_started_epoch: after every corpus of the rep is prepared."""
    import time

    stamps = {}

    class Timed(FakeSystem):
        def prepare(self, corpus_dir):
            time.sleep(0.01)
            stamps["prepared"] = time.time()

    m = go(root, config, factory=lambda n, *a: Timed(*a))
    inv = m["invocations"][-1]
    assert inv["answering_started_epoch"] >= stamps["prepared"] - 0.001 and inv["answering_started_at"]  # ms rounding


def test_cli_parser_and_unknown_system(capsys):
    args = eval_run.build_parser().parse_args(
        ["--set", "core", "--system", "omnirag,fullread", "--repeats", "3", "--label", "L"]
    )
    assert args.sets == "core" and args.repeats == 3 and args.concurrency == 1 and args.profile == []
    assert eval_run.main(["--set", "core", "--system", "nope", "--label", "L", "--config", str(FIXTURE_CONFIG)]) == 2
    assert set(SYSTEM_NAMES) == {"omnirag", "fullread", "bm25rag", "ragflow", "ragflow_agentic", "llamaindex_vector",
                                 "llamaindex_sql", "lightrag"}  # fmt: skip


# --- baselines -------------------------------------------------------------------------------------------------
def question(corpus="c1", n=1, text="How much does the H100 cluster cost?"):
    return Question(f"q{n}", "s1", corpus, text)


def test_fullread_prompt_layout_and_options(root, config, tmp_path):
    transport = FakeTransport(lambda ep, payload: fake_text("10.5 dollars per hour.", {"prompt_tokens": 100}))
    sysm = FullReadSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(corpus_dir("c1", root))
    a = sysm.answer(question(n=1))
    sysm.answer(question(n=2, text="Another question?"))
    assert a.error is None and a.answer == "10.5 dollars per hour." and a.details["truncated"] is False
    p1, p2 = transport.calls
    assert p1["model"] == "standard" and p1["max_tokens"] == 16000  # role fullread -> course_api in local mode
    m1, m2 = p1["messages"], p2["messages"]
    assert [m["role"] for m in m1] == ["system", "user"]
    system = m1[0]["content"]  # course_api is not an Anthropic endpoint: a plain string, no cache_control block
    assert isinstance(system, str)
    assert system.index("=== FILE notes.md ===") < system.index("=== FILE runs.csv ===")  # sorted order
    assert "The H100 cluster costs 10.5" in system and "H100,10.5" in system
    assert m1[1]["content"] == "Question: How much does the H100 cluster cost?"  # the question comes after the corpus
    assert "Cannot determine:" in system and "Cite every fact" not in system and "{answer_format}" not in system
    assert "Answer in the language of the question" in system and p1["temperature"] == 0
    assert system.index("Answer using ONLY these files") < system.index("<files>")
    assert m2[0] == m1[0] and m2[1]["content"] == "Question: Another question?"  # identical cacheable prefix
    assert (tmp_path / "run" / "trace.jsonl").is_file() and a.trace_path.endswith("trace.jsonl")


def test_fullread_attaches_images_after_the_text_with_a_stable_prefix(root, config, tmp_path):
    import base64
    import io

    from PIL import Image

    d = corpus_dir("c1", root)
    for name, color in (("charts/b.png", "red"), ("a.jpg", "blue")):
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), color).save(buf, "PNG" if name.endswith(".png") else "JPEG")
        (d / name).write_bytes(buf.getvalue())
    transport = FakeTransport(lambda ep, payload: fake_text("10.5 dollars per hour."))
    sysm = FullReadSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(d)
    a = sysm.answer(question(n=1))
    sysm.answer(question(n=2, text="Another question?"))
    assert a.error is None and a.details["images"] == 2
    assert not any(n["note"].startswith("image:") for n in a.details["skipped_files"])
    u1, u2 = (c["messages"][1]["content"] for c in transport.calls)
    assert "=== FILE notes.md ===" in transport.calls[0]["messages"][0]["content"]  # text stays in the system message
    assert isinstance(u1, list)
    assert u1[:-1] == u2[:-1]  # identical images before the question


def test_fullread_marks_the_corpus_for_caching_on_anthropic_endpoints(root, tmp_path):
    config = load_config(FIXTURE_CONFIG, ["endpoints.course_api.family=anthropic"])
    transport = FakeTransport(lambda ep, payload: fake_text("ok"))
    sysm = FullReadSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(corpus_dir("c1", root))
    sysm.answer(question(n=1))
    (block,) = transport.calls[0]["messages"][0]["content"]
    assert block["cache_control"] == {"type": "ephemeral"} and "=== FILE notes.md ===" in block["text"]


def test_fullread_truncated_and_error_flags(root, tmp_path):
    config = load_config(FIXTURE_CONFIG, ["fullread.max_output_tokens=50"])
    truncated = fake_text("partial answer")
    truncated["choices"][0]["finish_reason"] = "length"
    transport = FakeTransport([truncated])
    sysm = FullReadSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(corpus_dir("c1", root))
    out = sysm.answer(question())
    assert (
        out.answer == "partial answer" and out.details["truncated"] is True and transport.calls[0]["max_tokens"] == 50
    )
    assert len(transport.calls) == 1 and "retry_effort" not in out.details  # a reply with text is never asked again


def _empty_at_cap(completion_tokens: int = 50) -> dict:
    reply = fake_text("", usage={"prompt_tokens": 100, "completion_tokens": completion_tokens})
    reply["choices"][0]["finish_reason"] = "length"
    return reply


def test_fullread_asks_once_more_at_low_effort_when_the_cap_went_to_reasoning(root, tmp_path):
    config = load_config(FIXTURE_CONFIG, ["fullread.max_output_tokens=50"])
    transport = FakeTransport([_empty_at_cap(), fake_text("Answer: 7", usage={"prompt_tokens": 100,
                                                                                "completion_tokens": 9})])  # fmt: skip
    sysm = FullReadSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(corpus_dir("c1", root))
    out = sysm.answer(question())
    first, second = transport.calls
    assert "reasoning_effort" not in first and second["reasoning_effort"] == "low"
    assert second["max_tokens"] == first["max_tokens"] == 50 and second["messages"] == first["messages"]
    assert out.answer == "Answer: 7" and out.details["truncated"] is False and out.details["retry_effort"] == "low"
    assert out.details["first_try"]["completion_tokens"] == 50
    assert out.usage["completion_tokens"] == 59 and out.usage["prompt_tokens"] == 200  # both calls are counted
    assert sysm._effort == {}

    still = FakeTransport([_empty_at_cap(), _empty_at_cap()])  # empty again: kept as an empty truncated reply
    sysm = FullReadSystem(config, tmp_path / "run2", transport=still)
    sysm.prepare(corpus_dir("c1", root))
    out = sysm.answer(question())
    assert len(still.calls) == 2 and out.answer == "" and out.details["truncated"] is True

    off = FakeTransport([_empty_at_cap()])
    sysm = FullReadSystem(load_config(FIXTURE_CONFIG, ["fullread.retry_effort=null"]), tmp_path / "run3",
                          transport=off)  # fmt: skip
    sysm.prepare(corpus_dir("c1", root))
    assert sysm.answer(question()).details["truncated"] is True and len(off.calls) == 1


def test_bm25rag_top5_chunks_and_local_answer_role(root, config, tmp_path):
    files = root / "data" / "corpora" / "c2" / "files"
    files.mkdir(parents=True)
    for i in range(8):
        (files / f"doc{i}.md").write_text(f"# Doc {i}\n\nThe zebra herd number {i} grazes. " + "filler " * 30)
    (files / "other.md").write_text("Nothing about it. " * 20)
    transport = FakeTransport([fake_text("Cannot determine: not in the data.")])
    sysm = BM25RAGSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(corpus_dir("c2", root))
    out = sysm.answer(question("c2", text="Which zebra herd grazes?"))
    payload = transport.calls[0]
    assert payload["model"] == "omni-answer"
    excerpts = payload["messages"][1]["content"]
    assert len(re.findall(r"^\[P\d\] ", excerpts, re.MULTILINE)) == 5 and "zebra" in excerpts
    assert out.evidence_ids == [] and len(out.details["retrieved"]) == 5  # no citations in this answer
    assert out.abstained and out.abstain_reason == "not_in_data"
    spans = [json.loads(x) for x in (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
    assert [x["component"] for x in spans if x["component"] == "retrieve"] and any(
        x["kind"] == "tool" and x["name"] == "bm25" for x in spans
    )


def test_bm25rag_leaves_out_the_lowest_chunks_until_the_prompt_fits(root, config, tmp_path):
    files = root / "data" / "corpora" / "c3" / "files"
    files.mkdir(parents=True)
    for i in range(8):
        (files / f"doc{i}.md").write_text(f"# Doc {i}\n\nThe zebra herd number {i} grazes. " + "filler " * 30)
    too_long = fake_error(400, "This model's maximum context length is 65536 tokens. However, your prompt contains "
                               "at least 65537 input tokens")  # fmt: skip
    transport = FakeTransport([too_long, too_long, fake_text("Herd 3 grazes [P1].")])
    sysm = BM25RAGSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(corpus_dir("c3", root))
    out = sysm.answer(question("c3", text="Which zebra herd grazes?"))
    counts = [len(re.findall(r"^\[P\d\] ", c["messages"][1]["content"], re.MULTILINE)) for c in transport.calls]
    assert counts == [5, 4, 3] and out.error is None and out.answer == "Herd 3 grazes [P1]."
    first = transport.calls[0]["messages"][1]["content"]
    third = transport.calls[2]["messages"][1]["content"]
    assert third.split("\n\nQuestion:")[0] == first.split("\n\n[P4]")[0]  # the same top three chunks
    assert out.details["left_out_for_context"] == 2 and len(out.details["retrieved"]) == 3 and not sysm._keep
    always = BM25RAGSystem(config, tmp_path / "run2", transport=FakeTransport([too_long] * 5))
    always.prepare(corpus_dir("c3", root))
    assert always.answer(question("c3", text="Which zebra herd grazes?")).error.startswith("context_overflow")


def test_llm_errors_are_recorded_not_raised(root, config, tmp_path):
    sysm = FullReadSystem(config, tmp_path / "run", transport=FakeTransport([fake_error(400, "bad request")]))
    sysm.prepare(corpus_dir("c1", root))
    out = sysm.answer(question())
    assert out.answer == "" and "LLMError" in out.error


# --- OmniRAG adapter ---------------------------------------------------------------------------------------------
CARD = {"short": "notes", "caveats": [], "example_queries": []}


def omnirag_transport(answer_text):
    def respond(endpoint, payload):
        if "response_format" in payload:
            return fake_text(json.dumps(CARD))
        return fake_text(answer_text)

    return FakeTransport(respond)


def test_omnirag_system_result_is_replayable_by_the_ui(root, tmp_path):
    config = load_config(FIXTURE_CONFIG, ["components.verification=false", "components.reflection=false"])
    run_dir = root / "runs" / "L" / "omnirag" / "1"
    transport = omnirag_transport("Cannot determine: not in the data.")
    sysm = OmniRAGSystem(config, run_dir, root / "data" / "index", transport=transport)
    sysm.prepare(corpus_dir("c1", root))
    assert (index_dir_for(root / "data" / "index", "c1", config) / "retrieval" / "meta.json").is_file()
    n_embeds = len(transport.embed_calls)
    sysm2 = OmniRAGSystem(config, run_dir, root / "data" / "index", transport=transport)
    sysm2.prepare(corpus_dir("c1", root))  # up to date: the index is reused, not rebuilt
    assert len(transport.embed_calls) == n_embeds

    out = sysm.answer(Question("s1-1", "s1", "c1", "Which cluster costs more?"))
    assert out.error is None and out.abstained and out.trace_path == str(run_dir / "trace.jsonl")
    assert out.usage["completion_tokens"] > 0
    record = eval_run.result_record(Question("s1-1", "s1", "c1", "Which cluster costs more?"), "omnirag", 1, "L", out)
    eval_run.write_json(run_dir / "s1-1.json", record)
    found = saved_results(run_dir, "s1-1")
    assert len(found) == 1 and found[0]["answer"].startswith("Cannot determine")
    assert {"qid", "answer", "claims", "evidence", "steps", "usage", "plan", "route", "evidence_ids"} <= set(record)
    assert [f["qid"] for f in result_files(run_dir)] == ["s1-1"]


def test_an_eval_index_holding_confirmed_memory_is_refused(root, tmp_path):
    from eval.inject import make_checker
    from omnirag import memory as mem

    config = load_config(FIXTURE_CONFIG, ["components.verification=false", "components.reflection=false"])
    transport = omnirag_transport("Cannot determine: not in the data.")
    sysm = OmniRAGSystem(config, root / "runs" / "L" / "omnirag" / "1", root / "data" / "index", transport=transport)
    sysm.prepare(corpus_dir("c1", root))
    store = sysm._rag("c1").store
    mem.store_item(store, {"text": "The user's team reports costs in EUR.", "kind": "fact", "quote": "costs in EUR"})
    with pytest.raises(ValueError, match="holds confirmed memory"):  # interactive use never leaks into evaluation
        sysm.prepare(corpus_dir("c1", root))
    check = make_checker(config, root / "runs", "L", tmp_path / "e4", {}, root / "data" / "index")
    item = {"qid": "q1", "corpus": "c1", "system": "omnirag", "rep": 1, "question": "Q?", "tag": "q1|none|0"}
    with pytest.raises(ValueError, match="holds confirmed memory"):  # E4 opens the run's index the same way
        check(item, "An answer.")


def test_omnirag_output_records_route_plan_and_claim_statuses():
    plan = {"route": "complex", "reason": "needs two lookups", "note": None, "dropped": [],
            "nodes": [{"id": "n1", "status": "ok", "goal": "g"}, {"id": "n2", "status": "failed", "goal": "h"}]}  # fmt: skip
    claims = [Claim("A is 5 [row:t:1].", ["row:t:1"], status="verified"), Claim("B.", [], status="removed")]
    res = QAResult("q", "A is 5 [row:t:1].", claims, False, None, {"row:t:1": "text"}, [], {"cost_usd": 0.01,
                   "prompt_tokens": 3, "completion_tokens": 2, "gpu_s": 0.0}, 1.5, "fast", "fp", "t.jsonl", plan)  # fmt: skip
    out = output_from_result(res)
    assert out.details["route"] == "complex" and out.details["plan_summary"]["nodes"][1] == {"id": "n2",
                                                                                        "status": "failed"}  # fmt: skip
    assert [c["status"] for c in out.details["claim_statuses"]] == ["verified", "removed"]
    assert out.evidence_ids == ["row:t:1"] and out.usage["cost_usd"] == 0.01 and out.details["plan"] == plan
    json.dumps(out.to_dict())


def test_runner_with_real_omnirag_adapter_writes_replayable_results(root):
    config = load_config(FIXTURE_CONFIG, ["components.verification=false", "components.reflection=false"])
    transport = omnirag_transport("Cannot determine: not in the data.")
    m = run_eval(
        label="L", sets="s2", systems=["omnirag"], config=config, runs_dir=root / "runs", root=root,
        factory=lambda name, cfg, run_dir, idx: OmniRAGSystem(cfg, run_dir, idx, transport=transport),
        log=lambda s: None,
    )  # fmt: skip
    run_dir = root / "runs" / "L" / "omnirag" / "1"
    assert m["status"] == "complete" and (run_dir / "trace.jsonl").is_file()
    assert saved_results(run_dir, "s2-2")[0]["question"] == "Question s2 2?"
    assert copy.deepcopy(json.loads((run_dir / "s2-1.json").read_text()))["system"] == "omnirag"


# --- fixes: unreadable files, overflow, prepare failures ------------------------------------------------------------
def make_corpus(root, name, files):
    d = root / "data" / "corpora" / name / "files"
    d.mkdir(parents=True)
    for rel, content in files.items():
        (d / rel).write_bytes(content if isinstance(content, bytes) else content.encode())
    return d


def sqlite_bytes(tmp_path):
    import sqlite3

    path = tmp_path / "x.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE people (name TEXT, age INTEGER)")
    con.execute("INSERT INTO people VALUES ('Ada', 36)")
    con.commit()
    con.close()
    return path.read_bytes()


def test_baselines_read_sqlite_and_note_unsupported_files(root, config, tmp_path):
    d = make_corpus(root, "c3", {"notes.md": "Ada lives in Paris. " * 5, "blob.bin": b"\xff\xfe\x00", "pic.png": b"x"})
    (d / "db.sqlite").write_bytes(sqlite_bytes(tmp_path))
    transport = FakeTransport(lambda ep, payload: fake_text("Ada is 36."))
    full = FullReadSystem(config, tmp_path / "r1", transport=transport)
    full.prepare(d)
    out = full.answer(question("c3", text="How old is Ada?"))
    user = transport.calls[0]["messages"][0]["content"]  # the corpus text is in the system message
    assert (
        out.error is None
        and "[table people]" in user
        and "Ada\t36" in user
        and "blob.bin" not in user.split("===")[1:][0]
    )
    skipped = {n["file"]: n["note"] for n in out.details["skipped_files"]}
    assert skipped["blob.bin"].startswith("skipped: UnicodeDecodeError") and skipped["pic.png"].startswith("image")
    assert "db.sqlite" not in skipped
    bm = BM25RAGSystem(config, tmp_path / "r2", transport=transport)
    bm.prepare(d)
    out2 = bm.answer(question("c3", text="How old is Ada?"))
    assert out2.error is None and "blob.bin" in {n["file"] for n in out2.details["skipped_files"]}
    assert any(r["relpath"] == "db.sqlite" for r in out2.details["retrieved"])


def test_fullread_context_overflow_makes_no_call_and_is_not_retried(root, tmp_path):
    config = load_config(FIXTURE_CONFIG, ["fullread.max_input_tokens=5"])
    transport = FakeTransport([])  # any call would fail the test
    m = run_eval(
        label="L", sets="s2", systems=["fullread"], config=config, runs_dir=root / "runs", root=root,
        factory=lambda n, cfg, rd, ix: FullReadSystem(cfg, rd, transport=transport), log=lambda s: None,
    )  # fmt: skip
    res = json.loads((root / "runs/L/fullread/1/s2-1.json").read_text())
    assert res["error"] == "context_overflow" and res["estimate_method"] == "chars/4"
    assert res["estimated_input_tokens"] > 5 and res["max_input_tokens"] == 5 and transport.calls == []
    assert m["status"] == "complete" and m["invocations"][0]["errors"] == 2  # deterministic: not a failed run
    assert m["invocations"][0]["error_results"] == 0 and m["invocations"][0]["deterministic_error_results"] == 2
    again = run_eval(
        label="L", sets="s2", systems=["fullread"], config=config, runs_dir=root / "runs", root=root,
        factory=lambda n, cfg, rd, ix: FullReadSystem(cfg, rd, transport=transport), log=lambda s: None,
    )  # fmt: skip
    assert again["invocations"][1]["skipped"] == 2 and again["invocations"][1]["errors"] == 0
    assert again["status"] == "complete" and again["invocations"][1]["deterministic_error_results"] == 2


def test_context_too_long_from_endpoint_is_context_overflow(root, config, tmp_path):
    transport = FakeTransport([fake_error(400, "maximum context length is 100 tokens")])
    sysm = FullReadSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(corpus_dir("c1", root))
    assert sysm.answer(question()).error.startswith("context_overflow")


def test_prepare_failure_writes_errors_for_that_corpus_only_and_is_retried_on_resume(root, config):
    write_set(root, "s3", 2, corpus="bad")

    class Picky(FakeSystem):
        def prepare(self, corpus_dir):
            if Path(corpus_dir).parent.name == "bad":
                raise RuntimeError("cannot parse")
            super().prepare(corpus_dir)

    m = go(root, config, sets="s1,s3", factory=lambda n, *a: Picky(*a))
    assert m["status"] == "complete_with_errors" and FakeSystem.calls == ["s1-1", "s1-2", "s1-3", "s1-4"]
    assert m["invocations"][0]["error_results"] == 2
    res = json.loads((root / "runs/L/fake/1/s3-1.json").read_text())
    assert res["error"] == "prepare_failed: RuntimeError: cannot parse" and res["qid"] == "s3-1"
    FakeSystem.calls.clear()
    m = go(root, config, sets="s1,s3", factory=lambda n, *a: FakeSystem(*a))  # the stack is back: retried
    assert FakeSystem.calls == ["s3-1", "s3-2"] and m["status"] == "complete"
    assert json.loads((root / "runs/L/fake/1/s3-1.json").read_text())["error"] is None


# --- fixes: index per ingest config --------------------------------------------------------------------------------
def test_index_dir_depends_on_ingest_config_and_is_reused(root):
    base = load_config(FIXTURE_CONFIG)
    same = load_config(FIXTURE_CONFIG, ["limits.main_turns=3"])  # not ingest relevant
    no_two = load_config(FIXTURE_CONFIG, ["components.two_paths=false"])
    no_pg = load_config(FIXTURE_CONFIG, profiles=["ablation_no_parsergen"])
    chunk = load_config(FIXTURE_CONFIG, ["retrieval.chunk_words=100"])
    api = load_config(FIXTURE_CONFIG, ["mode=api"])
    idx = root / "data" / "index"
    assert index_dir_for(idx, "c1", base) == index_dir_for(idx, "c1", same)
    dirs = {index_dir_for(idx, "c1", c) for c in (base, no_two, no_pg, chunk, api)}
    assert len(dirs) == 5 and index_dir_for(idx, "c1", base).name == f"c1@{ingest_fingerprint(base)}"
    assert len(ingest_fingerprint(base)) == 8


def test_two_paths_ablation_builds_a_separate_index_and_manifest_records_it(root):
    cfg_a = load_config(FIXTURE_CONFIG, ["components.verification=false", "components.reflection=false"])
    cfg_b = load_config(FIXTURE_CONFIG, ["components.two_paths=false", "components.verification=false",
                                         "components.reflection=false"])  # fmt: skip
    transport = omnirag_transport("Cannot determine: not in the data.")

    def run(cfg, label):
        return run_eval(
            label=label, sets="s2", systems=["omnirag"], config=cfg, runs_dir=root / "runs", root=root,
            factory=lambda n, c, rd, ix: OmniRAGSystem(c, rd, ix, transport=transport), log=lambda s: None,
        )  # fmt: skip

    ma, mb = run(cfg_a, "A"), run(cfg_b, "B")
    ia, ib = ma["systems_info"]["omnirag/1"], mb["systems_info"]["omnirag/1"]
    assert ia["indexes"]["c1"] != ib["indexes"]["c1"] and ia["ingest_fingerprint"] != ib["ingest_fingerprint"]
    assert Path(ia["indexes"]["c1"]).is_dir() and Path(ib["indexes"]["c1"]).is_dir()
    embeds = len(transport.embed_calls)
    run(cfg_a, "A2")  # same config: the existing index is reused
    assert len(transport.embed_calls) == embeds


def test_degraded_sources_are_reprocessed_only_on_a_labels_first_prepare_and_recorded(root):
    """Task 20: the repetitions of a label answer over the same index; degraded sources go to systems_info."""
    config = load_config(FIXTURE_CONFIG, ["components.verification=false", "components.reflection=false"])
    card_calls = []

    def respond(endpoint, payload):
        if "response_format" in payload:
            card_calls.append(1)
            raise fake_error(400, "card model unavailable")  # every card is a fallback card (degraded)
        return fake_text("Cannot determine: not in the data.")

    transport = FakeTransport(respond)

    def run(label, repeats):
        return run_eval(
            label=label, sets="s2", systems=["omnirag"], config=config, runs_dir=root / "runs", root=root,
            repeats=repeats, factory=lambda n, c, rd, ix: OmniRAGSystem(c, rd, ix, transport=transport),
            log=lambda s: None,
        )  # fmt: skip

    m = run("A", 2)
    assert len(card_calls) == 2  # rep 1 builds the index (two sources); rep 2 does not re-process
    assert list(m["prepared"]) == ["omnirag"] and m["prepared"]["omnirag"]["c1"]["rep"] == 1
    for rep in ("1", "2"):
        deg = m["systems_info"][f"omnirag/{rep}"]["degraded"]["c1"]
        assert set(deg) == {"notes_md", "runs_csv"} and all("card model unavailable" in d["card"] for d in deg.values())
    m = run("A", 3)  # resumed: rep 3 is a later preparation too
    assert len(card_calls) == 2 and m["prepared"]["omnirag"]["c1"]["rep"] == 1
    assert "degraded" in m["systems_info"]["omnirag/3"]
    run("B", 2)  # another label: its first preparation re-processes (the fallback cards are written again)
    assert len(card_calls) == 4
    info = m["systems_info"]
    assert info["omnirag/1"]["sources"]["c1"]["n"] == 2 and not m["index_drift"]
    assert info["omnirag/1"]["sources"] == info["omnirag/2"]["sources"] == info["omnirag/3"]["sources"]


def test_an_endpoint_that_is_down_stops_the_run_and_resume_finishes_it(root, config):
    down = "LLMError: endpoint 'local_answer' is down: 3 consecutive calls ran out of retries; not called for 60s"

    class Dead(FakeSystem):
        def answer(self, q):
            if q.id == "s1-2":
                FakeSystem.calls.append(q.id)
                return SystemOutput(answer="", error=down)
            return super().answer(q)

    m = go(root, config, repeats=2, factory=lambda n, *a: Dead(*a))
    assert FakeSystem.calls == ["s1-1", "s1-2"]  # nothing after the down endpoint, no second repetition
    assert m["status"] == "stopped" and "a model endpoint is down" in m["stop_reason"]
    FakeSystem.calls.clear()
    m = go(root, config, repeats=2)  # the endpoint is back: the error result is retried
    assert FakeSystem.calls == ["s1-2", "s1-3", "s1-4", "s1-1", "s1-2", "s1-3", "s1-4"]
    assert m["status"] == "complete"

    class DeadPrepare(FakeSystem):
        def prepare(self, corpus_dir):
            raise EndpointDown("endpoint 'local_embed' is down: 3 consecutive calls ran out of retries")

    FakeSystem.calls.clear()
    m = go(root, config, label="P", factory=lambda n, *a: DeadPrepare(*a))
    assert m["status"] == "stopped" and "a model endpoint is down" in m["stop_reason"] and FakeSystem.calls == []


def test_an_endpoint_that_latches_during_a_question_stops_the_run_and_the_question_is_retried(root):
    """The verifier endpoint latches while a question runs; OmniRAG absorbs the verifier failure (claims unchecked)
    and still answers, but the runner must not keep that answer."""
    import time

    from omnirag.llm import client as llm_client
    from omnirag.llm import reset_endpoint_health

    config = load_config(FIXTURE_CONFIG, ["components.agentic=false"])  # single shot, then verification
    course = ("course_api", config.endpoints["course_api"].base_url)
    state = {"latch": True, "verifier_calls": 0}

    def respond(endpoint, payload):
        if endpoint.model == "standard":  # course_api: the text verifier
            state["verifier_calls"] += 1
            return fake_text(json.dumps({"verdict": "supported", "quote": "", "reason": ""}))
        if "response_format" in payload:
            return fake_text(json.dumps(CARD))
        if state["latch"]:  # the verifier endpoint goes down while this question runs
            with llm_client._HEALTH_LOCK:
                llm_client._HEALTH[course] = [3, time.monotonic() + 60.0]
        eid = re.search(r"\[(chunk:[^\]]+)\]", payload["messages"][-1]["content"]).group(1)
        return fake_text(f"The H100 cluster is the more expensive one [{eid}].")

    transport = FakeTransport(respond)

    def run():
        return run_eval(
            label="L", sets="s2", systems=["omnirag"], config=config, runs_dir=root / "runs", root=root,
            factory=lambda n, c, rd, ix: OmniRAGSystem(c, rd, ix, transport=transport), log=lambda s: None,
        )  # fmt: skip

    m = run()
    rep_dir = root / "runs" / "L" / "omnirag" / "1"
    assert m["status"] == "stopped" and m["stop_reason"] == "endpoint course_api down after s2-1"
    res = json.loads((rep_dir / "s2-1.json").read_text())
    assert res["error"] == "endpoint_down_during_answer" and res["answer"] == "" and res["claims"] == []
    assert res["down_endpoints"] == ["course_api"] and state["verifier_calls"] == 0  # the verifier was skipped
    assert not (rep_dir / "s2-2.json").exists() and m["invocations"][0]["error_results"] == 1

    reset_endpoint_health()  # the cool-down is over
    state["latch"] = False
    m = run()
    assert m["status"] == "complete" and m["invocations"][1]["done"] == 2
    res = json.loads((rep_dir / "s2-1.json").read_text())
    assert res["error"] is None and res["answer"].startswith("The H100 cluster is the more expensive one [chunk:")
    assert state["verifier_calls"] == 2 and [c["status"] for c in res["claims"]] == ["verified"]


def test_index_drift_between_repetitions_is_warned_and_flagged(root, config):
    logs = []

    class Drifting(FakeSystem):
        made = 0

        def __init__(self, *a):
            super().__init__(*a)
            Drifting.made += 1
            self.n = 2 if Drifting.made == 1 else 3  # rep 2 sees a source rep 1 did not have

        def manifest_info(self):
            return {"sources": {"c1": {"n": self.n, "ids_sha256": f"h{self.n}"}}}

    m = go(root, config, repeats=2, factory=lambda n, *a: Drifting(*a), log=logs.append)
    assert m["index_drift"] is True
    assert m["index_drift_reps"] == {"fake": {"c1": {"1": {"n": 2, "ids_sha256": "h2"},
                                                     "2": {"n": 3, "ids_sha256": "h3"}}}}  # fmt: skip
    assert any(line.startswith("WARNING: [fake] the prepared sources differ") and "c1: reps 1, 2" in line
               for line in logs)  # fmt: skip
    assert m["status"] == "complete"  # detected, not prevented
    assert go(root, config, label="Same", repeats=2)["index_drift"] is False


def test_omnirag_context_too_long_is_a_deterministic_context_overflow(root, config, tmp_path):
    from types import SimpleNamespace

    from omnirag.llm import ContextTooLong

    sysm = OmniRAGSystem(config, tmp_path / "run", tmp_path / "idx")

    def overflow(*a, **kw):
        raise ContextTooLong("endpoint 'local_answer': maximum context length is 32768 tokens")

    sysm._rag = lambda corpus: SimpleNamespace(answer=overflow)
    out = sysm.answer(Question("s1-1", "s1", "c1", "Which cluster costs more?"))
    assert out.error.startswith("context_overflow: ") and eval_run.is_deterministic_error(out.error)


def test_index_lock_is_exclusive_across_holders(tmp_path):
    import fcntl

    d = tmp_path / "idx"
    with index_lock(d):
        assert (d / ".prepare.lock").is_file()
        with open(d / ".prepare.lock", "w") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with index_lock(d):
        pass


# --- fixes: decoding parity -------------------------------------------------------------------------------------------
def test_baseline_decoding_matches_omnirag_answer_calls(root, tmp_path):
    config = load_config(FIXTURE_CONFIG, ["agent.thinking=false", "agent.max_tokens=700"])
    transport = FakeTransport(lambda ep, payload: fake_text("<think>hmm</think>The answer is 7."))
    sysm = BM25RAGSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(corpus_dir("c1", root))
    out = sysm.answer(question())
    p = transport.calls[0]
    assert p["temperature"] == 0 and p["max_tokens"] == 700
    assert p["chat_template_kwargs"] == {"enable_thinking": False}  # local answer endpoint accepts template kwargs
    assert out.answer == "The answer is 7."


def test_bm25_top_k_comes_from_config(root, tmp_path):
    config = load_config(FIXTURE_CONFIG, ["baselines.bm25_top_k=2"])
    files = make_corpus(root, "c4", {f"d{i}.md": f"zebra number {i}. " * 40 for i in range(6)})
    transport = FakeTransport(lambda ep, payload: fake_text("ok"))
    sysm = BM25RAGSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(files)
    assert len(sysm.answer(question("c4", text="zebra")).details["retrieved"]) == 2


# --- fixes: manifest guards, profiles, spend ---------------------------------------------------------------------------
def test_resume_refuses_a_different_setup_unless_forced(root, config):
    go(root, config)
    other = load_config(FIXTURE_CONFIG, ["limits.main_turns=3"])
    with pytest.raises(eval_run.RunMismatch, match="config_fingerprint"):
        go(root, other)
    with pytest.raises(eval_run.RunMismatch, match="profiles"):
        go(root, config, profiles=["api_mode"])
    m = go(root, other, force_mixed=True)
    assert m["mixed"] is True and [i["config_fingerprint"] for i in m["invocations"]] == [
        config.fingerprint(),
        other.fingerprint(),
    ]


def test_manifest_records_dirty_tree_commit_and_hardware_sources(root, config, monkeypatch):
    monkeypatch.delenv("OMNIRAG_HARDWARE", raising=False)
    assert go(root, config)["hardware"] == "unspecified"
    monkeypatch.setenv("OMNIRAG_HARDWARE", "M1 Pro")
    assert go(root, config, label="L2")["hardware"] == "M1 Pro"
    m = json.loads((root / "runs/L2/manifest.json").read_text())
    assert isinstance(m["dirty_tree"], bool) and "commit" in m


def test_profiles_are_overlays_and_recorded(root):
    assert eval_run.split_profiles(["default"]) == [] and eval_run.split_profiles(
        ["api_mode,ablation_no_parsergen", "api_mode"]
    ) == ["api_mode", "ablation_no_parsergen"]
    cfg = load_config(FIXTURE_CONFIG, profiles=["ablation_no_parsergen"])
    assert cfg.components["parsergen"] is False
    m = go(root, cfg, profiles=["ablation_no_parsergen"])
    assert m["profiles"] == ["ablation_no_parsergen"] and m["profile"] == "ablation_no_parsergen"
    assert go(root, cfg, label="L2", custom_config=True)["profile"] == "custom"
    assert go(root, load_config(FIXTURE_CONFIG), label="L3")["profile"] == "default"
    assert eval_run.main(["--set", "s1", "--label", "x", "--profile", "nope"]) == 2


def test_spent_usd_includes_ingestion_and_errored_questions(root, config):
    class Metered(FakeSystem):
        total = 0.0

        def prepare(self, corpus_dir):
            Metered.total += 0.3  # ingestion

        def answer(self, q):
            Metered.total += 0.1  # tokens spent even when the question then fails
            if q.id == "s1-2":
                raise RuntimeError("late failure")
            return SystemOutput(answer="a", usage={"cost_usd": 0.0})

        def spent_usd(self):
            return Metered.total

    Metered.total = 0.0
    m = go(root, config, factory=lambda n, *a: Metered(*a))
    assert m["spent_usd"] == pytest.approx(0.7)  # 0.3 + 4 x 0.1, the errored question included


def test_result_record_identity_keys_win_and_questions_merge(root, config):
    q = Question("s1-1", "s1", "c1", "the question")
    out = SystemOutput(answer="a", details={"question": "other", "qid": "wrong", "label": "x", "extra": 1})
    rec = eval_run.result_record(q, "fake", 2, "L", out)
    assert rec["question"] == "the question" and rec["qid"] == "s1-1" and rec["label"] == "L" and rec["extra"] == 1
    go(root, config, sets="s1")
    m = go(root, config, sets="s1,s2")
    assert m["questions"] == 6 and len(m["question_ids"]) == 6


# --- fix round 2 ---------------------------------------------------------------------------------------------------
def test_spend_baseline_is_per_system_run_not_per_object_id(root, config, monkeypatch):
    """Two systems of different runs report the same `id()` (as CPython may do for a freed object) and each has its own
    total starting at 0; the spend must still be the true sum. Keyed by `id(system)` this goes negative."""

    class Own(FakeSystem):
        n = 0

        def __init__(self, *a):
            super().__init__(*a)
            Own.n += 1
            self.price = 0.1 * Own.n  # distinct per instance
            self.total = 0.0

        def prepare(self, corpus_dir):
            self.total += 0.3

        def answer(self, q):
            self.total += self.price
            return SystemOutput(answer="a", usage={"cost_usd": 0.0})

        def spent_usd(self):
            return self.total

    monkeypatch.setattr(eval_run, "id", lambda obj: 4242, raising=False)  # every object looks like the same one
    m = go(root, config, systems=["fake", "fake2"], repeats=2, factory=lambda n, *a: Own(*a))
    assert Own.n == 4
    expected = sum(0.3 + 4 * 0.1 * k for k in range(1, 5))  # prepare + 4 questions per instance, prices 0.1..0.4
    assert m["spent_usd"] == pytest.approx(expected) and expected == pytest.approx(5.2)


def test_fingerprint_covers_only_the_ingestion_roles_endpoints():
    base = load_config(FIXTURE_CONFIG)
    cards = load_config(FIXTURE_CONFIG, ["roles.local.planner=course_api"])
    card_model = load_config(FIXTURE_CONFIG, ["endpoints.local_answer.model=other-model"])
    pg_role = load_config(FIXTURE_CONFIG, ["parsergen.role=verifier_text"])  # -> course_api
    embed_url = load_config(FIXTURE_CONFIG, ["endpoints.local_embed.base_url=https://example.test/v1"])
    vision = load_config(FIXTURE_CONFIG, ["roles.local.vision=course_api"])
    assert len({ingest_fingerprint(c) for c in (base, cards, card_model, pg_role, embed_url, vision)}) == 6
    # answer-time roles (judge, full-read, text verifier on course_api) and unused endpoints do not count
    for override in ("endpoints.course_api.base_url=https://example.test/v1", "roles.local.judge=local_answer",
                     "endpoints.course_embed.base_url=https://example.test/v1", "verify.rel_tol=0.1"):  # fmt: skip
        assert ingest_fingerprint(load_config(FIXTURE_CONFIG, [override])) == ingest_fingerprint(base), override


def test_answer_format_without_citations_and_omnirag_text_unchanged():
    import hashlib

    from eval.systems.base import render_prompt
    from omnirag.agent.prompts import _ANSWER_FORMAT, answer_format

    plain = answer_format(cited=False).lower()
    assert "cit" not in plain and "cannot determine:" in plain and "language of the question" in plain
    assert "answer that part and state precisely what is missing" in plain
    assert answer_format(cited=True) == _ANSWER_FORMAT and "Cite every fact" in _ANSWER_FORMAT
    # the text OmniRAG's prompts use is pinned: a change is deliberate (last: the entity-absence abstention rule)
    digest = hashlib.sha256(_ANSWER_FORMAT.encode()).hexdigest()
    assert digest == "d61b09a1540f77e998ae105ebae4538902cba4d9dd429f2d209acd54c56f0c6e"
    assert "cit" not in render_prompt("{answer_format}").lower()


def test_raw_text_fallback_reads_utf8_and_skips_binary(root, config, tmp_path):
    files = {
        "mail.eml": "From: ada@example.com\nSubject: Budget\n\nThe budget is 42 thousand.",
        "talk.srt": "1\n00:00:01,000 --> 00:00:02,000\nHello there\n",
        "data.parquet": b"PAR1\xff\xfe\x80\x81",
        "notes.md": "plain notes " * 5,
    }
    d = make_corpus(root, "c5", files)
    transport = FakeTransport(lambda ep, payload: fake_text("42 thousand."))
    full = FullReadSystem(config, tmp_path / "r1", transport=transport)
    full.prepare(d)
    out = full.answer(question("c5", text="What is the budget?"))
    user = transport.calls[0]["messages"][0]["content"]  # the corpus text is in the system message
    assert "=== FILE mail.eml ===\nFrom: ada@example.com" in user and "Hello there" in user
    assert "data.parquet" not in user
    assert sorted(out.details["raw_text_files"]) == ["mail.eml", "talk.srt"]
    assert [n["file"] for n in out.details["skipped_files"]] == ["data.parquet"]
    assert "UnicodeDecodeError" in out.details["skipped_files"][0]["note"]
    bm = BM25RAGSystem(config, tmp_path / "r2", transport=transport)
    bm.prepare(d)
    out2 = bm.answer(question("c5", text="budget thousand"))
    assert any(r["relpath"] == "mail.eml" for r in out2.details["retrieved"])


def test_bm25_cited_evidence_layout_map_and_claim_ids(root, config, tmp_path):
    files = make_corpus(
        root, "c6", {"a.md": "The zebra herd has 12 animals. " * 10, "b.md": "Lions rest all day. " * 10}
    )
    answer = "There are 12 zebras [P1]. Lions rest [P2, P3] and sleep [P9]. No citation here."
    transport = FakeTransport(lambda ep, payload: fake_text(answer))
    sysm = BM25RAGSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(files)
    out = sysm.answer(question("c6", text="zebra herd lions"))
    system, user = (m["content"] for m in transport.calls[0]["messages"])
    assert user.startswith("Excerpts:\n[P1] ") and "\n\n[P2] " in user and user.endswith("Question: zebra herd lions")
    assert "labelled [P1], [P2]" in system and "Cite every fact inline with the label" in system
    ev = out.details["evidence"]
    assert set(ev) == {"P1", "P2"} and set(ev["P1"]) == {"id", "file", "text"}
    assert ev["P1"]["id"].startswith("bm25:") and ev["P1"]["file"] in {"a.md", "b.md"}
    assert ev["P1"]["text"] in user
    assert out.claims[0]["text"] == "There are 12 zebras [P1]."  # exact substring of the answer
    assert [c["evidence_ids"] for c in out.claims] == [["P1"], ["P2", "P3", "P9"], []]
    assert out.evidence_ids == ["P1", "P2", "P3", "P9"]  # unknown labels are kept, never dropped
    record = eval_run.result_record(question("c6"), "bm25rag", 1, "L", out)
    assert record["evidence"]["P1"]["file"] == ev["P1"]["file"] and "P9" not in record["evidence"]


def test_fullread_has_no_citations_and_no_evidence_map(root, config, tmp_path):
    transport = FakeTransport(lambda ep, payload: fake_text("10.5 dollars per hour."))
    sysm = FullReadSystem(config, tmp_path / "run", transport=transport)
    sysm.prepare(corpus_dir("c1", root))
    out = sysm.answer(question())
    assert "evidence" not in out.details and out.evidence_ids == []
    assert "[P1]" not in transport.calls[0]["messages"][0]["content"]


# --- final review: resume compatibility, errors, key preflight, input digests -------------------------------------
def test_resume_compares_code_trees_and_dirty_flag_not_the_commit(root, config, monkeypatch):
    m = go(root, config)
    assert set(m["code_trees"]) == {"omnirag", "eval", "configs"} and isinstance(m["dirty_tree"], bool)
    monkeypatch.setattr(eval_run, "git_commit", lambda r: "another-commit")  # a new commit, same code: compatible
    m2 = go(root, config)
    assert not m2["mixed"] and m2["invocations"][1]["commit"] == "another-commit"
    trees = dict(m["code_trees"], omnirag="0" * 12)
    monkeypatch.setattr(eval_run, "code_trees", lambda r=None: trees)  # the code changed
    with pytest.raises(eval_run.RunMismatch, match=r"code_trees\.omnirag"):
        go(root, config)
    monkeypatch.setattr(eval_run, "code_trees", lambda r=None: m["code_trees"])
    monkeypatch.setattr(eval_run, "git_dirty", lambda r, paths=(): not m["dirty_tree"])
    with pytest.raises(eval_run.RunMismatch, match="dirty_tree"):
        go(root, config)
    assert go(root, config, force_mixed=True)["mixed"] is True


def test_code_trees_hash_content_of_code_and_questions(tmp_path):
    for rel, text in (("omnirag/a.py", "x = 1\n"), ("configs/default.yaml", "mode: local\n"),
                      ("eval/run.py", "y = 2\n"), ("eval/data/questions/s.jsonl", "{}\n"),
                      ("eval/notes.md", "ignored\n")):  # fmt: skip
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    first = eval_run.code_trees(tmp_path)
    (tmp_path / "eval" / "notes.md").write_text("changed\n")  # not code, not questions
    assert eval_run.code_trees(tmp_path) == first
    (tmp_path / "eval/data/questions/s.jsonl").write_text('{"id": 1}\n')
    changed = eval_run.code_trees(tmp_path)
    assert changed["eval"] != first["eval"] and changed["omnirag"] == first["omnirag"]


def test_error_results_make_the_run_complete_with_errors_and_exit_nonzero(root, config, monkeypatch):
    FakeSystem.fail = {"s1-2"}
    m = go(root, config)
    assert m["status"] == "complete_with_errors" and m["invocations"][0]["error_results"] == 1
    monkeypatch.setattr(eval_run, "load_set", lambda sets, r=ROOT: load_set(sets, root))
    monkeypatch.setattr(eval_run, "default_factory", fake_factory)
    monkeypatch.setattr(eval_run, "served_models", lambda c, roles: {})
    args = ["--set", "s1", "--system", "omnirag", "--label", "CLI", "--runs-dir", str(root / "runs"),
            "--config", str(FIXTURE_CONFIG)]  # fmt: skip
    monkeypatch.setattr(eval_run, "run_eval", lambda **kw: go(root, config, label="CLI2"))
    assert eval_run.main(args) == 1  # s1-2 fails again
    FakeSystem.fail = set()
    assert eval_run.main(args) == 0


def test_deterministic_errors_are_counted_apart_and_do_not_fail_the_run(root, config, monkeypatch, capsys):
    class Overflowing(FakeSystem):
        def answer(self, q):
            if q.id == "s1-1":
                return SystemOutput(answer="", error="context_overflow")
            return super().answer(q)

    m = go(root, config, factory=lambda n, *a: Overflowing(*a))
    inv = m["invocations"][0]
    assert m["status"] == "complete" and inv["error_results"] == 0 and inv["deterministic_error_results"] == 1
    FakeSystem.fail = {"s1-2"}  # a transient error still fails the run
    m = go(root, config, label="L2", factory=lambda n, *a: Overflowing(*a))
    inv = m["invocations"][0]
    assert m["status"] == "complete_with_errors" and inv["error_results"] == 1
    assert inv["deterministic_error_results"] == 1
    monkeypatch.setattr(eval_run, "run_eval", lambda **kw: go(root, config, label="L3",
                                                             factory=lambda n, *a: Overflowing(*a)))  # fmt: skip
    FakeSystem.fail = set()
    args = ["--set", "s1", "--label", "CLI", "--config", str(FIXTURE_CONFIG)]
    assert eval_run.main(args) == 0
    assert "1 deterministic error results" in capsys.readouterr().out


def test_missing_key_fails_before_any_work(root, monkeypatch):
    monkeypatch.delenv("CS2680_API_KEY")
    config = load_config(FIXTURE_CONFIG)  # fullread and verifier_text -> course_api
    with pytest.raises(eval_run.ConfigError, match="system fullread cannot run: role 'fullread'.*CS2680_API_KEY"):
        go(root, config, systems=["fake", "fullread"])
    assert FakeSystem.calls == [] and FakeSystem.prepared == [] and not (root / "runs" / "L").exists()
    with pytest.raises(eval_run.ConfigError, match="system omnirag cannot run: role 'verifier_text'"):
        go(root, load_config(FIXTURE_CONFIG, ["verify.text_fallback_role=null"]), systems=["omnirag"])  # no fallback
    monkeypatch.delenv("RAGFLOW_API_KEY", raising=False)
    with pytest.raises(eval_run.ConfigError, match="RAGFLOW_API_KEY"):
        go(root, load_config(FIXTURE_CONFIG, ["components.verification=false"]), systems=["ragflow_agentic"])
    monkeypatch.setattr(eval_run, "load_config", lambda *a, **k: config)
    assert eval_run.main(["--set", "s1", "--system", "fullread", "--label", "x"]) == 2


def test_manifest_records_input_digests_components_and_served_models(root, config):
    seen = []

    def probe(cfg, roles):
        seen.append(list(roles))
        return {"local_answer": ["omni-answer"]}

    m = go(root, config, sets="s1,s2", model_probe=probe)
    inv = m["invocations"][0]
    q = root / "eval" / "data" / "questions"
    assert inv["question_files"] == {"s1": eval_run.file_sha256(q / "s1.jsonl"), "s2": eval_run.file_sha256(q / "s2.jsonl")}
    assert inv["corpus_manifests"] == {"c1": None}  # the test corpus has no MANIFEST.json
    assert inv["served_models"] == {"local_answer": ["omni-answer"]} and seen == [[]]  # fake system: no roles
    assert m["components"] == config.components
    assert go(root, config, label="L2")["invocations"][0]["served_models"] is None  # not probed unless asked


def test_served_models_is_best_effort(monkeypatch):
    import httpx

    def fake_get(url, timeout, headers):
        if "30000" in url:
            return httpx.Response(200, json={"data": [{"id": "omni-answer"}]}, request=httpx.Request("GET", url))
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", fake_get)
    out = eval_run.served_models(load_config(FIXTURE_CONFIG), ["answer", "embed", "planner"])
    assert out == {"local_answer": ["omni-answer"], "local_embed": "unavailable: ConnectError"}


def test_ragflow_agentic_is_its_own_system_name(monkeypatch, tmp_path):
    from eval.systems import ragflow as rf

    made = []

    class Stub:
        def __init__(self, config, run_dir, index_root, mode):
            made.append(mode)

    monkeypatch.setattr(rf, "RagflowSystem", Stub)
    cfg = load_config(FIXTURE_CONFIG)
    eval_run.default_factory("ragflow", cfg, tmp_path, tmp_path)
    eval_run.default_factory("ragflow_agentic", cfg, tmp_path, tmp_path)
    assert made == ["naive", "agentic"] and "mode" not in rf.RagflowSettings.model_fields
