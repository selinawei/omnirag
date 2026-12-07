"""Task 28: ranking feedback (omnirag/feedback.py): metrics on a scripted tool log, the full-index ranks of missed
evidence, and the pipeline record (`<run_dir>/feedback.jsonl`, `QAResult.retrieval_feedback`), which changes nothing
the model sees."""

import itertools
import json
import math
import re
from types import SimpleNamespace

import pytest

from omnirag import feedback as fb
from omnirag.answer import Claim
from omnirag.config import load_config
from omnirag.llm import FakeTransport, LLMClient, fake_text, fake_tool_calls
from omnirag.retrieve import HybridIndex
from omnirag.store import ChunkSpec, Store
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG
from tests.test_verify import DRAFT_SQL, QUESTION, SQL_ID, keys, rag_with, recompute_script, tool_text, verdict  # noqa: F401
from tests.test_verify_correctness import GOOD

C = [f"chunk:doc_md:c{i}" for i in range(10)]


def search_call(query, ids, **kw):
    ranks = [{"id": i, "fused": n, "bm25": n + 1, "dense": n} for n, i in enumerate(ids, 1)]
    filters = {"source_ids": None, "kinds": None, "exclude_source_ids": []}
    return {"tool": "search", "args": {"query": query, **kw}, "evidence_ids": list(ids), "error": None,
            "data": {"hits": list(ids), "ranks": ranks, "query": query, "k": len(ids), "filters": filters}}  # fmt: skip


class Index:
    """rows (the searchable ids) and rank_of returning fixed full-index ranks, recording each request."""

    def __init__(self):
        self.rows = [{"chunk_id": c} for c in C]
        self.requests = []

    def rank_of(self, query, ids, **kw):
        self.requests.append((query, list(ids), kw))
        return {i: {"fused": 10 + int(i[-1]), "bm25": 30 + int(i[-1]), "dense": 7, "candidate": True} for i in ids}


@pytest.fixture
def scripted():
    calls = [
        search_call("gpu cost", C[1:7]),  # c1..c6
        search_call("speech budget", [C[7], C[3]]),
        {"tool": "run_sql", "args": {"query": "SELECT 1"}, "evidence_ids": ["sql:abcdefabcdef"], "error": None,
         "data": {"evidence_id": "sql:abcdefabcdef", "lineage": {"runs": [3, 5]}, "lineage_counts": {"runs": 2},
                  "lineage_exact": True}},
        {"tool": "read_source", "args": {"source": "doc_md", "part": 2}, "evidence_ids": [C[9]], "error": None,
         "data": {"source": "doc_md"}},
        {"tool": "search", "args": {"query": ""}, "evidence_ids": [], "error": "bad", "data": {}},
    ]  # fmt: skip
    claims = [
        Claim("A.", [C[3]], "verified"),
        Claim("B.", [C[9], "sql:abcdefabcdef"], "revised"),
        Claim("C.", [C[1]], "removed"),
        Claim("D.", ["row:runs:5"], "failed_kept"),
        Claim("E.", [C[8]], "verified"),  # attached by the verifier: no logged call produced it
        Claim("F.", [C[2]], "unchecked"),
    ]  # fmt: skip
    return calls, claims


def test_verified_cited_counts_verified_and_revised_only(scripted):
    _, claims = scripted
    assert fb.verified_cited(claims) == [C[3], C[9], "sql:abcdefabcdef", C[8]]


def test_metrics_on_a_scripted_trace(scripted):
    calls, claims = scripted
    index = Index()
    rec = fb.build_record("q1", "Q?", calls, claims, index, k=5)
    s1, s2 = rec["searches"]  # the failed search is not a ranking
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)  # three searchable relevant ids, k = 5
    # call 1 ranks c1..c6: the first relevant id (c3) is 3rd
    assert s1["hit_at_k"] is True and s1["rr"] == round(1 / 3, 4) and s1["cited"] == [C[3]]
    assert s1["ndcg_at_k"] == round((1 / math.log2(4)) / ideal, 4)
    assert [r["id"] for r in s1["results"]] == C[1:7] and s1["results"][0] == {"id": C[1], "fused": 1, "bm25": 2,
                                                                               "dense": 1}  # fmt: skip
    # missed: relevant searchable ids this call did not return, from other calls or verification, with full ranks
    assert [(m["id"], m["from"], m["fused"], m["bm25"], m["dense"]) for m in s1["missed"]] == [
        (C[9], "read_source", 19, 39, 7), (C[8], "verify", 18, 38, 7)]  # fmt: skip
    assert index.requests[0] == ("gpu cost", [C[9], C[8]], {"source_ids": None, "kinds": None,
                                                           "exclude_source_ids": set()})  # fmt: skip
    # call 2 ranks c7, c3
    assert s2["rr"] == 0.5 and s2["ndcg_at_k"] == round((1 / math.log2(3)) / ideal, 4)
    assert [m["id"] for m in s2["missed"]] == [C[9], C[8]]
    # hit@k uses the cutoff: with k = 2 the first call misses c3 (rank 3), the reciprocal rank does not
    small = fb.build_record("q1", "Q?", calls, claims, Index(), k=2)["searches"][0]
    assert small["hit_at_k"] is False and small["rr"] == round(1 / 3, 4) and small["ndcg_at_k"] == 0.0
    # run_sql: lineage row ids, and what of it was cited by a verified claim (row:runs:5's claim failed)
    (sql,) = rec["sql"]
    assert sql["lineage_ids"] == ["row:runs:3", "row:runs:5"] and sql["lineage_rows"] == 2
    assert sql["cited"] == ["sql:abcdefabcdef"]
    (read,) = rec["reads"]
    assert read["target"] == {"source": "doc_md", "part": 2} and read["cited"] == [C[9]]
    assert rec["verified_by_tool"] == {"search": 1, "read_source": 1, "run_sql": 1, "verify": 1}
    s = fb.summary(rec)
    assert s["search_calls"] == 2 and s["measured_search_calls"] == 2 and s["sql_calls"] == 1 and s["read_calls"] == 1
    assert s["hit_at_k"] == 1.0 and s["mrr"] == round((round(1 / 3, 4) + 0.5) / 2, 4) and s["missed"] == 4
    assert s["missed_fused_ranks"] == [18, 18, 19, 19] and s["verified_ids"] == 4 and s["searchable_verified_ids"] == 3


def test_no_verified_citation_means_no_signal(scripted):
    calls, claims = scripted
    for c in claims:
        c.status = "unchecked"  # verification off
    s = fb.summary(fb.build_record("q", "Q?", calls, claims, Index(), k=5))
    assert s["verified_ids"] == 0 and s["hit_at_k"] is None and s["mrr"] is None and s["ndcg_at_k"] is None
    assert s["missed"] == 0 and s["any_hit_at_k"] is None


def test_sql_only_answers_have_no_measurable_search(scripted):
    calls, _ = scripted
    claims = [Claim("A.", ["sql:abcdefabcdef"], "verified")]
    rec = fb.build_record("q", "Q?", calls, claims, Index(), k=5)
    assert all(x["hit_at_k"] is None and x["rr"] is None and not x["missed"] for x in rec["searches"])
    assert fb.summary(rec)["measured_search_calls"] == 0 and rec["verified_by_tool"] == {"run_sql": 1}


def test_ranking_metrics_edge_cases():
    assert fb.ranking_metrics(["a", "b"], set(), 5) == {"hit_at_k": None, "rr": None, "ndcg_at_k": None}
    assert fb.ranking_metrics(["a", "b"], {"a"}, 5) == {"hit_at_k": True, "rr": 1.0, "ndcg_at_k": 1.0}
    assert fb.ranking_metrics(["x", "y"], {"a"}, 5) == {"hit_at_k": False, "rr": 0.0, "ndcg_at_k": 0.0}


def test_append_is_one_redacted_json_line_per_record(tmp_path):
    fb.append(tmp_path, {"qid": "q1", "question": "key sk-abcdefghijklmnopqrstuvwxyz"}, Tracer.null().redact)
    fb.append(tmp_path, {"qid": "q2"})
    lines = (tmp_path / fb.FEEDBACK_FILE).read_text().splitlines()
    assert [json.loads(x)["qid"] for x in lines] == ["q1", "q2"] and "sk-abc" not in lines[0]


# --- the index: ranks of the hits and of missed chunks -------------------------------------------------------------
@pytest.fixture
def index(tmp_path):
    s = Store.create(tmp_path / "index")
    f = tmp_path / "doc.md"
    f.write_text("x")
    sid = s.add_source("doc.md", f, "markdown", "p")
    s.add_chunks(sid, [ChunkSpec(t, 1, "S") for t in (
        "The H100 cluster costs more per hour than the A100 cluster", "Quarterly revenue grew with enterprise deals",
        "Migration of the billing database finishes in March", "Lunch menu: pasta and salad",
        "GPU cluster maintenance window is on Sunday", "The speech team trains on the H100 cluster")])  # fmt: skip
    config = load_config(FIXTURE_CONFIG)
    transport = FakeTransport([])
    llm = LLMClient(config, Tracer.null(), transport=transport)
    return HybridIndex.build(s, llm, config, Tracer.null()), transport


def test_hits_carry_ranks_and_rank_of_agrees_without_a_model_call(index):
    idx, transport = index
    hits = idx.search("H100 cluster cost", k=3)
    assert all(h.dense_rank is not None for h in hits) and hits[0].bm25_rank is not None
    every = idx.search("H100 cluster cost", k=6)
    assert [h.chunk_id for h in every[:3]] == [h.chunk_id for h in hits]
    embeds = len(transport.embed_calls)
    ranks = idx.rank_of("H100 cluster cost", [h.chunk_id for h in every] + ["chunk:nope:c0"])
    assert len(transport.embed_calls) == embeds  # the cached query vector: no model call
    for pos, h in enumerate(every, 1):
        assert ranks[h.chunk_id] == {"fused": pos, "bm25": h.bm25_rank, "dense": h.dense_rank, "candidate": True}
    assert ranks["chunk:nope:c0"] == {"fused": None, "bm25": None, "dense": None, "candidate": False}
    other = idx.rank_of("H100 cluster cost", [every[0].chunk_id], source_ids=["elsewhere"])
    assert other[every[0].chunk_id]["candidate"] is False  # filtered out by the call's filters
    cold = idx.rank_of("never searched before", [every[0].chunk_id])[every[0].chunk_id]
    assert cold["fused"] is None and cold["dense"] is None and cold["candidate"] is True
    assert len(transport.embed_calls) == embeds


def test_search_results_do_not_depend_on_the_rank_fields(index):
    idx, _ = index
    for method in ("hybrid", "bm25", "dense"):
        hits = idx.search("billing database migration", method=method, k=4)
        assert hits and all(a.score >= b.score for a, b in itertools.pairwise(hits))
        assert (hits[0].bm25_rank is None) == (method == "dense") and (hits[0].dense_rank is None) == (method == "bm25")


# --- the pipeline --------------------------------------------------------------------------------------------------
@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "runs.csv").write_text("project,month,cost\nspeech,2024-06,4000.0\nspeech,2024-07,4495.01\n")
    (root / "notes.md").write_text("# Notes\n\nThe speech team trains its models on the shared GPU cluster.\n")
    return root


def script_answer(router):
    def write(payload):
        text = tool_text(payload)
        sid = SQL_ID.search(text).group(0)
        chunk = re.search(r"\[(chunk:notes_md:c\d+)\]", text).group(1)
        return fake_text(f"The speech project's GPU cost in June-July 2024 was $8,495.01 [{sid}].\n\n"
                         f"The speech team trains on the shared GPU cluster [{chunk}].")  # fmt: skip

    router.queues["agent"] += [fake_tool_calls([("search", {"query": "speech team GPU cluster"}),
                                                ("run_sql", {"query": DRAFT_SQL})]), write]  # fmt: skip
    router.queues["numeric"] += recompute_script(GOOD)
    router.queues["text"] += [verdict("supported"), verdict("supported")]


def test_pipeline_writes_feedback_and_a_gold_free_summary(tmp_path, corpus):
    rag, router = rag_with(tmp_path, corpus, ["components.verification=true"])
    script_answer(router)
    res = rag.answer(QUESTION, qid="q1")
    assert [c.status for c in res.claims] == ["verified", "verified"]
    s = res.retrieval_feedback
    assert s["search_calls"] == 1 and s["sql_calls"] == 1 and s["verified_ids"] == 2
    assert s["hit_at_k"] == 1.0 and s["mrr"] == 1.0 and s["verified_by_tool"] == {"run_sql": 1, "search": 1}
    assert not any("gold" in k for k in s)
    (line,) = (tmp_path / "run" / fb.FEEDBACK_FILE).read_text().splitlines()
    rec = json.loads(line)
    assert (
        rec["qid"] == "q1" and rec["question"] == QUESTION and rec["searches"][0]["query"] == "speech team GPU cluster"
    )
    assert rec["searches"][0]["results"][0]["fused"] == 1 and rec["sql"][0]["cited"]
    assert not any("gold" in k for k in rec)
    from eval.systems.omnirag_sys import output_from_result

    assert output_from_result(res).details["retrieval_feedback"] == s


def test_feedback_log_changes_nothing_the_model_sees(tmp_path, corpus):
    out = {}
    for flag in ("true", "false"):
        rag, router = rag_with(tmp_path / flag, corpus, ["components.verification=true",
                                                         f"components.feedback_log={flag}"])  # fmt: skip
        script_answer(router)
        res = rag.answer(QUESTION, qid="q1")
        out[flag] = (res, router)
    on, off = out["true"], out["false"]
    assert on[0].answer == off[0].answer and on[0].retrieval_feedback and off[0].retrieval_feedback is None
    for stage in ("agent", "numeric", "text"):
        assert [p["messages"] for p in on[1].calls[stage]] == [p["messages"] for p in off[1].calls[stage]]
        assert [p.get("tools") for p in on[1].calls[stage]] == [p.get("tools") for p in off[1].calls[stage]]
    assert not (tmp_path / "false" / "run" / fb.FEEDBACK_FILE).exists()


def test_a_feedback_failure_never_breaks_the_answer(tmp_path, corpus, monkeypatch):
    rag, router = rag_with(tmp_path, corpus, ["components.verification=true"])
    script_answer(router)
    monkeypatch.setattr(fb, "build_record", lambda *a, **k: 1 / 0)
    res = rag.answer(QUESTION, qid="q1")
    assert res.retrieval_feedback is None and res.answer.startswith("The speech project's GPU cost")


def test_feedback_settings_are_typed_with_defaults(load):
    from omnirag.config import DEFAULT_COMPONENTS, ConfigError, FeedbackSettings

    assert DEFAULT_COMPONENTS["feedback_log"] is True and load_config().components["feedback_log"] is True
    assert load_config().feedback == FeedbackSettings() and load_config(FIXTURE_CONFIG).feedback.k == 5
    assert load_config(FIXTURE_CONFIG, ["feedback.k=3"]).feedback.k == 3
    with pytest.raises(ConfigError):
        load_config(FIXTURE_CONFIG, ["feedback.k=0"])
    with pytest.raises(ConfigError):
        load_config(FIXTURE_CONFIG, ["feedback.nope=1"])


def test_feedback_is_not_in_the_ingestion_fingerprint():
    from omnirag.ingest.fingerprint import ingest_fingerprint

    base = load_config(FIXTURE_CONFIG)
    assert ingest_fingerprint(base) == ingest_fingerprint(load_config(FIXTURE_CONFIG, ["components.feedback_log=false",
                                                                                      "feedback.k=3"]))  # fmt: skip


def test_index_rank_ids_ignore_unknown_rows():
    rec = fb.build_record("q", "Q?", [search_call("x", [C[1]])], [Claim("A.", ["page:doc_md:3"], "verified")],
                          SimpleNamespace(rows=[{"chunk_id": C[1]}]), k=5)  # fmt: skip
    assert rec["searchable_verified_ids"] == [] and rec["searches"][0]["hit_at_k"] is None


def test_feedback_is_computed_after_the_latency_is_taken(tmp_path, corpus, monkeypatch):
    import time

    rag, router = rag_with(tmp_path, corpus, ["components.verification=true"])
    script_answer(router)
    real = fb.build_record

    def slow(*a, **k):
        time.sleep(1.0)
        return real(*a, **k)

    monkeypatch.setattr(fb, "build_record", slow)
    res = rag.answer(QUESTION, qid="q1")
    assert res.retrieval_feedback["search_calls"] == 1 and res.latency_s < 1.0
