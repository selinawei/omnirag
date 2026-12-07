import itertools

import numpy as np
import pytest

from omnirag.config import load_config
from omnirag.llm import FakeTransport, LLMClient
from omnirag.retrieve import HybridIndex, IndexMismatchError, tokenize
from omnirag.store import ChunkSpec, Store
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


def make_llm(config=None):
    config = config or load_config(FIXTURE_CONFIG)
    return config, LLMClient(config, Tracer.null(), transport=FakeTransport([]))


@pytest.fixture
def store(tmp_path):
    s = Store.create(tmp_path / "index")
    docs = {
        "gpu.md": ("markdown", [
            ChunkSpec("The H100 cluster costs more per hour than the A100 cluster", 1, "Pricing"),
            ChunkSpec("Quarterly revenue grew because of enterprise contracts", 2, "Revenue"),
            ChunkSpec("Whiteboard photo shows the migration plan", 3, "Plan", kind="image_caption"),
        ]),
        "notes.txt": ("text", [
            ChunkSpec("Migration of the billing database finishes in March", 1, "Migration"),
            ChunkSpec("Lunch menu: pasta and salad", 1, "Misc", kind="ocr"),
        ]),
    }  # fmt: skip
    for rel, (fmt, chunks) in docs.items():
        f = tmp_path / rel
        f.write_text("x")
        sid = s.add_source(rel, f, fmt, "p")
        s.add_chunks(sid, chunks)
    return s


@pytest.fixture
def index(store):
    config, llm = make_llm()
    return HybridIndex.build(store, llm, config, Tracer.null())


def test_tokenize_stopwords():
    assert tokenize("The H100 costs, in USD!") == ["h100", "costs", "usd"]


def test_hybrid_finds_relevant_chunk(index):
    hits = index.search("H100 cluster price")
    assert hits[0].chunk_id == "chunk:gpu_md:c0"
    assert hits[0].evidence_id == hits[0].chunk_id
    assert hits[0].relpath == "gpu.md" and hits[0].section == "Pricing" and hits[0].page == 1
    assert "H100" in hits[0].text and not hits[0].text.startswith("gpu.md")


@pytest.mark.parametrize("method", ["hybrid", "bm25", "dense"])
def test_each_method(index, method):
    hits = index.search("billing database migration", method=method)
    assert hits and hits[0].source_id == "notes_txt"
    assert all(a.score >= b.score for a, b in itertools.pairwise(hits))


def test_bm25_only_returns_lexical_matches(index):
    assert index.search("zzzunknownterm", method="bm25") == []
    assert [h.chunk_id for h in index.search("pasta", method="bm25")] == ["chunk:notes_txt:c1"]


def test_bad_method(index):
    with pytest.raises(ValueError):
        index.search("x", method="nope")


def test_filters(index):
    assert {h.source_id for h in index.search("migration", source_ids=["gpu_md"])} == {"gpu_md"}
    assert {h.kind for h in index.search("migration", kinds=["image_caption"])} == {"image_caption"}
    assert {h.source_id for h in index.search("migration", formats=["text"])} == {"notes_txt"}
    assert index.search("migration", source_ids=["gpu_md"], formats=["text"]) == []
    assert index.search("migration", source_ids=[]) == []


def test_k_default_and_cap(index):
    assert len(index.search("cluster", method="dense")) == 5  # only 5 chunks; default top_k 8
    assert len(index.search("cluster", k=2, method="dense")) == 2
    config, llm = make_llm()
    big = HybridIndex(index.rows * 4, np.tile(index.embeddings, (4, 1)), llm, config, Tracer.null())
    assert len(big.search("cluster", k=50, method="dense")) == 10


def test_empty_cases(tmp_path, index):
    assert index.search("") == [] and index.search("   ") == []
    empty = Store.create(tmp_path / "empty")
    config, llm = make_llm()
    idx = HybridIndex.build(empty, llm, config, Tracer.null())
    assert idx.search("anything") == []
    assert HybridIndex.load(empty.index_dir, llm, config, Tracer.null()).search("anything") == []


def test_rrf_ordering_crafted():
    config, llm = make_llm()
    rows = [
        {"chunk_id": f"chunk:s:c{i}", "source_id": "s", "relpath": "s.md", "format": "markdown", "page": None,
         "section": None, "kind": "text", "text": t}
        for i, t in enumerate(["alpha", "alpha alpha beta", "gamma", "beta"])
    ]  # fmt: skip
    # dense order for the query vector e0: c2 > c0 > c3 > c1 ; bm25 for "alpha": c1(?) / c0 only
    emb = np.array([[0.8, 0.6, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0.5, 0, 0.8, 0]], dtype=np.float32)
    idx = HybridIndex(rows, emb, llm, config, Tracer.null())
    idx._query_vec = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)
    dense = [h.chunk_id for h in idx.search("alpha", method="dense")]
    assert dense == ["chunk:s:c2", "chunk:s:c0", "chunk:s:c3", "chunk:s:c1"]
    bm = [h.chunk_id for h in idx.search("alpha", method="bm25")]
    assert set(bm) == {"chunk:s:c0", "chunk:s:c1"}
    hyb = idx.search("alpha")
    # c0 is rank 2 dense + rank 1/2 bm25; c2 is rank 1 dense only
    r = 60
    expected_c0 = 1 / (r + 2) + 1 / (r + bm.index("chunk:s:c0") + 1)
    assert hyb[0].chunk_id == "chunk:s:c0" and hyb[0].score == pytest.approx(expected_c0)
    # c1: bm25 hit + last in dense; still outranks c2 (dense rank 1 only)
    expected_c1 = 1 / (r + bm.index("chunk:s:c1") + 1) + 1 / (r + 4)
    assert hyb[1].chunk_id == "chunk:s:c1" and hyb[1].score == pytest.approx(expected_c1)
    assert hyb[2].chunk_id == "chunk:s:c2" and hyb[2].score == pytest.approx(1 / (r + 1))


def test_weights_change_order(index):
    config, llm = make_llm()
    config.retrieval["w_dense"] = 0.0
    idx = HybridIndex(index.rows, index.embeddings, llm, config, Tracer.null())
    assert [h.chunk_id for h in idx.search("pasta salad")] == ["chunk:notes_txt:c1"]


def test_ties_break_by_chunk_order():
    config, llm = make_llm()
    rows = [
        {"chunk_id": f"chunk:s:c{i}", "source_id": "s", "relpath": "s.md", "format": "markdown", "page": None,
         "section": None, "kind": "text", "text": "same"}
        for i in range(3)
    ]  # fmt: skip
    idx = HybridIndex(rows, np.ones((3, 2), dtype=np.float32), llm, config, Tracer.null())
    idx._query_vec = lambda q: np.array([1, 0], dtype=np.float32)
    assert [h.chunk_id for h in idx.search("same")] == ["chunk:s:c0", "chunk:s:c1", "chunk:s:c2"]


def test_persistence_round_trip(store, index):
    d = store.index_dir / "retrieval"
    assert {p.name for p in d.iterdir()} == {"chunks.jsonl", "embeddings.npy", "meta.json"}
    config, llm = make_llm()
    loaded = HybridIndex.load(store.index_dir, llm, config, Tracer.null())
    for q in ("H100 cluster price", "billing migration", "lunch"):
        a, b = index.search(q), loaded.search(q)
        assert [(h.chunk_id, h.score) for h in a] == [(h.chunk_id, h.score) for h in b]


def test_meta_mismatch(store, index):
    config = load_config(FIXTURE_CONFIG, overrides=["endpoints.local_embed.model=other-embed"])
    _, llm = make_llm(config)
    with pytest.raises(IndexMismatchError, match="omni-embed.*other-embed"):
        HybridIndex.load(store.index_dir, llm, config, Tracer.null())


def test_embedding_traced_and_query_instruction(store):
    config = load_config(FIXTURE_CONFIG)
    config.retrieval["query_instruction"] = "Q: "
    t = FakeTransport([])
    tracer = Tracer(None, "r1")
    llm = LLMClient(config, tracer, transport=t)
    idx = HybridIndex.build(store, llm, config, tracer)
    n_build = len(t.embed_calls)
    assert n_build >= 1 and all("|" in x for x in t.embed_calls[0]["input"])
    idx.search("pasta", method="dense")
    assert t.embed_calls[-1]["input"] == ["Q: pasta"]
    idx.search("pasta", method="dense")  # in-process LRU: no second embed call
    assert len(t.embed_calls) == n_build + 1
    assert any(r.get("component") == "index" for r in tracer.records())


def test_concurrent_search_small_cache(index, monkeypatch):
    import threading

    from omnirag.retrieve import index as mod

    monkeypatch.setattr(mod, "_QUERY_CACHE", 2)
    errors = []

    def work(i):
        try:
            for j in range(30):
                assert index.search(f"cluster term{(i + j) % 5}", method="dense")
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [] and len(index._qcache) <= 2


def test_load_dim_mismatch(store, index):
    import json

    config, llm = make_llm()
    meta_path = store.index_dir / "retrieval" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["dim"] = 7
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(IndexMismatchError, match="dimension.*rebuild"):
        HybridIndex.load(store.index_dir, llm, config, Tracer.null())


def test_query_dim_mismatch(index):
    index.embeddings = index.embeddings[:, :10]
    with pytest.raises(IndexMismatchError, match="dimension.*rebuild"):
        index.search("cluster", method="dense")


def test_single_method_ignores_weights_and_reports_raw(index):
    config, llm = make_llm()
    config.retrieval["w_bm25"] = 0.0
    config.retrieval["w_dense"] = 0.0
    idx = HybridIndex(index.rows, index.embeddings, llm, config, Tracer.null())
    b = idx.search("pasta", method="bm25")
    assert [h.chunk_id for h in b] == ["chunk:notes_txt:c1"] and b[0].score > 0 and b[0].raw_score > 0
    assert b[0].raw_score != b[0].score
    d = idx.search("pasta", method="dense")
    assert d and d[0].score > 0 and -1.0 <= d[0].raw_score <= 1.0 + 1e-6
    assert d[0].raw_score >= d[-1].raw_score
    assert index.search("pasta")[0].raw_score is None


def test_load_missing_files(store):
    config, llm = make_llm()
    (store.index_dir / "retrieval").mkdir(exist_ok=True)
    with pytest.raises(IndexMismatchError, match="meta.json.*build"):
        HybridIndex.load(store.index_dir, llm, config, Tracer.null())


def _long_store(tmp_path, n_chars):
    s = Store.create(tmp_path / "idx")
    f = tmp_path / "a.md"
    f.write_text("x")
    sid = s.add_source("a.md", f, "markdown", "p")
    s.add_chunks(sid, [ChunkSpec("short chunk about pasta", 1, "A"), ChunkSpec("y" * n_chars, 2, "B")])
    return s


def test_embed_input_capped_counted_and_reused(tmp_path):
    from omnirag.retrieve.index import embed_input

    config = load_config(FIXTURE_CONFIG)
    assert config.retrieval["embed_max_chars"] == 7500
    config.retrieval["embed_max_chars"] = 500
    s = _long_store(tmp_path, 8341)
    t = FakeTransport([])
    tracer = Tracer(None, "r1")
    llm = LLMClient(config, tracer, transport=t)
    idx = HybridIndex.build(s, llm, config, tracer)
    sent = [x for call in t.embed_calls for x in call["input"]]
    assert len(sent) == 2 and max(len(x) for x in sent) == 500
    assert idx.n_truncated == 1
    assert len(idx.rows[1]["text"]) == 8341  # stored in full
    assert any(r.get("name") == "embed_cap" for r in tracer.records())
    assert embed_input(idx.rows[1], 500) == sent[1]
    n = len(t.embed_calls)  # incremental path: same cap, vectors reused, nothing re-embedded
    again = HybridIndex.build(s, llm, config, tracer)
    assert len(t.embed_calls) == n and again.n_truncated == 1
    config.retrieval["embed_max_chars"] = 300  # another cap: vectors are not reused, all embedded again at 300
    HybridIndex.build(s, llm, config, tracer)
    assert max(len(x) for x in t.embed_calls[-1]["input"]) == 300 and len(t.embed_calls[-1]["input"]) == 2


def test_embed_cap_not_triggered_under_limit(tmp_path):
    config, llm = make_llm()
    idx = HybridIndex.build(_long_store(tmp_path, 100), llm, config, Tracer.null())
    assert idx.n_truncated == 0
