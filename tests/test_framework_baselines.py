"""Framework baselines (LlamaIndex vector / SQL, LightRAG) offline: the fake LLM transport answers every chat and
embedding call, so no network is used. Tests of a framework skip when its optional extra is not installed."""

import json
import sqlite3
from pathlib import Path

import pytest

from eval import run as eval_run
from eval.run import is_deterministic_error
from eval.sets import Question
from eval.systems import SYSTEM_NAMES
from omnirag.config import ConfigError, load_config
from omnirag.llm import FakeTransport, fake_error, fake_text
from tests.conftest import FIXTURE_CONFIG

TOO_LONG = (
    "This model's maximum context length is 65536 tokens. However, your prompt contains at least 70000 input tokens"
)


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


@pytest.fixture
def config():
    return load_config(FIXTURE_CONFIG)


def make_corpus(root: Path, name: str, files: dict[str, str | bytes]) -> Path:
    d = root / "data" / "corpora" / name / "files"
    d.mkdir(parents=True)
    for rel, content in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content)
    return d


CSV = "gpu,cost\nH100,10.5\nA100,7.0\n"
TXT = "Pricing notes.\n\nThe H100 cluster costs 10.5 dollars per hour. The A100 cluster is cheaper.\n"


def q(corpus: str, text: str = "How much does the H100 cluster cost per hour?", n: int = 1) -> Question:
    return Question(f"q{n}", "s1", corpus, text)


def user_text(payload: dict) -> str:
    return "\n".join(m["content"] for m in payload["messages"] if isinstance(m.get("content"), str))


# --- registry and runner wiring --------------------------------------------------------------------------------------
def test_registry_and_roles(config):
    for name in ("llamaindex_vector", "llamaindex_sql", "lightrag"):
        assert name in SYSTEM_NAMES
        assert eval_run.system_roles(name, config) == ["answer", "embed"]
        assert {n for n, _ in eval_run.system_endpoints(name, config)} == {"local_answer", "local_embed"}


def test_preflight_names_a_missing_framework(config, monkeypatch):
    real = eval_run.installed
    monkeypatch.setattr(eval_run, "installed", lambda n: n not in ("llama_index.core", "lightrag") and real(n))
    with pytest.raises(ConfigError, match="uv sync --extra llamaindex") as exc:
        eval_run.preflight(["llamaindex_sql", "lightrag"], config)
    assert "--extra lightrag" in str(exc.value)
    eval_run.preflight(["bm25rag"], config)  # untouched systems need no extra
    assert real("json") and not real("no_such_pkg.sub")


def test_settings_have_defaults_and_overrides(config):
    assert config.baselines.llamaindex.top_k == 5 and config.baselines.lightrag.mode == "hybrid"
    cfg = load_config(FIXTURE_CONFIG, ["baselines.llamaindex.top_k=3", "baselines.lightrag.mode=local"])
    assert cfg.baselines.llamaindex.top_k == 3 and cfg.baselines.lightrag.mode == "local"
    with pytest.raises(ConfigError):
        load_config(FIXTURE_CONFIG, ["baselines.lightrag.bogus=1"])
    prod = load_config()  # configs/default.yaml carries both sections
    assert prod.baselines.llamaindex.chunk_size == 512 and prod.baselines.lightrag.ingest_thinking is False


# --- LlamaIndex ------------------------------------------------------------------------------------------------------
def test_load_tables_reads_every_tabular_format(tmp_path):
    pytest.importorskip("pandas")
    import pandas as pd

    from eval.systems.llamaindex_rag import load_tables

    d = make_corpus(tmp_path, "t", {"runs.csv": CSV, "sub/runs.csv": CSV, "people.jsonl": '{"name": "A", "age": 3}\n',
                                    "recs.json": json.dumps([{"k": 1, "tags": ["x"]}]), "conf.json": '{"a": 1}',
                                    "notes.txt": TXT, "bad.csv": b"\xff\xfe\x00\x01"})  # fmt: skip
    with pd.ExcelWriter(d / "book.xlsx") as w:
        pd.DataFrame({"a": [1, 2]}).to_excel(w, sheet_name="Q1", index=False)
        pd.DataFrame({"b": [3]}).to_excel(w, sheet_name="Q2", index=False)
    con = sqlite3.connect(d / "shop.db")
    con.execute("CREATE TABLE orders (id INTEGER, amount REAL)")
    con.execute("INSERT INTO orders VALUES (1, 9.5)")
    con.commit()
    con.close()
    tables, loaded, notes = load_tables(d, tmp_path / "out.sqlite")
    names = {t["table"]: t for t in tables}
    assert {"runs", "runs_2", "people", "recs", "book_q1", "book_q2", "shop_orders"} <= set(names)
    assert names["shop_orders"]["rows"] == 1 and names["book_q1"]["sheet"] == "Q1"
    assert "notes.txt" not in loaded and "conf.json" not in loaded
    assert {n["file"] for n in notes} >= {"conf.json"}
    con = sqlite3.connect(tmp_path / "out.sqlite")
    assert con.execute("SELECT cost FROM runs WHERE gpu = 'H100'").fetchone() == (10.5,)
    assert con.execute("SELECT tags FROM recs").fetchone() == ('["x"]',)


def test_llamaindex_vector_ingest_answer_and_reuse(tmp_path, config):
    pytest.importorskip("llama_index.core")
    from eval.systems.llamaindex_rag import LlamaIndexSystem

    d = make_corpus(tmp_path, "cv", {"runs.csv": CSV, "notes.txt": TXT})
    transport = FakeTransport(lambda ep, payload: fake_text("The H100 cluster costs 10.5 dollars per hour."))
    sysm = LlamaIndexSystem(config, tmp_path / "run" / "1", tmp_path / "index", mode="vector", transport=transport)
    assert sysm.name == "llamaindex_vector" and sysm.roles == ("answer", "embed")
    sysm.prepare(d)
    n_embed = len(transport.embed_calls)
    assert n_embed >= 1 and not transport.calls  # ingest embeds, makes no chat call
    out = sysm.answer(q("cv"))
    assert out.error is None and out.answer == "The H100 cluster costs 10.5 dollars per hour."
    assert len(transport.calls) == 1
    payload = transport.calls[0]
    assert payload["model"] == "omni-answer" and payload["temperature"] == 0
    assert payload["messages"][0]["role"] == "system"
    system = payload["messages"][0]["content"]
    assert "expert Q&A system" in system and "Cannot determine:" in system  # LlamaIndex's prompt + our answer rules
    assert "H100" in payload["messages"][1]["content"] and "How much does the H100" in payload["messages"][1]["content"]
    assert out.usage["prompt_tokens"] == 10 and out.usage["completion_tokens"] == 5 and out.usage["gpu_s"] >= 0
    assert {r["relpath"] for r in out.details["retrieved"]} <= {"runs.csv", "notes.txt"}
    assert out.details["retrieved"] and all(v["file"] for v in out.details["evidence"].values())
    assert out.details["llm_calls"] == 1 and out.details["raw_text_files"] == ["notes.txt"]
    info = sysm.manifest_info()["llamaindex_vector"]["corpora"]["cv"]
    assert info["reused"] is False and info["chunks"] >= 2 and info["ingest"]["embed_tokens"] > 0
    spans = [json.loads(x) for x in (tmp_path / "run" / "1" / "trace.jsonl").read_text().splitlines()]
    assert any(s.get("question_id") == "q1" or s.get("qid") == "q1" for s in spans) or spans
    # a second system (another repetition or label) reuses the index: only the query is embedded
    again = LlamaIndexSystem(config, tmp_path / "run" / "2", tmp_path / "index", mode="vector", transport=transport)
    again.prepare(d)
    assert len(transport.embed_calls) == n_embed + 1  # the first question's query embedding only
    assert again.manifest_info()["llamaindex_vector"]["corpora"]["cv"]["reused"] is True
    assert again.answer(q("cv")).error is None


def test_llamaindex_vector_context_overflow_is_deterministic(tmp_path, config):
    pytest.importorskip("llama_index.core")
    from eval.systems.llamaindex_rag import LlamaIndexSystem

    d = make_corpus(tmp_path, "co", {"notes.txt": TXT})
    sysm = LlamaIndexSystem(config, tmp_path / "run", tmp_path / "index", mode="vector",
                            transport=FakeTransport(lambda ep, p: fake_error(400, TOO_LONG)))  # fmt: skip
    sysm.prepare(d)
    out = sysm.answer(q("co"))
    assert out.error.startswith("context_overflow") and is_deterministic_error(out.error) and out.answer == ""
    assert out.details["llm_calls"] == 0


def test_llamaindex_model_error_is_transient_and_failure_inside_is_a_failed_answer(tmp_path, config):
    pytest.importorskip("llama_index.core")
    from eval.systems.llamaindex_rag import LlamaIndexSystem

    d = make_corpus(tmp_path, "ce", {"runs.csv": CSV, "notes.txt": TXT})
    bad = LlamaIndexSystem(config, tmp_path / "r1", tmp_path / "index", mode="vector",
                           transport=FakeTransport(lambda ep, p: fake_error(401, "unauthorized")))  # fmt: skip
    bad.prepare(d)
    out = bad.answer(q("ce"))
    assert out.error.startswith("LLMError") and not is_deterministic_error(out.error)
    # the router's selector cannot parse a reply: LlamaIndex fails, which is the system's own (wrong) answer
    garbage = LlamaIndexSystem(config, tmp_path / "r2", tmp_path / "index", mode="sql",
                               transport=FakeTransport(lambda ep, p: fake_text("no idea, sorry")))  # fmt: skip
    garbage.prepare(d)
    out = garbage.answer(q("ce"))
    assert out.error is None and out.answer == "" and out.details["system_failure"]
    assert out.details["llm_calls"] == 1


def sql_script(sql: str, answer: str, choice: int = 1):
    def script(ep, payload):
        text = user_text(payload)
        if "Some choices are given below" in text:
            return fake_text(json.dumps([{"choice": choice, "reason": "the question asks about table records"}]))
        if "SQLQuery:" in text and "SQL Response:" not in text:
            return fake_text(f"SQLQuery: {sql}")
        return fake_text(answer)

    return script


def test_llamaindex_sql_routes_to_text_to_sql_over_the_tables(tmp_path, config):
    pytest.importorskip("llama_index.core")
    from eval.systems.llamaindex_rag import LlamaIndexSystem

    d = make_corpus(tmp_path, "cs", {"runs.csv": CSV, "notes.txt": TXT})
    transport = FakeTransport(sql_script("SELECT cost FROM runs WHERE gpu = 'H100'", "It costs 10.5 per hour."))
    sysm = LlamaIndexSystem(config, tmp_path / "run", tmp_path / "index", mode="sql", transport=transport)
    sysm.prepare(d)
    meta = sysm._corpora["cs"]["meta"]
    assert [t["table"] for t in meta["tables"]] == ["runs"] and meta["text_files"] == ["notes.txt"]
    out = sysm.answer(q("cs"))
    assert out.error is None and out.answer == "It costs 10.5 per hour."
    assert out.details["engine"] == "router(sql_tables, text_documents)" and out.details["llm_calls"] == 3
    assert out.details["sql_query"] == "SELECT cost FROM runs WHERE gpu = 'H100'"
    assert out.details["route"][0]["index"] == 0
    assert [r["relpath"] for r in out.details["retrieved"]] == ["runs.csv"]
    selector, to_sql, synth = transport.calls
    assert "sql_tables" in user_text(selector) or "tables" in user_text(selector)
    assert "Table 'runs' has columns" in user_text(to_sql)
    assert "10.5" in user_text(synth) and "Cannot determine:" in synth["messages"][0]["content"]
    assert out.usage["prompt_tokens"] == 30 and out.evidence_ids == ["runs.csv"]


def test_llamaindex_sql_routes_text_questions_to_the_vector_index(tmp_path, config):
    pytest.importorskip("llama_index.core")
    from eval.systems.llamaindex_rag import LlamaIndexSystem

    d = make_corpus(tmp_path, "ct", {"runs.csv": CSV, "notes.txt": TXT})
    transport = FakeTransport(sql_script("SELECT 1", "The A100 is cheaper.", choice=2))
    sysm = LlamaIndexSystem(config, tmp_path / "run", tmp_path / "index", mode="sql", transport=transport)
    sysm.prepare(d)
    out = sysm.answer(q("ct", "Which cluster is cheaper?"))
    assert out.error is None and out.details["llm_calls"] == 2 and "sql_query" not in out.details
    assert {r["relpath"] for r in out.details["retrieved"]} == {"notes.txt"}


def test_llamaindex_sql_only_tables_and_bad_sql_reaches_the_synthesis(tmp_path, config):
    pytest.importorskip("llama_index.core")
    from eval.systems.llamaindex_rag import LlamaIndexSystem

    d = make_corpus(tmp_path, "cq", {"runs.csv": CSV})
    transport = FakeTransport(sql_script("DELETE FROM runs", "Cannot determine: not in the data. The query failed."))
    sysm = LlamaIndexSystem(config, tmp_path / "run", tmp_path / "index", mode="sql", transport=transport)
    sysm.prepare(d)
    out = sysm.answer(q("cq"))
    assert out.details["engine"] == "sql_tables" and out.details["llm_calls"] == 2  # no selector
    assert "Error" in user_text(transport.calls[1])  # the read-only database refused the write
    assert out.abstained and out.abstain_reason == "not_in_data"
    db = Path(sysm._corpora["cq"]["dir"]) / "tables.sqlite"
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM runs").fetchone() == (2,)


def test_runner_runs_a_framework_system_end_to_end(tmp_path, config):
    pytest.importorskip("llama_index.core")
    from eval.systems.llamaindex_rag import LlamaIndexSystem

    make_corpus(tmp_path, "c1", {"runs.csv": CSV, "notes.txt": TXT})
    qd = tmp_path / "eval" / "data" / "questions"
    qd.mkdir(parents=True)
    (qd / "s1.jsonl").write_text(json.dumps({"id": "s1-1", "set": "s1", "corpus": "c1", "question": "Cost of H100?"})
                                 + "\n")  # fmt: skip
    transport = FakeTransport(lambda ep, p: fake_text("10.5 dollars per hour."))

    def factory(name, cfg, run_dir, index_root):
        return LlamaIndexSystem(cfg, run_dir, index_root, mode="vector", transport=transport)

    m = eval_run.run_eval(label="L", sets="s1", systems=["llamaindex_vector"], config=config, root=tmp_path,
                          runs_dir=tmp_path / "runs", index_root=tmp_path / "index", factory=factory,
                          log=lambda s: None)  # fmt: skip
    rec = json.loads((tmp_path / "runs" / "L" / "llamaindex_vector" / "1" / "s1-1.json").read_text())
    assert rec["answer"] == "10.5 dollars per hour." and rec["error"] is None
    assert m["systems_info"] and m["status"] == "complete"


# --- LightRAG --------------------------------------------------------------------------------------------------------
class ByteTokenizer:
    """Offline tokenizer for tests (LightRAG's default downloads tiktoken's BPE file)."""

    def encode(self, content):
        return list(content.encode("utf-8"))

    def decode(self, tokens):
        return bytes(tokens).decode("utf-8", errors="ignore")


def lightrag_tokenizer():
    from lightrag.utils import Tokenizer

    return Tokenizer("bytes", ByteTokenizer())


def lightrag_script(answer="The H100 cluster costs 10.5 dollars per hour [1].\n\n### References\n- [1] runs.csv",
                    fail_extract=None, fail_answer=None):  # fmt: skip
    def script(ep, payload):
        system = next((m["content"] for m in payload["messages"] if m["role"] == "system"), "")
        text = user_text(payload)
        if "Knowledge Graph Specialist" in system:
            if fail_extract is not None:
                return fail_extract
            if "Based on the last extraction task" in payload["messages"][-1]["content"]:
                return fake_text("<|COMPLETE|>")
            return fake_text("entity<|#|>H100<|#|>equipment<|#|>The H100 cluster costs 10.5 dollars per hour.\n"
                             "entity<|#|>A100<|#|>equipment<|#|>The A100 cluster is cheaper.\n"
                             "relation<|#|>H100<|#|>A100<|#|>pricing<|#|>The A100 is cheaper than the H100.\n"
                             "<|COMPLETE|>")  # fmt: skip
        if "high_level_keywords" in text:
            return fake_text(json.dumps({"high_level_keywords": ["cluster cost"], "low_level_keywords": ["H100"]}))
        if fail_answer is not None:
            return fail_answer
        return fake_text(answer)

    return script


def test_lightrag_ingest_answer_attribution_and_reuse(tmp_path):
    pytest.importorskip("lightrag")
    from eval.systems.lightrag_rag import LightRAGSystem

    config = load_config(FIXTURE_CONFIG, ["agent.thinking=true"])
    d = make_corpus(tmp_path, "lr", {"runs.csv": CSV, "notes.txt": TXT, "copy/notes.txt": TXT})
    transport = FakeTransport(lightrag_script())
    sysm = LightRAGSystem(config, tmp_path / "run" / "1", tmp_path / "index", transport=transport,
                          tokenizer=lightrag_tokenizer())  # fmt: skip
    assert sysm.roles == ("answer", "embed")
    sysm.prepare(d)
    ingest_calls = list(transport.calls)
    assert ingest_calls and all(c["chat_template_kwargs"] == {"enable_thinking": False} for c in ingest_calls)
    info = sysm.manifest_info()["lightrag"]
    corpus = info["corpora"]["lr"]
    assert corpus["reused"] is False and corpus["files"] == 2  # the duplicate copy is inserted once
    assert corpus["ingest"]["llm_calls"] == len(ingest_calls) and corpus["ingest"]["llm_prompt_tokens"] > 0
    assert info["rerank"] is False and info["defaults"]["top_k"]

    out = sysm.answer(q("lr"))
    assert out.error is None and out.answer.startswith("The H100 cluster costs 10.5")
    query_calls = transport.calls[len(ingest_calls) :]
    assert len(query_calls) == 2 and out.details["llm_calls"] == 2  # keywords + answer, both attributed
    assert out.usage["prompt_tokens"] == 20
    assert all(c["chat_template_kwargs"] == {"enable_thinking": True} for c in query_calls)
    assert query_calls[0].get("response_format") == {"type": "json_object"}
    answer_system = query_calls[1]["messages"][0]["content"]
    assert "Cannot determine:" in answer_system and "H100" in answer_system  # our rules + the retrieved context
    assert {r["relpath"] for r in out.details["retrieved"]} <= {"runs.csv", "copy/notes.txt"}  # relpaths, not flat
    assert out.details["retrieved"] and out.details["status"] == "success"
    assert sysm.manifest_info()["lightrag"]["unattributed_query_calls"]["llm_calls"] == 0

    again = LightRAGSystem(config, tmp_path / "run" / "2", tmp_path / "index", transport=transport,
                           tokenizer=lightrag_tokenizer())  # fmt: skip
    n = len(transport.calls)
    again.prepare(d)
    assert len(transport.calls) == n and again.manifest_info()["lightrag"]["corpora"]["lr"]["reused"] is True
    assert again.answer(q("lr", n=2)).error is None


def test_lightrag_context_overflow_and_failed_ingest_retried(tmp_path, config):
    pytest.importorskip("lightrag")
    from eval.systems.lightrag_rag import LightRAGSystem

    d = make_corpus(tmp_path, "lf", {"runs.csv": CSV, "notes.txt": TXT})
    broken = LightRAGSystem(
        config,
        tmp_path / "r1",
        tmp_path / "index",
        tokenizer=lightrag_tokenizer(),
        transport=FakeTransport(lightrag_script(fail_extract=fake_error(400, "bad request"))),
    )
    with pytest.raises(RuntimeError, match="did not process 2 of 2"):
        broken.prepare(d)
    transport = FakeTransport(lightrag_script(fail_answer=fake_error(400, TOO_LONG)))
    sysm = LightRAGSystem(config, tmp_path / "r2", tmp_path / "index", transport=transport,
                          tokenizer=lightrag_tokenizer())  # fmt: skip
    sysm.prepare(d)  # the failed documents are inserted again
    assert sysm.manifest_info()["lightrag"]["corpora"]["lf"]["ingest"]["llm_calls"] > 0
    out = sysm.answer(q("lf"))
    assert out.error.startswith("context_overflow") and is_deterministic_error(out.error)
    assert out.details["llm_calls"] == 1  # the keyword call succeeded and is counted


def test_lightrag_no_context_reply_is_an_abstention(tmp_path, config):
    pytest.importorskip("lightrag")
    from eval.systems.lightrag_rag import LightRAGSystem

    d = make_corpus(tmp_path, "ln", {"notes.txt": TXT})
    sysm = LightRAGSystem(config, tmp_path / "r", tmp_path / "index", tokenizer=lightrag_tokenizer(),
                          transport=FakeTransport(lightrag_script()))  # fmt: skip
    sysm.prepare(d)
    result = {
        "status": "failure",
        "message": "Query returned no results",
        "data": {},
        "metadata": {"failure_reason": "no_results", "mode": "hybrid"},
        "llm_response": {"content": "Sorry, I'm not able to provide an answer to that question.[no-context]"},
    }

    async def no_results(*a, **k):
        return result

    sysm._corpora["ln"]["rag"] = type("R", (), {"aquery_llm": staticmethod(no_results)})()
    out = sysm.answer(q("ln"))
    assert out.error is None and out.abstained and out.abstain_reason == "not_in_data"
    assert out.details["failure"]["failure_reason"] == "no_results"
