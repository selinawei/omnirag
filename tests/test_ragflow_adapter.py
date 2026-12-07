"""RAGFlow baseline adapter against a mocked RAGFlow v1.0.0 HTTP server (offline: a local stdlib HTTP server)."""

import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from eval import run as eval_run
from eval.run import run_eval
from eval.sets import Question, corpus_dir
from eval.systems.ragflow import (
    RagflowError,
    RagflowSystem,
    claims_with_refs,
    doc_state,
    marker_indices,
    reference_chunks,
    strip_markers,
)
from omnirag.config import ConfigError, load_config
from tests.conftest import FIXTURE_CONFIG

REJECTED = (".sqlite", ".parquet", ".gpx")  # RAGFlow v1.0.0 rejects these at upload (measured on the real stack)
DEFAULT_TEMPLATE = "### Role\nYou are RAGFlow. Cite with [ID:n]."


class FakeRagflow:
    """State of the mocked server; every request is logged as (method, path, query, json body or upload name)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.log: list[tuple] = []
        self.datasets: dict[str, dict] = {}
        self.docs: dict[str, dict] = {}  # doc id -> {dataset, name, content, polls, state}
        self.chats: dict[str, dict] = {}
        self.n = 0
        self.fail_names: set[str] = {"broken.pdf"}  # parse fails
        self.stuck = False  # documents never finish
        self.answer = ("The H100 cluster costs 10.5 dollars per hour [ID:0]. The A100 costs 7.0 [ID:1] [ID:4].\n\n"
                       "- Runs are logged daily [ID: 1]")  # fmt: skip
        self.completion_reply = None  # overrides the whole completion reply

    def new_id(self) -> str:
        self.n += 1
        return f"{self.n:032x}"

    def doc_json(self, i: str, d: dict) -> dict:
        state = "UNSTART" if d["polls"] < 0 else d["state"]
        return {"id": i, "name": d["name"], "ingestion_status": state, "chunk_count": d.get("chunks", 0),
                "progress": 1.0 if state == "COMPLETED" else 0.1, "progress_msg": d.get("msg", "")}  # fmt: skip


def make_handler(fake: FakeRagflow):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def reply(self, obj, status=200):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

        def handle_any(self, method):
            url = urlparse(self.path)
            path, query = url.path, {k: v[0] for k, v in parse_qs(url.query).items()}
            if path != "/api/v1/system/healthz" and self.headers.get("Authorization") != "Bearer rf-test-key":
                return self.reply({"code": 109, "message": "Authentication error"}, 401)
            raw = self.body()
            payload = None
            if raw and "json" in (self.headers.get("Content-Type") or ""):
                payload = json.loads(raw)
            with fake.lock:
                return self.route(method, path, query, payload, raw)

        def route(self, method, path, query, payload, raw):
            f = fake
            if path == "/api/v1/system/healthz":
                return self.reply({"status": "ok", "db": "ok"})
            if path == "/api/v1/datasets" and method == "GET":
                f.log.append(("GET", path, query, None))
                return self.reply(
                    {"code": 0, "data": [d for d in f.datasets.values() if d["name"] == query.get("name")]}
                )
            if path == "/api/v1/datasets" and method == "POST":
                f.log.append(("POST", path, query, payload))
                i = f.new_id()
                f.datasets[i] = {"id": i, **payload}
                return self.reply({"code": 0, "data": f.datasets[i]})
            if path == "/api/v1/datasets" and method == "DELETE":
                f.log.append(("DELETE", path, query, payload))
                for i in payload["ids"]:
                    f.datasets.pop(i, None)
                return self.reply({"code": 0})
            m = re.fullmatch(r"/api/v1/datasets/(\w+)/documents", path)
            if m and method == "POST":
                name = re.search(rb'filename="([^"]+)"', raw).group(1).decode()
                content = raw.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
                f.log.append(("UPLOAD", path, query, name))
                if Path(name).suffix in REJECTED:
                    return self.reply(
                        {"code": 500, "message": f"{name}: This type of file has not been supported yet!"}
                    )
                i = f.new_id()
                f.docs[i] = {"dataset": m.group(1), "name": name, "content": content, "polls": -1, "state": "UNSTART"}
                return self.reply({"code": 0, "data": [{"id": i, "name": name, "run": None}]})
            if m and method == "GET":
                f.log.append(("GET", path, query, None))
                docs = [(i, d) for i, d in f.docs.items() if d["dataset"] == m.group(1)]
                for _, d in docs:
                    if d["polls"] >= 0 and not f.stuck:
                        d["polls"] += 1
                        if d["polls"] >= 2:  # RUNNING on the first poll after parsing, finished on the second
                            failed = d["name"] in f.fail_names
                            d["state"] = "FAILED" if failed else "COMPLETED"
                            d["chunks"] = 0 if failed else 2
                            d["msg"] = "Parser failed: broken file" if failed else "Task completed."
                        else:
                            d["state"] = "RUNNING"
                page, size = int(query.get("page", 1)), int(query.get("page_size", 30))
                chunk = docs[(page - 1) * size : page * size]
                return self.reply({"code": 0, "data": {"docs": [f.doc_json(i, d) for i, d in chunk],
                                                       "total": len(docs)}})  # fmt: skip
            m = re.fullmatch(r"/api/v1/datasets/(\w+)/chunks", path)
            if m and method == "POST":
                f.log.append(("PARSE", path, query, payload))
                for i in payload["document_ids"]:
                    f.docs[i]["polls"], f.docs[i]["state"] = 0, "RUNNING"
                return self.reply({"code": 0})
            if path == "/api/v1/chats" and method == "GET":
                f.log.append(("GET", path, query, None))
                found = [c for c in f.chats.values() if c["name"] == query.get("name")]
                return self.reply({"code": 0, "data": found})
            if path == "/api/v1/chats" and method == "POST":
                f.log.append(("POST", path, query, payload))
                i = f.new_id()
                f.chats[i] = {"id": i, **payload}
                return self.reply({"code": 0, "data": f.chats[i]})
            m = re.fullmatch(r"/api/v1/chats/(\w+)", path)
            if m and method == "PUT":
                f.log.append(("PUT", path, query, payload))
                f.chats[m.group(1)] = {"id": m.group(1), **payload}
                return self.reply({"code": 0, "data": f.chats[m.group(1)]})
            m = re.fullmatch(r"/api/v1/chats/(\w+)/agentic-rag", path)
            if m:
                return self.reply({"code": 0, "data": {"defaults": {"content": DEFAULT_TEMPLATE}, "override": None}})
            m = re.fullmatch(r"/api/v1/openai/(\w+)/chat/completions", path)
            if m or path == "/api/v1/chat/completions":
                native = m is None
                f.log.append(("NATIVE" if native else "CHAT", path, query, payload))
                if f.completion_reply is not None:
                    return self.reply(f.completion_reply)
                chat = f.chats[payload["chat_id"] if native else m.group(1)]
                docs = {d["name"]: i for i, d in f.docs.items() if d["dataset"] == chat["dataset_ids"][0]}
                ref = [
                    {"id": "c0aa", "content": "The H100 cluster costs 10.5 dollars per hour.", "document_id":
                     docs.get("notes.md"), "document_name": "notes.md", "similarity": 0.9},
                    {"id": "c1bb", "content": "gpu,cost\nA100,7.0", "document_id": docs.get("data__runs.csv"),
                     "document_name": "data__runs.csv", "similarity": 0.7},
                    {"id": "c2cc", "content": "unrelated", "document_id": docs.get("notes.md"),
                     "document_name": "notes.md", "similarity": 0.3},
                ]  # fmt: skip
                if native:  # the turn's recorded model usage (all agent steps), the answer with its think block
                    return self.reply({"code": 0, "message": "success", "data": {
                        "answer": "<think>searching</think>\n\n" + f.answer,
                        "reference": {"chunks": ref, "doc_aggs": []},
                        "usage": {"prompt_tokens": 27661, "completion_tokens": 335, "total_tokens": 27996},
                        "elapsed_ms": 4034, "session_id": "", "final": True}})  # fmt: skip
                return self.reply({"id": "chatcmpl-x", "object": "chat.completion", "model": "model",
                                   "usage": {"prompt_tokens": 12, "completion_tokens": 30, "total_tokens": 42},
                                   "choices": [{"index": 0, "finish_reason": "stop", "message": {
                                       "role": "assistant", "content": f.answer, "reference": ref}}]})  # fmt: skip
            return self.reply({"code": 404, "message": f"no route {method} {path}"}, 404)

        def do_GET(self):
            self.handle_any("GET")

        def do_POST(self):
            self.handle_any("POST")

        def do_PUT(self):
            self.handle_any("PUT")

        def do_DELETE(self):
            self.handle_any("DELETE")

    return Handler


@pytest.fixture
def fake():
    state = FakeRagflow()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield state
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("RAGFLOW_API_KEY", "rf-test-key")
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


def cfg(fake, *overrides):
    return load_config(FIXTURE_CONFIG, [f"baselines.ragflow.base_url={fake.url}",
                                        "baselines.ragflow.poll_interval_s=0.01",
                                        "baselines.ragflow.parse_timeout_s=10", *overrides])  # fmt: skip


@pytest.fixture
def root(tmp_path):
    files = tmp_path / "data" / "corpora" / "c1" / "files"
    (files / "data").mkdir(parents=True)
    (files / "notes.md").write_text("# Pricing\n\nThe H100 cluster costs 10.5 dollars per hour.\n")
    (files / "data" / "runs.csv").write_text("gpu,cost\nH100,10.5\nA100,7.0\n")
    (files / "broken.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
    con = sqlite3.connect(files / "jobs.sqlite")
    con.execute("CREATE TABLE jobs (id INTEGER, gpu TEXT, hours REAL)")
    con.execute("INSERT INTO jobs VALUES (1, 'H100', 3.5)")
    con.commit()
    con.close()
    return tmp_path


def entries(fake, kind):
    return [e for e in fake.log if e[0] == kind]


def question(text="How much do the clusters cost?"):
    return Question("q1", "s1", "c1", text)


# --- prepare: dataset, upload, parse polling, unsupported formats, chat assistant -----------------------------------
def test_prepare_creates_dataset_uploads_polls_and_records_unsupported(fake, root, tmp_path):
    sysm = RagflowSystem(cfg(fake), tmp_path / "run", tmp_path / "index")
    sysm.prepare(corpus_dir("c1", root))
    ((_, _, _, ds_body),) = [e for e in entries(fake, "POST") if e[1] == "/api/v1/datasets"]
    assert ds_body["parse_type"] == 1 and ds_body["parser_id"] == "general"
    assert ds_body["embedding_model"] == "Qwen/Qwen3-Embedding-0.6B@omni-embed@OpenAI-API-Compatible"
    assert re.fullmatch(r"omnirag_c1_record_[0-9a-f]{10}", ds_body["name"])
    assert [e[3] for e in entries(fake, "UPLOAD")] == ["broken.pdf", "data__runs.csv", "jobs.sqlite", "notes.md"]
    (parse,) = entries(fake, "PARSE")
    assert len(parse[3]["document_ids"]) == 3  # the rejected file is never parsed
    doc_polls = [e for e in entries(fake, "GET") if e[1].endswith("/documents")]
    assert len(doc_polls) >= 2  # polled until every document left RUNNING
    report = sysm._corpora["c1"]
    assert report["unsupported"] == [
        {"file": "jobs.sqlite", "stage": "upload",
         "reason": "500: jobs.sqlite: This type of file has not been supported yet!"},
        {"file": "broken.pdf", "stage": "parse", "reason": "Parser failed: broken file"},
    ]  # fmt: skip
    assert report["converted"] == []
    assert report["formats"] == {
        "pdf": {"files": 1, "rejected": 0, "failed": 1, "parsed": 0, "empty": 0},
        "csv": {"files": 1, "rejected": 0, "failed": 0, "parsed": 1, "empty": 0},
        "sqlite": {"files": 1, "rejected": 1, "failed": 0, "parsed": 0, "empty": 0},
        "md": {"files": 1, "rejected": 0, "failed": 0, "parsed": 1, "empty": 0},
    }
    assert report["counts"] == {"files": 4, "unsupported": 2, "converted": 0, "documents": 3, "chunks": 4}
    assert (tmp_path / "index" / "ragflow" / f"{ds_body['name']}.json").is_file()


def test_chat_assistant_settings_are_fair_and_agentic(fake, root, tmp_path):
    sysm = RagflowSystem(cfg(fake), tmp_path / "run", tmp_path / "index", mode="agentic")
    sysm.prepare(corpus_dir("c1", root))
    (created,) = [e[3] for e in entries(fake, "POST") if e[1] == "/api/v1/chats"]
    assert created["llm_id"] == "omni-answer@omni-chat@OpenAI-API-Compatible"
    assert created["llm_setting"] == {"temperature": 0.0, "top_p": 1.0, "presence_penalty": 0.0,
                                      "frequency_penalty": 0.0, "max_tokens": 16384}  # agent.max_tokens parity  # fmt: skip
    pc = created["prompt_config"]
    assert (
        "{knowledge}" in pc["system"] and "Cannot determine:" in pc["system"] and "{answer_format}" not in pc["system"]
    )
    assert pc["quote"] is True and pc["reasoning"] == 5 and pc["empty_response"].startswith("Cannot determine:")
    assert (created["top_n"], created["similarity_threshold"], created["keywords_similarity_weight"]) == (6, 0.2, 0.7)
    (put,) = entries(fake, "PUT")  # the agentic template: RAGFlow's own defaults plus our answer-format rules
    content = put[3]["prompt_config"]["agentic_rag"]["content"]
    assert content.startswith(DEFAULT_TEMPLATE) and "Cannot determine:" in content and "[ID:n]" in content
    assert sysm._corpora["c1"]["agentic_template_sha"] and sysm.manifest_info()["ragflow"]["thinking_parity"] is True


def test_naive_mode_sends_no_reasoning_level_and_keeps_default_template(fake, root, tmp_path):
    config = cfg(fake, "baselines.ragflow.endpoint=openai")
    sysm = RagflowSystem(config, tmp_path / "run", tmp_path / "index")
    sysm.prepare(corpus_dir("c1", root))
    assert entries(fake, "PUT") == []
    (created,) = [e[3] for e in entries(fake, "POST") if e[1] == "/api/v1/chats"]
    assert created["prompt_config"]["reasoning"] == 0 and "agentic_rag" not in created["prompt_config"]
    sysm.answer(question())
    (chat,) = entries(fake, "CHAT")
    assert "reasoning" not in chat[3] and chat[3]["extra_body"] == {"reference": True}


def test_convert_mode_uploads_our_text_conversion(fake, root, tmp_path):
    sysm = RagflowSystem(cfg(fake, "baselines.ragflow.unsupported=convert"), tmp_path / "run", tmp_path / "index")
    sysm.prepare(corpus_dir("c1", root))
    uploads = [e[3] for e in entries(fake, "UPLOAD")]
    assert (
        uploads[-1] == "jobs.sqlite.txt" and "broken.pdf.txt" not in uploads
    )  # the fake pdf has no text for us either
    conv = next(d for d in fake.docs.values() if d["name"] == "jobs.sqlite.txt")
    assert b"H100" in conv["content"] and b"jobs" in conv["content"]
    report = sysm._corpora["c1"]
    assert re.fullmatch(r"omnirag_c1_convert_[0-9a-f]{10}", report["dataset"])
    by_file = {c["file"]: c for c in report["converted"]}
    assert by_file["jobs.sqlite"]["ok"] is True and by_file["jobs.sqlite"]["chunks"] == 2
    assert by_file["broken.pdf"]["ok"] is False
    assert [u["file"] for u in report["unsupported"]] == ["jobs.sqlite", "broken.pdf"]  # still listed as unsupported
    assert report["counts"]["converted"] == 1 and len(entries(fake, "PARSE")) == 2


def test_dataset_reused_across_runs_and_resumed_after_an_interrupted_ingest(fake, root, tmp_path):
    first = RagflowSystem(cfg(fake), tmp_path / "run1", tmp_path / "index")
    first.prepare(corpus_dir("c1", root))
    n_uploads = len(entries(fake, "UPLOAD"))
    second = RagflowSystem(cfg(fake), tmp_path / "run2", tmp_path / "index")
    second.prepare(corpus_dir("c1", root))
    assert len(entries(fake, "UPLOAD")) == n_uploads and second._corpora["c1"]["reused"] is True
    assert second._corpora["c1"]["chat_id"] == first._corpora["c1"]["chat_id"]  # the same assistant, reconfigured
    for p in (tmp_path / "index" / "ragflow").glob("*.json"):
        p.unlink()  # as if the first ingestion had been interrupted before its report
    third = RagflowSystem(cfg(fake), tmp_path / "run3", tmp_path / "index")
    third.prepare(corpus_dir("c1", root))
    assert entries(fake, "DELETE") == []  # never deleted: the dataset is reconciled and resumed
    assert [e[3] for e in entries(fake, "UPLOAD")][n_uploads:] == ["jobs.sqlite"]  # only the rejected file is retried
    assert len(entries(fake, "PARSE")) == 1  # documents already parsed are not parsed again
    r3 = third._corpora["c1"]
    assert r3["dataset_id"] == first._corpora["c1"]["dataset_id"] and r3["counts"] == first._corpora["c1"]["counts"]
    assert r3["unsupported"] == first._corpora["c1"]["unsupported"]


def test_parse_timeout_keeps_the_dataset_and_the_rerun_resumes_waiting(fake, root, tmp_path):
    fake.stuck = True
    config = cfg(fake, "baselines.ragflow.parse_timeout_s=0.2")
    sysm = RagflowSystem(config, tmp_path / "run", tmp_path / "index")
    with pytest.raises(RagflowError, match="parsing not finished.*dataset is kept"):
        sysm.prepare(corpus_dir("c1", root))
    assert not list((tmp_path / "index" / "ragflow").glob("*.ingesting"))  # the lock is released
    n_uploads = len(entries(fake, "UPLOAD"))
    fake.stuck = False
    again = RagflowSystem(config, tmp_path / "run2", tmp_path / "index")
    again.prepare(corpus_dir("c1", root))
    assert entries(fake, "DELETE") == [] and len(fake.datasets) == 1
    assert len(entries(fake, "PARSE")) == 1  # the running documents were only waited for, not parsed again
    assert [e[3] for e in entries(fake, "UPLOAD")][n_uploads:] == []  # the upload rejection survived in the report
    assert again._corpora["c1"]["counts"]["chunks"] == 4 and again._corpora["c1"]["complete"]


def test_a_live_ingest_lock_is_waited_for_then_fails_clearly_and_a_stale_one_is_cleared(fake, root, tmp_path):
    config = cfg(fake, "baselines.ragflow.parse_timeout_s=0.3")
    sysm = RagflowSystem(config, tmp_path / "run", tmp_path / "index")
    name = sysm.dataset_name("c1", [(p.relative_to(corpus_dir("c1", root)).as_posix(), p)
                                    for p in sorted(corpus_dir("c1", root).rglob("*")) if p.is_file()])  # fmt: skip
    lock = tmp_path / "index" / "ragflow" / f"{name}.ingesting"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "started": "now"}))  # alive
    with pytest.raises(RagflowError, match="being ingested by another run"):
        sysm.prepare(corpus_dir("c1", root))
    assert lock.exists() and fake.datasets == {} and entries(fake, "UPLOAD") == [] and entries(fake, "DELETE") == []
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    lock.write_text(json.dumps({"pid": dead.pid, "host": socket.gethostname(), "started": "then"}))  # its run is gone
    sysm.prepare(corpus_dir("c1", root))
    assert not lock.exists() and sysm._corpora["c1"]["complete"] and len(fake.datasets) == 1


def test_a_second_run_waits_for_the_ingest_in_progress(fake, root, tmp_path):
    config = cfg(fake, "baselines.ragflow.parse_timeout_s=10")
    a = RagflowSystem(config, tmp_path / "a", tmp_path / "index")
    b = RagflowSystem(config, tmp_path / "b", tmp_path / "index")
    fake.stuck = True
    t = threading.Thread(target=a.prepare, args=(corpus_dir("c1", root),))
    t.start()
    while not entries(fake, "PARSE"):
        time.sleep(0.01)  # a holds the lock and is waiting for parsing
    done = threading.Event()
    tb = threading.Thread(target=lambda: (b.prepare(corpus_dir("c1", root)), done.set()))
    tb.start()
    time.sleep(0.3)
    assert not done.is_set() and len(fake.datasets) == 1  # b waits; it neither deletes nor creates a dataset
    fake.stuck = False
    t.join(10)
    tb.join(10)
    assert done.is_set() and b._corpora["c1"]["reused"] is True and entries(fake, "DELETE") == []
    assert b._corpora["c1"]["dataset_id"] == a._corpora["c1"]["dataset_id"] and len(entries(fake, "PARSE")) == 1


def test_thinking_mismatch_is_refused_unless_allowed(fake, tmp_path):
    with pytest.raises(ConfigError, match="qwen3"):
        RagflowSystem(cfg(fake, "agent.thinking=false"), tmp_path / "run")
    sysm = RagflowSystem(cfg(fake, "agent.thinking=false", "baselines.ragflow.allow_thinking_mismatch=true"),
                         tmp_path / "run2")  # fmt: skip
    info = sysm.manifest_info()["ragflow"]
    assert info["thinking_parity"] is False and info["allow_thinking_mismatch"] is True


# --- answering: chat with references ---------------------------------------------------------------------------
def test_answer_maps_citation_markers_to_reference_chunks(fake, root, tmp_path):
    config = cfg(fake, "baselines.ragflow.endpoint=openai")
    sysm = RagflowSystem(config, tmp_path / "run", tmp_path / "index", mode="agentic")
    sysm.prepare(corpus_dir("c1", root))
    out = sysm.answer(question())
    (chat,) = entries(fake, "CHAT")
    body = chat[3]
    assert body["extra_body"] == {"reference": True} and body["reasoning"] == 5 and body["stream"] is False
    assert body["temperature"] == 0.0 and body["messages"] == [{"role": "user", "content": question().question}]
    assert out.error is None and not out.abstained
    assert [(c["text"], c["evidence_ids"]) for c in out.claims] == [
        ("The H100 cluster costs 10.5 dollars per hour.", ["c0aa"]),
        ("The A100 costs 7.0.", ["c1bb", "ragflow_ref:4"]),
        ("Runs are logged daily", ["c1bb"]),
    ]
    # the stored answer has no markers (the scorer would read the n of [ID:n] as a number); the original is kept
    assert out.answer == ("The H100 cluster costs 10.5 dollars per hour. The A100 costs 7.0.\n\n- Runs are logged "
                          "daily") and out.details["raw_answer"] == fake.answer  # fmt: skip
    assert out.evidence_ids == ["c0aa", "c1bb", "ragflow_ref:4"]
    ev = out.details["evidence_texts"]
    assert set(ev) == {"c0aa", "c1bb", "c2cc"}  # every reference chunk is saved; the uncited one is marked
    assert ev["c0aa"]["text"] == "The H100 cluster costs 10.5 dollars per hour." and ev["c0aa"]["doc"] == "notes.md"
    assert ev["c1bb"]["file"] == "data/runs.csv" and ev["c1bb"]["cited"] and not ev["c2cc"]["cited"]
    assert out.details["unresolved_markers"] == [4]
    assert [r["relpath"] for r in out.details["retrieved"]] == ["notes.md", "data/runs.csv", "notes.md"]
    assert [u["file"] for u in out.details["unsupported_files"]] == ["jobs.sqlite", "broken.pdf"]
    assert out.usage["prompt_tokens"] == 12 and out.usage["completion_tokens"] == 30 and out.usage["cost_usd"] == 0
    assert (tmp_path / "run" / "trace.jsonl").is_file()
    assert "rf-test-key" not in (tmp_path / "run" / "trace.jsonl").read_text()


def test_native_endpoint_reports_the_turns_model_usage(fake, root, tmp_path):
    sysm = RagflowSystem(cfg(fake), tmp_path / "run", tmp_path / "index")  # endpoint: native is the default
    sysm.prepare(corpus_dir("c1", root))
    out = sysm.answer(question())
    (call,) = entries(fake, "NATIVE")
    body = call[3]
    assert body["chat_id"] == sysm._corpora["c1"]["chat_id"] and body["stream"] is False
    assert body["store_history_messages"] is False  # no session accumulates per question
    assert body["messages"] == [{"role": "user", "content": question().question}] and entries(fake, "CHAT") == []
    assert out.error is None and out.answer.startswith("The H100 cluster costs 10.5") and "<think>" not in out.answer
    assert out.evidence_ids == ["c0aa", "c1bb", "ragflow_ref:4"] and set(out.details["evidence_texts"]) == {
        "c0aa", "c1bb", "c2cc"}  # fmt: skip
    assert out.usage["prompt_tokens"] == 27661 and out.usage["completion_tokens"] == 335
    assert "all agent steps" in out.details["usage_note"] and out.details["raw_answer"].startswith("<think>")


def test_context_captured_flag(fake, root, tmp_path):
    fake.answer = "The H100 costs 10.5 dollars per hour."  # cites nothing
    agentic = RagflowSystem(cfg(fake), tmp_path / "a", tmp_path / "index", mode="agentic")
    agentic.prepare(corpus_dir("c1", root))
    fake.completion_reply = {"code": 0, "data": {"answer": fake.answer, "reference": {"chunks": []}, "usage": {}}}
    out = agentic.answer(question())
    assert out.details["context_captured"] is False and out.details["evidence_texts"] == {}
    naive = RagflowSystem(cfg(fake), tmp_path / "n", tmp_path / "index")
    naive.prepare(corpus_dir("c1", root))
    assert (
        naive.answer(question()).details["context_captured"] is True
    )  # naive: an empty reference is an empty retrieval
    fake.completion_reply = None
    out = agentic.answer(question())
    assert out.details["context_captured"] is True and len(out.details["evidence_texts"]) == 3


def test_abstention_and_think_blocks(fake, root, tmp_path):
    fake.answer = "<think>hmm</think>Cannot determine: not in the data. No file covers it."
    sysm = RagflowSystem(cfg(fake), tmp_path / "run", tmp_path / "index")
    sysm.prepare(corpus_dir("c1", root))
    out = sysm.answer(question())
    assert out.abstained and out.abstain_reason == "not_in_data" and out.answer.startswith("Cannot determine")
    assert out.details["raw_answer"].startswith("<think>") and out.evidence_ids == []


def test_error_replies_become_error_results(fake, root, tmp_path):
    sysm = RagflowSystem(cfg(fake), tmp_path / "run", tmp_path / "index")
    sysm.prepare(corpus_dir("c1", root))
    fake.completion_reply = {"code": 102, "message": "The last content of this conversation is not from user."}
    out = sysm.answer(question())
    assert out.answer == "" and out.error.startswith("RagflowError") and "code 102" in out.error
    assert out.details["unsupported_files"]  # the corpus facts are kept with the error
    fake.completion_reply = {"code": 0, "data": {"answer": "**ERROR**: model unreachable", "reference": {}}}
    out = sysm.answer(question())
    assert out.error.startswith("RagflowError: **ERROR**")
    fake.completion_reply = {"code": 0, "data": {"answer": "**ERROR**: This model's maximum context length is 65536 "
                                                          "tokens; key k-local was used", "reference": {}}}  # fmt: skip
    out = sysm.answer(question())
    assert out.error.startswith("context_overflow: **ERROR**") and "k-local" not in out.error  # redacted serve key
    fake.completion_reply = {"code": 102, "message": "bad key rf-test-key"}
    assert "rf-test-key" not in sysm.answer(question()).error
    openai = RagflowSystem(cfg(fake, "baselines.ragflow.endpoint=openai"), tmp_path / "run2", tmp_path / "index")
    openai.prepare(corpus_dir("c1", root))
    fake.completion_reply = {"choices": [{"message": {"content": "**ERROR**: model unreachable", "reference": []}}]}
    assert openai.answer(question()).error.startswith("RagflowError: **ERROR**")


def test_missing_key_and_unreachable_server_fail_loudly(fake, tmp_path, monkeypatch):
    config = cfg(fake)
    monkeypatch.delenv("RAGFLOW_API_KEY")
    with pytest.raises(ConfigError, match="RAGFLOW_API_KEY"):
        RagflowSystem(config, tmp_path / "run")
    monkeypatch.setenv("RAGFLOW_API_KEY", "rf-test-key")
    with pytest.raises(RagflowError):
        RagflowSystem(load_config(FIXTURE_CONFIG, ["baselines.ragflow.base_url=http://127.0.0.1:9"]), tmp_path / "r")


# --- runner integration ------------------------------------------------------------------------------------------
def test_runner_writes_ragflow_results_with_evidence_texts(fake, root, tmp_path, monkeypatch):
    qdir = root / "eval" / "data" / "questions"
    qdir.mkdir(parents=True)
    qdir.joinpath("s1.jsonl").write_text(json.dumps({"id": "s1-1", "set": "s1", "corpus": "c1",
                                                     "question": "How much?"}) + "\n")  # fmt: skip
    config = cfg(fake)
    monkeypatch.setattr(eval_run, "git_commit", lambda root: "abc")
    manifest = run_eval(label="L", sets="s1", systems=["ragflow"], config=config, root=root,
                        runs_dir=tmp_path / "runs", index_root=tmp_path / "index", log=lambda s: None)  # fmt: skip
    assert manifest["status"] == "complete"
    rec = json.loads((tmp_path / "runs" / "L" / "ragflow" / "1" / "s1-1.json").read_text())
    assert rec["system"] == "ragflow" and rec["evidence_texts"]["c0aa"]["file"] == "notes.md"
    assert rec["claims"][0]["evidence_ids"] == ["c0aa"]
    info = manifest["systems_info"]["ragflow/1"]["ragflow"]
    assert info["mode"] == "naive" and info["corpora"]["c1"]["counts"]["unsupported"] == 2  # Baseline 1 = naive
    assert rec["context_captured"] is True


# --- pure helpers -------------------------------------------------------------------------------------------------
def test_marker_variants_and_reference_shapes():
    text = "A [ID:2]. B 【ID：3】. C (ID:1). D [ID:4, ID:5]. E ##6$$."
    refs = {i: f"k{i}" for i in range(7)}
    assert marker_indices(text, refs) == [2, 3, 1, 4, 5, 6]
    claims = claims_with_refs(text, refs)
    assert [c.evidence_ids for c in claims] == [["k2"], ["k3"], ["k1"], ["k4", "k5"], ["k6"]]
    assert [c.text for c in claims] == ["A.", "B.", "C.", "D.", "E."] and strip_markers(text, refs) == "A. B. C. D. E."
    assert reference_chunks([{"id": "a"}, {"id": "b"}]) == {0: {"id": "a"}, 1: {"id": "b"}}
    assert reference_chunks({"chunks": {"20": {"id": "x"}}, "doc_aggs": {}}) == {20: {"id": "x"}}
    assert reference_chunks(None) == {} and reference_chunks({}) == {}
    assert doc_state({"ingestion_status": "COMPLETED"}) == "done" and doc_state({"run": "DONE"}) == "done"
    assert doc_state({"ingestion_status": "FAILED"}) == "failed" and doc_state({"progress": -1}) == "failed"
    assert doc_state({"ingestion_status": "SCHEDULED"}) == "pending" and doc_state({}) == "pending"


def test_parenthesis_markers_only_for_returned_references():
    text = "Revenue grew (ID: 2024) and costs fell (ID:1). Margin held [ID:7]."
    assert marker_indices(text, {0: "a", 1: "b"}) == [1, 7]  # brackets always count; (ID: 2024) is prose here
    claims = claims_with_refs(text, {0: "a", 1: "b"})
    assert claims[0].text == "Revenue grew (ID: 2024) and costs fell." and claims[0].evidence_ids == ["b"]
    assert claims[1].evidence_ids == ["ragflow_ref:7"]
    assert strip_markers("x (ID:0).", {0: "a"}) == "x." and strip_markers("x (ID:0).") == "x (ID:0)."
