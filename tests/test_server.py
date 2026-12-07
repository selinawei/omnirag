"""REST API, SSE stream, evidence/image/trace endpoints, static UI, `omnirag serve`, and the Tracer subscribe hook."""

import asyncio
import json
import os
import threading
from dataclasses import fields
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from omnirag import cli, server
from omnirag.answer import Claim, QAResult
from omnirag.config import load_config
from omnirag.ingest.pipeline import FileReport, IngestReport
from omnirag.llm import LLMError
from omnirag.server import (
    CSP,
    CURRENT_RUN,
    LINEAGE_IDS,
    RESULT_ITEMS,
    STREAM_CHARS,
    TRACE_CHARS,
    create_app,
    image_path,
    relative_paths,
    run_dir_for,
)
from omnirag.store import Store
from omnirag.store.schema import ChunkSpec, ColumnSpec
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c63000100000500010d0a2db40000000049454e44ae426082"
)
QA_FIELDS = {f.name for f in fields(QAResult)}
LOCAL = "http://127.0.0.1:8000"  # the default app accepts only loopback Host headers


def local_client(app) -> TestClient:
    return TestClient(app, base_url=LOCAL)


# --- fixtures --------------------------------------------------------------------------------------------------
@pytest.fixture
def index(tmp_path):
    """A small store: a CSV table, a Markdown chunk, an image with its kept copy, sql and calc evidence."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "runs.csv").write_text("gpu,cost\nH100,10.5\nA100,7.0\n")
    (corpus / "notes.md").write_text("# Pricing\n\nThe H100 cluster costs more.\n")
    (corpus / "chart.png").write_bytes(PNG)
    store = Store.create(tmp_path / "index")
    csv = store.add_source("runs.csv", corpus / "runs.csv", "csv", "csv")
    table = store.add_table(csv, None, "csv", [ColumnSpec("gpu", "TEXT"), ColumnSpec("cost", "REAL")],
                            [("H100", 10.5), ("A100", 7.0)]).table_name  # fmt: skip
    md = store.add_source("notes.md", corpus / "notes.md", "markdown", "markdown")
    (chunk,) = store.add_chunks(md, [ChunkSpec("The H100 cluster costs more.", page=2, section="Pricing")])
    img = store.add_source("chart.png", corpus / "chart.png", "image", "image",
                           meta={"images": [{"file": "chart.png", "page": None, "sha256": "x"}]})  # fmt: skip
    store.images_dir(img).mkdir(parents=True)
    (store.images_dir(img) / "chart.png").write_bytes(PNG)
    store.add_chunks(img, [ChunkSpec("A bar chart of GPU cost.", kind="image_caption")])
    lineage = {table: list(range(1, 121))}
    sql = store.register_evidence("sql", {
        "sql": f"SELECT gpu, cost FROM {table}", "columns": ["gpu", "cost"], "rows": [["H100", 10.5], ["A100", 7.0]],
        "row_count": 2, "lineage": lineage, "lineage_counts": {table: 120}, "lineage_exact": True,
        "lineage_note": None,
    })  # fmt: skip
    calc = store.register_evidence("calc", {"expression": "10.5 - 7.0", "value": "3.5"})
    return {"dir": tmp_path / "index", "table": table, "chunk": chunk, "img": img, "sql": sql, "calc": calc,
            "outside": corpus / "runs.csv"}  # fmt: skip


ANSWER = "The H100 costs more per hour [chunk:notes_md:c0]. It costs 3.5 more [calc:0123456789ab]."


class FakeRAG:
    """The pipeline surface the server uses: spans for a question on its tracer, then a QAResult."""

    def __init__(self, tmp_path, *, fail=None, noise=False):
        self.config = load_config(FIXTURE_CONFIG)
        self.index_dir = tmp_path / "index"
        run_dir = tmp_path / "runs" / "live-run"
        self.tracer = Tracer(run_dir, "live-run")
        self.trace_path = run_dir / "trace.jsonl"
        self.fail = fail
        self.noise = noise
        self.calls = []
        self.ingested = []

    @property
    def store(self):
        return Store.open(self.index_dir)

    def answer(self, question, history=None, mode="fast", *, qid=None):
        self.calls.append({"question": question, "history": history, "mode": mode, "qid": qid})
        if self.fail is not None:
            raise self.fail
        t = self.tracer.for_question(qid)
        with t.span("answer", "step", name="answer", input={"question": question, "mode": mode}) as root:
            with t.span("agent", "step", name="loop:main", input={"agent": "main"}) as loop:
                with t.span("agent", "llm", name="local", input={"model": "m", "messages": [
                    {"role": "system", "content": "x" * 5000}, {"role": "user", "content": question}]}) as s:  # fmt: skip
                    s.add_usage(100, 20)
                    s.set_output({"content": "", "tool_calls": [{"name": "search", "arguments": "{}"}]})
                with t.span("tool:search", "tool", "search", input={"query": "h100 cost"}) as s:
                    s.set_output({"content": "y" * 3000, "evidence_ids": ["chunk:notes_md:c0"], "error": None})
                if self.noise:  # a concurrent question's span must not reach this question's stream
                    with self.tracer.for_question("q-other").span("agent", "step", name="other"):
                        pass
                loop.set_output({"turns": 1, "tool_calls": 1, "evidence_ids": ["chunk:notes_md:c0"]})
            with t.span("verify", "step", name="verify") as v:
                v.set_output({"verified": 1, "removed": 1})
            root.set_output({"answer": ANSWER, "abstained": False})
        claims = [Claim("The H100 costs more per hour [chunk:notes_md:c0].", ["chunk:notes_md:c0"], "verified"),
                  Claim("It was cheaper last year.", [], "removed", ["removed"]),
                  Claim("It costs 3.5 more [calc:0123456789ab].", ["calc:0123456789ab"], "unchecked")]  # fmt: skip
        return QAResult(
            question=question, answer=ANSWER, claims=claims, abstained=False, abstain_reason=None,
            evidence={"chunk:notes_md:c0": "notes.md, page 2\nThe H100 cluster costs more."},
            steps=[{"agent": "main", "turn": 1, "tool": "search", "args": {"query": "h100 cost"},
                    "evidence_ids": ["chunk:notes_md:c0"], "error": None}],
            usage={"prompt_tokens": 100, "completion_tokens": 20, "cost_usd": 0.0, "gpu_s": 0.5},
            latency_s=0.25, mode=mode, config_fingerprint="fp", trace_path=str(self.trace_path),
        )  # fmt: skip

    def ingest(self, root):
        self.ingested.append(Path(root))
        return IngestReport(str(root), [FileReport("a.csv", "ingested", "csv", "csv", "a_csv", 1, 2, 1)], 0.1)


@pytest.fixture
def rag(tmp_path, index):
    return FakeRAG(tmp_path)


@pytest.fixture
def client(tmp_path, rag):
    return local_client(create_app(rag, runs_dir=tmp_path / "runs", allow_ingest=True))


def sse_events(text: str) -> list[tuple[str, dict]]:
    out = []
    for frame in text.split("\n\n"):
        if not frame.strip() or frame.startswith(":"):  # blank, or an SSE comment (keep-alive)
            continue
        lines = frame.split("\n")
        event = next(line[len("event: "):] for line in lines if line.startswith("event: "))
        data = "\n".join(line[len("data: "):] for line in lines if line.startswith("data: "))
        out.append((event, json.loads(data)))
    return out


# --- tracer subscribe hook -------------------------------------------------------------------------------------
def test_subscribe_sees_every_view_and_unsubscribes(tmp_path):
    t = Tracer(tmp_path, "r", keep_records=True)
    got = []
    unsubscribe = t.subscribe(got.append)
    with t.for_question("q1").span("a", "step", name="one", input={"k": "sk-abcdefghijklmnop12345"}):
        pass
    with t.span("b", "tool", name="two"):
        pass
    unsubscribe()
    unsubscribe()  # idempotent
    with t.span("c", "tool", name="three"):
        pass
    assert [r["name"] for r in got] == ["one", "two"]
    assert got[0]["qid"] == "q1" and got[0]["input"]["k"] == "[REDACTED]"  # the redacted record
    got[0]["name"] = "mutated"  # each subscriber gets its own copy
    assert t.records()[0]["name"] == "one"
    assert len(t.records()) == 3


def test_subscriber_errors_do_not_break_tracing():
    t = Tracer.null()
    seen = []

    def bad(record):
        raise RuntimeError("observer failed")

    t.subscribe(bad)
    t.subscribe(seen.append)
    with t.span("a", "step", name="x") as s:
        s.set_output("ok")
    assert [r["output"] for r in seen] == ["ok"]
    assert t.records()[0]["output"] == "ok"


def test_subscribe_is_thread_safe():
    t = Tracer.null()
    got = []
    lock = threading.Lock()

    def collect(record):
        with lock:
            got.append(record["span_id"])

    t.subscribe(collect)
    churn = threading.Event()

    def subscribe_churn():
        while not churn.is_set():
            t.subscribe(lambda r: None)()

    def work(i):
        for j in range(50):
            with t.for_question(f"q{i}").span("w", "tool", name=f"{i}-{j}"):
                pass

    churner = threading.Thread(target=subscribe_churn)
    churner.start()
    workers = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    churn.set()
    churner.join()
    assert len(got) == len(set(got)) == 400 == len(t.records())


# --- /api/chat -------------------------------------------------------------------------------------------------
def test_chat_json_returns_the_qaresult(client, rag, tmp_path):
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    r = client.post("/api/chat", json={"question": "Which GPU costs more?", "history": history, "mode": "thorough"})
    assert r.status_code == 200
    body = r.json()
    assert QA_FIELDS <= set(body) and {"qid", "run_id"} <= set(body)
    assert body["answer"] == ANSWER and body["mode"] == "thorough" and body["run_id"] == "live-run"
    assert [c["status"] for c in body["claims"]] == ["verified", "removed", "unchecked"]
    assert QAResult.from_dict({k: body[k] for k in QA_FIELDS}).claims[0].evidence_ids == ["chunk:notes_md:c0"]
    call = rag.calls[0]
    assert call["history"] == history and call["mode"] == "thorough" and call["qid"] == body["qid"]
    saved = json.loads((tmp_path / "runs" / "live-run" / f"{body['qid']}.json").read_text())
    assert saved["qid"] == body["qid"] and saved["answer"] == ANSWER  # for replaying this question later


@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "   "}, {"question": "q", "mode": "slow"}, {"history": []},
     {"question": "q", "history": [{"role": "user"}]}],
)  # fmt: skip
def test_chat_rejects_bad_requests(client, payload):
    assert client.post("/api/chat", json=payload).status_code == 422


def test_chat_json_error_is_redacted(tmp_path, index):
    rag = FakeRAG(tmp_path, fail=LLMError("endpoint 'local' failed with key sk-abcdefghijklmnop12345"))
    r = local_client(create_app(rag, runs_dir=tmp_path / "runs")).post("/api/chat", json={"question": "q"})
    assert r.status_code == 502
    assert "LLMError" in r.json()["detail"] and "sk-abcdefghijklmnop" not in r.json()["detail"]
    rag.fail = FileNotFoundError("missing omni.sqlite in /x")
    r = local_client(create_app(rag, runs_dir=tmp_path / "runs")).post("/api/chat", json={"question": "q"})
    assert r.status_code == 409


def test_chat_stream_sends_steps_then_answer_then_meta(tmp_path, index):
    rag = FakeRAG(tmp_path, noise=True)
    client = local_client(create_app(rag, runs_dir=tmp_path / "runs"))
    with client.stream("POST", "/api/chat", json={"question": "Which GPU costs more?", "stream": True}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        text = "".join(r.iter_text())
    events = sse_events(text)
    names = [e for e, _ in events]
    assert names[-2:] == ["answer", "meta"] and set(names[:-2]) == {"step"}
    steps = [d for e, d in events if e == "step"]
    assert [s["name"] for s in steps] == ["local", "search", "loop:main", "verify", "answer"]  # as spans finish
    qid = events[-1][1]["qid"]
    assert all(s["qid"] == qid for s in steps)  # the concurrent question's span was filtered out
    llm = steps[0]
    assert llm["input"]["messages"]["count"] == 2 and llm["input"]["messages"]["last"]["role"] == "user"
    assert llm["usage"]["prompt_tokens"] == 100
    search = steps[1]
    assert search["output"]["evidence_ids"] == ["chunk:notes_md:c0"] and search["parent_id"] == steps[2]["span_id"]
    assert len(search["output"]["content"]) < 3000 and search["output"]["content"].startswith("y" * STREAM_CHARS)
    answer, meta = events[-2][1], events[-1][1]
    assert answer["answer"] == ANSWER and len(answer["claims"]) == 3 and "chunk:notes_md:c0" in answer["evidence"]
    assert meta["run_id"] == "live-run" and meta["usage"]["prompt_tokens"] == 100 and meta["steps"]
    assert set(answer) | set(meta) == QA_FIELDS | {"qid", "run_id"} and not set(answer) & set(meta)
    assert rag.tracer._sink.subscribers == []  # the stream unsubscribed


def test_chat_stream_reports_errors(tmp_path, index):
    rag = FakeRAG(tmp_path, fail=LLMError("model endpoint is down"))
    client = local_client(create_app(rag, runs_dir=tmp_path / "runs"))
    with client.stream("POST", "/api/chat", json={"question": "q", "stream": True}) as r:
        events = sse_events("".join(r.iter_text()))
    assert [e for e, _ in events] == ["error"]
    assert events[0][1]["status"] == 502 and "model endpoint is down" in events[0][1]["message"]


class BlockingRAG(FakeRAG):
    """Writes one span, then waits to be released: the stream is mid-flight when the client goes away."""

    def __init__(self, tmp_path):
        super().__init__(tmp_path)
        self.release = threading.Event()
        self.finished = threading.Event()
        self.errors = []

    def answer(self, question, history=None, mode="fast", *, qid=None):
        self.qid = qid
        try:
            with self.tracer.for_question(qid).span("agent", "step", name="first"):
                pass
            assert self.release.wait(10), "never released"
            return super().answer(question, history, mode, qid=qid)
        except BaseException as e:
            self.errors.append(e)
            raise
        finally:
            self.finished.set()


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])  # uvicorn's HTTP servers say 2.3: disconnect via receive()
def test_client_disconnect_mid_stream(tmp_path, index, monkeypatch, spec_version):
    thread_errors = []
    monkeypatch.setattr(threading, "excepthook", lambda args: thread_errors.append(args.exc_value))
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.05)  # under 2.4 the next keep-alive send notices the disconnect
    rag = BlockingRAG(tmp_path)
    app = create_app(rag, runs_dir=tmp_path / "runs")
    body = json.dumps({"question": "q", "stream": True}).encode()
    sent = []
    outcome = {}

    async def drive():
        gone = asyncio.Event()
        request_read = False

        async def receive():
            nonlocal request_read
            if not request_read:
                request_read = True
                return {"type": "http.request", "body": body, "more_body": False}
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if gone.is_set() and spec_version == "2.4":
                raise OSError("connection reset by peer")  # ASGI 2.4: a send after disconnect raises
            sent.append(message)
            if message["type"] == "http.response.body" and b"event: step" in message.get("body", b""):
                gone.set()  # the client goes away after the first step

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec_version}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": "/api/chat", "raw_path": b"/api/chat",
                 "query_string": b"", "root_path": "", "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
                 "headers": [(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json"),
                             (b"content-length", str(len(body)).encode())]}  # fmt: skip
        t0 = asyncio.get_running_loop().time()
        try:
            await asyncio.wait_for(app(scope, receive, send), timeout=10)
        except Exception as e:  # noqa: BLE001 - ASGI 2.4: the app reports the disconnect by raising
            outcome["error"] = e
        outcome["seconds"] = asyncio.get_running_loop().time() - t0
        outcome["subscribers_after"] = list(rag.tracer._sink.subscribers)
        outcome["finished_while_connected"] = rag.finished.is_set()

    asyncio.run(drive())
    bodies = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    assert sent[0]["status"] == 200 and b"event: step" in bodies and b"event: answer" not in bodies
    assert outcome["subscribers_after"] == []  # the stream's generator closed and unsubscribed
    assert not outcome["finished_while_connected"]  # the disconnect really happened mid-question
    assert outcome["seconds"] < 5  # the disconnect ended the request (not the test's timeout)
    if spec_version == "2.3":
        assert "error" not in outcome
    else:
        assert not isinstance(outcome["error"], TimeoutError)
    qid = rag.qid
    worker = next((t for t in threading.enumerate() if t.name == f"omnirag-{qid}"), None)
    rag.release.set()
    assert rag.finished.wait(10)
    if worker is not None:
        worker.join(10)
        assert not worker.is_alive()
    assert rag.errors == [] and thread_errors == []  # the question finished without errors...
    saved = json.loads((tmp_path / "runs" / "live-run" / f"{qid}.json").read_text())
    assert saved["answer"] == ANSWER  # ...and was saved for replay although nobody was listening


# --- evidence and images ---------------------------------------------------------------------------------------
def test_evidence_endpoint_renders_each_kind(client, index):
    table = index["table"]
    row = client.get(f"/api/evidence/row:{table}:2").json()
    assert row["kind"] == "row" and row["data"]["row"] == {"gpu": "A100", "cost": 7.0} and row["source"] == "runs.csv"
    chunk = client.get(f"/api/evidence/{index['chunk']}").json()
    assert chunk["data"]["page"] == 2 and chunk["data"]["section"] == "Pricing" and chunk["source"] == "notes.md"
    sql = client.get(f"/api/evidence/{index['sql']}").json()
    assert sql["data"]["sql"].startswith("SELECT") and sql["data"]["lineage_counts"] == {table: 120}
    assert sql["data"]["lineage"][table] == list(range(1, LINEAGE_IDS + 1))  # ids capped, counts exact
    assert "row_count: 2" in sql["text"]
    calc = client.get(f"/api/evidence/{index['calc']}").json()
    assert calc["data"] == {"expression": "10.5 - 7.0", "value": "3.5"} and calc["text"] == "10.5 - 7.0 = 3.5"
    img = client.get(f"/api/evidence/img:{index['img']}").json()
    assert img["data"]["image_urls"] == [f"/api/image/{index['img']}/chart.png"]
    assert "A bar chart" in img["text"]
    page = client.get("/api/evidence/page:notes_md:2").json()
    assert page["text"].startswith("notes.md, page 2")


def test_evidence_data_has_no_absolute_index_paths(client, index):
    root = index["dir"]
    store = Store.open(root)
    eid = store.register_evidence("calc", {"expression": str(root.absolute() / "images" / "x.png"), "value": "1"})
    assert client.get(f"/api/evidence/{eid}").json()["data"]["expression"] == "images/x.png"
    img = client.get(f"/api/evidence/img:{index['img']}").json()["data"]
    assert all(not str(v).startswith("/") for v in img["images"])
    nested = {"a": [str(root / "images" / "y.png"), {"b": str(root.resolve() / "z")}], "c": str(root),
              "near": str(root) + "_2/file", "other": "/etc/hosts", "text": "see " + str(root / "x")}  # fmt: skip
    assert relative_paths(nested, root) == {"a": ["images/y.png", {"b": "z"}], "c": ".", "near": str(root) + "_2/file",
                                            "other": "/etc/hosts", "text": "see " + str(root / "x")}  # fmt: skip


def test_evidence_endpoint_errors(client, tmp_path, rag):
    assert client.get("/api/evidence/row:nope:1").status_code == 404
    assert client.get("/api/evidence/chunk:notes_md:c99").status_code == 404
    assert client.get("/api/evidence/sql:ffffffffffff").status_code == 404
    assert client.get("/api/evidence/not-an-id").status_code == 400
    assert client.get("/api/evidence/row:../../etc:1").status_code in (400, 404)
    rag.index_dir = tmp_path / "missing"
    assert client.get("/api/evidence/row:runs:1").status_code == 409


def test_image_endpoint_serves_kept_images_only(client, index, tmp_path):
    r = client.get(f"/api/image/{index['img']}/chart.png")
    assert r.status_code == 200 and r.content == PNG and r.headers["content-type"] == "image/png"
    assert r.headers["x-content-type-options"] == "nosniff"
    images = index["dir"] / "images" / index["img"]
    (images / "drawing.svg").write_text("<svg onload='alert(1)'/>")
    (images / ".hidden.png").write_bytes(PNG)
    (index["dir"] / "secret.png").write_bytes(PNG)
    os.symlink(index["outside"], images / "escape.png")
    for url in [
        f"/api/image/{index['img']}/..%2F..%2Fsecret.png",
        f"/api/image/{index['img']}/%2E%2E%2Fsecret.png",
        f"/api/image/{index['img']}/..%5C..%5Csecret.png",
        "/api/image/..%2F/secret.png",
        "/api/image/%2E%2E/secret.png",
        f"/api/image/{index['img']}/drawing.svg",
        f"/api/image/{index['img']}/.hidden.png",
        f"/api/image/{index['img']}/escape.png",
        f"/api/image/{index['img']}/missing.png",
        f"/api/image/{index['img']}/..%2F..%2Fomni.sqlite",
        "/api/image/Bad-Id/chart.png",
    ]:
        assert client.get(url).status_code == 404, url
    assert client.get(f"/api/image/{index['img']}/../../secret.png").status_code == 404


def test_path_guards_directly(index, tmp_path):
    root, sid = index["dir"], index["img"]
    images = root / "images" / sid
    (root / "secret.png").write_bytes(PNG)
    os.symlink(index["outside"], images / "escape.png")
    assert image_path(root, sid, "chart.png") == images / "chart.png"
    for source_id, name in [(sid, "../../secret.png"), (sid, "..\\secret.png"), (sid, ".."), (sid, ""),
                            ("..", "secret.png"), (sid, "escape.png"), (sid, "chart.png\x00.png"),
                            (sid, "/etc/passwd.png"), ("a/b", "chart.png")]:  # fmt: skip
        assert image_path(root, source_id, name) is None, (source_id, name)
    runs = tmp_path / "runs"
    (runs / "a" / "b").mkdir(parents=True)
    os.symlink(tmp_path, runs / "up")
    assert run_dir_for(runs, "a/b") == runs / "a" / "b"
    for run_id in ["../x", "a/../../x", "/etc", "a//b", ".git", "a/.b", "up", "up/index", "", "a/b/c/d/e"]:
        assert run_dir_for(runs, run_id) is None, run_id


# --- traces and runs -------------------------------------------------------------------------------------------
def write_run(path: Path, qid: str, question: str) -> None:
    path.mkdir(parents=True)
    t = Tracer(path, "eval")
    with t.for_question(qid).span("answer", "step", name="answer", input={"question": question}) as s:
        with t.for_question(qid).span("tool:run_sql", "tool", "run_sql", input={"sql": "SELECT 1"}) as tool:
            tool.set_output({"evidence_ids": ["sql:0123456789ab"]})
        s.set_output({"answer": "One [sql:0123456789ab]."})
    with t.for_question("ingest").span("ingest", "step", name="ingest"):
        pass
    (path / f"{qid}.json").write_text(json.dumps({"qid": qid, "question": question, "answer": "One.", "claims": []}))
    (path / "manifest.json").write_text(json.dumps({"commit": "abc"}))  # not a result: ignored


def test_trace_endpoint_reads_saved_runs(client, tmp_path):
    write_run(tmp_path / "runs" / "evalA" / "omnirag" / "0", "q1", "How many?")
    body = client.get("/api/trace/evalA/omnirag/0").json()
    assert body["run_id"] == "evalA/omnirag/0" and len(body["records"]) == 3
    assert {q["qid"]: q["question"] for q in body["questions"]} == {"q1": "How many?", "ingest": None}
    assert body["results"] == []  # results only for one question (?qid=); here only their names and sizes
    files = {f["file"]: f for f in body["result_files"]}
    assert set(files) == {"q1.json", "manifest.json"} and files["q1.json"]["qid"] == "q1"
    assert files["q1.json"]["size_bytes"] > 0
    one = client.get("/api/trace/evalA/omnirag/0", params={"qid": "q1"}).json()
    assert [r["name"] for r in one["records"]] == ["run_sql", "answer"]
    assert [(r["file"], r["qid"], r["answer"]) for r in one["results"]] == [("q1.json", "q1", "One.")]
    zz = client.get("/api/trace/evalA/omnirag/0", params={"qid": "zz"}).json()
    assert zz["records"] == [] and zz["results"] == []


def test_trace_results_are_bounded(client, tmp_path, monkeypatch):
    run = tmp_path / "runs" / "big"
    write_run(run, "q1", "How many?")
    claims = [{"text": "c" * 10_000, "evidence_ids": [], "status": "verified"},
              *[{"text": "short", "evidence_ids": [], "status": "verified"}] * (RESULT_ITEMS + 4)]  # fmt: skip
    (run / "q1.json").write_text(json.dumps({"qid": "q1", "question": "How many?", "answer": "a" * 50_000,
                                             "claims": claims}))  # fmt: skip
    (run / "result-q2.json").write_text(json.dumps({"qid": "q2", "answer": "Two.", "claims": []}))
    (run / "huge.json").write_text(json.dumps({"qid": "q3", "answer": "x" * 2000, "claims": []}))
    got = client.get("/api/trace/big", params={"qid": "q1"}).json()["results"]
    assert len(got) == 1 and len(got[0]["answer"]) < TRACE_CHARS + 100 and got[0]["answer"].endswith("more chars]")
    assert len(got[0]["claims"]) == RESULT_ITEMS + 1 and got[0]["claims"][-1] == "... [5 more items]"
    assert len(got[0]["claims"][0]["text"]) < TRACE_CHARS + 100
    # a result found by its `qid` field in a differently named file
    assert client.get("/api/trace/big", params={"qid": "q2"}).json()["results"][0]["file"] == "result-q2.json"
    monkeypatch.setattr(server, "MAX_RESULT_BYTES", 1000)  # larger files are never read
    assert client.get("/api/trace/big", params={"qid": "q3"}).json()["results"] == []


def test_trace_endpoint_for_the_current_session(client):
    assert client.get(f"/api/trace/{CURRENT_RUN}").json()["records"] == []  # nothing asked yet
    qid = client.post("/api/chat", json={"question": "Which GPU costs more?"}).json()["qid"]
    body = client.get(f"/api/trace/{CURRENT_RUN}", params={"qid": qid}).json()
    assert {r["component"] for r in body["records"]} == {"answer", "agent", "tool:search", "verify"}
    assert body["questions"][0]["question"] == "Which GPU costs more?"
    assert body["results"][0]["qid"] == qid and body["results"][0]["claims"][0]["status"] == "verified"
    llm = next(r for r in body["records"] if r["kind"] == "llm")
    assert llm["input"]["messages"]["count"] == 2  # message lists are summarised


def test_trace_endpoint_rejects_traversal(client, tmp_path):
    outside = tmp_path / "elsewhere"
    write_run(outside, "q1", "secret?")
    (tmp_path / "runs").mkdir(exist_ok=True)
    os.symlink(outside, tmp_path / "runs" / "linked")
    write_run(tmp_path / "runs" / ".hidden", "q1", "hidden?")
    (tmp_path / "runs" / "planted").mkdir()
    os.symlink(outside / "trace.jsonl", tmp_path / "runs" / "planted" / "trace.jsonl")
    for url in ["/api/trace/planted", "/api/trace/..%2Felsewhere", "/api/trace/%2E%2E/elsewhere", "/api/trace/linked", "/api/trace/.hidden",
                "/api/trace/nope", "/api/trace/evalA/..%2F..%2Felsewhere", "/api/trace/a/b/c/d/e",
                "/api/trace/%2Fetc"]:  # fmt: skip
        assert client.get(url).status_code == 404, url


def test_runs_lists_traces(client, tmp_path):
    write_run(tmp_path / "runs" / "evalA" / "omnirag" / "0", "q1", "How many?")
    write_run(tmp_path / "runs" / ".hidden", "q1", "hidden?")
    client.post("/api/chat", json={"question": "q"})  # the live run now has a trace too
    runs = {r["run_id"]: r for r in client.get("/api/runs").json()["runs"]}
    assert set(runs) == {"evalA/omnirag/0", "live-run"}
    assert runs["live-run"]["current"] and not runs["evalA/omnirag/0"]["current"]


# --- ingest, info, static UI, host check -----------------------------------------------------------------------
def test_ingest_endpoint(client, rag, tmp_path):
    r = client.post("/api/ingest", json={"path": str(tmp_path / "corpus")})
    assert r.status_code == 200 and r.json()["summary"]["ingested"] == 1 and r.json()["files"][0]["relpath"] == "a.csv"
    assert rag.ingested == [tmp_path / "corpus"]
    assert client.post("/api/ingest", json={"path": str(tmp_path / "nope")}).status_code == 400
    default = local_client(create_app(rag, runs_dir=tmp_path / "runs"))  # ingestion is off unless enabled
    assert default.post("/api/ingest", json={"path": str(tmp_path / "corpus")}).status_code == 403
    assert default.get("/api/info").json()["ingest"] is False


def test_info(client):
    body = client.get("/api/info").json()
    assert body["has_index"] and body["run_id"] == "live-run" and body["modes"] == ["fast", "thorough"]
    assert body["index"] == "index" and "index_dir" not in body  # no absolute paths
    assert {s["relpath"] for s in body["sources"]} == {"runs.csv", "notes.md", "chart.png"}
    assert body["components"]["verification"] is True


def test_static_ui_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "/ui/app.js" in page.text and "/ui/style.css" in page.text and 'id="view-replay"' in page.text
    js = client.get("/ui/app.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"] and "/api/chat" in js.text
    css = client.get("/ui/style.css")
    assert css.status_code == 200 and "prefers-color-scheme: dark" in css.text
    assert client.get("/ui/..%2F..%2Fomnirag%2Fserver.py").status_code == 404
    assert client.get("/ui/missing.js").status_code == 404


def test_default_host_check_blocks_rebinding(rag, tmp_path):
    app = create_app(rag, runs_dir=tmp_path / "runs")  # default: loopback Host headers only
    for base in ["http://127.0.0.1:8000", "http://localhost:8000", "http://localhost", "http://[::1]:8000"]:
        assert TestClient(app, base_url=base).get("/api/info").status_code == 200, base
    for base in ["http://evil.example", "http://evil.example:8000", "http://testserver", "http://127.0.0.1.evil.example"]:
        assert TestClient(app, base_url=base).get("/api/info").status_code == 400, base
    custom = create_app(rag, runs_dir=tmp_path / "runs", allowed_hosts=["demo.local"])
    assert TestClient(custom, base_url="http://demo.local").get("/api/info").status_code == 200
    assert TestClient(custom, base_url=LOCAL).get("/api/info").status_code == 400
    anyhost = create_app(rag, runs_dir=tmp_path / "runs", allowed_hosts=None)  # explicitly off
    assert TestClient(anyhost, base_url="http://evil.example").get("/api/info").status_code == 200


def test_csp_on_ui_and_api_responses(client, index):
    for url in ["/", "/ui/app.js", "/ui/style.css", "/api/info", "/api/runs", f"/api/evidence/{index['chunk']}",
                f"/api/image/{index['img']}/chart.png", "/api/evidence/nope", "/ui/missing.js"]:  # fmt: skip
        r = client.get(url)
        assert r.headers["content-security-policy"] == CSP, url
        assert r.headers["x-content-type-options"] == "nosniff", url
    with client.stream("POST", "/api/chat", json={"question": "q", "stream": True}) as r:
        assert r.headers["content-security-policy"] == CSP
        "".join(r.iter_text())
    page = client.get("/").text  # nothing the policy would block: no inline script, style or handlers
    assert "<script>" not in page and "style=" not in page and " onclick=" not in page
    assert 'style: `' not in client.get("/ui/app.js").text


def test_real_pipeline_fits_the_server(index, tmp_path, monkeypatch):
    """OmniRAG itself (not the fake) behind the app: store, tracer and trace path are what the server expects."""
    from omnirag.pipeline import OmniRAG

    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")
    config = load_config(FIXTURE_CONFIG, [f"paths.runs_dir={tmp_path / 'runs'}"])
    rag = OmniRAG(config, index["dir"], run_dir=tmp_path / "runs" / "real")
    client = local_client(create_app(rag))
    assert client.get("/api/info").json()["run_id"] == rag.tracer.run_id
    assert client.get(f"/api/evidence/row:{index['table']}:1").json()["data"]["row"]["gpu"] == "H100"
    r = client.post("/api/chat", json={"question": "Which GPU costs more?"})  # the fixture store has no index files
    assert r.status_code == 409 and r.json()["detail"]
    assert client.get(f"/api/trace/{CURRENT_RUN}").status_code == 200


# --- omnirag serve ---------------------------------------------------------------------------------------------
def test_cli_serve(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")
    calls = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: calls.append((app, kw)))
    args = ["serve", "--index", str(tmp_path / "index"), "--config", str(FIXTURE_CONFIG),
            "--set", f"paths.runs_dir={tmp_path / 'runs'}"]  # fmt: skip
    assert cli.main(args) == 0
    app, kw = calls[0]
    assert kw["host"] == "127.0.0.1" and kw["port"] == 8000
    assert "not usable yet" in capsys.readouterr().out
    assert local_client(app).get("/api/info").json()["ingest"] is False  # off unless --allow-ingest
    assert TestClient(app, base_url="http://evil.example").get("/api/info").status_code == 400

    assert cli.main([*args, "--allow-ingest"]) == 0
    assert local_client(calls[1][0]).get("/api/info").json()["ingest"] is True

    assert cli.main([*args, "--host", "::1"]) == 0  # IPv6 loopback: Host "[::1]:8000"
    assert TestClient(calls[2][0], base_url="http://[::1]:8000").get("/api/info").status_code == 200

    capsys.readouterr()
    assert cli.main([*args, "--host", "0.0.0.0", "--port", "9001", "--allow-ingest"]) == 0
    app, kw = calls[3]
    assert kw["host"] == "0.0.0.0" and kw["port"] == 9001
    out = capsys.readouterr().out
    assert "warning" in out and "--allow-ingest is ignored" in out
    lan = TestClient(app, base_url="http://192.168.1.20:9001")  # network clients use names the server cannot know
    assert lan.get("/api/info").status_code == 200
    assert lan.post("/api/ingest", json={"path": str(tmp_path)}).status_code == 403
