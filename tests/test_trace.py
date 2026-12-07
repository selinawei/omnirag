import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from omnirag.trace import Tracer


def test_nesting_and_parent_ids():
    t = Tracer.null()
    with t.span("agent", "step", name="outer") as outer, t.span("sql", "tool", name="inner") as inner:
        inner.set_output("rows")
    recs = {r["name"]: r for r in t.records()}
    assert recs["outer"]["parent_id"] is None
    assert recs["inner"]["parent_id"] == outer.span_id
    assert len(recs["inner"]["span_id"]) == 12
    assert recs["inner"]["output"] == "rows"


def test_submit_keeps_parent_across_threads():
    t = Tracer.null()

    def work():
        with t.span("w", "tool", name="child"):
            pass

    with ThreadPoolExecutor(2) as ex, t.span("p", "step", name="parent") as parent:
        t.submit(ex, work).result()
    child = next(r for r in t.records() if r["name"] == "child")
    assert child["parent_id"] == parent.span_id


def test_exception_recorded_and_reraised():
    t = Tracer.null()
    with pytest.raises(ValueError, match="boom"), t.span("c", "tool", name="x"):
        raise ValueError("boom")
    assert t.records()[0]["error"] == {"type": "ValueError", "message": "boom"}


def test_redaction(tmp_path):
    t = Tracer(tmp_path, "r1", secrets=["hunter2-secret"])
    with t.span("c", "tool", input={"a": "key hunter2-secret", "b": "Authorization: Bearer abc.def-123"}) as s:
        s.set_output("sk-abcdefghijklmnop12345 done")
    text = (tmp_path / "trace.jsonl").read_text()
    assert "hunter2-secret" not in text and "abc.def-123" not in text and "sk-abcdefghijklmnop" not in text
    assert text.count("[REDACTED]") == 3


def test_add_secret_ignores_empty_and_empty_literal():
    t = Tracer.null()
    t.add_secret("")
    t.add_secret("EMPTY")
    t.add_secret("late-secret")
    with t.span("c", "tool", input="EMPTY late-secret"):
        pass
    assert t.records()[0]["input"] == "EMPTY [REDACTED]"


def test_jsonl_written_with_all_fields_and_repr(tmp_path):
    t = Tracer(tmp_path, "run7", qid="q1")
    with t.span("comp", "llm", name="n", input={"obj": object}, meta={"k": 1}) as s:
        s.add_usage(prompt_tokens=3, completion_tokens=2, cached_tokens=1, cost_usd=0.5, gpu_s=0.25)
        s.set_meta(extra="y")
    t.for_question("q2")  # shares the sink
    with t.for_question("q2").span("comp", "step"):
        pass
    lines = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[1]["qid"] == "q2"
    rec = lines[0]
    assert set(rec) == {
        "run_id", "qid", "span_id", "parent_id", "component", "kind", "name", "t_start", "latency_s", "input",
        "output", "usage", "cost_usd", "gpu_s", "meta", "error",
    }
    assert rec["run_id"] == "run7" and rec["qid"] == "q1" and rec["meta"] == {"k": 1, "extra": "y"}
    assert rec["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "cached_tokens": 1}
    assert "object" in rec["input"]["obj"]  # repr of a non-serialisable value


def test_totals():
    t = Tracer.null()
    with t.span("a", "llm") as s:
        s.add_usage(10, 5, 2, cost_usd=0.1, gpu_s=1.0)
    with t.span("b", "llm") as s:
        s.add_usage(1, 1, 0, cost_usd=0.2)
    tot = t.totals()
    assert tot["cost_usd"] == pytest.approx(0.3) and tot["gpu_s"] == 1.0
    assert tot["prompt_tokens"] == 11 and tot["by_component"]["a"]["completion_tokens"] == 5


def test_data_urls_compacted_in_records(tmp_path):
    raw = bytes(range(256)) * 40
    url = "data:image/png;base64," + base64.b64encode(raw).decode()
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]
    t = Tracer(tmp_path, "r1")
    with t.span("vision", "llm", input={"messages": messages, "note": f"see {url} twice {url}"}):
        pass
    text = (tmp_path / "trace.jsonl").read_text()
    marker = f"data:image/png;sha256={hashlib.sha256(raw).hexdigest()};bytes={len(raw)}"
    assert ";base64," not in text and text.count(marker) == 3
    assert messages[0]["content"][0]["image_url"]["url"] == url  # the caller's data is not modified


# --- bounded memory (final review S5) ------------------------------------------------------------------------------
def test_file_tracer_keeps_running_totals_not_records(tmp_path):
    t = Tracer(tmp_path, "r1")
    assert not t.keeps_records and Tracer.null().keeps_records
    for i in range(50):
        with t.for_question(f"q{i % 2}").span("agent", "llm") as s:
            s.add_usage(10, 5, 1, cost_usd=0.01, gpu_s=0.5)
    assert t._sink.records == []  # nothing held in memory
    with pytest.raises(RuntimeError, match="keep_records"):
        t.records()
    tot = t.totals()
    assert tot["prompt_tokens"] == 500 and tot["cost_usd"] == pytest.approx(0.5)
    assert tot["by_component"]["agent"]["completion_tokens"] == 250
    q0 = t.question_totals("q0")
    assert (q0["prompt_tokens"], q0["completion_tokens"], q0["gpu_s"]) == (250, 125, 12.5)
    assert t.question_totals("missing") == {"cost_usd": 0.0, "gpu_s": 0.0, "prompt_tokens": 0,
                                            "completion_tokens": 0, "cached_tokens": 0}  # fmt: skip
    assert len((tmp_path / "trace.jsonl").read_text().splitlines()) == 50  # the file has everything
    kept = Tracer(tmp_path / "k", "r2", keep_records=True)
    with kept.span("a", "step"):
        pass
    assert len(kept.records()) == 1
