import threading

import pytest

from omnirag.agent import ToolContext, build_tools, execute, register_tool
from omnirag.config import load_config
from omnirag.llm import FakeTransport, LLMClient
from omnirag.retrieve import HybridIndex
from omnirag.store import ChunkSpec, ColumnSpec, Store
from omnirag.tools import ToolSpec
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG

ALL = {"run_sql", "search", "read_source", "read_source_card", "calculate"}


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


@pytest.fixture
def ctx(tmp_path):
    config = load_config(FIXTURE_CONFIG)
    tracer = Tracer.null()
    llm = LLMClient(config, tracer, transport=FakeTransport([]))
    store = Store.create(tmp_path / "index")
    f = tmp_path / "report.md"
    f.write_text("x")
    sid = store.add_source("report.md", f, "markdown", "p")
    store.add_chunks(sid, [
        ChunkSpec("The H100 cluster costs more per hour than the A100 cluster", 1, "Pricing"),
        ChunkSpec("Quarterly revenue grew because of enterprise contracts " + "word " * 1400, 2, "Revenue"),
        ChunkSpec("Migration of the billing database finishes in March", 3, "Migration"),
        ChunkSpec("Whiteboard photo shows the plan", 3, "Migration", kind="image_caption"),
    ])  # fmt: skip
    g = tmp_path / "runs.csv"
    g.write_text("y")
    tid = store.add_source("runs.csv", g, "csv", "p")
    store.add_table(tid, None, "csv", [ColumnSpec("gpu", "TEXT"), ColumnSpec("cost", "REAL")],
                    [("H100", 10.5), ("A100", 7.0)])  # fmt: skip
    store.add_chunks(tid, [ChunkSpec("runs.csv: columns gpu, cost; 2 rows", None, None, kind="table_text")])
    store.set_card(tid, "GPU runs", "CARD BODY: table runs(gpu TEXT, cost REAL USD)", {})
    index = HybridIndex.build(store, llm, config, tracer)
    return ToolContext(store, index, config, llm, tracer)


def run(ctx, name, **args):
    build_tools(ctx, ALL) if ctx.allowed is None else None
    return execute(ctx, name, args)


def test_build_tools_filters_by_allowed(ctx):
    specs = build_tools(ctx, {"search", "calculate"})
    assert {s.name for s in specs} == {"search", "calculate"}
    assert specs[0].to_openai()["function"]["parameters"]["type"] == "object"
    assert len(build_tools(ctx, ALL)) == 5
    r = execute(ctx, "run_sql", {"query": "select 1"})
    assert r.error is None or "unknown tool" not in r.error  # allowed again after the rebuild
    build_tools(ctx, {"search"})
    r = execute(ctx, "calculate", {"expressions": {"a": "1+1"}})
    assert r.error and "unknown tool" in r.error and "search" in r.content


def test_run_sql(ctx):
    r = run(ctx, "run_sql", query="SELECT gpu, cost FROM runs ORDER BY cost DESC")
    assert r.error is None and r.evidence_ids[0].startswith("sql:")
    assert "H100" in r.content and r.evidence_ids[0] in r.content
    bad = run(ctx, "run_sql", query="DROP TABLE runs")
    assert bad.error and bad.content.startswith("error:")


def test_search_and_stub(ctx):
    r = run(ctx, "search", query="H100 cluster price", k=2)
    assert r.evidence_ids and r.evidence_ids[0] == "chunk:report_md:c0"
    assert r.content.index("[chunk:report_md:c0]") < r.content.index("H100 cluster costs")
    assert "page 1" in r.content and "section Pricing" in r.content
    again = run(ctx, "search", query="H100 cluster price", k=2)
    assert "(already returned: chunk:report_md:c0)" in again.content
    assert "H100 cluster costs" not in again.content
    assert "chunk:report_md:c0" in again.evidence_ids
    assert ctx.evidence.count("chunk:report_md:c0") == 1


def test_search_filters_and_errors(ctx):
    r = run(ctx, "search", query="whiteboard plan", kinds=["image_caption"], sources=["report_md"])
    assert r.evidence_ids == ["chunk:report_md:c3"]
    bad = run(ctx, "search", query="x", sources=["nope"])
    assert bad.error and "report_md" in bad.error and "runs_csv" in bad.error
    assert "unknown kind" in run(ctx, "search", query="x", kinds=["video"]).error
    miss = run(ctx, "search", query="zzzqqq", kinds=["ocr"])
    assert miss.error is None and "no passages" in miss.content
    capped = run(ctx, "search", query="billing database revenue price", k=99)
    assert len(capped.evidence_ids) <= ctx.config.agent.search_max_k


def test_read_source_default_page_and_outline(ctx):
    r = run(ctx, "read_source", source="report_md")
    assert r.evidence_ids == ["page:report_md:1"] and r.content.startswith("[page:report_md:1]")
    assert "H100 cluster" in r.content and "pages available: 1-3" in r.content
    assert "sec:report_md:1 Revenue" in r.content


def test_read_source_page_section_and_truncation(ctx):
    p = run(ctx, "read_source", source="report_md", page=3)
    assert p.evidence_ids == ["page:report_md:3"] and "billing database" in p.content
    s = run(ctx, "read_source", source="report_md", section="revenue")
    assert s.evidence_ids == ["sec:report_md:1"]
    assert "part 1 of 2" in s.content and "part=2" in s.content
    assert run(ctx, "read_source", source="report_md", section="sec:report_md:2").evidence_ids == ["sec:report_md:2"]


def test_read_source_errors_and_tabular(ctx):
    assert "available pages: 1-3" in run(ctx, "read_source", source="report_md", page=9).error
    assert "sec:report_md:0 Pricing" in run(ctx, "read_source", source="report_md", section="Nope").error
    assert "valid source ids" in run(ctx, "read_source", source="zzz").error
    assert run(ctx, "read_source", source="report_md", page=1, section="Pricing").error
    t = run(ctx, "read_source", source="runs_csv")
    assert "CARD BODY" in t.content and t.error is None and t.evidence_ids == []


def test_read_source_card(ctx):
    r = run(ctx, "read_source_card", source="runs_csv")
    assert "CARD BODY" in r.content and r.error is None
    assert "valid source ids" in run(ctx, "read_source_card", source="zzz").error


def test_calculate_named(ctx):
    r = run(ctx, "calculate", expressions={"growth": "(5 - 4) / 4 * 100", "bad": "1/0", "sq": "sqrt(16)"})
    assert len(r.evidence_ids) == 2 and all(i.startswith("calc:") for i in r.evidence_ids)
    assert "growth = (5 - 4) / 4 * 100 = 25" in r.content and "bad: error: division by zero" in r.content
    assert r.data["values"]["sq"] == "4" and r.error is None
    assert run(ctx, "calculate", expressions={"x": "1/0"}).error
    assert "at most" in run(ctx, "calculate", expressions={str(i): "1" for i in range(21)}).error


def test_malformed_arguments_never_raise(ctx):
    build_tools(ctx, ALL)
    r = execute(ctx, "search", {})
    assert r.error and "query" in r.error and "sources (optional)" in r.error
    assert "unknown argument" in execute(ctx, "search", {"query": "a", "bogus": 1}).error
    assert "must be of type integer" in execute(ctx, "read_source", {"source": "report_md", "page": "one"}).error
    assert "must be of type integer" in execute(ctx, "read_source", {"source": "report_md", "page": 1.5}).error
    assert "JSON object" in execute(ctx, "calculate", "not json").error
    assert execute(ctx, "calculate", '{"expressions": {"a": "2*3"}}').evidence_ids
    assert "unknown tool" in execute(ctx, "nope", {}).error


def test_tool_exception_becomes_result(ctx):
    def boom(ctx):
        return ToolSpec("boom", "d", {"type": "object", "properties": {}, "required": []}, lambda: 1 / 0)

    register_tool("boom", boom)
    try:
        r = execute(build_and_ctx(ctx, {"boom"}), "boom", {})
    finally:
        from omnirag.agent import tools

        tools.TOOL_FACTORIES.pop("boom")
    assert r.error and "ZeroDivisionError" in r.error


def build_and_ctx(ctx, allowed):
    build_tools(ctx, allowed)
    return ctx


def test_one_tool_span_per_call(ctx):
    run(ctx, "calculate", expressions={"a": "1+1"})
    run(ctx, "search", query="billing")
    spans = [r for r in ctx.tracer.records() if r["kind"] == "tool"]
    assert [s["component"] for s in spans] == ["tool:calculate", "tool:search"]
    assert spans[0]["input"] == {"expressions": {"a": "1+1"}}
    assert spans[0]["output"]["evidence_ids"][0].startswith("calc:")


def test_parallel_search_stubs_once(ctx):
    build_tools(ctx, ALL)
    out = []
    ts = [threading.Thread(target=lambda: out.append(execute(ctx, "search", {"query": "H100 cluster", "k": 1})))
          for _ in range(6)]  # fmt: skip
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sum("H100 cluster costs" in r.content for r in out) == 1


def test_child_contexts_isolated(ctx):
    build_tools(ctx, ALL)
    kid = ctx.child({"search"})
    build_tools(kid, {"search", "calculate"})
    assert ctx.allowed == ALL and kid.allowed == {"search", "calculate"}
    assert "unknown tool" in execute(kid, "run_sql", {"query": "select 1"}).error
    execute(ctx, "search", {"query": "H100 cluster", "k": 1})
    r = execute(kid, "search", {"query": "H100 cluster", "k": 1})
    assert "H100 cluster costs" in r.content and "already returned" not in r.content
    c = execute(kid, "calculate", {"expressions": {"a": "2+2"}})
    assert c.evidence_ids[0] in ctx.evidence and ctx.evidence is kid.evidence


def test_bump_research_exact_under_threads(ctx):
    kid = ctx.child({"search"})
    ts = [threading.Thread(target=lambda c=c: [c.bump_research() for _ in range(100)]) for c in (ctx, kid) * 4]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert ctx.research_calls == kid.research_calls == 800
    assert ctx.bump_research() == 801


def test_integer_strings_coerced(ctx):
    build_tools(ctx, ALL)
    assert execute(ctx, "read_source", {"source": "report_md", "page": "3"}).evidence_ids == ["page:report_md:3"]
    assert execute(ctx, "read_source", {"source": "report_md", "page": 3.0}).evidence_ids == ["page:report_md:3"]
    assert execute(ctx, "search", {"query": "billing", "k": "+2"}).error is None


def test_calculate_bad_entries_do_not_discard_valid(ctx):
    r = run(ctx, "calculate", expressions={"a": 5, "b": "2*3", "c": None})
    assert r.error is None and len(r.evidence_ids) == 1
    assert "a: error:" in r.content and "= 6" in r.content and "c: error:" in r.content


def test_read_source_parts(ctx):
    p1 = run(ctx, "read_source", source="report_md", section="Revenue")
    p2 = run(ctx, "read_source", source="report_md", section="Revenue", part=2)
    assert "(part 1 of 2)" in p1.content and "(part 2 of 2)" in p2.content
    assert "part=2" in p1.content and "part=" not in p2.content.split("\n", 1)[1][-200:]
    assert p2.evidence_ids == ["sec:report_md:1"]
    assert (
        "part must be between 1 and 2" in run(ctx, "read_source", source="report_md", section="Revenue", part=3).error
    )


def test_all_stub_hint(ctx):
    run(ctx, "search", query="H100 cluster", k=1)
    again = run(ctx, "search", query="H100 cluster", k=1)
    assert "all passages already returned" in again.content
