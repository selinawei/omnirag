"""freeze-8 R4: the small-input route reads a question's sources whole instead of using the tools.

Synthetic corpora only (shapes, no benchmark content): a TAT-QA-like collection of small report excerpts (one small
xlsx table and a short text per excerpt), an OOLONG-like single file of ~32K tokens of records, and a 683-row table.
"""

import copy
import json
import random

import pytest
from openpyxl import Workbook

from omnirag.agent import ToolContext
from omnirag.agent.direct import DIRECT_SYSTEM, render_source, select_sources
from omnirag.config import load_config
from omnirag.llm import FakeTransport, fake_text
from omnirag.pipeline import OmniRAG
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG

CARD = {"short": "a small report table", "caveats": [], "example_queries": []}
ON = ["agent.direct_read=true", "components.verification=false", "components.reflection=false"]


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


class Model:
    def __init__(self, *script):
        self.script = list(script)
        self.calls: list[dict] = []
        self.transport = FakeTransport(self._respond)

    def _respond(self, endpoint, payload):
        if "response_format" in payload:
            return fake_text(json.dumps(CARD))
        self.calls.append(copy.deepcopy(payload))
        r = self.script.pop(0)
        return r(payload) if callable(r) else r


def _xlsx(path, rows):
    wb = Workbook()
    for r in rows:
        wb.active.append(list(r))
    wb.save(path)


def tatqa_like(root):
    """Report excerpts: per excerpt one small table (blank corner, a year row) and one short paragraph."""
    root.mkdir()
    for name, base in (("rpt_alpha01", 100), ("rpt_beta002", 400)):
        _xlsx(root / f"{name}.xlsx", [(None, "2021", "2020"), ("Product sales", base, base - 10),
                                      ("Service fees", base // 2, base // 2 + 5), ("Total revenue", None, None)])  # fmt: skip
        (root / f"{name}.md").write_text(f"# Notes\n\nRevenue of the {name} unit grew because of new product lines.\n")
    return root


def oolong_like(root, tokens=32_000):
    """One text file of numbered records, about `tokens` tokens at chars/4."""
    root.mkdir()
    rnd, lines, n = random.Random(0), [], 0
    labels = ["abbreviation", "entity", "description", "human being", "numeric value", "location"]
    while sum(len(x) + 1 for x in lines) < tokens * 4:
        n += 1
        lines.append(f"Date: 2023-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d} || User: {rnd.randint(1000, 99999)} "
                     f"|| Instance: question number {n} about a {rnd.choice(labels)}")  # fmt: skip
    (root / "records.txt").write_text("\n".join(lines))
    return root


def big_table(root, n=683):
    root.mkdir()
    rows = "\n".join(f"{i},team{i % 7},{(i * 37) % 1000}" for i in range(1, n + 1))
    (root / "orders.csv").write_text("id,team,amount\n" + rows + "\n")
    return root


def built(tmp_path, corpus, overrides=ON, *script):
    model = Model(*script)
    rag = OmniRAG(load_config(FIXTURE_CONFIG, list(overrides)), tmp_path / "index", run_dir=tmp_path / "run",
                  transport=model.transport)  # fmt: skip
    rag.ingest(corpus)
    return rag, model


def ctx_of(rag):
    return ToolContext(rag.store, None, rag.config, None, Tracer.null())


TATQA_Q = "Report excerpt rpt_alpha01 (table rpt_alpha01.xlsx, text rpt_alpha01.md): What was the change in product sales?"


def test_route_triggers_for_a_tatqa_like_excerpt(tmp_path):
    rag, _ = built(tmp_path, tatqa_like(tmp_path / "c"))
    route, how = select_sources(TATQA_Q, ctx_of(rag))
    assert route is not None and how == "named" and route.how == "named"
    assert sorted(rag.store.get_source(s).relpath for s in route.source_ids) == ["rpt_alpha01.md", "rpt_alpha01.xlsx"]
    assert all(v <= 8000 for v in route.tokens.values())
    xlsx = next(s for s in route.source_ids if rag.store.get_source(s).relpath.endswith(".xlsx"))
    r = render_source(rag.store, xlsx)
    assert "item | y2021 | y2020" in r.text and "Product sales | 100 | 90" in r.text and "Total revenue" in r.text
    assert len([i for i in r.ids if i.startswith("row:")]) == 3  # every row, with its id
    # the whole collection (4 files) is too many when nothing is named
    assert select_sources("What was the total revenue in 2021?", ctx_of(rag))[0] is None


def test_direct_read_answers_in_one_call_without_tools(tmp_path):
    def answer(payload):
        user = payload["messages"][-1]["content"]
        rid = next(line.split("]")[0][1:] for line in user.splitlines() if "Product sales" in line and "[row:" in line)
        return fake_text(f"Product sales rose by 10, from 90 to 100 (100 - 90 = 10) [{rid}].")

    rag, model = built(tmp_path, tatqa_like(tmp_path / "c"), ON, answer)
    res = rag.answer(TATQA_Q)
    (call,) = model.calls
    assert "tools" not in call and call["messages"][0]["content"] == DIRECT_SYSTEM
    assert "Revenue of the rpt_alpha01 unit grew" in call["messages"][-1]["content"]
    assert "rpt_beta002" not in call["messages"][-1]["content"]
    assert res.answer.startswith("Product sales rose by 10") and list(res.evidence)[0].startswith("row:")
    assert any(s.get("event") == "direct_read" and s["how"] == "named" for s in res.steps) and res.plan is None


def test_route_does_not_trigger_on_a_32k_record_file(tmp_path):
    rag, _ = built(tmp_path, oolong_like(tmp_path / "c"))
    route, why = select_sources("In records.txt, how many instances are about a location?", ctx_of(rag))
    assert route is None and "tokens" in why  # one named file, ~32K tokens: far over the per-source limit
    assert select_sources("How many instances are about a location?", ctx_of(rag))[0] is None


def test_route_does_not_trigger_on_a_683_row_table(tmp_path):
    rag, _ = built(tmp_path, big_table(tmp_path / "c"))
    route, why = select_sources("In orders.csv, what is the total amount of team3?", ctx_of(rag))
    assert route is None and "683 rows" in why
    assert select_sources("What is the total amount of team3?", ctx_of(rag))[0] is None


def test_route_off_and_in_the_no_agentic_ablation(tmp_path):
    rag, _ = built(tmp_path, tatqa_like(tmp_path / "c"), ["agent.direct_read=false"])
    assert select_sources(TATQA_Q, ctx_of(rag)) == (None, "off")
    rag, _ = built(tmp_path / "b", tatqa_like(tmp_path / "c2"), ["components.agentic=false"])
    assert select_sources(TATQA_Q, ctx_of(rag)) == (None, "off")


def test_chart_like_image_source_is_rendered_with_its_reading_and_picture(tmp_path):
    """A ChartQA-like question names one image: its caption/OCR text under the img: id, and the kept picture."""
    from PIL import Image

    from omnirag.store import ChunkSpec, Store

    store = Store.create(tmp_path / "index")
    png = tmp_path / "bar_chart_0001.png"
    Image.new("RGB", (8, 8), (200, 30, 30)).save(png)
    sid = store.add_source("bar_chart_0001.png", png, "image", "builtin", meta={"images": [{"file": "a.png"}]})
    (store.images_dir(sid)).mkdir(parents=True)
    Image.new("RGB", (8, 8), (200, 30, 30)).save(store.images_dir(sid) / "a.png")
    store.add_chunks(sid, [ChunkSpec("Bar chart: men 12.3, women 7.1 (mean number of units)", kind="image_caption")])
    r = render_source(store, sid)
    assert r.ids == [f"img:{sid}"] and "men 12.3, women 7.1" in r.text and [p.name for p in r.images] == ["a.png"]
    cfg = load_config(FIXTURE_CONFIG, ["agent.direct_read=true"])
    route, how = select_sources("Chart bar_chart_0001.png: what is the sum for men and women?",
                                ToolContext(store, None, cfg, None, Tracer.null()))  # fmt: skip
    assert route is not None and route.source_ids == [sid] and route.tokens[sid] >= 1500
