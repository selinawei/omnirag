import json

import pytest

from omnirag.config import load_config
from omnirag.ingest.cards import build_cards, cards_for_prompt, profile_source, write_card
from omnirag.llm import CostMeter, FakeTransport, LLMClient, fake_error, fake_text
from omnirag.llm.types import BudgetExceeded
from omnirag.store import ChunkSpec, ColumnSpec, Store
from omnirag.tools.sql import run_sql
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


COLS = [
    ColumnSpec("day", "TEXT", desc="usage date"),
    ColumnSpec("gpu", "TEXT"),
    ColumnSpec("cost", "REAL", unit="USD"),
    ColumnSpec("note", "TEXT"),
    ColumnSpec("id", "TEXT"),
]
ROWS = [
    (f"2024-0{1 + i % 3}-1{i}", "H100" if i % 2 else "A100", 1.5 * i, None if i else "first", f"id{i}")
    for i in range(6)
]


@pytest.fixture
def store(tmp_path):
    s = Store.create(tmp_path / "index")
    f = tmp_path / "usage.csv"
    f.write_text("x")
    sid = s.add_source("usage.csv", f, "csv", "tabular")
    s.add_table(sid, None, "csv", COLS, ROWS)
    g = tmp_path / "memo.md"
    g.write_text("y")
    did = s.add_source("memo.md", g, "markdown", "markdown", title="GPU memo")
    s.add_chunks(did, [ChunkSpec("Intro text", page=1, section="Intro"), ChunkSpec("Rules", page=2, section="Rules")])
    return s


def client(script):
    return LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=FakeTransport(script))


def card_json(**kw):
    d = {
        "short": "GPU usage by day and cost.",
        "caveats": ["cost is in USD"],
        "example_queries": [
            {"question": "total cost", "sql": "SELECT SUM(cost) FROM usage"},
            {"question": "bad column", "sql": "SELECT nope FROM usage"},
            {"question": "empty", "sql": "SELECT * FROM usage WHERE gpu = 'none'"},
        ],
    }
    d.update(kw)
    return fake_text(json.dumps(d))


def test_profile_values(store):
    p = profile_source(store, "usage_csv")
    t = p["tables"]["usage"]
    cols = {c["name"]: c for c in t["columns"]}
    assert p["kind"] == "table" and t["rows"] == 6
    assert cols["gpu"]["distinct"] == ["A100", "H100"]
    assert "distinct" in cols["id"] and cols["id"]["distinct"][0] == "id0"
    assert cols["note"]["nulls"] == 5 and cols["note"]["distinct"] == ["first"]
    assert (cols["cost"]["min"], cols["cost"]["max"]) == (0.0, 7.5) and "distinct" not in cols["cost"]
    assert cols["day"]["is_date"] and t["date_coverage"] == {"column": "day", "min": "2024-01-10", "max": "2024-03-15"}
    assert p["date_coverage"] == {"min": "2024-01-10", "max": "2024-03-15", "columns": ["usage.day"]}
    assert len(t["samples"]) == 3 and "_rid" not in t["samples"][0]


def test_high_cardinality_text_has_no_distinct(tmp_path):
    s = Store.create(tmp_path / "i")
    f = tmp_path / "a.csv"
    f.write_text("x")
    sid = s.add_source("a.csv", f, "csv", "tabular")
    s.add_table(sid, None, "csv", [ColumnSpec("k", "TEXT")], [(f"v{i}",) for i in range(31)])
    c = profile_source(s, sid)["tables"]["a"]["columns"][0]
    assert "distinct" not in c and "date_coverage" not in profile_source(s, sid)


def test_profile_document(store):
    p = profile_source(store, "memo_md")
    assert p["kind"] == "document" and p["tables"] == {}
    assert p["document"] == {"title": "GPU memo", "sections": ["Intro", "Rules"], "pages": 2, "chunks": 2,
                             "text_chunks": 2, "chars": 15, "excerpt": "Intro text Rules"}  # fmt: skip


def test_write_card_validates_examples(store):
    card = write_card(store, "usage_csv", client([card_json()]), Tracer.null())
    assert card.short == "GPU usage by day and cost."
    assert "SELECT SUM(cost) FROM usage" in card.body
    assert "nope" not in card.body and "none" not in card.body
    assert "cost is in USD" in card.body and "values: A100, H100" in card.body
    assert "`cost` REAL [USD]" in card.body and "Date coverage" in card.body
    assert store.get_card("usage_csv").profile["card"]["fallback"] is False


def test_request_is_planner_json_no_thinking(store):
    t = FakeTransport([card_json()])
    write_card(store, "usage_csv", LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=t), Tracer.null())
    payload = t.calls[0]
    assert payload["response_format"]["type"] == "json_schema" and payload["temperature"] == 0
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["max_tokens"] == 2048 and payload["model"] == "omni-answer"  # cards.max_tokens, cards.role


def test_card_role_max_tokens_and_thinking_are_configuration(store):
    t = FakeTransport([card_json()])
    config = load_config(FIXTURE_CONFIG, ["cards.role=verifier_text", "cards.max_tokens=512", "cards.thinking=null"])
    write_card(store, "usage_csv", LLMClient(config, Tracer.null(), transport=t), Tracer.null())
    assert t.calls[0]["model"] == "standard" and t.calls[0]["max_tokens"] == 512
    assert "chat_template_kwargs" not in t.calls[0]


def test_card_reply_cut_at_max_tokens_gives_the_fallback_card(store):
    cut = card_json()
    cut["choices"][0]["finish_reason"] = "length"
    cut["choices"][0]["message"]["content"] = cut["choices"][0]["message"]["content"][:40]
    card = write_card(store, "usage_csv", client([cut]), Tracer.null())
    assert card.profile["card"]["fallback"] is True and "cards.max_tokens=2048" in card.profile["card"]["warning"]


def test_short_truncated_to_30_words(store):
    long = " ".join(["w"] * 50)
    card = write_card(store, "usage_csv", client([card_json(short=long, example_queries=[])]), Tracer.null())
    assert len(card.short.rstrip("…").split()) == 30


@pytest.mark.parametrize("response", [fake_error(400, "boom"), fake_text("not json"), fake_text('{"short": ""}')])
def test_fallback_card(store, response):
    card = write_card(store, "usage_csv", client([response]), Tracer.null())
    assert card.short.startswith("Tables from usage_csv: usage (6 rows)")
    assert "5 NULL" in card.body and "Example queries" not in card.body
    assert card.profile["card"]["fallback"] is True


def test_build_cards_and_prompt_listing(store):
    cards = build_cards(store, client([card_json(), fake_error(400, "x")]), Tracer.null())
    assert [c.source_id for c in cards] == ["memo_md", "usage_csv"]
    only = build_cards(store, client([card_json()]), Tracer.null(), only=["usage_csv"])
    assert [c.source_id for c in only] == ["usage_csv"]
    lines = cards_for_prompt(store).splitlines()
    assert len(lines) == 2
    assert lines[1] == "- usage_csv [table]: GPU usage by day and cost. (dates: 2024-01-10 .. 2024-03-15)"
    assert lines[0].startswith("- memo_md [document]: ") and "dates" not in lines[0]


def evidence_count(store):
    return store._omni().execute("SELECT COUNT(*) FROM evidence").fetchone()[0]


def test_card_building_registers_no_evidence(store):
    write_card(store, "usage_csv", client([card_json()]), Tracer.null())
    assert evidence_count(store) == 0


def test_run_sql_register_false_writes_nothing(store):
    res = run_sql(store, "SELECT COUNT(*) FROM usage", register=False)
    assert res.error is None and res.evidence_ids == [] and "evidence:" not in res.content
    assert res.data["row_count"] == 1 and evidence_count(store) == 0
    assert run_sql(store, "SELECT COUNT(*) FROM usage").evidence_ids


@pytest.mark.parametrize(
    "values, is_date",
    [
        (["2024-01-05", "2024-02-10T10:00:00Z", "2024-03-01 12:30:00", None], True),
        (["2024-01-05", "2024-1x-garbage"], False),
        (["2024-09-01", "2024-09 bananas"], False),
        (["2024-09-01", "2024-09-01 bananas"], False),
        (["2024-13-45", "2024-01-01"], False),
        (["2024-02-30"], False),
    ],
)
def test_strict_date_detection(tmp_path, values, is_date):
    s = Store.create(tmp_path / "i")
    f = tmp_path / "a.csv"
    f.write_text("x")
    sid = s.add_source("a.csv", f, "csv", "tabular")
    s.add_table(sid, None, "csv", [ColumnSpec("d", "TEXT")], [(v,) for v in values])
    p = profile_source(s, sid)
    assert ("date_coverage" in p) is is_date
    assert p["tables"]["a"]["columns"][0].get("is_date", False) is is_date


def test_config_error_gives_fallback_with_warning(store, monkeypatch):
    monkeypatch.delenv("CS2680_API_KEY")
    monkeypatch.delenv("OMNIRAG_LOCAL_KEY")
    card = write_card(store, "usage_csv", client([card_json()]), Tracer.null())
    assert card.profile["card"]["fallback"] is True
    assert "card written without the model" in card.profile["card"]["warning"]
    assert card.short.startswith("Tables from usage_csv")


def test_budget_exceeded_propagates(store):
    cfg = load_config(FIXTURE_CONFIG, overrides=["mode=api"])
    c = LLMClient(cfg, Tracer.null(), cost_meter=CostMeter(0.0), transport=FakeTransport([card_json()]))
    with pytest.raises(BudgetExceeded):
        write_card(store, "usage_csv", c, Tracer.null())
    assert store.get_card("usage_csv") is None


def test_prompt_is_bounded_for_wide_table(tmp_path):
    s = Store.create(tmp_path / "i")
    f = tmp_path / "wide.csv"
    f.write_text("x")
    sid = s.add_source("wide.csv", f, "csv", "tabular")
    cols = [ColumnSpec(f"c{i}", "TEXT") for i in range(200)]
    s.add_table(sid, None, "csv", cols, [tuple("v" * 500 for _ in cols) for _ in range(10)])
    t = FakeTransport([card_json(example_queries=[], short="w " * 200)])
    llm = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=t)
    card = write_card(s, sid, llm, Tracer.null())
    sent = json.loads(t.calls[0]["messages"][1]["content"])["tables"]["wide"]
    assert len(sent["columns"]) == 40 and sent["note"] == "160 more columns omitted"
    assert len(sent["samples"]) == 3 and all(len(r) == 40 for r in sent["samples"])
    assert len(t.calls[0]["messages"][1]["content"]) < 40_000
    assert len(card.short) <= 240 and len(card.short.rstrip("…").split()) <= 30


# --- parallel card building (limits.card_concurrency) ------------------------------------------------------------
N_SOURCES = 6


@pytest.fixture
def many(tmp_path):
    s = Store.create(tmp_path / "index")
    for i in range(N_SOURCES):
        f = tmp_path / f"doc{i}.md"
        f.write_text("x")
        sid = s.add_source(f"doc{i}.md", f, "markdown", "markdown", title=f"Doc {i}")
        s.add_chunks(sid, [ChunkSpec(f"text of document {i}", page=1, section="S")])
    return s


def parallel_client(script, tracer=None, concurrency=3):
    cfg = load_config(FIXTURE_CONFIG, overrides=[f"limits.card_concurrency={concurrency}"])
    return LLMClient(cfg, tracer or Tracer.null(), transport=FakeTransport(script))


def title_of(payload):
    return json.loads(payload["messages"][-1]["content"])["title"]


def test_card_concurrency_setting_is_in_both_configs():
    assert load_config(FIXTURE_CONFIG).limits["card_concurrency"] == 1
    assert load_config().limits["card_concurrency"] == 4


def test_parallel_cards_keep_source_order_and_respect_the_bound(many):
    import threading
    import time

    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    def respond(endpoint, payload):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.05 * (N_SOURCES - int(title_of(payload).split()[-1])))  # earlier sources finish last
        with lock:
            state["active"] -= 1
        return fake_text(json.dumps({"short": f"card for {title_of(payload)}", "caveats": [], "example_queries": []}))

    cards = build_cards(many, parallel_client(respond, concurrency=3), Tracer.null())
    assert [c.source_id for c in cards] == [f"doc{i}_md" for i in range(N_SOURCES)]
    assert [c.short for c in cards] == [f"card for Doc {i}" for i in range(N_SOURCES)]
    assert all(many.get_card(c.source_id).short == c.short for c in cards)
    assert 1 < state["peak"] <= 3
    assert [c.source_id for c in build_cards(many, parallel_client(respond), Tracer.null(), only=["doc4_md", "doc1_md"])] == [
        "doc1_md", "doc4_md"
    ]  # fmt: skip
    state["peak"] = 0
    build_cards(many, parallel_client(respond, concurrency=3), Tracer.null(), concurrency=1)  # explicit argument wins
    assert state["peak"] == 1


def test_parallel_cards_one_failed_model_call_gives_a_fallback_and_keeps_the_others(many):
    def respond(endpoint, payload):
        if title_of(payload) == "Doc 2":
            return fake_error(400, "boom")
        return fake_text(json.dumps({"short": f"card for {title_of(payload)}", "caveats": [], "example_queries": []}))

    cards = build_cards(many, parallel_client(respond), Tracer.null())
    assert len(cards) == N_SOURCES
    flags = {c.source_id: c.profile["card"]["fallback"] for c in cards}
    assert [s for s, fb in flags.items() if fb] == ["doc2_md"]
    assert all(many.get_card(f"doc{i}_md") is not None for i in range(N_SOURCES))


def test_parallel_cards_unexpected_error_loses_no_finished_card(many, monkeypatch):
    from omnirag.ingest import cards as cards_mod

    real = cards_mod.profile_source

    def flaky(store, source_id, *args, **kwargs):
        if source_id == "doc1_md":
            raise RuntimeError("profile exploded")
        return real(store, source_id, *args, **kwargs)

    monkeypatch.setattr(cards_mod, "profile_source", flaky)
    respond = lambda e, p: fake_text(json.dumps({"short": "ok", "caveats": [], "example_queries": []}))
    with pytest.raises(RuntimeError, match="profile exploded"):
        build_cards(many, parallel_client(respond, concurrency=2), Tracer.null())
    assert many.get_card("doc0_md") is not None  # started before the failure: finished and stored


def test_parallel_cards_budget_exceeded_propagates_and_stops_new_cards(many):
    cfg = load_config(FIXTURE_CONFIG, overrides=["mode=api", "limits.card_concurrency=2"])
    c = LLMClient(cfg, Tracer.null(), cost_meter=CostMeter(0.0), transport=FakeTransport([card_json()] * N_SOURCES))
    with pytest.raises(BudgetExceeded):
        build_cards(many, c, Tracer.null())
    assert many.list_cards() == []


def test_parallel_cards_spans_keep_the_callers_span_as_parent(many, tmp_path):
    tracer = Tracer(tmp_path / "run", "r1", keep_records=True)
    respond = lambda e, p: fake_text(json.dumps({"short": "ok", "caveats": [], "example_queries": []}))
    with tracer.span("ingest", "step", name="cards") as outer:
        build_cards(many, parallel_client(respond, tracer, concurrency=3), tracer)
    records = tracer.records()
    parent = next(r for r in records if r["component"] == "ingest")["span_id"]
    writes = [r for r in records if r["component"] == "cards" and r.get("name") == "write_card"]
    assert len(writes) == N_SOURCES and {r["parent_id"] for r in writes} == {parent}
    llm_spans = [r for r in records if r["kind"] == "llm" and r["component"] == "cards"]
    write_ids = {r["span_id"] for r in writes}
    assert len(llm_spans) == N_SOURCES and {r["parent_id"] for r in llm_spans} <= write_ids
    assert outer is not None


# --- text-only and degraded sources ---

TEXT = "BEGIN record one\n  name: Ada  \n" + "filler line of text " * 200


@pytest.fixture
def text_store(tmp_path):
    s = Store.create(tmp_path / "tindex")
    f = tmp_path / "vendors.txt"
    f.write_text("x")
    sid = s.add_source("vendors.txt", f, "text", "text", title="vendors.txt")
    s.add_chunks(sid, [ChunkSpec(TEXT[:2000]), ChunkSpec(TEXT[2000:])])
    return s, sid


def test_text_only_source_prompt_has_bounded_excerpt(text_store):
    s, sid = text_store
    t = FakeTransport([card_json(short="Vendor records with names.", example_queries=[])])
    card = write_card(s, sid, LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=t), Tracer.null())
    user = json.loads(t.calls[0]["messages"][1]["content"])
    ex = user["document"]["excerpt"]
    assert (
        ex.startswith("BEGIN record one name: Ada filler")
        and len(ex) == 1200
        and user["document"]["chars"] == len(TEXT)
    )
    assert "never empty" in t.calls[0]["messages"][0]["content"] and "degraded" not in user
    assert card.short == "Vendor records with names."
    assert "BEGIN record one" not in card.body  # the excerpt is prompt-only
    assert f"Stored text: 2 text chunks, about {len(TEXT)} characters; search or read_source it." in card.body


def test_excerpt_is_configurable_and_can_be_off(text_store):
    s, sid = text_store
    assert len(profile_source(s, sid, 50)["document"]["excerpt"]) == 50
    assert "excerpt" not in profile_source(s, sid, 0)["document"]


def test_empty_claim_is_replaced_by_fallback_short(text_store):
    s, sid = text_store
    bad = "Empty vendors.vcf document with no tables. Cannot answer any questions as no data is available."
    card = write_card(s, sid, client([card_json(short=bad, example_queries=[])]), Tracer.null())
    assert card.short == "Document " + sid + ": vendors.txt."
    assert "empty" not in card.short.lower() and card.profile["card"]["fallback"] is False


def test_degraded_note_in_prompt_and_body(text_store):
    s, sid = text_store
    from omnirag.ingest import degraded

    degraded.mark(s, sid, degraded.PARSERGEN, degraded.CHECKS_FAILED)
    t = FakeTransport([card_json(short="Vendor records.", example_queries=[])])
    card = write_card(s, sid, LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=t), Tracer.null())
    user = json.loads(t.calls[0]["messages"][1]["content"])
    assert user["degraded"] == "parsergen: checks_failed"
    assert "stored as plain text" in t.calls[0]["messages"][0]["content"]
    assert "Stored as plain text, not tables (degraded: parsergen: checks_failed)." in card.body


def test_table_source_prompt_has_no_excerpt(store):
    t = FakeTransport([card_json()])
    write_card(store, "usage_csv", LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=t), Tracer.null())
    assert (
        "excerpt" not in t.calls[0]["messages"][1]["content"]
        and "never empty" not in t.calls[0]["messages"][0]["content"]
    )


def test_cards_excerpt_setting_in_fingerprint():
    from omnirag.ingest.fingerprint import ingest_fingerprint

    a = load_config(FIXTURE_CONFIG)
    b = load_config(FIXTURE_CONFIG, ["cards.doc_excerpt_chars=0"])
    assert ingest_fingerprint(a) != ingest_fingerprint(b)


def test_degraded_note_absent_when_not_degraded(text_store):
    s, sid = text_store
    t = FakeTransport([card_json(short="Vendor records.", example_queries=[])])
    card = write_card(s, sid, LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=t), Tracer.null())
    assert "degraded" not in t.calls[0]["messages"][1]["content"]
    assert "plain text" not in t.calls[0]["messages"][0]["content"] and "Stored as plain text" not in card.body


def test_guard_keeps_legitimate_lines(text_store, store):
    line = "Nothing-to-report incidents log with empty-cart events and orders with no records before 2020."
    s, sid = text_store
    assert write_card(s, sid, client([card_json(short=line, example_queries=[])]), Tracer.null()).short == line
    mixed = write_card(store, "usage_csv", client([card_json(short="Empty source with no data.")]), Tracer.null())
    assert mixed.short == "Empty source with no data."  # guard is not applied to a source with tables


def test_stored_text_excludes_table_renderings(tmp_path):
    s = Store.create(tmp_path / "m")
    f = tmp_path / "m.txt"
    f.write_text("x")
    sid = s.add_source("m.txt", f, "text", "text", title="m")
    s.add_chunks(sid, [ChunkSpec("abcde"), ChunkSpec("| a | b |", kind="table_text")])
    d = profile_source(s, sid)["document"]
    assert (d["text_chunks"], d["chars"], d["excerpt"]) == (1, 5, "abcde")
