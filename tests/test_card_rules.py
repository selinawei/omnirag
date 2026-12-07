"""Table semantics documented outside the table reach the source card (F4): title rows kept as a note, corpus
sentences naming a table or column copied into the caveats, a caveat on two-valued flag columns."""

import copy
import json
import sqlite3

import pytest

from omnirag.config import load_config
from omnirag.ingest.cards import documented_rules, identifier_names, profile_source, table_prefixes
from omnirag.ingest.fingerprint import ingest_fingerprint
from omnirag.llm import FakeTransport, fake_text
from omnirag.pipeline import OmniRAG
from omnirag.store import ChunkSpec, ColumnSpec, Store
from tests.conftest import FIXTURE_CONFIG

CARD = {"short": "A source.", "caveats": ["model caveat"], "example_queries": []}
RULE = "Rows with void = 1 are cancelled entries and are never summed."


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    conn = sqlite3.connect(root / "ledger.db")
    conn.execute("CREATE TABLE entries (entry_id TEXT, account_code TEXT, amount_cents INTEGER, void INTEGER, "
                 "posted_on TEXT, archived INTEGER)")  # fmt: skip
    conn.executemany("INSERT INTO entries VALUES (?,?,?,?,?,?)",
                     [(f"E{i}", "A1" if i % 2 else "B2", 100 * i, int(i == 3), f"2025-01-0{i + 1}", int(i == 1))
                      for i in range(5)])  # fmt: skip
    conn.commit()
    conn.close()
    (root / "guide.md").write_text(
        "# Ledger database\n\n"
        "The ledger has these tables:\n\n"
        "- `entries`: entry_id, account_code, amount_cents, void, posted_on.\n\n"  # a schema listing: skipped
        f"{RULE} Amounts in amount_cents are in cents, not in currency units.\n\n"
        "Each void entry was recorded twice by the old till.\n\n"  # a plain word outside code context: no match
        "The full export is in exports/region_totals.csv and is updated weekly.\n\n"  # a file reference: no match
        "Region totals are keyed by region_name.\n"  # a parser-made name (header "Region name"): no match
    )
    (root / "region_totals.csv").write_text("Region name,Total\nNorth,10\nSouth,12\n")
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Plan"
    ws.append(["Spend (EUR k)", None, None])
    ws.append(["Team", "H1", "H2"])
    ws.append(["Alpha", 1.5, 2.0])
    ws.append(["Beta", 3.0, 0.5])
    wb.save(root / "spend.xlsx")
    return root


class Model:
    def __init__(self):
        self.card_calls: list[dict] = []
        self.transport = FakeTransport(self._respond)

    def _respond(self, endpoint, payload):
        self.card_calls.append(copy.deepcopy(payload))
        return fake_text(json.dumps(CARD))


def ingest(tmp_path, corpus, overrides=()):
    model = Model()
    config = load_config(FIXTURE_CONFIG, ["components.parsergen=false", *overrides])
    rag = OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)
    rag.ingest(corpus)
    return rag.store, model


def test_a_documented_rule_naming_a_column_reaches_the_card_with_its_chunk_id(tmp_path, corpus):
    store, model = ingest(tmp_path, corpus)
    card = store.get_card("ledger_db")
    rules = card.profile["doc_rules"]
    assert [r["text"] for r in rules] == [RULE, "Amounts in amount_cents are in cents, not in currency units."]
    assert rules[0]["names"] == ["void"] and rules[0]["relpath"] == "guide.md"
    assert rules[0]["evidence_id"].startswith("chunk:guide_md:c")
    # caveats: the documented rules (a condition first), the flag caveat of the undocumented flag (`void` is named by
    # a copied rule, so it gets none), then the model's
    caveats = card.profile["card"]["caveats"]
    assert caveats[0] == f'Documented in guide.md ({rules[0]["evidence_id"]}), on `void`: "{RULE}"'
    assert "on `amount_cents`" in caveats[1]
    assert caveats[2] == (
        "`ledger__entries.archived`: binary flag - check the documentation for row-exclusion rules; filter on it only "
        "if a document states such a rule."
    )
    assert caveats[3] == "model caveat" and RULE in card.body and "## Caveats" in card.body
    assert not any("entry_id" in c or "recorded twice" in c for c in caveats)  # listing and prose skipped
    # the model writing the card sees the rules too
    prompt = next(p for p in model.card_calls if "ledger_db" in p["messages"][1]["content"])
    assert RULE in prompt["messages"][1]["content"]


def test_title_rows_above_the_header_are_a_note_on_the_card(tmp_path, corpus):
    store, model = ingest(tmp_path, corpus)
    assert store.get_source("spend_xlsx").meta["table_notes"] == {"spend.xlsx:Plan": "Spend (EUR k)"}
    card = store.get_card("spend_xlsx")
    assert card.profile["tables"]["spend"]["notes"] == "Spend (EUR k)"
    assert "Notes (title rows above the header): Spend (EUR k)" in card.body
    prompt = next(p for p in model.card_calls if "spend_xlsx" in p["messages"][1]["content"])
    assert '"notes": "Spend (EUR k)"' in prompt["messages"][1]["content"]


def test_parser_made_names_and_file_references_do_not_match(tmp_path, corpus):
    store, _ = ingest(tmp_path, corpus)
    region = store.get_card("region_totals_csv")
    assert "doc_rules" not in region.profile  # region_name is the parser's name for "Region name"
    # "Total" was already its name: a plain word, matched only in code context; the file reference does not count
    assert identifier_names(region.profile) == {"region_totals": "snake", "total": "plain"}
    assert not any("binary flag" in c for c in region.profile["card"]["caveats"])


def test_doc_rules_and_flag_caveats_are_configuration(tmp_path, corpus):
    store, _ = ingest(tmp_path, corpus, ["cards.max_doc_rules=0", "cards.flag_caveats=false"])
    card = store.get_card("ledger_db")
    assert "doc_rules" not in card.profile and card.profile["card"]["caveats"] == ["model caveat"]
    profile = profile_source(store, "ledger_db")
    assert len(documented_rules(store, profile, 1, 300, 0.3)) == 1  # max_rules caps the list
    assert documented_rules(store, profile, 5, 20, 0.3)[0]["text"] == RULE[:19] + "…"  # doc_rule_chars cuts
    # listing share 5%: the amount_cents sentence (1 identifier in 10 words) is a listing; the void rule has no
    # snake_case or backticked identifier
    assert [r["names"] for r in documented_rules(store, profile, 5, 300, 0.05)] == [["void"]]
    assert len(documented_rules(store, profile, 5, 300, 0.05, listing_min_words=20)) == 3  # all short: no listings


def test_flag_caveat_only_with_document_text_and_without_a_copied_rule(tmp_path, corpus):
    store, _ = ingest(tmp_path, corpus, ["cards.max_doc_rules=0"])  # no copied rule names `void` now
    flags = [c for c in store.get_card("ledger_db").profile["card"]["caveats"] if "binary flag" in c]
    assert flags == [
        (
            "`ledger__entries.void`, `ledger__entries.archived`: binary flags - check the documentation for "
            "row-exclusion rules; filter on them only if a document states such a rule."
        )
    ]
    only_db = tmp_path / "only_db"
    only_db.mkdir()
    (only_db / "ledger.db").write_bytes((corpus / "ledger.db").read_bytes())
    store, _ = ingest(tmp_path / "second", only_db)  # no document text: nothing to check, no flag caveat
    assert not any("binary flag" in c for c in store.get_card("ledger_db").profile["card"]["caveats"])


def test_qualified_names_need_the_sources_own_table_and_short_rules_are_not_listings(tmp_path):
    store = Store.create(tmp_path / "index")
    f = tmp_path / "ledger.csv"
    f.write_text("x")
    sid = store.add_source("ledger.csv", f, "csv", "tabular")
    cols = [ColumnSpec(n, "TEXT") for n in ("total", "revenue", "status", "client_id", "district_id")]
    cols += [ColumnSpec(n, "INTEGER") for n in ("amount_cents", "amount_usd")]
    store.add_table(sid, None, "ledger.csv", cols, [("1", "2", "open", "c1", "d1", 5, 6)])
    g = tmp_path / "notes.md"
    g.write_text("y")
    did = store.add_source("notes.md", g, "markdown", "markdown")
    store.add_chunks(did, [ChunkSpec(
        "The fund grew to 4 billion.Total assets are reported yearly.\n"  # a sentence break without a space
        "See Note 3.Revenue is recognised on delivery.\n"
        "Visit www.status.com for outages.\n"
        "Sum amount_cents, never amount_usd.\n"  # short: never a listing
        "The client_id is unique per client and links to district_id.\n"  # 2 identifiers in 10 words
        "Rows where ledger.status is closed are archived.\n"  # qualified by the source's own table name
        "Rows where Ledger.status is open are kept.\n"  # the table prefix is case-sensitive
    )])  # fmt: skip
    profile = profile_source(store, sid)
    assert table_prefixes(profile) == ["ledger"]
    texts = [r["text"] for r in documented_rules(store, profile, 10, 300, 0.3)]
    assert sorted(texts) == sorted([
        "Sum amount_cents, never amount_usd.",
        "The client_id is unique per client and links to district_id.",
        "Rows where ledger.status is closed are archived.",
    ])  # fmt: skip


def test_card_rule_settings_are_in_both_configs_and_in_the_ingestion_fingerprint():
    for cfg in (load_config(), load_config(FIXTURE_CONFIG)):
        c = cfg.cards
        assert (c.max_doc_rules, c.doc_rule_chars, c.doc_rule_listing_share, c.doc_rule_listing_min_words,
                c.flag_caveats) == (5, 300, 0.3, 6, True)  # fmt: skip
    base = ingest_fingerprint(load_config(FIXTURE_CONFIG))
    for override in ("cards.max_doc_rules=3", "cards.doc_rule_chars=200", "cards.doc_rule_listing_share=0.5",
                     "cards.doc_rule_listing_min_words=4", "cards.flag_caveats=false"):  # fmt: skip
        assert ingest_fingerprint(load_config(FIXTURE_CONFIG, [override])) != base, override
