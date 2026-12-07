"""Freeze-9 F1: date coverage only from record date columns; incidental dates of a prose document's tables never make
a question about the document's own period "out of range" (FinLong CAT 2023: a signature date 2024-02-16 as the
report's whole coverage)."""

from __future__ import annotations

import pytest

from omnirag.agent import build_tools
from omnirag.agent.reflect import reflect
from omnirag.ingest.cards import cards_for_prompt
from omnirag.pipeline import BASE_TOOLS
from tests.test_reflect import draft, make, verdict

REPORT = """# Annual report 2023

## Results

Revenue in 2023 was $67.1 billion, up from $59.4 billion in 2022. Operating profit rose to $12.9 billion.

## Signatures

| Date | Name | Title |
| --- | --- | --- |
| February 16, 2024 | D. Umpleby | Chief Executive Officer |
| February 16, 2024 | A. Bonfield | Chief Financial Officer |
| February 16, 2024 | W. Schaupp | Chief Accounting Officer |
"""


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


def _setup(tmp_path, overrides=(), extra: dict | None = None):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "CAT_2023_annual_report.md").write_text(REPORT)
    for name, text in (extra or {}).items():
        (corpus / name).write_text(text)
    rag, router = make(tmp_path, tmp_path / "index", overrides)
    rag.ingest(corpus)
    ctx = rag.new_context()
    build_tools(ctx, set(BASE_TOOLS))
    return ctx, router


def _report(ctx):
    sid = next(s.source_id for s in ctx.store.list_sources() if s.relpath.startswith("CAT_"))
    chunk = next(c.chunk_id for c in ctx.store.iter_chunks(sid) if c.kind == "text" and "Revenue" in c.text)
    return sid, chunk


def test_signature_dates_are_incidental_and_do_not_abstain(tmp_path):
    ctx, router = _setup(tmp_path)
    sid, chunk = _report(ctx)
    card = ctx.store.get_card(sid)
    (table,) = card.profile["tables"].values()
    assert table["date_coverage"]["incidental"] and "date_coverage" not in card.profile
    assert "(dates:" not in next(ln for ln in cards_for_prompt(ctx.store).splitlines() if ln.startswith(f"- {sid}"))
    assert "incidental dates of a document table" in card.body
    router.queues["reflect"].append(verdict(True))
    s = reflect("What was the company's revenue in 2023?", draft(f"Revenue was $67.1 billion [{chunk}]."), ctx)
    assert not any(h.rule == "out_of_range" for h in s.rule_hits) and s.sufficient


def test_control_reproduces_the_freeze8_abstention(tmp_path):
    ctx, _ = _setup(tmp_path, ["ingest.record_dates=false"])
    sid, chunk = _report(ctx)
    assert ctx.store.get_card(sid).profile["date_coverage"]["min"] == "2024-02-16"
    s = reflect("What was the company's revenue in 2023?", draft(f"Revenue was $67.1 billion [{chunk}]."), ctx)
    assert s.decided_by == "rules" and s.reason_code == "out_of_range"


def _ledger_md(year: int, n: int = 24) -> str:
    rows = "\n".join(f"| {year}-{1 + i % 12:02d}-{1 + i:02d} | item {i} | {10 + i} |" for i in range(n))
    return f"# Ledger notes\n\nThe ledger of the year.\n\n| Date | Item | Amount |\n| --- | --- | --- |\n{rows}\n"


def test_record_table_in_a_document_gives_uncertain_coverage_that_never_decides(tmp_path):
    ctx, router = _setup(tmp_path, extra={"ledger.md": _ledger_md(2021)})
    lid = next(s.source_id for s in ctx.store.list_sources() if s.relpath == "ledger.md")
    prof = ctx.store.get_card(lid).profile
    assert prof["date_coverage"]["uncertain"] and prof["date_coverage"]["min"].startswith("2021")
    assert "from a document table" in cards_for_prompt(ctx.store)
    chunk = next(c.chunk_id for c in ctx.store.iter_chunks(lid) if c.kind == "text")
    router.queues["reflect"].append(verdict(True))
    s = reflect("What did the ledger record in 2019?", draft(f"Items were recorded [{chunk}]."), ctx)
    assert s.decided_by != "rules"


def test_tabular_sources_keep_their_coverage(tmp_path):
    ctx, _ = _setup(tmp_path, extra={"runs.csv": "project,date,cost\nspeech,2024-06-03,4000.0\nspeech,2024-07-15,1.0\n"})
    rid = next(s.source_id for s in ctx.store.list_sources() if s.relpath == "runs.csv")
    cov = ctx.store.get_card(rid).profile["date_coverage"]
    assert (cov["min"], cov["max"]) == ("2024-06-03", "2024-07-15") and "uncertain" not in cov
