"""Task 26: continuous update and version comparison (omnirag/versions.py, omnirag/ingest/watch.py)."""

import copy
import json
import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

from omnirag import cli
from omnirag.agent.prompts import VERSIONS_RULE, system_prompt
from omnirag.agent.tools import execute
from omnirag.config import ConfigError, VersionSettings, load_config
from omnirag.ingest.cards import cards_for_prompt
from omnirag.ingest.fingerprint import ingest_fingerprint, ingest_settings
from omnirag.ingest.pipeline import FileReport, IngestReport
from omnirag.ingest.watch import Watcher, snapshot, watch_ingest_fn
from omnirag.llm import FakeTransport, fake_text
from omnirag.pipeline import OmniRAG
from omnirag.server import create_app
from omnirag.store import Store
from omnirag.store.schema import Chunk, ColumnSpec
from omnirag.versions import diff_paragraphs, paragraphs, prompt_text
from tests.conftest import FIXTURE_CONFIG

AGENT_ONLY = ["components.verification=false", "components.reflection=false"]
CARD = {"short": "A file of the test corpus", "caveats": ["test caveat"], "example_queries": []}

V1_MD = """# Policy

The GPU budget is reviewed every quarter by the finance team.

Unchanged paragraph about the zebra migration that nobody edits.

Old rule: interns may not book H100 time.
"""
V2_MD = """# Policy

The GPU budget is reviewed every month by the finance team.

Unchanged paragraph about the zebra migration that nobody edits.

New rule: on-call engineers get priority on the A100 queue.
"""
V1_CSV = "run_id,gpu,cost\nr1,H100,10.5\nr2,A100,7.0\nr3,V100,3.0\n"
V2_CSV = "run_id,gpu,cost\nr1,H100,12.0\nr2,A100,7.0\nr4,L4,1.5\n"


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


class Model:
    """Card calls get CARD (their user messages are kept); agent calls follow `script`."""

    def __init__(self, *script):
        self.script = list(script)
        self.transport = FakeTransport(self._respond)
        self.card_prompts: list[str] = []
        self.agent_calls: list[dict] = []

    def _respond(self, endpoint, payload):
        if "response_format" in payload:
            self.card_prompts.append(payload["messages"][-1]["content"])
            return fake_text(json.dumps(CARD))
        self.agent_calls.append(copy.deepcopy(payload))
        r = self.script.pop(0)
        return r(payload) if callable(r) else r

    def embedded(self) -> list[str]:
        return [t for call in self.transport.embed_calls for t in call["input"]]


def make_rag(tmp_path, model, overrides=()):
    config = load_config(FIXTURE_CONFIG, [*AGENT_ONLY, *overrides])
    return OmniRAG(config, tmp_path / "index", run_dir=tmp_path / "run", transport=model.transport)


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "policy.md").write_text(V1_MD)
    (root / "runs.csv").write_text(V1_CSV)
    (root / "other.md").write_text("# Other\n\nA file that never changes, about penguins.\n")
    return root


def tool_names(rag):
    ctx = rag.new_context()
    return [s.name for s in rag._tools(ctx)[1]], ctx


# --- diff units ------------------------------------------------------------------------------------------------
def test_paragraph_diff_added_removed_modified():
    old = [("alpha beta gamma delta", ["c:0"]), ("keep this line", ["c:0"]), ("removed entirely here", ["c:1"]),
           ("tail", ["c:1"])]  # fmt: skip
    new = [("alpha beta gamma DELTA", ["n:0"]), ("keep this line", ["n:0"]), ("brand new words", ["n:1"]),
           ("tail", ["n:1"])]  # fmt: skip
    changes = diff_paragraphs(old, new, 0.5)
    assert [(c["kind"], c["old_ids"], c["new_ids"]) for c in changes] == [
        ("modified", ["c:0"], ["n:0"]), ("removed", ["c:1"], []), ("added", [], ["n:1"]),
    ]  # fmt: skip
    assert changes[0]["old_text"] == "alpha beta gamma delta" and changes[0]["new_text"] == "alpha beta gamma DELTA"
    # a high rewrite ratio keeps dissimilar pairs apart
    assert {c["kind"] for c in diff_paragraphs(old, new, 0.99)} == {"removed", "added"}


def test_overlapping_windows_are_joined_back_into_paragraphs():
    words = [f"w{i}" for i in range(12)]
    text = " ".join(words[:6]) + "\n" + " ".join(words[6:])
    # windows of 8 tokens with overlap 3 (step 5): w0..w7, w5..w11
    c0 = Chunk(
        "chunk:s:c0", "s", 0, None, "A", "text", " ".join(words[:6]) + "\n" + " ".join(words[6:8]), 8, None, None
    )
    c1 = Chunk("chunk:s:c1", "s", 1, None, "A", "text", " ".join(words[5:6]) + "\n" + " ".join(words[6:12]), 7, None,
               None)  # fmt: skip
    paras = paragraphs([c0, c1], words=8, overlap=3)
    assert [p for p, _ in paras] == text.split("\n")
    assert paras[0][1] == ["chunk:s:c0", "chunk:s:c1"] and paras[1][1] == ["chunk:s:c0", "chunk:s:c1"]


# --- ingestion of versions ---------------------------------------------------------------------------------------
def test_changed_file_keeps_the_old_version_and_ids_resolve_after_v2_and_v3(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    store = rag.store
    v1_chunks = [c.chunk_id for c in store.iter_chunks("policy_md")]
    v1_row = "row:runs:3"
    old_text = {e: store.resolve(e).text for e in [*v1_chunks, v1_row, "sec:policy_md:0"]}

    (corpus / "policy.md").write_text(V2_MD)
    (corpus / "runs.csv").write_text(V2_CSV)
    report = {f.relpath: f for f in rag.ingest(corpus).files}
    assert (report["policy.md"].status, report["policy.md"].source_id, report["policy.md"].version) == (
        "updated",
        "policy_md_v2",
        2,
    )
    assert report["policy.md"].previous == "policy_md" and report["other.md"].status == "unchanged"
    v1 = store.get_source("policy_md")
    assert (v1.version, v1.current, v1.successor) == (1, False, "policy_md_v2") and v1.superseded_at
    assert [t.table_name for t in store.list_tables("runs_csv_v2")] == ["runs_v2"]
    assert store.get_rows("runs", [3])[0]["gpu"] == "V100"  # the archived table keeps its rows

    (corpus / "policy.md").write_text(V2_MD + "\nA third version adds this closing sentence.\n")
    rep3 = {f.relpath: f for f in rag.ingest(corpus).files}["policy.md"]
    assert (rep3.source_id, rep3.version) == ("policy_md_v3", 3)
    assert [s.source_id for s in store.versions_of("policy.md")] == ["policy_md", "policy_md_v2", "policy_md_v3"]
    for eid, text in old_text.items():  # every id returned before stays resolvable, with the same content
        assert store.resolve(eid).text == text
    assert store.get_version_diff("policy_md_v2", "policy_md_v3")["summary"]["text"]["added"] == 1


def test_text_and_table_diffs_are_stored_at_ingestion(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    (corpus / "policy.md").write_text(V2_MD)
    (corpus / "runs.csv").write_text(V2_CSV)
    rag.ingest(corpus)
    text = rag.store.get_version_diff("policy_md", "policy_md_v2")
    kinds = {c["kind"]: c for c in text["changes"]}
    assert text["summary"]["text"] == {"added": 1, "removed": 1, "modified": 1}
    assert "every month" in kinds["modified"]["new_text"] and "every quarter" in kinds["modified"]["old_text"]
    assert kinds["modified"]["old_ids"][0].startswith("chunk:policy_md:")
    assert kinds["modified"]["new_ids"][0].startswith("chunk:policy_md_v2:")
    assert "interns" in kinds["removed"]["old_text"] and "on-call" in kinds["added"]["new_text"]
    assert not any("zebra" in c["old_text"] + c["new_text"] for c in text["changes"])

    table = rag.store.get_version_diff("runs_csv", "runs_csv_v2")
    rows = {(c["kind"], c.get("key_value")): c for c in table["changes"] if c["unit"] == "row"}
    assert table["summary"]["rows"] == {"added": 1, "removed": 1, "modified": 1}
    assert table["summary"]["tables"][0]["key"] == "run_id"
    mod = rows[("modified", "r1")]
    assert mod["old_ids"] == ["row:runs:1"] and mod["new_ids"] == ["row:runs_v2:1"] and mod["columns"] == ["cost"]
    assert rows[("removed", "r3")]["old_ids"] == ["row:runs:3"] and rows[("added", "r4")]["new_ids"] == [
        "row:runs_v2:3"
    ]


def test_table_diff_falls_back_to_a_row_hash_without_a_key(tmp_path):
    corpus = tmp_path / "c"
    corpus.mkdir()
    (corpus / "t.csv").write_text("gpu,cost\nH100,10.5\nH100,10.5\nA100,7.0\n")  # no unique column
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    (corpus / "t.csv").write_text("gpu,cost\nH100,10.5\nA100,7.0\nL4,1.5\n")
    rag.ingest(corpus)
    diff = rag.store.get_version_diff("t_csv", "t_csv_v2")
    assert diff["summary"]["tables"][0]["key"] is None
    got = sorted((c["kind"], c["old_ids"], c["new_ids"]) for c in diff["changes"] if c["unit"] == "row")
    assert got == [("added", [], ["row:t_v2:3"]), ("removed", ["row:t:2"], [])]


def test_removed_file_is_archived_with_versions_and_deleted_without(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    (corpus / "other.md").unlink()
    (rep,) = [f for f in rag.ingest(corpus, removed=["other.md"]).files if f.status == "removed"]
    assert (rep.relpath, rep.source_id) == ("other.md", "other_md")
    src = rag.store.get_source("other_md")
    assert not src.current and src.successor is None
    assert rag.store.resolve("chunk:other_md:c0").text  # still resolvable
    assert "other_md [other.md, removed]: earlier versions: v1 (removed" in cards_for_prompt(rag.store, True)
    assert "other_md" not in cards_for_prompt(rag.store)  # sub-agents and verifiers: current sources only

    off = make_rag(tmp_path / "off", Model(), ["components.versions=false"])
    (corpus / "other.md").write_text("# Other\n\nBack again.\n")
    off.ingest(corpus)
    (corpus / "other.md").unlink()
    off.ingest(corpus, removed=["other.md"])
    with pytest.raises(KeyError):
        off.store.get_source("other_md")
    # a file missing from the directory but not named as removed is kept (several roots may share an index)
    (corpus / "runs.csv").unlink()
    assert {f.status for f in off.ingest(corpus).files} == {"unchanged"} and off.store.get_source("runs_csv").current


def test_versions_off_replaces_in_place(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model, ["components.versions=false"])
    rag.ingest(corpus)
    (corpus / "policy.md").write_text(V2_MD)
    rep = {f.relpath: f for f in rag.ingest(corpus).files}["policy.md"]
    assert (rep.status, rep.source_id, rep.version) == ("updated", "policy_md", 1)
    assert not rag.store.has_archived() and rag.store.list_tables("runs_csv")[0].table_name == "runs"


def test_failed_new_version_puts_the_previous_one_back(tmp_path, corpus, monkeypatch):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    (corpus / "policy.md").write_text(V2_MD)

    real = rag.store.add_chunks

    def boom(source_id, chunks):
        raise RuntimeError("disk full")

    monkeypatch.setattr(rag.store, "add_chunks", boom)
    rep = {f.relpath: f for f in rag.ingest(corpus).files}["policy.md"]
    assert rep.status == "failed"
    assert rag.store.get_source("policy_md").current and not rag.store.has_archived()
    monkeypatch.setattr(rag.store, "add_chunks", real)

    def no_source(*a, **kw):  # the new version's row itself cannot be written
        raise RuntimeError("database is locked")

    monkeypatch.setattr(rag.store, "add_source", no_source)
    rep = {f.relpath: f for f in rag.ingest(corpus).files}["policy.md"]
    assert rep.status == "failed" and rep.reason == "RuntimeError: database is locked"
    assert rag.store.get_source("policy_md").current and not rag.store.has_archived()  # never left without a current
    monkeypatch.undo()
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")
    assert {f.relpath: f for f in rag.ingest(corpus).files}["policy.md"].source_id == "policy_md_v2"
    assert not list((tmp_path / "index" / "retrieval").glob(".*.tmp"))  # index files were renamed into place


def test_a_changed_file_without_content_keeps_the_previous_version_current(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    (corpus / "policy.md").write_text("   \n\n")  # new content, but nothing to store
    rep = {f.relpath: f for f in rag.ingest(corpus).files}["policy.md"]
    assert rep.status == "skipped" and rep.reason == "no content extracted" and rep.previous is None
    assert rag.store.get_source("policy_md").current and not rag.store.has_archived()  # never left without a current
    assert "policy_md" in {s.source_id for s in rag.store.list_sources(archived=False)}
    (corpus / "policy.md").write_text(V2_MD)  # the next real content becomes version 2
    rep = {f.relpath: f for f in rag.ingest(corpus).files}["policy.md"]
    assert rep.status == "updated" and rep.source_id == "policy_md_v2" and rep.previous == "policy_md"
    assert rag.store.archived_source_ids() == {"policy_md"}


# --- index, routing and tools ------------------------------------------------------------------------------------
def test_incremental_index_embeds_only_changed_chunks(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    first = model.embedded()
    assert len(first) == len(rag.index.rows)
    rows_before = {r["chunk_id"]: i for i, r in enumerate(rag.index.rows)}
    emb_before = rag.index.embeddings.copy()

    (corpus / "policy.md").write_text(V2_MD)
    rag.ingest(corpus)
    added = model.embedded()[len(first) :]
    new_ids = {c.chunk_id for c in rag.store.iter_chunks("policy_md_v2")}
    assert len(added) == len(new_ids) and all("policy.md" in t for t in added)  # only the new version's chunks
    after = {r["chunk_id"]: i for i, r in enumerate(rag.index.rows)}
    assert set(after) == set(rows_before) | new_ids  # the archived chunks stay indexed
    for cid, i in rows_before.items():  # unchanged rows keep their vectors
        assert (rag.index.embeddings[after[cid]] == emb_before[i]).all()

    (corpus / "other.md").unlink()
    n = len(model.embedded())
    rag.ingest(corpus, removed=["other.md"])  # archiving changes no chunk: no embedding at all
    assert len(model.embedded()) == n


def test_default_search_excludes_earlier_versions_and_include_versions_adds_them(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    (corpus / "policy.md").write_text(V2_MD)
    rag.ingest(corpus)
    names, ctx = tool_names(rag)
    assert names == ["run_sql", "search", "read_source", "read_source_card", "calculate", "compare_versions",
                     "research"]  # fmt: skip
    hits = execute(ctx, "search", {"query": "interns may not book H100 time", "k": 10})
    assert not any(e.startswith("chunk:policy_md:") for e in hits.evidence_ids)
    both = execute(ctx, "search", {"query": "interns may not book H100 time", "k": 10, "include_versions": True})
    assert any(e.startswith("chunk:policy_md:") for e in both.evidence_ids)
    assert "[earlier version v1 (superseded" in both.content
    scoped = execute(ctx, "search", {"query": "rule", "sources": ["policy_md_v2"], "include_versions": "true"})
    assert {e.split(":")[1] for e in scoped.evidence_ids} <= {"policy_md", "policy_md_v2"}
    bad = execute(ctx, "search", {"query": "x", "sources": ["nope"]})
    assert "policy_md_v2" in bad.error and "policy_md," not in bad.error  # current ids listed only


def test_compare_versions_cites_both_versions_and_archived_tables_stay_queryable(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    (corpus / "runs.csv").write_text(V2_CSV)
    (corpus / "policy.md").write_text(V2_MD)
    rag.ingest(corpus)
    _, ctx = tool_names(rag)
    res = execute(ctx, "compare_versions", {"source": "runs_csv"})
    assert res.error is None and "v1 [runs_csv] -> v2 [runs_csv_v2]" in res.content
    assert "row:runs:1" in res.evidence_ids and "row:runs_v2:1" in res.evidence_ids
    assert "tables of v1 (query with run_sql): runs" in res.content
    by_path = execute(ctx, "compare_versions", {"source": "policy.md", "max_changes": 1})
    assert "chunk:policy_md:c0" in by_path.evidence_ids and "more change(s)" in by_path.content
    assert execute(ctx, "compare_versions", {"source": "other_md"}).error.startswith("other.md has a single")
    assert execute(ctx, "compare_versions", {"source": "runs_csv", "from_version": 5}).error
    for eid in res.evidence_ids:  # verification resolves them like any other id
        assert rag.store.resolve(eid).text
    sql = execute(ctx, "run_sql", {"query": "SELECT gpu FROM runs WHERE run_id = 'r3'"})
    assert sql.error is None and "V100" in sql.content
    assert sql.content.splitlines()[-1].startswith("note: `runs` is v1 (superseded ")
    assert sql.content.endswith("of runs.csv; the current table is `runs_v2` (v2)")
    current = execute(ctx, "run_sql", {"query": "SELECT gpu FROM runs_v2"})
    assert current.error is None and "note:" not in current.content
    err = execute(ctx, "run_sql", {"query": "SELECT * FROM nope"})
    assert "available tables: runs_v2" in err.error and "runs," not in err.error


def test_prompts_and_tools_are_unchanged_without_earlier_versions(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    off = OmniRAG(load_config(FIXTURE_CONFIG, [*AGENT_ONLY, "components.versions=false"]), tmp_path / "index",
                  run_dir=tmp_path / "run2", transport=model.transport)  # fmt: skip

    def surface(r):
        names, ctx = tool_names(r)
        specs = [(s.name, s.description, json.dumps(s.parameters, sort_keys=True)) for s in r._tools(ctx)[1]]
        return system_prompt(r.config, cards_for_prompt(r.store, "compare_versions" in names), set(names)), specs

    on_prompt, on_specs = surface(rag)
    assert (on_prompt, on_specs) == surface(off)
    assert "compare_versions" not in on_prompt and "include_versions" not in json.dumps(on_specs)
    assert [n for n, _, _ in on_specs] == ["run_sql", "search", "read_source", "read_source_card", "calculate",
                                           "research"]  # fmt: skip

    (corpus / "policy.md").write_text(V2_MD)
    rag.ingest(corpus)
    prompt, specs = surface(rag)
    assert VERSIONS_RULE in prompt and "compare_versions" in [n for n, _, _ in specs]
    assert "include_versions" in json.dumps(specs)
    assert "  earlier versions: v1 (superseded " in prompt and "use compare_versions or include_versions=true" in prompt
    assert "- policy_md_v2 [" in prompt and "- policy_md [" not in prompt
    assert prompt.replace(VERSIONS_RULE, "").count("compare_versions") == 1  # the one line under the file
    assert "compare_versions" not in surface(off)[0]  # the component off: no version tools, archived still hidden


def test_new_version_card_prompt_holds_the_diff_not_the_unchanged_text(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    assert any("zebra" in p for p in model.card_prompts)  # v1 cards see the profile with a bounded text excerpt
    n = len(model.card_prompts)
    (corpus / "policy.md").write_text(V2_MD)
    rag.ingest(corpus)
    (prompt,) = model.card_prompts[n:]
    body = json.loads(prompt)
    assert body["previous_card"]["short"] == CARD["short"]
    assert "every month" in body["changes"] and "on-call engineers" in body["changes"] and "interns" in body["changes"]
    assert "zebra" not in prompt and "Unchanged paragraph" not in prompt
    card = rag.store.get_card("policy_md_v2")
    assert "## Versions" in card.body and "Earlier versions: v1 (superseded " in card.body
    assert "Changes from v1 (source policy_md): paragraphs: 1 added, 1 removed, 1 modified" in card.body
    assert card.profile["versions"]["changes"]["text"]["modified"] == 1


def test_prompt_text_is_capped():
    diff = {"from_version": 1, "to_version": 2,
            "summary": {"text": {"added": 50, "removed": 0, "modified": 0}, "rows": {}, "tables": [], "changes": 50},
            "changes": [{"kind": "added", "unit": "text", "old_ids": [], "new_ids": [f"chunk:a:c{i}"], "old_text": "",
                         "new_text": "x" * 100} for i in range(50)]}  # fmt: skip
    out = prompt_text(diff, 600)
    assert len(out) <= 650 and "more changes not shown" in out and "chunk:" not in out


# --- watch -------------------------------------------------------------------------------------------------------
def test_watch_debounces_and_ingests_added_changed_and_removed_files(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    lines: list[str] = []
    calls: list[tuple] = []
    run = watch_ingest_fn(rag, corpus)

    def ingest_fn(paths, removed):
        calls.append((paths, removed))
        return run(paths, removed)

    w = Watcher(corpus, ingest_fn, log=lines.append, exclude=rag.index_dir)
    w.start()
    assert calls == [(None, [])] and sum("ingested" in line for line in lines) == 3
    assert w.poll() is None  # nothing changed

    (corpus / "new.md").write_text("# New\n\nA brand new note about walruses.\n")
    (corpus / "policy.md").write_text(V2_MD)
    assert w.poll() is None  # just changed: wait one interval (debounce)
    report = w.poll()
    assert calls[-1] == (["new.md", "policy.md"], [])
    assert {(f.relpath, f.status) for f in report.files} == {("new.md", "ingested"), ("policy.md", "updated")}
    assert any(line.endswith("updated policy.md -> policy_md_v2 (v2)") for line in lines)

    (corpus / "other.md").unlink()
    assert w.poll() is None
    w.poll()
    assert calls[-1] == ([], ["other.md"]) and not rag.store.get_source("other_md").current
    assert any("removed other.md -> other_md (v1)" in line for line in lines)
    assert rag.index.rows and "walruses" in json.dumps(rag.index.rows)


def test_watch_survives_a_raising_ingestion_and_retries_failed_files(tmp_path):
    snaps = [{"a.md": (1, 1)}] + [{"a.md": (2, 2)}] * 7
    scans = iter(snaps)
    calls, lines = [], []
    outcomes = iter(["ok", "raise", "fail", "ok", "ok"])

    def ingest_fn(paths, removed):
        calls.append(paths)
        what = next(outcomes)
        if what == "raise":
            raise RuntimeError("endpoint down")
        status = "failed" if what == "fail" else ("unchanged" if paths is None else "updated")
        return IngestReport("root", [FileReport("a.md", status=status, reason="boom" if what == "fail" else None)], 0.0)

    w = Watcher(tmp_path, ingest_fn, scan=lambda: next(scans), log=lines.append)
    w.start()
    assert w.poll() is None  # a.md changed: wait one interval
    assert w.poll() is None and "error: ingestion of 1 changed / 0 removed file(s) failed" in lines[-1]
    assert w.ingested["a.md"] == (1, 1)  # not marked done: retried
    w.poll()  # reported failed: still not done
    assert w.ingested["a.md"] == (1, 1) and lines[-1].endswith("failed a.md: boom")
    assert w.poll() is None  # second failure in a row: waits two polls (backoff)
    w.poll()
    assert w.ingested["a.md"] == (2, 2) and calls == [None, ["a.md"], ["a.md"], ["a.md"]]
    assert w.poll() is None  # done: nothing more to ingest

    w2 = Watcher(tmp_path, lambda p, r: (_ for _ in ()).throw(RuntimeError("no index")), scan=lambda: {"b": (1, 1)},
                 log=lines.append)  # fmt: skip
    assert w2.start() is None and "initial ingestion failed" in lines[-1] and w2.ingested == {}


def test_watch_retries_a_failing_file_with_exponential_backoff(tmp_path):
    from omnirag.ingest.watch import MAX_BACKOFF_POLLS

    snap = {"bad.md": (1, 1)}
    attempts: list[int] = []

    def ingest_fn(paths, removed):
        if paths is not None:
            attempts.append(w.polls)
        return IngestReport("root", [FileReport("bad.md", status="failed", reason="boom")], 0.0)

    w = Watcher(tmp_path, ingest_fn, scan=lambda: dict(snap), log=lambda line: None)
    w.start()  # failure 1 (the catch-up ingestion)
    for _ in range(40):
        w.poll()
    assert MAX_BACKOFF_POLLS == 10 and attempts == [1, 3, 7, 15, 25, 35]  # waits 1, 2, 4, 8, then at most 10 polls
    snap["bad.md"] = (2, 2)  # the file changes: tried as soon as it is stable, not after the backoff
    w.poll()
    w.poll()
    assert attempts[-1] == 42


def test_pairing_skips_the_full_ratio_below_the_floor():
    from omnirag.versions import _ratio

    assert _ratio("abc", "xyz") == 0.0 and _ratio("abcd", "abce") == 0.75
    assert _ratio("a", "a" * 40, 0.5) == 0.0  # length bound alone rules it out
    assert _ratio("abcd", "abce", 0.8) == 0.0 and _ratio("abcd", "abce", 0.7) == 0.75


def test_watch_run_stops_and_uses_the_ingest_lock(tmp_path, corpus):
    scans = iter([{"a": (1, 1)}, {"a": (1, 1)}, {"a": (2, 2)}, {"a": (2, 2)}])
    calls = []

    class Report:
        files, warnings = [], []

    w = Watcher(corpus, lambda p, r: calls.append((p, r)) or Report(), scan=lambda: next(scans), log=lambda s: None)
    w.run(0.0, max_polls=3)
    assert calls == [(None, []), (["a"], [])]
    assert snapshot(corpus).keys() == {"other.md", "policy.md", "runs.csv"}

    rag = make_rag(tmp_path, Model())
    assert isinstance(rag.ingest_lock, type(threading.Lock()))
    rag.ingest_lock.acquire()
    done = threading.Event()
    t = threading.Thread(target=lambda: (watch_ingest_fn(rag, corpus)(None, []), done.set()), daemon=True)
    t.start()
    assert not done.wait(0.2)  # waits for the lock held by e.g. the server's /api/ingest
    rag.ingest_lock.release()
    assert done.wait(10)


def test_cli_watch_parses_and_rejects_bad_interval(tmp_path, corpus, capsys, monkeypatch):
    args = cli.build_parser().parse_args(["watch", str(corpus), "--index", str(tmp_path / "i"), "--interval", "0.5"])
    assert args.func is cli.cmd_watch and args.interval == 0.5
    assert cli.main(["watch", str(corpus), "--index", str(tmp_path / "i"), "--interval", "0",
                     "--config", str(FIXTURE_CONFIG)]) == 1  # fmt: skip
    assert "--interval must be positive" in capsys.readouterr().err


# --- schema migration, settings, REST ----------------------------------------------------------------------------
V1_DDL = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE sources(
    source_id TEXT PRIMARY KEY, relpath TEXT UNIQUE, format TEXT, parser TEXT,
    sha256 TEXT, size_bytes INTEGER, title TEXT, meta TEXT);
CREATE TABLE tables(table_name TEXT PRIMARY KEY, source_id TEXT, origin TEXT, columns TEXT, n_rows INTEGER);
CREATE TABLE chunks(
    chunk_id TEXT PRIMARY KEY, source_id TEXT, ord INTEGER, page INTEGER, section TEXT, kind TEXT,
    text TEXT, n_words INTEGER, linked_table TEXT, linked_rids TEXT);
CREATE TABLE cards(source_id TEXT PRIMARY KEY, short TEXT, body TEXT, profile TEXT);
CREATE TABLE evidence(evidence_id TEXT PRIMARY KEY, kind TEXT, payload TEXT, created_at TEXT);
INSERT INTO meta VALUES ('schema_version', '1');
INSERT INTO sources VALUES ('a_md', 'a.md', 'md', 'builtin', 'abc', 3, 'A', '{"k": 1}');
INSERT INTO tables VALUES ('a', 'a_md', 'md:t0', '[{"name": "x", "type": "INTEGER", "unit": null, "desc": null}]', 1);
INSERT INTO chunks VALUES ('chunk:a_md:c0', 'a_md', 0, NULL, 'Intro', 'text', 'hello world', 2, NULL, NULL);
"""


def test_schema_1_index_is_migrated_with_every_source_version_1_and_current(tmp_path):
    d = tmp_path / "old"
    d.mkdir()
    with sqlite3.connect(d / "omni.sqlite") as con:
        con.executescript(V1_DDL)
    with sqlite3.connect(d / "records.sqlite") as con:
        con.executescript('CREATE TABLE a (_rid INTEGER PRIMARY KEY, "x" INTEGER); INSERT INTO a VALUES (1, 42);')
    ro = Store.open(d, migrate=False)  # scoring another checkout's index: read as it is, never migrated
    assert ro.legacy and ro.get_meta("schema_version") == "1" and ro.resolve("row:a:1").data["row"] == {"x": 42}
    assert [s.source_id for s in ro.list_sources(archived=False)] == ["a_md"] and not ro.has_archived()
    with pytest.raises(ValueError, match="read-only"):
        ro.add_source("b.md", d / "omni.sqlite", "md", "builtin")
    store = Store.open(d)
    assert store.get_meta("schema_version") == "2"
    (src,) = store.list_sources()
    assert (src.source_id, src.version, src.current, src.successor, src.meta) == ("a_md", 1, True, None, {"k": 1})
    assert store.resolve("chunk:a_md:c0").text.endswith("hello world") and store.resolve("row:a:1").data["row"] == {
        "x": 42
    }
    assert Store.open(d).list_sources() == [src]  # opening again: nothing to migrate
    # a second version can now share the relpath
    (tmp_path / "a.md").write_text("new")
    store.archive_source("a_md")
    assert store.add_source("a.md", tmp_path / "a.md", "md", "builtin") == "a_md_v2"
    t = store.add_table("a_md_v2", None, "md:t0", [ColumnSpec("x", "INTEGER")], [(7,)])
    assert t.table_name == "a_v2"
    with pytest.raises(ValueError, match="already added"):
        store.add_source("a.md", tmp_path / "a.md", "md", "builtin")


def test_versions_settings_and_fingerprint(load):
    cfg = load()
    assert cfg.components["versions"] is True and cfg.versions == VersionSettings()
    assert load_config().versions == VersionSettings() and load_config().components["versions"] is True
    assert cfg.versions.rewrite_min_ratio == 0.5 and cfg.versions.watch_interval_s == 5.0
    assert load(overrides=["versions.watch_interval_s=1"]).versions.watch_interval_s == 1.0
    with pytest.raises(ConfigError):
        load(overrides=["versions.rewrite_min_ratio=2"])
    # defaults leave the ingestion fingerprint as it was before versions existed
    assert "versions" not in ingest_settings(cfg)
    base = ingest_fingerprint(cfg)
    assert ingest_fingerprint(load(overrides=["versions.watch_interval_s=1"])) == base  # answering/watch only
    assert ingest_fingerprint(load(overrides=["versions.max_changes=3"])) == base
    for o in ("components.versions=false", "versions.rewrite_min_ratio=0.7", "versions.max_diff_chars=100"):
        assert ingest_fingerprint(load(overrides=[o])) != base, o


def test_rest_sources_and_versions(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    (corpus / "policy.md").write_text(V2_MD)
    rag.ingest(corpus)
    client = TestClient(create_app(rag, runs_dir=tmp_path / "runs"), base_url="http://127.0.0.1:8000")
    files = {f["relpath"]: f for f in client.get("/api/sources").json()["files"]}
    assert files["policy.md"]["current"] == "policy_md_v2"
    assert [(v["version"], v["current"]) for v in files["policy.md"]["versions"]] == [(1, False), (2, True)]
    assert [s["source_id"] for s in client.get("/api/info").json()["sources"]] == ["other_md", "policy_md_v2",
                                                                                   "runs_csv"]  # fmt: skip
    body = client.get("/api/versions/policy_md").json()
    assert body["diff"]["from_source"] == "policy_md" and body["diff"]["summary"]["text"]["modified"] == 1
    assert {c["kind"] for c in body["diff"]["changes"]} == {"added", "removed", "modified"}
    assert client.get("/api/versions/other_md").json()["diff"] is None
    assert client.get("/api/versions/nope").status_code == 404
    assert client.get("/api/versions/Bad-Id").status_code == 400
    assert client.get("/api/versions/policy_md?from_version=1&to_version=1").status_code == 400


def test_server_reloads_an_index_rebuilt_by_another_process(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    server_side = make_rag(tmp_path, model)
    assert "policy_md_v2" not in {r["source_id"] for r in server_side.index.rows}
    (corpus / "policy.md").write_text(V2_MD)
    import os
    import time

    rag.ingest(corpus)  # e.g. `omnirag watch` in another process
    meta = tmp_path / "index" / "retrieval" / "meta.json"
    os.utime(meta, (time.time() + 5, time.time() + 5))  # mtime resolution: make the change visible
    assert "policy_md_v2" in {r["source_id"] for r in server_side.index.rows}
