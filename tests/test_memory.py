"""Task 27: confirmed memory (omnirag/memory.py)."""

import copy
import json
import re
import shlex
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from omnirag import cli
from omnirag import memory as mem
from omnirag.agent.prompts import system_prompt
from omnirag.agent.tools import execute
from omnirag.config import ConfigError, MemorySettings, load_config
from omnirag.ingest.cards import cards_for_prompt
from omnirag.ingest.fingerprint import ingest_fingerprint
from omnirag.llm import BudgetExceeded, FakeTransport, fake_text
from omnirag.pipeline import OmniRAG
from omnirag.server import create_app
from omnirag.store.render import UNRESOLVED, render_evidence
from omnirag.verify.text import MEMORY_NOTE, TEXT_SYSTEM, check_text
from tests.conftest import FIXTURE_CONFIG

ROOT = Path(__file__).resolve().parent.parent
AGENT_ONLY = ["components.verification=false", "components.reflection=false"]
CARD = {"short": "A file of the test corpus", "caveats": ["test caveat"], "example_queries": []}
POLICY = "# Policy\n\nThe GPU budget is reviewed every quarter by the finance team.\n"
OTHER = "# Other\n\nA file about penguins and their migration in winter.\n"


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


class Model:
    """Memory calls (by schema name) follow `proposals` / `relations`; card calls get CARD; agent calls `script`."""

    def __init__(self, *script):
        self.script = list(script)
        self.proposals: list = []  # replies of the proposal call: a list of items each
        self.relations: dict[str, str] = {}  # evidence id -> relation for the conflict call (default unrelated)
        self.memory_calls: list[dict] = []
        self.agent_calls: list[dict] = []
        self.transport = FakeTransport(self._respond)

    def _respond(self, endpoint, payload):
        fmt = payload.get("response_format")
        name = fmt["json_schema"]["name"] if fmt else None
        if name == "memory_proposals":
            self.memory_calls.append(copy.deepcopy(payload))
            return fake_text(json.dumps({"items": self.proposals.pop(0) if self.proposals else []}))
        if name == "memory_conflicts":
            self.memory_calls.append(copy.deepcopy(payload))
            ids = re.findall(r"^\[([a-z]+:[a-z0-9_:]+)\]", payload["messages"][-1]["content"], re.MULTILINE)
            return fake_text(json.dumps({"items": [{"evidence_id": i, "relation": self.relations.get(i, "unrelated")}
                                                   for i in ids]}))  # fmt: skip
        if fmt is not None:
            return fake_text(json.dumps(CARD))
        self.agent_calls.append(copy.deepcopy(payload))
        r = self.script.pop(0)
        return r(payload) if callable(r) else r

    def embedded(self) -> list[str]:
        return [t for call in self.transport.embed_calls for t in call["input"]]


def make_rag(tmp_path, model, overrides=(), run="run"):
    config = load_config(FIXTURE_CONFIG, [*AGENT_ONLY, *overrides])
    return OmniRAG(config, tmp_path / "index", run_dir=tmp_path / run, transport=model.transport)


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "policy.md").write_text(POLICY)
    (root / "other.md").write_text(OTHER)
    return root


@pytest.fixture
def setup(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    return rag, model


def surface(rag):
    ctx = rag.new_context()
    allowed, specs = rag._tools(ctx)
    tools = [(s.name, s.description, json.dumps(s.parameters, sort_keys=True)) for s in specs]
    return system_prompt(rag.config, cards_for_prompt(rag.store, "compare_versions" in allowed), allowed), tools


P_EUR = {"text": "The user's team reports costs in EUR.", "kind": "fact", "quote": "our team reports costs in EUR"}


# --- settings --------------------------------------------------------------------------------------------------
def test_memory_settings_role_and_fingerprint(load):
    cfg = load()
    assert cfg.components["memory"] is True and cfg.memory == MemorySettings()
    assert load_config().memory == MemorySettings() and load_config().components["memory"] is True
    assert (cfg.memory.max_proposals, cfg.memory.conflict_k, cfg.memory.thinking) == (3, 5, False)
    assert load_config().roles["local"]["memory"] == "local_answer"  # the local answer endpoint
    assert "memory" not in cfg.roles_in_use() and cfg.roles_in_use(memory=True)[-1] == "memory"
    assert "memory" not in load(overrides=["components.memory=false"]).roles_in_use(memory=True)
    with pytest.raises(ConfigError):
        load(overrides=["memory.dedupe_overlap=2"])
    gone = load()
    del gone.roles["local"]["memory"]
    with pytest.raises(ConfigError, match="role 'memory'"):
        gone.preflight(gone.roles_in_use(memory=True))
    base = ingest_fingerprint(cfg)  # answering only: never part of the ingestion fingerprint
    assert ingest_fingerprint(load(overrides=["components.memory=false", "memory.conflict_k=2"])) == base


# --- proposals -------------------------------------------------------------------------------------------------
def test_proposals_read_only_user_turns_and_are_filtered(setup):
    rag, model = setup
    history = [{"role": "user", "content": "Hi, our team reports costs in EUR, by the way."},
               {"role": "assistant", "content": "Noted. The H100 budget is 40,000 EUR per quarter."}]  # fmt: skip
    model.proposals = [
        [
            P_EUR,
            {
                "text": "The H100 budget is 40,000 EUR.",
                "kind": "fact",
                "quote": "The H100 budget is 40,000 EUR",
            },  # answer
            {"text": "The user likes tables.", "kind": "preference", "quote": "please answer in tables"},  # not said
            {"text": "The user prefers short answers.", "kind": "preference", "quote": "keep it short"},
            {"text": "Odd kind.", "kind": "opinion", "quote": "keep it short"},
            {"text": "The user's team reports costs in EUR", "kind": "fact", "quote": "reports costs in EUR"},  # dup
        ]
    ]
    out = rag.propose_memory("What did we spend? Please keep it short.", history, qid="q-1", conversation_id="c-1")
    assert [p["text"] for p in out] == [P_EUR["text"], "The user prefers short answers."]
    assert out[0] == {**P_EUR, "qid": "q-1", "conversation_id": "c-1"}
    sent = model.memory_calls[0]["messages"]
    assert "40,000" not in json.dumps(sent)  # the model's answer is never shown
    assert "costs in EUR, by the way" in sent[1]["content"] and "keep it short" in sent[1]["content"]
    assert model.memory_calls[0]["temperature"] == 0 and model.memory_calls[0]["max_tokens"] == 1024

    rag.confirm_memory(out[0])
    model.proposals = [
        [
            {
                "text": "the user's team reports costs in EUR",
                "kind": "fact",  # same normalised text
                "quote": "costs in EUR",
            },
            {"text": "User's team: reports costs in EUR!", "kind": "fact", "quote": "costs in EUR"},
        ]
    ]
    assert rag.propose_memory("We report costs in EUR.", qid="q-2") == []
    model.proposals = [[{"text": f"Fact number {i} about zebras.", "kind": "fact", "quote": "zebras zebras"}
                        for i in range(5)]]  # fmt: skip
    assert len(rag.propose_memory("zebras zebras", qid="q-3")) == 3  # memory.max_proposals


def test_quote_check_is_verbatim_modulo_whitespace():
    turns = ["We moved the  A100 queue\nto Tuesdays."]
    assert mem.quote_in_turns("A100 queue to Tuesdays", turns, 4)
    assert mem.quote_in_turns('"moved the A100"', turns, 4)
    assert not mem.quote_in_turns("A100 queue on Tuesdays", turns, 4)
    assert not mem.quote_in_turns("We", turns, 4)  # too short to count
    assert mem.quote_in_turns("a100 QUEUE to tuesdays", turns, 12)  # case is ignored
    assert not mem.quote_in_turns("the A100", turns, 12)  # memory.min_quote_chars (12) by default
    assert mem.quote_supports("The user's queue runs on Tuesdays.", "A100 queue to Tuesdays")
    assert not mem.quote_supports("The user likes cats.", "A100 queue to Tuesdays")


def test_proposal_quote_must_share_a_word_with_its_text(setup):
    rag, model = setup
    model.proposals = [[{"text": "The user is vegetarian.", "kind": "fact", "quote": "our team reports costs"}]]
    assert rag.propose_memory("FYI our team reports costs in EUR.", qid="q-1") == []
    with pytest.raises(mem.MemoryRequestError, match="own words"):
        rag.confirm_memory({**P_EUR, "quote": "EUR"})  # confirm re-checks that the quote is not trivial


def test_batch_answer_never_proposes(setup):
    rag, model = setup
    model.script = [fake_text("Cannot determine: not in the data. The files do not say.")]
    result = rag.answer("Our team reports costs in EUR. What is the budget?")
    assert result.memory_proposals == [] and model.memory_calls == []
    assert "memory_proposals" in result.to_dict()
    off = make_rag(rag.index_dir.parent, model, ["components.memory=false"], run="run-off")
    assert off.propose_memory("Our team reports costs in EUR.") == [] and model.memory_calls == []


# --- confirmation, retrieval, citation -------------------------------------------------------------------------
def test_confirm_stores_a_retrievable_citable_item_and_adds_the_card(setup):
    rag, model = setup
    empty_prompt, empty_tools = surface(rag)
    n = len(model.embedded())
    out = rag.confirm_memory({**P_EUR, "qid": "q-9", "conversation_id": "c-9"})
    assert out["status"] == "stored" and out["evidence_id"] == "chunk:memory:c0"
    indexed = [t for t in model.embedded()[n:] if " | " in t]  # index inputs (the rest are search queries)
    assert indexed == [f"memory://confirmed | fact | p.\n{P_EUR['text']}"]  # only the new item is embedded
    chunk = rag.store.get_chunk("chunk:memory:c0")
    assert (chunk.kind, chunk.section, chunk.text) == ("memory", "fact", P_EUR["text"])
    item = rag.memory_items()[0]
    assert (item["quote"], item["qid"], item["conversation_id"]) == (P_EUR["quote"], "q-9", "c-9") and item[
        "created_at"
    ]

    text = render_evidence(rag.store, "chunk:memory:c0", 2000)
    assert text == f"user-confirmed memory, {item['created_at'][:10]}, from: '{P_EUR['quote']}'\n{P_EUR['text']}"
    ctx = rag.new_context()
    hits = execute(ctx, "search", {"query": "which currency does the team report costs in EUR"})
    assert "chunk:memory:c0" in hits.evidence_ids and "user-confirmed memory, " in hits.content
    assert {r["chunk_id"] for r in rag.index.rows} == {c.chunk_id for c in rag.store.iter_chunks()}

    prompt, tools = surface(rag)
    assert "- memory: facts the user confirmed in earlier conversations" in prompt
    assert prompt.replace("- memory: facts the user confirmed in earlier conversations\n", "") == empty_prompt
    assert [t[0] for t in tools] == [t[0] for t in empty_tools]
    reopened = make_rag(rag.index_dir.parent, model, run="run-2")  # another process sees the item
    assert "chunk:memory:c0" in {r["chunk_id"] for r in reopened.index.rows}


def test_reingest_keeps_memory(setup, corpus):
    rag, _model = setup
    rag.confirm_memory(P_EUR)
    (corpus / "policy.md").write_text(POLICY + "\nA second paragraph about the review.\n")
    report = rag.ingest(corpus)
    assert {f.relpath for f in report.files} == {"policy.md", "other.md"}  # memory is no corpus file
    assert rag.memory_items()[0]["text"] == P_EUR["text"]
    assert "chunk:memory:c0" in {r["chunk_id"] for r in rag.index.rows}
    assert rag.store.get_card("memory").short == mem.MEMORY_CARD  # never rewritten by the card model


# --- conflicts -------------------------------------------------------------------------------------------------
NEW_USD = {"text": "The user's team reports costs in USD.", "kind": "correction", "quote": "we report costs in USD now"}


def test_memory_vs_memory_conflict_and_the_three_resolutions(setup):
    rag, model = setup
    rag.confirm_memory(P_EUR)
    model.relations = {"chunk:memory:c0": "conflicts"}
    out = rag.confirm_memory(NEW_USD)
    assert out["status"] == "conflict" and out["new"]["text"] == NEW_USD["text"]
    assert out["existing"] == [{"evidence_id": "chunk:memory:c0", "text": P_EUR["text"], "source": "memory"}]
    assert [i["evidence_id"] for i in rag.memory_items()] == ["chunk:memory:c0"]  # nothing stored
    conflict_call = model.memory_calls[-1]["messages"][-1]["content"]
    assert "[chunk:memory:c0] (user-confirmed memory)" in conflict_call and "[chunk:policy_md:c0]" in conflict_call

    assert rag.confirm_memory(NEW_USD, "keep_existing")["status"] == "discarded"
    assert [i["evidence_id"] for i in rag.memory_items()] == ["chunk:memory:c0"]

    both = rag.confirm_memory(NEW_USD, "keep_both", ["chunk:memory:c0"])
    assert both["status"] == "stored" and both["item"]["disputed_with"] == ["chunk:memory:c0"]
    assert len(rag.memory_items()) == 2

    calls = len(model.memory_calls)
    new = rag.confirm_memory(NEW_USD, "keep_new", ["chunk:memory:c0"])  # ids sent back: no second classification
    assert len(model.memory_calls) == calls
    assert new["evidence_id"] == "chunk:memory:c2" and new["deleted"] == ["chunk:memory:c0"]
    assert [i["evidence_id"] for i in rag.memory_items()] == ["chunk:memory:c1", "chunk:memory:c2"]
    assert rag.store.resolve("chunk:memory:c0").text.startswith("deleted memory")
    assert "chunk:memory:c0" not in {r["chunk_id"] for r in rag.index.rows}

    model.relations = {"chunk:memory:c1": "conflicts"}  # keep_new without the ids: classified again
    again = rag.confirm_memory({**NEW_USD, "text": "Costs are reported in USD."}, "keep_new")
    assert again["deleted"] == ["chunk:memory:c1"]


def test_keep_new_after_the_conflicting_item_was_deleted_stores_once(setup):
    rag, model = setup
    old = rag.confirm_memory(P_EUR)["evidence_id"]
    model.relations = {old: "conflicts"}
    assert rag.confirm_memory(NEW_USD)["status"] == "conflict"
    rag.delete_memory(old)  # e.g. from the Memory panel, before the user resolves the conflict
    out = rag.confirm_memory(NEW_USD, "keep_new", [old])
    assert out["status"] == "stored" and out["deleted"] == [] and out["item"]["overrides"] == []
    assert [i["text"] for i in rag.memory_items()] == [NEW_USD["text"]]


def test_client_conflict_ids_are_checked_before_any_write(setup):
    rag, _ = setup
    rag.confirm_memory(P_EUR)
    n = len(list(rag.store.iter_chunks("memory")))
    for bad in (["row:runs:1"], ["sec:policy_md:0"], ["chunk:policy_md:c99"], ["not an id"], "chunk:memory:c0"):
        with pytest.raises(mem.MemoryRequestError):
            rag.confirm_memory(NEW_USD, "keep_new", bad)
    assert len(list(rag.store.iter_chunks("memory"))) == n  # nothing written
    with pytest.raises(mem.MemoryRequestError):
        mem.store_item(rag.store, mem.validate(NEW_USD), delete=["chunk:policy_md:c0"])
    assert len(list(rag.store.iter_chunks("memory"))) == n


def test_memory_vs_corpus_conflict_keep_new_overrides_the_passage(setup):
    rag, model = setup
    passage = "chunk:policy_md:c0"
    before = rag.store.resolve(passage).text
    model.relations = {passage: "conflicts"}
    p = {"text": "The GPU budget is reviewed every month.", "kind": "correction",
         "quote": "the GPU budget is reviewed every month"}  # fmt: skip
    out = rag.confirm_memory(p)
    assert out["status"] == "conflict" and out["existing"][0]["evidence_id"] == passage
    assert out["existing"][0]["source"] == "policy.md" and rag.memory_items() == []
    stored = rag.confirm_memory(p, "keep_new", [passage])
    assert stored["item"]["overrides"] == [passage] and stored["deleted"] == []
    assert rag.store.resolve(passage).text == before  # the corpus is not touched
    prompt, _ = surface(rag)
    assert (
        f"user-confirmed memory overrides these passages (the user corrected them; prefer the memory item and "
        f"say so): {passage} (by {stored['evidence_id']})" in prompt
    )
    kept = rag.confirm_memory({**p, "text": "The budget review is monthly."}, "keep_both", [passage])
    assert kept["item"]["disputed_with"] == [passage]
    verifier_cards = cards_for_prompt(rag.store, memory_overrides=False)  # the numeric verifier's source list
    assert "- memory: facts the user" in verifier_cards and "overrides these passages" not in verifier_cards
    numeric = (ROOT / "omnirag" / "verify" / "numeric.py").read_text()
    assert "cards_for_prompt(ctx.store, memory_overrides=False, memory=memory_active(ctx.config))" in numeric
    with pytest.raises(mem.MemoryRequestError):
        rag.confirm_memory(p, "keep_new", ["chunk:nope:c0"])
    with pytest.raises(mem.MemoryRequestError):
        rag.confirm_memory(p, "overwrite")
    with pytest.raises(mem.MemoryRequestError):
        rag.confirm_memory({"text": "", "kind": "fact"})


# --- deletion --------------------------------------------------------------------------------------------------
def test_delete_removes_the_item_keeps_the_id_resolvable_and_restores_the_core_prompt(setup):
    rag, _model = setup
    empty = surface(rag)
    a = rag.confirm_memory(P_EUR)["evidence_id"]
    b = rag.confirm_memory({"text": "The user prefers tables.", "kind": "preference",
                            "quote": "answer in tables"})["evidence_id"]  # fmt: skip
    rag.delete_memory(b)
    gone = rag.store.resolve(b)
    assert gone.text.startswith("deleted memory: the user deleted this memory item on ") and gone.data["deleted"]
    assert render_evidence(rag.store, b, 100) != UNRESOLVED
    assert b not in {r["chunk_id"] for r in rag.index.rows}
    c = rag.confirm_memory({"text": "The user is on the infra team.", "kind": "fact",
                            "quote": "I am on the infra team"})["evidence_id"]  # fmt: skip
    assert c == "chunk:memory:c2"  # ids are never reused
    rag.delete_memory(a)
    rag.delete_memory(c)
    assert rag.memory_items() == [] and surface(rag) == empty  # the memory source left with its last item
    assert all(rag.store.resolve(i).text.startswith("deleted memory") for i in (a, b, c))
    assert rag.confirm_memory(P_EUR)["evidence_id"] == "chunk:memory:c3"
    with pytest.raises(KeyError):
        rag.delete_memory(b)
    with pytest.raises(mem.MemoryRequestError):
        rag.delete_memory("chunk:policy_md:c0")


def test_prompts_and_tools_are_identical_with_an_empty_memory(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    off = make_rag(tmp_path, model, ["components.memory=false"], run="run-off")
    assert surface(rag) == surface(off)
    assert "memory" not in surface(rag)[0]


# --- verification ----------------------------------------------------------------------------------------------
def test_text_check_says_the_evidence_is_a_user_statement(setup):
    rag, model = setup
    cid = rag.confirm_memory(P_EUR)["evidence_id"]
    seen = []

    def judge(endpoint, payload):
        seen.append(payload["messages"])
        return fake_text(json.dumps({"verdict": "supported", "quote": "EUR", "reason": ""}))

    model.transport._script = judge
    ctx = rag.new_context()
    assert check_text("q", f"The team reports in EUR [{cid}].", [cid], ctx)["verdict"] == "supported"
    assert seen[-1][0]["content"] == TEXT_SYSTEM + MEMORY_NOTE
    assert "user-confirmed memory, " in seen[-1][1]["content"]
    check_text("q", "The budget is reviewed quarterly [chunk:policy_md:c0].", ["chunk:policy_md:c0"], ctx)
    assert seen[-1][0]["content"] == TEXT_SYSTEM  # the core prompt without memory evidence


# --- REST and UI -----------------------------------------------------------------------------------------------
def local_client(app) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1:8000")


def test_rest_memory_endpoints_and_chat_proposals(setup, tmp_path):
    rag, model = setup
    client = local_client(create_app(rag, runs_dir=tmp_path / "runs"))
    assert client.get("/api/memory").json() == {"items": []}
    model.script = [fake_text("Cannot determine: not in the data. The files do not say.")]
    model.proposals = [[P_EUR]]
    chat = client.post("/api/chat", json={"question": "FYI our team reports costs in EUR. Budget?",
                                          "conversation_id": "conv-1"}).json()  # fmt: skip
    assert chat["memory_proposals"] == [{**P_EUR, "qid": chat["qid"], "conversation_id": "conv-1"}]

    stored = client.post("/api/memory", json=chat["memory_proposals"][0]).json()
    assert stored["status"] == "stored" and stored["evidence_id"] == "chunk:memory:c0"
    items = client.get("/api/memory").json()["items"]
    assert items[0]["conversation_id"] == "conv-1" and items[0]["qid"] == chat["qid"]
    ev = client.get("/api/evidence/chunk:memory:c0").json()
    assert ev["text"].startswith("user-confirmed memory, ") and ev["data"]["memory"]["quote"] == P_EUR["quote"]
    assert [f["relpath"] for f in client.get("/api/sources").json()["files"]] == ["other.md", "policy.md"]
    assert len(client.get("/api/info").json()["sources"]) == 2

    model.relations = {"chunk:memory:c0": "conflicts"}
    conflict = client.post("/api/memory", json=NEW_USD).json()
    assert conflict["status"] == "conflict" and conflict["existing"][0]["evidence_id"] == "chunk:memory:c0"
    resolved = client.post("/api/memory", json={**NEW_USD, "resolution": "keep_new",
                                                 "conflicts": ["chunk:memory:c0"]}).json()  # fmt: skip
    assert resolved["status"] == "stored" and resolved["deleted"] == ["chunk:memory:c0"]
    assert client.post("/api/memory", json={**NEW_USD, "resolution": "nope"}).status_code == 422
    assert client.post("/api/memory", json={**NEW_USD, "kind": "opinion"}).status_code == 400
    assert client.delete("/api/memory/chunk:memory:c1").json() == {"status": "deleted",
                                                                   "evidence_id": "chunk:memory:c1"}  # fmt: skip
    assert client.delete("/api/memory/chunk:memory:c1").status_code == 404
    assert client.delete("/api/memory/not-an-id").status_code == 400
    assert client.delete("/api/memory/chunk:policy_md:c0").status_code == 400
    assert client.get("/api/evidence/chunk:memory:c1").json()["text"].startswith("deleted memory")

    off = make_rag(tmp_path, model, ["components.memory=false"], run="run-off")
    off_client = local_client(create_app(off, runs_dir=tmp_path / "runs"))
    assert off_client.get("/api/memory").status_code == 200  # viewing (and deleting) works with memory off
    assert off_client.post("/api/memory", json=NEW_USD).status_code == 403  # confirming does not
    model.script = [fake_text("Cannot determine: not in the data. Nothing.")]
    calls = len(model.memory_calls)
    assert off_client.post("/api/chat", json={"question": "We use EUR."}).json()["memory_proposals"] == []
    assert len(model.memory_calls) == calls


def test_memory_writes_are_loopback_only_unless_allowed(setup, tmp_path):
    rag, _ = setup
    remote = local_client(create_app(rag, runs_dir=tmp_path / "runs", allowed_hosts=None))  # reachable from anywhere
    assert remote.get("/api/info").json()["memory_writes"] is False
    assert remote.get("/api/memory").status_code == 200  # reading stays open
    assert remote.post("/api/memory", json=P_EUR).status_code == 403
    assert remote.delete("/api/memory/chunk:memory:c0").status_code == 403
    named = local_client(create_app(rag, runs_dir=tmp_path / "runs", allowed_hosts=["demo.local"]))
    assert named.post("/api/memory", headers={"host": "demo.local"}, json=P_EUR).status_code == 403
    allowed = local_client(create_app(rag, runs_dir=tmp_path / "runs", allowed_hosts=None, allow_memory_writes=True))
    assert allowed.post("/api/memory", json=P_EUR).json()["status"] == "stored"
    local = local_client(create_app(rag, runs_dir=tmp_path / "runs"))  # the default loopback server
    assert local.get("/api/info").json()["memory_writes"] is True
    assert local.delete("/api/memory/chunk:memory:c0").json()["status"] == "deleted"
    assert cli.build_parser().parse_args(["serve", "--index", "x", "--allow-remote-memory"]).allow_remote_memory


def test_a_failed_proposal_never_loses_the_answer_and_is_traced(setup, tmp_path, monkeypatch):
    rag, model = setup

    def broken(*a, **k):
        raise BudgetExceeded("run cap reached")

    monkeypatch.setattr(rag, "propose_memory", broken)
    client = local_client(create_app(rag, runs_dir=tmp_path / "runs"))
    model.script = [fake_text("Cannot determine: not in the data. The files do not say.")]
    body = client.post("/api/chat", json={"question": "Our team reports costs in EUR."}).json()
    assert body["answer"].startswith("Cannot determine") and body["memory_proposals"] == []
    spans = [json.loads(line) for line in rag.trace_path.read_text().splitlines()]
    failed = [r for r in spans if r.get("name") == "memory:failed" and r.get("qid") == body["qid"]]
    assert failed and "BudgetExceeded: run cap reached" in failed[0]["output"]["error"]

    monkeypatch.setattr(rag, "memory_items", lambda: {}["no such key"])  # a KeyError that is not "unknown item"
    assert client.get("/api/memory").status_code == 500


def test_server_preflight_names_a_missing_memory_role(setup, tmp_path):
    rag, _ = setup
    del rag.config.roles["local"]["memory"]
    with pytest.raises(ConfigError, match="role 'memory'"):
        create_app(rag, runs_dir=tmp_path / "runs")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_ui_memory_contract():
    src = (ROOT / "ui" / "app.js").read_text()
    fn = re.search(r"^function memoryBody\b.*?^}$", src, re.DOTALL | re.MULTILINE).group(0)
    script = fn + textwrap.dedent("""
        const p = { text: "t", kind: "fact", quote: "q", qid: "q-1", conversation_id: "c-1" };
        console.log(JSON.stringify([memoryBody(p), memoryBody(p, "keep_new", ["chunk:memory:c0"]),
                                    memoryBody({ text: "t", kind: "fact" }, "keep_existing")]));
    """)
    run = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(run.stdout) == [
        {"text": "t", "kind": "fact", "quote": "q", "qid": "q-1", "conversation_id": "c-1"},
        {
            "text": "t",
            "kind": "fact",
            "quote": "q",
            "qid": "q-1",
            "conversation_id": "c-1",
            "resolution": "keep_new",
            "conflicts": ["chunk:memory:c0"],
        },
        {"text": "t", "kind": "fact", "quote": "", "resolution": "keep_existing"},
    ]
    for needle in ("memoryProposals(result.memory_proposals)", "Remember this?", '"keep_new", "Keep new"',
                   '"keep_existing", "Keep existing"', '"keep_both", "Keep both"', 'h("summary", null, "Memory")',
                   "conversation_id: chat.conversationId", '{ method: "DELETE" }', "memoryPanel()"):  # fmt: skip
        assert needle in src, needle
    css = (ROOT / "ui" / "style.css").read_text()
    block = css[css.index("confirmed memory (neutral") :]
    assert ".memory-chip" in block and "var(--verified" not in block and "#" not in block.split("*/", 1)[1]


# --- CLI -------------------------------------------------------------------------------------------------------
def test_cli_memory_list_confirm_delete_and_ask_propose(setup, tmp_path, monkeypatch, capsys):
    _rag, model = setup
    monkeypatch.setattr(cli, "OmniRAG", lambda config, index: make_rag(tmp_path, model, run="run-cli"))
    base = ["--index", str(tmp_path / "index")]
    assert cli.main(["memory", "confirm", json.dumps(P_EUR), *base]) == 0
    assert "remembered as [chunk:memory:c0]" in capsys.readouterr().out
    assert cli.main(["memory", "list", *base]) == 0
    out = capsys.readouterr().out
    assert f"[chunk:memory:c0] fact: {P_EUR['text']} (user-confirmed memory, " in out and "1 memory item(s)" in out
    model.relations = {"chunk:memory:c0": "conflicts"}
    assert cli.main(["memory", "confirm", json.dumps(NEW_USD), *base]) == 2  # not a terminal: reported only
    assert "conflicts with:" in capsys.readouterr().out
    assert cli.main(["memory", "confirm", json.dumps(NEW_USD), "--resolution", "keep_both", *base]) == 0
    assert cli.main(["memory", "delete", "chunk:memory:c0", *base]) == 0
    assert cli.main(["memory", "delete", "chunk:memory:c0", *base]) == 1
    assert "unknown memory item" in capsys.readouterr().err
    assert cli.main(["memory", "confirm", "{not json", *base]) == 1

    model.script = [fake_text("Cannot determine: not in the data. Nothing.")]
    infra = {"text": "The user's team is infra.", "kind": "fact", "quote": "I'm on the infra team"}
    model.proposals = [[infra]]
    assert cli.main(["ask", "I'm on the infra team. What is our budget?", "--propose-memory", *base]) == 0
    out = capsys.readouterr().out
    assert "memory proposal (fact): The user's team is infra." in out
    command = next(line for line in out.splitlines() if "omnirag memory confirm " in line)
    args = shlex.split(command.split("confirm with: ", 1)[1])  # the printed command is safe to paste in a shell
    assert args[:3] == ["omnirag", "memory", "confirm"] and json.loads(args[3])["text"] == infra["text"]

    def broken(*a, **k):
        raise BudgetExceeded("run cap reached")

    model.script = [fake_text("Cannot determine: not in the data. Nothing.")]
    original = OmniRAG.propose_memory
    monkeypatch.setattr(OmniRAG, "propose_memory", broken)
    assert cli.main(["ask", "I am on the infra team.", "--propose-memory", *base]) == 0  # the answer is kept
    got = capsys.readouterr()
    assert "Cannot determine" in got.out and "memory: proposals failed: BudgetExceeded: run cap reached" in got.err
    monkeypatch.setattr(OmniRAG, "propose_memory", original)

    model.script = [fake_text("Cannot determine: not in the data. Nothing.")]
    model.proposals = [[{"text": "The user is on the data team.", "kind": "fact", "quote": "I am on the data team"}]]
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    model.relations = {}
    assert cli.main(["ask", "I am on the data team.", "--propose-memory", *base]) == 0
    assert "remembered as [chunk:memory:" in capsys.readouterr().out


# --- final fix wave ----------------------------------------------------------------------------------------------
PREF = {"text": "The user prefers tables.", "kind": "preference", "quote": "answer in tables"}


def test_read_source_on_memory_lists_chunk_ids_that_resolve_after_every_deletion(setup):
    rag, _ = setup
    a = rag.confirm_memory(P_EUR)["evidence_id"]
    b = rag.confirm_memory(PREF)["evidence_id"]
    res = execute(rag.new_context(), "read_source", {"source": "memory"})
    assert res.error is None and res.evidence_ids == [a, b]  # no sec:memory:N (section = the item's kind)
    assert "sec:" not in res.content and "sections:" not in res.content
    assert execute(rag.new_context(), "read_source", {"source": "memory", "section": "fact"}).error
    for bad in ("sec:memory:0", "page:memory:1", "img:memory"):
        with pytest.raises(KeyError, match="cited by their chunk ids"):
            rag.store.resolve(bad)
    rag.delete_memory(a)
    rag.delete_memory(b)
    assert rag.store.list_sources() and "memory" not in {s.source_id for s in rag.store.list_sources()}
    assert all(rag.store.resolve(i).text.startswith("deleted memory") for i in res.evidence_ids)
    with pytest.raises(KeyError, match="cited by their chunk ids"):
        rag.store.resolve("sec:memory:0")


def main_prompt(rag, model, question="Which currency are costs reported in?"):
    """The main agent's first call of `rag.answer`: (system prompt, tool list, user messages)."""
    model.script = [fake_text("Cannot determine: not in the data. Nothing.")]
    rag.answer(question)
    payload = model.agent_calls[-1]
    users = "\n".join(m["content"] for m in payload["messages"] if m["role"] == "user")
    return payload["messages"][0]["content"], json.dumps(payload.get("tools"), sort_keys=True), users


def test_memory_off_hides_stored_items_from_every_prompt_and_tool_but_list_and_delete_work(tmp_path, corpus):
    model = Model()
    rag = make_rag(tmp_path, model)
    rag.ingest(corpus)
    core = main_prompt(rag, model)[:2]
    core_single = main_prompt(make_rag(tmp_path, model, ["components.agentic=false"], run="r-s0"), model)[0]
    core_cards = cards_for_prompt(rag.store)
    core_err = execute(rag.new_context(), "read_source", {"source": "nope"}).error
    cid = rag.confirm_memory(P_EUR)["evidence_id"]
    over = rag.confirm_memory({"text": "The GPU budget is reviewed every month.", "kind": "correction",
                               "quote": "the GPU budget is reviewed every month"}, "keep_new",
                              ["chunk:policy_md:c0"])["evidence_id"]  # fmt: skip
    assert "overrides these passages" in main_prompt(rag, model)[0]  # memory on: listed

    off = make_rag(tmp_path, model, ["components.memory=false"], run="run-off")
    assert main_prompt(off, model)[:2] == core  # main prompt and tool list byte-identical
    single = make_rag(tmp_path, model, ["components.memory=false", "components.agentic=false"], run="r-s1")
    system, _, user = main_prompt(single, model)
    assert system == core_single and "chunk:memory" not in user  # single-shot: no memory passages either
    assert cards_for_prompt(off.store, memory=False) == core_cards  # planner, research and verifier source lists
    assert cards_for_prompt(off.store, memory_overrides=False, memory=False) == core_cards
    ctx = off.new_context()
    hits = execute(ctx, "search", {"query": "which currency does the team report costs in EUR"})
    assert hits.evidence_ids and not any(i.startswith("chunk:memory:") for i in hits.evidence_ids)
    assert execute(ctx, "search", {"query": "EUR", "sources": ["memory"]}).error.startswith("unknown source id")
    assert execute(ctx, "read_source", {"source": "memory"}).error == core_err.replace("'nope'", "'memory'")
    assert execute(ctx, "read_source_card", {"source": "memory"}).error.startswith("unknown source id")
    for call in re.findall(r"cards_for_prompt\([^)]*\)", "".join(
            p.read_text() for p in (ROOT / "omnirag").rglob("*.py") if p.name != "cards.py")):  # fmt: skip
        assert "memory=" in call, call  # every prompt's source list follows components.memory

    assert [i["evidence_id"] for i in off.memory_items()] == [cid, over]  # view and delete at any time
    assert off.delete_memory(cid)["status"] == "deleted"
    client = local_client(create_app(off, runs_dir=tmp_path / "runs"))
    assert [i["evidence_id"] for i in client.get("/api/memory").json()["items"]] == [over]
    assert client.delete(f"/api/memory/{over}").json()["status"] == "deleted"
    with pytest.raises(ConfigError):
        off.confirm_memory(P_EUR)


def test_a_failed_index_update_undoes_the_stored_item_and_confirm_dedupes(setup, monkeypatch):
    rag, _ = setup
    first = rag.confirm_memory(P_EUR)["evidence_id"]
    from omnirag import pipeline

    real = pipeline.HybridIndex.build

    def down(*a, **k):
        raise RuntimeError("embedding endpoint down")

    monkeypatch.setattr(pipeline.HybridIndex, "build", down)
    with pytest.raises(RuntimeError, match="embedding endpoint down"):
        rag.confirm_memory(PREF)
    assert [i["evidence_id"] for i in rag.memory_items()] == [first]  # the new item was taken back
    assert set(rag.store.get_source("memory").meta["items"]) == {first}
    monkeypatch.setattr(pipeline.HybridIndex, "build", real)
    again = rag.confirm_memory(PREF)  # the retry stores it once, under a fresh id
    assert again["status"] == "stored" and again["evidence_id"] == "chunk:memory:c2"
    assert [i["text"] for i in rag.memory_items()] == [P_EUR["text"], PREF["text"]]
    assert {r["chunk_id"] for r in rag.index.rows} == {c.chunk_id for c in rag.store.iter_chunks()}
    dup = rag.confirm_memory({**PREF, "text": "the user PREFERS tables"})  # same normalised text: not stored again
    assert dup["duplicate"] and dup["evidence_id"] == again["evidence_id"] and len(rag.memory_items()) == 2

    rag.delete_memory(first)
    rag.delete_memory(again["evidence_id"])
    monkeypatch.setattr(pipeline.HybridIndex, "build", down)
    with pytest.raises(RuntimeError):
        rag.confirm_memory(P_EUR)
    assert rag.memory_items() == [] and "memory" not in {s.source_id for s in rag.store.list_sources()}


def test_the_memory_source_id_is_reserved(tmp_path):
    from omnirag.store import Store

    store = Store.create(tmp_path / "idx")
    f = tmp_path / "memory"
    f.write_text("a corpus file named memory")
    assert store.add_source("memory", f, "text", "builtin") == "memory_2"
    assert store.add_source("Memory/", f, "text", "builtin") != "memory"


def test_overrides_of_an_archived_passage_leave_the_prompt(setup, corpus):
    rag, model = setup
    passage = "chunk:policy_md:c0"
    model.relations = {passage: "conflicts"}
    rag.confirm_memory({"text": "The GPU budget is reviewed every month.", "kind": "correction",
                        "quote": "the GPU budget is reviewed every month"}, "keep_new", [passage])  # fmt: skip
    assert f"say so): {passage} (by chunk:memory:c0)" in cards_for_prompt(rag.store)
    (corpus / "policy.md").write_text(POLICY.replace("every quarter", "every month"))
    rag.ingest(corpus)  # policy.md v1 is archived (components.versions)
    assert "policy_md" in rag.store.archived_source_ids()
    cards = cards_for_prompt(rag.store)
    assert "- memory: facts the user" in cards and "overrides these passages" not in cards
