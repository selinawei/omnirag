"""Task 20: robustness follow-up to the final review fix wave (latch, stable eval indexes, per-operation key preflight,
bounded vision output, numbers in earlier turns, deterministic errors in the run status)."""

import functools
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from omnirag.config import load_config
from omnirag.llm import EndpointDown, FakeTransport, LLMClient, LLMError, endpoint_health, fake_error, fake_text
from omnirag.trace import Tracer
from tests.conftest import FIXTURE_CONFIG


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


Q = [{"role": "user", "content": "q"}]
LOCAL = ("local_answer", "http://127.0.0.1:30000/v1")  # the fixture endpoint of the answer roles (latch key)


# --- 1. the endpoint latch does not cut the retry budget ----------------------------------------------------------
def test_a_20s_outage_does_not_latch_and_every_concurrent_call_rides_it_out():
    """The SSH tunnel reconnects (or vLLM restarts) for about 20 s: every call keeps retrying and succeeds after it."""
    local = threading.local()  # each call's own simulated time: sleeping advances it

    def clock() -> float:
        return getattr(local, "t", 0.0)

    def sleep(s: float) -> None:
        local.t = clock() + s

    def respond(ep, payload):
        if clock() < 20.0:
            raise fake_error(None, "ConnectError calling http://127.0.0.1:30000/v1/chat/completions")
        return fake_text("ok")

    transport = FakeTransport(respond)
    llm = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=transport, sleep=sleep, clock=clock)
    barrier = threading.Barrier(6)

    def one(_: int) -> str:
        barrier.wait()  # all six calls start inside the outage
        local.t = 0.0
        return llm.chat("answer", Q).content

    with ThreadPoolExecutor(6) as pool:
        assert list(pool.map(one, range(6))) == ["ok"] * 6
    assert len(transport.calls) >= 6 * 4  # every call failed several attempts (2+4+8 s < 20 s) and kept going
    assert endpoint_health() == {}  # no strike: no call ran out of retries


def test_three_calls_that_exhaust_their_retries_latch_the_endpoint():
    now = {"t": 0.0}
    transport = FakeTransport(lambda ep, payload: fake_error(None, "ReadTimeout"))
    llm = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=transport, sleep=lambda s: None,
                    clock=lambda: now["t"])  # fmt: skip
    per_call = []
    for strike in (1, 2):
        before = len(transport.calls)
        with pytest.raises(LLMError, match="still failing after"):
            llm.chat("answer", Q)
        per_call.append(len(transport.calls) - before)
        assert endpoint_health()[LOCAL] == (strike, 0.0)  # not latched yet
    assert min(per_call) > 10  # the second call got the whole budget too (jitter varies the count a little)
    with pytest.raises(LLMError, match="still failing after"):
        llm.chat("answer", Q)
    n = len(transport.calls)
    with pytest.raises(EndpointDown, match="is down: 3 consecutive calls"):
        llm.chat("planner", Q)  # same endpoint: fails fast during the cool-down
    assert len(transport.calls) == n
    now["t"] = 61.0
    with pytest.raises(LLMError, match="still failing after"):
        llm.chat("answer", Q)  # tried again after the cool-down
    assert len(transport.calls) > n


def test_a_call_that_ran_out_on_5xx_is_a_strike_but_429_never_latches():
    llm = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), sleep=lambda s: None,
                    transport=FakeTransport(lambda ep, payload: fake_error(429, "slow down")))  # fmt: skip
    for _ in range(4):
        with pytest.raises(LLMError, match="still failing after"):
            llm.chat("answer", Q)
    assert endpoint_health() == {}  # rate limiting is the endpoint working
    llm.transport = FakeTransport(lambda ep, payload: fake_error(502, "Bad Gateway (proxy: upstream unreachable)"))
    for strike in (1, 2, 3):
        with pytest.raises(LLMError, match="still failing after"):
            llm.chat("answer", Q)
        assert endpoint_health()[LOCAL][0] == strike
    with pytest.raises(EndpointDown):
        llm.chat("answer", Q)


def test_the_latch_is_process_wide_by_endpoint_name_and_base_url():
    """The evaluation builds a client per corpus and repetition: the strikes of one count for all."""
    dead = FakeTransport(lambda ep, payload: fake_error(None, "ConnectError"))
    for _ in range(3):  # three different clients, one strike each
        llm = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=dead, sleep=lambda s: None)
        with pytest.raises(LLMError, match="still failing after"):
            llm.chat("answer", Q)
    fresh = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=FakeTransport([fake_text("never")]))
    with pytest.raises(EndpointDown, match="local_answer"):
        fresh.chat("answer", Q)
    assert fresh.transport.calls == []
    moved = LLMClient(load_config(FIXTURE_CONFIG, ["endpoints.local_answer.base_url=http://127.0.0.1:30009/v1"]),
                      Tracer.null(), transport=FakeTransport([fake_text("other server")]))  # fmt: skip
    assert moved.chat("answer", Q).content == "other server"  # same name, another base URL: its own state


def test_the_retry_budget_is_wall_clock_so_a_hung_server_costs_one_budget():
    """Each attempt hangs until a 600 s read timeout: the call stops after one attempt, not after ~15."""
    now = {"t": 0.0}

    def hung(ep, payload):
        now["t"] += 600.0
        raise fake_error(None, "ReadTimeout calling http://127.0.0.1:30000/v1/chat/completions")

    def sleep(s):
        now["t"] += s

    transport = FakeTransport(hung)
    llm = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=transport, sleep=sleep,
                    clock=lambda: now["t"])  # fmt: skip
    with pytest.raises(LLMError, match=r"still failing after 1 attempts \(600s\)"):
        llm.chat("answer", Q)
    assert len(transport.calls) == 1 and now["t"] == 600.0
    slow = {"n": 0}

    def hung_250(ep, payload):  # 250 s per attempt: two attempts fit, the third would not
        slow["n"] += 1
        now["t"] += 250.0
        raise fake_error(None, "ReadTimeout")

    now["t"] = 0.0
    llm.transport = FakeTransport(hung_250)
    with pytest.raises(LLMError, match="still failing after 3 attempts"):
        llm.chat("planner", Q)
    assert slow["n"] == 3 and now["t"] <= 600.0 + 250.0


def test_a_success_resets_the_strikes():
    state = {"fail": True}

    def respond(ep, payload):
        if state["fail"]:
            raise fake_error(None, "ConnectError")
        return fake_text("ok")

    llm = LLMClient(load_config(FIXTURE_CONFIG), Tracer.null(), transport=FakeTransport(respond), sleep=lambda s: None)
    for _ in range(2):
        with pytest.raises(LLMError):
            llm.chat("answer", Q)
    state["fail"] = False
    assert llm.chat("answer", Q).content == "ok" and endpoint_health() == {}


# --- 3. key preflight per operation -------------------------------------------------------------------------------
CARD = {"short": "GPU runs with their hourly cost", "caveats": [], "example_queries": []}


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "notes.md").write_text("# Pricing\n\nThe H100 cluster costs more per hour than the A100 cluster.\n")
    return root


def card_transport():
    def respond(ep, payload):
        if "response_format" in payload:
            return fake_text(json.dumps(CARD))
        raise AssertionError("no answering call expected")

    return FakeTransport(respond)


def cli_with(monkeypatch, transport, tmp_path):
    from omnirag import cli
    from omnirag.pipeline import OmniRAG

    monkeypatch.setattr(cli, "OmniRAG", functools.partial(OmniRAG, transport=transport))
    return cli, ["--config", str(FIXTURE_CONFIG), "--set", f"paths.runs_dir={tmp_path / 'runs'}"]


def test_cli_ingest_checks_only_the_ingestion_roles(tmp_path, corpus, monkeypatch, capsys):
    monkeypatch.delenv("CS2680_API_KEY")  # verifier_text -> course_api: not an ingestion role
    transport = card_transport()
    cli, common = cli_with(monkeypatch, transport, tmp_path)
    idx = str(tmp_path / "index")
    assert cli.main(["ingest", str(corpus), "--index", idx, *common]) == 0
    assert '"ingested": 1' in capsys.readouterr().out
    n = len(transport.calls)
    assert cli.main(["ask", "Which cluster costs more?", "--index", idx, *common,
                     "--set", "verify.text_fallback_role=null"]) == 1  # no fallback: ask needs the verifier
    err = capsys.readouterr().err
    assert "role 'verifier_text' -> endpoint 'course_api' needs environment variable CS2680_API_KEY" in err
    assert len(transport.calls) == n
    # an ingestion role without its key: ingest fails before any work
    vision_api = ["--set", "roles.local.vision=course_api"]
    assert cli.main(["ingest", str(corpus), "--index", str(tmp_path / "i2"), *common, *vision_api]) == 1
    assert "role 'vision' -> endpoint 'course_api'" in capsys.readouterr().err
    assert len(transport.calls) == n and not (tmp_path / "i2").exists()


def test_serve_checks_answering_roles_and_ingestion_roles_only_with_allow_ingest(tmp_path, monkeypatch, capsys):
    import uvicorn

    served = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: served.append(kw))
    cli, common = cli_with(monkeypatch, card_transport(), tmp_path)
    idx = str(tmp_path / "index")
    vision_api = ["--set", "roles.local.vision=course_api", "--set", "components.verification=false"]
    monkeypatch.delenv("CS2680_API_KEY")  # now only vision (an ingestion role) lacks its key
    assert cli.main(["serve", "--index", idx, *common, *vision_api]) == 0 and len(served) == 1
    assert cli.main(["serve", "--index", idx, "--allow-ingest", *common, *vision_api]) == 1
    assert "role 'vision'" in capsys.readouterr().err and len(served) == 1
    assert cli.main(["serve", "--index", idx, *common, "--set", "verify.text_fallback_role=null"]) == 1  # verifier key
    assert "role 'verifier_text'" in capsys.readouterr().err and len(served) == 1


def test_answer_checks_keys_before_any_model_work_not_the_constructor(tmp_path, corpus, monkeypatch):
    from omnirag.config import ConfigError
    from omnirag.pipeline import OmniRAG

    transport = card_transport()
    rag = OmniRAG(load_config(FIXTURE_CONFIG), tmp_path / "index", run_dir=tmp_path / "run", transport=transport)
    rag.ingest(corpus)
    n, embeds = len(transport.calls), len(transport.embed_calls)
    monkeypatch.delenv("OMNIRAG_LOCAL_KEY")  # answer, embed, verifier_num -> local endpoints
    with pytest.raises(ConfigError, match="OmniRAG answering cannot run: role 'embed'"):
        rag.answer("Which cluster costs more?")
    assert (len(transport.calls), len(transport.embed_calls)) == (n, embeds)
    assert {r.get("qid") for r in rag.tracer.records()} == {"ingest"}  # no span of the question
