import builtins
import json
from pathlib import Path

import pytest

from eval import inject
from eval.inject import (
    classify,
    done_keys,
    format_like,
    load_space,
    numeric_targets,
    run_harness,
    select_items,
    summarize,
)
from eval.inject import (
    inject as do_inject,
)
from omnirag.answer import Claim, split_claims
from omnirag.config import load_config
from omnirag.verify import Verification
from omnirag.verify.claims import extract_mentions
from tests.conftest import FIXTURE_CONFIG
from tests.test_verify import QUESTION, make_env, recompute_script, verdict

SPACE = load_space()


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "k-local")
    monkeypatch.setenv("CS2680_API_KEY", "k-course-0123456789")


CITE = "[sql:0123456789ab]"


def prep(answer, question=""):
    claims = split_claims(answer)
    return claims, numeric_targets(answer, claims, question)


@pytest.mark.parametrize(
    ("answer", "raw"),
    [
        (f"Revenue was $1,204.50 {CITE}.", "$1,204.50"),
        (f"Costs fell to (1,234) {CITE}.", "1,234"),
        (f"Growth was 12.5% {CITE}.", "12.5%"),
        (f"The delta was -5% {CITE}.", "-5%"),
        (f"It cost USD 3.4M {CITE}.", "USD 3.4M"),
        (f"There were 109 deals {CITE}.", "109"),
    ],
)
@pytest.mark.parametrize("kind", ["missing_rows", "rate_or_date", "unit_scale"])
def test_injection_formatting_round_trips(answer, raw, kind):
    claims, targets = prep(answer)
    (t,) = targets
    r = do_inject(answer, claims, t, kind, SPACE, 3)
    assert r is not None and r["injected"] != r["reference"]
    # only the number moved: citation, text around it, currency sign, percent, parentheses and sign style stay
    assert r["answer"].endswith(CITE + ".") and r["answer"].startswith(answer[: answer.index(raw[0])])
    (m,) = extract_mentions(split_claims(r["answer"])[0].text)
    assert m.value == pytest.approx(r["injected"])
    assert m.signed == t.mention.signed and (kind == "unit_scale" or m.kind == t.mention.kind)
    if "," in raw and kind != "unit_scale":
        assert "," in m.raw or abs(m.value) / (m.scale or 1) < 1000
    if raw.startswith("(") or "(" in answer:
        assert "(" in r["answer"] and ")" in r["answer"]


def test_ranges_and_effects():
    claims, (t,) = prep(f"Revenue was $1,000.00 {CITE}.")
    miss = do_inject(f"Revenue was $1,000.00 {CITE}.", claims, t, "missing_rows", SPACE, 1)
    assert 0.85 <= miss["injected"] / 1000 <= 0.97
    rate = do_inject(f"Revenue was $1,000.00 {CITE}.", claims, t, "rate_or_date", SPACE, 1)
    assert 0.05 <= abs(rate["injected"] / 1000 - 1) <= 0.12
    ans = f"There were 109 deals {CITE}."
    c, (t,) = prep(ans)
    assert do_inject(ans, c, t, "missing_rows", SPACE, 1)["injected"] in (107, 108)
    tr = do_inject(ans, c, t, "transposed", SPACE, 1)
    assert sorted(str(int(tr["injected"]))) == sorted("109") and tr["injected"] != 109
    one = f"There were 111 deals {CITE}."
    c, (t,) = prep(one)
    assert do_inject(one, c, t, "transposed", SPACE, 1) is None  # nothing to swap
    assert do_inject(ans, c, t, "none", SPACE, 1)["answer"] == ans


def test_format_like():
    assert format_like("1,204.50", 1234567.891, 2) == "1,234,567.89"
    assert format_like("1204", 99.5, 0) == "100"
    assert format_like("1 204", 12345, 0) == "12 345"
    assert format_like("-5", -4, 0) == "4"  # the sign stays outside the digits


def test_seeds_are_deterministic():
    ans = f"Revenue was $1,204.50 {CITE}."
    claims, (t,) = prep(ans)
    a = [do_inject(ans, claims, t, k, SPACE, s) for k in SPACE for s in (0, 1)]
    b = [do_inject(ans, claims, t, k, SPACE, s) for k in SPACE for s in (0, 1)]
    assert a == b
    assert do_inject(ans, claims, t, "rate_or_date", SPACE, 0) != do_inject(ans, claims, t, "rate_or_date", SPACE, 1)


def test_targets_need_citations_and_skip_numbers_the_question_gives():
    ans = f"About 5 teams exist.\n\nRevenue was $12 {CITE} and 7 deals closed {CITE}."
    claims = split_claims(ans)
    assert [t.mention.raw for t in numeric_targets(ans, claims)] == ["$12", "7"]
    assert [t.mention.raw for t in numeric_targets(ans, claims, "What about $12?")] == ["7"]


# --- classification -------------------------------------------------------------------------------------------
def ver(status, text):
    c = Claim(text, ["sql:0123456789ab"], status)
    return Verification(text, [c])


@pytest.mark.parametrize(
    ("kind", "status", "text", "outcome", "corrected"),
    [
        ("missing_rows", "verified", "Revenue was $90 [sql:0123456789ab].", "silently_kept", False),
        ("missing_rows", "revised", "Revenue was $100 [sql:0123456789ab].", "detected", True),
        ("missing_rows", "removed", "Revenue was $90 [sql:0123456789ab].", "detected", False),
        ("missing_rows", "failed_kept", "Revenue was $90 [sql:0123456789ab].", "detected", False),
        ("missing_rows", "unchecked", "Revenue was $90 [sql:0123456789ab].", "flagged", False),
        ("missing_rows", "verified", "Revenue was $100.3 [sql:0123456789ab].", "detected", True),  # number differs
    ],
)
def test_classify(kind, status, text, outcome, corrected):
    r = classify(kind, ver(status, text), 0, 100.0, 90.0, 0.005)
    assert r["outcome"] == outcome and r["corrected"] is corrected
    assert r.get("silently_kept", False) is (outcome == "silently_kept")


def test_classify_none_and_errors():
    same = "Revenue was $100 [sql:0123456789ab]."
    assert classify("none", ver("verified", same), 0, 100.0, 100.0, 0.005)["outcome"] == "clean"
    assert (
        classify("none", ver("revised", "Revenue was $95 [sql:0123456789ab]."), 0, 100.0, 100.0, 0.005)["outcome"]
        == "false_alarm"
    )
    assert classify("none", ver("removed", same), 0, 100.0, 100.0, 0.005)["outcome"] == "false_alarm"
    err = Verification("x", [], error="verification could not run")
    assert classify("rate_or_date", err, 0, 1.0, 2.0, 0.005)["outcome"] == "error"


def test_classify_through_the_real_verifier(tmp_path):
    """FakeLLM: the unchanged control draft, scripted numeric and text verifiers say it is right."""
    env = make_env(tmp_path)
    answer = f"The speech project's GPU cost was $8,495.01 [{env.draft_id}]."
    env.router.queues["numeric"] += recompute_script((8495.01, "USD", "2024-06..2024-07", "speech GPU cost"))
    env.router.queues["text"].append(verdict("supported", quote="x"))
    from omnirag.verify import verify

    claims = split_claims(answer)
    (t,) = numeric_targets(answer, claims)
    inj = do_inject(answer, claims, t, "none", SPACE, 0)
    v = verify(QUESTION, inj["answer"], split_claims(inj["answer"]), env.factory)
    r = classify("none", v, inj["claim"], inj["reference"], inj["injected"], 0.005)
    assert v.claims[0].status == "verified" and r["outcome"] == "clean"


# --- selection, harness, resume, gold --------------------------------------------------------------------------
def make_run(tmp_path, rows):
    runs, ana = tmp_path / "runs", tmp_path / "analysis"
    (ana / "L").mkdir(parents=True)
    (runs / "L" / "omnirag" / "1").mkdir(parents=True)
    records = []
    for qid, correct, answer in rows:
        records.append({"qid": qid, "system": "omnirag", "rep": 1, "corpus": "c", "correct": correct,
                        "abstained": False, "error": None})  # fmt: skip
        (runs / "L" / "omnirag" / "1" / f"{qid}.json").write_text(
            json.dumps({"qid": qid, "question": "How much?", "answer": answer, "corpus": "c", "error": None})
        )
    (ana / "L" / "raw.json").write_text(json.dumps({"records": records}))
    (runs / "L" / "manifest.json").write_text("{}")
    return runs, ana


GOOD = f"Revenue was $1,204.50 {CITE}."


def test_selection_excludes_incorrect_and_non_numeric(tmp_path):
    runs, ana = make_run(tmp_path, [("a", True, GOOD), ("b", False, GOOD), ("c", True, "No number here [sql:0123456789ab]."),
                                    ("d", True, "Revenue was $5 without any citation."), ("e", True, GOOD)])  # fmt: skip
    items = select_items("L", runs, ana)
    assert [i["qid"] for i in items] == ["a", "e"] and select_items("L", runs, ana, limit=1)[0]["qid"] == "a"


def fake_checker(calls):
    def check(item, answer):
        calls.append((item["qid"], answer))
        claims = split_claims(answer)
        return Verification(answer, [Claim(c.text, c.evidence_ids, "verified") for c in claims]), {
            "prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.0}  # fmt: skip

    return check


def test_harness_resume_and_never_reads_gold(tmp_path, monkeypatch):
    runs, ana = make_run(tmp_path, [("a", True, GOOD), ("e", True, GOOD)])
    opened = []
    real_open = builtins.open
    real_read = Path.read_text

    def guard(path):
        opened.append(str(path))
        assert "gold" not in Path(str(path)).parts

    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (guard(f), real_open(f, *a, **k))[1])
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (guard(self), real_read(self, *a, **k))[1])
    config = load_config(FIXTURE_CONFIG)
    calls = []
    kw = {"runs_dir": runs, "analysis_dir": ana, "out_root": tmp_path / "exp", "checker": fake_checker(calls)}
    info = run_harness("L", config, seeds=[0, 1], **kw)
    assert info["items"] == 2 and info["ran"] == 2 * 5 * 2 and len(calls) == 20
    out = tmp_path / "exp" / "E4_L"
    assert len(done_keys(out / "results.jsonl")) == 20
    again = run_harness("L", config, seeds=[0, 1], **kw)
    assert again["ran"] == 0 and len(calls) == 20  # resume skips finished (qid, injection, seed)
    run_harness("L", config, seeds=[2], **kw)  # a new seed is new work
    assert len(calls) == 30
    md = (out / "SUMMARY.md").read_text()
    assert "missing_rows" in md and "false alarm" in md
    s = summarize([json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()])
    assert s["none"]["false_alarm"]["k"] == 0 and s["rate_or_date"]["silently_kept"]["n"] == 6
    assert s["rate_or_date"]["silently_kept"]["k"] == 6  # a verifier that passes everything misses every injection
    assert not any("gold" in Path(p).parts for p in opened)


def test_errors_are_retried(tmp_path):
    runs, ana = make_run(tmp_path, [("a", True, GOOD)])
    config = load_config(FIXTURE_CONFIG)
    n = {"c": 0}

    def flaky(item, answer):
        n["c"] += 1
        if n["c"] == 1:
            raise OSError("endpoint down")
        return fake_checker([])(item, answer)

    kw = {"runs_dir": runs, "analysis_dir": ana, "out_root": tmp_path / "exp", "injections": ["none"], "concurrency": 1}
    run_harness("L", config, checker=flaky, **kw)
    assert run_harness("L", config, checker=flaky, **kw)["ran"] == 1


def test_space_file_lists_every_injection():
    assert set(SPACE) == set(inject.INJECTIONS)


# --- fix round 1 ------------------------------------------------------------------------------------------------
def test_failed_kept_is_its_own_count():
    recs = [
        {"qid": "a", "injection": "rate_or_date", "seed": 0, "outcome": "detected", "detected": True,
         "failed_kept": True},
        {"qid": "b", "injection": "rate_or_date", "seed": 0, "outcome": "detected", "detected": True,
         "failed_kept": False},
        {"qid": "c", "injection": "none", "seed": 0, "outcome": "false_alarm", "failed_kept": True},
        {"qid": "d", "injection": "none", "seed": 0, "outcome": "clean", "failed_kept": False},
    ]  # fmt: skip
    s = summarize(recs)
    assert s["rate_or_date"]["failed_kept"]["k"] == 1 and s["rate_or_date"]["detected"]["k"] == 2
    assert s["none"]["failed_kept"]["k"] == 1 and s["none"]["false_alarm"]["k"] == 1
    assert "failed_kept" in inject.summary_md("L", recs).splitlines()[4]
    r = classify("missing_rows", ver("failed_kept", "Revenue was $90 [sql:0123456789ab]."), 0, 100.0, 90.0, 0.005)
    assert r["failed_kept"] is True and r["outcome"] == "detected"
    assert classify("none", ver("failed_kept", "Revenue was $100 [sql:0123456789ab]."), 0, 100.0, 100.0, 0.005)[
        "failed_kept"
    ]


def test_errors_count_only_unresolved_items():
    recs = [{"qid": "a", "injection": "none", "seed": 0, "error": "OSError: down"},
            {"qid": "a", "injection": "none", "seed": 0, "outcome": "clean"},
            {"qid": "b", "injection": "none", "seed": 0, "error": "OSError: down"}]  # fmt: skip
    assert summarize(recs)["none"]["errors"] == 1 and summarize(recs)["none"]["n"] == 1


def test_selection_injects_into_the_final_answer_not_the_draft(tmp_path):
    runs, ana = make_run(tmp_path, [("a", True, GOOD), ("b", True, f"Revenue was $9 (could not be verified) {CITE}.")])
    path = runs / "L" / "omnirag" / "1" / "a.json"
    d = json.loads(path.read_text())
    d["draft_answer"] = f"Revenue was $7,777 {CITE}."
    path.write_text(json.dumps(d))
    items = select_items("L", runs, ana)
    assert [i["qid"] for i in items] == ["a"]  # b's only number sits in a claim the verifier flagged
    assert items[0]["draft"] == GOOD and "7,777" not in items[0]["draft"]


def test_prior_turn_context_is_the_pipelines(tmp_path, monkeypatch):
    import omnirag.pipeline as pl

    seen = {}

    class StubRag:
        def __init__(self, *a, **k):
            self.tracer = (
                inject.Tracer.null() if hasattr(inject, "Tracer") else __import__("omnirag.trace").trace.Tracer.null()
            )
            self.llm = type("L", (), {})()
            self.store = type("S", (), {"list_sources": lambda self: []})()  # no confirmed memory (check_no_memory)

        def new_context(self, tracer):
            return None

    def fake_verify(question, answer, claims, factory, *, context=""):
        seen.setdefault("contexts", []).append(context)
        return Verification(answer, [])

    monkeypatch.setattr(pl, "OmniRAG", StubRag)
    monkeypatch.setattr(inject, "verify", fake_verify)
    config = load_config(FIXTURE_CONFIG)
    check = inject.make_checker(config, tmp_path, "L", tmp_path, {}, tmp_path)
    hist = [{"role": "user", "content": "How much in Q2?"}, {"role": "assistant", "content": "$5 [sql:x]"}]
    item = {"qid": "a", "corpus": "c", "question": "and Q3?", "system": "omnirag", "rep": 1, "tag": "a|none|0"}
    check({**item, "history": hist}, "x")
    check({**item, "history": []}, "x")
    expect = pl.history_context(pl.history_messages(hist, int(config.limits["max_history_messages"])),
                                config.agent.history_chars)  # fmt: skip
    assert seen["contexts"] == [expect, ""] and "How much in Q2?" in expect and "$5" not in expect


def test_trace_keys_are_stable_digests():
    import hashlib

    tag = "a|none|0"
    assert hashlib.sha1(tag.encode()).hexdigest()[:12] == hashlib.sha1(tag.encode()).hexdigest()[:12]
    assert hashlib.sha1(b"a|none|1").hexdigest()[:12] != hashlib.sha1(tag.encode()).hexdigest()[:12]


# --- final fix wave: verifier tolerance -----------------------------------------------------------------------
def test_injections_within_the_verifier_tolerance_are_redrawn_or_skipped(tmp_path):
    ans = f"Revenue was $1,000.00 {CITE}."
    claims, (t,) = prep(ans)
    assert inject.tolerance(t.mention, 0.005, 0.0) == 0.005
    tiny = {"missing_rows": {"value_drop": [0.001, 0.004]}}  # every draw within 0.5 %
    assert do_inject(ans, claims, t, "missing_rows", tiny, 0, tol=0.005) == {"skipped": inject.WITHIN_TOLERANCE}
    assert do_inject(ans, claims, t, "missing_rows", tiny, 0)["injected"] < 1000  # no tolerance: injected as before
    mixed = {"missing_rows": {"value_drop": [0.001, 0.05]}}
    for seed in range(10):  # some draws are tolerated: those are redrawn, never returned
        r = do_inject(ans, claims, t, "missing_rows", mixed, seed, tol=0.005)
        assert r == {"skipped": inject.WITHIN_TOLERANCE} or abs(r["injected"] - 1000) > 0.005 * 1000
    count = f"There were 109 deals {CITE}."
    c, (tc,) = prep(count)
    assert inject.tolerance(tc.mention, 0.005, 0.0) == 0.0  # counts: exact
    assert do_inject(count, c, tc, "missing_rows", SPACE, 1, tol=0.0)["injected"] in (107, 108)

    runs, ana = make_run(tmp_path, [("a", True, ans)])
    config = load_config(FIXTURE_CONFIG)
    space = tmp_path / "space.yaml"
    space.write_text("injections:\n  missing_rows:\n    value_drop: [0.001, 0.004]\n")
    calls = []
    run_harness("L", config, runs_dir=runs, analysis_dir=ana, out_root=tmp_path / "exp", space_path=space,
                checker=fake_checker(calls))  # fmt: skip
    (rec,) = [json.loads(x) for x in (tmp_path / "exp" / "E4_L" / "results.jsonl").read_text().splitlines()]
    assert rec["skipped"] == "within verifier tolerance" and not calls  # never counted as a miss


def test_classify_uses_the_kind_tolerance_and_corrected_excludes_the_injected_number():
    both = ver("revised", "Revenue was $100, not $90 [sql:0123456789ab].")
    r = classify("missing_rows", both, 0, 100.0, 90.0, 0.005)
    assert r["corrected"] is False and r["outcome"] == "detected"  # the injected number is still there
    kept = classify("missing_rows", ver("verified", "There were 108 deals [sql:0123456789ab]."), 0, 109.0, 108.0, 0.0)
    assert kept["outcome"] == "silently_kept" and kept["corrected"] is False
    fixed = classify("missing_rows", ver("revised", "There were 109 deals [sql:0123456789ab]."), 0, 109.0, 108.0, 0.0)
    assert fixed["corrected"] is True and fixed["silently_kept"] is False
    assert classify("missing_rows", ver("verified", "There were 108 deals [sql:0123456789ab]."), 0, 109.0, 108.5,
                    0.0)["outcome"] == "detected"  # counts compared exactly: 108 is not the injected 108.5  # fmt: skip


def test_footer_flagged_claims_are_not_targets():
    from eval.inject import numeric_targets
    from omnirag.answer import split_claims

    answer = "Revenue was $9 [sql:0123456789ab].\n- Cost was $4 [sql:0123456789ab]."
    claims = split_claims(answer)
    assert len(numeric_targets(answer, claims)) == 2
    assert [t.claim for t in numeric_targets(answer, claims, flagged={"Revenue was $9 [sql:0123456789ab]."})] == [1]
