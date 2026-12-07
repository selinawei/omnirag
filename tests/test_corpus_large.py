"""The scale parameter of the corpus generator and the multi-source sets core_large / core_large_dev.

- The base scale is unchanged: core_easy, core_hard and dev rebuild byte for byte to the corpora captured before the
  scale parameter existed (`fixtures/corpus_base_hashes.json`, taken from the manifests the old generator wrote).
- The large sets spread their records over several formats, every run is recorded in exactly one source, and their
  aggregation questions read hundreds of records.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from eval.corpus_gen.build import MANIFEST, build_corpus, file_hashes, world_fingerprint, world_of
from eval.corpus_gen.questions import BASE_SETS, SETS, records_note, run_records, set_records
from eval.corpus_gen.recompute import Corpus
from eval.corpus_gen.render_docs import BURST_RULE, INTERACTIVE_RULE, LONDON_EXPENSES_RULE
from eval.corpus_gen.render_structured import LONDON_EXPENSES_XLSX
from eval.corpus_gen.util import estimate_tokens, extract_text
from eval.corpus_gen.world import BASE, LARGE, LEGACY_TABLE, build_world
from eval.systems.text import corpus_texts

FIXTURE = Path(__file__).parent / "fixtures" / "corpus_base_hashes.json"
LARGE_SETS = tuple(name for name, qset in SETS.items() if qset.scale == "large")


@pytest.fixture(scope="module")
def corpora(tmp_path_factory):
    out = tmp_path_factory.mktemp("corpora")
    for name in (*BASE_SETS, *LARGE_SETS):
        build_corpus(name, out)
    return out


def committed_gold(name):
    path = Path(__file__).parents[1] / "eval" / "gold" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------------------------- base is unchanged


def test_base_sets_are_the_sets_captured_in_the_fixture():
    assert set(BASE_SETS) == set(json.loads(FIXTURE.read_text())["sets"]) == {"core_easy", "core_hard", "dev"}


@pytest.mark.parametrize("name", BASE_SETS)
def test_base_sets_rebuild_byte_identically(corpora, name):
    expected = json.loads(FIXTURE.read_text())["sets"][name]
    qset = SETS[name]
    assert (qset.seed, qset.difficulty, qset.scale) == (expected["seed"], expected["difficulty"], "base")
    root = corpora / name
    assert file_hashes(root / "files", corpus_only=True) == expected["files"]
    assert hashlib.sha256((root / "_gen" / "charts.json").read_bytes()).hexdigest() == expected["charts_json_sha256"]
    assert world_fingerprint(world_of(name)) == expected["world_sha256"]


def test_base_scale_is_the_default_and_keeps_the_world_json():
    assert (
        build_world(7, "hard").to_json()
        == build_world(7, "hard", BASE).to_json()
        == build_world(7, "hard", "base").to_json()
    )
    assert '"partition"' not in build_world(7, "hard").to_json()
    assert '"partition"' in build_world(7, "hard", LARGE).to_json()


# ------------------------------------------------------------------------------------------------- large world


@pytest.mark.parametrize("name", LARGE_SETS)
def test_large_world_spreads_runs_over_every_source(name):
    world = world_of(name)
    assert world.multi_source and world.hard
    sources = Counter(world.run_source(r) for r in world.counted_runs())
    assert set(sources) == {"runs", LEGACY_TABLE, "burst", "interactive"}
    assert all(count >= 300 for count in sources.values())
    assert len(world.conflicts) == 4 and len({c.subject for c in world.conflicts}) == 4
    assert all(not r.retracted or r.partition == "main" for r in world.runs)
    small = {r.run_id for r in world.runs if r.partition == "interactive"}
    assert all(
        r.num_gpus <= 2 and r.gpu_hours is not None and r.gpu_hours <= 16 for r in world.runs if r.run_id in small
    )


@pytest.mark.parametrize("name", LARGE_SETS)
def test_large_world_has_violations_outside_the_database(name):
    world = world_of(name)
    violations = [
        r for r in world.counted_runs() if r.gpu_hours is not None and r.gpu_hours > 512 and not r.approval_id
    ]
    sources = Counter(world.run_source(r) for r in violations)
    assert sources["burst"] >= 1 and sources[LEGACY_TABLE] >= 1 and sources["runs"] >= 1


def test_large_sets_use_different_worlds():
    test, dev = (world_of(name) for name in LARGE_SETS)
    assert SETS["core_large"].seed != SETS["core_large_dev"].seed
    assert world_fingerprint(test) != world_fingerprint(dev)


# ------------------------------------------------------------------------------------------------ large corpora


@pytest.mark.parametrize("name", LARGE_SETS)
def test_large_corpus_size_and_formats(corpora, name):
    manifest = json.loads((corpora / name / MANIFEST).read_text(encoding="utf-8"))
    formats = Counter(entry["format"] for entry in manifest["files"])
    assert {"sqlite", "csv", "xlsx", "pdf", "docx", "pptx", "eml", "markdown", "png", "jpg"} <= set(formats)
    assert formats["eml"] == 10 and formats["pptx"] == 8
    # chars/4; about 500k tokens with the Claude tokenizer, well under a 1M context
    assert 220_000 <= manifest["total_tokens"] == estimate_tokens(corpora / name / "files") <= 280_000


@pytest.mark.parametrize("name", LARGE_SETS)
def test_every_counted_run_is_recorded_in_exactly_one_source(corpora, name):
    world = world_of(name)
    with Corpus(corpora / name) as corpus:
        months = [f"2026-{m:02d}" for m in range(1, 11)]
        found = Counter(r.run_id for r in corpus.runs(months))
    assert all(count == 1 for count in found.values())
    assert set(found) == {r.run_id for r in world.counted_runs()}


@pytest.mark.parametrize("name", LARGE_SETS)
def test_large_policies_state_where_the_records_are(corpora, name):
    files = corpora / name / "files"
    compute = " ".join(extract_text(files / "policies" / "compute_usage_policy.pdf").split())
    assert " ".join(BURST_RULE.split()) in compute and " ".join(INTERACTIVE_RULE.split()) in compute
    travel = [" ".join(extract_text(p).split()) for p in sorted((files / "policies").glob("travel_policy*.pdf"))]
    assert all(" ".join(LONDON_EXPENSES_RULE.split()) in text for text in travel)
    assert (files / LONDON_EXPENSES_XLSX).is_file()


@pytest.mark.parametrize("name", LARGE_SETS)
def test_large_build_is_deterministic(corpora, tmp_path, name):
    build_corpus(name, tmp_path)
    assert file_hashes(tmp_path / name) == file_hashes(corpora / name)


# ------------------------------------------------------------------------------------------------ large questions


def test_large_gold_notes_count_the_records_read():
    world = world_of("core_large")
    _, gold = set_records(world, SETS["core_large"])
    assert gold == committed_gold("core_large")
    for g in gold:
        if g["template"].startswith("U"):
            assert "Records read" not in g["note"]
        else:
            assert "Records read: " in g["note"]


def test_large_aggregations_read_hundreds_of_records_across_formats():
    """A1-A3 read 100+ run records each from the database, the burst statements and the weekly notes."""
    counts: dict[str, list[int]] = {}
    sources: set[str] = set()
    for g in committed_gold("core_large"):
        if "Records read: " not in g["note"]:
            continue
        tail = g["note"].split("Records read: ")[1]
        counts.setdefault(g["template"], []).append(int(tail.split(" ")[0]))
        sources |= {part.rsplit(" ", 1)[0] for part in tail.split(" (", 1)[1].rstrip(").").split(", ")}
        if g["template"] in ("A1", "A2", "A3"):
            assert {"eml burst statements", "md weekly-note tables"} <= {
                part.rsplit(" ", 1)[0] for part in tail.split(" (", 1)[1].rstrip(").").split(", ")
            }, g["id"]
    assert min(counts["A1"]) >= 150 and min(counts["A2"]) >= 120 and min(counts["A3"]) >= 100
    assert min(counts["A6"]) >= 50 and min(counts["A8"]) >= 40
    assert {"db runs", f"db {LEGACY_TABLE}", "eml burst statements", "md weekly-note tables", "csv expenses",
            "xlsx London expenses"} <= sources  # fmt: skip


def test_records_note_format():
    world = world_of("core_large")
    runs = [r for r in world.counted_runs() if world.run_source(r) == LEGACY_TABLE][:5]
    assert records_note(run_records(world, runs)) == f"Records read: 5 (db {LEGACY_TABLE} 5)."


def test_text_baselines_read_the_slide_decks_and_the_emails(corpora):
    """Full-read and BM25 (`corpus_texts`) see the report decks as text and the statements as raw e-mail text."""
    files, notes, raw = corpus_texts(corpora / "core_large" / "files")
    texts = dict(files)
    assert not [n for n in notes if not n["note"].startswith("image:")]
    decks = [rel for rel in texts if rel.endswith(".pptx")]
    assert len(decks) == 8 and all("GPU spend (USD, preliminary)" in texts[rel] for rel in decks)
    assert sum("Approved headcount for 2027:" in texts[rel] for rel in decks) == 4  # every Q3 deck
    assert sorted(raw) == sorted(rel for rel in texts if rel.endswith(".eml")) and len(raw) == 10
    assert all("run_id,project_code,owner_email" in texts[rel] for rel in raw)
