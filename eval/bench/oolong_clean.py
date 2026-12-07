"""Clean OOLONG slices (2026-12-03): a dev half and a held-out half from source datasets that `bench_oolong` does not
use, built and scored exactly like `bench_oolong` (see `eval/bench/oolong.py` for the data, the corpus layout and the
gold types).

Why: the OOLONG fixes of rounds 6-8 were designed on `bench_oolong` failures (review 12 section 1e), so its numbers
are test-informed. These two sets come from the six other source datasets of the same test split, so no system has
seen them. `bench_oolong_dev` is the only OOLONG data freeze-8 may be tuned on; `bench_oolong_heldout` is run once.

Selection, by rule and seed only (no system output is read):
1. Sources: the test split's eight source datasets minus the two of `bench_oolong` (chosen by `oolong.select_windows`),
   sorted by name, then shuffled with the seed `oolong-clean:sources`. The first three go to dev, the next three to
   held-out, so the halves share no source dataset.
2. Lengths: each half covers 32K, 128K and 512K, one source per length, in the shuffled order (first source of the
   half at 32K, second at 128K, third at 512K).
3. Window: for each (length, source), the window with the lowest `context_window_id`, and all its 25 questions.
   3 windows x 25 = 75 questions per half.

Corpus names follow `oolong_<length>_<source>`, so they cannot collide with `bench_oolong` corpora (different sources).
Parsing: some sources (imdb reviews) have line breaks inside a record's text, which `oolong.parse_context` (one
record per line, enough for the `bench_oolong` sources) rejects. `parse_context` here reads a record from its
`Date: ` line to the first line that ends with ` || Label: <label>`, keeping the inner line breaks in `Instance` (the
CSV quotes them). It checks that every line of the record block belongs to a record and that the number of records
equals the count the window's description states. On one-line records it gives exactly `oolong.parse_context`'s
output.
"""

from __future__ import annotations

import re
from pathlib import Path

from eval.bench import oolong
from eval.bench.common import BenchItem
from eval.public.common import reset_dir, seeded_order

BENCH = oolong.BENCH  # same template: identical gold format and scoring
DEV, HELDOUT = "bench_oolong_dev", "bench_oolong_heldout"
SETS = (DEV, HELDOUT)
SEED = "oolong-clean:sources"
PER_HALF = 3
_STATED = re.compile(r"contain (\d+) ")
_HEAD = re.compile(r"^Date: (?P<date>.*?) \|\| User: (?P<user>\d+) \|\| Instance: (?P<text>.*)$", re.DOTALL)
_TAIL = re.compile(r"^(?P<text>.*) \|\| Label: (?P<label>[^|]*)$", re.DOTALL)


def used_sources(index: list[dict]) -> list[str]:
    return sorted({source for _, source, _ in oolong.select_windows(index)})


def select(index: list[dict]) -> dict[str, list[tuple[int, str, int]]]:
    """{set: [(length, source, window)]} by the rule in the module docstring."""
    used = used_sources(index)
    pool = seeded_order(sorted({e["dataset"] for e in index} - set(used)), SEED)
    if len(pool) < 2 * PER_HALF:
        raise ValueError(f"only {len(pool)} unused source datasets")
    out: dict[str, list[tuple[int, str, int]]] = {}
    for set_name, sources in ((DEV, pool[:PER_HALF]), (HELDOUT, pool[PER_HALF : 2 * PER_HALF])):
        out[set_name] = []
        for length, source in zip(oolong.LENGTHS, sources, strict=True):
            windows = {e["window"] for e in index if e["context_len"] == length and e["dataset"] == source}
            if not windows:
                raise ValueError(f"no {source} window at length {length}")
            out[set_name].append((length, source, min(windows)))
    return out


def parse_context(text: str) -> tuple[list[dict], str]:
    """(records in order, the description: every line outside the record block, verbatim)."""
    lines = text.splitlines()
    starts = [k for k, line in enumerate(lines) if line.startswith("Date: ")]
    if not starts:
        raise ValueError("no record lines")
    records: list[dict] = []
    k, end = starts[0], starts[0]
    while k < len(lines) and lines[k].startswith("Date: "):
        j = k
        while j < len(lines) and not _TAIL.match(lines[j]):
            j += 1
        if j == len(lines):
            raise ValueError(f"record without a label: {lines[k][:120]!r}")
        block = "\n".join(lines[k : j + 1])
        head = _HEAD.match(block)
        tail = _TAIL.match(block)
        if not head or not tail:
            raise ValueError(f"unparsed record: {block[:120]!r}")
        inner = _TAIL.match(head["text"])
        if inner is None:
            raise ValueError(f"unparsed record: {block[:120]!r}")
        records.append({"Date": head["date"], "User": head["user"], "Instance": inner["text"],
                        "Label": inner["label"]})  # fmt: skip
        k = end = j + 1
    rest = lines[end:]
    if any(line.startswith("Date: ") for line in rest):
        raise ValueError("record lines after the record block")
    description = "\n".join(lines[: starts[0]] + rest).strip()
    check_count(records, description)
    return records, description


def check_count(records: list[dict], description: str) -> None:
    m = _STATED.search(description)
    if m and int(m[1]) != len(records):
        raise ValueError(f"parsed {len(records)} records, the description states {m[1]}")


def build(cache: Path, corpora_dir: Path) -> tuple[dict[str, list[BenchItem]], dict[str, dict]]:
    index = oolong.shard_index(cache)
    sets: dict[str, list[BenchItem]] = {}
    sources: dict[str, dict] = {}
    for set_name, windows in select(index).items():
        sets[set_name] = []
        for length, source, window in windows:
            rows, context = oolong.window_data(cache, index, length, source, window)
            records, description = parse_context(context)
            corpus = oolong.corpus_name(length, source)
            files = reset_dir(Path(corpora_dir) / corpus / "files")
            (files / "data.csv").write_text(oolong.records_csv(records), encoding="utf-8")
            (files / "README.md").write_text(oolong.readme(description, len(records)), encoding="utf-8")
            sets[set_name] += oolong.items_for_window(rows, length, source, window)
            chars = sum(p.stat().st_size for p in files.iterdir())
            sources[corpus] = {**oolong.SOURCES, "source_dataset": source, "context_len": length, "window": window,
                               "records": len(records), "set": set_name, "selection_seed": SEED,
                               "corpus_bytes": chars, "tokens_est_chars_div4": chars // 4}  # fmt: skip
    return sets, sources
