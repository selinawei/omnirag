"""Clean DataBench slices (2026-12-03): a dev half and a held-out half from tables that `bench_databench` does not
use, built and scored exactly like `bench_databench` (see `eval/bench/databench.py` for the corpus layout and the
official comparison rules behind the gold).

Why: the round-7 DataBench list fix was designed on `bench_databench` failures (review 12 section 1e). These tables
were never run by any system. `bench_databench_dev` is the only DataBench data freeze-8 may be tuned on;
`bench_databench_heldout` is run once.

Measurements (`databench_survey.json`, committed): for every table at the pinned revision, the rows, the CSV
characters and the o200k token count of the CSV that `databench.write_table` writes (tiktoken o200k_base is the GPT
tokenizer; the 2026-12-01 billed GPT-5 mini counts of the eight used tables agree with it within 4%). Claude's
tokenizer gives up to ~1.4x more tokens on these CSVs, so the 1M band is bounded by characters as well.

Selection, by rule and seed only (no system output is read):
1. Pool: all tables minus the eight of `bench_databench`; minus near-duplicates (same row count and one column set
   contains the other's) of a used table or of a lower-numbered pool table; minus tables under 1,000 rows; minus
   tables with a gold list item that is missing (none here besides the rule in `databench.py`, which drops only the
   question).
2. Bands, as in `bench_databench`: `fits_all` = at most 200K o200k tokens and at most 400K characters (GPT-5 mini's
   chars/4 gate of 100K); `fits_1m` = more than 272K o200k tokens (GPT-5 mini's whole context), at most 740K o200k tokens
   (the NBA table, the largest table of `bench_databench`, 733K, ran under every 1M-context model) and at most 1.3M
   characters (about 800K Claude tokens at 1.67 chars per token, NBA's measured ratio).
3. Within each band the eligible tables are sorted by name and shuffled with the seed `databench-clean:<band>`.
   Held-out takes the first 3 `fits_all` and the first 1 `fits_1m`; dev takes the next 2 `fits_all` and the next 1
   `fits_1m`. Every question of a selected table is used (null-item questions are left out as in `databench.py`).
"""

from __future__ import annotations

import json
from pathlib import Path

from eval.bench import databench
from eval.bench.common import BenchItem
from eval.public.common import download, reset_dir, seeded_order

BENCH = databench.BENCH
DEV, HELDOUT = "bench_databench_dev", "bench_databench_heldout"
SETS = (DEV, HELDOUT)
SURVEY = Path(__file__).with_name("databench_survey.json")
MIN_ROWS = 1000
FITS_ALL_MAX_TOKENS, FITS_ALL_MAX_CHARS = 200_000, 400_000
FITS_1M_MIN_TOKENS, FITS_1M_MAX_TOKENS, FITS_1M_MAX_CHARS = 272_000, 740_000, 1_300_000
TAKE = {HELDOUT: {"fits_all": 3, "fits_1m": 1}, DEV: {"fits_all": 2, "fits_1m": 1}}  # held-out takes first


def load_survey(path: Path = SURVEY) -> dict[str, dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["tables"]


def band(t: dict) -> str | None:
    if "skipped" in t:
        return None
    if t["o200k"] <= FITS_ALL_MAX_TOKENS and t["chars"] <= FITS_ALL_MAX_CHARS:
        return "fits_all"
    if FITS_1M_MIN_TOKENS < t["o200k"] <= FITS_1M_MAX_TOKENS and t["chars"] <= FITS_1M_MAX_CHARS:
        return "fits_1m"
    return None


def near_duplicates(cache: Path, names: list[str], used: set[str] | frozenset[str] = frozenset()) -> dict[str, str]:
    """{table: the table it duplicates}: same row count and one column set contains the other's. Of a pair, the
    table not in `used` (else the later one by name) is the duplicate."""
    import pandas as pd

    cols = {n: set(pd.read_parquet(cache / n / "all.parquet").columns) for n in names}
    rows = {n: len(pd.read_parquet(cache / n / "all.parquet", columns=[next(iter(cols[n]))])) for n in names}
    out: dict[str, str] = {}
    for i, a in enumerate(names):
        for b in names[:i]:
            if rows[a] == rows[b] and (cols[a] <= cols[b] or cols[b] <= cols[a]):
                if a in used and b not in used:
                    out[b] = a
                else:
                    out[a] = b
    return out


def eligible(survey: dict[str, dict], dups: dict[str, str]) -> dict[str, list[str]]:
    """{band: eligible tables sorted by name} after rules 1-2."""
    used = set(databench.TABLES)
    out: dict[str, list[str]] = {"fits_all": [], "fits_1m": []}
    for name in sorted(survey):
        t = survey[name]
        b = band(t)
        if name in used or name in dups or b is None or t["rows"] < MIN_ROWS:
            continue
        out[b].append(name)
    return out


def select(survey: dict[str, dict], dups: dict[str, str]) -> dict[str, list[tuple[str, str]]]:
    """{set: [(table, band)]} by rule 3."""
    pools = {b: seeded_order(names, f"databench-clean:{b}") for b, names in eligible(survey, dups).items()}
    out: dict[str, list[tuple[str, str]]] = {HELDOUT: [], DEV: []}
    for set_name in (HELDOUT, DEV):
        for b, n in TAKE[set_name].items():
            if len(pools[b]) < n:
                raise ValueError(f"band {b}: {len(pools[b])} tables left, {set_name} needs {n}")
            out[set_name] += [(t, b) for t in pools[b][:n]]
            pools[b] = pools[b][n:]
    return out


def fetch(cache: Path, dataset: str) -> tuple[Path, Path]:
    url = databench.FILE_URL
    return (download(url.format(rev=databench.REVISION, ds=dataset, name="all"), cache / dataset / "all.parquet"),
            download(url.format(rev=databench.REVISION, ds=dataset, name="qa"), cache / dataset / "qa.parquet"))  # fmt: skip


def build(cache: Path, corpora_dir: Path) -> tuple[dict[str, list[BenchItem]], dict[str, dict]]:
    import pandas as pd

    survey = load_survey()
    measured = sorted(n for n, t in survey.items() if "skipped" not in t)
    for n in measured:
        fetch(cache, n)
    dups = near_duplicates(cache, sorted(set(measured) | set(databench.TABLES)), set(databench.TABLES))
    sets: dict[str, list[BenchItem]] = {}
    sources: dict[str, dict] = {}
    for set_name, tables in select(survey, dups).items():
        sets[set_name] = []
        for dataset, b in tables:
            table, qa = fetch(cache, dataset)
            corpus = databench.corpus_name(dataset)
            files = reset_dir(Path(corpora_dir) / corpus / "files")
            rows = databench.write_table(table, files / databench.table_file(dataset))
            chars = (files / databench.table_file(dataset)).stat().st_size
            left_out: list[str] = []
            for k, r in enumerate(pd.read_parquet(qa).to_dict("records")):
                try:
                    answer = databench.gold_answer(str(r["type"]).strip(), str(r["answer"]))
                except databench.NullItem:
                    left_out.append(f"{dataset}#{k}")
                    continue
                sets[set_name].append(BenchItem(
                    corpus=corpus,
                    question=str(r["question"]).strip(),
                    answer=answer,
                    note=f"DataBench {dataset} question {k} ({r['type']})",
                    params={"source_id": f"{dataset}#{k}", "dataset": dataset, "type": str(r["type"]).strip(),
                            "raw_answer": str(r["answer"]), "columns_used": str(r.get("columns_used", ""))},
                    template=BENCH,
                    difficulty=b,
                    evidence=[{"file": databench.table_file(dataset), "locator": "whole table"}],
                ))  # fmt: skip
            sources[corpus] = {**databench.SOURCES, "source_dataset": dataset, "band": b, "rows": rows,
                               "csv_bytes": chars, "tokens_est_chars_div4": chars // 4,
                               "tokens_o200k": survey[dataset]["o200k"], "left_out_null_item": left_out,
                               "set": set_name, "near_duplicates_excluded": dups}  # fmt: skip
    return sets, sources
