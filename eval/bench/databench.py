"""DataBench (SemEval-2025 Task 8): questions over one real table each, answered from the full table.

Source: `cardiffnlp/databench` on Hugging Face (MIT), pinned to a revision; per dataset `all.parquet` (the full
table) and `qa.parquet` (question, answer, answer type). Gold answers are public for every dataset.

Selection: eight tables in two size bands of measured tokens (`TABLES`): under ~250K, which every full-read model
can hold, and 300K-800K, which only the 1M-context models can; within a band, tables with thousands of rows. Every question of a selected table
is used, except questions whose gold list has a missing item (`['', 'Los Angeles', ...]`), which no answer text can
name; those are listed in the corpus manifest (`left_out_null_item`). Each table is its own corpus, `databench_<slug>`, holding the table as `<Name>.csv`, as in
the original benchmark (one table per question).

Gold, following the official comparison (`databench_eval` 4.0.1, `default_compare`): boolean and category ->
`text` (booleans with yes/no aliases); number -> `number` with an absolute tolerance of 0.005, i.e. agreement to 2
decimals (the official check truncates both to 2 decimals); list[category] and list[number] -> `list`, items read as
the official check reads them (brackets stripped, split on commas, quotes stripped; compared as sets). The official
check compares only the list a system returns, so list golds carry `committed_list`: the judge grades the list the
answer commits to, and items named only as supporting detail are not extra items.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eval.bench.common import BenchItem
from eval.public.common import download, reset_dir, to_number

BENCH = "databench"
SET_NAME = "bench_databench"
REPO = "cardiffnlp/databench"
REVISION = "e75d53add267d2f9cfa32efd65ad77f0807adfad"
FILE_URL = "https://huggingface.co/datasets/" + REPO + "/resolve/{rev}/data/{ds}/{name}.parquet"
SOURCES = {"dataset": f"https://huggingface.co/datasets/{REPO}", "revision": REVISION, "license": "MIT",
           "task": "SemEval-2025 Task 8"}  # fmt: skip
# dataset -> size band, by measured tokens (CSV numbers take ~1.7 chars per token with Claude's tokenizer and ~2.3
# with GPT's, measured on 60k-character slices on 2026-12-01): `fits_all` tables are under ~250K tokens with the GPT
# tokenizer, so every full-read model (GPT-5 mini: 272K) holds them; `fits_1m` tables are 300K-800K tokens, which only
# the ~1M-context models (Claude Haiku/Sonnet 5.5, GPT-6 Luna) hold.
TABLES = {
    "066_IBM_HR": "fits_all", "038_Stroke": "fits_all", "032_Delicatessen": "fits_all", "052_Professional": "fits_all",
    "047_Bank": "fits_1m", "060_Bakery": "fits_1m", "021_Telco": "fits_1m", "076_NBA": "fits_1m",
}  # fmt: skip
NUMBER_ABS_TOL = 0.005
BOOL_ALIASES = {"true": ["yes"], "false": ["no"]}


def slug(dataset: str) -> str:
    return dataset.split("_", 1)[1].lower()


def corpus_name(dataset: str) -> str:
    return f"databench_{slug(dataset)}"


def table_file(dataset: str) -> str:
    return f"{dataset.split('_', 1)[1]}.csv"


STRIP_CHARS = "[]'\" "


class NullItem(ValueError):
    """A gold list with a missing (empty) item: no answer text can name it, so the question is left out."""


def _list(raw: str) -> list[str]:
    """Items of a list answer the way the official check reads them: strip the brackets, split on commas, strip
    quotes and spaces (answers are written both as `['a', 'b']` and as `[a, b]`)."""
    items = [item.strip(STRIP_CHARS) for item in raw.strip().strip("[]").split(",")]
    if any(not i or i in ("nan", "None") for i in items):
        raise NullItem(f"list answer with a missing item: {raw!r}")
    return items


def gold_answer(kind: str, raw: str) -> dict[str, Any]:
    raw = str(raw).strip()
    if kind == "boolean":
        value = {"true": "True", "false": "False"}[raw.lower()]
        return {"type": "text", "value": value, "aliases": BOOL_ALIASES[raw.lower()]}
    if kind == "category":
        return {"type": "text", "value": raw.strip(STRIP_CHARS)}
    if kind == "number":
        return {"type": "number", "value": to_number(float(raw)), "unit": "", "rel_tol": 0, "abs_tol": NUMBER_ABS_TOL}
    if kind == "list[category]":
        return {"type": "list", "value": [str(v) for v in _list(raw)], "ordered": False, "committed_list": True}
    if kind == "list[number]":
        return {"type": "list", "value": [str(to_number(float(v))) for v in _list(raw)], "ordered": False,
                "committed_list": True}  # fmt: skip
    raise ValueError(f"unknown DataBench answer type {kind!r}")


def write_table(parquet: Path, dest: Path) -> int:
    """The full table as CSV (pandas defaults: header, no index); returns the number of rows."""
    import pandas as pd

    df = pd.read_parquet(parquet)
    df.to_csv(dest, index=False)
    return len(df)


def build(cache: Path, corpora_dir: Path) -> tuple[list[BenchItem], dict[str, dict]]:
    import pandas as pd

    items: list[BenchItem] = []
    sources: dict[str, dict] = {}
    for dataset, band in TABLES.items():
        table = download(FILE_URL.format(rev=REVISION, ds=dataset, name="all"), cache / dataset / "all.parquet")
        qa = download(FILE_URL.format(rev=REVISION, ds=dataset, name="qa"), cache / dataset / "qa.parquet")
        corpus = corpus_name(dataset)
        files = reset_dir(Path(corpora_dir) / corpus / "files")
        rows = write_table(table, files / table_file(dataset))
        chars = (files / table_file(dataset)).stat().st_size
        left_out: list[str] = []
        for k, r in enumerate(pd.read_parquet(qa).to_dict("records")):
            try:
                answer = gold_answer(str(r["type"]).strip(), str(r["answer"]))
            except NullItem:
                left_out.append(f"{dataset}#{k}")
                continue
            items.append(BenchItem(
                corpus=corpus,
                question=str(r["question"]).strip(),
                answer=answer,
                note=f"DataBench {dataset} question {k} ({r['type']})",
                params={"source_id": f"{dataset}#{k}", "dataset": dataset, "type": str(r["type"]).strip(),
                        "raw_answer": str(r["answer"]), "columns_used": str(r.get("columns_used", ""))},
                template=BENCH,
                difficulty=band,
                evidence=[{"file": table_file(dataset), "locator": "whole table"}],
            ))  # fmt: skip
        sources[corpus] = {**SOURCES, "source_dataset": dataset, "band": band, "rows": rows, "csv_bytes": chars,
                           "tokens_est_chars_div4": chars // 4, "left_out_null_item": left_out}  # fmt: skip
    return items, sources
