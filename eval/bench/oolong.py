"""OOLONG (synthetic split, labels shown): aggregation questions over one context window of labelled records.

Source: `oolongbench/oolong-synth` on Hugging Face (MIT), pinned to a revision; paper arXiv 2511.02817. A context
window is a list of records, one per line: `Date: <date> || User: <id> || Instance: <text> || Label: <label>`, with
a short description before and after; 25 questions are asked over each window (counting, user and timeline tasks:
most / least frequent label, counts, relative frequency, dates). The standard OOLONG setting hides the labels (the
model must classify every record first); this benchmark uses the published `context_window_text_with_labels`
variant, so the task is aggregation over records, not classification.

Selection: three lengths (32K, 128K, 512K tokens); two source datasets taken by a seeded order from the test split's
eight, the same two at every length; for each (length, source) the window with the lowest `context_window_id` and
all its 25 questions. 3 x 2 x 25 = 150 questions.

Corpus: one corpus per window, `oolong_<length>_<source>`, with `data.csv` (columns Date, User, Instance, Label: the
records, unchanged and in order) and `README.md` (the window's own description text, verbatim). Every system reads
the same two files. The questions refer to "the above data"; that phrase becomes "the data" (the original question is
kept in `params.original_question`).

Gold: numeric counts -> `number` (exact); labels, user ids, comparisons, dates and months -> `text` (dates and
months with ISO and written-out aliases; a tie, where OOLONG lists several values, accepts any of them). OOLONG's own
metric gives partial credit for near counts (0.75^|diff|); the gold here is exact, and the raw answer is kept in
`params` for that metric.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

from eval.bench.common import BenchItem, RangeFile
from eval.public.common import reset_dir, seeded_order

BENCH = "oolong"
SET_NAME = "bench_oolong"
REPO = "oolongbench/oolong-synth"
REVISION = "81d2f8d9349f6ff329d695f9be494051e9f05cb9"
SHARDS = 41
SHARD_URL = "https://huggingface.co/datasets/" + REPO + "/resolve/{rev}/data/test-{i:05d}-of-00041.parquet"
LENGTHS = {32768: "32k", 131072: "128k", 524288: "512k"}
N_SOURCES = 2
META_COLUMNS = ("context_len", "dataset", "context_window_id")
ROW_COLUMNS = ("id", "context_len", "dataset", "context_window_id", "question", "task_group", "task", "answer",
               "answer_type", "input_subset", "num_labels")  # fmt: skip
CONTEXT_COLUMN = "context_window_text_with_labels"
SOURCES = {"dataset": f"https://huggingface.co/datasets/{REPO}", "revision": REVISION, "split": "test",
           "context": CONTEXT_COLUMN, "license": "MIT", "paper": "arXiv 2511.02817"}  # fmt: skip

RECORD = re.compile(
    r"^Date: (?P<date>.*?) \|\| User: (?P<user>\d+) \|\| Instance: (?P<text>.*) \|\| Label: (?P<label>.*)$"
)
_DATE = re.compile(r"datetime\.date\((\d{4}),\s*(\d{1,2}),\s*(\d{1,2})\)")
_ABOVE = re.compile(r"\b([Tt])he above data\b")


def corpus_name(length: int, source: str) -> str:
    return f"oolong_{LENGTHS[length]}_{source}"


# ------------------------------------------------------------------------------------------------ source data


def shard_index(cache: Path) -> list[dict]:
    """[(shard, row group, context_len, dataset, window, rows)] of the test split, from the parquet metadata columns
    only (cached as `index.json`)."""
    path = cache / "index.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    import pyarrow.parquet as pq

    out = []
    for i in range(SHARDS):
        pf = pq.ParquetFile(RangeFile(SHARD_URL.format(rev=REVISION, i=i)))
        for g in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(g, columns=list(META_COLUMNS))
            counts: dict[tuple, int] = defaultdict(int)
            for key in zip(*(t.column(c).to_pylist() for c in META_COLUMNS), strict=True):
                counts[key] += 1
            out += [{"shard": i, "group": g, "context_len": k[0], "dataset": k[1], "window": k[2], "rows": n}
                    for k, n in sorted(counts.items())]  # fmt: skip
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


def select_windows(index: list[dict]) -> list[tuple[int, str, int]]:
    """[(length, source, window)]: the seeded sources, the lowest window id of each at every length."""
    sources = seeded_order(sorted({e["dataset"] for e in index}), f"{BENCH}:sources")[:N_SOURCES]
    out = []
    for length in LENGTHS:
        for source in sources:
            windows = {e["window"] for e in index if e["context_len"] == length and e["dataset"] == source}
            if not windows:
                raise ValueError(f"no {source} window at length {length}")
            out.append((length, source, min(windows)))
    return out


def window_data(cache: Path, index: list[dict], length: int, source: str, window: int) -> tuple[list[dict], str]:
    """(question rows sorted by id, labelled context text) of one window (cached per window)."""
    stem = cache / f"{LENGTHS[length]}_{source}_{window}"
    rows_path, ctx_path = stem.with_suffix(".rows.json"), stem.with_suffix(".context.txt")
    if rows_path.is_file() and ctx_path.is_file():
        return json.loads(rows_path.read_text(encoding="utf-8")), ctx_path.read_text(encoding="utf-8")
    import pyarrow.parquet as pq

    rows: list[dict] = []
    context: str | None = None
    groups = sorted({(e["shard"], e["group"]) for e in index if (e["context_len"], e["dataset"], e["window"])
                     == (length, source, window)})  # fmt: skip
    for shard, group in groups:
        pf = pq.ParquetFile(RangeFile(SHARD_URL.format(rev=REVISION, i=shard)))
        t = pf.read_row_group(group, columns=list(ROW_COLUMNS)).to_pylist()
        hits = [k for k, r in enumerate(t) if (r["context_len"], r["dataset"], r["context_window_id"])
                == (length, source, window)]  # fmt: skip
        rows += [t[k] for k in hits]
        if context is None and hits:
            context = pf.read_row_group(group, columns=[CONTEXT_COLUMN]).column(CONTEXT_COLUMN)[hits[0]].as_py()
    if context is None or not rows:
        raise ValueError(f"window {window} ({source}, {length}) not found")
    rows.sort(key=lambda r: r["id"])
    cache.mkdir(parents=True, exist_ok=True)
    rows_path.write_text(json.dumps(rows, default=str), encoding="utf-8")
    ctx_path.write_text(context, encoding="utf-8")
    return rows, context


# ------------------------------------------------------------------------------------------------ conversion


def parse_context(text: str) -> tuple[list[dict], str]:
    """(records in order, the description text: every non-record line, verbatim). Raises if a line that starts
    like a record does not parse."""
    records, other = [], []
    for line in text.splitlines():
        m = RECORD.match(line)
        if m:
            records.append({"Date": m["date"], "User": m["user"], "Instance": m["text"], "Label": m["label"]})
        elif line.startswith("Date: "):
            raise ValueError(f"unparsed record line: {line[:120]!r}")
        else:
            other.append(line)
    return records, "\n".join(other).strip()


def records_csv(records: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["Date", "User", "Instance", "Label"], lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return buf.getvalue()


def readme(description: str, n_records: int) -> str:
    return (f"# Data description\n\n`data.csv` holds the {n_records} records of this collection, one per row, with "
            f"the columns Date, User, Instance and Label. The description that came with the records:\n\n"
            f"{description}\n")  # fmt: skip


def rewrite_question(question: str) -> str:
    return _ABOVE.sub(lambda m: f"{m[1]}he data", question).strip()


def gold_answer(answer_type: str, raw: str) -> dict[str, Any]:
    """Gold answer record from OOLONG's answer type and its answer string (a Python list literal)."""
    kind = answer_type.split(".")[-1]
    if kind == "DATE":
        m = _DATE.search(raw)
        if not m:
            raise ValueError(f"date answer {raw!r}")
        d = date(int(m[1]), int(m[2]), int(m[3]))
        aliases = [d.isoformat(), d.strftime("%b %d, %Y"), f"{d.strftime('%B')} {d.day}, {d.year}",
                   f"{d.strftime('%b')} {d.day}, {d.year}"]  # fmt: skip
        return {"type": "text", "value": d.strftime("%m/%d/%Y"), "aliases": aliases}
    values = ast.literal_eval(raw)
    if not isinstance(values, list) or not values:
        raise ValueError(f"answer {raw!r} is not a list")
    if kind == "NUMERIC":
        if len(values) != 1:
            raise ValueError(f"numeric answer {raw!r} has several values")
        return {"type": "number", "value": int(values[0]), "unit": "", "rel_tol": 0}
    if kind == "MONTH_YEAR":
        if len(values) != 1:
            raise ValueError(f"month answer {raw!r} has several values")
        d = datetime.strptime(str(values[0]).strip(), "%B %Y")
        return {"type": "text", "value": str(values[0]).strip(),
                "aliases": [d.strftime("%b %Y"), d.strftime("%Y-%m"), d.strftime("%m/%Y")]}  # fmt: skip
    if kind in ("LABEL", "USER", "COMPARISON"):
        out: dict[str, Any] = {"type": "text", "value": str(values[0])}
        if len(values) > 1:  # a tie: OOLONG accepts any of the tied values
            out["aliases"] = [str(v) for v in values[1:]]
        return out
    raise ValueError(f"unknown answer type {answer_type!r}")


def items_for_window(rows: list[dict], length: int, source: str, window: int) -> list[BenchItem]:
    corpus = corpus_name(length, source)
    out = []
    for r in rows:
        out.append(BenchItem(
            corpus=corpus,
            question=rewrite_question(r["question"]),
            answer=gold_answer(r["answer_type"], str(r["answer"])),
            note=f"OOLONG-synth test id {r['id']}: {r['task_group']} / {r['task'].split('.')[-1]}",
            params={"source_id": int(r["id"]), "source": source, "context_len": length, "window": window,
                    "task_group": r["task_group"], "task": r["task"], "answer_type": r["answer_type"],
                    "raw_answer": str(r["answer"]), "original_question": r["question"]},
            template=BENCH,
            difficulty=LENGTHS[length],
            evidence=[{"file": "data.csv", "locator": "all records"}],
        ))  # fmt: skip
    return out


def build(cache: Path, corpora_dir: Path) -> tuple[list[BenchItem], dict[str, dict]]:
    """Build every selected window's corpus; return (items in set order, {corpus: sources for the manifest})."""
    index = shard_index(cache)
    items: list[BenchItem] = []
    sources: dict[str, dict] = {}
    for length, source, window in select_windows(index):
        rows, context = window_data(cache, index, length, source, window)
        records, description = parse_context(context)
        corpus = corpus_name(length, source)
        files = reset_dir(Path(corpora_dir) / corpus / "files")
        (files / "data.csv").write_text(records_csv(records), encoding="utf-8")
        (files / "README.md").write_text(readme(description, len(records)), encoding="utf-8")
        items += items_for_window(rows, length, source, window)
        sources[corpus] = {**SOURCES, "source_dataset": source, "context_len": length, "window": window,
                           "records": len(records)}  # fmt: skip
    return items, sources
