"""ChartQA: 9 core (human-written test questions) + 1 dev (human-written val question) numeric chart questions.

Source: the Hugging Face copy of ChartQA (`ahmed-masry/ChartQA`, GPL-3.0) pinned to a revision; its parquet files
hold the question (`query`), the answer (`label`), the question type (`human` / `augmented`) and the chart PNG.
Candidates are human-written questions whose label is one non-zero number, that do not ask for a year or a month
(a 5 % tolerance on a year is meaningless) and do not count chart elements (bars, colours, lines...). After a seeded
shuffle one question per chart is taken. The chart PNGs are copied byte for byte into the corpus under their
ChartQA names.

ChartQA questions refer to "the chart" ("What is the value of the tallest blue bar?"), so in a pooled corpus they
would be ambiguous; each question is prefixed with the file name of its chart. The gold uses ChartQA's relaxed
accuracy: a 5 % relative tolerance.

The unanswerable question (`PERTURBATION`) rewrites one core question to ask about a series or category its chart
does not show (`not_in_data`); it was checked by looking at the chart.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from eval.public.common import PublicItem, download, evidence, seeded_order, states_answer, to_number

DATASET = "chartqa"
HF_REVISION = "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
PARQUET_URL = "https://huggingface.co/datasets/ahmed-masry/ChartQA/resolve/{rev}/data/{split}-00000-of-00001.parquet"
REL_TOL = 0.05
CORE_ANSWERABLE = 9
DEV = 1
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# "<imgname>|<query>" -> reason, for candidates rejected on review
EXCLUDE: dict[str, str] = {
    "multi_col_100425.png|What percentage of people (combined) use iMessage?": (
        "the label 78 sums four countries' shares of respondents, which has no meaningful interpretation; "
        "the average (19.5) or the largest share (28) are equally reasonable answers"
    ),
}
# the unanswerable question: one core question rewritten to ask about a series its chart does not show
PERTURBATION: dict[str, Any] = {
    "imgname": "multi_col_60820.png",
    "base_query": "Add the last three months data in 2018 for Germany?",
    "question": "Add the last three months data in 2018 for Belarus?",
    "change": "series Germany -> Belarus",
    "why": "The chart's series are Germany, Poland, Czechia, Slovakia, Hungary and Ust Luga; it shows no figure for "
    "Belarus.",
    "locator": "series Germany, Poland, Czechia, Slovakia, Hungary and Ust Luga only",
}


_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$")
_TIME = re.compile(r"\b(when|which|what)\s+(year|month|day|date|period|time)\b|\bwhen\b|\bin which\b", re.IGNORECASE)
_ELEMENTS = re.compile(
    r"\bhow many\b.*\b(bars?|colou?rs?|lines?|categories|segments?|sections?|slices?|parts?|items?|groups?|"
    r"countries|years?|points?|data points?|values?|factors?|labels?|legends?|columns?|regions?|options?|"
    r"responses?|types?)\b",
    re.IGNORECASE,
)


def record_key(record: dict[str, Any]) -> str:
    return f"{record['imgname']}|{record['query']}"


def label_value(label: str) -> float | None:
    text = str(label).strip()
    return float(text) if _NUMBER.match(text) else None


def is_candidate(record: dict[str, Any]) -> bool:
    """A human-written question with one non-zero numeric label that is neither a year/time nor an element count,
    and that the question does not state."""
    if record["type"] != "human" or record_key(record) in EXCLUDE:
        return False
    value = label_value(record["label"])
    if value is None or value == 0:
        return False
    if value.is_integer() and 1900 <= value <= 2100:
        return False
    if states_answer(record["query"], {"type": "number", "value": value}):
        return False
    return not (_TIME.search(record["query"]) or _ELEMENTS.search(record["query"]))


def select(records: list[dict[str, Any]], count: int, key: str) -> list[dict[str, Any]]:
    """`count` records, one per chart, in seeded order (shuffle everything, then filter)."""
    chosen, charts = [], set()
    for record in seeded_order(records, f"{DATASET}:{key}"):
        if not is_candidate(record) or record["imgname"] in charts:
            continue
        chosen.append(record)
        charts.add(record["imgname"])
        if len(chosen) == count:
            return chosen
    raise RuntimeError(f"ChartQA: only {len(chosen)} usable {key} questions")


def prefixed(imgname: str, query: str) -> str:
    return f"Chart {imgname}: {' '.join(query.split())}"


def to_item(record: dict[str, Any], role: str, split: str) -> PublicItem:
    value = label_value(record["label"])
    assert value is not None
    return PublicItem(
        dataset=DATASET,
        role=role,
        question=prefixed(record["imgname"], record["query"]),
        answer={"type": "number", "value": to_number(value), "unit": "", "rel_tol": REL_TOL},
        evidence=[evidence(record["imgname"], "the chart (values read from the image)")],
        note=(
            f"ChartQA {split} human-written question on {record['imgname']}; dataset label {record['label']!r}; "
            "relaxed accuracy (5 % relative tolerance)."
        ),
        params={
            "dataset": DATASET,
            "split": f"{split}_human",
            "source_id": record_key(record),
            "imgname": record["imgname"],
            "original_question": record["query"],
        },
        difficulty="human",
        files=[record["imgname"]],
    )


def unanswerable_item(core: list[dict[str, Any]]) -> PublicItem:
    spec = PERTURBATION
    base = next(r for r in core if r["imgname"] == spec["imgname"] and r["query"] == spec["base_query"])
    return PublicItem(
        dataset=DATASET,
        role="core",
        question=prefixed(base["imgname"], spec["question"]),
        answer={"type": "abstain", "reason": "not_in_data"},
        evidence=[evidence(base["imgname"], spec["locator"])],
        note=(
            f"Perturbation of ChartQA test {record_key(base)!r}: {spec['change']}. {spec['why']} The question names "
            "the chart, so no other corpus file applies."
        ),
        params={
            "dataset": DATASET,
            "split": "test_human",
            "source_id": f"{record_key(base)}:perturbed",
            "base_source_id": record_key(base),
            "imgname": base["imgname"],
            "perturbation": {"kind": "absent_series", "change": spec["change"]},
            "original_question": base["query"],
        },
        difficulty="perturbed",
        files=[base["imgname"]],
    )


def write_png(data: bytes, path: Path) -> Path:
    if not data.startswith(PNG_MAGIC):
        raise ValueError(f"{path.name}: the chart bytes are not a PNG")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _records(path: Path, with_images: bool = False) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    columns = ["imgname", "query", "label", "type"] + (["image"] if with_images else [])
    return pq.read_table(path, columns=columns).to_pylist()


def build(cache: Path, files_dir: Path) -> list[PublicItem]:
    cache = Path(cache)
    paths = {
        split: download(PARQUET_URL.format(rev=HF_REVISION, split=split), cache / f"{split}.parquet")
        for split in ("test", "val")
    }
    core = select(_records(paths["test"]), CORE_ANSWERABLE, "core")
    dev = select(_records(paths["val"]), DEV, "dev")
    items = [to_item(r, "core", "test") for r in core] + [to_item(r, "dev", "val") for r in dev]
    items.append(unanswerable_item(core))
    files_dir.mkdir(parents=True, exist_ok=True)
    for split, chosen in (("test", core), ("val", dev)):
        wanted = {r["imgname"] for r in chosen}
        images = {r["imgname"]: r["image"] for r in _records(paths[split], with_images=True) if r["imgname"] in wanted}
        for name in sorted(wanted):
            write_png(_image_bytes(images[name]), files_dir / name)
    return items


def _image_bytes(image: Any) -> bytes:
    """The PNG bytes of a parquet image cell (raw bytes, or a {'bytes': ...} struct)."""
    if isinstance(image, dict):
        image = image.get("bytes")
    if not isinstance(image, bytes | bytearray):
        raise TypeError("chart image cell holds no bytes")
    return bytes(image)


# ------------------------------------------------------------------------------------------------ check


def rederive(gold: dict[str, Any], files_dir: Path) -> tuple[str, list[str]]:
    """ChartQA values live only in the chart image: without a vision model nothing can be re-derived, so the record
    is reported `eyeball-verified` (the selected charts and the perturbation were checked by looking at them); the
    check only asserts that the chart is a built PNG."""
    path = Path(files_dir) / gold["params"]["imgname"]
    if not path.is_file() or not path.read_bytes().startswith(PNG_MAGIC):
        return "eyeball-verified", [f"{path.name} is missing or not a PNG"]
    return "eyeball-verified", []
