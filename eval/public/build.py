"""Build the public-dataset corpora and their question and gold files; check them.

`build(datasets)` runs each dataset builder (download into the cache, select, convert into
`<corpora>/public_<dataset>/files/`), writes a `MANIFEST.json` per corpus, and writes the question and gold JSONL of
`core_public` (40 questions: 10 per dataset, one of them unanswerable) and `dev_public` (4: one per dataset). Ids are
positional: `core_public-01..10` FinanceBench, `-11..20` TAT-QA, `-21..30` BIRD, `-31..40` ChartQA, each block with
its unanswerable question at a seeded slot; `dev_public-01..04` in the same dataset order. Building a subset of the
datasets keeps the committed records of the others.

`check()` validates the committed JSONL (sizes, ids, keys, gold separation, tolerance conventions, source ids) and
the built corpora (every referenced file exists, manifests match, PDF pages and database sizes within limits).
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from eval.public import bird, chartqa, financebench, tatqa
from eval.public.common import (
    CACHE_DIR,
    CORPORA_DIR,
    REPO_ROOT,
    PublicItem,
    corpus_name,
    file_sha256,
    reset_dir,
)

DATASETS = ("financebench", "tatqa", "bird", "chartqa")
MODULES: dict[str, ModuleType] = {"financebench": financebench, "tatqa": tatqa, "bird": bird, "chartqa": chartqa}
CORE_SET, DEV_SET = "core_public", "dev_public"
CORE_PER_DATASET, DEV_PER_DATASET = 10, 1
QUESTIONS_DIR = REPO_ROOT / "eval" / "data" / "questions"
GOLD_DIR = REPO_ROOT / "eval" / "gold"
MANIFEST = "MANIFEST.json"
QUESTION_KEYS = ("id", "set", "corpus", "question")
GOLD_KEYS = ("id", "template", "difficulty", "answer", "evidence", "recompute", "note", "params")
REL_TOL = {"financebench": 0.01, "tatqa": 0.01, "chartqa": 0.05}
BIRD_REL_TOL = {True: 0, False: 1e-6}  # integral value -> exact
SUFFIXES = {"financebench": {".pdf"}, "tatqa": {".xlsx", ".docx"}, "bird": {".sqlite"}, "chartqa": {".png"}}
DEV_SPLITS = {"tatqa": ("test", "dev"), "chartqa": ("test_human", "val_human")}  # (core split, dev split)
SOURCES = {
    "financebench": {"questions": financebench.QUESTIONS_URL, "pdfs": financebench.PDF_URL.format(
        commit=financebench.GITHUB_COMMIT, doc="<doc_name>"), "license": "CC BY-NC 4.0"},
    "tatqa": {"test": tatqa.RAW_URL.format(commit=tatqa.COMMIT, name=tatqa.TEST_FILE),
              "dev": tatqa.RAW_URL.format(commit=tatqa.COMMIT, name=tatqa.DEV_FILE), "license": "CC BY 4.0"},
    "bird": {"questions": bird.QUESTIONS_URL, "databases": bird.DEV_ZIP_URL, "license": "CC BY-SA 4.0"},
    "chartqa": {"parquet": chartqa.PARQUET_URL.format(rev=chartqa.HF_REVISION, split="<split>"),
                "license": "GPL-3.0"},
}  # fmt: skip


# ------------------------------------------------------------------------------------------------ records


def block_records(dataset: str, items: Sequence[PublicItem]) -> tuple[list[tuple[dict, dict]], list[tuple[dict, dict]]]:
    """(core, dev) lists of (question record, gold record) of one dataset, ids assigned by position."""
    index = DATASETS.index(dataset)
    answerable = [i for i in items if i.role == "core" and i.answer["type"] != "abstain"]
    unanswerable = [i for i in items if i.role == "core" and i.answer["type"] == "abstain"]
    dev = [i for i in items if i.role == "dev"]
    if len(answerable) + len(unanswerable) != CORE_PER_DATASET or len(unanswerable) != 1:
        raise ValueError(f"{dataset}: {len(answerable)} answerable and {len(unanswerable)} unanswerable core items")
    if len(dev) != DEV_PER_DATASET:
        raise ValueError(f"{dataset}: {len(dev)} dev items")
    slot = random.Random(f"omnirag-public:{dataset}:slot").randrange(CORE_PER_DATASET)
    core_items = answerable[:slot] + unanswerable + answerable[slot:]
    core = [_records(CORE_SET, index * CORE_PER_DATASET + k + 1, item) for k, item in enumerate(core_items)]
    devs = [_records(DEV_SET, index * DEV_PER_DATASET + k + 1, item) for k, item in enumerate(dev)]
    return core, devs


def _records(set_name: str, number: int, item: PublicItem) -> tuple[dict, dict]:
    qid = f"{set_name}-{number:02d}"
    question = {"id": qid, "set": set_name, "corpus": corpus_name(item.dataset), "question": item.question}
    gold = {
        "id": qid,
        "template": item.dataset,
        "difficulty": item.difficulty,
        "answer": item.answer,
        "evidence": item.evidence,
        "recompute": "dataset",
        "note": item.note,
        "params": item.params,
    }
    return question, gold


def to_jsonl(records: Sequence[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def committed(set_name: str, questions_dir: Path = QUESTIONS_DIR, gold_dir: Path = GOLD_DIR) -> tuple[list, list]:
    return read_jsonl(questions_dir / f"{set_name}.jsonl"), read_jsonl(gold_dir / f"{set_name}.jsonl")


def write_sets(
    blocks: dict[str, tuple[list, list]], questions_dir: Path = QUESTIONS_DIR, gold_dir: Path = GOLD_DIR
) -> None:
    """Write both sets; datasets missing from `blocks` keep their committed records."""
    for set_name, position in ((CORE_SET, 0), (DEV_SET, 1)):
        old_questions, old_gold = committed(set_name, questions_dir, gold_dir)
        kept = {g["id"]: (q, g) for q, g in zip(old_questions, old_gold, strict=True)}
        pairs: list[tuple[dict, dict]] = []
        for dataset in DATASETS:
            if dataset in blocks:
                pairs += blocks[dataset][position]
            else:
                pairs += [pair for pair in kept.values() if pair[1]["template"] == dataset]
        questions_dir.mkdir(parents=True, exist_ok=True)
        gold_dir.mkdir(parents=True, exist_ok=True)
        (questions_dir / f"{set_name}.jsonl").write_text(to_jsonl([q for q, _ in pairs]), encoding="utf-8")
        (gold_dir / f"{set_name}.jsonl").write_text(to_jsonl([g for _, g in pairs]), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ build


def write_manifest(dataset: str, root: Path, items: Sequence[PublicItem]) -> Path:
    files = sorted(p for p in (root / "files").rglob("*") if p.is_file())
    manifest = {
        "corpus": corpus_name(dataset),
        "dataset": dataset,
        "sources": SOURCES[dataset],
        "files": [
            {"path": p.relative_to(root / "files").as_posix(), "bytes": p.stat().st_size, "sha256": file_sha256(p)}
            for p in files
        ],
        "items": [{"role": i.role, "source_id": i.source_id, "files": i.files} for i in items],
    }
    path = root / MANIFEST
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def build(
    datasets: Sequence[str] = DATASETS,
    corpora_dir: Path = CORPORA_DIR,
    cache_dir: Path = CACHE_DIR,
    write_jsonl: bool = True,
) -> dict[str, list[PublicItem]]:
    """Build the corpora of `datasets` (network on a cold cache) and, if `write_jsonl`, the question/gold files."""
    built: dict[str, list[PublicItem]] = {}
    for dataset in datasets:
        root = Path(corpora_dir) / corpus_name(dataset)
        items = MODULES[dataset].build(Path(cache_dir) / dataset, reset_dir(root / "files"))
        write_manifest(dataset, root, items)
        built[dataset] = items
    if write_jsonl:
        write_sets({dataset: block_records(dataset, items) for dataset, items in built.items()})
    return built


# ------------------------------------------------------------------------------------------------ check

_ID = re.compile(r"^(core_public|dev_public)-(\d{2})$")


def check_records(core: tuple[list, list], dev: tuple[list, list]) -> list[str]:
    """Problems with the question and gold records of both sets (no corpus needed)."""
    from eval.corpus_gen.questions import leaks_answer

    problems: list[str] = []
    seen_ids: set[str] = set()
    sources: dict[str, dict[str, set]] = {d: {"core": set(), "dev": set()} for d in DATASETS}
    sets = ((CORE_SET, core, CORE_PER_DATASET), (DEV_SET, dev, DEV_PER_DATASET))
    for set_name, (questions, gold), per_dataset in sets:
        expected = per_dataset * len(DATASETS)
        if len(questions) != expected or len(gold) != expected:
            problems.append(f"{set_name}: {len(questions)} questions and {len(gold)} gold records, expected {expected}")
        for number, (q, g) in enumerate(zip(questions, gold, strict=False), start=1):
            qid = q.get("id")
            if qid != f"{set_name}-{number:02d}" or g.get("id") != qid:
                problems.append(f"{set_name} #{number}: ids {qid!r} / {g.get('id')!r} out of order or mismatched")
            if qid in seen_ids:
                problems.append(f"{qid}: duplicate id")
            seen_ids.add(qid)
            if tuple(q) != QUESTION_KEYS:
                problems.append(f"{qid}: question keys {list(q)} (expected {list(QUESTION_KEYS)})")
            if tuple(g) != GOLD_KEYS:
                problems.append(f"{qid}: gold keys {list(g)} (expected {list(GOLD_KEYS)})")
                continue
            dataset = g["template"]
            if dataset not in DATASETS:
                problems.append(f"{qid}: unknown dataset {dataset!r}")
                continue
            block = (number - 1) // per_dataset
            if DATASETS[block] != dataset or q.get("corpus") != corpus_name(dataset) or q.get("set") != set_name:
                problems.append(f"{qid}: dataset {dataset}, corpus {q.get('corpus')}, set {q.get('set')} misplaced")
            if g["recompute"] != "dataset" or g["params"].get("dataset") != dataset:
                problems.append(f"{qid}: recompute/params do not name the dataset")
            role = "core" if set_name == CORE_SET else "dev"
            source = str(g["params"].get("source_id"))
            if source in sources[dataset]["core"] | sources[dataset]["dev"]:
                problems.append(f"{qid}: source id {source} used twice")
            sources[dataset][role].add(source)
            problems += [f"{qid}: {p}" for p in _answer_problems(dataset, g["answer"])]
            if leaks_answer(q["question"], g["answer"]):
                problems.append(f"{qid}: the question states its gold answer")
            if not g["evidence"] or any(set(e) != {"file", "locator"} for e in g["evidence"]):
                problems.append(f"{qid}: evidence must be a non-empty list of {{file, locator}}")
            if dataset == "bird" and _hint_in_question(q["question"], g["note"]):
                problems.append(f"{qid}: the question contains BIRD's evidence hint")
            if dataset in DEV_SPLITS and g["answer"]["type"] != "abstain":
                split = DEV_SPLITS[dataset][0 if role == "core" else 1]
                if g["params"].get("split") != split:
                    problems.append(f"{qid}: {role} question from split {g['params'].get('split')!r}, not {split!r}")
        for dataset in DATASETS:
            block = [g for g in gold if g.get("template") == dataset]
            abstain = [g for g in block if g["answer"]["type"] == "abstain"]
            wanted = 1 if set_name == CORE_SET else 0
            if len(abstain) != wanted:
                problems.append(f"{set_name}/{dataset}: {len(abstain)} unanswerable questions, expected {wanted}")
            if len(block) != per_dataset:
                problems.append(f"{set_name}/{dataset}: {len(block)} questions, expected {per_dataset}")
    return problems


def _answer_problems(dataset: str, answer: dict[str, Any]) -> list[str]:
    kind = answer.get("type")
    if kind == "abstain":
        return [] if answer.get("reason") in ("not_in_data", "out_of_range") else [f"abstain reason {answer}"]
    if kind == "list":
        if dataset != "bird" or not answer["value"] or answer["value"] != sorted(answer["value"]):
            return [f"list answers are BIRD-only, non-empty and sorted: {answer}"]
        return []
    if kind != "number" or not isinstance(answer.get("value"), int | float) or "unit" not in answer:
        return [f"malformed answer {answer}"]
    if dataset == "bird":
        wanted = BIRD_REL_TOL[float(answer["value"]).is_integer()]
    else:
        wanted = REL_TOL[dataset]
    return [] if answer.get("rel_tol") == wanted else [f"rel_tol {answer.get('rel_tol')} (expected {wanted})"]


def _hint_in_question(question: str, note: str) -> bool:
    hint = note.split("withheld from systems:", 1)[-1].strip() if "withheld from systems:" in note else ""
    return bool(hint) and hint != "(none)" and hint.lower() in question.lower()


def check_corpora(gold: Sequence[dict], corpora_dir: Path = CORPORA_DIR) -> list[str]:
    """Problems with the built corpora: missing files, manifest drift, oversized documents, unreferenced files."""
    problems: list[str] = []
    referenced: dict[str, set[str]] = {d: set() for d in DATASETS}
    for g in gold:
        dataset = g["template"]
        for item in g["evidence"]:
            referenced[dataset].add(item["file"])
            if not (Path(corpora_dir) / corpus_name(dataset) / "files" / item["file"]).is_file():
                problems.append(f"{g['id']}: evidence file {corpus_name(dataset)}/files/{item['file']} is missing")
    for dataset in DATASETS:
        root = Path(corpora_dir) / corpus_name(dataset)
        manifest_path = root / MANIFEST
        if not manifest_path.is_file():
            problems.append(f"{corpus_name(dataset)}: not built (run `python -m eval.public build`)")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = {p.relative_to(root / "files").as_posix(): p for p in (root / "files").rglob("*") if p.is_file()}
        listed = {e["path"]: e["sha256"] for e in manifest["files"]}
        if set(listed) != set(files) or any(file_sha256(files[p]) != h for p, h in listed.items() if p in files):
            problems.append(f"{corpus_name(dataset)}: files differ from {MANIFEST}")
        for name in sorted(set(files) - referenced[dataset]):
            problems.append(f"{corpus_name(dataset)}: file {name} is used by no question")
        problems += [f"{corpus_name(dataset)}: {p}" for p in _size_problems(dataset, files)]
    return problems


def _size_problems(dataset: str, files: dict[str, Path]) -> list[str]:
    problems = []
    for name, path in sorted(files.items()):
        if dataset == "financebench":
            import pymupdf

            with pymupdf.open(path) as document:
                if document.page_count >= financebench.MAX_PAGES:
                    problems.append(f"{name} has {document.page_count} pages (limit {financebench.MAX_PAGES})")
        elif dataset == "bird":
            if path.stat().st_size >= bird.MAX_DB_BYTES:
                problems.append(f"{name} is {path.stat().st_size} bytes (limit {bird.MAX_DB_BYTES})")
            con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
            try:
                con.execute("SELECT count(*) FROM sqlite_master").fetchone()  # opens as a database
            finally:
                con.close()
        elif dataset == "chartqa" and not path.read_bytes().startswith(chartqa.PNG_MAGIC):
            problems.append(f"{name} is not a PNG")
    stray = sorted(n for n in files if Path(n).suffix not in SUFFIXES[dataset])
    return problems + [f"{n}: unexpected file type" for n in stray]


def rederive_gold(gold: Sequence[dict], corpora_dir: Path = CORPORA_DIR) -> tuple[list[str], dict[str, str]]:
    """Re-derive every gold record from the BUILT corpus files only: (problems, status per id).

    Status `re-derived` (FinanceBench formula inputs on the recorded PDF page, TAT-QA derivation on the built cells,
    BIRD SQL re-executed on the built database), `absence-checked` (the perturbed period/column is absent from the
    built files) or `eyeball-verified` (ChartQA: no re-derivation without a vision model). Datasets whose corpus is
    not built are skipped (`check_corpora` reports them).
    """
    problems: list[str] = []
    status: dict[str, str] = {}
    for record in gold:
        dataset = record["template"]
        root = Path(corpora_dir) / corpus_name(dataset)
        if dataset not in MODULES or not (root / MANIFEST).is_file():
            continue
        state, found = MODULES[dataset].rederive(record, root / "files")
        status[record["id"]] = state if not found else f"{state}: FAILED"
        problems += [f"{record['id']} ({state}): {p}" for p in found]
    return problems, status


def check(
    corpora_dir: Path = CORPORA_DIR, questions_dir: Path = QUESTIONS_DIR, gold_dir: Path = GOLD_DIR
) -> tuple[list[str], dict[str, str]]:
    """(problems, re-derivation status per id) of the committed sets against the built corpora."""
    core = committed(CORE_SET, questions_dir, gold_dir)
    dev = committed(DEV_SET, questions_dir, gold_dir)
    gold = core[1] + dev[1]
    rederived_problems, status = rederive_gold(gold, corpora_dir)
    return check_records(core, dev) + check_corpora(gold, corpora_dir) + rederived_problems, status
