"""Shared pieces of the added benchmarks (OOLONG, DataBench): the item record, ranged downloads, set and manifest
writing, and the record checks.

Each benchmark is one question set (`bench_<name>`) over several corpora (`data/corpora/<corpus>/files`). Ids are
positional (`bench_<name>-001`, ...); the question JSONL holds `{id, set, corpus, question}`, the gold JSONL (read by
`eval/score.py` only) the same keys as the public sets: `{id, template, difficulty, answer, evidence, recompute,
note, params}`.
"""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval.public.common import CORPORA_DIR, REPO_ROOT, USER_AGENT, file_sha256

CACHE_DIR = REPO_ROOT / "data" / "cache" / "bench"
QUESTIONS_DIR = REPO_ROOT / "eval" / "data" / "questions"
GOLD_DIR = REPO_ROOT / "eval" / "gold"
MANIFEST = "MANIFEST.json"
QUESTION_KEYS = ("id", "set", "corpus", "question")
GOLD_KEYS = ("id", "template", "difficulty", "answer", "evidence", "recompute", "note", "params")
ANSWER_TYPES = ("number", "text", "list")

__all__ = ["CACHE_DIR", "CORPORA_DIR", "BenchItem", "RangeFile", "check_set", "write_manifest", "write_set"]


@dataclass
class BenchItem:
    """One selected question before its id is assigned. `difficulty` names the size band (e.g. `128k`)."""

    corpus: str
    question: str
    answer: dict[str, Any]
    note: str
    params: dict[str, Any]
    template: str
    difficulty: str = ""
    evidence: list[dict[str, str]] = field(default_factory=list)


class RangeFile(io.RawIOBase):
    """A seekable read-only view of a remote file through HTTP Range requests, so pyarrow can read single columns
    and row groups of a large parquet file without downloading all of it."""

    def __init__(self, url: str, block: int = 1 << 20, keep: int = 64) -> None:
        import httpx  # network only here

        self._client = httpx.Client(follow_redirects=True, headers={"User-Agent": USER_AGENT},
                                    timeout=httpx.Timeout(60.0, read=300.0))  # fmt: skip
        head = self._client.head(url)
        head.raise_for_status()
        self.url, self.size, self.pos = str(head.url), int(head.headers["content-length"]), 0
        self.block, self.keep, self._cache, self.fetched = block, keep, {}, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self._cache:
            start = i * self.block
            end = min(self.size, start + self.block) - 1
            r = self._client.get(self.url, headers={"Range": f"bytes={start}-{end}"})
            r.raise_for_status()
            self._cache[i] = r.content
            self.fetched += len(r.content)
            if len(self._cache) > self.keep:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[i]

    def read(self, n: int | None = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            i, off = divmod(self.pos, self.block)
            chunk = self._block(i)[off : off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b: Any) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def to_jsonl(records: Sequence[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_set(set_name: str, items: Sequence[BenchItem], questions_dir: Path = QUESTIONS_DIR,
              gold_dir: Path = GOLD_DIR) -> tuple[Path, Path]:  # fmt: skip
    """Write the question and gold JSONL of `set_name`, ids by position."""
    questions, gold = [], []
    for n, item in enumerate(items, start=1):
        qid = f"{set_name}-{n:03d}"
        questions.append({"id": qid, "set": set_name, "corpus": item.corpus, "question": item.question})
        gold.append(
            {
                "id": qid,
                "template": item.template,
                "difficulty": item.difficulty,
                "answer": item.answer,
                "evidence": item.evidence,
                "recompute": "dataset",
                "note": item.note,
                "params": item.params,
            }
        )
    Path(questions_dir).mkdir(parents=True, exist_ok=True)
    Path(gold_dir).mkdir(parents=True, exist_ok=True)
    qpath, gpath = Path(questions_dir) / f"{set_name}.jsonl", Path(gold_dir) / f"{set_name}.jsonl"
    qpath.write_text(to_jsonl(questions), encoding="utf-8")
    gpath.write_text(to_jsonl(gold), encoding="utf-8")
    return qpath, gpath


def write_manifest(root: Path, corpus: str, benchmark: str, sources: dict[str, Any]) -> Path:
    files = sorted(p for p in (Path(root) / "files").rglob("*") if p.is_file())
    manifest = {
        "corpus": corpus,
        "benchmark": benchmark,
        "sources": sources,
        "files": [
            {
                "path": p.relative_to(Path(root) / "files").as_posix(),
                "bytes": p.stat().st_size,
                "sha256": file_sha256(p),
            }
            for p in files
        ],
    }
    path = Path(root) / MANIFEST
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def check_set(set_name: str, template: str, questions_dir: Path = QUESTIONS_DIR, gold_dir: Path = GOLD_DIR,
              corpora_dir: Path | None = CORPORA_DIR) -> list[str]:  # fmt: skip
    """Problems with a written set: ids, keys, answer records, and (when `corpora_dir` is given) that every corpus
    is built and matches its manifest."""
    questions = read_jsonl(Path(questions_dir) / f"{set_name}.jsonl")
    gold = read_jsonl(Path(gold_dir) / f"{set_name}.jsonl")
    problems: list[str] = []
    if not questions or len(questions) != len(gold):
        problems.append(f"{set_name}: {len(questions)} questions and {len(gold)} gold records")
    corpora: set[str] = set()
    for n, (q, g) in enumerate(zip(questions, gold, strict=False), start=1):
        qid = f"{set_name}-{n:03d}"
        if q.get("id") != qid or g.get("id") != qid:
            problems.append(f"#{n}: ids {q.get('id')!r} / {g.get('id')!r}, expected {qid}")
        if tuple(q) != QUESTION_KEYS:
            problems.append(f"{qid}: question keys {list(q)}")
        if tuple(g) != GOLD_KEYS:
            problems.append(f"{qid}: gold keys {list(g)}")
            continue
        if q.get("set") != set_name or g["template"] != template:
            problems.append(f"{qid}: set {q.get('set')!r} / template {g['template']!r}")
        a = g["answer"]
        if a.get("type") not in ANSWER_TYPES:
            problems.append(f"{qid}: answer type {a.get('type')!r}")
        elif a["type"] == "number" and not isinstance(a.get("value"), int | float):
            problems.append(f"{qid}: number answer {a.get('value')!r}")
        elif a["type"] == "list" and not (isinstance(a.get("value"), list) and a["value"]):
            problems.append(f"{qid}: list answer {a.get('value')!r}")
        elif a["type"] == "text" and not str(a.get("value", "")).strip():
            problems.append(f"{qid}: empty text answer")
        corpora.add(q.get("corpus", ""))
    if corpora_dir is not None:
        for corpus in sorted(corpora):
            root = Path(corpora_dir) / corpus
            manifest = root / MANIFEST
            if not manifest.is_file():
                problems.append(f"{corpus}: not built ({manifest} missing)")
                continue
            listed = json.loads(manifest.read_text(encoding="utf-8"))["files"]
            on_disk = sorted(
                p.relative_to(root / "files").as_posix() for p in (root / "files").rglob("*") if p.is_file()
            )
            if sorted(f["path"] for f in listed) != on_disk:
                problems.append(f"{corpus}: files differ from the manifest")
                continue
            for f in listed:
                if file_sha256(root / "files" / f["path"]) != f["sha256"]:
                    problems.append(f"{corpus}: {f['path']} does not match its manifest sha256")
    return problems
