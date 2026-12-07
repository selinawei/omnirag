"""Helpers shared by the four public-dataset builders: paths, downloads, seeded order, numbers, the item record."""

from __future__ import annotations

import ast
import hashlib
import operator
import random
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "cache" / "public"
CORPORA_DIR = REPO_ROOT / "data" / "corpora"
USER_AGENT = "omnirag-eval-public-builder/1.0"


@dataclass
class PublicItem:
    """One selected public question before ids are assigned.

    `role` is `core` or `dev`; `answer`, `evidence` and `note` follow the gold format of the generated sets
    (`eval/gold/core_easy.jsonl`); `params` records the source dataset, split and ids.
    """

    dataset: str
    role: str
    question: str
    answer: dict[str, Any]
    evidence: list[dict[str, str]]
    note: str
    params: dict[str, Any]
    difficulty: str = ""
    files: list[str] = field(default_factory=list)  # corpus files (relative to files/) this item needs

    @property
    def source_id(self) -> str:
        return str(self.params["source_id"])


def corpus_name(dataset: str) -> str:
    return f"public_{dataset}"


def seeded_order[T](items: Sequence[T], key: str) -> list[T]:
    """A copy of `items` shuffled by a string seed (stable across processes and platforms)."""
    out = list(items)
    random.Random(f"omnirag-public:{key}").shuffle(out)
    return out


def download(url: str, dest: Path, *, sha256: str | None = None) -> Path:
    """Fetch `url` into `dest` unless it is already there (atomic rename); check `sha256` when given."""
    dest = Path(dest)
    if not dest.is_file():
        import httpx  # network only on this path

        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(60.0, read=300.0),
                          headers={"User-Agent": USER_AGENT}) as response:  # fmt: skip
            response.raise_for_status()
            with part.open("wb") as fh:
                for chunk in response.iter_bytes(1 << 20):
                    fh.write(chunk)
        part.replace(dest)
    if sha256 is not None and file_sha256(dest) != sha256:
        raise RuntimeError(f"{dest} does not match the pinned sha256 {sha256}; delete it and rebuild")
    return dest


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reset_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


_NUMBER_TEXT = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def significant_digits(text: str) -> int:
    """Significant digits of the first number written in `text` ('$1577.00' -> 6, '0.66' -> 2, '4.60' -> 3)."""
    match = _NUMBER_TEXT.search(text)
    if not match:
        return 0
    digits = match.group(0).replace(",", "").replace("-", "").replace(".", "")
    return len(digits.lstrip("0"))


def to_number(value: float) -> int | float:
    """An int when `value` is integral, else the float (so JSON shows `1577`, not `1577.0`)."""
    return int(value) if float(value).is_integer() else float(value)


YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def states_answer(question: str, answer: dict[str, Any]) -> bool:
    """True if the question text states its gold value (same rule as the generated sets)."""
    from eval.corpus_gen.questions import leaks_answer

    return leaks_answer(question, answer)


def evidence(file: str, locator: str) -> dict[str, str]:
    return {"file": file, "locator": locator}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def eval_arithmetic(expression: str) -> float | None:
    """The value of a plain arithmetic expression ('(2,756-2,680)/2,680 * 100', '$1,571.7 - 1,402'), else None.

    `$`, `%` and thousands separators are dropped; only numbers, + - * / and parentheses are accepted (no names).
    """
    text = expression.replace("$", "").replace("%", "").replace(",", "").replace("\u00a0", " ").strip()
    if not text or not re.fullmatch(r"[\d.\s+\-*/()]+", text):
        return None
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return None

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        raise ValueError(type(node).__name__)

    try:
        return walk(tree)
    except (ValueError, ZeroDivisionError):
        return None


_PRINTED_NUMBER = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])|(?<![\d.,])\d+(?:\.\d+)?(?![\d,])")


def printed_numbers(text: str) -> list[float]:
    """Every number printed in `text` ('1,571.7', '2019', '0.5'), as floats, signs ignored."""
    return [float(m.group(0).replace(",", "")) for m in _PRINTED_NUMBER.finditer(text)]


def close(a: float, b: float, rel_tol: float) -> bool:
    return abs(a - b) <= rel_tol * max(abs(a), abs(b)) or a == b
