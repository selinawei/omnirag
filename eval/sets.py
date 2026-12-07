"""Question sets of the evaluation: `eval/data/questions/<set>.jsonl` (id, set, corpus, question).

The answer keys are kept apart and read by `eval/score.py` only; nothing here (or in the runner and the system
adapters) opens them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# `large` is the multi-source synthetic test set (about 500k tokens, records spread over eml, pptx, md, db, csv, xlsx);
# `large_dev` is its tuning set, built from another world of the same scale (eval/corpus_gen/questions.py SETS).
ALIASES = {
    "core": ("core_easy", "core_hard", "core_public"),
    "large": ("core_large",),
    "large_dev": ("core_large_dev",),
    # public dev samples for freeze-8 validation, one corpus per question (eval/public/devsamples.py)
    "public_dev_samples": ("tatqa_dev", "chartqa_dev"),
}
_SET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


@dataclass(frozen=True)
class Question:
    id: str
    set: str
    corpus: str
    question: str


def questions_dir(root: Path = ROOT) -> Path:
    return Path(root) / "eval" / "data" / "questions"


def corpus_dir(corpus: str, root: Path = ROOT) -> Path:
    """Where the files of a corpus are: `data/corpora/<corpus>/files`."""
    return Path(root) / "data" / "corpora" / corpus / "files"


def resolve_set_names(spec: str) -> list[str]:
    """`core_easy`, a comma list `core_easy,dev`, or the alias `core`, as a duplicate-free list of set names."""
    names: list[str] = []
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        for name in ALIASES.get(part, (part,)):
            if not _SET_NAME.match(name):
                raise ValueError(f"invalid set name {name!r}")
            if name not in names:
                names.append(name)
    if not names:
        raise ValueError("no question set given")
    return names


def load_set(name: str, root: Path = ROOT) -> list[Question]:
    """The questions of `name` (also a comma list or an alias), in file order. Ids must be unique across sets."""
    out: list[Question] = []
    seen: dict[str, str] = {}
    for set_name in resolve_set_names(name):
        path = questions_dir(root) / f"{set_name}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"no question set {set_name!r} (expected {path})")
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                q = Question(id=str(d["id"]), set=str(d["set"]), corpus=str(d["corpus"]), question=str(d["question"]))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{n}: not a question record ({exc})") from None
            if q.id in seen:
                raise ValueError(f"duplicate question id {q.id!r} ({seen[q.id]} and {set_name})")
            seen[q.id] = set_name
            out.append(q)
    return out
