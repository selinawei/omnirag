"""Build, verify and determinism-check the all-format and dev-format corpora and their question and gold files.

`build_format(fmt)` writes `<corpora>/<corpus>/files/` (the files a system may ingest) and `MANIFEST.json` (sha256,
size and format of every file, plus a fingerprint of the generator code). The corpora are gitignored and rebuilt from
the seed; the question and gold JSONL files are committed and written only when the corpora go to the default
directory: `eval/data/questions/allformat.jsonl` + `eval/gold/allformat.jsonl` (40 questions) and
`eval/data/questions/dev_formats.jsonl` + `eval/gold/dev_formats.jsonl` (8 questions).

`verify` re-reads every corpus with the reference parsers and recomputes every gold answer from their output (the
generator is not consulted); a mismatch, a parse failure of a well-formed file, or a malformed dev file that parses
is reported.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval.allformat.generate import DEV_FORMATS, FORMATS, corpus_name, generate
from eval.allformat.questions import RECOMPUTE, agrees, questions_for, records, to_jsonl
from eval.allformat.reference_parsers import parse_corpus

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPORA_DIR = REPO_ROOT / "data" / "corpora"
QUESTIONS_DIR = REPO_ROOT / "eval" / "data" / "questions"
GOLD_DIR = REPO_ROOT / "eval" / "gold"
MANIFEST = "MANIFEST.json"
SETS = {"allformat": FORMATS, "dev_formats": DEV_FORMATS}
GENERATOR_SOURCES = ("generate.py",)
FORMAT_LABELS = {
    "eml": "email (RFC 5322 / MIME)", "gpx": "GPX 1.1", "slack": "Slack export (zip of JSON)",
    "health": "Apple Health export XML", "parquet": "Apache Parquet", "pptx": "PowerPoint (OOXML)", "epub": "EPUB 3",
    "ipynb": "Jupyter notebook (nbformat 4)", "ics": "iCalendar", "vcf": "vCard", "srt": "SubRip subtitles",
    "bib": "BibTeX",
}  # fmt: skip


def generator_fingerprint() -> str:
    h = hashlib.sha256()
    for name in GENERATOR_SOURCES:
        h.update((Path(__file__).parent / name).read_bytes())
    return h.hexdigest()[:16]


def file_hashes(root: Path) -> dict[str, str]:
    root = Path(root)
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}  # fmt: skip


def build_format(fmt: str, corpora_dir: Path = CORPORA_DIR) -> tuple[Path, Any]:
    """Render the corpus of `fmt` into a clean `<corpora_dir>/<corpus>/`; return (that directory, the facts)."""
    root = Path(corpora_dir) / corpus_name(fmt)
    if (root / "files").exists():
        shutil.rmtree(root / "files")
    (root / MANIFEST).unlink(missing_ok=True)
    facts = generate(fmt, root / "files")
    malformed = list(getattr(facts, "malformed", []))
    manifest = {
        "corpus": corpus_name(fmt), "format": fmt, "format_label": FORMAT_LABELS[fmt],
        "generator": generator_fingerprint(), "malformed": malformed,
        "files": [{"path": rel, "sha256": sha, "bytes": (root / "files" / rel).stat().st_size}
                  for rel, sha in file_hashes(root / "files").items()],
    }  # fmt: skip
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return root, facts


def set_records(set_name: str, corpora_dir: Path = CORPORA_DIR) -> tuple[list[dict], list[dict]]:
    """Build every corpus of a set and return its (question records, gold records)."""
    questions, gold = [], []
    for fmt in SETS[set_name]:
        _, facts = build_format(fmt, corpora_dir)
        q, g = records(fmt, questions_for(fmt, facts))
        questions += q
        gold += g
    return questions, gold


def build_set(set_name: str, corpora_dir: Path = CORPORA_DIR, *, write_jsonl: bool | None = None) -> bool:
    """Build a set; write its JSONL files when `write_jsonl` (default: only for the default corpora directory)."""
    questions, gold = set_records(set_name, corpora_dir)
    if write_jsonl is None:
        write_jsonl = Path(corpora_dir).resolve() == CORPORA_DIR.resolve()
    if write_jsonl:
        QUESTIONS_DIR.mkdir(parents=True, exist_ok=True)
        GOLD_DIR.mkdir(parents=True, exist_ok=True)
        (QUESTIONS_DIR / f"{set_name}.jsonl").write_text(to_jsonl(questions), encoding="utf-8")
        (GOLD_DIR / f"{set_name}.jsonl").write_text(to_jsonl(gold), encoding="utf-8")
    return write_jsonl


def corpus_staleness(fmt: str, corpora_dir: Path = CORPORA_DIR) -> str | None:
    root = Path(corpora_dir) / corpus_name(fmt)
    if not (root / MANIFEST).is_file():
        return "has no manifest"
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("generator") != generator_fingerprint():
        return "was built by another version of the generator"
    listed = {f["path"]: f["sha256"] for f in manifest["files"]}
    if file_hashes(root / "files") != listed:
        return "has files that differ from its manifest"
    return None


def read_gold(set_name: str, gold_dir: Path = GOLD_DIR) -> list[dict[str, Any]]:
    path = Path(gold_dir) / f"{set_name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@dataclass
class VerifyReport:
    checked: int = 0
    mismatches: list[str] = field(default_factory=list)
    parse_problems: list[str] = field(default_factory=list)


def verify_set(set_name: str, corpora_dir: Path = CORPORA_DIR, gold: list[dict[str, Any]] | None = None
               ) -> VerifyReport:  # fmt: skip
    """Recompute every gold answer of a set from the reference parsers' output of the built corpora."""
    gold = gold if gold is not None else read_gold(set_name)
    report = VerifyReport()
    by_format: dict[str, list[dict[str, Any]]] = {}
    for g in gold:
        by_format.setdefault(g["format"], []).append(g)
    for fmt in SETS[set_name]:
        root = Path(corpora_dir) / corpus_name(fmt)
        manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        parsed, errors = parse_corpus(fmt, root / "files")
        expected_bad = set(manifest.get("malformed", []))
        for rel, err in errors.items():
            if rel not in expected_bad:
                report.parse_problems.append(f"{fmt}: {rel} failed to parse: {err}")
        for rel in sorted(expected_bad - set(errors)):
            report.parse_problems.append(f"{fmt}: {rel} is malformed on purpose but parsed without error")
        for g in by_format.get(fmt, []):
            report.checked += 1
            try:
                value = RECOMPUTE[g["template"]](parsed, g["params"])
            except Exception as e:  # noqa: BLE001 - a recomputation crash is a mismatch to report, not a stop
                report.mismatches.append(f"{g['id']}: recomputation failed: {type(e).__name__}: {e}")
                continue
            if not agrees(g["answer"], value, g["params"]):
                report.mismatches.append(f"{g['id']}: gold {g['answer']['value']!r} != recomputed {value!r}")
    return report


def determinism(set_name: str) -> list[str]:
    """Build a set twice into temporary directories; the relative paths whose bytes differ (corpora and records)."""
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        ra, rb = set_records(set_name, Path(a)), set_records(set_name, Path(b))
        ha, hb = file_hashes(Path(a)), file_hashes(Path(b))
    diffs = sorted(p for p in set(ha) | set(hb) if ha.get(p) != hb.get(p))
    if to_jsonl(ra[0]) != to_jsonl(rb[0]):
        diffs.append(f"{set_name} question records")
    if to_jsonl(ra[1]) != to_jsonl(rb[1]):
        diffs.append(f"{set_name} gold records")
    return diffs
