"""Build the evaluation corpora and their question and gold files.

`build_set(name)` renders the corpus of a set into `<corpora>/<name>/files/` (the files a system may ingest), the
generator-private chart data into `<corpora>/<name>/_gen/`, a `MANIFEST.json` of the corpus files (sha256, format,
token estimate, plus fingerprints of the world and of the generator code), and the question and gold JSONL files of
the set. The corpora are gitignored and rebuilt from the seeds in `questions.SETS`; the JSONL files are committed and
are written only when the corpus goes to the default corpora directory (or when the caller names the JSONL
directories). `corpus_staleness` tells whether a built corpus still matches the generator.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from eval.corpus_gen.questions import SETS, set_records, to_jsonl
from eval.corpus_gen.render_docs import render_docs
from eval.corpus_gen.render_structured import render_structured
from eval.corpus_gen.util import corpus_files, extract_text
from eval.corpus_gen.world import World, build_world

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPORA_DIR = REPO_ROOT / "data" / "corpora"
QUESTIONS_DIR = REPO_ROOT / "eval" / "data" / "questions"
GOLD_DIR = REPO_ROOT / "eval" / "gold"
MANIFEST = "MANIFEST.json"
# the code that determines the corpus bytes; a change to any of them makes a built corpus stale
GENERATOR_SOURCES = ("world.py", "render_structured.py", "render_docs.py", "filler.py", "util.py")
FORMATS = {".db": "sqlite", ".xlsx": "xlsx", ".csv": "csv", ".pdf": "pdf", ".docx": "docx", ".md": "markdown",
           ".png": "png", ".jpg": "jpg", ".jpeg": "jpg", ".eml": "eml", ".pptx": "pptx"}  # fmt: skip


def world_of(set_name: str) -> World:
    qset = SETS[set_name]
    return build_world(qset.seed, qset.difficulty, qset.scale)  # type: ignore[arg-type]


def build_corpus(set_name: str, corpora_dir: Path = CORPORA_DIR, world: World | None = None) -> Path:
    """Render the corpus of `set_name` into a clean `<corpora_dir>/<set_name>/`; return that directory."""
    world = world or world_of(set_name)
    root = Path(corpora_dir) / set_name
    for part in ("files", "_gen"):
        if (root / part).exists():
            shutil.rmtree(root / part)
    (root / MANIFEST).unlink(missing_ok=True)
    render_structured(world, root)
    render_docs(world, root)
    write_manifest(set_name, root, world)
    return root


def corpus_staleness(set_name: str, root: Path) -> str | None:
    """None if the corpus at `root` matches the current generator and its manifest, else the reason it does not."""
    path = Path(root) / MANIFEST
    if not path.is_file():
        return "has no manifest"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    qset = SETS[set_name]
    if (manifest.get("set"), manifest.get("seed"), manifest.get("difficulty")) != (
        set_name,
        qset.seed,
        qset.difficulty,
    ):
        return "was built for another set, seed or difficulty"
    if manifest.get("generator_sha256") != generator_fingerprint():
        return "was built by another version of the generator code"
    if manifest.get("world_sha256") != world_fingerprint(world_of(set_name)):
        return "was built from another world"
    listed = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    if listed != file_hashes(Path(root) / "files", corpus_only=True):
        return "has files that differ from its manifest"
    return None


def world_fingerprint(world: World) -> str:
    return hashlib.sha256(world.to_json().encode("utf-8")).hexdigest()


def generator_fingerprint() -> str:
    digest = hashlib.sha256()
    for name in GENERATOR_SOURCES:
        digest.update(name.encode() + b"\0" + (Path(__file__).parent / name).read_bytes())
    return digest.hexdigest()


def write_manifest(set_name: str, root: Path, world: World | None = None) -> Path:
    """`MANIFEST.json`: every corpus file with its sha256, format, size and token estimate (characters / 4)."""
    files_dir = root / "files"
    entries, characters = [], 0
    for path in corpus_files(files_dir):
        text_length = len(extract_text(path))
        characters += text_length
        entries.append(
            {
                "path": path.relative_to(files_dir).as_posix(),
                "format": FORMATS[path.suffix.lower()],
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "tokens": text_length // 4,
            }
        )
    qset = SETS[set_name]
    manifest = {
        "set": set_name,
        "seed": qset.seed,
        "difficulty": qset.difficulty,
        "world_sha256": world_fingerprint(world or world_of(set_name)),
        "generator_sha256": generator_fingerprint(),
        "file_count": len(entries),
        "total_tokens": characters // 4,
        "files": entries,
    }
    path = root / MANIFEST
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return path


def write_questions(
    set_name: str, questions_dir: Path = QUESTIONS_DIR, gold_dir: Path = GOLD_DIR, world: World | None = None
) -> tuple[Path, Path]:
    """Write `<questions_dir>/<set>.jsonl` and `<gold_dir>/<set>.jsonl`."""
    questions, gold = set_records(world or world_of(set_name), SETS[set_name])
    paths = (Path(questions_dir) / f"{set_name}.jsonl", Path(gold_dir) / f"{set_name}.jsonl")
    for path, records in zip(paths, (questions, gold), strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(to_jsonl(records), encoding="utf-8")
    return paths


def build_set(
    set_name: str,
    corpora_dir: Path = CORPORA_DIR,
    questions_dir: Path | None = None,
    gold_dir: Path | None = None,
) -> tuple[Path, bool]:
    """Corpus and manifest of one set, plus its questions and gold; returns (corpus directory, JSONL written).

    Without explicit JSONL directories, the committed files under `eval/` are rewritten only when the corpus goes to
    the default corpora directory, so a build elsewhere never touches them.
    """
    world = world_of(set_name)
    root = build_corpus(set_name, corpora_dir, world)
    if questions_dir is None and gold_dir is None:
        if Path(corpora_dir).resolve() != CORPORA_DIR.resolve():
            return root, False
        questions_dir, gold_dir = QUESTIONS_DIR, GOLD_DIR
    write_questions(set_name, questions_dir or QUESTIONS_DIR, gold_dir or GOLD_DIR, world)
    return root, True


def file_hashes(directory: Path, corpus_only: bool = False) -> dict[str, str]:
    """Relative path -> sha256 of every file under `directory` (only `corpus_files` if `corpus_only`)."""
    paths = corpus_files(directory) if corpus_only else [p for p in sorted(Path(directory).rglob("*")) if p.is_file()]
    return {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def determinism(set_name: str) -> list[str]:
    """Build the set twice into fresh temporary directories; return the paths whose bytes differ (empty if none)."""
    hashes = []
    for _ in range(2):
        with tempfile.TemporaryDirectory(prefix=f"corpus-{set_name}-") as tmp:
            out = Path(tmp)
            build_set(set_name, out / "corpora", out / "questions", out / "gold")
            hashes.append(file_hashes(out))
    first, second = hashes
    return sorted(path for path in first.keys() | second.keys() if first.get(path) != second.get(path))


RECORD_BINS = ((0, 10), (11, 40), (41, 100), (101, 200), (201, 400), (401, 10**9))


def set_stats(set_name: str, corpora_dir: Path = CORPORA_DIR, gold_dir: Path = GOLD_DIR) -> str:
    """A text report: corpus files and chars/4 tokens per format (from the manifest, building the corpus if it is
    stale) and, from the gold notes ('Records read: N (...)'), the records each answerable question reads."""
    root = Path(corpora_dir) / set_name
    if corpus_staleness(set_name, root):
        build_corpus(set_name, corpora_dir)
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    by_format: dict[str, list[int]] = {}
    for entry in manifest["files"]:
        by_format.setdefault(entry["format"], []).append(entry["tokens"])
    lines = [f"{set_name}: {manifest['file_count']} files, {manifest['total_tokens']:,} tokens (chars/4)"]
    for fmt, tokens in sorted(by_format.items(), key=lambda item: -sum(item[1])):
        lines.append(f"  {fmt:9s} {len(tokens):4d} files {sum(tokens):9,d} tokens")
    gold = [
        json.loads(line) for line in (Path(gold_dir) / f"{set_name}.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    counts = []
    for record in gold:
        if "Records read: " in record["note"]:
            tail = record["note"].split("Records read: ")[1]
            counts.append(
                (record["id"], record["template"], int(tail.split(" ")[0]), tail.split(" ", 1)[1].rstrip("."))
            )
    if not counts:
        return "\n".join(lines + ["  (no record counts in the gold notes: not a multi-source set)"])
    lines.append("records read per answerable question:")
    for low, high in RECORD_BINS:
        n = sum(low <= count <= high for _, _, count, _ in counts)
        label = f"{low}-{high}" if high < 10**9 else f">{low - 1}"
        lines.append(f"  {label:>8s} {n:3d} {'#' * n}")
    lines.append("per template (min / median / max):")
    for template in sorted({t for _, t, _, _ in counts}):
        values = sorted(c for _, t, c, _ in counts if t == template)
        lines.append(f"  {template} n={len(values):2d} {values[0]} / {values[len(values) // 2]} / {values[-1]}")
    lines.append("per question:")
    lines += [f"  {qid} {template} {count} {detail}" for qid, template, count, detail in counts]
    return "\n".join(lines)
