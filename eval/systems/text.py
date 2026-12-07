"""Plain text of a corpus for the text-only baselines, with an honest note for every file they cannot read."""

from __future__ import annotations

from pathlib import Path

from eval.corpus_gen.util import IMAGE_SUFFIXES, TEXT_SUFFIXES, _sqlite_text, corpus_files, extract_text

# .pptx goes through `extract_text` (slide text and tables), as an assistant reading an uploaded folder would see it;
# no corpus run by a text baseline before core_large contained a .pptx (docs/plans/2026-12-03-replan/42_*.md).
EXTRACTOR_SUFFIXES = frozenset({".db", ".xlsx", ".pdf", ".docx", ".pptx", ".sqlite"}) | TEXT_SUFFIXES


def read_file_text(path: Path) -> tuple[str, bool]:
    """(text, read_raw). Files with an extractor go through it (`.sqlite` like `.db`); any other file is read as raw
    text when it is strict UTF-8, which is what a text-only system sees of an .eml, .srt, .ics or .json file. A file
    that is not UTF-8 raises UnicodeDecodeError."""
    suffix = path.suffix.lower()
    if suffix == ".sqlite":
        return _sqlite_text(path), False
    if suffix in EXTRACTOR_SUFFIXES:
        return extract_text(path), False
    return path.read_bytes().decode("utf-8"), True


def corpus_texts(root: Path) -> tuple[list[tuple[str, str]], list[dict], list[str]]:
    """([(relpath, text)] in sorted order, notes of skipped files, relpaths read as raw text).

    A file that cannot be read as text (not UTF-8, or a failing reader) is left out and noted, which is what a text-only
    baseline sees; an image stays with empty text and a note.
    """
    root = Path(root)
    files: list[tuple[str, str]] = []
    notes: list[dict] = []
    raw: list[str] = []
    for path in corpus_files(root):
        rel = path.relative_to(root).as_posix()
        if path.suffix.lower() in IMAGE_SUFFIXES:
            files.append((rel, ""))
            notes.append({"file": rel, "note": "image: no text content"})
            continue
        try:
            text, is_raw = read_file_text(path)
        except Exception as exc:  # noqa: BLE001 - any reader failure means the baseline cannot see this file
            notes.append({"file": rel, "note": f"skipped: {type(exc).__name__}: {str(exc)[:200]}"})
            continue
        files.append((rel, text))
        if is_raw:
            raw.append(rel)
    return files, notes, raw
