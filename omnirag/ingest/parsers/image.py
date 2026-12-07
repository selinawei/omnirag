"""Standalone image files: one ParsedImage; captioning/OCR happens later in the pipeline."""

from __future__ import annotations

from pathlib import Path

from omnirag.ingest.contract import ParsedImage, ParsedSource


def parse_image(path: Path) -> ParsedSource:
    path = Path(path)
    return ParsedSource(format="image", title=path.name, images=[ParsedImage(path)])
