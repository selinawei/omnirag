"""Accepted generated parsers on disk: `<index_dir>/parsers/<signature_hash>/{parser.py, meta.json}`.

The registry only stores source code; a registered parser is always executed through the sandbox, never imported.
An entry missing either file or with unreadable metadata counts as absent (and is overwritten when regenerated).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

PARSERS_DIR = "parsers"
PARSER_FILE = "parser.py"
META_FILE = "meta.json"
_HASH = re.compile(r"[0-9a-f]{8,64}")


@dataclass
class RegisteredParser:
    signature_hash: str
    code: str
    meta: dict
    path: Path  # the entry's directory


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class ParserStore:
    def __init__(self, index_dir: Path):
        self.root = Path(index_dir) / PARSERS_DIR

    def _dir(self, signature_hash: str) -> Path:
        if not _HASH.fullmatch(signature_hash):
            raise ValueError(f"not a signature hash: {signature_hash!r}")
        return self.root / signature_hash

    def lookup(self, signature_hash: str) -> RegisteredParser | None:
        d = self._dir(signature_hash)
        try:
            code = (d / PARSER_FILE).read_text(encoding="utf-8")
            meta = json.loads((d / META_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(meta, dict) or meta.get("signature_hash") != signature_hash:
            return None
        return RegisteredParser(signature_hash, code, meta, d)

    def save(self, signature_hash: str, code: str, meta: dict) -> RegisteredParser:
        """Write (or replace) an entry; parser.py first, so a crash never leaves metadata without code."""
        d = self._dir(signature_hash)
        d.mkdir(parents=True, exist_ok=True)
        meta = {**meta, "signature_hash": signature_hash}
        _atomic_write(d / PARSER_FILE, code)
        _atomic_write(d / META_FILE, json.dumps(meta, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
        return RegisteredParser(signature_hash, code, meta, d)

    def entries(self) -> list[RegisteredParser]:
        if not self.root.is_dir():
            return []
        found = (self.lookup(d.name) for d in sorted(self.root.iterdir()) if _HASH.fullmatch(d.name))
        return [e for e in found if e is not None]
