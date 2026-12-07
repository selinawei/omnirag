"""Reuse an index under a new ingestion fingerprint when the change cannot alter what that corpus stores.

Round 6 bumped the fingerprint for two ingest changes only: the vision prompt (images) and the caption above PDF
tables. A corpus with no image, PDF or document-container file stores the same content under either version, so its
index is copied (APFS clone, `cp -c`) to `<corpus>@<new fingerprint>` and its meta is set to the new fingerprint and
settings, with `reused_from` naming the old directory. Corpora that hold such files are refused: they are re-ingested.

    uv run python ops/reuse_index.py OLD_FP CORPUS [CORPUS ...]
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from omnirag.config import load_config
from omnirag.ingest.fingerprint import FINGERPRINT_KEY, SETTINGS_KEY, ingest_fingerprint, ingest_settings
from omnirag.store import Store

ROOT = Path(__file__).resolve().parent.parent
AFFECTED = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".docx", ".pptx", ".epub", ".xlsx", ".odt"}


def main(old_fp: str, corpora: list[str]) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    new_fp = ingest_fingerprint(config)
    for corpus in corpora:
        files = [p for p in (ROOT / "data/corpora" / corpus / "files").rglob("*") if p.is_file()]
        bad = [p.name for p in files if p.suffix.lower() in AFFECTED]
        if bad:
            sys.exit(f"{corpus}: holds {bad[:3]}: re-ingest it instead")
        src, dst = ROOT / "data/index" / f"{corpus}@{old_fp}", ROOT / "data/index" / f"{corpus}@{new_fp}"
        if dst.exists():
            print(f"{corpus}: {dst.name} exists, skipped")
            continue
        subprocess.run(["cp", "-cR", str(src), str(dst)], check=True)
        store = Store(dst)
        store.set_meta(FINGERPRINT_KEY, new_fp)
        store.set_meta(SETTINGS_KEY, json.dumps(ingest_settings(config), sort_keys=True, default=str))
        store.set_meta("reused_from", src.name)
        store.close()
        print(f"{corpus}: {src.name} -> {dst.name}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
