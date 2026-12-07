"""The ingestion fingerprint: what decides the content of an index, one helper for the pipeline, the evaluation runner
and the scorer.

It covers the ingest-time switches (`components.two_paths`, `components.parsergen`), the chunking, the `ingest`,
`vision`, `cards` and (with parser generation on) `parsergen` sections and `PARSERGEN_OUTPUT_VERSION`,
`INGEST_OUTPUT_VERSION` and `VISION_PROMPT_VERSION` (code changes that alter what ingestion stores), and the endpoint
(name, model, base URL) of each role ingestion calls: `embed`, `vision`, `cards.role` and `parsergen.role`.
Answer-time roles (verifier, judge, full-read, ...) are not in it. Equal fingerprints may share an index; the
evaluation keeps one index per corpus and fingerprint at `<index_root>/<corpus>@<fingerprint>`. `ingest` records the
fingerprint and its settings in the store meta when it creates the index; opening the index later with a different one
is logged as a warning (the `two_paths` / `parsergen` switches themselves are a hard error,
`omnirag.pipeline.check_ingest_components`).

Version retention (`components.versions` and the `versions` settings that shape what is stored: the rewrite ratio of
stored diffs and the diff size a new version's card sees) is in it only when it differs from the defaults, so the
fingerprint of every configuration that leaves them alone is the one it had before versions existed (a first ingest
stores the same content either way; the settings matter only when files change).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from omnirag.config import DEFAULT_COMPONENTS, Config, VersionSettings
from omnirag.ingest.vision import VISION_PROMPT_VERSION

FINGERPRINT_KEY = "ingest_fingerprint"
SETTINGS_KEY = "ingest_settings"
RETRY_POLICY = {"max_degraded_retries"}  # `ingest` keys that decide when to retry, not what an index holds
VERSION_STORED = ("rewrite_min_ratio", "max_diff_chars")  # `versions` keys that change what is stored
# How a generated parser's result is normalised before the checks and storage (omnirag/parsergen/normalise.py); bump it
# when those rules change. 1: structured cells as compact JSON text, all-empty rows dropped (Task 34).
PARSERGEN_OUTPUT_VERSION = 1
# What the built-in parsers store; bump it when a parser's output changes. 1: up to F_core. 2: a PDF table's
# `table_text` chunk is headed by the text lines above it on its page (omnirag/ingest/parsers/pdf.py). 3: those caption
# lines are part of the header of every split piece of a long table; captions only from the table's own column.
# 4: `ingest.table_headers: multirow` (freeze-8 report-table headers). With `legacy` the parsers store what version 3
# stored, so that configuration keeps version 3 (`LEGACY_HEADERS_OUTPUT_VERSION`) and leaves `table_headers` out of the
# hash: freeze-7 indexes stay valid for it.
INGEST_OUTPUT_VERSION = 4
LEGACY_HEADERS_OUTPUT_VERSION = 3


def _off_switches(config: Config) -> set[str]:
    """`ingest` keys left out of the hash because their value reproduces an earlier freeze's output: freeze-7's
    `table_headers: legacy`, and freeze-9's `union_views` / `record_dates` when off (with their own settings). So
    the controls reuse the earlier indexes, while the new defaults (keys present) get a new fingerprint."""
    out = set()
    if config.ingest.table_headers == "legacy":
        out.add("table_headers")
    if not config.ingest.union_views:
        out.add("union_views")
    if not config.ingest.record_dates:
        out |= {"record_dates", "record_date_min_rows"}
    return out


def ingest_settings(config: Config) -> dict:
    """The settings the fingerprint hashes (JSON-safe, also stored in the index meta for a readable drift report)."""
    pg = bool(config.components["parsergen"])
    legacy = config.ingest.table_headers == "legacy"
    roles = {"embed": "embed", "vision": "vision", "cards": config.cards.role}
    if pg:
        roles["parsergen"] = config.parsergen.role
    endpoints = {}
    for label, role in roles.items():
        name, ep = config.endpoint_for(role)
        endpoints[label] = {"role": role, "endpoint": name, "model": ep.model, "base_url": ep.base_url}
    out = {
        "two_paths": bool(config.components["two_paths"]),
        "parsergen": pg,
        "chunking": {k: config.retrieval[k] for k in ("chunk_words", "overlap_words", "embed_max_chars")},
        "endpoints": endpoints,
        "ingest": config.ingest.model_dump(mode="json", exclude=RETRY_POLICY | _off_switches(config)),
        "vision": config.vision.model_dump(mode="json"),
        "cards": config.cards.model_dump(mode="json"),
        "parsergen_settings": config.parsergen.model_dump(mode="json") if pg else None,
        "ingest_output": LEGACY_HEADERS_OUTPUT_VERSION if legacy else INGEST_OUTPUT_VERSION,
        "vision_prompt": VISION_PROMPT_VERSION,
    }
    if pg:  # only with parser generation on: other configurations keep their fingerprints
        out["parsergen_output"] = PARSERGEN_OUTPUT_VERSION
    versions = {"enabled": bool(config.components["versions"]),
                **{k: getattr(config.versions, k) for k in VERSION_STORED}}  # fmt: skip
    defaults = {"enabled": DEFAULT_COMPONENTS["versions"], **{k: getattr(VersionSettings(), k) for k in VERSION_STORED}}
    if versions != defaults:  # see the module docstring: defaults leave earlier fingerprints unchanged
        out["versions"] = versions
    return out


def ingest_fingerprint(config: Config) -> str:
    """Short hash (8 hex) of `ingest_settings(config)`."""
    blob = json.dumps(ingest_settings(config), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def index_dir_for(index_root: str | Path, corpus: str, config: Config) -> Path:
    """`<index_root>/<corpus>@<fingerprint>`: the index of one corpus under one ingestion configuration."""
    return Path(index_root) / f"{corpus}@{ingest_fingerprint(config)}"


def drift(recorded: dict, current: dict, prefix: str = "") -> list[str]:
    """Dotted keys whose values differ between two `ingest_settings` dicts."""
    out = []
    for key in sorted(set(recorded) | set(current)):
        a, b = recorded.get(key), current.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            out += drift(a, b, f"{prefix}{key}.")
        elif a != b:
            out.append(f"{prefix}{key}")
    return out


__all__ = [
    "FINGERPRINT_KEY", "INGEST_OUTPUT_VERSION", "PARSERGEN_OUTPUT_VERSION", "SETTINGS_KEY", "VISION_PROMPT_VERSION", "drift", "index_dir_for", "ingest_fingerprint",
    "ingest_settings",
]  # fmt: skip
