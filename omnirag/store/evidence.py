"""Evidence id grammar: formatters, one regex per kind, parser and content hashing."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

_NAME = r"[a-z0-9_]+"
ROW_RE = re.compile(rf"^row:({_NAME}):([0-9]+)$")
CHUNK_RE = re.compile(rf"^chunk:({_NAME}):c([0-9]+)$")
PAGE_RE = re.compile(rf"^page:({_NAME}):([0-9]+)$")
SEC_RE = re.compile(rf"^sec:({_NAME}):([0-9]+)$")
IMG_RE = re.compile(rf"^img:({_NAME})$")
SQL_RE = re.compile(r"^sql:([0-9a-f]{12})$")
CALC_RE = re.compile(r"^calc:([0-9a-f]{12})$")

_KINDS = (
    ("row", ROW_RE, (str, int)),
    ("chunk", CHUNK_RE, (str, int)),
    ("page", PAGE_RE, (str, int)),
    ("sec", SEC_RE, (str, int)),
    ("img", IMG_RE, (str,)),
    ("sql", SQL_RE, (str,)),
    ("calc", CALC_RE, (str,)),
)


@dataclass(frozen=True)
class EvidenceRef:
    kind: str
    parts: tuple


def parse_evidence_id(s: str) -> EvidenceRef:
    """Parse an evidence id; raise ValueError if it matches no kind."""
    if isinstance(s, str):
        for kind, regex, types in _KINDS:
            m = regex.fullmatch(s)
            if m:
                return EvidenceRef(kind, tuple(t(g) for t, g in zip(types, m.groups())))
    raise ValueError(f"malformed evidence id: {s!r}")


def row_id(table: str, rid: int) -> str:
    return f"row:{table}:{rid}"


def chunk_id(source_id: str, ord: int) -> str:
    return f"chunk:{source_id}:c{ord}"


def page_id(source_id: str, page: int) -> str:
    return f"page:{source_id}:{page}"


def sec_id(source_id: str, section_ord: int) -> str:
    return f"sec:{source_id}:{section_ord}"


def img_id(source_id: str) -> str:
    return f"img:{source_id}"


def content_id(prefix: str, payload: dict[str, Any]) -> str:
    """prefix + first 12 hex of sha256 over the canonical JSON of payload."""
    canon = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return prefix + hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]
