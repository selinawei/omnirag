"""Probe a file of an unseen format: its signature (registry key), a bounded sample and a structure summary.

The signature is extension + magic prefix (binary kinds only; a text file's first bytes are content) + mime guess +
kind + a top-level structure hint: zip top-level entries and `mimetype`, XML root tag and namespace, JSON top-level
type and object keys (for arrays and JSON Lines, the keys most items share). It is deliberately coarse: files of one
format should share it even when their content differs, and a registered parser is re-checked on every new file
anyway (see `checks.run_checks(full=False)`); regeneration is capped per signature per run
(`parsergen.max_regenerations_per_format`).
"""

from __future__ import annotations

import codecs
import hashlib
import json
import mimetypes
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HEAD_BYTES = 65536  # bytes read to classify a file
MAGIC_BYTES = 4
HEX_SAMPLE_BYTES = 512
ZIP_MAGIC = (b"PK\x03\x04", b"PK\x05\x06")
PARQUET_MAGIC = b"PAR1"
KINDS = ("zip", "parquet", "xml", "json", "email", "text", "binary")
EMAIL_HEADERS = frozenset(
    {"from", "to", "cc", "subject", "date", "message-id", "mime-version", "content-type", "received", "reply-to",
     "return-path", "delivered-to"}
)  # fmt: skip
# Zip members holding text a reader would ask about (others are listed but not excerpted).
ZIP_TEXT_EXTS = (".xml", ".xhtml", ".html", ".htm", ".opf", ".ncx", ".json", ".ipynb", ".txt", ".csv", ".md", ".svg")

_MIME = mimetypes.MimeTypes()  # built-in table only, so the guess is the same on every machine
_HEADER_LINE = re.compile(r"^([!-9;-~]+):")  # RFC 5322 field name
_XML_PROLOG = re.compile(r"(?:\s+|<\?.*?\?>|<!--.*?-->|<!DOCTYPE(?:[^>\[]|\[.*?\])*>)*", re.DOTALL | re.IGNORECASE)
_XML_ROOT = re.compile(r"<([A-Za-z_][\w:.-]*)((?:[^>\"']|\"[^\"]*\"|'[^']*')*)>")
_XMLNS = re.compile(r"\bxmlns\s*=\s*[\"']([^\"']*)[\"']")
_XML_TAG = re.compile(r"<([A-Za-z_][\w:.-]*)")
_PRINTABLE = re.compile(rb"[\x20-\x7e]{4,}")


@dataclass
class Probe:
    path: Path
    size: int
    kind: str  # one of KINDS
    signature: dict
    signature_hash: str
    sample: str  # first bytes as text, or a hex dump for binary kinds
    sample_note: str
    structure: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        """What the writer sees (no host path)."""
        return {
            "file_name": self.path.name, "size_bytes": self.size, "kind": self.kind, "signature": self.signature,
            "structure": self.structure, "sample_note": self.sample_note, "sample": self.sample,
        }  # fmt: skip


def decode_text(data: bytes) -> str | None:
    """Decode a (possibly truncated) prefix: UTF-8, else cp1252 when it reads as text; None for binary data."""
    if b"\0" in data:
        return None
    try:
        return codecs.getincrementaldecoder("utf-8-sig")().decode(data, final=False)
    except UnicodeDecodeError:
        pass
    text = data.decode("cp1252", errors="replace")
    bad = sum(1 for ch in text if (ord(ch) < 32 and ch not in "\t\n\r\f") or ch == "�")
    return text if bad <= len(text) // 100 else None


def looks_like_email(text: str) -> bool:
    """RFC 5322 header block (>= 2 header lines, at least two well-known email fields) followed by a blank line."""
    names: list[str] = []
    for line in text.splitlines()[:300]:
        if not line.strip():
            return len(names) >= 2 and len(EMAIL_HEADERS & set(names)) >= 2
        if line[0] in " \t" and names:
            continue  # folded header
        m = _HEADER_LINE.match(line)
        if m is None:
            return False
        names.append(m.group(1).lower())
    return False


def sniff_kind(head: bytes) -> str:
    if head.startswith(ZIP_MAGIC):
        return "zip"
    if head.startswith(PARQUET_MAGIC):
        return "parquet"
    text = decode_text(head)
    if text is None:
        return "binary"
    s = text.lstrip()
    if s.startswith("<"):
        return "xml"
    if s.startswith(("{", "[")):
        return "json"
    return "email" if looks_like_email(text) else "text"


def read_head(path: Path, n: int = HEAD_BYTES) -> bytes:
    with open(path, "rb") as f:
        return f.read(n)


def xml_root(text: str) -> tuple[str | None, str | None]:
    """(root tag, default namespace) of an XML/HTML document prefix."""
    m = _XML_PROLOG.match(text)
    rest = text[m.end() :] if m else text
    root = _XML_ROOT.match(rest)
    if root is None:
        return None, None
    ns = _XMLNS.search(root.group(2))
    return root.group(1), ns.group(1) if ns else None


def load_json(data: bytes) -> tuple[str, Any] | None:
    """('json', value) or ('jsonl', [values]); None if neither parses."""
    text = data.decode("utf-8-sig", errors="replace")
    try:
        return "json", json.loads(text)
    except ValueError:
        pass
    values = []
    for line in text.splitlines():
        if line.strip():
            try:
                values.append(json.loads(line))
            except ValueError:
                return None
    return ("jsonl", values) if values else None


def _type_name(v: Any) -> str:
    if isinstance(v, dict):
        return "object"
    if isinstance(v, list):
        return "array"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int | float):
        return "number"
    return "null" if v is None else "string"


def _digits(name: str) -> str:
    return re.sub(r"\d+", "#", name)


def _zip_summary(path: Path, sample_bytes: int) -> tuple[dict, dict, str]:
    """(signature hint, structure summary, excerpts text) for a zip archive."""
    try:
        with zipfile.ZipFile(path) as z:
            infos = sorted(z.infolist(), key=lambda i: i.filename)
            mimetype = None
            if "mimetype" in z.namelist():
                mimetype = z.open("mimetype").read(100).decode("ascii", errors="replace").strip()
            top_files, top_dirs = set(), set()
            for info in infos:
                first, sep, _ = info.filename.partition("/")
                if sep:
                    top_dirs.add(first + "/")
                elif not info.is_dir():
                    top_files.add(_digits(first))
            excerpts: list[str] = []
            budget = sample_bytes
            for info in infos:
                if budget <= 0 or len(excerpts) >= 4:
                    break
                name = info.filename
                if info.is_dir() or not name.lower().endswith(ZIP_TEXT_EXTS) or "_rels/" in name:
                    continue
                if name.startswith(("META-INF/", "docProps/", "__MACOSX/")) or "[Content_Types]" in name:
                    continue
                try:
                    data = z.open(info).read(min(budget, 4000))
                except (RuntimeError, zipfile.BadZipFile, OSError, EOFError):
                    continue
                text = decode_text(data)
                if text:
                    excerpts.append(f"--- {name} (first {len(data)} of {info.file_size} bytes)\n{text}")
                    budget -= len(data)
    except (zipfile.BadZipFile, OSError, EOFError, RuntimeError) as e:
        return {"zip": "unreadable"}, {"error": f"{type(e).__name__}: {e}"}, ""
    hint = {"mimetype": mimetype, "top": sorted(top_files) + (sorted(top_dirs) if len(top_dirs) <= 4 else ["*/"])}
    members = [[i.filename, i.file_size] for i in infos[:60]]
    summary = {"members": members, "n_members": len(infos), "mimetype": mimetype}
    return hint, summary, "\n".join(excerpts)


def _parquet_summary(path: Path) -> dict:
    try:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        schema = pf.schema_arrow
        head: list = []
        if pf.metadata.num_row_groups:
            head = pf.read_row_group(0).slice(0, 5).to_pylist()
        return {
            "columns": [[f.name, str(f.type)] for f in schema][:100], "num_rows": pf.metadata.num_rows,
            "row_groups": pf.metadata.num_row_groups, "head_rows": json.loads(json.dumps(head, default=str)),
        }  # fmt: skip
    except Exception as e:  # noqa: BLE001 - the probe is best effort; the writer still gets the hex sample
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def common_keys(items: list) -> list[str]:
    """Keys present in more than half of the (first 200) object items: a coarse fingerprint of an array's records
    that a few optional keys (Slack's `subtype`, `files`) do not change."""
    objs = [v for v in items[:200] if isinstance(v, dict)]
    counts = Counter(k for v in objs for k in v)
    return sorted(k for k, n in counts.items() if 2 * n > len(objs))[:30]


def _json_summary(path: Path, size: int, max_parse_bytes: int) -> tuple[dict, dict]:
    if size > max_parse_bytes:
        return {"type": "unknown"}, {"note": f"not parsed: larger than {max_parse_bytes} bytes"}
    loaded = load_json(path.read_bytes())
    if loaded is None:
        return {"type": "invalid"}, {"note": "does not parse as JSON or JSON Lines"}
    form, value = loaded
    if form == "jsonl":
        keys = Counter(k for v in value[:200] if isinstance(v, dict) for k in v)
        summary = {"type": "jsonl", "records": len(value), "keys": [k for k, _ in keys.most_common(40)]}
        return {"type": "jsonl", "keys": common_keys(value)}, summary
    if isinstance(value, dict):
        keys = sorted(value)[:40]
        summary = {"type": "object", "keys": {k: _type_name(value[k]) for k in list(value)[:40]}}
        return {"type": "object", "keys": keys}, summary
    if isinstance(value, list):
        first = _type_name(value[0]) if value else "empty"
        keys = Counter(k for v in value[:200] if isinstance(v, dict) for k in v)
        summary = {"type": "array", "length": len(value), "items": first, "item_keys": dict(keys.most_common(40))}
        return {"type": "array", "items": first, "keys": common_keys(value)}, summary
    return {"type": _type_name(value)}, {"type": _type_name(value)}


def _hexdump(data: bytes) -> str:
    lines = []
    for off in range(0, len(data), 16):
        chunk = data[off : off + 16]
        asc = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"{off:08x}  {chunk.hex(' '):<47}  {asc}")
    return "\n".join(lines)


def signature_hash(signature: dict) -> str:
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]


def probe_file(path: Path, sample_bytes: int = 6000, max_parse_bytes: int = 20_000_000) -> Probe:
    path = Path(path)
    size = path.stat().st_size
    head = read_head(path)
    kind = sniff_kind(head)
    hint: dict = {}
    structure: dict = {}
    if kind in ("zip", "parquet", "binary"):
        magic = head[:MAGIC_BYTES].hex()
        sample, note = _hexdump(head[:HEX_SAMPLE_BYTES]), f"hex dump of the first {min(size, HEX_SAMPLE_BYTES)} bytes"
    else:
        magic = ""
        text = decode_text(head[:sample_bytes]) or ""
        sample, note = text, f"first {min(size, sample_bytes)} of {size} bytes as text"
    if kind == "zip":
        hint, structure, excerpts = _zip_summary(path, sample_bytes)
        if excerpts:
            sample, note = excerpts, "excerpts of text members"
    elif kind == "parquet":
        structure = _parquet_summary(path)
    elif kind == "xml":
        text = decode_text(head) or ""
        root, ns = xml_root(text)
        hint = {"root": root, "xmlns": ns}
        tags = Counter(_XML_TAG.findall(text))
        structure = {"root": root, "xmlns": ns, "tags_in_first_64k": dict(tags.most_common(30))}
    elif kind == "json":
        hint, structure = _json_summary(path, size, max_parse_bytes)
    elif kind == "email":
        text = decode_text(head) or ""
        names = []
        for line in text.splitlines():
            if not line.strip():
                break
            if m := _HEADER_LINE.match(line):
                names.append(m.group(1))
        structure = {"headers": names[:60]}
    elif kind == "text":
        text = decode_text(head) or ""
        structure = {"lines_in_first_64k": text.count("\n")}
    else:
        structure = {"printable_strings": [s.decode("ascii") for s in _PRINTABLE.findall(head[:8192])[:30]]}
    signature = {
        "extension": path.suffix.lower(), "magic": magic, "mime": _MIME.guess_type(path.name)[0], "kind": kind,
        "structure": hint,
    }  # fmt: skip
    return Probe(path, size, kind, signature, signature_hash(signature), sample, note, structure)
