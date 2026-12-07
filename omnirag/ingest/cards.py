"""Source cards: a one-line description always in the agent prompt, a full Markdown body loaded on demand.

Everything numeric in a card (row counts, distinct values, ranges, date coverage) is computed from the data;
the model only writes the short description, the caveats and example queries, and every example query is run.

Profile shape (stored as JSON in `cards.profile`)::

    {"source_id", "kind": "table" | "document" | "image", "format", "title",
     "tables": {name: {"rows", "origin", "columns": [{"name", "type", "unit", "desc", "nulls",
                                                      "distinct"?, "min"?, "max"?, "is_date"?, "flag"?}],
                       "date_coverage"?: {"column", "min", "max"}, "samples": [row dict, ...],
                       "notes"?: "title rows above the header"}},
     "document"?: {"title", "sections": [...], "pages", "chunks"},
     "images"?: [{"caption"}],
     "date_coverage"?: {"min", "max", "columns": ["table.column", ...]},
     "doc_rules"?: [{"text", "evidence_id", "relpath", "names"}],
     "versions"?: {"version", "previous": {"source_id", "version", "superseded_at"}, "changes": diff summary,
                   "earlier": [{"source_id", "version", "label"}]}}

`date_coverage` (table level: the date column with the most non-null values; source level: the span over all
tables) is the time scope consumed by the out-of-range rule.

Table semantics documented outside the table reach the card deterministically (no model text):
- `notes`: a sheet's title or caption rows above the header (e.g. a unit line), kept by the parser
  (`ParsedTable.caption`, stored in the source meta `table_notes` by origin) and rendered on the table.
- `doc_rules` (`cards.max_doc_rules`): sentences of the corpus's text chunks that name one of the source's tables or
  columns, copied into the caveats with their chunk id. Only names written as identifiers count: the stored table
  name, an identifier-like origin name (a database's own table name) and columns whose header was already the name.
  snake_case names match anywhere (word-bounded, not as a file reference such as `dir/name.csv`); plain-word names
  only in code context (`` `name` ``, `name = value`, `name IS NULL`, `table.name` with one of the source's own
  table names, case-sensitive). Schema listings (at least `cards.doc_rule_listing_min_words` words, at least
  `cards.doc_rule_listing_share` of them snake_case or backticked identifiers) are skipped, and a sentence cut at a
  chunk edge is kept once; conditions (`name = value`) rank first, then sentences naming more names, then corpus order.
- A later version of a file (omnirag/versions.py) gets its card from the previous version's card plus the stored diff:
  the model sees the previous card, the structure of the new version (no sample rows, sections or copied rules) and
  the changes (cut at `versions.max_diff_chars`), never the unchanged text; the body gets a `Versions` section.
  Copied rules come from current versions only.
- `flag` columns (two values: 0/1, yes/no, true/false, y/n, t/f; `cards.flag_caveats`): one caveat per table to
  check the documentation for row-exclusion rules, only when the corpus has document text and no copied rule already
  names the column.
"""

from __future__ import annotations

import datetime
import json
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from omnirag.ingest import degraded
from omnirag.llm import LLMClient, thinking_kwargs
from omnirag.llm.client import clean_text, parse_arguments
from omnirag.llm.types import BudgetExceeded
from omnirag.memory import card_lines as memory_card_lines
from omnirag.store import Card, Store
from omnirag.store.store import MEMORY_FORMAT
from omnirag.store.store import quote_ident as _q
from omnirag.store.unions import catalog_lines as union_catalog_lines
from omnirag.tools.sql import run_sql
from omnirag.trace import Tracer
from omnirag.versions import earlier_versions, prompt_text, summary_line, version_label

MAX_DISTINCT = 30
MAX_VALUE_CHARS = 40
N_SAMPLES = 3
SHORT_WORDS = 30
SHORT_CHARS = 240
PROMPT_COLUMNS = 40
DATE_SCAN = 5000  # distinct values checked in Python per candidate date column
MAX_CAVEATS = 8
MAX_EXAMPLES = 5
MAX_OUTLINE = 20
_ISO_GLOB = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*"  # cheap SQL pre-filter; the regex below is strict
_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ][0-9:.]+Z?)?$")
DOC_EXCERPT_CHARS = 1200  # default of `cards.doc_excerpt_chars`
NOTE_CHARS = 200  # a table's title/caption note on the card
VERSIONS_HINT = "use compare_versions or include_versions=true"  # after a file's earlier versions
TABLE_NOTES_KEY = "table_notes"  # source meta: {table origin: caption rows above the header}
_FLAG_PAIRS = ({"0", "1"}, {"yes", "no"}, {"true", "false"}, {"y", "n"}, {"t", "f"})
_SNAKE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")  # snake_case: distinctive, matched anywhere
_PLAIN = re.compile(r"^[a-z][a-z0-9]{2,}$")  # a plain word: matched only in code context
_AUTO_NAME = re.compile(r"^col_\d+$")  # parser-made names for headerless columns
_WORD = re.compile(r"`?[A-Za-z0-9_]+`?")
_FILE_EXT = r"(?:csv|tsv|xlsx?|json|jsonl|md|txt|pdf|docx?|pptx?|db|sqlite3?|parquet|html?|xml|ya?ml|png|jpe?g)"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`(\[\"'])")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LIKE_BATCH = 200  # names per LIKE pre-filter query (SQLite's expression depth and parameter limits)
_CMP = r"\s*(?:==|!=|<>|<=|>=|=|<|>)\s*[\w'\"-]"
_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "source_card",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "short": {"type": "string"},
                "caveats": {"type": "array", "items": {"type": "string"}},
                "example_queries": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"question": {"type": "string"}, "sql": {"type": "string"}},
                        "required": ["question", "sql"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["short", "caveats", "example_queries"],
            "additionalProperties": False,
        },
    },
}
_SYSTEM = (
    "You write a reference card for one data source, for an agent that answers questions over a corpus. "
    "Use only the profile you are given. Return JSON with: "
    f"short (at most {SHORT_WORDS} words: what the source is and which questions it answers), "
    "caveats (data pitfalls the agent must know: units, NULL meaning, time semantics, ambiguous columns, "
    f"what the source does NOT contain), example_queries (up to {MAX_EXAMPLES} "
    "{question, sql}; SQLite SELECT over the listed tables only)."
)


def _trunc(v, n: int = MAX_VALUE_CHARS):
    if isinstance(v, str) and len(v) > n:
        return v[: n - 1] + "…"
    return v


def _real_day(text: str) -> bool:
    try:  # SQLite's date() normalises impossible days such as 02-30; this does not
        datetime.date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _is_date_column(conn: sqlite3.Connection, t: str, q: str, nonnull: int) -> bool:
    """True when every non-null value is a valid ISO date (optionally with a time part)."""
    ok = conn.execute(f"SELECT COUNT(*) FROM {t} WHERE {q} GLOB '{_ISO_GLOB}' AND date({q}) IS NOT NULL").fetchone()[0]
    if ok != nonnull:
        return False
    # the GLOB is only a prefix test: check the whole string for a bounded number of distinct values
    values = [r[0] for r in conn.execute(f"SELECT DISTINCT {q} FROM {t} WHERE {q} IS NOT NULL LIMIT {DATE_SCAN}")]
    return all(isinstance(v, str) and _ISO_RE.match(v) and _real_day(v[:10]) for v in values)


def _profile_table(conn: sqlite3.Connection, info) -> dict:
    t = _q(info.table_name)
    cols, date_cols = [], []
    for c in info.columns:
        q = _q(c.name)
        nonnull, nulls, ndistinct = conn.execute(
            f"SELECT COUNT({q}), COUNT(*) - COUNT({q}), COUNT(DISTINCT {q}) FROM {t}"
        ).fetchone()
        entry = {"name": c.name, "type": c.type, "unit": c.unit, "desc": c.desc, "nulls": nulls}
        if c.type == "TEXT" and 0 < ndistinct <= MAX_DISTINCT:
            vals = [r[0] for r in conn.execute(f"SELECT DISTINCT {q} FROM {t} WHERE {q} IS NOT NULL ORDER BY {q}")]
            entry["distinct"] = [_trunc(v) for v in vals]
        if nonnull:
            if c.type in ("INTEGER", "REAL"):
                entry["min"], entry["max"] = conn.execute(f"SELECT MIN({q}), MAX({q}) FROM {t}").fetchone()
                if c.type == "INTEGER" and ndistinct == 2 and (entry["min"], entry["max"]) == (0, 1):
                    entry["flag"] = True
            elif c.type == "TEXT" and _is_date_column(conn, t, q, nonnull):
                entry["is_date"] = True
                entry["min"], entry["max"] = conn.execute(f"SELECT MIN({q}), MAX({q}) FROM {t}").fetchone()
                date_cols.append((nonnull, entry))
        if c.type == "TEXT" and ndistinct == 2 and {str(v).strip().lower() for v in entry.get("distinct", [])} in (
            _FLAG_PAIRS
        ):
            entry["flag"] = True
        cols.append(entry)
    samples = [
        {k: _trunc(v) for k, v in dict(r).items() if k != "_rid"}
        for r in conn.execute(f"SELECT * FROM {t} ORDER BY _rid LIMIT {N_SAMPLES}")
    ]
    out = {"rows": info.n_rows, "origin": info.origin, "columns": cols, "samples": samples}
    if date_cols:
        best = max(date_cols, key=lambda p: p[0])[1]  # most non-null values; first wins ties
        out["date_coverage"] = {"column": best["name"], "min": best["min"], "max": best["max"]}
        q = _q(best["name"])
        out["_date_stats"] = (max(date_cols, key=lambda p: p[0])[0],
                              conn.execute(f"SELECT COUNT(DISTINCT {q}) FROM {t}").fetchone()[0])  # fmt: skip
    return out


def _record_dates(table: dict, prose: bool, min_rows: int) -> bool:
    """Freeze-9 F1: the table's date column is the record date dimension of a record-like table. A table of a source
    without text (csv, xlsx, a database) keeps the freeze-8 reading. A table extracted from a prose document (a
    report, a note, an e-mail) gives coverage only with at least `min_rows` rows, a date in at least 80 % of them and
    more than one distinct date: one date per record. A 10-K's signature block (one date) or a short list of lawsuits
    with their filing dates is incidental to the document, not the period it covers."""
    if not prose:
        return True
    nonnull, distinct = table.get("_date_stats", (0, 0))
    rows = table.get("rows") or 0
    return rows >= min_rows and nonnull >= 0.8 * rows and distinct >= 2


def profile_source(store: Store, source_id: str, excerpt_chars: int = DOC_EXCERPT_CHARS, *,
                   record_dates: bool = False, record_date_min_rows: int = 20) -> dict:  # fmt: skip
    """Deterministic profile of one source, computed from the data only (see the module docstring).
    `excerpt_chars` (`cards.doc_excerpt_chars`): length of the document `excerpt`; 0 = none. `record_dates`
    (`ingest.record_dates`, freeze-9 F1): a table whose dates are incidental (`_record_dates`) keeps its
    `date_coverage` marked `incidental` and does not count towards the source's coverage; coverage taken from a prose
    document's table is marked `uncertain` (the out-of-range rule then never abstains on it alone)."""
    src = store.get_source(source_id)
    chunks = list(store.iter_chunks(source_id))
    profile: dict = {"source_id": source_id, "format": src.format, "title": src.title, "tables": {}}
    infos = store.list_tables(source_id)
    notes = src.meta.get(TABLE_NOTES_KEY) if isinstance(src.meta.get(TABLE_NOTES_KEY), dict) else {}
    if infos:
        conn = sqlite3.connect(Path(store.records_path).resolve().as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            for info in infos:
                profile["tables"][info.table_name] = _profile_table(conn, info)
                note = notes.get(info.origin)
                if isinstance(note, str) and note.strip():
                    profile["tables"][info.table_name]["notes"] = _trunc(" ".join(note.split()), NOTE_CHARS)
        finally:
            conn.close()
    doc_chunks = [c for c in chunks if c.kind in ("text", "table_text")]
    captions = [c.text for c in chunks if c.kind == "image_caption"]
    if any(c.kind == "text" for c in chunks):
        sections: list[str] = []
        for c in doc_chunks:
            if c.section and c.section not in sections:
                sections.append(c.section)
        pages = {c.page for c in doc_chunks if c.page is not None}
        profile["document"] = {
            "title": src.title,
            "sections": [_trunc(s, 80) for s in sections[:MAX_OUTLINE]],
            "pages": len(pages) or None,
            "chunks": len(doc_chunks),
            "text_chunks": sum(c.kind == "text" for c in doc_chunks),  # without table renderings
            "chars": sum(len(c.text) for c in doc_chunks if c.kind == "text"),
        }
        if excerpt_chars > 0:  # beginning of the text in reading order, whitespace-collapsed, bounded
            words: list[str] = []
            size = 0
            for c in doc_chunks:
                if c.kind != "text":
                    continue
                for w in c.text.split():
                    words.append(w)
                    size += len(w) + 1
                    if size > excerpt_chars:
                        break
                if size > excerpt_chars:
                    break
            profile["document"]["excerpt"] = " ".join(words)[:excerpt_chars]
        reasons = {k: v for k, v in degraded.degraded(src.meta).items() if k != degraded.CARD}
        if reasons:
            profile["degraded"] = "; ".join(f"{k}: {v}" for k, v in sorted(reasons.items()))
    if captions:
        profile["images"] = [{"caption": _trunc(c, 200)} for c in captions]
    profile["kind"] = "table" if infos else "document" if "document" in profile else "image"
    prose = bool(profile.get("document", {}).get("text_chunks"))
    for t in profile["tables"].values():
        stats = t.pop("_date_stats", None)
        if record_dates and "date_coverage" in t:
            t["_date_stats"] = stats
            if not _record_dates(t, prose, record_date_min_rows):
                t["date_coverage"]["incidental"] = True
            elif prose:
                t["date_coverage"]["uncertain"] = True
            del t["_date_stats"]
    cov = [(n, t["date_coverage"]) for n, t in profile["tables"].items()
           if "date_coverage" in t and not t["date_coverage"].get("incidental")]  # fmt: skip
    if cov:
        profile["date_coverage"] = {
            "min": min(c["min"] for _, c in cov),
            "max": max(c["max"] for _, c in cov),
            "columns": [f"{n}.{c['column']}" for n, c in cov],
        }
        if any(c.get("uncertain") for _, c in cov):
            profile["date_coverage"]["uncertain"] = True
    return profile


# --- table semantics documented outside the table ---
def _header_is_name(col: dict) -> bool:
    """The column's name is what the source wrote (a database column, or a header already in identifier form)."""
    desc = col.get("desc") or ""
    if not desc.startswith("header: "):
        return True
    return desc[len("header: ") :].split(";")[0].strip().lower() == col["name"]


def identifier_names(profile: dict) -> dict[str, str]:
    """{name: "snake" | "plain"} of the names a document could use for the source's tables and columns."""
    out: dict[str, str] = {}

    def add(name: str) -> None:
        name = name.strip()
        if _AUTO_NAME.match(name):
            return
        if _SNAKE.match(name):
            out.setdefault(name, "snake")
        elif _PLAIN.match(name):
            out.setdefault(name, "plain")

    for tname, t in profile.get("tables", {}).items():
        add(tname)
        origin = str(t.get("origin") or "")
        if ":" in origin:
            add(origin.rsplit(":", 1)[1])
        for c in t.get("columns", []):
            if _header_is_name(c):
                add(c["name"])
    return out


def table_prefixes(profile: dict) -> list[str]:
    """The source's own table names (stored, and an identifier-like origin name) that may qualify a column."""
    out: list[str] = []
    for tname, t in profile.get("tables", {}).items():
        origin = str(t.get("origin") or "")
        for name in (tname, origin.rsplit(":", 1)[1] if ":" in origin else ""):
            if _IDENT.match(name) and name not in out:
                out.append(name)
    return out


def _name_patterns(
    names: dict[str, str], prefixes: list[str] | None = None
) -> tuple[re.Pattern | None, re.Pattern | None, re.Pattern | None]:
    """(anywhere, code context, condition) patterns over the names; None when there is nothing to match. A plain
    name qualified as `table.name` counts only after one of `prefixes` (case-sensitive): "billion.Total" or
    "www.status.com" is not a column reference."""
    snake = sorted((n for n, k in names.items() if k == "snake"), key=len, reverse=True)
    plain = sorted((n for n, k in names.items() if k == "plain"), key=len, reverse=True)
    alt_all = "|".join(map(re.escape, snake + plain))
    if not alt_all:
        return None, None, None
    # word-bounded; a file reference (`dir/name.csv`) names a file, not a table or column
    b, e = r"(?<![A-Za-z0-9_/])", rf"(?![A-Za-z0-9_])(?!\.{_FILE_EXT}\b)"
    anywhere = re.compile(f"{b}(?P<n>{'|'.join(map(re.escape, snake))}){e}", re.IGNORECASE) if snake else None
    code = None
    if plain:
        alt = "|".join(map(re.escape, plain))
        qualified = ""
        if prefixes:
            tables = "|".join(map(re.escape, sorted(prefixes, key=len, reverse=True)))
            qualified = rf"|{b}(?-i:{tables})\.(?P<d>{alt}){e}"
        code = re.compile(
            rf"`(?P<a>{alt})`|{b}(?P<b>{alt})(?={_CMP})|{b}(?P<c>{alt})(?=\s+is\s+(?:not\s+)?null\b)" + qualified,
            re.IGNORECASE,
        )
    condition = re.compile(f"{b}(?:{alt_all}){e}`?(?={_CMP})", re.IGNORECASE)
    return anywhere, code, condition


def _sentences_of(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*+•>#").strip()
        out += [s.strip() for s in _SENTENCE_END.split(line) if s.strip()]
    return out


def documented_rules(
    store: Store, profile: dict, max_rules: int, max_chars: int, listing_share: float, listing_min_words: int = 6
) -> list[dict]:
    """Sentences of the corpus's text chunks that name the source's tables or columns (module docstring), at most
    `max_rules`, each `{"text", "evidence_id", "relpath", "names"}`."""
    if max_rules <= 0 or not profile.get("tables"):
        return []
    names = identifier_names(profile)
    anywhere, code, condition = _name_patterns(names, table_prefixes(profile))
    if condition is None:
        return []
    lowered = {n.lower(): n for n in names}
    patterns = ["%" + n.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%" for n in names]
    hits: dict[str, tuple] = {}  # chunk_id -> (source_id, ord, text); LIKE pre-filter (case-insensitive), in batches
    conn = sqlite3.connect(Path(store.omni_path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for i in range(0, len(patterns), _LIKE_BATCH):
            batch = patterns[i : i + _LIKE_BATCH]
            likes = " OR ".join("text LIKE ? ESCAPE '\\'" for _ in batch)
            q = (f"SELECT chunk_id, source_id, ord, text FROM chunks WHERE kind = 'text' AND ({likes}) "
                 "AND source_id NOT IN (SELECT source_id FROM sources WHERE current = 0)")  # current versions only
            for cid, sid, ord_, text in conn.execute(q, batch):
                hits[cid] = (sid, ord_, text)
    finally:
        conn.close()
    rows = [(cid, sid, text) for cid, (sid, _, text) in sorted(hits.items(), key=lambda kv: (kv[1][0], kv[1][1]))]
    relpaths = {s.source_id: s.relpath for s in store.list_sources()}
    found: list[tuple[tuple, dict]] = []
    for order, (cid, sid, text) in enumerate(rows):
        for sent in _sentences_of(text or ""):
            hit: list[str] = []
            for pat in (anywhere, code):
                for m in pat.finditer(sent) if pat else ():
                    n = lowered[next(g for g in m.groupdict().values() if g).lower()]
                    if n not in hit:
                        hit.append(n)
            if not hit:
                continue
            if _is_listing(sent, listing_share, listing_min_words):
                continue  # a schema listing, not a rule
            rank = (0 if condition.search(sent) else 1, -len(hit), order)
            found.append((rank, {"text": " ".join(sent.split()), "evidence_id": cid,
                                 "relpath": relpaths.get(sid, sid), "names": hit}))  # fmt: skip
    # one copy of a sentence: chunks overlap, so a sentence cut at a chunk edge is part of a longer copy
    kept: list[tuple[tuple, dict]] = []
    for rank, r in sorted(found, key=lambda p: -len(p[1]["text"])):
        key = r["text"].lower()
        if not any(key in k["text"].lower() for _, k in kept):
            kept.append((rank, r))
    kept.sort(key=lambda p: p[0])
    return [{**r, "text": _trunc(r["text"], max_chars)} for _, r in kept[:max_rules]]


def _is_listing(sentence: str, share: float, min_words: int) -> bool:
    """A schema listing, not a rule: at least `min_words` words, of which at least `share` are identifiers
    (snake_case or `backticked`). A short rule ("Sum amount_cents, never amount_usd.") is never a listing."""
    words = _WORD.findall(sentence)
    if len(words) < min_words:
        return False
    ids = sum(1 for w in words if w.startswith("`") or _SNAKE.match(w.strip("`").lower()))
    return ids / len(words) >= share


def rule_caveats(profile: dict) -> list[str]:
    """The documented rules as caveat lines (with their chunk ids: read that chunk to cite the rule)."""
    return [
        f"Documented in {r['relpath']} ({r['evidence_id']}), on {', '.join(f'`{n}`' for n in r['names'])}: "
        f"\"{r['text']}\""
        for r in profile.get("doc_rules", [])
    ]


def flag_caveats(profile: dict) -> list[str]:
    """One caveat per table with two-valued flag columns that no copied documented rule already names."""
    named = {n.lower() for r in profile.get("doc_rules", []) for n in r.get("names", [])}
    out = []
    for tname, t in profile.get("tables", {}).items():
        flags = [c["name"] for c in t.get("columns", []) if c.get("flag") and c["name"].lower() not in named]
        if flags:
            cols = ", ".join(f"`{tname}.{f}`" for f in flags)
            many = len(flags) > 1
            out.append(f"{cols}: binary flag{'s' if many else ''} - check the documentation for row-exclusion rules; "
                       f"filter on {'them' if many else 'it'} only if a document states such a rule.")  # fmt: skip
    return out


def has_text_chunks(store: Store) -> bool:
    """The corpus has document text, where a row-exclusion rule could be written down."""
    conn = sqlite3.connect(Path(store.omni_path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return conn.execute("SELECT 1 FROM chunks WHERE kind = 'text' LIMIT 1").fetchone() is not None
    finally:
        conn.close()


def _span(cov: dict | None) -> str:
    return f"{cov['min']} .. {cov['max']}" if cov else ""


def _render_body(profile: dict, short: str, caveats: list[str], examples: list[dict]) -> str:
    lines = [f"# {profile['source_id']} ({profile['kind']}, {profile['format']})", "", short, ""]
    for name, t in profile["tables"].items():
        lines += [f"## Table `{name}` ({t['rows']} rows, from {t['origin']})", ""]
        if t.get("notes"):
            lines += [f"Notes (title rows above the header): {t['notes']}", ""]
        for c in t["columns"]:
            bits = [f"- `{c['name']}` {c['type']}"]
            if c.get("unit"):
                bits.append(f"[{c['unit']}]")
            if c.get("desc"):
                bits.append(f"- {c['desc']}")
            extra = []
            if c["nulls"]:
                extra.append(f"{c['nulls']} NULL")
            if "distinct" in c:
                extra.append("values: " + ", ".join(map(str, c["distinct"])))
            elif "min" in c:
                extra.append(f"range {c['min']} .. {c['max']}")
            if c.get("is_date"):
                extra.append("ISO date")
            lines.append(" ".join(bits) + (f" ({'; '.join(extra)})" if extra else ""))
        if "date_coverage" in t and t["date_coverage"].get("incidental"):
            lines.append(f"Dates in `{t['date_coverage']['column']}`: {_span(t['date_coverage'])} (incidental dates "
                         "of a document table, not the period the source covers)")  # fmt: skip
        elif "date_coverage" in t:
            lines.append(f"Date coverage: `{t['date_coverage']['column']}` {_span(t['date_coverage'])}")
        lines += ["Sample rows:", *(f"- {json.dumps(r, ensure_ascii=False)}" for r in t["samples"]), ""]
    doc = profile.get("document")
    if doc:
        lines += ["## Document", f"{doc['chunks']} chunks" + (f", {doc['pages']} pages" if doc["pages"] else "")]
        lines += [f"- {s}" for s in doc["sections"]]
        if doc.get("chars"):
            lines.append(f"Stored text: {doc['text_chunks']} text chunks, about {doc['chars']} characters; "
                         "search or read_source it.")  # fmt: skip
        if profile.get("degraded") and not profile["tables"]:
            lines.append(f"Stored as plain text, not tables (degraded: {profile['degraded']}).")
        lines.append("")
    if profile.get("images"):
        lines += ["## Images", *(f"- {i['caption']}" for i in profile["images"]), ""]
    if caveats:
        lines += ["## Caveats", *(f"- {c}" for c in caveats), ""]
    ver = profile.get("versions")
    if ver:
        prev = ver["previous"]
        olds = ", ".join(f"{o['label']} {o['source_id']}" for o in ver.get("earlier") or [])
        listed = f"This is version {ver['version']} of the file. Earlier versions: {olds}; {VERSIONS_HINT}."
        changes = (f"Changes from v{prev['version']} (source {prev['source_id']}): {summary_line(ver['changes'])}; "
                   "compare_versions shows them with the evidence ids of both versions.")  # fmt: skip
        lines += ["## Versions", listed, changes, ""]
    if examples:
        lines += ["## Example queries (validated)"]
        for e in examples:
            lines += [f"- {e['question']}", f"  ```sql\n  {e['sql']}\n  ```"]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _fallback_short(profile: dict) -> str:
    sid, kind = profile["source_id"], profile["kind"]
    if kind == "table":
        tabs = ", ".join(f"{n} ({t['rows']} rows)" for n, t in profile["tables"].items())
        return f"Tables from {sid}: {tabs}."
    if kind == "document":
        return f"Document {sid}" + (f": {profile['title']}" if profile.get("title") else "") + "."
    return f"Image {sid}: {profile['images'][0]['caption']}" if profile.get("images") else f"Image {sid}."


def _fallback_caveats(profile: dict) -> list[str]:
    out = []
    for n, t in profile["tables"].items():
        for c in t["columns"]:
            if c["nulls"]:
                out.append(f"`{n}.{c['name']}` has {c['nulls']} NULL of {t['rows']} rows.")
    return out[:MAX_CAVEATS]


def _prompt_profile(profile: dict) -> str:
    """The profile as sent to the model: bounded in columns, samples and value lengths."""
    slim = {k: v for k, v in profile.items() if k != "tables"}
    slim["tables"] = {}
    for n, t in profile["tables"].items():
        cols = t["columns"][:PROMPT_COLUMNS]
        keep = {c["name"] for c in cols}
        entry = {
            "rows": t["rows"],
            "columns": cols,
            "samples": [{k: _trunc(v) for k, v in r.items() if k in keep} for r in t["samples"][:N_SAMPLES]],
        }
        if "date_coverage" in t and not t["date_coverage"].get("incidental"):
            entry["date_coverage"] = t["date_coverage"]
        if t.get("notes"):
            entry["notes"] = t["notes"]
        if len(t["columns"]) > PROMPT_COLUMNS:
            entry["note"] = f"{len(t['columns']) - PROMPT_COLUMNS} more columns omitted"
        slim["tables"][n] = entry
    return json.dumps(slim, ensure_ascii=False, default=str)


_EXCERPT_SYSTEM = (
    " The document profile has an excerpt: the beginning of the source's stored text. A source with text chunks is "
    "never empty; describe what its text contains."
)
_DEGRADED_SYSTEM = (
    " The profile has degraded: the file could not be turned into tables and is stored as plain text, searchable "
    "with `search` and readable with `read_source`; do not write example_queries for it."
)
# whole-source claims: the line starts "Empty <document|source|file|...>", or says the source contains/has no
# data|content|text|information, that no data is available, or that it cannot answer any question
_EMPTY_CLAIM = re.compile(
    r"^\W*(?:an?\s+)?empty\s+(?:\S+\s+)?(?:document|source|file|dataset|text|table)\b"
    r"|\b(?:contains?|has|have|with)\s+no\s+(?:data|content|text|information)\b"
    r"|\bno\s+(?:data|content|text|information)\s+(?:is\s+|are\s+)?available\b"
    r"|\bcan(?:not|'t)\s+answer\s+any\s+questions?\b",
    re.IGNORECASE,
)


def claims_empty(short: str) -> bool:
    """Simple detector of whole-source claims (see _EMPTY_CLAIM). Used only for sources without tables that have
    text chunks; a false positive only swaps the model's line for the deterministic short line. Known false
    positives: lines that deny only a kind of content, e.g. "A memo with no data tables" or "... has no text
    attachments", match `with|has no data|text` and are replaced too (accepted: the replacement is still accurate)."""
    return _EMPTY_CLAIM.search(short) is not None


_UPDATE_SYSTEM = (
    " This source is a new version of a file whose previous card is given: update that card for the listed changes "
    "(keep what still holds, change what the changes affect). The user message has previous_card, the structure of "
    "the new version (profile) and changes."
)


def _structure(profile: dict) -> dict:
    """The profile without content text (sample rows, section names, image captions, copied rules): what a new
    version's card prompt shows besides the previous card and the changes."""
    slim: dict = {k: profile[k] for k in ("source_id", "kind", "format", "title", "date_coverage") if k in profile}
    slim["tables"] = {}
    for n, t in profile["tables"].items():
        entry = {"rows": t["rows"], "columns": t["columns"][:PROMPT_COLUMNS]}
        if "date_coverage" in t and not t["date_coverage"].get("incidental"):
            entry["date_coverage"] = t["date_coverage"]
        slim["tables"][n] = entry
    if profile.get("document"):
        slim["document"] = {k: profile["document"][k] for k in ("pages", "chunks")}
    if profile.get("images"):
        slim["images"] = len(profile["images"])
    return slim


def update_prompt(profile: dict, previous: Card, diff: dict, max_chars: int) -> str:
    """User message of a new version's card call: previous card, new structure, changes (no unchanged text)."""
    card = previous.profile.get("card") if isinstance(previous.profile.get("card"), dict) else {}
    prev = {"short": previous.short, "caveats": card.get("caveats", []),
            "example_queries": card.get("example_queries", [])}  # fmt: skip
    body = {"previous_card": prev, "profile": _structure(profile), "changes": prompt_text(diff, max_chars)}
    return json.dumps(body, ensure_ascii=False, default=str)


def _llm_card(llm: LLMClient, profile: dict, update: str | None = None) -> dict:
    s = llm.config.cards
    if update is None:
        system = _SYSTEM + (_EXCERPT_SYSTEM if (profile.get("document") or {}).get("excerpt") else "")
        system += _DEGRADED_SYSTEM if profile.get("degraded") and not profile["tables"] else ""
        user = _prompt_profile(profile)
    else:
        system, user = _SYSTEM + _UPDATE_SYSTEM, update
    res = llm.chat(
        s.role,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format=_RESPONSE_FORMAT,
        temperature=0,
        max_tokens=s.max_tokens,
        extra_body=thinking_kwargs(s.thinking),
        component="cards",
    )
    if res.finish_reason == "length":
        raise ValueError(f"card reply cut at cards.max_tokens={s.max_tokens}")
    data, problem = parse_arguments(clean_text(res.content))  # the shared reader: <think> prefix, fences, commas
    if data is None:
        raise ValueError(f"card reply is not usable JSON: {problem}")
    if not isinstance(data.get("short"), str) or not data["short"].strip():
        raise ValueError("card JSON needs a non-empty 'short'")
    return data


def _limit_short(text: str) -> str:
    """At most SHORT_WORDS words and SHORT_CHARS characters."""
    words = text.split()
    out = " ".join(words[:SHORT_WORDS])
    cut = len(words) > SHORT_WORDS or len(out) > SHORT_CHARS
    if len(out) > SHORT_CHARS:
        out = out[: SHORT_CHARS - 1].rstrip()
    return out + ("…" if cut else "")


def write_card(store: Store, source_id: str, llm: LLMClient, tracer: Tracer) -> Card:
    """Profile the source, ask the `cards.role` role for description/caveats/examples, validate, and store the card.

    The documented rules and flag caveats (module docstring) come first in the caveats, before the model's.

    The card is deterministic (no model text) when the model call fails or returns unusable JSON; the source is then
    marked degraded (`card`) so the next ingest writes its card again. `BudgetExceeded` propagates.

    A later version of a file with a stored diff and a card of the previous version is written from that card and
    the changes (`update_prompt`), not from the whole profile.
    """
    s = llm.config.cards
    with tracer.span("cards", "step", name="write_card", input={"source_id": source_id}) as span:
        ing = llm.config.ingest
        profile = profile_source(store, source_id, s.doc_excerpt_chars, record_dates=ing.record_dates,
                                 record_date_min_rows=ing.record_date_min_rows)  # fmt: skip
        update = None
        prev = store.previous_version(source_id)
        diff = store.get_version_diff(prev.source_id, source_id) if prev is not None else None
        prev_card = store.get_card(prev.source_id) if prev is not None else None
        if prev is not None and diff is not None:
            src = store.get_source(source_id)
            earlier = [{"source_id": o.source_id, "version": o.version, "label": version_label(o)}
                       for o in store.versions_of(src.relpath) if o.version < src.version and not o.current]
            profile["versions"] = {"version": src.version, "changes": diff["summary"], "earlier": earlier,
                                   "previous": {"source_id": prev.source_id, "version": prev.version,
                                                "superseded_at": prev.superseded_at}}  # fmt: skip
            if prev_card is not None:
                update = update_prompt(profile, prev_card, diff, llm.config.versions.max_diff_chars)
                span.set_meta(update_of=prev.source_id)
        rules = documented_rules(store, profile, s.max_doc_rules, s.doc_rule_chars, s.doc_rule_listing_share,
                                 s.doc_rule_listing_min_words)  # fmt: skip
        if rules:
            profile["doc_rules"] = rules  # the model sees them too (caveats, example queries)
        flags = flag_caveats(profile) if s.flag_caveats and has_text_chunks(store) else []
        fixed = rule_caveats(profile) + flags
        warning = None
        short, caveats, examples, fallback = _fallback_short(profile), _fallback_caveats(profile), [], True
        try:
            data = _llm_card(llm, profile, update)
            short = _limit_short(data["short"].strip())
            if (profile.get("document") or {}).get("text_chunks") and not profile["tables"] and claims_empty(short):  # text chunks exist: the claim is wrong
                span.set_meta(empty_claim_replaced=short)
                short = _fallback_short(profile)
            raw_caveats = data.get("caveats") if isinstance(data.get("caveats"), list) else []
            caveats = [c.strip() for c in raw_caveats if isinstance(c, str) and c.strip()][:MAX_CAVEATS]
            raw_ex = data.get("example_queries") if isinstance(data.get("example_queries"), list) else []
            dropped = 0
            for e in raw_ex:
                if len(examples) >= MAX_EXAMPLES:
                    break
                if not (isinstance(e, dict) and isinstance(e.get("question"), str) and isinstance(e.get("sql"), str)):
                    dropped += 1
                    continue
                res = run_sql(store, e["sql"], register=False)
                if res.error or not res.data.get("row_count"):
                    dropped += 1
                    continue
                examples.append({"question": e["question"].strip(), "sql": e["sql"].strip()})
            fallback = False
            span.set_meta(examples_kept=len(examples), examples_dropped=dropped)
        except BudgetExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - model, parse and configuration errors degrade to the fallback card
            warning = tracer.redact(f"{type(exc).__name__}: {exc}")[:200]
            span.set_meta(fallback=warning)
        caveats = fixed + [c for c in caveats if c not in fixed]
        span.set_meta(doc_rules=len(rules))
        profile["card"] = {"fallback": fallback, "caveats": caveats, "example_queries": examples}
        if warning:
            profile["card"]["warning"] = f"card written without the model: {warning}"
        store.set_card(source_id, short, _render_body(profile, short, caveats, examples), profile)
        reason = (profile["card"].get("warning") or "fallback card") if fallback else None
        degraded.mark(store, source_id, degraded.CARD, reason)  # set on a fallback card, cleared on a model-written one
        span.set_output({"short": short, "fallback": fallback})
    return store.get_card(source_id)  # type: ignore[return-value]


def build_cards(
    store: Store,
    llm: LLMClient,
    tracer: Tracer,
    only: list[str] | set[str] | None = None,
    concurrency: int | None = None,
) -> list[Card]:
    """Write a card for every source (or only the given ids), replacing existing ones.

    Cards are written by at most `concurrency` threads (default `limits.card_concurrency`, 4); each card's span
    keeps the caller's span as parent and the result is in source order. Errors follow `write_card`: a failed model
    call gives a fallback card; `BudgetExceeded` (and any other exception) stops cards not yet started, the cards of
    the other sources are still written and stored, then the first error in source order is raised.
    """
    wanted = set(only) if only is not None else None
    ids = [s.source_id for s in store.list_sources()
           if (wanted is None or s.source_id in wanted) and s.format != MEMORY_FORMAT]  # memory: a fixed card
    default = llm.config.limits["card_concurrency"]
    workers = max(1, min(int(concurrency if concurrency is not None else default), len(ids)))
    if workers == 1:
        return [write_card(store, sid, llm, tracer) for sid in ids]
    stop = threading.Event()

    def one(sid: str) -> Card | None:
        if stop.is_set():
            return None
        try:
            return write_card(store, sid, llm, tracer)
        except BaseException:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [tracer.submit(pool, one, sid) for sid in ids]
    cards: list[Card] = []
    for f in futures:
        card = f.result()  # the first failure in source order
        if card is not None:
            cards.append(card)
    return cards


def cards_for_prompt(store: Store, versions: bool = False, memory_overrides: bool = True, memory: bool = True) -> str:
    """One line per current source for the agent prompt: `- id [kind]: short (dates: min .. max)`. Earlier versions
    of files are never listed as sources; with `versions` (the main agent when compare_versions is offered) a file
    with earlier versions gets one more line (`  earlier versions: v1 (superseded <date>); ...`) and a removed file
    whose versions are kept one line of its own. Without earlier versions the list is the same either way. Confirmed
    memory is one line while it holds items; `memory_overrides=False` (verifier prompts) leaves out the line naming
    the passages memory overrides; `memory=False` (`components.memory` off) leaves memory out entirely, so the list is
    the one of an index without memory."""
    lines = []
    earlier = earlier_versions(store) if versions else {}
    for src in store.list_sources(archived=False):
        if src.format == MEMORY_FORMAT:  # confirmed memory: listed only while it holds items (omnirag/memory.py)
            if memory:
                lines += memory_card_lines(store, memory_overrides)  # overrides: answer-side prompts only
            continue
        card = store.get_card(src.source_id)
        if card is None:
            continue
        cov = card.profile.get("date_coverage")
        lines.append(
            f"- {src.source_id} [{card.profile.get('kind', src.format)}]: {card.short}"
            + (f" (dates: {_span(cov)}{', from a document table' if cov.get('uncertain') else ''})" if cov else "")
        )
        if src.relpath in earlier:
            olds = ", ".join(version_label(o) for o in earlier.pop(src.relpath))
            lines.append(f"  earlier versions: {olds}; {VERSIONS_HINT}")
    for rel, olds in earlier.items():  # files removed from the corpus (no current version)
        last = olds[-1]
        lines.append(f"- {last.source_id} [{rel}, removed]: earlier versions: "
                     f"{', '.join(version_label(o) for o in olds)}; {VERSIONS_HINT}")  # fmt: skip
    lines += union_catalog_lines(store)  # freeze-9 L1: union views and related tables ([] without them)
    return "\n".join(lines)
