"""Shared helpers for the ingest-motivation analysis (read-only over the repo; CPU only, no model calls).

Inputs: runs/<label>/<system>/<rep>/<qid>.json traces, analysis/<label>/raw.json (correctness),
eval/data/questions/*.jsonl (question text), copies of data/index/<corpus>@86a8439e/records.sqlite in ./db
(the copies are made by copy_dbs.sh so the live index is never opened).
"""

from __future__ import annotations

import csv
import html
import io
import json
import re
import sqlite3
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # repository root
HERE = Path(__file__).resolve().parent
DB = HERE / "db"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

WS = re.compile(r"\s+")


def norm(s: object) -> str:
    return WS.sub(" ", html.unescape(str(s))).strip()


def load_json(p: Path):
    with open(p) as f:
        return json.load(f)


def questions(set_name: str) -> dict[str, dict]:
    out = {}
    with open(REPO / "eval/data/questions" / f"{set_name}.jsonl") as f:
        for line in f:
            q = json.loads(line)
            out[q["id"]] = q
    return out


def records(label: str) -> dict[tuple[str, int], dict]:
    raw = load_json(REPO / "analysis" / label / "raw.json")
    return {(r["qid"], r["rep"]): r for r in raw["records"]}


def traces(label: str, system: str, rep: int = 1) -> dict[str, dict]:
    d = REPO / "runs" / label / system / str(rep)
    return {p.stem: load_json(p) for p in sorted(d.glob("*.json"))}


def context_chunks(tr: dict) -> list[dict]:
    """The text the answer model saw, as [{file, text}]: RAGFlow `evidence_texts` (naive mode = whole retrieval),
    BM25 `evidence` (P1..Pk after any context-overflow trimming)."""
    if "evidence_texts" in tr:
        return [{"file": v.get("file"), "text": v.get("text", "")} for v in tr["evidence_texts"].values()]
    if "evidence" in tr and isinstance(tr["evidence"], dict) and all(k.startswith("P") for k in tr["evidence"]):
        return [{"file": v.get("file"), "text": v.get("text", "")} for v in tr["evidence"].values()]
    return []


_TR = re.compile(r"<tr>(.*?)</tr>", re.S)
_CELL = re.compile(r"<t[dh]>(.*?)</t[dh]>", re.S)


def rows_in_text(text: str, ncols: int) -> list[list[str]]:
    """Complete data rows (exactly `ncols` cells) found in a chunk: HTML table rows (RAGFlow) or CSV lines (BM25).
    A row cut by a chunk boundary does not parse to `ncols` cells (or does not match a stored row) and is not
    counted, so this is the set of records the model could actually read in full."""
    out: list[list[str]] = []
    if "<tr>" in text:
        for tr in _TR.findall(text):
            cells = [norm(c) for c in _CELL.findall(tr)]
            if len(cells) == ncols:
                out.append(cells)
        return out
    for line in text.splitlines():
        try:
            fields = next(csv.reader(io.StringIO(line)))
        except (StopIteration, csv.Error):
            continue
        if len(fields) == ncols:
            out.append([norm(c) for c in fields])
    return out


def ro_db(corpus: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{DB / (corpus + '.records.sqlite')}?mode=ro", uri=True)


def where_clauses(sql: str, table: str) -> list[str | None]:
    """For every `FROM <table>` in `sql`: the text of its WHERE clause (None when there is none), cut at
    GROUP BY / ORDER BY / HAVING / LIMIT / UNION or an unmatched ')' at depth 0."""
    out: list[str | None] = []
    for m in re.finditer(rf'\bFROM\s+"?{re.escape(table)}"?(\s+(?:AS\s+)?(?!WHERE\b|GROUP\b|ORDER\b|LIMIT\b|HAVING\b)\w+)?',
                         sql, re.I):
        rest = sql[m.end():]
        w = re.match(r"\s*WHERE\b", rest, re.I)
        if not w:
            out.append(None)
            continue
        body = rest[w.end():]
        depth, i, n = 0, 0, len(body)
        while i < n:
            c = body[i]
            if c == "'":
                j = body.find("'", i + 1)
                i = n if j < 0 else j + 1
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                if depth == 0:
                    break
                depth -= 1
            elif depth == 0 and re.match(r"(GROUP\s+BY|ORDER\s+BY|HAVING|LIMIT|UNION)\b", body[i:], re.I):
                break
            i += 1
        out.append(body[:i].strip())
    return out
