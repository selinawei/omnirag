"""BIRD: 9 core + 1 dev questions on small dev databases, answered by executing BIRD's gold SQL.

Source: the BIRD dev set. Questions and gold SQL come from the cleaned 2025-11-06 revision on Hugging Face
(`birdsql/bird_sql_dev_20251106`, CC BY-SA 4.0); the SQLite databases from the official `dev.zip` (2024-06-27
release). BIRD's public splits are train and dev (its test set is hidden) and the train databases are several GB, so
the dev question also comes from the dev split; it is a different question on a database the core questions use.

Candidates: `simple` or `moderate` questions on a database smaller than `MAX_DB_BYTES`, whose SQL has no `LIMIT`
(ties) and whose executed result is a single scalar number (an integer, or a value with at most two decimals) or a
short list (one text column, 2-5 distinct non-null rows). The gold answer is the executed result. After a
seeded shuffle at most `PER_DB` questions per database and `MAX_LISTS` list answers are taken; questions that
cannot be read without BIRD's `evidence` hint are listed in `EXCLUDE` (the hint is never given to systems). The gold
record keeps the SQL (`params.sql`, never in the question files) so that `check` can re-execute it on the built
database.

The unanswerable question (`PERTURBATION`) rewrites one core question to ask for an attribute that no table of any
corpus database records (`not_in_data`); the build checks that no column or table name contains the absent terms.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import sqlite3
import time
import zipfile
from pathlib import Path
from typing import Any

from eval.public.common import PublicItem, download, evidence, seeded_order, states_answer, to_number

DATASET = "bird"
HF_REVISION = "3c11fb193e5439b338e23677fa0aae11e8b85db9"
QUESTIONS_URL = (
    f"https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106/resolve/{HF_REVISION}"
    "/data/dev_20251106-00000-of-00001.json"
)
DEV_ZIP_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
DEV_ZIP_MD5_BASE64 = "BLSvIhyRhjYfCbFqv9kX7A=="  # Content-MD5 of dev.zip (2024-06-29) as served
INNER_ZIP = "dev_20240627/dev_databases.zip"
SPLIT = "dev_20251106"
MAX_DB_BYTES = 50_000_000
PER_DB = 3
MAX_LISTS = 2
CORE_ANSWERABLE = 9
DEV = 1
FLOAT_REL_TOL = 1e-6
SQL_SECONDS = 20.0
# databases whose values are codes that only BIRD's evidence hint explains ('+' = carcinogenic, lab thresholds)
HINT_DEPENDENT_DBS = {
    "toxicology": "labels and bond types are codes ('+', '-', '#') explained only by the evidence hint",
    "thrombosis_prediction": "questions hinge on lab-value normal ranges given only in the evidence hint",
}
# question_id -> reason, for seeded candidates rejected on review (read without the evidence hint)
EXCLUDE: dict[int, str] = {
    1384: "'how many income' asks for a count but the SQL sums amounts",
    1441: "the SQL adds position = 'Member' and a LIKE on the major name that the question does not state",
    939: "'drivers from the UN' means British only through the hint",
    862: "'not finished' is time IS NULL in the SQL; lapped drivers are classified finishers in F1",
    836: "'John as their first name' is LIKE 'John%' in the SQL, which also matches Johnny",
    987: "the SQL averages lap-time strings ('1:13.4') and returns 1",
    747: "'without full name' is NULL only in the SQL; other rows hold the placeholder '-'",
    940: "'finished the race' is time IS NOT NULL in the SQL; lapped drivers are classified finishers in F1",
    1435: "garbled wording ('closed event as game that was closed from ... to ...')",
    977: "'disqualified' is statusId = 2 and 'finishers' is time IS NOT NULL only through the hint",
    966: "the SQL counts driverStandings rows, not race participants",
    864: "'finished the game' is time IS NOT NULL in the SQL; lapped drivers are classified finishers in F1",
    1432: "garbled wording ('percentage of the amount 50 received')",
    957: "'haven't finished the race' is time IS NULL in the SQL; lapped drivers are classified finishers in F1",
}
# the unanswerable question: one core question rewritten to ask for something no corpus database records
PERTURBATION: dict[str, Any] = {
    "base_id": 945,
    "question": "What is the spectator capacity of the circuit in Adelaide, Australia?",
    "absent": ["capacity", "seat", "spectator"],
    "change": "number of circuits in Adelaide -> spectator capacity of the Adelaide circuit",
    "locator": "circuits records name, location, country, coordinates, altitude and url; no capacity",
}


# ------------------------------------------------------------------------------------------------ execution


class SqlTimeout(RuntimeError):
    pass


def execute(db_path: Path, sql: str, seconds: float = SQL_SECONDS) -> list[tuple]:
    """Rows of `sql` on a read-only connection to `db_path`; raise `SqlTimeout` after `seconds`."""
    con = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    deadline = time.monotonic() + seconds
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        return con.execute(sql).fetchall()
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc):
            raise SqlTimeout(f"{sql[:60]}... exceeded {seconds}s") from exc
        raise
    finally:
        con.close()


def answer_from_rows(rows: list[tuple]) -> dict[str, Any] | None:
    """Gold answer of an executed result: a scalar number or a short text list; None for anything else.

    Integers are exact (`rel_tol` 0); other numbers must have at most two decimals and get `rel_tol` 1e-6. A list
    has one column, 2-5 distinct text values with a letter or digit (not a placeholder such as '-'), compared as a
    set (stored sorted).
    """
    if not rows or any(len(r) != 1 for r in rows):
        return None
    values = [r[0] for r in rows]
    if len(values) == 1:
        value = values[0]
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        if isinstance(value, float) and round(value, 2) != value:
            return None
        exact = float(value).is_integer()
        return {"type": "number", "value": to_number(value), "unit": "", "rel_tol": 0 if exact else FLOAT_REL_TOL}
    if not 2 <= len(values) <= 5 or any(not isinstance(v, str) or not re.search(r"[A-Za-z0-9]", v) for v in values):
        return None
    if len(set(values)) != len(values):
        return None
    return {"type": "list", "value": sorted(values)}


def sql_tables(sql: str) -> list[str]:
    """Table names a query reads, sorted (sqlglot, SQLite dialect)."""
    import sqlglot
    from sqlglot import exp

    tree = sqlglot.parse_one(sql, read="sqlite")
    ctes = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    return sorted({t.name for t in tree.find_all(exp.Table) if t.name and t.name not in ctes})


def schema_names(db_path: Path) -> list[str]:
    """Every table and column name of a database (lower-case)."""
    con = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        names = [t.lower() for t in tables]
        for table in tables:
            names += [r[1].lower() for r in con.execute(f'PRAGMA table_info("{table}")')]
    finally:
        con.close()
    return names


# ------------------------------------------------------------------------------------------------ selection


def is_candidate(row: dict[str, Any], db_sizes: dict[str, int]) -> bool:
    return (
        row["db_id"] in db_sizes
        and db_sizes[row["db_id"]] < MAX_DB_BYTES
        and row["db_id"] not in HINT_DEPENDENT_DBS
        and row["difficulty"] in ("simple", "moderate")
        and row["question_id"] not in EXCLUDE
        and "limit" not in row["SQL"].lower().split()
    )


def select(
    rows: list[dict[str, Any]], db_sizes: dict[str, int], db_path: Any
) -> tuple[list[tuple[dict, dict]], list[tuple[dict, dict]]]:
    """(core, dev) lists of (row, gold answer); `db_path(db_id)` returns the SQLite file of a database."""
    core: list[tuple[dict, dict]] = []
    per_db: dict[str, int] = {}
    rest = []
    # shuffle every question, then filter: a change to the filters or to EXCLUDE never reorders the others
    for row in seeded_order(rows, f"{DATASET}:select"):
        if not is_candidate(row, db_sizes):
            continue
        if len(core) == CORE_ANSWERABLE:
            rest.append(row)
            continue
        if per_db.get(row["db_id"], 0) >= PER_DB:
            continue
        answer = _answer(row, db_path)
        if answer is None:
            continue
        if answer["type"] == "list" and sum(a["type"] == "list" for _, a in core) >= MAX_LISTS:
            continue
        core.append((row, answer))
        per_db[row["db_id"]] = per_db.get(row["db_id"], 0) + 1
    dev: list[tuple[dict, dict]] = []
    for row in rest:
        if row["db_id"] not in per_db:
            continue
        answer = _answer(row, db_path)
        if answer is not None and answer["type"] == "number":
            dev.append((row, answer))
            break
    if len(core) < CORE_ANSWERABLE or len(dev) < DEV:
        raise RuntimeError(f"BIRD: {len(core)} core and {len(dev)} dev questions")
    return core, dev


def _answer(row: dict[str, Any], db_path: Any) -> dict[str, Any] | None:
    """The executed gold answer, or None if the SQL fails, the result has the wrong shape or the question states it."""
    try:
        answer = answer_from_rows(execute(db_path(row["db_id"]), row["SQL"]))
    except (sqlite3.Error, SqlTimeout):
        return None
    return None if answer is None or states_answer(row["question"], answer) else answer


# ------------------------------------------------------------------------------------------------ items


def to_item(row: dict[str, Any], answer: dict[str, Any], role: str, db_bytes: int) -> PublicItem:
    db = row["db_id"]
    hint = (row.get("evidence") or "").strip()
    shown = answer["value"] if answer["type"] == "number" else ", ".join(answer["value"])
    return PublicItem(
        dataset=DATASET,
        role=role,
        question=" ".join(row["question"].split()),
        answer=answer,
        evidence=[evidence(f"{db}.sqlite", f"tables {', '.join(sql_tables(row['SQL']))}")],
        note=(
            f"BIRD dev {row['question_id']} ({row['difficulty']}); gold = result of executing BIRD's gold SQL "
            f"({SPLIT}) on {db}.sqlite: {shown}. BIRD evidence hint, withheld from systems: {hint or '(none)'}"
        ),
        params={
            "dataset": DATASET,
            "split": SPLIT,
            "source_id": row["question_id"],
            "db_id": db,
            "db_bytes": db_bytes,
            "sql": " ".join(row["SQL"].split()),  # gold side only, for `check` to re-execute
        },
        difficulty=row["difficulty"],
        files=[f"{db}.sqlite"],
    )


def unanswerable_item(core: list[tuple[dict, dict]], db_files: dict[str, Path]) -> PublicItem:
    spec = PERTURBATION
    base = next(row for row, _ in core if row["question_id"] == spec["base_id"])
    for db, path in db_files.items():
        names = schema_names(path)
        clash = [t for t in spec["absent"] if any(t in n for n in names)]
        assert not clash, f"{db} has a table or column named like {clash}"
    db = base["db_id"]
    return PublicItem(
        dataset=DATASET,
        role="core",
        question=spec["question"],
        answer={"type": "abstain", "reason": "not_in_data"},
        evidence=[evidence(f"{db}.sqlite", spec["locator"])],
        note=(
            f"Perturbation of BIRD dev {base['question_id']} ({base['question'].strip()!r}): {spec['change']}. "
            f"No table or column of any corpus database ({', '.join(sorted(db_files))}) records it."
        ),
        params={
            "dataset": DATASET,
            "split": SPLIT,
            "source_id": f"{base['question_id']}:perturbed",
            "base_source_id": base["question_id"],
            "db_id": db,
            "perturbation": {"kind": "absent_column", "absent": spec["absent"]},
        },
        difficulty="perturbed",
        files=[f"{db}.sqlite"],
    )


# ------------------------------------------------------------------------------------------------ build


def _databases(cache: Path) -> tuple[dict[str, int], Path]:
    """Sizes of the dev databases (from the archive listing) and the directory the small ones are extracted to."""
    archive = download(DEV_ZIP_URL, cache / "dev.zip")
    inner = cache / "dev_databases.zip"
    if not inner.is_file():
        digest = hashlib.md5(usedforsecurity=False)
        with archive.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        if base64.b64encode(digest.digest()).decode() != DEV_ZIP_MD5_BASE64:
            raise RuntimeError(f"{archive} is not the pinned BIRD dev.zip (Content-MD5 {DEV_ZIP_MD5_BASE64})")
        with zipfile.ZipFile(archive) as outer, outer.open(INNER_ZIP) as src, inner.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
    out = cache / "databases"
    sizes: dict[str, int] = {}
    with zipfile.ZipFile(inner) as databases:
        for info in databases.infolist():
            parts = Path(info.filename).parts
            if len(parts) == 3 and parts[0] == "dev_databases" and parts[2] == f"{parts[1]}.sqlite":
                sizes[parts[1]] = info.file_size
                target = out / f"{parts[1]}.sqlite"
                if info.file_size < MAX_DB_BYTES and not (target.is_file() and target.stat().st_size == info.file_size):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with databases.open(info) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
    return sizes, out


def build(cache: Path, files_dir: Path) -> list[PublicItem]:
    cache = Path(cache)
    rows = json.loads(download(QUESTIONS_URL, cache / "dev_20251106.json").read_text(encoding="utf-8"))
    sizes, db_dir = _databases(cache)

    def db_path(db_id: str) -> Path:
        return db_dir / f"{db_id}.sqlite"

    core, dev = select(rows, sizes, db_path)
    used = sorted({row["db_id"] for row, _ in core + dev})
    items = [to_item(row, answer, "core", sizes[row["db_id"]]) for row, answer in core]
    items += [to_item(row, answer, "dev", sizes[row["db_id"]]) for row, answer in dev]
    items.append(unanswerable_item(core, {db: db_path(db) for db in used}))
    files_dir.mkdir(parents=True, exist_ok=True)
    for db in used:
        shutil.copyfile(db_path(db), files_dir / f"{db}.sqlite")
    return items


# ------------------------------------------------------------------------------------------------ check


def same_answer(found: dict[str, Any] | None, gold: dict[str, Any]) -> bool:
    if found is None or found["type"] != gold["type"]:
        return False
    if gold["type"] == "list":
        return sorted(found["value"]) == sorted(gold["value"])
    return float(found["value"]) == float(gold["value"]) or abs(float(found["value"]) - float(gold["value"])) <= (
        gold["rel_tol"] * abs(float(gold["value"]))
    )


def rederive(gold: dict[str, Any], files_dir: Path) -> tuple[str, list[str]]:
    """(status, problems) of one gold record, re-derived from the built databases alone.

    Answerable: BIRD's gold SQL (`params.sql`) re-executed on the built `<db>.sqlite` gives the gold answer.
    Unanswerable (absent column): no table or column of any built database is named like the absent terms.
    """
    params, answer = gold["params"], gold["answer"]
    if answer["type"] == "abstain":
        databases = sorted(Path(files_dir).glob("*.sqlite"))
        problems = [] if databases else ["no built database"]
        for path in databases:
            names = schema_names(path)
            problems += [f"{path.name} has a table or column named like {t!r}"
                         for t in params["perturbation"]["absent"] if any(t in n for n in names)]  # fmt: skip
        return "absence-checked", problems
    path = Path(files_dir) / f"{params['db_id']}.sqlite"
    if not path.is_file():
        return "re-derived", [f"{path.name} is missing"]
    try:
        found = answer_from_rows(execute(path, params["sql"]))
    except (sqlite3.Error, SqlTimeout) as exc:
        return "re-derived", [f"gold SQL fails on {path.name}: {exc}"]
    if not same_answer(found, answer):
        return "re-derived", [f"gold SQL on {path.name} gives {found and found['value']!r}, gold {answer['value']!r}"]
    return "re-derived", []
