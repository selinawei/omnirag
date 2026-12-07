"""FinLongDocQA (arXiv 2604.03664, v1.1): numerical questions over one whole annual report (10-K) each.

Source: questions `dataset_qa.jsonl` from Hugging Face `Amian/FinLongDocQA` (pinned revision; byte-identical to the
GitHub copy at commit 643af8b), reports `reports.zip` from the Google Drive link in the GitHub README (216 MB zip,
1,456 reports, 1.03 GB unzipped). License: AI2Lab Source Code License (National Taiwan University); cite the paper.
Raw files live in `data/raw/finlongdocqa/` (gitignored); the reports are read straight out of the zip.

Reports: `reports/<TICKER>/<YEAR>.md`, Markdown converted from the filing PDF (Docling-style: `# Page N` headings,
`## ` section headings, `<!-- image -->` markers, tables as padded pipe tables whose multi-row headers are flattened,
e.g. a spanning "Years ended ..." cell repeated in every column and the year row as the first body row). Each
question's `page_numbers` index those `# Page N` headings.

Selection, by rule and seed only (no system output is read):
1. Questions: type `mixed` or `table` (the 257 `text` questions are left out: the set is about numbers in tables),
   a finite numeric answer, every evidence page present in the report, and no duplicate question text in a report.
2. Reports: at least 50 pages (the long-document premise; the paper's mean is 129.6K tokens), readable text (the share
   of common English function words among the words is at least 5%: three reports, DG/2023, CVS/2022 and DRI/2024,
   are garbled font-encoded text below 2%), and at least `PER_REPORT` eligible questions.
3. Companies are sorted and shuffled with the seed `finlong:companies`; a company's reports are shuffled with
   `finlong:reports:<ticker>` and its first eligible report is its only report (no company is in two sets, so dev
   and test share no report text). Test takes the first `N_TEST_REPORTS` companies, dev the next `N_DEV_REPORTS`.
4. Within a report the eligible questions are shuffled with `finlong:questions:<ticker>:<year>` and the first
   `PER_REPORT` are taken.

Corpus: one per report, `finlong_<ticker>_<year>`, holding the report Markdown unchanged as
`<TICKER>_<YEAR>_annual_report.md`.

Question: the original text plus the benchmark's own rounding instruction (FinLongDocAgent's solving prompt: "Your
final numerical answer must be rounded to two decimal places"), because every gold value is rounded to two decimals
by its `python_code`. The original is kept in `params.original_question`.

Gold (`number`), the paper's Tolerance Accuracy (appendix A.3): correct if |pred - gold| <= 1e-4 + 1e-3 * |gold|,
i.e. `rel_tol` 0.001 with `abs_tol` 0.0001 (our scorer accepts either bound; the paper's sum differs only at the
1e-4 margin). Questions that ask for a percentage get unit `%`, so a bare fraction (0.0704 for 7.04) is accepted, as
the paper converts percent answers "based on question cues".
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval.bench.common import BenchItem
from eval.public.common import REPO_ROOT, USER_AGENT, download, file_sha256, reset_dir, seeded_order

BENCH = "finlongdocqa"
TEST, DEV = "finlong_test", "finlong_dev"
SETS = (DEV, TEST)
RAW_DIR = REPO_ROOT / "data" / "raw" / "finlongdocqa"
HF_REPO = "Amian/FinLongDocQA"
HF_REVISION = "dc9f72b620022a748db9a8c5bcf123ef285512e8"
QA_URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/dataset_qa.jsonl"
QA_SHA256 = "b4b8d7d78c4bf51b9cc891eaabe0d3324b13e21bdb5edcadc8ea756e7aac96c9"
DRIVE_ID = "1MySo4fFBEeht7lVasDCVrvHWki8Yvkkk"
REPORTS_SHA256 = "61ae06db1f599fcd76ff6f77a015af4104497f8fae62b4477ecaa8694a6ba3e9"
SOURCES = {"dataset": f"https://huggingface.co/datasets/{HF_REPO}", "revision": HF_REVISION,
           "reports": f"https://drive.google.com/file/d/{DRIVE_ID}", "reports_zip_sha256": REPORTS_SHA256,
           "github": "https://github.com/AI-Application-and-Integration-Lab/FinLongDocQA@643af8b",
           "license": "AI2Lab Source Code License (National Taiwan University)", "paper": "arXiv 2604.03664",
           "version": "v1.1"}  # fmt: skip

TYPES = ("mixed", "table")
MIN_PAGES = 50
MIN_FUNCTION_WORD_SHARE = 0.05
FUNCTION_WORDS = frozenset({"the", "and", "of", "to", "in", "for", "our", "we", "or", "by", "is", "are", "on", "with",
                            "as"})  # fmt: skip
PER_REPORT = 4
N_TEST_REPORTS, N_DEV_REPORTS = 25, 4
REL_TOL, ABS_TOL = 1e-3, 1e-4
ROUNDING = "Round the final numerical answer to two decimal places."
_PAGE = re.compile(r"^# Page (\d+)\s*$", re.MULTILINE)
_PERCENT = re.compile(r"\bpercent(?:age)?s?\b|%", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-z]+")


def corpus_name(company: str, year: str) -> str:
    return f"finlong_{re.sub(r'[^a-z0-9]+', '_', company.lower()).strip('_')}_{year}"


def report_file(company: str, year: str) -> str:
    return f"{company}_{year}_annual_report.md"


# ------------------------------------------------------------------------------------------------ source data


def manual_download_note(dest: Path) -> str:
    return (f"Google Drive refused the automatic download. Open https://drive.google.com/file/d/{DRIVE_ID}/view, "
            f"download reports.zip (216 MB) and save it as {dest}; the build checks its sha256 {REPORTS_SHA256}.")  # fmt: skip


def fetch_reports(dest: Path) -> Path:
    """`reports.zip` from Google Drive (a file this large needs the "download anyway" confirmation form)."""
    dest = Path(dest)
    if dest.is_file():
        return dest
    import httpx  # network only here

    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, headers={"User-Agent": USER_AGENT},
                      timeout=httpx.Timeout(60.0, read=600.0)) as client:  # fmt: skip
        url, params = "https://drive.google.com/uc", {"export": "download", "id": DRIVE_ID}
        r = client.get(url, params=params)
        r.raise_for_status()
        if "text/html" in r.headers.get("content-type", ""):
            fields = dict(re.findall(r'name="(\w+)" value="([^"]*)"', r.text))
            action = re.search(r'action="([^"]+)"', r.text)
            if not action or "confirm" not in fields:
                raise RuntimeError(manual_download_note(dest))
            url, params = action.group(1), fields
        part = dest.with_name(dest.name + ".part")
        with client.stream("GET", url, params=params) as resp:
            resp.raise_for_status()
            if "text/html" in resp.headers.get("content-type", ""):
                raise RuntimeError(manual_download_note(dest))
            with part.open("wb") as fh:
                for chunk in resp.iter_bytes(1 << 20):
                    fh.write(chunk)
        part.replace(dest)
    return dest


def load_questions(raw_dir: Path = RAW_DIR) -> list[dict]:
    path = download(QA_URL, Path(raw_dir) / "dataset_qa.jsonl", sha256=QA_SHA256)
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def open_reports(raw_dir: Path = RAW_DIR) -> zipfile.ZipFile:
    path = fetch_reports(Path(raw_dir) / "reports.zip")
    if file_sha256(path) != REPORTS_SHA256:
        raise RuntimeError(f"{path} does not match the pinned sha256 {REPORTS_SHA256}; delete it and rebuild")
    return zipfile.ZipFile(path)


def report_text(zf: zipfile.ZipFile, company: str, year: str) -> str | None:
    try:
        return zf.read(f"reports/{company}/{year}.md").decode("utf-8")
    except KeyError:
        return None


# ------------------------------------------------------------------------------------------------ rules


def report_stats(text: str) -> dict[str, Any]:
    pages = [int(p) for p in _PAGE.findall(text)]
    words = _WORD.findall(text)
    share = sum(w.lower() in FUNCTION_WORDS for w in words) / max(1, len(words))
    tables = len(re.findall(r"^\|[-| :]+\|$", text, re.MULTILINE))
    return {"pages": len(pages), "max_page": max(pages, default=0), "chars": len(text), "tables": tables,
            "function_word_share": round(share, 4)}  # fmt: skip


def report_ok(stats: dict[str, Any]) -> bool:
    return stats["pages"] >= MIN_PAGES and stats["function_word_share"] >= MIN_FUNCTION_WORD_SHARE


def question_ok(q: dict, stats: dict[str, Any]) -> bool:
    a = q.get("answer")
    pages = q.get("page_numbers") or []
    return (q.get("type") in TYPES and isinstance(a, int | float) and not isinstance(a, bool) and math.isfinite(a)
            and bool(pages) and all(isinstance(p, int) and 1 <= p <= stats["max_page"] for p in pages))  # fmt: skip


def eligible_questions(questions: list[dict], stats: dict[str, Any]) -> list[dict]:
    seen: set[str] = set()
    out = []
    for q in sorted(questions, key=lambda q: int(q["id"])):
        text = " ".join(q["question"].split()).lower()
        if question_ok(q, stats) and text not in seen:
            seen.add(text)
            out.append(q)
    return out


Selection = dict[str, list[tuple[str, str, list[dict], dict]]]


def select(questions: list[dict], read: Callable[[str, str], str | None]) -> Selection:
    """{set: [(company, year, chosen questions, report stats)]}; `read(company, year)` gives the report text or None."""
    by_report: dict[tuple[str, str], list[dict]] = {}
    for q in questions:
        by_report.setdefault((q["company"], str(q["year"])), []).append(q)
    years: dict[str, list[str]] = {}
    for company, year in sorted(by_report):
        years.setdefault(company, []).append(year)
    chosen: list[tuple[str, str, list[dict], dict]] = []
    need = N_TEST_REPORTS + N_DEV_REPORTS
    for company in seeded_order(sorted(years), "finlong:companies"):
        if len(chosen) == need:
            break
        for year in seeded_order(years[company], f"finlong:reports:{company}"):
            text = read(company, year)
            if text is None:
                continue
            stats = report_stats(text)
            if not report_ok(stats):
                continue
            pool = eligible_questions(by_report[(company, year)], stats)
            if len(pool) < PER_REPORT:
                continue
            picked = seeded_order(pool, f"finlong:questions:{company}:{year}")[:PER_REPORT]
            chosen.append((company, year, sorted(picked, key=lambda q: int(q["id"])), stats))
            break
    if len(chosen) < need:
        raise ValueError(f"only {len(chosen)} eligible reports, {need} needed")
    return {TEST: chosen[:N_TEST_REPORTS], DEV: chosen[N_TEST_REPORTS:]}


# ------------------------------------------------------------------------------------------------ conversion


def gold_answer(q: dict) -> dict[str, Any]:
    unit = "%" if _PERCENT.search(q["question"]) else ""
    value = float(q["answer"])
    return {"type": "number", "value": int(value) if value.is_integer() else value, "unit": unit,
            "rel_tol": REL_TOL, "abs_tol": ABS_TOL}  # fmt: skip


def question_text(q: dict) -> str:
    return f"{' '.join(str(q['question']).split())} {ROUNDING}"


def item(q: dict, company: str, year: str) -> BenchItem:
    return BenchItem(
        corpus=corpus_name(company, year),
        question=question_text(q),
        answer=gold_answer(q),
        note=f"FinLongDocQA id {q['id']} ({company} {year}, {q['type']})",
        params={"source_id": str(q["id"]), "company": company, "year": year, "type": q["type"],
                "page_numbers": q["page_numbers"], "raw_answer": q["answer"], "python_code": q["python_code"],
                "thoughts": q.get("thoughts", ""), "original_question": q["question"]},
        template=BENCH,
        difficulty=q["type"],
        evidence=[{"file": report_file(company, year), "locator": f"page {p}"} for p in q["page_numbers"]],
    )  # fmt: skip


def build(cache: Path, corpora_dir: Path, raw_dir: Path = RAW_DIR) -> tuple[dict[str, list[BenchItem]], dict[str, dict]]:
    questions = load_questions(raw_dir)
    sets: dict[str, list[BenchItem]] = {}
    sources: dict[str, dict] = {}
    with open_reports(raw_dir) as zf:
        selection = select(questions, lambda c, y: report_text(zf, c, y))
        for set_name in SETS:
            sets[set_name] = []
            for company, year, picked, stats in selection[set_name]:
                corpus = corpus_name(company, year)
                files = reset_dir(Path(corpora_dir) / corpus / "files")
                (files / report_file(company, year)).write_bytes(zf.read(f"reports/{company}/{year}.md"))
                sets[set_name] += [item(q, company, year) for q in picked]
                sources[corpus] = {**SOURCES, "company": company, "year": year, "set": set_name, **stats,
                                   "tokens_est_chars_div4": stats["chars"] // 4,
                                   "questions": [str(q["id"]) for q in picked]}  # fmt: skip
    return sets, sources
