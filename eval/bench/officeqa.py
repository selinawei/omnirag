"""OfficeQA (Databricks, arXiv 2603.08655): grounded questions over U.S. Treasury Bulletins, restricted to questions a
single corpus of 1-3 digital-native bulletins can answer.

Source: Hugging Face `databricks/officeqa` (gated; CC-BY-SA 4.0 data, Apache-2.0 code), pinned revision. Files used:
`officeqa_full.csv` (246 questions: the 133 `hard` of OfficeQA Pro plus 113 `easy`; columns uid, question, answer,
source_docs, source_files, difficulty) and, for the selected questions only, the parsed text
`treasury_bulletins_parsed/transformed/treasury_bulletin_<YYYY>_<MM>.txt` (tables as Markdown; 224-558 KB per
post-1996 bulletin). Raw files live in `data/raw/officeqa/` (gitignored). The build stops with a clear message while
access is not granted.

Selection, by rule and seed only (no system output is read). Revision 3 (user decisions, 2026-12-03, before any
system ran): bulletins from 1980 on (the parsed TXT exists for every year; OCR quality affects every system alike),
and the human audit's drops (`AUDIT_DROPS`): a question is dropped if its answer needs information not in its
bulletins' parsed text (external value, outside knowledge, values only in a chart), applied to the whole pool.
Revision 2 (2026-12-03, after access, before any
system ran): the external-value cue is a flag for the human audit, not an exclusion (it hit statistics terms such as
"population standard deviation" and bulletin series such as "unemployment insurance tax receipts"), and dev is drawn
from questions whose bulletins no other eligible question uses, because the post-1996 pool is only 57 questions and
the revision-1 rule (dev first, then drop test questions sharing a dev bulletin) left 40 test questions instead of 47.
1. Eligible questions: `source_files` names 1-3 bulletins; every bulletin is from 1980 or later (revision 3; it was
   1997, the move from scans to digital-native PDFs); every bulletin has a parsed text file; a non-empty answer; not
   in `AUDIT_DROPS`. Questions whose text has a cue of an external value (`EXTERNAL`: exchange rates,
   inflation/CPI, GDP, population, ...; the paper says 22% of questions need web search) are kept and flagged
   (`params.audit_flags`) for the human pre-run audit, which alone decides drops.
2. Order: eligible questions sorted by uid, shuffled with the seed `officeqa:questions`.
3. Dev takes, in that order, the first `N_DEV` questions whose bulletins are used by no other eligible question; test
   takes every other eligible question, in order, up to `N_TEST`. Dev and test share no bulletin.

Corpus: one per distinct bulletin set, `officeqa_<YYYY_MM>[__<YYYY_MM>...]`, holding the parsed TXT files unchanged.

Question: the original text plus the answer-format line the scorer needs (OfficeQA's own prompt asks for the final
value alone in `<FINAL_ANSWER>` tags and for full precision unless the question says otherwise).

Gold and scoring: `eval/score.py` scores these sets with OfficeQA's `reward.py` (ported verbatim in
`officeqa_reward.py`): the gold answer carries `reward` = {scorer: officeqa, ground_truth, tolerance 0.0 (the paper's
headline), secondary_tolerance 0.01}; the system answer's final value (`final_answer`: the last `<FINAL_ANSWER>`
block, else the last `Answer:` line, citations stripped) is scored at both tolerances. No judge. The gold also keeps
our scorer's own form (a single number -> `number` with `rel_tol` 0, unit `million`/`thousand`/`%` when the gold
names it; anything else -> `text`) for reports that read the value.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

from eval.bench import officeqa_reward as reward
from eval.bench.common import BenchItem
from eval.public.common import REPO_ROOT, reset_dir, seeded_order, to_number

BENCH = "officeqa"
TEST, DEV = "officeqa_test", "officeqa_dev"
SETS = (DEV, TEST)
RAW_DIR = REPO_ROOT / "data" / "raw" / "officeqa"
REPO = "databricks/officeqa"
REVISION = "763a8366abf2a3605c381d53586d844dc60fa756"
QUESTIONS_FILE = "officeqa_full.csv"
TXT_DIR = "treasury_bulletins_parsed/transformed"
SOURCES = {"dataset": f"https://huggingface.co/datasets/{REPO}", "revision": REVISION, "license": "CC-BY-SA 4.0",
           "scorer": "https://github.com/databricks/officeqa/blob/7b9a3c1/reward.py (Apache-2.0)",
           "paper": "arXiv 2603.08655"}  # fmt: skip
MIN_YEAR = 1980
MAX_FILES = 3
N_DEV, N_TEST = 10, 100
# Revision 3 audit (user decision 2026-12-03, before any run): drop a question whose answer needs information that is
# not in its bulletins' parsed text -- an external value, outside knowledge, or values only plotted in a chart.
AUDIT_DROPS: dict[str, str] = {
    "UID0219": "external value: nominal GDP from the Bureau of Economic Analysis",
    "UID0122": "external value: BLS CPI-U deflator",
    "UID0172": "external value: USD/GBP exchange rate of June 30, 2002",
    "UID0010": "external value: USD/JPY conversion from Macrotrends",
    "UID0165": "external value: March 2004 USD/JPY exchange rate",
    "UID0173": "external value: BLS CPI",
    "UID0196": "external value: CPI-U (not printed in the May/June 1980 bulletins)",
    "UID0210": "external value: BLS CPI-U annual averages",
    "UID0223": "external value: Germany's GDP from the World Bank / IMF",
    "UID0009": "outside knowledge: which bureau merged with the Bureau of the Public Debt",
    "UID0008": "outside knowledge: release months of the FY2013 and FY2023 budget proposals",
    "UID0054": "outside knowledge: the week the WHO declared COVID-19 a pandemic",
    "UID0068": "outside knowledge: the OCS definition in 43 U.S.C. 1331",
    "UID0034": "outside knowledge: NBER publication date of a listed paper (the bulletin lists title and authors only)",
    "UID0037": "chart only: payroll employment chart",
    "UID0194": "chart only: values 'under a visual figure'",
    "UID0030": "chart only: local maxima of the line plots on a page",
    "UID0031": "chart only: Chart TF-G (the text has only its index entry)",
    "UID0046": "chart only: chart on report page 21 (no text values)",
    "UID0056": "chart only: personal saving rate 1950-1990 (the text gives no peak year)",
    "UID0035": "page layout: counts digits in the tables of one PDF page, which the parsed text does not delimit",
}
SECONDARY_TOLERANCE = 0.01
TOLERANCE = 0.0
EXTERNAL = re.compile(
    r"exchange rate|currenc(?:y|ies) (?:conversion|rate)|inflation|consumer price|\bCPI\b|\bGDP\b|gross domestic"
    r"|population|per capita|S&P|Dow Jones|Nasdaq|stock (?:market|index)|unemployment|census|Bureau of Labor"
    r"|\bBLS\b|internet|web search|online source|external (?:source|data)",
    re.IGNORECASE,
)
FORMAT = ("Use full numerical precision unless the question says otherwise. End with a final line "
          "'Answer: <value>' that gives only the value.")  # fmt: skip
_BULLETIN = re.compile(r"treasury_bulletin_(\d{4})_(\d{2})\.txt")
_ANSWER_LINE = re.compile(r"^\W*(?:final\s+)?answer\W*[:：]\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_SCALES = {"trillion": 1e12, "billion": 1e9}


# ------------------------------------------------------------------------------------------------ access and data


def access_note() -> str:
    return (f"No access to the gated dataset {REPO} yet. Request it at https://huggingface.co/datasets/{REPO} with "
            f"the Hugging Face account this machine is logged in to, wait for the grant, then rerun "
            f"`uv run python -m eval.bench build --bench officeqa`.")  # fmt: skip


def has_access() -> bool:
    """True if this machine's Hugging Face login may download the gated question file."""
    try:
        from huggingface_hub import HfApi

        HfApi().auth_check(REPO, repo_type="dataset")
        return True
    except Exception:  # noqa: BLE001 -- gated, not logged in, or offline: all mean "no access"
        return False


def fetch(path_in_repo: str, raw_dir: Path = RAW_DIR) -> Path:
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(REPO, path_in_repo, repo_type="dataset", revision=REVISION,
                                    local_dir=Path(raw_dir) / "hf"))  # fmt: skip
    except Exception as exc:
        if type(exc).__name__ in ("GatedRepoError", "RepositoryNotFoundError"):
            raise RuntimeError(access_note()) from exc
        raise


def read_questions(path: Path) -> list[dict]:
    return list(csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf-8"))))


def source_files(cell: str) -> list[str]:
    """The bulletin TXT names of a `source_files` cell (separated by `;`, `,`, spaces or newlines), in order."""
    out: list[str] = []
    for m in _BULLETIN.finditer(cell or ""):
        if m.group(0) not in out:
            out.append(m.group(0))
    return out


def bulletin_year(name: str) -> int:
    m = _BULLETIN.fullmatch(name)
    if not m:
        raise ValueError(f"not a bulletin file name: {name!r}")
    return int(m[1])


# ------------------------------------------------------------------------------------------------ rules


def exclusion(row: dict, available: set[str] | None = None) -> str | None:
    """Why a question is not eligible (rule 1), or None."""
    files = source_files(row.get("source_files", ""))
    if not 1 <= len(files) <= MAX_FILES:
        return f"{len(files)} source bulletins"
    if any(bulletin_year(f) < MIN_YEAR for f in files):
        return f"a bulletin before {MIN_YEAR}"
    if available is not None and any(f not in available for f in files):
        return "a bulletin without parsed text"
    if not str(row.get("answer", "")).strip():
        return "empty answer"
    if row.get("uid") in AUDIT_DROPS:
        return f"audit drop: {AUDIT_DROPS[row['uid']]}"
    return None


def audit_flags(row: dict) -> list[str]:
    """Cues for the human pre-run audit (never used to drop a question automatically)."""
    return [f"external-value cue {m.group(0)!r}" for m in EXTERNAL.finditer(str(row.get("question", "")))]


def select(rows: list[dict], available: set[str] | None = None) -> dict[str, list[dict]]:
    pool = seeded_order(sorted((r for r in rows if exclusion(r, available) is None), key=lambda r: r["uid"]),
                        "officeqa:questions")  # fmt: skip
    uses: dict[str, int] = {}
    for r in pool:
        for f in source_files(r["source_files"]):
            uses[f] = uses.get(f, 0) + 1
    dev = [r for r in pool if all(uses[f] == 1 for f in source_files(r["source_files"]))][:N_DEV]
    dev_ids = {r["uid"] for r in dev}
    test = [r for r in pool if r["uid"] not in dev_ids][:N_TEST]
    return {DEV: dev, TEST: test}


# ------------------------------------------------------------------------------------------------ gold and scoring


def corpus_name(files: list[str]) -> str:
    stems = sorted(f.removeprefix("treasury_bulletin_").removesuffix(".txt") for f in files)
    return "officeqa_" + "__".join(stems)


def gold_answer(raw: str) -> dict[str, Any]:
    """The gold answer record: our scorer's value form plus the `reward` spec that `eval/score.py` scores with."""
    spec = {"scorer": "officeqa", "ground_truth": str(raw), "tolerance": TOLERANCE,
            "secondary_tolerance": SECONDARY_TOLERANCE}  # fmt: skip
    return {**value_form(raw), "reward": spec}


def value_form(raw: str) -> dict[str, Any]:
    """Our scorer's form of an OfficeQA answer (a number with unit, or text)."""
    text = reward.normalize_text(str(raw))
    numbers = reward.extract_numbers_with_context(text)
    has_text, _ = reward.has_significant_text(text)
    if len(numbers) == 1 and not has_text:
        value, context, percent, _ = numbers[0]
        unit, _ = reward.detect_unit_in_context(context)
        if percent or "percent" in text.lower():
            return {"type": "number", "value": to_number(value), "unit": "%", "rel_tol": 0}
        if unit in ("million", "thousand"):
            return {"type": "number", "value": to_number(value), "unit": unit, "rel_tol": 0}
        if unit in _SCALES:
            return {"type": "number", "value": to_number(value * _SCALES[unit]), "unit": "", "rel_tol": 0}
        return {"type": "number", "value": to_number(value), "unit": "", "rel_tol": 0}
    return {"type": "text", "value": text}


def final_answer(answer: str) -> str:
    """The value a system commits to: the last `<FINAL_ANSWER>` block, else the last `Answer:` line, else the text;
    citation markers (`[doc:...]`, `[P1]`) are removed first, since their digits would count as answer numbers."""
    from eval.score import strip_citations

    answer = strip_citations(answer or "")
    tagged, _ = reward.extract_final_answer_from_xml(answer or "")
    if tagged != (answer or ""):
        return tagged
    lines = _ANSWER_LINE.findall(answer or "")
    return lines[-1].strip(" *_`") if lines else (answer or "").strip()


def reward_for_answer(answer: str, gold: dict, tolerance: float = TOLERANCE) -> float:
    """OfficeQA's score (1.0 / 0.0) of a system answer against a gold record of this set."""
    return reward.score_answer(str(gold["answer"]["reward"]["ground_truth"]), final_answer(answer), tolerance)


def score(answer: str, gold: dict) -> dict[str, Any]:
    """`eval/score.py`'s record for an OfficeQA gold: primary at `tolerance`, secondary at `secondary_tolerance`."""
    spec = gold["answer"]["reward"]
    final = final_answer(answer)
    ok = reward.score_answer(str(spec["ground_truth"]), final, float(spec["tolerance"])) == 1.0
    ok2 = reward.score_answer(str(spec["ground_truth"]), final, float(spec["secondary_tolerance"])) == 1.0
    return {"correct": ok, "correct_secondary": ok2, "score": 1.0 if ok else 0.0, "method": "officeqa_reward",
            "final_answer": final[:300]}  # fmt: skip


def question_text(row: dict) -> str:
    return f"{' '.join(str(row['question']).split())}\n\n{FORMAT}"


def item(row: dict) -> BenchItem:
    files = source_files(row["source_files"])
    return BenchItem(
        corpus=corpus_name(files),
        question=question_text(row),
        answer=gold_answer(row["answer"]),
        note=f"OfficeQA {row['uid']} ({row.get('difficulty', '')}, {len(files)} bulletin(s))",
        params={"source_id": row["uid"], "officeqa_answer": str(row["answer"]), "source_files": files,
                "source_docs": row.get("source_docs", ""), "difficulty": row.get("difficulty", ""),
                "original_question": row["question"], "primary_metric": f"reward.py tolerance {TOLERANCE}",
                "audit_flags": audit_flags(row)},
        template=BENCH,
        difficulty=str(row.get("difficulty", "")),
        evidence=[{"file": f, "locator": "see source_docs"} for f in files],
    )  # fmt: skip


def build(cache: Path, corpora_dir: Path, raw_dir: Path = RAW_DIR) -> tuple[dict[str, list[BenchItem]], dict[str, dict]]:
    if not has_access():
        raise RuntimeError(access_note())
    from huggingface_hub import HfApi

    available = {Path(s.rfilename).name for s in HfApi().dataset_info(REPO, revision=REVISION).siblings
                 if s.rfilename.startswith(TXT_DIR + "/")}  # fmt: skip
    rows = read_questions(fetch(QUESTIONS_FILE, raw_dir))
    selection = select(rows, available)
    sets: dict[str, list[BenchItem]] = {}
    sources: dict[str, dict] = {}
    for set_name in SETS:
        sets[set_name] = []
        for row in selection[set_name]:
            files = source_files(row["source_files"])
            corpus = corpus_name(files)
            if corpus not in sources:
                out = reset_dir(Path(corpora_dir) / corpus / "files")
                chars = 0
                for f in files:
                    text = fetch(f"{TXT_DIR}/{f}", raw_dir).read_text(encoding="utf-8")
                    (out / f).write_text(text, encoding="utf-8")
                    chars += len(text)
                sources[corpus] = {**SOURCES, "bulletins": files, "set": set_name, "chars": chars,
                                   "tokens_est_chars_div4": chars // 4}  # fmt: skip
            sets[set_name].append(item(row))
    excluded: dict[str, int] = {}
    for r in rows:
        why = exclusion(r, available)
        if why:
            excluded[why] = excluded.get(why, 0) + 1
    for src in sources.values():
        src["excluded_questions"] = excluded
    return sets, sources
