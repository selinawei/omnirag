"""Scoring: the only module (with the judge it calls) that reads `eval/gold/`.

    python -m eval.score --label L [--runs-dir R] [--out-dir D] [--no-judge]   # writes analysis/<label>/ (or D)

Per result file it produces one record: correctness (primary and secondary), process metrics, claim-support
verdicts. `eval/report.py` aggregates the records. Number answers are matched deterministically, text/list
answers by normalised match then the judge, abstain/conflict golds by the system's abstention (conflict golds also
by a judge check that both values are reported and the conflict flagged).

Scorer fix R1 (2026-12-03): an id list (`EXP-0026`, `R-00169`) is the set of ids of the committed answer (the labelled
or lead sentence, or the list or table it introduces: `committed_segment`), not every id of the text; a money gold
read off a chart keeps its own tolerance on the primary score (`primary_tolerance`), and the judge's reference for
an ambiguous number states the tolerance of the score it decides. `python -m eval.rescore_dry` lists what this
changes in every saved label.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from eval.sets import ROOT
from omnirag.answer import ID_PREFIXES, _sentences
from omnirag.config import Config, ConfigError, load_config
from omnirag.ingest.fingerprint import index_dir_for
from omnirag.llm import BudgetExceeded
from omnirag.store import Store
from omnirag.store.render import UNRESOLVED, render_evidence

SCORING_PATH = ROOT / "eval" / "scoring.yaml"


def load_scoring(path: str | Path = SCORING_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def gold_digests(root: Path = ROOT) -> dict[str, str]:
    """sha256 of every gold file, recorded with the scores (the runner never opens these files)."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((Path(root) / "eval" / "gold").glob("*.jsonl"))}


def load_gold(root: Path = ROOT) -> dict[str, dict]:
    """Every gold record of `eval/gold/*.jsonl` by id; unknown extra keys are carried along and ignored."""
    gold: dict[str, dict] = {}
    for path in sorted((Path(root) / "eval" / "gold").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                gold[str(rec["id"])] = {**rec, "_set": path.stem}
    return gold


# ---------------------------------------------------------------------------------------------- numbers
_CITE = re.compile(r"[\[【]\s*(?:(?:" + "|".join(ID_PREFIXES) + r"):|P\d)[^\]】\n]*[\]】]")  # + BM25's [P1]
# any other bracketed id token, "[doc:ab12]" or "[x:1, y:2]": a prefix, ':' and a body without spaces
_ANY_CITE = re.compile(r"[\[【]\s*[A-Za-z][\w.-]*:[^\s\]】,;]+(?:\s*[,;]\s*[A-Za-z][\w.-]*:[^\s\]】,;]+)*\s*[\]】]")
_IDLIKE = re.compile(r"\b[A-Za-z]{1,6}-\d+\b")
_NUM = re.compile(
    r"(?<![A-Za-z_\d.])(?P<cur>US\$|USD|\$|€|£)?\s*"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?)\s*"
    r"(?P<suf>%|percent\b|pct\b|trillion\b|billion\b|million\b|thousand\b|bn\b|mn\b|mm\b|[kKmMbBtT]\b)?",
    re.IGNORECASE,
)
_SCALE_WORDS = {"trillion": 1e12, "t": 1e12, "billion": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6, "mn": 1e6,
                "mm": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3}  # fmt: skip
_SHORT = {"t", "b", "m", "mm", "mn", "k", "bn"}
# the label and its own closing markup ("**Answer:** ") are consumed; the value's opening "**" is kept (bold signal)
_ANSWER_LABEL = re.compile(r"(?<![A-Za-z])(?:final\s+)?answer[*_\s]*[:：](?:[*_]+(?=\s|$))?\s*", re.IGNORECASE)
_ANSWER_IS = re.compile(
    r"\b(?:the\s+)?(?:final\s+)?answer\s+is\b(?:\s*[:：])?(?:[*_]+(?=\s|$))?\s*", re.IGNORECASE
)
_DECREASE = re.compile(
    r"\b(?:decreas\w*|fell|fall(?:s|en|ing)?|declin\w*|lower by|down|drop\w*|reduc\w*)\b", re.IGNORECASE
)
_NEGATION = {"not", "no", "never", "neither", "nor", "without", "isn", "wasn", "aren", "weren", "cannot", "except",
             "rather", "instead", "n t"}  # fmt: skip
# "(187,739)" is an accounting negative only where it is the value itself: the whole segment, after a label or
# "=", or after a word that introduces a value ("was (187,739)"); "the chart ($7,242) exceeds" is an aside
_VALUE_INTRO = re.compile(
    r"(?:^[\s>#•-]*|[:=：]\s*|\b(?:is|was|are|were|be|been|of|at|to|totals?|totall?ed|equals?|reached|came\s+to)\s+)$",
    re.IGNORECASE,
)
_MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?"
          r"|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")  # fmt: skip
_YEAR = r"(?:19|20)\d{2}"
# dates and period phrases whose numbers are not answer candidates: "2026-01-01", "March 2026", "Feb 4, 2026",
# "4 March", "Q3 2026", "H1 2026", "in 2026" (not applied when the gold itself is a year). A day followed by a word
# stays a number ("In March 7 runs failed")
_DATES = re.compile(
    rf"\b{_YEAR}-\d{{1,2}}(?:-\d{{1,2}})?\b"
    rf"|\b{_MONTH}(?:\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?![ \t]+(?!(?:and|to|through|until|or|at|in|on)\b)[A-Za-z]))?"
    rf"(?:,?\s+{_YEAR}\b)?"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}(?:,?\s+{_YEAR}\b)?"
    rf"|\b(?:Q[1-4]|H[12]|FY)\s*{_YEAR}\b"
    rf"|\b(?:[Ii]n|[Dd]uring|[Ss]ince|[Uu]ntil|[Tt]hrough|[Tt]hru)\s+{_YEAR}\b(?![.,]\d|\s*%)"
)
# a contrast or alternative in the segment: a bolded number is then not the answer by itself
_BOLD_CONTRAST = re.compile(
    r"\b(?:though|although|but|however|another|or|alternatively|whereas|instead|rather|not|never|reported|later|"
    r"versus|vs)\b|n't",
    re.IGNORECASE,
)
# a negation or contrast in the segment: a counted-noun number is then not the answer by itself
_COUNT_CONTRAST = re.compile(r"\b(?:not|never|instead\s+of|rather\s+than|reported|later)\b|n't", re.IGNORECASE)
# an alternative: blocks the counted-noun signal when another number follows it ("2 weeks, though the wiki says 10")
_COUNT_ALTERNATIVE = re.compile(r"\b(?:though|although|but|or|however)\b", re.IGNORECASE)
# a negator before the counted value: "There is no data on 5 runs", "Except for 5 runs, all passed"
_COUNT_NEGATOR = re.compile(r"\b(?:no|without|except)\b", re.IGNORECASE)
_LEAD_NEGATOR = re.compile(r"\b(?:no|without|except|not|never)\b|n't", re.IGNORECASE)
# a correction after the first sentence: the first sentence is not a commitment ("The count is 23. Actually, 22.")
_CORRECTION = re.compile(r"\b(?:however|actually|correction|wrong|instead)\b", re.IGNORECASE)
# a commitment to one value in the first sentence: "The count is 23", "The total was 5", "There were 21 runs"
_COMMIT = re.compile(
    r"(?:\b(?:count|total|answer|number|result|figure|sum)\b(?:\s+[\w-]+){0,6}?\s+"
    r"(?:is|was|are|were|equals?|comes\s+to|came\s+to)|\bthere\s+(?:is|are|was|were|had\s+been))\s*[:：]?\s*$",
    re.IGNORECASE,
)
_BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|__(?=\S)(.+?)(?<=\S)__")
_MARKUP = re.compile(r"[*_]")
# a heading or label line ("### Breakdown", "**Supporting details:**", "Details:") is not the answer sentence
_HEADING = re.compile(r"^(?:#{1,6}\s.*|(\*\*|__)[^*_]+\1\s*[:：]?|[*_]*\w[\w&/'-]*(?:\s+[\w&/'-]+){0,3}\s*[:：][*_]*)$")
_NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                 "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty")  # fmt: skip
# words that end a counted-noun phrase ("3 hours for runs" does not count runs)
_STOP = (r"(?:of|in|on|at|for|to|from|by|with|and|or|but|than|per|the|a|an|is|are|was|were|be|been|has|have|had|"
         r"that|which|who|each|across|over|under|between|during|since|after|before|out)")  # fmt: skip
# a number restating a total the count is taken from: "Of 12 runs, 3 failed", "out of the 12 runs", "among 12 runs"
_PARTITIVE = re.compile(
    r"(?:\bout\s+of|(?<!\btotal\s)\bof|\bamong(?:st)?|\bfrom)\s+(?:the\s+|these\s+|those\s+|all\s+)?$", re.IGNORECASE
)


def strip_citations(text: str) -> str:
    return _IDLIKE.sub(" ", _ANY_CITE.sub(" ", _CITE.sub(" ", text or "")))


def mask_dates(text: str) -> str:
    return _DATES.sub(" ", text)


def first_sentence(line: str) -> str:
    """First sentence of a line (abbreviations such as "Approx." and "U.S." do not end it)."""
    start, end = _sentences(line)[0]
    return line[start:end]


def is_heading(line: str) -> bool:
    """A markdown heading, a bold-only line or a short "Label:" line, with no number in it but dates and years."""
    s = line.strip()
    return bool(_HEADING.match(s)) and all(is_year(c["value"]) for c in extract_numbers(mask_dates(s)))


def lead_sentence(text: str) -> str:
    """First sentence of the first line with content (heading and label lines are skipped)."""
    for line in text.splitlines():
        line = line.strip()
        if re.search(r"\w", line) and not is_heading(line):
            return first_sentence(line)
    return ""


def labelled_answer(text: str) -> str | None:
    """The sentence after an `Answer:` label or "the answer is" (a label wins over everything else), else None."""
    m = _ANSWER_LABEL.search(text) or _ANSWER_IS.search(text)
    if not m:
        return None
    rest = text[m.end() :].split("\n", 1)[0].strip()
    return first_sentence(rest) if rest else None


def extract_numbers(text: str, *, short_scales: bool = True) -> list[dict]:
    """Numeric candidates in order: {value, mult, percent, currency, start, end}. `mult` is the stated scale, else 1.

    A number needs a left boundary (no letter, underscore, digit or dot before it), so `Q2`, `FY2016` and
    `tatqa_ee44` give none. `-` is a minus unless glued to a word (`2026-04`); `(1,234)` is negative where it is the
    value itself (see `_VALUE_INTRO`), not in an aside such as "the chart ($7,242) exceeds".
    """
    out = []
    text = text or ""
    for m in _NUM.finditer(text):
        suf = (m.group("suf") or "").lower()
        mult, pct = 1.0, suf in ("%", "percent", "pct")
        if suf in _SCALE_WORDS and (suf not in _SHORT or short_scales):
            mult = _SCALE_WORDS[suf]
        start = m.start("cur") if m.group("cur") else m.start("num")
        i = start - 1
        neg = i >= 0 and text[i] in "-−" and not (i > 0 and text[i - 1].isalnum())  # "2026-04" is not a minus
        raw = m.group("num")
        after = text[m.end() :].lstrip()
        if (
            not neg
            and i >= 0
            and text[i] == "("
            and after.startswith(")")
            and ("," in raw or "." in raw or m.group("cur"))
            and _VALUE_INTRO.search(_MARKUP.sub("", text[:i]))
        ):
            neg = True  # accounting negative
        v = float(raw.replace(",", ""))
        end = m.end("suf") if m.group("suf") else m.end("num")
        out.append({"value": -v if neg else v, "mult": mult, "percent": pct, "currency": bool(m.group("cur")),
                    "start": start, "end": end})  # fmt: skip
    return out


def _base(c: dict) -> float:
    return c["value"] * c["mult"]


def _close(a: float, b: float, tol: float) -> bool:
    return math.isclose(a, b, rel_tol=tol, abs_tol=1e-9)


def _same(a: dict, b: dict, tol: float) -> bool:
    return _close(_base(a), _base(b), max(tol, 1e-6)) or _close(a["value"], b["value"], max(tol, 1e-6))


def distinct(cands: list[dict], tol: float) -> list[dict]:
    out: list[dict] = []
    for c in cands:
        if not any(_same(c, o, tol) for o in out):
            out.append(c)
    return out


def candidate_matches(c: dict, value: float, unit: str, tol: float, settings: dict) -> bool:
    scale = float(settings.get("unit_scales", {}).get(unit, 1))
    base = value * scale
    v, mult = c["value"], c["mult"]
    if mult != 1.0:
        return _close(v * mult, base, tol) or _close(v, value, tol)  # "273 million" for a gold already in millions
    return _close(v, value, tol) or (scale != 1 and _close(v, base, tol))


def number_matches(cands: list[dict], value: float, unit: str, tol: float, settings: dict) -> bool:
    return any(candidate_matches(c, value, unit, tol, settings) for c in cands)


def _question_values(question: str) -> list[dict]:
    return extract_numbers(strip_citations(question))


def is_count(gold_answer: dict, settings: dict) -> bool:
    """A count gold: an integer with zero tolerance and a unit naming the counted thing ("runs", "expense lines")
    that is not money or a percentage."""
    unit = gold_answer.get("unit") or ""
    v = float(gold_answer["value"])
    return (bool(unit.strip()) and v.is_integer() and not float(gold_answer.get("rel_tol", 0) or 0)
            and unit not in settings.get("money_units", []) and unit not in settings.get("percent_units", []))  # fmt: skip


def is_year(value: float) -> bool:
    return float(value).is_integer() and 1900 <= value <= 2100


def _bare_year(c: dict) -> bool:
    return is_year(c["value"]) and not c["currency"] and not c["percent"] and c["mult"] == 1


def noun_pattern(unit: str) -> str:
    """Singular and plural of the unit's head noun: "expense lines" -> line|lines."""
    head = unit.split()[-1].lower()
    forms = {head}
    if head.endswith("ies"):
        forms.add(head[:-3] + "y")
    elif head.endswith(("ses", "xes", "ches", "shes")):
        forms.add(head[:-2])
    elif head.endswith("s") and not head.endswith("ss"):
        forms.add(head[:-1])
    elif head.endswith("y"):
        forms.add(head[:-1] + "ies")
    else:
        forms |= {head + "s", head + "es"}
    return "(?:" + "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True)) + ")"


@dataclasses.dataclass
class _Ctx:
    """How candidates are read for one gold: question values to drop, short scales, count-gold reading."""

    qvals: list[dict]
    short: bool
    tol: float
    counted: re.Pattern | None = None  # the counted noun after a number (count golds only)
    words: re.Pattern | None = None  # spelled-out numbers (count golds only)
    word_values: dict[str, int] = dataclasses.field(default_factory=dict)
    units: re.Pattern | None = None  # explicit units after a number ("512 GPU-hours"): not a competing count
    unit_dim: dict[str, str] = dataclasses.field(default_factory=dict)  # unit word (lower) -> dimension
    gold_dim: str | None = None  # the gold unit's dimension ("weeks" -> time)
    gold_explicit: bool = False  # the gold unit is itself an explicit unit: every unit-bearing value competes

    def numbers(self, text: str) -> list[dict]:
        found = extract_numbers(text, short_scales=self.short)
        return [c for c in found if not any(_same(c, q, 1e-9) for q in self.qvals)]

    def counts_noun(self, text: str, c: dict) -> bool:
        """The number modifies the counted noun ("21 completed runs", "7 of these lines", "Two recorded runs") and
        is not a total the count is taken from ("Of 12 runs, 3 failed")."""
        whole = float(c["value"]).is_integer()
        if self.counted is None or c["currency"] or c["percent"] or c["mult"] != 1 or not whole:
            return False
        if _PARTITIVE.search(_MARKUP.sub("", text[: c["start"]])):
            return False
        return bool(self.counted.match(_MARKUP.sub("", text[c["end"] :])))

    def word_numbers(self, text: str, *, at_start: bool) -> list[dict]:
        """Spelled-out counts, only at the start of the segment (when `at_start`) or right before the counted noun."""
        if self.words is None:
            return []
        out = []
        for m in self.words.finditer(text):
            c = {"value": float(self.word_values[" ".join(m.group(0).lower().split())]), "mult": 1.0,
                 "percent": False, "currency": False, "start": m.start(), "end": m.end(), "word": True}  # fmt: skip
            first = at_start and not re.search(r"\w", text[: m.start()])
            if (first or self.counts_noun(text, c)) and not any(_same(c, q, 1e-9) for q in self.qvals):
                out.append(c)
        return out

    def other_unit(self, text: str, c: dict) -> bool:
        """The number does not compete with the counted value: a date/year, or a unit of its own (money, %, scale,
        "GPU-hours") of another dimension than the gold's. When the gold unit is itself an explicit unit ("weeks"),
        every unit-bearing value competes ("10 days" for a gold "2 weeks")."""
        if _bare_year(c):
            return True
        if c["currency"]:
            return not self.gold_explicit and self.gold_dim != "money"
        if c["percent"] or c["mult"] != 1:
            return not self.gold_explicit
        m = self.units.match(_MARKUP.sub("", text[c["end"] :])) if self.units is not None else None
        if not m:
            return False
        dim = self.unit_dim.get(m.group(1).lower())
        return not self.gold_explicit and not (dim is not None and dim == self.gold_dim)

    def counted_in(self, text: str) -> list[dict]:
        cands = self.numbers(text) + self.word_numbers(text, at_start=False)
        return [c for c in cands if self.counts_noun(text, c)]


def make_ctx(gold_answer: dict, settings: dict, qvals: list[dict], tol: float, short: bool) -> _Ctx:
    ctx = _Ctx(qvals=qvals, short=short, tol=tol)
    units = settings.get("explicit_units") or []
    if units:
        alts = "|".join(re.escape(u) for u in sorted(units, key=len, reverse=True))
        ctx.units = re.compile(rf"\s*({alts})(?![\w-])", re.IGNORECASE)
    for dim, words in (settings.get("unit_dimensions") or {}).items():
        ctx.unit_dim.update({str(w).lower(): str(dim) for w in words})
    gunit = str(gold_answer.get("unit") or "").strip()
    if gunit:
        head = gunit.split()[-1].lower()
        ctx.gold_dim = "money" if gunit in settings.get("money_units", []) else (
            ctx.unit_dim.get(gunit.lower()) or ctx.unit_dim.get(head))  # fmt: skip
        ctx.gold_explicit = any(u.lower() in (gunit.lower(), head) for u in units)
    if is_count(gold_answer, settings):
        noun = noun_pattern(gold_answer["unit"])
        ctx.counted = re.compile(
            rf"\s*(?:of\s+(?:the|these|those)\s+(?:\d[\d,]*\s+)?)?(?:(?!{_STOP}(?![\w-]))[A-Za-z][\w-]*\s+){{0,2}}{noun}\b",
            re.IGNORECASE,
        )
        nw = settings.get("number_words") or {}
        ctx.word_values = {w: i for i, w in enumerate(_NUMBER_WORDS[: int(nw.get("max", 20)) + 1])}
        if nw.get("dozen"):
            ctx.word_values["a dozen"] = 12
        if ctx.word_values:
            alts = sorted(ctx.word_values, key=len, reverse=True)
            ctx.words = re.compile(r"\b(?:" + "|".join(a.replace(" ", r"\s+") for a in alts) + r")\b", re.IGNORECASE)
    return ctx


def _segment(text: str, ctx: _Ctx, *, at_start: bool) -> tuple[list[dict], bool, str | None]:
    """(candidates, ambiguous, signal) of one answer segment; when in doubt, ambiguous (the judge decides).

    * bold: two or more distinct bolded values are ambiguous; exactly one (a bare year does not count) is the answer
      unless the segment has a contrast or alternative ("though", "but", "or", "another", "not", ...); then it is
      read as plain text.
    * counted noun (count golds): one distinct value modifying the counted noun is the answer only when every other
      number of the segment is a date/year or carries its own explicit unit, and there is no negation or contrast
      ("not", "instead of", "rather than", "reported", "later").
    * else the first number, ambiguous when there are several distinct values."""
    cands = sorted(ctx.numbers(text) + ctx.word_numbers(text, at_start=at_start), key=lambda c: c["start"])
    if not cands:
        return [], False, None
    general = (cands[:1], len(distinct(cands, ctx.tol)) > 1, None)
    spans = [m.span() for m in _BOLD.finditer(text)]
    bold = [c for c in cands if not _bare_year(c) and any(s <= c["start"] and c["end"] <= e for s, e in spans)]
    if len(distinct(bold, ctx.tol)) > 1:
        return bold[:1], True, "bold"
    if bold and not _BOLD_CONTRAST.search(text):
        return bold[:1], False, "bold"
    # a contrasted bold number is read as if it were not bold: only the counted-noun rule below may resolve it
    counted = [c for c in cands if ctx.counts_noun(text, c)]
    if counted and len(distinct(counted, ctx.tol)) == 1 and not _count_contrasted(text, cands, counted[0]):
        others = [c for c in cands if not any(c is k for k in counted) and not _same(c, counted[0], ctx.tol)]
        if all(ctx.other_unit(text, c) for c in others):
            return counted[:1], False, "counted_noun"
    if ctx.counted is not None and not general[1] and _LEAD_NEGATOR.search(text[: cands[0]["start"]]):
        return cands[:1], True, None  # "There is no data on 5 runs", "Except for 5 runs": not a committed count
    return general


def _count_contrasted(text: str, cands: list[dict], c: dict) -> bool:
    """A negation or contrast anywhere ("not", "instead of", ...), an alternative ("though", "but", "or") followed by
    another number, or a negator ("no", "without", "except") before the counted value."""
    if _COUNT_CONTRAST.search(text) or _COUNT_NEGATOR.search(text[: c["start"]]):
        return True
    return any(any(o["start"] > m.end() for o in cands) for m in _COUNT_ALTERNATIVE.finditer(text))


def committed(text: str, c: dict) -> bool:
    """The segment commits to the value: "The count is 23", "There were 21 runs"."""
    return bool(_COMMIT.search(_MARKUP.sub("", text[: c["start"]])))


def answer_text(answer: str, dates: bool) -> str:
    clean = strip_citations(answer)
    return mask_dates(clean) if dates else clean


def select_candidates(
    answer: str, question: str, tol: float, short: bool, *, gold_answer: dict | None = None,
    settings: dict | None = None,
) -> tuple[list[dict], str, bool, str | None]:  # fmt: skip
    """(candidates to score, where they came from, ambiguous, signal). The first candidate decides unless the answer
    is ambiguous: a labelled answer sentence wins; else the lead sentence; the body is used only when the lead has
    no number. Within a segment a single bolded number, then (count golds) a number modifying the counted noun, is
    the answer. For a count gold whose lead has neither, counted-noun numbers of the body join the lead's (several
    values: the judge decides). Numbers of the question (years, counts), of citation tokens and of dates ("March
    2026", "Q3 2026"; unless the gold is a year) are dropped (unless that would leave none)."""
    settings = settings or {}
    gold_answer = gold_answer or {"value": float("nan"), "unit": ""}
    dates = not is_year(float(gold_answer["value"]))

    def pick(qvals: list[dict], clean: str) -> tuple[list[dict], str, bool, str | None]:
        ctx = make_ctx(gold_answer, settings, qvals, tol, short)
        seg = labelled_answer(clean)
        if seg is not None:
            cands, amb, sig = _segment(seg, ctx, at_start=True)
            if cands:
                return cands, "label", amb, sig
        lead = lead_sentence(clean)
        cands, amb, sig = _segment(lead, ctx, at_start=True)
        if cands:
            rest = clean[clean.find(lead) + len(lead) :] if lead in clean else ""
            if ctx.counted is not None and not amb and _CORRECTION.search(rest):
                # a correction marker after the lead ("Actually, ...", "that's wrong"): no lead signal holds, and every
                # other value of the rest competes
                extra = ctx.counted_in(clean) + ctx.numbers(rest) + ctx.word_numbers(rest, at_start=False)
                return cands, "lead+correction", len(distinct(cands + extra, tol)) > 1, None
            if ctx.counted is not None and sig is None and not amb and committed(lead, cands[0]):
                return cands, "lead", False, "committed"  # later sentences' numbers do not make it ambiguous
            if ctx.counted is not None and sig is None and not amb:
                extra = ctx.counted_in(clean)
                if extra:
                    return cands, "lead+body_count", len(distinct(cands + extra, tol)) > 1, None
            return cands, "lead", amb, sig
        found = ctx.numbers(clean) + ctx.word_numbers(clean, at_start=False)
        body = distinct(sorted(found, key=lambda c: c["start"]), tol)
        return body[:1], "body", len(body) > 1, None

    qvals = _question_values(question)
    for clean in [answer_text(answer, dates)] + ([answer_text(answer, False)] if dates else []):
        chosen = pick(qvals, clean)
        if not chosen[0]:
            chosen = pick([], clean)  # the answer only restates a number of the question: keep it
        if chosen[0]:
            return chosen
    return chosen


def lead_asserts_absence(answer: str, settings: dict) -> bool:
    """The answer's lead says the asked item does not exist ("does not exist", "no such", "not found in")."""
    lead = lead_sentence(strip_citations(answer)).lower()
    return any(p.lower() in lead for p in settings.get("absence_phrases", []))


def absence_unflagged(rec: dict, settings: dict) -> bool:
    """An answer (not an abstention, not an error) whose lead asserts that the asked item does not exist: the
    system's abstention flag missed it. Reported, never used for correctness."""
    return not rec.get("abstained") and not rec.get("error") and lead_asserts_absence(str(rec.get("answer") or ""),
                                                                                        settings)  # fmt: skip


def reading_tolerance(gold: dict, settings: dict) -> bool:
    """The gold's `rel_tol` is a reading tolerance: the gold record itself carries the wide chart-reading tolerance
    (`rel_tol` >= `reading_tolerance_min_rel_tol`, the generator's CHART_REL_TOL) and its value is read off an image
    (an evidence file with a suffix of `reading_tolerance_evidence`: a chart whose label shows whole dollars). Both
    must hold: an image among the evidence of a gold with an ordinary tolerance does not widen it. Such a gold keeps
    its own tolerance on the primary score; the strict money tolerance applies to every other money gold."""
    suffixes = tuple(str(s).lower() for s in settings.get("reading_tolerance_evidence") or ())
    floor = settings.get("reading_tolerance_min_rel_tol")
    tol = float(gold.get("answer", {}).get("rel_tol", 0) or 0)
    if not suffixes or floor is None or tol < float(floor):
        return False
    return any(str(e.get("file", "")).lower().endswith(suffixes)
               for e in gold.get("evidence") or [] if isinstance(e, dict))  # fmt: skip


def primary_tolerance(gold: dict, settings: dict) -> tuple[float, bool, bool]:
    """(relative tolerance of the primary score, money gold, reading tolerance) for a number gold: the gold's
    `rel_tol`, tightened to `strict_money_rel_tol` for a money gold unless the gold carries a reading tolerance. The
    deterministic path and the judge's reference use this same value."""
    a = gold["answer"]
    tol = float(a.get("rel_tol", 0) or 0)
    money = (a.get("unit") or "") in settings.get("money_units", [])
    reading = money and reading_tolerance(gold, settings)
    strict = min(tol, float(settings["strict_money_rel_tol"])) if money and not reading else tol
    return strict, money, reading


def score_number(answer: str, gold: dict, settings: dict, question: str = "") -> dict:
    a = gold["answer"]
    unit = a.get("unit") or ""
    tol = float(a.get("rel_tol", 0) or 0)
    short = unit in settings.get("short_scale_units", [""])
    chosen, where, ambiguous, signal = select_candidates(answer, question, tol, short, gold_answer=a,
                                                         settings=settings)  # fmt: skip
    value0 = float(a["value"])
    dates = not is_year(value0)
    qvals = _question_values(question)
    if any(candidate_matches(q, value0, unit, tol, settings) for q in qvals):
        # the gold value is itself a number of the question ("2023 or 2024?" -> 2024): when the first number of the
        # answer sentence restates it, that number is the candidate (the filter would have dropped it)
        clean = answer_text(answer, dates)
        raw = extract_numbers(labelled_answer(clean) or lead_sentence(clean), short_scales=short)
        if raw and any(_same(raw[0], q, 1e-9) for q in qvals):
            chosen, where, ambiguous, signal = raw[:1], "question-restated", False, None
    strict, money, reading = primary_tolerance(gold, settings)
    value = float(a["value"])
    rec: dict[str, Any] = {"money": money, "candidates": [_base(c) for c in chosen], "matched_in": where,
                           "ambiguous": ambiguous, "method": "number", "signal": signal, "sign_by_wording": False,
                           "percent_as_fraction": False, "reading_tolerance": reading}  # fmt: skip
    if ambiguous:
        return {**rec, "correct": None, "correct_secondary": None, "method": "number_ambiguous"}

    def hit(t: float) -> bool:
        return number_matches(chosen, value, unit, t, settings)

    ok, ok2 = hit(strict), hit(tol)
    abs_tol = float(a.get("abs_tol", 0) or 0)  # set only by benchmarks that compare rounded values (DataBench)
    if abs_tol and not ok2 and any(abs(_base(c) - value) <= abs_tol + 1e-12 for c in chosen):
        ok, ok2 = True, True
    if unit in settings.get("percent_units", []) and not ok2 and chosen and not chosen[0]["percent"]:
        c = chosen[0]
        if abs(c["value"]) <= 1 and (_close(c["value"] * 100, value, strict) or _close(c["value"] * 100, value, tol)):
            ok, ok2 = _close(c["value"] * 100, value, strict), True
            rec["percent_as_fraction"] = True
    if value < 0 and not ok2 and chosen and chosen[0]["value"] > 0:
        clean = answer_text(answer, dates)
        seg = labelled_answer(clean) or lead_sentence(clean)
        flipped = [{**chosen[0], "value": -chosen[0]["value"]}]
        if _DECREASE.search(seg) and number_matches(flipped, value, unit, tol, settings):
            ok, ok2 = number_matches(flipped, value, unit, strict, settings), True
            rec["sign_by_wording"] = True
    return {**rec, "correct": ok, "correct_secondary": ok2}


# ---------------------------------------------------------------------------------------------- text / list
def norm_text(s: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", _CITE.sub(" ", s or "").lower()).split())


def contains_phrase(answer: str, phrase: str) -> bool:
    p = norm_text(phrase)
    return bool(p) and f" {p} " in f" {norm_text(answer)} "


def negated_match(answer: str, phrase: str, window: int = 4) -> bool:
    """True when a negation word is within `window` tokens before (or 2 after) an occurrence of `phrase`."""
    toks, p = norm_text(answer).split(), norm_text(phrase).split()
    for i in range(len(toks) - len(p) + 1):
        if toks[i : i + len(p)] == p:
            near = toks[max(0, i - window) : i] + toks[i + len(p) : i + len(p) + 2]
            if any(t in _NEGATION for t in near):
                return True
    return False


_ID_ITEM = re.compile(r"^[A-Za-z]{1,6}-\d+$")


def _judged(g: dict, settings: dict, method: str, extra: dict | None = None) -> dict:
    """Result record from a judge grade; an unusable judge reply is excluded, not wrong."""
    if g["score"] is None:
        return {"correct": None, "correct_secondary": None, "score": None, "judge_unusable": True, "method": method,
                **(extra or {})}  # fmt: skip
    ok = g["score"] == 1.0 or (g["score"] == 0.5 and bool(settings.get("partial_counts_as_correct", False)))
    return {"correct": ok, "correct_secondary": ok, "score": g["score"], "method": method,
            "judge_reason": g["reason"], **(extra or {})}  # fmt: skip


def score_text(answer: str, gold: dict, question: str, judge: Any, settings: dict | None = None) -> dict:
    """Containment counts only for a short answer (<= `text_match_max_tokens` tokens) with no negation near the
    match; anything else goes to the judge."""
    settings = settings or {}
    a = gold["answer"]
    limit = int(settings.get("text_match_max_tokens", 12))
    short = len(norm_text(answer).split()) <= limit
    for v in [a["value"], *a.get("aliases", [])]:
        if short and contains_phrase(answer, str(v)) and not negated_match(answer, str(v)):
            return {"correct": True, "correct_secondary": True, "score": 1.0, "method": "text_match"}
    if judge is None:
        return {"correct": False, "correct_secondary": False, "score": 0.0, "method": "text_nojudge", "needs_judge": True}
    return _judged(judge.grade_answer(question, judge_reference(a), answer), settings, "text_judge")


def judge_reference(a: dict) -> str:
    """The reference the judge sees for a text answer: the value, then the other accepted answers (a tie between
    labels, the other spellings of a date), so an answer naming any of them is graded against the whole gold."""
    aliases = [str(x) for x in a.get("aliases", []) if str(x).strip()]
    return str(a["value"]) + (f" (also accepted: {'; '.join(aliases)})" if aliases else "")


COMMITTED_LIST_RULE = (
    "Grade only the list the answer gives as its final answer. Items it mentions only as supporting detail (a table "
    "of nearby values, a comparison, an explanation) are not part of that list and do not count as extra items."
)


# ---------------------------------------------------------------------------------------------- committed list
_LIST_ITEM = re.compile(r"^\s*(?:[-*•+]|\d{1,3}[.)])\s+")
_TABLE_ROW = re.compile(r"^\s*\|")
_TABLE_RULE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-*:?\s*$")
_HYPHENS = str.maketrans({"‐": "-", "‑": "-", "‒": "-"})  # hyphen, non-breaking hyphen, figure dash
_TRAILING_MARKUP = re.compile(r"[\s*_`]+$")


def _blank(line: str) -> bool:
    return not re.search(r"\w", line)


def _is_item(line: str) -> bool:
    return bool(_LIST_ITEM.match(line))


def _is_row(line: str) -> bool:
    return bool(_TABLE_ROW.match(line))


def _intro(line: str) -> bool:
    """The line ends with a colon (markup aside): it introduces what follows ("The runs are:", "**Runs:**")."""
    return _TRAILING_MARKUP.sub("", line).endswith((":", "："))


def _row_cell(row: str, has_items: Callable[[str], bool]) -> str:
    """The first cell of a table row that names an item (the row's key column), else ""."""
    return next((c for c in row.strip().strip("|").split("|") if has_items(c)), "")


def _block_at(lines: list[str], i: int, has_items: Callable[[str], bool]) -> tuple[list[str], int]:
    """The bullet/numbered list or table starting at line `i` (blank lines before it skipped): (its item texts, the
    index after it). A list runs over its items, their indented continuation lines and blank lines between items; a
    table over its rows (the header and rule rows name no items). Nothing at `i`: ([], i)."""
    while i < len(lines) and _blank(lines[i]):
        i += 1
    out: list[str] = []
    if i < len(lines) and _is_row(lines[i]):
        while i < len(lines) and _is_row(lines[i]):
            if not _TABLE_RULE.match(lines[i]):
                out.append(_row_cell(lines[i], has_items))
            i += 1
        return out, i
    while i < len(lines):
        line = lines[i]
        if _is_item(line):
            out.append(line)
        elif _blank(line):
            j = i
            while j < len(lines) and _blank(lines[j]):
                j += 1
            if j >= len(lines) or not _is_item(lines[j]):
                break
        elif line[:1].isspace() and out:
            out[-1] += " " + line.strip()  # an indented continuation of the item
        else:
            break
        i += 1
    return out, i


def _leading_lists(lines: list[str], i: int, has_items: Callable[[str], bool]) -> list[str]:
    """An answer that opens with a list or table: the items of that list and of the lists right after it that are
    only separated by headings or short intro lines naming no items ("**Jan-Feb runs:**")."""
    items: list[str] = []
    while i < len(lines):
        block, j = _block_at(lines, i, has_items)
        if block:
            items += block
            i = j
            continue
        line = lines[i]
        if _blank(line) or ((is_heading(line) or _intro(line)) and not has_items(line)):
            i += 1
            continue
        break
    return items


# a sentence that sets items apart from the answer ("EXP-0038 and EXP-0042 fell below the cap", "the remaining ...")
_EXCLUDING = re.compile(
    r"\b(?:not|no|none|never|neither|nor|below|under|within|remaining|other|others|rest|except|excluding|excluded|"
    r"outside|fell|fall|falls|ineligible|exempt)\b|n't",
    re.IGNORECASE,
)


def _heading_list(lines: list[str], j: int, has_items: Callable[[str], bool]) -> str:
    """The list or table after the paragraph ending at `j` when only blank lines and headings naming no items
    ("**Runs:**", "### Over the cap") sit between them; "" otherwise."""
    k, headings = j, 0
    while k < len(lines) and (_blank(lines[k]) or (is_heading(lines[k].strip()) and not has_items(lines[k]))):
        headings += not _blank(lines[k])
        k += 1
    if not headings:
        return ""
    block = _block_at(lines, k, has_items)[0]
    return "\n".join(block) if any(has_items(x) for x in block) else ""


def _committed_from(lines: list[str], has_items: Callable[[str], bool]) -> tuple[str, str] | None:
    """The committed answer of `lines` read from their first content: (segment, scope) or None.

    * the first content (headings skipped) is a list or table: its items (scope `leading_list`);
    * else the lead paragraph (lines up to a blank line, a list or a table). Its first sentence when it names items
      (`lead`; with the list right after it when that sentence ends with a colon, and with the paragraph's second
      sentence when that one names items too and does not set them apart, e.g. "... and R-2. R-3 also qualifies."),
      else, when the paragraph ends with a colon, the list or table right after it (`list_after_lead`); else the
      first sentence of the paragraph that names items (`lead_paragraph`); else a list or table right after the
      paragraph (`list_after_lead`); else a list or table after headings that follow the paragraph
      (`heading_list`: "Two runs qualify.\n\n**Runs:**\n- R-1\n- R-2")."""
    i = 0
    while i < len(lines) and (_blank(lines[i]) or is_heading(lines[i].strip())):
        i += 1
    if i >= len(lines):
        return None
    if _is_item(lines[i]) or _is_row(lines[i]):
        items = _leading_lists(lines, i, has_items)
        return ("\n".join(items), "leading_list") if any(has_items(x) for x in items) else None
    j = i
    while j < len(lines) and not _blank(lines[j]) and not _is_item(lines[j]) and not _is_row(lines[j]):
        j += 1
    para = " ".join(ln.strip() for ln in lines[i:j])
    sentences = [para[s:e] for s, e in _sentences(para)] or [para]
    after = _block_at(lines, j, has_items)[0]
    after_text = "\n".join(after) if any(has_items(x) for x in after) else ""
    if has_items(sentences[0]):
        seg = sentences[0]
        if len(sentences) > 1 and has_items(sentences[1]) and not _EXCLUDING.search(sentences[1]):
            seg += " " + sentences[1]  # the list goes on in the second sentence
        if _intro(sentences[0]) and after_text:
            return seg + "\n" + after_text, "lead"
        return seg, "lead"
    if _intro(para) and after_text:
        return after_text, "list_after_lead"
    named = next((s for s in sentences if has_items(s)), None)
    if named is not None:
        return named, "lead_paragraph"
    if after_text:
        return after_text, "list_after_lead"
    headed = _heading_list(lines, j, has_items)
    if headed:
        return headed, "heading_list"
    return None


def committed_segment(text: str, has_items: Callable[[str], bool]) -> tuple[str, str]:
    """The part of an answer that commits to its list, as (segment, scope), for any system's style: a labelled answer
    ("Answer:", "Direct answer:", "the answer is", read from the label on: scope `label`); else the lead sentence, or
    the list or table that the lead introduces (see `_committed_from`). Items named elsewhere (supporting details, a
    table of nearby values, "the remaining ... fall below the cap") are not part of the commitment. When none of these
    names an item, the whole text (scope `whole`): the scoring then reads every item as before."""
    m = _ANSWER_LABEL.search(text) or _ANSWER_IS.search(text)
    if m:
        got = _committed_from(text[m.end() :].splitlines(), has_items)
        if got is not None:
            return got[0], "label"
    got = _committed_from(text.splitlines(), has_items)
    return got if got is not None else (text, "whole")


def score_list(answer: str, gold: dict, question: str, judge: Any, settings: dict | None = None) -> dict:
    settings = settings or {}
    items = [str(x) for x in gold["answer"]["value"]]
    recall_hits = [i for i in items if contains_phrase(answer, i)]
    recall = len(recall_hits) / len(items) if items else 1.0
    out: dict[str, Any] = {"recall": recall, "precision": None}
    if items and all(_ID_ITEM.match(i) for i in items):
        # id lists: the ids of the committed answer (lead or labelled sentence, or the list it introduces)
        prefixes = {i.split("-")[0].upper() for i in items}

        def ids(s: str) -> set[str]:
            return {m.group(0).upper() for m in _IDLIKE.finditer(s) if m.group(0).split("-")[0].upper() in prefixes}

        segment, scope = committed_segment(_CITE.sub(" ", (answer or "").translate(_HYPHENS)), lambda s: bool(ids(s)))
        found = ids(segment)
        gold_set = {i.upper() for i in items}
        out["recall"] = len(found & gold_set) / len(gold_set)
        out["precision"] = len(found & gold_set) / len(found) if found else 0.0
        ok = found == gold_set
        return {**out, "correct": ok, "correct_secondary": ok, "score": 1.0 if ok else 0.0, "method": "list_set",
                "list_scope": scope, "list_found": sorted(found)}  # fmt: skip
    if judge is None:
        ok = recall == 1.0
        return {**out, "correct": ok, "correct_secondary": ok, "score": 1.0 if ok else 0.0, "method": "list_nojudge",
                "needs_judge": not ok}  # fmt: skip
    rules = COMMITTED_LIST_RULE if gold["answer"].get("committed_list") else ""
    g = judge.grade_answer(question, "exactly these items (no more, no fewer): " + "; ".join(items), answer, rules)
    return _judged(g, settings, "list_judge", out)


def score_abstain(out: dict, gold: dict, question: str, judge: Any) -> dict:
    reason = gold["answer"].get("reason")
    abstained = bool(out.get("abstained"))
    rec: dict[str, Any] = {"gold_reason": reason, "reason_match": (out.get("abstain_reason") == reason) if abstained
                           else None, "method": "abstain"}  # fmt: skip
    ok = abstained
    if not ok and reason == "conflict" and judge is None and out.get("answer"):
        rec["needs_judge"] = True  # the conflict ruling: a flagged conflict counts, and only the judge can tell
    if not ok and reason == "conflict" and judge is not None and out.get("answer"):
        j = judge.flags_conflict(question, str(gold.get("note", "")), out["answer"])
        rec["method"] = "conflict_judge"
        if j["ok"] is None:
            return {**rec, "correct": None, "correct_secondary": None, "score": None, "judge_unusable": True}
        rec["conflict_flagged"] = j["ok"]
        ok = bool(j["ok"])
    return {**rec, "correct": ok, "correct_secondary": ok, "score": 1.0 if ok else 0.0}


def score_answer(out: dict, gold: dict, settings: dict, judge: Any = None) -> dict:
    """Correctness of one result against its gold. Errors and abstentions on answerable questions are wrong.
    `correct` None with `judge_unusable` means the judge failed: excluded from accuracy, counted in the report."""
    question, answer = str(out.get("question", "")), str(out.get("answer") or "")
    gtype = gold["answer"]["type"]
    if out.get("error"):
        return {"correct": False, "correct_secondary": False, "score": 0.0, "method": "error"}
    if gtype == "abstain":
        return score_abstain(out, gold, question, judge)
    if out.get("abstained"):
        return {"correct": False, "correct_secondary": False, "score": 0.0, "method": "abstained_on_answerable"}
    if (gold["answer"].get("reward") or {}).get("scorer") == "officeqa":
        # OfficeQA sets: the benchmark's own reward.py (ported in eval/bench/officeqa_reward.py), no judge
        from eval.bench.officeqa import score as officeqa_score

        return officeqa_score(answer, gold)
    if gtype == "number":
        r = score_number(answer, gold, settings, question)
        if r["ambiguous"]:  # hedging between values or several candidates: the judge decides (several values = 0)
            ref_secondary, ref_primary = number_references(gold, settings)
            if judge is None:
                return {**r, "correct": False, "correct_secondary": False, "score": 0.0,
                        "method": "number_ambiguous_nojudge", "needs_judge": True}  # fmt: skip
            # the reference states the tolerance of the score it decides: the primary score uses the primary
            # tolerance (as the deterministic path does), the secondary the gold's own tolerance
            g2 = judge.grade_answer(question, ref_secondary, answer, rules=AMBIGUOUS_RULE)
            g1 = g2 if ref_primary == ref_secondary else judge.grade_answer(question, ref_primary, answer,
                                                                             rules=AMBIGUOUS_RULE)  # fmt: skip
            res = _judged(g1, settings, "number_ambiguous", {k: v for k, v in r.items() if k not in ("correct",
                          "correct_secondary", "method")})  # fmt: skip
            if g1 is not g2:
                res["correct_secondary"] = _judged(g2, settings, "number_ambiguous")["correct_secondary"]
            return res
        return {**r, "score": 1.0 if r["correct"] else 0.0}
    if gtype == "text":
        return score_text(answer, gold, question, judge, settings)
    if gtype == "list":
        return score_list(answer, gold, question, judge, settings)
    raise ValueError(f"unknown gold answer type {gtype!r} for {gold.get('id')}")


def number_references(gold: dict, settings: dict) -> tuple[str, str]:
    """(secondary, primary) reference the judge sees for an ambiguous number answer: the value, its unit and the
    tolerance of that score (the gold's `rel_tol`; the primary tolerance of `primary_tolerance`). The two are the same
    text unless the strict money tolerance applies."""
    a = gold["answer"]

    def ref(tol: Any) -> str:
        return f"{a['value']} {a.get('unit') or ''} (relative tolerance {tol})".strip()

    gold_tol = a.get("rel_tol", 0)
    primary = primary_tolerance(gold, settings)[0]
    same = math.isclose(primary, float(gold_tol or 0), rel_tol=0, abs_tol=1e-15)
    return ref(gold_tol), ref(gold_tol if same else primary)


AMBIGUOUS_RULE = (
    "Several candidate values, or hedging between values, = 0. Ignore length and verbosity; grade only the final "
    "value the answer commits to."
)


# ---------------------------------------------------------------------------------------------- process metrics
def index_dir(manifest: dict, system: str, rep: int, corpus: str, index_root: Path, config: Config) -> Path:
    """The index a result was answered from: the run manifest's `systems_info["<system>/<rep>"].indexes[corpus]`
    (what the runner used), else the shared helper's `<index_root>/<corpus>@<ingest fingerprint>`."""
    info = (manifest.get("systems_info") or {}).get(f"{system}/{rep}") or {}
    path = (info.get("indexes") or {}).get(corpus)
    return Path(path) if path else index_dir_for(index_root, corpus, config)


class StoreCache:
    """Opens each index directory once; a missing index is a None store (evidence then stays unresolvable)."""

    def __init__(self) -> None:
        self._stores: dict[Path, Store | None] = {}

    def get(self, path: Path) -> Store | None:
        if path not in self._stores:
            try:
                self._stores[path] = Store.open(path, migrate=False)  # read only: never migrate another run's index
            except Exception:  # noqa: BLE001 - no index: report unresolvable instead of failing the scoring
                self._stores[path] = None
        return self._stores[path]


def files_for_ids(store: Store | None, ids: list[str]) -> set[str]:
    files: set[str] = set()
    if store is None:
        return files
    for i in ids:
        try:
            ev = store.resolve(i)
            if ev.source_id:
                files.add(store.get_source(ev.source_id).relpath)
            for table in (ev.data or {}).get("lineage_counts", {}) if ev.kind == "sql" else []:
                files.add(store.get_source(store._get_table(table).source_id).relpath)
        except Exception:  # noqa: BLE001, S112
            continue
    return files


def result_ids(rec: dict) -> list[str]:
    ids: list[str] = list(rec.get("evidence_ids") or [])
    for s in rec.get("steps") or []:
        ids += s.get("evidence_ids") or []
    for n in (rec.get("plan") or {}).get("nodes", []):
        ids += n.get("evidence_ids") or []
    return list(dict.fromkeys(ids))


def context_map(rec: dict) -> dict[str, dict]:
    """The system's saved context: id -> {"text", "file"}. Reads `evidence` (OmniRAG: id -> text; BM25: P-id -> {id,
    file, text}) and `evidence_texts` (RAGFlow); values are a string or a dict with `text`."""
    out: dict[str, dict] = {}
    for key in ("evidence", "evidence_texts"):
        src = rec.get(key)
        if not isinstance(src, dict):
            continue
        for k, v in src.items():
            if isinstance(v, dict):
                out[str(k)] = {
                    "text": str(v.get("text") or ""),
                    "file": v.get("file") or v.get("relpath") or v.get("doc"),
                }
            elif isinstance(v, str):
                out[str(k)] = {"text": v, "file": None}
    return out


def uses_omnirag_store(rec: dict) -> bool:
    return str(rec.get("system", "")).startswith("omnirag")


def context_captured(rec: dict) -> bool:
    """False when the system says it did not return the context of this answer (RAGFlow agentic mode returns only the
    cited chunks, so an answer citing nothing has no saved context): its file recall and context-grounded rate are
    n/a for that answer, counted in `context_uncaptured`, never 0."""
    return rec.get("context_captured") is not False


def retrieved_files(rec: dict, store: Store | None) -> set[str] | None:
    """Source files a system looked at; None when it read everything (full-read: recall is not meaningful) or when
    the context of this answer was not captured."""
    if rec.get("system") == "fullread" or not context_captured(rec):
        return None
    if not uses_omnirag_store(rec):
        files = {v["file"] for v in context_map(rec).values() if v.get("file")}
        files |= {r["relpath"] for r in rec.get("retrieved") or [] if r.get("relpath")}
        return files
    return files_for_ids(store, result_ids(rec))


def _same_file(a: str, b: str) -> bool:
    return a == b or Path(a).name == Path(b).name


def process_metrics(rec: dict, gold: dict, store: Store | None) -> dict:
    steps = rec.get("steps") or []
    plan = rec.get("plan") or {}
    usage = rec.get("usage") or {}
    files = retrieved_files(rec, store)
    gold_files = list(dict.fromkeys(e["file"] for e in gold.get("evidence", []) if e.get("file")))
    recall = routing = None
    if files is not None and gold_files:
        recall = sum(any(_same_file(g, f) for f in files) for g in gold_files) / len(gold_files)
        kinds = {Path(g).suffix.lower() for g in gold_files}
        routing = all(any(Path(f).suffix.lower() == k for f in files) for k in kinds)
    return {
        "route": plan.get("route"),
        "tool_calls": sum(1 for s in steps if s.get("tool")),
        "steps": len(steps),
        "tokens": int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)),
        "cost_usd": float(usage.get("cost_usd", 0.0)),
        "gpu_s": float(usage.get("gpu_s", 0.0)),
        "latency_s": float(rec.get("latency_s") or 0.0),
        "file_recall": recall,
        "routing_ok": routing,
        "retrieved_files": sorted(files) if files is not None else None,
        "context_captured": context_captured(rec),
    }


# ---------------------------------------------------------------------------------------------- claims
STATUSES = ("verified", "revised", "removed", "unchecked", "failed_kept")


# ---------------------------------------------------------------------------------------------- verification
def verification_fields(rec: dict) -> dict:
    """The result's `verification_summary` (omnirag/verify) flattened for aggregation; every field None without one
    (an older run, a baseline, verification off: n/a, never 0)."""
    s = rec.get("verification_summary")
    keys = ("ver_draft_claims", "ver_draft_cited", "ver_final_claims", "ver_final_cited", "ver_cited_by_verifier",
            "ver_text_changed", "ver_matched_on_recheck")
    if not isinstance(s, dict) or "draft" not in s:
        return {"verification_summary": s if isinstance(s, dict) else None, **dict.fromkeys(keys)}
    d, f, n = s.get("draft") or {}, s.get("final") or {}, s.get("numbers") or {}
    out = {"verification_summary": s, "ver_draft_claims": d.get("claims"), "ver_draft_cited": d.get("cited"),
           "ver_final_claims": f.get("claims"), "ver_final_cited": f.get("cited"),
           "ver_cited_by_verifier": s.get("cited_by_verifier"), "ver_text_changed": s.get("text_changed"),
           "ver_matched_on_recheck": s.get("matched_on_recheck", n.get("matched_on_recheck"))}  # fmt: skip
    for k in ("match", "mismatch", "unconfirmed", "unverifiable", "kept_from_round_0"):
        out[f"ver_numbers_{k}"] = n.get(k)
    for k, v in (s.get("work") or {}).items():
        out[f"ver_work_{k}"] = v
    retry = s.get("retry") if isinstance(s.get("retry"), dict) else None  # freeze-8 F4 verify-and-retry
    out["ver_retry"] = retry.get("mode") if retry else None
    out["ver_retry_accepted"] = retry.get("accepted") if retry else None
    return out


_TRACE_DRAFTS: dict[str, dict[str, list[dict]]] = {}


def _trace_drafts(path: Path) -> dict[str, list[dict]]:
    """qid -> the verify span inputs of that question in `trace.jsonl`, in order ({"answer": the draft text handed to
    verification, "claims": its claim count}); several when the question was retried."""
    key = str(path)
    if key not in _TRACE_DRAFTS:
        found: dict[str, list[dict]] = {}
        try:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if '"verify"' not in line:
                        continue
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    inp = d.get("input")
                    if d.get("component") == "verify" and d.get("name") == "verify" and isinstance(inp, dict) \
                            and isinstance(inp.get("answer"), str) and d.get("qid") is not None:
                        found.setdefault(str(d["qid"]), []).append(inp)
        except OSError:
            pass
        _TRACE_DRAFTS[key] = found
    return _TRACE_DRAFTS[key]


def draft_answer(rec: dict, run_root: Path | None = None, settings: dict | None = None) -> tuple[str | None, str | None]:
    """(text, source) of the answer as drafted before verification, or (None, None) when it cannot be found.

    The result file does not carry the draft; it is saved in the question's trace (the `verify` span's input answer),
    read here by qid. Sources, in order: a `draft_answer` field of the result (or of its verification summary), the
    summary's `skipped` (nothing was checked, so the draft is the answer), the trace. Of several verifications of a qid
    (a retried question) the last whose draft claim count agrees with the summary is used."""
    for v in (rec.get("draft_answer"), (rec.get("verification_summary") or {}).get("draft_answer")):
        if isinstance(v, str):
            return v, "record"
    summary = rec.get("verification_summary")
    summary = summary if isinstance(summary, dict) else {}  # an older run: the trace alone still has the draft
    if summary.get("skipped"):
        return str(rec.get("answer") or ""), "same_as_final"
    if not (settings or {}).get("verification", {}).get("read_draft_from_trace", True):
        return None, None
    paths = []
    if rec.get("trace_path"):
        paths.append(Path(rec["trace_path"]))
    if run_root is not None and rec.get("system") is not None and rec.get("rep") is not None:
        paths.append(Path(run_root) / str(rec["system"]) / str(rec["rep"]) / "trace.jsonl")
    for p in paths:
        want = (summary.get("draft") or {}).get("claims")
        for span in reversed(_trace_drafts(p).get(str(rec.get("qid"))) or []):  # the last attempt that fits
            if want is None or span.get("claims") is None or span["claims"] == want:
                return span["answer"], "trace"
    return None, None


def score_draft(rec: dict, gold: dict, settings: dict, judge: Any, run_root: Path | None = None) -> dict:
    """Score the pre-verification draft with exactly `score_answer` and the same settings and judge as the final
    answer. The draft abstained only when verification found the draft itself abstaining (`skipped`); a result the
    verifier abstained on had a drafted answer. Everything None when there is no draft to score."""
    none = {"draft_source": None, "draft_correct": None, "draft_correct_secondary": None, "draft_score": None,
            "draft_method": None, "draft_needs_judge": False, "draft_transition": None}  # fmt: skip
    text, source = draft_answer(rec, run_root, settings)
    if text is None:
        return none
    skipped = (rec.get("verification_summary") or {}).get("skipped")
    abstained_draft = bool(skipped) and bool(rec.get("abstained"))
    s = score_answer({**rec, "answer": text, "abstained": abstained_draft,
                      "abstain_reason": rec.get("abstain_reason") if abstained_draft else None}, gold, settings, judge)
    return {"draft_source": source, "draft_answer": text, "draft_correct": s["correct"],
            "draft_correct_secondary": s["correct_secondary"], "draft_score": s["score"], "draft_method": s["method"],
            "draft_needs_judge": bool(s.get("needs_judge")), "draft_transition": None}  # fmt: skip


def transition(draft: bool | None, final: bool | None) -> str | None:
    if draft is None or final is None:
        return None
    return "same" if draft == final else ("right_to_wrong" if draft else "wrong_to_right")


def claim_records(rec: dict, store: Store | None, judge: Any, settings: dict, limit: int) -> dict:
    """Status tally and judged support of one result's claims (removed claims are not in the answer).

    * cited claims (with evidence ids): judged against the rendered cited evidence. OmniRAG ids resolve through the
      store (the saved text is the fallback); baseline ids resolve only through the saved context, never the store.
    * grounded: ALL factual claims, cited or not, judged against the system's whole saved context (None for a system
      without a saved context, e.g. full-read, the reference).
    Factual = a non-removed claim with a letter or digit in a result that did not abstain.
    """
    claims = rec.get("claims") or []
    tally = {s: 0 for s in STATUSES}
    cited: list[dict] = []
    grounded: list[dict] = []
    unresolvable_ids: list[str] = []
    unjudgeable = n_factual = n_cited_factual = 0
    ctx = context_map(rec)
    captured = context_captured(rec)
    use_store = uses_omnirag_store(rec) and store is not None
    j = settings.get("judge", {})
    max_chars = int(j.get("max_evidence_chars", 6000))
    context_text = "\n\n".join(f"[{k}]\n{v['text']}" for k, v in ctx.items())[: int(j.get("max_context_chars", 24000))]
    for c in claims:
        status = c.get("status", "unchecked")
        tally[status if status in tally else "unchecked"] += 1
        text = c.get("text", "")
        if status == "removed" or rec.get("abstained") or not re.search(r"\w", text):
            continue
        n_factual += 1
        ids = list(c.get("evidence_ids") or [])
        if ids:
            n_cited_factual += 1
            parts, missing = [], []
            for i in ids:
                body = render_evidence(store, i, max_chars) if use_store else UNRESOLVED
                if body == UNRESOLVED and ctx.get(i, {}).get("text") and ctx[i]["text"] != UNRESOLVED:
                    body = ctx[i]["text"][:max_chars]  # the result's own saved rendering
                if body == UNRESOLVED:
                    missing.append(i)
                else:
                    parts.append(f"[{i}]\n{body}")
            unresolvable_ids += missing
            row = {"qid": rec.get("qid"), "text": text, "status": status, "evidence_ids": ids,
                   "unresolvable_ids": missing, "evidence_text": "\n\n".join(parts)[:max_chars], "verdict": None,
                   "quote": ""}  # fmt: skip
            if not parts:
                unjudgeable += 1
            elif len(cited) < limit and judge is not None:
                v = judge.claim_support(text, row["evidence_text"])
                row["verdict"], row["quote"] = v["verdict"], v["quote"]
            cited.append(row)
        if ctx and captured and judge is not None and len(grounded) < limit:
            v = judge.claim_support(text, context_text, label="Retrieved context")
            grounded.append({"qid": rec.get("qid"), "text": text, "status": status, "verdict": v["verdict"]})
    return {"status_tally": tally, "cited": cited, "grounded": grounded, "n_factual": n_factual,
            "n_cited_factual": n_cited_factual, "unresolvable_ids": unresolvable_ids, "unjudgeable_claims": unjudgeable,
            # an uncaptured context is a context-saving system's missing context, not a reference system
            "has_context": bool(ctx) or not captured,
            "grounded_na_claims": 0 if captured else n_factual}  # fmt: skip


# ---------------------------------------------------------------------------------------------- driver
def iter_results(run_root: Path) -> Iterator[tuple[str, int, dict]]:
    for sys_dir in sorted(p for p in run_root.iterdir() if p.is_dir() and p.name != "judge_cache"):
        for rep_dir in sorted(
            (p for p in sys_dir.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name)
        ):
            for f in sorted(rep_dir.glob("*.json")):
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                except ValueError:
                    continue
                if isinstance(d, dict) and "qid" in d:
                    yield sys_dir.name, int(rep_dir.name), d


def score_label(
    label: str, *, runs_dir: Path, root: Path = ROOT, config: Config | None = None, judge: Any = None,
    index_root: Path | None = None, settings: dict | None = None,
) -> dict:  # fmt: skip
    """Score every result under runs/<label>. Returns {"records": [...], "manifest": ..., "judge": stats}.

    Each result's evidence resolves through the index its run used (`index_dir`). With a judge, results are scored by
    `judge.max_parallel` threads (records keep the result order)."""
    settings = settings or load_scoring()
    cfg = config or load_config()
    run_root = Path(runs_dir) / label
    gold = load_gold(root)
    manifest = {}
    try:
        manifest = json.loads((run_root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    index_root = Path(index_root or Path(root) / cfg.paths.index_dir)
    stores = StoreCache()
    limit = int(settings.get("judge", {}).get("max_claims_per_question", 40))
    todo, unscored = [], []
    for system, rep, rec in iter_results(run_root):
        g = gold.get(str(rec["qid"]))
        if g is None:
            unscored.append(rec["qid"])
            continue
        rec.setdefault("system", system)
        todo.append((system, rep, rec, g, stores.get(index_dir(manifest, system, rep, rec.get("corpus", ""),
                                                               index_root, cfg))))  # fmt: skip

    def one(system: str, rep: int, rec: dict, g: dict, store: Store | None) -> dict:
        ans = score_answer(rec, g, settings, judge)
        dr = score_draft(rec, g, settings, judge, run_root)
        dr["draft_transition"] = transition(dr["draft_correct"], ans["correct"])
        return {
            "qid": rec["qid"], "set": rec.get("set"), "system": system, "rep": rep, "corpus": rec.get("corpus"),
            "gold_type": g["answer"]["type"], "unit": g["answer"].get("unit"), "format": g.get("format"),
            "difficulty": g.get("difficulty"), "abstained": bool(rec.get("abstained")),
            "abstain_reason": rec.get("abstain_reason"), "error": rec.get("error"), "answer": rec.get("answer", ""),
            "needs_judge": False, "absence_unflagged": absence_unflagged(rec, settings), **ans, **dr,
            **verification_fields(rec), **process_metrics(rec, g, store), **claim_records(rec, store, judge, settings,
                                                                                          limit),
        }  # fmt: skip

    workers = cfg.judge.max_parallel if judge is not None else 1
    if workers <= 1 or len(todo) <= 1:
        records = [one(*t) for t in todo]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(one, *t) for t in todo]
        records = [f.result() for f in futures]  # the first error (e.g. the judge's spend cap) is raised
    uncaptured: dict[str, dict] = {}
    for x in records:
        u = uncaptured.setdefault(x["system"], {"answers": 0, "of": 0, "factual_claims_not_grounded": 0})
        u["of"] += 1
        if not x["context_captured"]:
            u["answers"] += 1
            u["factual_claims_not_grounded"] += x["grounded_na_claims"]
    return {"label": label, "records": records, "unscored_qids": unscored, "manifest": manifest,
            "context_uncaptured": uncaptured, "gold_sha256": gold_digests(root),
            "judge": dict(judge.stats) if judge is not None else None}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    from eval.report import write_all  # the report owns the output layout

    p = argparse.ArgumentParser(prog="python -m eval.score")
    p.add_argument("--label", required=True)
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--runs-dir")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--out-dir", help="where the tables and raw.json go (default analysis/<label>/)")
    p.add_argument("--override", action="append", default=[], dest="overrides", metavar="KEY=VALUE",
                   help="config override as in eval.run (e.g. the judge endpoint); repeatable")
    args = p.parse_args(argv)
    try:
        raw = write_all(
            args.label,
            config=load_config(args.config, args.overrides),
            runs_dir=args.runs_dir,
            use_judge=not args.no_judge,
            out_dir=args.out_dir,
        )
    except (ConfigError, BudgetExceeded) as exc:
        print(f"eval.score: {exc}", file=sys.stderr)
        return 2
    j = raw.get("judge") or {}
    print(f"judge: {j.get('calls', 0)} calls, {j.get('cache_hits', 0)} cache hits, spend ${j.get('cost_usd', 0):.4f} "
          f"(cached ${j.get('cached_cost_usd', 0):.4f})")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
