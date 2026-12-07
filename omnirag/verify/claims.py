"""Numeric mentions of answer claims: extraction, normalisation, placeholders, units and periods.

A *mention* is a number the answer asserts: a money amount, a percentage, a count or another quantity. It is
normalised to one value in base units (`$1.2M` -> 1200000 USD, `1,200,000` -> 1200000, `12%` -> 12 %, `350 USD k` ->
350000 USD, `-5%` -> -5 %), keeps the precision it was written with (scale and decimals, for rounding comparisons)
and is typed (`money | percent | count | number`). A range (`3–5M`, `$3-5`, `10 to 12%`) gives two mentions that share
currency, scale and percent sign.

Not mentions: numbers inside citations, years, dates and times (collected as the claim's *period* instead), quarters
(`Q3`), ordinals (`3rd`, `第3`), version strings (`3.12.1`), identifiers (`H100`, `GPT-4`, `#12`) and labelled
numbers (`Team 3`, `page 4`, `week 12`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from itertools import pairwise

from omnirag.answer import CITE_GROUP_RE

# --- vocabulary ------------------------------------------------------------------------------------------------
CURRENCY_SYMBOLS = (("US$", "USD"), ("$", "USD"), ("€", "EUR"), ("£", "GBP"), ("¥", "CNY/JPY"), ("￥", "CNY/JPY"),
                    ("₹", "INR"), ("₩", "KRW"))  # fmt: skip
CURRENCY_CODES = {
    "USD": "USD", "EUR": "EUR", "GBP": "GBP", "CNY": "CNY", "RMB": "CNY", "JPY": "JPY", "CAD": "CAD", "AUD": "AUD",
    "CHF": "CHF", "HKD": "HKD", "SGD": "SGD", "INR": "INR", "KRW": "KRW",
}  # fmt: skip
CURRENCY_WORDS = {
    "dollar": "USD", "dollars": "USD", "euro": "EUR", "euros": "EUR", "yuan": "CNY", "renminbi": "CNY", "yen": "JPY",
    "美元": "USD", "人民币": "CNY", "欧元": "EUR", "日元": "JPY", "元": "CNY",
}  # fmt: skip
SCALE_WORDS = {
    "thousand": 1e3, "thousands": 1e3, "million": 1e6, "millions": 1e6, "billion": 1e9, "billions": 1e9,
    "trillion": 1e12, "mn": 1e6, "mln": 1e6, "bn": 1e9, "百万": 1e6, "千": 1e3, "万": 1e4, "亿": 1e8,
}  # fmt: skip
SCALE_LETTERS = {"k": 1e3, "K": 1e3, "M": 1e6, "B": 1e9}  # attached to the number (or after a currency code)
SCALE_LETTERS_WITH_CURRENCY = {"m": 1e6, "b": 1e9}  # `$5m`, `$2b`: only when a currency is present
MONTHS = ("january|february|march|april|may|june|july|august|september|october|november|december|"
          "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")  # fmt: skip
LABELS = ("phase|team|sprint|stage|step|level|tier|round|version|room|building|floor|wave|batch|group|region|zone|"
          "table|figure|fig\\.|page|p\\.|pp\\.|section|chapter|item|row|line|no\\.|number|id|rank|week|wk|day|month|"
          "quarter|q|fy|cohort|run|job|ticket|issue|pr|node|gpu|cluster|model|option|plan|scenario|case|appendix|"
          "part|article|clause|rule|annex|exhibit|slide|sheet|tab|column|col\\.")  # fmt: skip

_CITE_RE = CITE_GROUP_RE
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:\d{1,3}(?:[,   ]\d{3})+|\d+)(?:\.\d+)?|(?<![\w.])\.\d+")
_DATE_RES = (
    re.compile(r"(?<!\d)\d{4}-\d{1,2}-\d{1,2}(?:[T ]\d{1,2}:\d{2}(?::\d{2})?)?(?!\d)"),  # ISO date / timestamp
    re.compile(r"(?<!\d)\d{4}-(?:0[1-9]|1[0-2])(?![\d-])"),  # ISO year-month
    re.compile(r"(?<!\d)\d{1,2}/\d{1,2}/\d{2,4}(?!\d)"),  # 3/15/2024
    re.compile(r"(?<!\d)\d{4}/\d{1,2}(?:/\d{1,2})?(?!\d)"),  # 2024/03(/15)
    re.compile(r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]\.?m\.?)?(?![\d])", re.IGNORECASE),  # times
    re.compile(r"\d{4}\s?年(?:\s?\d{1,2}\s?月(?:\s?\d{1,2}\s?[日号])?)?"),  # 2024 年 3 月 15 日
    re.compile(r"\d{1,2}\s?(?:到|至|-|–|~)\s?\d{1,2}\s?月"),  # 6 到 9 月
    re.compile(r"\d{1,2}\s?月(?:\s?\d{1,2}\s?[日号])?"),  # 8 月 1 日
    # day ranges first (`March 3–5, 2024`, `3-5 March`): otherwise the date pattern takes `March 3` and the
    # second day is read as a negative count (`–26`)
    re.compile(rf"\b(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\s?[-–—]\s?\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}})?",
               re.IGNORECASE),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s?[-–—]\s?\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{MONTHS})\b\.?(?:,?\s+\d{{4}})?",
               re.IGNORECASE),
    re.compile(rf"\b(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}})?", re.IGNORECASE),  # March 15, 2024
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{MONTHS})\b\.?(?:,?\s+\d{{4}})?", re.IGNORECASE),
)
_YEAR_RE = re.compile(r"(?<![\d.,])(?:19|20)\d{2}(?![\d.,]\d)")
_FY_RE = re.compile(r"\bFY\s?'?(\d{2}|\d{4})\b", re.IGNORECASE)
_QUARTER_RE = re.compile(r"(?<![A-Za-z0-9])[Qq]([1-4])(?![0-9])|第?([一二三四1-4])\s?季度")
_LABEL_RE = re.compile(rf"(?:^|(?<=[^A-Za-z]))(?:{LABELS})\s?#?\s*$", re.IGNORECASE)
_RANGE_SYMBOL = re.compile(r"^\s*(?:-|–|—|~|至|到)\s*$")
_RANGE_WORD = re.compile(r"^\s*(?:to|through)\s*$", re.IGNORECASE)
_PREFIX_CODE = re.compile(r"(?<![A-Za-z])(" + "|".join(CURRENCY_CODES) + r")\s?$")
_SPACE = "    "


@dataclass(frozen=True)
class Mention:
    """One number asserted by a claim. `start`/`end` cover the whole mention (sign, currency, number, scale, unit)."""

    raw: str
    start: int
    end: int
    value: float  # normalised: scale applied; a percentage as a percent number (12% -> 12.0)
    kind: str  # money | percent | count | number
    unit: str  # currency code ("USD", "CNY/JPY" for ¥), "%", "pp", "x" or ""
    scale: float  # written scale (1, 1e3, 1e6, ...)
    decimals: int  # digits after the decimal point as written (at the written scale)
    signed: bool  # written with an explicit sign
    num_start: int = -1  # the digits alone (`mask(..., keep_units=True)` hides only these and the sign)
    num_end: int = -1


@dataclass(frozen=True)
class Unit:
    """A parsed unit string (e.g. the verifier's `unit`): currency, scale, percent kind, fraction flag."""

    currency: str | None = None
    scale: float = 1.0
    explicit_scale: bool = False
    percent: str | None = None  # "%" | "pp"
    fraction: bool = False  # a ratio/share in [0, 1] rather than a percent number
    multiple: bool = False  # "x", "times"


@dataclass
class _Tok:
    start: int
    end: int
    digits: str
    value: float
    decimals: int
    sign: float = 1.0
    signed: bool = False
    currency: str | None = None
    scale: float = 1.0
    percent: str | None = None
    multiple: bool = False
    period: bool = False
    num_start: int = 0
    num_end: int = 0


def blank(text: str, pattern: re.Pattern) -> str:
    """`text` with every match of `pattern` replaced by spaces (offsets are kept)."""
    return pattern.sub(lambda m: " " * len(m.group(0)), text)


def strip_citations(text: str) -> str:
    """The text without inline evidence citations, whitespace tidied."""
    out = _CITE_RE.sub("", text or "")
    out = re.sub(r"[ \t]+([.,;:!?。，；：！？])", r"\1", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


# --- suffix / prefix parsing ------------------------------------------------------------------------------------
def _boundary(text: str, pos: int) -> bool:
    return pos >= len(text) or not text[pos].isascii() or not text[pos].isalpha()


def _suffix(text: str, pos: int, tok: _Tok) -> int:
    """Consume scale / percent / currency / multiple tokens after the number (any order, each at most once, one space
    allowed before each); return the new end. Single-letter scales must be attached to the number or follow a currency
    code (`1.2M`, `350 USD k`)."""
    after_code = False
    for _ in range(4):
        space = 1 if pos < len(text) and text[pos] in _SPACE else 0
        p = pos + space
        rest = text[p:]
        low = rest.lower()
        hit, code = None, False
        if tok.percent is None and rest[:1] in ("%", "％"):
            hit, tok.percent = 1, "%"
        elif tok.percent is None and (m := re.match(r"(?:percentage points?\b|pp\b|p\.p\.|个百分点|百分点)", low)):
            hit, tok.percent = m.end(), "pp"
        elif tok.percent is None and (m := re.match(r"(?:per\s?cent|pct)\b", low)):
            hit, tok.percent = m.end(), "%"
        elif (
            tok.scale == 1.0
            and (m := re.match(r"[a-z]+|百万|[千万亿]", low))
            and m.group(0) in SCALE_WORDS
            and (not m.group(0).isascii() or _boundary(rest, m.end()))
        ):
            hit, tok.scale = m.end(), SCALE_WORDS[m.group(0)]
        elif tok.scale == 1.0 and rest[:1] in SCALE_LETTERS and _boundary(rest, 1) and (not space or after_code):
            hit, tok.scale = 1, SCALE_LETTERS[rest[0]]
        elif (
            tok.scale == 1.0
            and rest[:1] in SCALE_LETTERS_WITH_CURRENCY
            and _boundary(rest, 1)
            and not space
            and (tok.currency or re.match(r"[mb]\s?(?:" + "|".join(CURRENCY_CODES) + ")", rest))
        ):
            hit, tok.scale = 1, SCALE_LETTERS_WITH_CURRENCY[rest[0]]
        elif tok.currency is None and (m := re.match("|".join(CURRENCY_CODES), rest)) and _boundary(rest, m.end()):
            hit, tok.currency, code = m.end(), CURRENCY_CODES[m.group(0)], True
        elif (
            tok.currency is None
            and (m := re.match(r"[a-z]+|美元|人民币|欧元|日元|元", low))
            and (m.group(0) in CURRENCY_WORDS and (not m.group(0).isascii() or _boundary(rest, m.end())))
        ):
            hit, tok.currency = m.end(), CURRENCY_WORDS[m.group(0)]
        elif not tok.multiple and not space and (m := re.match(r"[x×](?![A-Za-z])", low)):
            hit, tok.multiple = m.end(), True
        elif not tok.multiple and low[:1] == "倍":
            hit, tok.multiple = 1, True
        elif tok.scale == 1.0 and rest[:4] == "'000":
            hit, tok.scale = 4, 1e3
        if hit is None:
            break
        pos, after_code = p + hit, code
    return pos


def _prefix(text: str, start: int, tok: _Tok) -> int:
    """Consume a currency symbol/code and a sign before the number; return the new start."""
    s = start
    j = s
    while j > 0 and text[j - 1] in _SPACE and s - j < 1:
        j -= 1
    for sym, code in CURRENCY_SYMBOLS:
        if text[:j].endswith(sym):
            tok.currency, s = code, j - len(sym)
            break
    else:
        if m := _PREFIX_CODE.search(text[:s]):
            tok.currency, s = CURRENCY_CODES[m.group(1)], m.start(1)
    if s > 0 and text[s - 1] in "-−–+":
        before = text[: s - 1].rstrip(_SPACE)
        prev = before[-1:] if before else ""
        lead = text[s - 2] if s >= 2 else " "
        if not (prev.isdigit() or (prev != "" and prev in "%％")) and not (lead.isascii() and lead.isalnum()):
            tok.sign = 1.0 if text[s - 1] == "+" else -1.0
            tok.signed, s = True, s - 1
    return s


_ATTACHED_OK = {"k", "K", "M", "B", "m", "b", "bn", "mn", "mln", "x"}
# Names followed by a version number (`Llama 3.1`, `Python 3.12`, `Windows 11`); lower case.
PRODUCT_NAMES = frozenset({
    "llama", "qwen", "mistral", "mixtral", "gemma", "gpt", "claude", "gemini", "phi", "deepseek", "falcon", "olmo",
    "python", "java", "node", "windows", "macos", "ios", "android", "ubuntu", "debian", "iphone", "ipad", "pixel",
    "galaxy", "postgres", "postgresql", "mysql", "redis", "kafka", "spark", "kubernetes", "react", "angular", "vue",
})  # fmt: skip
_NAME_CHARS = frozenset("_.-/")
_NUMBER_PART = re.compile(r"\d[\d,.]*(?:[kKMBmb]|bn|mn|mln)?")
_CAPS_WORD = re.compile(r"[A-Z]{2,6}")
_MODEL_WORD = re.compile(r"\s(?:model|models|parameters?|params|checkpoint)\b", re.IGNORECASE)


def _joined_token(text: str, s: int, e: int) -> str:
    """The run of letters, digits and `_ . - /` around text[s:e] (`Llama-3.1-8B`), without trailing joiners."""
    a, b = s, e
    while a > 0 and text[a - 1].isascii() and (text[a - 1].isalnum() or text[a - 1] in _NAME_CHARS):
        a -= 1
    while b < len(text) and text[b].isascii() and (text[b].isalnum() or text[b] in _NAME_CHARS):
        b += 1
    return text[a:b].strip("_.-/")


def _name_like(word: str) -> bool:
    """A product or model name: a known name, an all-caps acronym (`RTX`) or letters with digits (`Qwen2.5`, `A100`)."""
    w = word.strip(",;:()")
    if w.lower() in PRODUCT_NAMES or _CAPS_WORD.fullmatch(w) and w not in CURRENCY_CODES:
        return True
    return bool(re.search(r"[A-Za-z]", w) and re.search(r"\d", w))


def _is_identifier(text: str, s: int, e: int) -> bool:
    """A number that is part of a name, label, version, time or ordinal rather than an asserted value."""
    before, after = text[:s], text[e:]
    if re.search(r"[A-Za-z][-/]$|[#№]$|第\s?$", before):
        return True  # GPT-4, A/B, R-00835, #12, 第3
    if re.match(r"\.\d|\d|:\d", after):
        return True  # 3.12.1, 10:30
    m = re.match(r"[A-Za-z]+", after)
    if m and m.group(0) not in _ATTACHED_OK:
        return True  # 3rd, 5G, 10am, 3D, A100-80GB
    parts = [x for x in re.split(r"[-/]", _joined_token(text, s, e)) if x]
    if len(parts) > 1 and any(re.search(r"[A-Za-z]", x) and not _NUMBER_PART.fullmatch(x) for x in parts):
        return True  # Llama-3.1-8B, Qwen2.5-72B-Instruct, 10-K (but not $3-5M or 1.2M-1.5M)
    words = before.split()
    prev = words[-1] if words and before[-1:] == " " else ""
    bare = not re.match(r"\s?(?:%|％|[kKMBmb](?![A-Za-z])|bn\b|mn\b|percent|thousand|million|billion)", after)
    if prev and bare and _CAPS_WORD.fullmatch(prev) and prev not in CURRENCY_CODES and re.fullmatch(r"\d+", text[s:e]):
        return True  # RTX 4090
    if prev and bare and prev.lower().strip(",;:()") in PRODUCT_NAMES:
        return True  # Llama 3.1, Python 3.12
    if re.match(r"[BM](?![A-Za-z])", after) and not re.search(r"[$€£¥￥₹₩]\s?$", before):  # model sizes: 70B, 125M
        version = len(words) >= 2 and re.fullmatch(r"\d+(?:\.\d+)*", prev) and _name_like(words[-2])
        if _MODEL_WORD.match(after[1:]) or (prev and _name_like(prev)) or version:
            return True  # a 7B model, Llama 3.1 70B, Qwen2.5 72B
    return bool(_LABEL_RE.search(before))  # Team 3, page 4, week 12


def _periods(text: str) -> list[str]:
    out: list[str] = []
    for rx in _DATE_RES:
        out += [m.group(0) for m in rx.finditer(text)]
    out += [m.group(0) for m in _FY_RE.finditer(text)]
    out += [m.group(0) for m in _QUARTER_RE.finditer(text)]
    return out


def _tokens(text: str) -> tuple[list[_Tok], list[str]]:
    work = blank(text, _CITE_RE)
    periods = _periods(work)
    for rx in _DATE_RES:
        work = blank(work, rx)
    work = blank(work, _FY_RE)
    toks: list[_Tok] = []
    for m in _NUM_RE.finditer(work):
        s, e = m.start(), m.end()
        if _is_identifier(work, s, e):
            continue
        digits = m.group(0)
        plain = re.sub(r"[,   ]", "", digits)
        decimals = len(plain.split(".", 1)[1]) if "." in plain else 0
        tok = _Tok(s, e, digits, float(plain), decimals, num_start=s, num_end=e)
        tok.start = _prefix(work, s, tok)  # first: a currency prefix allows `$5m`
        tok.end = _suffix(work, e, tok)
        tok.value *= tok.sign
        if re.match(r"\s?(?:年|月|日|号|季度)", work[e:]):
            tok.period = True
        bare = tok.currency is None and tok.scale == 1.0 and tok.percent is None and not tok.multiple
        if bare and not tok.signed and re.fullmatch(r"\d{4}", digits) and 1900 <= int(digits) <= 2100:
            tok.period = True
            periods.append(digits)
        toks.append(tok)
    _join_ranges(work, toks)
    return toks, periods


def _typ(t: _Tok) -> tuple[str, ...] | None:
    if t.currency:
        return ("money", t.currency)
    if t.percent:
        return ("percent", t.percent)
    return ("x",) if t.multiple else None


def _bare(t: _Tok) -> bool:
    return _typ(t) is None and t.scale == 1.0


def _copy_unit(src: _Tok, dst: _Tok) -> None:
    """Give `dst` the type (currency / percent / multiple) and scale of `src` where it has none."""
    if _typ(dst) is None:
        dst.currency, dst.percent, dst.multiple = src.currency, src.percent, src.multiple
    if dst.scale == 1.0 and src.scale != 1.0:
        dst.scale = src.scale


def _join_ranges(text: str, toks: list[_Tok]) -> None:
    """Range ends share currency, scale and percent (`3–5M`, `$3-5`, `10 to 12%`).

    A range symbol (`-`, `–`, `~`, `至`, `到`) joins two numbers of compatible types: a side without a type or scale
    takes the other's. The word `to`/`through` only completes a bare left number from the right one (`10 to 12%`,
    `from 3 to $5M`), so in `fell 12% to $3.4M` or `grew 8% to 1,204 runs` each number keeps its own unit. Nothing is
    copied onto a side that has a different currency, percent or multiple. A bare short number joined by a symbol to a
    year is a period too (`2023–24`).
    """
    for a, b in pairwise(toks):
        gap = text[a.end : b.start]
        symbol, word = _RANGE_SYMBOL.match(gap), _RANGE_WORD.match(gap)
        if not (symbol or word):
            continue
        if a.period or b.period:
            other = b if a.period else a
            if (
                symbol
                and not other.period
                and _bare(other)
                and not other.signed
                and re.fullmatch(r"\d{1,4}", other.digits)
            ):
                other.period = True
            continue
        ta, tb = _typ(a), _typ(b)
        if symbol and (ta is None or tb is None or ta == tb):
            _copy_unit(b, a)
            _copy_unit(a, b)
        elif word and (_bare(a) or ta == tb):
            _copy_unit(b, a)


def _kind(tok: _Tok) -> tuple[str, str]:
    if tok.currency:
        return "money", tok.currency
    if tok.percent:
        return "percent", tok.percent
    if tok.multiple:
        return "number", "x"
    return ("count" if tok.decimals == 0 else "number"), ""


def extract_mentions(text: str) -> list[Mention]:
    """The numeric mentions of `text` in order (see the module docstring for what is and is not a mention)."""
    out: list[Mention] = []
    for t in _tokens(text or "")[0]:
        if t.period:
            continue
        kind, unit = _kind(t)
        out.append(Mention(text[t.start : t.end], t.start, t.end, t.value * t.scale, kind, unit, t.scale, t.decimals,
                           t.signed, t.num_start, t.num_end))  # fmt: skip
    return out


def claim_periods(text: str) -> list[str]:
    """Years, dates, fiscal years and quarters written in `text` (outside citations)."""
    return _tokens(text or "")[1]


def period_scope(text: str) -> tuple[set[int], set[int]]:
    """(years, quarters) named by the periods of `text` (outside citations; amounts like `$2,024` are not years)."""
    joined = " ".join(claim_periods(text))
    return years_of(joined), quarters_of(joined)


def years_of(text: str) -> set[int]:
    """Four-digit years (1900-2100) and fiscal years (`FY24`) named in `text`."""
    years = {int(m.group(0)) for m in _YEAR_RE.finditer(text or "")}
    for m in _FY_RE.finditer(text or ""):
        y = int(m.group(1))
        years.add(y if y > 1000 else 2000 + y)
    return years


def quarters_of(text: str) -> set[int]:
    """Quarters (`Q3`, `第三季度`) named in `text`."""
    out: set[int] = set()
    for m in _QUARTER_RE.finditer(text or ""):
        q = m.group(1) or m.group(2)
        out.add("一二三四".index(q) + 1 if q in "一二三四" else int(q))
    return out


def mask(
    text: str,
    mentions: list[Mention],
    *,
    label: str = "N",
    other: str | None = None,
    keep_units: bool = False,
    hidden: list[Mention] | None = None,
) -> str:
    """`text` with each mention replaced by `<N1>`, `<N2>` ... (or by `other` for every mention when given) and the
    citations removed. `keep_units`: only the digits and the sign are replaced, so currency, scale and percent stay
    visible (`1,040.01 EUR` -> `<N1> EUR`, `$1.2M` -> `$<N1>M`). `hidden`: further mentions shown as `<#>` (numbers
    that are not recomputed, e.g. those a revision left unchanged)."""
    named = {id(m): i for i, m in enumerate(mentions, 1)}
    every = sorted([*mentions, *(hidden or [])], key=lambda m: m.start)
    out, pos = [], 0
    for m in every:
        token = (other if other is not None else f"<{label}{named[id(m)]}>") if id(m) in named else "<#>"
        out.append(text[pos : m.start])
        if keep_units and 0 <= m.num_start < m.num_end:
            out.append(re.sub(r"[-−–+]", "", text[m.start : m.num_start]) + token + text[m.num_end : m.end])
        else:
            out.append(token)
        pos = m.end
    out.append(text[pos:])
    return strip_citations("".join(out))


def hint(m: Mention) -> str:
    """What kind of number a placeholder stands for (shown to the verifier instead of the value)."""
    if m.kind == "money":
        return f"a money amount in {m.unit}" if m.unit else "a money amount"
    if m.unit == "pp":
        return "a difference in percentage points"
    if m.kind == "percent":
        return "a percentage"
    if m.unit == "x":
        return "a multiple (how many times)"
    if m.kind == "count":
        return "a count or other whole number"
    return "a number"


_ARROW = r"(?:→|->|=>|⇒|⟶)"
_NEVER = re.compile(r"(?!)")
_ROLE_RULES: tuple[tuple[str, re.Pattern, re.Pattern | None], ...] = (
    # (role, pattern on the text after the mention, pattern on the text before it); the first rule that fits wins
    ("source amount, before the conversion shown", re.compile(r"^\s*" + _ARROW), None),
    ("converted amount, the result of the conversion shown", _NEVER, re.compile(_ARROW + r"\s*$")),
    ("converted amount", _NEVER, re.compile(r"(?:converted to|converts to|in|equivalent to|i\.e\.)\s*$",
                                                        re.IGNORECASE)),
    ("an amount per unit (a rate, a per-day or per-hour amount)", re.compile(r"^\s*(?:/|per\s+)[A-Za-z]",
                                                                              re.IGNORECASE), None),
    ("a rate", _NEVER, re.compile(r"(?:\brate of|@)\s*$", re.IGNORECASE)),
    ("result of the calculation shown", _NEVER, re.compile(r"=\s*$")),
    ("a factor of the product shown", re.compile(r"^\s*(?:[A-Za-z-]{1,12}\s*)?[×*]"), re.compile(r"[×*]\s*$")),
    ("a part of the sum shown", re.compile(r"^\s*(?:[A-Za-z-]{1,12}\s*)?\+"), re.compile(r"\+\s*$")),
    ("a minuend or subtrahend of the difference shown", re.compile(r"^\s+[-−]\s"), re.compile(r"\s[-−]\s+$")),
)


def roles(text: str, mentions: list[Mention]) -> list[str]:
    """A role for each mention from the text around it ("source amount, before the conversion shown", "rate (per
    unit)", "result of the calculation shown", ...; "" when nothing fits). Derived from the statement's wording only,
    never from a value; shown to the verifier next to the placeholder hint so that it recomputes the right quantity
    (a line such as `1,040.01 EUR → 1,112.60 USD` holds two different quantities)."""
    work = blank(text, _CITE_RE)
    out = []
    for m in mentions:
        before, after = work[max(0, m.start - 24) : m.start], work[m.end : m.end + 24]
        before = re.sub(r"\*\*|__", "", before)
        after = re.sub(r"^(?:\*\*|__)", "", after)
        role = ""
        for name, a, b in _ROLE_RULES:
            if a.search(after) or (b is not None and b.search(before)):
                role = name
                break
        out.append(role)
    for i, (a, b) in enumerate(pairwise(mentions)):  # `1,003.10 EUR (1,073.12 USD)`: an amount and its conversion
        gap = work[a.end : b.start]
        if (a.kind == b.kind == "money" and not currencies_compatible(a.unit, b.unit) and len(gap) <= 6
                and not re.search(r"[A-Za-z0-9+×*=-]", gap)):  # fmt: skip
            out[i] = out[i] or "source amount, before the conversion shown"
            out[i + 1] = out[i + 1] or "converted amount, the result of the conversion shown"
    return out


_MONTH_NUM = {name: i for i, names in enumerate((
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"),
    ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"), ("october", "oct"), ("november", "nov"),
    ("december", "dec")), 1) for name in names}  # fmt: skip
_MONTH_TOKEN = re.compile(
    r"(?P<iso>(?<!\d)(?P<iy>(?:19|20)\d{2})-(?P<im>0?[1-9]|1[0-2])(?:-(?P<id>\d{1,2}))?(?![\d-]))"
    r"|(?P<name>\b(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|"
    r"Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\b\.?)"
    r"|(?P<cnr>(?<!\d)(?P<ca>1[0-2]|0?[1-9])\s?(?:到|至|-|–|~)\s?(?P<cb>1[0-2]|0?[1-9])\s?月)"
    r"|(?P<cn>(?<!\d)(?P<cm>1[0-2]|0?[1-9])\s?月)"
    r"|(?P<q>(?<![A-Za-z0-9])[Qq](?P<qn>[1-4])(?![0-9]))"
    r"|(?P<conn>\s*(?:-|–|—|~|\.\.|\bto\b|\bthrough\b|\bthru\b|\buntil\b|至|到)\s*)"
)


def months_of(text: str) -> set[int]:
    """Calendar months (1-12) a period text covers: month names, ISO dates and year-months, quarters, and ranges
    between them (`2026-07-01 to 2026-09-30` -> {7, 8, 9}, `Jan-Feb` -> {1, 2}, `Q3` -> {7, 8, 9}; a range ending on
    the first day of a month excludes that month). Empty when the text names no month or quarter. `May` counts only
    next to a day or year."""
    work = blank(text or "", _CITE_RE)
    out: set[int] = set()
    prev: tuple[int, int] | None = None  # (last month, its end offset) of the previous point
    pending = -1  # end offset of a range connector that follows the previous point (its day or year in between)
    for m in _MONTH_TOKEN.finditer(work):
        if m.group("conn") is not None:
            between = work[prev[1] : m.start()] if prev is not None else "x"
            pending = m.end() if re.fullmatch(r"[\s,]*(?:\d{1,4}(?:st|nd|rd|th)?[\s,]*)?", between) else -1
            continue
        first = last = 0
        exclusive_end = False
        if m.group("iso"):
            first = last = int(m.group("im"))
            exclusive_end = m.group("id") is not None and int(m.group("id")) == 1
        elif m.group("name"):
            word = m.group("name").rstrip(".").lower()
            if word == "may" and not re.match(r"\s*\d", work[m.end() :]):
                prev, pending = None, -1
                continue
            first = last = _MONTH_NUM[word]
        elif m.group("cnr"):
            first, last = int(m.group("ca")), int(m.group("cb"))
        elif m.group("cn"):
            first = last = int(m.group("cm"))
        else:
            q = int(m.group("qn"))
            first, last = 3 * q - 2, 3 * q
        if pending >= 0 and prev is not None and not work[pending : m.start()].strip():
            a, b = prev[0], (last - 1 if exclusive_end and last > 1 else last)
            span = range(a, b + 1) if a <= b else [*range(a, 13), *range(1, b + 1)]
            out.update(span)
        else:
            out.update(range(first, last + 1))
        prev, pending = (last, m.end()), -1
    return out


# --- units of recomputed values ---------------------------------------------------------------------------------
def parse_unit(text: str | None) -> Unit:
    """Parse a free-form unit such as `USD`, `USD k`, `thousand USD`, `$M`, `%`, `percentage points`, `ratio`."""
    t = (text or "").strip()
    low = t.lower()
    currency = None
    for sym, code in CURRENCY_SYMBOLS:
        if sym in t:
            currency = code
            break
    scale, explicit = 1.0, False
    words = re.findall(r"[a-z]+|'000|[一-鿿]+", low)
    for w in words:
        if w.upper() in CURRENCY_CODES:
            currency = CURRENCY_CODES[w.upper()]
        elif w in CURRENCY_WORDS:
            currency = CURRENCY_WORDS[w]
    for w in re.findall(r"美元|人民币|欧元|日元|元", t):
        currency = currency or CURRENCY_WORDS[w]
    for w in words:
        if w in SCALE_WORDS:
            scale, explicit = SCALE_WORDS[w], True
        elif w == "'000":
            scale, explicit = 1e3, True
    if not explicit:
        for w in ("百万", "亿", "万", "千"):
            if w in t:
                scale, explicit = SCALE_WORDS[w], True
                break
    if not explicit:
        letters = re.findall(r"(?<![A-Za-z])([kKMBmb])(?![A-Za-z])", t)
        for ch in letters:
            if ch in SCALE_LETTERS or (currency and ch in SCALE_LETTERS_WITH_CURRENCY):
                scale = SCALE_LETTERS.get(ch) or SCALE_LETTERS_WITH_CURRENCY[ch]
                explicit = True
                break
    percent = None
    if re.search(r"percentage[- ]points?|(?<![a-z])pp(?![a-z])|p\.p\.|百分点", low):
        percent = "pp"
    elif re.search(r"%|％|percent|per cent|(?<![a-z])pct(?![a-z])", low):
        percent = "%"
    fraction = bool(re.search(r"fraction|ratio|share|proportion|decimal", low)) and percent is None
    multiple = bool(re.fullmatch(r"(?:x|×|倍|multiple|times)", low))
    return Unit(currency, scale, explicit, percent, fraction, multiple)


def parse_value(value: object, unit: str | None) -> tuple[float | None, Unit]:
    """A recomputed value and its unit: numbers pass; strings like `$1.2M` or `12%` are parsed (their own currency,
    scale or percent sign wins over `unit`). None when there is no usable number."""
    u = parse_unit(unit)
    if isinstance(value, bool) or value is None:
        return None, u
    if isinstance(value, int | float):
        return float(value) * u.scale, u
    if not isinstance(value, str):
        return None, u
    ms = extract_mentions(value)
    if not ms:
        try:
            return float(value.replace(",", "").strip()) * u.scale, u
        except ValueError:
            return None, u
    m = ms[0]
    if m.scale != 1.0:
        u = replace(u, scale=m.scale, explicit_scale=True)
        v = m.value
    else:
        v = m.value * u.scale
    if m.kind == "money":
        u = replace(u, currency=m.unit)
    elif m.kind == "percent":
        u = replace(u, percent=m.unit, fraction=False)
    return v, u


def currencies_compatible(a: str, b: str) -> bool:
    return bool(set(a.split("/")) & set(b.split("/")))
