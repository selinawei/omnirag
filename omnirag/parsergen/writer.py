"""The parser writer: one LLM call that turns a probe (+ the last attempt's code and check report) into a module."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from omnirag.config import ParsergenSettings
from omnirag.ingest.contract import json_schema
from omnirag.llm import LLMClient, thinking_kwargs
from omnirag.parsergen.probe import Probe
from omnirag.parsergen.sandbox import prompt_libraries

COMPONENT = "parsergen"

SYSTEM_PROMPT = """You write file parsers for OmniRAG, a question-answering system over a team's files. A file \
arrived in a format that has no built-in parser. From the probe of a sample file in the user message, write one \
self-contained Python 3.12 module that defines

    def parse(path: str) -> dict

`parse` reads the file at `path` and returns its whole content as one JSON object that follows this contract \
(JSON Schema):

{schema}

How the result is used: every table is loaded into SQLite and queried with SQL; the texts are split into chunks \
for search. So:
- Repeated records (entries, items, measurements, rows of any kind) go in tables: one row per \
record, one column per field, every field kept. Column names are short snake_case and unique within a table; `type` \
is INTEGER, REAL or TEXT and every value in the column fits it (null when missing). Keep values as they are written \
in the file: no unit conversion, rounding or reformatting of numbers, dates, times or ids. Set `unit` when the file \
states one. `origin` says where in the file the table comes from (e.g. "section:1" or "group:general"), `sub` is a \
short snake_case table name, `rids` stays null.
- Prose (bodies, descriptions, free-text fields, longer text blocks) goes in texts, copied verbatim, one block per \
natural unit (paragraph or text block), with `section` set to the heading or section title it belongs to and \
`page` to the page number when the format has pages; `kind` is "text".
- For each table add one text block with kind "table_text" and `table_index` pointing to the table, saying in one \
sentence what the table holds. This is the only text you may write yourself.
- `format` is a short lowercase name for the format (e.g. its usual file extension); `title` is the file's own \
title if it has one, else null; `images` is []; `meta` may hold a few small facts about the file (e.g. a version), \
never content.
- Keep everything a reader could ask about: no sampling, truncation or summaries, and never add text or values \
that are not in the file.
- Every column you declare must hold the values extracted from the file for it; if you cannot extract a field, \
leave its column out rather than declaring it and leaving it empty.

Rules:
- `parse` is a pure function of the file: it reads only `path`, uses no network and no subprocesses, and writes \
nothing (only /tmp is writable).
- Deterministic: the same file must give exactly the same result. Sort anything that comes from a set; no \
timestamps, random values or ids made up at run time.
- Lenient parsing: real files are messy (partial exports, drafts, hand edits, files cut short). `parse` must never \
raise because one record is malformed or because the file's ending is missing or cut off. Skip the bad record, or \
keep the fields of it that do parse (the rest null), add a short note on it to the result's optional top-level \
`warnings` list (strings, one per record, e.g. "record 12: unreadable date field, skipped"), and go on with the next record. Do not \
check that the structure is complete; never repair, guess or invent a value. Notes on problems go only in `warnings`, \
never in texts or tables. Handle generically: a byte-order mark, CRLF or CR line ends, lines continued on the next \
line (folded lines), irregular whitespace, blank lines, upper or lower case keys, and a byte sequence that is not \
valid in the file's encoding (decode with errors="replace"). Only a file that cannot be read at all (not this format, \
or a compressed or binary container cut short) may raise.
- Available: the Python standard library and these preinstalled packages: {libraries}. Other common third-party \
packages may be importable; guard optional imports and fall back to the standard library. Nothing can be installed.
- Return only JSON types (dict, list, str, int, float, None): no NaN or infinity, no booleans in table cells (use \
0/1 or text), no bytes, datetime or Decimal objects.
- Importing the module must do nothing but define things; all work happens inside `parse`.

Your module is checked automatically on the sample file. It must finish within {timeout:g} s and {memory} MB; the \
result must match the contract; at least {coverage:.0%} of the numbers, dates and capitalised words in the file's \
text must appear in the result; at most {skip:.0%} of the records may be skipped or partly read (each listed in \
`warnings`; more means the module misreads the format); {samples} randomly sampled cell values and text passages must all be found in the \
file; two runs must give identical results; and on a copy of the file cut to {cut:.0%} of its bytes `parse` must \
return the complete records before the cut (the cut one skipped or partly read) without raising, never changed or \
invented content (only a container that cannot be read once cut may raise). If a check fails you get the report and \
another try.

Reply with the complete module in one ```python code block and nothing else."""

USER_PROMPT = """Probe of the sample file (signature, size, structure summary and the first bytes):
```json
{probe}
```"""

RETRY_PROMPT = """

{context}

Previous module:
```python
{code}
```

{report}

Reply with the complete corrected module."""

OTHERS_PROMPT = """

Other files of this format that the previous version already parses; the corrected module must still give each of \
them the same records (the first bytes of each):
{files}"""

RETRY_CONTEXT = "Attempt {attempt} of {max_attempts}. Your previous module failed the checks below; fix every failure."
REUSE_CONTEXT = (
    "A parser registered for this format failed the checks on this new file of the same format (the probe above). "
    "Fix it so it handles this file and still handles the files the previous version handled."
)
LENIENT_RULE = (
    "The module raised an exception (traceback above). Lenient parsing: `parse` must never raise because one record "
    "is malformed or because the file's ending is missing or cut off. Skip the bad record (or keep the fields of it "
    "that do parse, the rest null), add a short note on it to the result's `warnings` list, and go on with the next "
    "record; never repair, guess or invent a value."
)

_FENCE = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_OPEN_FENCE = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*)\Z", re.DOTALL | re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_DEF_PARSE = re.compile(r"^def parse\s*\(", re.MULTILINE)


@dataclass
class Feedback:
    """What the writer is told about the last attempt."""

    code: str
    report: str  # CheckReport.to_text() or a note on why the reply had no module
    context: str  # RETRY_CONTEXT (formatted) or REUSE_CONTEXT


@dataclass
class WriterReply:
    code: str | None
    problem: str | None  # why no module could be taken from the reply
    content: str
    model: str
    endpoint: str
    finish_reason: str | None


def extract_code(content: str | None) -> tuple[str | None, str | None]:
    """(module source, None) from a reply, or (None, problem)."""
    text = _THINK.sub("", content or "")
    blocks = _FENCE.findall(text)
    if not blocks and (m := _OPEN_FENCE.search(text)):
        blocks = [m.group(1)]  # reply cut off before the closing fence
    with_parse = [b for b in blocks if _DEF_PARSE.search(b)]
    if with_parse:
        return with_parse[0].strip() + "\n", None
    if not blocks and _DEF_PARSE.search(text):
        return text.strip() + "\n", None
    return None, "the reply has no ```python code block that defines `def parse(path)`"


def result_schema() -> dict:
    """The contract's JSON Schema plus the optional top-level `warnings` list of a generated parser's result."""
    schema = json_schema()  # a fresh dict: its descriptions are made format-neutral for the writer
    table = schema["properties"]["tables"]["items"]["properties"]
    table["origin"] = {**table["origin"], "description": "where in the file the table comes from, e.g. 'section:1'"}
    text = schema["properties"]["texts"]["items"]["properties"]
    text["page"] = {**text["page"], "description": "page number, when the file has pages"}
    text["section"] = {**text["section"], "description": "heading or section title the text belongs to"}
    schema["properties"] = {**schema["properties"], "warnings": {
        "type": ["array", "null"], "items": {"type": "string"},
        "description": "records skipped or only partly read (lenient parsing); not content",
    }}  # fmt: skip
    return schema


def system_prompt(settings: ParsergenSettings, libraries: list[str]) -> str:
    """`libraries`: the sandbox's installed packages; only the general-purpose ones are named (no format-specific
    package is advertised to the writer)."""
    return SYSTEM_PROMPT.format(
        schema=json.dumps(result_schema(), indent=1), libraries=", ".join(prompt_libraries(libraries)) or "(none)",
        timeout=settings.timeout_s, memory=settings.memory_mb, coverage=settings.min_coverage,
        samples=settings.roundtrip_samples, cut=settings.truncate_fraction, skip=settings.max_skip_share,
    )  # fmt: skip


def build_messages(
    probe: Probe, settings: ParsergenSettings, libraries: list[str], feedback: Feedback | None = None,
    others: list[tuple[str, str]] | None = None,
) -> list[dict]:  # fmt: skip
    """`others`: (file name, first bytes) of files the registered parser already parses (multi-sample regeneration)."""
    user = USER_PROMPT.format(probe=json.dumps(probe.to_json(), indent=1, ensure_ascii=False))
    if others:
        user += OTHERS_PROMPT.format(files="\n".join(f"{name}:\n```\n{head}\n```" for name, head in others))
    if feedback is not None:
        user += RETRY_PROMPT.format(context=feedback.context, code=feedback.code.rstrip(), report=feedback.report)
    return [{"role": "system", "content": system_prompt(settings, libraries)}, {"role": "user", "content": user}]


def write_parser(
    llm: LLMClient, settings: ParsergenSettings, probe: Probe, libraries: list[str], feedback: Feedback | None = None,
    others: list[tuple[str, str]] | None = None,
) -> WriterReply:  # fmt: skip
    messages = build_messages(probe, settings, libraries, feedback, others)
    res = llm.chat(settings.role, messages, temperature=0, max_tokens=settings.max_tokens, component=COMPONENT,
                   extra_body=thinking_kwargs(settings.thinking))  # fmt: skip
    code, problem = extract_code(res.content)
    if problem and res.finish_reason == "length":
        problem += f" (the reply was cut off at {settings.max_tokens} tokens; write a shorter module)"
    return WriterReply(code, problem, res.content or "", res.model, res.endpoint, res.finish_reason)
