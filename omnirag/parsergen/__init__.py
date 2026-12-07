"""Parser generation for unseen formats (proposal 5.5, ALGORITHM section 3 item 5, ledger D2.8).

`ParserGenerator` is the ingestion pipeline's `unknown_handler` (used when `components.parsergen` is on):

    probe -> registry lookup -> [re-check the registered parser on this file] -> generate (writer -> sandbox checks,
    report fed back, <= parsergen.max_attempts) -> register -> the accepted run's result as a ParsedSource

Generated code only ever runs in the sandbox (`parsergen.sandbox`: docker | local). Every run's result is normalised
before the checks (omnirag/parsergen/normalise.py: structured cells as JSON text, all-empty rows dropped), so the
stored result is the checked one; what the normalisation changed becomes notes on the file. Parsers follow a
lenient-parsing contract (omnirag/parsergen/writer.py, checks.py): a malformed record or a cut-off ending is skipped or
partly read and listed in the result's optional `warnings` (they become notes on the file), never a reason to raise; a
module that raises is retried with the traceback and the rule restated.

Robustness across the files of one format (one signature) within a run:
- a failed generation does not give the format up: each later file of the signature gets its own generation, up to
  `parsergen.max_generations_per_format` per run (a failing writer model, `llm_error`, still stops the signature);
- a registered parser that fails on a new file is regenerated (its code and check report as feedback, plus the first
  bytes of up to MAX_SAMPLE_FILES files it already parsed in this run), at most `parsergen.max_regenerations_per_format`
  times per signature per run. The new parser replaces the registered one only when it passes every check on the new
  file and still passes on up to MAX_REGRESSION_FILES files the old one parsed in this run, their row counts unchanged
  (+- `parsergen.regression_row_tol`); otherwise the old parser stays and the new file is degraded. Only files of
  this run are re-checked: a parser registered in an earlier ingest that fails on its first file of this run is
  replaced without a regression check (the files it parsed then are not re-parsed);
- salvage (`parsergen.salvage`): when no attempt passes but the best one (or the registered parser's result on the
  file) failed only on coverage, at `parsergen.salvage_min_coverage` or more, its tables are stored together with the
  file's plain text, each table captioned "partially parsed: N records; full text also available" (the caption reaches
  the source card), and the outcome is `partial` (degraded reason `parsergen: partial`, not a plain-text fallback);
- `retry_candidates()` / `retry()`: the pipeline retries, once at the end of the ingest, the files whose generation
  failed (or was only partial) when a parser for their signature was registered later in the run.

When nothing is accepted the handler returns None and leaves a note in `detection.meta["warnings"]` and the reason in
`detection.meta["parsergen_outcome"]` (`sandbox_unavailable | llm_error | checks_failed`); the pipeline then reads the
file as plain text (or skips it if binary), reports the note as a warning and marks the source degraded
(omnirag/ingest/degraded.py), so a transient failure is retried on the next ingest.

`preflight()` checks the sandbox once before ingestion: when it is unavailable a loud warning is logged and every file
that needs a generated parser is stored as degraded (`sandbox_unavailable`) without spending model calls.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from omnirag.config import Config, ConfigError
from omnirag.ingest.contract import ParsedSource, ParsedText, parse_json
from omnirag.ingest.degraded import CHECKS_FAILED, LLM_ERROR, OUTCOME_KEY, SANDBOX_UNAVAILABLE
from omnirag.llm import LLMClient, LLMError
from omnirag.parsergen.checks import CheckReport, run_checks
from omnirag.parsergen.probe import Probe, decode_text, probe_file, read_head
from omnirag.parsergen.registry import ParserStore, RegisteredParser
from omnirag.parsergen.sandbox import (
    DockerSandbox,
    LocalSubprocessSandbox,
    RunResult,
    Sandbox,
    SandboxUnavailable,
    make_sandbox,
)
from omnirag.parsergen.writer import LENIENT_RULE, RETRY_CONTEXT, REUSE_CONTEXT, Feedback, write_parser
from omnirag.trace import Tracer

if TYPE_CHECKING:
    from omnirag.ingest.router import Detection

__all__ = [
    "CheckReport", "DockerSandbox", "LocalSubprocessSandbox", "ParserGenerator", "ParserStore", "Probe",
    "RegisteredParser", "RunResult", "Sandbox", "SandboxUnavailable", "make_sandbox", "make_unknown_handler",
    "probe_file", "run_checks",
]  # fmt: skip

PARTIAL = "partial"  # outcome and degraded reason of a salvaged (partially parsed) file
_DEGRADED = {"sandbox_unavailable": SANDBOX_UNAVAILABLE, "llm_error": LLM_ERROR, "failed": CHECKS_FAILED,
             "regeneration_capped": CHECKS_FAILED, "generation_capped": CHECKS_FAILED}  # fmt: skip
log = logging.getLogger(__name__)
RESERVED_META = frozenset({"temp_dirs", "parser", "parsergen", "images", "warnings", "extension_mismatch"})
META_MAX_CHARS = 10_000
MAX_REGRESSION_FILES = 8  # files the old parser parsed in this run that a regenerated parser is checked on
MAX_SAMPLE_FILES = 3  # of them shown to the writer (first bytes; together at most `parsergen.sample_bytes`)
NOTE_WARNINGS = 10  # a parser's `warnings` quoted in the file's note (all are counted)
_FORMAT = re.compile(r"[a-z0-9][a-z0-9_.+-]{0,31}")


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _code_sha(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


def _row_count(output: dict) -> int:
    tables = output.get("tables") if isinstance(output, dict) else None
    return sum(len(t.get("rows") or []) for t in tables or [] if isinstance(t, dict))


def _file_text(path: Path) -> str | None:
    """The file as text, as the plain-text fallback reads it (UTF-8, else latin-1); None for binary content."""
    data = Path(path).read_bytes()
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


@dataclass
class _Parsed:
    """A file the registered parser of a signature parsed in this run, and its row count then."""

    path: Path
    rows: int


@dataclass
class _Accepted:
    output: dict  # the result (normalised, without `warnings`)
    outcome: str  # generated | regenerated | reused | partial
    warnings: list[str]
    coverage: float | None = None  # partial: the salvaged result's coverage
    normalised: list[str] = field(default_factory=list)  # what normalising the result changed (become file notes)


def _accepted(report: CheckReport, path: Path, outcome: str, coverage: float | None = None) -> _Accepted:
    """The report's result for `path` (normalised by the checks) with its warnings and normalisation notes."""
    key = str(path)
    return _Accepted(report.outputs[key], outcome, report.warnings.get(key, []), coverage,
                     report.normalised.get(key, []))  # fmt: skip


class ParserGenerator:
    """Callable `(path, detection) -> ParsedSource | None` for `ingest(..., unknown_handler=...)`."""

    def __init__(
        self, config: Config, llm: LLMClient, tracer: Tracer, index_dir: str | Path, *,
        sandbox: Sandbox | None = None, now: Callable[[], str] | None = None,
    ) -> None:  # fmt: skip
        self.settings = config.parsergen
        try:
            config.endpoint_for(self.settings.role)
        except KeyError as e:
            raise ConfigError(f"parsergen.role: {e.args[0]}") from None
        self.llm, self.tracer = llm, tracer
        self.sandbox = sandbox if sandbox is not None else make_sandbox(self.settings)
        self.store = ParserStore(Path(index_dir))
        self.now = now or _utc_now
        self.last_notes: list[str] = []
        self.unavailable: str | None = None  # set by preflight(): the sandbox cannot run in this ingest
        self._gave_up: dict[str, str] = {}  # signature -> degraded reason: the writer model failed in this run
        self._generations: Counter[str] = Counter()  # signature -> generations without a registered parser, this run
        self._regenerations: Counter[str] = Counter()  # signature -> regenerations of its registered parser, this run
        self._parsed: dict[str, list[_Parsed]] = {}  # signature -> files its registered parser parsed in this run
        # files with no (or only a partial) parse in this run -> (signature, code sha of the parser registered then)
        self._failed: dict[Path, tuple[str, str | None]] = {}

    def preflight(self) -> str | None:
        """Check the sandbox once before ingestion; the warning (also logged) when it is unavailable, else None."""
        try:
            self.sandbox.ensure_available()
        except SandboxUnavailable as e:
            self.unavailable = (
                f"parser generation is OFF for this ingest: the {self.sandbox.mode} sandbox is unavailable ({e}); "
                "files that need a generated parser are stored as plain text and marked degraded "
                "(sandbox_unavailable), re-processed on the next ingest"
            )
            log.warning(self.unavailable)
        return self.unavailable

    def __call__(self, path: Path, detection: Detection | None = None) -> ParsedSource | None:
        path = Path(path)
        notes: list[str] = []
        self.last_notes = notes
        if self.unavailable is not None:
            notes.append("parser generation skipped: the sandbox is unavailable (see the ingest warning)")
            if detection is not None:
                detection.meta.setdefault("warnings", []).extend(notes)
                detection.meta[OUTCOME_KEY] = SANDBOX_UNAVAILABLE
            return None
        probe = probe_file(path, self.settings.sample_bytes, self.settings.dump_max_chars)
        span_input = {
            "file": path.name, "detected": detection.format if detection is not None else None,
            "signature": probe.signature, "signature_hash": probe.signature_hash,
        }  # fmt: skip
        with self.tracer.span("parsergen", "step", name=path.name, input=span_input) as span:
            try:
                parsed, outcome = self._parse(path, probe, notes)
            except SandboxUnavailable as e:
                parsed, outcome = None, "sandbox_unavailable"
                notes.append(f"parser generation skipped: {e}")
            except LLMError as e:  # the endpoint is failing: do not retry this signature for every file
                parsed, outcome = None, "llm_error"
                self._gave_up[probe.signature_hash] = LLM_ERROR
                notes.append(f"parser generation stopped: the writer model call failed: {e}")
            span.set_output({"outcome": outcome, "notes": notes, "format": parsed.format if parsed else None})
        if detection is not None and parsed is None:
            if notes:
                detection.meta.setdefault("warnings", []).extend(notes)
            reason = self._gave_up.get(probe.signature_hash) if outcome == "gave_up" else _DEGRADED.get(outcome)
            if reason:
                detection.meta[OUTCOME_KEY] = reason
        elif detection is not None and outcome == PARTIAL:
            detection.meta[OUTCOME_KEY] = PARTIAL
        return parsed

    def _parse(self, path: Path, probe: Probe, notes: list[str]) -> tuple[ParsedSource | None, str]:
        s, h = self.settings, probe.signature_hash
        entry = self.store.lookup(h)
        if entry is not None:
            report = run_checks(self.sandbox, entry.code, [path], s, self.tracer, full=False)
            if report.passed:
                accepted = _accepted(report, path, "reused")
                self._note_parsed(h, path, accepted.output)
                return self._source(accepted, path, probe, notes), "reused"
            return self._regenerate(path, probe, entry, report, notes)
        if h in self._gave_up:
            notes.append(f"parser generation for this format (signature {h}) stopped in this run "
                         f"({self._gave_up[h]})")  # fmt: skip
            return None, "gave_up"
        n = self._generations[h]
        if n >= s.max_generations_per_format:
            notes.append(
                f"parser generation for this format (signature {h}) already failed on {n} file(s) in this run "
                f"(parsergen.max_generations_per_format = {s.max_generations_per_format}); not tried for this file"
            )
            self._failed[path] = (h, None)
            return None, "generation_capped"
        self.sandbox.ensure_available()  # before spending model calls
        self._generations[h] += 1
        if n:
            notes.append(f"parser generation for this format (signature {h}) failed on {n} earlier file(s) in this "
                         "run; generating again from this file")  # fmt: skip
        return self._finish(path, probe, self._generate(path, probe, None, None, notes), None, notes)

    def _regenerate(
        self, path: Path, probe: Probe, entry: RegisteredParser, report: CheckReport, notes: list[str]
    ) -> tuple[ParsedSource | None, str]:
        """A registered parser failed on this file: regenerate it (capped), salvage, or give the file up."""
        s, h = self.settings, probe.signature_hash
        sha = _code_sha(entry.code)
        n = self._regenerations[h]
        why, outcome = None, "gave_up"
        if h in self._gave_up:
            why = f"parser generation stopped in this run ({self._gave_up[h]})"
        elif n >= s.max_regenerations_per_format:
            why = (f"was already regenerated {n} time(s) in this run (parsergen.max_regenerations_per_format = "
                   f"{s.max_regenerations_per_format}); not regenerated again")  # fmt: skip
            outcome = "regeneration_capped"
        if why is not None:
            notes.append(f"registered parser {h} failed on this file ({report.summary()}) and {why}")
            salvage = self._salvageable(report, path)
            if salvage is not None:
                return self._finish(path, probe, self._partial(salvage, notes), sha, notes)
            self._failed[path] = (h, sha)
            return None, outcome
        notes.append(f"registered parser {h} failed on this file ({report.summary()}); regenerating it")
        text = report.to_text() + (f"\n\n{LENIENT_RULE}" if report.raised else "")
        self.sandbox.ensure_available()
        self._regenerations[h] += 1
        earlier = [p for p in self._parsed.get(h, []) if p.path != path and p.path.is_file()][:MAX_REGRESSION_FILES]
        feedback = Feedback(entry.code, text, REUSE_CONTEXT)
        accepted = self._generate(path, probe, feedback, entry, notes, earlier, report)
        if accepted is None or accepted.outcome == PARTIAL:
            notes.append(f"the registered parser {h} is kept for the files it parses")
        return self._finish(path, probe, accepted, sha, notes)

    def _finish(
        self, path: Path, probe: Probe, accepted: _Accepted | None, sha: str | None, notes: list[str]
    ) -> tuple[ParsedSource | None, str]:
        if accepted is None or accepted.outcome == PARTIAL:
            self._failed[path] = (probe.signature_hash, sha)  # retried at the end if a parser is registered later
        if accepted is None:
            return None, "failed"
        return self._source(accepted, path, probe, notes), accepted.outcome

    def _note_parsed(self, h: str, path: Path, output: dict) -> None:
        files = self._parsed.setdefault(h, [])
        if len(files) < MAX_REGRESSION_FILES and all(p.path != path for p in files):
            files.append(_Parsed(path, _row_count(output)))

    def _salvageable(self, report: CheckReport | None, path: Path) -> _Accepted | None:
        """The report's result when coverage is its only failed check and reaches `salvage_min_coverage`, with rows."""
        s = self.settings
        if report is None or not s.salvage:
            return None
        cov = report.only_failed("coverage")
        output = report.outputs.get(str(path))
        if cov is None or cov.value is None or cov.value < s.salvage_min_coverage or not output:
            return None
        if _row_count(output) == 0:
            return None
        return _accepted(report, path, PARTIAL, cov.value)

    def _partial(self, salvage: _Accepted, notes: list[str]) -> _Accepted:
        s = self.settings
        notes.append(
            f"partially parsed: the best parser covered {salvage.coverage:.0%} of the file's numbers, dates and "
            f"capitalised words (need {s.min_coverage:.0%}; salvage from {s.salvage_min_coverage:.0%}): its tables are "
            "stored with the file's full text"
        )
        return salvage

    def _heads(self, files: list[_Parsed]) -> list[tuple[str, str]]:
        """(name, first bytes) of earlier-parsed files for the writer, together within `sample_bytes`."""
        budget = max(1, self.settings.sample_bytes // max(1, len(files)))
        out = []
        for p in files:
            try:
                data = read_head(p.path, budget)
            except OSError:
                continue
            text = decode_text(data)
            out.append((p.path.name, text if text is not None else "(binary) " + data[: budget // 3].hex(" ")))
        return out

    def _regression(self, code: str, earlier: list[_Parsed]) -> tuple[str | None, list[int]]:
        """(None, new row counts) when the candidate still parses every earlier file with the same row count
        (+- `regression_row_tol`), else (a report for the writer, row counts)."""
        tol = self.settings.regression_row_tol
        problems, rows = [], []
        for p in earlier:
            report = run_checks(self.sandbox, code, [p.path], self.settings, self.tracer, full=False)
            if not report.passed:
                problems.append(f"- {p.path.name}: {report.summary()}")
                rows.append(p.rows)
                continue
            n = _row_count(report.outputs[str(p.path)])
            rows.append(n)
            if abs(n - p.rows) > tol:
                allowed = f" (allowed difference {tol})" if tol else ""
                problems.append(f"- {p.path.name}: {n} rows, the previous version gave {p.rows}{allowed}")
        if not problems:
            return None, rows
        head = ("Regression check (FAIL): the module passes on the new file but not on every file the previous version "
                "parsed (each must pass the checks with the same number of rows):")  # fmt: skip
        return "\n".join([head, *problems]), rows

    def _generate(
        self, path: Path, probe: Probe, feedback: Feedback | None, replaces: RegisteredParser | None,
        notes: list[str], earlier: list[_Parsed] | None = None, fallback: CheckReport | None = None,
    ) -> _Accepted | None:  # fmt: skip
        """Writer attempts until one passes (and, regenerating, passes the regression check on `earlier`); else the
        best salvageable result (an attempt's or the registered parser's `fallback` report), else None."""
        s, h = self.settings, probe.signature_hash
        earlier = earlier or []
        libraries = self.sandbox.libraries()
        others = self._heads(earlier[:MAX_SAMPLE_FILES]) if earlier else None
        best = self._salvageable(fallback, path)
        history: list[dict] = []
        for attempt in range(1, s.max_attempts + 1):
            reply = write_parser(self.llm, s, probe, libraries, feedback, others)
            retry = RETRY_CONTEXT.format(attempt=attempt + 1, max_attempts=s.max_attempts)
            if reply.code is None:
                history.append({"attempt": attempt, "passed": False, "summary": reply.problem})
                feedback = Feedback(reply.content[-4000:] or "(empty reply)", f"Problem: {reply.problem}.", retry)
                continue
            report = run_checks(self.sandbox, reply.code, [path], s, self.tracer)
            regression, rows = self._regression(reply.code, earlier) if report.passed and earlier else (None, [])
            passed = report.passed and regression is None
            summary = report.summary() if not report.passed else (
                "regression: " + regression.splitlines()[1][2:] if regression else report.summary()
            )  # fmt: skip
            history.append({"attempt": attempt, "passed": passed, "summary": summary})
            if passed:
                output = report.outputs[str(path)]
                self.store.save(h, reply.code, {
                    "signature": probe.signature, "format": output.get("format"), "sample": path.name,
                    "sample_bytes": probe.size, "role": s.role, "model": reply.model, "endpoint": reply.endpoint,
                    "sandbox": self.sandbox.mode, "attempts": attempt, "attempt_history": history,
                    "checks": report.to_json(), "created_at": self.now(),
                    "code_sha256": _code_sha(reply.code),
                    "replaces": replaces.meta.get("code_sha256") if replaces is not None else None,
                    "regression_files": [p.path.name for p in earlier],
                })  # fmt: skip
                self._parsed[h] = [_Parsed(p.path, n) for p, n in zip(earlier, rows, strict=True)]
                self._note_parsed(h, path, output)
                outcome = "regenerated" if replaces is not None else "generated"
                return _accepted(report, path, outcome)
            cand = self._salvageable(report, path)
            if cand is not None and (best is None or (cand.coverage or 0) > (best.coverage or 0)):
                best = cand
            text = report.to_text()
            if regression:
                text += "\n\n" + regression
            if report.raised:
                text += "\n\n" + LENIENT_RULE
            feedback = Feedback(reply.code, text, retry)
        notes.append(
            f"no generated parser passed the checks in {s.max_attempts} attempts (last: {history[-1]['summary']})"
        )
        return self._partial(best, notes) if best is not None else None

    def retry_candidates(self) -> list[Path]:
        """Files whose generation failed (or was only partial) in this run while a parser for their signature was
        registered after that; each file is returned once (the pipeline retries them at the end of the ingest)."""
        out = []
        for path, (h, sha) in list(self._failed.items()):
            entry = self.store.lookup(h)
            if entry is not None and _code_sha(entry.code) != sha:
                out.append(path)
                del self._failed[path]
        return out

    def retry(self, path: Path, detection: Detection | None = None) -> ParsedSource | None:
        """End-of-ingest retry of one of `retry_candidates()`: the registered parser only (no model call); the parse
        when it passes the checks, else None with a note in `detection.meta["warnings"]`."""
        path = Path(path)
        notes: list[str] = []
        self.last_notes = notes
        probe = probe_file(path, self.settings.sample_bytes, self.settings.dump_max_chars)
        h = probe.signature_hash
        entry = self.store.lookup(h)
        parsed = None
        span_input = {"file": path.name, "signature_hash": h, "retry": True}
        with self.tracer.span("parsergen", "step", name=path.name, input=span_input) as span:
            if entry is not None and self.unavailable is None:
                try:
                    report = run_checks(self.sandbox, entry.code, [path], self.settings, self.tracer, full=False)
                except SandboxUnavailable as e:
                    report = None
                    notes.append(f"end-of-ingest parser retry skipped: {e}")
                if report is not None and report.passed:
                    output = report.outputs[str(path)]
                    self._note_parsed(h, path, output)
                    notes.append(f"parsed at the end of the ingest by the parser registered later in this run for its "
                                 f"format (signature {h})")  # fmt: skip
                    parsed = self._source(_accepted(report, path, "reused"), path, probe, notes)
                elif report is not None:
                    notes.append(f"end-of-ingest retry: the parser registered later in this run for this format "
                                 f"(signature {h}) fails on this file too ({report.summary()})")  # fmt: skip
            span.set_output({"outcome": "reused" if parsed else "failed", "notes": notes})
        if parsed is None and detection is not None and notes:
            detection.meta.setdefault("warnings", []).extend(notes)
        return parsed

    def _source(self, accepted: _Accepted, path: Path, probe: Probe, notes: list[str]) -> ParsedSource:
        """The accepted result as a ParsedSource; untrusted fields that steer the pipeline are sanitised."""
        parsed, problems = parse_json(accepted.output)
        if parsed is None:  # the checks validated this exact output
            raise RuntimeError(f"accepted parser output does not parse: {problems[:3]}")
        h = probe.signature_hash
        fmt = parsed.format.strip().lower()
        if not _FORMAT.fullmatch(fmt):
            ext = probe.signature["extension"].lstrip(".")
            fmt = ext if _FORMAT.fullmatch(ext) else "generated"
        parsed.format = fmt
        parsed.title = (parsed.title or "").strip()[:300] or None
        parsed.images = []
        meta = {k: v for k, v in parsed.meta.items() if k not in RESERVED_META}
        if len(json.dumps(meta, ensure_ascii=False)) > META_MAX_CHARS:
            notes.append(f"the generated parser's meta was dropped (over {META_MAX_CHARS} characters)")
            meta = {}
        if w := accepted.warnings:
            quoted = "; ".join(w[:NOTE_WARNINGS]) + (f"; ... ({len(w) - NOTE_WARNINGS} more)" if len(w) > NOTE_WARNINGS
                                                     else "")  # fmt: skip
            notes.append(f"the parser skipped or partly read {len(w)} record(s): {quoted}")
        notes.extend(accepted.normalised)  # e.g. "column 'x': 3 structured values stored as JSON text"
        pg: dict = {"signature_hash": h, "outcome": accepted.outcome}
        if accepted.outcome == PARTIAL:
            self._keep_full_text(parsed, path)
            pg["coverage"] = round(accepted.coverage or 0.0, 3)
            meta["parser"] = f"generated-partial:{h}"
        else:
            meta["parser"] = f"generated:{h}"
        meta["parsergen"] = pg
        if notes:
            meta["warnings"] = list(notes)
        parsed.meta = meta
        return parsed

    @staticmethod
    def _keep_full_text(parsed: ParsedSource, path: Path) -> None:
        """Salvage: the tables (captioned as partial) and their descriptions, plus the whole file as plain text, which
        replaces the parser's own texts; a binary file has no plain text, so the parser's texts are kept."""
        full = _file_text(path)
        has_full = bool(full and full.strip())
        n = sum(len(t.rows) for t in parsed.tables)
        note = f"partially parsed: {n} records" + ("; full text also available" if has_full else "")
        for t in parsed.tables:
            t.caption = f"{note}. {t.caption.strip()}" if t.caption and t.caption.strip() else note
        if has_full:
            parsed.texts = [t for t in parsed.texts if t.kind == "table_text"] + [ParsedText(str(full))]


def make_unknown_handler(
    config: Config, llm: LLMClient, tracer: Tracer, index_dir: str | Path, *, sandbox: Sandbox | None = None,
    now: Callable[[], str] | None = None,
) -> ParserGenerator | None:  # fmt: skip
    """The pipeline's `unknown_handler`, or None when `components.parsergen` is off."""
    if not config.enabled("parsergen"):
        return None
    return ParserGenerator(config, llm, tracer, index_dir, sandbox=sandbox, now=now)
