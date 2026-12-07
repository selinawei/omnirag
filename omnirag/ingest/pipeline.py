"""Ingestion pipeline: walk a corpus, parse each file, read its images and write sources, tables and chunks."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from omnirag.config import Config
from omnirag.ingest import degraded as dg
from omnirag.ingest.cards import TABLE_NOTES_KEY
from omnirag.ingest.chunker import chunk
from omnirag.ingest.contract import ParsedImage, ParsedSource, ParsedTable, ParsedText
from omnirag.ingest.parsers.tabular import _blank
from omnirag.ingest.parsers.tabular import HEADER_MODE
from omnirag.ingest.router import Detection, ParserRegistry, detect
from omnirag.ingest.vision import ImageReading, VisionCache, approx_table, describe_image
from omnirag.llm import BudgetExceeded, LLMClient
from omnirag.store import unions
from omnirag.store.schema import ChunkSpec, SourceInfo
from omnirag.store.store import Store
from omnirag.trace import Tracer
from omnirag.versions import record_diff

SKIP_DIRS = frozenset({"_gen"})  # corpus-generator ground truth: never ingested
PLAIN_TEXT_EXTS = (".txt",)  # plain text by definition: parsed directly, never sent to parser generation
VISION_CACHE_FILE = "vision_cache.json"
STATUSES = ("ingested", "updated", "unchanged", "skipped", "failed", "removed")

UnknownHandler = Callable[[Path, Detection], ParsedSource | None]


@dataclass
class FileReport:
    relpath: str
    status: str = "failed"  # one of STATUSES
    format: str | None = None
    parser: str | None = None
    source_id: str | None = None
    tables: int = 0
    rows: int = 0
    chunks: int = 0
    images: int = 0  # images described and stored
    warnings: list[str] = field(default_factory=list)
    reason: str | None = None  # why the file was skipped or failed
    degraded: dict[str, str] = field(default_factory=dict)  # what the stored source lacks (omnirag/ingest/degraded.py)
    seconds: float = 0.0
    version: int | None = None  # the stored version of the file (omnirag/versions.py)
    previous: str | None = None  # the source id this ingest archived or replaced (changed or removed file)


@dataclass
class IngestReport:
    root: str
    files: list[FileReport]
    seconds: float
    warnings: list[str] = field(default_factory=list)  # run-level warnings (e.g. the parser sandbox is unavailable)
    embed_truncated: int = 0  # chunks whose embed input was cut to `retrieval.embed_max_chars` (set by OmniRAG.ingest)

    def summary(self) -> dict:
        counts = Counter(f.status for f in self.files)
        totals = {k: sum(getattr(f, k) for f in self.files) for k in ("tables", "rows", "chunks", "images")}
        degraded = sum(1 for f in self.files if f.degraded and f.status in ("ingested", "updated"))
        statuses = {s: counts[s] for s in STATUSES if s != "removed" or counts[s]}  # `removed` only when there are
        extra = {"embed_truncated": self.embed_truncated} if self.embed_truncated else {}
        return {"files": len(self.files), **statuses, **totals, "degraded": degraded, **extra,
                "seconds": self.seconds}  # fmt: skip


@dataclass
class _KeptImage:
    file: str  # name under <index_dir>/images/<source_id>/
    page: int | None
    sha256: str
    src: Path


@dataclass
class _Unit:
    """Texts chunked together, with the tables their `table_index` values point into (the document, or one image)."""

    texts: list[ParsedText]
    tables: list[ParsedTable]


def iter_corpus(root: Path, exclude: Path | None = None) -> list[Path]:
    """Files under `root` sorted by relative path; hidden entries, `_gen/` and the `exclude` directory skipped."""
    root = Path(root)
    exclude = exclude.resolve() if exclude is not None else None
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        dirnames[:] = [
            n for n in dirnames
            if not n.startswith(".") and n not in SKIP_DIRS and (d / n).resolve() != exclude
        ]  # fmt: skip
        out.extend(d / n for n in filenames if not n.startswith("."))
    return sorted(out, key=lambda p: p.relative_to(root).as_posix())


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def plain_text(path: Path) -> ParsedSource | None:
    """The whole file as one text block (UTF-8, else latin-1); None for binary content."""
    data = Path(path).read_bytes()
    if b"\0" in data:
        return None
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return ParsedSource(format="text", title=Path(path).name, texts=[ParsedText(text)])


def _row_text(table: ParsedTable) -> str:
    """`col=value; …` per row (units after the value), preceded by the caption if any."""
    lines = [table.caption] if table.caption else []
    for row in table.rows:
        cells = [
            f"{c.name}={v}" + (f" {c.unit}" if c.unit else "")
            for c, v in zip(table.columns, row, strict=False)
            if not _blank(v)
        ]  # fmt: skip
        if cells:
            lines.append("; ".join(cells))
    return "\n".join(lines)


def tables_as_text(texts: list[ParsedText], tables: list[ParsedTable]) -> list[ParsedText]:
    """Ablation `components.two_paths = false`: each table becomes row text in place of its table text."""
    out: list[ParsedText] = []
    done: set[int] = set()
    for t in texts:
        i = t.table_index
        if t.kind == "table_text" and i is not None and 0 <= i < len(tables):
            if i not in done:
                out.append(ParsedText(_row_text(tables[i]), t.page, t.section))
                done.add(i)
            continue
        out.append(t)
    out.extend(ParsedText(_row_text(tbl)) for i, tbl in enumerate(tables) if i not in done)
    return out


def _image_unit(reading: ImageReading, image: ParsedImage, label: str) -> _Unit:
    texts: list[ParsedText] = []
    caption = "\n".join(s.strip() for s in (image.caption_hint, reading.caption) if s and s.strip())
    if caption:
        texts.append(ParsedText(caption, image.page, None, "image_caption"))
    if reading.ocr_text:
        texts.append(ParsedText(reading.ocr_text, image.page, None, "ocr"))
    table = approx_table(reading)
    if table is None:
        return _Unit(texts, [])
    cols = ", ".join(c.name for c in table.columns)
    desc = f"{label}: approximate data table read from the image: columns {cols}; {len(table.rows)} rows"
    texts.append(ParsedText(desc, image.page, None, "table_text", 0))
    return _Unit(texts, [table])


def _remove_temp_dirs(parsed: ParsedSource, rep: FileReport) -> None:
    """Delete the parse's temp dirs; only directories inside the system temp directory are ever removed."""
    dirs = parsed.meta.get("temp_dirs")
    tmp_root = Path(tempfile.gettempdir()).resolve()
    for d in dirs if isinstance(dirs, list) else []:
        p = Path(str(d)).resolve()
        if tmp_root not in p.parents:
            rep.warnings.append(f"temp dir {d} is outside the system temp directory; not removed")
            continue
        shutil.rmtree(p, ignore_errors=True)


class _Ingestor:
    def __init__(
        self, store: Store, config: Config, llm: LLMClient, tracer: Tracer, unknown_handler: UnknownHandler | None,
        retry_degraded: bool = False, reprocess_degraded: bool = True,
    ):  # fmt: skip
        self.store, self.llm, self.tracer = store, llm, tracer
        self.unknown_handler = unknown_handler if config.enabled("parsergen") else None
        self.retry_degraded = retry_degraded
        self.reprocess_degraded = reprocess_degraded or retry_degraded
        self.max_retries = config.ingest.max_degraded_retries
        self.sandbox_down = getattr(self.unknown_handler, "unavailable", None) is not None
        self.two_paths = config.enabled("two_paths")
        self.words = int(config.retrieval["chunk_words"])
        self.overlap = int(config.retrieval["overlap_words"])
        self.registry = ParserRegistry()
        self.cache = VisionCache(store.index_dir / VISION_CACHE_FILE)
        self.config = config
        self.versions = config.enabled("versions")  # a changed or removed file's stored version is kept as archived
        self.known = {s.relpath: s for s in store.list_sources(archived=False)}

    def file(self, root: Path, path: Path) -> FileReport:
        rel = path.relative_to(root).as_posix()
        rep = FileReport(rel)
        t0 = time.perf_counter()
        try:
            with self.tracer.span("ingest", "step", name=rel, input={"relpath": rel}) as span:
                self._file(path, rel, rep)
                span.set_output(asdict(rep))
        except BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001 - one unreadable or malformed file must not abort ingestion
            rep.status, rep.reason = "failed", f"{type(e).__name__}: {e}"
        finally:
            rep.seconds = time.perf_counter() - t0
            try:
                self.cache.save()
            except OSError as e:
                rep.warnings.append(f"vision cache not saved: {e}")
        return rep

    def _file(self, path: Path, rel: str, rep: FileReport) -> None:
        old = self.known.get(rel)
        retry = 0  # automatic retries of this file's content so far, this one included
        if old is not None and old.sha256 == file_sha256(path):
            why = (dg.reparse_reason(old.meta, self.retry_degraded, self.sandbox_down, self.max_retries)
                   if self.reprocess_degraded else None)  # fmt: skip
            if why is None:
                rep.status, rep.format, rep.parser, rep.source_id = "unchanged", old.format, old.parser, old.source_id
                rep.degraded, rep.version = dg.degraded(old.meta), old.version
                return
            retry = dg.retries(old.meta) + 1
            rep.warnings.append(f"re-processed: the stored version was degraded ({why}; retry {retry})")
        detection = detect(path)
        rep.format = detection.format
        if mismatch := detection.meta.get("extension_mismatch"):
            rep.warnings.append(f"extension {mismatch['extension']} but the content is {mismatch['detected']}")
        parsed: ParsedSource | None = None
        try:
            parsed, rep.parser = self._parse(path, detection, rep)
            if parsed is None:
                rep.status = "skipped"
                return
            rep.format = parsed.format
            warnings = parsed.meta.get("warnings")
            if isinstance(warnings, list):
                rep.warnings.extend(str(w) for w in warnings)
            self._write(path, rel, detection, parsed, rep, replaces=old, retry=retry)
        finally:
            if parsed is not None:
                _remove_temp_dirs(parsed, rep)

    def _parse(self, path: Path, detection: Detection, rep: FileReport) -> tuple[ParsedSource | None, str | None]:
        fmt = detection.format
        parser = self.registry.get(fmt)
        if parser is not None:
            token = HEADER_MODE.set(self.config.ingest.table_headers)  # header detection of the tables it finds
            try:
                return parser(path), "builtin"
            finally:
                HEADER_MODE.reset(token)
        plain = fmt == "text" and path.suffix.lower() in PLAIN_TEXT_EXTS
        if not plain and self.unknown_handler is not None:
            try:
                generated = self.unknown_handler(path, detection)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001 - parser generation failing falls back to plain text
                generated = None
                rep.warnings.append(f"parser generation failed: {type(e).__name__}: {e}")
                detection.meta[dg.OUTCOME_KEY] = dg.ERROR
            notes = detection.meta.pop("warnings", None)  # the handler's notes: reported, not stored
            if isinstance(notes, list):
                rep.warnings.extend(str(n) for n in notes)
            outcome = detection.meta.pop(dg.OUTCOME_KEY, None)
            if outcome:  # no parser (a reason in omnirag/ingest/degraded.py), or a partial parse (`partial`)
                rep.degraded[dg.PARSERGEN] = str(outcome)
            if generated is not None:
                return generated, str(generated.meta.pop("parser", "generated"))
        parsed = plain_text(path)
        if parsed is None:
            rep.reason = f"no parser for format {fmt!r} and the content is binary"
            return None, None
        if not plain:
            rep.warnings.append(f"no parser for format {fmt!r}; ingested as plain text")
        return parsed, "plaintext"

    def _read_images(
        self, rel: str, parsed: ParsedSource, rep: FileReport
    ) -> tuple[list[_Unit], list[_KeptImage], int]:
        """Describe each distinct image; returns (image units, images to keep, number of failed images)."""
        units: list[_Unit] = []
        kept: list[_KeptImage] = []
        failed = 0
        seen: set[str] = set()
        for k, image in enumerate(parsed.images):
            try:
                sha = file_sha256(image.path)
                if sha in seen:  # the same picture repeated in one file (e.g. a logo on every page)
                    continue
                seen.add(sha)
                reading = describe_image(image.path, self.llm, self.tracer, cache=self.cache)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001 - one bad image must not abort the file
                failed += 1
                rep.warnings.append(f"image {image.path.name}: not described: {type(e).__name__}: {e}")
                continue
            name = image.path.name
            if any(r.file == name for r in kept):
                name = f"{k}_{name}"
            label = rel if parsed.format == "image" else f"{rel} image {name}"
            if image.page is not None:
                label += f" (page {image.page})"
            units.append(_image_unit(reading, image, label))
            kept.append(_KeptImage(name, image.page, sha, image.path))
        return units, kept, failed

    def _write(
        self, path: Path, rel: str, detection: Detection, parsed: ParsedSource, rep: FileReport,
        replaces: SourceInfo | None, retry: int = 0,
    ) -> None:  # fmt: skip
        """Store the parse. Fallible work runs first; a failure after `add_source` removes the source again.

        A changed file (new content) with `components.versions` on keeps its stored version as an earlier version
        (archived: ids, tables, chunks and card stay) and the new content becomes the next version; otherwise, and
        for a degraded source parsed again from the same content, the stored version is replaced."""
        image_units, kept, failed_images = self._read_images(rel, parsed, rep)
        if failed_images:
            rep.degraded[dg.IMAGES] = f"{failed_images} image(s) not described"
        units = [_Unit(list(parsed.texts), list(parsed.tables)), *image_units]
        if not self.two_paths:
            units = [_Unit(tables_as_text(u.texts, u.tables), []) for u in units]
        archived = False
        empty = not any(u.tables or any(t.text.strip() for t in u.texts) for u in units)
        if replaces is not None:  # the file changed: its indexed version goes once the new one has been read
            if self.versions and replaces.sha256 != file_sha256(path):
                if not empty:  # archived only when a next version is stored; else the stored one stays current
                    rep.previous = replaces.source_id
                    self.store.archive_source(replaces.source_id)
                    archived = True
            else:
                rep.previous = replaces.source_id
                self.store.remove_source(replaces.source_id)
        if empty:
            if failed_images:
                rep.status, rep.reason = "failed", "no content: its images could not be described"
            else:
                rep.status, rep.reason = "skipped", "no content extracted"
            return
        meta = {k: v for k, v in parsed.meta.items() if k != "temp_dirs"}
        meta.update(detection.meta)
        notes = {t.origin: t.caption for u in units for t in u.tables if t.caption and t.caption.strip()}
        if notes:  # title/caption rows above a table's header (e.g. a unit line): rendered on the source card
            meta[TABLE_NOTES_KEY] = notes
        if kept:
            meta["images"] = [{"file": r.file, "page": r.page, "sha256": r.sha256} for r in kept]
        if rep.degraded:
            meta[dg.DEGRADED_KEY] = dict(rep.degraded)
            if retry:
                meta[dg.RETRIES_KEY] = retry
        sid: str | None = None
        try:  # add_source inside: a failed next version always makes the archived one current again
            sid = self.store.add_source(rel, path, parsed.format, str(rep.parser), parsed.title, meta)
            self._keep_images(sid, kept, rep)
            chunks: list[ChunkSpec] = []
            for u in units:
                links: dict[int, tuple[str, list[int]]] = {}
                for i, t in enumerate(u.tables):
                    info = self.store.add_table(sid, t.sub, t.origin, t.columns, t.rows, t.rids)
                    rids = list(t.rids) if t.rids is not None else list(range(1, info.n_rows + 1))
                    links[i] = (info.table_name, rids)
                    rep.tables += 1
                    rep.rows += info.n_rows
                chunks.extend(chunk(u.texts, self.words, self.overlap, links))
            self.store.add_chunks(sid, chunks)
        except BaseException:  # roll back so the file is reported failed and retried on the next run
            rep.tables = rep.rows = 0
            try:
                if sid is not None:
                    self.store.remove_source(sid)
                if archived:  # the previous version is current again
                    self.store.unarchive_source(replaces.source_id)  # type: ignore[union-attr]
            except Exception as e:  # noqa: BLE001 - report the original failure, note the rollback problem
                rep.warnings.append(f"rollback of {sid or rel} failed: {type(e).__name__}: {e}")
            raise
        rep.source_id, rep.chunks, rep.images = sid, len(chunks), len(kept)
        rep.status = "updated" if replaces is not None else "ingested"
        new = self.store.get_source(sid)
        rep.version = new.version
        prev = self.store.previous_version(sid) if self.versions else None
        if prev is not None:  # the next version of an archived one (also a re-processed later version)
            self.store.link_versions(prev.source_id, sid)
            try:
                record_diff(self.store, prev.source_id, sid, self.config)
            except Exception as e:  # noqa: BLE001 - the new version is stored; compare_versions computes it later
                rep.warnings.append(f"version diff not stored: {type(e).__name__}: {e}")

    def retry_generated(self, path: Path, rep: FileReport) -> FileReport:
        """End-of-ingest retry of a file whose parser generation failed (or was partial) earlier in this run, with the
        parser registered later for its format (`unknown_handler.retry`, no model call). When it passes, the parse
        replaces the source stored for the file in this run (or is stored, for a binary file that was skipped);
        otherwise the report is returned as it was, with the handler's note."""
        retry = getattr(self.unknown_handler, "retry", None)
        stored = rep.status in ("ingested", "updated") and rep.source_id is not None
        if not callable(retry) or not (stored or rep.status == "skipped"):
            return rep
        new = FileReport(rep.relpath, warnings=list(rep.warnings))
        t0 = time.perf_counter()
        parsed: ParsedSource | None = None
        try:
            span_input = {"relpath": rep.relpath, "retry": "parsergen"}
            with self.tracer.span("ingest", "step", name=rep.relpath, input=span_input) as span:
                detection = detect(path)
                parsed = retry(path, detection)
                notes = detection.meta.pop("warnings", None)
                detection.meta.pop(dg.OUTCOME_KEY, None)
                if parsed is None:
                    if isinstance(notes, list):
                        rep.warnings.extend(str(n) for n in notes)
                    span.set_output({"retried": False})
                    return rep
                new.format, new.parser = parsed.format, str(parsed.meta.pop("parser", "generated"))
                if isinstance(warnings := parsed.meta.get("warnings"), list):
                    new.warnings.extend(str(w) for w in warnings)
                replaces = self.store.get_source(rep.source_id) if stored else self.known.get(rep.relpath)
                self._write(path, rep.relpath, detection, parsed, new, replaces=replaces)
                if stored:  # the same file of this run, now parsed: keep its status and the version it replaced
                    new.status, new.previous = rep.status, rep.previous
                span.set_output(asdict(new))
        except BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001 - the retry must not abort ingestion
            gone = False  # the version stored earlier in this run was replaced and writing the new one failed
            if stored:
                try:
                    self.store.get_source(str(rep.source_id))
                except KeyError:
                    gone = True
            if not gone:
                rep.warnings.append(f"end-of-ingest parser retry failed: {type(e).__name__}: {e}")
                return rep
            new.status, new.reason = "failed", f"{type(e).__name__}: {e}"
        finally:
            if parsed is not None:
                _remove_temp_dirs(parsed, new)
            new.seconds = rep.seconds + time.perf_counter() - t0
        return new

    def remove(self, rel: str) -> FileReport | None:
        """A file that is gone from the corpus: its current version is archived (`components.versions`) or deleted;
        None when the store holds no current version of it."""
        old = self.known.get(rel)
        if old is None:
            return None
        rep = FileReport(rel, status="removed", format=old.format, parser=old.parser, source_id=old.source_id,
                         version=old.version, previous=old.source_id)  # fmt: skip
        with self.tracer.span("ingest", "step", name=rel, input={"relpath": rel, "removed": True}) as span:
            if self.versions:
                self.store.archive_source(old.source_id)
            else:
                self.store.remove_source(old.source_id)
            span.set_output(asdict(rep))
        return rep

    def _keep_images(self, sid: str, kept: list[_KeptImage], rep: FileReport) -> None:
        """Copy described images into the index so `img:` evidence outlives the corpus and the parse's temp dirs."""
        if not kept:
            return
        dest = self.store.images_dir(sid)
        for r in kept:
            try:
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(r.src, dest / r.file)
            except OSError as e:
                rep.warnings.append(f"image {r.file}: copy not kept: {e}")


def ingest(
    root: Path,
    store: Store,
    config: Config,
    llm: LLMClient,
    tracer: Tracer,
    *,
    unknown_handler: UnknownHandler | None = None,
    retry_degraded: bool = False,
    reprocess_degraded: bool = True,
    paths: Iterable[str] | None = None,
    removed: Iterable[str] = (),
) -> IngestReport:
    """Ingest every file under `root` into `store`; unchanged sources (same relpath and sha256) are skipped.

    `paths` (relpaths under `root`) limits the run to those files (`omnirag watch`: the files that changed). `removed`
    names relpaths that are gone from `root`: the current version of each is archived (`components.versions`, status
    `removed`; its evidence ids stay resolvable) or deleted. Files missing from `root` are never removed otherwise,
    so several directories can share one index.

    A changed file is re-ingested (status `updated`): with `components.versions` its stored version is kept as an
    earlier version and the new content becomes the next version (omnirag/versions.py; the diff of the two is stored),
    else the old source is removed; a failure after the source row was written removes it again (and makes the
    earlier version current again), so the file is reported `failed` and retried on the next run. An unchanged file whose
    stored version is degraded (omnirag/ingest/degraded.py: images not described, no generated parser because of the
    sandbox or a model error) is re-processed too, at most `ingest.max_degraded_retries` times; a parser that failed
    its checks or raised, and a source out of automatic retries, only with `retry_degraded`. `reprocess_degraded=False`
    (the evaluation's later repetitions: a stable index) re-processes nothing unchanged unless `retry_degraded`.

    A handler with `preflight()` (parser generation) checks its sandbox first: unavailable -> a loud warning in the
    log and in `IngestReport.warnings`, and the files that need it are stored degraded.

    `unknown_handler(path, detection) -> ParsedSource | None` (parser generation, used when `components.parsergen`)
    gets formats without a built-in parser; it may set `meta["parser"]` to name the parser and append notes (e.g. why
    no parser could be made) to `detection.meta["warnings"]`, which go to the file's warnings, not to the source
    meta. Without a result the file is read as plain text, or skipped if binary. A handler with `retry_candidates()`
    and `retry(path, detection)` (parser generation) gets the files whose generation failed before a parser for their
    format was registered later in the run once more at the end; a parse then replaces what was stored for the file.
    A failing file is recorded in the report and ingestion continues; only `BudgetExceeded` stops the run.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    t0 = time.perf_counter()
    warnings: list[str] = []
    preflight = getattr(unknown_handler, "preflight", None) if config.enabled("parsergen") else None
    if callable(preflight) and (problem := preflight()):
        warnings.append(problem)
    ingestor = _Ingestor(store, config, llm, tracer, unknown_handler, retry_degraded, reprocess_degraded)
    with tracer.span("ingest", "step", name="ingest", input={"root": str(root)}) as span:
        corpus = iter_corpus(root, exclude=store.index_dir)
        if paths is not None:
            wanted = set(paths)
            corpus = [p for p in corpus if p.relative_to(root).as_posix() in wanted]
        files = [ingestor.file(root, p) for p in corpus]
        retry_candidates = getattr(ingestor.unknown_handler, "retry_candidates", None)
        if callable(retry_candidates):  # parser generation: files that failed before their format got a parser
            at = {p: i for i, p in enumerate(corpus)}
            for path in retry_candidates():
                if (i := at.get(Path(path))) is not None:
                    files[i] = ingestor.retry_generated(Path(path), files[i])
        for rel in sorted(set(removed)):
            if not (root / rel).exists() and (rep := ingestor.remove(rel)) is not None:
                files.append(rep)
        if config.ingest.union_views and config.enabled("two_paths"):  # freeze-9 L1: after every table is final
            with tracer.span("ingest", "step", name="union_views") as uspan:
                info = unions.build(store)
                uspan.set_output({"views": [v["name"] for v in info["views"]], "related": len(info["related"])})
        report = IngestReport(str(root), files, time.perf_counter() - t0, warnings)
        if warnings:
            span.set_meta(warnings=warnings)
        span.set_output(report.summary())
    return report
