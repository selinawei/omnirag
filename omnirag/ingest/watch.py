"""`omnirag watch DIR`: keep an index up to date with a directory by polling it.

Every `versions.watch_interval_s` seconds the watcher lists the corpus (same walk as ingestion: hidden entries,
`_gen/` and the index directory skipped) with each file's size and mtime. A file is ingested once its size/mtime is
the same in two consecutive polls (debounce: a file still being written waits) and differs from what was last
ingested; a file gone in two consecutive polls is removed (its current version archived with `components.versions`,
else deleted). A file reported `failed` (or part of an ingestion that raised, which is logged; the watcher keeps
running) is tried again with exponential backoff: after its n-th failure in a row it waits min(2^(n-1),
`MAX_BACKOFF_POLLS`) polls, so a file that keeps failing is not re-parsed at every poll; a file that changes again
is tried at once. The changes go through the normal pipeline (`OmniRAG.ingest(root, paths=..., removed=...)`: only those
files are parsed, only their chunks embedded) under the ingest lock, and each update is logged as one line.

At start the whole directory is ingested once (unchanged files are skipped by their sha256), so changes made while
the watcher was not running are picked up; files deleted meanwhile are not detected (only deletions seen while it
runs are), so several directories can share one index.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from omnirag.ingest.pipeline import FileReport, IngestReport, iter_corpus

Snapshot = dict[str, tuple[int, int]]  # relpath -> (size, mtime_ns)
MAX_BACKOFF_POLLS = 10  # a failing file is retried at least every this many polls
IngestFn = Callable[[list[str] | None, list[str]], IngestReport]  # (paths or None for all, removed) -> report


def snapshot(root: Path, exclude: Path | None = None) -> Snapshot:
    """relpath -> (size, mtime_ns) of every corpus file under `root` (files that vanish while listed are left out)."""
    root = Path(root)
    out: Snapshot = {}
    for p in iter_corpus(root, exclude=exclude):
        try:
            st = p.stat()
        except OSError:
            continue
        out[p.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns)
    return out


def update_line(f: FileReport, now: datetime | None = None) -> str:
    """One log line per updated file: time, status, relpath, source id and version."""
    stamp = (now or datetime.now()).strftime("%H:%M:%S")
    where = f" -> {f.source_id}" if f.source_id else ""
    ver = f" (v{f.version})" if f.version else ""
    why = f": {f.reason}" if f.reason and f.status in ("failed", "skipped") else ""
    return f"{stamp} {f.status} {f.relpath}{where}{ver}{why}"


class Watcher:
    """Polls `root` and ingests what changed (module docstring). `scan` lists the corpus (tests inject one);
    `ingest_fn(paths, removed)` runs one ingestion; `log` gets one line per update."""

    def __init__(
        self,
        root: Path,
        ingest_fn: IngestFn,
        *,
        scan: Callable[[], Snapshot] | None = None,
        log: Callable[[str], None] = print,
        exclude: Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.ingest_fn = ingest_fn
        self.scan = scan or (lambda: snapshot(self.root, exclude))
        self.log = log
        self.ingested: Snapshot = {}  # what the index holds, by the files' size/mtime when they were ingested
        self.previous: Snapshot | None = None  # the last poll
        self.polls = 0
        # relpath -> (size/mtime that failed, failures in a row, first poll at which it is tried again)
        self.backoff: dict[str, tuple[tuple[int, int], int, int]] = {}

    def _due(self, rel: str, st: tuple[int, int]) -> bool:
        b = self.backoff.get(rel)
        if b is None or b[0] != st:  # never failed, or changed since: tried now
            self.backoff.pop(rel, None)
            return True
        return self.polls >= b[2]

    def _failed(self, rel: str, st: tuple[int, int]) -> None:
        b = self.backoff.get(rel)
        n = b[1] + 1 if b is not None and b[0] == st else 1
        self.backoff[rel] = (st, n, self.polls + min(2 ** (n - 1), MAX_BACKOFF_POLLS))

    def start(self) -> IngestReport | None:
        """Ingest the whole directory once (catch up) and take the first snapshot. If that raises, it is logged and
        every file is tried again at the next poll."""
        snap = self.scan()
        self.previous = snap
        try:
            report = self.ingest_fn(None, [])
        except Exception as e:  # noqa: BLE001 - the watcher keeps running
            self.log(f"error: initial ingestion failed: {type(e).__name__}: {e}")
            self.ingested = {}
            return None
        failed = {f.relpath for f in report.files if f.status == "failed"}
        self.ingested = {r: st for r, st in snap.items() if r not in failed}
        for r in failed & set(snap):
            self._failed(r, snap[r])
        self._logged(report)
        return report

    def poll(self) -> IngestReport | None:
        """One poll: ingest the files that changed and stayed unchanged for one interval, remove the files gone for
        one interval; None when there is nothing to do."""
        snap = self.scan()
        self.polls += 1
        prev = self.previous if self.previous is not None else {}
        changed = sorted(r for r, st in snap.items()
                         if self.ingested.get(r) != st and prev.get(r) == st and self._due(r, st))  # fmt: skip
        removed = sorted(r for r in self.ingested if r not in snap and r not in prev)
        self.previous = snap
        if not changed and not removed:
            return None
        try:
            report = self.ingest_fn(changed, removed)
        except Exception as e:  # noqa: BLE001 - the watcher keeps running; nothing is marked done, so it is retried
            self.log(f"error: ingestion of {len(changed)} changed / {len(removed)} removed file(s) failed: "
                     f"{type(e).__name__}: {e}")  # fmt: skip
            for r in changed:
                self._failed(r, snap[r])
            return None
        failed = {f.relpath for f in report.files if f.status == "failed"}
        for r in changed:
            if r in failed:  # tried again after a backoff
                self._failed(r, snap[r])
            else:
                self.ingested[r] = snap[r]
                self.backoff.pop(r, None)
        for r in removed:
            if r not in failed:
                self.ingested.pop(r, None)
        self._logged(report)
        return report

    def _logged(self, report: IngestReport) -> None:
        for w in report.warnings:
            self.log(f"warning: {w}")
        for f in report.files:
            if f.status != "unchanged":
                self.log(update_line(f))

    def run(self, interval: float, stop: threading.Event | None = None, max_polls: int | None = None) -> None:
        """`start`, then poll every `interval` seconds until `stop` is set (or `max_polls` polls ran)."""
        stop = stop or threading.Event()
        self.start()
        n = 0
        while not stop.wait(interval):
            self.poll()
            n += 1
            if max_polls is not None and n >= max_polls:
                return


def watch_ingest_fn(rag: Any, root: Path, lock: threading.Lock | None = None) -> IngestFn:
    """`ingest_fn` for a Watcher over an OmniRAG pipeline, holding its ingest lock during each run."""
    lock = lock or getattr(rag, "ingest_lock", None) or threading.Lock()

    def run(paths: Iterable[str] | None, removed: Iterable[str]) -> IngestReport:
        with lock:
            return rag.ingest(root, paths=None if paths is None else list(paths), removed=list(removed))

    return run


__all__ = ["Snapshot", "Watcher", "snapshot", "update_line", "watch_ingest_fn"]
