"""Sandboxes that run an untrusted generated parser on one file and return its JSON result.

Generated code is never imported in-process. A runner script (`RUNNER_SOURCE`) is copied next to the parser; inside
the sandbox it imports `parser.py`, calls `parse(path)` and writes one JSON envelope to the original stdout
(`{"ok": true, "result": {...}}` or `{"ok": false, "error_type", "error", "traceback"}`), size-capped. Anything the
parser prints goes to stderr, of which the host keeps the tail. Timeouts, crashes and oversized output map to a
`RunResult.status` that the checks report back to the writer.

- `DockerSandbox` (the boundary; M1 Pro, OrbStack): `docker run --rm --network none --memory --cpus --read-only
  --tmpfs /tmp (noexec, nosuid) --pull never`, no capabilities, an unprivileged user, parser dir and sample mounted
  read-only.
- `LocalSubprocessSandbox` (tests, development): `python -I` in a fresh temp dir with a minimal environment, a
  timeout and `resource` limits where the OS honours them. NOT a security boundary: the parser runs as the current
  user with the user's file system and network access.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from omnirag.config import ParsergenSettings

STDERR_TAIL = 16384
RUNNER_FILE = "_omnirag_runner.py"
PARSER_FILE = "parser.py"
# pip name -> import name: what ops/sandbox/Dockerfile installs (keep the two in sync).
SANDBOX_LIBRARIES = {
    "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow", "python-pptx": "pptx", "ebooklib": "ebooklib",
    "lxml": "lxml", "beautifulsoup4": "bs4", "openpyxl": "openpyxl", "gpxpy": "gpxpy", "nbformat": "nbformat",
}  # fmt: skip
# General-purpose data and parsing packages: the only ones named in the writer's prompt. The others in the image are
# format-specific; they stay installed (and are listed by `libraries()`) but are not advertised.
GENERAL_LIBRARIES = frozenset({"numpy", "pandas", "pyarrow", "lxml", "beautifulsoup4", "openpyxl", "pyyaml"})


def prompt_libraries(libraries: list[str]) -> list[str]:
    """The general-purpose packages among `libraries` (the writer prompt's list)."""
    return [lib for lib in libraries if lib in GENERAL_LIBRARIES]


_THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

RUNNER_SOURCE = r'''"""OmniRAG parser runner: import parser.py, call parse(path), write one JSON envelope to stdout."""
import importlib.util
import json
import os
import sys
import traceback


def _limits(spec):
    try:
        import resource
    except ImportError:
        return
    for item in spec.split(","):
        name, _, value = item.partition("=")
        res = getattr(resource, "RLIMIT_" + name.strip().upper(), None)
        if res is None or not value:
            continue
        try:
            limit = int(value)
            _soft, hard = resource.getrlimit(res)
            if hard != resource.RLIM_INFINITY:
                limit = min(limit, hard)
            resource.setrlimit(res, (limit, limit))
        except (ValueError, OSError):
            pass  # not supported here (e.g. RLIMIT_AS on macOS)


def _text(exc):
    try:
        return str(exc)[:2000]
    except Exception:
        return "<unprintable exception>"


def main():
    parser_path, input_path, limits, max_bytes = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    _limits(limits)
    out = os.dup(1)
    os.dup2(2, 1)  # whatever the parser prints goes to stderr, never into the envelope
    sys.stdout = sys.stderr
    try:
        spec = importlib.util.spec_from_file_location("omnirag_generated_parser", parser_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        parse = getattr(module, "parse", None)
        if not callable(parse):
            raise TypeError("the module defines no parse(path) function")
        result = parse(input_path)
        if not isinstance(result, dict):
            raise TypeError("parse() returned %s, expected dict" % type(result).__name__)
        text = json.dumps({"ok": True, "result": result}, allow_nan=False)
    except BaseException as exc:
        tb = exc.__traceback__.tb_next if exc.__traceback__ is not None else None  # drop the runner's own frame
        trace = "".join(traceback.format_exception(type(exc), exc, tb))
        trace = trace.replace(os.path.dirname(parser_path) + os.sep, "")  # "parser.py", not the host temp path
        text = json.dumps({
            "ok": False, "error_type": type(exc).__name__, "error": _text(exc), "traceback": trace[-4000:],
        })
    if len(text) > max_bytes:
        text = json.dumps({
            "ok": False, "error_type": "OutputTooLarge",
            "error": "the result is %d bytes of JSON, more than the %d allowed" % (len(text), max_bytes),
        })
    data = text.encode("ascii")
    while data:
        data = data[os.write(out, data):]
    os._exit(0)


main()
'''


class SandboxUnavailable(RuntimeError):
    """The sandbox cannot run at all (no Docker, image missing); not the parser's fault."""


@dataclass
class RunResult:
    status: str  # ok | error (parse raised) | timeout | crash | too_large
    output: dict | None = None
    error_type: str | None = None
    error: str | None = None
    traceback: str = ""
    stderr_tail: str = ""
    exit_code: int | None = None
    seconds: float = 0.0
    normalised: list[str] = field(default_factory=list)  # notes of `normalise_output` (set by `traced_run`)
    structured: dict = field(default_factory=dict)  # cells `normalise_output` serialised -> their leaf text

    def describe(self) -> str:
        if self.status == "ok":
            return f"returned a result in {self.seconds:.2f} s"
        if self.status == "error":
            return f"raised {self.error_type}: {self.error}"
        if self.status == "timeout":
            return f"timed out ({self.error})"
        if self.status == "too_large":
            return f"output too large ({self.error})"
        return f"crashed ({self.error})"

    def to_json(self) -> dict:
        return {
            "status": self.status, "error_type": self.error_type, "error": self.error, "exit_code": self.exit_code,
            "seconds": round(self.seconds, 3), "stderr_tail": self.stderr_tail[-2000:],
        }  # fmt: skip


class Sandbox(Protocol):
    mode: str

    def libraries(self) -> list[str]: ...

    def ensure_available(self) -> None: ...

    def run(self, code: str, sample: Path) -> RunResult: ...


@dataclass
class _Completed:
    code: int | None
    stdout: bytes
    stderr: str
    timed_out: bool
    overflow: bool
    seconds: float


def _killpg(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def _run_process(
    cmd: list[str], *, timeout: float, max_stdout: int, env: dict | None = None, cwd: str | None = None,
    kill=None,
) -> _Completed:  # fmt: skip
    """Run `cmd` in its own session; keep at most `max_stdout` bytes of stdout and the tail of stderr."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=cwd,
        start_new_session=True,
    )  # fmt: skip
    killer = kill or (lambda: _killpg(proc))
    out, err = bytearray(), bytearray()
    overflow = threading.Event()

    def read_out() -> None:
        while chunk := proc.stdout.read1(65536):
            if overflow.is_set():
                continue
            if len(out) + len(chunk) > max_stdout:
                overflow.set()
                killer()
            else:
                out.extend(chunk)

    def read_err() -> None:
        while chunk := proc.stderr.read1(65536):
            err.extend(chunk)
            if len(err) > STDERR_TAIL:
                del err[:-STDERR_TAIL]

    threads = [threading.Thread(target=f, daemon=True) for f in (read_out, read_err)]
    for t in threads:
        t.start()
    timed_out = False
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        killer()
        try:
            code = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait()
    deadline = time.monotonic() + 2  # all output is in the pipes once the process ended; a child that escaped the
    for t in threads:  # session may hold them open, so do not wait for EOF beyond this
        t.join(timeout=max(0.0, deadline - time.monotonic()))
    stderr = bytes(err).decode("utf-8", errors="replace")
    return _Completed(code, bytes(out), stderr, timed_out, overflow.is_set(), time.perf_counter() - t0)


class _NotJSON(ValueError):
    pass


def _reject_constant(name: str) -> None:
    raise _NotJSON(name)  # NaN / Infinity: the runner never writes them (allow_nan=False)


def _result(done: _Completed, timeout: float, max_bytes: int, timeout_codes: tuple[int, ...] = ()) -> RunResult:
    base = {"stderr_tail": done.stderr, "exit_code": done.code, "seconds": done.seconds}
    if done.timed_out or (done.code in timeout_codes and not done.stdout):
        return RunResult("timeout", error=f"no result within {timeout:g} s", **base)
    if done.overflow:
        return RunResult("too_large", error=f"more than {max_bytes} bytes of output", **base)
    try:
        envelope = json.loads(done.stdout, parse_constant=_reject_constant) if done.stdout else None
    except _NotJSON as e:
        return RunResult("error", error_type="ValueError", error=f"the result contains {e} (not JSON)", **base)
    except ValueError:
        envelope = None
    if isinstance(envelope, dict) and envelope.get("ok") is True and isinstance(envelope.get("result"), dict):
        return RunResult("ok", output=envelope["result"], **base)
    if isinstance(envelope, dict) and envelope.get("ok") is False:
        status = "too_large" if envelope.get("error_type") == "OutputTooLarge" else "error"
        return RunResult(
            status, error_type=str(envelope.get("error_type")), error=str(envelope.get("error")),
            traceback=str(envelope.get("traceback") or ""), **base,
        )  # fmt: skip
    xcpu = getattr(signal, "SIGXCPU", None)
    if xcpu is not None and done.code in (-xcpu, 128 + xcpu):  # killed by RLIMIT_CPU (128+sig via `timeout`)
        return RunResult("timeout", error="CPU time limit exceeded", **base)
    what = f"exit code {done.code}"
    if done.code in (137, -9):
        what += " (killed; out of memory?)"
    return RunResult("crash", error=f"{what}, no result", **base)


def _limits_spec(settings: ParsergenSettings, memory: bool) -> str:
    max_out = settings.max_output_mb << 20
    cpu = math.ceil(settings.timeout_s * max(1.0, settings.cpus)) + 1  # CPU seconds across all threads
    parts = [f"cpu={cpu}", f"fsize={max_out}", "nofile=256", "core=0"]
    if memory and sys.platform.startswith("linux"):
        parts.append(f"as={settings.memory_mb << 20}")
    return ",".join(parts)


def _stage(code: str, root: Path) -> Path:
    """Write parser.py and the runner into `root/parser` (world-readable, so a container user can read them)."""
    pdir = root / "parser"
    pdir.mkdir()
    (pdir / PARSER_FILE).write_text(code, encoding="utf-8")
    (pdir / RUNNER_FILE).write_text(RUNNER_SOURCE, encoding="utf-8")
    for p in (root, pdir):
        os.chmod(p, 0o755)
    for p in pdir.iterdir():
        os.chmod(p, 0o644)
    return pdir


class LocalSubprocessSandbox:
    """`python -I` subprocess in a temp dir: for tests and development. NOT a security boundary (see module doc)."""

    mode = "local"

    def __init__(self, settings: ParsergenSettings, python: str | None = None):
        self.settings = settings
        self.python = python or sys.executable

    def libraries(self) -> list[str]:
        return [pip for pip, mod in SANDBOX_LIBRARIES.items() if importlib.util.find_spec(mod) is not None]

    def ensure_available(self) -> None:
        return None

    def run(self, code: str, sample: Path) -> RunResult:
        s = self.settings
        max_bytes = s.max_output_mb << 20
        with tempfile.TemporaryDirectory(prefix="omnirag-pg-") as tmp:
            pdir = _stage(code, Path(tmp))
            work = Path(tmp) / "work"
            work.mkdir()
            env = {"PATH": os.defpath, "HOME": str(work), "TMPDIR": str(work), "LANG": "C.UTF-8", **_THREAD_ENV}
            cmd = [
                self.python, "-I", "-B", str(pdir / RUNNER_FILE), str(pdir / PARSER_FILE), str(Path(sample).resolve()),
                _limits_spec(s, memory=True), str(max_bytes),
            ]  # fmt: skip
            done = _run_process(cmd, timeout=s.timeout_s, max_stdout=max_bytes + 4096, env=env, cwd=str(work))
        return _result(done, s.timeout_s, max_bytes)


def _safe_name(name: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "._-" else "_" for c in name).lstrip(".")
    return cleaned[:100] or "input"


class DockerSandbox:
    """`docker run` with no network, a memory/CPU/pid cap, a read-only root and read-only mounts (the boundary)."""

    mode = "docker"

    def __init__(self, settings: ParsergenSettings):
        self.settings = settings
        self._available: bool | None = None
        self._why = ""

    def libraries(self) -> list[str]:
        return list(SANDBOX_LIBRARIES)

    def ensure_available(self) -> None:
        if self._available is None:
            s = self.settings
            try:
                cmd = [s.docker_bin, "image", "inspect", s.docker_image]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
                self._available = r.returncode == 0
                self._why = (r.stderr or r.stdout).strip()[-300:]
            except (OSError, subprocess.TimeoutExpired) as e:
                self._available, self._why = False, f"{type(e).__name__}: {e}"
        if not self._available:
            raise SandboxUnavailable(
                f"docker image {self.settings.docker_image!r} is not available ({self._why}); build it with "
                f"`docker build -t {self.settings.docker_image} ops/sandbox` (see ops/sandbox/README.md)"
            )

    def command(self, name: str, pdir: Path, sample: Path, target: str) -> list[str]:
        s = self.settings
        mem = f"{s.memory_mb}m"
        return [
            s.docker_bin, "run", "--rm", "--pull", "never", "--name", name, "--network", "none", "--memory", mem,
            "--memory-swap", mem, "--cpus", f"{s.cpus:g}", "--pids-limit", "128", "--read-only",
            "--tmpfs", "/tmp:rw,size=256m,noexec,nosuid",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
            "--mount", f"type=bind,source={pdir},target=/parser,readonly",
            "--mount", f"type=bind,source={sample},target={target},readonly",
            "-w", "/tmp", "-e", "HOME=/tmp", *[a for k, v in _THREAD_ENV.items() for a in ("-e", f"{k}={v}")],
            s.docker_image,
            "timeout", "-k", "5", f"{s.timeout_s:g}",
            "python", "-I", "-B", f"/parser/{RUNNER_FILE}", f"/parser/{PARSER_FILE}", target,
            _limits_spec(s, memory=False), str(s.max_output_mb << 20),
        ]  # fmt: skip

    def run(self, code: str, sample: Path) -> RunResult:
        self.ensure_available()
        s = self.settings
        max_bytes = s.max_output_mb << 20
        sample = Path(sample).resolve()
        name = f"omnirag-pg-{uuid.uuid4().hex[:12]}"
        target = f"/data/{_safe_name(sample.name)}"
        with tempfile.TemporaryDirectory(prefix="omnirag-pg-") as tmp:
            pdir = _stage(code, Path(tmp))
            if not sample.stat().st_mode & stat.S_IROTH or any(c in str(sample) for c in ",="):
                staged = Path(tmp) / "data"
                staged.mkdir(mode=0o755)
                shutil.copyfile(sample, staged / "input")
                os.chmod(staged / "input", 0o644)
                sample = staged / "input"

            def kill() -> None:
                try:
                    subprocess.run([s.docker_bin, "kill", name], capture_output=True, timeout=30, check=False)
                except (OSError, subprocess.TimeoutExpired):
                    pass  # the host-side process is killed next by _run_process either way

            done = _run_process(
                self.command(name, pdir, sample, target), timeout=s.timeout_s + s.startup_grace_s,
                max_stdout=max_bytes + 4096, kill=kill,
            )  # fmt: skip
        if done.code in (125, 126, 127) and not done.stdout:  # docker itself failed, not the parser
            raise SandboxUnavailable(f"docker run failed (exit {done.code}): {done.stderr.strip()[-500:]}")
        return _result(done, s.timeout_s, max_bytes, timeout_codes=(124,))


def make_sandbox(settings: ParsergenSettings) -> Sandbox:
    if settings.sandbox == "docker":
        return DockerSandbox(settings)
    return LocalSubprocessSandbox(settings)
