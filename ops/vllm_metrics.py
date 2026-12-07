"""vLLM /metrics snapshots for throughput runs: prefix-cache hits, queue depth, token counters, and their deltas.

    uv run python ops/vllm_metrics.py snapshot [--url http://127.0.0.1:30000] [--out before.json]
    uv run python ops/vllm_metrics.py sample --out samples.jsonl [--interval 5] [--duration S]   # until killed
    uv run python ops/vllm_metrics.py delta before.json after.json [--samples samples.jsonl] [--out delta.json]
    uv run python ops/vllm_metrics.py wait-start --manifest runs/L/manifest.json [--stop-file F] [--timeout S]
    uv run python ops/vllm_metrics.py throughput --label L --before B --after A --started T0 --ended T1
        [--samples S] [--set SET] [--concurrency C] [--llm-slots N] [--max-num-seqs N] [--exit-code E]
        [--runs-dir runs]                                   # writes runs/<label>/throughput.json

The server is reached through the SSH tunnel (ops/gpu.sh tunnel) at `--url` (default: the base URL of
`endpoints.local_answer` without `/v1`). The request carries `Authorization: Bearer $OMNIRAG_LOCAL_KEY` (`--key-env`);
the key is read from the environment only and never printed or saved. Counters are summed over label sets (one
engine, one model); names are vLLM's (V1 engine; older names are read as fallbacks):

  prefix_cache_queries / prefix_cache_hits   vllm:prefix_cache_queries_total / vllm:prefix_cache_hits_total (tokens)
  prompt_tokens / generation_tokens          vllm:prompt_tokens_total / vllm:generation_tokens_total
  num_requests_running / num_requests_waiting  gauges (queue depth now)
  num_preemptions, request_success           vllm:num_preemptions_total / vllm:request_success_total
  kv_cache_usage                             vllm:kv_cache_usage_perc (or vllm:gpu_cache_usage_perc), 0..1

Metric names were written from vLLM's documentation and must be checked once against the live server's /metrics
(`snapshot` warns on stderr, naming what the server does expose, whenever an expected metric is missing; deltas of
missing metrics are then null and listed in `warnings`).

A delta is after minus before for counters (a counter that went down means the server restarted: the delta is then
null and `restarted` true), the prefix-cache hit rate over the interval (hits / queries), and from the samples the
mean and max of running and waiting requests.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

COUNTERS = {
    "prefix_cache_queries": ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries",
                             "vllm:gpu_prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries"),
    "prefix_cache_hits": ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits", "vllm:gpu_prefix_cache_hits_total",
                          "vllm:gpu_prefix_cache_hits"),
    "prompt_tokens": ("vllm:prompt_tokens_total", "vllm:prompt_tokens"),
    "generation_tokens": ("vllm:generation_tokens_total", "vllm:generation_tokens"),
    "num_preemptions": ("vllm:num_preemptions_total", "vllm:num_preemptions"),
    "request_success": ("vllm:request_success_total", "vllm:request_success"),
}  # fmt: skip
GAUGES = {
    "num_requests_running": ("vllm:num_requests_running",),
    "num_requests_waiting": ("vllm:num_requests_waiting",),
    "kv_cache_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
}
_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+(\S+)")


def parse_prometheus(text: str) -> dict[str, float]:
    """Metric name -> value summed over its label sets (comments, histograms' _bucket/_sum/_count kept by name)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        try:
            v = float(m.group(3))
        except ValueError:
            continue
        if math.isnan(v):
            continue
        out[m.group(1)] = out.get(m.group(1), 0.0) + v
    return out


def summarize(raw: dict[str, float]) -> dict[str, float | None]:
    """The metrics this tool reports, by short name (None when the server exposes none of the names)."""
    out: dict[str, float | None] = {}
    for short, names in {**COUNTERS, **GAUGES}.items():
        out[short] = next((raw[n] for n in names if n in raw), None)
    return out


def default_url() -> str:
    try:
        sys.path.insert(0, str(ROOT))
        from omnirag.config import load_config

        base = load_config().endpoints["local_answer"].base_url
    except Exception:  # noqa: BLE001 - the tunnel's usual address
        base = "http://127.0.0.1:30000/v1"
    return re.sub(r"/v1/?$", "", base.rstrip("/"))


def fetch(url: str, key_env: str = "OMNIRAG_LOCAL_KEY", timeout_s: float = 10.0) -> str:
    """GET <url>/metrics with the bearer key from the environment. Errors name the status, never the key."""
    req = urllib.request.Request(url.rstrip("/") + "/metrics")
    key = os.environ.get(key_env)
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"GET {url}/metrics: HTTP {exc.code}" + (f" (is ${key_env} set?)" if exc.code in
                                                                     (401, 403) else "")) from None  # fmt: skip
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(f"GET {url}/metrics: {type(exc).__name__}: {reason} (is the tunnel up?)") from None


Fetcher = Callable[[], str]


def warn(msg: str) -> None:
    print(f"WARNING vllm_metrics: {msg}", file=sys.stderr)


def snapshot(fetcher: Fetcher, clock: Callable[[], float] = time.time, *, loud: bool = True) -> dict:
    """One scrape. Metrics this tool expects but the server does not expose are listed in `missing` and, with
    `loud`, warned about on stderr with the vllm: names the server does expose (a renamed metric shows up there)."""
    t = clock()
    raw = parse_prometheus(fetcher())
    metrics = summarize(raw)
    missing = sorted(k for k, v in metrics.items() if v is None)
    if missing and loud:
        exposed = sorted({re.sub(r"_(?:total|bucket|sum|count|created)$", "", n) for n in raw if n.startswith("vllm:")})
        warn(f"expected metrics missing from /metrics: {', '.join(missing)} (looked for "
             f"{'; '.join('/'.join((COUNTERS | GAUGES)[k]) for k in missing)}). The server exposes: "
             f"{', '.join(exposed[:60]) or 'no vllm: metrics'}. Deltas of the missing ones will be null; fix the "
             "names in COUNTERS/GAUGES.")  # fmt: skip
    return {"at": t, "at_iso": datetime.fromtimestamp(t, UTC).isoformat(timespec="seconds"), "metrics": metrics,
            "missing": missing}  # fmt: skip


def sample(fetcher: Fetcher, out: Path, interval_s: float = 5.0, duration_s: float | None = None,
           stop_file: Path | None = None, sleep: Callable[[float], None] = time.sleep,
           clock: Callable[[], float] = time.time) -> int:  # fmt: skip
    """Append a snapshot per interval to `out` (JSONL) until `duration_s`, until `stop_file` exists, or until killed.
    Returns the count; a failed scrape is recorded as an error line and sampling goes on."""
    n, t0 = 0, clock()
    out.parent.mkdir(parents=True, exist_ok=True)
    while (duration_s is None or clock() - t0 < duration_s) and not (stop_file is not None and stop_file.exists()):
        try:
            rec = snapshot(fetcher, clock, loud=n == 0)  # warn about missing metrics once, not every interval
        except RuntimeError as exc:
            rec = {"at": clock(), "error": str(exc)}
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        n += 1
        sleep(interval_s)
    return n


def read_samples(path: Path | None) -> list[dict]:
    if path is None or not Path(path).is_file():
        return []
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and "metrics" in d:
            rows.append(d)
    return rows


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "max": None, "n": 0}
    return {"mean": round(sum(values) / len(values), 3), "max": max(values), "n": len(values)}


def delta(before: dict, after: dict, samples: list[dict] | None = None) -> dict:
    """Counter deltas over the interval, the prefix-cache hit rate over it, gauges at the end, sample statistics."""
    b, a = before["metrics"], after["metrics"]
    out: dict = {"interval_s": round(after["at"] - before["at"], 3), "restarted": False, "counters": {}}
    for k in COUNTERS:
        if b.get(k) is None or a.get(k) is None:
            out["counters"][k] = None
        elif a[k] < b[k]:
            out["counters"][k], out["restarted"] = None, True
        else:
            out["counters"][k] = a[k] - b[k]
    c = out["counters"]
    q, h = c.get("prefix_cache_queries"), c.get("prefix_cache_hits")
    out["prefix_cache_hit_rate"] = round(h / q, 4) if q and h is not None else None
    out["gauges_after"] = {k: a.get(k) for k in GAUGES}
    rows = samples or []
    out["samples"] = {k: _stats([r["metrics"][k] for r in rows if r["metrics"].get(k) is not None])
                      for k in ("num_requests_running", "num_requests_waiting", "kv_cache_usage")}  # fmt: skip
    nulls = [k for k, v in out["counters"].items() if v is None and not out["restarted"]]
    out["warnings"] = [f"counter {k} missing from the server's /metrics: its delta is null" for k in nulls]
    if rows and not out["samples"]["num_requests_running"]["n"]:
        out["warnings"].append("no queue-depth samples with num_requests_running")
    if out["restarted"]:
        out["warnings"].append("a counter went down: the server restarted during the interval")
    for w in out["warnings"]:
        warn(w)
    return out


def wait_start(manifest: Path, stop_file: Path | None = None, timeout_s: float | None = None, poll_s: float = 0.5,
               sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.time) -> float | None:
    """Wait until the run's last invocation records `answering_started_epoch` (eval.run writes it when the first
    question starts, after startup, model probe and corpus preparation). Returns it; None on the stop file or
    timeout (the run ended before answering)."""
    t0 = clock()
    while timeout_s is None or clock() - t0 < timeout_s:
        try:
            inv = (json.loads(Path(manifest).read_text(encoding="utf-8")).get("invocations") or [{}])[-1]
            if inv.get("answering_started_epoch"):
                return float(inv["answering_started_epoch"])
        except (OSError, ValueError):
            pass
        if stop_file is not None and Path(stop_file).exists():
            return None
        sleep(poll_s)
    return None


def result_times(run_root: Path, since: float) -> list[tuple[float, float, bool]]:
    """(start, end, error) per result file of the run written at or after `since`: end = the file's mtime (the
    runner writes a result once its question finished), start = end - latency_s."""
    out = []
    for f in Path(run_root).glob("*/*/*.json"):
        try:
            end = f.stat().st_mtime
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or "qid" not in d or end < since:
            continue
        out.append((end - float(d.get("latency_s") or 0.0), end, bool(d.get("error"))))
    return out


def throughput(*, label: str, runs_dir: Path, before: dict, after: dict, started: float, ended: float,
               samples: list[dict] | None = None, **meta) -> dict:  # fmt: skip
    """runs/<label>/throughput.json. The measurement window is the answering phase: from the manifest's
    `answering_started_epoch` (after startup, model probe and corpus preparation; the `before` snapshot and the sampler
    start there) to the end of the last result. q/h = questions answered without error / window. Also reported: the
    span of the per-question timestamps (first question start to last end) and the whole process wall clock.
    The `after` snapshot is taken when eval.run exits, right after the last result."""
    manifest = {}
    try:
        manifest = json.loads((Path(runs_dir) / label / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    inv = (manifest.get("invocations") or [{}])[-1]
    start = inv.get("answering_started_epoch")
    times = result_times(Path(runs_dir) / label, float(start)) if start else []
    done = sum(1 for *_, err in times if not err)
    errors = int(inv.get("errors", 0) or 0)
    last_end = max((e for _, e, _ in times), default=None)
    window = (last_end - float(start)) if start and last_end else None
    span = (last_end - min(s for s, _, _ in times)) if times else None
    d = delta(before, after, samples)
    toks = d["counters"]
    return {
        "label": label, "process_started_at": datetime.fromtimestamp(started, UTC).isoformat(timespec="seconds"),
        "process_ended_at": datetime.fromtimestamp(ended, UTC).isoformat(timespec="seconds"),
        "process_wall_s": round(max(0.0, ended - started), 1),
        "answering_started_at": inv.get("answering_started_at"),
        "window_s": round(window, 1) if window else None, "results_span_s": round(span, 1) if span else None,
        "questions_answered": done, "errors": errors, "skipped_already_done": int(inv.get("skipped", 0) or 0),
        "questions_per_hour": round(done / window * 3600, 2) if window else None,
        "questions_per_hour_results_span": round(done / span * 3600, 2) if span else None,
        "run_status": inv.get("status"), "concurrency_recorded": inv.get("concurrency"),
        "llm_slots_recorded": inv.get("llm_slots"), "config_fingerprint": manifest.get("config_fingerprint"),
        "commit": manifest.get("commit"), **meta,
        "tokens_per_question": {k: (round(toks[k] / done, 1) if toks.get(k) is not None and done else None)
                                for k in ("prompt_tokens", "generation_tokens")},
        "vllm": d, "saturated": bool(errors) or d["restarted"],
    }  # fmt: skip


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _print(d: dict) -> None:
    print(json.dumps(d, indent=1))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ops/vllm_metrics.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("snapshot", "sample"):
        s = sub.add_parser(name)
        s.add_argument("--url", default=None, help="server base URL (default: endpoints.local_answer without /v1)")
        s.add_argument("--key-env", default="OMNIRAG_LOCAL_KEY")
        s.add_argument("--out")
        if name == "sample":
            s.add_argument("--interval", type=float, default=5.0)
            s.add_argument("--duration", type=float)
            s.add_argument("--stop-file", help="stop once this file exists")
    s = sub.add_parser("wait-start")
    s.add_argument("--manifest", required=True)
    s.add_argument("--stop-file")
    s.add_argument("--timeout", type=float)
    s = sub.add_parser("delta")
    s.add_argument("before")
    s.add_argument("after")
    s.add_argument("--samples")
    s.add_argument("--out")
    s = sub.add_parser("throughput")
    for k in ("--label", "--before", "--after"):
        s.add_argument(k, required=True)
    s.add_argument("--started", type=float, required=True, help="epoch seconds")
    s.add_argument("--ended", type=float, required=True, help="epoch seconds")
    s.add_argument("--samples")
    s.add_argument("--runs-dir", default=str(ROOT / "runs"))
    s.add_argument("--set", dest="question_set")
    s.add_argument("--concurrency", type=int)
    s.add_argument("--llm-slots", type=int)
    s.add_argument("--max-num-seqs", type=int)
    s.add_argument("--exit-code", type=int)
    a = p.parse_args(argv)
    try:
        if a.cmd in ("snapshot", "sample"):
            url = a.url or default_url()

            def fetcher() -> str:
                return fetch(url, a.key_env)

            if a.cmd == "snapshot":
                snap = snapshot(fetcher)
                if a.out:
                    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                    Path(a.out).write_text(json.dumps(snap, indent=1), encoding="utf-8")
                _print(snap)
            else:
                if not a.out:
                    p.error("sample needs --out")
                sample(fetcher, Path(a.out), a.interval, a.duration, Path(a.stop_file) if a.stop_file else None)
        elif a.cmd == "wait-start":
            t = wait_start(Path(a.manifest), Path(a.stop_file) if a.stop_file else None, a.timeout)
            if t is None:
                print("vllm_metrics: the run did not start answering", file=sys.stderr)
                return 1
            print(t)
        elif a.cmd == "delta":
            d = delta(_load(a.before), _load(a.after), read_samples(Path(a.samples)) if a.samples else None)
            if a.out:
                Path(a.out).write_text(json.dumps(d, indent=1), encoding="utf-8")
            _print(d)
        else:
            meta = {"set": a.question_set, "concurrency": a.concurrency, "llm_slots": a.llm_slots,
                    "max_num_seqs": a.max_num_seqs, "exit_code": a.exit_code}  # fmt: skip
            t = throughput(label=a.label, runs_dir=Path(a.runs_dir), before=_load(a.before), after=_load(a.after),
                           started=a.started, ended=a.ended, samples=read_samples(Path(a.samples)) if a.samples
                           else None, **meta)  # fmt: skip
            out = Path(a.runs_dir) / a.label / "throughput.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(t, indent=1), encoding="utf-8")
            v = t["vllm"]
            print(f"{t['label']}: {t['questions_answered']} answered, {t['errors']} errors, window {t['window_s']} s, "
                  f"{t['questions_per_hour']} q/h, prefix-cache hit rate {v['prefix_cache_hit_rate']}, running mean "
                  f"{v['samples']['num_requests_running']['mean']}, waiting mean "
                  f"{v['samples']['num_requests_waiting']['mean']}; {out}")  # fmt: skip
    except RuntimeError as exc:
        print(f"vllm_metrics: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
