"""Throughput support (offline): vLLM /metrics parsing and deltas, the --max-num-seqs override, ops/throughput.sh."""

import importlib.util
import io
import json
import subprocess
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("vllm_metrics", ROOT / "ops" / "vllm_metrics.py")
vm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vm)

# The vLLM metric names below (vllm:prefix_cache_hits/queries, vllm:num_requests_running/waiting, vllm:prompt_tokens,
# vllm:generation_tokens, vllm:kv_cache_usage_perc, ...) follow vLLM's documentation, not a capture of our server: check
# them once against the live /metrics output of the GPU server (ops/vllm_metrics.py snapshot warns if any is missing).
METRICS = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="omni-answer"} 6.0
vllm:num_requests_waiting{engine="0",model_name="omni-answer"} 2.0
vllm:kv_cache_usage_perc{engine="0",model_name="omni-answer"} 0.41
# TYPE vllm:prefix_cache_queries counter
vllm:prefix_cache_queries_total{engine="0",model_name="omni-answer"} 1000.0
vllm:prefix_cache_hits_total{engine="0",model_name="omni-answer"} 450.0
vllm:prompt_tokens_total{engine="0",model_name="omni-answer"} 5000.0
vllm:generation_tokens_total{engine="0",model_name="omni-answer"} 700.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="omni-answer"} 3.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="omni-answer"} 1.0
vllm:e2e_request_latency_seconds_bucket{engine="0",le="1.0",model_name="omni-answer"} 1.0
"""


def snap(at, **m):
    base = {k: None for k in (*vm.COUNTERS, *vm.GAUGES)}
    return {"at": at, "metrics": {**base, **m}}


def test_parse_and_summarize_sum_label_sets():
    raw = vm.parse_prometheus(METRICS)
    assert raw["vllm:request_success_total"] == 4.0
    s = vm.summarize(raw)
    assert s["prefix_cache_queries"] == 1000.0 and s["prefix_cache_hits"] == 450.0
    assert s["num_requests_running"] == 6.0 and s["num_requests_waiting"] == 2.0 and s["kv_cache_usage"] == 0.41
    assert s["num_preemptions"] is None  # not exposed: None, never 0
    # older names are read as fallbacks
    old = vm.summarize(vm.parse_prometheus("vllm:gpu_prefix_cache_queries_total 10\nvllm:gpu_cache_usage_perc 0.2\n"))
    assert old["prefix_cache_queries"] == 10.0 and old["kv_cache_usage"] == 0.2


def test_delta_hit_rate_tokens_restart_and_samples():
    b = snap(100.0, prefix_cache_queries=1000.0, prefix_cache_hits=450.0, prompt_tokens=5000.0, generation_tokens=700.0)
    a = snap(160.0, prefix_cache_queries=3000.0, prefix_cache_hits=1350.0, prompt_tokens=9000.0,
             generation_tokens=1500.0, num_requests_running=0.0, num_requests_waiting=0.0)  # fmt: skip
    samples = [snap(110, num_requests_running=8.0, num_requests_waiting=4.0),
               snap(120, num_requests_running=6.0, num_requests_waiting=0.0)]  # fmt: skip
    d = vm.delta(b, a, samples)
    assert d["interval_s"] == 60.0 and d["counters"]["prompt_tokens"] == 4000.0
    assert d["prefix_cache_hit_rate"] == pytest.approx(0.45) and not d["restarted"]
    assert d["samples"]["num_requests_running"] == {"mean": 7.0, "max": 8.0, "n": 2}
    restarted = vm.delta(b, snap(160.0, prefix_cache_queries=10.0, prefix_cache_hits=1.0))
    assert restarted["restarted"] and restarted["counters"]["prefix_cache_queries"] is None


def test_fetch_sends_the_key_from_the_environment_and_never_shows_it(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("OMNIRAG_LOCAL_KEY", "sk-secret-123")
    seen = {}

    def fake_urlopen(req, timeout):
        seen["auth"] = req.get_header("Authorization")
        seen["url"] = req.full_url
        return io.BytesIO(METRICS.encode())

    monkeypatch.setattr(vm.urllib.request, "urlopen", fake_urlopen)
    out = tmp_path / "s.json"
    assert vm.main(["snapshot", "--url", "http://127.0.0.1:30000", "--out", str(out)]) == 0
    assert seen == {"auth": "Bearer sk-secret-123", "url": "http://127.0.0.1:30000/metrics"}
    printed = capsys.readouterr().out
    assert "sk-secret" not in printed and "sk-secret" not in out.read_text()
    assert json.loads(out.read_text())["metrics"]["prefix_cache_hits"] == 450.0

    def denied(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(vm.urllib.request, "urlopen", denied)
    assert vm.main(["snapshot", "--url", "http://127.0.0.1:30000"]) == 1
    err = capsys.readouterr().err
    assert "HTTP 401" in err and "sk-secret" not in err


def test_missing_metrics_are_warned_about_loudly(capsys):
    snapv = vm.snapshot(lambda: "vllm:num_requests_running 1\nvllm:prefix_cache_hit_rate 0.4\n", clock=lambda: 5.0)
    err = capsys.readouterr().err
    assert "WARNING" in err and "prefix_cache_hits" in err and "vllm:prefix_cache_hit_rate" in err  # what IS exposed
    assert "prefix_cache_queries" in snapv["missing"] and snapv["metrics"]["num_requests_running"] == 1.0
    d = vm.delta(snapv, {**snapv, "at": 9.0})
    assert d["counters"]["prompt_tokens"] is None and any("prompt_tokens" in w for w in d["warnings"])
    assert "WARNING" in capsys.readouterr().err
    full = vm.snapshot(lambda: METRICS)
    assert "WARNING" in capsys.readouterr().err and full["missing"] == ["num_preemptions"]


def test_sample_stops_at_the_stop_file_and_records_errors(tmp_path):
    stop, out, calls = tmp_path / "stop", tmp_path / "s.jsonl", []

    def fetcher():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("GET x/metrics: URLError")
        return METRICS

    def sleep(_):
        if len(calls) >= 3:
            stop.touch()

    assert vm.sample(fetcher, out, 0.0, stop_file=stop, sleep=sleep) == 3
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert "error" in rows[1] and len(vm.read_samples(out)) == 2


def test_throughput_window_is_the_answering_phase(tmp_path):
    """q/h over [answering start, last result end]: startup and corpus preparation (before the start) do not count,
    results older than the start (an earlier invocation) are ignored, error results are not answered questions."""
    import os

    run = tmp_path / "L"
    (run / "omnirag" / "1").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"commit": "c", "config_fingerprint": "f", "invocations": [
        {"done": 3, "errors": 1, "skipped": 0, "status": "complete_with_errors", "concurrency": 16,
         "llm_slots": {"127.0.0.1:30000": 16}, "answering_started_epoch": 1000.0,
         "answering_started_at": "2026-12-03T00:00:00+00:00"}]}))  # fmt: skip
    for qid, end, lat, err in (("q1", 1600.0, 300.0, None), ("q2", 2200.0, 600.0, None), ("q3", 2800.0, 600.0, None),
                               ("q4", 2500.0, 10.0, "ReadTimeout"), ("old", 500.0, 50.0, None)):  # fmt: skip
        f = run / "omnirag" / "1" / f"{qid}.json"
        f.write_text(json.dumps({"qid": qid, "latency_s": lat, "error": err}))
        os.utime(f, (end, end))
    b = snap(0.0, prefix_cache_queries=0.0, prefix_cache_hits=0.0, prompt_tokens=0.0, generation_tokens=0.0)
    a = snap(3600.0, prefix_cache_queries=100.0, prefix_cache_hits=40.0, prompt_tokens=30000.0, generation_tokens=300.0)
    t = vm.throughput(label="L", runs_dir=tmp_path, before=b, after=a, started=100.0, ended=2900.0, concurrency=16)
    assert t["process_wall_s"] == 2800.0 and t["window_s"] == 1800.0 and t["results_span_s"] == 1500.0
    assert t["questions_answered"] == 3 and t["questions_per_hour"] == 6.0
    assert t["questions_per_hour_results_span"] == 7.2
    assert t["tokens_per_question"]["prompt_tokens"] == 10000.0 and t["vllm"]["prefix_cache_hit_rate"] == 0.4
    assert t["saturated"] is True and t["llm_slots_recorded"] == {"127.0.0.1:30000": 16}


def test_wait_start_returns_at_the_answering_start_or_the_stop_file(tmp_path):
    m, stop = tmp_path / "manifest.json", tmp_path / "stop"
    polls = []

    def sleep(_):
        polls.append(1)
        if len(polls) == 2:
            m.write_text(json.dumps({"invocations": [{"answering_started_epoch": 12.5}]}))

    assert vm.wait_start(m, stop, sleep=sleep) == 12.5 and len(polls) == 2
    m.write_text(json.dumps({"invocations": [{}]}))
    stop.touch()
    assert vm.wait_start(m, stop, sleep=lambda _: None) is None


def _fake_bin(d: Path, name: str, body: str) -> None:
    f = d / name
    f.write_text("#!/bin/bash\n" + body + "\n")
    f.chmod(0o755)


def _serve_up(tmp_path: Path, *args: str) -> tuple[subprocess.CompletedProcess, list[str], str]:
    """Run ops/remote/serve_up.sh for real in a fake HOME: the env file, the venv and `vllm` are stubs; the stub
    records the arguments it was started with."""
    home = tmp_path / "home"
    (home / "fp" / "serve").mkdir(parents=True)
    (home / "fp" / "ops").mkdir(parents=True)
    (home / "fp" / "logs").mkdir(parents=True)
    (home / "a4").mkdir(parents=True)
    (home / "a4" / "serve.key").write_text("k-dummy-serve-key")
    bin_dir = home / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").write_text(f'export PATH="{bin_dir}:$PATH"\n')
    _fake_bin(bin_dir, "vllm", f'printf "%s\\n" "$@" > "{home}/vllm_args"')
    _fake_bin(home / "fp" / "ops", "serve_stop.sh", "exit 0")
    (home / "fp" / "serve" / "m.env").write_text(
        f"ENGINE=vllm\nVENV={home}/venv\nMODEL=org/model\nSERVED_NAME=omni-answer\nPORT=30000\n"
        'ARGS="--max-model-len 65536 --max-num-seqs 8 --enable-auto-tool-choice"\n'
    )
    r = subprocess.run(["bash", str(ROOT / "ops" / "remote" / "serve_up.sh"), "m", *args], cwd=tmp_path,
                       env={"HOME": str(home), "PATH": "/usr/bin:/bin", "USER": "u"}, capture_output=True, text=True,
                       check=False)  # fmt: skip
    argv = (home / "vllm_args").read_text().split("\n") if (home / "vllm_args").exists() else []
    log = (home / "fp" / "logs" / "server-30000.log").read_text() if (home / "fp/logs/server-30000.log").exists() else ""
    return r, argv, log


def _flag(argv: list[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv else None


def test_serve_up_starts_vllm_with_the_env_file_or_the_override(tmp_path):
    r, argv, log = _serve_up(tmp_path / "a")
    assert r.returncode == 0 and _flag(argv, "--max-num-seqs") == "8" and argv.count("--max-num-seqs") == 1
    assert _flag(argv, "--max-model-len") == "65536" and "--enable-auto-tool-choice" in argv  # the rest unchanged
    r, argv, log = _serve_up(tmp_path / "b", "16")
    assert r.returncode == 0 and _flag(argv, "--max-num-seqs") == "16" and argv.count("--max-num-seqs") == 1
    assert "--max-num-seqs 16" in log and "k-dummy-serve-key" not in log  # effective ARGS logged, the key never
    r, argv, _ = _serve_up(tmp_path / "c", "16x")
    assert r.returncode == 2 and argv == []  # a bad value starts nothing


def _gpu_serve(tmp_path: Path, seqs: str | None) -> tuple[subprocess.CompletedProcess, str]:
    """Run ops/gpu.sh serve for real with stub ssh/scp that record the remote commands (no cluster is touched)."""
    home, bin_dir = tmp_path / "home", tmp_path / "bin"
    (home / "cs2680_a4_cache").mkdir(parents=True)
    (home / "cs2680_a4_cache" / "gpu_job").write_text("JOBID=1\nNODE=n1\nSTARTED=0\nOWNER=final_project\n")
    bin_dir.mkdir()
    _fake_bin(bin_dir, "ssh", f'printf "%s\\n" "$*" >> "{tmp_path}/remote"; exit 0')
    _fake_bin(bin_dir, "scp", "exit 0")
    env = {"HOME": str(home), "PATH": f"{bin_dir}:/usr/bin:/bin", **({"MAX_NUM_SEQS": seqs} if seqs else {})}
    r = subprocess.run(["bash", str(ROOT / "ops" / "gpu.sh"), "serve", "qwen36_vllm"], env=env, capture_output=True,
                       text=True, check=False, timeout=60)  # fmt: skip
    remote = (tmp_path / "remote").read_text() if (tmp_path / "remote").exists() else ""
    return r, remote


def test_gpu_serve_passes_max_num_seqs_to_the_remote_start(tmp_path):
    r, remote = _gpu_serve(tmp_path / "a", "16")
    assert r.returncode == 0 and "serve_up.sh qwen36_vllm 16'" in remote
    r, remote = _gpu_serve(tmp_path / "b", None)
    assert r.returncode == 0 and "serve_up.sh qwen36_vllm '" in remote  # unset: the env file's value
    r, remote = _gpu_serve(tmp_path / "c", "abc")
    assert r.returncode == 2 and "serve_up.sh" not in remote


@pytest.mark.parametrize("script", ["ops/gpu.sh", "ops/remote/serve_up.sh", "ops/throughput.sh"])
def test_scripts_parse(script):
    subprocess.run(["bash", "-n", script], cwd=ROOT, check=True)


def test_throughput_script_rejects_a_bad_level_before_any_work():
    r = subprocess.run(["bash", "ops/throughput.sh", "bench_oolong", "TP_x", "33"], cwd=ROOT, capture_output=True,
                       text=True, env={"PATH": "/usr/bin:/bin"}, check=False)  # fmt: skip
    assert r.returncode == 2 and "1..32" in r.stderr
