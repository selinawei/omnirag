# Parser sandbox

Parsers that the model writes for unseen formats (`omnirag/parsergen`) are untrusted code. They are never imported
into the OmniRAG process: every run, at acceptance and on every reuse, goes through a sandbox chosen by
`parsergen.sandbox` in the config.

| `parsergen.sandbox` | Where | Boundary |
| --- | --- | --- |
| `docker` (default) | M1 Pro, Docker via OrbStack | yes: no network, memory/CPU/pid caps, read-only root, unprivileged user |
| `local` | anywhere (tests, development) | **no**: a `python -I` subprocess as the current user, with a timeout and `resource` limits only |

The cluster has no Docker. Run ingestion with parser generation on the M1 Pro, or turn it off there with
`--set components.parsergen=false` (unseen formats are then read as plain text).

## Build

On the M1 Pro (or any machine with Docker):

```bash
docker build -t omnirag-sandbox:1 ops/sandbox
docker run --rm omnirag-sandbox:1 python -c "import pandas, pyarrow, pptx, ebooklib, lxml, bs4, openpyxl, gpxpy, nbformat; print('ok')"
```

The image is `python:3.12-slim` plus the packages the writer is told about (`SANDBOX_LIBRARIES` in
`omnirag/parsergen/sandbox.py`; keep the Dockerfile and that list in sync). Versions are pinned to `uv.lock` where
the package is also a project dependency. If you change the image, bump the tag (`omnirag-sandbox:2`) and
`parsergen.docker_image`.

## What a run looks like

`DockerSandbox.run(code, sample)` writes `parser.py` and the runner `_omnirag_runner.py` to a fresh temp dir and
runs, roughly:

```bash
docker run --rm --pull never --name omnirag-pg-<id> --network none --memory 2048m --memory-swap 2048m --cpus 2 \
  --pids-limit 128 --read-only --tmpfs /tmp:rw,size=256m,noexec,nosuid --cap-drop ALL \
  --security-opt no-new-privileges \
  --user 65534:65534 \
  --mount type=bind,source=<tmp>/parser,target=/parser,readonly \
  --mount type=bind,source=<sample>,target=/data/<name>,readonly \
  -w /tmp omnirag-sandbox:1 \
  timeout -k 5 60 python -I -B /parser/_omnirag_runner.py /parser/parser.py /data/<name> <rlimits> <max bytes>
```

The runner imports `parser.py`, calls `parse(path)` and writes one JSON envelope to stdout (`{"ok": true,
"result": ...}` or `{"ok": false, "error_type": ..., "error": ..., "traceback": ...}`); whatever the parser prints
goes to stderr. On the host the output is size-capped (`parsergen.max_output_mb`), the stderr tail is kept for the
check report, and a run past `parsergen.timeout_s` (+ `startup_grace_s` for container start-up) is killed with
`docker kill`. A sample file that is not world-readable is copied into the temp dir first, because the container
user cannot read it otherwise. Limits come from `parsergen.memory_mb`, `cpus`, `timeout_s` and `max_output_mb`.

If the image is missing or Docker is not running, `ensure_available()` fails before any model call and the file is
ingested as plain text with a warning naming the build command above.

## Smoke test

`tests/test_parsergen.py::test_docker_sandbox_smoke` runs a trivial parser in the image; it is skipped unless
`docker image inspect omnirag-sandbox:1` succeeds. On the M1 Pro:

```bash
uv run pytest -q tests/test_parsergen.py -k docker
```
