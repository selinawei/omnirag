#!/bin/bash
# One throughput point: OmniRAG on one question set at one concurrency, with vLLM /metrics snapshots before and after,
# a queue-depth sampler during the run, and runs/<LABEL>/throughput.json (questions/hour, prefix-cache hit rate,
# tokens). The window is the answering phase only: it opens when eval.run records answering_started_epoch (after
# startup, model probe and corpus preparation) and closes at the last result; q/h = answered / window. Run from the
# repository root on the harness machine, with the GPU server up and the tunnel open.
#
#   [LLM_SLOTS=N] [MAX_NUM_SEQS=N] [SAMPLE_S=5] bash ops/throughput.sh SET LABEL CONCURRENCY [extra eval.run args...]
#
#   SET          question set (e.g. bench_oolong, bench_databench)
#   LABEL        a NEW run label (an existing label with results is refused: a resumed run's wall clock is not a rate)
#   CONCURRENCY  questions in flight, 1..32 (eval.run --concurrency)
#   LLM_SLOTS    model calls in flight per host: --override endpoints.local_answer.max_concurrency=LLM_SLOTS
#                (default: MAX_NUM_SEQS, else 8 = the config default, which leaves the config fingerprint unchanged)
#   MAX_NUM_SEQS the server's vLLM --max-num-seqs, recorded only; start the server with it first:
#                MAX_NUM_SEQS=16 bash ops/gpu.sh serve qwen36_vllm
#
# Example (c=16 on OOLONG, freeze-7 config, paired with B7's c=4):
#   MAX_NUM_SEQS=16 bash ops/gpu.sh serve qwen36_vllm
#   MAX_NUM_SEQS=16 bash ops/throughput.sh bench_oolong TP_oolong_c16 16
#
# Read the server log's "GPU KV cache size" / "Maximum concurrency" lines before choosing levels. Any error result
# marks the level as saturated (throughput.json "saturated": true). The key ($OMNIRAG_LOCAL_KEY) is read from the
# environment by eval.run and ops/vllm_metrics.py and never printed.
set -euo pipefail
SET=${1:?usage: ops/throughput.sh SET LABEL CONCURRENCY [eval.run args...]}
LABEL=${2:?label}
C=${3:?concurrency}
shift 3
[[ "$C" =~ ^[1-9][0-9]*$ ]] && (( C <= 32 )) || { echo "CONCURRENCY must be 1..32" >&2; exit 2; }
SLOTS=${LLM_SLOTS:-${MAX_NUM_SEQS:-8}}
[[ "$SLOTS" =~ ^[1-9][0-9]*$ ]] || { echo "LLM_SLOTS/MAX_NUM_SEQS must be a positive integer" >&2; exit 2; }
SAMPLE_S=${SAMPLE_S:-5}
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT=runs/$LABEL
if compgen -G "$OUT/omnirag/1/*.json" >/dev/null; then
  echo "runs/$LABEL already has results: use a new label (a resumed run's wall clock is not a throughput)" >&2; exit 2
fi
[ -n "${OMNIRAG_LOCAL_KEY:-}" ] || { echo "OMNIRAG_LOCAL_KEY is not set" >&2; exit 2; }
mkdir -p "$OUT"
PY=$(uv run python -c 'import sys; print(sys.executable)')   # the project venv, called directly (clean kill)
M="$PY ops/vllm_metrics.py"
now() { "$PY" -c 'import time; print(f"{time.time():.3f}")'; }
STOP=$OUT/.sampler_stop
rm -f "$STOP"

# The window opens when eval.run starts answering (manifest answering_started_epoch, after startup, model probe and
# corpus preparation): only then the "before" snapshot and the sampler, so neither counts preparation work.
( $M wait-start --manifest "$OUT/manifest.json" --stop-file "$STOP" >/dev/null \
  && $M snapshot --out "$OUT/vllm_before.json" >/dev/null \
  && exec $M sample --out "$OUT/vllm_samples.jsonl" --interval "$SAMPLE_S" --stop-file "$STOP" ) &
SAMPLER=$!
trap 'touch "$STOP"; kill $SAMPLER 2>/dev/null || true' EXIT
T0=$(now)
set +e
uv run python -m eval.run --set "$SET" --system omnirag --label "$LABEL" --repeats 1 --concurrency "$C" \
  --override "endpoints.local_answer.max_concurrency=$SLOTS" "$@" 2>&1 | tee "$OUT/throughput_run.log"
RC=${PIPESTATUS[0]}
set -e
T1=$(now)
touch "$STOP"; wait $SAMPLER 2>/dev/null || true; trap - EXIT; rm -f "$STOP"
[ -s "$OUT/vllm_before.json" ] || { echo "eval.run never started answering (exit $RC): no throughput point" >&2; exit 1; }
$M snapshot --out "$OUT/vllm_after.json" >/dev/null
$M throughput --label "$LABEL" --before "$OUT/vllm_before.json" --after "$OUT/vllm_after.json" \
  --samples "$OUT/vllm_samples.jsonl" --started "$T0" --ended "$T1" --set "$SET" --concurrency "$C" \
  --llm-slots "$SLOTS" ${MAX_NUM_SEQS:+--max-num-seqs "$MAX_NUM_SEQS"} --exit-code "$RC"
exit "$RC"
