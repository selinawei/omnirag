#!/usr/bin/env bash
# Answer-model swap on the added benchmarks (RUNS.md "Model swap on the added benchmarks", user request 2026-12-02):
# each model of the earlier swaps (RUNS.md "Model swap", "Small-model swap") is served in the running GPU job as
# omni-answer and runs OmniRAG on bench_oolong and bench_databench, 1 repeat, on the index built at freeze-3 (same
# fingerprint, no re-ingest). Settings per model are those of its earlier swap run: the M_* models at the frozen
# decoding, the S_* models with their model card's sampling. Then the server stops and the weights are deleted from
# the node's /local_scratch. A model whose server does not come up is logged and skipped; a label already run
# resumes. While the chain runs, a background loop keeps the GPU job's heartbeat fresh (the watchdog ends the job
# after 30 min without one).
#   bash ops/bench_swap_chain.sh [CONFIG ...]   (repo root, GPU job running; default: all seven, in this order)
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=${FREEZE_TAG:-eval-freeze-5}
git diff --quiet "$TAG" -- omnirag eval configs || { echo "omnirag/eval/configs differ from $TAG"; exit 1; }
export OMNIRAG_LOCAL_KEY=$(ssh cs2680 cat a4/serve.key) OMNIRAG_EMBED_KEY=$(cat ~/.config/omnirag/embed.key)

# config | label suffix | family | model | sampling (YAML for endpoints.local_answer.extra_body; "-" = frozen decoding)
MODELS=(
  "granite42_8b_vllm|granite42_8b|ibm|ibm-granite/granite-4.2-8b-fp8|{temperature: 1.0, top_p: 0.95}"
  "gemma4_vllm|gemma4|google|nvidia/Gemma-4-26B-A4B-NVFP4|-"
  "qwen38_vllm|qwen38|qwen|nvidia/Qwen3.8-27B-NVFP4|-"
  "gptoss20b_vllm|gptoss|openai|openai/gpt-oss-20b|-"
  "qwen35_9b_vllm|qwen35_9b|qwen|Qwen/Qwen3.5-9B|{temperature: 1.0, top_p: 0.95, top_k: 20, presence_penalty: 1.5}"
  "qwen35_4b_vllm|qwen35_4b|qwen|Qwen/Qwen3.5-4B|{temperature: 1.0, top_p: 0.95, top_k: 20, presence_penalty: 1.5}"
  "bolt_e4b_vllm|bolt_e4b|nvidia|nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16|{temperature: 1.0, top_p: 0.95, top_k: 64}"
)
want=" ${*:-} "
# The serving window of a model (its env file's --max-model-len) as endpoints.local_answer.context_tokens, so the agent
# loop's context guard uses the real window (default 65536); only when this checkout's config has that setting.
window_override() {
  local n
  n=$(grep -o -- '--max-model-len [0-9]*' "ops/serve/$1.env" | awk '{print $2}')
  [ -n "$n" ] && uv run python -c "from omnirag.config import Endpoint; assert 'context_tokens' in Endpoint.model_fields" \
    2>/dev/null && echo "endpoints.local_answer.context_tokens=$n"
}
links_up() {
  curl -s -m 10 -o /dev/null http://127.0.0.1:30000/v1/models || bash ops/gpu.sh tunnel >/dev/null 2>&1
  curl -s -m 10 -o /dev/null http://127.0.0.1:30010/v1/models \
    || ssh -fN -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 \
         -L 30010:127.0.0.1:30010 m1pro 2>/dev/null
}
( while sleep 300; do ssh -o BatchMode=yes -o ConnectTimeout=20 cs2680 'touch ~/fp/heartbeat' 2>/dev/null; done ) &
BEAT=$!
trap 'kill $BEAT 2>/dev/null' EXIT
mkdir -p runs
for row in "${MODELS[@]}"; do
  IFS='|' read -r cfg suffix family model sampling <<<"$row"
  [ "$want" = "  " ] || [[ "$want" == *" $cfg "* ]] || continue
  echo "== $(date -u +%FT%TZ) $suffix: serve $cfg"
  if bash ops/gpu.sh serve "$cfg" > "runs/serve_bench_$suffix.log" 2>&1; then
    extra=(--override "endpoints.local_answer.family=$family")
    win=$(window_override "$cfg") && extra+=(--override "$win")
    [ "$sampling" = "-" ] || extra+=(--override "endpoints.local_answer.extra_body=$sampling")
    for set in bench_oolong bench_databench; do
      label="B_${set#bench_}_omnirag_$suffix"
      ok=0
      for attempt in 1 2 3; do  # a run stopped by a dropped link resumes: error results are retried
        links_up
        echo "== $(date -u +%FT%TZ) $label (attempt $attempt)"
        if OMNIRAG_HARDWARE="MacBook Air M5 + RTX PRO 4500 vLLM ($model)" uv run python -m eval.run \
            --set "$set" --system omnirag --repeats 1 --concurrency 4 "${extra[@]}" \
            --label "$label" >> "runs/$label.log" 2>&1; then ok=1; break; fi
        sleep 60
      done
      [ $ok = 1 ] && echo "== $(date -u +%FT%TZ) $label done" || echo "== $(date -u +%FT%TZ) $label failed (runs/$label.log)"
    done
  else
    echo "== $(date -u +%FT%TZ) $suffix: server did not come up (runs/serve_bench_$suffix.log)"
  fi
  bash ops/gpu.sh stopserver >/dev/null 2>&1
  bash ops/gpu.sh sh 'rm -rf /local_scratch/$USER/hf' >/dev/null 2>&1
done
echo "chain complete"
