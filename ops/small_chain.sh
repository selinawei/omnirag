#!/usr/bin/env bash
# Small-model swap (RUNS.md "Small-model swap"): serve each model in the running GPU job as omni-answer, run
# dev + dev_public on the frozen index with the model card's sampling, then stop the server and delete the weights
# from the node's /local_scratch. A model whose server does not come up is logged and skipped.
#   [REPEATS=3] bash ops/small_chain.sh [CONFIG ...]   (repo root, GPU job running; default: all four; a label
#   already run resumes and adds the missing repeats)
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=${FREEZE_TAG:-eval-freeze-1}
git diff --quiet "$TAG" -- omnirag eval configs || { echo "omnirag/eval/configs differ from $TAG"; exit 1; }
export OMNIRAG_LOCAL_KEY=$(ssh cs2680 cat a4/serve.key) OMNIRAG_EMBED_KEY=$(cat ~/.config/omnirag/embed.key)

# config | label | family | model | sampling (model card; YAML for endpoints.local_answer.extra_body)
MODELS=(
  "qwen35_9b_vllm|S_qwen35_9b|qwen|Qwen/Qwen3.5-9B|{temperature: 1.0, top_p: 0.95, top_k: 20, presence_penalty: 1.5}"
  "granite42_8b_vllm|S_granite42_8b|ibm|ibm-granite/granite-4.2-8b-fp8|{temperature: 1.0, top_p: 0.95}"
  "qwen35_4b_vllm|S_qwen35_4b|qwen|Qwen/Qwen3.5-4B|{temperature: 1.0, top_p: 0.95, top_k: 20, presence_penalty: 1.5}"
  "bolt_e4b_vllm|S_bolt_e4b|nvidia|nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16|{temperature: 1.0, top_p: 0.95, top_k: 64}"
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
# The Air's links drop now and then (VPN, Tailscale userspace): before each run, reopen the GPU tunnel and the
# forward to the embedding server on the M1 Pro (127.0.0.1:30010) when they do not answer.
links_up() {
  curl -s -m 10 -o /dev/null http://127.0.0.1:30000/v1/models || bash ops/gpu.sh tunnel >/dev/null 2>&1
  curl -s -m 10 -o /dev/null http://127.0.0.1:30010/v1/models \
    || ssh -fN -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 \
         -L 30010:127.0.0.1:30010 m1pro 2>/dev/null
}
for row in "${MODELS[@]}"; do
  IFS='|' read -r cfg label family model sampling <<<"$row"
  [ "$want" = "  " ] || [[ "$want" == *" $cfg "* ]] || continue
  echo "== $(date -u +%FT%TZ) $label: serve $cfg"
  if bash ops/gpu.sh serve "$cfg" > "runs/serve_$label.log" 2>&1; then
    extra=()
    win=$(window_override "$cfg") && extra+=(--override "$win")
    ok=0
    for attempt in 1 2 3; do  # a run stopped by a dropped link resumes: error results are retried
      links_up
      echo "== $(date -u +%FT%TZ) $label: run (attempt $attempt)"
      if OMNIRAG_HARDWARE="MacBook Air M5 + RTX PRO 4500 vLLM ($model)" uv run python -m eval.run \
          --set dev,dev_public --system omnirag --repeats "${REPEATS:-1}" --concurrency 4 \
          --override "endpoints.local_answer.family=$family" --override "endpoints.local_answer.extra_body=$sampling" \
          ${extra[@]+"${extra[@]}"} \
          --label "$label" >> "runs/$label.log" 2>&1; then ok=1; break; fi
      sleep 60
    done
    [ $ok = 1 ] && echo "== $(date -u +%FT%TZ) $label done" || echo "== $(date -u +%FT%TZ) $label run failed (runs/$label.log)"
  else
    echo "== $(date -u +%FT%TZ) $label: server did not come up (runs/serve_$label.log)"
  fi
  bash ops/gpu.sh stopserver >/dev/null 2>&1
  bash ops/gpu.sh sh 'rm -rf /local_scratch/$USER/hf' >/dev/null 2>&1
done
echo "chain complete"
