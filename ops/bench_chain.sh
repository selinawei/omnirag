#!/usr/bin/env bash
# Local-model runs on the added benchmarks (docs/plans/2026-12-01-new-benchmarks.md): OmniRAG and BM25 RAG on
# bench_oolong and bench_databench, 1 repeat each (local GPU runs use one repeat from 2026-12-01). The eval client
# runs on the Air; the answer model is Qwen3.6-35B-A3B in the GPU job (ops/serve/qwen36_vllm.env, tunnel 30000), the
# embedding server is on the M1 Pro (forward 30010). A run stopped by a dropped link resumes (up to 3 attempts).
#   bash ops/bench_chain.sh [omnirag|bm25rag ...]     (repo root, GPU job running and serving qwen36_vllm)
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=${FREEZE_TAG:-eval-freeze-3}
git diff --quiet "$TAG" -- omnirag eval configs || { echo "omnirag/eval/configs differ from $TAG"; exit 1; }
export OMNIRAG_LOCAL_KEY=$(ssh cs2680 cat a4/serve.key) OMNIRAG_EMBED_KEY=$(cat ~/.config/omnirag/embed.key)

links_up() {
  curl -s -m 10 -o /dev/null http://127.0.0.1:30000/v1/models || bash ops/gpu.sh tunnel >/dev/null 2>&1
  curl -s -m 10 -o /dev/null http://127.0.0.1:30010/v1/models \
    || ssh -fN -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 \
         -L 30010:127.0.0.1:30010 m1pro 2>/dev/null
}
mkdir -p runs
for system in ${*:-omnirag bm25rag}; do
  for set in bench_databench bench_oolong; do
    label="B_${set#bench_}_${system}"
    ok=0
    for attempt in 1 2 3; do
      links_up
      echo "== $(date -u +%FT%TZ) $label (attempt $attempt)"
      if OMNIRAG_HARDWARE="MacBook Air M5 + RTX PRO 4500 vLLM (Qwen3.6-35B-A3B NVFP4)" uv run python -m eval.run \
          --set "$set" --system "$system" --repeats 1 --concurrency 4 --label "$label" >> "runs/$label.log" 2>&1; then
        ok=1; break
      fi
      sleep 60
    done
    [ $ok = 1 ] && echo "== $(date -u +%FT%TZ) $label done" || echo "== $(date -u +%FT%TZ) $label failed (runs/$label.log)"
  done
done
echo "chain complete"
