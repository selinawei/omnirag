#!/usr/bin/env bash
# Unseen-format comparison (results page 4.3): the 40 allformat questions (8 formats never used in development) for
# RAGFlow and BM25 RAG, plus a fresh freeze-8 OmniRAG run (its own index dir, so parsers are generated anew). Runs on
# the M1 Pro; the cloud full-read rows run from the Air (ops/replan_fullread.sh allformat).
#   bash ops/replan_allformat.sh [rf] [bm25] [omni]      (default: all three, in this order)
# omni runs in the freeze-8 tree ../r11 (freeze-8 code and config); the baselines run in this tree.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/a4m/bin:/opt/homebrew/bin:$PATH
export OMNIRAG_LOCAL_KEY=$(ssh cs2680 cat a4/serve.key) OMNIRAG_EMBED_KEY=$(cat ~/fp/.embed_key)
export RAGFLOW_API_KEY=$(cat ~/fp/ragflow/api_key)
export OMNIRAG_HARDWARE="M1 Pro client + RTX PRO 4500 vLLM (Qwen3.6-35B-A3B)"
STEPS=(
  "rf|AF_allformat_ragflow|.|ragflow|"
  "bm25|AF_allformat_bm25rag|.|bm25rag|"
  "omni|AF_allformat_omnirag|../r11|omnirag|--override paths.index_dir=data/index_af8"
)
want=" ${*:-} "
for row in "${STEPS[@]}"; do
  IFS='|' read -r step label tree system extra <<<"$row"
  [ "$want" = "  " ] || [[ "$want" == *" $step "* ]] || continue
  ok=0
  for attempt in 1 2 3; do
    echo "== $(date -u +%FT%TZ) $label (attempt $attempt)"
    if (cd "$tree" && mkdir -p runs && uv run python -m eval.run --set allformat --system "$system" --repeats 1 \
        --concurrency 4 --label "$label" $extra >> "runs/$label.log" 2>&1); then ok=1; break; fi
    sleep 60
  done
  [ $ok = 1 ] && echo "== $(date -u +%FT%TZ) $label done" || echo "== $(date -u +%FT%TZ) $label failed ($tree/runs/$label.log)"
done
echo "chain complete"
