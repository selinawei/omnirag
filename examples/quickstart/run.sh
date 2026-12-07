#!/bin/bash
# OmniRAG quickstart against any OpenAI-compatible endpoint (vLLM, llama.cpp server, Ollama, or a hosted API).
#
#   export OMNIRAG_BASE_URL=http://127.0.0.1:8000/v1   # chat + embeddings endpoint
#   export OMNIRAG_MODEL=<chat model id>              # needs tool calling
#   export OMNIRAG_EMBED_MODEL=<embedding model id>
#   export OMNIRAG_API_KEY=<key>                      # any non-empty string for a local server without auth
#   bash examples/quickstart/run.sh ingest [DIR]      # default DIR: examples/quickstart/files
#   bash examples/quickstart/run.sh ask "What was the total revenue in USD from Gadgets across both regions?"
#   bash examples/quickstart/run.sh serve             # web UI on http://127.0.0.1:8000 (use another port than the model)
#
# The formal runs used two local servers instead (Qwen3.6-35B-A3B on vLLM, Qwen3-Embedding-0.6B); see README.md.
# Parser generation for unseen formats needs Docker (docker build -t omnirag-sandbox:1 ops/sandbox); without it those
# files are stored as plain text and the run says so.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
: "${OMNIRAG_BASE_URL:?set OMNIRAG_BASE_URL}" "${OMNIRAG_MODEL:?set OMNIRAG_MODEL}" "${OMNIRAG_EMBED_MODEL:?set OMNIRAG_EMBED_MODEL}"
: "${OMNIRAG_API_KEY:?set OMNIRAG_API_KEY}"
export OMNIRAG_LOCAL_KEY="$OMNIRAG_API_KEY" OMNIRAG_EMBED_KEY="${OMNIRAG_EMBED_API_KEY:-$OMNIRAG_API_KEY}"
INDEX=${OMNIRAG_INDEX:-$HERE/index}
SET=(--set "endpoints.local_answer.base_url=$OMNIRAG_BASE_URL" --set "endpoints.local_answer.model=$OMNIRAG_MODEL"
     --set "endpoints.local_answer.family=${OMNIRAG_FAMILY:-openai}"
     --set "endpoints.local_embed.base_url=${OMNIRAG_EMBED_BASE_URL:-$OMNIRAG_BASE_URL}"
     --set "endpoints.local_embed.model=$OMNIRAG_EMBED_MODEL" --set "endpoints.local_embed.family=${OMNIRAG_FAMILY:-openai}")
cd "$REPO"
case "${1:-}" in
  ingest) uv run omnirag ingest "${2:-$HERE/files}" --index "$INDEX" "${SET[@]}" ;;
  ask)    uv run omnirag ask "${2:?question}" --index "$INDEX" "${SET[@]}" ;;
  serve)  uv run omnirag serve --index "$INDEX" --port "${PORT:-8080}" "${SET[@]}" ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
