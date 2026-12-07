#!/usr/bin/env bash
# Run the Air-side freeze-1 labels (RUNS.md) in order. Each label resumes (eval.run skips questions that already
# have a result), so after a GPU job ends the chain is simply started again. Stops at the first failing label.
#   bash ops/air_chain.sh            (from the repo root, with the tunnel to port 30000 up)
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=${FREEZE_TAG:-eval-freeze-1}  # the code trees must match the freeze tag (later docs/ops commits are fine)
git diff --quiet "$TAG" -- omnirag eval configs || { echo "omnirag/eval/configs differ from $TAG"; exit 1; }
while pgrep -f 'eval.run .*--label F_core_omnirag' >/dev/null; do sleep 60; done  # wait for a running core label
export OMNIRAG_LOCAL_KEY=$(ssh cs2680 cat a4/serve.key) OMNIRAG_EMBED_KEY=$(cat ~/.config/omnirag/embed.key)
export OMNIRAG_HARDWARE="MacBook Air M5 + RTX PRO 4500 vLLM"
run() { local label=$1; shift; echo "== $(date -u +%FT%TZ) $label"
  uv run python -m eval.run "$@" --label "$label" >> "runs/$label.log" 2>&1 || { echo "$label failed (see runs/$label.log)"; exit 1; }
  echo "== $(date -u +%FT%TZ) $label done"; }
run F_core_omnirag --set core --system omnirag --repeats 3 --concurrency 3
run F_core_bm25rag --set core --system bm25rag --repeats 3 --concurrency 3
for p in no_two_paths no_agentic no_verification; do
  run F_abl_$p --set core_easy,core_hard --system omnirag --profile ablation_$p --repeats 3 --concurrency 3
done
run M_qwen36 --set dev,dev_public --system omnirag --repeats 1 --concurrency 3
echo "chain complete"
