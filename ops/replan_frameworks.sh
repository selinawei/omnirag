#!/usr/bin/env bash
# New local RAG baselines (LlamaIndex vector, LlamaIndex text-to-SQL, LightRAG) on the clean test sets, same local
# model and embedding endpoint as every other system. 1 repeat. Runs ON the M1 Pro (LightRAG's ingest is an LLM job):
#   bash ops/m1.sh run NAME LABEL 'bash ops/replan_frameworks.sh SYSTEM [SET ...]'
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/a4m/bin:/opt/homebrew/bin:$PATH
export OMNIRAG_LOCAL_KEY=$(ssh cs2680 cat a4/serve.key) OMNIRAG_EMBED_KEY=$(cat ~/fp/.embed_key)
export OMNIRAG_HARDWARE="M1 Pro client + RTX PRO 4500 vLLM (Qwen3.6-35B-A3B)"
system=${1:?system}; shift
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || SETS=(bench_oolong_heldout bench_databench_heldout large finlong_test officeqa_test)
short() { case $1 in bench_oolong_heldout) echo H_oolong;; bench_databench_heldout) echo H_databench;; large) echo L_large;;
  finlong_test) echo FL_finlong;; officeqa_test) echo O_officeqa;; *) echo "$1";; esac; }
mkdir -p runs
for s in "${SETS[@]}"; do
  label="$(short "$s")_$system"; ok=0
  for attempt in 1 2 3; do
    echo "== $(date -u +%FT%TZ) $label (attempt $attempt)"
    if uv run --extra baselines python -m eval.run --set "$s" --system "$system" --repeats 1 --concurrency 4 \
        --label "$label" >> "runs/$label.log" 2>&1; then ok=1; break; fi
    sleep 60
  done
  [ $ok = 1 ] && echo "== $(date -u +%FT%TZ) $label done" || echo "== $(date -u +%FT%TZ) $label failed (runs/$label.log)"
done
echo "chain complete"
