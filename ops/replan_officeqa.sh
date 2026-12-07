#!/usr/bin/env bash
# OfficeQA on the M1 Pro (docs/plans/2026-12-03-replan/50_preregistration.md, revision 3): freeze-8 dev check on
# officeqa_dev (all switches on vs `--profile freeze7_controls`), then the BM25 RAG and RAGFlow baselines on
# officeqa_test. Waits for the freeze-8 dev chain (tmux fp-f8dev) so at most two clients share the GPU. 1 repeat.
#   bash ops/m1.sh run NAME LABEL 'bash ops/replan_officeqa.sh [STEP ...]'
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/a4m/bin:/opt/homebrew/bin:$PATH
while tmux has-session -t fp-f8dev 2>/dev/null; do sleep 60; done
export OMNIRAG_LOCAL_KEY=$(ssh cs2680 cat a4/serve.key) OMNIRAG_EMBED_KEY=$(cat ~/fp/.embed_key)
export RAGFLOW_API_KEY=$(cat ~/fp/ragflow/api_key)
export OMNIRAG_HARDWARE="M1 Pro client + RTX PRO 4500 vLLM (Qwen3.6-35B-A3B)"

# step | label | sets | system | extra eval.run args
STEPS=(
  "d8|D8_officeqa_dev|officeqa_dev|omnirag|"
  "d7|D7_officeqa_dev|officeqa_dev|omnirag|--profile freeze7_controls"
  "bm25|O_officeqa_bm25rag|officeqa_test|bm25rag|"
  "rf|O_officeqa_ragflow|officeqa_test|ragflow|"
)
want=" ${*:-} "
mkdir -p runs
for row in "${STEPS[@]}"; do
  IFS='|' read -r step label sets system extra <<<"$row"
  [ "$want" = "  " ] || [[ "$want" == *" $step "* ]] || continue
  ok=0
  for attempt in 1 2 3; do
    echo "== $(date -u +%FT%TZ) $label (attempt $attempt)"
    # shellcheck disable=SC2086
    if uv run python -m eval.run --set "$sets" --system "$system" --repeats 1 --concurrency 4 \
        --label "$label" $extra >> "runs/$label.log" 2>&1; then ok=1; break; fi
    sleep 60
  done
  [ $ok = 1 ] && echo "== $(date -u +%FT%TZ) $label done" || echo "== $(date -u +%FT%TZ) $label failed (runs/$label.log)"
done
echo "chain complete"
