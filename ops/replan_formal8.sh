#!/usr/bin/env bash
# Formal freeze-8 OmniRAG runs on the clean test sets (docs/plans/2026-12-03-replan/50_preregistration.md): the
# held-out OOLONG/DataBench halves, the large synthetic world, FinLongDocQA test reports, OfficeQA test. Freeze-8 passed
# the dev check (D8_dev vs D7_dev, 17 wins / 4 losses, McNemar p = 0.007; tag eval-freeze-8). 1 repeat. Runs ON the M1 Pro:
#   bash ops/m1.sh run NAME LABEL 'bash ops/replan_formal8.sh [STEP ...]'
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/a4m/bin:/opt/homebrew/bin:$PATH
export OMNIRAG_LOCAL_KEY=$(ssh cs2680 cat a4/serve.key) OMNIRAG_EMBED_KEY=$(cat ~/fp/.embed_key)
export OMNIRAG_HARDWARE="M1 Pro client + RTX PRO 4500 vLLM (Qwen3.6-35B-A3B)"

# step | label | sets
STEPS=(
  "oolong|T8_oolong_omnirag|bench_oolong_heldout"
  "databench|T8_databench_omnirag|bench_databench_heldout"
  "large|T8_large_omnirag|large"
  "finlong|T8_finlong_omnirag|finlong_test"
  "officeqa|T8_officeqa_omnirag|officeqa_test"
)
want=" ${*:-} "
mkdir -p runs
for row in "${STEPS[@]}"; do
  IFS='|' read -r step label sets <<<"$row"
  [ "$want" = "  " ] || [[ "$want" == *" $step "* ]] || continue
  ok=0
  for attempt in 1 2 3; do
    echo "== $(date -u +%FT%TZ) $label (attempt $attempt)"
    if uv run python -m eval.run --set "$sets" --system omnirag --repeats 1 --concurrency 4 \
        --label "$label" >> "runs/$label.log" 2>&1; then ok=1; break; fi
    sleep 120
  done
  [ $ok = 1 ] && echo "== $(date -u +%FT%TZ) $label done" || echo "== $(date -u +%FT%TZ) $label failed (runs/$label.log)"
done
echo "chain complete"
