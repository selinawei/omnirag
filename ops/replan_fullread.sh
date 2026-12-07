#!/usr/bin/env bash
# Frontier full-read on the clean test sets (docs/plans/2026-12-03-replan/20_plan_v2.md, API phase), on the course API
# from the Air (API calls only). One model per invocation, sets in order; questions of one corpus run back to back
# (concurrency 1) so the prompt cache is hit. A corpus larger than the model's window is recorded as context_overflow
# ("cannot run", never scored as wrong).
#   MODEL=claude-haiku-5.5 TAG=haiku bash ops/replan_fullread.sh [SET ...]
#   MODEL=gpt-6-luna FAMILY=openai TAG=luna bash ops/replan_fullread.sh
set -uo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:?}" "${TAG:?}"
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || SETS=(bench_oolong_heldout bench_databench_heldout large finlong_test officeqa_test)
short() { case $1 in bench_oolong_heldout) echo H_oolong;; bench_databench_heldout) echo H_databench;; large) echo L_large;;
  finlong_test) echo FL_finlong;; officeqa_test) echo O_officeqa;; *) echo "$1";; esac; }
for s in "${SETS[@]}"; do
  label="$(short "$s")_fullread_$TAG"
  for attempt in 1 2; do
    echo "== $(date -u +%FT%TZ) $label (attempt $attempt)"
    if FREEZE_TAG=HEAD SET="$s" LABEL="$label" FULLREAD_MODEL="$MODEL" FULLREAD_FAMILY="${FAMILY:-anthropic}" \
        PRICE_IN="${PRICE_IN:-0.10}" PRICE_CACHED="${PRICE_CACHED:-0.01}" PRICE_OUT="${PRICE_OUT:-0.50}" \
        RUN_CAP="${RUN_CAP:-10}" bash ops/api_runs.sh fullread >> "runs/$label.log" 2>&1; then break; fi
    sleep 60
  done
  tail -1 "runs/$label.log"
done
echo "chain complete"
