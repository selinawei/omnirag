#!/usr/bin/env bash
# API runs on the course API (RUNS.md "Course API runs"): the frontier full-read reference and judge scoring.
#   [FULLREAD_MODEL=claude-haiku-5.5 LABEL=F_core_fullread_haiku] bash ops/api_runs.sh fullread
#   FULLREAD_MODEL=gpt-6-luna FULLREAD_FAMILY=openai LABEL=F_core_fullread_luna ... (non-Anthropic: plain system string)
#                                              # core (100), 1 repeat; default Claude Sonnet 5.5 -> F_core_fullread
#   SET=bench_databench [CORPORA=databench_ibm_hr,...] LABEL=B_databench_fullread_haiku ... fullread
#                                              # another set (default core), optionally only some of its corpora
#   bash ops/api_runs.sh score LABEL [LABEL]   # judge scoring (answers and claims) with GPT-6.1 Terra
# The key is read from ~/.config/omnirag/cs2680_fp.key into OMNIRAG_COURSE_KEY; it is never printed.
# Prices are the ones the course API bills (measured from usage.cost on 2026-11-30); the uncached input price of
# Sonnet is set to its cache-write rate (1.25 x 2.00), so the run cap never undercounts.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${FREEZE_TAG:-eval-freeze-5}  # freeze-5 = freeze-4 + full read asks an empty capped reply once more at low reasoning effort
git diff --quiet "$TAG" -- omnirag eval configs || { echo "omnirag/eval/configs differ from $TAG"; exit 1; }
export OMNIRAG_COURSE_KEY=$(cat ~/.config/omnirag/cs2680_fp.key)
API=https://api.cs2680.com/v1

FULLREAD=(
  --override "endpoints.openrouter_fullread.base_url=$API"
  --override "endpoints.openrouter_fullread.model=${FULLREAD_MODEL:-claude-sonnet-5.5}"
  --override "endpoints.openrouter_fullread.api_key_env=OMNIRAG_COURSE_KEY"
  --override "endpoints.openrouter_fullread.family=${FULLREAD_FAMILY:-anthropic}"
  --override "endpoints.openrouter_fullread.max_concurrency=1"
  --override "endpoints.openrouter_fullread.price_in_per_m=${PRICE_IN:-2.5}"
  --override "endpoints.openrouter_fullread.price_cached_in_per_m=${PRICE_CACHED:-0.2}"
  --override "endpoints.openrouter_fullread.price_out_per_m=${PRICE_OUT:-10.0}"
)
JUDGE=(
  --override "endpoints.openrouter_judge.base_url=$API"
  --override "endpoints.openrouter_judge.model=gpt-6.1-terra"
  --override "endpoints.openrouter_judge.api_key_env=OMNIRAG_COURSE_KEY"
  --override "endpoints.openrouter_judge.family=openai"
  --override "endpoints.openrouter_judge.price_in_per_m=1.25"
  --override "endpoints.openrouter_judge.price_cached_in_per_m=0.125"
  --override "endpoints.openrouter_judge.price_out_per_m=5.0"
  --override "judge.usd_cap=${JUDGE_CAP:-15}"
)

case "${1:-}" in
  fullread)
    OMNIRAG_HARDWARE="MacBook Air M5 client; course API ${FULLREAD_MODEL:-claude-sonnet-5.5}" uv run python -m eval.run \
      --set "${SET:-core}" ${CORPORA:+--corpora "$CORPORA"} --system fullread --repeats 1 --concurrency 1 \
      --label "${LABEL:-F_core_fullread}" \
      "${FULLREAD[@]}" --override "budget.run_usd_cap=${RUN_CAP:-50}" ${EXTRA:-} ;;
  score)
    shift
    for label in "$@"; do uv run python -m eval.score --label "$label" "${JUDGE[@]}"; done ;;
  *) sed -n 2,6p "$0"; exit 2 ;;
esac
