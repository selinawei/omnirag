#!/usr/bin/env bash
# Freeze-8 validation on dev data only (docs/plans/2026-12-03-replan/20_plan_v2.md v2.2): OmniRAG with every freeze-8
# switch on (D8_dev) against the same code with all switches off (`--profile freeze7_controls`, D7_dev), paired, on
# dev sets never used as test: clean OOLONG/DataBench dev halves, FinLongDocQA dev reports, the large synthetic dev
# world, dev_tune, and fresh TAT-QA/ChartQA dev samples. 1 repeat. Runs ON the M1 Pro:
#   bash ops/m1.sh run NAME LABEL 'bash ops/replan_freeze8_dev.sh [STEP ...]'
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/a4m/bin:/opt/homebrew/bin:$PATH
while tmux has-session -t fp-abl_ntp 2>/dev/null; do sleep 60; done
export OMNIRAG_LOCAL_KEY=$(ssh cs2680 cat a4/serve.key) OMNIRAG_EMBED_KEY=$(cat ~/fp/.embed_key)
export OMNIRAG_HARDWARE="M1 Pro client + RTX PRO 4500 vLLM (Qwen3.6-35B-A3B)"
SETS=bench_oolong_dev,bench_databench_dev,finlong_dev,large_dev,dev_tune,tatqa_dev,chartqa_dev

STEPS=(
  "d8|D8_dev|"
  "d7|D7_dev|--profile freeze7_controls"
)
want=" ${*:-} "
mkdir -p runs
for row in "${STEPS[@]}"; do
  IFS='|' read -r step label extra <<<"$row"
  [ "$want" = "  " ] || [[ "$want" == *" $step "* ]] || continue
  ok=0
  for attempt in 1 2 3; do
    echo "== $(date -u +%FT%TZ) $label (attempt $attempt)"
    # shellcheck disable=SC2086
    if uv run python -m eval.run --set "$SETS" --system omnirag --repeats 1 --concurrency 4 \
        --label "$label" $extra >> "runs/$label.log" 2>&1; then ok=1; break; fi
    sleep 60
  done
  [ $ok = 1 ] && echo "== $(date -u +%FT%TZ) $label done" || echo "== $(date -u +%FT%TZ) $label failed (runs/$label.log)"
done
echo "chain complete"
