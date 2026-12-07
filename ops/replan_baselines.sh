#!/usr/bin/env bash
# Replan baselines (docs/plans/2026-12-03-replan/20_plan_v2.md): BM25 RAG and RAGFlow on the new clean test sets, and
# preliminary P4 (RAGFlow agentic vs the existing naive RAGFlow runs on OOLONG-128K and DataBench's small tables).
# Runs ON the M1 Pro (user request 2026-12-03: heavy work off the Air), inside a tree pushed with ops/m1.sh push:
#   bash ops/m1.sh run NAME LABEL 'bash ops/replan_baselines.sh [STEP ...]'
# Waits for the M1's no_two_paths ablation session (tmux fp-abl_ntp) to end first, so one client uses the GPU at a time.
# Keys come from files and are never printed. A step stopped by a dropped link is retried (error results rerun).
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=$HOME/a4m/bin:/opt/homebrew/bin:$PATH
while tmux has-session -t fp-abl_ntp 2>/dev/null; do sleep 60; done
export OMNIRAG_LOCAL_KEY=$(ssh cs2680 cat a4/serve.key) OMNIRAG_EMBED_KEY=$(cat ~/fp/.embed_key)
export RAGFLOW_API_KEY=$(cat ~/fp/ragflow/api_key)
export OMNIRAG_HARDWARE="M1 Pro client + RTX PRO 4500 vLLM (Qwen3.6-35B-A3B)"
SMALL_DB=databench_ibm_hr,databench_stroke,databench_delicatessen,databench_professional

# step | label | sets | system | extra eval.run args
STEPS=(
  "bm25_oolong|H_oolong_bm25rag|bench_oolong_heldout|bm25rag|"
  "bm25_databench|H_databench_bm25rag|bench_databench_heldout|bm25rag|"
  "bm25_large|L_large_bm25rag|large|bm25rag|"
  "bm25_finlong|FL_finlong_bm25rag|finlong_test|bm25rag|"
  "p4_oolong|P4_oolong128k_ragflow_agentic|bench_oolong|ragflow_agentic|--corpora oolong_128k_metaphors,oolong_128k_negation"
  "p4_databench|P4_databench_small_ragflow_agentic|bench_databench|ragflow_agentic|--corpora $SMALL_DB"
  "rf_oolong|H_oolong_ragflow|bench_oolong_heldout|ragflow|"
  "rf_databench|H_databench_ragflow|bench_databench_heldout|ragflow|"
  "rf_large|L_large_ragflow|large|ragflow|"
  "rf_finlong|FL_finlong_ragflow|finlong_test|ragflow|"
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
