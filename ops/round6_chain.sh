#!/usr/bin/env bash
# Round 6 reruns at eval-freeze-6 (RUNS.md "Round 6"): the main configuration on the core set (3 runs), OOLONG and
# DataBench (1 run), latency one question at a time, then the three ablations on the synthetic sets (3 runs each).
# Serves Qwen3.6 in the running GPU job, keeps its heartbeat fresh, resumes a run stopped by a dropped link.
#   bash ops/round6_chain.sh [STEP ...]   (repo root, GPU job running; default: every step, in this order)
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=${FREEZE_TAG:-eval-freeze-6}
git diff --quiet "$TAG" -- omnirag eval configs || { echo "omnirag/eval/configs differ from $TAG"; exit 1; }
export OMNIRAG_LOCAL_KEY=$(ssh cs2680 cat a4/serve.key) OMNIRAG_EMBED_KEY=$(cat ~/.config/omnirag/embed.key)
HW="MacBook Air M5 + RTX PRO 4500 vLLM (Qwen3.6-35B-A3B)"

# step | label | sets | repeats | concurrency | extra eval.run args
STEPS=(
  "core|F6_core_omnirag|core|3|4|"
  "oolong|B6_oolong_omnirag|bench_oolong|1|4|"
  "databench|B6_databench_omnirag|bench_databench|1|4|"
  "latency|T6_after_c1|dev_tune|1|1|--limit 12"
  "no_verification|F6_abl_no_verification|core_easy,core_hard|3|4|--profile ablation_no_verification"
  "no_agentic|F6_abl_no_agentic|core_easy,core_hard|3|4|--profile ablation_no_agentic"
  "no_two_paths|F6_abl_no_two_paths|core_easy,core_hard|3|4|--profile ablation_no_two_paths"
)
want=" ${*:-} "
links_up() {
  curl -s -m 10 -o /dev/null http://127.0.0.1:30000/v1/models || bash ops/gpu.sh tunnel >/dev/null 2>&1
  curl -s -m 10 -o /dev/null http://127.0.0.1:30010/v1/models \
    || ssh -fN -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 \
         -L 30010:127.0.0.1:30010 m1pro 2>/dev/null
}
( while sleep 300; do ssh -o BatchMode=yes -o ConnectTimeout=20 cs2680 'touch ~/fp/heartbeat' 2>/dev/null; done ) &
BEAT=$!
trap 'kill $BEAT 2>/dev/null' EXIT
mkdir -p runs
if ! curl -s -m 10 http://127.0.0.1:30000/v1/models 2>/dev/null | grep -q omni-answer; then
  echo "== $(date -u +%FT%TZ) serve qwen36_vllm"
  bash ops/gpu.sh serve qwen36_vllm > runs/serve_round6_chain.log 2>&1 || { echo "server did not come up"; exit 1; }
fi
for row in "${STEPS[@]}"; do
  IFS='|' read -r step label sets reps conc extra <<<"$row"
  [ "$want" = "  " ] || [[ "$want" == *" $step "* ]] || continue
  ok=0
  for attempt in 1 2 3; do  # a run stopped by a dropped link resumes: error results are retried
    links_up
    echo "== $(date -u +%FT%TZ) $label (attempt $attempt)"
    # shellcheck disable=SC2086
    if OMNIRAG_HARDWARE="$HW" uv run python -m eval.run --set "$sets" --system omnirag --repeats "$reps" \
        --concurrency "$conc" --label "$label" $extra >> "runs/$label.log" 2>&1; then ok=1; break; fi
    sleep 60
  done
  [ $ok = 1 ] && echo "== $(date -u +%FT%TZ) $label done" || echo "== $(date -u +%FT%TZ) $label failed (runs/$label.log)"
done
echo "chain complete"
