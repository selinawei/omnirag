#!/bin/bash
# In the GPU job: stop our server on PORT, or all of ours with "all"; wait until the processes are gone.
set -uo pipefail
which=${1:-all}
pids=()
for f in ~/fp/logs/server-*.pid; do
  [ -f "$f" ] || continue
  p=$(basename "$f" .pid); p=${p#server-}
  [ "$which" = all ] || [ "$which" = "$p" ] || continue
  pid=$(cat "$f"); kill -0 "$pid" 2>/dev/null && { pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null; pids+=("$pid"); }
  rm -f "$f"
done
if [ "$which" = all ]; then pkill -TERM -u "$USER" -f 'sglang.launch_server|vllm serve|VLLM::EngineCore|sglang::' 2>/dev/null; fi
for _ in $(seq 60); do
  alive=0; for pid in "${pids[@]:-}"; do [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && alive=1; done
  [ "$which" = all ] && pgrep -u "$USER" -f 'sglang.launch_server|vllm serve|VLLM::EngineCore' >/dev/null && alive=1
  [ $alive = 0 ] && break; sleep 2
done
echo "server(s) $which stopped on $(hostname)"
