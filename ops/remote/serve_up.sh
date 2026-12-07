#!/bin/bash
# In the GPU job, in a window of the job's screen (ops/gpu.sh serve CONFIG): start one OpenAI-compatible server from
# ~/fp/serve/CONFIG.env. Keys of the env file: ENGINE (vllm|sglang), VENV, MODEL, SERVED_NAME, PORT, ARGS, and
# optional HF_HOME / EXTRA_ENV. The key is passed on the command line from ~/a4/serve.key and never written to the log.
# Optional second argument N (ops/gpu.sh passes MAX_NUM_SEQS): vLLM --max-num-seqs N for this start, replacing the env
# file's value (or added); without it the env file is used unchanged.
with_max_num_seqs() {  # ARGS with --max-num-seqs set to $2
  local args=" $1 " n=$2
  if [[ "$args" =~ (.*[[:space:]])--max-num-seqs[[:space:]=]+[0-9]+([[:space:]].*) ]]; then
    args="${BASH_REMATCH[1]}--max-num-seqs $n${BASH_REMATCH[2]}"
  else
    args="$args--max-num-seqs $n "
  fi
  args=${args# }; echo "${args% }"
}
main() {
set -uo pipefail
c=${1:?usage: serve_up.sh CONFIG [MAX_NUM_SEQS]}
seqs=${2:-}
set -a; . "$HOME/fp/serve/$c.env"; set +a
if [ -n "$seqs" ]; then
  [[ "$seqs" =~ ^[1-9][0-9]*$ ]] || { echo "max-num-seqs must be a positive integer" >&2; return 2; }
  [ "${ENGINE:-}" = vllm ] || { echo "max-num-seqs override is for ENGINE=vllm" >&2; return 2; }
  ARGS=$(with_max_num_seqs "$ARGS" "$seqs")
fi
PORT=${PORT:-30000}; SERVED_NAME=${SERVED_NAME:-$c}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
bash ~/fp/ops/serve_stop.sh "$PORT" >/dev/null 2>&1
key=$(cat ~/a4/serve.key)
log=~/fp/logs/server-$PORT.log; [ ! -f "$log" ] || mv "$log" "$log.prev"
( umask 077; echo "$(date '+%F %T') $c ENGINE=$ENGINE MODEL=$MODEL PORT=$PORT ARGS=$ARGS" > "$log" )
. "$VENV/bin/activate"
case "$ENGINE" in
  vllm)   cmd=(vllm serve "$MODEL" --served-model-name "$SERVED_NAME" --host 0.0.0.0 --port "$PORT" --api-key "$key") ;;
  sglang) cmd=(python -m sglang.launch_server --model-path "$MODEL" --served-model-name "$SERVED_NAME" --host 0.0.0.0 --port "$PORT" --api-key "$key") ;;
  *) echo "unknown ENGINE $ENGINE" >> "$log"; return 1 ;;
esac
# shellcheck disable=SC2086
"${cmd[@]}" $ARGS >> "$log" 2>&1 &
echo $! > ~/fp/logs/server-$PORT.pid
wait
}
[ "${SERVE_UP_SOURCED:-}" = 1 ] || { main "$@"; exit; }
