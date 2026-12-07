#!/bin/bash
# GPU job control for OmniRAG from the MacBook Air (CONSTRAINTS.md §2.1). One RTX PRO 4500 job at a time; the job
# holds a screen session, a watchdog ends it after WATCHDOG_MIN (default 30) minutes without a heartbeat.
#
#   bash ops/gpu.sh status                 our jobs, the recorded job, the tunnel
#   bash ops/gpu.sh resync                 after a requeue (NODE_FAIL): record the job's new node, restart the watchdog
#   bash ops/gpu.sh start [TIME]           sbatch one gpu-g7-reserved job (default 6:00:00), wait for R, start watchdog
#   bash ops/gpu.sh cpusetup CONFIG        sbatch a CPU job (general): uv, the engine venv and the model download (no GPU hours)
#   bash ops/gpu.sh setup CONFIG           create/upgrade the engine venv named in ops/serve/CONFIG.env (in the GPU job)
#   bash ops/gpu.sh serve CONFIG           start the server of ops/serve/CONFIG.env in the job; wait until /v1/models answers
#                                          (MAX_NUM_SEQS=N overrides vLLM --max-num-seqs for this start; unset: the env file's)
#   bash ops/gpu.sh stopserver [PORT]      stop our server on PORT (default: all of ours)
#   bash ops/gpu.sh sh 'CMD'               run a shell command inside the job (srun --overlap)
#   bash ops/gpu.sh tunnel [down]          127.0.0.1:PORT on this Mac -> NODE:PORT for PORTS (default "30000 30001")
#   bash ops/gpu.sh stop                   stop servers, scancel, tunnel down: how every job ends
#
# Remote halves live in ops/remote/ and ops/serve/, copied to ~/fp/ops and ~/fp/serve on the cluster. The server key
# stays in ~/a4/serve.key on the cluster and is never printed. Every call (except stop) touches ~/fp/heartbeat.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STATE=$HOME/cs2680_a4_cache/gpu_job          # shared with the assignment scripts: one GPU job across all of them
PORTS=${PORTS:-"30000 30001"}
mkdir -p "$(dirname "$STATE")"

r() { ssh -o BatchMode=yes cs2680 "$@"; }
beat() { r 'mkdir -p ~/fp && touch ~/fp/heartbeat' 2>/dev/null || true; }
push() {
  r 'mkdir -p ~/fp/ops ~/fp/serve ~/fp/logs && chmod 700 ~/fp/logs'
  scp -q "$HERE"/remote/*.sh cs2680:fp/ops/
  if compgen -G "$HERE/serve/*.env" >/dev/null; then scp -q "$HERE"/serve/*.env cs2680:fp/serve/; fi
}
job() { [ -s "$STATE" ] || { echo "no job recorded in $STATE: run start first" >&2; exit 1; }; . "$STATE"; }
in_job() { job; r "srun --jobid=$JOBID --overlap bash ~/fp/ops/$*"; }
tunnel_pids() { pgrep -f "ssh .*-L 127.0.0.1:30000:" || true; }

cmd=${1:-status}; shift || true
[ "$cmd" = stop ] || beat
case "$cmd" in
  status)
    r 'squeue -u $USER -o "%.10i %.16P %.8j %.10T %.10M %.10L %.12N %b"'
    if [ -s "$STATE" ]; then echo "recorded: $(tr '\n' ' ' < "$STATE")"; else echo "recorded: none"; fi
    if [ -n "$(tunnel_pids)" ]; then echo "tunnel: up"; else echo "tunnel: down"; fi
    ;;
  start)
    push
    id=$(r "bash ~/fp/ops/sbatch_work.sh ${1:-6:00:00} '${EXCLUDE:-}'")
    echo "submitted job $id; waiting for state R"
    for _ in $(seq 120); do
      st=; node=
      read -r st node < <(r "squeue -j $id -h -o '%T %N'" || true) || true
      if [ "${st:-}" = RUNNING ]; then
        printf 'JOBID=%s\nNODE=%s\nSTARTED=%s\nOWNER=final_project\n' "$id" "$node" "$(date +%s)" > "$STATE"
        echo "job $id running on $node"
        r "srun --jobid=$id --overlap bash -c 'screen -wipe >/dev/null 2>&1; screen -S work -X screen bash ~/fp/ops/watchdog.sh'" \
          && echo "watchdog on: the job ends itself after ${WATCHDOG_MIN:-30} min without a heartbeat"
        exit 0
      fi
      [ -n "${st:-}" ] || { echo "job $id left the queue before it ran" >&2; exit 1; }
      sleep 10
    done
    printf 'JOBID=%s\nNODE=\nSTARTED=\nOWNER=final_project\n' "$id" > "$STATE"
    echo "job $id still not running after 20 min (state ${st:-?}); still queued: status or stop" >&2
    exit 1
    ;;
  cpusetup)
    c=${1:?usage: gpu.sh cpusetup CONFIG}; [ -f "$HERE/serve/$c.env" ] || { echo "no ops/serve/$c.env" >&2; exit 2; }
    push
    id=$(r "sbatch --parsable -p general -c 8 --mem=16G -t 3:00:00 -J fp-setup -o ~/fp/logs/cpu_setup_%j.log ~/fp/ops/cpu_setup.sh $c")
    echo "cpu setup job $id submitted; log: ssh cs2680 tail -f fp/logs/cpu_setup_$id.log"
    ;;
  resync)
    job
    read -r st node < <(r "squeue -j $JOBID -h -o '%T %N'" || true) || true
    [ "${st:-}" = RUNNING ] || { echo "job $JOBID is ${st:-gone}; nothing to resync" >&2; exit 1; }
    if [ "$node" = "${NODE:-}" ]; then echo "job $JOBID still on $node"; exit 0; fi
    printf 'JOBID=%s\nNODE=%s\nSTARTED=%s\nOWNER=final_project\n' "$JOBID" "$node" "$(date +%s)" > "$STATE"
    push
    r "srun --jobid=$JOBID --overlap bash -c 'screen -ls work >/dev/null 2>&1 || screen -dmS work; screen -S work -X screen bash ~/fp/ops/watchdog.sh'"
    pids=$(tunnel_pids); [ -z "$pids" ] || kill $pids
    echo "job $JOBID moved ${NODE:-?} -> $node: record updated, watchdog restarted, old tunnel closed (servers must be restarted)"
    ;;
  setup)
    c=${1:?usage: gpu.sh setup CONFIG}; [ -f "$HERE/serve/$c.env" ] || { echo "no ops/serve/$c.env" >&2; exit 2; }
    push
    in_job setup_venv.sh "$c" 2>&1 | tail -15
    ;;
  serve)
    c=${1:?usage: gpu.sh serve CONFIG}; [ -f "$HERE/serve/$c.env" ] || { echo "no ops/serve/$c.env" >&2; exit 2; }
    port=$(awk -F= '$1=="PORT"{print $2}' "$HERE/serve/$c.env"); port=${port:-30000}
    seqs=${MAX_NUM_SEQS:-}                   # throughput runs: vLLM --max-num-seqs for this start only
    [[ -z "$seqs" || "$seqs" =~ ^[1-9][0-9]*$ ]] || { echo "MAX_NUM_SEQS must be a positive integer" >&2; exit 2; }
    [ -z "$seqs" ] || echo "max-num-seqs override: $seqs (pair it with --override endpoints.local_answer.max_concurrency=$seqs)"
    push; job
    r "srun --jobid=$JOBID --overlap bash -c 'screen -S work -X screen bash ~/fp/ops/serve_up.sh $c $seqs'"
    for i in $(seq 180); do                  # 180 x 15 s = 45 min (first start may download weights)
      if in_job serve_probe.sh "$port" >/dev/null 2>&1; then
        echo "server $c ready on port $port after about $((i * 15)) s"; in_job serve_probe.sh "$port"; exit 0
      fi
      if (( i % 4 == 0 )) && ! in_job serve_alive.sh "$port" >/dev/null 2>&1; then
        echo "server $c exited before it was ready: see ~/fp/logs/server-$port.log on the cluster (holds no key)" >&2
        r "tail -n 30 ~/fp/logs/server-$port.log" >&2 || true
        exit 1
      fi
      beat; sleep 15
    done
    echo "server not ready after 45 min" >&2; exit 1
    ;;
  stopserver)
    push; in_job serve_stop.sh "${1:-all}"
    ;;
  sh)
    job; r "srun --jobid=$JOBID --overlap bash -lc $(printf '%q' "$*")"
    ;;
  tunnel)
    if [ "${1:-}" = down ]; then pids=$(tunnel_pids); [ -z "$pids" ] || kill $pids; echo "tunnel down"; exit 0; fi
    job
    running=$(r "squeue -h -j $JOBID -u \$USER -t R -o %N" 2>/dev/null | tr -d '[:space:]')
    [ "$running" = "$NODE" ] || { echo "job $JOBID is not running on $NODE (squeue: '${running:-none}')" >&2; exit 1; }
    [ -z "$(tunnel_pids)" ] || { echo "a tunnel is already up: tunnel down first" >&2; exit 1; }
    fwd=(); for p in $PORTS; do fwd+=(-L "127.0.0.1:$p:$NODE:$p"); done
    ssh -o ControlMaster=no -o ControlPath=none -f -N -o ExitOnForwardFailure=yes "${fwd[@]}" cs2680
    echo "tunnel up: ports $PORTS -> $NODE"
    ;;
  stop)
    job; push
    [ -z "${NODE:-}" ] || in_job serve_stop.sh all || true
    r "scancel $JOBID"
    for _ in $(seq 30); do [ -z "$(r "squeue -j $JOBID -h -o %T" 2>/dev/null || true)" ] && break; sleep 5; done
    pids=$(tunnel_pids); [ -z "$pids" ] || kill $pids
    rm -f "$STATE"; echo "job $JOBID ended"
    ;;
  *) sed -n '2,18p' "$0"; exit 2 ;;
esac
