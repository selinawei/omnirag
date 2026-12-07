#!/bin/bash
# OmniRAG work on the M1 Pro (Docker via OrbStack: open-source baseline, parser sandbox, eval runs), driven from the Air.
# The Air reaches the M1 Pro over userspace Tailscale (Host m1pro). The M1 Pro reaches the cluster through a reverse
# forward this Air keeps open (127.0.0.1:2222 there -> the cluster's login node through the Air's VPN); on the M1 Pro,
# ~/a4m/bin/ssh with ~/a4m/ssh_config maps Host cs2680 to that port (set up in October for Assignment 4).
#
#   bash ops/m1.sh check                    user, disk, memory, docker, uv, tmux, cluster reachability
#   bash ops/m1.sh link [up|down]           keep the M1 Pro's cluster link (needed for the GPU tunnel there)
#   bash ops/m1.sh tunnel                   on the M1 Pro: 127.0.0.1:30000/30001 -> the GPU node recorded here
#   bash ops/m1.sh push NAME                the committed tree (git archive HEAD) to ~/fp/wt/NAME there
#   bash ops/m1.sh run NAME LABEL CMD...    CMD in ~/fp/wt/NAME, in tmux "fp-LABEL"; output in ~/fp/runs/LABEL_<UTC>/
#   bash ops/m1.sh status                   tmux sessions and the newest run's log tail
#   bash ops/m1.sh pull                     ~/fp/runs/ there -> runs/m1/ here
#   bash ops/m1.sh stop LABEL               end that run's tmux session
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
HOST=${M1PRO_HOST:-m1pro}
LINK_PORT=2222
CLUSTER=$(ssh -G cs2680 | awk '$1 == "hostname" {print $2}')
r() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "zsh -lc $(printf '%q' "$*")"; }
die() { echo "m1: $*" >&2; exit 1; }
keeper_pids() { pgrep -f "ssh -N .*-R 127.0.0.1:$LINK_PORT:" || true; }
link_loop() {
  while :; do
    ssh -T -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "lsof -tiTCP:$LINK_PORT -sTCP:LISTEN | xargs kill 2>/dev/null"
    ssh -N -T -o ControlMaster=no -o ControlPath=none -o BatchMode=yes -o ExitOnForwardFailure=yes \
      -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -R "127.0.0.1:$LINK_PORT:$CLUSTER:22" "$HOST"
    echo "$(date -u +%FT%TZ) link dropped (exit $?), reconnecting in 10 s"; sleep 10
  done
}

cmd=${1:-check}; shift || true
case "$cmd" in
  _link_loop) link_loop ;;
  check)
    r 'echo "user $(whoami) on $(scutil --get ComputerName) ($(sw_vers -productVersion)), memory $(( $(sysctl -n hw.memsize) / 1073741824 )) GB, free disk $(df -g ~ | awk "NR==2{print \$4}") GB"
       for b in docker tmux rsync git uv; do printf "%-7s %s\n" $b "$(command -v $b || echo MISSING)"; done
       docker info --format "docker {{.ServerVersion}} {{.Architecture}} cpus={{.NCPU}} mem={{.MemTotal}}" 2>/dev/null || echo "docker NOT RUNNING"
       ~/a4m/bin/ssh -o BatchMode=yes -o ConnectTimeout=15 cs2680 hostname >/dev/null 2>&1 && echo "cluster ok (through the link)" || echo "cluster not reachable (ops/m1.sh link up; Air on the VPN?)"'
    ;;
  link)
    case "${1:-up}" in
      up)
        [ -n "$(keeper_pids)" ] && { echo "link: already up"; exit 0; }
        mkdir -p "$REPO/runs"
        ( nohup bash "$HERE/m1.sh" _link_loop < /dev/null >> "$REPO/runs/m1_link.log" 2>&1 & )
        sleep 8
        r "~/a4m/bin/ssh -o BatchMode=yes cs2680 hostname" >/dev/null 2>&1 && echo "link: up" || die "link started but the cluster is not reachable yet (runs/m1_link.log)" ;;
      down)
        pkill -f "m1.sh _link_loop" || true; pids=$(keeper_pids); [ -z "$pids" ] || kill $pids; echo "link: down" ;;
      *) die "usage: link [up|down]" ;;
    esac ;;
  tunnel)
    STATE=$HOME/cs2680_a4_cache/gpu_job
    [ -s "$STATE" ] || die "no GPU job recorded here (ops/gpu.sh start)"
    r "mkdir -p ~/fp/ops/remote ~/cs2680_a4_cache"
    scp -q "$STATE" "$HOST:cs2680_a4_cache/gpu_job"
    scp -q "$HERE/gpu.sh" "$HOST:fp/ops/gpu.sh"
    r "export PATH=\$HOME/a4m/bin:\$PATH; bash ~/fp/ops/gpu.sh tunnel down >/dev/null; bash ~/fp/ops/gpu.sh tunnel && curl -s -m 10 -o /dev/null -w 'port 30000 http %{http_code}\n' http://127.0.0.1:30000/v1/models"
    ;;
  push)
    NAME=${1:?usage: push NAME}; [[ "$NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || die "NAME must be a simple label"
    [ -z "$(git -C "$REPO" status --porcelain -- omnirag eval configs pyproject.toml uv.lock)" ] || die "uncommitted changes in code: commit first"
    sha=$(git -C "$REPO" rev-parse HEAD)
    r "rm -rf ~/fp/wt/$NAME && mkdir -p ~/fp/wt/$NAME ~/fp/runs"
    git -C "$REPO" archive HEAD | ssh "$HOST" "tar -x -C fp/wt/$NAME"
    r "echo $sha > ~/fp/wt/$NAME/COMMIT"
    echo "pushed $NAME at ${sha:0:7}"
    ;;
  run)
    NAME=${1:?usage: run NAME LABEL CMD...}; LABEL=${2:?}; shift 2; [ $# -gt 0 ] || die "no command"
    S=fp-$LABEL
    r "tmux has-session -t $S 2>/dev/null" && die "tmux $S already running there"
    inner="OUT=\$HOME/fp/runs/${LABEL}_\$(date -u +%Y%m%dT%H%M%SZ); mkdir -p \$OUT; cp ~/fp/wt/$NAME/COMMIT \$OUT/ 2>/dev/null; cd ~/fp/wt/$NAME && export PATH=\$HOME/a4m/bin:/opt/homebrew/bin:\$PATH OMNIRAG_RUN_DIR=\$OUT && ( $* ) > \$OUT/run.log 2>&1; echo \"exit \$?\" >> \$OUT/run.log"
    r "tmux new-session -d -s $S $(printf '%q' "zsh -lc $(printf '%q' "$inner")")" && echo "started '$*' as $LABEL in tmux $S on $HOST"
    ;;
  status)
    r 'tmux ls 2>/dev/null | grep "^fp-" || echo "no fp-* session"; d=$(ls -td ~/fp/runs/*/ 2>/dev/null | head -1); [ -n "$d" ] && { echo "== $d"; tail -5 "$d/run.log"; }; true'
    ;;
  pull)
    mkdir -p "$REPO/runs/m1"; rsync -a "$HOST:fp/runs/" "$REPO/runs/m1/" && echo "pulled to runs/m1/"
    ;;
  stop)
    LABEL=${1:?usage: stop LABEL}; r "tmux kill-session -t fp-$LABEL 2>/dev/null; echo stopped"
    ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
