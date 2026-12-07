#!/bin/bash
# OpenAI-compatible embedding server (Qwen3-Embedding-0.6B, CPU/MPS) on the M1 Pro, driven from the Air.
# OmniRAG and the RAGFlow baseline both use it at http://127.0.0.1:30010/v1 (on the M1 Pro).
#
#   OMNIRAG_EMBED_KEY=... bash ops/m1_embed.sh start [NAME]   venv ~/fp/embed-venv from ~/fp/wt/NAME (default main), tmux fp-embed;
#                                                             waits for /health (up to 600 s), idempotent: healthy -> "already running"
#   OMNIRAG_EMBED_KEY=... bash ops/m1_embed.sh restart [NAME] stop, then start
#   bash ops/m1_embed.sh status                               curl /health
#   bash ops/m1_embed.sh stop                                 kill the tmux session
# Containers on the M1 Pro (OrbStack) reach it at http://host.docker.internal:30010/v1.
# Push the tree first: bash ops/m1.sh push NAME. The key is passed through the environment and never printed.
set -euo pipefail
HOST=${M1PRO_HOST:-m1pro}
PORT=30010
S=fp-embed
r() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "zsh -lc $(printf '%q' "$*")"; }
die() { echo "m1_embed: $*" >&2; exit 1; }

cmd=${1:-status}; shift || true
health() { r "curl -sf -m 5 http://127.0.0.1:$PORT/health" >/dev/null 2>&1; }
case "$cmd" in
  restart) bash "${BASH_SOURCE[0]}" stop && exec bash "${BASH_SOURCE[0]}" start "$@" ;;
  start)
    NAME=${1:-main}; [[ "$NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || die "NAME must be a simple label"
    [ -n "${OMNIRAG_EMBED_KEY:-}" ] || die "set OMNIRAG_EMBED_KEY in the environment"
    if r "tmux has-session -t $S 2>/dev/null"; then
      health && { echo "already running"; exit 0; }
      die "tmux $S exists but /health does not answer (see ~/fp/embed.log; use restart)"
    fi
    r "test -d ~/fp/wt/$NAME" || die "~/fp/wt/$NAME missing (bash ops/m1.sh push $NAME)"
    r "export PATH=/opt/homebrew/bin:\$HOME/.local/bin:\$PATH; [ -d ~/fp/embed-venv ] || uv venv --python 3.12 ~/fp/embed-venv; uv pip install --quiet --python ~/fp/embed-venv/bin/python \"\$HOME/fp/wt/$NAME[embed]\"" \
      || die "venv install failed"
    # the key travels on ssh's stdin into a 0600 file, so it never appears in a command line or output
    printf '%s' "$OMNIRAG_EMBED_KEY" | ssh -o BatchMode=yes "$HOST" 'umask 077; mkdir -p ~/fp; cat > ~/fp/.embed_key; chmod 600 ~/fp/.embed_key'
    inner="cd ~/fp/wt/$NAME && export OMNIRAG_EMBED_KEY=\$(cat ~/fp/.embed_key) PYTORCH_ENABLE_MPS_FALLBACK=1 && exec ~/fp/embed-venv/bin/python -m uvicorn omnirag.serve.embed_server:build_app --factory --host 127.0.0.1 --port $PORT >> ~/fp/embed.log 2>&1"
    r "tmux new-session -d -s $S $(printf '%q' "zsh -lc $(printf '%q' "$inner")")" 
    echo "starting embed server in tmux $S on $HOST:$PORT (log ~/fp/embed.log); waiting for /health"
    for _ in $(seq 1 120); do
      health && { echo "ready"; exit 0; }
      r "tmux has-session -t $S 2>/dev/null" || break
      sleep 5
    done
    r "tail -20 ~/fp/embed.log" >&2 || true
    die "embed server did not become healthy"
    ;;
  status)
    r "tmux ls 2>/dev/null | grep '^$S' || echo 'no $S session'; curl -s -m 10 http://127.0.0.1:$PORT/health || echo 'health: no answer'"
    ;;
  stop)
    r "tmux kill-session -t $S 2>/dev/null; echo stopped"
    ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
