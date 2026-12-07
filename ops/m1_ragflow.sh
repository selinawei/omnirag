#!/bin/bash
# RAGFlow v1.0.0 (Baseline 1, ledger D2.6) on the M1 Pro through its official docker compose, driven from the Air.
# The stack runs as compose project "fp-ragflow" in ~/fp/ragflow/src/docker (the v1.0.0 docker/ directory, sparse
# clone) with ops/ragflow/docker-compose.override.yml on top: ports on 127.0.0.1 only, ES memory 4 GiB.
#
#   bash ops/m1_ragflow.sh up        disk check, fetch, pull, start, wait for the API, then ops/ragflow/bootstrap.py:
#                                    account, API key (~/fp/ragflow/api_key, 0600), models (chat = our Qwen at
#                                    host.docker.internal:30000, embedding = our server at host.docker.internal:30010)
#   bash ops/m1_ragflow.sh models    rerun only the bootstrap (e.g. after the GPU job moved or a key changed)
#   bash ops/m1_ragflow.sh status    containers, API health, the mounted agent template's temperature, disk
#   bash ops/m1_ragflow.sh down      stop the stack, keep its volumes (datasets survive)
#   bash ops/m1_ragflow.sh purge     stop the stack, delete its volumes and the account/API key/model key files it
#                                    wrote (so `up` starts clean); images are kept
#   bash ops/m1_ragflow.sh purge-images   remove the infiniflow/ragflow image tag `up` pulled (stack must be down)
#
# API on the M1 Pro: http://127.0.0.1:9380 (web UI 127.0.0.1:8090). The eval adapter reads the key from
# $RAGFLOW_API_KEY: export RAGFLOW_API_KEY=$(cat ~/fp/ragflow/api_key) in the run command (ops/ragflow/README.md).
# Keys travel on ssh's stdin into 0600 files and are never printed: the local model key is the cluster's
# ~/a4/serve.key (-> ~/fp/.local_key there), the embedding key is ~/fp/.embed_key (written by ops/m1_embed.sh).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HOST=${M1PRO_HOST:-m1pro}
TAG=v1.0.0
PROJECT=fp-ragflow
DIR='~/fp/ragflow/src/docker'
MEM_LIMIT=${RAGFLOW_ES_MEM:-4294967296}
NEED_GB=${RAGFLOW_NEED_GB:-8}     # images (about 1.2 GB compressed, measured) unpacked plus volumes, with headroom
MIN_FREE_GB=15                    # never leave less than this free on the M1 Pro
r() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "zsh -lc $(printf '%q' "$*")"; }
die() { echo "m1_ragflow: $*" >&2; exit 1; }
compose="cd $DIR && MEM_LIMIT=$MEM_LIMIT docker compose -p $PROJECT -f docker-compose.yml -f docker-compose.override.yml"
free_gb() { r 'df -g ~ | awk "NR==2{print \$4}"'; }
healthy() { r "curl -sf -m 5 http://127.0.0.1:9380/api/v1/system/healthz" >/dev/null 2>&1; }
# temperature lines of the agent template: at least one, and every one 0.0 (zero matches is a failure)
temps_ok() { local t; t=$(cat); [ -n "$t" ] && ! grep -qv '^    temperature: 0\.0$' <<<"$t"; }
mounted_temps_ok() {
  r "$compose exec -T ragflow-cpu grep '^    temperature:' /ragflow/conf/agentic_rag.yaml" 2>/dev/null | temps_ok
}

bootstrap() {
  r "test -s ~/fp/.embed_key" || die "~/fp/.embed_key missing on $HOST (start the embedding server: ops/m1_embed.sh start)"
  if ! r "test -s ~/fp/.local_key"; then
    ssh -o BatchMode=yes cs2680 'cat ~/a4/serve.key' | ssh -o BatchMode=yes "$HOST" 'umask 077; mkdir -p ~/fp; cat > ~/fp/.local_key; chmod 600 ~/fp/.local_key'
    r "test -s ~/fp/.local_key" || die "could not copy the local model key from the cluster"
  fi
  scp -q "$HERE/ragflow/bootstrap.py" "$HOST:fp/ragflow/bootstrap.py"
  r "python3 ~/fp/ragflow/bootstrap.py"
}

cmd=${1:-status}; shift || true
case "$cmd" in
  up)
    r "docker info >/dev/null 2>&1" || die "docker is not running on $HOST (OrbStack)"
    pulled=$(r "docker image inspect infiniflow/ragflow:$TAG >/dev/null 2>&1 && echo yes || echo no")
    free=$(free_gb)
    if [ "$pulled" = no ] && (( free - NEED_GB < MIN_FREE_GB )); then
      die "BLOCKED: $free GB free on $HOST, the stack needs about $NEED_GB GB, which would leave less than $MIN_FREE_GB GB"
    fi
    echo "disk before: $free GB free"
    r "mkdir -p ~/fp/ragflow && chmod 700 ~/fp/ragflow
       if [ ! -d ~/fp/ragflow/src/.git ]; then
         git clone -q --depth 1 --branch $TAG --filter=blob:none --sparse https://github.com/infiniflow/ragflow.git ~/fp/ragflow/src 2>/dev/null
         git -C ~/fp/ragflow/src sparse-checkout set docker
       fi
       git -C ~/fp/ragflow/src describe --tags"
    scp -q "$HERE/ragflow/docker-compose.override.yml" "$HOST:fp/ragflow/src/docker/docker-compose.override.yml"
    r "$compose pull -q" || die "compose pull failed"
    # the image's agentic template with its pinned temperature 0.5 set to 0.0 (decoding parity), mounted read-only
    r "docker run --rm --entrypoint cat infiniflow/ragflow:$TAG /ragflow/conf/agentic_rag.yaml > ~/fp/ragflow/agentic_rag.orig.yaml
       sed -E 's/^(    temperature: )0\\.5\$/\\10.0/' ~/fp/ragflow/agentic_rag.orig.yaml > ~/fp/ragflow/agentic_rag.yaml" \
      || die "could not extract the agentic template"
    r "grep '^    temperature:' ~/fp/ragflow/agentic_rag.yaml" | temps_ok \
      || die "could not pin the agentic template temperature to 0 (no temperature line, or one not 0.0)"
    r "$compose up -d" || die "compose up failed"
    echo "waiting for the API (first start runs migrations)"
    for _ in $(seq 1 90); do healthy && break; sleep 10; done
    healthy || { r "$compose logs --tail 40 ragflow-cpu" >&2 || true; die "API not healthy after 15 min"; }
    echo "API healthy on $HOST 127.0.0.1:9380"
    mounted_temps_ok || die "the container does not see the agent template with temperature 0.0"
    echo "agent template temperature in the container: 0.0"
    bootstrap
    echo "disk after: $(free_gb) GB free"
    ;;
  models) bootstrap ;;
  status)
    r "$compose ps --format '{{.Service}} {{.State}} {{.Status}}' 2>/dev/null || echo 'stack not set up'"
    healthy && echo "API: healthy" || echo "API: no answer"
    if mounted_temps_ok; then echo "agent template temperature: 0.0"; else echo "agent template temperature: NOT 0.0"; exit 1; fi
    echo "free disk: $(free_gb) GB"
    ;;
  down) r "$compose down" ;;
  purge)
    r "$compose down -v"
    # the account and the API key belong to the deleted MySQL volume; the model key copy was written by `up`
    r "rm -f ~/fp/ragflow/account.json ~/fp/ragflow/api_key ~/fp/.local_key"
    echo "purged: volumes, ~/fp/ragflow/{account.json,api_key}, ~/fp/.local_key (images kept: purge-images)"
    ;;
  purge-images)
    r "docker image rm infiniflow/ragflow:$TAG" || die "could not remove infiniflow/ragflow:$TAG (stack still up?)"
    ;;
  *) sed -n '2,21p' "$0"; exit 2 ;;
esac
