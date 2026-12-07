#!/bin/bash
# On the login node: sbatch one RTX PRO 4500 job holding a screen session; print its id. Refuses while we hold any
# GPU job (one GPU at a time). Usage: bash ~/fp/ops/sbatch_work.sh [TIME] [EXCLUDE_NODES]
set -euo pipefail
held=$(squeue -u "$USER" -h -o "%i %P %T %b" | awk '$2 ~ /^gpu/ || $4 ~ /gpu/')
if [ -n "$held" ]; then echo "REFUSED: we already hold a GPU job: $held" >&2; exit 3; fi
exclude=(); [ -z "${2:-}" ] || exclude=(--exclude="$2")
sbatch --parsable -p gpu-g7-reserved --gres=gpu:rtxpro4500:1 -c 8 --mem=28G -t "${1:-6:00:00}" -J omnirag -o /dev/null \
  "${exclude[@]}" --wrap 'screen -dmS work; while screen -ls work | grep -q "\.work"; do sleep 30; done'
