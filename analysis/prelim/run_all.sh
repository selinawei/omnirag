#!/bin/bash
# Reproduce the ingest-motivation analysis (CPU only, read-only on the repo). ~10 s.
set -euo pipefail
cd "$(dirname "$0")"
./copy_dbs.sh
mkdir -p vision
for c in core_easy core_hard public_chartqa; do
  cp ../../data/index/$c@86a8439e/vision_cache.json vision/$c.json
done
python3 oolong_coverage.py > /dev/null
python3 databench_coverage.py > /dev/null
python3 oracle_reach.py > /dev/null
python3 core_mechanisms.py > /dev/null
python3 chart_fidelity.py > /dev/null
python3 figures.py
ls out
