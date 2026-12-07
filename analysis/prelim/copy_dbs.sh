#!/bin/bash
# Copy the structured-ingest record stores (one SQL table per CSV) out of the live index, so analysis never opens it.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/db"
for d in "$REPO"/data/index/oolong_*@86a8439e "$REPO"/data/index/databench_*@86a8439e; do
  n=$(basename "$d" | cut -d@ -f1)
  cp "$d/records.sqlite" "$HERE/db/$n.records.sqlite"
done
