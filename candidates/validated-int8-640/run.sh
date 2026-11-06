#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [ "$#" -ne 1 ] || [ "$1" != "--worker" ]; then
  echo 'Usage: bash run.sh --worker' >&2
  exit 2
fi
# COCO evaluates at most 100 detections per image and category. The worker
# retains all detections if scores are not descending.
export SS_PER_CLASS_LIMIT=100
export SS_SCORE_THRESHOLD=0
export SS_DECODE_ADAPTIVE=0
export LD_LIBRARY_PATH="$ROOT/runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$ROOT/runtime/supership_worker" --worker
