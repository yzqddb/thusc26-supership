#!/usr/bin/env bash
# Entry point for the fast pipeline (same protocol as run.sh).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"

ARGS=(--worker
      --config configs/dfine/dfine_hgnetv2_s_supership.yml
      --weights weights/baseline.pth
      --device "${DEVICE:-cuda:0}"
      --batch-size "${BATCH_SIZE:-16}"
      --workers "${WORKERS:-6}"
      --prefetch "${PREFETCH:-4}")

if [[ "${FP16:-1}" != "1" ]]; then
  ARGS+=(--no-fp16)
fi
if [[ "${DEPLOY:-1}" != "1" ]]; then
  ARGS+=(--no-deploy)
fi
if [[ "${CHANNELS_LAST:-0}" == "1" ]]; then
  ARGS+=(--channels-last)
fi
if [[ "${CUDA_GRAPH:-0}" == "1" ]]; then
  ARGS+=(--cuda-graph)
fi

exec "$PYTHON_BIN" supership/generate_submission_fast.py "${ARGS[@]}"
