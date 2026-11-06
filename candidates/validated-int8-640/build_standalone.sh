#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
OUT="${1:-$ROOT/runtime/supership_worker.rebuilt}"
MODEL_BATCH="${MODEL_BATCH:-8}"
MODEL_SIZE="${MODEL_SIZE:-640}"
MODEL_JPEG_TRIGGER="${MODEL_JPEG_TRIGGER:-960}"
MODEL_WORKERS="${MODEL_WORKERS:-10}"
case "$MODEL_BATCH" in 4|5|8|10|12|16|32) ;; *) echo 'Unsupported batch size' >&2; exit 2;; esac
case "$MODEL_SIZE" in 576|608|640) ;; *) echo 'Unsupported model size' >&2; exit 2;; esac
case "$MODEL_JPEG_TRIGGER" in 960|1008) ;; *) echo 'Unsupported JPEG trigger' >&2; exit 2;; esac
case "$MODEL_WORKERS" in 6|7|8|9|10|11|12) ;; *) echo 'Unsupported decode worker count' >&2; exit 2;; esac
temp="$(mktemp -d)"
trap 'rm -rf "$temp"' EXIT
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_89 -DSS_MODEL_SIZE="$MODEL_SIZE" -DSS_MODEL_BATCH="$MODEL_BATCH" \
  -c "$ROOT/runtime/ss_resize_variable.cu" -o "$temp/resize.o"
g++ -std=c++17 -O3 -c "$ROOT/runtime/ss_json_chars.cpp" -o "$temp/json.o"
g++ -std=c++17 -O3 -march=x86-64 -pthread -DSS_MODEL_SIZE="$MODEL_SIZE" -DSS_MODEL_BATCH="$MODEL_BATCH" -DSS_DECODE_TRIGGER="$MODEL_JPEG_TRIGGER" -DSS_MODEL_WORKERS="$MODEL_WORKERS" \
  -I"$ROOT/runtime" -I"$ROOT/runtime/tensorrt/include" -I"$CUDA_HOME/include" \
  "$ROOT/runtime/supership_cuda_variable.cpp" "$temp/json.o" "$temp/resize.o" \
  -L"$ROOT/runtime/lib" -l:libnvinfer_lean.so.10 -l:libcudart.so.12 -l:libturbojpeg.so.0 -ldl \
  -o "$OUT"
printf 'Built %s for batch %s, size %s, JPEG trigger %s, workers %s\n' "$OUT" "$MODEL_BATCH" "$MODEL_SIZE" "$MODEL_JPEG_TRIGGER" "$MODEL_WORKERS"
