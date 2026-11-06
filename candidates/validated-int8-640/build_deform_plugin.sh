#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
OUT="${1:-$ROOT/runtime/lib/libss_deform.rebuilt.so}"
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_89 --cudart=none \
  -Xcompiler -fPIC -shared -I"$ROOT/runtime/tensorrt/include" \
  "$ROOT/runtime/ss_deform_plugin.cu" -L"$ROOT/runtime/lib" -l:libcudart.so.12 -o "$OUT"
printf 'Built %s\n' "$OUT"
