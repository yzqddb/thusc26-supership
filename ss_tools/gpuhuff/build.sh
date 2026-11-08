#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
BUILD="$ROOT/output/tmp/gpuhuff"
mkdir -p "$BUILD"
gcc -O3 -I "$ROOT/runtime/include" -c "$ROOT/ss_tools/w2src/ss_coef_extract.c" -o "$BUILD/coef_extract.o"
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_89 -lineinfo -Xcompiler=-pthread -DSS_HUFF_THREADS="${HUFF_THREADS:-1024}" \
  "$ROOT/ss_tools/gpuhuff/gpu_huff.cu" "$ROOT/ss_tools/gpuhuff/jpeg_prepare.cpp" \
  "$ROOT/ss_tools/gpuhuff/check_huff.cpp" "$BUILD/coef_extract.o" \
  -L "$ROOT/runtime/lib" -l:libjpeg.so.8.3.2 -Xlinker=-rpath -Xlinker="$ROOT/runtime/lib" \
  -o "$BUILD/check_huff"
echo "$BUILD/check_huff"
