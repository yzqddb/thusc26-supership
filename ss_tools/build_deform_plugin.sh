#!/bin/bash
# Sampling plugin library with version 1 (FP16 views) and version 3 (INT8 block layout / FP16 maps): build_deform_plugin.sh OUT.so
set -euo pipefail
CAND=${CAND:-$HOME/cands/fp16_576}; T=$HOME/supership/ss_tools; OUT=$(readlink -f "$1")
tmp=$(mktemp -d); trap "rm -rf $tmp" EXIT
cat $CAND/runtime/ss_deform_plugin.cu $T/w2src/ss_deform_plugin3.cu > $tmp/ss_deform_plugin_all.cu
${CUDA_HOME:-/usr/local/cuda-12.8}/bin/nvcc -std=c++17 -O3 -arch=sm_89 --cudart=none -Xcompiler -fPIC -shared -I$CAND/runtime/tensorrt/include \
  $tmp/ss_deform_plugin_all.cu -L$CAND/runtime/lib -l:libcudart.so.12 -o $OUT
echo "Built $OUT"
