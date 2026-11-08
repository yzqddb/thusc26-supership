#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
DEF="-DSS_MODEL_SIZE=640 -DSS_MODEL_BATCH=8"
SRC="${SRC:-$HOME/cands/w3}"
BUILD="$ROOT/output/tmp/gpuhuff/worker_build"
CAND="$ROOT/output/tmp/gpuhuff/candidate"
mkdir -p "$BUILD"
if [[ ! -d "$CAND" ]]; then cp -a "$SRC" "$CAND"; fi
# Always patch the original source, preserving all existing candidates and models.
cp "$SRC/runtime/supership_cuda_variable.cpp" "$CAND/runtime/"
cp "$ROOT/ss_tools/gpuhuff/"{gpu_huff.h,gpu_huff.cu,jpeg_prepare.cpp} "$CAND/runtime/"
cd "$CAND/runtime"
python3 "$ROOT/ss_tools/gpuhuff/patch_worker.py"
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_89 -lineinfo -I . -c gpu_huff.cu -o "$BUILD/huff.o"
g++ -std=c++17 -O3 -I . -I "$CUDA_HOME/include" -c jpeg_prepare.cpp -o "$BUILD/prepare.o"
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_89 $DEF -I . -c ss_resize_variable.cu -o "$BUILD/resize.o"
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_89 $DEF -I . -c ss_coef.cu -o "$BUILD/coef_cu.o"
g++ -std=c++17 -O3 $DEF -I . -I "$CUDA_HOME/include" -c ss_coef_host.cpp -o "$BUILD/coef_host.o"
gcc -O3 -I "$ROOT/runtime/include" -c ss_coef_extract.c -o "$BUILD/coef_extract.o"
g++ -std=c++17 -O3 -c ss_json_chars.cpp -o "$BUILD/json.o"
g++ -std=c++17 -O3 -march=x86-64 -pthread $DEF -DSS_DECODE_TRIGGER=960 -DSS_MODEL_WORKERS=10 \
  -I . -I tensorrt/include -I "$CUDA_HOME/include" supership_cuda_variable.cpp \
  "$BUILD/"{huff,prepare,resize,coef_cu,coef_host,coef_extract,json}.o \
  -L lib -l:libnvinfer_lean.so.10 -l:libcudart.so.12 -l:libturbojpeg.so.0 -l:libjpeg.so.8 -ldl \
  -static-libstdc++ -static-libgcc -Wl,-rpath,\$ORIGIN/lib -o supership_worker
echo "Built $CAND"
