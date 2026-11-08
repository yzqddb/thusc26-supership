#!/bin/bash
# Build the patched C++ worker in ~/cands/w2 (warm-up before READY, optional fast exit) with CUDA 12.8.
set -e
CUDA_HOME=/usr/local/cuda-12.8
SRC=${SRC:-$HOME/cands/candidates/validated-int8-640}
rm -rf ~/cands/w2 && cp -a $SRC ~/cands/w2
cd ~/cands/w2/runtime && python3 ~/supership/ss_tools/patch_w2.py && rm -f ss_resize_nvrtc.cpp && cd ..
cp $CUDA_HOME/lib64/libcudart.so.12 runtime/lib/libcudart.so.12
rm -f runtime/lib/libstdc++.so.6
DEF="-DSS_MODEL_SIZE=${MODEL_SIZE:-640} -DSS_MODEL_BATCH=${MODEL_BATCH:-8}"
$CUDA_HOME/bin/nvcc -std=c++17 -O3 -arch=sm_89 $DEF -c runtime/ss_resize_variable.cu -o /tmp/w2_resize.o
g++ -std=c++17 -O3 -c runtime/ss_json_chars.cpp -o /tmp/w2_json.o
g++ -std=c++17 -O3 -march=x86-64 -pthread $DEF -DSS_DECODE_TRIGGER=960 -DSS_MODEL_WORKERS=${MODEL_WORKERS:-10} \
  -I runtime -I runtime/tensorrt/include -I $CUDA_HOME/include runtime/supership_cuda_variable.cpp /tmp/w2_json.o /tmp/w2_resize.o \
  -L runtime/lib -l:libnvinfer_lean.so.10 -l:libcudart.so.12 -l:libturbojpeg.so.0 -ldl -static-libstdc++ -static-libgcc \
  -o runtime/supership_worker
ln -sfn ~/supership/data data
echo built
# Optional: rebuild the lean engine at MODEL_SIZE with SS_NUM_QUERIES decoder queries.
if [ -n "${REBUILD_ENGINE:-}" ]; then
  cp ~/supership/supership/fast_pipeline.py supership/fast_pipeline.py
  sed -i "s/--batch 8 --size 640/--batch ${MODEL_BATCH:-8} --size ${MODEL_SIZE:-640}/" build_int8_stem_engine.sh
  rm -f runtime/model_lean.engine; PYTHON_BIN=$HOME/venv/bin/python bash build_int8_stem_engine.sh runtime/model_lean.engine > /tmp/w2_engine.log 2>&1 || tail -20 /tmp/w2_engine.log
fi
