#!/bin/bash
# C++ worker = validated-int8-640 candidate + warm-up/fast exit (patch_w2) + coefficient path (patch_coef).
set -e
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
SRC=${SRC:-$HOME/cands/candidates/validated-int8-640}
OUTDIR=${OUTDIR:-$HOME/cands/w3}
T=$HOME/supership/ss_tools
rm -rf $OUTDIR && cp -a $SRC $OUTDIR
cd $OUTDIR/runtime
python3 $T/patch_w2.py && rm -f ss_resize_nvrtc.cpp
cp $T/w2src/ss_coef.cu $T/w2src/ss_coef.h $T/w2src/ss_coef_host.cpp $T/w2src/ss_coef_extract.c .
python3 $T/patch_coef.py
cp $T/w2src/ss_huff.cu $T/w2src/ss_huff.h .
python3 $T/patch_huff.py
python3 $T/patch_overlap.py
python3 $T/patch_writer.py
python3 $T/patch_nosync.py
python3 $T/patch_async.py
python3 $T/patch_prep.py
python3 $T/patch_stage.py
python3 $T/patch_passes.py
python3 $T/patch_metawarm.py
python3 $T/patch_prio.py
python3 $T/patch_first.py
python3 $T/patch_second.py
python3 $T/patch_tail.py
python3 $T/patch_fastio.py
python3 $T/patch_hsinit.py
python3 $T/patch_preplow.py
python3 $T/patch_presync.py
[ "${SPINPOOL:-0}" = 1 ] && python3 $T/patch_spinpool.py && python3 $T/patch_spin_block.py
[ "${TRACE:-0}" = 1 ] && python3 $T/patch_trace.py
[ "${MARKS2:-0}" = 1 ] && python3 $T/patch_marks2.py
[ "${PREPTIME:-0}" = 1 ] && python3 $T/patch_preptime.py
[ -n "${SPLIT_G:-}" ] && python3 $T/patch_split.py && python3 $T/patch_wqueue.py
[ "${MARKS3:-0}" = 1 ] && python3 $T/patch_marks3.py
[ "${TRACE2:-0}" = 1 ] && python3 $T/patch_trace_split.py
python3 $T/patch_firstsmall.py
python3 $T/patch_prepnice.py
python3 $T/patch_prioenv.py
python3 $T/patch_pinexit.py
sed -i "s/kSlots = 24;/kSlots = ${KSLOTS:-24};/" supership_cuda_variable.cpp
cd ..
cp $CUDA_HOME/lib64/libcudart.so.12 runtime/lib/libcudart.so.12
cp $HOME/supership/runtime/lib/libjpeg.so.8.3.2 runtime/lib/libjpeg.so.8
rm -f runtime/lib/libstdc++.so.6
[ -n "${SPLIT_G:-}" ] && EXTRA_DEF="${EXTRA_DEF:-} -DSS_SPLIT_G=$SPLIT_G"
DEF="-DSS_MODEL_SIZE=${MODEL_SIZE:-640} -DSS_MODEL_BATCH=${MODEL_BATCH:-8} -DSS_HUFF_CHUNK=${HUFF_CHUNK:-40} ${EXTRA_DEF:-}"
B=${TMPDIR:-/tmp}/w3_build; mkdir -p $B
$CUDA_HOME/bin/nvcc -std=c++17 -O3 -arch=sm_89 $DEF -I runtime -c runtime/ss_resize_variable.cu -o $B/resize.o
$CUDA_HOME/bin/nvcc -std=c++17 -O3 -arch=sm_89 $DEF -I runtime -c runtime/ss_coef.cu -o $B/coef_cu.o
$CUDA_HOME/bin/nvcc -std=c++17 -O3 -arch=sm_89 $DEF -I runtime -c runtime/ss_huff.cu -o $B/huff.o
g++ -std=c++17 -O3 $DEF -I runtime -I $CUDA_HOME/include -c runtime/ss_coef_host.cpp -o $B/coef_host.o
gcc -O2 -I $HOME/supership/runtime/include -c runtime/ss_coef_extract.c -o $B/coef_extract.o
g++ -std=c++17 -O3 -c runtime/ss_json_chars.cpp -o $B/json.o
# the worker's mmap / mmap64 (patch_pinexit.py) must be visible to the CUDA runtime
echo '{ mmap; mmap64; };' > $B/export.list
g++ -std=c++17 -O3 -march=x86-64 -pthread $DEF -DSS_DECODE_TRIGGER=960 -DSS_MODEL_WORKERS=${MODEL_WORKERS:-10} \
  -I runtime -I runtime/tensorrt/include -I $CUDA_HOME/include runtime/supership_cuda_variable.cpp \
  $B/json.o $B/resize.o $B/coef_cu.o $B/coef_host.o $B/coef_extract.o $B/huff.o \
  -L runtime/lib -l:libnvinfer_lean.so.10 -l:libcudart.so.12 -l:libturbojpeg.so.0 -l:libjpeg.so.8 -ldl \
  -static-libstdc++ -static-libgcc -Wl,-rpath,'$ORIGIN/lib' -Wl,--dynamic-list=$B/export.list -o runtime/supership_worker
ln -sfn $HOME/supership/data data
echo built $OUTDIR
