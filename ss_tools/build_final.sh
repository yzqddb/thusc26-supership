#!/bin/bash
# Build the final C++/CUDA worker into ~/supership/cpp: 576 input, 150 queries, split inference
# (encoder part at batch 8, decoder once per SPLIT_G batches). Engines and the sampling plugin library come from
# ENGINE_DIR (built by ss_tools/build_split_engines.sh and ss_tools/build_deform_plugin.sh).
# SPLIT_G= (empty) builds the single-engine worker with ENGINE as model_lean.engine instead.
set -e
SPLIT_G=${SPLIT_G-8}
ENGINE_DIR=${ENGINE_DIR:-$HOME/cands/fp16_576/split}
# 8 host chunk buffers: the prepare threads can read and CPU-synchronise chunks well ahead of the GPU (SS_SYNC_* in run.sh)
# 9 prepare threads (not 10): with most chunks CPU-synchronised, a tenth busy thread takes time slices from the main
# thread, which keeps the GPU fed (4300 images: 9 threads 0.870 s, 10 threads 0.887 s, 8 threads slower, all at p = 0.85)
MODEL_WORKERS=${MODEL_WORKERS:-9} \
EXTRA_DEF="${EXTRA_DEF:-} -DSS_HUFF_HOST_BUFS=${HOST_BUFS:-8}" \
SPLIT_G=$SPLIT_G MODEL_SIZE=576 HUFF_CHUNK=${HUFF_CHUNK:-16} OUTDIR=$HOME/cands/w_final bash $HOME/supership/ss_tools/build_w3.sh
rm -rf $HOME/supership/cpp && mkdir -p $HOME/supership/cpp
cp -a $HOME/cands/w_final/runtime $HOME/supership/cpp/
cd $HOME/supership/cpp/runtime && rm -f *.cu *.cpp *.c *.hpp *.h
if [ -n "$SPLIT_G" ]; then
  cp $ENGINE_DIR/model_lean.engine $ENGINE_DIR/model_b.engine $ENGINE_DIR/model_b8.engine $HOME/supership/cpp/runtime/
  cp $ENGINE_DIR/libss_deform.so $HOME/supership/cpp/runtime/lib/libss_deform.so
  # engines built with another TensorRT (build_split_engines.sh TRT_SITE=...) come with that version's lean runtime
  for f in libnvinfer_lean.so.10 libnvinfer_vc_plugin.so.10; do [ -f $ENGINE_DIR/$f ] && cp $ENGINE_DIR/$f $HOME/supership/cpp/runtime/lib/$f; done
else
  cp ${ENGINE:-$HOME/cands/fp16_576/model576q150_int8_qat.engine} $HOME/supership/cpp/runtime/model_lean.engine
fi
echo "final worker in $HOME/supership/cpp"
