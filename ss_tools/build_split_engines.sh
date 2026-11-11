#!/bin/bash
# Split engines from a QAT checkpoint: build_split_engines.sh CKPT OUTDIR [G]
#   OUTDIR/model_lean.engine  A: images -> encoder maps + selected queries / anchors (batch 8, INT8 backbone + encoder)
#   OUTDIR/model_b.engine     B: decoder layers, heads, postprocessing at batch 8*G (FP16), on the first B_QUERIES (120)
#                             of the SS_NUM_QUERIES (150) queries A selects
#   OUTDIR/model_b8.engine    B at batch 8 (a last group of one batch)
# The two larger encoder maps cross the engine boundary as INT8 in TensorRT's 32-channel block layout (read
# directly by sampling plugin version 3); the smallest map stays FP16, as in the QAT placement.
# Calibration: TensorRT min/max on training images (same as build_qatf_engine.sh). Every build also writes
# ENGINE.tcache; TIMING_CACHE_A=file rebuilds A with the layer timings of an earlier build (the builder's
# choices vary by several percent from build to build).
set -euo pipefail
CKPT=$(readlink -f "$1"); OUT=$(readlink -f "$2"); G=${3:-8}
PY=${PYTHON_BIN:-$HOME/venv/bin/python}; T=$HOME/supership/ss_tools; CAND=${CAND:-$HOME/cands/fp16_576}
PL=${PLUGIN:-$CAND/runtime/lib/libss_deform.so}
SITE=$($PY -c "import sysconfig;print(sysconfig.get_paths()['purelib'])"); libs=$SITE/tensorrt_libs
for p in cudnn cublas cuda_runtime cuda_nvrtc nvjitlink cufft curand cusparse cusolver; do [ -d $SITE/nvidia/$p/lib ] && libs=$libs:$SITE/nvidia/$p/lib; done
# TRT_SITE=site-packages of another TensorRT (tensorrt_bindings, tensorrt_libs, tensorrt_lean_libs; e.g. the 10.13.3
# wheels the adopted engines are built with): the engines are built with it, the ONNX export still uses $PY's torch.
TRT_PYPATH=""
if [ -n "${TRT_SITE:-}" ]; then
  TRT_PYPATH=$(mktemp -d); ln -s $TRT_SITE/tensorrt_bindings $TRT_PYPATH/tensorrt; ln -s $TRT_SITE/tensorrt_libs $TRT_PYPATH/tensorrt_libs
  libs=$TRT_SITE/tensorrt_libs:$libs
fi
export LD_LIBRARY_PATH=$libs OMP_NUM_THREADS=1
tmp=$(mktemp -d); trap "rm -rf $tmp" EXIT
mkdir -p $OUT; cd $HOME/supership
run() { PYTHONPATH=$TRT_PYPATH $PY -c "import ctypes,runpy,sys; ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); runpy.run_path(sys.argv.pop(1),run_name='__main__')" \
  ${TRT_SITE:-$SITE}/tensorrt_libs/libnvinfer.so.10 $PL $T/build_lean_engine.py --workspace-gb 4 "$@"; }
# A selects QA = SS_NUM_QUERIES (150) queries; the decoder B uses the first QB = B_QUERIES (120) of them. The top-k
# is sorted by score, so B's first QB inputs are exactly the top-QB selection of a QB-query model.
QA=${SS_NUM_QUERIES:-150}; QB=${B_QUERIES:-140}
for N in 8 $((8 * G)); do
  for Q in $(printf "%s\n" $QA $QB | sort -u); do
    rm -f $tmp/orig$N.onnx $tmp/fused$N.onnx $tmp/native$N.onnx   # the 150- and 120-query exports reuse these names
    QFP=1 SS_EVAL_IDX=${SS_EVAL_IDX:-1} SS_NUM_QUERIES=$Q $PY $T/qat_export.py $CKPT $tmp/orig$N.onnx $N
    $PY $T/rewrite_deform_onnx.py $tmp/orig$N.onnx $tmp/fused$N.onnx
    SS_PLUGIN_VERSION=3 $PY $T/rewrite_value_view.py $tmp/fused$N.onnx $tmp/native$N.onnx --native
    # query projection as a 1x1 convolution on the maps (no token-layout transposes of the maps)
    $PY $T/rewrite_qsel4.py $tmp/native$N.onnx $tmp/native${N}q.onnx && mv $tmp/native${N}q.onnx $tmp/native$N.onnx
    SS_NUM_QUERIES=$Q $PY $T/split_ab.py $tmp/native$N.onnx $tmp/A${N}_$Q.onnx $tmp/B${N}_$Q.onnx
  done
  cp $tmp/A${N}_$QA.onnx $tmp/A$N.onnx
  if [ $QB = $QA ]; then cp $tmp/B${N}_$QA.onnx $tmp/B$N.onnx; else $PY $T/slice_q.py $tmp/B${N}_$QB.onnx $tmp/B$N.onnx $QA; fi
done
if [ -n "${RANGES:-}" ]; then cp $RANGES $tmp/ranges.json; else
  NO_VC=1 CALIB_CACHE_OUT=$tmp/calib.cache run --model $tmp/orig8.onnx --output $tmp/calib.engine --optimization-level ${CAL_LEVEL:-1} --calibrate || true
  [ -s $tmp/calib.cache ] || { echo "no calibration cache"; exit 1; }
  $PY - $tmp/calib.cache $tmp/ranges.json <<'PYEOF'
import json, struct, sys
ranges = {}
for line in open(sys.argv[1], "rb").read().decode().splitlines()[1:]:
    name, h = line.rsplit(": ", 1)
    ranges[name] = struct.unpack("!f", bytes.fromhex(h.strip()))[0] * 127.0
json.dump(ranges, open(sys.argv[2], "w"))
PYEOF
fi
# WIDEN=1 (default): in the encoder part, convolutions that read one output of a Split read the whole tensor with
# zero weights for the other channels and the Concat reads the block input directly (rewrite_widen.py; exact).
# TIE (default Concat,Split,Resize,MaxPool): the tensors joined by these ops share one INT8 range, the largest of the
# group's calibrated ranges (tie_ranges.py), so TensorRT does not requantise at the joins. With TensorRT 10.13 the two
# together take the encoder part from 1.497 to 1.351 ms per batch; all engines use the tied ranges (the encoder maps
# that cross into B keep their ranges).
if [ "${WIDEN:-1}" = 1 ]; then $PY $T/rewrite_widen.py $tmp/A8.onnx $tmp/A8w.onnx --widen && mv $tmp/A8w.onnx $tmp/A8.onnx; fi
TIE=${TIE-Concat,Split,Resize,MaxPool}
if [ -n "$TIE" ]; then $PY $T/tie_ranges.py $tmp/A8.onnx $tmp/ranges.json $tmp/ranges_tied.json $TIE | head -1 && mv $tmp/ranges_tied.json $tmp/ranges.json; fi
export IO_HALF=1 IO_INT8_MAPS=1 IO_INT8_SKIP=${IO_INT8_SKIP-pan_blocks.1} DETAILED=1
INT8_PLUGIN=1 run --model $tmp/B8.onnx --output $OUT/model_b8.engine --optimization-level ${LEVEL:-5} --tensor-ranges $tmp/ranges.json
INT8_PLUGIN=1 run --model $tmp/B$((8 * G)).onnx --output $OUT/model_b.engine --optimization-level ${LEVEL:-5} --tensor-ranges $tmp/ranges.json
TIMING_CACHE_IN=${TIMING_CACHE_A:-} INT8_AIFI=1 run --model $tmp/A8.onnx --output $OUT/model_lean.engine --optimization-level ${LEVEL:-5} --tensor-ranges $tmp/ranges.json
cp $tmp/ranges.json $OUT/ranges.json   # the (tied) ranges all three engines were built with
echo "Built $OUT (group of $G batches)"
