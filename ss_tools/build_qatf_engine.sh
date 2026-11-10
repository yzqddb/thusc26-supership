#!/bin/bash
# Implicit-INT8 engine from a qat_full.py checkpoint: build_qatf_engine.sh CKPT OUT.engine [LEVEL]
# 1) plain FP ONNX (+ deformable fusion, value views)  2) TensorRT min/max calibration on the same
# 256 training images (non version-compatible build, level 3) -> cache  3) version-compatible lean
# build with those ranges for the backbone/encoder tensors (decoder FP16).
set -euo pipefail
CKPT=$(readlink -f "$1"); OUT=$(readlink -f "$2")
PY=${PYTHON_BIN:-$HOME/venv/bin/python}; T=$HOME/supership/ss_tools; CAND=${CAND:-$HOME/cands/fp16_576}
SITE=$($PY -c "import sysconfig;print(sysconfig.get_paths()['purelib'])"); libs=$SITE/tensorrt_libs
for p in cudnn cublas cuda_runtime cuda_nvrtc nvjitlink cufft curand cusparse cusolver; do [ -d $SITE/nvidia/$p/lib ] && libs=$libs:$SITE/nvidia/$p/lib; done
export LD_LIBRARY_PATH=$libs OMP_NUM_THREADS=1
tmp=$(mktemp -d); trap "rm -rf $tmp" EXIT
cd $HOME/supership
QFP=1 SS_EVAL_IDX=${SS_EVAL_IDX:-1} SS_NUM_QUERIES=${SS_NUM_QUERIES:-150} $PY $T/qat_export.py $CKPT $tmp/original.onnx ${BATCH:-8}
$PY $T/rewrite_deform_onnx.py $tmp/original.onnx $tmp/fused.onnx
$PY $T/rewrite_value_view.py $tmp/fused.onnx $tmp/view.onnx
# WIDEN=1: encoder Split -> zero-padded convolution weights, Concat reads the block input directly (rewrite_widen.py)
if [ "${WIDEN:-0}" = 1 ]; then $PY $T/rewrite_widen.py $tmp/view.onnx $tmp/view_w.onnx --widen && mv $tmp/view_w.onnx $tmp/view.onnx; fi
[ -n "${KEEP_ONNX:-}" ] && cp $tmp/view.onnx $KEEP_ONNX
run() { $PY -c "import ctypes,runpy,sys; ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); runpy.run_path(sys.argv.pop(1),run_name='__main__')" \
  $SITE/tensorrt_libs/libnvinfer.so.10 $CAND/runtime/lib/libss_deform.so $T/build_lean_engine.py --workspace-gb 4 "$@"; }
# calibration on the graph before the plugin fusion (GridSample decoder): same backbone/encoder tensor names
NO_VC=1 CALIB_CACHE_OUT=$tmp/calib.cache run --model $tmp/original.onnx --output $tmp/calib.engine --optimization-level ${CAL_LEVEL:-1} --calibrate || true
# only the cache matters: it is written after calibration, before the (discarded) engine is built
[ -s $tmp/calib.cache ] || { echo "no calibration cache"; exit 1; }
$PY - $tmp/calib.cache $tmp/ranges.json <<'PYEOF'
import json, struct, sys
ranges = {}
for line in open(sys.argv[1], "rb").read().decode().splitlines()[1:]:
    name, h = line.rsplit(": ", 1)
    ranges[name] = struct.unpack("!f", bytes.fromhex(h.strip()))[0] * 127.0
json.dump(ranges, open(sys.argv[2], "w"))
print("calibrated tensors:", len(ranges))
PYEOF
if [ -n "${QLIST:-}" ]; then  # only the tensors the QAT simulated (make_qlist.py names) may be INT8
  $PY $T/filter_ranges.py $tmp/ranges.json $QLIST ${QLAYERS:-} ${QLAYERS:+$tmp/view.onnx}
fi
# TIE=Concat,Split,Resize,MaxPool: one INT8 range for the tensors joined by these ops (tie_ranges.py; QAT with QTIE)
if [ -n "${TIE:-}" ]; then $PY $T/tie_ranges.py $tmp/view.onnx $tmp/ranges.json $tmp/ranges_tied.json $TIE | head -1; [ -n "${KEEP_GROUPS:-}" ] && cp $tmp/ranges_tied.json.groups $KEEP_GROUPS; mv $tmp/ranges_tied.json $tmp/ranges.json; fi
[ -n "${KEEP_RANGES:-}" ] && cp $tmp/ranges.json $KEEP_RANGES
run --model $tmp/view.onnx --output $OUT --optimization-level ${3:-5} --tensor-ranges $tmp/ranges.json
echo "Built $OUT"
