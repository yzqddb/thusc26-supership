#!/bin/bash
# Build the FP16 lean TensorRT engine: 576 input, 150 queries, fused deformable sampling fed directly
# by the encoder maps (rewrite_value_view.py), the first two decoder layers (SS_EVAL_IDX=1), level 5.
# usage: build_engine.sh OUT.engine   (uses the export/plugin tooling in $CAND, default ~/cands/fp16_576)
set -euo pipefail
OUT=$(readlink -f "$1")
CAND=${CAND:-$HOME/cands/fp16_576}
PY=${PYTHON_BIN:-$HOME/venv/bin/python}
T=$HOME/supership/ss_tools
SITE=$($PY -c "import sysconfig;print(sysconfig.get_paths()[\"purelib\"])")
libs=$SITE/tensorrt_libs
for p in cudnn cublas cuda_runtime cuda_nvrtc nvjitlink cufft curand cusparse cusolver; do [ -d $SITE/nvidia/$p/lib ] && libs=$libs:$SITE/nvidia/$p/lib; done
export LD_LIBRARY_PATH=$libs OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tmp=$(mktemp -d); trap "rm -rf $tmp" EXIT
cd $CAND
SS_EVAL_IDX=${SS_EVAL_IDX:-1} SS_NUM_QUERIES=${SS_NUM_QUERIES:-150} $PY -c "import runpy,torch; torch.manual_seed(20261105); runpy.run_path(\"dev/trt_export_u8.py\",run_name=\"__main__\")" \
  --root . --out $tmp/original.onnx --batch ${BATCH:-8} --size ${SIZE:-576} --device cuda:0
$PY $T/rewrite_deform_onnx.py $tmp/original.onnx $tmp/fused.onnx
$PY $T/rewrite_value_view.py $tmp/fused.onnx $tmp/view.onnx
if [ "${SPLITPAD:-0}" = 1 ]; then $PY $T/rewrite_split_pad.py $tmp/view.onnx $tmp/view_sp.onnx && mv $tmp/view_sp.onnx $tmp/view.onnx; fi
$PY -c "import ctypes,runpy,sys; ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); runpy.run_path(\"dev/build_lean_engine.py\",run_name=\"__main__\")" \
  $SITE/tensorrt_libs/libnvinfer.so.10 runtime/lib/libss_deform.so --model $tmp/view.onnx --output $OUT --workspace-gb 4 --optimization-level ${LEVEL:-5}
echo "Built $OUT"
