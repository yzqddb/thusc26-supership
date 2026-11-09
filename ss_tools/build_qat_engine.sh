#!/bin/bash
# QAT INT8 engine: build_qat_engine.sh CKPT OUT.engine [LEVEL]   (backbone/encoder convs INT8 via Q/DQ)
set -euo pipefail
CKPT=$(readlink -f "$1"); OUT=$(readlink -f "$2")
PY=${PYTHON_BIN:-$HOME/venv/bin/python}; T=$HOME/supership/ss_tools; CAND=${CAND:-$HOME/cands/fp16_576}
SITE=$($PY -c "import sysconfig;print(sysconfig.get_paths()['purelib'])"); libs=$SITE/tensorrt_libs
for p in cudnn cublas cuda_runtime cuda_nvrtc nvjitlink cufft curand cusparse cusolver; do [ -d $SITE/nvidia/$p/lib ] && libs=$libs:$SITE/nvidia/$p/lib; done
export LD_LIBRARY_PATH=$libs OMP_NUM_THREADS=1
tmp=$(mktemp -d); trap "rm -rf $tmp" EXIT
cd $HOME/supership
QRANGES=${IMPLICIT:+$tmp/ranges.json} SS_EVAL_IDX=${SS_EVAL_IDX:-1} SS_NUM_QUERIES=${SS_NUM_QUERIES:-150} $PY $T/qat_export.py $CKPT $tmp/original.onnx ${BATCH:-8}
$PY $T/rewrite_deform_onnx.py $tmp/original.onnx $tmp/fused.onnx
$PY $T/rewrite_value_view.py $tmp/fused.onnx $tmp/view.onnx
[ -n "${KEEP_ONNX:-}" ] && cp $tmp/view.onnx $KEEP_ONNX
$PY -c "import ctypes,runpy,sys; ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); runpy.run_path(sys.argv.pop(1),run_name='__main__')" \
  $SITE/tensorrt_libs/libnvinfer.so.10 $CAND/runtime/lib/libss_deform.so $T/build_lean_engine.py --model $tmp/view.onnx --output $OUT --workspace-gb 4 --optimization-level ${3:-5} $( [ -n "${IMPLICIT:-}" ] && echo --ranges $tmp/ranges.json || echo --int8 )
echo "Built $OUT"
