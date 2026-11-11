#!/bin/bash
# Full TensorRT version test: trt_full.sh VENV TAG  (VENV has tensorrt_bindings / tensorrt_libs / tensorrt_lean_libs)
# builds the three split engines with that TensorRT (build_split_engines.sh TRT_SITE=..., 140 queries, groups of 8),
# checks the INT8 placement, assembles a worker dir with that version's lean runtime, times the engines, evaluates
# close time, ref and val AP50.
set -u
V=$1; TAG=$2
export HOME=/data/supership_20261110/home TMPDIR=/data/tmp
cd $HOME/supership
S=$V/lib/python3.10/site-packages; P=/data/tmp/trtpath_$TAG; mkdir -p $P
ln -sfn $S/tensorrt_bindings $P/tensorrt; ln -sfn $S/tensorrt_libs $P/tensorrt_libs
O=/data/lotto/full_$TAG; mkdir -p $O/home/cands/fp16_576/runtime/lib
cp $S/tensorrt_lean_libs/libnvinfer_lean.so.10 $O/home/cands/fp16_576/runtime/lib/
T=$HOME/supership/ss_tools; PL=$HOME/cpp_best/runtime/lib/libss_deform.so
CR=/data/venv310/lib/python3.10/site-packages/nvidia/cuda_runtime/lib
PYV() { PYTHONPATH=$P LD_LIBRARY_PATH=$S/tensorrt_libs:$CR /data/venv310/bin/python "$@"; }
echo "TensorRT $(PYV -c 'import tensorrt; print(tensorrt.__version__)')"
TRT_SITE=$S SS_EVAL_IDX=1 RANGES=$HOME/exp/ranges.json PYTHON_BIN=/data/venv310/bin/python PLUGIN=$PL \
  bash ss_tools/build_split_engines.sh weights/qat_int8_e8.pth $O/e 8 > $O/build.log 2>&1 || { echo build failed; tail -3 $O/build.log; exit 1; }
HOME=$O/home PYV $T/inspect_engine.py $PL $O/e/model_lean.engine $O/A_layers.json > /dev/null 2>&1
python3 $T/make_qlist.py $O/A_layers.json $O/A_qlist.json > /dev/null
python3 - "$T/int8/qlist_union.json" "$O/A_qlist.json" <<'PYEOF'
import json, sys
u = set(map(str, json.load(open(sys.argv[1]))["tensors"])); n = set(map(str, json.load(open(sys.argv[2]))["tensors"]))
print("outside union:", len(n - u), "int8 tensors:", len(n))
PYEOF
HOME=$O/home PYV $T/time_engine.py $PL $O/e/model_lean.engine $O/e/model_b.engine $O/e/model_b8.engine 2>&1 | grep ms/batch
C=$HOME/cands/cpp_trt$TAG; rm -rf $C && cp -a $HOME/cpp_best $C
cp $O/e/model_lean.engine $O/e/model_b.engine $O/e/model_b8.engine $C/runtime/
cp $S/tensorrt_lean_libs/libnvinfer_lean.so.10 $S/tensorrt_lean_libs/libnvinfer_vc_plugin.so.10 $C/runtime/lib/
PYTHON_BIN=/data/venv310/bin/python RUNS=3 bash ss_tools/evaldir.sh trt$TAG $C 2>&1 | grep -v DONE
echo FULL_DONE
