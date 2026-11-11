#!/bin/bash
# Build the three split engines with another TensorRT version (venv $V) and time A against the adopted 10.7 build.
# usage: trt_ver.sh VENV TAG
set -u
V=$1; TAG=$2
export HOME=/data/supership_20261110/home TMPDIR=/data/tmp
cd $HOME/supership
PY=$V/bin/python; T=$HOME/supership/ss_tools; D=$HOME/exp/split3; O=/data/lotto/ver_$TAG; mkdir -p $O
SITE=$($PY -c "import sysconfig;print(sysconfig.get_paths()['purelib'])"); libs=$SITE/tensorrt_libs
export LD_LIBRARY_PATH=$libs:/data/venv310/lib/python3.10/site-packages/nvidia/cuda_runtime/lib OMP_NUM_THREADS=1
PL=$HOME/exp/plug/libss_deform3b.so
run() { $PY -c "import ctypes,runpy,sys; ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); runpy.run_path(sys.argv.pop(1),run_name='__main__')" $libs/libnvinfer.so.10 $PL $T/build_lean_engine.py --workspace-gb 4 "$@"; }
echo "TensorRT $($PY -c "import tensorrt;print(tensorrt.__version__)")"
IO_HALF=1 IO_INT8_MAPS=1 IO_INT8_SKIP=pan_blocks.1 DETAILED=1 INT8_AIFI=1 run --model $D/A8q.onnx --output $O/A.engine --optimization-level 5 --tensor-ranges $HOME/exp/ranges.json > $O/A.log 2>&1 || { echo A build failed; tail -3 $O/A.log; exit 1; }
echo "A built"
# time with this version's lean runtime (time_engine.py reads it from ~/cands/fp16_576/runtime/lib: use a temporary HOME view)
mkdir -p $O/home/cands/fp16_576/runtime/lib && cp $libs/libnvinfer_lean.so.10 $O/home/cands/fp16_576/runtime/lib/
HOME=$O/home LD_LIBRARY_PATH=$libs:/data/venv310/lib/python3.10/site-packages/nvidia/cuda_runtime/lib $PY $T/time_engine.py $PL $O/A.engine 2>&1 | grep ms/batch
HOME=$O/home LD_LIBRARY_PATH=$libs:/data/venv310/lib/python3.10/site-packages/nvidia/cuda_runtime/lib $PY $T/time_engine.py $PL $O/A.engine 2>&1 | grep ms/batch
echo VER_DONE
