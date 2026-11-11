#!/bin/bash
# TensorRT 10.13 encoder-part rebuild series: union check + engine timing (10.13 lean runtime) for each build
export HOME=/data/supership_20261110/home TMPDIR=/data/tmp
cd $HOME/supership
S=/data/trt1013/lib/python3.10/site-packages; T=$HOME/supership/ss_tools; D=$HOME/exp/split3; O=/data/lotto/v13; mkdir -p $O
export LD_LIBRARY_PATH=$S/tensorrt_libs:/data/venv310/lib/python3.10/site-packages/nvidia/cuda_runtime/lib OMP_NUM_THREADS=1
PL=$HOME/exp/plug/libss_deform3b.so; LH=/data/lotto/ver_1013/home
run() { PYTHONPATH=/data/tmp/trt13path /data/venv310/bin/python -c "import ctypes,runpy,sys; ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); runpy.run_path(sys.argv.pop(1),run_name='__main__')" $S/tensorrt_libs/libnvinfer.so.10 $PL $T/build_lean_engine.py --workspace-gb 4 "$@"; }
tm() { HOME=$LH PYTHONPATH=/data/tmp/trt13path /data/venv310/bin/python $T/time_engine.py $PL "$@" 2>&1 | grep ms/batch; }
for k in $(seq ${FROM:-1} ${TO:-6}); do
  N=A13_$k
  IO_HALF=1 IO_INT8_MAPS=1 IO_INT8_SKIP=pan_blocks.1 DETAILED=1 INT8_AIFI=1 run --model $D/A8q.onnx --output $O/$N.engine --optimization-level 5 --tensor-ranges $HOME/exp/ranges.json > $O/$N.log 2>&1 || { echo "build $N failed"; continue; }
  HOME=$LH PYTHONPATH=/data/tmp/trt13path /data/venv310/bin/python $T/inspect_engine.py $PL $O/$N.engine $O/${N}_layers.json > /dev/null 2>&1
  python3 $T/make_qlist.py $O/${N}_layers.json $O/${N}_qlist.json > /dev/null
  out=$(python3 -c "import json; u=set(map(str,json.load(open('$T/int8/qlist_union.json'))['tensors'])); n=set(map(str,json.load(open('$O/${N}_qlist.json'))['tensors'])); print(len(n-u))")
  echo "$N outside union: $out | $(tm /data/lotto/ver_1013/A.engine $O/$N.engine | awk "{print \$1, \$3}" | tr "\n" " ")"
done
echo LOTTO13_DONE
