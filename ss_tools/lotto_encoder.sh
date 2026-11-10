#!/bin/bash
# Unattended rebuild series of the encoder-part engine (query projection rewrite). A build is evaluated in the
# worker (close time, reference and validation AP50) only if it is at least 0.5% faster than the installed one
# and all its INT8 tensors are inside the QAT union. Nothing is installed.
cd ~/supership && source ss_tools/activate_srv.sh
PY=$HOME/venv/bin/python; T=$HOME/supership/ss_tools; D=$HOME/exp/split3
SITE=$($PY -c "import sysconfig;print(sysconfig.get_paths()['purelib'])"); libs=$SITE/tensorrt_libs
for p in cudnn cublas cuda_runtime cuda_nvrtc nvjitlink cufft curand cusparse cusolver; do [ -d $SITE/nvidia/$p/lib ] && libs=$libs:$SITE/nvidia/$p/lib; done
export OMP_NUM_THREADS=1
PL=$HOME/exp/plug/libss_deform3b.so
run() { LD_LIBRARY_PATH=$libs $PY -c "import ctypes,runpy,sys; ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); runpy.run_path(sys.argv.pop(1),run_name='__main__')" \
  $SITE/tensorrt_libs/libnvinfer.so.10 $PL $T/build_lean_engine.py --workspace-gb 4 "$@"; }
tm() { LD_LIBRARY_PATH=$SITE/tensorrt_libs:$SITE/nvidia/cuda_runtime/lib $PY ss_tools/time_engine.py $PL "$@" 2>&1 | grep ms/batch; }
REF=$D/A8q3.engine
# reproducibility check: rebuild with the timing cache of the installed build
# encoder part at batch 16: is it more efficient per image?
if [ ! -f $D/A16q.engine ]; then
  N=16
  QFP=1 SS_EVAL_IDX=1 SS_NUM_QUERIES=150 $PY $T/qat_export.py weights/qat_int8_e8.pth $D/orig$N.onnx $N 2>&1 | grep exported
  $PY $T/rewrite_deform_onnx.py $D/orig$N.onnx $D/fused$N.onnx | tail -1
  SS_PLUGIN_VERSION=3 $PY $T/rewrite_value_view.py $D/fused$N.onnx $D/native$N.onnx --native | tail -1
  $PY /tmp/rewrite_qsel4.py $D/native$N.onnx $D/native${N}q.onnx | tail -1
  $PY $T/split_ab.py $D/native${N}q.onnx $D/A${N}q.onnx $D/B${N}q.onnx | tail -1
  rm -f $D/orig$N.onnx $D/fused$N.onnx
  IO_HALF=1 IO_INT8_MAPS=1 IO_INT8_SKIP=pan_blocks.1 DETAILED=1 INT8_AIFI=1 run --model $D/A16q.onnx --output $D/A16q.engine --optimization-level 5 --tensor-ranges $HOME/exp/ranges.json > $D/A16q.log 2>&1 || echo "build A16q failed"
  echo "batch 16: $(tm $REF $D/A16q.engine | tr '\n' ' ')"
fi
for k in ${BUILDS:-4 5 6 7 8 9}; do
  N=A8q$k
  IO_HALF=1 IO_INT8_MAPS=1 IO_INT8_SKIP=pan_blocks.1 DETAILED=1 INT8_AIFI=1 run --model $D/A8q.onnx --output $D/$N.engine --optimization-level 5 --tensor-ranges $HOME/exp/ranges.json > $D/$N.log 2>&1 || { echo "build $N failed"; continue; }
  LD_LIBRARY_PATH=$SITE/tensorrt_libs:$SITE/nvidia/cuda_runtime/lib $PY ss_tools/inspect_engine.py $PL $D/$N.engine /tmp/${N}_layers.json > /dev/null 2>&1
  python3 ss_tools/make_qlist.py /tmp/${N}_layers.json /tmp/${N}_qlist.json > /dev/null
  out=$(python3 -c "import json; u=set(map(str,json.load(open('ss_tools/int8/qlist_union.json'))['tensors'])); n=set(map(str,json.load(open('/tmp/${N}_qlist.json'))['tensors'])); print(len(n-u))")
  t=$(tm $REF $D/$N.engine)
  a=$(echo "$t" | awk 'NR==1{print $3}'); b=$(echo "$t" | awk 'NR==2{print $3}')
  echo "$N outside union: $out | installed $a this $b"
  if [ "$out" = 0 ] && awk -v a=$a -v b=$b 'BEGIN{exit !(b < a*0.995)}'; then
    rm -rf ~/cpp_lot && cp -a ~/cpp_best ~/cpp_lot && cp $D/$N.engine ~/cpp_lot/runtime/model_lean.engine
    RUNS=3 bash /tmp/evaldir.sh $N ~/cpp_lot 2>&1 | tail -5 | head -4
  fi
done
echo LOTTO2_DONE
