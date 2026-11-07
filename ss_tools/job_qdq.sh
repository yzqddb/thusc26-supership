#!/bin/bash
# Quantize the 640 and 1024 fused ONNX with ModelOpt, build, bench, then score reference/val + time big proxy.
source /mnt/home/sunyujie/scc/supership/ss_tools/activate.sh
cd $SS_ROOT
TAG=${TAG:-qdq}; METHOD=${METHOD:-entropy}
OUT=$SS_ROOT/output/tmp/$TAG; mkdir -p $OUT runtime/$TAG
exec > $OUT/log.txt 2>&1
set -x
for e in 640 1024 930; do
  [ -f runtime/ship_e${e}_b16_k100.onnx ] || python supership/export_fused.py --resize $([ $e = 640 ] && echo none || echo pil) --in-size $e --topk 100 --out runtime/ship_e${e}_b16_k100.onnx
  cp runtime/timing.cache runtime/$TAG/ 2>/dev/null
  /mnt/home/sunyujie/scc/envs/supership-q/bin/python supership/quantize_onnx.py runtime/ship_e${e}_b16_k100.onnx runtime/$TAG/ship_e${e}_b16_k100.onnx --method $METHOD $QARGS
done
python supership/trt_engine.py runtime/$TAG/ship_e1024_b16_k100.onnx /dev/shm/q1024.engine --timing-cache runtime/timing.cache --bench
python ss_tools/profile_engine.py /dev/shm/q1024.engine | head -30
bash ss_tools/job_ship.sh ${TAG}_e2e --workers 9 --runtime-dir runtime/$TAG
echo DONE
