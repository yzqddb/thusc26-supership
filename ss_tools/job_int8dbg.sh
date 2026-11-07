#!/bin/bash
source /mnt/home/sunyujie/scc/supership/ss_tools/activate.sh
cd $SS_ROOT
OUT=$SS_ROOT/output/tmp/int8dbg; mkdir -p $OUT
exec > $OUT/log.txt 2>&1
export SS_TRT_INFO=1
python supership/trt_engine.py runtime/ship_e640_b16_k100.onnx /dev/shm/i8.engine --int8 --calib-cache /dev/shm/calib.cache --timing-cache runtime/timing.cache --bench
python ss_tools/profile_engine.py /dev/shm/i8.engine
echo DONE
