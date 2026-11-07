#!/bin/bash
source /mnt/home/sunyujie/scc/supership/ss_tools/activate.sh
cd $SS_ROOT
OUT=$SS_ROOT/output/tmp/probe; mkdir -p $OUT
exec > $OUT/log.txt 2>&1
set -x
python ss_tools/bench_gpudecode.py data/SuperShip/reference/images
for e in runtime/trt_cache/*.engine; do python ss_tools/profile_engine.py $e; done
echo DONE
