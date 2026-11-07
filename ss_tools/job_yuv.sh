#!/bin/bash
source /mnt/home/sunyujie/scc/supership/ss_tools/activate.sh
cd $SS_ROOT; OUT=$SS_ROOT/output/tmp/yuv; mkdir -p $OUT; exec > $OUT/log.txt 2>&1
python ss_tools/bench_yuv.py data/SuperShip/reference/images
echo DONE
