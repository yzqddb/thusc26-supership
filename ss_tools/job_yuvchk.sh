#!/bin/bash
source /mnt/home/sunyujie/scc/supership/ss_tools/activate.sh
cd $SS_ROOT; OUT=$SS_ROOT/output/tmp/yuvchk; mkdir -p $OUT; exec > $OUT/log.txt 2>&1
python supership/export_fused.py --resize yuvpil --in-size 1024 --topk 100 --check --check-jpeg data/SuperShip/reference/images --check-count 30 --out runtime/ship_e21024_b16_k100.onnx
bash ss_tools/job_ship.sh yuv_e2e --workers 9 --yuv-edges 1024
echo DONE
