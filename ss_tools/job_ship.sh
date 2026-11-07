#!/bin/bash
# Usage: job_ship.sh <tag> [extra worker args...]
# Times the ship pipeline pinned to $CORES cores (default 10) on reference (3 runs) and a 4200-image proxy, scores reference + val.
TAG=$1; shift
source /mnt/home/sunyujie/scc/supership/ss_tools/activate.sh
cd $SS_ROOT
OUT=$SS_ROOT/output/tmp/$TAG; mkdir -p $OUT
exec > $OUT/log.txt 2>&1
set -x
mkdir -p /tmp/ssd && cp -r data/SuperShip/reference data/SuperShip/val /tmp/ssd/
python ss_tools/make_big.py 21
python -c "import json; m=json.load(open('/tmp/ssd/val/annotations/instances_val.json')); m.pop('annotations'); json.dump(m, open('/tmp/ssd/val_meta.json','w'))"
PIN="taskset -c 0-$(( ${CORES:-10} - 1 ))"
W="$PYTHON_BIN supership/generate_submission_ship.py --worker $*"
B="$PIN $PYTHON_BIN supership/benchmark_submission.py --init-timeout 900"
export SS_VERBOSE=1
$B --image-dir /tmp/ssd/reference/images --meta-file /tmp/ssd/reference/reference_images_meta.json \
   --output-file $OUT/ref.json --runs 3 -- $W
$PYTHON_BIN supership/score_submission.py --gt /tmp/ssd/reference/annotations/instances_reference.json --submission $OUT/ref.run1.json | grep -A3 headline
$B --image-dir /tmp/ssd/big/images --meta-file /tmp/ssd/big/meta.json --output-file /tmp/ssd/big.json --runs 3 -- $W
$B --image-dir /tmp/ssd/val/images --meta-file /tmp/ssd/val_meta.json --output-file $OUT/val.json --runs 1 -- $W --edges 930,1024
$PYTHON_BIN supership/score_submission.py --gt /tmp/ssd/val/annotations/instances_val.json --submission $OUT/val.json | grep -A3 headline
if [ "${BASELINE:-0}" = 1 ]; then
  BW="$PYTHON_BIN supership/generate_submission.py --worker --config configs/dfine/dfine_hgnetv2_s_supership.yml --weights weights/baseline.pth --batch-size 8"
  $B --image-dir /tmp/ssd/reference/images --meta-file /tmp/ssd/reference/reference_images_meta.json --output-file $OUT/base_ref.json --runs 1 -- $BW
  $PYTHON_BIN supership/score_submission.py --gt /tmp/ssd/reference/annotations/instances_reference.json --submission $OUT/base_ref.json | grep -A3 headline
  $B --image-dir /tmp/ssd/val/images --meta-file /tmp/ssd/val_meta.json --output-file $OUT/base_val.json --runs 1 -- $BW
  $PYTHON_BIN supership/score_submission.py --gt /tmp/ssd/val/annotations/instances_val.json --submission $OUT/base_val.json | grep -A3 headline
fi
echo DONE
