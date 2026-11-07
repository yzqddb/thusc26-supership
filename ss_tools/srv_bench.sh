#!/bin/bash
# Usage: srv_bench.sh <tag> [worker args...]  (on the eval server)
# reference x3 + score, 4200-image proxy x3, val x1 + score. Output in output/tmp/<tag>/log.txt
TAG=$1; shift
source $HOME/supership/ss_tools/activate_srv.sh
cd $SS_ROOT
OUT=$SS_ROOT/output/tmp/$TAG; mkdir -p $OUT
exec > $OUT/log.txt 2>&1
D=$SS_ROOT/output/data
if [ ! -f $D/big/meta.json ]; then
  mkdir -p $D && ln -sfn $SS_ROOT/data/SuperShip/reference $D/reference
  python - <<PY
import json
m = json.load(open("data/SuperShip/val/annotations/instances_val.json")); m.pop("annotations")
json.dump(m, open("$D/val_meta.json", "w"))
PY
  sed "s#/tmp/ssd#$D#g" ss_tools/make_big.py > $D/make_big.py && python $D/make_big.py 21
fi
W="$PYTHON_BIN supership/generate_submission_ship.py --worker $*"
B="$PYTHON_BIN supership/benchmark_submission.py --init-timeout 1200"
export SS_VERBOSE=1
S=${STAGES:-ref,big,val}
if [[ $S == *ref* ]]; then
  $B --image-dir data/SuperShip/reference/images --meta-file data/SuperShip/reference/reference_images_meta.json --output-file $OUT/ref.json --runs 3 -- $W
  python supership/score_submission.py --gt data/SuperShip/reference/annotations/instances_reference.json --submission $OUT/ref.run1.json | grep -A2 headline
fi
if [[ $S == *big* ]]; then
  $B --image-dir $D/big/images --meta-file $D/big/meta.json --output-file /dev/shm/big.json --runs 3 -- $W; rm -f /dev/shm/big.run*.json
fi
if [[ $S == *val* ]]; then
  $B --image-dir data/SuperShip/val/images --meta-file $D/val_meta.json --output-file $OUT/val.json --runs 1 -- $W --edges 930,1024
  python supership/score_submission.py --gt data/SuperShip/val/annotations/instances_val.json --submission $OUT/val.json | grep -A2 headline
fi
echo DONE
