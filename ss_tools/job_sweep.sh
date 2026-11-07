#!/bin/bash
# Usage: job_sweep.sh <tag> "<cores>|<worker args>" ...   (big 4200-image proxy, 3 runs each)
TAG=$1; shift
source /mnt/home/sunyujie/scc/supership/ss_tools/activate.sh
cd $SS_ROOT
OUT=$SS_ROOT/output/tmp/$TAG; mkdir -p $OUT
exec > $OUT/log.txt 2>&1
mkdir -p /tmp/ssd && cp -r data/SuperShip/reference /tmp/ssd/ && python ss_tools/make_big.py 21
export SS_VERBOSE=1
for cfg in "$@"; do
  cores=${cfg%%|*}; wargs=${cfg#*|}
  echo "=== cores=$cores args=$wargs"
  taskset -c 0-$((cores-1)) $PYTHON_BIN supership/benchmark_submission.py --init-timeout 900 \
    --image-dir /tmp/ssd/big/images --meta-file /tmp/ssd/big/meta.json --output-file /tmp/ssd/big.json --runs 3 \
    -- $PYTHON_BIN supership/generate_submission_ship.py --worker $wargs 2>&1 | grep -a -E "^run|median|images=|Traceback|Error"
done
echo DONE
