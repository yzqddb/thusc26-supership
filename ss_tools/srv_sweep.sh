#!/bin/bash
# Usage: srv_sweep.sh <tag> "<ENV=.. ENV=..>|<worker args>" ...   reference x3 + 4200 proxy x3 per config
TAG=$1; shift
source $HOME/supership/ss_tools/activate_srv.sh
cd $SS_ROOT
OUT=$SS_ROOT/output/tmp/$TAG; mkdir -p $OUT
exec > $OUT/log.txt 2>&1
D=$SS_ROOT/output/data
export SS_VERBOSE=1
for cfg in "$@"; do
  envs=${cfg%%|*}; wargs=${cfg#*|}
  echo "=== env=[$envs] args=[$wargs]"
  for set in ref big; do
    if [ $set = ref ]; then I=data/SuperShip/reference/images; M=data/SuperShip/reference/reference_images_meta.json; else I=$D/big/images; M=$D/big/meta.json; fi
    env $envs $PYTHON_BIN supership/benchmark_submission.py --init-timeout 1200 --image-dir $I --meta-file $M \
      --output-file /dev/shm/sw_$set.json --runs ${RUNS:-3} -- $PYTHON_BIN supership/generate_submission_ship.py --worker $wargs \
      2>&1 | grep -a -E "^\{|images=|Traceback|Error"
  done
done
rm -f /dev/shm/sw_*.json
echo DONE
