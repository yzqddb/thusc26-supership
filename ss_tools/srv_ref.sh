#!/bin/bash
# Usage: srv_ref.sh <tag> "<ENV=..>|<worker args>" ...   official-style reference timing (3 runs) per config
TAG=$1; shift
source $HOME/supership/ss_tools/activate_srv.sh
cd $SS_ROOT
OUT=$SS_ROOT/output/tmp/$TAG; mkdir -p $OUT
for cfg in "$@"; do
  envs=${cfg%%|*}; wargs=${cfg#*|}
  r=$(env $envs $PYTHON_BIN supership/benchmark_submission.py --init-timeout 1200 --image-dir data/SuperShip/reference/images \
      --meta-file data/SuperShip/reference/reference_images_meta.json --output-file /dev/shm/ref_$TAG.json --runs ${RUNS:-3} \
      -- $PYTHON_BIN supership/generate_submission_ship.py --worker $wargs 2>>$OUT/err.txt | grep -a "^{")
  echo "[$envs] [$wargs] $r"
done | tee $OUT/log.txt
