#!/bin/bash
# AP50 of the installed worker (cpp/) on the validation split: bash ss_tools/worker_val.sh [out.json]
set -euo pipefail
cd ~/supership
PY=${PYTHON_BIN:-$HOME/venv/bin/python}
OUT=${1:-output/tmp/worker_val.json}
mkdir -p output/tmp
META=output/tmp/val_meta.json
$PY -c "import json; m=json.load(open(\"data/SuperShip/val/annotations/instances_val.json\")); m.pop(\"annotations\"); json.dump(m, open(\"$META\",\"w\"))"
$PY supership/benchmark_submission_close.py --image-dir data/SuperShip/val/images --meta-file $META --output-file $OUT --runs 1 \
  -- env PYTHON_BIN="$PY" bash run.sh --worker > /dev/null
OUT1=${OUT%.json}.run1.json; [ -f $OUT1 ] || OUT1=$OUT
$PY supership/score_submission.py --gt data/SuperShip/val/annotations/instances_val.json --submission $OUT1 | grep "AP@0.50" | head -1
