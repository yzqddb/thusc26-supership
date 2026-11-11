#!/bin/bash
# Alternating close-time comparison of worker directories: ab_dirs.sh ROUNDS dirA dirB ...; restores ~/cpp_best
cd ~/supership
R=$1; shift
for r in $(seq $R); do
  for d in "$@"; do
    rm -rf cpp && cp -a $d cpp
    out=$(PYTHON_BIN=${PYTHON_BIN:-$HOME/venv/bin/python} RUNS=${RUNS:-3} bash benchmark_reference_close.sh 2>&1 | grep -a -o -E '"runs_seconds":\[[0-9.,]+\],"median_seconds":[0-9.]+|SuperShip worker.*' | head -2)
    echo "$(basename $d) $out md5 $(md5sum < output/reference_submission.run1.json | cut -c1-12)"
  done
done
rm -rf cpp && cp -a ~/cpp_best cpp
echo ABD_DONE
