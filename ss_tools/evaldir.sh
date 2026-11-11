#!/bin/bash
# bash evaldir.sh NAME DIR : close time, ref and val AP50 with DIR installed as cpp; restores ~/cpp_best afterwards
cd ~/supership
rm -rf cpp && cp -a $2 cpp
echo "$1 close $(PYTHON_BIN=${PYTHON_BIN:-$HOME/venv/bin/python} RUNS=${RUNS:-3} bash benchmark_reference_close.sh 2>&1 | grep -a -o -E '"runs_seconds":\[[0-9.,]+\]|SuperShip worker.*|rror.*' | head -3)"
echo "$1 ref $(PYTHON_BIN=${PYTHON_BIN:-$HOME/venv/bin/python} bash score_reference.sh output/reference_submission.run1.json 2>/dev/null | grep 'AP@0.50' | head -1)"
[ "${NOVAL:-0}" = 1 ] || echo "$1 val $(bash ss_tools/worker_val.sh 2>&1 | tail -1)"
rm -rf cpp && cp -a ~/cpp_best cpp
echo "best close $(PYTHON_BIN=${PYTHON_BIN:-$HOME/venv/bin/python} RUNS=${RUNS:-3} bash benchmark_reference_close.sh 2>&1 | grep -a -o -E '"runs_seconds":\[[0-9.,]+\]')"
echo EVAL_$1_DONE
