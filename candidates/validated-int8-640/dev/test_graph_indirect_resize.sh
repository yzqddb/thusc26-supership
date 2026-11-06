#!/usr/bin/env bash
set -euo pipefail
root=/data/supership_experiments_20261106
candidate="$root/candidates/cpp_int8_graph_indirect_pipeline_b8_v1"
reference="$root/candidates/cpp_int8_explicit_cleanup_b8_v1"
dest="$root/experiments/graph_indirect_resize_operator_v1"
[[ -d "$candidate" && -d "$reference" && ! -e "$dest" ]]
mkdir "$dest"
trap 'status=$?; printf "exit_code=%s\n" "$status" > "$dest/status.txt"' EXIT
cp "$candidate/runtime/ss_resize_variable.h" "$dest/ss_resize_variable.h"
cp "$candidate/runtime/ss_resize_variable.cu" "$dest/dynamic.cu"
cp "$reference/runtime/ss_resize_variable.cu" "$dest/reference.cu"
cp "$root/experiments/staged/test_indirect_resize.cu" "$dest/probe.cu"
sha256sum "$dest/"*.cu "$dest/"*.h > "$dest/source.sha256"
/usr/local/cuda-11.8/bin/nvcc -std=c++17 -O3 -arch=sm_89 -DSS_MODEL_SIZE=640 -DSS_MODEL_BATCH=8 \
  -I"$dest" "$dest/probe.cu" "$dest/reference.cu" "$dest/dynamic.cu" -o "$dest/probe" > "$dest/build.log" 2>&1
unshare -Urn "$dest/probe" 32 > "$dest/ordinary.log" 2>&1
unshare -Urn bash -c 'ip link set lo up; exec "$@"' _ \
  /usr/local/cuda-11.8/bin/compute-sanitizer --tool memcheck --leak-check full --launch-timeout 60 \
  --error-exitcode 17 --log-file "$dest/memcheck.log" "$dest/probe" 4 > "$dest/sanitized.log" 2>&1
grep -q 'ERROR SUMMARY: 0 errors' "$dest/memcheck.log"
grep -q 'indirect resize matches the selected reference kernel byte-for-byte' "$dest/ordinary.log"
grep -q 'indirect resize matches the selected reference kernel byte-for-byte' "$dest/sanitized.log"
echo 'PASS: 32 mixed synthetic batches and both input slots match the original kernels; sanitized runs report zero errors.'
