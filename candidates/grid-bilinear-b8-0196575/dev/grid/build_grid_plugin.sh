#!/usr/bin/env bash
set -euo pipefail
root=/home/ubuntu/supership_experiments_20261105
dest="$root/experiments/grid_plugin_synthetic_v2"
candidate="$root/candidates/best_batch8_writeback_20261105"
[[ ! -e "$dest" ]]
mkdir "$dest"
trap 'status=$?; printf "exit_code=%s\n" "$status" > "$dest/status.txt"' EXIT
sha256sum "$root/experiments/staged/ss_grid_plugin.cu" > "$dest/source_sha256.txt"
/usr/local/cuda-11.8/bin/nvcc -std=c++17 -O3 -arch=sm_89 --cudart=none \
  -Xcompiler -fPIC -shared -I"$candidate/runtime/tensorrt/include" \
  "$root/experiments/staged/ss_grid_plugin.cu" -L"$candidate/runtime/lib" -l:libcudart.so.12 \
  -o "$dest/libss_grid.so" > "$dest/build.log" 2>&1
readelf -d "$dest/libss_grid.so" > "$dest/dynamic_dependencies.txt"
sha256sum "$dest/libss_grid.so" > "$dest/plugin_sha256.txt"
printf 'exit_code=0\n' > "$dest/status.txt"
trap - EXIT
