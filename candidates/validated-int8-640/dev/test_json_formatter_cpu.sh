#!/usr/bin/env bash
set -euo pipefail
root=/data/supership_experiments_20261106
source="$root/candidates/cpp_int8_graph_indirect_workers9_b8_v1/runtime/ss_json_chars.cpp"
fast="$root/experiments/staged/ss_json_fixed_fast.cpp"
test="$root/experiments/staged/test_json_fixed_fast.cpp"
dest="$root/experiments/json_formatter_cpu_v1"
[[ -f "$source" && -f "$fast" && -f "$test" && ! -e "$dest" ]]
mkdir "$dest"
trap 'status=$?; printf "exit_code=%s\n" "$status" > "$dest/status.txt"' EXIT
{
  date -Is
  echo 'CPU-only synthetic equivalence and timing diagnostic; not an end-to-end result.'
  g++ -dumpfullversion -dumpversion
  sha256sum "$source" "$fast" "$test"
} > "$dest/configuration.txt"
g++ -std=c++17 -O3 -march=x86-64 -Dss_format_coco_limited=baseline_format -c "$source" -o "$dest/baseline.o"
g++ -std=c++17 -O3 -march=x86-64 -Dss_format_coco_limited=optimized_format -c "$fast" -o "$dest/optimized.o"
g++ -std=c++17 -O3 -march=x86-64 "$test" "$dest/baseline.o" "$dest/optimized.o" -o "$dest/test"
"$dest/test" > "$dest/test.log" 2>&1
cat "$dest/test.log"
