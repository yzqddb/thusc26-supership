#!/usr/bin/env bash
set -euo pipefail
root=/data/supership_experiments_20261106
name=cpp_int8_graph_fast_json_workers10_b8_v1
source="$root/candidates/cpp_int8_graph_indirect_workers10_b8_v2"
candidate="$root/candidates/$name"
original="$root/experiments/cpp_int8_graph_indirect_workers10_b8_v2"
dest="$root/experiments/$name"
log="$root/experiments/${name}_build"
staged="$root/experiments/staged/ss_json_fixed_fast.cpp"
[[ -d "$source" && -f "$staged" && ! -e "$candidate" && ! -e "$dest" && ! -e "$log" ]]
mkdir "$log"
trap 'status=$?; printf "exit_code=%s\n" "$status" > "$log/status.txt"' EXIT
cp -al "$source" "$candidate"
rm -rf "$candidate/output"
mkdir "$candidate/output"
rm "$candidate/runtime/ss_json_chars.cpp"
cp "$staged" "$candidate/runtime/ss_json_chars.cpp"
cd "$candidate"
MODEL_BATCH=8 MODEL_WORKERS=10 bash build_standalone.sh "$candidate/runtime/supership_worker.new" > "$log/build.log" 2>&1
rm runtime/supership_worker
mv runtime/supership_worker.new runtime/supership_worker
sha256sum runtime/ss_json_chars.cpp runtime/supership_cuda_variable.cpp runtime/ss_resize_variable.cu runtime/ss_resize_variable.h runtime/supership_worker runtime/model_lean.engine \
  runtime/lib/libss_deform.so > "$log/sha256.txt"

unshare -Urn /home/ubuntu/ssenv/bin/python "$root/experiments/staged/test_buffered_worker_variablecopy.py" \
  "$name" "${name}_synthetic" 257 exact cpp_int8_fpn_stem_tactic_b8_v2 > "$log/synthetic.log" 2>&1
cat "$log/synthetic.log"

mem="$root/experiments/${name}_memcheck"
mkdir "$mem"
/home/ubuntu/ssenv/bin/python - "$mem/meta.json" <<'PY'
import json,sys
names=['one.png','one.jpg','exact.jpg','mixed.jpg','large.jpg','fallback.jpg','fallback.png']
with open(sys.argv[1], 'w') as f:
    json.dump({'images':[{'id':i+1,'file_name':name} for i,name in enumerate(names)]}, f)
PY
images="$root/experiments/${name}_synthetic/images with spaces"
unshare -Urn bash -c 'ip link set lo up; export LD_LIBRARY_PATH="$1" SS_PER_CLASS_LIMIT=100 SS_SCORE_THRESHOLD=0 SS_DECODE_ADAPTIVE=0; shift; exec "$@"' _ \
  "$candidate/runtime/lib" /home/ubuntu/ssenv/bin/python supership/benchmark_submission.py \
  --image-dir "$images" --meta-file "$mem/meta.json" --output-file "$mem/sanitized.json" \
  --runs 1 --init-timeout 900 --run-timeout 900 -- \
  /usr/local/cuda-11.8/bin/compute-sanitizer --tool memcheck --leak-check full --launch-timeout 60 --error-exitcode 17 \
  --log-file "$mem/memcheck.log" "$candidate/runtime/supership_worker" --worker > "$mem/benchmark.log" 2>&1
grep -q 'ERROR SUMMARY: 0 errors' "$mem/memcheck.log"
unshare -Urn /home/ubuntu/ssenv/bin/python supership/benchmark_submission.py \
  --image-dir "$images" --meta-file "$mem/meta.json" --output-file "$mem/plain.json" \
  --runs 1 --init-timeout 300 --run-timeout 300 -- bash run.sh --worker > "$mem/plain.log" 2>&1
cmp "$mem/sanitized.json" "$mem/plain.json"
echo 'PASS: CUDA memcheck reports zero errors and identical synthetic output.' > "$mem/result.log"

unshare -Urn env CANDIDATE_DIR="$candidate" MODEL_BATCH_SIZE=8 MODEL_INPUT_SIZE=640 MODEL_WORKERS=10 \
  SS_PER_CLASS_LIMIT=100 PYTHON_BIN=/home/ubuntu/ssenv/bin/python \
  bash "$root/experiments/staged/run_cpp_batch_workers_clean.sh" "$name"
cd "$candidate"
for i in 1 2 3; do
  cmp "$dest/reference_submission.run${i}.json" "$original/reference_submission.run${i}.json"
  unshare -Urn /home/ubuntu/ssenv/bin/python "$root/experiments/staged/analyze_scores.py" \
    --gt data/SuperShip/reference/annotations/instances_reference.json \
    --submission "$dest/reference_submission.run${i}.json" > "$dest/reference_run${i}_exact.json"
done
cmp "$dest/val_submission.json" "$original/val_submission.json"
unshare -Urn /home/ubuntu/ssenv/bin/python "$root/experiments/staged/analyze_scores.py" \
  --gt data/SuperShip/val/annotations/instances_val.json \
  --submission "$dest/val_submission.json" > "$dest/val_exact.json"
printf 'PASS: all reference rounds and validation output are byte-identical to the saved INT8 candidate.\n' > "$dest/equality.log"
echo 'Fast fixed-point JSON formatter candidate passed correctness comparison; inspect timing and rules before selection.'
