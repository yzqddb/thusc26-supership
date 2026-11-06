#!/usr/bin/env bash
set -euo pipefail
root=/data/supership_experiments_20261106
candidate="${CANDIDATE_DIR:-$root/candidates/cpp_candidate_filter}"
name="${1:?provide an experiment name}"
case "$name" in *[!a-zA-Z0-9_-]*|'') echo 'invalid experiment name' >&2; exit 2;; esac
dest="$root/experiments/$name"
[[ ! -e "$dest" ]] || { echo "experiment exists: $dest" >&2; exit 2; }
mkdir -p "$dest"
trap 'status=$?; printf "exit_code=%s\n" "$status" > "$dest/status.txt"' EXIT
cd "$candidate"
export PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/ssenv/bin/python}"
export RUNS=3 INIT_TIMEOUT="${INIT_TIMEOUT:-300}"
{
  date -Is
  printf 'candidate=%s\n' "$candidate"
  printf 'Outer harness reads image counts only after each timed dataset run.\n'
  printf 'model_input_size=%s batch=%s decode_workers=%s\n' "${MODEL_INPUT_SIZE:-640}" "${MODEL_BATCH_SIZE:-16}" "${MODEL_WORKERS:-8}"
  printf 'TensorRT=lean CUDA_graphs=enabled resize=CUDA_with_CPU_fallback\n'
  printf 'adaptive_jpeg=%s score_threshold=%s per_class_limit=%s\n' \
    "${SS_DECODE_ADAPTIVE:-0}" "${SS_SCORE_THRESHOLD:-0}" "${SS_PER_CLASS_LIMIT:-0}"
  printf 'benchmark_python=%s\n' "$PYTHON_BIN"
  sha256sum run.sh runtime/supership_worker runtime/model_lean.engine weights/baseline.pth runtime/lib/*.so.*
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
} > "$dest/configuration.txt"
printf '%s: running three official reference rounds\n' "$name"
bash benchmark_reference.sh > "$dest/benchmark.log" 2>&1
ref_count=$("$PYTHON_BIN" -c 'import json; print(len(json.load(open("data/SuperShip/reference/reference_images_meta.json"))["images"]))')
[[ $(grep -c "detections for $ref_count images" "$dest/benchmark.log" || true) -eq 3 ]] || {
  echo 'Incomplete reference processing' >&2; exit 1;
}
for i in 1 2 3; do
  bash score_reference.sh "output/reference_submission.run${i}.json" > "$dest/reference_score_run${i}.log" 2>&1
  cp "output/reference_submission.run${i}.json" "$dest/"
done
printf '%s: evaluating validation set\n' "$name"
"$PYTHON_BIN" supership/benchmark_submission.py --image-dir data/SuperShip/val/images \
  --meta-file data/SuperShip/val/annotations/instances_val.json --output-file "$dest/val_submission.json" \
  --runs 1 --init-timeout "$INIT_TIMEOUT" --run-timeout 3600 \
  -- bash run.sh --worker > "$dest/val_inference.log" 2>&1
val_count=$("$PYTHON_BIN" -c 'import json; print(len(json.load(open("data/SuperShip/val/annotations/instances_val.json"))["images"]))')
[[ $(grep -c "detections for $val_count images" "$dest/val_inference.log" || true) -eq 1 ]] || {
  echo 'Incomplete validation processing' >&2; exit 1;
}
"$PYTHON_BIN" supership/score_submission.py --gt data/SuperShip/val/annotations/instances_val.json \
  --submission "$dest/val_submission.json" > "$dest/val_score.log" 2>&1
printf '%s: complete\n' "$name"
