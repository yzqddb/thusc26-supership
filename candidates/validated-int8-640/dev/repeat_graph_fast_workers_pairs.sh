#!/usr/bin/env bash
set -euo pipefail
root=/data/supership_experiments_20261106
control=cpp_int8_graph_fast_json_workers9_b8_v1
candidate=cpp_int8_graph_fast_json_workers10_b8_v1
for source in "$control" "$candidate"; do
  clone="$root/candidates/${source}_fast_workers_pair_v1"
  [[ -d "$root/candidates/$source" && ! -e "$clone" ]]
  cp -al "$root/candidates/$source" "$clone"
  rm -rf "$clone/output"
  mkdir "$clone/output"
done
names=(data_fast_workers_control1 data_fast_workers_candidate1 data_fast_workers_candidate2 data_fast_workers_control2)
for name in "${names[@]}"; do
  case "$name" in
    *control*) source="$control"; workers=9 ;;
    *) source="$candidate"; workers=10 ;;
  esac
  clone="$root/candidates/${source}_fast_workers_pair_v1"
  original="$root/experiments/$source"
  unshare -Urn env CANDIDATE_DIR="$clone" MODEL_BATCH_SIZE=8 MODEL_INPUT_SIZE=640 MODEL_WORKERS="$workers" \
    SS_PER_CLASS_LIMIT=100 PYTHON_BIN=/home/ubuntu/ssenv/bin/python \
    bash "$root/experiments/staged/run_cpp_batch_workers_clean.sh" "$name"
  {
    for i in 1 2 3; do cmp "$root/experiments/$name/reference_submission.run${i}.json" "$original/reference_submission.run${i}.json"; done
    cmp "$root/experiments/$name/val_submission.json" "$original/val_submission.json"
    echo 'PASS: all outputs match this variant’s original public-set outputs.'
  } > "$root/experiments/$name/equality.log" 2>&1
done
echo 'Four official benchmark and validation repetitions completed.'

metadata="$root/experiments/valrepeat_4300_inputs_v1/meta.json"
[[ -f "$metadata" ]]
for name in data_fast_workers_4300_control1 data_fast_workers_4300_candidate1 data_fast_workers_4300_candidate2 data_fast_workers_4300_control2; do
  case "$name" in *control*) source="$control"; workers=9 ;; *) source="$candidate"; workers=10 ;; esac
  clone="$root/candidates/${source}_fast_workers_pair_v1"
  dest="$root/experiments/$name"
  [[ ! -e "$dest" ]]
  mkdir "$dest"
  trap 'status=$?; printf "exit_code=%s\n" "$status" > "$dest/status.txt"' EXIT
  cd "$clone"
  {
    date -Is
    printf 'decode_workers=%s\n' "$workers"
    echo 'Repeated public validation inputs; not a hidden-set accuracy or performance measurement.'
    echo 'The worker reads request metadata and images only after READY.'
    sha256sum run.sh runtime/model_lean.engine runtime/supership_worker
  } > "$dest/configuration.txt"
  unshare -Urn /home/ubuntu/ssenv/bin/python supership/benchmark_submission.py \
    --image-dir "$root/data/SuperShip/val/images" --meta-file "$metadata" \
    --output-file "$dest/submission.json" --runs 1 --init-timeout 300 --run-timeout 600 \
    -- bash run.sh --worker > "$dest/benchmark.log" 2>&1
  /home/ubuntu/ssenv/bin/python - "$metadata" "$dest/submission.json" > "$dest/completeness.log" <<'PY'
import json, sys
from supership.submission import read_submission
meta, output = sys.argv[1:]
images = json.load(open(meta, encoding='utf-8'))['images']
predictions = read_submission(output, meta)
assert len(images) == 4300
assert {item['id'] for item in images} == {item['image_id'] for item in predictions}
print('PASS: all 4,300 repeated validation input IDs represented; official JSON parser passed')
print('detections:', len(predictions))
PY
  cmp "$dest/submission.json" "$root/experiments/data_workers_4300_9_candidate1/submission.json"
  sha256sum "$metadata" "$dest/submission.json" > "$dest/sha256.txt"
  printf 'exit_code=0\n' > "$dest/status.txt"
  trap - EXIT
  echo "$name complete"
done
