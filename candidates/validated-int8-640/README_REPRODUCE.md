# SuperShip local candidate: selective INT8, one-graph pipeline, fast JSON, ten decoders

This package contains the original RT-DETRv4-S model source and baseline
weights, a TensorRT 10.7 engine, a single-GPU C++/CUDA worker, the generic
deformable-sampling plugin, their source and build helpers, runtime libraries,
and local evidence. The engine uses a batch size of 8 and 640-pixel input.
Two ordinary FPN convolutions use symmetric INT8 Q/DQ with calibration ranges
derived only from 256 public training images. Two ordinary stem convolutions
exclude one measured slow TensorRT tactic. The model architecture and original
weights are unchanged. Other tactics may vary between engine rebuilds.

The worker uses ten CPU decode threads on the tested server. It loads the
engine and warms up with synthetic buffers before printing
and flushing `THU_RS_READY`; input metadata and images are read after the
request arrives. Reading, decoding, preprocessing, inference, postprocessing,
writing, synchronization, explicit cleanup, and normal return from the program
are inside the official timing boundary. After decode and writer threads finish
and device work is synchronized, the worker explicitly destroys its CUDA graph,
TensorRT context/engine/runtime, device and pinned-host buffers, and CUDA stream.
The worker does not access the network or use stored image results.
The fixed TensorRT execution context and bindings are captured in one CUDA
graph. A generic resize kernel selects the original batch-wide small/large
arithmetic and selects one of two preallocated input buffers via a fixed GPU
pointer table. The next batch's host-to-device copy may overlap inference;
copy-completion events protect decode-ring reuse, and inference completes
before a staging buffer can be reused. Kernel source and byte-comparison tests
are included. All input access happens after the worker is ready.
The output formatter uses a bounded fixed-decimal integer fast path, falling
back to `std::to_chars` for large values or near decimal rounding boundaries.
The fallback margin exceeds the maximum binary64 multiplication error for the
bounded path. Negative zero, precision, sorting, count and scores are preserved.
Synthetic random binary32 and decimal-boundary tests and public-set output
comparisons are included. The confidence threshold is zero. Per-image, per-class output is limited to
100 only when scores are sorted, following the current COCO evaluator's
`maxDets=100`; otherwise the worker retains all detections. Recheck official
rules and evaluator assumptions before relying on this optimization.

The original saved engine was checked on one RTX 4090 and a Linux x86-64
server with glibc 2.35 and NVIDIA driver 525.105.17. The executable requires
glibc 2.34 or newer and a compatible driver. Target-environment compatibility
must be rechecked. The package does not include the public dataset.

## Local reproduction

After extraction, provide the official dataset as `data/SuperShip`, either as a
directory or as a symlink, and use an environment with the scoring dependencies:

```bash
cd /path/to/extracted-candidate
ln -s /path/to/public-data data
export PYTHON_BIN=/path/to/ssenv/bin/python
RUNS=3 unshare -Urn bash benchmark_reference.sh > output/reproduce_benchmark.log 2>&1
for i in 1 2 3; do
  unshare -Urn bash score_reference.sh "output/reference_submission.run${i}.json" \
    > "output/reproduce_score_run${i}.log" 2>&1
done
unshare -Urn "$PYTHON_BIN" supership/benchmark_submission.py \
  --image-dir data/SuperShip/val/images \
  --meta-file data/SuperShip/val/annotations/instances_val.json \
  --output-file output/reproduce_val.json --runs 1 --init-timeout 300 --run-timeout 3600 \
  -- bash run.sh --worker > output/reproduce_val_inference.log 2>&1
unshare -Urn "$PYTHON_BIN" supership/score_submission.py \
  --gt data/SuperShip/val/annotations/instances_val.json \
  --submission output/reproduce_val.json > output/reproduce_val_score.log 2>&1
```

`unshare -Urn` is a local offline-verification wrapper, not part of the worker.
Verify the preserved files using `sha256sum -c SHA256SUMS` and the preserved
output files using `sha256sum -c evidence/candidate/output_sha256.txt` before
running commands that write into `output/`.

The first data-disk reference run produced AP50 0.7883334511 versus the same-set
baseline 0.7934734480; validation AP50 was 0.9155649397 versus baseline
0.9170396598. Each exceeds the respective public-set 98% baseline, but these
results do not establish hidden-set AP50 or ranking. The benchmark may use a
warm OS cache. The 4,300-record stress checks use generated or repeated public
images and are not estimates of hidden-set accuracy or performance.
The ten-decoder worker's first reference benchmark produced 0.216797577,
0.216898017 and 0.236014281 seconds, median 0.216898017 seconds.
All three reference outputs and the validation output were byte-identical to
the corresponding outputs of the previously saved INT8 worker. The package
includes raw benchmark, scoring, CUDA memory-check and stress-test evidence.

## Formatter equivalence diagnostic

The CPU-only synthetic diagnostic is reproducible without accessing dataset
images or the GPU. It compares the archived original formatter to this package's
formatter on finite random binary32 values and decimal boundary neighbors:

```bash
test_dir=$(mktemp -d)
g++ -std=c++17 -O3 -Dss_format_coco_limited=baseline_format -c dev/ss_json_chars_baseline.cpp -o "$test_dir/baseline.o"
g++ -std=c++17 -O3 -Dss_format_coco_limited=optimized_format -c runtime/ss_json_chars.cpp -o "$test_dir/optimized.o"
g++ -std=c++17 -O3 dev/test_json_fixed_fast.cpp "$test_dir/baseline.o" "$test_dir/optimized.o" -o "$test_dir/test"
"$test_dir/test"
```

The timing printed by this diagnostic is not an end-to-end result.

## Rebuild

`bash build_standalone.sh` builds a separate worker and
`bash build_deform_plugin.sh` builds a separate plugin. The original build used
GCC 11, CUDA toolkit 11.8 headers and the bundled CUDA 12/TensorRT lean runtime.
`PYTHON_BIN=/path/to/full-env/bin/python bash build_int8_stem_engine.sh` exports
the original model, applies the included train-only calibration ranges, rewrites
the generic sampler and builds a separate engine using TensorRT 10.7, PyTorch,
ONNX and the full TensorRT builder. The recorded tactic ID is specific to this
builder/GPU configuration; the helper fails if it cannot exclude it. A rebuilt
engine can differ numerically or select different implementations: repeat every
reference score, validation, completeness and timing check before using it.

This is a local artifact. No competition submission, dry-run submission,
REPORT, publication or external sharing is authorized by this package.
