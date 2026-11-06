# SuperShip offline candidate: batch 8 with fused sampling

This local snapshot contains the original SuperShip RT-DETRv4-S checkpoint,
the original model graph compiled as a TensorRT 10.7 FP16 engine, a standalone
worker, its source and build script, bundled inference libraries, the C++
runtime library, and local test evidence. The worker requires one NVIDIA RTX
4090 (SM 8.9), a compatible NVIDIA driver and Linux x86-64 with glibc 2.34 or
newer. It performs no network access.

The TensorRT engine and worker use a fixed batch size of 8. A locally bundled
CUDA plugin fuses the original model's generic multi-scale bilinear sampling
and weighted sum; it does not depend on any image identity or stored result.
The worker loads the plugin and engine and warms up with synthetic buffers before emitting
and flushing `THU_RS_READY`. Request, metadata and images are read only after
the signal. Timed work includes metadata and image I/O, decoding, resizing,
inference, formatting, file flush and fsync, thread completion, GPU
synchronization and process exit. It uses no cached test features or results.
Files are read in bulk. Decode workers use bounded CPU slots and copy decoded pixels into pinned model input buffers. The writer starts ordinary writeback during inference, then completes a final fsync and closes the output before exit. The decode pool is stopped before
the request metadata is destroyed, including on failure.

The output limit of 100 detections per image and category follows the current
official COCO evaluator's `maxDets=100`; if input scores are not descending,
the worker retains all detections for that image. The score threshold is zero.
The fixed-decimal formatter was compared with the previous formatter on
randomized and boundary cases. The fused sampler has small numerical differences
from the unfused engine. Independent FP32/FP16 operator tests, public-set
scoring, worker failure tests and 4,300 synthetic input records are included in
the evidence. Recheck evaluator assumptions and rules before relying on them.

## Reproduce on the saved server

Data is not bundled. On the saved server the `data` link points to the original
public dataset. After extracting elsewhere, provide that dataset and create
`data` as a symlink or directory. The official benchmark and scoring scripts
need the local Python environment. Adapt the paths and driver to the target.

```bash
cd /home/ubuntu/supership_experiments_20261105/candidates/best_deform_b8_20261105
export PYTHON_BIN=/home/ubuntu/ssenv/bin/python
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

`unshare -Urn` is the local offline verification wrapper, not part of the
worker. No competition submission command is authorized by this package.

## Build and evidence

`bash build_standalone.sh` builds a separate `runtime/supership_worker.rebuilt`
from the included C++/CUDA source and headers. `bash build_deform_plugin.sh`
builds `runtime/lib/libss_deform.rebuilt.so` from the included plugin source.
The verified build used GCC 11, CUDA toolkit 11.8, TensorRT 10.7 headers and
the bundled CUDA 12/TensorRT lean runtime libraries. The worker build defaults
to `MODEL_BATCH=8`, matching the included engine. The engine and original
checkpoint are included. To rebuild the engine, supply an environment with
PyTorch, ONNX and the full TensorRT 10.7 builder (the worker itself needs only
the included lean runtime), then run
`PYTHON_BIN=/home/ubuntu/ssenv/bin/python bash build_deform_engine.sh`. The script exports the original model, rewrites
only the supported sampling patterns, and builds a separate engine. Digests of
source and dependencies are recorded in `SHA256SUMS`; output JSON digests are
in `evidence/candidate/output_sha256.txt`.

`evidence/` contains the baseline and candidate benchmark and scoring logs,
environment capture and synthetic test summaries. Complete original logs and
outputs remain on the server. AP50 was 0.78741371 on the reference set versus
0.79347345 for the same-set official baseline, and 0.91591419 on validation
versus 0.91703966. Public-data tests do not establish hidden-set AP50. Driver
and system library compatibility were tested only on the configured server.
The final combined competition archive has a shared 100 MiB limit; this local
standalone package does not establish that all required material will fit.
