# SuperShip grid sampling experiment (batch 8)

This historical candidate is the grid-sampling version whose second run took
0.196575434 seconds. Its three reference runs took 0.226059229, 0.196575434,
and 0.238011252 seconds (median 0.226059229). Reference AP50 was 0.78841829;
validation AP50 was 0.91580399. Raw timing, output JSON, scoring and build
hashes are in `evidence/`. This experiment is separate from the fused-sampling
candidate and the current INT8 candidate.

The worker, engine, and plugin are the original artifacts identified by the
historical benchmark configuration and build hashes. `dev/grid/` contains the
plugin source, historical build scripts and the saved model graph. The scripts
under `dev/grid/` contain original absolute server paths and are provided as
historical build records; adapt them before reuse. Building the worker from
source requires `MODEL_BATCH=8 bash build_standalone.sh`; the script's default
batch size is 16 and does not match this engine. Rebuilding any component must
be followed by complete output, precision and timing checks.

The recorded execution environment was one RTX 4090, NVIDIA driver
525.105.17, CUDA toolkit 11.8, TensorRT 10.7 lean runtime, Linux x86-64,
glibc 2.35, and Python 3.10 with scoring dependencies. Public data is not
included. The worker and included runtime are intended for offline execution.

After providing the official data directory and Python scoring environment:

```bash
mkdir -p data output
ln -s /path/to/SuperShip data/SuperShip
export PYTHON_BIN=/path/to/ssenv/bin/python
RUNS=3 bash benchmark_reference.sh > output/benchmark.log 2>&1
for i in 1 2 3; do
  bash score_reference.sh "output/reference_submission.run${i}.json" > "output/score_run${i}.log" 2>&1
done
"$PYTHON_BIN" supership/benchmark_submission.py \
  --image-dir data/SuperShip/val/images \
  --meta-file data/SuperShip/val/annotations/instances_val.json \
  --output-file output/val_submission.json --runs 1 --init-timeout 300 --run-timeout 3600 \
  -- bash run.sh --worker > output/val_inference.log 2>&1
"$PYTHON_BIN" supership/score_submission.py \
  --gt data/SuperShip/val/annotations/instances_val.json \
  --submission output/val_submission.json > output/val_score.log 2>&1
```

The historical benchmark's surrounding script read metadata before running
the benchmark; this command sequence does not reproduce that pre-read. The
worker uses `std::_Exit(0)` after output finalization and synchronization.
See the repository README for the two issues requiring review. Check preserved
files with `sha256sum -c SHA256SUMS` from this directory.
