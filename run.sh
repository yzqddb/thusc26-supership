#!/usr/bin/env bash
# SuperShip inference worker (THUSCC 2026).
#
#   bash run.sh --worker
#
# Protocol: initialise (untimed), print "THU_RS_READY", then read one JSON line from stdin:
# {"image_dir":..., "meta_file":..., "output_file":...}.
#
# Pipeline (supership/ship_pipeline.py):
#   CPU workers: Huffman-only JPEG decode (libjpeg-turbo) straight into a pinned shared ring
#   GPU: exact ISLOW dequant+IDCT, h2v2 fancy upsampling, YCbCr->RGB and PIL BILINEAR resize
#        (all bit-exact with the baseline PIL decode + torchvision Resize), then one TensorRT
#        FP16 engine (RT-DETRv4-S + postprocessor, top-100 = COCO maxDets) replayed as a CUDA graph
#   C JSON formatter in a GIL-free thread, fsync, os._exit.
#
# Environment overrides: PYTHON_BIN, WORKERS (9), BATCH_SIZE (16), PRE_EDGES (1024,930),
# SS_SLOTS (40), SUBMISSION_BASELINE=1 runs the untouched reference pipeline.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Use the requested interpreter only if it has the runtime (benchmark_reference.sh passes
# PYTHON_BIN=python3 by default); otherwise use the bundled environment.
if [ -z "${PYTHON_BIN:-}" ] || ! "$PYTHON_BIN" -c "import tensorrt, torch" >/dev/null 2>&1; then
  PYTHON_BIN=""
  for cand in "$ROOT/runtime/venv/bin/python" "$HOME/venv/bin/python"; do
    if [ -x "$cand" ]; then PYTHON_BIN="$cand"; break; fi
  done
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

SITE="$("$PYTHON_BIN" -c "import sysconfig; print(sysconfig.get_paths()[\"purelib\"])")"
LIBS="$SITE/tensorrt_libs:$ROOT/runtime/lib"
for SUB in cudnn cublas cuda_runtime cuda_nvrtc cufft curand cusparse cusolver nvjitlink; do
  [ -d "$SITE/nvidia/$SUB/lib" ] && LIBS="$LIBS:$SITE/nvidia/$SUB/lib"
done
export LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SS_TURBOJPEG_LIB="$ROOT/runtime/lib/libturbojpeg.so.0"
export PYTHONNOUSERSITE=1
# Python pipeline: one hardware work queue per context (one compute stream; far fewer driver objects
# to tear down at exit: ~0.115 s -> ~0.07 s on the eval VM).
SS_USER_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

# Default: the C++/CUDA worker (cpp/, built by ss_tools/build_w3.sh + the 576/150-query FP16 engine):
# CPU threads read files and unstuff JPEG entropy data; the GPU does Huffman decoding, exact ISLOW
# IDCT / upsampling / colour conversion / PIL BILINEAR resize, then TensorRT inference.
if [ "${SS_PYTHON_PIPELINE:-0}" != "1" ] && [ "${SUBMISSION_BASELINE:-0}" != "1" ] && [ -x "$ROOT/cpp/runtime/supership_worker" ]; then
  export SS_GPU_HUFF="${SS_GPU_HUFF:-1}" SS_GPU_WARM="${SS_GPU_WARM:-1}" SS_FAST_EXIT="${SS_FAST_EXIT:-1}"
  export SS_PER_CLASS_LIMIT=100 SS_SCORE_THRESHOLD="${SS_SCORE_THRESHOLD:-0.01}" SS_DECODE_ADAPTIVE=0
  # C++ worker: Huffman decode, preprocessing and inference run on separate streams; with a single
  # hardware queue they would execute in submission order instead of overlapping (4 queues: same
  # speed as 8 up to the output close, less driver teardown at exit).
  export CUDA_DEVICE_MAX_CONNECTIONS="${SS_USER_CONNECTIONS:-4}"
  export LD_LIBRARY_PATH="$ROOT/cpp/runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  cd "$ROOT/cpp"
  exec "$ROOT/cpp/runtime/supership_worker" --worker
fi

if [ "${SUBMISSION_BASELINE:-0}" = "1" ]; then
  exec "$PYTHON_BIN" supership/generate_submission.py --worker \
    --config configs/dfine/dfine_hgnetv2_s_supership.yml --weights weights/baseline.pth \
    --device "${DEVICE:-cuda:0}" --batch-size "${BATCH_SIZE:-8}"
fi

exec "$PYTHON_BIN" supership/generate_submission_ship.py --worker \
  --batch-size "${BATCH_SIZE:-16}" --workers "${WORKERS:-9}" \
  --edges 640 --pre-edges "${PRE_EDGES:-1024,930}" ${DECODE_MODE:---pre-yuv} "$@"
