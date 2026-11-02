#!/usr/bin/env bash
# SuperShip inference worker (THUSCC 2026).
#
#   bash run.sh --worker
#
# Protocol: initialise, print "THU_RS_READY", then read one JSON line from
# stdin: {"image_dir":..., "meta_file":..., "output_file":...}.
#
# Everything measured by the benchmark happens after the READY line, so runtime
# unpacking, model construction, weight loading, BN fusing, warm-up and the
# TensorRT engine build all happen up front.  The timed part runs a TensorRT
# fp16 engine that already contains the postprocessing, decodes ahead with
# libjpeg-turbo in worker processes and formats/writes the JSON in separate
# writer processes.
#
# Useful environment overrides (defaults in brackets):
#   PYTHON_BIN    interpreter to use; otherwise the bundled runtime is used
#   DEVICE        cuda:0
#   BACKEND       trt (fallback: torch)   BATCH_SIZE 16   WORKERS 8
#   WRITERS       3        PREFETCH 8     TRT_CACHE /dev/shm/ssrun-trt
#   SCORE_THRESHOLD 0.01 (drops ~10% of the 300 boxes/image, AP unchanged)
#   DECODER       auto (libjpeg-turbo when available; tv = torchvision codec)
#   DECODE_SCALE  2 (images much larger than the input are decoded at half size
#                 in the DCT domain: ~19% less decode CPU, AP within noise)
#   GPU_DECODE    0 (1 = DALI nvJPEG; slower than the CPU pool on 8-core nodes)
#   SS_SEED_ENGINE 0 (1 = also reuse the shipped serialised TensorRT engine)
#   CUDA_GRAPH    1        FP16 1         CHANNELS_LAST 1     DEPLOY 1
#   SUBMISSION_BASELINE=1 falls back to the untouched reference pipeline.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

CONFIG="configs/dfine/dfine_hgnetv2_s_supership.yml"
WEIGHTS="weights/baseline.pth"
ONNX="runtime/model_fp16.onnx"

if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "$ROOT/runtime/bin/python" ]; then
    PYTHON_BIN="$ROOT/runtime/bin/python"
  elif [ -f "$ROOT/runtime/env.tar.zst" ]; then
    RUNTIME_DIR="${SS_RUNTIME_DIR:-/dev/shm/ssrun-$(id -u)}"
    if [ ! -x "$RUNTIME_DIR/bin/python" ]; then
      echo "[run.sh] unpacking bundled python runtime into $RUNTIME_DIR" >&2
      mkdir -p "$RUNTIME_DIR"
      tar --use-compress-program='zstd -d' -xf "$ROOT/runtime/env.tar.zst" -C "$RUNTIME_DIR"
    fi
    PYTHON_BIN="$RUNTIME_DIR/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

# TensorRT (libnvinfer) and the CUDA user libraries live inside the bundled
# environment; without them ONNX Runtime silently falls back to the CPU.
SITE="$(cd "$(dirname "$PYTHON_BIN")/.." && pwd)/lib"
for PYLIB in "$SITE"/python3.*/site-packages; do
  [ -d "$PYLIB" ] || continue
  LIBS="$PYLIB/tensorrt_libs"
  for SUB in cudnn cublas cuda_runtime cufft curand cusparse cusolver; do
    [ -d "$PYLIB/nvidia/$SUB/lib" ] && LIBS="$LIBS:$PYLIB/nvidia/$SUB/lib"
  done
  export LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done

if [ "${SUBMISSION_BASELINE:-0}" = "1" ]; then
  exec "$PYTHON_BIN" supership/generate_submission.py \
    --worker \
    --config "$CONFIG" \
    --weights "$WEIGHTS" \
    --device "${DEVICE:-cuda:0}" \
    --batch-size "${BATCH_SIZE:-8}"
fi

BACKEND="${BACKEND:-trt}"
if [ "$BACKEND" = "trt" ] && [ ! -f "$ONNX" ]; then
  echo "[run.sh] $ONNX is missing, using the torch backend" >&2
  BACKEND="torch"
fi

TRT_CACHE="${TRT_CACHE:-/dev/shm/ssrun-trt}"
if [ "$BACKEND" = "trt" ]; then
  mkdir -p "$TRT_CACHE"
  # The timing cache is always useful: it prunes the tactic search of a locally
  # rebuilt engine.  A serialised engine is only reused on request, because an
  # engine built on another GPU made the first timed runs slower.
  if [ -d "$ROOT/runtime/trt_cache" ]; then
    cp -n "$ROOT/runtime/trt_cache"/*.timing "$TRT_CACHE"/ 2>/dev/null || true
    if [ "${SS_SEED_ENGINE:-0}" = "1" ]; then
      cp -n "$ROOT/runtime/trt_cache"/*.engine "$TRT_CACHE"/ 2>/dev/null || true
    fi
  fi
fi

ARGS=(
  supership/generate_submission_fast.py
  --worker
  --config "$CONFIG"
  --weights "$WEIGHTS"
  --device "${DEVICE:-cuda:0}"
  --batch-size "${BATCH_SIZE:-16}"
  --workers "${WORKERS:-8}"
  --prefetch "${PREFETCH:-8}"
  --writers "${WRITERS:-3}"
  --backend "$BACKEND"
)

if [ "$BACKEND" = "trt" ]; then
  ARGS+=(--onnx "$ONNX" --trt-cache "$TRT_CACHE" --decoder "${DECODER:-auto}")
  # GPU (nvJPEG/DALI) decode measured 1.56 s vs 0.53 s for the CPU pool on the
  # 8-core eval nodes, so the CPU decode pool is the default.
  if [ "${GPU_DECODE:-0}" = "1" ]; then
    ARGS+=(--gpu-decode)
  else
    ARGS+=(--no-gpu-decode)
  fi
  if [ "${DRAFT:-0}" = "1" ]; then
    ARGS+=(--draft)
  fi
  if [ "${ANTIALIAS:-1}" != "1" ]; then
    ARGS+=(--no-antialias)
  fi
  if [ "${DECODE_SCALE:-2}" != "1" ]; then
    ARGS+=(--decode-scale "${DECODE_SCALE:-2}")
  fi
  if [ "${SCORE_THRESHOLD:-0.01}" != "0" ]; then
    ARGS+=(--score-threshold "${SCORE_THRESHOLD:-0.01}")
  fi
fi

if [ "${DEPLOY:-1}" != "1" ]; then
  ARGS+=(--no-deploy)
fi
if [ "${FP16:-1}" != "1" ]; then
  ARGS+=(--no-fp16)
fi
if [ "${CHANNELS_LAST:-1}" = "1" ]; then
  ARGS+=(--channels-last)
fi
if [ "${CUDA_GRAPH:-1}" = "1" ]; then
  ARGS+=(--cuda-graph)
fi

exec "$PYTHON_BIN" "${ARGS[@]}"
