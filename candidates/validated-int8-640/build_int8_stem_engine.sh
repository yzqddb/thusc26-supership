#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT="${1:-$ROOT/runtime/model_int8_stem.rebuilt.engine}"
PLUGIN="${PLUGIN_PATH:-$ROOT/runtime/lib/libss_deform.so}"
SITE="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
FULL_TRT="$SITE/tensorrt_libs/libnvinfer.so.10"
[[ -f "$FULL_TRT" && -f "$PLUGIN" && -f "$ROOT/dev/calibration_train_256.json" ]]
libs="$SITE/tensorrt_libs"
for part in cudnn cublas cuda_runtime cuda_nvrtc nvjitlink cufft curand cusparse cusolver; do
  [[ ! -d "$SITE/nvidia/$part/lib" ]] || libs="$libs:$SITE/nvidia/$part/lib"
done
export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
temp="$(mktemp -d)"
trap 'rm -rf "$temp"' EXIT
cd "$ROOT"
"$PYTHON_BIN" -c 'import runpy,torch; torch.manual_seed(20261105); runpy.run_path("dev/trt_export_u8.py",run_name="__main__")' \
  --root "$ROOT" --out "$temp/original.onnx" --batch 8 --size 640 --device cuda:0
"$PYTHON_BIN" dev/quantize_selected_fpn_int8.py --model "$temp/original.onnx" \
  --ranges dev/calibration_train_256.json --output "$temp/int8.onnx"
"$PYTHON_BIN" dev/rewrite_deform_onnx.py "$temp/int8.onnx" "$temp/fused.onnx"
"$PYTHON_BIN" -c \
  'import ctypes,runpy,sys; ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); ctypes.CDLL(sys.argv.pop(1),mode=ctypes.RTLD_GLOBAL); runpy.run_path("dev/build_lean_engine_stem_tactic.py",run_name="__main__")' \
  "$FULL_TRT" "$PLUGIN" --model "$temp/fused.onnx" --output "$OUT" --workspace-gb 4 --optimization-level 1
printf 'Built %s; rerun all accuracy and timing checks for the rebuilt engine.\n' "$OUT"
