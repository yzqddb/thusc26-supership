#!/usr/bin/env bash
set -euo pipefail
root=/home/ubuntu/supership_experiments_20261105
dest="$root/experiments/grid_plugin_model_b8_v1"
plugin="$root/experiments/grid_plugin_synthetic_v2/libss_grid.so"
source="$root/runtime/model_u8_640_b8.onnx"
[[ ! -e "$dest" && -f "$plugin" && -f "$source" ]]
mkdir "$dest"
trap 'status=$?; printf "exit_code=%s\n" "$status" > "$dest/status.txt"' EXIT
cd "$root"
site=/home/ubuntu/ssenv/lib/python3.10/site-packages
libs="$site/tensorrt_libs"
for part in cudnn cublas cuda_runtime cuda_nvrtc nvjitlink cufft curand cusparse cusolver; do
  [[ ! -d "$site/nvidia/$part/lib" ]] || libs="$libs:$site/nvidia/$part/lib"
done
{
  date -Is
  printf 'Original 640 batch-8 model; replace nine generic bilinear GridSample operations with the tested plugin.\n'
  sha256sum "$source" "$plugin" "$root/weights/baseline.pth" "$root/experiments/staged/rewrite_grid_onnx.py"
} > "$dest/configuration.txt"
/home/ubuntu/ssenv/bin/python "$root/experiments/staged/rewrite_grid_onnx.py" "$source" "$dest/model.onnx" > "$dest/rewrite.log" 2>&1
unshare -Urn env LD_LIBRARY_PATH="$libs" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/ubuntu/ssenv/bin/python -c \
  'import ctypes,runpy,sys; ctypes.CDLL("/home/ubuntu/ssenv/lib/python3.10/site-packages/tensorrt_libs/libnvinfer.so.10", mode=ctypes.RTLD_GLOBAL); ctypes.CDLL(sys.argv.pop(1), mode=ctypes.RTLD_GLOBAL); runpy.run_path("experiments/build_lean_engine.py", run_name="__main__")' \
  "$plugin" --model "$dest/model.onnx" --output "$dest/model_lean.engine" --workspace-gb 4 --optimization-level 1 \
  > "$dest/build.log" 2>&1
sha256sum "$dest/model.onnx" "$dest/model_lean.engine" >> "$dest/configuration.txt"
printf 'exit_code=0\n' > "$dest/status.txt"
trap - EXIT
