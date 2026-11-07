#!/bin/bash
# Job 1: environment probe, ONNX export, engine builds, GPU + decode benchmarks.
source /mnt/home/sunyujie/scc/supership/ss_tools/activate.sh
cd $SS_ROOT
OUT=$SS_ROOT/output/tmp/setup; mkdir -p $OUT runtime
exec > $OUT/log.txt 2>&1
set -x
nproc; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Socket"; nvidia-smi; free -g; df -h /dev/shm /tmp
python -c "import torch,tensorrt,onnxruntime;print(torch.__version__,tensorrt.__version__,onnxruntime.__version__, torch.cuda.get_device_name())"
python supership/export_fused.py --resize none --in-size 640 --out runtime/m640.onnx
python supership/export_fused.py --resize pil --in-size 1024 --out runtime/m1024pil.onnx --check
python supership/export_fused.py --resize bilinear --in-size 512 --out runtime/m512bl.onnx
for m in m640 m1024pil m512bl; do
  python supership/trt_engine.py runtime/$m.onnx /dev/shm/$m.l3.engine --level 3 --timing-cache runtime/timing.cache --bench
done
python supership/trt_engine.py runtime/m640.onnx /dev/shm/m640.l5.engine --level 5 --timing-cache runtime/timing.cache --bench
python ss_tools/bench_decode.py data/SuperShip/reference/images
echo DONE
