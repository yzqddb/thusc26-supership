"""Per-layer TensorRT profile of a fused ONNX model (batch 8, FP16): python profile_layers.py fused.onnx plugin.so [level]."""
import ctypes, sys, collections
import numpy as np
import tensorrt as trt
import torch

onnx_path, plugin = sys.argv[1], sys.argv[2]
level = int(sys.argv[3]) if len(sys.argv) > 3 else 3
import os, sysconfig
ctypes.CDLL(os.path.join(sysconfig.get_paths()["purelib"], "tensorrt_libs/libnvinfer.so.10"), mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(plugin, mode=ctypes.RTLD_GLOBAL)
logger = trt.Logger(trt.Logger.ERROR)
trt.init_libnvinfer_plugins(logger, "")
builder = trt.Builder(logger)
net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(net, logger)
assert parser.parse_from_file(onnx_path)
cfg = builder.create_builder_config()
cfg.set_flag(trt.BuilderFlag.FP16)
if os.environ.get("INT8"):
    cfg.set_flag(trt.BuilderFlag.INT8)
cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
cfg.builder_optimization_level = level
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
plan = builder.build_serialized_network(net, cfg)
eng = trt.Runtime(logger).deserialize_cuda_engine(plan)
ctx = eng.create_execution_context()
bufs = {}
for i in range(eng.num_io_tensors):
    n = eng.get_tensor_name(i)
    shp = tuple(ctx.get_tensor_shape(n))
    dt = {trt.uint8: torch.uint8, trt.float32: torch.float32, trt.float16: torch.float16, trt.int64: torch.int64, trt.int32: torch.int32}[eng.get_tensor_dtype(n)]
    t = torch.zeros(shp, dtype=dt, device="cuda")
    if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT and "size" in n:
        t.fill_(1024)
    if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT and dt == torch.uint8:
        t.random_(0, 255)
    bufs[n] = t
    ctx.set_tensor_address(n, t.data_ptr())
s = torch.cuda.Stream()
for _ in range(20):
    ctx.execute_async_v3(s.cuda_stream)
s.synchronize()
st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
st.record(s)
for _ in range(50):
    ctx.execute_async_v3(s.cuda_stream)
en.record(s); s.synchronize()
print("plain ms/batch8: %.3f" % (st.elapsed_time(en) / 50))

class P(trt.IProfiler):
    def __init__(self):
        super().__init__(); self.t = collections.defaultdict(float); self.n = 0
    def report_layer_time(self, name, ms):
        self.t[name] += ms
prof = P(); ctx.profiler = prof
R = 20
for _ in range(R):
    ctx.execute_async_v3(s.cuda_stream); s.synchronize()
tot = sum(prof.t.values()) / R
print("profiled sum ms/batch8: %.3f" % tot)
groups = collections.defaultdict(float)
for k, v in prof.t.items():
    key = k
    for tag in ("backbone", "encoder", "decoder"):
        if tag in k:
            key = tag; break
    else:
        key = "other"
    groups[key] += v / R
for k, v in sorted(groups.items(), key=lambda x: -x[1]):
    print("%-10s %.3f ms" % (k, v))
print("--- top 40 layers")
for k, v in sorted(prof.t.items(), key=lambda x: -x[1])[:40]:
    print("%.4f  %s" % (v / R, k[:160]))
