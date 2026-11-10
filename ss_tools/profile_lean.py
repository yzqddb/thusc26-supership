"""Per-layer GPU time of a lean (version-compatible) engine: python profile_lean.py plugin.so engine."""
import collections, ctypes, os, sys
import tensorrt as trt
import torch

plugin, path = sys.argv[1], sys.argv[2]
logger = trt.Logger(trt.Logger.ERROR)
base = trt.Runtime(logger)
lean_path = os.path.expanduser("~/cands/fp16_576/runtime/lib/libnvinfer_lean.so.10")
ctypes.CDLL(lean_path, mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(plugin, mode=ctypes.RTLD_GLOBAL)
lean = base.load_runtime(lean_path)
lean.engine_host_code_allowed = True
eng = lean.deserialize_cuda_engine(open(path, "rb").read())
ctx = eng.create_execution_context()
keep = []
for i in range(eng.num_io_tensors):
    n = eng.get_tensor_name(i)
    shp = tuple(ctx.get_tensor_shape(n))
    dt = {trt.uint8: torch.uint8, trt.float32: torch.float32, trt.float16: torch.float16, trt.int64: torch.int64, trt.int32: torch.int32}[eng.get_tensor_dtype(n)]
    t = torch.zeros(shp, dtype=dt, device="cuda")
    if n == "sizes": t.fill_(1024)
    if n == "images": t.random_(0, 255)
    print("io", n, shp, dt)
    keep.append(t); ctx.set_tensor_address(n, t.data_ptr())
s = torch.cuda.Stream()
times = collections.defaultdict(float)
class P(trt.IProfiler):
    def __init__(self):
        trt.IProfiler.__init__(self)
    def report_layer_time(self, name, ms):
        times[name] += ms
for _ in range(10): ctx.execute_async_v3(s.cuda_stream)
s.synchronize()
ctx.profiler = P()
N = 30
for _ in range(N):
    ctx.execute_async_v3(s.cuda_stream); s.synchronize()
tot = sum(times.values()) / N
print("total %.3f ms/batch (profiled, %d layers)" % (tot, len(times)))
def grp(k, d):
    k = k.replace("/model/", "").replace("[", "/")
    parts = [p for p in k.split("/") if p]
    return "/".join(parts[:d])[:90]
for d in (1, 3):
    g = collections.defaultdict(float)
    for k, v in times.items(): g[grp(k, d)] += v / N
    print("--- depth", d)
    for k, v in sorted(g.items(), key=lambda x: -x[1])[:25]:
        print("%7.3f ms %5.1f%%  %s" % (v, 100 * v / tot, k))
print("--- top layers")
for k, v in sorted(times.items(), key=lambda x: -x[1])[:45]:
    print("%7.3f ms  %s" % (v / N, k[:170]))
