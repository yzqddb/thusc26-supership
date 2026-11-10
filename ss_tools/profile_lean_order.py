"""All layers of a lean engine with time, in execution order: python prof_all.py plugin.so engine"""
import collections, ctypes, os, sys
import tensorrt as trt, torch
plugin, path = sys.argv[1], sys.argv[2]
logger = trt.Logger(trt.Logger.ERROR); base = trt.Runtime(logger)
lean_path = os.path.expanduser("~/cands/fp16_576/runtime/lib/libnvinfer_lean.so.10")
ctypes.CDLL(lean_path, mode=ctypes.RTLD_GLOBAL); ctypes.CDLL(plugin, mode=ctypes.RTLD_GLOBAL)
lean = base.load_runtime(lean_path); lean.engine_host_code_allowed = True
eng = lean.deserialize_cuda_engine(open(path, "rb").read()); ctx = eng.create_execution_context()
keep = []
for i in range(eng.num_io_tensors):
    n = eng.get_tensor_name(i); shp = tuple(ctx.get_tensor_shape(n))
    dt = {trt.uint8: torch.uint8, trt.float32: torch.float32, trt.float16: torch.float16, trt.int64: torch.int64, trt.int32: torch.int32, trt.int8: torch.int8}[eng.get_tensor_dtype(n)]
    t = torch.zeros(shp, dtype=dt, device="cuda")
    if n == "sizes": t.fill_(1024)
    if n == "images": t.random_(0, 255)
    keep.append(t); ctx.set_tensor_address(n, t.data_ptr())
s = torch.cuda.Stream(); times = collections.OrderedDict()
class P(trt.IProfiler):
    def __init__(self): trt.IProfiler.__init__(self)
    def report_layer_time(self, name, ms): times.setdefault(name, []).append(ms)
for _ in range(10): ctx.execute_async_v3(s.cuda_stream)
s.synchronize(); ctx.profiler = P(); N = 200
for _ in range(N): ctx.execute_async_v3(s.cuda_stream); s.synchronize()
import statistics
times = collections.OrderedDict((k, statistics.median(v) * N) for k, v in times.items())
tot = sum(times.values()) / N
print("total %.3f ms, %d layers" % (tot, len(times)))
acc = 0.0
for k, v in times.items():
    acc += v / N
    print("%6.1f us  cum %5.3f  %s" % (v / N * 1000, acc, k[:int(sys.argv[3]) if len(sys.argv) > 3 else 150]))
