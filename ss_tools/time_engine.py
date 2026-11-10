"""GPU time per batch of lean (version-compatible) engines: python time_engine.py plugin.so engine... (interleaved rounds)."""
import ctypes, os, sys, sysconfig
import tensorrt as trt
import torch

site = sysconfig.get_paths()["purelib"]
plugin, engines = sys.argv[1], sys.argv[2:]
logger = trt.Logger(trt.Logger.ERROR)
base = trt.Runtime(logger)
lean_path = os.path.expanduser("~/cands/fp16_576/runtime/lib/libnvinfer_lean.so.10")
ctypes.CDLL(lean_path, mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(plugin, mode=ctypes.RTLD_GLOBAL)
lean = base.load_runtime(lean_path)
lean.engine_host_code_allowed = True
ctxs = []
full = None
for path in engines:
    if path.startswith("full:"):  # non-version-compatible engine: full runtime + plugin
        path = path[5:]
        if full is None:
            ctypes.CDLL(os.path.join(site, "tensorrt_libs/libnvinfer.so.10"), mode=ctypes.RTLD_GLOBAL)
            full = trt.Runtime(logger)
        eng = full.deserialize_cuda_engine(open(path, "rb").read())
    else:
        eng = lean.deserialize_cuda_engine(open(path, "rb").read())
    ctx = eng.create_execution_context()
    keep = []
    for i in range(eng.num_io_tensors):
        n = eng.get_tensor_name(i)
        shp = tuple(ctx.get_tensor_shape(n))
        dt = {trt.uint8: torch.uint8, trt.float32: torch.float32, trt.float16: torch.float16, trt.int64: torch.int64, trt.int32: torch.int32, trt.int8: torch.int8}[eng.get_tensor_dtype(n)]
        t = torch.zeros(shp, dtype=dt, device="cuda")
        if n == "sizes": t.fill_(1024)
        if n == "images": t.random_(0, 255)
        keep.append(t); ctx.set_tensor_address(n, t.data_ptr())
    ctxs.append((path, eng, ctx, keep))  # noqa
s = torch.cuda.Stream()
res = {p: [] for p in engines}
for rnd in range(5):
    for path, eng, ctx, keep in ctxs:
        for _ in range(10): ctx.execute_async_v3(s.cuda_stream)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(s)
        for _ in range(100): ctx.execute_async_v3(s.cuda_stream)
        b.record(s); s.synchronize()
        res[path].append(a.elapsed_time(b) / 100)
for p in engines:
    v = sorted(res[p])
    print("%-50s median %.4f ms/batch8  min %.4f" % (os.path.basename(p), v[len(v) // 2], v[0]))
