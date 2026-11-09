"""GPU ms per batch of non-version-compatible engines (full runtime + plugin): python time_full_engine.py plugin.so engine..."""
import ctypes, os, sys, sysconfig
site = sysconfig.get_paths()["purelib"]
ctypes.CDLL(os.path.join(site, "tensorrt_libs/libnvinfer.so.10"), mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
import tensorrt as trt, torch
logger = trt.Logger(trt.Logger.ERROR); rt = trt.Runtime(logger)
for path in sys.argv[2:]:
    eng = rt.deserialize_cuda_engine(open(path, "rb").read()); ctx = eng.create_execution_context(); keep = []
    for i in range(eng.num_io_tensors):
        n = eng.get_tensor_name(i); shp = tuple(ctx.get_tensor_shape(n))
        dt = {trt.uint8: torch.uint8, trt.float32: torch.float32, trt.float16: torch.float16, trt.int64: torch.int64, trt.int32: torch.int32}[eng.get_tensor_dtype(n)]
        t = torch.zeros(shp, dtype=dt, device="cuda")
        if n == "sizes": t.fill_(1024)
        if n == "images": t.random_(0, 255)
        keep.append(t); ctx.set_tensor_address(n, t.data_ptr())
    s = torch.cuda.Stream(); res = []
    for _ in range(5):
        for _ in range(10): ctx.execute_async_v3(s.cuda_stream)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(s)
        for _ in range(100): ctx.execute_async_v3(s.cuda_stream)
        b.record(s); s.synchronize(); res.append(a.elapsed_time(b) / 100)
    print("%-45s median %.4f ms/batch8" % (os.path.basename(path), sorted(res)[2]))
