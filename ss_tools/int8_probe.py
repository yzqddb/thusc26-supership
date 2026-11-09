"""Speed-only probe: FP16 vs FP16+INT8 (implicit quantisation, arbitrary dynamic ranges) for one ONNX graph.
Accuracy is meaningless here; it bounds what INT8 could gain. python int8_probe.py model.onnx plugin.so [level]"""
import ctypes, os, sys, sysconfig
import tensorrt as trt
import torch

onnx_path, plugin = sys.argv[1], sys.argv[2]
level = int(sys.argv[3]) if len(sys.argv) > 3 else 3
ctypes.CDLL(os.path.join(sysconfig.get_paths()["purelib"], "tensorrt_libs/libnvinfer.so.10"), mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(plugin, mode=ctypes.RTLD_GLOBAL)
logger = trt.Logger(trt.Logger.ERROR)
trt.init_libnvinfer_plugins(logger, "")


def build(int8, scope):
    b = trt.Builder(logger)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    assert trt.OnnxParser(net, logger).parse_from_file(onnx_path)
    cfg = b.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.builder_optimization_level = level
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if int8:
        cfg.set_flag(trt.BuilderFlag.INT8)
        for i in range(net.num_layers):
            L = net.get_layer(i)
            inside = any(t in L.name for t in scope)
            for j in range(L.num_outputs):
                t = L.get_output(j)
                if t.dtype in (trt.float32, trt.float16):
                    t.dynamic_range = (-8.0, 8.0)
            if not inside and L.type != trt.LayerType.PLUGIN_V2:
                pass
        for i in range(net.num_inputs):
            t = net.get_input(i)
            if t.dtype in (trt.float32, trt.float16):
                t.dynamic_range = (-8.0, 8.0)
        heavy = (trt.LayerType.CONVOLUTION, trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.POOLING, trt.LayerType.RESIZE)
        for i in range(net.num_layers):
            L = net.get_layer(i)
            if not any(t in L.name for t in scope) and L.type in heavy:
                L.precision = trt.float16
        cfg.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    plan = b.build_serialized_network(net, cfg)
    return trt.Runtime(logger).deserialize_cuda_engine(plan)


def time_engine(eng):
    ctx = eng.create_execution_context(); keep = []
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
    return sorted(res)[2]


print("fp16            %.4f ms/batch8" % time_engine(build(False, [])), flush=True)
print("int8 backbone   %.4f ms/batch8" % time_engine(build(True, ["/model/backbone/"])), flush=True)
print("int8 bb+encoder %.4f ms/batch8" % time_engine(build(True, ["/model/backbone/", "/model/encoder/"])), flush=True)
