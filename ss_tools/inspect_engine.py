"""Per-layer information of a lean (version-compatible) engine built with DETAILED profiling
verbosity: python ss_tools/inspect_engine.py plugin.so ENGINE OUT.json
Also prints a summary of the INT8 tensors at fused-layer boundaries."""
import ctypes, json, os, sys, sysconfig
import tensorrt as trt
plugin, path, out = sys.argv[1:4]
lean_path = os.path.expanduser("~/cands/fp16_576/runtime/lib/libnvinfer_lean.so.10")
ctypes.CDLL(lean_path, mode=ctypes.RTLD_GLOBAL); ctypes.CDLL(plugin, mode=ctypes.RTLD_GLOBAL)
logger = trt.Logger(trt.Logger.ERROR)
lean = trt.Runtime(logger).load_runtime(lean_path); lean.engine_host_code_allowed = True
eng = lean.deserialize_cuda_engine(open(path, "rb").read())
insp = eng.create_engine_inspector()
info = json.loads(insp.get_engine_information(trt.LayerInformationFormat.JSON))
json.dump(info, open(out, "w"), indent=1)
int8 = set()
layers = info.get("Layers", [])
for L in layers:
    if not isinstance(L, dict):
        continue
    for io in L.get("Inputs", []) + L.get("Outputs", []):
        fmt = str(io.get("Format/Datatype", ""))
        if "Int8" in fmt or "INT8" in fmt:
            int8.add(io.get("Name"))
print("layers", len(layers), "int8 tensors", len(int8))
for n in sorted(int8)[:15]:
    print("  ", n)
