"""Locate where TensorRT INT8 departs from the QAT simulation.

python ss_tools/int8_diag.py CKPT ORIGINAL.onnx RANGES.json
Builds two non version-compatible engines (FP16; INT8 with RANGES for backbone/encoder tensors) with
the outputs of several modules marked as network outputs, runs 16 reference images, and prints per
module the relative error of TensorRT INT8 vs TensorRT FP16 next to the PyTorch simulation
(qat_full2 QMode) vs floating point, for the same weights.
"""
import ctypes, json, os, sys, sysconfig
import numpy as np
site = sysconfig.get_paths()["purelib"]
ctypes.CDLL(os.path.join(site, "tensorrt_libs/libnvinfer.so.10"), mode=ctypes.RTLD_GLOBAL)
import tensorrt as trt, torch
sys.path.insert(0, "."); sys.path.insert(0, "ss_tools")
os.environ.setdefault("SS_EVAL_IDX", "1"); os.environ.setdefault("SS_NUM_QUERIES", "150")
import qat, qat_full2

ckpt, onnx_path, ranges_path = sys.argv[1:4]
PREFIXES = ["backbone.stem", "backbone.stages.0", "backbone.stages.1", "backbone.stages.2", "backbone.stages.3",
            "encoder.input_proj.0", "encoder.input_proj.1", "encoder.input_proj.2", "encoder.encoder",
            "encoder.lateral_convs.0", "encoder.fpn_blocks.0", "encoder.lateral_convs.1", "encoder.fpn_blocks.1",
            "encoder.downsample_convs.0", "encoder.pan_blocks.0", "encoder.downsample_convs.1", "encoder.pan_blocks.1"]
logger = trt.Logger(trt.Logger.ERROR)
ranges = json.load(open(ranges_path))


def onnx_prefix(p):
    out = "/model"
    for part in p.split("."):
        out += ("." if part.isdigit() else "/") + part
    return out + "/"


def build(int8):
    b = trt.Builder(logger)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    assert trt.OnnxParser(net, logger).parse_from_file(onnx_path)
    marks = {}
    for p in PREFIXES:
        op = onnx_prefix(p); last = None
        for i in range(net.num_layers):
            L = net.get_layer(i)
            if op in L.name:
                for j in range(L.num_outputs):
                    t = L.get_output(j)
                    if t.dtype in (trt.float32, trt.float16) and len(t.shape) == 4:
                        last = t
        if last is None:
            print("no tensor for", p, op); continue
        marks[p] = last.name
    cfg = b.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.builder_optimization_level = 1
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if int8:
        cfg.set_flag(trt.BuilderFlag.INT8); cfg.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        scope = ("/model/backbone/", "/model/encoder/")
        heavy = (trt.LayerType.CONVOLUTION, trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.POOLING, trt.LayerType.RESIZE)
        n = 0
        for i in range(net.num_layers):
            L = net.get_layer(i)
            inside = any(x in L.name for x in scope) and (os.environ.get("INT8_AIFI") == "1" or "/model/encoder/encoder" not in L.name)
            for j in range(L.num_outputs):
                t = L.get_output(j)
                if t.dtype in (trt.float32, trt.float16) and t.name in ranges and inside:
                    a = float(ranges[t.name]); t.dynamic_range = (-a, a); n += 1
            if not inside and L.type in heavy:
                L.precision = trt.float16
        print("ranges set", n)
    for p, name in marks.items():
        for i in range(net.num_layers):
            L = net.get_layer(i)
            for j in range(L.num_outputs):
                if L.get_output(j).name == name:
                    net.mark_output(L.get_output(j))
    plan = b.build_serialized_network(net, cfg)
    assert plan is not None
    return trt.Runtime(logger).deserialize_cuda_engine(plan), marks


def run(eng, img, sz):
    ctx = eng.create_execution_context(); bufs = {}
    for i in range(eng.num_io_tensors):
        n = eng.get_tensor_name(i); shp = tuple(ctx.get_tensor_shape(n))
        dt = {trt.uint8: torch.uint8, trt.float32: torch.float32, trt.float16: torch.float16, trt.int64: torch.int64, trt.int32: torch.int32}[eng.get_tensor_dtype(n)]
        t = torch.empty(shp, dtype=dt, device="cuda")
        if n == "images": t.copy_(img)
        elif n == "sizes": t.copy_(sz)
        bufs[n] = t; ctx.set_tensor_address(n, t.data_ptr())
    s = torch.cuda.Stream(); ctx.execute_async_v3(s.cuda_stream); s.synchronize()
    return {k: v.float() for k, v in bufs.items()}


meta = json.load(open("data/SuperShip/reference/annotations/instances_reference.json"))["images"][:8]
items = [qat.load("data/SuperShip/reference/images/" + m["file_name"]) for m in meta]
img = torch.from_numpy(np.stack([c[0] for c in items])).permute(0, 3, 1, 2).contiguous().cuda()
sz = torch.tensor([c[1] for c in items], dtype=torch.int64, device="cuda")
e16, marks = build(False); r16 = run(e16, img, sz); del e16
e8, _ = build(True); r8 = run(e8, img, sz); del e8

# PyTorch: same weights, floating point and the simulation
model, post, _ = qat.build()
model.load_state_dict({k: v for k, v in torch.load(ckpt, map_location="cuda")["state"].items() if not k.endswith("amax")}, strict=True)
caps = {}
mods = dict(model.named_modules())
for p in marks:
    mods[p].register_forward_hook(lambda m, i, o, p=p: caps.__setitem__(p, (o[0] if isinstance(o, (list, tuple)) else o).detach().float()))
x = img.float().div(255.0)
root = "data/SuperShip/train/images"; files = sorted(os.listdir(root))
import random
cal_files = list(files); random.Random(20261109).shuffle(cal_files)
cal_imgs = torch.from_numpy(np.stack([qat.load(os.path.join(root, f))[0] for f in cal_files[:64]]))
if os.environ.get("QAIFI") != "1":
    model.encoder.encoder.register_forward_pre_hook(lambda m, i: qat_full2.STATE.__setitem__("skip", qat_full2.STATE["skip"] + 1))
    model.encoder.encoder.register_forward_hook(lambda m, i, o: qat_full2.STATE.__setitem__("skip", qat_full2.STATE["skip"] - 1))
with torch.no_grad():
    qat_full2.STATE["mode"] = "fp"; model.encoder(model.backbone(x)); fp = dict(caps)
    qat_full2.calibrate(model, cal_imgs, list(range(64)), n=64)
    qat_full2.feats(model, x); sim = dict(caps)


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-12))


print("%-28s %10s %10s %10s" % ("module", "trt8-trt16", "sim-fp", "trt16-fp"))
for p, name in marks.items():
    print("%-28s %10.4f %10.4f %10.4f" % (p, rel(r8[name], r16[name]), rel(sim[p], fp[p]), rel(r16[name], fp[p])))
