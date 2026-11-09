"""INT8 post-training quantisation of the backbone + encoder (decoder stays FP16), calibrated on
training images only, then val / reference AP50 with the same harness as eval_size.py.

python ss_tools/int8_ptq.py ONNX(batch 16, from eval_size) OUT.engine ALGO [COUNT] [SCOPE]
ALGO: entropy | minmax | percentile (legacy calibrator with a high quantile) ; SCOPE: bb | bbenc
"""
import os, random, sys
sys.path.insert(0, ".")
import numpy as np, tensorrt as trt, torch
from multiprocessing import Pool
from PIL import Image

onnx_path, out, algo = sys.argv[1:4]
count = int(sys.argv[4]) if len(sys.argv) > 4 else 512
SCOPE = sys.argv[5] if len(sys.argv) > 5 else "bbenc"
scope = {"bb": ["/model/backbone/"], "bbenc": ["/model/backbone/", "/model/encoder/"],
         "convs": ["/model/backbone/", "/model/encoder/"]}[SCOPE]
N, BATCH = 576, 16
logger = trt.Logger(trt.Logger.WARNING)


def load(path):
    im = Image.open(path).convert("RGB"); w, h = im.size
    return np.asarray(im.resize((N, N), Image.BILINEAR)), (w, h)


root = "data/SuperShip/train/images"
files = sorted(os.listdir(root))
random.Random(20261109).shuffle(files)
with Pool(9) as pool:
    calib = pool.map(load, [os.path.join(root, f) for f in files[:count]], chunksize=8)


class Calib:
    def __init__(self):
        self.i = 0
        self.img = torch.empty((BATCH, N, N, 3), dtype=torch.uint8, device="cuda")  # NHWC, as eval_size feeds it
        self.sz = torch.empty((BATCH, 2), dtype=torch.float32, device="cuda")

    def get_batch_size(self):
        return BATCH

    def get_batch(self, names):
        if self.i + BATCH > len(calib):
            return None
        chunk = calib[self.i:self.i + BATCH]; self.i += BATCH
        self.img.copy_(torch.from_numpy(np.stack([c[0] for c in chunk])))
        self.sz.copy_(torch.from_numpy(np.array([c[1] for c in chunk], np.float32)))
        return [self.img.data_ptr() if "image" in n else self.sz.data_ptr() for n in names]

    def read_calibration_cache(self):
        return None

    def write_calibration_cache(self, cache):
        pass


def make(base):
    class C(Calib, base):
        def __init__(self):
            base.__init__(self); Calib.__init__(self)
    return C()


if algo == "entropy":
    cal = make(trt.IInt8EntropyCalibrator2)
elif algo == "minmax":
    cal = make(trt.IInt8MinMaxCalibrator)
else:
    class P(Calib, trt.IInt8LegacyCalibrator):
        def __init__(self):
            trt.IInt8LegacyCalibrator.__init__(self); Calib.__init__(self)
        def get_quantile(self): return float(os.environ.get("QUANTILE", "0.9999"))
        def get_regression_cutoff(self): return 1.0
        def read_histogram_cache(self, length): return None
        def write_histogram_cache(self, data, length): pass
    cal = P()

b = trt.Builder(logger)
net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(net, logger)
assert parser.parse_from_file(onnx_path)
sz_in = [net.get_input(i) for i in range(net.num_inputs)]
cfg = b.create_builder_config()
cfg.set_flag(trt.BuilderFlag.FP16); cfg.set_flag(trt.BuilderFlag.INT8)
cfg.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
cfg.int8_calibrator = cal
cfg.builder_optimization_level = 3
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
heavy = (trt.LayerType.CONVOLUTION, trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.POOLING, trt.LayerType.RESIZE)
floaty = heavy + (trt.LayerType.ELEMENTWISE, trt.LayerType.ACTIVATION, trt.LayerType.SOFTMAX, trt.LayerType.REDUCE,
                  trt.LayerType.NORMALIZATION, trt.LayerType.UNARY)
for i in range(net.num_layers):
    L = net.get_layer(i)
    inside = any(t in L.name for t in scope)
    if SCOPE == "convs":
        # INT8 only for convolutions of the backbone and the encoder (not the AIFI attention)
        if L.type in floaty and not (inside and L.type == trt.LayerType.CONVOLUTION) and                 all(L.get_output(j).dtype in (trt.float32, trt.float16) for j in range(L.num_outputs)):
            L.precision = trt.float16
    elif L.type in heavy and not inside:
        L.precision = trt.float16
plan = b.build_serialized_network(net, cfg)
assert plan is not None
open(out, "wb").write(plan)
print("built", out, flush=True)

import subprocess
subprocess.run([sys.executable, "ss_tools/eval_engine.py", out, str(N)], check=True)
