#!/usr/bin/env python3
"""Build a version-compatible TensorRT engine from the original ONNX graph."""
import argparse
import os

import tensorrt as trt


def make_calibrator(network, count):
    import random
    import numpy as np
    import torch
    from multiprocessing import Pool
    from PIL import Image
    shape = tuple(network.get_input(0).shape)  # (B, 3, N, N) uint8
    batch, n = shape[0], shape[2]
    root = os.path.expanduser("~/supership/data/SuperShip/train/images")
    files = sorted(os.listdir(root)); random.Random(20261109).shuffle(files)
    with Pool(9) as pool:
        data = pool.map(_calib_load, [(os.path.join(root, f), n) for f in files[:count]], chunksize=8)

    class C(trt.IInt8MinMaxCalibrator):
        def __init__(self):
            trt.IInt8MinMaxCalibrator.__init__(self)
            self.i = 0
            self.img = torch.empty(shape, dtype=torch.uint8, device="cuda")
            self.sz = torch.empty((batch, 2), dtype=torch.int64, device="cuda")

        def get_batch_size(self):
            return batch

        def get_batch(self, names):
            if self.i + batch > len(data):
                return None
            chunk = data[self.i:self.i + batch]; self.i += batch
            self.img.copy_(torch.from_numpy(np.stack([c[0] for c in chunk])))
            self.sz.copy_(torch.from_numpy(np.array([c[1] for c in chunk], np.int64)))
            return [self.img.data_ptr() if name == "images" else self.sz.data_ptr() for name in names]

        def read_calibration_cache(self):
            return None

        def write_calibration_cache(self, cache):
            out = os.environ.get("CALIB_CACHE_OUT")
            if out:
                open(out, "wb").write(bytes(cache))
    return C()


def _calib_load(args):
    import numpy as np
    from PIL import Image
    path, n = args
    im = Image.open(path).convert("RGB"); w, h = im.size
    return np.ascontiguousarray(np.asarray(im.resize((n, n), Image.BILINEAR)).transpose(2, 0, 1)), (w, h)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workspace-gb", type=int, default=4)
    parser.add_argument("--optimization-level", type=int, default=1)
    parser.add_argument("--int8", action="store_true", help="honour Q/DQ nodes (explicit INT8 quantisation)")
    parser.add_argument("--tensor-ranges", help="JSON {tensor name: amax}: implicit INT8 with these ranges for the backbone/encoder, everything else FP16")
    parser.add_argument("--calibrate", action="store_true", help="min/max calibration on training images (non version-compatible; CALIB_CACHE_OUT saves the cache)")
    parser.add_argument("--probe-int8", action="store_true", help="speed probe: every backbone/encoder tensor gets range +-8 (accuracy meaningless)")
    parser.add_argument("--ranges", help="JSON {conv layer name: input amax}: implicit INT8 for exactly those convolutions")
    args = parser.parse_args()
    logger = trt.Logger(trt.Logger.INFO if os.environ.get("TRT_INFO") else trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    onnx = trt.OnnxParser(network, logger)
    if hasattr(trt.OnnxParserFlag, "NATIVE_INSTANCENORM"):
        onnx.set_flag(trt.OnnxParserFlag.NATIVE_INSTANCENORM)
    if not onnx.parse_from_file(args.model):
        for index in range(onnx.num_errors):
            print(onnx.get_error(index), flush=True)
        raise RuntimeError("TensorRT could not parse the ONNX graph")
    print("network inputs:", [(network.get_input(i).name, tuple(network.get_input(i).shape)) for i in range(network.num_inputs)], flush=True)
    print("network outputs:", [(network.get_output(i).name, tuple(network.get_output(i).shape)) for i in range(network.num_outputs)], flush=True)
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    if args.int8:
        config.set_flag(trt.BuilderFlag.INT8)
    if args.calibrate:
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = make_calibrator(network, int(os.environ.get("CALIB_COUNT", "256")))
    if args.tensor_ranges or args.probe_int8:
        import json
        ranges = json.load(open(args.tensor_ranges)) if args.tensor_ranges else None
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        scope = ("/model/backbone/", "/model/encoder/")
        heavy = (trt.LayerType.CONVOLUTION, trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.POOLING, trt.LayerType.RESIZE)
        floats = (trt.float32, trt.float16)
        set_n = miss = 0
        # tensors read by the deformable-sampling plugin stay FP16 (the plugin has no INT8 input)
        plugin_in = set()
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.type == trt.LayerType.PLUGIN_V2:
                plugin_in.update(layer.get_input(j).name for j in range(layer.num_inputs) if layer.get_input(j) is not None)
        for i in range(network.num_inputs):
            t = network.get_input(i)
            if t.dtype in floats:
                t.dynamic_range = (-8.0, 8.0)
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            # the AIFI attention (/model/encoder/encoder*) stays FP16, as in qat_full.py
            inside = any(x in layer.name for x in scope) and (os.environ.get("INT8_AIFI") == "1" or "/model/encoder/encoder" not in layer.name)
            for j in range(layer.num_outputs):
                t = layer.get_output(j)
                if t.dtype not in floats:
                    continue
                if ranges is None:
                    t.dynamic_range = (-8.0, 8.0); set_n += 1
                elif t.name in ranges and inside and t.name not in plugin_in:
                    a = float(ranges[t.name]); t.dynamic_range = (-a, a); set_n += 1
                elif inside:
                    miss += 1
            if not inside and layer.type in heavy:
                layer.precision = trt.float16
        print("int8 tensor ranges set:", set_n, "missing in scope:", miss, flush=True)
    if args.ranges:
        import json
        ranges = json.load(open(args.ranges))
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        # ranges of every other tensor (conv outputs etc.): min/max calibration on training images;
        # the quantised convolutions' inputs are then overridden with the QAT-learned ranges
        config.int8_calibrator = make_calibrator(network, int(os.environ.get("CALIB_COUNT", "256")))
        hit = 0
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.type == trt.LayerType.CONVOLUTION and layer.name in ranges:
                a = ranges[layer.name]
                layer.get_input(0).dynamic_range = (-a, a)
                layer.precision = trt.int8
                hit += 1
            elif all(layer.get_output(j).dtype in (trt.float32, trt.float16) for j in range(layer.num_outputs)) and                     layer.type not in (trt.LayerType.SHAPE, trt.LayerType.CONSTANT, trt.LayerType.PLUGIN_V2):
                try:
                    layer.precision = trt.float16
                except Exception:
                    pass
        print("int8 convolutions:", hit, "of", len(ranges), flush=True)
        if hit != len(ranges):
            raise RuntimeError("some quantised convolutions were not found in the network")
    if not os.environ.get("NO_VC"):
        config.set_flag(trt.BuilderFlag.VERSION_COMPATIBLE)
        config.set_flag(trt.BuilderFlag.EXCLUDE_LEAN_RUNTIME)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_gb << 30)
    config.builder_optimization_level = args.optimization_level
    if os.environ.get("DETAILED") == "1":  # keep per-layer information for the engine inspector
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT did not build a compatible engine")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    temporary = args.output + ".part"
    with open(temporary, "wb") as handle:
        handle.write(plan)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, args.output)
    print("built compatible engine:", args.output, "bytes:", os.path.getsize(args.output), flush=True)


if __name__ == "__main__":
    main()
