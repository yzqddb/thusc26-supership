"""Native TensorRT engine build + runner for the fused SuperShip ONNX graph."""

import argparse
import os
import sys
import time

import numpy as np


def _trt():
    import tensorrt as trt

    return trt


class ImageCalibrator:
    """Entropy calibration over training images, fed exactly like the timed path."""

    def __init__(self, image_dir, edge, batch, count=256, cache_file=None):
        import tensorrt as trt
        import torch
        from PIL import Image

        files = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(".jpg"))
        step = max(1, len(files) // count)
        self.files = [os.path.join(image_dir, f) for f in files[::step][:count]]
        self.edge = edge
        self.batch = batch
        self.pos = 0
        self.cache_file = cache_file
        self.dev = torch.empty((batch, edge, edge, 3), dtype=torch.uint8, device="cuda")
        self.sizes = torch.empty((batch, 2), dtype=torch.float32, device="cuda")
        outer = self

        class Cal(trt.IInt8EntropyCalibrator2):
            def __init__(self):
                trt.IInt8EntropyCalibrator2.__init__(self)

            def get_batch_size(self):
                return outer.batch

            def get_batch(self, names):
                try:
                    return self._get_batch(names)
                except Exception:
                    import traceback

                    traceback.print_exc()
                    sys.stderr.flush()
                    return None

            def _get_batch(self, names):
                if outer.pos + outer.batch > len(outer.files):
                    return None
                arr = []
                sz = []
                for f in outer.files[outer.pos: outer.pos + outer.batch]:
                    im = Image.open(f).convert("RGB")
                    sz.append(im.size)
                    if im.size != (outer.edge, outer.edge):
                        im = im.resize((outer.edge, outer.edge), Image.BILINEAR)
                    arr.append(np.asarray(im))
                outer.pos += outer.batch
                outer.dev.copy_(torch.from_numpy(np.stack(arr)))
                outer.sizes.copy_(torch.tensor(sz, dtype=torch.float32))
                ptrs = {"images": outer.dev.data_ptr(), "sizes": outer.sizes.data_ptr()}
                return [ptrs[n] for n in names]

            def read_calibration_cache(self):
                if outer.cache_file and os.path.exists(outer.cache_file):
                    with open(outer.cache_file, "rb") as fh:
                        return fh.read()
                return None

            def write_calibration_cache(self, cache):
                if outer.cache_file:
                    with open(outer.cache_file, "wb") as fh:
                        fh.write(cache)

        self.calibrator = Cal()


def build_engine(onnx_path, engine_path, fp16=True, int8=False, level=3, workspace_gb=4,
                 timing_cache=None, fp32_layers=(), verbose=False, calib_dir=None, calib_cache=None,
                 int8_only=None):
    trt = _trt()
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else (
        trt.Logger.INFO if os.environ.get("SS_TRT_INFO") == "1" else trt.Logger.WARNING))
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as handle:
        if not parser.parse(handle.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i), file=sys.stderr)
            raise RuntimeError("ONNX parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    config.builder_optimization_level = level
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    has_qdq = any(network.get_layer(i).type == trt.LayerType.QUANTIZE for i in range(network.num_layers))
    if has_qdq:
        # explicit quantization: scales come from Q/DQ; pick the flag from the quantized type
        qtypes = {network.get_layer(i).get_output(0).dtype for i in range(network.num_layers)
                  if network.get_layer(i).type == trt.LayerType.QUANTIZE}
        if hasattr(trt, "fp8") and trt.fp8 in qtypes:
            config.set_flag(trt.BuilderFlag.FP8)
        else:
            config.set_flag(trt.BuilderFlag.INT8)
    elif int8:
        config.set_flag(trt.BuilderFlag.INT8)
        shape = network.get_input(0).shape
        cal = ImageCalibrator(calib_dir, int(shape[1]), int(shape[0]), cache_file=calib_cache)
        config.int8_calibrator = cal.calibrator
        if int8_only:
            # Keep everything outside the matching layers in FP16.
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            for i in range(network.num_layers):
                layer = network.get_layer(i)
                if not any(key in layer.name for key in int8_only) and layer.type in (
                        trt.LayerType.CONVOLUTION, trt.LayerType.MATRIX_MULTIPLY):
                    layer.precision = trt.float16
    if fp32_layers:
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if any(key in layer.name for key in fp32_layers):
                layer.precision = trt.float32
    cache = None
    if timing_cache:
        blob = b""
        if os.path.exists(timing_cache):
            with open(timing_cache, "rb") as handle:
                blob = handle.read()
        cache = config.create_timing_cache(blob)
        config.set_timing_cache(cache, ignore_mismatch=True)
    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("engine build failed")
    with open(engine_path, "wb") as handle:
        handle.write(serialized)
    if cache is not None:
        with open(timing_cache, "wb") as handle:
            handle.write(memoryview(config.get_timing_cache().serialize()))
    print("built %s in %.1fs (level %d)" % (engine_path, time.time() - t0, level), file=sys.stderr, flush=True)
    return engine_path


class TrtRunner:
    """Run a serialized engine on torch CUDA tensors, optionally through a CUDA graph."""

    def __init__(self, engine_path, device="cuda:0", share=None):
        import torch

        trt = _trt()
        self.torch = torch
        self.device = torch.device(device)
        if share is not None:  # second execution context on the same engine
            self.logger, self.runtime, self.engine = share.logger, share.runtime, share.engine
        else:
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            with open(engine_path, "rb") as handle:
                self.engine = self.runtime.deserialize_cuda_engine(handle.read())
        self.context = self.engine.create_execution_context()
        dtypes = {
            trt.uint8: torch.uint8, trt.float32: torch.float32, trt.float16: torch.float16,
            trt.int32: torch.int32, trt.int64: torch.int64,
        }
        self.tensors = {}
        self.inputs = []
        self.outputs = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = dtypes[self.engine.get_tensor_dtype(name)]
            tensor = torch.empty(shape, dtype=dtype, device=self.device)
            self.tensors[name] = tensor
            self.context.set_tensor_address(name, tensor.data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(name)
            else:
                self.outputs.append(name)
        self.batch = self.tensors[self.inputs[0]].shape[0]
        self.in_size = self.tensors[self.inputs[0]].shape[-1]
        self.stream = torch.cuda.Stream(device=self.device)
        self.graph = None

    def execute(self):
        self.context.execute_async_v3(self.stream.cuda_stream)

    def capture(self):
        torch = self.torch
        with torch.cuda.stream(self.stream):
            self.execute()
            self.execute()
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            self.execute()
        self.graph = graph

    def launch(self):
        if self.graph is not None:
            with self.torch.cuda.stream(self.stream):
                self.graph.replay()
        else:
            self.execute()


def bench(engine_path, iters=50):
    import torch

    runner = TrtRunner(engine_path)
    images = runner.tensors["images"]
    images.copy_(torch.randint(0, 256, images.shape, dtype=torch.uint8))
    runner.tensors["sizes"].fill_(1024.0)
    runner.capture()
    for _ in range(5):
        runner.launch()
    runner.stream.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        runner.launch()
    runner.stream.synchronize()
    dt = (time.perf_counter() - t0) / iters
    print("bench %s: batch %d, %.3f ms/batch, %.4f ms/img" % (
        os.path.basename(engine_path), runner.batch, dt * 1e3, dt * 1e3 / runner.batch), flush=True)
    return dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx")
    p.add_argument("engine")
    p.add_argument("--level", type=int, default=3)
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--timing-cache")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--calib-dir", default="data/SuperShip/train/images")
    p.add_argument("--calib-cache")
    p.add_argument("--int8-only", default="", help="comma separated layer name substrings kept in INT8")
    args = p.parse_args()
    if not args.skip_build:
        build_engine(args.onnx, args.engine, fp16=not args.no_fp16, level=args.level,
                     timing_cache=args.timing_cache, int8=args.int8, calib_dir=args.calib_dir,
                     calib_cache=args.calib_cache,
                     int8_only=[k for k in args.int8_only.split(",") if k] or None)
    if args.bench:
        bench(args.engine)


if __name__ == "__main__":
    main()
