#!/usr/bin/env python3
"""Build a version-compatible TensorRT engine from the original ONNX graph."""
import argparse
import os

import tensorrt as trt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workspace-gb", type=int, default=4)
    parser.add_argument("--optimization-level", type=int, default=1)
    args = parser.parse_args()
    logger = trt.Logger(trt.Logger.WARNING)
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
    config.set_flag(trt.BuilderFlag.VERSION_COMPATIBLE)
    config.set_flag(trt.BuilderFlag.EXCLUDE_LEAN_RUNTIME)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_gb << 30)
    config.builder_optimization_level = args.optimization_level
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
