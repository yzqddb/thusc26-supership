#!/usr/bin/env python3
"""Build a TensorRT engine avoiding one measured slow generic stem tactic."""
import argparse
import os
import pathlib

import tensorrt as trt


class StemSelector(trt.IAlgorithmSelector):
    """Exclude a measured slow tactic only for two ordinary model layers."""

    slow_tactic = 0x92650053128339FE
    needles = ('/stem/stem2a/conv/Conv', '/stem/stem2b/conv/Conv')

    def __init__(self):
        trt.IAlgorithmSelector.__init__(self)
        self.seen = set()
        self.filtered = set()

    @staticmethod
    def tactic(choice):
        return int(choice.algorithm_variant.tactic) & ((1 << 64) - 1)

    def select_algorithms(self, context, choices):
        matches = [needle for needle in self.needles if needle in context.name]
        if not matches:
            return list(range(len(choices)))
        self.seen.update(matches)
        allowed = [index for index, choice in enumerate(choices)
                   if self.tactic(choice) != self.slow_tactic]
        print('stem selection:', context.name, 'choices:', len(choices),
              'slow:', hex(self.slow_tactic), 'remaining:', len(allowed), flush=True)
        for index, choice in enumerate(choices):
            print('  choice:', index, 'tactic:', hex(self.tactic(choice)),
                  'implementation:', int(choice.algorithm_variant.implementation), flush=True)
        if allowed and len(allowed) != len(choices):
            self.filtered.update(matches)
            return allowed
        # An empty return would silently let TensorRT select the original
        # algorithm. Keep the full list and explicitly record the fallback.
        print('  no usable alternative was excluded for this context', flush=True)
        return list(range(len(choices)))

    def report_algorithms(self, contexts, choices):
        for context, choice in zip(contexts, choices):
            if any(needle in context.name for needle in self.needles):
                print('stem chosen:', context.name, 'tactic:', hex(self.tactic(choice)),
                      'timing_ms:', choice.timing_msec, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workspace-gb', type=int, default=4)
    parser.add_argument('--optimization-level', type=int, default=1)
    args = parser.parse_args()
    output = pathlib.Path(args.output)
    if output.exists() or pathlib.Path(str(output) + '.part').exists():
        raise RuntimeError('refusing to overwrite an existing engine')
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, '')
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser_onnx = trt.OnnxParser(network, logger)
    if hasattr(trt.OnnxParserFlag, 'NATIVE_INSTANCENORM'):
        parser_onnx.set_flag(trt.OnnxParserFlag.NATIVE_INSTANCENORM)
    if not parser_onnx.parse_from_file(args.model):
        for index in range(parser_onnx.num_errors):
            print(parser_onnx.get_error(index), flush=True)
        raise RuntimeError('TensorRT could not parse the ONNX graph')
    print('network inputs:', [(network.get_input(i).name, tuple(network.get_input(i).shape)) for i in range(network.num_inputs)], flush=True)
    print('network outputs:', [(network.get_output(i).name, tuple(network.get_output(i).shape)) for i in range(network.num_outputs)], flush=True)
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.VERSION_COMPATIBLE)
    config.set_flag(trt.BuilderFlag.EXCLUDE_LEAN_RUNTIME)
    selector = StemSelector()
    config.algorithm_selector = selector
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_gb << 30)
    config.builder_optimization_level = args.optimization_level
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError('TensorRT did not build a compatible engine')
    print('stem contexts seen:', sorted(selector.seen), flush=True)
    print('stem contexts with slow tactic excluded:', sorted(selector.filtered), flush=True)
    if not selector.filtered:
        raise RuntimeError('slow tactic was not excluded in any target context')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = pathlib.Path(str(output) + '.part')
    with temporary.open('xb') as handle:
        handle.write(plan)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)
    print('built compatible engine:', output, 'bytes:', output.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
