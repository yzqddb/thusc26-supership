#!/usr/bin/env python3
"""Insert INT8 Q/DQ on two generic high-cost convolutions using train ranges."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True)
parser.add_argument('--ranges', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
output = Path(args.output)
if output.exists():
    raise RuntimeError('refusing to overwrite an ONNX graph')
model = onnx.load(args.model)
version = next(x.version for x in model.opset_import if x.domain in ('', 'ai.onnx'))
if version < 13:
    raise RuntimeError('per-channel Q/DQ requires ONNX opset 13 or newer')
ranges = json.loads(Path(args.ranges).read_text())['data']
weights = {x.name: x for x in model.graph.initializer}
targets = {
    '/model/encoder/fpn_blocks.1/cv1/conv_bn_fused/Conv',
    '/model/encoder/fpn_blocks.1/cv4/conv_bn_fused/Conv',
}
found = set()
new_nodes = []
for node in model.graph.node:
    if node.name not in targets:
        new_nodes.append(node)
        continue
    if node.name in found or node.op_type != 'Conv' or len(node.input) < 2:
        raise RuntimeError('unexpected selected convolution: ' + node.name)
    params = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    tensor = weights.get(node.input[1])
    if tensor is None or len(tensor.dims) != 4 or params.get('group', 1) != 1:
        raise RuntimeError('selected weights are not a standard constant convolution')
    data_range = ranges.get(node.input[0])
    if not data_range:
        raise RuntimeError('missing train-only activation range: ' + node.name)
    lo = float(data_range['lowest']['data'][0])
    hi = float(data_range['highest']['data'][0])
    activation_max = max(abs(lo), abs(hi))
    array = numpy_helper.to_array(tensor)
    channel_max = np.max(np.abs(array), axis=(1, 2, 3))
    if not math.isfinite(activation_max) or activation_max <= 0 or not np.isfinite(channel_max).all():
        raise RuntimeError('non-finite or empty quantization range: ' + node.name)
    scales = np.where(channel_max > 0, channel_max / 127.0, 1.0).astype(np.float32)
    prefix = 'ss_int8_fpn_%d' % len(found)
    for index, scale, zero, axis in [
        (0, np.asarray(activation_max / 127.0, dtype=np.float32), np.asarray(0, dtype=np.int8), None),
        (1, scales, np.zeros(scales.shape, dtype=np.int8), 0),
    ]:
        stem = '%s_input%d' % (prefix, index)
        scale_name, zero_name = stem + '_scale', stem + '_zero'
        q_name, dq_name = stem + '_q', stem + '_dq'
        model.graph.initializer.extend([numpy_helper.from_array(scale, name=scale_name),
                                        numpy_helper.from_array(zero, name=zero_name)])
        kwargs = {} if axis is None else {'axis': axis}
        new_nodes.append(helper.make_node('QuantizeLinear', [node.input[index], scale_name, zero_name],
                                          [q_name], name=stem + '_QuantizeLinear', **kwargs))
        new_nodes.append(helper.make_node('DequantizeLinear', [q_name, scale_name, zero_name],
                                          [dq_name], name=stem + '_DequantizeLinear', **kwargs))
        node.input[index] = dq_name
    new_nodes.append(node)
    found.add(node.name)
    print('selected convolution:', node.name, 'train activation max:', activation_max,
          'weight output channels:', len(scales), flush=True)
if found != targets:
    raise RuntimeError('missing target convolutions: ' + repr(sorted(targets - found)))
del model.graph.node[:]
model.graph.node.extend(new_nodes)
onnx.checker.check_model(model)
onnx.save(model, output)
print('Calibration: pre-recorded official training split, 256 images, seed 20261105')
print('ONNX checker passed:', output)
