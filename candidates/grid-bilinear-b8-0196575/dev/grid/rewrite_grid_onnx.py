#!/usr/bin/env python3
"""Replace supported GridSample nodes with the equivalent generic plugin."""
import pathlib
import sys
import onnx
from onnx import helper

source, output = map(pathlib.Path, sys.argv[1:])
if output.exists():
    raise RuntimeError('refusing to overwrite ONNX graph')
model = onnx.load(source)
count = 0
for node in model.graph.node:
    if node.op_type != 'GridSample' or node.domain not in ('', 'ai.onnx'):
        continue
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    if attrs != {'align_corners': 0, 'mode': b'bilinear', 'padding_mode': b'zeros'}:
        raise RuntimeError(f'unsupported GridSample attributes on {node.name}: {attrs}')
    if len(node.input) != 2 or len(node.output) != 1:
        raise RuntimeError('unexpected GridSample input/output count')
    node.op_type = 'SSGridSample'
    node.domain = 'supership'
    del node.attribute[:]
    node.attribute.extend([helper.make_attribute('plugin_version', '1'),
                           helper.make_attribute('plugin_namespace', '')])
    count += 1
if count != 9:
    raise RuntimeError(f'expected 9 generic sampling nodes, found {count}')
if not any(item.domain == 'supership' for item in model.opset_import):
    model.opset_import.append(helper.make_opsetid('supership', 1))
onnx.checker.check_model(model)
onnx.save(model, output)
print('rewritten_grid_sample_nodes:', count)
print('onnx_check: PASS')
