#!/usr/bin/env python3
"""Fuse validated three-level GridSample + weighted sum patterns in ONNX."""
import collections
import pathlib
import sys
import onnx
from onnx import helper, numpy_helper

source, output = map(pathlib.Path, sys.argv[1:])
if output.exists():
    raise RuntimeError('refusing to overwrite ONNX graph')
model = onnx.load(source)
nodes = list(model.graph.node)
producer = {name: i for i, node in enumerate(nodes) for name in node.output if name}
consumers = collections.defaultdict(list)
for i, node in enumerate(nodes):
    for name in node.input:
        if name:
            consumers[name].append(i)

remove, replace, removed_values = set(), {}, set()
for concat_index, concat in enumerate(nodes):
    if concat.op_type != 'Concat' or len(concat.input) != 3:
        continue
    sample_indices = [producer.get(name) for name in concat.input]
    if any(index is None or nodes[index].op_type != 'GridSample' for index in sample_indices):
        continue
    if {a.name: helper.get_attribute_value(a) for a in concat.attribute} != {'axis': -1}:
        raise RuntimeError('unsupported sampling concatenation axis')
    samples = [nodes[i] for i in sample_indices]
    for sample in samples:
        attrs = {a.name: helper.get_attribute_value(a) for a in sample.attribute}
        if attrs != {'align_corners': 0, 'mode': b'bilinear', 'padding_mode': b'zeros'}:
            raise RuntimeError('unsupported sampling semantics')
        if len(sample.input) != 2 or len(sample.output) != 1 or consumers[sample.output[0]] != [concat_index]:
            raise RuntimeError('sampling output has unexpected consumers')
    concat_users = consumers[concat.output[0]]
    if len(concat_users) != 1 or nodes[concat_users[0]].op_type != 'Mul':
        raise RuntimeError('sampling concatenation must feed one multiplication')
    mul_index = concat_users[0]
    mul = nodes[mul_index]
    other = [name for name in mul.input if name != concat.output[0]]
    if len(other) != 1 or len(mul.output) != 1:
        raise RuntimeError('unexpected sampling weight multiplication')
    reduce_users = consumers[mul.output[0]]
    if len(reduce_users) != 1 or nodes[reduce_users[0]].op_type != 'ReduceSum':
        raise RuntimeError('weighted samples must feed one reduction')
    reduce_index = reduce_users[0]
    reduction = nodes[reduce_index]
    attrs = {a.name: helper.get_attribute_value(a) for a in reduction.attribute}
    if attrs != {'keepdims': 0} or len(reduction.input) != 2 or len(reduction.output) != 1:
        raise RuntimeError('unsupported reduction form')
    axis_index = producer.get(reduction.input[1])
    if axis_index is None or nodes[axis_index].op_type != 'Constant':
        raise RuntimeError('missing constant reduction axis')
    axis_attrs = {a.name: helper.get_attribute_value(a) for a in nodes[axis_index].attribute}
    if 'value' not in axis_attrs or numpy_helper.to_array(axis_attrs['value']).reshape(-1).tolist() != [-1]:
        raise RuntimeError('reduction is not over the point axis')
    inputs = [name for sample in samples for name in sample.input] + other
    fused = helper.make_node('SSDeformableSample', inputs, list(reduction.output),
                             name=concat.name + '_fused', domain='supership',
                             plugin_version='1', plugin_namespace='')
    group = set(sample_indices + [concat_index, mul_index, reduce_index])
    if remove.intersection(group):
        raise RuntimeError('overlapping fusion patterns')
    remove.update(group)
    replace[reduce_index] = fused
    for index in sample_indices + [concat_index, mul_index]:
        removed_values.update(nodes[index].output)

# one pattern (three GridSample nodes) per decoder layer that is kept for inference
if not replace or sum(node.op_type == 'GridSample' for node in nodes) != 3 * len(replace):
    raise RuntimeError(f'expected one fusion pattern per three GridSample nodes, found {len(replace)}')
new_nodes = []
for i, node in enumerate(nodes):
    if i in replace:
        new_nodes.append(replace[i])
    elif i not in remove:
        new_nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(new_nodes)
retained_info = [item for item in model.graph.value_info if item.name not in removed_values]
del model.graph.value_info[:]
model.graph.value_info.extend(retained_info)
if not any(item.domain == 'supership' for item in model.opset_import):
    model.opset_import.append(helper.make_opsetid('supership', 1))
onnx.checker.check_model(model)
onnx.save(model, output)
print('fused_sampling_patterns:', len(replace))
print('onnx_check: PASS')
