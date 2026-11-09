#!/usr/bin/env python3
"""Feed the decoder's deformable sampling straight from the encoder feature maps.

D-FINE flattens the three encoder maps [B, 256, h, w] into memory [B, L, 256], reshapes it to
[B, L, heads, 32], permutes it to [B, heads, 32, L], slices each level and reshapes it to
[B*heads, 32, h, w] for sampling. That chain is the identity on each map: the sampling input of
level k is exactly Reshape(map_k, [B*heads, 32, h, w]), a free view. This rewrite replaces the
value inputs of every sampling node (GridSample or the fused plugin) by that view and drops the
dead permute/slice nodes, so the large [B, L, 256] -> [B, heads, 32, L] transpose disappears.
With --native (fused graphs only) the plugin nodes take the encoder maps themselves and use
plugin version 2, which reads [B, 256, h, w] (or its channel-last form) directly.
Usage: rewrite_value_view.py in.onnx out.onnx [--native]
"""
import collections
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

HEAD_DIM = 32
native = "--native" in sys.argv[3:]
src, dst = sys.argv[1:3]
m = onnx.load(src)
g = m.graph
nodes = list(g.node)
by_name = {n.name: n for n in nodes}
maps = []
for k, name in enumerate(["/model/decoder/Reshape", "/model/decoder/Reshape_1", "/model/decoder/Reshape_2"]):
    flat = by_name[name]
    tr = [n for n in nodes if flat.output[0] in n.input]
    assert len(tr) == 1 and tr[0].op_type == "Transpose" and list(tr[0].attribute[0].ints) == [0, 2, 1], name
    cat = by_name["/model/decoder/Concat_3"]
    assert list(cat.input)[k] == tr[0].output[0] and cat.attribute[0].i == 1
    maps.append(flat.input[0])
# memory goes directly into the head split + permute
dr = by_name["/model/decoder/decoder/Reshape"]
assert dr.input[0] == "/model/decoder/Concat_3_output_0"
dt = by_name["/model/decoder/decoder/Transpose"]
assert dt.input[0] == dr.output[0] and list(dt.attribute[0].ints) == [0, 2, 3, 1]
slices = ["/model/decoder/decoder/Slice", "/model/decoder/decoder/Slice_1", "/model/decoder/decoder/Slice_2"]
for s in slices:
    assert by_name[s].input[0] == dt.output[0]
layers = [l for l in range(16) if f"/model/decoder/decoder/layers.{l}/cross_attn/Reshape_3" in by_name]
assert layers == list(range(len(layers))) and layers, layers
shape_name = "ss_value_view_shape"
g.initializer.append(numpy_helper.from_array(np.array([-1, HEAD_DIM, 0, 0], dtype=np.int64), shape_name))
views = []
new_nodes = []
for k, x in enumerate(maps):
    v = f"ss_value_view_{k}"
    new_nodes.append(helper.make_node("Reshape", [x, shape_name], [v], name=f"ss_value_view_{k}", allowzero=0))
    views.append(v)
replaced = 0
for layer in layers:
    for k in range(3):
        old = by_name[f"/model/decoder/decoder/layers.{layer}/cross_attn/Reshape_{3 + k}"]
        assert old.input[0] == by_name[slices[k]].output[0], old.name
        for n in nodes:
            if n.op_type in ("GridSample", "SSDeformableSample"):
                for i, name in enumerate(n.input):
                    if name == old.output[0]:
                        if native:
                            assert n.op_type == "SSDeformableSample"
                            n.input[i] = maps[k]
                            for a in n.attribute:
                                if a.name == "plugin_version":
                                    a.s = b"2"
                        else:
                            n.input[i] = views[k]
                        replaced += 1
assert replaced == 3 * len(layers), replaced
# the remaining users of each slice only read its shape [B, heads, 32, L_k]; give them the same
# shape from a view of the map
HEADS = 8
g.initializer.append(numpy_helper.from_array(np.array([0, HEADS, HEAD_DIM, -1], dtype=np.int64), "ss_value_flat_shape"))
for k, x in enumerate(maps):
    out = by_name[slices[k]].output[0]
    old_views = {by_name[f"/model/decoder/decoder/layers.{l}/cross_attn/Reshape_{3 + k}"].name for l in layers}
    users = [n for n in nodes if out in n.input and n.name not in old_views]
    assert all(n.op_type == "Shape" for n in users), [n.op_type for n in users]
    v4 = f"ss_value_view4_{k}"  # [B, 256, h, w] -> [B, heads, 32, h*w], same shape as the slice
    new_nodes.append(helper.make_node("Reshape", [x, "ss_value_flat_shape"], [v4], name=v4, allowzero=0))
    for n in users:
        n.input[0] = v4
# insert the views right after the last map producer (keeps topological order)
producer = {o: i for i, n in enumerate(nodes) for o in n.output}
pos = max(producer[x] for x in maps) + 1
nodes = nodes[:pos] + new_nodes + nodes[pos:]
# dead-code elimination
outputs = {o.name for o in g.output}
while True:
    used = collections.Counter(i for n in nodes for i in n.input)
    keep = [n for n in nodes if any(o in outputs or used[o] for o in n.output)]
    if len(keep) == len(nodes):
        break
    nodes = keep
import os
if os.environ.get("SS_DEBUG"):
    cons = collections.defaultdict(list)
    for n in nodes:
        for i in n.input: cons[i].append(n)
    def down(t, d=0):
        for c in cons[t]:
            print("  " * d, c.op_type, c.name)
            if d < 6: [down(o, d + 1) for o in c.output]
    down(by_name[slices[0]].output[0])
assert all(by_name[s] not in nodes for s in slices) and dt not in nodes, "permute chain still alive"
del g.node[:]
g.node.extend(nodes)
alive = {o for n in nodes for o in n.output} | {i.name for i in g.input}
vi = [v for v in g.value_info if v.name in alive]
del g.value_info[:]
g.value_info.extend(vi)
used = {i for n in nodes for i in n.input}
inits = [i for i in g.initializer if i.name in used]
del g.initializer[:]
g.initializer.extend(inits)
onnx.save(m, dst)
print("value views:", replaced, "nodes:", len(nodes))
