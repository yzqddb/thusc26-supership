#!/usr/bin/env python3
"""Query selection: project the encoder maps with a 1x1 convolution before they are laid out as tokens.

D-FINE computes enc_output = LayerNorm(Linear(mask * tokens)) on memory [B, L, 256] built by flattening and
transposing the three encoder maps. The Linear is applied here to each [B, 256, h, w] map as a 1x1 convolution
(no bias); its channel-last result is the token layout, so the maps themselves no longer have to be transposed.
mask * (x W) + b equals (mask * x) W + b because the mask is 0 or 1 per token. LayerNorm, score head, top-k and
the gathers are unchanged. Usage: rewrite_qsel4.py in.onnx out.onnx"""
import collections, sys
import numpy as np, onnx
from onnx import helper, numpy_helper
src, dst = sys.argv[1:3]
m = onnx.load(src); g = m.graph
nodes = list(g.node); by = {n.name: n for n in nodes}
init = {i.name: i for i in g.initializer}
const = {}
for n in nodes:
    if n.op_type == "Constant":
        for a in n.attribute:
            if a.name == "value": const[n.output[0]] = numpy_helper.to_array(a.t)
def val(name): return numpy_helper.to_array(init[name]) if name in init else const.get(name)
P = "/model/decoder/"; E = "/model/encoder/qsel/"
flats = [by[P + "Reshape" + s] for s in ("", "_1", "_2")]
maps = [f.input[0] for f in flats]
cat = by[P + "Concat_3"]; mul = by[P + "Mul"]; mm = by[P + "enc_output/proj/MatMul"]; add = by[P + "enc_output/proj/Add"]
assert cat.output[0] in mul.input and mm.input[0] == mul.output[0] and mm.output[0] in add.input
W = val(mm.input[1]); C = W.shape[0]; assert W.shape == (C, C)
mask = [val(i) for i in mul.input if i != cat.output[0]][0]
assert set(np.unique(mask)) <= {0.0, 1.0}
new = []
def add_init(name, arr): g.initializer.append(numpy_helper.from_array(arr, name)); return name
def node(op, ins, out, **kw): new.append(helper.make_node(op, ins, [out], name=out, **kw)); return out
wc = add_init(E + "proj_w", np.ascontiguousarray(W.T.reshape(C, C, 1, 1)).astype(np.float32))
sh = add_init(P + "qsel/shape_tok", np.array([0, -1, C], dtype=np.int64))
toks = []
for k, x in enumerate(maps):
    c = node("Conv", [x, wc], E + "l%d/proj" % k, kernel_shape=[1, 1])
    t = node("Transpose", [c], P + "qsel/l%d/cl" % k, perm=[0, 2, 3, 1])
    toks.append(node("Reshape", [t, sh], P + "qsel/l%d/tok" % k))
proj = node("Concat", toks, P + "qsel/proj_tok", axis=1)          # [B, L, C] = tokens x W
# mask * (x W) + b
for i, name in enumerate(mul.input):
    if name == cat.output[0]: mul.input[i] = proj
for i, name in enumerate(add.input):
    if name == mm.output[0]: add.input[i] = mul.output[0]
nodes.remove(mm)
nodes = nodes + new
produced = {i.name for i in g.input} | {i.name for i in g.initializer}
order = []; pending = list(nodes)
while pending:
    rest = []
    for n in pending:
        if all((i == "" or i in produced) for i in n.input): order.append(n); produced.update(n.output)
        else: rest.append(n)
    assert len(rest) < len(pending), "cycle or missing input: %s" % rest[0].name
    pending = rest
nodes = order
outputs = {o.name for o in g.output}
while True:
    used = collections.Counter(i for n in nodes for i in n.input)
    keep = [n for n in nodes if any(o in outputs or used[o] for o in n.output)]
    if len(keep) == len(nodes): break
    nodes = keep
del g.node[:]; g.node.extend(nodes)
alive = {o for n in nodes for o in n.output} | {i.name for i in g.input}
vi = [v for v in g.value_info if v.name in alive]
del g.value_info[:]; g.value_info.extend(vi)
used = {i for n in nodes for i in n.input}
inits = [i for i in g.initializer if i.name in used]
del g.initializer[:]; g.initializer.extend(inits)
onnx.save(m, dst)
print("query projection on maps: token memory still used elsewhere: %s, nodes %d" % (cat in nodes, len(nodes)))
