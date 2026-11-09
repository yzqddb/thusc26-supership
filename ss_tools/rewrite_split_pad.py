#!/usr/bin/env python3
"""Remove data-movement nodes from the exported graph without changing the computation.

1. Encoder ELAN blocks compute SiLU(Conv_512(x)) and split the result into two 256-channel halves;
   TensorRT materialises both halves as copies. Each half is produced instead by its own
   256-channel convolution (the original weights/bias rows) followed by the same SiLU.
2. HGNetv2 stem: F.pad(x, (0, 1, 0, 1)) followed by a 2x2 convolution is the convolution with
   pads (0, 0, 1, 1); the pad is folded into every convolution that consumes it (it stays for the
   max-pool, whose window semantics differ).
Usage: rewrite_split_pad.py in.onnx out.onnx
"""
import collections
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1:3]
m = onnx.load(src)
g = m.graph
nodes = list(g.node)
inits = {i.name: i for i in g.initializer}
prod = {o: n for n in nodes for o in n.output}
cons = collections.defaultdict(list)
for n in nodes:
    for i in n.input:
        cons[i].append(n)


def const(name):
    if name in inits:
        return numpy_helper.to_array(inits[name])
    p = prod.get(name)
    if p is not None and p.op_type == "Constant":
        return numpy_helper.to_array(p.attribute[0].t)
    return None


def attrs(n):
    return {a.name: helper.get_attribute_value(a) for a in n.attribute}


remove, add_after = set(), {}
splits = 0
for sp in nodes:
    if sp.op_type != "Split" or "/model/encoder/" not in sp.name:
        continue
    sizes = const(sp.input[1]) if len(sp.input) > 1 else None
    if attrs(sp).get("axis") != 1 or sizes is None or len(sizes) != 2 or sizes[0] != sizes[1]:
        continue
    mul = prod[sp.input[0]]
    assert mul.op_type == "Mul" and len(cons[mul.output[0]]) == 1, sp.name
    conv_out = [i for i in mul.input if prod.get(i) is not None and prod[i].op_type == "Conv"]
    sig = [prod[i] for i in mul.input if prod.get(i) is not None and prod[i].op_type == "Sigmoid"]
    assert len(conv_out) == 1 and len(sig) == 1 and sig[0].input[0] == conv_out[0], sp.name
    conv = prod[conv_out[0]]
    assert sorted(c.name for c in cons[conv.output[0]]) == sorted([mul.name, sig[0].name]), sp.name
    W, B = const(conv.input[1]), const(conv.input[2])
    half = int(sizes[0])
    assert W.shape[0] == 2 * half and B.shape[0] == 2 * half
    new = []
    for k in range(2):
        tag = f"{conv.name}_half{k}"
        w = numpy_helper.from_array(np.ascontiguousarray(W[k * half:(k + 1) * half]), tag + "_W")
        b = numpy_helper.from_array(np.ascontiguousarray(B[k * half:(k + 1) * half]), tag + "_B")
        g.initializer.extend([w, b])
        c = helper.make_node("Conv", [conv.input[0], w.name, b.name], [tag + "_out"], name=tag)
        c.attribute.extend(conv.attribute)
        s = helper.make_node("Sigmoid", [tag + "_out"], [tag + "_sig"], name=tag + "_Sigmoid")
        mm = helper.make_node("Mul", [tag + "_out", tag + "_sig"], [sp.output[k]], name=tag + "_Mul")
        new += [c, s, mm]
    remove.update([conv.name, sig[0].name, mul.name, sp.name])
    add_after[sp.name] = new
    splits += 1

pads = 0
for pd in nodes:
    if pd.op_type != "Pad" or "/model/backbone/stem/" not in pd.name:
        continue
    users = cons[pd.output[0]]
    convs = [c for c in users if c.op_type == "Conv"]
    if not convs:
        continue
    for c in convs:
        a = attrs(c)
        assert a.get("pads", [0, 0, 0, 0]) == [0, 0, 0, 0] and a.get("auto_pad", b"NOTSET") in (b"NOTSET", "NOTSET"), c.name
        c.input[0] = pd.input[0]
        for x in list(c.attribute):
            if x.name == "pads":
                c.attribute.remove(x)
        c.attribute.extend([helper.make_attribute("pads", [0, 0, 1, 1])])
        pads += 1
    if len(convs) == len(users):
        remove.add(pd.name)

out = []
for n in nodes:
    if n.name in add_after:
        out += add_after[n.name]
    if n.name not in remove:
        out.append(n)
# topological order: the new convolutions sit where the split was, after their input
del g.node[:]
g.node.extend(out)
# dead code (pad-value computations etc.)
outputs = {o.name for o in g.output}
nodes = list(g.node)
while True:
    used = collections.Counter(i for n in nodes for i in n.input)
    keep = [n for n in nodes if any(o in outputs or used[o] for o in n.output)]
    if len(keep) == len(nodes):
        break
    nodes = keep
del g.node[:]
g.node.extend(nodes)
used = {i for n in nodes for i in n.input}
keep_i = [i for i in g.initializer if i.name in used]
del g.initializer[:]
g.initializer.extend(keep_i)
alive = {o for n in nodes for o in n.output}
vi = [v for v in g.value_info if v.name in alive]
del g.value_info[:]
g.value_info.extend(vi)
onnx.save(m, dst)
print("split convs:", splits, "folded pads:", pads, "nodes:", len(nodes))
