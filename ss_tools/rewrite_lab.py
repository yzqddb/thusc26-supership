"""Exact ONNX rewrites of the HGNetv2 learnable affine blocks (LAB) and of the stem padding.

1. Conv -> Relu -> Mul(scale) -> Add(bias) with a scalar scale > 0 is the same function as
   Conv(W * scale, B * scale + bias) -> Clip(min = bias): scale * relu(c) + bias = max(scale * c + bias, bias).
   The Clip output keeps the name of the Add output, so INT8 ranges of that tensor still apply.
2. Stem: Pad(0,1,0,1) feeding the 2x2 convolution and the 2x2 max-pool becomes end padding of the
   convolution and of the pool. The pool pads with -inf instead of 0, so its last row / column are
   clamped at 0 afterwards (Max with a constant map) to give exactly the zero-padded result.
   A Pad whose only consumer is a convolution is folded into that convolution's pads.

python rewrite_lab.py in.onnx out.onnx [ranges_in.json ranges_out.json]   (NO_LAB=1: padding only; NO_PAD=1: LAB only)"""
import json, os, sys
import numpy as np, onnx
from onnx import helper, numpy_helper, TensorProto

m = onnx.load(sys.argv[1]); g = m.graph
init = {i.name: i for i in g.initializer}
const = {}
for n in g.node:
    if n.op_type == "Constant":
        for a in n.attribute:
            if a.name == "value": const[n.output[0]] = numpy_helper.to_array(a.t)
def val(name):
    if name in init: return numpy_helper.to_array(init[name])
    return const.get(name)
def consumers():
    c = {}
    for n in g.node:
        for i in n.input: c.setdefault(i, []).append(n)
    return c
def attr(n, name, default=None):
    for a in n.attribute:
        if a.name == name: return helper.get_attribute_value(a)
    return default
def set_attr(n, name, value):
    for a in list(n.attribute):
        if a.name == name: n.attribute.remove(a)
    n.attribute.append(helper.make_attribute(name, value))
new_ranges = {}
def const_eval(name):
    """value of a tensor that depends on initializers / Constant nodes only"""
    import onnxruntime as ort
    prod_ = {o: n for n in g.node for o in n.output}
    need = [name]; picked = set(); seen = set()
    while need:
        t = need.pop()
        if t == "" or t in init or t in seen: continue
        seen.add(t)
        n = prod_.get(t)
        if n is None: raise ValueError("depends on graph input " + t)
        picked.add(id(n)); need.extend(n.input)
    order = [n for n in g.node if id(n) in picked]
    inits = {i: init[i] for n in order for i in n.input if i in init}
    sub = helper.make_graph(order, "const", [], [helper.make_empty_tensor_value_info(name)], initializer=list(inits.values()))
    mm = helper.make_model(sub, opset_imports=m.opset_import); mm.ir_version = m.ir_version
    return ort.InferenceSession(mm.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {})[0]

# ---- 1. LAB folding
cons = consumers(); prod = {o: n for n in g.node for o in n.output}
remove = []; folded = 0
for add in ([] if os.environ.get("NO_LAB") else list(g.node)):
    if add.op_type != "Add" or "/lab/" not in add.name: continue
    bias = [val(i) for i in add.input if val(i) is not None]
    mul = [prod[i] for i in add.input if val(i) is None and i in prod]
    if len(bias) != 1 or len(mul) != 1 or mul[0].op_type != "Mul" or bias[0].size != 1: continue
    mul = mul[0]
    scale = [val(i) for i in mul.input if val(i) is not None]
    relu = [prod[i] for i in mul.input if val(i) is None and i in prod]
    if len(scale) != 1 or scale[0].size != 1 or float(scale[0].ravel()[0]) <= 0 or len(relu) != 1 or relu[0].op_type != "Relu": continue
    relu = relu[0]; conv = prod.get(relu.input[0])
    if conv is None or conv.op_type != "Conv": continue
    if len(cons[conv.output[0]]) != 1 or len(cons[relu.output[0]]) != 1 or len(cons[mul.output[0]]) != 1: continue
    s = float(scale[0].ravel()[0]); b = float(bias[0].ravel()[0])
    w = numpy_helper.to_array(init[conv.input[1]]).astype(np.float64)
    b0 = numpy_helper.to_array(init[conv.input[2]]).astype(np.float64) if len(conv.input) > 2 else np.zeros(w.shape[0])
    wn, bn = conv.input[1] + "_lab", (conv.input[2] if len(conv.input) > 2 else conv.name + "_bias") + "_lab"
    g.initializer.append(numpy_helper.from_array((w * s).astype(np.float32), wn))
    g.initializer.append(numpy_helper.from_array((b0 * s + b).astype(np.float32), bn))
    del conv.input[1:]; conv.input.extend([wn, bn])
    mn = add.name + "_min"
    g.initializer.append(numpy_helper.from_array(np.array(b, dtype=np.float32), mn))
    clip = helper.make_node("Clip", [conv.output[0], mn], [add.output[0]], name=add.name.replace("/lab/Add", "/lab/Clip"))
    g.node.insert(list(g.node).index(add), clip)
    remove += [relu, mul, add]; folded += 1
for n in remove: g.node.remove(n)

# ---- 2. padding
SHAPES = {}
try:
    for vi in onnx.shape_inference.infer_shapes(onnx.load(sys.argv[1])).graph.value_info:
        SHAPES[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
except Exception as e:
    print("shape inference failed:", e)
cons = consumers(); prod = {o: n for n in g.node for o in n.output}
pads_done = 0
for pad in ([] if os.environ.get("NO_PAD") else list(g.node)):
    if pad.op_type != "Pad": continue
    p = val(pad.input[1]) if len(pad.input) > 1 else None
    if p is None and len(pad.input) > 1:  # pads computed by a chain of constant ops: evaluate that chain
        try:
            p = const_eval(pad.input[1])
        except Exception as e:
            print("cannot evaluate pads of", pad.name, e); p = None
    if p is None or len(p) != 8 or attr(pad, "mode", b"constant") not in (b"constant", "constant"): continue
    cv = val(pad.input[2]) if len(pad.input) > 2 and pad.input[2] else np.zeros(1)
    if cv is None or float(np.ravel(cv)[0]) != 0.0 or any(int(x) != 0 for x in (p[0], p[1], p[4], p[5])): continue
    top, left, bottom, right = int(p[2]), int(p[3]), int(p[6]), int(p[7])
    users = cons.get(pad.output[0], [])
    if not users or not all(u.op_type in ("Conv", "MaxPool") for u in users): continue
    ok = True
    for u in users:
        if any(int(x) != 0 for x in attr(u, "pads", [0, 0, 0, 0])): ok = False
        if u.op_type == "MaxPool" and (top or left or list(attr(u, "kernel_shape")) != [2, 2] or list(attr(u, "strides", [1, 1])) != [1, 1]): ok = False
    if not ok: continue
    src = pad.input[0]
    for u in users:
        u.input[0] = src
        set_attr(u, "pads", [top, left, bottom, right])
        if u.op_type == "MaxPool":
            set_attr(u, "ceil_mode", 0)
            # shape of the pooled map = shape of the pad input here (2x2, stride 1, one row/column of end padding)
            shp = SHAPES.get(u.output[0])
            if not shp or len(shp) != 4 or not all(shp[2:]):
                # the stem pool works on the stem1 output: half the input size (3x3, stride 2, padding 1)
                assert pad.name.startswith("/model/backbone/stem/"), pad.name
                n_in = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
                assert len(n_in) == 4 and n_in[2] % 2 == 0 and n_in[3] % 2 == 0, n_in
                shp = [n_in[0], 0, n_in[2] // 2, n_in[3] // 2]
            assert shp and bottom == 1 and right == 1, (shp, bottom, right)
            mask = np.full((1, 1, shp[2], shp[3]), -30000.0, dtype=np.float32)
            mask[:, :, -1, :] = 0.0; mask[:, :, :, -1] = 0.0
            mname = u.name + "_zero_pad_mask"
            g.initializer.append(numpy_helper.from_array(mask, mname))
            old = u.output[0]; raw = old + "_raw"
            u.output[0] = raw
            g.node.insert(list(g.node).index(u) + 1, helper.make_node("Max", [raw, mname], [old], name=u.name + "_zero_pad"))
            new_ranges[raw] = old
    g.node.remove(pad); pads_done += 1
onnx.checker.check_model(m)
onnx.save(m, sys.argv[2])
print("LAB blocks folded: %d, Pad nodes folded: %d" % (folded, pads_done))
if len(sys.argv) > 4:
    r = json.load(open(sys.argv[3]))
    for new, old in new_ranges.items():
        if old in r: r[new] = r[old]
    json.dump(r, open(sys.argv[4], "w"))
