"""Exact ONNX rewrites around Split -> Concat in the encoder's RepNCSPELAN4 blocks.

1. Concat([Split(x)[0], Split(x)[1], a, b]) -> Concat([x, a, b]) when the Concat lists every output
   of the Split, in order.
2. --widen: a convolution that reads Split output k (channels [lo, hi) of x) reads x itself with
   zero weights for the other input channels; the Split disappears when nothing else uses it.
   Same results (the added products are exact zeros), and x is then consumed by convolutions and
   the Concat only, so TensorRT can let its producer write straight into the Concat buffer.

python passthrough.py in.onnx out.onnx [--widen]"""
import sys
import numpy as np, onnx
from onnx import helper, numpy_helper
m = onnx.load(sys.argv[1]); g = m.graph
widen = "--widen" in sys.argv[3:]
init = {i.name: i for i in g.initializer}
def attr(n, name, default=None):
    for a in n.attribute:
        if a.name == name: return helper.get_attribute_value(a)
    return default
const = {}
for n in g.node:
    if n.op_type == "Constant":
        for a_ in n.attribute:
            if a_.name == "value": const[n.output[0]] = numpy_helper.to_array(a_.t)
split = {tuple(n.output): n for n in g.node if n.op_type == "Split" and n.name.startswith("/model/encoder/")}
done = 0
for n in g.node:
    if n.op_type != "Concat": continue
    ins = list(n.input)
    for outs, sp in split.items():
        k = len(outs)
        for i in range(len(ins) - k + 1):
            if tuple(ins[i:i + k]) == outs:
                ins[i:i + k] = [sp.input[0]]; done += 1
                break
    if ins != list(n.input):
        del n.input[:]; n.input.extend(ins)
widened = removed = 0
if widen:
    cons = {}
    for n in g.node:
        for i in n.input: cons.setdefault(i, []).append(n)
    for outs, sp in split.items():
        if attr(sp, "axis", 0) != 1: continue
        sizes = None
        if len(sp.input) > 1:
            if sp.input[1] in init: sizes = numpy_helper.to_array(init[sp.input[1]]).tolist()
            elif sp.input[1] in const: sizes = const[sp.input[1]].tolist()
        if sizes is None and attr(sp, "split") is not None: sizes = list(attr(sp, "split"))
        if sizes is None: continue
        total = int(sum(sizes)); lo = 0; ok = True
        for o, size in zip(outs, sizes):
            for u in cons.get(o, []):
                if u.op_type != "Conv" or u.input[0] != o or attr(u, "group", 1) != 1 or u.input[1] not in init:
                    ok = False
            lo += int(size)
        if not ok: continue
        lo = 0
        for o, size in zip(outs, sizes):
            for u in cons.get(o, []):
                w = numpy_helper.to_array(init[u.input[1]])
                assert w.shape[1] == size, (u.name, w.shape, size)
                wide = np.zeros((w.shape[0], total) + w.shape[2:], dtype=w.dtype)
                wide[:, lo:lo + int(size)] = w
                name = u.input[1] + "_wide"
                g.initializer.append(numpy_helper.from_array(wide, name))
                u.input[1] = name; u.input[0] = sp.input[0]; widened += 1
            lo += int(size)
        g.node.remove(sp); removed += 1
onnx.checker.check_model(m)
onnx.save(m, sys.argv[2])
print("passthrough concats rewritten: %d, convolutions widened: %d, splits removed: %d" % (done, widened, removed))
