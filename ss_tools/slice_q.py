"""Decoder graph B exported for Q queries, fed by an encoder part that selects QA >= Q (top-k, sorted by score):
B's two query inputs become [N, QA, *] and are sliced to the first Q (the top-Q of a sorted top-QA).
python slice_q.py B_in.onnx B_out.onnx QA"""
import sys, onnx
from onnx import helper, numpy_helper, TensorProto
import numpy as np
src, dst, QA = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = onnx.load(src); g = m.graph
done = 0
for inp in list(g.input):
    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    if not inp.name.startswith("/model/decoder/GatherElements"): continue
    Q = dims[1]; assert QA >= Q
    new_name = inp.name
    # rename the graph input, slice back to the original name
    for n in g.node:
        for i, x in enumerate(n.input):
            if x == inp.name: n.input[i] = inp.name + "_q"
    for n in g.node:
        pass
    sl = helper.make_node("Slice", [new_name, inp.name + "_st", inp.name + "_en", inp.name + "_ax"], [inp.name + "_q"], name=inp.name + "_slice")
    g.initializer.extend([numpy_helper.from_array(np.array([0], dtype=np.int64), inp.name + "_st"),
                          numpy_helper.from_array(np.array([Q], dtype=np.int64), inp.name + "_en"),
                          numpy_helper.from_array(np.array([1], dtype=np.int64), inp.name + "_ax")])
    g.node.insert(0, sl)
    inp.CopyFrom(helper.make_tensor_value_info(new_name, inp.type.tensor_type.elem_type, [dims[0], QA] + dims[2:]))
    done += 1
assert done == 2, done
onnx.save(m, dst); print("sliced", done, "inputs to the first queries of", QA)
