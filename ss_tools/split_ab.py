"""Split the detector graph (after rewrite_value_view.py) into two graphs:
  A: images -> the three encoder maps + the selected top-k query vectors and anchors
  B: those tensors + sizes -> labels, boxes, scores   (decoder layers, heads, postprocessing)
The decoder layers are many tiny kernels whose time hardly depends on the batch size, so B can run
once for several A batches. Same computation, only regrouped.

python split_ab.py view.onnx A.onnx B.onnx      (run on the batch-8 export for A, on a batch-N export for B)"""
import sys, onnx, onnx.utils
from onnx import helper, TensorProto
src, a_out, b_out = sys.argv[1:4]
m = onnx.load(src); g = m.graph
prod = {o: n for n in g.node for o in n.output}
maps = [n.input[0] for n in g.node if n.name in ("/model/decoder/Reshape", "/model/decoder/Reshape_1", "/model/decoder/Reshape_2")]
assert len(maps) == 3, maps
gath = [n for n in g.node if n.op_type == "GatherElements" and n.name.startswith("/model/decoder/") and not n.name.startswith("/model/decoder/decoder/")]
cut = maps + [n.output[0] for n in gath]
print("cut tensors:", cut)
onnx.utils.extract_model(src, a_out, ["images"], cut, check_model=False)
onnx.utils.extract_model(src, b_out, cut + ["sizes"], ["labels", "boxes", "scores"], check_model=False)
# static shapes for B's inputs (from A's outputs after shape inference)
n_in = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
B_, N = n_in[0], n_in[2]
a = onnx.load(a_out); b = onnx.load(b_out)
Q = int(__import__("os").environ.get("SS_NUM_QUERIES", "150"))
gshape = {}
for n in gath:  # anchors [B, Q, 4] and query vectors [B, Q, 256]
    data = n.input[0]
    gshape[n.output[0]] = [B_, Q, 4] if "Tile" in data else [B_, Q, 256]
shapes = {maps[0]: [B_, 256, N // 8, N // 8], maps[1]: [B_, 256, N // 16, N // 16], maps[2]: [B_, 256, N // 32, N // 32]}
shapes.update(gshape)
for i in b.graph.input:
    if i.name in shapes:
        i.CopyFrom(helper.make_tensor_value_info(i.name, TensorProto.FLOAT, shapes[i.name]))
    else:
        dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
        print("  B input", i.name, dims, i.type.tensor_type.elem_type)
for o in a.graph.output:
    if o.name in shapes: o.CopyFrom(helper.make_tensor_value_info(o.name, TensorProto.FLOAT, shapes[o.name]))
    print("  A output", o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])
onnx.save(a, a_out); onnx.save(b, b_out)
print("A nodes %d, B nodes %d" % (len(a.graph.node), len(b.graph.node)))
