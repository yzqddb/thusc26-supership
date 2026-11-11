"""Encoder-part (A) ONNX: replace the query-selection gathers with direct batched gathers.

D-FINE's export builds index tensors at run time for the two GatherElements after TopK:
anchors [1,L,4] -> Expand/Tile to [B,L,4], indices Unsqueeze/Expand/Tile to [B,K,4] / [B,K,256].
The same values come from Gather(anchors[0], topk_idx) and GatherND(features, topk_idx[...,None], batch_dims=1).
Nodes that only fed those index/shape chains are removed. Outputs keep their names.

usage: python rewrite_gather_tail.py IN.onnx OUT.onnx
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
init = {i.name: i for i in g.initializer}
nodes = {n.name: n for n in g.node}

topk = nodes["/model/decoder/TopK"]
ge_anchor = nodes["/model/decoder/GatherElements"]
ge_feat = nodes["/model/decoder/GatherElements_1"]
idx = topk.output[1]
ln = ge_feat.input[0]

anch = numpy_helper.to_array(init["model.decoder.anchors"])
assert anch.shape[0] == 1 and anch.ndim == 3, anch.shape
g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(anch[0]), "ss_tail/anchors2d"))
g.initializer.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), "ss_tail/axis_last"))

new = [
    helper.make_node("Gather", ["ss_tail/anchors2d", idx], [ge_anchor.output[0]], name="/ss_tail/gather_anchors", axis=0),
    helper.make_node("Unsqueeze", [idx, "ss_tail/axis_last"], ["ss_tail/idx3"], name="/ss_tail/idx_unsq"),
    helper.make_node("GatherND", [ln, "ss_tail/idx3"], [ge_feat.output[0]], name="/ss_tail/gather_feat", batch_dims=1),
]
kept = [n for n in g.node if n.name not in (ge_anchor.name, ge_feat.name)]
# insert right after TopK so the node list stays topologically sorted
pos = next(i for i, n in enumerate(kept) if n.name == topk.name) + 1
kept[pos:pos] = new

# dead-node sweep from the graph outputs
need = {o.name for o in g.output}
live = []
for n in reversed(kept):
    if any(o in need for o in n.output):
        live.append(n)
        need.update(i for i in n.input if i)
live.reverse()
del g.node[:]
g.node.extend(live)
used = {i for n in g.node for i in n.input}
keep_init = [i for i in g.initializer if i.name in used]
del g.initializer[:]
g.initializer.extend(keep_init)
onnx.checker.check_model(m)
onnx.save(m, dst)
print(f"nodes {len(kept) + 2 - len(new)} -> {len(live)}")
