"""Give the tensors joined by Concat / Split / Resize / MaxPool in the backbone and encoder one common
INT8 range (the largest of the group), so TensorRT does not have to requantise them at the join.

python tie_ranges.py model.onnx ranges.json out.json [Concat,Split,Resize,MaxPool]"""
import json, sys, onnx
m = onnx.load(sys.argv[1]); r = json.load(open(sys.argv[2]))
ops = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else {"Concat", "Split", "Resize", "MaxPool"}
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)
n_nodes = 0
for n in m.graph.node:
    if n.op_type in ops and (n.name.startswith("/model/backbone/") or n.name.startswith("/model/encoder/")):
        ts = [t for t in list(n.input) + list(n.output) if t in r]
        if len(ts) > 1:
            n_nodes += 1
            for t in ts[1:]: union(ts[0], t)
groups = {}
for t in parent: groups.setdefault(find(t), []).append(t)
changed = 0
for g in groups.values():
    a = max(r[t] for t in g)
    for t in g:
        if r[t] != a: changed += 1
        r[t] = a
json.dump(r, open(sys.argv[3], "w"))
json.dump([sorted(g) for g in groups.values()], open(sys.argv[3] + ".groups", "w"), indent=0)
print("join nodes %d, groups %d, tensors %d, ranges changed %d" % (n_nodes, len(groups), len(parent), changed))
for g in groups.values():
    print("  %2d tensors, ranges %s" % (len(g), " ".join("%.2f" % x for x in sorted(json.load(open(sys.argv[2]))[t] for t in g))))
