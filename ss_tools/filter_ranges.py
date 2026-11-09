"""Restrict INT8 ranges so TensorRT can only reproduce a given engine's INT8 placement.

python filter_ranges.py RANGES.json QLIST.json                  keep the listed tensors only
python filter_ranges.py RANGES.json QLIST.json LAYERS.json ONNX  also keep the internal tensors of
    every fused layer of that engine with an INT8 input or output (fusion needs their ranges);
    boundary tensors that the engine kept in floating point get no range."""
import json, sys
r = json.load(open(sys.argv[1]))
keep = set(json.load(open(sys.argv[2]))["names"])
if len(sys.argv) > 4:
    import onnx
    info = json.load(open(sys.argv[3]))
    g = onnx.load(sys.argv[4], load_external_data=False).graph
    outs = {n.name: list(n.output) for n in g.node}
    for L in info["Layers"]:
        if not isinstance(L, dict):
            continue
        ios = L.get("Inputs", []) + L.get("Outputs", [])
        if not any("Int8" in str(io.get("Format/Datatype", "")) for io in ios):
            continue
        for part in L["Name"].split(" + "):
            for t in outs.get(part.strip(), []):
                keep.add(t)
kept = {k: v for k, v in r.items() if k in keep}
json.dump(kept, open(sys.argv[1], "w"))
print("ranges kept", len(kept), "of", len(r))
