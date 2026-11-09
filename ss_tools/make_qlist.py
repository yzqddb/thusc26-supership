"""INT8 placement of a TensorRT engine (inspector JSON) -> quantisation list for qat_qdq.py QPLACE=list.
python ss_tools/make_qlist.py LAYERS.json OUT.json
tensors: [module path, ONNX op type, index of that type within the module call, output index]
convs:   module paths of the convolutions that run with INT8 input (their weights are quantised)"""
import json, re, sys
info = json.load(open(sys.argv[1]))


def module_path(scope):
    parts = [p for p in scope.split("/") if p][1:]  # drop "model"
    keep = [p for i, p in enumerate(parts) if not (i + 1 < len(parts) and parts[i + 1].startswith(p + "."))]
    return ".".join(keep)


def parse_tensor(name):
    m = re.match(r"^(/model/.*)/([A-Za-z]+)(?:_(\d+))?_output_(\d+)$", name)
    if not m:
        return None
    scope, typ, k, j = m.groups()
    return [module_path(scope), typ, int(k or 0), int(j)]


tensors, consumer, convs, skipped, names = [], [], set(), [], set()
seen = set()
for L in info["Layers"]:
    if not isinstance(L, dict):
        continue
    ios = L.get("Inputs", []) + L.get("Outputs", [])
    for io in ios:
        if "Int8" in str(io.get("Format/Datatype", "")) and io["Name"] not in seen:
            seen.add(io["Name"])
            t = parse_tensor(io["Name"])
            (tensors.append(t) if t else skipped.append(io["Name"]))
            if t: names.add(io["Name"])
    # a layer that turns a floating-point /model/ tensor into INT8 (reformat or Myelin quantise
    # kernel) quantises that tensor for its INT8 consumers only
    outs8 = any("Int8" in str(o.get("Format/Datatype", "")) for o in L.get("Outputs", []))
    if outs8:
        for i in L.get("Inputs", []):
            f = str(i.get("Format/Datatype", ""))
            if ("Half" in f or "Float" in f) and i["Name"].startswith("/model/"):
                t = parse_tensor(i["Name"])
                if t and t not in consumer:
                    consumer.append(t)
                if t: names.add(i["Name"])
    ins = L.get("Inputs", [])
    if L.get("LayerType") in ("CaskConvolution", "CaskJitConv") and ins and "Int8" in str(ins[0].get("Format/Datatype", "")):
        for part in L["Name"].split(" + "):
            if part.endswith("/Conv"):
                convs.add(module_path(part[: -len("/Conv")]))
json.dump({"tensors": tensors, "consumer": consumer, "convs": sorted(convs), "names": sorted(names)}, open(sys.argv[2], "w"), indent=0)
print("int8 tensors", len(tensors), "consumer-quantised", len(consumer), "int8 convs", len(convs),
      "unparsed (internal)", len([x for x in skipped if x.startswith("/model/")]))
