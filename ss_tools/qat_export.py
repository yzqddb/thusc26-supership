"""Export the QAT model (qat.py checkpoint) to ONNX with QuantizeLinear/DequantizeLinear on the
quantised convolutions, same uint8 interface as trt_export_u8.py: python ss_tools/qat_export.py CKPT OUT.onnx [BATCH]"""
import os, sys, torch
sys.path.insert(0, "."); sys.path.insert(0, "ss_tools")
import qat


class FusedU8(torch.nn.Module):
    def __init__(self, model, postprocessor):
        super().__init__(); self.model = model; self.postprocessor = postprocessor

    def forward(self, images, sizes):
        pixels = images.to(torch.float32).div(255.0)
        labels, boxes, scores = self.postprocessor(self.model(pixels), sizes)
        return labels, boxes, scores


ckpt, out = sys.argv[1:3]
batch = int(sys.argv[3]) if len(sys.argv) > 3 else 8
torch.manual_seed(20261105)
model, post, _ = qat.build()
if os.environ.get("QFP"):  # qat_full checkpoint: plain floating-point graph (TensorRT calibrates it)
    import os as _os
    _st = torch.load(ckpt, map_location="cuda")["state"]; _own = model.state_dict()
    # decoder.anchors / valid_mask depend on the input size (SS_N): keep the ones built for this size
    _skip = [k for k in _st if k in _own and _st[k].shape != _own[k].shape]
    assert set(_skip) <= {"decoder.anchors", "decoder.valid_mask"}, _skip
    model.load_state_dict({k: v for k, v in _st.items() if k not in _skip}, strict=False)
    net = FusedU8(model.eval(), post).eval()
    images = torch.randint(0, 255, (batch, 3, qat.N, qat.N), dtype=torch.uint8, device="cuda")
    sizes = torch.full((batch, 2), qat.N, dtype=torch.int64, device="cuda")
    with torch.inference_mode():
        ref = net(images, sizes)
        torch.onnx.export(net, (images, sizes), out, input_names=["images", "sizes"], output_names=["labels", "boxes", "scores"],
                          opset_version=17, do_constant_folding=True)
    print("exported (fp)", out, [tuple(t.shape) for t in ref])
    sys.exit(0)
qs = qat.wrap(model)
state = torch.load(ckpt, map_location="cuda")["state"]
# a checkpoint trained with more quantised convs can be exported with fewer (QRULE): map conv.conv.* -> conv.*
keys = set(model.state_dict().keys())
fixed = {}
for k, v in state.items():
    if k in keys:
        fixed[k] = v; continue
    if k.endswith(".log_s") or k.endswith(".amax"):
        continue  # quantiser of a conv that this export keeps in floating point
    prefix, mid, param = k.rsplit(".", 2)
    assert mid == "conv" and prefix + "." + param in keys, k
    fixed[prefix + "." + param] = v
model.load_state_dict(fixed, strict=True)
import json, os
if os.environ.get("QRANGES"):
    # implicit INT8: plain floating-point graph + per-conv input ranges (|x| <= 127 * scale) for the builder
    qat.set_mode(qs, "fp")
    ranges = {}  # parameter name of the conv weight -> input amax; mapped to ONNX node names after export
    for name, mod in model.named_modules():
        if isinstance(mod, qat.QConv):
            ranges["model." + name + ".conv.weight"] = float(mod.log_s.exp() * 127)
else:
    qat.set_mode(qs, "export")
net = FusedU8(model.eval(), post).eval()
images = torch.randint(0, 255, (batch, 3, qat.N, qat.N), dtype=torch.uint8, device="cuda")
sizes = torch.full((batch, 2), qat.N, dtype=torch.int64, device="cuda")
with torch.inference_mode():
    ref = net(images, sizes)
    torch.onnx.export(net, (images, sizes), out, input_names=["images", "sizes"], output_names=["labels", "boxes", "scores"],
                      opset_version=17, do_constant_folding=True)
print("exported", out, [tuple(t.shape) for t in ref])

if os.environ.get("QRANGES"):
    import onnx
    m = onnx.load(out)
    by_weight = {n.input[1]: n.name for n in m.graph.node if n.op_type == "Conv"}
    missing = [k for k in ranges if k not in by_weight]
    assert not missing, missing[:3]
    json.dump({by_weight[k]: v for k, v in ranges.items()}, open(os.environ["QRANGES"], "w"), indent=0)
    print("ranges for", len(ranges), "convs ->", os.environ["QRANGES"])
