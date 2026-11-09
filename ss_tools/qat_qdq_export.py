"""Export a qat_qdq.py checkpoint to ONNX with Q/DQ exactly at the simulated points (scales
re-calibrated on the same training images): python ss_tools/qat_qdq_export.py CKPT OUT.onnx [BATCH]"""
import os, sys, torch
sys.path.insert(0, "."); sys.path.insert(0, "ss_tools")
os.environ.setdefault("SS_EVAL_IDX", "1"); os.environ.setdefault("SS_NUM_QUERIES", "150")
import qat, qat_qdq as Q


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
model.load_state_dict(torch.load(ckpt, map_location="cuda")["state"], strict=True)
Q.setup(model); Q.discover(model)
imgs, cal = Q.load_cal()
Q.calibrate(model, imgs, cal)
Q.ST["mode"] = "export"
net = FusedU8(model.eval(), post).eval()
images = torch.randint(0, 255, (batch, 3, qat.N, qat.N), dtype=torch.uint8, device="cuda")
sizes = torch.full((batch, 2), qat.N, dtype=torch.int64, device="cuda")
with torch.inference_mode():
    ref = net(images, sizes)
    torch.onnx.export(net, (images, sizes), out, input_names=["images", "sizes"], output_names=["labels", "boxes", "scores"],
                      opset_version=17, do_constant_folding=True)
print("exported (qdq)", out, "quantised tensors", len(Q.QSITES), [tuple(t.shape) for t in ref])
