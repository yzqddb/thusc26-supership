"""Export the fused (deploy-mode) detector to ONNX with a uint8 image input.

The ``/255`` rescale and the cast live inside the graph, so the host only has to
hand over 19.7 MB of uint8 pixels per batch instead of 78 MB of float32.

Usage:
    python dev/trt_export_u8.py --size 512 --batch 16 --out /tmp/model_u8.onnx
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FusedU8(torch.nn.Module):
    def __init__(self, model, postprocessor):
        super().__init__()
        self.model = model
        self.postprocessor = postprocessor

    def forward(self, images, sizes):
        pixels = images.to(torch.float32).div(255.0)
        outputs = self.model(pixels)
        labels, boxes, scores = self.postprocessor(outputs, sizes)
        return labels, boxes, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/supership"))
    ap.add_argument("--config", default="configs/dfine/dfine_hgnetv2_s_supership.yml")
    ap.add_argument("--weights", default="weights/baseline.pth")
    ap.add_argument("--out", default="/tmp/model_u8.onnx")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from supership.fast_pipeline import build_runtime_fast

    cfg, model, post = build_runtime_fast(
        os.path.join(args.root, args.config), os.path.join(args.root, args.weights), args.device, size=args.size
    )
    net = FusedU8(model.deploy().eval(), post.deploy()).eval()
    images = torch.randint(
        0, 255, (args.batch, 3, args.size, args.size), dtype=torch.uint8, device=args.device
    )
    sizes = torch.full((args.batch, 2), args.size, dtype=torch.int64, device=args.device)
    with torch.inference_mode():
        ref = net(images, sizes)
        torch.onnx.export(
            net,
            (images, sizes),
            args.out,
            input_names=["images", "sizes"],
            output_names=["labels", "boxes", "scores"],
            opset_version=17,
            do_constant_folding=True,
        )
    print("exported", args.out, "ref shapes", [tuple(t.shape) for t in ref])


if __name__ == "__main__":
    main()
