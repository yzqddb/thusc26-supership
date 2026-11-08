"""Structured pruning of the encoder FPN/PAN RepNCSPELAN4 blocks of the baseline checkpoint.

For each block, the 2*k output channels of cv1 with the largest |BN gamma| are kept (k per half,
because cv1's output is split in two halves: the first goes straight into cv4, the second feeds
cv2). The matching input channels of cv2 (both CSP 1x1 convs) and cv4 are sliced accordingly.
All other weights are copied unchanged. Output: a checkpoint for HybridEncoder.elan_c3 = 2*k.
"""
import argparse
import os
import sys

sys.path.insert(0, ".")
import torch
from engine.core import YAMLConfig


def build(config, c3):
    cfg = YAMLConfig(config)
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    if c3:
        cfg.yaml_cfg["HybridEncoder"]["elan_c3"] = c3
    return cfg.model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dfine/dfine_hgnetv2_s_supership.yml")
    ap.add_argument("--weights", default="weights/baseline.pth")
    ap.add_argument("--c3", type=int, required=True, help="new cv1 width (even), original 512")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    state = torch.load(args.weights, map_location="cpu")
    sd = state["ema"]["module"] if "ema" in state and "module" in state.get("ema", {}) else state["model"]
    src = build(args.config, None)
    src.load_state_dict(sd, strict=True)
    dst = build(args.config, args.c3)
    dsd = dst.state_dict()
    new = {}
    k = args.c3 // 2
    blocks = [("encoder.fpn_blocks.%d" % i) for i in range(len(src.encoder.fpn_blocks))] + \
             [("encoder.pan_blocks.%d" % i) for i in range(len(src.encoder.pan_blocks))]
    handled = set()
    for b in blocks:
        blk = dict(src.named_modules())[b]
        half = blk.cv1.conv.out_channels // 2
        gamma = blk.cv1.norm.weight.detach().abs()
        ia = torch.argsort(gamma[:half], descending=True)[:k].sort().values
        ib = torch.argsort(gamma[half:], descending=True)[:k].sort().values + half
        keep = torch.cat([ia, ib])
        # cv1: output channels
        for name in ("conv.weight", "norm.weight", "norm.bias", "norm.running_mean", "norm.running_var"):
            key = "%s.cv1.%s" % (b, name)
            new[key] = sd[key][keep].clone(); handled.add(key)
        # cv2[0] (CSPLayer) conv1/conv2: input channels from the second half
        for conv in ("conv1", "conv2"):
            key = "%s.cv2.0.%s.conv.weight" % (b, conv)
            new[key] = sd[key][:, ib - half].clone(); handled.add(key)
        # cv4: inputs = [half A (k), half B (k), cv2 out, cv3 out]
        key = "%s.cv4.conv.weight" % b
        w = sd[key]
        rest = torch.arange(2 * half, w.shape[1])
        new[key] = torch.cat([w[:, ia], w[:, ib], w[:, rest]], dim=1).clone(); handled.add(key)
    for key, v in sd.items():
        if key in handled:
            continue
        new[key] = v
    missing = [k2 for k2 in dsd if k2 not in new]
    bad = [k2 for k2 in dsd if k2 in new and tuple(dsd[k2].shape) != tuple(new[k2].shape)]
    if missing or bad:
        raise SystemExit("shape mismatch: missing %s bad %s" % (missing[:5], bad[:5]))
    dst.load_state_dict(new, strict=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"model": new}, args.out)
    print("pruned checkpoint written:", args.out, "elan_c3 =", args.c3)


if __name__ == "__main__":
    main()
