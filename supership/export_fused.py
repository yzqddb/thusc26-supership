"""Export the fused SuperShip detector (preprocess + RT-DETRv4-S + postprocess) to ONNX.

Inputs
  images : uint8 [B, 3, S, S]  RGB pixels at the decode resolution S
  sizes  : float32 [B, 2]      original (width, height) of every image
Outputs
  labels : int32  [B, 300]
  boxes  : float32 [B, 300, 4] xyxy in original image coordinates
  scores : float32 [B, 300]

Resize modes (S -> 640):
  none     : S must be 640, the CPU already produced the network input
  pil      : exact emulation of PIL's BILINEAR (antialiased) resample on uint8
             images in int32 fixed point (22 fractional bits, horizontal pass,
             uint8 rounding, vertical pass, uint8 rounding) - the baseline's
             torchvision.v2.Resize on a PIL image
  bilinear : plain (non-antialiased) bilinear interpolation (for upsampling)
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PRECISION_BITS = 32 - 8 - 2


def pil_bilinear_coeffs(in_size, out_size):
    """Integer coefficients exactly as PIL's precompute_coeffs + normalize_coeffs_8bpc."""
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 1.0 * filterscale
    ss = 1.0 / filterscale
    bounds = []
    weights = []
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = int(center - support + 0.5)
        if xmin < 0:
            xmin = 0
        xmax = int(center + support + 0.5)
        if xmax > in_size:
            xmax = in_size
        xmax -= xmin
        k = []
        ww = 0.0
        for x in range(xmax):
            t = (x + xmin - center + 0.5) * ss
            t = abs(t)
            w = 1.0 - t if t < 1.0 else 0.0
            k.append(w)
            ww += w
        k = [w / ww if ww != 0.0 else w for w in k]
        bounds.append((xmin, xmax))
        weights.append(k)
    taps = max(b[1] for b in bounds)
    index = np.zeros((out_size, taps), dtype=np.int64)
    kk = np.zeros((out_size, taps), dtype=np.int64)
    for xx, ((xmin, xmax), k) in enumerate(zip(bounds, weights)):
        for x in range(taps):
            if x < xmax:
                w = k[x]
                index[xx, x] = xmin + x
                kk[xx, x] = int(0.5 + w * (1 << PRECISION_BITS)) if w >= 0 else int(-0.5 + w * (1 << PRECISION_BITS))
            else:
                index[xx, x] = xmin  # weight 0
                kk[xx, x] = 0
    return index, kk


class PilResize(nn.Module):
    """uint8 [B,3,S,S] -> float [B,3,O,O] in 0..255, bit-exact PIL bilinear."""

    def __init__(self, in_size, out_size):
        super().__init__()
        index, kk = pil_bilinear_coeffs(in_size, out_size)
        self.taps = index.shape[1]
        for t in range(self.taps):
            self.register_buffer("idx%d" % t, torch.from_numpy(index[:, t].copy()))
            self.register_buffer("kk%d" % t, torch.from_numpy(kk[:, t].astype(np.int32)))
        self.out_size = out_size

    def _pass(self, x, dim):
        acc = None
        for t in range(self.taps):
            idx = getattr(self, "idx%d" % t)
            k = getattr(self, "kk%d" % t)
            g = torch.index_select(x, dim, idx)
            shape = [1, 1, 1, 1]
            shape[dim] = -1
            term = g * k.view(shape)
            acc = term if acc is None else acc + term
        acc = acc + (1 << (PRECISION_BITS - 1))
        acc = torch.div(acc, 1 << PRECISION_BITS, rounding_mode="floor")
        return torch.clamp(acc, 0, 255)

    def forward(self, x):
        x = x.to(torch.int32)  # no-op when the caller already cast
        x = self._pass(x, 3)  # horizontal first, like PIL
        x = self._pass(x, 2)
        return x.to(torch.float32)


def _fix(x):
    return int(x * (1 << 16) + 0.5)


class YuvToRgb(nn.Module):
    """Planar 4:2:0 YUV (tj3DecompressToYUV8, align 1) -> int32 RGB NCHW, bit-exact with
    libjpeg-turbo's h2v2 fancy upsampling + ycc_rgb_convert (ISLOW, default settings)."""

    def __init__(self, size):
        super().__init__()
        assert size % 16 == 0
        self.size = size
        x = np.arange(256) - 128
        one_half = 1 << 15
        self.register_buffer("cr_r", torch.tensor([(_fix(1.40200) * v + one_half) >> 16 for v in x], dtype=torch.int32))
        self.register_buffer("cb_b", torch.tensor([(_fix(1.77200) * v + one_half) >> 16 for v in x], dtype=torch.int32))
        self.register_buffer("cr_g", torch.tensor([-_fix(0.71414) * v for v in x], dtype=torch.int32))
        self.register_buffer("cb_g", torch.tensor([-_fix(0.34414) * v + one_half for v in x], dtype=torch.int32))

    @staticmethod
    def _up(c):
        # c: int32 [B, h, w] -> [B, 2h, 2w]
        prev = torch.cat([c[:, :1], c[:, :-1]], dim=1)
        nxt = torch.cat([c[:, 1:], c[:, -1:]], dim=1)
        even = c * 3 + prev
        odd = c * 3 + nxt
        b, h, w = c.shape
        col = torch.stack([even, odd], dim=2).reshape(b, 2 * h, w)
        left = torch.cat([col[:, :, :1], col[:, :, :-1]], dim=2)
        right = torch.cat([col[:, :, 1:], col[:, :, -1:]], dim=2)
        e = torch.div(col * 3 + left + 8, 16, rounding_mode="floor")
        o = torch.div(col * 3 + right + 7, 16, rounding_mode="floor")
        return torch.stack([e, o], dim=3).reshape(b, 2 * h, 2 * w)

    def forward(self, flat):
        n = self.size
        b = flat.shape[0]
        x = flat.to(torch.int32)
        y = x[:, : n * n].reshape(b, n, n)
        q = (n // 2) * (n // 2)
        u = x[:, n * n: n * n + q].reshape(b, n // 2, n // 2)
        v = x[:, n * n + q: n * n + 2 * q].reshape(b, n // 2, n // 2)
        cb = self._up(u)
        cr = self._up(v)
        r = y + self.cr_r[cr]
        # RIGHT_SHIFT(cb_g + cr_g, 16) is a floor; shift the operand positive first.
        g = y + torch.div(self.cb_g[cb] + self.cr_g[cr] + (256 << 16), 1 << 16, rounding_mode="floor") - 256
        bl = y + self.cb_b[cb]
        rgb = torch.stack([r, g, bl], dim=1)
        return torch.clamp(rgb, 0, 255)


class Fused(nn.Module):
    def __init__(self, model, postprocessor, in_size, resize, net_size=640, nhwc=True, topk=300):
        super().__init__()
        self.nhwc = nhwc
        postprocessor.num_top_queries = topk
        self.model = model
        self.postprocessor = postprocessor
        self.in_size = in_size
        self.resize = resize
        self.net_size = net_size
        self.pil = PilResize(in_size, net_size) if resize in ("pil", "yuvpil") else None
        self.yuv = YuvToRgb(in_size) if resize == "yuvpil" else None

    def forward(self, images, sizes):
        # TensorRT has no uint8 intermediates: cast first, then go NCHW.
        if self.resize == "yuvpil":
            x = self.pil(self.yuv(images)) * (1.0 / 255.0)
        elif self.resize == "pil":
            x = images.to(torch.int32)
            if self.nhwc:
                x = x.permute(0, 3, 1, 2)
            x = self.pil(x) * (1.0 / 255.0)
        else:
            x = images.to(torch.float32)
            if self.nhwc:
                x = x.permute(0, 3, 1, 2)
            x = x * (1.0 / 255.0)
            if self.resize == "bilinear":
                x = F.interpolate(x, size=(self.net_size, self.net_size), mode="bilinear", align_corners=False)
        out = self.model(x)
        logits = out["pred_logits"].float()
        boxes = out["pred_boxes"].float()
        labels, boxes, scores = self.postprocessor({"pred_logits": logits, "pred_boxes": boxes}, sizes)
        return labels.to(torch.int32), boxes, scores


def build(config, weights, net_size=640):
    from supership.fast_pipeline import build_runtime_fast

    cfg, model, post = build_runtime_fast(config, weights, "cpu", size=net_size)
    model = model.deploy()
    post = post.deploy()
    return model, post


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dfine/dfine_hgnetv2_s_supership.yml")
    p.add_argument("--weights", default="weights/baseline.pth")
    p.add_argument("--in-size", type=int, default=640)
    p.add_argument("--resize", choices=("none", "pil", "bilinear", "yuvpil"), default="none")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--out", required=True)
    p.add_argument("--nchw", action="store_true", help="NCHW input instead of NHWC")
    p.add_argument("--net-size", type=int, default=640, help="network input edge (eval_spatial_size)")
    p.add_argument("--queries", type=int, default=0, help="decoder queries selected from the encoder (default 300)")
    p.add_argument("--topk", type=int, default=300)
    p.add_argument("--check-jpeg", default="", help="directory of JPEGs for the YUV emulation check")
    p.add_argument("--check-count", type=int, default=20)
    p.add_argument("--check", action="store_true", help="compare the PIL emulation against PIL")
    args = p.parse_args()

    if args.resize == "none" and args.in_size != args.net_size:
        raise SystemExit("--resize none needs --in-size == --net-size")

    if args.queries:
        os.environ["SS_NUM_QUERIES"] = str(args.queries)
    model, post = build(args.config, args.weights, net_size=args.net_size)
    fused = Fused(model, post, args.in_size, args.resize, net_size=args.net_size, nhwc=not args.nchw,
                  topk=args.topk).eval()

    if args.check and args.resize == "yuvpil" and args.check_jpeg:
        sys.path.insert(0, os.path.join(os.getcwd(), "supership"))
        import ctypes
        from supership.ship_pipeline import load_decoder

        dec = load_decoder()
        dec.ss_decode_yuv.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t] + [ctypes.POINTER(ctypes.c_int)] * 3
        W, H, S = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        bad = total = 0
        files = sorted(os.listdir(args.check_jpeg))[: args.check_count]
        for f in files:
            blob = np.fromfile(os.path.join(args.check_jpeg, f), dtype=np.uint8)
            yuv = np.empty(args.in_size * args.in_size * 3 // 2, dtype=np.uint8)
            rgb = np.empty(args.in_size * args.in_size * 3, dtype=np.uint8)
            assert dec.ss_decode_yuv(blob.ctypes.data, blob.size, yuv.ctypes.data, yuv.size, ctypes.byref(W), ctypes.byref(H), ctypes.byref(S)) == 0
            assert dec.ss_decode_rgb(blob.ctypes.data, blob.size, 1, 1, rgb.ctypes.data, rgb.size, ctypes.byref(W), ctypes.byref(H)) == 0
            got = fused.yuv(torch.from_numpy(yuv)[None])[0].permute(1, 2, 0).numpy().astype(np.uint8)
            ref = rgb.reshape(args.in_size, args.in_size, 3)
            bad += int((got != ref).sum())
            total += ref.size
        print("yuv emulation: %d / %d mismatching values over %d images" % (bad, total, len(files)), flush=True)
    if args.check and args.resize == "pil":
        from PIL import Image

        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (args.in_size, args.in_size, 3), dtype=np.uint8)
        ref = np.asarray(Image.fromarray(img).resize((640, 640), Image.BILINEAR))
        got = fused.pil(torch.from_numpy(img).permute(2, 0, 1)[None].to(torch.int32)).to(torch.uint8)[0].permute(1, 2, 0).numpy()
        diff = np.abs(ref.astype(int) - got.astype(int))
        print("pil emulation: max diff %d, mismatches %d / %d" % (diff.max(), (diff > 0).sum(), diff.size), flush=True)

    shape = (args.batch, 3, args.in_size, args.in_size) if args.nchw else (args.batch, args.in_size, args.in_size, 3)
    if args.resize == "yuvpil":
        shape = (args.batch, args.in_size * args.in_size * 3 // 2)
    images = torch.randint(0, 256, shape, dtype=torch.uint8)
    sizes = torch.full((args.batch, 2), 1024.0)
    with torch.no_grad():
        fused(images, sizes)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    final = args.out
    args.out = final + ".tmp%d" % os.getpid()
    torch.onnx.export(
        fused,
        (images, sizes),
        args.out,
        input_names=["images", "sizes"],
        output_names=["labels", "boxes", "scores"],
        opset_version=args.opset,
        do_constant_folding=True,
    )
    import onnx

    m = onnx.load(args.out)
    try:
        import onnxsim

        m2, ok = onnxsim.simplify(m)
        if ok:
            m = m2
            onnx.save(m, args.out)
    except Exception as exc:
        print("onnxsim skipped: %s" % exc, flush=True)
    os.replace(args.out, final)
    print("exported %s (%d nodes)" % (final, len(m.graph.node)), flush=True)


if __name__ == "__main__":
    main()
