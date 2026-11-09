"""INT8 QAT for TensorRT implicit quantisation of the whole backbone + encoder (except the AIFI
attention): fake-quantises every conv input and the output of every conv/block module with fixed
per-tensor scales from max calibration in floating point (as TensorRT's min/max calibrator does),
weights per output channel; scales are re-calibrated periodically while the weights adapt.
Training: distillation of the encoder outputs from the FP model on training images (no labels).

python ss_tools/qat_full.py OUT.pth [EPOCHS] [LR]
"""
import copy, os, random, sys, time, types
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from multiprocessing import Pool
sys.path.insert(0, "."); sys.path.insert(0, "ss_tools")
os.environ.setdefault("SS_EVAL_IDX", "1"); os.environ.setdefault("SS_NUM_QUERIES", "150")
import qat

OUT_TYPES = {"ConvBNAct", "LightConvBNAct", "MaxPool2d", "HG_Block", "HG_Stage", "StemBlock",
             "ConvNormLayer_fuse", "VGGBlock", "CSPLayer", "RepNCSPELAN4", "SCDown"}
STATE = {"mode": "fp"}  # fp | calib | q


def fq(x, amax):
    s = (amax / 127.0).clamp(min=1e-8)
    y = torch.maximum(torch.minimum(x, 127 * s), -128 * s)
    return y + ((y / s).round() * s - y).detach()


class Obs(nn.Module):
    def __init__(self, dev):
        super().__init__(); self.register_buffer("amax", torch.zeros((), device=dev))

    def __call__(self, x):
        if not torch.is_tensor(x) or not x.is_floating_point():
            return x
        if STATE["mode"] == "calib":
            self.amax = torch.maximum(self.amax, x.detach().abs().amax()); return x
        if STATE["mode"] == "q":
            return fq(x, self.amax)
        return x


def instrument(model):
    obs = []
    dev = next(model.parameters()).device
    for pname in ("backbone", "encoder"):
        part = getattr(model, pname)
        for name, m in part.named_modules():
            # AIFI attention (encoder.encoder.*) and the distillation projector stay floating point
            if pname == "encoder" and (name == "encoder" or name.startswith("encoder.") or "feature_projector" in name):
                continue
            if isinstance(m, nn.Conv2d):
                o = Obs(dev); m._q_in = o; obs.append(o)
                def fwd(self, x):
                    x = self._q_in(x)
                    w = self.weight
                    if STATE["mode"] == "q":
                        ws = (w.detach().abs().amax(dim=(1, 2, 3)) / 127).clamp(min=1e-8)
                        w = torch.fake_quantize_per_channel_affine(w, ws, torch.zeros_like(ws, dtype=torch.int32), 0, -127, 127)
                    return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)
                m.forward = types.MethodType(fwd, m)
            if type(m).__name__ in OUT_TYPES or (pname == "encoder" and name.startswith("input_proj.") and name.count(".") == 1):
                o = Obs(dev); m._q_out = o; obs.append(o)
                m.register_forward_hook(lambda mod, inp, out: mod._q_out(out))
    return obs


def calibrate(model, imgs, order, n=256):
    STATE["mode"] = "calib"
    with torch.no_grad():
        for o in OBS: o.amax.zero_()
        for i in range(0, n, 16):
            x = imgs[order[i:i + 16]].cuda().permute(0, 3, 1, 2).float().div(255.0)
            qat.feats(model, x)
    STATE["mode"] = "q"


def main():
    global OBS
    out = sys.argv[1]
    epochs = float(sys.argv[2]) if len(sys.argv) > 2 else 6
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
    torch.manual_seed(0); random.seed(0)
    model, post, nf = qat.build()
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    OBS = instrument(model)
    print("folded BN:", nf, "| observers:", len(OBS), flush=True)
    root = "data/SuperShip/train/images"
    files = sorted(os.listdir(root))
    with Pool(9) as pool:
        train = pool.map(qat.load, [os.path.join(root, f) for f in files], chunksize=8)
    imgs = torch.from_numpy(np.stack([t[0] for t in train])); del train
    # calibration images: same selection as build_lean_engine.make_calibrator (seed 20261109)
    cal_files = list(files); random.Random(20261109).shuffle(cal_files)
    idx_of = {f: i for i, f in enumerate(files)}
    cal = [idx_of[f] for f in cal_files[:256]]
    STATE["mode"] = "fp"
    print("FP ref AP50 %.4f" % qat.evaluate(model, post, "reference"), flush=True)
    calibrate(model, imgs, cal)
    print("PTQ (all tensors, max calibration): ref AP50 %.4f" % qat.evaluate(model, post, "reference"), flush=True)
    if epochs > 0:
        for p in model.decoder.parameters(): p.requires_grad_(False)
        params = [p for p in list(model.backbone.parameters()) + list(model.encoder.parameters()) if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        B = 8; iters = int(epochs * len(imgs) / B); t0 = time.time()
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        for it in range(iters):
            idx = [random.randrange(len(imgs)) for _ in range(B)]
            x = imgs[idx].cuda().permute(0, 3, 1, 2).float().div(255.0)
            if random.random() < 0.5: x = x.flip(3)
            with torch.no_grad(): tf = qat.feats(teacher, x)
            sf = qat.feats(model, x)
            loss = sum(F.mse_loss(s, t) / t.pow(2).mean() for s, t in zip(sf, tf))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if (it + 1) % 200 == 0:
                calibrate(model, imgs, cal)
                print("it %d/%d loss %.5f %.0fs" % (it + 1, iters, loss.item(), time.time() - t0), flush=True)
            if (it + 1) % max(1, iters // 6) == 0:
                print("  it %d: ref AP50 %.4f" % (it + 1, qat.evaluate(model, post, "reference")), flush=True)
        calibrate(model, imgs, cal)
    print("final (re-calibrated): ref AP50 %.4f  val AP50 %.4f" % (qat.evaluate(model, post, "reference"), qat.evaluate(model, post, "val")), flush=True)
    torch.save({"state": {k: v for k, v in model.state_dict().items() if not k.endswith("amax")}}, out)


if __name__ == "__main__":
    main()
